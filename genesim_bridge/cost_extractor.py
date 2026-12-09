"""测量算子成本，并将拟合系数和元数据写入 GeneSim 文件。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .flagtree_driver import lower_oplevel_to_pimir, run_and_capture
from .ir_fingerprint import assert_ir_fingerprint, fusion_signature
from .ir_cost import analyze_ir
from .op_classify import (
    SOURCE_NAMES,
    UNCOVERED_OP_TYPES,
    OpRecipe,
    ShapePoint,
    build_recipes,
    flash_attention_probe,
    gemm_features,
)
from .paths import pim_options

# 成本算法版本。1.2 让逐算子宽度（专家 768 / 残差 hidden / QK 归一化
# head_dim）跟随真实形状；1.3 把成本项收进配方声明（当前 token 用 Tq，
# 注意力用 Tq(Tp+Tq)），并让 ROPE/MASK 按逐头节点测量；1.4 让 host 的
# 选择+加权累加把选择本身计入（首专家两份、其余三份 Tq*hidden）。每次
# 改变回填/模板系数，旧精化产物都必须失效。
SIDECAR_VERSION = "1.4"

# 融合注意力交叉验证使用的 WRAM 预算。
_PROBE_WRAM_BYTES = 256 * 1024


@dataclass
class Measurement:
    """一个算子在一个 shape 点上的测量结果。"""
    point: ShapePoint
    flops: float
    data_bytes: float
    dtype: str
    element_bytes: int
    kernel_ids: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    # 以下字段仅由 PIM IR 填充。
    mram_traffic_bytes: Optional[float] = None
    pim_kernels: List[Dict[str, Any]] = field(default_factory=list)
    # 按本地分片形状测量时的 (in_features, out_features)，全局口径时为 None。
    local_features: Optional[Tuple[int, int]] = None
    # 该测量结果随哪个编译代表点变量增长，由配方的 `cost_term` 决定。
    cost_term: str = "Tq"


def _measure(
    op_dict: dict,
    point: ShapePoint,
    dims: Dict[str, int],
    ir_level: str,
    local_features: Optional[Tuple[int, int]] = None,
    hardware=None,
    force_compile: bool = False,
) -> Measurement:
    """编译一个形状点的算子，并测量其成本。

    `local_features` 给出该算子在一台 DPU 上的 (in_features, out_features)，
    来自图编译器的切分结果。传了就按本地分片形状编译和测量，不传则沿用 IR 里
    的模型级全局形状。

    `ir_level` 决定走哪条路：`ttir` / `pimir` 是 A 路（跑 FlagGems、需要 GPU），
    `oplevel` 是 B 路（发整算子 IR、纯 CPU），见 `_measure_oplevel`。
    """
    op_type = op_dict["op_type"]
    recipes = build_recipes(dims)

    if op_type == "GEMM":
        if local_features is not None:
            in_features, out_features = local_features
        else:
            in_features, out_features = gemm_features(op_dict)
        # 激活折进主算子时走带激活的配方：单独的 silu 已被吸收、不再发射，
        # 省掉的中间搬运只有这条配方能体现。
        if op_dict.get("fused_activation"):
            recipe = recipes["GEMM_SILU"](
                point, in_features, out_features,
                activation=op_dict["fused_activation"],
            )
        else:
            recipe = recipes["GEMM"](point, in_features, out_features)
    elif op_type in ("VECTOR_ADD", "VECTOR_MUL", "SILU", "RMSNORM"):
        # 逐元素、激活与归一化的宽度取当前算子自己的输出形状：专家中间宽是
        # 768、Q/K 归一化是 head_dim、残差加是 hidden，不能统一按模型级代表。
        recipe = recipes[op_type](
            point, width=_element_width(op_dict, point))
    else:
        recipe = recipes[op_type](point)

    if ir_level == "oplevel":
        return _measure_oplevel(recipe, op_dict, point, local_features,
                                hardware)
    if op_type == "GEMM":
        return _measure_gemm_linear(op_dict, point, in_features, out_features,
                                    local_features, ir_level, hardware,
                                    force_compile)

    if recipe.build is None:
        raise ValueError(
            f"{op_type} 没有 A 路配方（只有整算子级 B 路），"
            "请改用 --ir-level oplevel"
        )

    pimir = ir_level == "pimir"
    captured = run_and_capture(recipe.build, emit_pimir=pimir,
                               hardware=hardware)
    if not captured:
        from opcompiler_bridge.cpu_host import gpu_hardware_present

        if not gpu_hardware_present():
            # 这条路径靠"真的把 FlagGems 算子跑一遍、顺手抓下发的 kernel"来测成本，
            # 无 GPU 时 Triton kernel 无处可跑，抓不到是必然的，不是配置问题。
            #
            # 另一条成本路径不受影响：scripts/export_pp_placement.py 走
            # opcompiler_bridge.compile_op，只做 TTIR → pim mlir 的编译，不执行
            # kernel，纯 CPU 上产物与有卡逐字节相同。全流程脚本用的就是那条。
            raise RuntimeError(
                f"op_type={op_type} 在 {point.label} 未捕获到任何 kernel："
                "当前机器没有 GPU，而本路径需要真实执行 FlagGems 算子才能测量成本。\n"
                "纯 CPU 环境请改用编译路径（不需要执行 kernel）：\n"
                "  python scripts/export_pp_placement.py "
                "--partition-plan <plan.json> --measure-kernel-tiles\n"
                "或直接跑 scripts/run_full_pipeline.py，它默认走这条路径。"
            )
        raise RuntimeError(
            f"op_type={op_type} 在 {point.label} 未捕获到任何 kernel；"
            "可能 FlagGems 未接管该算子"
        )

    total_flops = 0.0
    total_mram = 0.0
    dtype = "f16"
    element_bytes = 2
    kernel_ids: List[str] = []
    notes: List[str] = []
    pim_kernels: List[Dict[str, Any]] = []
    for cap in captured:
        text = cap.pimir if pimir else cap.ttir
        cost = analyze_ir(text, cap.name, cap.grid, cap.arg_values, ir_level=ir_level)
        total_flops += cost.flops
        dtype = cost.dtype
        element_bytes = cost.element_bytes
        kernel_ids.append(f"{cost.kernel_name}@grid{cost.grid}")
        notes.extend(f"{cost.kernel_name}: {n}" for n in cost.notes)
        if pimir:
            total_mram += cost.mram_traffic_bytes
            pim_kernels.append(_pim_kernel_dict(cost))

    return Measurement(
        point=point,
        flops=total_flops,
        data_bytes=_net_data_bytes(op_dict, point, element_bytes, local_features),
        dtype=dtype,
        element_bytes=element_bytes,
        kernel_ids=kernel_ids,
        notes=notes,
        mram_traffic_bytes=total_mram if pimir else None,
        pim_kernels=pim_kernels,
        local_features=local_features,
        cost_term=recipe.cost_term,
    )


def _measure_gemm_linear(
    op_dict: dict,
    point: ShapePoint,
    in_features: int,
    out_features: int,
    local_features: Optional[Tuple[int, int]],
    ir_level: str,
    hardware=None,
    force_compile: bool = False,
) -> Measurement:
    """A 路 GEMM：用本仓 linear 内核测量，与放置导出同一口径。

    ttir 与 pimir 两级测同一个内核，两路才逐算子可比。折进主算子的激活随
    编译请求下发，由算子层 `-pim-fuse-activation` 折进 tt.dot。
    """
    from contracts.op_contract import OpCompileRequest, PIMHardwareConfig
    from opcompiler_bridge.driver import _make_ttir, compile_op

    if hardware is None:
        opts = pim_options()
        hardware = PIMHardwareConfig(
            num_dpus=opts["pim_num_dpus"], num_tasklets=opts["pim_num_tasklets"],
            mram_bytes_per_dpu=opts["pim_mram_bytes"],
            wram_bytes_per_dpu=opts["pim_wram_bytes"],
            dma_align=opts["pim_dma_align"])
    request = OpCompileRequest(
        op="linear", arg_shapes=[(point.tq, in_features), (out_features, in_features)],
        hardware=hardware, dtype="float16", num_tasklets=hardware.num_tasklets,
        activation=op_dict.get("fused_activation"))
    pimir = ir_level == "pimir"
    if pimir:
        result = compile_op(request, force=force_compile)
        text = result.pimir if result.pimir is not None else Path(result.pimir_path).read_text()
    else:
        text = _make_ttir(request)
    cost = analyze_ir(text, "linear_kernel", (1,), {}, ir_level=ir_level)
    return Measurement(
        point=point,
        flops=cost.flops,
        data_bytes=_net_data_bytes(op_dict, point, cost.element_bytes, local_features),
        dtype=cost.dtype,
        element_bytes=cost.element_bytes,
        kernel_ids=[f"{cost.kernel_name}@grid{list(cost.grid)}"],
        notes=list(cost.notes),
        mram_traffic_bytes=cost.mram_traffic_bytes if pimir else None,
        pim_kernels=[_pim_kernel_dict(cost)] if pimir else [],
        local_features=local_features,
    )


def _measure_oplevel(
    recipe: OpRecipe,
    op_dict: dict,
    point: ShapePoint,
    local_features: Optional[Tuple[int, int]],
    hardware=None,
) -> Measurement:
    """B 路测量：发整算子级 IR，展开成相位链，交给 `ir_cost`。

    全程不发 kernel、不碰 GPU——B 路的成本来自本仓自己发的 IR，不来自
    FlagGems 的实跑。展开后 `pim.softmax` / `pim.rope` 已经变成相位链，
    `analyze_ir` 按 `pimir` 口径逐行计费（计算类记 flops、视图类记搬运）。
    """
    assert recipe.pimir is not None, f"{op_dict['op_type']} 没有 B 路配方"
    text = lower_oplevel_to_pimir(recipe.pimir(), hardware)
    cost = analyze_ir(text, recipe.mnemonic.replace(".", "_"), (1,), {},
                      ir_level="oplevel")
    return Measurement(
        point=point,
        flops=cost.flops,
        data_bytes=_net_data_bytes(op_dict, point, cost.element_bytes,
                                   local_features),
        dtype=cost.dtype,
        element_bytes=cost.element_bytes,
        kernel_ids=[f"{cost.kernel_name}@grid{list(cost.grid)}"],
        notes=list(cost.notes),
        mram_traffic_bytes=cost.mram_traffic_bytes,
        pim_kernels=[_pim_kernel_dict(cost)],
        local_features=local_features,
        cost_term=recipe.cost_term,
    )


def _pim_kernel_dict(cost) -> Dict[str, Any]:
    """将 PIM 内核的搬运、WRAM 和分块信息转为 sidecar 字典。"""
    return {
        "kernel": cost.kernel_name,
        "grid": list(cost.grid),
        "mram_traffic_bytes": cost.mram_traffic_bytes,
        "wram_bytes_used": cost.wram_bytes_used,
        "wram_bytes_budget": cost.wram_bytes_budget,
        "wram_buffers": [
            {"shape": b.shape, "dtype": b.dtype, "bytes": b.bytes}
            for b in cost.wram_buffers
        ],
        "dma_ops": cost.dma_ops,
        # 记录带已确认布局属性的 DMA 数量。
        "dma_ops_with_proven_layout": cost.dma_ops_with_layout,
        # 组反量化的次数（`K / groupSize` 之和）。flops 不受累加顺序影响，
        # 这个数才对得上反量化单元被调用的趟数。
        "group_dequant_steps": cost.group_dequant_steps,
        "loop_trip_counts": cost.loop_trip_counts,
        # 记录硬件预算和自动选择的分块。
        "mram_bytes_budget": cost.mram_bytes_budget,
        "dma_align": cost.dma_align,
        "tile_m": cost.tile_m,
        "tile_n": cost.tile_n,
        "tile_k": cost.tile_k,
        "tile_wram_bytes": cost.tile_wram_bytes,
        # 图编译器下发的跨 DPU 切分决策，读回来后随 sidecar 进仿真输入。
        # 没有切分时为 None（单 DPU），既有字段语义不受影响。
        "shard_dim": cost.shard_dim,
        "shard_dpus": cost.shard_dpus,
        # 放置档位。核对「意图与效果」时要看它：`partial` 与 `replicate` 的
        # numDpus 是参与的 DPU 数，不是切分宽度，只有 `shard` 才该与
        # `placed_shards` 相等。缺了它，消费方分不清这两件事。
        "shard_kind": cost.placement.kind,
        # PIMMLIR 回传：切分之后单台 DPU 实际占的 MRAM 字节数，以及那个 pass
        # 实际用的除数。随 sidecar 进仿真输入。
        "placed_mram_bytes": cost.mram_bytes_per_dpu,
        "placed_shards": cost.placement.placed_shards,
        # `partial` 档下，算子编译器为「接收对端那一份局部和」留的单台字节数。
        # 留多少取决于分块，只有定了分块的那个 pass 知道，所以是回传而非下发。
        "placed_reduce_bytes": cost.placement.placed_reduce_bytes,
    }


def _fused_activations(sidecar_path: Optional[Path]) -> list:
    """放置 sidecar 里图编译器折过的激活清单，原样返回。"""
    if sidecar_path is None:
        return []
    data = json.loads(Path(sidecar_path).read_text())
    return data.get("fused_activations", [])


def _fused_pairs(sidecar_path: Optional[Path]) -> set:
    """放置 sidecar 里图编译器折过的 (层号, 投影身份, 激活名, 专家号)。

    没有这份清单就按未融合处理：融合与否是图编译器的决策，不能从模型 IR
    里 gate 投影后接不接 silu 猜出来。
    """
    return {
        (entry["layer"], entry["role"], entry["activation"],
         int(entry.get("expert", -1)))
        for entry in _fused_activations(sidecar_path)
    }


def _layer_of(ir: Dict[str, Any]) -> Dict[int, int]:
    """每个算子所在的层，取自按层分组的 subgraphs。"""
    layers = {}
    for layer, group in enumerate(ir.get("subgraphs", [])):
        for op_id in group:
            layers[op_id] = layer
    return layers


def _mark_fused_activations(ir: Dict[str, Any], fused: set) -> None:
    """按放置 sidecar 的融合清单把激活折进主算子。

    清单按层、投影身份与激活名给出，层号从 subgraphs 的分组对上。同一层里
    该身份的投影折上紧接其后、同名的激活。清单为空时什么都不做。
    """
    if not fused:
        return
    by_id = {op["op_id"]: op for op in ir["operators"]}
    layer_of = _layer_of(ir)
    dependencies = ir.get("dependencies", [])
    for layer, role, activation, expert in sorted(fused):
        matches = []
        for edge in dependencies:
            src = by_id.get(edge["src_op_id"])
            dst = by_id.get(edge["dst_op_id"])
            if (src is None or dst is None
                    or layer_of.get(src["op_id"]) != layer
                    or src.get("semantic_role") != role
                    or int(src.get("expert_id", -1)) != expert
                    or dst.get("op_type") != activation.upper()):
                continue
            inputs = [item["src_op_id"] for item in dependencies
                      if item["dst_op_id"] == dst["op_id"]]
            if inputs == [src["op_id"]]:
                matches.append((src, dst))

        if len(matches) != 1:
            raise ValueError(
                f"融合清单指定 layer={layer} role={role!r} "
                f"expert={expert} activation={activation!r}，"
                f"应恰好匹配一个以该投影为唯一输入的激活，实际 {len(matches)} 个"
            )
        src, dst = matches[0]
        if src.get("fused_activation"):
            raise ValueError(
                f"layer={layer} role={role!r} 的投影已带融合激活"
            )
        src["fused_activation"] = activation
        # 节点留在图里，只是不再单独计费，覆盖统计仍能看到这个算子。
        dst["absorbed"] = True


def _strip_fusion_markers(ir: Dict[str, Any]) -> None:
    """去掉算子上的融合标记，精化 IR 只保留 GeneSim 认识的字段。"""
    for op in ir["operators"]:
        op.pop("fused_activation", None)
        op.pop("absorbed", None)


def _resolve_dim(dim: Any, point: ShapePoint) -> int:
    """把 GeneSim 的符号维度代入具体值。"""
    if isinstance(dim, int):
        return dim
    table = {"Tq": point.tq, "Tp": point.tp, "Tp+Tq": point.lkv}
    if dim not in table:
        raise ValueError(f"未知符号维度: {dim}")
    return table[dim]


def _element_width(op_dict: dict, point: ShapePoint) -> int:
    """逐元素/激活算子一行的宽度：输出形状除 Tq 外的维乘积。

    形状是 `[Tq, W]`，W 就是本算子实际作用的宽度。拿不到两维时直接报错，
    不能退回某个模型级代表值——那正是把 768 记成 2048 的来源。
    """
    shape = op_dict["output_shapes"][0]
    resolved = [_resolve_dim(dim, point) for dim in shape]
    if len(resolved) < 2:
        raise ValueError(
            f"op_type={op_dict['op_type']} 的输出形状 {shape} 没有可分辨的宽度维")
    width = 1
    for dim in resolved[1:]:
        width *= dim
    return width


def _net_data_bytes(
    op_dict: dict,
    point: ShapePoint,
    element_bytes: int,
    local_features: Optional[Tuple[int, int]] = None,
) -> float:
    """返回输入、权重和输出的净读写字节数。

    传了 `local_features` 时，激活和权重都按本地分片宽度算：这台 DPU 只读自己
    那一份权重，产出的也只是切分后的那段激活。
    """
    if local_features is not None and op_dict["op_type"] == "GEMM":
        in_features, out_features = local_features
        # GEMM 的形状是 [Tq, in] -> [Tq, out]，Tq 由 shape point 决定。
        tq = _resolve_dim("Tq", point)
        total = tq * in_features + tq * out_features + in_features * out_features
        # 折进主算子的激活按读加写两份补，与独立节点同口径。
        if op_dict.get("fused_activation"):
            total += tq * out_features
        return float(total * element_bytes)

    total = 0
    for shape in list(op_dict["input_shapes"]) + list(op_dict["output_shapes"]):
        numel = 1
        for dim in shape:
            numel *= _resolve_dim(dim, point)
        total += numel

    if op_dict["op_type"] == "GEMM":
        in_features, out_features = gemm_features(op_dict)
        total += in_features * out_features  # 权重大小与 Tq 无关。
        # 折进主算子的激活按独立节点的口径补读加写两份。只补一份写回的话，
        # 融合侧会比未融合少掉那份读，算子数更多的 IR 反而更贵。
        if op_dict.get("fused_activation"):
            tq = _resolve_dim("Tq", point)
            total += tq * out_features

    return float(total * element_bytes)


def _fit_coeffs(
    prefill: Measurement,
    decode: Measurement,
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, str]]:
    """按配方声明的成本项，从 prefill 和 decode 两个测量点拟合系数。

    成本项是配方的一部分：当前 token 的逐元素/归一化/激活/视图类随 `Tq`
    增长，注意力类随 `Tq(Tp+Tq)` 增长。用同一个声明驱动测量与拟合，
    避免再按「GEMM / 非 GEMM」一刀切把 KV 历史带进所有算子。
    """
    term_key = prefill.cost_term
    if decode.cost_term != term_key:
        raise ValueError(
            f"两个代表点的成本项不一致：{term_key!r} vs "
            f"{decode.cost_term!r}")
    term_of = {
        "Tq": lambda p: p.tq,
        "Tq(Tp+Tq)": lambda p: p.tq * p.lkv,
    }.get(term_key)
    if term_of is None:
        raise ValueError(f"未知成本项 {term_key!r}")

    t1, t2 = term_of(prefill.point), term_of(decode.point)
    if t1 == t2:
        raise ValueError(f"两个代表点的成本项相同 ({t1})，无法拟合 {term_key}")

    def solve(y1: float, y2: float) -> Tuple[float, float, str]:
        """拟合非负斜率和截距，必要时使用经过较大测量点的原点直线。"""
        a = (y1 - y2) / (t1 - t2)
        b = y1 - a * t1
        if a >= 0.0 and b >= 0.0:
            return a, b, "two_point_linear"
        big_t, big_y = (t1, y1) if t1 >= t2 else (t2, y2)
        return big_y / big_t, 0.0, "origin_through_large_term"

    a_f, b_f, mode_f = solve(prefill.flops, decode.flops)
    a_b, b_b, mode_b = solve(prefill.data_bytes, decode.data_bytes)

    flops_coeffs: Dict[str, float] = {term_key: a_f}
    if b_f > 1e-9:
        flops_coeffs["constant"] = b_f

    data_coeffs: Dict[str, float] = {term_key: a_b}
    if b_b > 1e-9:
        data_coeffs["constant"] = b_b

    return flops_coeffs, data_coeffs, {"flops": mode_f, "data_bytes": mode_b}


def load_local_shapes(placement_sidecar_path: Path) -> Dict[int, Tuple[int, int]]:
    """从放置结果 sidecar 读出每个算子的本地 (in_features, out_features)。

    产出者是 `placement_export.export_placement_to_genesim`。版本 3 起本地形状
    挂在 `shards` 列表下（每台参与 DPU 各一项，TP 组内取第一个即可——成本测量
    只关心大小，不关心放置在哪几台 DPU）；版本 2 及更早没有这两个字段，此时
    返回空字典，调用方据此退回全局口径。

    只读不校验：op_id 是否与目标 IR 对得上由
    `validate_local_shapes_against_ir` 负责，`export_costs_to_genesim` 会调它。
    """
    sidecar = json.loads(Path(placement_sidecar_path).read_text())
    local: Dict[int, Tuple[int, int]] = {}
    for op_id, entry in sidecar.get("operators", {}).items():
        shards = entry.get("shards")
        rep = shards[0] if shards else entry
        in_f = rep.get("local_in_features")
        out_f = rep.get("local_out_features")
        if in_f is None or out_f is None:
            continue
        local[int(op_id)] = (int(in_f), int(out_f))
    return local


def validate_local_shapes_against_ir(
    local_shapes: Dict[int, Tuple[int, int]], ir: Dict[str, Any]
) -> None:
    """核对本地形状表的 op_id 与目标 IR 是同一批编号。

    sidecar 里的 op_id 属于导出时那份 IR。若之后重新生成过 IR 让编号变化，或者
    传错了另一个模型的 sidecar，就会把某个算子的本地宽度套到别的算子上——不报错，
    只是成本悄悄不对。GeneSim 侧读放置结果时有同样的校验，这条成本精化路径也要有，
    否则错位会一路走到底。
    """
    operators = {op["op_id"]: op for op in ir["operators"]}

    missing = sorted(op_id for op_id in local_shapes if op_id not in operators)
    if missing:
        raise ValueError(
            f"放置结果引用了当前 IR 里不存在的 op_id：{missing[:8]}"
            f"{' ...' if len(missing) > 8 else ''}（共 {len(missing)} 个）。"
            "op_id 编号已经错位，请用当前 IR 重新导出放置结果。"
        )

    # 本地形状只对 GEMM 有意义（`_measure` 也只在 GEMM 上用它）。落到别的算子类型上
    # 说明编号错位了——即使算子数恰好相同也能被这一条抓出来。
    wrong_type = sorted(
        (op_id, operators[op_id]["op_type"])
        for op_id in local_shapes
        if operators[op_id]["op_type"] != "GEMM"
    )
    if wrong_type:
        head = ", ".join(f"op{op_id}={op_type}" for op_id, op_type in wrong_type[:4])
        raise ValueError(
            f"放置结果里有 {len(wrong_type)} 个 op_id 在当前 IR 里不是 GEMM：{head}。"
            "op_id 编号已经错位，请用当前 IR 重新导出放置结果。"
        )


def _keeps_template_cost(op: dict, ir_level: str, recipe_types: set) -> bool:
    """这个算子是否保留模板成本、不进测量。

    两条判据：A 路不认识的算子类型留在模板里（B 路桥接的除外）；被折进主
    算子且没有配方的算子也留在模板里（系数清零由调用方处理）。
    """
    op_type = op["op_type"]
    # B 路桥接四类逐元素/归约算子，只要它有 `pimir`；A 路一律留在模板里。
    bridged_here = ir_level == "oplevel" and op_type in recipe_types
    return (op_type in UNCOVERED_OP_TYPES and not bridged_here) or (
        bool(op.get("absorbed")) and op_type not in recipe_types
    )


def _measure_unique_keys(
    ir: Dict[str, Any],
    dims: Dict[str, int],
    ir_level: str,
    local_shapes: Dict[int, Tuple[int, int]],
    prefill_point: ShapePoint,
    decode_point: ShapePoint,
    hardware,
    force_compile: bool,
    recipe_types: set,
) -> Dict[tuple, Tuple[Measurement, Measurement]]:
    """按唯一键预先测完两个形状点，返回主循环直接取用的缓存。

    llama2 的 6850 个算子只有二十来个唯一键，逐个串行测量是纯子进程等待。
    并行只给编译型子任务：oplevel 全部走 `triton-opt` 子进程，pimir 的 GEMM
    走带文件锁的 `compile_op`，各键产物互不影响。pimir/ttir 的非 GEMM 要在
    GPU 上真跑 FlagGems 并打全局补丁捕获 kernel（`capture_kernels`），并发
    会互相踩，保持串行。
    """
    keys: list = []
    rep_op: Dict[tuple, dict] = {}
    for op in ir["operators"]:
        if _keeps_template_cost(op, ir_level, recipe_types):
            continue
        key = (op["op_type"],
               tuple(tuple(s) for s in op["input_shapes"]),
               tuple(tuple(s) for s in op["output_shapes"]),
               local_shapes.get(op["op_id"]),
               op.get("fused_activation"))
        if key not in rep_op:
            rep_op[key] = op
            keys.append(key)
    points = (prefill_point, decode_point)

    def measure(key: tuple) -> Tuple[Measurement, Measurement]:
        # 同键的算子形状身份一致，代表算子测一次全体复用。
        return tuple(
            _measure(rep_op[key], point, dims, ir_level, key[3],
                     hardware, force_compile)
            for point in points
        )

    from opcompiler_bridge.parallel import run_jobs

    parallel_keys = [k for k in keys
                     if ir_level == "oplevel" or k[0] == "GEMM"]
    serial_keys = [k for k in keys if k not in set(parallel_keys)]
    cache: Dict[tuple, Tuple[Measurement, Measurement]] = {}
    for key, value in zip(parallel_keys, run_jobs(measure, parallel_keys)):
        cache[key] = value
    for key in serial_keys:
        cache[key] = measure(key)
    return cache


def export_costs_to_genesim(
    ir_path: Path,
    out_ir_path: Path,
    cost_ext_path: Path,
    seq_len: int,
    cross_validate: bool = True,
    ir_level: str = "pimir",
    local_shapes: Optional[Dict[int, Tuple[int, int]]] = None,
    placement_file: Optional[Path] = None,
    hardware=None,
    force_compile: bool = False,
) -> Dict[str, Any]:
    """更新 GeneSim 成本系数，并写入 IR 文件和 sidecar 文件。

    `local_shapes` 给出 {op_id: (in_features, out_features)}，来自图编译器的
    切分结果（见 `load_local_shapes`）。命中的算子按本地分片形状编译和测量，
    未命中的沿用 IR 里的模型级全局形状。不传则全部按全局形状，与改造前一致。

    `ir_level` 的三档：`ttir` / `pimir` 是 A 路（FlagGems → Triton → TTIR 或
    pim mlir），`oplevel` 是 B 路（本仓发的整算子 IR → 相位链），见 4.9。
    B 路把 `UNCOVERED_OP_TYPES` 里属于 14 个 mnemonic 的那几个也桥接上——它们
    在 A 路上保留模板成本是刻意的，B 路量的不是 FlagGems，没有那个顾虑。
    """
    assert ir_level in ("ttir", "pimir", "oplevel"), f"未知 ir_level: {ir_level}"
    ir = json.loads(Path(ir_path).read_text())
    local_shapes = local_shapes or {}
    if local_shapes:
        validate_local_shapes_against_ir(local_shapes, ir)

    dims = {
        "hidden_size": ir["hidden_size"],
        "head_dim": ir["head_dim"],
        "num_heads": ir["num_heads"],
        "ffn_dim": 4 * ir["hidden_size"],
    }
    prefill_point = ShapePoint(tq=seq_len, tp=0)
    decode_point = ShapePoint(tq=1, tp=seq_len)

    # 测量缓存由 _measure_unique_keys 预先填好：相同算子类型和形状只测一次。
    # source_ir_sha256 是源模型的内容身份（round17 问题1）：路径会随结果包
    # 迁移而失效，跨产物同源核验一律按这份摘要进行。
    sidecar: Dict[str, Any] = {
        "version": SIDECAR_VERSION,
        "ir_level": ir_level,
        "source_ir": str(ir_path),
        # 结构指纹与融合清单进缓存键：IR 换了模型、或同一 IR 的融合清单
        # 变了，旧精化结果都不能复用。
        "ir_fingerprint": assert_ir_fingerprint(ir, str(ir_path)),
        "fusion_signature": fusion_signature(
            _fused_activations(placement_file)),
        # 源 IR 的字节摘要：内容身份的兼容字段，供按文件内容核对。
        "source_ir_sha256": hashlib.sha256(
            Path(ir_path).read_bytes()).hexdigest(),
        "shape_points": {
            "prefill": {"Tq": prefill_point.tq, "Tp": prefill_point.tp},
            "decode": {"Tq": decode_point.tq, "Tp": decode_point.tp},
        },
        "coverage": {"bridged": [], "template": []},
        "operators": {},
    }
    if hardware is not None:
        # 成本提取与 A/B 路读到的是同一份画像，可逐项对账。
        sidecar["hardware"] = hardware.to_payload()
    if ir_level == "pimir" and hardware is None:
        # 只有旧单次链路才记录全局 pass 参数；给了画像时以硬件五元组为准。
        sidecar["pim_options"] = pim_options()

    recipe_types = set(build_recipes(dims))
    # 融合清单来自放置 sidecar：图编译器折过的才折，没给清单就按未融合计。
    _mark_fused_activations(ir, _fused_pairs(placement_file))
    # 唯一键的测量全部预先做完（编译型子任务并行），主循环只取结果。
    cache = _measure_unique_keys(
        ir, dims, ir_level, local_shapes, prefill_point, decode_point,
        hardware, force_compile, recipe_types,
    )
    for op in ir["operators"]:
        op_type = op["op_type"]
        op_id = op["op_id"]

        if _keeps_template_cost(op, ir_level, recipe_types):
            sidecar["coverage"]["template"].append(op_id)
            # 没桥接的算子不测量，但被吸收的仍要清掉模板系数，否则原样留在 IR 里
            # 被 GeneSim 照计。
            if op.get("absorbed"):
                op["flops_coeffs"] = {}
                op["data_bytes_coeffs"] = {}
                op["flops"] = 0.0
                op["data_bytes"] = 0.0
                op["arith_intensity"] = 0.0
            continue
        # 被折进主算子的节点仍测量，供覆盖统计与对照，但搬运不再重复计入：
        # 主算子的配方已经带上激活，这里再计一次就是双计。
        absorbed = bool(op.get("absorbed"))

        # 本地分片形状进缓存键：同一个全局形状在不同流水段/切分宽度下可能对应
        # 不同的本地形状，漏掉它会让后面的算子错误复用前面的测量结果。
        # 融合状态也进键：同形状的投影一个折激活、一个不折，漏掉就会互相污染。
        local_features = local_shapes.get(op_id)
        key = (op_type,
               tuple(tuple(s) for s in op["input_shapes"]),
               tuple(tuple(s) for s in op["output_shapes"]),
               local_features,
               op.get("fused_activation"))
        prefill, decode = cache[key]

        template_flops = dict(op.get("flops_coeffs", {}))
        template_bytes = dict(op.get("data_bytes_coeffs", {}))

        flops_coeffs, data_coeffs, fit_mode = _fit_coeffs(prefill, decode)
        # 被折进主算子的节点不再单独计费：GeneSim 读的就是这两份系数。
        # 测量结果仍留在 sidecar 里供对照。
        if absorbed:
            flops_coeffs, data_coeffs = {}, {}
        op["flops_coeffs"] = flops_coeffs
        op["data_bytes_coeffs"] = data_coeffs
        # 系数为空时使用零值标量。
        op["flops"] = 0.0
        op["data_bytes"] = 0.0
        op["arith_intensity"] = 0.0

        sidecar["coverage"]["bridged"].append(op_id)
        sidecar["operators"][str(op_id)] = {
            "op_type": op_type,
            "source_name": _source_name(op, ir_level),
            "dtype": prefill.dtype,
            "kernel_ids": sorted(set(prefill.kernel_ids + decode.kernel_ids)),
            "measurements": {
                "prefill": _measurement_dict(prefill),
                "decode": _measurement_dict(decode),
            },
            "fitted_coeffs": {
                "flops_coeffs": flops_coeffs,
                "data_bytes_coeffs": data_coeffs,
            },
            "fit_mode": fit_mode,
            "template_coeffs": {
                "flops_coeffs": template_flops,
                "data_bytes_coeffs": template_bytes,
            },
            # 记录分块级 MRAM 与 WRAM 搬运字节数。
            "mram_traffic_bytes": (
                None if ir_level == "ttir"
                else {
                    "prefill": prefill.mram_traffic_bytes,
                    "decode": decode.mram_traffic_bytes,
                }
            ),
            # 按本地分片形状测量时记下用的宽度；为 None 表示这个算子仍是
            # 模型级全局口径（没有放置结果，或非 GEMM）。
            "local_features": (
                None if prefill.local_features is None
                else {
                    "in_features": prefill.local_features[0],
                    "out_features": prefill.local_features[1],
                }
            ),
            # 被折进主算子的节点：搬运已由主算子计过，汇总时跳过这一笔。
            "absorbed": absorbed,
        }

    if cross_validate:
        sidecar["cross_validation"] = _cross_validate(
            dims, prefill_point, decode_point, ir_level
        )

    Path(out_ir_path).parent.mkdir(parents=True, exist_ok=True)
    # 被吸收的算子编号取自 IR 上的标记，取完才能清掉：pimir 级下这些算子
    # 不进成本 sidecar，只能从这里拿。
    absorbed_ops = sorted(
        op["op_id"] for op in ir["operators"] if op.get("absorbed")
    )
    # 融合标记只在导出过程内部使用，写进精化 IR 会让 GeneSim 的
    # Operator.from_dict 因未知字段抛 TypeError。
    _strip_fusion_markers(ir)
    Path(out_ir_path).write_text(json.dumps(ir, indent=2))
    Path(cost_ext_path).parent.mkdir(parents=True, exist_ok=True)
    Path(cost_ext_path).write_text(json.dumps(sidecar, indent=2))
    # 回写到放置 sidecar：仿真侧按它跳过这些算子的 trace。系数清零只改导出量，
    # PIM 时延取自 trace 周期，不跳过 trace 融合就进不了仿真。
    _record_absorbed_ops(placement_file, absorbed_ops)
    return sidecar


def _record_absorbed_ops(sidecar_path: Optional[Path], absorbed_ops: list) -> None:
    """把被吸收的算子编号写回放置 sidecar 的 `absorbed_ops`。

    没有放置 sidecar 时无处可写，直接跳过：融合清单本来就来自它，缺它时
    不会有被吸收的算子。
    """
    if sidecar_path is None:
        return
    data = json.loads(Path(sidecar_path).read_text())
    data["absorbed_ops"] = list(absorbed_ops)
    Path(sidecar_path).write_text(json.dumps(data, indent=2))


def _source_name(op: dict, ir_level: str) -> str:
    """sidecar 里记的实现名。

    B 路记 mnemonic（`pim.softmax`），不记 `flag_gems.ops.softmax`：4.9 的
    sidecar 要用这个字段区分同一笔成本是从哪条路量出来的（A 路 FlagGems linear
    与 B 路 `pim.matmul` 是两种口径），记成一样的就分不清了。

    名字与形状无关，查 `SOURCE_NAMES` 表，不在这里建配方——配方工厂构造时就会
    为 A 路创建探针张量（gate 投影的权重是 [11008, 4096]），llama2 的 3000+
    个桥接算子逐个建一遍要数分钟，而这里只取一个字符串。
    """
    source_name, mnemonic = SOURCE_NAMES[op["op_type"]]
    if ir_level == "oplevel" and mnemonic:
        return mnemonic
    return source_name


def _measurement_dict(m: Measurement) -> Dict[str, Any]:
    entry = {
        "Tq": m.point.tq,
        "Tp": m.point.tp,
        "flops": m.flops,
        "data_bytes": m.data_bytes,
        "dtype": m.dtype,
        "kernel_ids": m.kernel_ids,
        "notes": m.notes,
    }
    if m.mram_traffic_bytes is not None:
        entry["mram_traffic_bytes"] = m.mram_traffic_bytes
        # 计算 MRAM 搬运相对网络数据量的放大倍数。
        entry["mram_amplification"] = (
            m.mram_traffic_bytes / m.data_bytes if m.data_bytes else None
        )
        entry["pim_kernels"] = m.pim_kernels
    return entry


def _cross_validate(
    dims: Dict[str, int],
    prefill_point: ShapePoint,
    decode_point: ShapePoint,
    ir_level: str,
) -> Dict[str, Any]:
    """测量融合注意力内核，作为分离算子成本的交叉验证基准。

    B 路跳过：这个基准要真跑一遍 FlagGems 的融合 flash attention，而 B 路
    的意义正在于不经 FlagGems、纯 CPU 出成本。跳过在这里写清楚，不静默——
    sidecar 里少了 `cross_validation` 的两点数字，得能看出是为什么。
    """
    if ir_level == "oplevel":
        return {
            "skipped": "B 路不跑 FlagGems，无法测量融合注意力基准",
            "note": "融合基准是 A 路的对照物，请用 --ir-level pimir 取",
        }
    result: Dict[str, Any] = {
        "note": "FlagGems 实跑 attention 为融合 flash 路径；"
                "此处记录融合 kernel 的单层全 head 成本，供与代表实现求和对照",
    }
    pimir = ir_level == "pimir"
    if pimir:
        result["probe_relaxations"] = {
            "wram_bytes": _PROBE_WRAM_BYTES,
            "tile_to_budget": False,
            "why": "融合 flash kernel 有 4 个 tt.dot 且 WRAM staging 131584 B "
                   "超过真实预算 65536 B；放宽仅用于取 flops/MRAM 量级对照，"
                   "不影响真实算子的测量",
        }
    for name, point in (("prefill", prefill_point), ("decode", decode_point)):
        try:
            captured = run_and_capture(
                flash_attention_probe(dims, point), emit_pimir=pimir,
                tile_to_budget=False,
                wram_bytes=_PROBE_WRAM_BYTES if pimir else None,
            )
        except Exception as exc:                     # noqa: BLE001
            result[name] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        if not captured:
            # 无卡时 CPU 上的 SDPA 走 torch 自己的 math 实现，不进 FlagGems 的
            # flash 路径，抓不到内核。记成错误而不是 0，免得看着像"成本为 0"。
            result[name] = {"error": "未捕获到融合 attention 内核"
                                     "（无 GPU 时 SDPA 不经 FlagGems）"}
            continue
        entries = []
        total = 0.0
        total_mram = 0.0
        for cap in captured:
            text = cap.pimir if pimir else cap.ttir
            cost = analyze_ir(text, cap.name, cap.grid, cap.arg_values, ir_level=ir_level)
            total += cost.flops
            entry = {
                "kernel": cost.kernel_name,
                "grid": list(cost.grid),
                "flops": cost.flops,
                "loop_trip_counts": cost.loop_trip_counts,
                "notes": cost.notes,
            }
            if pimir:
                total_mram += cost.mram_traffic_bytes
                entry["mram_traffic_bytes"] = cost.mram_traffic_bytes
                entry["wram_bytes_used"] = cost.wram_bytes_used
            entries.append(entry)
        result[name] = {"total_flops": total, "kernels": entries}
        if pimir:
            result[name]["total_mram_traffic_bytes"] = total_mram
    return result
