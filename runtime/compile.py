"""将模型、切分策略和硬件配置编译为可执行蓝图。"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import torch
from torch.fx import GraphModule

from comm.plan import build_comm_plan
from contracts.dtypes import WeightResidency
from contracts.graph_meta import SPEC_META_KEY
from contracts.op_contract import DpuShard, PIMHardwareConfig
from contracts.pim_tensor_spec import RedistributeEdge
from contracts.runtime_graph import ShapeExpr
from contracts.unified_ir import (
    ARG_EXPR_META_KEY, SHAPE_EXPR_META_KEY, STAGE_PLANNED, VAL_META_KEY,
    mark_stage)
from graph.fuse_pim import fuse_rms_norms
from graph.opt_passes import fuse_linear_activation, optimize_graph
from graph.partition import partition_graph
from graph.spec_prop import propagate_specs
from graph.strategy import ShardStrategy
from memory.kv_layout import KVRegionSpec, kv_specs_from_strategy
from memory.mem_planner import (
    DPUPlan, HwBudget, fit_activation_windows, fit_pool_slots, plan_dpu)
from runtime.exec_plan_gen import (
    CompiledPlan, build_execution_plan, is_moe_config,
    resolve_moe_execution)
from runtime.materialize import WindowTemplate, build_window_template


@dataclass
class CompiledModel:
    """保存标注图、内存和通信蓝图，以及 prefill 和 decode 命令计划。"""

    strategy: ShardStrategy
    prefill_gm: GraphModule
    decode_gm: GraphModule
    prefill_edges: list[RedistributeEdge]
    decode_edges: list[RedistributeEdge]
    kv_specs: dict[int, KVRegionSpec]
    mem_plans: dict[int, DPUPlan]
    prefill: CompiledPlan
    decode: CompiledPlan
    hw: HwBudget
    hardware: PIMHardwareConfig
    num_request_slots: int = 1
    kv_slot_tokens: int = 16
    kv_pool_slots: int = 0
    prefill_seq_len: int = 0
    batch_size: int = 1                    # 编译包络的最大批大小 B_max。
    decode_dynamic_batch: bool = False     # decode 是否按实际批大小绑定 B。
    num_parallel_slots: int = 1            # 同一步并发执行的请求窗口数。
    act_pool_slots: int = 0                # 激活窗口池深（并发块的规划真值）。
    act_stride: int = 0                    # 相邻激活窗口的统一步长。
    block_table_bytes: int = 0             # 单份块表窗口的字节数。
    # MoE 执行语义：MoE 模型为 "exact_dispatch"，非 MoE 模型为空串。
    moe_execution: str = ""
    # 窗口 0 模板：执行器按它运行期物化各窗口（runtime/materialize.py）。
    prefill_window_template: WindowTemplate | None = None
    decode_window_template: WindowTemplate | None = None


class PositionalLlama(torch.nn.Module):
    """将 `position_ids` 作为图输入传给 Llama 模型。"""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, input_ids: torch.Tensor, causal_mask: torch.Tensor, position_ids: torch.Tensor
    ) -> torch.Tensor:
        return self.model(
            input_ids=input_ids,
            attention_mask=causal_mask,
            position_ids=position_ids,
            use_cache=False,
            return_dict=True,
        ).logits


def causal_mask_of(
    seq_len: int, dtype: torch.dtype = torch.float16, batch_size: int = 1,
) -> torch.Tensor:
    """生成批内逐行索引的因果掩码，每行使用相同的因果约束。"""
    if seq_len == 1:
        return torch.zeros(batch_size, 1, 1, 1, dtype=dtype)
    blocked = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
    mask = torch.zeros(batch_size, 1, seq_len, seq_len, dtype=dtype)
    mask.masked_fill_(blocked, torch.finfo(dtype).min)
    return mask


def _sympy_to_shape_expr(
        expr, hint: int, dyn_symbol: str = "T", dim_name: str = "T"):
    """sympy 表达式转 ShapeExpr；不支持的形状退回包络常量。

    `dyn_symbol` 是导出器生成的内部符号名或名称集合，`dim_name` 是运行期
    绑定名 T 或 B；形状环境派生的辅助符号没有绑定来源，按包络常量处理。
    """
    import sympy

    dyn_symbols = {dyn_symbol} if isinstance(dyn_symbol, str) else set(dyn_symbol)
    if isinstance(expr, sympy.Integer):
        return ShapeExpr.const(int(expr))
    if isinstance(expr, sympy.Symbol):
        if str(expr.name) in dyn_symbols:
            return ShapeExpr.dim(dim_name)
        return ShapeExpr.const(hint)
    if not all(str(s) in dyn_symbols for s in expr.free_symbols):
        return ShapeExpr.const(hint)
    if isinstance(expr, sympy.Add):
        parts = [_sympy_to_shape_expr(a, hint, dyn_symbol, dim_name)
                 for a in expr.args]
        return ShapeExpr.add(*parts)
    if isinstance(expr, sympy.Mul):
        parts = [_sympy_to_shape_expr(a, hint, dyn_symbol, dim_name)
                 for a in expr.args]
        return ShapeExpr.mul(*parts)
    return ShapeExpr.const(hint)


def _shape_exprs_of(gm: GraphModule):
    """返回按节点名查逐维形状表达式的函数；静态图的节点没有该元数据。"""
    exprs = {node.name: node.meta.get(SHAPE_EXPR_META_KEY) for node in gm.graph.nodes}
    return exprs.get


def capture_shape_exprs(
        gm: GraphModule, dyn_symbol: str = "T", dim_name: str = "T") -> None:
    """记录各节点的符号形状，并把 `val` 取整为编译包络。

    导出样例取在包络上，SymInt 的 hint 就是包络值，`int(dim)` 即规划用的
    整数；表达式留给运行期按 `dim_name` 指定的 T 或 B 绑定。
    `dyn_symbol` 是导出器为各占位符声明维生成的内部符号名或名称集合。

    必须先读完全部 sympy 表达式再取 `int`：对一个 SymInt 取整会让图中其余
    SymInt 的 `.node.expr` 一并退化成常量，之后读到的就只剩包络值。
    """
    carriers = []
    scalar_raw: dict[str, object] = {}
    for node in gm.graph.nodes:
        val = node.meta.get(VAL_META_KEY)
        if isinstance(val, torch.SymInt):
            scalar_raw[node.name] = val.node.expr
            continue
        if not isinstance(val, torch.Tensor):
            continue
        dims = tuple(val.shape)
        if all(isinstance(d, int) for d in dims):
            continue
        raws = tuple(None if isinstance(d, int) else d.node.expr for d in dims)
        carriers.append((node, val, dims, raws))
    for node, val, dims, raws in carriers:
        exprs = []
        for dim, raw in zip(dims, raws):
            if raw is None:
                exprs.append(None)
                continue
            exprs.append(_sympy_to_shape_expr(
                raw, int(dim), dyn_symbol, dim_name))
        node.meta[SHAPE_EXPR_META_KEY] = tuple(exprs)
        node.meta[VAL_META_KEY] = val.new_empty(tuple(int(d) for d in dims))
    nodes = {node.name: node for node in gm.graph.nodes}
    scalar_exprs = {
        name: _sympy_to_shape_expr(
            raw, int(nodes[name].meta[VAL_META_KEY]), dyn_symbol, dim_name)
        for name, raw in scalar_raw.items()}
    _fold_symbolic_scalars(gm, scalar_exprs)


def _annotate_arg_exprs(user, node, expr) -> None:
    """在用户节点的实参位置上记下符号元素，供运行期绑定字面量形状列表。"""
    if user.op != "call_function":
        return
    ann = list(user.meta.get(ARG_EXPR_META_KEY) or [None] * len(user.args))
    if len(ann) < len(user.args):
        ann.extend([None] * (len(user.args) - len(ann)))
    for index, arg in enumerate(user.args):
        if arg is node:
            ann[index] = expr
        elif isinstance(arg, (list, tuple)) and any(item is node for item in arg):
            elems = ann[index] if isinstance(ann[index], list) else [None] * len(arg)
            for pos, item in enumerate(arg):
                if item is node:
                    elems[pos] = expr
            ann[index] = elems
    user.meta[ARG_EXPR_META_KEY] = ann


def _fold_symbolic_scalars(gm: GraphModule, scalar_exprs=None) -> None:
    """把产出标量 SymInt 的节点（sym_size/getitem 链）折叠成包络常量。

    动态导出会把 reshape/view 的形状列表换成符号节点；计划与内核只认整数，
    这里按 hint（=包络值）常量折叠，图结构回到与静态包络一致。
    折叠前把符号表达式记到用户节点上，运行期再按实际 T 重算这些字面量。
    """
    from torch.fx.node import map_aggregate

    scalar_exprs = scalar_exprs or {}
    folded = True
    while folded:
        folded = False
        for node in list(gm.graph.nodes):
            if node.op != "call_function":
                continue
            val = node.meta.get(VAL_META_KEY)
            if not isinstance(val, torch.SymInt):
                continue
            const = int(val)
            expr = scalar_exprs.get(node.name)
            for user in list(node.users):
                if expr is not None and expr.kind != "const":
                    _annotate_arg_exprs(user, node, expr)
                def substitute(arg):
                    if isinstance(arg, torch.fx.Node) and arg is node:
                        return const
                    return arg
                user.args = map_aggregate(user.args, substitute)
                user.kwargs = map_aggregate(user.kwargs, substitute)
            gm.graph.erase_node(node)
            folded = True


def export_annotated_graph(
    model: torch.nn.Module, seq_len: int, position_ids: torch.Tensor, *,
    dtype: torch.dtype = torch.float16,
    dynamic_shapes: dict | None = None,
    dynamic_dim: str = "T",
    batch_size: int = 1,
) -> GraphModule:
    """导出图并标记节点设备和分区编号。

    动态路径把 `dynamic_dim` 指定的一个维度符号化，导出后立刻把 `val`
    取整为包络，下游 pass 与内存规划只见整数。prefill 只动态绑定 T；
    decode 只动态绑定 B，其序列维固定为 1。
    """
    if tuple(position_ids.shape) != (batch_size, seq_len):
        raise ValueError(
            f"position_ids 形状 {tuple(position_ids.shape)} 与 "
            f"batch_size={batch_size}、seq_len={seq_len} 不一致")
    input_ids = torch.arange(seq_len, dtype=torch.long).repeat(batch_size, 1)
    program = torch.export.export(
        PositionalLlama(model),
        (input_ids, causal_mask_of(seq_len, dtype, batch_size), position_ids),
        strict=True,
        dynamic_shapes=dynamic_shapes,
    )
    gm = program.module()
    if dynamic_shapes is not None:
        if dynamic_dim not in ("T", "B"):
            raise ValueError(f"不支持的动态维 {dynamic_dim}")
        placeholders = {
            node.name: node for node in gm.graph.nodes
            if node.op == "placeholder"
        }
        constraints = {str(sym) for sym in program.range_constraints}
        dyn_symbols = set()
        for name, dims in dynamic_shapes.items():
            shape = placeholders[name].meta[VAL_META_KEY].shape
            for axis in dims:
                symbolic_dim = shape[axis]
                if isinstance(symbolic_dim, int):
                    raise ValueError(f"{name} 第 {axis} 维没有符号化")
                symbol = str(symbolic_dim.node.expr)
                if symbol not in constraints:
                    raise ValueError(
                        f"{name} 第 {axis} 维的内部符号 {symbol} 缺少范围约束")
                dyn_symbols.add(symbol)
        capture_shape_exprs(
            gm, tuple(sorted(dyn_symbols)), dim_name=dynamic_dim)
    partition_graph(gm)
    return gm


def sdpa_layer_map(gm: GraphModule) -> dict[str, int]:
    """返回每个 SDPA 节点到模型层号的映射。"""
    return {
        node.name: _q_proj_layer_of(node.args[0])
        for node in gm.graph.nodes
        if "scaled_dot_product_attention" in str(node.target)
    }


def _q_proj_layer_of(node) -> int:
    seen, stack = set(), [node]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        if cur.op == "get_attr" and "q_proj.weight" in str(cur.target):
            return int(str(cur.target).split(".")[3])
        # 分块后投影输出是 cat 的列表参数，要连列表里的节点一起回溯。
        stack.extend(cur.all_input_nodes)
    raise ValueError(f"未能从 {node.name} 回溯到 q_proj 权重")


def peak_kernel_mram_bytes(nodes, *, hardware: PIMHardwareConfig,
                           widths: dict | None = None,
                           force_compile: bool = False) -> int:
    """计划里各内核回传的单台 MRAM 占用取最大值，取不到回传时返回 0。

    `widths` 非空时，顺手把回传的元素宽度按 GML op_type 收进去，
    供执行计划按它算访问字节数。探测只编译一次，两处共用这份结果。

    取**最大**而不是求和：内核的 tile 缓冲是一个算子执行期间的临时占用，
    算子之间复用同一块地方，所以峰值由最大的那个决定。三区是常驻、内核 tile 是
    瞬时，两者并存，相加才是单台 DPU 的真实峰值 —— 这是 `plan_dpu` 容量判据要
    的那个数。

    这份占用含 `partial` 档的归约暂存（`pim.placed-mram-bytes` 已经把它算进去）。

    工具链不在位、或某个形状走不了编译内核（`_compiled_linear_supports` 判否、
    或分块挑不出来）时跳过那个算子：拿不到就不猜，返回 0 让判据退回只看三区。
    """
    from contracts.dtypes import dtype_bytes
    from contracts.graph_meta import SPEC_META_KEY
    from contracts.ir_payloads import placement_of_module
    from contracts.op_contract import OpCompileRequest
    from opcompiler_bridge.driver import compile_op
    from opcompiler_bridge.parallel import run_jobs
    from runtime.exec_plan_gen import _fused_activation_of, _shard_decision_of
    from runtime.kernels import _compiled_linear_supports

    # 1. 串行收集唯一编译任务：探测的跳过与去重逻辑保持串行语义不变。
    seen: set[tuple] = set()
    jobs: list[tuple] = []
    for node in nodes:
        if "linear" not in str(getattr(node, "target", "")):
            continue
        spec = node.meta.get(SPEC_META_KEY)
        if spec is None or not getattr(spec, "shard_map", None):
            continue
        # 形状要取**实参**的，不是输出的：`linear` 的契约是
        # `arg_shapes=[x.shape, weight.shape]`，而 `spec.shard_map` 挂的是这个
        # 节点**输出**的分片。拿输出当 x 会让 K 维对不上（实测全部 8 个 linear
        # 都抛「K 维不一致」，于是峰值恒为 0 —— 判据静默退化成只看三区）。
        if len(node.args) < 2:
            continue
        x_spec = getattr(node.args[0], "meta", {}).get(SPEC_META_KEY)
        w_spec = getattr(node.args[1], "meta", {}).get(SPEC_META_KEY)
        if x_spec is None or w_spec is None:
            continue
        for dpu_id in spec.shard_map:
            if (dpu_id not in getattr(x_spec, "shard_map", {})
                    or dpu_id not in getattr(w_spec, "shard_map", {})):
                continue
            x_shape = tuple(x_spec.shard_map[dpu_id].local_shape)
            w_shape = tuple(w_spec.shard_map[dpu_id].local_shape)
            dtype = spec.dtype or "float16"
            # 折进 linear 的尾部激活一起下发，A 路融合才有对象可折。
            activation = _fused_activation_of(node)
            key = (x_shape, w_shape, dtype, activation)
            if key in seen:
                continue
            seen.add(key)
            if not _compiled_linear_supports([x_shape, w_shape], dtype):
                continue
            raw = _shard_decision_of(spec, spec.shard_map[dpu_id])
            jobs.append((x_shape, w_shape, dtype, activation, raw))

    def probe(job: tuple):
        # 这是**探测**，不是编译：拿不到就返回 None，绝不让它打断整个
        # compile_llama2。三种拿不到的情形都走这里：
        #   - `ToolchainUnavailable`（RuntimeError 子类）：没装 PIM pass
        #   - `ValueError`：形状不满足 A 路契约（K 维、2 的幂等）
        #   - `RuntimeError`：`triton-opt` 自己拒了。实测 tp4 的
        #     `M=1 N=16 K=64` 没有合法的 2 的幂分块，而运行时对这种
        #     形状本来就退回 numpy 内核 —— 它不占内核 tile。
        x_shape, w_shape, dtype, activation, raw = job
        try:
            result = compile_op(OpCompileRequest(
                op="linear", arg_shapes=[x_shape, w_shape],
                hardware=hardware, dtype=dtype,
                num_tasklets=hardware.num_tasklets,
                shard=None if raw is None else DpuShard.from_payload(raw),
                activation=activation), force=force_compile)
        except (RuntimeError, ValueError):
            return None
        if not result.pimir:
            return None
        return placement_of_module(result.pimir)

    # 2. 并行探测：各任务走 compile_op 的独立缓存 key 与文件锁，互不影响；
    #    结果按提交顺序聚合，与串行版逐项一致。
    peak = 0
    for job, back in zip(jobs, run_jobs(probe, jobs)):
        if back is None:
            continue
        if back.placed_mram_bytes:
            peak = max(peak, back.placed_mram_bytes)
        # 宽度与图上 dtype 相同就是回声，不是新信息：探测按 spec.dtype 编译，
        # 回传必然等于 dtype_bytes(spec.dtype)。只留真正不同的那个。
        dtype = job[2]
        if (widths is not None and back.placed_elem_bytes
                and back.placed_elem_bytes != dtype_bytes(dtype)):
            widths.setdefault("Gemm", back)
    return peak


def graph_tiling_enabled(cfg, tile: bool | None) -> bool:
    """图级分块开关：显式参数 > `PIM_DISABLE_TILE` > 按架构的默认值。

    MoE 的专家 linear 多而窄，图级分块按 fp32 工作集拆块会把每个专家拆成
    上百个子节点（4 层试算 >130 万节点），而这些形状本来就由 A 路算子的
    tt.dot 内部分块负责，所以默认对 MoE 关闭。`PIM_DISABLE_TILE=1` 是仓库内
    受支持的关闭入口，供外部脚本与排查复现使用。
    """
    if tile is not None:
        return tile
    if os.environ.get("PIM_DISABLE_TILE", "") not in ("", "0"):
        return False
    # 1 专家也是 MoE：按模型身份判定，不用专家数阈值。
    return not is_moe_config(cfg)


def _require_positive_int(name: str, value):
    """进产物的数值参数信任边界：真整数且大于零，浮点/布尔/数字串一律拒绝。

    校验通过即规范化为内置 int（np.int64 一类 Integral 只在数值上合法，
    原值透传会让 sidecar 的标准 JSON 序列化在落盘时才失败——round08
    问题 2）。这些值会进 CompiledModel 并随 sidecar v4 并发块外流，
    GeneSim 读侧只做 schema 核对不做转型（round07 问题 3）。
    """
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name}={value!r} 必须为正整数")
    return int(value)


def _normalize_positive_int(name: str, value):
    """可选并发参数的规范化入口：None 表示缺省，其余走严格校验。"""
    if value is None:
        return None
    return _require_positive_int(name, value)


@dataclass
class _Llama2Capacity:
    """定容阶段产出：并发窗口与内存计划的定容结果。"""

    window_pool: int  # 激活窗口池深（地址按它规划，并发宽度另行取值）
    num_parallel_slots: int  # 运行期并发宽度（≤ 池深与请求槽）
    block_table_slots: int  # 块表窗口数
    kv_pool_slots: int  # 物理 KV 槽池深
    mem_plans: dict  # dpu_id → DPUPlan
    act_stride: int  # 激活窗口步长（元素数）
    block_table_bytes: int  # 单窗口块表字节数


def _llama2_export_graphs(model, strategy, *, seq_len, batch_size, dtype,
                          hardware, do_tiling, weight_residency=None):
    """导出 prefill/decode 标注图，做优化、切分传播与融合标注。"""
    from torch.export import Dim

    def _export_prefill() -> GraphModule:
        t_dim = Dim("T", min=1, max=seq_len)
        shapes = {"input_ids": {1: t_dim}, "causal_mask": {2: t_dim, 3: t_dim},
                  "position_ids": {1: t_dim}}
        return export_annotated_graph(
            model, seq_len,
            torch.arange(seq_len, dtype=torch.long).repeat(batch_size, 1),
            dtype=dtype, dynamic_shapes=shapes, batch_size=batch_size)

    prefill_gm = _export_prefill()
    decode_dynamic_shapes = None
    if batch_size > 1:
        b_dim = Dim("B", min=1, max=batch_size)
        decode_dynamic_shapes = {
            "input_ids": {0: b_dim},
            "causal_mask": {0: b_dim},
            "position_ids": {0: b_dim},
        }
    decode_gm = export_annotated_graph(
        model, 1, torch.zeros(batch_size, 1, dtype=torch.long), dtype=dtype,
        dynamic_shapes=decode_dynamic_shapes, dynamic_dim="B",
        batch_size=batch_size,
    )
    # 切分传播看到的必须是优化后的图，否则分块拆出的子节点没有布局。
    # 没有流水并行时各层在同一组 DPU 上，各层重复的形状类算子可以合并。
    single_stage = strategy.num_stages == 1
    for gm in (prefill_gm, decode_gm):
        optimize_graph(gm, wram_bytes=hardware.wram_bytes_per_dpu,
                       tp_width=strategy.tp_width, merge_shape_ops=single_stage,
                       graph_tiling=do_tiling)

    # PP×EP：专家输出落在互不相交的 DPU，先把 MoE 累加链改标 host 再传播规格。
    if getattr(strategy, "ep_width", 1) > 1:
        from graph.spec_prop import remark_moe_aggregation_for_ep
        for gm in (prefill_gm, decode_gm):
            remark_moe_aggregation_for_ep(gm)
    prefill_edges = propagate_specs(
        prefill_gm, strategy, weight_residency=weight_residency)
    decode_edges = propagate_specs(
        decode_gm, strategy, weight_residency=weight_residency)
    # 融合标注要看传播出来的重分布边，所以放在 `propagate_specs` 之后。
    for gm in (prefill_gm, decode_gm):
        fuse_rms_norms(gm)

    # 门控 silu 折进 linear，A 路编译内核按 activation 参数算。必须放在
    # 切分传播之后：部分和的 gate 投影（行切）经 silu 会直接报错，传播
    # 通过说明这里的 linear 输出都不是部分和。
    fuse_linear_activation(prefill_gm, prefill_edges)
    fuse_linear_activation(decode_gm, decode_edges)
    return prefill_gm, decode_gm, prefill_edges, decode_edges


def _llama2_kv_specs(cfg, strategy, prefill_gm, decode_gm, *, max_seq,
                     kv_dtype_bytes, kv_slot_tokens, moe_execution, hardware,
                     force_compile=False):
    """推导 KV 规格、收集节点并估算内核 MRAM 占用。"""
    # Qwen3 显式声明 head_dim 且可以不等于 hidden/heads；未声明的架构（Llama、
    # Qwen2）才按老口径推导。
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    kv_specs = kv_specs_from_strategy(
        prefill_gm,
        strategy,
        num_layers=cfg.num_hidden_layers,
        num_kv_heads=cfg.num_key_value_heads,
        num_q_heads=cfg.num_attention_heads,
        head_dim=head_dim,
        max_seq=max_seq,
        dtype_bytes=kv_dtype_bytes,
        kv_slot_tokens=kv_slot_tokens,
    )

    prefill_nodes = list(prefill_gm.graph.nodes)
    decode_nodes = list(decode_gm.graph.nodes)
    # exact_dispatch：每张导出图各分析一次 MoE 拓扑，内存规划按它预留
    # 路由/紧凑/累加缓冲。
    moe_topo_prefill: dict = {}
    moe_topo_decode: dict = {}
    if moe_execution:
        from graph.moe_exact import moe_exact_topology
        moe_topo_prefill = moe_exact_topology(prefill_nodes)
        moe_topo_decode = moe_exact_topology(decode_nodes)
    # 内核 tile 占的是与三区同一块 MRAM，所以容量判据要把两者相加。那份占用只有
    # 算子编译器知道（它定分块），这里问它回传；工具链不在位时退回 0，判据只看
    # 三区，与改动前逐字节等价。
    kernel_mram = peak_kernel_mram_bytes(
        prefill_nodes + decode_nodes, hardware=hardware,
        force_compile=force_compile)
    return (kv_specs, prefill_nodes, decode_nodes,
            moe_topo_prefill, moe_topo_decode, kernel_mram)


def _llama2_fit_capacity(
    strategy, kv_specs, hw, hardware, *,
    prefill_nodes, decode_nodes, max_seq, kv_slot_tokens, num_request_slots,
    batch_size, kv_pool_slots, num_parallel_slots, block_table_slots,
    act_pool_slots, moe_topo_prefill, moe_topo_decode, kernel_mram,
    request_kv_tokens=None,
) -> _Llama2Capacity:
    """自动定容：窗口池深、KV 槽池、块表窗口与内存计划的统一求解。"""
    blocks_per_request = -(-max_seq // kv_slot_tokens)
    auto_block_table = block_table_slots is None
    # 激活区/块表按窗口池深规划地址，运行期并发宽度另行取值。
    if act_pool_slots is not None:
        window_pool = act_pool_slots
    else:
        env_pool = os.environ.get("PIM_ACT_POOL_SLOTS")
        window_pool = int(env_pool) if env_pool else 8
    auto_pool = act_pool_slots is None
    # 可选并发参数只有 None 表示缺省：显式值的类型与下界已在入口统一校验
    # （`or` 默认会把非法零值静默改写成编译默认，sidecar 随之外流）。
    if num_parallel_slots is None:
        num_parallel_slots = min(4, window_pool, num_request_slots)
    else:
        num_parallel_slots = min(num_parallel_slots, window_pool,
                                 num_request_slots)
    if auto_block_table:
        block_table_slots = window_pool
    if block_table_slots < window_pool:
        raise ValueError(
            f"block_table_slots={block_table_slots} 小于并行窗口数 {window_pool}")

    def _plan(nodes, pool_slots, bt_slots, moe_topo_p=None):
        return {
            dpu_id: plan_dpu(dpu_id, nodes, decode_nodes, kv_specs, hw,
                             kernel_mram_bytes=kernel_mram,
                             kv_pool_slots=pool_slots,
                             act_slots=1,
                             block_table_slots=bt_slots,
                             request_kv_tokens=request_kv_tokens,
                             moe_prefill_topology=moe_topo_p,
                             moe_decode_topology=moe_topo_decode)
            for dpu_id in strategy.dpu_ids
        }

    def _max_slots(plans):
        return fit_pool_slots(
            plans, kv_specs, hw, kernel_mram_bytes=kernel_mram,
            act_slots=window_pool, block_table_slots=block_table_slots)

    # 自动定容：先用最小槽池探一次几何，再按剩余 MRAM 收窗口数、定槽数。
    # 槽池与窗口都不改变权重占用，所以探测得到的蓝图就能反推容量。
    # 容量由窗口池深决定（宽度不占额外激活区），只收池深。
    if kv_pool_slots is None or auto_pool:
        probe = _plan(prefill_nodes, blocks_per_request, block_table_slots,
                      moe_topo_prefill)
        if auto_pool:
            while window_pool > 1 and _max_slots(probe) < blocks_per_request:
                window_pool -= 1
                if auto_block_table:
                    block_table_slots = window_pool
            num_parallel_slots = min(num_parallel_slots, window_pool)
        if kv_pool_slots is None:
            # vLLM 的块池永久留一块当 null 块，槽池比满并发容量多留一块。
            request_capacity = num_request_slots * blocks_per_request + 1
            fit_slots = _max_slots(probe)
            kv_pool_slots = min(request_capacity, fit_slots)
            if request_capacity > fit_slots:
                # 封顶不再是静默的：并发拉满时会有请求装不下 KV，必须在编译期喊出来。
                warnings.warn(
                    f"KV 池自动定容封顶：请求槽 {num_request_slots} 个需 KV 池 "
                    f"{request_capacity} 槽，按 MRAM 预算 {hw.mram_bytes} 字节"
                    f"（已含权重/块表/激活窗口占用）只能放 {kv_pool_slots} 槽；"
                    f"并发拉满时部分请求装不下，调大 PIM_MRAM_BYTES、"
                    f"调小 num_request_slots 或 max_seq")
            if kv_pool_slots <= blocks_per_request:
                raise ValueError(
                    f"MRAM 装不下一个满长请求：需要 {blocks_per_request} 个 KV 槽"
                    f"再加一块空位，按当前权重、块表 ×{block_table_slots}、激活窗口 "
                    f"×{window_pool} 只能放 {kv_pool_slots} 个；"
                    f"调小 max_model_len、num_request_slots 或 PIM_MRAM_BYTES 不够"
                    f"时调大 PIM_MRAM_BYTES")

    # 静态 B 几何的统一不变量：合并执行占 B 份块表窗口，B 不得超过容量规划
    # 完成后的激活窗口池、块表窗口数与声明并行窗口上限——自动收缩收小了
    # 窗口池/并行上限后同样要复查，显式配置矛盾在这里指名失败。
    if batch_size > min(window_pool, block_table_slots, num_parallel_slots):
        raise ValueError(
            f"batch_size={batch_size} 超过并发窗口上限：激活窗口池 "
            f"{window_pool}、块表窗口 {block_table_slots}、num_parallel_slots "
            f"{num_parallel_slots}（按 min(num_parallel_slots, 窗口池, 请求槽 "
            f"{num_request_slots}) 收敛）。合并执行越限会破坏跨仓并发契约，"
            "请调大 num_parallel_slots/act_pool_slots 或调小 batch_size")

    mem_plans = _plan(prefill_nodes, kv_pool_slots, block_table_slots,
                      moe_topo_prefill)
    act_stride = fit_activation_windows(mem_plans, window_pool, hw, kernel_mram)

    bt_bytes = {spec.block_table_bytes for spec in kv_specs.values()}
    if len(bt_bytes) != 1:
        raise ValueError(f"各 DPU 的块表字节数必须一致，got {sorted(bt_bytes)}")
    block_table_bytes = bt_bytes.pop()

    pool_slots = {spec.pool_slots for spec in kv_specs.values()}
    if pool_slots != {kv_pool_slots}:
        raise ValueError(
            f"各 DPU 的物理槽数 {pool_slots} 与 kv_pool_slots={kv_pool_slots} 不一致")
    return _Llama2Capacity(
        window_pool=window_pool, num_parallel_slots=num_parallel_slots,
        block_table_slots=block_table_slots, kv_pool_slots=kv_pool_slots,
        mem_plans=mem_plans, act_stride=act_stride,
        block_table_bytes=block_table_bytes)


def _llama2_exec_plans(dtype, kv_specs, mem_plans, hardware, *,
                       prefill_gm, decode_gm, prefill_nodes, decode_nodes,
                       prefill_edges, decode_edges, moe_execution):
    """构建 prefill/decode 两份执行计划（含设备侧 sdpa 的 KV 信息）。"""
    np_dtype = np.dtype(np.float16 if dtype == torch.float16 else np.float32)

    # 注意力不再是主机回调：那段计算搬进了设备内核
    # （`runtime.kernels.sdpa_kernel`）。它要读的设备侧 KV 区域编译期才知道，
    # 所以在这里算好、烘进命令 payload——三种策略连着编译时用模块级全局
    # 会互相覆盖，前面那些 plan 再执行就用错了别人的 KV 规格。
    from runtime.kernels import sdpa_kv_info

    def sdpa_info_for(gm: GraphModule):
        layer_of_node = sdpa_layer_map(gm)

        def sdpa_info_of(node):
            if "scaled_dot_product_attention" not in str(node.target):
                return None
            return sdpa_kv_info(node, kv_specs, layer_of_node, np_dtype)

        return sdpa_info_of

    prefill_entries = {e.edge_id: e for e in build_comm_plan(
        prefill_edges, _shape_exprs_of(prefill_gm))}
    pending: dict = {}
    for plan in mem_plans.values():
        pending.update(plan.pending_readers_prefill)
    prefill = build_execution_plan(
        prefill_nodes, prefill_gm, prefill_entries, pending,
        hardware=hardware, sdpa_info_of=sdpa_info_for(prefill_gm),
        moe_execution=moe_execution,
        moe_buffers=({d: p.moe_prefill for d, p in mem_plans.items()}
                     if moe_execution else None),
    )

    decode_entries = {e.edge_id: e for e in build_comm_plan(
        decode_edges, _shape_exprs_of(decode_gm))}
    pending_decode: dict = {}
    for plan in mem_plans.values():
        pending_decode.update(plan.pending_readers_decode)
    decode = build_execution_plan(
        decode_nodes, decode_gm, decode_entries, pending_decode,
        hardware=hardware, sdpa_info_of=sdpa_info_for(decode_gm),
        moe_execution=moe_execution,
        moe_buffers=({d: p.moe_decode for d, p in mem_plans.items()}
                     if moe_execution else None),
    )
    return prefill, decode


def _llama2_window_templates(mem_plans, prefill, decode, *, act_stride,
                             block_table_bytes, window_pool):
    """把窗口 0 计划存成模板，其余窗口由执行器运行期物化。"""
    act_base_by_dpu = {dpu_id: plan.act_base for dpu_id, plan in mem_plans.items()}
    prefill_window_template = build_window_template(
        prefill.plan,
        act_base_by_dpu=act_base_by_dpu, act_stride=act_stride,
        bt_stride=block_table_bytes, pool=window_pool)
    decode_window_template = build_window_template(
        decode.plan, act_base_by_dpu=act_base_by_dpu,
        act_stride=act_stride, bt_stride=block_table_bytes,
        pool=window_pool)
    return prefill_window_template, decode_window_template


def compile_llama2(
    model: torch.nn.Module,
    strategy: ShardStrategy,
    *,
    prefill_seq_len: int,
    max_seq: int,
    hw: HwBudget,
    hardware: PIMHardwareConfig,
    kv_dtype_bytes: int = 2,
    dtype: torch.dtype = torch.float16,
    force_compile: bool = False,
    request_kv_tokens: tuple[int, ...] | None = None,
    per_slot_prefill: bool = False,
    weight_residency: WeightResidency | None = None,
    num_request_slots: int = 1,
    batch_size: int = 1,
    kv_slot_tokens: int = 16,
    kv_pool_slots: int | None = None,
    num_parallel_slots: int | None = None,
    block_table_slots: int | None = None,
    graph_tiling: bool | None = None,
    moe_execution: str | None = None,
    act_pool_slots: int | None = None,
) -> CompiledModel:
    """编译动态 B 的 decode 图与单张符号 T 的 prefill 图。

    `batch_size` 是资源包络 B_max。B>1 时 decode 在 1..B_max 内按真实请求数
    绑定；prefill 仍由 `_exec_group_batched` 按 [B_max, T_max] 包络执行，
    不足 B_max 行补影子。B=1 保持单请求动态 T 的 prefill 与静态 decode。
    `prefill_seq_len` 是 prefill 编译包络 T_max。
    `num_request_slots` 只做 host 侧并发上限记账；设备侧激活区与块表按窗口
    池深规划（`act_pool_slots`，默认 8，`PIM_ACT_POOL_SLOTS` 可覆盖，MRAM
    放不下自动收缩），编译产物只留窗口 0 模板，其余窗口运行期物化
    （runtime/materialize.py）；并发宽度默认 min(4, 池深, num_request_slots)。
    物理槽池仍是全局一份（`kv_pool_slots`），为空时按 MRAM 剩余空间自动定容
    （上限是 `num_request_slots` 个满长请求的块数再加一块）。
    `graph_tiling` 控制图级分块：缺省按架构定（MoE 关闭，其余打开），
    显式 True/False 可覆盖；`PIM_DISABLE_TILE=1` 也走关闭。

    `moe_execution` 是 MoE 的执行语义，只支持 `exact_dispatch`（缺省即它，
    非 MoE 模型必须为空）。这一份值随 CompiledModel 交给放置导出与仿真配置，
    主链各入口不再各自读环境变量或写死。
    """
    cfg = model.config
    # 并发参数的统一类型边界（round07 问题 3）：全部并发参数必须是非布尔
    # 正整数（None 表示缺省），浮点/布尔/数字串在编译入口拒绝；Integral
    # 整型校验后立即规范化为内置 int（round08 问题 2），后续计算、
    # CompiledModel 与 sidecar 落盘只消费规范值。序列参数（round12 问题 2）
    # 与并发参数走同一原语：max_seq/prefill_seq_len 也会随 KV specs 与
    # 并发块进 JSON，且 np.int64 的 prefill_seq_len 还会让 torch.export
    # 在 sympy 处提前炸出难定位的错误。
    num_request_slots = _require_positive_int(
        "num_request_slots", num_request_slots)
    batch_size = _require_positive_int("batch_size", batch_size)
    kv_slot_tokens = _require_positive_int("kv_slot_tokens", kv_slot_tokens)
    kv_pool_slots = _normalize_positive_int(
        "kv_pool_slots", kv_pool_slots)
    num_parallel_slots = _normalize_positive_int(
        "num_parallel_slots", num_parallel_slots)
    block_table_slots = _normalize_positive_int(
        "block_table_slots", block_table_slots)
    act_pool_slots = _normalize_positive_int(
        "act_pool_slots", act_pool_slots)
    prefill_seq_len = _require_positive_int(
        "prefill_seq_len", prefill_seq_len)
    max_seq = _require_positive_int("max_seq", max_seq)
    # prefill 前向包络必须落在 KV 序列包络内（round13 问题 2）：块表按
    # max_seq 派生，超长前向要到执行期写块表才失败——与 vLLM worker 的
    # 同一契约，在图导出与 KV 规划前拒绝。
    if prefill_seq_len > max_seq:
        raise ValueError(
            f"prefill_seq_len={prefill_seq_len} 超过 max_seq={max_seq}："
            "prefill 前向包络必须落在 KV 序列包络内，请调大 max_seq 或"
            "调小 prefill_seq_len。")
    # 容量与对齐是同一份契约：HwBudget 决定三区偏移，PIMHardwareConfig 决定
    # 算子编译的 DMA 对齐，两者不一致时 sidecar 自报与真实 MLIR 会各说一套。
    if hw.align != hardware.dma_align:
        raise ValueError(
            f"HwBudget.align={hw.align} 与 PIMHardwareConfig.dma_align="
            f"{hardware.dma_align} 不一致：容量契约的对齐只有一个值，"
            "请用 memory.mem_planner.default_site_capacity() 派生。")
    moe_execution = resolve_moe_execution(cfg, moe_execution)
    do_tiling = graph_tiling_enabled(cfg, graph_tiling)
    # 不支持组合在编译入口指名拒绝：分块会把 router linear 拆碎，exact 的
    # 图分析只能报「找不到 router」，误导排障。
    if moe_execution and do_tiling:
        raise ValueError(
            "MoE（exact_dispatch）与 graph_tiling=True 是不支持组合（分块会把 "
            "router linear 拆碎）。请改 graph_tiling=False。")
    prefill_gm, decode_gm, prefill_edges, decode_edges = _llama2_export_graphs(
        model, strategy, seq_len=prefill_seq_len, batch_size=batch_size,
        dtype=dtype, hardware=hardware, do_tiling=do_tiling,
        weight_residency=weight_residency)
    (kv_specs, prefill_nodes, decode_nodes,
     moe_topo_prefill, moe_topo_decode, kernel_mram) = _llama2_kv_specs(
        cfg, strategy, prefill_gm, decode_gm, max_seq=max_seq,
        kv_dtype_bytes=kv_dtype_bytes, kv_slot_tokens=kv_slot_tokens,
        moe_execution=moe_execution, hardware=hardware,
        force_compile=force_compile)
    cap = _llama2_fit_capacity(
        strategy, kv_specs, hw, hardware, prefill_nodes=prefill_nodes,
        decode_nodes=decode_nodes,
        max_seq=max_seq, kv_slot_tokens=kv_slot_tokens,
        num_request_slots=num_request_slots, batch_size=batch_size,
        kv_pool_slots=kv_pool_slots, num_parallel_slots=num_parallel_slots,
        block_table_slots=block_table_slots, act_pool_slots=act_pool_slots,
        moe_topo_prefill=moe_topo_prefill, moe_topo_decode=moe_topo_decode,
        kernel_mram=kernel_mram, request_kv_tokens=request_kv_tokens)
    window_pool = cap.window_pool
    num_parallel_slots = cap.num_parallel_slots
    block_table_slots = cap.block_table_slots
    kv_pool_slots = cap.kv_pool_slots
    mem_plans = cap.mem_plans
    act_stride = cap.act_stride
    block_table_bytes = cap.block_table_bytes
    # `plan_dpu` 收的是节点列表、手里没有 gm，所以阶段标记落在这里 ——
    # 所有图的 mram_offset 都已回填。
    mark_stage(prefill_gm, STAGE_PLANNED)
    mark_stage(decode_gm, STAGE_PLANNED)
    prefill, decode = _llama2_exec_plans(
        dtype, kv_specs, mem_plans, hardware, prefill_gm=prefill_gm,
        decode_gm=decode_gm, prefill_nodes=prefill_nodes,
        decode_nodes=decode_nodes, prefill_edges=prefill_edges,
        decode_edges=decode_edges, moe_execution=moe_execution)
    prefill_window_template, decode_window_template = _llama2_window_templates(
        mem_plans, prefill, decode, act_stride=act_stride,
        block_table_bytes=block_table_bytes, window_pool=window_pool)

    return CompiledModel(
        strategy=strategy,
        prefill_gm=prefill_gm,
        decode_gm=decode_gm,
        prefill_edges=prefill_edges,
        decode_edges=decode_edges,
        kv_specs=kv_specs,
        mem_plans=mem_plans,
        prefill=prefill,
        decode=decode,
        hw=hw,
        hardware=hardware,
        num_request_slots=num_request_slots,
        kv_slot_tokens=kv_slot_tokens,
        kv_pool_slots=kv_pool_slots,
        prefill_seq_len=prefill_seq_len,
        batch_size=batch_size,
        decode_dynamic_batch=batch_size > 1,
        num_parallel_slots=num_parallel_slots,
        act_pool_slots=window_pool,
        act_stride=act_stride,
        block_table_bytes=block_table_bytes,
        moe_execution=moe_execution,
        prefill_window_template=prefill_window_template,
        decode_window_template=decode_window_template,
    )


def write_weight_shards(gm: GraphModule, mem_plans: dict[int, DPUPlan], backend,
                        *, dpu_id_offset: int = 0) -> None:
    """按内存蓝图将权重的本地分片写入各 DPU 的 MRAM。

    `dpu_id_offset` 把写入目标平移到副本 g 的物理块（g×num_dpus）——
    mem_plans 键仍是副本 0 的基数（spec 查询按基数），缺省 0 即原行为。

    按部署常驻位宽规划出来的权重区放的是压缩后的字节，数值类型的完整分片
    写进去会越界压到 KV 区，所以这类蓝图只供仿真评估，到这里直接拒绝。
    """
    by_target = {n.target: n for n in gm.graph.nodes if n.op == "get_attr"}
    for dpu_id, plan in mem_plans.items():
        for name, off in plan.weight.items():
            node = by_target[name]
            spec = node.meta[SPEC_META_KEY]
            if spec.residency_bits is not None:
                raise ValueError(
                    f"权重 {name} 按部署位宽 {spec.residency_bits} 常驻，权重区放不下"
                    "数值类型的完整分片；压缩常驻的蓝图只用于仿真评估，不能由主机编排器执行")
            detail = spec.shard_map[dpu_id]
            obj = gm
            for part in name.split("."):
                obj = getattr(obj, part)
            obj = obj.detach()
            if detail.shard_dim == 0:
                local = obj[detail.start_idx : detail.end_idx].numpy()
            elif detail.shard_dim == 1:
                local = obj[:, detail.start_idx : detail.end_idx].numpy()
            else:
                local = obj.numpy()
            backend.write_local(dpu_id + dpu_id_offset, off,
                                np.ascontiguousarray(local))


def load_weights(compiled: CompiledModel, backend) -> None:
    """`write_weight_shards` 的 `CompiledModel` 入口（权重区 offset 两图共用）。

    DP 副本（R21-02b）：每个副本的物理块各写一份权重（权重复制 ×G）；
    replicas=1 时单副本即原行为。"""
    num_dpus = compiled.strategy.num_dpus
    for replica in range(compiled.strategy.replicas):
        write_weight_shards(compiled.prefill_gm, compiled.mem_plans, backend,
                            dpu_id_offset=replica * num_dpus)
