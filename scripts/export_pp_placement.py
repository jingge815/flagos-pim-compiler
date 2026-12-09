#!/usr/bin/env python3
"""把流水切分策略的 GEMM 放置结果导出成 GeneSim 可读的 sidecar。

链路：模型权重（注册表加载器）+ ShardStrategy
        → compile_llama2（图编译，给每个权重标注 PIMTensorSpec）
        → export_placement_to_genesim（读 shard_map，写 device_hint 和 dpu_id）

用法（先 source paths.json 里的 pytorch_env_script）：

    python scripts/export_pp_placement.py --num-stages 8

    # Qwen3-MoE：模型类型、加载器、切分宽度与产物名都从架构注册表派生
    python scripts/export_pp_placement.py --model-dir <30B 目录> --num-stages 2

产物默认写到 GeneSim 的 models/ 目录，文件名带模型前缀与策略名，便于并存：

    models/<artifact>_<策略名>_placed.ir
    models/<artifact>_<策略名>_placement.json   ← 填进 GeneSim 配置的就是这个

注意：sidecar 只表达“哪个 GEMM 在哪台 DPU”。算子成本仍由
`refine_ir_with_flagtree.py` 按单卡全局形状测量，不反映切分后的本地形状，
也不包含跨段通信开销——详见 docs/ 里的遗留问题说明。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.architectures import architecture_of
from contracts.partition_plan import PartitionPlan
from genesim_bridge.paths import genesim_models_dir, llama2_7b_model_dir
from genesim_bridge.placement_export import (
    count_sidecar_classes,
    export_placement_for_strategy,
)
from graph.strategy import (
    format_strategy,
    llama_strategy,
    strategy_from_partition_plan,
)
from graph.fuse_pim import fuse_for_pim
from memory.mem_planner import default_site_capacity
from runtime.compile import compile_llama2

# 档位解析与 run_full_pipeline 共用一份实现：两个 CLI 的 --batch 口径单点定义。
from scripts.run_full_pipeline import parse_batch_list

# 缺省画像：CEVA 64 核 4e，与 GeneSim 的 conf/ceva_64core_4e.yaml 成对。
DEFAULT_PROFILE = Path(__file__).resolve().parent.parent / "contracts" / "profiles" / "ceva_64core_4e.json"
DEFAULT_NUM_TASKLETS = 4
PREFILL_SEQ_LEN = 16
MAX_SEQ = 64


def apply_profile_defaults(args: argparse.Namespace) -> HardwareProfile:
    """num-dpus/mram-bytes/sys-reserve-bytes 未显式给出时从画像推导。"""
    profile = load_profile(Path(args.profile))
    if args.num_dpus is None:
        args.num_dpus = profile.total_clusters
    if args.mram_bytes is None:
        args.mram_bytes = profile.cluster_memory_bytes
    if args.sys_reserve_bytes is None:
        args.sys_reserve_bytes = profile.sys_reserve_bytes
    return profile


def build_hw_budget(mram_bytes: int, sys_reserve_bytes: int) -> HwBudget:
    """按显式字节预算构造单台 DPU 的 MRAM 约束。"""
    if mram_bytes <= 0:
        raise SystemExit("--mram-bytes 必须为正")
    if sys_reserve_bytes < 0 or sys_reserve_bytes >= mram_bytes:
        raise SystemExit("--sys-reserve-bytes 必须非负且小于 --mram-bytes")
    return HwBudget(
        mram_bytes=mram_bytes,
        align=64,
        sys_reserve_bytes=sys_reserve_bytes,
    )


def _fuse_for_placement(gm):
    """保留旧的私有入口，内部仍走同一条融合路径。"""
    from graph.fuse_pim import fuse_for_pim

    return fuse_for_pim(gm)


def report_capacity(compiled, sidecar) -> None:
    """打印每台 DPU 的权重/KV/激活/内核 tile 所需与可用字节。

    容量判据已在编译期执行；这里把实际数字落到日志，48 层这类贴近预算的
    模型才有可核对的所需/可用证据，而不是只看"没报错"。
    """
    budget = compiled.hw.mram_bytes - compiled.hw.sys_reserve_bytes
    kernel = max(
        (int(entry.get("placed_mram_bytes", 0) or 0)
         for entry in (sidecar.get("operators") or {}).values()),
        default=0)
    print("\n每台 DPU 容量（权重 + KV + 激活 + 内核 tile / 可用）:")
    for dpu_id, plan in sorted(compiled.mem_plans.items()):
        weight = plan.kv_base
        kv = plan.act_base - plan.kv_base
        activation = plan.total - plan.act_base
        need = plan.total + kernel
        print(f"  dpu{dpu_id}: {weight} + {kv} + {activation} + {kernel} "
              f"= {need} / {budget} B")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--num-stages", type=int, default=None,
        help=(
            "流水段数：1=纯张量并行，num_dpus=纯流水，中间值为混合切分。"
            "与 --partition-plan 二选一。"
        ),
    )
    parser.add_argument(
        "--batch", type=parse_batch_list, default=(1,),
        help=(
            "batch 扫参档列表（逗号分隔，如 1,4）：算子按相位逐档出产物，"
            "图按最大档编译。缺省单档 1。"
        ),
    )
    parser.add_argument(
        "--max-seq", type=int, default=None,
        help=(
            "KV 布局与容量表的最大序列长度。缺省沿用 64（经典单档路径）；"
            "扫参由 run_full_pipeline 按仿真 trace 的 seq_len+output_length "
            "传入，保证容量墙与真实序列同源。"
        ),
    )
    parser.add_argument(
        "--replicas", type=int, default=1,
        help=(
            "DP 副本数（R8 多 batch 并行）：每副本持有全部权重、KV/激活按"
            "副本划分，物理 DPU 总数 = num_dpus × replicas；缺省 1 等价现状。"
        ),
    )
    parser.add_argument(
        "--kv-head-pin", action="store_true",
        help=(
            "执行侧 KV head 分片：KV 读取算子按 head 归属钉到持有该 head 的"
            "DPU（缺省整段首 DPU 钉扎，B=1 执行放置不变）。"
        ),
    )
    parser.add_argument(
        "--per-slot-prefill", action="store_true",
        help=(
            "执行策略作为编译输入（R25-03）：额外导出 [1,S] 逐槽图并构建 "
            "B 份槽位平移 prefill 计划，sidecar 记录策略声明；服务 "
            "pipeline_overlap/weight_reuse 关的逐槽执行策略。缺省合批。"
        ),
    )
    parser.add_argument(
        "--partition-plan", default=None,
        help=(
            "GeneSim 给定的切分方案（scripts/export_partition_plan.py 的产物）。"
            "给了它就由方案决定段数和 DPU 数，不再看 --num-stages/--num-dpus。"
        ),
    )
    parser.add_argument(
        "--num-dpus", type=int, default=None,
        help="逻辑 DPU 数；缺省取画像的设备数 × 每设备簇数（CEVA 64 核 = 64）。",
    )
    parser.add_argument(
        "--num-tasklets", type=int, default=DEFAULT_NUM_TASKLETS,
        help=(
            "每台 DPU 的 tasklet 数；缺省 4 保持现行为。CEVA 语境的物理锚"
            "（引擎权重共享数/QMAN 组）未确认，锚定前不要改缺省。"
        ),
    )
    parser.add_argument(
        "--profile", default=str(DEFAULT_PROFILE),
        help="硬件画像 JSON；num-dpus/mram-bytes/sys-reserve-bytes 缺省从它推导。",
    )
    parser.add_argument(
        "--num-request-slots", type=int, default=1,
        help=(
            "编译期请求槽数（KV 池与并发宽度的规划输入）。随 sidecar 并发块"
            "交给 GeneSim 核对，编译并发与仿真并发不再各说各话。"
        ),
    )
    parser.add_argument(
        "--act-pool-slots", type=int, default=None,
        help="激活窗口池深；缺省按 MRAM 预算自动定容（封顶会告警）。",
    )
    parser.add_argument(
        "--num-parallel-slots", type=int, default=None,
        help="并行窗口数上限；缺省 min(4, 池深, 请求槽数)。",
    )
    parser.add_argument(
        "--batch-size", type=int, default=1,
        help=(
            "静态编译的 batch 维字面值：这份产物的张量合并能力，随 sidecar"
            " 并发块交给 GeneSim 封顶 microbatch 合并宽度。"
        ),
    )
    parser.add_argument(
        "--model-dir", default=None,
        help="模型目录（读 config.json 定架构），默认取 paths 里的 llama2_7b",
    )
    parser.add_argument(
        "--ir", default=None,
        help="输入 GeneSim 图骨架，默认取 <genesim>/models/<artifact>.ir",
    )
    parser.add_argument(
        "--out-dir", default=None,
        help="产物目录，默认取 <genesim>/models",
    )
    parser.add_argument(
        "--mram-bytes", type=int, default=None,
        help="单台 DPU 的 MRAM 字节预算；缺省取画像的 cluster_memory_bytes。",
    )
    parser.add_argument(
        "--sys-reserve-bytes", type=int, default=None,
        help="系统预留字节数（内核、栈、workspace）；缺省取画像的 sys_reserve_bytes。",
    )
    parser.add_argument(
        "--measure-kernel-tiles", action="store_true",
        help=(
            "对每种本地分片形状真跑一次算子编译，把 pim mlir 里选定的输出分块写进 "
            "sidecar 的 kernel_tile_n；GeneSim 用它替掉 conf 里的 tile_size 常量。"
            "需要 CUDA 和 FlagTree。"
        ),
    )
    parser.add_argument(
        "--emit-whole-graph", action="store_true",
        help=(
            "随 sidecar 产 prefill/decode 两份整图 pim mlir 与逐模板成本报告，"
            "路径登记进 sidecar 的 whole_graph 键。需要 --measure-kernel-tiles。"
        ),
    )
    args = parser.parse_args()
    if (args.num_stages is None) == (args.partition_plan is None):
        parser.error("必须给 --num-stages 或 --partition-plan，且只能给一个")
    if args.replicas <= 0:
        parser.error("--replicas 必须为正")
    return args


def concurrency_kwargs(args: argparse.Namespace) -> dict:
    """并发 CLI 旋钮 → compile_llama2 kwarg，默认值与编译签名逐项一致。"""
    return {
        "num_request_slots": args.num_request_slots,
        "act_pool_slots": args.act_pool_slots,
        "num_parallel_slots": args.num_parallel_slots,
        "batch_size": args.batch_size,
    }


def resolve_strategy(
    args: argparse.Namespace, arch, hf_config, ir_path: Path, model_dir: Path,
):
    """从命令行或 PartitionPlan 解析策略，再按架构约束统一校验。

    两条入口都走注册表的 `strategy_check`：专家数整除、KV 头、层数与专家
    宽度由同一份规则判定。非法方案在这里明确失败，合法方案不会被静默替换。
    """
    shard_kwargs = arch.widths(hf_config)
    plan: PartitionPlan | None = None
    if args.partition_plan:
        # GeneSim 给定切分方案：段数和 DPU 数由方案决定，命令行不再参与。
        plan = PartitionPlan.read(Path(args.partition_plan))
        # 方案是 GeneSim 从某份图骨架导出的，身份必须与本次导出用的骨架一致；
        # 不一致说明拿了别的模型的方案，切分会张冠李戴。没有 model_id 的旧
        # 方案（或旧 IR）退回按目录名的弱提示。
        ir_model_id = str(json.loads(ir_path.read_text()).get("model_id", ""))
        if plan.model_id and ir_model_id:
            if plan.model_id != ir_model_id:
                raise SystemExit(
                    f"方案标注的 model_id={plan.model_id!r} 与图骨架的 "
                    f"{ir_model_id!r} 不一致：方案不是这份 IR 的产物，请重新生成。")
        elif plan.model_id and plan.model_id not in str(model_dir):
            print(
                f"提示: 方案标注的 model_id={plan.model_id!r} 与本次加载的模型目录"
                f"（{model_dir}）看起来不一致，请确认没有张冠李戴。"
            )
        if args.replicas > 1 and args.replicas != plan.replicas:
            raise SystemExit(
                f"--replicas={args.replicas} 与方案声明的 replicas="
                f"{plan.replicas} 不一致；请重新生成方案或改用方案的副本数"
            )
        strategy = strategy_from_partition_plan(plan, **shard_kwargs)
        num_dpus = plan.num_dpus
        print(f"切分方案来自 {args.partition_plan}（source={plan.source or '未标注'}）")
    else:
        strategy = llama_strategy(
            args.num_dpus, num_stages=args.num_stages, replicas=args.replicas,
            **shard_kwargs,
        )
        num_dpus = args.num_dpus
    arch.check_strategy(hf_config, strategy)
    return strategy, num_dpus, plan


def export_compiled(compiled, strategy, *, artifact: str, ir_path: Path,
                    out_dir: Path, hw, hardware, plan=None,
                    measure_kernel_tiles=False,
                    emit_whole_graph=False) -> dict:
    """复用已编译产物做放置导出：CLI main 与整图单链的公共导出段。

    run_full_pipeline 的整图单链把 [A] 步进程内编译的产物直接传进来，
    不再起子进程重编一遍（编译产物不可跨进程序列化，复用只能进程内）。
    """
    if compiled.moe_execution:
        print(f"MoE 执行语义: {compiled.moe_execution}")
    fusion = _fuse_for_placement(compiled.prefill_gm)
    print(f"GeneSim 代价评估融合: {fusion}")

    out_ir = out_dir / f"{artifact}_{strategy.name}_placed.ir"
    sidecar_path = out_dir / f"{artifact}_{strategy.name}_placement.json"
    sidecar = export_placement_to_genesim(
        compiled.prefill_gm, ir_path, out_ir, sidecar_path,
        dtype="float16",
        hardware=hardware,
        measure_kernel_tiles=measure_kernel_tiles,
        # GeneSim 给了方案就把它的 Cluster 映射原样带进 sidecar，往返用同一份声明。
        dpu_to_cluster=plan.dpu_to_cluster if plan is not None else None,
        # 非 GEMM 算子按所在层钉到该层流水段的第一台 DPU。
        strategy=strategy,
        # KV 规格决定哪些算子读的是 KV 区，随 sidecar 传给 GeneSim 选每字节周期。
        kv_specs=compiled.kv_specs,
        # 执行语义由编译配置决定，随 sidecar 交给仿真侧独立核对。
        moe_execution=compiled.moe_execution or None,
        # 并发契约随 sidecar 跨仓：数值从编译结果提取，GeneSim 加载时核对。
        compiled=compiled,
        # 容量契约随 sidecar 回传，GeneSim 核对两侧是同一份预算。
        hw_budget=hw,
        emit_whole_graph=emit_whole_graph,
    )
    # 开关开启时逐槽主机计划必须真实生成（生产链证据，不是只写声明）。
    if args.per_slot_prefill:
        slots = max(args.batch)
        plans = result.compiled.per_slot_prefill if result.compiled else None
        if slots > 1 and (plans is None or len(plans) != slots):
            raise SystemExit(
                f"--per-slot-prefill 开启但没有生成 {slots} 份逐槽主机计划"
                f"（got {0 if plans is None else len(plans)}）：逐槽编译没有"
                "贯穿到 compile_llama2，产物不完整。")
        print(f"逐槽 prefill 主机计划: {0 if plans is None else len(plans)} 份"
              f"（slots={slots}）")
    out_ir = result.placed_ir
    sidecar_path = result.sidecar
    sidecar = json.loads(sidecar_path.read_text())

    # 按 stage 汇总，便于肉眼核对流水段和 DPU 的对应关系。一个 GEMM 可能切在多台
    # DPU 上（TP 宽度 > 1），每台参与的 DPU 都记一次，而不是只数代表 DPU。
    gemm_count, bpath_count, by_dpu = count_sidecar_classes(sidecar)
    report_capacity(compiled, sidecar)
    print(f"\n放置的 GEMM 算子数: {gemm_count}")
    print(f"带 pim mlir 的算子级节点数: {bpath_count}")
    print("每台 DPU 承担的 GEMM 分片数:")
    for dpu_id in sorted(by_dpu):
        print(f"  dpu{dpu_id}: {by_dpu[dpu_id]}")

    # 编译期容量表落进导出日志：逐档「容量占用」与墙位判定都以它为源。
    capacity = sidecar.get("capacity") or {}
    if capacity.get("table"):
        print(f"\n{capacity['table']}")
        if capacity.get("wall_batch") is not None:
            print(f"容量墙位（编译期折算）：B={capacity['wall_batch']} 起 KV+激活超预算")

    print(f"\n产物:\n  {out_ir}\n  {sidecar_path}")
    print(
        "\n消费这份产物请用主链 run_full_pipeline 产束后配置:\n"
        "  scheduler.product_bundle: <束目录（bundle.json 所在）>"
    )
    return sidecar


def main() -> None:
    args = parse_args()
    model_dir = Path(args.model_dir) if args.model_dir else llama2_7b_model_dir()
    model_type, arch = architecture_of(model_dir)
    models_dir = genesim_models_dir()
    ir_path = Path(args.ir) if args.ir else models_dir / f"{arch.artifact}.ir"
    out_dir = Path(args.out_dir) if args.out_dir else models_dir
    if not ir_path.is_file():
        raise SystemExit(
            f"找不到 GeneSim 图骨架 {ir_path}\n"
            "请先在 GeneSim 仓库跑 scripts/model_parser.py 生成 "
            f"{arch.artifact}.ir。"
        )

    torch.set_grad_enabled(False)
    model = arch.load(str(model_dir))
    hf_config = model.config
    print(f"模型 {model_dir}（model_type={model_type}）")

    strategy, num_dpus, plan = resolve_strategy(args, arch, hf_config, ir_path, model_dir)
    print(format_strategy(strategy, hf_config.num_hidden_layers))

    # 站点容量契约（8 DPU × 8 GiB）是唯一真源；容量与硬件配置从同一工厂派生。
    hw, hardware = default_site_capacity(
        num_dpus=num_dpus, num_tasklets=NUM_TASKLETS)
    compiled = compile_llama2(
        model, strategy, prefill_seq_len=PREFILL_SEQ_LEN, max_seq=MAX_SEQ,
        hw=hw, hardware=hardware, **concurrency_kwargs(args),
    )
    export_compiled(
        compiled, strategy, artifact=arch.artifact, ir_path=ir_path,
        out_dir=out_dir, hw=hw, hardware=hardware, plan=plan,
        measure_kernel_tiles=args.measure_kernel_tiles,
        emit_whole_graph=args.emit_whole_graph)


if __name__ == "__main__":
    main()
