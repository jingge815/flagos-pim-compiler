#!/usr/bin/env python3
"""按流水深度与并发数核算单颗 SMPU 的常驻容量，输出 markdown 表。

原理（方案第三章容量门禁）：图编译后取每台 DPU 的内存蓝图，权重区、
内核 tile、KV 与激活相加对 8 GB 门禁核验，取最紧的一台 DPU 报数。
`--residency` 打开时权重按部署常驻位宽折算（transformer 线性层 4 位、
lm_head 与词嵌入 8 位，取自厂商 GS 输出）；容量不过时编译器直接抛错，
表中记为不可行并保留报错原文。

用法（主仓根目录、已激活环境）：
    python scripts/phase_capacity_table.py --pp 32 16 8 4 2 1 --batch 64 \
        --residency --out test-results/ceva-phase-bench/capacity_w4.md
    python scripts/phase_capacity_table.py --model qwen3-32b --pp 64 32 16 8 \
        --batch 64 --residency --out test-results/ceva-phase-bench-qwen3-32b/capacity_w4.md
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts.dtypes import WeightResidency  # noqa: E402
from contracts.hardware_profile import load_profile  # noqa: E402
from contracts.op_contract import PimOptimizations  # noqa: E402
from genesim_bridge.paths import MODEL_NAMES, model_dir_of  # noqa: E402
from genesim_bridge.placement_export import validate_tensor_pu_capacity  # noqa: E402
from graph.strategy import llama_strategy, stage_count_problem  # noqa: E402
from memory.mem_planner import tensor_pu_usage  # noqa: E402
from quant.calibration import kv_scales_for_deployment  # noqa: E402
from runtime.compile import compile_llama2  # noqa: E402

GB = 10**9


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=list(MODEL_NAMES), default="llama2-7b")
    ap.add_argument("--pp", type=int, nargs="+", default=None,
                    help="纯流水档：DPU 数=流水级数；与 --num-dpus/--num-stages 二选一")
    ap.add_argument("--num-dpus", type=int, default=None,
                    help="混合并行 DPU 数；与 --num-stages 配合")
    ap.add_argument("--num-stages", type=int, nargs="+", default=None,
                    help="混合并行流水级数")
    ap.add_argument("--batch", type=int, default=64, help="并发请求数")
    ap.add_argument("--seq", type=int, default=128, help="每请求输入长度")
    ap.add_argument("--out-len", type=int, default=64, help="每请求输出长度")
    ap.add_argument("--pad", type=int, default=0,
                    help="prefill 补齐后的执行长度；厂商图按补齐行数执行，补齐位置也占 KV 槽")
    ap.add_argument("--profile", default="contracts/profiles/ceva_64core_4e.json")
    ap.add_argument("--residency", action="store_true", help="按部署常驻位宽折算权重")
    ap.add_argument("--num-tasklets", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    # 段数就是设备数（每段一台 DPU）：先要求正整数，再去读模型、装载权重。
    if args.pp:
        for pp in args.pp:
            problem = stage_count_problem("--pp", pp)
            if problem:
                ap.error(problem)

    import torch
    from runtime.compile import load_causal_lm

    torch.set_grad_enabled(False)
    model_dir = model_dir_of(args.model)
    cfg = json.loads((model_dir / "config.json").read_text())
    model = load_causal_lm(model_dir)
    profile = load_profile(args.profile)
    # KV 峰值：prefill 按补齐后的行数落 KV，最后一个生成 token 的 KV 不落盘，
    # 每请求 max(S, pad)+O-1 个位置；max_seq 取同一上界。
    prefill_rows = max(args.seq, args.pad)
    kv_tokens = prefill_rows + args.out_len - 1
    residency = WeightResidency() if args.residency else None
    if args.pp:
        if args.num_dpus is not None or args.num_stages is not None:
            ap.error("--pp 与 --num-dpus/--num-stages 只能二选一")
        cases = [(f"pp{pp}", pp, pp) for pp in args.pp]
    else:
        if args.num_dpus is None:
            ap.error("--pp 或 --num-dpus 至少给一个")
        stages = args.num_stages or [args.num_dpus]
        cases = []
        for stage in stages:
            if args.num_dpus % stage:
                ap.error(f"--num-dpus={args.num_dpus} 不能被 "
                         f"--num-stages={stage} 整除")
            cases.append((f"tp{args.num_dpus // stage}_pp{stage}",
                          args.num_dpus, stage))

    lines = ["| 流水形态 | 每SMPU层数 | 权重 (GB) | 内核tile (GB) | "
             f"KV({profile.kv_bits}位)与激活 (GB) | "
             f"B={args.batch} 合计 (GB) | 8 GB门禁 |", "|---|---|---|---|---|---|---|"]
    for label, num_dpus, num_stages in cases:
        strategy = llama_strategy(
            num_dpus, num_stages=num_stages,
            num_heads=cfg["num_attention_heads"],
            num_kv_heads=cfg["num_key_value_heads"],
            intermediate_size=cfg["intermediate_size"],
            vocab_size=cfg["vocab_size"], num_layers=cfg["num_hidden_layers"])
        hardware = profile.to_pim_hardware_config(
            num_dpus, args.num_tasklets, optimizations=PimOptimizations())
        try:
            compiled = compile_llama2(
                model, strategy, prefill_seq_len=args.seq,
                max_seq=prefill_rows + args.out_len, hw=profile.to_hw_budget(),
                hardware=hardware, request_kv_tokens=(kv_tokens,) * args.batch,
                weight_residency=residency,
                kv_dtype_bytes=profile.kv_bits // 8,
                kv_scales=kv_scales_for_deployment(
                    model, model_dir, profile.kv_bits))
            # 与调优泳道同一道门禁：按逐张量台账核验每个 TensorPU 的常驻。
            validate_tensor_pu_capacity(
                profile, compiled, concurrency=args.batch)
        except ValueError as exc:
            print(f"{label}: 不可行（{exc}）", file=sys.stderr)
            # 两道门禁的报错原文都带字节数：规划阶段的「peak=…（权重…+KV…+激活…+内核 tile…）」
            # 与逐张量台账的「常驻…（模型…+请求…）」，能解析就把分项写进表，不能就留空。
            text = str(exc)
            plan_hit = re.search(
                r"peak=(\d+)（权重 (\d+) \+ KV (\d+) \+ 激活 (\d+) \+ 内核 tile (\d+)）", text)
            tensor_hit = re.search(r"常驻 (\d+) B（模型 (\d+) \+ 请求 (\d+)）", text)
            layers = cfg["num_hidden_layers"] // num_stages
            if plan_hit:
                peak, weights, kv, act, tile = (int(g) for g in plan_hit.groups())
                cells = (weights, tile, kv + act, peak)
            elif tensor_hit:
                total, model_bytes, request_bytes = (int(g) for g in tensor_hit.groups())
                weights = max(plan.kv_base for plan in compiled.mem_plans.values())
                cells = (weights, model_bytes - weights, request_bytes, total)
            else:
                cells = None
            if cells is None:
                lines.append(f"| {label} | {layers} | - | - | - | - | 不可行 |")
            else:
                lines.append(f"| {label} | {layers} | "
                             + " | ".join(f"{v / GB:.3f}" for v in cells)
                             + " | 不可行 |")
            continue
        worst = None
        for plan in compiled.mem_plans.values():
            for stats in tensor_pu_usage(
                    plan.resident_allocations, profile.tensors_per_cluster,
                    concurrency=args.batch).values():
                if worst is None or stats["total_bytes"] > worst[0]["total_bytes"]:
                    worst = (stats, plan)
        stats, plan = worst
        lines.append(
            f"| {label} | {cfg['num_hidden_layers'] // num_stages} | "
            f"{plan.kv_base / GB:.3f} | {plan.kernel_mram_bytes / GB:.3f} | "
            f"{stats['request_bytes'] / GB:.3f} | "
            f"{stats['total_bytes'] / GB:.3f} | 通过 |")
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
