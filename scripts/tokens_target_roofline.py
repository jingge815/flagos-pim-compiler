#!/usr/bin/env python3
"""百 tokens/s 聚合吞吐目标的 roofline 反推（需求 R4，设计 4.9）。

只读模型形状与扫描落盘数据做纯计算，输出 markdown 片段供报告引用：
- 每步必需字节 = 全模型权重一次读出 + 当前序列长度 KV 读出（FP16/INT8 两档）；
- 必需聚合带宽 = 每步字节 / 目标步长；最小核数按三层口径分别给出，三层
  各属不同带宽域（round06 问题4 分域订正）：每核有效供给（拟合值，含
  L2 命中的外部供给口径）、每核外部接口规格上限 512 BPC、核内带宽
  0.8 TB/s（Engine 内片上域基准，只对片上流量成立，不与外部接口口径
  互斥，也不是 DIMM 聚合）；
- 算力条件按每核 FP16 8K MAC×750MHz=12.288 TFLOPS、INT8 32K MAC=49.152 TOPS；
- 链路条件按 TP 归约每步字节 × 目标步频；
- 互证规则：反推结论必须落在扫描覆盖区间内，不外推。

用法：
    python scripts/tokens_target_roofline.py \
        --model-config <模型 config.json> \
        --profile contracts/profiles/ceva_64core_1e.json \
        --sweep-jsonl test-results/ceva-bench/sweep-bandwidth/sweep.jsonl \
        --out test-results/ceva-bench/roofline.md
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts.compile_slots import CompileSlots
from contracts.hardware_profile import load_profile
from scripts.aggregate_ceva_bench import sweep_row_evidence_problems

# 每核规格上限：架构规格外部 AXI 端到端 512 BPC @750 MHz。
SPEC_CAP_BPS = 512 * 750e6
# 核内带宽基准：Engine 内片上域 0.8 TB/s（固定硬件基准，只对片上流量
# 成立；Host 实测档三十多 GB/s 与外部接口 512 BPC 是另外两个域）。
INTRA_CORE_BANDWIDTH_BPS = 0.8e12
# 单核算力：8K FP16 MAC / 32K INT8 MAC @750 MHz（每 MAC 记 2 个操作）。
PER_CORE_TFLOPS_FP16 = 8192 * 750e6 * 2 / 1e12
PER_CORE_TOPS_INT8 = 32768 * 750e6 * 2 / 1e12


def model_geometry(config: Mapping[str, Any]) -> CompileSlots:
    """模型几何：隐藏宽度、中间宽度、head_dim、查询头数与 KV 头数。

    取法与图编译同源（`CompileSlots.from_config`，设计 4.3 的结构参数）：
    `head_dim` 优先读配置，没写才用 hidden 除以查询头数；KV 头没写时等于查询头数。
    输入是模型 `config.json` 读出的字典，两个 roofline 入口都从这里取几何。
    """
    return CompileSlots.from_config(SimpleNamespace(**config))


def layer_linear_params(geometry: CompileSlots) -> int:
    """每层线性投影的参数量。

    Q、O 的宽度是查询头数 × head_dim，K、V 的宽度是 KV 头数 × head_dim，
    分组查询注意力下两者不等；再加门控、上投影、下投影三个前馈矩阵。
    """
    hidden, head_dim = geometry.hidden, geometry.head_dim
    query_width = geometry.heads * head_dim
    kv_width = geometry.kv_heads * head_dim
    return 2 * hidden * query_width + 2 * hidden * kv_width + 3 * hidden * geometry.intermediate


def model_param_split(config: Mapping[str, Any]) -> tuple[int, int]:
    """把参数量拆成线性层与词表两部分，供部署位宽分别计价。"""
    geometry = model_geometry(config)
    hidden = geometry.hidden
    layers = config["num_hidden_layers"]
    vocab = config["vocab_size"]
    linear = layers * layer_linear_params(geometry) + 2 * hidden
    lm_head = vocab * hidden if config.get("tie_word_embeddings", False) \
        else 2 * vocab * hidden
    return linear, lm_head


def model_param_count(config: Mapping[str, Any]) -> int:
    """按模型形状推参数量（每层线性投影 + 词表，norm 等小项只计两处 hidden）。"""
    return sum(model_param_split(config))


def _load_sweep_points(path: Path | None) -> list[dict]:
    if path is None or not path.is_file():
        return []
    points = []
    for line in path.read_text().splitlines():
        if line.strip():
            points.append(json.loads(line))
    return points


def roofline_analysis(
    *,
    config: Mapping[str, Any],
    target_tokens_per_s: float,
    concurrency: int,
    seq_len: int,
    bytes_per_element: int,
    per_core_bandwidth_gbs: float,
    per_core_spec_cap_gbs: float,
    intra_core_bandwidth_gbs: float,
    num_cores: int,
    linear_bits: int | None = None,
    lm_head_bits: int | None = None,
    activation_bits: int | None = None,
    kv_bits: int | None = None,
    sweep_points: list[Mapping[str, Any]] | None = None,
) -> dict:
    """按 roofline 公式反推目标条件；返回报告用的结构化结果。"""
    params = model_param_count(config)
    linear_params, lm_head_params = model_param_split(config)
    hidden = config["hidden_size"]
    layers = config["num_hidden_layers"]
    geometry = model_geometry(config)
    kv_heads, head_dim = geometry.kv_heads, geometry.head_dim
    # 未给部署位宽时按 bytes_per_element 回退，旧调用结果不变。
    lb = 8 * bytes_per_element if linear_bits is None else linear_bits
    lmb = 8 * bytes_per_element if lm_head_bits is None else lm_head_bits
    ab = 8 * bytes_per_element if activation_bits is None else activation_bits
    kb = 8 * bytes_per_element if kv_bits is None else kv_bits
    # 每步权重全量读一次；KV 按并发请求 × 当前序列长度读出。
    weights = (linear_params * lb + lm_head_params * lmb) / 8
    kv_per_token = 2 * kv_heads * head_dim * (kb / 8) * layers
    kv_per_step = concurrency * seq_len * kv_per_token
    step_bytes = weights + kv_per_step
    step_time = concurrency / target_tokens_per_s
    required = step_bytes / step_time / 1e9
    per_core_need = required / num_cores
    step_flops = concurrency * 2 * params
    compute_tflops_needed = step_flops / step_time / 1e12
    # 链路条件：TP 归约每层搬运约 2×hidden×并发，环形归约读+写各一遍。
    # 字节率 ×8 才是 Gbit/s（与 genesim CommLink.bandwidth_gbps 同单位）。
    allreduce_bytes_per_step = (
        concurrency * layers * 2 * hidden * (ab / 8) * 2)
    link_gbps_needed = allreduce_bytes_per_step / step_time * 8 / 1e9
    throughput = None
    if sweep_points:
        values = [
            point["metrics"]["throughput_tokens_per_s"]
            for point in sweep_points
            if point.get("status") == "success"
            and "throughput_tokens_per_s" in (
                point.get("metrics") or {})
        ]
        if values:
            throughput = (min(values), max(values))
    # 互证声明状态随结果携带：未声明（None）与声明但无成功点（[]）语义
    # 不同，报告端据此区分「显式未互证」与「互证输入异常」（round11
    # 问题4：缺输入不得静默降级为未互证输出）。
    sweep_declared = sweep_points is not None
    return {
        "params": params,
        "bytes_per_element": bytes_per_element,
        "linear_bits": lb,
        "lm_head_bits": lmb,
        "activation_bits": ab,
        "kv_bits": kb,
        "weights_bytes": weights,
        "kv_bytes_per_step": kv_per_step,
        "step_bytes": step_bytes,
        "target_tokens_per_s": target_tokens_per_s,
        "concurrency": concurrency,
        "seq_len": seq_len,
        "step_time_s": step_time,
        "required_aggregate_bandwidth_gbs": required,
        "per_core_need_gbs": per_core_need,
        "exceeds_spec_cap": per_core_need > per_core_spec_cap_gbs,
        "min_cores_effective": math.ceil(required / per_core_bandwidth_gbs),
        "min_cores_spec_cap": math.ceil(required / per_core_spec_cap_gbs),
        "min_cores_intra_core": math.ceil(required / intra_core_bandwidth_gbs),
        "per_core_bandwidth_gbs": per_core_bandwidth_gbs,
        "per_core_spec_cap_gbs": per_core_spec_cap_gbs,
        "intra_core_bandwidth_gbs": intra_core_bandwidth_gbs,
        "step_flops": step_flops,
        "compute_tflops_needed": compute_tflops_needed,
        "per_core_tflops_fp16": PER_CORE_TFLOPS_FP16,
        "per_core_tops_int8": PER_CORE_TOPS_INT8,
        # 两档同单位（1e12 ops/s）直接相除：TFLOPS 需求 ÷ 单核峰值。
        # 旧实现多乘 1e3（round04 问题9），后又保留「FP16 工作量折 2 倍
        # INT8 操作数」的无据翻倍（round11 问题3）——工作量与峰值都按
        # 每 MAC=2 操作推导，同一 MAC 数直接相除，无额外倍数。
        "min_cores_compute_fp16": math.ceil(
            compute_tflops_needed / PER_CORE_TFLOPS_FP16),
        "min_cores_compute_int8": math.ceil(
            compute_tflops_needed / PER_CORE_TOPS_INT8),
        "allreduce_bytes_per_step": allreduce_bytes_per_step,
        "link_gbps_needed": link_gbps_needed,
        "sweep_throughput_range": throughput,
        "sweep_declared": sweep_declared,
        "target_exceeds_sweep_coverage": (
            throughput is not None and target_tokens_per_s > throughput[1]),
    }


def _markdown(result: Mapping[str, Any], precision: str) -> str:
    throughput = result.get("sweep_throughput_range")
    coverage = ""
    if throughput is not None:
        coverage = (
            f"\n- 扫描覆盖吞吐区间：{throughput[0]:.3f}~{throughput[1]:.3f} tok/s，"
            f"目标 {result['target_tokens_per_s']:g} tok/s "
            f"{'超出' if result['target_exceeds_sweep_coverage'] else '落在'}"
            "覆盖区间内（互证规则：不外推）")
    elif not result.get("sweep_declared", False):
        coverage = ("\n- 互证状态：未声明互证扫描输入（--sweep-jsonl），"
                    "本输出未互证")
    # 英文精度名与“口径”之间留空格，中文的“部署位宽”不留。
    label = f"{precision} 口径" if precision.isascii() else f"{precision}口径"
    return f"""## 百 tokens/s 目标反推（{label}）

- 模型参数量 {result['params']:,}，每步必需字节 = 权重
  {result['weights_bytes'] / 1e9:.2f} GB + KV {result['kv_bytes_per_step'] / 1e9:.2f} GB
- 目标步长 {result['step_time_s'] * 1e3:.1f} ms（{result['concurrency']} 并发 ÷
  {result['target_tokens_per_s']:g} tok/s）
- 必需聚合带宽 {result['required_aggregate_bandwidth_gbs']:.1f} GB/s，折每核
  {result['per_core_need_gbs']:.2f} GB/s
  {'（超出 512 BPC 单核外部接口规格上限，单核不可达，必须靠核数摊）'
   if result['exceeds_spec_cap'] else ''}
- 最小核数（三层带宽域，round06 分域订正）：按每核有效供给
  {result['per_core_bandwidth_gbs']:.1f} GB/s（拟合，含 L2 命中）需
  {result['min_cores_effective']} 核；按外部接口规格上限
  {result['per_core_spec_cap_gbs']:.0f} GB/s（512 BPC）需
  {result['min_cores_spec_cap']} 核；按核内带宽
  {result['intra_core_bandwidth_gbs']:.0f} GB/s（Engine 内片上域基准，
  只对片上流量成立，不与外部接口口径互斥）需
  {result['min_cores_intra_core']} 核
- 算力条件：每步 {result['step_flops'] / 1e9:.1f} GFLOP，需
  {result['compute_tflops_needed']:.1f} TFLOPS（每核 FP16
  {result['per_core_tflops_fp16']:.3f} TFLOPS / INT8
  {result['per_core_tops_int8']:.3f} TOPS）
- 算力核数条件：FP16 最小核数 {result['min_cores_compute_fp16']} 核、INT8 最小核数 {result['min_cores_compute_int8']} 核
  （所需算力 ÷ 同单位单核峰值向上取整；工作量与峰值都按每 MAC=2 操作推导，无额外倍数）
- 链路条件：TP 归约每步 {result['allreduce_bytes_per_step'] / 1e6:.1f} MB，需
  {result['link_gbps_needed']:.2f} Gbit/s（带宽字段单位同 genesim
  CommLink.bandwidth_gbps，字节率×8）{coverage}
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", required=True,
                        help="模型 config.json（形状推参数量）")
    parser.add_argument("--profile",
                        default=str(Path(__file__).resolve().parent.parent
                                    / "contracts" / "profiles"
                                    / "ceva_64core_1e.json"),
                        help="硬件画像（拟合斜率折每核有效供给）")
    parser.add_argument("--sweep-jsonl", default=None,
                        help="带宽扫描互证输入（聚合入口生成的 "
                             "roofline_sweep_input.jsonl，互证覆盖区间）")
    parser.add_argument("--target-tokens-per-s", type=float, default=100.0)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=384,
                        help="KV 读出长度（输入+输出）")
    parser.add_argument("--num-cores", type=int, default=64)
    parser.add_argument("--intra-core-bandwidth-gbs", type=float,
                        default=INTRA_CORE_BANDWIDTH_BPS / 1e9)
    parser.add_argument("--per-core-bandwidth-gbs", type=float, default=None,
                        help="显式每核有效供给带宽（phase 域用 sidecar 编译点"
                             " 121.5 GB/s=162B/cycle×750MHz）；缺省按画像"
                             "拟合斜率折算（旧链路标准）")
    parser.add_argument("--linear-bits", type=int, default=None,
                        help="线性层权重部署位宽（如 4）；缺省按 bytes_per_element")
    parser.add_argument("--lm-head-bits", type=int, default=None,
                        help="lm_head 与词表权重部署位宽（如 8）")
    parser.add_argument("--activation-bits", type=int, default=None,
                        help="激活位宽（如 8）")
    parser.add_argument("--kv-bits", type=int, default=None,
                        help="KV 位宽（如 8）")
    parser.add_argument("--out", default=None, help="markdown 输出路径")
    args = parser.parse_args(argv)
    config = json.loads(Path(args.model_config).read_text())
    profile = load_profile(args.profile)
    per_core_effective = (
        1e9 / (profile.clock_period_ns * profile.cycle_costs["LOADN_PER_BYTE"])
        / 1e9) if args.per_core_bandwidth_gbs is None \
        else float(args.per_core_bandwidth_gbs)
    # 互证输入是报告可复现性的一部分（round11 问题4）：显式声明却缺失、
    # 为空或无成功点都非零退出——「缺输入」不得静默降级为「未互证」。
    # round12 问题3：成功点还须证据齐全（sim_key/summary 指标/manifest
    # 负载身份），与聚合出口共用同一契约，任一无效行非零退出。
    sweep_points = None
    if args.sweep_jsonl:
        sweep_path = Path(args.sweep_jsonl)
        if not sweep_path.is_file():
            print(f"错误: --sweep-jsonl 指定的互证输入不存在：{sweep_path}"
                  "（由 scripts/aggregate_ceva_bench.py 从带宽泳道生成）",
                  file=sys.stderr)
            return 1
        sweep_points = _load_sweep_points(sweep_path)
        for index, point in enumerate(sweep_points, 1):
            problems = sweep_row_evidence_problems(point)
            if problems:
                print(f"错误: --sweep-jsonl {sweep_path} 第 {index} 行证据"
                      f"不完整（{'；'.join(problems)}）：互证输入的每个扫描"
                      "点都必须可追溯，缺证据的成功点不得进入互证覆盖区间",
                      file=sys.stderr)
                return 1
        if not sweep_points:
            print(f"错误: --sweep-jsonl {sweep_path} 没有任何带吞吐指标的"
                  "成功扫描点，互证不可用", file=sys.stderr)
            return 1
    sections = []
    # 给了任一部署位宽就只出一节：两节的字节已经相同，再按精度分节只是重复。
    deployment_bits = (args.linear_bits, args.lm_head_bits,
                       args.activation_bits, args.kv_bits)
    precisions = (("FP16", 2), ("INT8", 1)) if all(
        bits is None for bits in deployment_bits) else (("部署位宽", 2),)
    for precision, bpe in precisions:
        result = roofline_analysis(
            config=config, target_tokens_per_s=args.target_tokens_per_s,
            concurrency=args.concurrency, seq_len=args.seq_len,
            bytes_per_element=bpe,
            linear_bits=args.linear_bits, lm_head_bits=args.lm_head_bits,
            activation_bits=args.activation_bits, kv_bits=args.kv_bits,
            per_core_bandwidth_gbs=per_core_effective,
            per_core_spec_cap_gbs=SPEC_CAP_BPS / 1e9,
            intra_core_bandwidth_gbs=args.intra_core_bandwidth_gbs,
            num_cores=args.num_cores, sweep_points=sweep_points)
        sections.append(_markdown(result, precision))
    text = "\n".join(sections)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        print(f"反推结果: {out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
