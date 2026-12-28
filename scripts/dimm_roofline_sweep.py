#!/usr/bin/env python3
"""单条 DIMM 的三组设计变量敏感度：按算子估算的 roofline，不是周期精确仿真。

被估对象是一条 DIMM（16 颗 SMPU，Llama 2 7B 按 16 级流水每颗 2 层）跑
64 请求、输入 128 补齐 256、输出 64 的负载。每个算子的时间是算力下限与
片内带宽下限取大者；主机接口只承载每 token 的嵌入输入、级间 15 次接力与
logits 输出，与片内计算重叠后取大者；逐请求执行，权重每个请求各读一遍。权重按部署
位宽取字节，即线性层每元素 4 位、lm_head 每元素 8 位，KV 与激活按 INT8。

三组设计变量都以「每 DIMM」给：主机接口 GB/s、片内带宽 TB/s、FP8 峰值
TFLOPS，每颗 SMPU 取十六分之一；FP16 峰值按 FP8 的四分之一折算。
基准档 51.2 GB/s、12.8 TB/s、786.432 FP8 TFLOPS 即 16 颗 SMPU 在 750 MHz 下的当前条件之和；表中设计变量为假设值，不是当前器件规格。

用法（主仓根目录、已激活环境）：
    python scripts/dimm_roofline_sweep.py \
        --model-config ../flagOS-installed/model-inference/models/Llama-2-7b-hf/config.json \
        --out test-results/ceva-phase-bench/dimm_roofline.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 模型几何与每层线性参数的算法和百 tokens/s 反推共用同一份定义。
from scripts.tokens_target_roofline import layer_linear_params, model_geometry  # noqa: E402

SMPUS_PER_DIMM = 16
BATCH, SEQ_PAD, OUT = 64, 256, 64
HOP_LATENCY_S = 500e-9          # 每次 Host↔SMPU 传输的启动延迟，同链路模型的 α
FP16_PER_FP8 = 0.25             # FP16 峰值相对 FP8 峰值的比例
HOST_LEVELS = (12.8, 25.6, 51.2, 102.4, 204.8)          # GB/s
INTERNAL_LEVELS = (3.2, 6.4, 12.8, 25.6, 51.2, 102.4)  # TB/s
FP8_LEVELS = (196.608, 393.216, 786.432, 1572.864, 3145.728, 6291.456)  # TFLOPS
BASE = {"host_gbs": 51.2, "internal_tbs": 12.8, "fp8_tflops": 786.432}


def roofline(cfg: dict, *, host_gbs: float, internal_tbs: float, fp8_tflops: float) -> dict:
    """一个设计点的 TTFT、TPOT 与吞吐；各量都按单请求串行、请求间并行折算。"""
    geometry = model_geometry(cfg)
    hidden, inter = geometry.hidden, geometry.intermediate
    layers = cfg["num_hidden_layers"]
    kv_heads, head_dim = geometry.kv_heads, geometry.head_dim
    vocab = cfg["vocab_size"]
    layers_per_smpu = layers / SMPUS_PER_DIMM
    peak = fp8_tflops * 1e12 / SMPUS_PER_DIMM * FP16_PER_FP8      # 每颗 SMPU 的 FP16 峰值
    bw = internal_tbs * 1e12 / SMPUS_PER_DIMM                     # 每颗 SMPU 的片内带宽

    # 每层线性部分：参数量决定算力与权重搬运，KV 读取按解码期平均上下文长度。
    linear_params = layer_linear_params(geometry)
    # 权重按部署位宽取字节：线性层每元素 4 位，lm_head 每元素 8 位。
    linear_bytes = linear_params // 2
    lm_bytes = vocab * hidden
    kv_len = SEQ_PAD / 2 + OUT / 2                                # 128 起步、每步加一，取均值
    kv_bytes = kv_len * 2 * kv_heads * head_dim * 1
    dec_compute = 2 * linear_params / peak
    dec_read = (linear_bytes + kv_bytes) / bw
    dec_layer = max(dec_compute, dec_read)
    dec_lm = max(2 * vocab * hidden / peak, lm_bytes / bw)
    decode = BATCH * (layers_per_smpu * dec_layer + dec_lm)       # 最紧一颗 SMPU 的一轮解码

    host_bytes = BATCH * (hidden * 2 + (SMPUS_PER_DIMM - 1) * 2 * hidden * 2 + vocab * 2)
    host_time = host_bytes / (host_gbs * 1e9)
    tpot = max(decode, host_time)

    # prefill 每层按补齐后的 256 行算：注意力多一项 2×2×R²×查询宽度。
    # 分组查询注意力下查询宽度与 KV 头宽度都不等于隐藏宽度：激活里的 q 和注意力输出
    # 取查询宽度，k 和 v 取 KV 头宽度；KV 与激活按部署 INT8 计字节。
    query_width = geometry.heads * head_dim
    kv_width = kv_heads * head_dim
    pre_flops = 2 * SEQ_PAD * linear_params + 4 * SEQ_PAD * SEQ_PAD * query_width
    pre_bytes = (linear_bytes
                 + SEQ_PAD * (2 * query_width + 2 * kv_width + inter * 3) * 1
                 + SEQ_PAD * 2 * kv_width * 1)
    pre_layer = max(pre_flops / peak, pre_bytes / bw)
    pre_lm = max(2 * SEQ_PAD * vocab * hidden / peak, lm_bytes / bw)
    stage = layers_per_smpu * pre_layer + pre_lm                  # 每请求在每颗 SMPU 上的 prefill 服务时间
    ttft_mean = ((BATCH + 1) / 2 + SMPUS_PER_DIMM - 1) * stage + SMPUS_PER_DIMM * HOP_LATENCY_S
    ttft_last = (BATCH + SMPUS_PER_DIMM - 1) * stage + SMPUS_PER_DIMM * HOP_LATENCY_S
    total = ttft_last + (OUT - 1) * tpot
    # 解码受限资源：先看主机接口是否最慢，再按线性层算力时间与权重读取时间取大者。
    if host_time > decode:
        bound = "主机接口"
    else:
        bound = "算力" if dec_compute >= dec_read else "片内带宽"
    return {
        "ttft_ms": ttft_mean * 1e3, "tpot_ms": tpot * 1e3,
        "out_tok_s": BATCH * OUT / total, "all_tok_s": BATCH * (SEQ_PAD / 2 + OUT) / total,
        "decode_bound": bound,
    }


def _row(label: str, value: str, r: dict) -> str:
    return f"| {label} | {value} | {r['ttft_ms']:.1f} | {r['tpot_ms']:.2f} | {r['out_tok_s']:.0f} | {r['decode_bound']} |"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-config", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    cfg = json.loads(args.model_config.read_text())

    lines = ["设计变量为假设值，不是当前器件规格。", "",
             "| 设计变量 | 档位 | TTFT ms | TPOT ms | 输出tok/s | 解码受限资源 |",
             "|---|---|---|---|---|---|"]
    for host in HOST_LEVELS:
        lines.append(_row("主机接口 GB/s", f"{host:g}", roofline(
            cfg, host_gbs=host, internal_tbs=BASE["internal_tbs"], fp8_tflops=BASE["fp8_tflops"])))
    for internal in INTERNAL_LEVELS:
        lines.append(_row("片内带宽 TB/s", f"{internal:g}", roofline(
            cfg, host_gbs=BASE["host_gbs"], internal_tbs=internal, fp8_tflops=BASE["fp8_tflops"])))
    for fp8 in FP8_LEVELS:
        lines.append(_row("峰值FP8 TFLOPS", f"{fp8:g}", roofline(
            cfg, host_gbs=BASE["host_gbs"], internal_tbs=BASE["internal_tbs"], fp8_tflops=fp8)))
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
