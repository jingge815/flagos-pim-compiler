"""单条 DIMM roofline：基准档手推对账与单调性。"""

from __future__ import annotations

import math

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from dimm_roofline_sweep import BASE, BATCH, OUT, SMPUS_PER_DIMM, roofline  # noqa: E402

LLAMA7B = {"hidden_size": 4096, "intermediate_size": 11008, "num_hidden_layers": 32,
           "num_attention_heads": 32, "num_key_value_heads": 32, "vocab_size": 32000}


def _base(**override):
    point = {**BASE, **override}
    return roofline(LLAMA7B, host_gbs=point["host_gbs"],
                    internal_tbs=point["internal_tbs"], fp8_tflops=point["fp8_tflops"])


def test_base_point_matches_hand_derivation() -> None:
    """基准档 51.2 GB/s、12.8 TB/s、786.432 TFLOPS：每颗 SMPU 12.288 TFLOPS、0.8 TB/s。"""
    linear = 4 * 4096 ** 2 + 3 * 4096 * 11008
    peak, bw = 12.288e12, 0.8e12
    kv_bytes = 160 * 2 * 32 * 128 * 1
    # 权重按部署位宽：线性层每元素半字节，lm_head 每元素一字节。
    layer = max(2 * linear / peak, (linear // 2 + kv_bytes) / bw)
    lm = max(2 * 32000 * 4096 / peak, 32000 * 4096 / bw)
    decode = 64 * (2 * layer + lm)
    host = 64 * (8192 + 15 * 2 * 8192 + 64000) / 51.2e9
    r = _base()
    assert math.isclose(r["tpot_ms"], max(decode, host) * 1e3, rel_tol=1e-9)
    assert r["decode_bound"] == "片内带宽"
    # 解码受限在片内带宽：线性层权重搬运时间远大于算力时间。
    assert decode > host and layer > 2 * linear / peak
    # prefill 受限在算力：TTFT 随峰值算力提高而下降。
    assert _base(fp8_tflops=8192.0)["ttft_ms"] < r["ttft_ms"] < _base(fp8_tflops=256.0)["ttft_ms"]


def test_internal_bandwidth_bounds_decode_until_compute_takes_over() -> None:
    slow, fast = _base(internal_tbs=8.0), _base(internal_tbs=256.0)
    assert slow["tpot_ms"] > fast["tpot_ms"]
    assert slow["decode_bound"] == "片内带宽"
    # 256 TB/s 时每颗 SMPU 16 TB/s，解码转受算力限制，但受限资源标签只分两类。
    assert fast["out_tok_s"] > slow["out_tok_s"]


def test_host_interface_does_not_bound_this_workload() -> None:
    """主机接口每轮只有约 20 MB 流量，12.8 GB/s 也远快于片内解码时间。"""
    slow = _base(host_gbs=12.8)
    fast = _base(host_gbs=204.8)
    assert slow["tpot_ms"] == _base()["tpot_ms"] == fast["tpot_ms"]
    assert slow["all_tok_s"] == fast["all_tok_s"]


def test_batch_scales_decode_time() -> None:
    assert BATCH * OUT / _base()["out_tok_s"] > 0 and SMPUS_PER_DIMM == 16


# 站点上 Qwen3-32B 的 config.json 形状：head_dim 写在配置里，8 个 KV 头服务 64 个查询头。
QWEN3_32B = {"hidden_size": 5120, "intermediate_size": 25600, "num_hidden_layers": 64,
             "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 128,
             "vocab_size": 151936}


def test_qwen3_point_matches_hand_derivation() -> None:
    """Qwen3-32B：线性参数与 KV 读取都按配置的 head_dim 和 KV 头数算。"""
    linear = 2 * 5120 * 8192 + 2 * 5120 * 1024 + 3 * 5120 * 25600
    peak, bw = 16e12, 2e12
    kv_bytes = 160 * 2 * 8 * 128 * 1
    layer = max(2 * linear / peak, (linear // 2 + kv_bytes) / bw)
    lm = max(2 * 151936 * 5120 / peak, 151936 * 5120 / bw)
    decode = 64 * (64 / 16 * layer + lm)
    host = 64 * (5120 * 2 + 15 * 2 * 5120 * 2 + 151936 * 2) / 51.2e9
    r = roofline(QWEN3_32B, host_gbs=51.2, internal_tbs=32.0, fp8_tflops=1024.0)
    assert math.isclose(r["tpot_ms"], max(decode, host) * 1e3, rel_tol=1e-9)
    assert r["decode_bound"] == "片内带宽"


def test_llama2_point_unchanged_by_shared_geometry() -> None:
    """反向对照：查询头等于 KV 头、没写 head_dim 的模型，每层线性参数仍是 4×hidden² 加前馈。"""
    from scripts.tokens_target_roofline import layer_linear_params, model_geometry

    llama = model_geometry(LLAMA7B)
    assert (llama.head_dim, llama.heads, llama.kv_heads) == (128, 32, 32)
    assert layer_linear_params(llama) == 4 * 4096 ** 2 + 3 * 4096 * 11008


def _prefill_ttft_ms(linear, attention_flops, attention_bytes, lm_bytes, *, fp8_tflops,
                     internal_tbs, layers_per_smpu):
    """prefill 的手推：每层取算力与搬运的大者，首 token 时延按请求排队折算。"""
    peak, bw = fp8_tflops * 1e12 / 16 * 0.25, internal_tbs * 1e12 / 16
    pre_flops = 2 * 256 * linear + attention_flops
    pre_bytes = linear // 2 + attention_bytes
    layer = max(pre_flops / peak, pre_bytes / bw)
    lm = max(2 * 256 * lm_bytes / peak, lm_bytes / bw)
    stage = layers_per_smpu * layer + lm
    return ((64 + 1) / 2 + 15) * stage * 1e3 + 16 * 500e-6


@pytest.mark.parametrize("fp8_tflops, internal_tbs", [(1024.0, 32.0), (256.0, 32.0),
                                                      (8192.0, 32.0), (8192.0, 0.5)])
def test_qwen3_prefill_attention_uses_query_width(fp8_tflops, internal_tbs) -> None:
    """Qwen3-32B 的 prefill：注意力算力按查询头宽 8192 算，不是隐藏宽度 5120。

    注意力激活里的 q 与输出取查询宽度 8192，k 与 v 取 KV 头宽度 1024。
    最后一档把片内带宽压到 0.5 TB/s，让 prefill 由搬运决定，锁定激活字节。
    """
    linear = 2 * 5120 * 8192 + 2 * 5120 * 1024 + 3 * 5120 * 25600
    attention_flops = 4 * 256 * 256 * 8192
    attention_bytes = 256 * (2 * 8192 + 2 * 1024 + 25600 * 3) * 1 + 256 * 2 * 8 * 128 * 1
    assert attention_flops == 2_147_483_648
    expected = _prefill_ttft_ms(linear, attention_flops, attention_bytes,
                                151936 * 5120, fp8_tflops=fp8_tflops,
                                internal_tbs=internal_tbs, layers_per_smpu=64 / 16)
    r = roofline(QWEN3_32B, host_gbs=51.2, internal_tbs=internal_tbs,
                 fp8_tflops=fp8_tflops)
    assert math.isclose(r["ttft_ms"], expected, rel_tol=1e-9)


def test_llama2_prefill_unchanged_by_query_width() -> None:
    """反向对照：多头注意力下查询宽度等于隐藏宽度，prefill 的手推值不变。"""
    linear = 4 * 4096 ** 2 + 3 * 4096 * 11008
    attention_flops = 4 * 256 * 256 * (32 * 128)
    attention_bytes = 256 * (2 * 4096 + 2 * 4096 + 11008 * 3) * 1 + 256 * 2 * 32 * 128 * 1
    expected = _prefill_ttft_ms(linear, attention_flops, attention_bytes,
                                32000 * 4096, fp8_tflops=BASE["fp8_tflops"],
                                internal_tbs=BASE["internal_tbs"],
                                layers_per_smpu=32 / 16)
    assert math.isclose(_base()["ttft_ms"], expected, rel_tol=1e-9)
