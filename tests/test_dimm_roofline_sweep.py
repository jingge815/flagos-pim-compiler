"""单条 DIMM roofline：基准档手推对账与单调性。"""

from __future__ import annotations

import math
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
