"""scripts/check_vendor_reconciliation.py 的对账用例：合成泳道产物逐项核对。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import check_vendor_reconciliation as rec

_PERIOD_NS = 1.3333333333
_FREQUENCY = 750.0
_BYTES_PER_CYCLE = 162.0
_FACTOR = 0.5
_BANDWIDTH = 800.0
_ENGINE = 1_000_000.0
_DMA = 400_000.0
_COMPUTE = 1000.0
_NET_BYTES = 2048


def _expected_tpot() -> float:
    """独立手算：厂商周期换算 + 公式秒数（与 genesim 的换算规则一致）。"""
    compile_bw = _BYTES_PER_CYCLE * _FREQUENCY / 1000.0
    w_dma = _DMA / _ENGINE
    scale = (1.0 - w_dma) + w_dma * compile_bw / _BANDWIDTH
    vendor = _ENGINE * _FACTOR * _PERIOD_NS * 1e-9 * scale
    formula = (_COMPUTE * _FACTOR * _PERIOD_NS * 1e-9
               + _NET_BYTES / (_BANDWIDTH * 1e9))
    return vendor + formula


def _lane(tmp_path: Path, *, device_cycles=None, tpot=None, shards=0,
          model_operators=2, digest=None, compute_dpus=1) -> Path:
    """合成泳道：一个厂商算子 + 一个公式算子 + 设备系数记录 + 摘要。"""
    sidecar = tmp_path / "vendor_phase.json"
    sidecar.write_text(json.dumps({
        "provenance": {
            "configuration": {"cycle_period_ns": _PERIOD_NS},
            "staged_profiles": [{
                "stage": "decode",
                "hardware_context": {
                    "frequency_mhz": _FREQUENCY,
                    "ddr_bytes_per_cycle": _BYTES_PER_CYCLE}}],
        },
        "operators": {
            "4": {"join": "name_id", "stages": {"decode": {
                "engine_cycles": _ENGINE, "dma_cycles": _DMA}}},
            "6850": {"join": "formula", "stages": {}, "price": {
                "source": "formula", "stages": {"decode": {
                    "net_bytes": _NET_BYTES,
                    "compute_cycles": _COMPUTE}}}},
        },
    }))
    sim = tmp_path / "lane" / "sim" / "k" / "attempt-1"
    results = sim / "results"
    results.mkdir(parents=True)
    # 主机入口/出口在 0 号 VPU，计算算子分到 1 到 compute_dpus 号 VPU。
    placement = tmp_path / "effective_placement.json"
    placement.write_text(json.dumps({
        "targets": [{"op_id": 0, "vpu_id": 0}]
        + [{"op_id": dpus, "vpu_id": dpus}
           for dpus in range(1, compute_dpus + 1)]}))
    manifest = {
        "resolved_config": {"scheduler": {
            "effective_placement_file": str(placement),
            "vendor_device_factors": {"decode": {
                "factor": _FACTOR,
                "device_cycles": _ENGINE * _FACTOR
                if device_cycles is None else device_cycles}},
            "vendor_phase_scaling": {"ddr_bandwidth_gbs": _BANDWIDTH},
        }},
        "vendor_phase_consumption": {
            "path": str(sidecar),
            "sha256": digest or hashlib.sha256(
                sidecar.read_bytes()).hexdigest(),
            "coverage": {"model_operators": model_operators},
            "price_source": {"vendor": 1, "view": 0, "formula": 1,
                             "absorbed": 0},
            "execution_graph": {"expanded_shards": shards},
        },
    }
    (results / "run_manifest.json").write_text(json.dumps(manifest))
    (results / "summary.json").write_text(json.dumps({
        "completed_requests": 1,
        "average_mean_tpot_s": _expected_tpot() if tpot is None else tpot}))
    (tmp_path / "lane" / "best.json").write_text(json.dumps({
        "paths": {"sim_dir": str(sim)}}))
    return tmp_path / "lane"


def test_consistent_lane_passes(tmp_path, capsys):
    lane = _lane(tmp_path)
    assert rec.main(["--lane", str(lane)]) == 0
    out = capsys.readouterr().out
    assert "代价来源闭合" in out and "通过" in out
    assert f"{_ENGINE * _FACTOR:.1f}" in out


def test_cycle_mismatch_fails(tmp_path, capsys):
    # 厂商周期之和乘系数与设备仿真器计数相差 5%：超过 2% 容差。
    lane = _lane(tmp_path, device_cycles=_ENGINE * _FACTOR * 1.05)
    assert rec.main(["--lane", str(lane)]) == 1
    assert "厂商周期对账" in capsys.readouterr().out


def test_tpot_mismatch_fails(tmp_path, capsys):
    # 实测每 token 时间比逐算子之和高 10%：超过 5% 容差。
    lane = _lane(tmp_path, tpot=_expected_tpot() * 1.10)
    assert rec.main(["--lane", str(lane)]) == 1
    assert "每 token 时间" in capsys.readouterr().out


def test_price_source_not_closed_fails(tmp_path, capsys):
    # 四类来源计数之和（2）不等于模型算子数（3）。
    lane = _lane(tmp_path, model_operators=3)
    assert rec.main(["--lane", str(lane)]) == 1
    assert "代价来源闭合" in capsys.readouterr().out


def test_sidecar_digest_mismatch_fails(tmp_path, capsys):
    # 清单登记的 sidecar 摘要与磁盘文件不一致：对账对象不是仿真消费的那份。
    lane = _lane(tmp_path, digest="0" * 64)
    assert rec.main(["--lane", str(lane)]) == 1
    assert "摘要" in capsys.readouterr().out


def test_multi_shard_lane_skips_tpot_check(tmp_path, capsys):
    # 张量并行展开过的泳道每 token 时间由并行度决定，不等于逐算子之和。
    lane = _lane(tmp_path, shards=4608, tpot=_expected_tpot() * 100)
    assert rec.main(["--lane", str(lane)]) == 0
    assert "跳过" in capsys.readouterr().out


def test_multi_stage_lane_skips_tpot_check(tmp_path, capsys):
    # 流水线并行的泳道每 token 时间含跨级搬运，不等于逐算子之和。
    lane = _lane(tmp_path, compute_dpus=32, tpot=_expected_tpot() * 3)
    assert rec.main(["--lane", str(lane)]) == 0
    assert "跳过" in capsys.readouterr().out


def test_sweep_lane_reconciles_via_sweep_jsonl(tmp_path, capsys):
    # 扫描泳道没有 best.json，结果目录取自 sweep.jsonl 的单点记录。
    lane = _lane(tmp_path)
    sim = json.loads((lane / "best.json").read_text())["paths"]["sim_dir"]
    (lane / "best.json").unlink()
    (lane / "sweep.jsonl").write_text(json.dumps(
        {"status": "success", "sim_key": "k", "sim_dir": sim}) + "\n")
    assert rec.main(["--lane", str(lane)]) == 0
    assert "通过" in capsys.readouterr().out

