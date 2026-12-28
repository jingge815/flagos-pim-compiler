"""设备对齐系数记录的推导与回填：decode 与 prefill 两档都从一份设备计数重标。"""

from __future__ import annotations

import hashlib
import re
import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import apply_prefill256_factor as apply  # noqa: E402
from scripts import derive_prefill256_factor as derive  # noqa: E402

TUNE_DIR = Path(__file__).resolve().parent.parent / "examples" / "tune"
_SHAPES = {
    "decode": {"query_tokens": 1, "kv_slots": 1024, "dtype": "int8"},
    "prefill": {"query_tokens": 256, "kv_slots": 256, "dtype": "int8"},
}
_COUNTERS = (
    "prompt: 257750590 cycles\nlm_head: 311999 cycles\n"
    + "".join(f"decode_{6 + step}: {14000000 + step} cycles\n"
              for step in range(10))
    + "full_execution: 402642381 cycles\n")


def _sidecar(tmp_path: Path, stage: str, shape: dict | None = None) -> Path:
    """只带一档 staged profile 的最小代价表，M1 文件与登记摘要一致。"""
    m1 = tmp_path / f"m1_{stage}.json"
    m1.write_text("{}")
    sidecar = {
        "provenance": {"staged_profiles": [{
            "stage": stage, "shape": shape or _SHAPES[stage],
            "profile_json": {"path": str(m1),
                             "sha256": hashlib.sha256(b"{}").hexdigest()},
            "hardware_context": {"engines_per_dpu": 4, "engine_spec": "8k"},
        }]},
        "vendor_phases": {
            f"{stage}/a": {"stage": stage, "engine_cycles": 1000.0},
            f"{stage}/b": {"stage": stage, "engine_cycles": 440.0},
            "other/c": {"stage": "other", "engine_cycles": 999999.0},
        },
    }
    path = tmp_path / "sidecar.json"
    path.write_text(json.dumps(sidecar))
    return path


def _counters(tmp_path: Path, text: str = _COUNTERS) -> Path:
    path = tmp_path / "performance_counters.txt"
    path.write_text(text)
    return path


def test_derive_decode_uses_mean_of_all_decode_steps(tmp_path):
    record = derive.build_record(
        _counters(tmp_path), _sidecar(tmp_path, "decode"), "decode")
    mean = 14000004.5
    assert record["device_cycles"] == pytest.approx(mean)
    assert record["factor"] == pytest.approx(mean / (32 * 1440))
    assert record["shape"] == _SHAPES["decode"]
    assert record["workload"] == {"stage": "decode", "graph": "decode",
                                  "steps": 10}
    assert record["analyzer_cycles"] == 1440
    assert record["analyzer_replicas"] == 32
    assert record["engines_per_dpu"] == 4 and record["engine_spec"] == "8k"
    assert record["m1_sha256"] == hashlib.sha256(b"{}").hexdigest()


def test_derive_prefill_uses_prompt_line(tmp_path):
    record = derive.build_record(
        _counters(tmp_path), _sidecar(tmp_path, "prefill"), "prefill")
    assert record["device_cycles"] == 257750590.0
    assert record["factor"] == pytest.approx(257750590 / (32 * 1440))
    assert record["workload"] == {"stage": "prefill", "graph": "prompt",
                                  "steps": 1}
    assert record["shape"] == _SHAPES["prefill"]


def test_derive_rejects_counters_without_the_stage(tmp_path):
    counters = _counters(tmp_path, "lm_head: 311999 cycles\n")
    for stage in ("decode", "prefill"):
        with pytest.raises(ValueError, match=stage):
            derive.build_record(counters, _sidecar(tmp_path, stage), stage)


def test_derive_rejects_m1_that_no_longer_matches_the_sidecar(tmp_path):
    sidecar = _sidecar(tmp_path, "prefill")
    Path(tmp_path, "m1_prefill.json").write_text("{\"changed\": true}")
    with pytest.raises(ValueError, match="摘要"):
        derive.build_record(_counters(tmp_path), sidecar, "prefill")


def _record(stage: str) -> dict:
    """回填用的一份完整记录；analyzer_cycles 取该档在 in256 代价表里的真实总量。"""
    total = {"decode": 1043458.0, "prefill": 2620437.0}[stage]
    return {"factor": 1.5, "shape": _SHAPES[stage],
            "engines_per_dpu": 4, "engine_spec": "8k",
            "workload": {"stage": stage}, "device_cycles": 48 * total,
            "analyzer_cycles": total, "analyzer_replicas": 32,
            "m1_sha256": "0" * 64,
            "device_counters": {"path": "/x", "sha256": "1" * 64}}


def _tune_dir(tmp_path: Path) -> Path:
    tune = tmp_path / "tune"
    tune.mkdir()
    old = {"decode": {"factor": 0.5}, "prefill": {"factor": 2.0}}
    names = ("phase_bench_baseline.yaml", "phase_bench_strategy_pp1_b32.yaml",
             "phase_bench_32c_tp16_pp2.yaml", "phase_sweep_bw24.yaml",
             "phase_smoke_sweep_bw.yaml")
    for name in names:
        (tune / name).write_text(
            "# 头注释\n" + yaml.safe_dump({"simulation": {"vendor_device_factors": old}},
                                          sort_keys=False, allow_unicode=True))
    return tune


def _factors(tune: Path, name: str) -> dict:
    return yaml.safe_load((tune / name).read_text())["simulation"][
        "vendor_device_factors"]


def test_apply_replaces_one_stage_in_every_phase_config(tmp_path):
    tune = _tune_dir(tmp_path)
    record = tmp_path / "record.json"
    record.write_text(json.dumps(_record("decode")))
    assert apply.main(["--record", str(record), "--stage", "decode",
                       "--tune-dir", str(tune)]) == 0
    for name in ("phase_bench_baseline.yaml", "phase_bench_strategy_pp1_b32.yaml",
                 "phase_bench_32c_tp16_pp2.yaml", "phase_sweep_bw24.yaml"):
        factors = _factors(tune, name)
        assert factors["decode"] == _record("decode")
        assert factors["prefill"] == {"factor": 2.0}
    # 冒烟配置不参与；重写保留文件头注释。
    assert _factors(tune, "phase_smoke_sweep_bw.yaml")["decode"] == {"factor": 0.5}
    assert (tune / "phase_bench_baseline.yaml").read_text().startswith("# 头注释\n")


def test_apply_selected_prompt_shape_uses_its_own_sidecar(tmp_path):
    """指定prompt档只写本档配置，形状与周期由该档sidecar核对。"""
    tune = _tune_dir(tmp_path)
    sidecar = _sidecar(
        tmp_path, "prefill",
        {"query_tokens": 64, "kv_slots": 64, "dtype": "int8"})
    target = tune / "phase_bench_baseline.yaml"
    cfg = yaml.safe_load(target.read_text())
    cfg["simulation"]["vendor_phase_file"] = "../sidecar.json"
    target.write_text(yaml.safe_dump(cfg, sort_keys=False))
    other = tune / "phase_sweep_bw24.yaml"
    before = other.read_bytes()
    record = _record("prefill")
    record["shape"] = {"query_tokens": 64, "kv_slots": 64, "dtype": "int8"}
    record["analyzer_cycles"] = 1440.0
    record["device_cycles"] = 48 * 1440.0
    record_path = tmp_path / "record.json"
    record_path.write_text(json.dumps(record))

    assert apply.main(["--record", str(record_path), "--stage", "prefill",
                       "--tune-dir", str(tune), "--config", str(target)]) == 0
    assert _factors(tune, target.name)["prefill"] == record
    assert other.read_bytes() == before


def test_apply_selected_configs_validate_all_before_writing(tmp_path):
    """多配置回填时第二个形状不符，第一个也不能被提前改写。"""
    tune = _tune_dir(tmp_path)
    sidecar64 = _sidecar(tmp_path, "prefill", {
        "query_tokens": 64, "kv_slots": 64, "dtype": "int8"})
    sidecar64.rename(tmp_path / "sidecar64.json")
    _sidecar(tmp_path, "prefill")
    targets = [tune / "phase_bench_baseline.yaml",
               tune / "phase_sweep_bw24.yaml"]
    for target, reference in zip(targets, ("../sidecar64.json", "../sidecar.json")):
        cfg = yaml.safe_load(target.read_text())
        cfg["simulation"]["vendor_phase_file"] = reference
        target.write_text(yaml.safe_dump(cfg, sort_keys=False))
    before = [path.read_bytes() for path in targets]
    record = _record("prefill")
    record["shape"] = {"query_tokens": 64, "kv_slots": 64, "dtype": "int8"}
    record_path = tmp_path / "record.json"
    record_path.write_text(json.dumps(record))

    assert apply.main(["--record", str(record_path), "--stage", "prefill",
                       "--tune-dir", str(tune),
                       "--config", str(targets[0]), "--config", str(targets[1])]) == 1
    assert [path.read_bytes() for path in targets] == before


def test_apply_skips_configs_without_vendor_records(tmp_path, capsys):
    """拟合链泳道没有设备系数记录，回填不碰它们，计数里也不算。"""
    tune = _tune_dir(tmp_path)
    fitted = tune / "phase_bench_closedbatch2.yaml"
    fitted.write_text("# 拟合链\nsimulation:\n  use_cost_sidecar: false\n")
    record = tmp_path / "record.json"
    record.write_text(json.dumps(_record("decode")))
    assert apply.main(["--record", str(record), "--stage", "decode",
                       "--tune-dir", str(tune)]) == 0
    assert "写进 4 份配置" in capsys.readouterr().out
    assert fitted.read_text() == "# 拟合链\nsimulation:\n  use_cost_sidecar: false\n"


def test_apply_rejects_record_of_another_tier(tmp_path):
    tune = _tune_dir(tmp_path)
    record = tmp_path / "record.json"
    wrong = _record("prefill")
    wrong["analyzer_cycles"] = 1043458.0  # decode 档的总量
    record.write_text(json.dumps(wrong))
    before = (tune / "phase_bench_baseline.yaml").read_bytes()
    assert apply.main(["--record", str(record),
                       "--tune-dir", str(tune)]) == 1
    assert (tune / "phase_bench_baseline.yaml").read_bytes() == before


def test_apply_rejects_incomplete_record(tmp_path, capsys):
    tune = _tune_dir(tmp_path)
    record = tmp_path / "record.json"
    record.write_text(json.dumps({"factor": 1.5}))
    assert apply.main(["--record", str(record),
                       "--tune-dir", str(tune)]) == 1
    assert "m1_sha256" in capsys.readouterr().err


def _lane_configs(tune: Path) -> dict:
    """挂厂商相位代价表的泳道配置的设备对齐系数记录（与回填脚本同一文件集合）。"""
    records = {}
    for pattern in ("phase_bench_*.yaml", "phase_sweep_*.yaml"):
        for path in sorted(tune.glob(pattern)):
            simulation = yaml.safe_load(path.read_text())["simulation"]
            if "vendor_phase_file" in simulation:
                records[path.name] = simulation["vendor_device_factors"]
    return records


def test_fitted_chain_lanes_carry_no_vendor_records():
    """拟合链泳道不挂厂商相位代价表，也不带设备系数记录，回填脚本会跳过它们。"""
    vendor = _lane_configs(TUNE_DIR)
    every = [path.name for pattern in ("phase_bench_*.yaml", "phase_sweep_*.yaml")
             for path in TUNE_DIR.glob(pattern)]
    fitted = [name for name in every if name not in vendor]
    assert fitted
    for name in fitted:
        simulation = yaml.safe_load((TUNE_DIR / name).read_text())["simulation"]
        assert "vendor_phase_file" not in simulation, name
        assert "vendor_device_factors" not in simulation, name


def test_lane_configs_share_the_baseline_records():
    """同模型in256全档共用基线记录；Qwen3档共用自身标定；其他prompt窗口另按各自sidecar标定。"""
    records = {name: factors for name, factors in _lane_configs(TUNE_DIR).items()
               if "_in256_" in Path(yaml.safe_load(
                   (TUNE_DIR / name).read_text())["simulation"]["vendor_phase_file"]).name
               and not re.search(r"_pp1_b\d+\.json$", Path(yaml.safe_load(
                   (TUNE_DIR / name).read_text())["simulation"]["vendor_phase_file"]).name)}
    llama = {name: factors for name, factors in records.items()
             if Path(yaml.safe_load((TUNE_DIR / name).read_text())[
                 "simulation"]["vendor_phase_file"]).name.startswith("llama2_7b_")}
    qwen = {name: factors for name, factors in records.items()
            if Path(yaml.safe_load((TUNE_DIR / name).read_text())[
                "simulation"]["vendor_phase_file"]).name.startswith("qwen3_32b_")}
    assert len(llama) == 53
    baseline = llama["phase_bench_baseline.yaml"]
    for name, factors in llama.items():
        assert factors == baseline, name
    if qwen:
        calibrated = next(iter(qwen.values()))
        assert calibrated, "Qwen3 lanes need calibrated records"
        for name, factors in qwen.items():
            assert factors == calibrated, name


def test_baseline_records_are_self_consistent():
    """两档记录各自成算：系数 = 设备周期 ÷（32 × 分析器周期），同一份设备计数，形状为 int8。"""
    baseline = _lane_configs(TUNE_DIR)["phase_bench_baseline.yaml"]
    counters = {baseline[stage]["device_counters"]["path"] for stage in baseline}
    assert len(counters) == 1
    for stage, record in baseline.items():
        assert record["shape"]["dtype"] == "int8"
        assert record["workload"]["stage"] == stage
        assert record["factor"] == pytest.approx(
            record["device_cycles"] / (record["analyzer_replicas"]
                                       * record["analyzer_cycles"]))


def test_every_vendor_lane_covers_active_stages_of_its_table():
    """每条挂厂商代价表的泳道都要给代价表的全部活跃档位登记匹配记录。

    派生合批表同时有 decode 与 prefill 两档；漏掉哪一档，模拟器都会静默
    按 1.0 缩放，合批泳道的预填充时延因此失真。
    """
    for name, factors in _lane_configs(TUNE_DIR).items():
        simulation = yaml.safe_load(
            (TUNE_DIR / name).read_text())["simulation"]
        table_path = (TUNE_DIR / simulation["vendor_phase_file"]).resolve()
        table = json.loads(table_path.read_text())
        staged = {
            item["stage"]: item
            for item in table["provenance"]["staged_profiles"]
            if item.get("stage") in ("decode", "prefill")
        }
        totals = {}
        for phase in table["vendor_phases"].values():
            stage = phase.get("stage")
            totals[stage] = totals.get(stage, 0.0) + float(
                phase.get("engine_cycles") or 0.0)
        active = sorted(stage for stage in staged if stage in totals)
        assert active, name
        for stage in active:
            assert stage in factors, f"{name} 缺少 {stage} 档记录"
            record = factors[stage]
            assert record["shape"] == staged[stage]["shape"], (
                name, stage, record["shape"], staged[stage]["shape"])
            assert record["analyzer_cycles"] == pytest.approx(
                totals[stage]), (name, stage)
            assert record["m1_sha256"] == staged[stage]["profile_json"][
                "sha256"], (name, stage)
            source = record.get("calibration_source")
            if source is not None:
                assert source["factor"] == pytest.approx(record["factor"]), (
                    name, stage)
                assert source["factor"] == pytest.approx(
                    source["device_cycles"]
                    / (source["analyzer_replicas"]
                       * source["analyzer_cycles"])), (name, stage)
