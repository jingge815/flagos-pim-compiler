"""流水线工作目录隔离：与 GeneSim 共享目录、并行运行的 ./run_all.sh 解耦。

覆盖：仿真配置里的 IR/轨迹/结果/trace 目录都指向 log_dir/work；主流程不往
genesim 的 models/results/pim_traces 落任何文件；步进函数显式传私有目录时
按私有目录读写，不传时保持旧的共享目录行为。
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest

from scripts import run_full_pipeline as rfp


def _fake_genesim(tmp_path: Path) -> tuple[Path, Path]:
    """搭一个带 conf 与轨迹的最小 genesim 目录，返回 (根, 场景 conf)。"""
    genesim = tmp_path / "genesim"
    (genesim / "conf").mkdir(parents=True)
    (genesim / "traces").mkdir()
    (genesim / "traces" / "llama2_7b.trace").write_bytes(b"trace-bytes")
    conf = genesim / "conf" / "ceva_64core_4e.yaml"
    conf.write_text("trace:\n  path: traces/llama2_7b.trace\n")
    return genesim, conf


def test_stage_trace_input_copies_and_refreshes(tmp_path) -> None:
    """轨迹复制进工作目录；共享轨迹被改写后，下一次复制跟随新内容。"""
    genesim, conf = _fake_genesim(tmp_path)
    staged = rfp.stage_trace_input(genesim, conf, tmp_path / "work" / "traces")
    assert staged.read_bytes() == b"trace-bytes"

    (genesim / "traces" / "llama2_7b.trace").write_bytes(b"regenerated")
    refreshed = rfp.stage_trace_input(genesim, conf, tmp_path / "work" / "traces")
    assert refreshed == staged
    assert refreshed.read_bytes() == b"regenerated"


def test_ceva_sim_config_without_power_does_not_resolve_genesim(
        tmp_path, monkeypatch) -> None:
    """无功耗配置不依赖 GeneSim 源码：GENESIM_ROOT 指到临时目录也能生成且不引入新键。"""
    import yaml

    from scripts import run_full_pipeline as rfp

    monkeypatch.setenv("GENESIM_ROOT", str(tmp_path / "no-src-genesim"))
    src = tmp_path / "src.yaml"
    src.write_text("scheduler: {}\ntrace:\n  path: traces/x.trace\n")
    monkeypatch.setattr(rfp, "_ACTIVE_STEM", "qwen3_32b")
    out = rfp.ceva_sim_config(src, tmp_path / "conf", tmp_path / "p.json")
    loaded = yaml.safe_load(out.read_text())
    assert "model" not in loaded
    assert "power" not in loaded


def test_ceva_sim_config_scopes_model_without_power_section(
        tmp_path, monkeypatch) -> None:
    """无 power 段的共享配置也要写入活动模型名，且不解析 GeneSim 源码。"""
    import yaml

    from scripts import run_full_pipeline as rfp

    monkeypatch.setenv("GENESIM_ROOT", str(tmp_path / "no-src-genesim"))
    source = tmp_path / "ceva_128core_4e.yaml"
    source.write_text(yaml.safe_dump({
        "model": {"name": "llama2-7b",
                  "ir_path": "models/llama2_7b_pimir.ir"},
        "scheduler": {},
        "trace": {"path": "traces/llama2_7b.trace"},
    }))
    monkeypatch.setattr(rfp, "_ACTIVE_STEM", "qwen3_32b")
    out = rfp.ceva_sim_config(source, tmp_path / "conf", tmp_path / "p.json")
    loaded = yaml.safe_load(out.read_text())
    assert loaded["model"]["name"] == "qwen3-32b"
    assert "power" not in loaded


def test_apply_power_model_scope_without_power_scopes_model_name(
        tmp_path, monkeypatch) -> None:
    """无功耗配置写入或清除模型名时不解析 GeneSim 源码。"""
    from tune._genesim import apply_power_model_scope

    monkeypatch.setenv("GENESIM_ROOT", str(tmp_path / "no-src-genesim"))
    config = {"model": {"name": "llama2-7b"}}
    apply_power_model_scope(config, None)
    assert config["model"]["name"] == ""

    disabled = {"model": {"name": "llama2-7b"},
                "power": {"enabled": False}}
    apply_power_model_scope(disabled, "qwen3-32b")
    assert disabled["model"]["name"] == "qwen3-32b"
    assert disabled["power"]["enabled"] is False

    untouched = {"scheduler": {}}
    apply_power_model_scope(untouched, "qwen3-32b")
    assert untouched == {"scheduler": {}}


def test_ceva_sim_config_scopes_power_to_active_model(tmp_path, monkeypatch) -> None:
    import yaml

    from scripts import run_full_pipeline as rfp

    source = tmp_path / "base.yaml"
    source.write_text(yaml.safe_dump({
        "model": {"ir_path": "models/llama2_7b_pimir.ir",
                  "name": "llama2-7b"},
        "power": {"enabled": True,
                  "coefficients_file": "conf/power_model_45nm_0p9v.yaml"},
        "scheduler": {"compiler_placement_file": "/tmp/x.json"},
    }))
    monkeypatch.setattr(rfp, "_ACTIVE_STEM", "qwen3_32b")
    qwen = yaml.safe_load(rfp.ceva_sim_config(
        source, tmp_path / "qwen", tmp_path / "p.json").read_text())
    assert qwen["model"]["name"] == "qwen3-32b"
    assert qwen["power"]["enabled"] is False

    monkeypatch.setattr(rfp, "_ACTIVE_STEM", "llama2_7b")
    llama = yaml.safe_load(rfp.ceva_sim_config(
        source, tmp_path / "llama", tmp_path / "p.json").read_text())
    assert llama["model"]["name"] == "llama2-7b"
    assert llama["power"]["enabled"] is True


def test_ceva_sim_config_writes_private_paths_only_when_given(tmp_path) -> None:
    """IR/结果/trace 目录只在显式给出时写入；缺省调用不引入新键。"""
    import yaml

    src = tmp_path / "src.yaml"
    src.write_text("scheduler: {}\ntrace:\n  path: traces/x.trace\n")
    conf_dir = tmp_path / "conf"

    out = rfp.ceva_sim_config(
        src, conf_dir, tmp_path / "placement.json",
        ir_path=tmp_path / "m.ir", trace_path=str(tmp_path / "t.trace"),
        results_dir=tmp_path / "res", pim_traces_dir=tmp_path / "tr")
    loaded = yaml.safe_load(out.read_text())
    assert loaded["model"]["ir_path"] == str(tmp_path / "m.ir")
    assert loaded["trace"]["path"] == str(tmp_path / "t.trace")
    assert loaded["output"]["results_dir"] == str(tmp_path / "res")
    assert loaded["output"]["pim_traces_dir"] == str(tmp_path / "tr")

    plain = yaml.safe_load(
        rfp.ceva_sim_config(src, conf_dir, tmp_path / "placement.json").read_text())
    assert "model" not in plain
    assert "output" not in plain


def _mock_steps(monkeypatch, tmp_path):
    """把重型步骤换成记录桩；step_e 记录最终仿真配置。"""
    seen = {}

    def _pimir(genesim, ir_path, log_dir, placement=None, *, models_dir=None):
        return Path(models_dir) / rfp._PIMIR_IR_NAME

    monkeypatch.setattr(rfp, "step_a_model_ir",
                        lambda *a, **k: Path(k["out_path"]))
    monkeypatch.setattr(rfp, "step_zero_pu_mapping",
                        lambda *a, **k: tmp_path / "plan.json")
    monkeypatch.setattr(rfp, "step_bcd_export",
                        lambda *a, **k: tmp_path / "placement.json")
    monkeypatch.setattr(rfp, "step_a2_refine_pimir_ir", _pimir)

    def _simulate(genesim, config, log_dir, **kwargs):
        seen["config"] = Path(config)
        return {"total_time_s": 1.0, "throughput_tokens_per_s": 1.0}

    monkeypatch.setattr(rfp, "step_e_simulate", _simulate)
    return seen


def test_main_runs_in_private_work_dir(monkeypatch, tmp_path) -> None:
    """主流程把 IR/轨迹/结果/trace 目录都锁进 log_dir/work，不碰共享目录。"""
    import yaml

    genesim, conf = _fake_genesim(tmp_path)
    monkeypatch.setattr(rfp, "genesim_root", lambda: genesim)
    monkeypatch.setattr(rfp, "resolve_scenario", lambda *a: conf)
    seen = _mock_steps(monkeypatch, tmp_path)

    logs = tmp_path / "logs"
    monkeypatch.setattr(sys, "argv", [
        "run_full_pipeline.py", "--num-stages", "4", "--log-dir", str(logs)])
    assert rfp.main() == 0

    work = logs / "work"
    cfg = yaml.safe_load(seen["config"].read_text())
    assert cfg["model"]["ir_path"] == str(work / "models" / rfp._PIMIR_IR_NAME)
    assert cfg["trace"]["path"] == str(work / "traces" / "llama2_7b.trace")
    assert cfg["output"]["results_dir"] == str(work / "results")
    assert cfg["output"]["pim_traces_dir"] == str(work / "pim_traces")
    assert (work / "traces" / "llama2_7b.trace").read_bytes() == b"trace-bytes"
    # 共享工作区一个产物都不落：并行运行的 ./run_all.sh 独占它们。
    for shared in ("models", "results", "pim_traces"):
        assert not (genesim / shared).exists(), shared


def test_main_exports_every_placement_into_its_own_dir(monkeypatch, tmp_path) -> None:
    """主流程的每一次放置导出都把产物目录指到本流程的目录。

    导出函数不给 models_dir 时落到共享的 genesim/models/，会改写别处留档仍在引用的
    产物（第 3 轮、第 8 轮各出过一次）。带方案与不带方案两种调用都要带上它。
    """
    genesim, conf = _fake_genesim(tmp_path)
    monkeypatch.setattr(rfp, "genesim_root", lambda: genesim)
    monkeypatch.setattr(rfp, "resolve_scenario", lambda *a: conf)
    _mock_steps(monkeypatch, tmp_path)
    exports = []

    def _export(num_stages, num_dpus, log_dir, **kwargs):
        exports.append((Path(log_dir), kwargs.get("models_dir")))
        return tmp_path / "placement.json"

    monkeypatch.setattr(rfp, "step_bcd_export", _export)
    for extra in ((), ("--no-pu-mapping",)):
        logs = tmp_path / f"logs{len(exports)}"
        monkeypatch.setattr(sys, "argv", [
            "run_full_pipeline.py", "--num-stages", "4", *extra,
            "--log-dir", str(logs)])
        assert rfp.main() == 0

    assert len(exports) == 2
    for log_dir, models_dir in exports:
        assert models_dir is not None, "主流程的放置导出没有给 models_dir"
        assert Path(models_dir).resolve() == (log_dir / "work" / "models").resolve()


def _trace_file(path: Path) -> None:
    """写一条来源为 pimir 的合法 trace（PIMT 头 + JSON 元数据）。"""
    meta = {"op_id": 1, "op_type": "GEMM",
            "compile_signature": {"trace_source": "pimir"}}
    body = json.dumps(meta).encode()
    header = b"PIMT" + struct.pack("<I", 1) + struct.pack("<Q", 0) \
        + struct.pack("<I", len(body))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + body)


def test_step_e_simulate_uses_private_results_and_traces(
        monkeypatch, tmp_path) -> None:
    """仿真读写私有 results/pim_traces；共享目录里的旧产物不被清理也不被读。"""
    genesim = tmp_path / "genesim"
    (genesim / "results").mkdir(parents=True)
    (genesim / "results" / "summary.json").write_text(
        json.dumps({"total_time_s": 9.0, "throughput_tokens_per_s": 9.0}))
    (genesim / "pim_traces").mkdir()
    (genesim / "pim_traces" / "op_9_GEMM.pim_trace").write_text("shared")

    private_results = tmp_path / "work" / "results"
    private_traces = tmp_path / "work" / "pim_traces"

    def fake_run(cmd, *, cwd, log_path) -> None:
        private_results.mkdir(parents=True, exist_ok=True)
        (private_results / "summary.json").write_text(json.dumps(
            {"total_time_s": 1.0, "throughput_tokens_per_s": 2.0}))
        _trace_file(private_traces / "op_1_GEMM.pim_trace")

    monkeypatch.setattr(rfp, "_genesim_sim_command", lambda *a, **k: ["true"])
    monkeypatch.setattr(rfp, "_run", fake_run)

    out = tmp_path / "copy"
    summary = rfp.step_e_simulate(
        genesim, "conf.yaml", tmp_path / "logs", label="private",
        results_dir=out, sim_results=private_results,
        trace_dir=private_traces)
    assert summary["total_time_s"] == 1.0
    assert (out / "summary.json").is_file()
    # 共享目录的旧 summary 与旧 trace 原样保留。
    shared = json.loads((genesim / "results" / "summary.json").read_text())
    assert shared["total_time_s"] == 9.0
    assert (genesim / "pim_traces" / "op_9_GEMM.pim_trace").read_text() == "shared"


def test_step_e_simulate_clears_private_dirs_before_running(
        monkeypatch, tmp_path) -> None:
    """私有结果目录里的上一轮 summary 不能冒充本轮产物（仿真中途失败时）。"""
    genesim = tmp_path / "genesim"
    genesim.mkdir()
    private_results = tmp_path / "work" / "results"
    private_results.mkdir(parents=True)
    (private_results / "summary.json").write_text(json.dumps(
        {"total_time_s": 9.0, "throughput_tokens_per_s": 9.0}))
    private_traces = tmp_path / "work" / "pim_traces"
    private_traces.mkdir(parents=True)
    (private_traces / "op_9_GEMM.pim_trace").write_text("stale")

    def fake_run(cmd, *, cwd, log_path) -> None:
        # 仿真没写出 summary（模拟中途失败）：旧产物已被清掉，不能冒充本轮结果。
        assert not private_results.exists()
        assert not private_traces.exists()
        _trace_file(private_traces / "op_1_GEMM.pim_trace")

    monkeypatch.setattr(rfp, "_genesim_sim_command", lambda *a, **k: ["true"])
    monkeypatch.setattr(rfp, "_run", fake_run)

    with pytest.raises(rfp.StepFailed, match="summary.json"):
        rfp.step_e_simulate(
            genesim, "conf.yaml", tmp_path / "logs", label="stale",
            sim_results=private_results, trace_dir=private_traces)
