"""run_phase_bench.sh 阶段分派的单测（与 test_run_ceva_bench 同纪律）。

用 PATH 注入的桩 python 记录 tune/sweep 实际调用：阶段解析后必须有真实
任务被执行，策略阶段按两段式分派到逐策略泳道。
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_phase_bench.sh"
_CFG_DIR = Path(__file__).resolve().parents[1] / "examples" / "tune"


@pytest.fixture
def call_log(tmp_path, monkeypatch):
    """PATH 注入桩 python：记录每次 tune/sweep 的完整参数。"""
    log = tmp_path / "calls.log"
    stub = tmp_path / "python"
    stub.write_text(f'#!/bin/bash\necho "$*" >> "{log}"\nexit 0\n')
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    return log


def _run(stage=None):
    args = ["bash", str(_SCRIPT)] + ([stage] if stage else [])
    return subprocess.run(args, capture_output=True, text=True)


def _invocations(log):
    if not log.is_file():
        return []
    return [line.split() for line in log.read_text().splitlines()
            if line.strip()]


def test_baseline_stage_runs_two_phase(call_log, tmp_path, monkeypatch):
    # 基线（tp1 pp64）同策略走两段式：sidecar 就位时直接 vendor 仿真。
    monkeypatch.setenv("GENESIM_ROOT", str(tmp_path))
    sidecar = tmp_path / "models" / "llama2_7b_vendor_phase_in256_pp32.json"
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text("{}")
    result = _run("baseline")
    assert result.returncode == 0, result.stderr
    calls = _invocations(call_log)
    assert calls == [["scripts/tune_pipeline.py", "--config",
                      "examples/tune/phase_bench_baseline.yaml"]]


def test_sweep_stage_uses_phase_best_reference(call_log):
    result = _run("bandwidth")
    assert result.returncode == 0, result.stderr
    calls = _invocations(call_log)
    assert calls == [["scripts/tune_sweep.py", "--config",
                      "examples/tune/phase_sweep_bw24.yaml",
                      "--best",
                      "test-results/ceva-phase-bench/baseline/best.json"],
                     ["scripts/tune_sweep.py", "--config",
                      "examples/tune/phase_sweep_bw50.yaml",
                      "--best",
                      "test-results/ceva-phase-bench/baseline/best.json"],
                     ["scripts/tune_sweep.py", "--config",
                      "examples/tune/phase_sweep_bw100.yaml",
                      "--best",
                      "test-results/ceva-phase-bench/baseline/best.json"]]


def test_strategy_stage_dispatches_per_lane(call_log, tmp_path, monkeypatch):
    # tp1 生产架构：策略族=机器规模维度（32/16；64=基线自带两段式）。
    # 逐策略 sidecar 已就位时直接进入 vendor 仿真（两段式的第二段）。
    monkeypatch.setenv("GENESIM_ROOT", str(tmp_path))
    for pp in (16, 8):
        sidecar = tmp_path / "models" / f"llama2_7b_vendor_phase_in256_pp{pp}.json"
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        sidecar.write_text("{}")
    result = _run("strategy")
    assert result.returncode == 0, result.stderr
    configs = [call[2] for call in _invocations(call_log)]
    assert configs == [
        f"examples/tune/phase_bench_strategy_pp{pp}.yaml"
        for pp in (16, 8)]


def test_all_full_set_not_regressed(call_log, tmp_path, monkeypatch):
    monkeypatch.setenv("GENESIM_ROOT", str(tmp_path))
    for name in ("pp32", "pp16", "pp8", "pp4", "pp2", "pp1", "tp2c"):
        sidecar = tmp_path / "models" / f"llama2_7b_vendor_phase_in256_{name}.json"
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        sidecar.write_text("{}")
    result = _run("all")
    assert result.returncode == 0, result.stderr
    configs = [call[2] for call in _invocations(call_log)]
    assert configs.count("examples/tune/phase_bench_baseline.yaml") == 1
    assert len(configs) == 37  # 9 两段式任务 + 6 批量档 + 22 sweep 任务；pp1 的 B=64、B=32 档预期被拒不进 all
    assert configs.count("examples/tune/phase_bench_batch128.yaml") == 1


def test_unknown_stage_fails_nonzero():
    assert _run("nope").returncode != 0


def test_every_task_has_existing_config():
    text = _SCRIPT.read_text()
    import re
    tasks = re.findall(r"(?:tune|sweep|strategy):(phase_[a-z0-9_.-]+\.yaml|\d+(?:single|b32|b16|b1|out128)?|tp2c)",
                       text)
    for task in tasks:
        if task.endswith(".yaml"):
            assert (_CFG_DIR / task).is_file(), task
        elif task == "32single":
            assert (_CFG_DIR / "phase_bench_single.yaml").is_file()
        elif task == "32":
            assert (_CFG_DIR / "phase_bench_baseline.yaml").is_file()
        elif task == "1b32":
            assert (_CFG_DIR / "phase_bench_strategy_pp1_b32.yaml").is_file()
        elif task == "1b16":
            assert (_CFG_DIR / "phase_bench_strategy_pp1_b16.yaml").is_file()
        elif task == "1b1":
            assert (_CFG_DIR / "phase_bench_strategy_pp1_b1.yaml").is_file()
        elif task == "1out128":
            assert (_CFG_DIR / "phase_bench_single_smpu_out128.yaml").is_file()
        elif task == "tp2c":
            assert (_CFG_DIR / "phase_bench_tp2_contrast.yaml").is_file()
        else:
            assert (_CFG_DIR / f"phase_bench_strategy_pp{task}.yaml").is_file()
