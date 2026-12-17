"""run_phase_bench.sh 阶段分派的单测（与 test_run_ceva_bench 同纪律）。

用 PATH 注入的桩 python 记录 tune/sweep 实际调用：阶段解析后必须有真实
任务被执行，策略阶段按两段式分派到逐策略泳道。脚本复制到临时仓库根下
运行，分派里写的缓存目录与 responses.jsonl 都落在临时目录，不碰本仓
真实的泳道产物。
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_phase_bench.sh"
_CFG_DIR = Path(__file__).resolve().parents[1] / "examples" / "tune"
# all 阶段的全部代价表名；代价表就位时策略泳道直接进入 vendor 仿真。
_ALL_SIDECARS = ("pp32", "pp16", "pp8", "pp4", "pp2", "pp1", "tp2c",
                 "tp16_pp2", "tp8_pp4", "tp4_pp8", "in64_pp1",
                 "in512_pp1", "in2048_kv2112_pp1")

_STUB = r"""#!/bin/bash
echo "start $(date +%s.%N) $*" >> "__LOG__"
for a in "$@"; do
    if [ -n "${FAIL_CONFIG:-}" ] && [ "$a" = "$FAIL_CONFIG" ]; then
        echo "end $(date +%s.%N) $*" >> "__LOG__"; exit 3
    fi
done
if [ "$1" = scripts/export_phase_costs.py ]; then
    prev=""
    for a in "$@"; do [ "$prev" = "--out" ] && out="$a"; prev="$a"; done
    mkdir -p "$(dirname "$out")"; echo "{}" > "$out"
fi
sleep "${STUB_SLEEP:-0}"
echo "end $(date +%s.%N) $*" >> "__LOG__"
if [ "$1" = scripts/tune_pipeline.py ]; then exit "${TUNE_RC:-0}"; fi
exit 0
"""


@pytest.fixture
def bench(tmp_path, monkeypatch):
    """临时仓库根下的脚本副本 + PATH 注入的桩 python（记录每次调用）。"""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    script = repo / "scripts" / "run_phase_bench.sh"
    script.write_text(_SCRIPT.read_text())
    log = tmp_path / "calls.log"
    stub = tmp_path / "python"
    stub.write_text(_STUB.replace("__LOG__", str(log)))
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("CEVA_WORKSPACE", str(tmp_path / "ceva"))
    monkeypatch.setenv("GENESIM_ROOT", str(tmp_path / "genesim"))
    monkeypatch.setenv("DISPATCH_GAP", "0")
    return repo, log


def _run(bench, stage=None, **env):
    repo, _ = bench
    args = ["bash", str(repo / "scripts" / "run_phase_bench.sh")]
    args += [stage] if stage else []
    return subprocess.run(args, capture_output=True, text=True,
                          env={**os.environ, **env}, cwd=repo.parent)


def _lines(log, phase):
    if not log.is_file():
        return []
    return [line.split()[2:] for line in log.read_text().splitlines()
            if line.startswith(phase)]


def _calls(log):
    return _lines(log, "start")


def _raw(log, phase):
    """带时间戳的原始行：[(时刻, 参数…), …]。"""
    return [(line.split()[1], line.split()[2:])
            for line in log.read_text().splitlines()
            if line.startswith(phase)]


def _put_sidecars(bench, names):
    for name in names:
        filename = (f"{name}.json" if name.startswith("in")
                    else f"in256_{name}.json")
        sidecar = (Path(os.environ["GENESIM_ROOT"]) / "models"
                   / f"llama2_7b_vendor_phase_{filename}")
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        sidecar.write_text("{}")


def test_baseline_stage_runs_two_phase(bench):
    # 基线（tp1 pp64）同策略走两段式：sidecar 就位时直接 vendor 仿真。
    _, log = bench
    _put_sidecars(bench, ("pp32",))
    result = _run(bench, "baseline")
    assert result.returncode == 0, result.stderr
    assert _calls(log) == [["scripts/tune_pipeline.py", "--config",
                            "examples/tune/phase_bench_baseline.yaml"]]


def test_export_only_exports_sidecar_without_simulation(bench):
    # 代价表缺失：第一遍 tune（预期失败）→ 从缓存放置导出代价表 → 不跑仿真。
    repo, log = bench
    placement = (repo / "test-results/ceva-phase-bench/baseline/cache/compile"
                 / "k/attempt-1/placement.json")
    placement.parent.mkdir(parents=True)
    placement.write_text("{}")
    result = _run(bench, "baseline", EXPORT_ONLY="1", TUNE_RC="1")
    assert result.returncode == 0, result.stderr
    calls = _calls(log)
    assert [call[:2] for call in calls] == [
        ["scripts/tune_pipeline.py", "--config"],
        ["scripts/export_phase_costs.py", "--bundle"]]
    sidecar = (Path(os.environ["GENESIM_ROOT"]) / "models"
               / "llama2_7b_vendor_phase_in256_pp32.json")
    assert str(sidecar) in calls[1] and sidecar.is_file()
    # 实测块外的末尾 RMSNORM 按同型参考折算：导出命令必须带 --allow-formula，
    # 否则该算子进 gaps、导出非零退出。
    assert "--allow-formula" in calls[1]
    assert "EXPORT_ONLY" in result.stdout


def test_sweep_stage_uses_phase_best_reference(bench):
    _, log = bench
    result = _run(bench, "bandwidth")
    assert result.returncode == 0, result.stderr
    best = "test-results/ceva-phase-bench/baseline/best.json"
    assert _calls(log) == [
        ["scripts/tune_sweep.py", "--config",
         f"examples/tune/phase_sweep_{name}.yaml", "--best", best]
        for name in ("bw24", "bw50", "bw100", "bw200", "bw400",
                     "bw800", "bw1000")]


def test_strategy_stage_dispatches_per_lane(bench):
    # tp1 生产架构：策略族=机器规模维度（32/16；64=基线自带两段式）。
    # 逐策略 sidecar 已就位时直接进入 vendor 仿真（两段式的第二段）。
    _, log = bench
    _put_sidecars(bench, ("pp16", "pp8"))
    result = _run(bench, "strategy")
    assert result.returncode == 0, result.stderr
    configs = [call[2] for call in _calls(log)]
    assert configs == [
        f"examples/tune/phase_bench_strategy_pp{pp}.yaml" for pp in (16, 8)]


def test_all_full_set_not_regressed(bench):
    _, log = bench
    _put_sidecars(bench, _ALL_SIDECARS)
    result = _run(bench, "all")
    assert result.returncode == 0, result.stderr
    configs = [call[2] for call in _calls(log)]
    assert configs.count("examples/tune/phase_bench_baseline.yaml") == 1
    # 18 条两段式任务（含四条prompt新增档）+ 6 并发请求档
    # + 12 条真多 batch（整机与单颗 SMPU 各五档，各带同链参照）+ 26 条 sweep；
    # 只剩 pp1 的 B=64 按容量预期被拒，不进 all。
    assert len(configs) == 62
    assert sum("closedbatch" in name or "fitted" in name for name in configs) == 12
    assert configs.count("examples/tune/phase_bench_strategy_pp4.yaml") == 1
    assert configs.count("examples/tune/phase_bench_strategy_pp1_b32.yaml") == 1
    assert configs.count("examples/tune/phase_bench_32c_tp16_pp2.yaml") == 1


def test_jobs_runs_in_parallel_and_sweeps_wait_for_baseline(bench):
    _, log = bench
    _put_sidecars(bench, _ALL_SIDECARS)
    result = _run(bench, "all", JOBS="6", STUB_SLEEP="0.25")
    assert result.returncode == 0, result.stderr
    assert _calls(log)[0] == ["scripts/tune_pipeline.py", "--config",
                              "examples/tune/phase_bench_baseline.yaml"]
    # 同一时刻最多 JOBS 条在跑，且确实出现过并发。
    events = ([(float(stamp), 1) for stamp, _ in _raw(log, "start")]
              + [(float(stamp), -1) for stamp, _ in _raw(log, "end")])
    running = peak = 0
    for _, delta in sorted(events):
        running += delta
        peak = max(peak, running)
    assert 2 <= peak <= 6
    assert len(events) == 124
    baseline_end = float(_raw(log, "end")[0][0])
    sweep_starts = [float(stamp) for stamp, call in _raw(log, "start")
                    if any("phase_sweep_" in arg for arg in call)]
    assert len(sweep_starts) == 26
    assert all(start >= baseline_end for start in sweep_starts)
    assert "done: all (62 个任务)" in result.stdout


def test_jobs_failed_task_fails_the_stage_and_is_listed(bench):
    _, log = bench
    _put_sidecars(bench, _ALL_SIDECARS)
    result = _run(bench, "all", JOBS="4",
                  FAIL_CONFIG="examples/tune/phase_bench_batch4.yaml")
    assert result.returncode != 0
    assert "tune:phase_bench_batch4.yaml rc=3" in result.stdout
    assert len(_calls(log)) == 62  # 一条失败不拦住其余任务


def test_jobs_skips_sweeps_when_baseline_fails(bench):
    # 基线失败就没有本轮的对照锚：26 条 sweep 不发射，记为跳过并以非零退出。
    _, log = bench
    _put_sidecars(bench, _ALL_SIDECARS)
    result = _run(bench, "all", JOBS="4",
                  FAIL_CONFIG="examples/tune/phase_bench_baseline.yaml")
    assert result.returncode != 0
    assert not any("phase_sweep_" in arg for call in _calls(log) for arg in call)
    assert "跳过 sweep:phase_sweep_bw24.yaml" in result.stdout
    assert result.stdout.count("rc=skipped(基线失败)") == 26
    # 18 条两段式任务 + 6 条并发请求档 + 12 条真多 batch；真多 batch 不依赖基线，照常发射。
    assert len(_calls(log)) == 36


def test_closedbatch_stage_dispatches_both_families(bench):
    """真多 batch 阶段：整机与单颗 SMPU 各五档，各自带一条同链的组大小 1 参照。"""
    _, log = bench
    result = _run(bench, "closedbatch")
    assert result.returncode == 0, result.stderr
    configs = [call[2] for call in _calls(log)]
    assert configs == [
        f"examples/tune/phase_bench_{name}.yaml" for name in (
            "fitted64", "closedbatch2", "closedbatch4", "closedbatch8",
            "closedbatch16", "closedbatch32", "smpu_fitted_b1",
            "smpu_closedbatch2", "smpu_closedbatch4", "smpu_closedbatch8",
            "smpu_closedbatch16", "smpu_closedbatch32")]


def test_promptshapes_cover_five_distinct_workloads(bench):
    _, log = bench
    _put_sidecars(bench, _ALL_SIDECARS)
    result = _run(bench, "promptshapes")
    assert result.returncode == 0, result.stderr
    configs = [call[2] for call in _calls(log)]
    assert configs == [
        "examples/tune/phase_bench_prompt_in64_out256.yaml",
        "examples/tune/phase_bench_single_smpu_out128.yaml",
        "examples/tune/phase_bench_prompt_in256_out64.yaml",
        "examples/tune/phase_bench_prompt_in512_out32.yaml",
        "examples/tune/phase_bench_prompt_in2048_out64.yaml",
    ]


def test_prompt_shape_without_matching_sidecar_fails_closed(bench):
    _, log = bench
    result = _run(bench, "promptshapes")
    assert result.returncode != 0
    assert "禁止套用in256" in result.stderr
    assert _calls(log) == []


def test_tune_lane_clears_a_stale_journal(bench):
    """批量泳道重跑前清掉上一轮留下的调优日志，否则流水线见到日志就拒绝；缓存目录不动。"""
    repo, _ = bench
    config = repo / "examples" / "tune" / "phase_bench_batch2.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("version: 1\noutput:\n  dir: ../../test-results/ceva-phase-bench/batch-2\n")
    lane = repo / "test-results" / "ceva-phase-bench" / "batch-2"
    (lane / "cache").mkdir(parents=True)
    (lane / "responses.jsonl").write_text("{}\n")
    (lane / "cache" / "keep.txt").write_text("x")
    assert _run(bench, "batch2").returncode == 0, _run(bench, "batch2").stderr
    assert not (lane / "responses.jsonl").exists()
    assert (lane / "cache" / "keep.txt").exists()


def test_bandwidth_sweep_covers_24_to_1000_gbs():
    """带宽扫描覆盖低供给、121.5编译点、800产品点与1000假设上界。"""
    import yaml

    expected = (24, 50, 100, 200, 400, 800, 1000)
    actual = []
    for bandwidth in expected:
        cfg = yaml.safe_load(
            (_CFG_DIR / f"phase_sweep_bw{bandwidth}.yaml").read_text())
        actual.append(cfg["sweep"]["fields"]["vendor_phase_scaling"][0][
            "ddr_bandwidth_gbs"])
    assert actual == [float(value) for value in expected]


def test_clock_sweeps_anchor_on_the_750mhz_product_point():
    """时钟扫描以产品点 750 MHz 为锚：耦合扫描的片内带宽 = 800 GB/s × f ÷ 750；
    750 MHz 与基线重合，不单列，档位取 500/1000/1250。"""
    import yaml

    for lane in ("clks", "clkc"):
        for mhz in (500, 1000, 1250):
            cfg = yaml.safe_load(
                (_CFG_DIR / f"phase_sweep_{lane}{mhz}.yaml").read_text())
            scaling = cfg["sweep"]["fields"]["vendor_phase_scaling"][0]
            assert scaling["frequency_mhz"] == float(mhz)
            if lane == "clks":
                assert scaling["ddr_bandwidth_gbs"] == pytest.approx(
                    800 * mhz / 750, abs=0.1)
            else:
                assert "ddr_bandwidth_gbs" not in scaling
        assert not (_CFG_DIR / f"phase_sweep_{lane}750.yaml").exists()


def test_unknown_stage_fails_nonzero(bench):
    assert _run(bench, "nope").returncode != 0


def test_every_task_has_existing_config():
    text = _SCRIPT.read_text()
    import re
    tasks = re.findall(
        r"(?:tune|sweep|strategy):("
        r"phase_[a-z0-9_.-]+\.yaml|32c[248]|tp2c"
        r"|prompt(?:64|256|512|2048)"
        r"|\d+(?:single|b32|b16|b1|out128)?)", text)
    configs = {
        "32single": "phase_bench_single.yaml",
        "32": "phase_bench_baseline.yaml",
        "1b32": "phase_bench_strategy_pp1_b32.yaml",
        "1b16": "phase_bench_strategy_pp1_b16.yaml",
        "1b1": "phase_bench_strategy_pp1_b1.yaml",
        "1out128": "phase_bench_single_smpu_out128.yaml",
        "prompt64": "phase_bench_prompt_in64_out256.yaml",
        "prompt256": "phase_bench_prompt_in256_out64.yaml",
        "prompt512": "phase_bench_prompt_in512_out32.yaml",
        "prompt2048": "phase_bench_prompt_in2048_out64.yaml",
        "tp2c": "phase_bench_tp2_contrast.yaml",
        "32c2": "phase_bench_32c_tp16_pp2.yaml",
        "32c4": "phase_bench_32c_tp8_pp4.yaml",
        "32c8": "phase_bench_32c_tp4_pp8.yaml",
    }
    for task in tasks:
        if task.endswith(".yaml"):
            name = task
        elif task in configs:
            name = configs[task]
        else:
            name = f"phase_bench_strategy_pp{task}.yaml"
        assert (_CFG_DIR / name).is_file(), task
    assert {"32c2", "32c4", "32c8", "1b32"} <= set(tasks)
