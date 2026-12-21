"""run_phase_bench.sh 阶段分派的单测（与 test_run_ceva_bench 同纪律）。

用 PATH 注入的桩 python 记录 tune/sweep 实际调用：阶段解析后必须有真实
任务被执行，策略阶段按两段式分派到逐策略泳道。脚本复制到临时仓库根下
运行，分派里写的缓存目录与 responses.jsonl 都落在临时目录，不碰本仓
真实的泳道产物。
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_phase_bench.sh"
_CFG_DIR = Path(__file__).resolve().parents[1] / "examples" / "tune"
# all 阶段的全部代价表名；代价表就位时策略泳道直接进入 vendor 仿真。
_ALL_SIDECARS = ("pp32", "pp16", "pp8", "pp4", "pp2", "pp1", "tp2c",
                 "tp16_pp2", "tp8_pp4", "tp4_pp8", "in64_pp1",
                 "in512_pp1", "in2048_kv2112_pp1",
                 "pp1_b2", "pp1_b4", "pp1_b8", "pp1_b16")

_STUB = r"""#!/bin/bash
echo "start $(date +%s.%N) $*" >> "__LOG__"
for a in "$@"; do
    if [ -n "${FAIL_CONFIG:-}" ] && [ "$a" = "$FAIL_CONFIG" ]; then
        echo "end $(date +%s.%N) $*" >> "__LOG__"; exit 3
    fi
done
if [ "$1" = scripts/export_phase_costs.py ] || [ "$1" = scripts/derive_closed_batch_vendor_table.py ]; then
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


_PROFILE1 = ("env/gc_w20/python/raw_profilers/"
             "profile_relay2gml_graph_08-12-184748_2454545_135096147842368.json")
_LOG1 = "env/gc_w20/python/logs/cdnn_net_logger_08_18_47_43_425329/main.log"
_PROFILE2 = ("env/gc_w21/python/raw_profilers/"
             "profile_relay2gml_graph_08-12-184855_2455154_124788695881024.json")
_LOG2 = "env/gc_w21/python/logs/cdnn_net_logger_08_18_48_07_253644/main.log"
_PROFILE512 = ("env/gc_w10/python/raw_profilers/"
               "profile_relay2gml_graph_10-12-205948_2841259_131067270542656.json")
_LOG512 = "env/gc_w10/python/logs/cdnn_net_logger_10_20_58_54_734282/main.log"
_PROFILE2048_DEC = ("env/gc_w10/python/raw_profilers/"
                    "profile_relay2gml_graph_10-12-220123_2919907_133135759742784.json")
_LOG2048_DEC = "env/gc_w10/python/logs/cdnn_net_logger_10_22_01_18_319938/main.log"
_PROFILE2048_PRE = ("env/gc_w32/python/raw_profilers/"
                    "profile_relay2gml_graph_12-12-020032_861716_137148775233344.json")
_LOG2048_PRE = "env/gc_w32/python/logs/cdnn_net_logger_12_01_57_29_738856/main.log"

# 长窗口泳道各自声明的图包与两档分析输出；夹具按真实窗口形状构造代价表。
_LONG_WINDOW_LANES = {
    "in512_pp1": {
        "decode_bundle": "ours_20261126",
        "prefill_bundle": "ours_in512_prompt_20261210",
        "decode": (_PROFILE1, _LOG1,
                   {"query_tokens": 1, "kv_slots": 1024, "dtype": "int8"}),
        "prefill": (_PROFILE512, _LOG512,
                    {"query_tokens": 512, "kv_slots": 512, "dtype": "int8"}),
    },
    "in2048_kv2112_pp1": {
        "decode_bundle": "ours_kv2112_decode_probe_20261210",
        "prefill_bundle": "ours_in2048_prompt_20261210",
        "decode": (_PROFILE2048_DEC, _LOG2048_DEC,
                   {"query_tokens": 1, "kv_slots": 2112, "dtype": "int8"}),
        "prefill": (_PROFILE2048_PRE, _LOG2048_PRE,
                    {"query_tokens": 2048, "kv_slots": 2048, "dtype": "int8"}),
    },
}
_SIDECAR_ROOTS = {
    "pp32": ["baseline"], "pp16": ["strategy-pp16"], "pp8": ["strategy-pp8"],
    "pp4": ["strategy-pp4"], "pp2": ["strategy-pp2"],
    "pp1": ["strategy-pp1", "strategy-pp1-b32", "strategy-pp1-b16",
            "strategy-pp1-b1", "single-smpu-out128",
            "prompt-in64-out256", "prompt-in256-out64"],
    "tp2c": ["strategy-tp2-contrast"],
    "tp16_pp2": ["strategy-32c-tp16_pp2"],
    "tp8_pp4": ["strategy-32c-tp8_pp4"],
    "tp4_pp8": ["strategy-32c-tp4_pp8"],
    "in64_pp1": ["prompt-in64-out256"],
    "in512_pp1": ["prompt-in512-out32"],
    "in2048_kv2112_pp1": ["prompt-in2048-out64"],
    "pp1_b2": ["smpu-vclosedbatch-2", "smpu-vclosedbatch-2-f747"],
    "pp1_b4": ["smpu-vclosedbatch-4", "smpu-vclosedbatch-4-f747"],
    "pp1_b8": ["smpu-vclosedbatch-8", "smpu-vclosedbatch-8-f747"],
    "pp1_b16": ["smpu-vclosedbatch-16", "smpu-vclosedbatch-16-f747"],
}


def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bundle_digest(bundle: str) -> str:
    import hashlib

    return hashlib.sha256(bundle.encode()).hexdigest()


def _arg_values(call, flag: str) -> list[str]:
    return [call[index + 1] for index, arg in enumerate(call[:-1])
            if arg == flag]


def _sidecar_file(name: str) -> Path:
    gs = Path(os.environ["GENESIM_ROOT"])
    filename = (f"{name}.json" if name.startswith("in")
                else f"in256_{name}.json")
    return gs / "models" / f"llama2_7b_vendor_phase_{filename}"


def _ensure_common_inputs():
    """写入普通成本导出所需的 bundle、M1/M3 夹具文件与摘要。"""
    ws = Path(os.environ["CEVA_WORKSPACE"])
    gs = Path(os.environ["GENESIM_ROOT"])
    for rel, content in (
            (_PROFILE1, '{"configuration":{"model path":"p1"}}'),
            (_LOG1, "log1"), (_PROFILE2, '{"configuration":{"model path":"p2"}}'),
            (_LOG2, "log2"),
            (_PROFILE512, '{"configuration":{"model path":"p512"}}'),
            (_LOG512, "log512"),
            (_PROFILE2048_DEC, '{"configuration":{"model path":"p2048d"}}'),
            (_LOG2048_DEC, "log2048d"),
            (_PROFILE2048_PRE, '{"configuration":{"model path":"p2048p"}}'),
            (_LOG2048_PRE, "log2048p")):
        path = ws / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    for bundle in ("ours_20261126", "ours_in256_20261129",
                   "ours_in512_prompt_20261210",
                   "ours_in2048_prompt_20261210",
                   "ours_kv2112_decode_probe_20261210"):
        path = ws / "bundles" / bundle / "bundle.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(
            {"generation_digest": _bundle_digest(bundle),
             "opcompiler_revision": "rev"}))
    return ws, gs


def _derived_inputs(group: int) -> tuple[Path, Path]:
    ws, gs = _ensure_common_inputs()
    base_path = gs / "models" / "llama2_7b_vendor_phase_in256_pp1.json"
    base_path.parent.mkdir(parents=True, exist_ok=True)
    if not base_path.is_file():
        base_path.write_text(json.dumps({"marker": "base"}))
    decode_path = gs / "models" / f"llama2_7b_vendor_phase_decode_b{group}.json"
    bundle_dir = ws / "bundles" / f"vcb{group}"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    digest = f"{group:064x}"
    (bundle_dir / "bundle.json").write_text(json.dumps(
        {"generation_digest": digest}))
    profile = (ws / _PROFILE1).resolve()
    log = (ws / _LOG1).resolve()
    raw = {
        "schema_version": "vendor-phase-v3",
        "provenance": {
            "gml_bundle": {"path": str(bundle_dir.resolve()),
                           "generation_digest": digest},
            "profile_json": {"path": str(profile), "sha256": _sha(profile)},
            "main_log": {"path": str(log), "sha256": _sha(log)},
            "staged_profiles": [{
                "stage": "decode",
                "profile_json": {"path": str(profile), "sha256": _sha(profile)},
                "main_log": {"path": str(log), "sha256": _sha(log)},
                "configuration": {"frequency_mhz": 750.0,
                                  "cycle_period_ns": 1.3333333333},
                "hardware_context": {"engine_spec": "8k"},
                "shape": {"query_tokens": group, "kv_slots": 1024,
                          "dtype": "int8"}}],
        },
    }
    decode_path.write_text(json.dumps(raw))
    return base_path, decode_path


def _write_fresh_sidecar(bench, name: str) -> None:
    ws, gs = _ensure_common_inputs()
    target = _sidecar_file(name)
    target.parent.mkdir(parents=True, exist_ok=True)
    pimir = {"0": "a" * 64}
    group = None
    if name.startswith("pp1_b") and name[5:].isdigit():
        group = int(name[5:])
    if group is not None:
        base_path, decode_path = _derived_inputs(group)
        raw = json.loads(decode_path.read_text())
        prov = json.loads(json.dumps(raw["provenance"]))
        prov["opcompiler"] = {"pimir_sha256_by_op": pimir,
                              "bundle_opcompiler_revision": "rev"}
        decode_item = prov["staged_profiles"][0]
        prefill_item = {
            "stage": "prefill",
            "shape": {"query_tokens": 256 * group, "kv_slots": 256,
                      "dtype": "int8"},
            "profile_json": prov["profile_json"],
            "main_log": prov["main_log"],
            "configuration": {"frequency_mhz": 750.0,
                              "cycle_period_ns": 1.3333333333},
            "hardware_context": {"engine_spec": "8k"},
        }
        prov["staged_profiles"] = [decode_item, prefill_item]
        prov["derivation"] = {
            "group": group,
            "source_base_table": {"path": str(base_path.resolve()),
                                  "sha256": _sha(base_path)},
            "source_decode_table": {"path": str(decode_path.resolve()),
                                    "sha256": _sha(decode_path)},
        }
        table = {"schema_version": "vendor-phase-v3", "provenance": prov}
    else:
        lane = _LONG_WINDOW_LANES.get(name, {
            "decode_bundle": "ours_20261126",
            "decode": (_PROFILE1, _LOG1,
                       {"query_tokens": 1, "kv_slots": 1024, "dtype": "int8"}),
            "prefill": (_PROFILE2, _LOG2,
                        {"query_tokens": 256, "kv_slots": 256, "dtype": "int8"}),
        })
        bundle = (ws / "bundles" / lane["decode_bundle"]).resolve()
        manifest = json.loads((bundle / "bundle.json").read_text())
        staged = []
        for stage in ("decode", "prefill"):
            rel_profile, rel_log, shape = lane[stage]
            profile = (ws / rel_profile).resolve()
            log = (ws / rel_log).resolve()
            staged.append({
                "stage": stage,
                "profile_json": {"path": str(profile), "sha256": _sha(profile)},
                "main_log": {"path": str(log), "sha256": _sha(log)},
                "configuration": {"frequency_mhz": 750.0,
                                  "cycle_period_ns": 1.3333333333},
                "hardware_context": {"engine_spec": "8k"},
                "shape": shape,
            })
        table = {
            "schema_version": "vendor-phase-v3",
            "provenance": {
                "opcompiler": {
                    "pimir_sha256_by_op": pimir,
                    "bundle_opcompiler_revision": "rev"},
                "gml_bundle": {
                    "path": str(bundle),
                    "generation_digest": manifest["generation_digest"]},
                "staged_profiles": staged,
            },
        }
    target.write_text(json.dumps(table))


def _ensure_attempt(bench, root_rel: str, *, compile_key: str = "k",
                    attempt: str = "attempt-1") -> Path:
    repo, _ = bench
    root = repo / "test-results" / "ceva-phase-bench" / root_rel
    attempt_dir = root / "cache" / "compile" / compile_key / attempt
    attempt_dir.mkdir(parents=True, exist_ok=True)
    pimir = {"0": "a" * 64}
    (attempt_dir / "placement.json").write_text(json.dumps(
        {"operators": {"0": {"pimir_sha256": pimir["0"]}}}))
    (attempt_dir / "refined.ir").write_text("{}")
    (attempt_dir / "artifacts.json").write_text(json.dumps(
        {"compile_key": compile_key}))
    (root / "rounds.jsonl").write_text(json.dumps({
        "sequence": 0, "compile_key": compile_key, "status": "error",
        "paths": {"compile_dir": str(attempt_dir)}}) + "\n")
    return attempt_dir


def _put_sidecars(bench, names):
    for name in names:
        _write_fresh_sidecar(bench, name)
        for root_rel in _SIDECAR_ROOTS.get(name, ()):
            _ensure_attempt(bench, root_rel)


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
    placement.write_text(json.dumps(
        {"operators": {"0": {"pimir_sha256": "a" * 64}}}))
    placement.with_name("refined.ir").write_text("{}")
    (placement.parents[4] / "rounds.jsonl").write_text(json.dumps({
        "compile_key": "k", "status": "error",
        "paths": {"compile_dir": str(placement.parent)}}) + "\n")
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
    # 18 条两段式任务（含四条prompt新增档）+ 8 条厂商链合批任务 + 6 并发请求档
    # + 12 条真多 batch（整机与单颗 SMPU 各五档，各带同链参照）+ 25 条 sweep；
    # 只剩 pp1 的 B=64 按容量预期被拒，relaydirect 泳道取消，不进 all。
    assert len(configs) == 69
    assert sum(("closedbatch" in name or "fitted" in name)
               and "vclosedbatch" not in name for name in configs) == 12
    assert sum("vclosedbatch" in name for name in configs) == 8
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
    assert len(events) == 138
    baseline_end = float(_raw(log, "end")[0][0])
    sweep_starts = [float(stamp) for stamp, call in _raw(log, "start")
                    if any("phase_sweep_" in arg for arg in call)]
    assert len(sweep_starts) == 25
    assert all(start >= baseline_end for start in sweep_starts)
    assert "done: all (69 个任务)" in result.stdout


def test_jobs_failed_task_fails_the_stage_and_is_listed(bench):
    _, log = bench
    _put_sidecars(bench, _ALL_SIDECARS)
    result = _run(bench, "all", JOBS="4",
                  FAIL_CONFIG="examples/tune/phase_bench_batch4.yaml")
    assert result.returncode != 0
    assert "tune:phase_bench_batch4.yaml rc=3" in result.stdout
    assert len(_calls(log)) == 69  # 一条失败不拦住其余任务


def test_jobs_skips_sweeps_when_baseline_fails(bench):
    # 基线失败就没有本轮的对照锚：25 条 sweep 不发射，记为跳过并以非零退出。
    _, log = bench
    _put_sidecars(bench, _ALL_SIDECARS)
    result = _run(bench, "all", JOBS="4",
                  FAIL_CONFIG="examples/tune/phase_bench_baseline.yaml")
    assert result.returncode != 0
    assert not any("phase_sweep_" in arg for call in _calls(log) for arg in call)
    assert "跳过 sweep:phase_sweep_bw24.yaml" in result.stdout
    assert result.stdout.count("rc=skipped(基线失败)") == 25
    # 共享 in256_pp32 代价表的 strategy:32single 等生产者失败后跳过；
    # 其余两段式、厂商链合批、并发请求档与真多 batch 照常发射。
    assert "跳过 strategy:32single：前置 strategy:32 失败" in result.stdout
    assert len(_calls(log)) == 43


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
        r"|vc(?:f)?(?:2|4|8|16)"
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
        **{f"vc{g}": f"phase_bench_smpu_vclosedbatch{g}.yaml"
           for g in (2, 4, 8, 16)},
        **{f"vcf{g}": f"phase_bench_smpu_vclosedbatch{g}_f747.yaml"
           for g in (2, 4, 8, 16)},
    }
    for task in tasks:
        if task.endswith(".yaml"):
            name = task
        elif task in configs:
            name = configs[task]
        else:
            name = f"phase_bench_strategy_pp{task}.yaml"
        assert (_CFG_DIR / name).is_file(), task
    assert {"32c2", "32c4", "32c8", "1b32",
            "vc2", "vcf16"} <= set(tasks)


def test_task_table_adds_smallgraph_commfree_and_drops_relaydirect():
    """任务表增小图门禁与通信免费阶段，合批厂商链八任务入表，relaydirect 删除。"""
    text = _SCRIPT.read_text()
    assert '[smallgraph]="smallgraph"' in text
    assert '[commfree]="sweep:phase_sweep_commfree.yaml"' in text
    assert "[commrelay]" not in text
    assert "phase_sweep_relaydirect" not in text
    assert not (_CFG_DIR / "phase_sweep_relaydirect.yaml").exists()
    assert "[smpuvclosedbatch]=" in text
    for task in ("vc2", "vc4", "vc8", "vc16",
                 "vcf2", "vcf4", "vcf8", "vcf16"):
        assert task in text


def test_commfree_stage_runs_only_the_commfree_sweep(bench):
    _, log = bench
    result = _run(bench, "commfree")
    assert result.returncode == 0, result.stderr
    assert _calls(log) == [[
        "scripts/tune_sweep.py", "--config",
        "examples/tune/phase_sweep_commfree.yaml", "--best",
        "test-results/ceva-phase-bench/baseline/best.json"]]


def _prepare_vendor_batch(bench):
    """为八条单颗厂商链合批任务准备配置和已缓存的放置产物。"""
    repo, _ = bench
    repo_cfg = repo / "examples" / "tune"
    repo_cfg.mkdir(parents=True)
    roots = {}
    for g in (2, 4, 8, 16):
        for suffix, sub in (("", "smpu-vclosedbatch-%d" % g),
                            ("_f747", "smpu-vclosedbatch-%d-f747" % g)):
            name = f"phase_bench_smpu_vclosedbatch{g}{suffix}.yaml"
            root = f"../../test-results/ceva-phase-bench/{sub}"
            (repo_cfg / name).write_text(
                f"version: 1\noutput:\n  dir: {root}\n")
            roots[(g, suffix)] = repo / "test-results" / "ceva-phase-bench" / sub
    for key, root in roots.items():
        attempt = root / "cache" / "compile" / "k" / "attempt-1"
        attempt.mkdir(parents=True)
        (attempt / "placement.json").write_text(json.dumps(
            {"operators": {"0": {"pimir_sha256": "a" * 64}}}))
        (attempt / "refined.ir").write_text("{}")
        (attempt / "artifacts.json").write_text(json.dumps(
            {"compile_key": "k"}))
        (root / "rounds.jsonl").write_text(json.dumps({
            "compile_key": "k", "status": "error",
            "paths": {"compile_dir": str(attempt)}}) + "\n")
    return repo, roots


def test_vendor_closed_batch_stage_derives_tables_between_passes(bench, monkeypatch):
    """合批厂商链泳道两遍之间跑派生脚本，输入第一遍缓存放置与解码原始表。"""
    repo, roots = _prepare_vendor_batch(bench)
    _, log = bench
    result = _run(bench, "smpuvclosedbatch")
    assert result.returncode == 0, result.stderr
    calls = _calls(log)
    derives = [call for call in calls
               if call and call[0] == "scripts/derive_closed_batch_vendor_table.py"]
    assert len(derives) == 4
    genesim = Path(os.environ["GENESIM_ROOT"])
    ceva = Path(os.environ["CEVA_WORKSPACE"])
    for g, call in zip((2, 4, 8, 16), derives):
        args = dict(zip(call[1::2], call[2::2]))
        assert args["--group"] == str(g)
        assert args["--base"] == str(
            genesim / "models" / "llama2_7b_vendor_phase_in256_pp1.json")
        assert args["--decode"] == str(
            genesim / "models" / f"llama2_7b_vendor_phase_decode_b{g}.json")
        assert args["--bundle"] == str(ceva / "bundles" / f"vcb{g}")
        assert args["--placement"].endswith("/attempt-1/placement.json")
        assert args["--ir"].endswith("/attempt-1/refined.ir")
        assert args["--out"] == str(
            genesim / "models" /
            f"llama2_7b_vendor_phase_in256_pp1_b{g}.json")
    # 每条任务两遍 tune，四条敏感性变体复用派生表只跑一遍。
    tunes = [call[2] for call in calls
             if call and call[0] == "scripts/tune_pipeline.py"]
    assert tunes.count(
        "examples/tune/phase_bench_smpu_vclosedbatch2.yaml") == 2
    assert tunes.count(
        "examples/tune/phase_bench_smpu_vclosedbatch2_f747.yaml") == 1
    assert len(tunes) == 12


def test_vendor_closed_batch_parallel_derives_once_and_waits(bench):
    """并行阶段每条泳道只派生一次表，敏感性变体等基础泳道完成后再发射。"""
    _prepare_vendor_batch(bench)
    _, log = bench
    result = _run(bench, "smpuvclosedbatch", JOBS="8", STUB_SLEEP="0.1")
    assert result.returncode == 0, result.stderr
    raw_starts, raw_ends = _raw(log, "start"), _raw(log, "end")
    derives = [call for _, call in raw_starts
               if call and call[0] ==
               "scripts/derive_closed_batch_vendor_table.py"]
    assert len(derives) == 4
    groups = []
    for call in derives:
        args = dict(zip(call[1::2], call[2::2]))
        groups.append(args["--group"])
    assert sorted(groups) == ["16", "2", "4", "8"]
    for g in (2, 4, 8, 16):
        base_cfg = (
            f"examples/tune/phase_bench_smpu_vclosedbatch{g}.yaml")
        variant_cfg = (
            f"examples/tune/phase_bench_smpu_vclosedbatch{g}_f747.yaml")
        base_starts = [float(stamp) for stamp, call in raw_starts
                       if base_cfg in call]
        base_ends = [float(stamp) for stamp, call in raw_ends
                     if base_cfg in call]
        variant_starts = [float(stamp) for stamp, call in raw_starts
                          if variant_cfg in call]
        assert len(base_starts) == 2, base_cfg
        assert len(variant_starts) == 1, variant_cfg
        assert variant_starts[0] >= max(base_ends) - 1e-6, (g, base_ends)
        variants = [call for _, call in raw_starts if variant_cfg in call]
        assert variants and variants[0][0] == "scripts/tune_pipeline.py"


def test_vendor_closed_batch_variant_skipped_when_base_fails(bench):
    """基础泳道失败时敏感性变体不发射，并记录跳过原因。"""
    _prepare_vendor_batch(bench)
    _, log = bench
    result = _run(
        bench, "smpuvclosedbatch", JOBS="4",
        FAIL_CONFIG="examples/tune/phase_bench_smpu_vclosedbatch2.yaml")
    assert result.returncode != 0
    assert "跳过 strategy:vcf2" in result.stdout
    assert not any(
        "examples/tune/phase_bench_smpu_vclosedbatch2_f747.yaml" in arg
        for call in _calls(log) for arg in call)


def test_export_only_re_exports_existing_sidecar(bench):
    """已有代价表时 EXPORT_ONLY 仍强制重导，不被文件存在条件跳过。"""
    _put_sidecars(bench, ("pp32",))
    _, log = bench
    target = _sidecar_file("pp32")
    target.write_text('{"marker": "old"}')
    result = _run(bench, "baseline", EXPORT_ONLY="1")
    assert result.returncode == 0, result.stderr
    calls = _calls(log)
    exports = [call for call in calls
               if call and call[0] == "scripts/export_phase_costs.py"]
    assert len(exports) == 1
    assert not any(call and call[0] == "scripts/tune_pipeline.py"
                   for call in calls)
    assert target.read_text().strip() == "{}"


def test_stale_sidecar_normal_run_reexports_before_simulation(bench):
    """普通运行复用旧表前核对摘要，不一致时重新导出再仿真。"""
    _put_sidecars(bench, ("pp32",))
    _, log = bench
    _sidecar_file("pp32").write_text('{"marker": "old"}')
    result = _run(bench, "baseline")
    assert result.returncode == 0, result.stderr
    calls = _calls(log)
    assert [call[0] for call in calls] == [
        "scripts/export_phase_costs.py", "scripts/tune_pipeline.py"]


def test_stale_derived_tables_are_rederived_in_smpuv_stage(bench):
    """预放旧 bG 派生表后跑 smpuvclosedbatch 仍重派四份表并仿真。"""
    _prepare_vendor_batch(bench)
    _, log = bench
    targets = {}
    for g in (2, 4, 8, 16):
        target = _sidecar_file(f"pp1_b{g}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('{"marker": "old"}')
        targets[g] = target
    result = _run(bench, "smpuvclosedbatch")
    assert result.returncode == 0, result.stderr
    calls = _calls(log)
    derives = [call for call in calls
               if call and call[0] ==
               "scripts/derive_closed_batch_vendor_table.py"]
    assert len(derives) == 4
    assert all(target.read_text().strip() == "{}" for target in targets.values())


def test_shared_sidecar_missing_exports_once_without_overlap(bench):
    """all 缺共享 in256_pp1.json 且并行时只导出一次、无重叠写。"""
    names = [name for name in _ALL_SIDECARS if name != "pp1"]
    _put_sidecars(bench, names)
    _ensure_attempt(bench, "strategy-pp1-b32")
    _, log = bench
    result = _run(bench, "all", JOBS="18", STUB_SLEEP="0.02")
    assert result.returncode == 0, result.stderr
    calls = _calls(log)
    exports = [call for call in calls
               if call and call[0] == "scripts/export_phase_costs.py"
               and "--out" in call
               and str(_sidecar_file("pp1")) in call]
    assert len(exports) == 1
    # 导出进程只有一次，开始与结束各一次且不重叠。
    starts = [stamp for stamp, call in _raw(log, "start")
              if call and str(_sidecar_file("pp1")) in call
              and call[0] == "scripts/export_phase_costs.py"]
    ends = [stamp for stamp, call in _raw(log, "end")
            if call and str(_sidecar_file("pp1")) in call
            and call[0] == "scripts/export_phase_costs.py"]
    assert len(starts) == len(ends) == 1
    assert float(ends[0]) >= float(starts[0])


def test_declared_compile_identity_selects_attempt_over_mtime(bench):
    """缓存目录多个时间戳时按声明 compile_key 的放置导出，不按修改时间猜。"""
    import os as _os

    repo, log = bench
    root = repo / "test-results" / "ceva-phase-bench" / "baseline"
    declared = root / "cache" / "compile" / "declared" / "attempt-decl"
    other = root / "cache" / "compile" / "other" / "attempt-other"
    for attempt, key in ((declared, "declared"), (other, "other")):
        attempt.mkdir(parents=True)
        (attempt / "placement.json").write_text(json.dumps(
            {"operators": {"0": {"pimir_sha256": "a" * 64}}}))
        (attempt / "refined.ir").write_text("{}")
        (attempt / "artifacts.json").write_text(json.dumps(
            {"compile_key": key}))
    _os.utime(declared, (1000, 1000))
    _os.utime(other, (9_999_999_999, 9_999_999_999))
    (root / "rounds.jsonl").write_text(json.dumps({
        "compile_key": "declared", "status": "error",
        "paths": {"compile_dir": str(declared)}}) + "\n")
    target = _sidecar_file("pp32")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text('{"marker": "old"}')
    result = _run(bench, "baseline", EXPORT_ONLY="1")
    assert result.returncode == 0, result.stderr
    exports = [call for call in _calls(log)
               if call and call[0] == "scripts/export_phase_costs.py"]
    assert len(exports) == 1
    args = dict(zip(exports[0][1::2], exports[0][2::2]))
    assert args["--placement"] == str(declared / "placement.json")
    assert args["--placement"] != str(other / "placement.json")


@pytest.mark.parametrize("name", ["in512_pp1", "in2048_kv2112_pp1"])
def test_long_window_fresh_sidecar_survives_normal_run(bench, name):
    """长窗口合法代价表在普通运行中按自身来源判为新鲜，不被重导。"""
    _put_sidecars(bench, _ALL_SIDECARS)
    _, log = bench
    target = _sidecar_file(name)
    before = target.read_bytes()
    result = _run(bench, "promptshapes")
    assert result.returncode == 0, result.stderr
    assert target.read_bytes() == before
    exports = [call for call in _calls(log)
               if call and call[0] == "scripts/export_phase_costs.py"]
    assert exports == []


@pytest.mark.parametrize("name", ["in512_pp1", "in2048_kv2112_pp1"])
def test_export_only_reexports_long_window_from_its_own_sources(bench, name):
    """EXPORT_ONLY 重导长窗口表时按该窗口声明的图包与分析输出，不用 in256 输入。"""
    _put_sidecars(bench, _ALL_SIDECARS)
    _, log = bench
    target = _sidecar_file(name)
    result = _run(bench, "promptshapes", EXPORT_ONLY="1")
    assert result.returncode == 0, result.stderr
    exports = [call for call in _calls(log)
               if call and call[0] == "scripts/export_phase_costs.py"
               and str(target) in call]
    assert len(exports) == 1
    spec = _LONG_WINDOW_LANES[name]
    ws = Path(os.environ["CEVA_WORKSPACE"])
    assert _arg_values(exports[0], "--profile-json") == [
        str((ws / spec[stage][0]).resolve()) for stage in ("decode", "prefill")]
    assert _arg_values(exports[0], "--main-log") == [
        str((ws / spec[stage][1]).resolve()) for stage in ("decode", "prefill")]
    assert _arg_values(exports[0], "--bundle") == [
        str((ws / "bundles" / spec["decode_bundle"]).resolve()),
        str((ws / "bundles" / spec["prefill_bundle"]).resolve())]
    assert str((ws / _PROFILE2).resolve()) not in _arg_values(
        exports[0], "--profile-json")


@pytest.mark.parametrize("name", ["in512_pp1", "in2048_kv2112_pp1"])
def test_stale_long_window_sidecar_reexports_from_window_sources(bench, name):
    """长窗口表自身声明的分析输出摘要不符时，按该窗口来源重导后再仿真。"""
    _put_sidecars(bench, _ALL_SIDECARS)
    _, log = bench
    target = _sidecar_file(name)
    table = json.loads(target.read_text())
    table["provenance"]["staged_profiles"][1]["profile_json"]["sha256"] = "0" * 64
    target.write_text(json.dumps(table))
    result = _run(bench, "promptshapes")
    assert result.returncode == 0, result.stderr
    exports = [call for call in _calls(log)
               if call and call[0] == "scripts/export_phase_costs.py"
               and str(target) in call]
    assert len(exports) == 1
    spec = _LONG_WINDOW_LANES[name]
    ws = Path(os.environ["CEVA_WORKSPACE"])
    assert _arg_values(exports[0], "--profile-json") == [
        str((ws / spec[stage][0]).resolve()) for stage in ("decode", "prefill")]
    tunes = [call for call in _calls(log)
             if call and call[0] == "scripts/tune_pipeline.py"]
    assert any("prompt_in" in call[2] for call in tunes)
