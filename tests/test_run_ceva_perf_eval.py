"""CEVA 一键评测入口的矩阵完整性、输出归集与失败处理测试。"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DOCX = _REPO_ROOT / "docs" / "面向CEVA的模拟器性能瓶颈分析报告-20261220.docx"
_ENTRY = _REPO_ROOT / "scripts" / "run_ceva_perf_eval.sh"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


_ANALYZER_PROFILES = (
    "env/gc_w20/python/raw_profilers/"
    "profile_relay2gml_graph_08-12-184748_2454545_135096147842368.json",
    "env/gc_w21/python/raw_profilers/"
    "profile_relay2gml_graph_08-12-184855_2455154_124788695881024.json",
    "env/gc_w10/python/raw_profilers/"
    "profile_relay2gml_graph_10-12-205948_2841259_131067270542656.json",
    "env/gc_w10/python/raw_profilers/"
    "profile_relay2gml_graph_10-12-220123_2919907_133135759742784.json",
    "env/gc_w32/python/raw_profilers/"
    "profile_relay2gml_graph_12-12-020032_861716_137148775233344.json",
)
_ANALYZER_LOGS = (
    "env/gc_w20/python/logs/cdnn_net_logger_08_18_47_43_425329/main.log",
    "env/gc_w21/python/logs/cdnn_net_logger_08_18_48_07_253644/main.log",
    "env/gc_w10/python/logs/cdnn_net_logger_10_20_58_54_734282/main.log",
    "env/gc_w10/python/logs/cdnn_net_logger_10_22_01_18_319938/main.log",
    "env/gc_w32/python/logs/cdnn_net_logger_12_01_57_29_738856/main.log",
)
_EXPORT_SIDECARS = {
    "baseline": ("llama2_7b_vendor_phase_in256_pp32.json",),
    "strategy": ("llama2_7b_vendor_phase_in256_pp16.json",
                 "llama2_7b_vendor_phase_in256_pp8.json"),
    "tp2contrast": ("llama2_7b_vendor_phase_in256_tp2c.json",),
    "strategypp4": ("llama2_7b_vendor_phase_in256_pp4.json",),
    "strategypp2": ("llama2_7b_vendor_phase_in256_pp2.json",),
    "strategypp1b16": ("llama2_7b_vendor_phase_in256_pp1.json",),
    "strategypp1": ("llama2_7b_vendor_phase_in256_pp1.json",),
    "strategy32c": (
        "llama2_7b_vendor_phase_in256_tp16_pp2.json",
        "llama2_7b_vendor_phase_in256_tp8_pp4.json",
        "llama2_7b_vendor_phase_in256_tp4_pp8.json",
    ),
}
_PROMPT_VC_SIDECARS = {
    "promptshapes": (
        "llama2_7b_vendor_phase_in256_pp1.json",
        "llama2_7b_vendor_phase_in512_pp1.json",
        "llama2_7b_vendor_phase_in2048_kv2112_pp1.json",
    ),
    "smpuvclosedbatch": (
        "llama2_7b_vendor_phase_in256_pp1_b2.json",
        "llama2_7b_vendor_phase_in256_pp1_b4.json",
        "llama2_7b_vendor_phase_in256_pp1_b8.json",
        "llama2_7b_vendor_phase_in256_pp1_b16.json",
    ),
}
_STAGE_SIDECARS = {
    **_EXPORT_SIDECARS,
    **_PROMPT_VC_SIDECARS,
    "all": tuple(sorted({
        name for group in (*_EXPORT_SIDECARS.values(),
                           *_PROMPT_VC_SIDECARS.values())
        for name in group})),
}
_STAGE_CONFIGS = {
    "baseline": ("examples/tune/phase_bench_baseline.yaml",),
    "strategy": ("examples/tune/phase_bench_strategy_pp16.yaml",
                 "examples/tune/phase_bench_strategy_pp8.yaml"),
    "tp2contrast": ("examples/tune/phase_bench_tp2_contrast.yaml",),
    "strategypp4": ("examples/tune/phase_bench_strategy_pp4.yaml",),
    "strategypp2": ("examples/tune/phase_bench_strategy_pp2.yaml",),
    "strategypp1b16": ("examples/tune/phase_bench_strategy_pp1_b16.yaml",),
    "strategypp1": ("examples/tune/phase_bench_strategy_pp1.yaml",),
    "strategy32c": (
        "examples/tune/phase_bench_32c_tp16_pp2.yaml",
        "examples/tune/phase_bench_32c_tp8_pp4.yaml",
        "examples/tune/phase_bench_32c_tp4_pp8.yaml",
    ),
    "pp2closedbatch": (
        "examples/tune/phase_bench_pp2_fitted64.yaml",
        "examples/tune/phase_bench_pp2_fitted64_out256.yaml",
        "examples/tune/phase_bench_smpu_fitted_b1_out256.yaml",
        "examples/tune/phase_bench_smpu_closedbatch_8_out256.yaml",
    ),
    "smpuvclosedbatch": (
        "examples/tune/phase_bench_smpu_vclosedbatch2.yaml",
        "examples/tune/phase_bench_smpu_vclosedbatch4.yaml",
        "examples/tune/phase_bench_smpu_vclosedbatch8.yaml",
        "examples/tune/phase_bench_smpu_vclosedbatch16.yaml",
    ),
    "promptshapes": (
        "examples/tune/phase_bench_prompt_in64_out256.yaml",
        "examples/tune/phase_bench_prompt_in256_out64.yaml",
        "examples/tune/phase_bench_prompt_in512_out32.yaml",
        "examples/tune/phase_bench_prompt_in2048_out64.yaml",
        "examples/tune/phase_bench_single_smpu_out128.yaml",
    ),
    "bandwidth": ("examples/tune/phase_sweep_bw24.yaml",
                  "examples/tune/phase_sweep_bw50.yaml"),
    "ddr": ("examples/tune/phase_sweep_ddr4-2666.yaml",),
    "clockscaled": ("examples/tune/phase_sweep_clks500.yaml",),
    "clockconst": ("examples/tune/phase_sweep_clkc500.yaml",),
    "comm": ("examples/tune/phase_sweep_commh05.yaml",
             "examples/tune/phase_sweep_commh2.yaml"),
    "commfree": ("examples/tune/phase_sweep_commfree.yaml",),
    "hostbw": ("examples/tune/phase_sweep_hostbw64.yaml",),
    "all": (
        "examples/tune/phase_bench_baseline.yaml",
        "examples/tune/phase_bench_strategy_pp16.yaml",
        "examples/tune/phase_bench_strategy_pp1.yaml",
        "examples/tune/phase_bench_prompt_in64_out256.yaml",
        "examples/tune/phase_bench_prompt_in256_out64.yaml",
        "examples/tune/phase_bench_prompt_in512_out32.yaml",
        "examples/tune/phase_bench_prompt_in2048_out64.yaml",
        "examples/tune/phase_bench_smpu_vclosedbatch2.yaml",
        "examples/tune/phase_bench_smpu_vclosedbatch4.yaml",
        "examples/tune/phase_bench_smpu_vclosedbatch8.yaml",
        "examples/tune/phase_bench_smpu_vclosedbatch16.yaml",
        "examples/tune/phase_bench_closedbatch4.yaml",
        "examples/tune/phase_sweep_bw24.yaml",
    ),
}
# 阶段规划列出的配置文件名 → 泳道出目录末段（与真实配置 output.dir 对齐）。
_EXTRA_STAGE_LANES = {
    "phase_bench_tp2_contrast.yaml": "strategy-tp2-contrast",
    "phase_bench_32c_tp16_pp2.yaml": "strategy-32c-tp16_pp2",
    "phase_bench_32c_tp8_pp4.yaml": "strategy-32c-tp8_pp4",
    "phase_bench_32c_tp4_pp8.yaml": "strategy-32c-tp4_pp8",
    "phase_bench_pp2_fitted64.yaml": "pp2-fitted-64",
    "phase_bench_pp2_fitted64_out256.yaml": "pp2-fitted-64-out256",
    "phase_bench_smpu_vclosedbatch2.yaml": "smpu-vclosedbatch-2",
    "phase_bench_smpu_vclosedbatch4.yaml": "smpu-vclosedbatch-4",
    "phase_bench_smpu_vclosedbatch8.yaml": "smpu-vclosedbatch-8",
    "phase_bench_smpu_vclosedbatch16.yaml": "smpu-vclosedbatch-16",
    "phase_bench_closedbatch4.yaml": "closedbatch-4",
    "phase_bench_closedbatch4_out256.yaml": "closedbatch-4-out256",
    "phase_sweep_bw24.yaml": "sweep-bw24",
    "phase_sweep_bw50.yaml": "sweep-bw50",
    "phase_sweep_ddr4-2666.yaml": "sweep-ddr4-2666",
    "phase_sweep_clks500.yaml": "sweep-clks500",
    "phase_sweep_clkc500.yaml": "sweep-clkc500",
    "phase_sweep_commh05.yaml": "sweep-commh05",
    "phase_sweep_commh2.yaml": "sweep-commh2",
    "phase_sweep_commfree.yaml": "sweep-commfree",
    "phase_sweep_hostbw64.yaml": "sweep-hostbw64",
}


_TUNE_CONFIG_PREFIXES = (
    "phase_bench_batch", "phase_bench_closedbatch",
    "phase_bench_fitted", "phase_bench_pp2_fitted64",
    "phase_bench_smpu_fitted", "phase_bench_smpu_closedbatch",
)


def _plan_config_kind(path: str) -> str:
    """按真实脚本的任务类型约定（tune/sweep/strategy）给出规划行类型前缀。"""
    name = Path(path).name
    if name.startswith("phase_sweep_"):
        return "sweep_config"
    if name.startswith(_TUNE_CONFIG_PREFIXES):
        return "tune_config"
    return "strategy_config"


def _phase_bench_stub() -> str:
    sidecar_cases = "\n".join(
        f"    {stage}) files=\"{' '.join(sidecars)}\" ;;"
        for stage, sidecars in _STAGE_SIDECARS.items())
    config_cases = "\n".join(
        f"    {stage})\n" + "\n".join(
            f"      printf '{_plan_config_kind(path)}\\t%s\\n' '{path}'"
            for path in paths) + "\n      ;;"
        for stage, paths in _STAGE_CONFIGS.items())
    input_lines = "".join(
        f"  printf 'profile_json\\t%s\\n' \"$ws/{path}\"\n"
        for path in _ANALYZER_PROFILES) + "".join(
        f"  printf 'main_log\\t%s\\n' \"$ws/{path}\"\n"
        for path in _ANALYZER_LOGS)
    return f"""#!/bin/bash
stage="${{1:-all}}"
declare -A STAGE_TASKS=(
    [baseline]="strategy:32"
    [strategypp1]="strategy:1"
    [strategypp64]="strategy:64"
    [pp2closedbatch]="tune:phase_bench_pp2_fitted64.yaml tune:phase_bench_pp2_fitted64_out256.yaml tune:phase_bench_smpu_fitted_b1_out256.yaml tune:phase_bench_smpu_closedbatch_8_out256.yaml"
    [smpuvclosedbatch]="strategy:vc2 strategy:vc4 strategy:vc8 strategy:vc16"
    [promptshapes]="strategy:prompt64 strategy:1out128 strategy:prompt256 strategy:prompt512 strategy:prompt2048"
    [bandwidth]="sweep:phase_sweep_bw24.yaml sweep:phase_sweep_bw50.yaml"
    [ddr]="sweep:phase_sweep_ddr4-2666.yaml"
    [clockscaled]="sweep:phase_sweep_clks500.yaml"
    [clockconst]="sweep:phase_sweep_clkc500.yaml"
    [comm]="sweep:phase_sweep_commh05.yaml sweep:phase_sweep_commh2.yaml"
    [commfree]="sweep:phase_sweep_commfree.yaml"
    [hostbw]="sweep:phase_sweep_hostbw64.yaml"
    [all]="strategy:32 strategy:16 strategy:1 strategy:prompt64 strategy:prompt256 strategy:prompt512 strategy:prompt2048 strategy:vc2 strategy:vc4 strategy:vc8 strategy:vc16 tune:phase_bench_closedbatch4.yaml sweep:phase_sweep_bw24.yaml"
)
gs=$(python3 -c 'import json; print(json.load(open("paths.json"))["genesim_root"])')
ws=$(python3 -c 'import json; print(json.load(open("paths.json"))["ceva_workspace"])')
if [ "$stage" = "strategypp64" ] && {{ [ "${{CEVA_LIST_SIDECARS:-0}}" = "1" ] || [ "${{CEVA_LIST_INPUTS:-0}}" = "1" ] || [ "${{CEVA_LIST_CONFIGS:-0}}" = "1" ]; }}; then
  echo "错误：策略 64 对 llama2-7b 不合法，32 层最多切 32 段" >&2
  exit 1
fi
if [ "${{CEVA_LIST_SIDECARS:-0}}" = "1" ]; then
  case "$stage" in
{sidecar_cases}
  esac
  for f in $files; do echo "$gs/models/$f"; done
  exit 0
fi
if [ "${{CEVA_LIST_CONFIGS:-0}}" = "1" ]; then
  case "$stage" in
{config_cases}
  esac
  exit 0
fi
if [ "${{CEVA_LIST_INPUTS:-0}}" = "1" ]; then
{input_lines}  printf 'base_table\\t%s\\n' "$gs/models/llama2_7b_vendor_phase_in256_pp1.json"
  for b in 2 4 8 16; do printf 'decode_table\\t%s\\n' "$gs/models/llama2_7b_vendor_phase_decode_b$b.json"; done
  exit 0
fi
if [ -n "${{BASH_STUB_LOG:-}}" ]; then
  printf 'run_phase_bench stage=%s export_only=%s strict=%s phase_root=%s\\n' \
    "$stage" "${{EXPORT_ONLY:-}}" "${{CEVA_STATIC_STRICT:-}}" "${{CEVA_PHASE_ROOT:-}}" >> "$BASH_STUB_LOG"
fi
root="${{CEVA_PHASE_ROOT:-}}"
if [ -n "${{EXPORT_ONLY:-}}" ]; then
  case "$stage" in
{sidecar_cases}
  esac
  for f in $files; do
    mkdir -p "$gs/models"
    printf '%s\\n' '{{"schema_version":"vendor-phase-v3","provenance":{{}}}}' > "$gs/models/$f"
  done
  exit 0
fi
if [ "$stage" = "all" ]; then
  for d in baseline single single-smpu-out128; do mkdir -p "$root/$d"; done
  mkdir -p "$root/smpu-closedbatch-32/cache/compile/ca35419f/attempt-abc123"
  echo '{{}}' > "$root/smpu-closedbatch-32/cache/compile/ca35419f/attempt-abc123/placement.json"
fi
if [ "$stage" = "strategypp1" ]; then
  mkdir -p "$root/strategy-pp1"
  printf '%s\\n' '{{"status":"error","failure":"compile: ValueError: 超过单个 TensorPU 容量 8000000000 B"}}' > "$root/strategy-pp1/rounds.jsonl"
  exit 3
fi
if [ "$stage" = "pp2closedbatch" ]; then
  for d in pp2-fitted-64 pp2-fitted-64-out256; do
    mkdir -p "$root/$d/sim/key-$d/attempt-a1/results"
    for f in summary.json batch_metrics.json communication_metrics.json memory_metrics.json pim_capacity_metrics.json run_manifest.json; do
      echo '{{}}' > "$root/$d/sim/key-$d/attempt-a1/results/$f"
    done
    printf '%s\\n' '{{"status":"success","sim_key":"key-'"$d"'","paths":{{"sim_dir":"'"$root/$d/sim/key-$d/attempt-a1"'"}}}}' > "$root/$d/best.json"
  done
  for d in smpu-fitted-b1-out256 smpu-closedbatch-8-out256; do
    mkdir -p "$root/$d"
    printf '%s\\n' '{{"status":"error","failure":"compile: ValueError: 超过单个 TensorPU 容量 8000000000 B"}}' > "$root/$d/rounds.jsonl"
  done
  exit 1
fi
if [ "$stage" = "baseline" ]; then
  dir="$root/baseline"
  mkdir -p "$dir/sim/key-baseline/attempt-a1/results"
  for f in summary.json batch_metrics.json communication_metrics.json memory_metrics.json pim_capacity_metrics.json run_manifest.json; do
    echo '{{}}' > "$dir/sim/key-baseline/attempt-a1/results/$f"
  done
  printf '%s\\n' '{{"status":"success","sim_key":"key-baseline","paths":{{"sim_dir":"'"$dir/sim/key-baseline/attempt-a1"'"}}}}' > "$dir/best.json"
fi
exit 0
"""


def _vendor_run_script(run_name: str, log_name: str, workspace: Path) -> str:
    run_dir = workspace / "runs" / run_name
    return f"""#!/bin/bash
if [ -n "${{BASH_STUB_LOG:-}}" ]; then echo "{log_name} $*" >> "$BASH_STUB_LOG"; fi
dir="{run_dir}"
mkdir -p "$dir/run" "$dir/logs" "$dir/gmls" "$dir/ddr_output/prompt_mem_files" "$dir/results" "$dir/elf"
printf 'prompt: 100 cycles\\ndecode_1: 50 cycles\\n' > "$dir/run/performance_counters.txt"
echo "run log" > "$dir/run/run.log"
echo "INFO=1" > "$dir/run/run_info.txt"
echo "cycles" > "$dir/run/CycleEstimation.csv"
echo "run_all log" > "$dir/logs/run_all.log"
echo "step" > "$dir/logs/01_step.log"
echo '{{}}' > "$dir/logs/gc_decode_0_decode_v2.json"
echo "gc log" > "$dir/logs/gc_decode_0_decode_v2.log"
echo '{{"graphs": []}}' > "$dir/gmls/compile_manifest.json"
echo "bulk" > "$dir/gmls/ignored.bin"
echo "map" > "$dir/ddr_output/prompt_map.ini"
echo "mem" > "$dir/ddr_output/prompt_mem_files/a.mem"
echo "ok" > "$dir/results/verdict.txt"
echo "tokens" > "$dir/results/output.txt"
echo '{{"ok": true}}' > "$dir/ddr_ok.json"
echo "bundle" > "$dir/gml_bundle.txt"
echo "profiler" > "$dir/elf/SensPro500_profiler_results.csv"
exit 0
"""


def _git_init(path: Path) -> None:
    for argv in (
        ["git", "init", "-q"],
        ["git", "add", "-A"],
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com",
         "commit", "-qm", "init"],
    ):
        subprocess.run(argv, cwd=str(path), check=True, capture_output=True)


def _make_workspace(tmp_path: Path, bundles=None) -> Path:
    workspace = tmp_path / "ceva"
    (workspace / "env_750.sh").write_text(
        'if [ -n "${BASH_STUB_LOG:-}" ]; then echo "vendor_env $*" >> "$BASH_STUB_LOG"; fi\n')
    (workspace / "run_all.sh").write_text(
        _vendor_run_script("t7_750_dev", "vendor_run_all", workspace))
    cache_script = workspace / "runs" / "t7_750" / "run_all_cache.sh"
    cache_script.parent.mkdir(parents=True, exist_ok=True)
    cache_script.write_text(
        _vendor_run_script("t7_750_dev_kv1024", "vendor_run_cache", workspace))
    for rel in _ANALYZER_PROFILES:
        path = workspace / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    for rel in _ANALYZER_LOGS:
        path = workspace / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("log\n")
    genesim_models = tmp_path / "flagOS" / "genesim" / "models"
    genesim_models.mkdir(parents=True, exist_ok=True)
    (genesim_models / "llama2_7b_vendor_phase_in256_pp1.json").write_text("{}")
    for batch in (2, 4, 8, 16):
        (genesim_models
         / f"llama2_7b_vendor_phase_decode_b{batch}.json").write_text("{}")
    if bundles is None:
        bundles = (
            "ours_20261126", "ours_in256_20261129",
            "ours_in512_prompt_20261210",
            "ours_in2048_prompt_20261210",
            "ours_kv2112_decode_probe_20261210",
            "ours_kv1024dec_in256pre_20261208",
            "vcb2", "vcb4", "vcb8", "vcb16",
        )
    for bundle in bundles:
        manifest = workspace / "bundles" / bundle / "bundle.json"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({"generation_digest": f"digest-{bundle}"}))
    return workspace


def _write_stub(stub_path: Path, python_exe: str) -> None:
    stub_path.write_text(
        f"""#!{python_exe}
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
log = os.environ.get("CALL_LOG")
if log:
    with open(log, "a") as handle:
        handle.write(json.dumps(args) + "\\n")
if not args:
    sys.exit(2)
script = args[0]
name = Path(script).name
if name == "ceva_perf_eval.py":
    os.execv({python_exe!r}, [{python_exe!r}] + args)
if os.environ.get("STUB_INVALID_UTF8") == name:
    sys.stdout.buffer.write(b"\\xff\\xfe invalid-utf8\\n")
    sys.stdout.buffer.flush()
    sys.stderr.buffer.write(b"\\x80bad-utf8\\n")
    sys.stderr.buffer.flush()
fail = os.environ.get("STUB_FAIL_SCRIPT", "")
if fail and name == fail:
    print(f"stub failure in {{name}}", file=sys.stderr)
    sys.exit(7)
skip_write = os.environ.get("STUB_SKIP_WRITE") == name

def value(flag, default=None):
    if flag in args:
        index = args.index(flag)
        if index + 1 < len(args):
            return args[index + 1]
    return default

if name == "check_comm_small_graph.py":
    work_dir = value("--work-dir", "smallgraph")
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    (Path(work_dir) / "smallgraph.md").write_text("smallgraph ok\\n")
elif name == "harvest_phase_results.py":
    out = value("-o") or value("--output")
    if out and not skip_write:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text("# matrix\\n")
elif name == "phase_capacity_table.py":
    out = value("--out")
    if out and not skip_write:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text("| capacity |\\n")
elif name == "trace_generator.py":
    out = value("--output")
    if out and not skip_write:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text("{{}}\\n")
elif name == "aggregate_ceva_bench.py":
    out = value("--out")
    roofline_out = value("--roofline-out")
    payload = {{"baseline": {{"lane": {{
        "total_time_s": 60.868489,
        "throughput_tokens_per_s": 336.463089,
        "throughput_output_tokens_per_s": 67.292618,
        "communication_time_s": 78.540672,
        "memory_service_time_s": 21.082871,
        "pipeline_utilization": 0.0557948,
    }}}}}}
    if out and not skip_write:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(payload, indent=2))
    if roofline_out and not skip_write:
        Path(roofline_out).parent.mkdir(parents=True, exist_ok=True)
        rows = (
            json.dumps({{"lane": "sweep-bw24",
                         "throughput_tokens_per_s": 100.0}})
            + "\\n"
            if os.environ.get("STUB_SWEEP_ROWS") == "1" else "")
        Path(roofline_out).write_text(rows)
elif name == "dimm_roofline_sweep.py":
    out = value("--out")
    if out and not skip_write:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text("| diMM |\\n")
elif name == "tokens_target_roofline.py":
    out = value("--out")
    if out and not skip_write:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text("| roofline |\\n")
elif name == "run_phase_bench.sh":
    pass
else:
    os.execv({python_exe!r}, [{python_exe!r}] + args)
"""
    )
    stub_path.chmod(0o755)


def _lane_config_path(repo: Path, lane: str) -> Path:
    return repo / "examples" / "tune" / f"phase_bench_{lane.replace('-', '_')}.yaml"


def _make_repo(tmp_path: Path, *, with_traces: bool = False,
               missing_inputs: bool = False) -> Path:
    sys.path.insert(0, str(_REPO_ROOT))
    from scripts.ceva_perf_eval_matrix import REPORT_LANES

    flagos = tmp_path / "flagOS"
    repo = flagos / "flagos-pim-compiler"
    genesim = flagos / "genesim"
    (repo / "scripts").mkdir(parents=True)
    (repo / "examples" / "tune").mkdir(parents=True)
    (repo / "contracts" / "profiles").mkdir(parents=True)
    (genesim / "traces").mkdir(parents=True)
    (genesim / "models").mkdir(parents=True)
    (genesim / "conf").mkdir(parents=True)
    for name in (
        "ceva_perf_eval.py", "ceva_perf_eval_matrix.py",
        "run_ceva_perf_eval.sh", "aggregate_ceva_bench.py",
    ):
        shutil.copy2(_REPO_ROOT / "scripts" / name, repo / "scripts" / name)
    for name in ("__init__.py", "vendor_phase.py"):
        shutil.copy2(_REPO_ROOT / "contracts" / name,
                     repo / "contracts" / name)
    for name in (
        "check_comm_small_graph.py", "harvest_phase_results.py",
        "dimm_roofline_sweep.py",
        "tokens_target_roofline.py", "tune_sweep.py",
        "tune_pipeline.py", "phase_capacity_table.py",
        "export_phase_costs.py", "derive_closed_batch_vendor_table.py",
        "export_gml.py", "derive_prefill256_factor.py",
        "apply_prefill256_factor.py",
    ):
        (repo / "scripts" / name).write_text("")
    (repo / "scripts" / "run_phase_bench.sh").write_text(
        _phase_bench_stub())
    (genesim / "scripts").mkdir(parents=True, exist_ok=True)
    (genesim / "scripts" / "trace_generator.py").write_text("")
    profile = {
        "clock_period_ns": 1.3333333333,
        "kv_bits": 8,
    }
    for name in (
        "ceva_64core_4e.json", "ceva_64core_1e.json",
        "ceva_32core_4e.json",
    ):
        (repo / "contracts" / "profiles" / name).write_text(
            json.dumps(profile))
    counter = (tmp_path / "ceva" / "runs" / "t7_750_dev_kv1024" / "run"
               / "performance_counters.txt")
    counter.parent.mkdir(parents=True, exist_ok=True)
    counter.write_text("prompt: 100 cycles\ndecode_1: 50 cycles\n")
    counter_sha = _sha(counter)
    (genesim / "conf" / "ceva_64core_4e.yaml").write_text(
        "system:\n  num_cpus: 1\n  pim_type: \"CEVA-NPM\"\n"
        "scheduler:\n  vendor_device_factors:\n"
        f"    decode:\n      device_counters:\n        path: {counter}\n"
        f"        sha256: \"{counter_sha}\"\n"
        f"    prefill:\n      device_counters:\n        path: {counter}\n"
        f"        sha256: \"{counter_sha}\"\n"
        "power:\n  enabled: true\n"
        "  coefficients_file: \"conf/power_model_45nm_0p9v.yaml\"\n")
    (genesim / "conf" / "power_model_45nm_0p9v.yaml").write_text(
        "schema_version: 1\ncoefficient_set_id: test\n"
        "model_name: \"llama2-7b\"\n")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "intermediate_size": 11008,
        "vocab_size": 32000,
        "hidden_size": 4096,
    }))
    env_script = tmp_path / "env.sh"
    env_script.write_text("#!/bin/bash\n")
    (repo / "paths.json").write_text(json.dumps({
        "pytorch_env_script": str(env_script),
        "llama2_7b_model_dir": str(model_dir),
        "genesim_root": str(genesim),
        "ceva_workspace": str(tmp_path / "ceva"),
    }))
    trace_path = "../../../genesim/traces/phase_bench.json"
    sidecar_path = "../../../genesim/models/llama2_7b_vendor_phase_in256_pp32.json"
    if not missing_inputs:
        (genesim / "traces" / "phase_bench.json").write_text("{}")
        (genesim / "models"
         / "llama2_7b_vendor_phase_in256_pp32.json").write_text("{}")

    def write_config(path: Path, lane: str) -> None:
        cfg = f"""version: 1
model:
  trace:
    path: {trace_path}
profile:
  path: ../../contracts/profiles/ceva_64core_4e.json
simulation:
  vendor_phase_file: {sidecar_path}
  vendor_device_factors:
    decode:
      device_counters:
        path: {counter}
        sha256: "{counter_sha}"
    prefill:
      device_counters:
        path: {counter}
        sha256: "{counter_sha}"
output:
  dir: ../../test-results/ceva-phase-bench/{lane}
"""
        path.write_text(cfg)

    for lane in sorted(REPORT_LANES):
        write_config(_lane_config_path(repo, lane), lane)
    for name, lane in _EXTRA_STAGE_LANES.items():
        path = repo / "examples" / "tune" / name
        if not path.exists():
            write_config(path, lane)
    return repo


def _make_reuse_dir(tmp_path: Path) -> Path:
    sys.path.insert(0, str(_REPO_ROOT))
    from scripts.ceva_perf_eval_matrix import REPORT_LANES

    reuse = tmp_path / "reuse"
    reuse.mkdir()
    for name in (
        "capacity_w4_b64.md", "capacity_w4_b32.md", "capacity_w4_b16.md",
        "capacity_w4_b1.md", "capacity_w4_b128.md",
        "capacity_fp16_b64.md", "capacity_32c_kv8.md",
    ):
        (reuse / name).write_text(f"# {name}\n")
    for lane_name in sorted(REPORT_LANES):
        lane = reuse / lane_name
        if lane_name == "strategy-pp1":
            lane.mkdir()
            lane.joinpath("rounds.jsonl").write_text(json.dumps({
                "status": "error",
                "failure": "compile: ValueError: 超过单个 TensorPU 容量 8000000000 B",
            }) + "\n")
            continue
        sim_key = f"key-{lane_name}"
        results = lane / "sim" / sim_key / "attempt-a1" / "results"
        results.mkdir(parents=True)
        for name in (
            "summary.json", "batch_metrics.json",
            "communication_metrics.json", "memory_metrics.json",
            "pim_capacity_metrics.json", "run_manifest.json",
        ):
            (results / name).write_text(json.dumps({"name": name}))
        lane.joinpath("best.json").write_text(json.dumps({
            "status": "success",
            "sim_key": sim_key,
            "paths": {"sim_dir": str(results.parent)},
        }))
    placement = (reuse / "smpu-closedbatch-32" / "cache" / "compile"
                 / "ca35419f" / "attempt-abc123" / "placement.json")
    placement.parent.mkdir(parents=True)
    placement.write_text("{}")
    return reuse


def _add_reuse_sweep_lane(reuse: Path, name: str = "sweep-bw24") -> None:
    lane = reuse / name
    sim_key = f"key-{name}"
    results = lane / "sim" / sim_key / "attempt-a1" / "results"
    results.mkdir(parents=True, exist_ok=True)
    for file_name in (
        "summary.json", "batch_metrics.json", "communication_metrics.json",
        "memory_metrics.json", "pim_capacity_metrics.json",
        "run_manifest.json",
    ):
        (results / file_name).write_text(json.dumps({"name": file_name}))
    lane.joinpath("sweep.jsonl").write_text(json.dumps({
        "status": "success",
        "sim_key": sim_key,
        "sim_dir": str(results.parent),
    }) + "\n")


def _calls_for(log: Path, script_name: str):
    if not log.is_file():
        return []
    return [
        call for call in (
            json.loads(line) for line in log.read_text().splitlines()
            if line.strip())
        if call and Path(call[0]).name == script_name
    ]


@pytest.fixture
def env_fixture(tmp_path, monkeypatch):
    repo = _make_repo(tmp_path)
    reuse = _make_reuse_dir(tmp_path)
    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    log = tmp_path / "calls.jsonl"
    _write_stub(stub_dir / "python", sys.executable)
    monkeypatch.setenv("PATH", f"{stub_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("CALL_LOG", str(log))
    monkeypatch.delenv("STUB_FAIL_SCRIPT", raising=False)
    monkeypatch.delenv("STUB_SKIP_WRITE", raising=False)
    monkeypatch.delenv("STUB_EXPORT_SIDECAR", raising=False)
    return repo, reuse, log, stub_dir


@pytest.fixture
def full_env_fixture(tmp_path, monkeypatch):
    repo = _make_repo(tmp_path, with_traces=True)
    _make_workspace(tmp_path)
    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    log = tmp_path / "calls.jsonl"
    bash_log = tmp_path / "bash.log"
    _write_stub(stub_dir / "python", sys.executable)
    monkeypatch.setenv("PATH", f"{stub_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("CALL_LOG", str(log))
    monkeypatch.setenv("BASH_STUB_LOG", str(bash_log))
    monkeypatch.delenv("STUB_FAIL_SCRIPT", raising=False)
    monkeypatch.delenv("STUB_SKIP_WRITE", raising=False)
    monkeypatch.delenv("STUB_EXPORT_SIDECAR", raising=False)
    return repo, log, bash_log, stub_dir


def _run(repo: Path, *args: str, env=None):
    return subprocess.run(
        ["bash", str(repo / "scripts" / "run_ceva_perf_eval.sh"), *args],
        cwd=str(repo), capture_output=True, text=True,
        env={**os.environ, **(env or {})},
    )


def test_report_matrix_covers_all_tables_and_commands():
    sys.path.insert(0, str(_REPO_ROOT))
    from scripts.ceva_perf_eval_matrix import (
        APPENDIX_B_STAGES, EVIDENCE_RULES, REPORT_MATRIX,
        check_report_matrix,
    )
    assert check_report_matrix(_DOCX) == []
    assert len(REPORT_MATRIX) == 27
    assert {entry["step"] for entry in APPENDIX_B_STAGES} == set(range(11))
    assert set(EVIDENCE_RULES) == {f"E{index}" for index in range(1, 75)}
    for entry in REPORT_MATRIX.values():
        for script in entry.get("scripts", ()):
            assert (_REPO_ROOT / script).is_file(), script
    for stage in APPENDIX_B_STAGES:
        for script in stage.get("scripts", ()):
            assert (_REPO_ROOT / script).is_file(), script


def test_output_dir_required_and_nonempty_rejected(env_fixture, tmp_path):
    repo, reuse, log, _ = env_fixture
    missing = _run(repo)
    assert missing.returncode != 0
    assert "--output-dir" in missing.stderr
    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    marker = nonempty / "marker.txt"
    marker.write_text("keep")
    rejected = _run(repo, "--output-dir", str(nonempty), "--mode", "light",
                    "--reuse-results", str(reuse))
    assert rejected.returncode != 0
    assert "allow-overwrite" in rejected.stderr
    assert sorted(path.name for path in nonempty.iterdir()) == ["marker.txt"]
    assert marker.read_text() == "keep"


def test_light_mode_collects_all_artifacts(env_fixture, tmp_path):
    repo, reuse, log, _ = env_fixture
    out = tmp_path / "out"
    result = _run(repo, "--output-dir", str(out), "--mode", "light",
                  "--reuse-results", str(reuse))
    assert result.returncode == 0, result.stdout + result.stderr
    phase = out / "ceva-phase-bench"
    for name in (
        "matrix.md", "aggregate.json", "roofline_sweep_input.jsonl",
        "dimm_roofline.md", "roofline.md", "capacity_w4_b64.md",
        "capacity_w4_b32.md", "capacity_w4_b16.md", "capacity_w4_b1.md",
        "capacity_w4_b128.md", "capacity_fp16_b64.md",
        "capacity_32c_kv8.md",
    ):
        assert (phase / name).is_file(), name
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["result"]["status"] == "success"
    assert manifest["invocation"]["mode"] == "light"
    assert manifest["stages"] and (out / manifest["stages"][0]["log"]).is_file()
    assert len(manifest["non_reproducible_fields"]) == 5
    listed = {item["path"]: item for item in manifest["files"]}
    actual = {
        path.relative_to(out).as_posix(): path
        for path in out.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }
    assert set(listed) == set(actual)
    for relative, item in listed.items():
        assert item["sha256"] == _sha(actual[relative])
        assert item["size"] == actual[relative].stat().st_size
    roles = [item["role"] for item in manifest["external_inputs"]]
    assert "capacity_rejected" in roles
    assert "missing_external_input" in roles
    missing_entries = [
        item for item in manifest["external_inputs"]
        if item["role"] == "missing_external_input"]
    assert any(item["path"].endswith("pp2-fitted-64-out256")
               for item in missing_entries)
    aggregate = json.loads((phase / "aggregate.json").read_text())
    assert "strategy-pp1" not in aggregate
    assert manifest["evidence_index"]
    statuses = {item["id"]: item for item in manifest["evidence_index"]}
    assert set(statuses) == {f"E{index}" for index in range(1, 75)}
    assert statuses["E4"]["status"] == "present"
    assert statuses["E71"]["status"] == "reused_external"
    assert statuses["E43"]["status"] == "reused_external"
    assert "attempt-abc123" in statuses["E43"]["artifact"]
    assert statuses["E43"]["artifact"].endswith("placement.json")
    assert statuses["E46"]["status"] == "historical_external"
    assert statuses["E48"]["status"] == "historical_external"


def test_failure_injection_records_failed_stage(env_fixture, tmp_path):
    repo, reuse, log, _ = env_fixture
    out = tmp_path / "out-fail"
    result = _run(
        repo, "--output-dir", str(out), "--mode", "light",
        "--reuse-results", str(reuse),
        env={"STUB_FAIL_SCRIPT": "aggregate_ceva_bench.py"})
    assert result.returncode != 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["result"]["status"] == "failed"
    assert manifest["result"]["failed_stage"] == "aggregate"
    assert manifest["result"]["failed_exit_code"] == 7
    logs = sorted((out / "logs").glob("*.log"))
    assert logs
    assert not (out / "ceva-phase-bench" / "aggregate.json").exists()


def test_missing_static_input_fails_fast(tmp_path, monkeypatch):
    repo = _make_repo(tmp_path, missing_inputs=True)
    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    _write_stub(stub_dir / "python", sys.executable)
    monkeypatch.setenv("PATH", f"{stub_dir}:{os.environ['PATH']}")
    out = tmp_path / "out-missing"
    result = subprocess.run(
        ["bash", str(repo / "scripts" / "run_ceva_perf_eval.sh"),
         "--output-dir", str(out)],
        cwd=str(repo), capture_output=True, text=True, env=dict(os.environ))
    assert result.returncode != 0
    assert "missing" in (result.stderr + result.stdout).lower() or \
        "缺少" in (result.stderr + result.stdout)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["result"]["status"] == "failed"
    assert manifest["result"]["failed_stage"] == "preflight"
    assert manifest["stages"] == []
    assert str(tmp_path / "flagOS" / "genesim" / "traces" / "phase_bench.json") \
        in result.stderr


def test_two_runs_have_identical_core_lane_fields(env_fixture, tmp_path):
    repo, reuse, log, _ = env_fixture
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    first = _run(repo, "--output-dir", str(out1), "--mode", "light",
                 "--reuse-results", str(reuse))
    second = _run(repo, "--output-dir", str(out2), "--mode", "light",
                  "--reuse-results", str(reuse))
    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    agg1 = json.loads(
        (out1 / "ceva-phase-bench" / "aggregate.json").read_text())
    agg2 = json.loads(
        (out2 / "ceva-phase-bench" / "aggregate.json").read_text())
    assert agg1["baseline"]["lane"] == agg2["baseline"]["lane"]
    manifest = json.loads((out1 / "manifest.json").read_text())
    fields = {entry["field"] for entry in manifest["non_reproducible_fields"]}
    assert {"attempt-* 目录名", "时间戳", "绝对路径", "run_id", "elapsed_s"} \
        <= fields


def test_full_mode_regenerate_injects_export_only_and_declares_outputs(
        full_env_fixture, tmp_path):
    import yaml

    repo, log, bash_log, _ = full_env_fixture
    genesim = tmp_path / "flagOS" / "genesim"
    _git_init(genesim)
    expected_sidecars = sorted(
        {name for group in _EXPORT_SIDECARS.values() for name in group})
    assert len(expected_sidecars) == 10
    assert not (genesim / "models"
                / "llama2_7b_vendor_phase_in256_pp16.json").exists()
    out = tmp_path / "out-regen"
    result = _run(repo, "--output-dir", str(out), "--mode", "full",
                  "--static-mode", "regenerate", "--lanes", "strategypp1")
    assert result.returncode == 0, result.stdout + result.stderr
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["result"]["status"] == "success"
    names = [stage["name"] for stage in manifest["stages"]]
    assert names == [
        "vendor_in256", "vendor_kv1024",
        "export_baseline", "export_strategy", "export_tp2contrast",
        "export_strategypp4", "export_strategypp2", "export_strategypp1b16",
        "export_strategypp1", "export_strategy32c",
        "derive_factor_decode", "apply_factor_decode",
        "derive_factor_prefill", "apply_factor_prefill",
        "trace_64_256", "trace_256_64", "trace_512_32", "trace_2048_64",
        "capacity_w4_b64", "capacity_w4_b32", "capacity_w4_b16",
        "capacity_w4_b1", "capacity_w4_b128", "capacity_fp16_b64",
        "capacity_32c_kv8", "smallgraph", "lane_strategypp1",
        "dimm_roofline", "harvest", "aggregate", "roofline",
    ]
    export_lines = [
        line for line in bash_log.read_text().splitlines()
        if line.startswith("run_phase_bench ")]
    export_stages = [
        line.split("stage=")[1].split()[0] for line in export_lines
        if "export_only=1" in line]
    assert export_stages == [
        "baseline", "strategy", "tp2contrast", "strategypp4",
        "strategypp2", "strategypp1b16", "strategypp1", "strategy32c"]
    assert all("export_only=1" in line for line in export_lines[:8])
    lane_line = [line for line in export_lines
                 if "stage=strategypp1" in line][-1]
    assert "export_only=" in lane_line and "export_only=1" not in lane_line
    vendor_lines = [line for line in bash_log.read_text().splitlines()
                    if line.startswith("vendor_")]
    assert any("ours_in256_20261129" in line for line in vendor_lines)
    assert any("ours_kv1024dec_in256pre_20261208" in line
               for line in vendor_lines)

    expected_sidecar_paths = {
        str((genesim / "models" / name).resolve())
        for name in expected_sidecars}
    tune_configs = {}
    for path in sorted((repo / "examples" / "tune").glob("phase_*.yaml")):
        data = yaml.safe_load(path.read_text()) or {}
        if "vendor_device_factors" in (data.get("simulation") or {}):
            tune_configs[str(path.resolve())] = path
    expected_tune_paths = set(tune_configs)
    trace_paths = {
        str((genesim / "traces" / name).resolve())
        for name in (
            "phase_bench_1r_in64_pad256_out256.json",
            "phase_bench_1r_in256_pad256_out64.json",
            "phase_bench_1r_in512_pad512_out32.json",
            "phase_bench_1r_in2048_pad2048_out64.json")}

    declared = json.loads(
        (out / "inputs" / "declared_external_outputs.json").read_text())
    declared_items = {item["path"]: item
                      for item in declared["external_outputs"]}
    declared_paths = set(declared_items)
    assert expected_sidecar_paths <= declared_paths
    assert not any(
        "/models/" in path and (
            "vendor_phase_in512_pp1" in path
            or "vendor_phase_in2048_kv2112_pp1" in path
            or "vendor_phase_in256_pp1_b" in path)
        for path in declared_paths)
    assert expected_tune_paths == {
        path for path in declared_paths
        if str((repo / "examples" / "tune").resolve()) in path}
    assert trace_paths <= declared_paths
    phase = out.resolve() / "ceva-phase-bench"
    assert str(phase / "device_factor_decode.json") not in declared_paths
    assert str(phase / "device_factor_prefill.json") not in declared_paths
    assert all(item.get("role") for item in declared["external_outputs"])

    outputs = {item["path"]: item for item in manifest["external_outputs"]}
    assert all(item["sha256"] for item in manifest["external_outputs"])
    for name in expected_sidecars:
        sidecar = genesim / "models" / name
        assert sidecar.is_file()
        assert outputs[str(sidecar.resolve())]["sha256"] == _sha(sidecar)
        assert outputs[str(sidecar.resolve())]["role"]
    for path_text in expected_tune_paths:
        assert outputs[path_text]["sha256"] == _sha(Path(path_text))
    for name in (
        "phase_bench_1r_in64_pad256_out256.json",
        "phase_bench_1r_in256_pad256_out64.json",
        "phase_bench_1r_in512_pad512_out32.json",
        "phase_bench_1r_in2048_pad2048_out64.json",
    ):
        assert (out / "traces" / name).is_file()
    assert len(manifest["external_outputs"]) == len(outputs)

    workspace = tmp_path / "ceva"
    copied_relative = (
        "run/performance_counters.txt", "run/run.log",
        "run/run_info.txt", "logs/run_all.log", "logs/01_step.log",
        "logs/gc_decode_0_decode_v2.json",
        "logs/gc_decode_0_decode_v2.log", "gmls/compile_manifest.json",
        "ddr_output/prompt_map.ini", "results/verdict.txt",
        "results/output.txt", "elf/SensPro500_profiler_results.csv",
    )
    for run_name in ("t7_750_dev", "t7_750_dev_kv1024"):
        for relative in copied_relative:
            assert (out / "static" / run_name / relative).is_file(), relative
        assert not (out / "static" / run_name
                    / "gmls" / "ignored.bin").exists()
        assert not (out / "static" / run_name / "ddr_output"
                    / "prompt_mem_files" / "a.mem").exists()
    static_models = sorted(
        path.name for path in (out / "static" / "models").iterdir())
    assert static_models == expected_sidecars
    static_tune = {path.name for path in (out / "static" / "tune").iterdir()}
    assert static_tune == {path.name for path in tune_configs.values()}
    for path in tune_configs.values():
        assert (out / "static" / "tune" / path.name).read_bytes() \
            == path.read_bytes()

    vendor_entries = {
        path: item for path, item in outputs.items()
        if str(workspace.resolve()) in path}
    roles = {item["role"] for item in vendor_entries.values()}
    assert {"device_counters", "run_log", "compile_profile",
            "device_profile", "run_config", "run_result",
            "vendor_run_artifact"} <= roles
    cycle_file = workspace / "runs" / "t7_750_dev" / "run"
    assert any(path.endswith(str(cycle_file / "CycleEstimation.csv"))
               for path in vendor_entries)
    assert not any("ignored.bin" in path for path in vendor_entries)
    assert not any("_mem_files" in path for path in vendor_entries)
    for path, item in vendor_entries.items():
        assert item["sha256"] == _sha(Path(path))
    input_roles = {item["role"] for item in manifest["external_inputs"]}
    assert {"base_config", "lane_config", "device_counters",
            "hardware_profile", "frozen_input", "analyzer_profile",
            "analyzer_log", "derived_table"} <= input_roles


def test_full_mode_regenerate_default_declares_all_stage_sidecars(
        full_env_fixture, tmp_path):
    repo, log, bash_log, _ = full_env_fixture
    genesim = tmp_path / "flagOS" / "genesim"
    _git_init(genesim)
    out = tmp_path / "out-regen-full"
    result = _run(repo, "--output-dir", str(out), "--mode", "full",
                  "--static-mode", "regenerate")
    assert result.returncode == 0, result.stdout + result.stderr
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["result"]["status"] == "success"
    expected_sidecars = sorted({
        name for group in (*_EXPORT_SIDECARS.values(),
                           *_PROMPT_VC_SIDECARS.values())
        for name in group})
    assert len(expected_sidecars) == 16
    declared = json.loads(
        (out / "inputs" / "declared_external_outputs.json").read_text())
    declared_sidecars = {
        Path(item["path"]).name for item in declared["external_outputs"]
        if item.get("role") == "regenerated_sidecar"}
    assert declared_sidecars == set(expected_sidecars)

    export_lines = [
        line for line in bash_log.read_text().splitlines()
        if line.startswith("run_phase_bench ") and "export_only=1" in line]
    export_stages = [
        line.split("stage=")[1].split()[0] for line in export_lines]
    assert export_stages[:8] == [
        "baseline", "strategy", "tp2contrast", "strategypp4",
        "strategypp2", "strategypp1b16", "strategypp1", "strategy32c"]
    assert set(export_stages) == set(export_stages[:8]) | {
        "promptshapes", "smpuvclosedbatch"}
    lane_lines = [
        line for line in bash_log.read_text().splitlines()
        if line.startswith("run_phase_bench ") and "export_only=1" not in line]
    assert lane_lines
    assert all("strict=1" in line for line in lane_lines)

    outputs = {item["path"]: item for item in manifest["external_outputs"]}
    pp2_stage = [stage for stage in manifest["stages"]
                 if stage["name"] == "lanes_pp2closedbatch"][0]
    assert pp2_stage["status"] == "capacity_rejected"
    for name in expected_sidecars:
        sidecar = genesim / "models" / name
        assert sidecar.is_file(), name
        assert outputs[str(sidecar.resolve())]["sha256"] == _sha(sidecar)
        copy = out / "static" / "models" / name
        assert copy.is_file(), name
        assert copy.read_bytes() == sidecar.read_bytes()


def test_full_mode_reuse_runs_stages_and_marks_evidence_present(
        full_env_fixture, tmp_path):
    repo, log, bash_log, _ = full_env_fixture
    out = tmp_path / "out-full"
    result = _run(repo, "--output-dir", str(out), "--mode", "full",
                  "--static-mode", "reuse", "--lanes", "strategypp1")
    assert result.returncode == 0, result.stdout + result.stderr
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["result"]["status"] == "success"
    assert manifest["invocation"]["mode"] == "full"
    assert manifest["invocation"]["static_mode"] == "reuse"
    names = [stage["name"] for stage in manifest["stages"]]
    assert names == [
        "capacity_w4_b64", "capacity_w4_b32", "capacity_w4_b16",
        "capacity_w4_b1", "capacity_w4_b128", "capacity_fp16_b64",
        "capacity_32c_kv8", "smallgraph", "lane_strategypp1",
        "dimm_roofline", "harvest", "aggregate", "roofline",
    ]
    lane_stage = [stage for stage in manifest["stages"]
                  if stage["name"] == "lane_strategypp1"][0]
    assert lane_stage["status"] == "capacity_rejected"
    statuses = {item["id"]: item for item in manifest["evidence_index"]}
    assert statuses["E1"]["status"] == "present"
    assert "/ceva-phase-bench/aggregate.json" in statuses["E1"]["artifact"]
    assert statuses["E46"]["status"] == "historical_external"
    listed = {item["path"] for item in manifest["files"]}
    actual = {
        path.relative_to(out).as_posix()
        for path in out.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }
    assert listed == actual
    calls = [json.loads(line) for line in log.read_text().splitlines()
             if line.strip()]
    roofline_calls = [
        call for call in calls
        if call and Path(call[0]).name == "tokens_target_roofline.py"]
    assert roofline_calls
    assert "--sweep-jsonl" not in roofline_calls[-1]


def test_full_lane_subset_keeps_sweep_requirement_for_sweep_stages(
        full_env_fixture, tmp_path):
    repo, log, bash_log, _ = full_env_fixture
    out = tmp_path / "out-bandwidth"
    result = _run(repo, "--output-dir", str(out), "--mode", "full",
                  "--static-mode", "reuse", "--lanes", "bandwidth")
    assert result.returncode == 0, result.stdout + result.stderr
    manifest = json.loads((out / "manifest.json").read_text())
    names = [stage["name"] for stage in manifest["stages"]]
    assert names[8:] == [
        "lane_baseline", "lane_bandwidth", "dimm_roofline", "harvest",
        "aggregate", "roofline"]
    calls = [json.loads(line) for line in log.read_text().splitlines()
             if line.strip()]
    roofline_calls = [
        call for call in calls
        if call and Path(call[0]).name == "tokens_target_roofline.py"]
    assert roofline_calls
    # 扫描阶段产出为空时不得把空互证输入声明给 roofline。
    assert "--sweep-jsonl" not in roofline_calls[-1]

    out_rows = tmp_path / "out-bandwidth-rows"
    result = _run(repo, "--output-dir", str(out_rows), "--mode", "full",
                  "--static-mode", "reuse", "--lanes", "bandwidth",
                  env={"STUB_SWEEP_ROWS": "1"})
    assert result.returncode == 0, result.stdout + result.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()
             if line.strip()]
    roofline_calls = [
        call for call in calls
        if call and Path(call[0]).name == "tokens_target_roofline.py"]
    roofline = roofline_calls[-1]
    assert "--sweep-jsonl" in roofline
    assert roofline[roofline.index("--sweep-jsonl") + 1].endswith(
        "roofline_sweep_input.jsonl")


def test_lane_subset_dependencies_and_unknown_stage(
        full_env_fixture, tmp_path):
    repo, log, bash_log, _ = full_env_fixture
    out = tmp_path / "out-comm"
    result = _run(repo, "--output-dir", str(out), "--mode", "full",
                  "--static-mode", "reuse", "--lanes", "comm")
    assert result.returncode == 0, result.stdout + result.stderr
    manifest = json.loads((out / "manifest.json").read_text())
    names = [stage["name"] for stage in manifest["stages"]]
    assert names[8:10] == ["lane_baseline", "lane_comm"]

    unknown_out = tmp_path / "out-unknown-lane"
    result = _run(repo, "--output-dir", str(unknown_out), "--mode", "full",
                  "--static-mode", "reuse", "--lanes", "nosuchstage")
    assert result.returncode != 0
    assert "nosuchstage" in result.stderr
    manifest = json.loads((unknown_out / "manifest.json").read_text())
    assert manifest["result"]["failed_stage"] == "preflight"
    assert manifest["stages"] == []


def test_sweep_and_roofline_real_contracts_reject_missing_inputs(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "intermediate_size": 11008,
        "vocab_size": 32000,
        "hidden_size": 4096,
    }))
    empty_sweep = tmp_path / "roofline_sweep_input.jsonl"
    empty_sweep.write_text("")
    roofline = subprocess.run(
        [sys.executable, "scripts/tokens_target_roofline.py",
         "--model-config", str(config),
         "--profile", "contracts/profiles/ceva_64core_4e.json",
         "--sweep-jsonl", str(empty_sweep),
         "--out", str(tmp_path / "roofline.md")],
        cwd=str(_REPO_ROOT), capture_output=True, text=True)
    assert roofline.returncode != 0
    assert "没有任何带吞吐指标" in roofline.stderr

    missing_best = tmp_path / "missing_best.json"
    sweep = subprocess.run(
        [sys.executable, "scripts/tune_sweep.py",
         "--config", "examples/tune/phase_sweep_bw24.yaml",
         "--best", str(missing_best),
         "--output-dir", str(tmp_path / "sweep-out")],
        cwd=str(_REPO_ROOT), capture_output=True, text=True)
    assert sweep.returncode != 0
    assert "missing_best.json" in sweep.stderr


def test_full_preflight_checks_frozen_traces_bundles_and_scripts(
        full_env_fixture, tmp_path):
    repo, log, bash_log, _ = full_env_fixture
    genesim = tmp_path / "flagOS" / "genesim"
    workspace = tmp_path / "ceva"
    baseline_trace = genesim / "traces" / "phase_bench.json"
    baseline_trace.unlink()
    out = tmp_path / "out-missing-trace"
    result = _run(repo, "--output-dir", str(out), "--mode", "full",
                  "--static-mode", "regenerate", "--lanes", "strategypp1")
    assert result.returncode != 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["result"]["failed_stage"] == "preflight"
    assert manifest["stages"] == []
    assert "phase_bench.json" in result.stderr
    baseline_trace.write_text("{}")

    for bundle in ("vcb2", "ours_kv1024dec_in256pre_20261208"):
        bundle_dir = workspace / "bundles" / bundle
        shutil.rmtree(bundle_dir)
        bundle_out = tmp_path / f"out-missing-{bundle}"
        result = _run(repo, "--output-dir", str(bundle_out), "--mode", "full",
                      "--static-mode", "regenerate", "--lanes", "strategypp1")
        assert result.returncode != 0, bundle
        manifest = json.loads((bundle_out / "manifest.json").read_text())
        assert manifest["result"]["failed_stage"] == "preflight"
        assert manifest["stages"] == []
        assert bundle in result.stderr
        manifest_file = bundle_dir / "bundle.json"
        manifest_file.parent.mkdir(parents=True, exist_ok=True)
        manifest_file.write_text(json.dumps(
            {"generation_digest": f"digest-{bundle}"}))

    (repo / "scripts" / "tune_sweep.py").unlink()
    reuse = _make_reuse_dir(tmp_path)
    for mode_args in (
        ("--mode", "full", "--static-mode", "reuse",
         "--lanes", "strategypp1"),
        ("--mode", "light", "--reuse-results", str(reuse)),
    ):
        out_script = tmp_path / (
            "out-script-full" if mode_args[1] == "full" else "out-script-light")
        result = _run(repo, "--output-dir", str(out_script), *mode_args)
        assert result.returncode != 0, mode_args
        assert "tune_sweep.py" in result.stderr
        manifest = json.loads((out_script / "manifest.json").read_text())
        assert manifest["result"]["failed_stage"] == "preflight"
        assert manifest["stages"] == []

    (genesim / "scripts" / "trace_generator.py").unlink()
    out_trace = tmp_path / "out-script-trace"
    result = _run(repo, "--output-dir", str(out_trace), "--mode", "full",
                  "--static-mode", "reuse", "--lanes", "strategypp1")
    assert result.returncode != 0
    assert "trace_generator.py" in result.stderr


def test_full_preflight_checks_profiles_counters_and_lane_configs(
        full_env_fixture, tmp_path):
    repo, log, bash_log, _ = full_env_fixture
    profile_1e = repo / "contracts" / "profiles" / "ceva_64core_1e.json"
    profile_text = profile_1e.read_text()
    profile_1e.unlink()
    out = tmp_path / "out-missing-profile"
    result = _run(repo, "--output-dir", str(out), "--mode", "full",
                  "--static-mode", "reuse", "--lanes", "strategypp1")
    assert result.returncode != 0
    assert "ceva_64core_1e.json" in result.stderr
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["result"]["failed_stage"] == "preflight"
    assert manifest["stages"] == []
    profile_1e.write_text(profile_text)

    counter = (tmp_path / "ceva" / "runs" / "t7_750_dev_kv1024" / "run"
               / "performance_counters.txt")
    counter_text = counter.read_text()
    counter.unlink()
    out = tmp_path / "out-missing-counters"
    result = _run(repo, "--output-dir", str(out), "--mode", "full",
                  "--static-mode", "reuse", "--lanes", "strategypp1")
    assert result.returncode != 0
    assert str(counter) in result.stderr
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["result"]["failed_stage"] == "preflight"
    assert manifest["stages"] == []
    counter.write_text(counter_text + "tampered: 1 cycles\n")
    out = tmp_path / "out-tampered-counters"
    result = _run(repo, "--output-dir", str(out), "--mode", "full",
                  "--static-mode", "reuse", "--lanes", "strategypp1")
    assert result.returncode != 0
    assert str(counter) in result.stderr
    counter.write_text(counter_text)

    lane_config = _lane_config_path(repo, "baseline")
    lane_text = lane_config.read_text()
    lane_config.unlink()
    out = tmp_path / "out-missing-lane-config"
    result = _run(repo, "--output-dir", str(out), "--mode", "full",
                  "--static-mode", "reuse", "--lanes", "strategypp1")
    assert result.returncode != 0
    assert "baseline" in result.stderr
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["result"]["failed_stage"] == "preflight"
    assert manifest["stages"] == []
    reuse = _make_reuse_dir(tmp_path)
    out_light = tmp_path / "out-light-missing-config"
    result = _run(repo, "--output-dir", str(out_light), "--mode", "light",
                  "--reuse-results", str(reuse))
    assert result.returncode != 0
    assert "baseline" in result.stderr
    lane_config.write_text(lane_text)


def test_regenerate_preflight_checks_vendor_analyzer_inputs(
        full_env_fixture, tmp_path):
    repo, log, bash_log, _ = full_env_fixture
    workspace = tmp_path / "ceva"
    genesim = tmp_path / "flagOS" / "genesim"
    profile = workspace / _ANALYZER_PROFILES[0]
    profile_text = profile.read_text()
    profile.unlink()
    out = tmp_path / "out-missing-analyzer"
    result = _run(repo, "--output-dir", str(out), "--mode", "full",
                  "--static-mode", "regenerate", "--lanes", "strategypp1")
    assert result.returncode != 0
    assert profile.name in result.stderr
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["result"]["failed_stage"] == "preflight"
    assert manifest["stages"] == []
    profile.write_text(profile_text)

    decode_table = (genesim / "models"
                    / "llama2_7b_vendor_phase_decode_b2.json")
    decode_text = decode_table.read_text()
    decode_table.unlink()
    out = tmp_path / "out-missing-decode-table"
    result = _run(repo, "--output-dir", str(out), "--mode", "full",
                  "--static-mode", "regenerate", "--lanes", "strategypp1")
    assert result.returncode != 0
    assert decode_table.name in result.stderr
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["result"]["failed_stage"] == "preflight"
    assert manifest["stages"] == []
    decode_table.write_text(decode_text)


def test_preflight_rejects_missing_or_broken_stage_lane_config(
        full_env_fixture, tmp_path):
    repo, log, bash_log, _ = full_env_fixture
    config = repo / "examples" / "tune" / "phase_bench_pp2_fitted64_out256.yaml"
    assert config.is_file()
    original = config.read_text()
    for args, tag in (
            (("--mode", "full", "--static-mode", "reuse"), "default"),
            (("--mode", "full", "--static-mode", "reuse",
              "--lanes", "pp2closedbatch"), "pp2")):
        for content, label in ((None, "missing"), ("model: [unclosed\n", "bad")):
            if content is None:
                config.unlink()
            else:
                config.write_text(content)
            out = tmp_path / f"out-{tag}-{label}"
            result = _run(repo, "--output-dir", str(out), *args)
            assert result.returncode != 0, (tag, label)
            manifest = json.loads((out / "manifest.json").read_text())
            assert manifest["result"]["failed_stage"] == "preflight"
            assert manifest["stages"] == []
            assert "pp2" in result.stderr
    config.write_text(original)


def test_preflight_rejects_model_incompatible_lane_stage(
        full_env_fixture, tmp_path):
    repo, log, bash_log, _ = full_env_fixture
    out = tmp_path / "out-pp64"
    result = _run(repo, "--output-dir", str(out), "--mode", "full",
                  "--static-mode", "reuse", "--lanes", "strategypp64")
    assert result.returncode != 0
    assert "不合法" in result.stderr
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["result"]["failed_stage"] == "preflight"
    assert manifest["stages"] == []


def test_preflight_rejects_power_enabled_without_coefficients(
        full_env_fixture, tmp_path):
    repo, log, bash_log, _ = full_env_fixture
    base = tmp_path / "flagOS" / "genesim" / "conf" / "ceva_64core_4e.yaml"
    original = base.read_text()
    try:
        base.write_text(original.replace(
            '  coefficients_file: "conf/power_model_45nm_0p9v.yaml"\n', ""))
        out = tmp_path / "out-missing-coeff"
        result = _run(repo, "--output-dir", str(out), "--mode", "full",
                      "--static-mode", "reuse", "--lanes", "strategypp1")
        assert result.returncode != 0
        assert "coefficients_file" in result.stderr
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["result"]["failed_stage"] == "preflight"
        assert manifest["stages"] == []

        base.write_text(original.replace(
            'coefficients_file: "conf/power_model_45nm_0p9v.yaml"',
            'coefficients_file: ""'))
        out = tmp_path / "out-empty-coeff"
        result = _run(repo, "--output-dir", str(out), "--mode", "full",
                      "--static-mode", "reuse", "--lanes", "strategypp1")
        assert result.returncode != 0
        assert "coefficients_file" in result.stderr
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["result"]["failed_stage"] == "preflight"
        assert manifest["stages"] == []
    finally:
        base.write_text(original)


def test_real_script_planning_exposes_pp2_config_and_rejects_pp64():
    env = {**os.environ, "CEVA_LIST_CONFIGS": "1"}

    def plan(stage: str):
        result = subprocess.run(
            ["bash", "scripts/run_phase_bench.sh", stage],
            cwd=str(_REPO_ROOT), capture_output=True, text=True, env=env)
        assert result.returncode == 0, result.stderr
        lines = [line for line in result.stdout.splitlines() if line.strip()]
        assert lines, stage
        for line in lines:
            assert "\t" in line, line
            kind, raw = line.split("\t", 1)
            assert kind in {"tune_config", "sweep_config",
                            "strategy_config", "strategy_sidecar"}, line
            if kind != "strategy_sidecar":
                assert (_REPO_ROOT / raw).is_file(), raw
        return lines

    pp2 = plan("pp2closedbatch")
    assert "examples/tune/phase_bench_pp2_fitted64_out256.yaml" in {
        line.split("\t", 1)[1] for line in pp2}
    assert {line.split("\t", 1)[0] for line in pp2} == {"tune_config"}
    sweep = plan("bandwidth")
    assert {line.split("\t", 1)[0] for line in sweep} == {"sweep_config"}
    strategy = plan("strategypp1")
    assert "examples/tune/phase_bench_strategy_pp1.yaml" in {
        line.split("\t", 1)[1] for line in strategy}
    assert {line.split("\t", 1)[0] for line in strategy} == {
        "strategy_config", "strategy_sidecar"}
    pp64 = subprocess.run(
        ["bash", "scripts/run_phase_bench.sh", "strategypp64"],
        cwd=str(_REPO_ROOT), capture_output=True, text=True, env=env)
    assert pp64.returncode != 0
    assert "不合法" in pp64.stderr


def test_stage_config_entries_parses_real_script_planning():
    """真实脚本规划输出由编排器严格解析，而不是只匹配路径子串。"""
    sys.path.insert(0, str(_REPO_ROOT))
    from argparse import Namespace

    from scripts import ceva_perf_eval

    args = Namespace(
        output_dir="/tmp/ceva-plan-parse-test", reuse_results=None,
        mode="full", static_mode="reuse", lanes="pp2closedbatch")
    evaluator = ceva_perf_eval.Evaluator(args)
    evaluator.lane_stages = ["pp2closedbatch"]
    entries, problems = evaluator._stage_config_entries()
    assert problems == []
    names = {path.name for _, path, _ in entries.values()}
    assert names == {
        "phase_bench_pp2_fitted64.yaml",
        "phase_bench_pp2_closedbatch2.yaml",
        "phase_bench_pp2_closedbatch4.yaml",
        "phase_bench_pp2_closedbatch8.yaml",
        "phase_bench_pp2_fitted64_out256.yaml",
        "phase_bench_pp2_closedbatch4_out256.yaml",
        "phase_bench_smpu_fitted_1r.yaml",
        "phase_bench_smpu_fitted_b1_out256.yaml",
        "phase_bench_smpu_closedbatch8_out256.yaml",
    }


def test_stage_config_plan_reports_unknown_and_malformed_lines(monkeypatch):
    """规划输出中的旧 `config` 类型、未知类型与无制表符行都作为预检问题返回。"""
    sys.path.insert(0, str(_REPO_ROOT))
    from argparse import Namespace

    from scripts import ceva_perf_eval

    args = Namespace(
        output_dir="/tmp/ceva-plan-parse-test-bad", reuse_results=None,
        mode="full", static_mode="reuse", lanes="strategypp1")
    evaluator = ceva_perf_eval.Evaluator(args)
    evaluator.lane_stages = ["strategypp1"]

    def fake_run(argv, cwd, env):
        assert env.get("CEVA_LIST_CONFIGS") == "1"
        return 0, (
            "strategy_config\texamples/tune/phase_bench_strategy_pp1.yaml\n"
            "strategy_sidecar\t/tmp/sidecar.json\n"
            "config\texamples/tune/phase_bench_strategy_pp1.yaml\n"
            "bogus_config\texamples/tune/phase_bench_strategy_pp1.yaml\n"
            "line_without_tab\n"), ""

    monkeypatch.setattr(ceva_perf_eval, "_command_run", fake_run)
    entries, problems = evaluator._stage_config_entries()
    assert len(problems) == 3, problems
    assert any("'config'" in problem for problem in problems)
    assert any("'bogus_config'" in problem for problem in problems)
    assert any("line_without_tab" in problem for problem in problems)
    assert any(Path(path).name == "phase_bench_strategy_pp1.yaml"
               for _, path, _ in entries.values())


def test_regenerate_input_plan_reports_unknown_and_malformed_lines(monkeypatch):
    """策略只读输入规划中的未知类型与无制表符行不能静默跳过。"""
    sys.path.insert(0, str(_REPO_ROOT))
    from argparse import Namespace

    from scripts import ceva_perf_eval

    args = Namespace(
        output_dir="/tmp/ceva-input-parse-test", reuse_results=None,
        mode="full", static_mode="reuse", lanes="strategypp1")
    evaluator = ceva_perf_eval.Evaluator(args)
    evaluator.lane_stages = ["strategypp1"]
    monkeypatch.setattr(
        evaluator, "_regenerate_input_stages", lambda: ["strategypp1"])

    def fake_plan(stage, env_key):
        assert env_key == "CEVA_LIST_INPUTS"
        return [
            "profile_json\t/tmp/missing-profile.json",
            "main_log\t/tmp/missing-main.log",
            "base_table\t/tmp/missing-base.json",
            "unknown_role\t/tmp/x.json",
            "line_without_tab",
        ], []

    monkeypatch.setattr(evaluator, "_plan_stage_outputs", fake_plan)
    problems = evaluator._preflight_regenerate_inputs()
    assert any("unknown_role" in problem for problem in problems)
    assert any("line_without_tab" in problem for problem in problems)


def test_evidence_index_marks_missing_report_artifact(
        full_env_fixture, tmp_path):
    repo, log, bash_log, _ = full_env_fixture
    out = tmp_path / "out-missing-artifact"
    result = _run(
        repo, "--output-dir", str(out), "--mode", "full",
        "--static-mode", "reuse", "--lanes", "strategypp1",
        env={"STUB_SKIP_WRITE": "tokens_target_roofline.py"})
    assert result.returncode != 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["result"]["failed_stage"] == "artifacts_check"
    statuses = {item["id"]: item for item in manifest["evidence_index"]}
    assert statuses["E56"]["status"] == "missing"
    assert statuses["E56"]["kind"] == "generated"
    assert statuses["E1"]["status"] == "present"


def test_report_matrix_detects_table_content_drift(tmp_path):
    import docx

    sys.path.insert(0, str(_REPO_ROOT))
    from scripts.ceva_perf_eval_matrix import check_report_matrix

    drifted = tmp_path / "drifted.docx"
    document = docx.Document(str(_DOCX))
    document.tables[0].rows[0].cells[0].text = "篡改列名"
    document.save(str(drifted))
    problems = check_report_matrix(drifted)
    assert any("表 1" in problem for problem in problems), problems


def test_preflight_reports_malformed_lane_sections(env_fixture, tmp_path):
    import yaml

    repo, reuse, log, _ = env_fixture
    baseline_path = _lane_config_path(repo, "baseline")
    single_path = _lane_config_path(repo, "single")
    baseline_text = baseline_path.read_text()
    single_text = single_path.read_text()
    try:
        for section in ("model", "simulation", "profile"):
            data = yaml.safe_load(baseline_text)
            data[section] = "scalar"
            baseline_path.write_text(
                yaml.safe_dump(data, sort_keys=False))
            out = tmp_path / f"out-malformed-{section}"
            result = _run(
                repo, "--output-dir", str(out), "--mode", "light",
                "--reuse-results", str(reuse))
            assert result.returncode != 0, section
            assert "AttributeError" not in result.stderr
            assert f"{section} 必须是映射" in result.stderr
            assert "phase_bench_baseline.yaml" in result.stderr
            manifest = json.loads((out / "manifest.json").read_text())
            assert manifest["result"]["status"] == "failed"
            assert manifest["result"]["failed_stage"] == "preflight"

        baseline_data = yaml.safe_load(baseline_text)
        baseline_data["model"] = "scalar"
        baseline_path.write_text(
            yaml.safe_dump(baseline_data, sort_keys=False))
        single_data = yaml.safe_load(single_text)
        single_data["profile"] = "scalar"
        single_path.write_text(
            yaml.safe_dump(single_data, sort_keys=False))
        out = tmp_path / "out-malformed-multiple"
        result = _run(
            repo, "--output-dir", str(out), "--mode", "light",
            "--reuse-results", str(reuse))
        assert result.returncode != 0
        assert "phase_bench_baseline.yaml" in result.stderr
        assert "phase_bench_single.yaml" in result.stderr

        baseline_path.write_text(baseline_text)
        single_data = yaml.safe_load(single_text)
        single_data["model"] = {"trace": "scalar"}
        single_path.write_text(
            yaml.safe_dump(single_data, sort_keys=False))
        out = tmp_path / "out-malformed-nested"
        result = _run(
            repo, "--output-dir", str(out), "--mode", "light",
            "--reuse-results", str(reuse))
        assert result.returncode != 0
        assert "AttributeError" not in result.stderr
        assert "trace 必须是映射" in result.stderr
        assert "phase_bench_single.yaml" in result.stderr
    finally:
        baseline_path.write_text(baseline_text)
        single_path.write_text(single_text)


def test_preflight_reports_malformed_base_config_sections(env_fixture, tmp_path):
    import yaml

    repo, reuse, log, _ = env_fixture
    base = tmp_path / "flagOS" / "genesim" / "conf" / "ceva_64core_4e.yaml"
    original = base.read_text()
    try:
        for section in ("system", "scheduler"):
            data = yaml.safe_load(original)
            data[section] = "scalar"
            base.write_text(yaml.safe_dump(data, sort_keys=False))
            out = tmp_path / f"out-base-{section}"
            result = _run(
                repo, "--output-dir", str(out), "--mode", "light",
                "--reuse-results", str(reuse))
            assert result.returncode != 0, section
            assert "AttributeError" not in result.stderr
            assert f"{section} 必须是映射" in result.stderr
            assert "ceva_64core_4e.yaml" in result.stderr
            manifest = json.loads((out / "manifest.json").read_text())
            assert manifest["result"]["status"] == "failed"
            assert manifest["result"]["failed_stage"] == "preflight"
    finally:
        base.write_text(original)


def test_light_mode_omits_empty_sweep_input_for_roofline(
        env_fixture, tmp_path):
    repo, reuse, log, _ = env_fixture
    _add_reuse_sweep_lane(reuse)
    out = tmp_path / "out-light-empty-sweep"
    result = _run(repo, "--output-dir", str(out), "--mode", "light",
                  "--reuse-results", str(reuse))
    assert result.returncode == 0, result.stdout + result.stderr
    roofline = _calls_for(log, "tokens_target_roofline.py")
    assert roofline
    assert "--sweep-jsonl" not in roofline[-1]

    out_rows = tmp_path / "out-light-sweep-rows"
    result = _run(repo, "--output-dir", str(out_rows), "--mode", "light",
                  "--reuse-results", str(reuse),
                  env={"STUB_SWEEP_ROWS": "1"})
    assert result.returncode == 0, result.stdout + result.stderr
    roofline = _calls_for(log, "tokens_target_roofline.py")
    assert "--sweep-jsonl" in roofline[-1]
    assert roofline[-1][roofline[-1].index("--sweep-jsonl") + 1] == str(
        out_rows.resolve() / "ceva-phase-bench"
        / "roofline_sweep_input.jsonl")


def test_containment_check_marks_git_unavailable_and_checked(
        env_fixture, tmp_path):
    repo, reuse, log, _ = env_fixture
    genesim = tmp_path / "flagOS" / "genesim"
    _git_init(repo)
    _git_init(genesim)
    badbin = tmp_path / "badbin"
    badbin.mkdir()
    bad_git = badbin / "git"
    bad_git.write_text("#!/bin/bash\nexit 1\n")
    bad_git.chmod(0o755)

    out_unavailable = tmp_path / "out-git-unavailable"
    result = _run(
        repo, "--output-dir", str(out_unavailable), "--mode", "light",
        "--reuse-results", str(reuse),
        env={"PATH": f"{badbin}:{os.environ['PATH']}"})
    assert result.returncode == 0, result.stdout + result.stderr
    manifest = json.loads((out_unavailable / "manifest.json").read_text())
    containment = manifest["output_containment"]
    assert containment["status"] == "not_run"
    assert containment["violations"] == []
    assert containment["unavailable"]
    assert any("git" in item["reason"] for item in containment["unavailable"])
    repo_entry = manifest["repositories"]["flagos-pim-compiler"]
    assert repo_entry["status_available"] is False
    assert "git" in repo_entry["status_reason"]

    out_checked = tmp_path / "out-git-checked"
    result = _run(repo, "--output-dir", str(out_checked), "--mode", "light",
                  "--reuse-results", str(reuse))
    assert result.returncode == 0, result.stdout + result.stderr
    manifest = json.loads((out_checked / "manifest.json").read_text())
    containment = manifest["output_containment"]
    assert containment["status"] == "checked"
    assert containment["violations"] == []
    assert containment["unavailable"] == []
    assert manifest["repositories"]["flagos-pim-compiler"][
        "status_available"] is True


def test_capacity_rejection_phrases_shared_across_entrypoints(tmp_path):
    from argparse import Namespace

    sys.path.insert(0, str(_REPO_ROOT))
    from scripts import (
        aggregate_ceva_bench, ceva_perf_eval, harvest_phase_results)

    for index, phrase in enumerate(("超过单个 TensorPU 容量", "超过单颗")):
        lane = tmp_path / f"lane-{index}"
        lane.mkdir()
        lane.joinpath("rounds.jsonl").write_text(json.dumps({
            "status": "error",
            "failure": f"compile: ValueError: {phrase} 8000000000 B",
        }) + "\n")
        assert ceva_perf_eval._classify_lane(lane)["status"] == (
            "capacity_rejected")
        assert aggregate_ceva_bench._tune_failure_summary(lane)[
            "status"] == "capacity_rejected"
        assert harvest_phase_results._lane_state(lane)[0] == (
            "capacity_rejected")
        args = Namespace(
            output_dir=str(tmp_path / f"cap-{index}"), reuse_results=None,
            mode="full", static_mode="reuse", lanes=None)
        evaluator = ceva_perf_eval.Evaluator(args)
        target = evaluator.phase_root / "strategy-pp1"
        target.mkdir(parents=True)
        target.joinpath("rounds.jsonl").write_text(json.dumps({
            "status": "error",
            "failure": f"compile: {phrase} 8000000000 B",
        }) + "\n")
        assert evaluator._capacity_rejection_recorded("strategypp1")


def test_capacity_rejection_recorded_requires_all_pp2_lanes_valid(tmp_path):
    from argparse import Namespace

    sys.path.insert(0, str(_REPO_ROOT))
    from scripts import ceva_perf_eval

    args = Namespace(
        output_dir=str(tmp_path / "cap-pp2"), reuse_results=None,
        mode="full", static_mode="reuse", lanes=None)
    evaluator = ceva_perf_eval.Evaluator(args)
    lane_names = ceva_perf_eval._stage_lane_names("pp2closedbatch")
    assert len(lane_names) == 9
    rejected_names = {"smpu-fitted-b1-out256", "smpu-closedbatch-8-out256"}
    for lane_name in lane_names:
        lane = evaluator.phase_root / lane_name
        lane.mkdir(parents=True)
        if lane_name in rejected_names:
            lane.joinpath("rounds.jsonl").write_text(json.dumps({
                "status": "error",
                "failure": (
                    "compile: ValueError: 超过单个 TensorPU 容量 8000000000 B"),
            }) + "\n")
            continue
        results = lane / "sim" / f"key-{lane_name}" / "attempt-a1" / "results"
        results.mkdir(parents=True)
        for name in (
                "summary.json", "batch_metrics.json",
                "communication_metrics.json", "memory_metrics.json",
                "pim_capacity_metrics.json", "run_manifest.json"):
            (results / name).write_text(json.dumps({"name": name}))
        lane.joinpath("best.json").write_text(json.dumps({
            "status": "success",
            "sim_key": f"key-{lane_name}",
            "paths": {"sim_dir": str(results.parent)},
        }))
    assert evaluator._capacity_rejection_recorded("lanes_pp2closedbatch")
    assert evaluator._capacity_rejection_recorded("lane_pp2closedbatch")

    success_lane = evaluator.phase_root / "pp2-fitted-64"
    success_lane.rename(evaluator.phase_root / "moved")
    assert not evaluator._capacity_rejection_recorded("lanes_pp2closedbatch")
    (evaluator.phase_root / "moved").rename(success_lane)

    rejected_log = (evaluator.phase_root / "smpu-closedbatch-8-out256"
                    / "rounds.jsonl")
    rejected_log.write_text(json.dumps({
        "status": "error", "failure": "compile: RuntimeError: 其他错误",
    }) + "\n")
    assert not evaluator._capacity_rejection_recorded("lanes_pp2closedbatch")


def test_non_utf8_stage_output_still_writes_failed_manifest(
        env_fixture, tmp_path):
    repo, reuse, log, _ = env_fixture
    out = tmp_path / "out-non-utf8"
    result = _run(
        repo, "--output-dir", str(out), "--mode", "light",
        "--reuse-results", str(reuse),
        env={"STUB_INVALID_UTF8": "aggregate_ceva_bench.py",
             "STUB_FAIL_SCRIPT": "aggregate_ceva_bench.py"})
    assert result.returncode != 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["result"]["status"] == "failed"
    assert manifest["result"]["failed_stage"] == "aggregate"
    assert manifest["result"]["failed_exit_code"] == 7
    log_entry = [stage for stage in manifest["stages"]
                 if stage["name"] == "aggregate"][0]
    log_text = (out / log_entry["log"]).read_text(encoding="utf-8")
    assert "\ufffd" in log_text
    assert "invalid-utf8" in log_text
    assert "bad-utf8" in log_text


def test_light_preflight_requires_model_config(env_fixture, tmp_path):
    repo, reuse, log, _ = env_fixture
    paths = json.loads((repo / "paths.json").read_text())
    model_config = Path(paths["llama2_7b_model_dir"]) / "config.json"
    original = model_config.read_text()
    try:
        model_config.unlink()
        out = tmp_path / "out-light-no-model"
        result = _run(repo, "--output-dir", str(out), "--mode", "light",
                      "--reuse-results", str(reuse))
        assert result.returncode != 0
        assert "config.json" in result.stderr
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["result"]["failed_stage"] == "preflight"
        assert manifest["stages"] == []

        model_config.write_text("{broken")
        out_broken = tmp_path / "out-light-broken-model"
        result = _run(repo, "--output-dir", str(out_broken), "--mode", "light",
                      "--reuse-results", str(reuse))
        assert result.returncode != 0
        assert "config.json" in result.stderr
        manifest = json.loads((out_broken / "manifest.json").read_text())
        assert manifest["result"]["failed_stage"] == "preflight"
        assert manifest["stages"] == []
    finally:
        model_config.write_text(original)


def test_auto_static_mode_failure_records_auto_in_manifest(
        full_env_fixture, tmp_path):
    repo, log, bash_log, _ = full_env_fixture
    genesim = tmp_path / "flagOS" / "genesim"
    trace = genesim / "traces" / "phase_bench.json"
    original = trace.read_text()
    try:
        trace.unlink()
        out_failed = tmp_path / "out-auto-failed"
        result = _run(repo, "--output-dir", str(out_failed), "--mode", "full",
                      "--lanes", "strategypp1")
        assert result.returncode != 0
        manifest = json.loads((out_failed / "manifest.json").read_text())
        assert manifest["result"]["failed_stage"] == "preflight"
        assert manifest["invocation"]["requested_static_mode"] == "auto"
        assert manifest["invocation"]["static_mode"] == "auto"
        assert "冻结静态输入校验失败" in manifest["result"]["message"]

        trace.write_text(original)
        out_reuse = tmp_path / "out-auto-reuse"
        result = _run(repo, "--output-dir", str(out_reuse), "--mode", "full",
                      "--lanes", "strategypp1")
        assert result.returncode == 0, result.stdout + result.stderr
        manifest = json.loads((out_reuse / "manifest.json").read_text())
        assert manifest["invocation"]["requested_static_mode"] == "auto"
        assert manifest["invocation"]["static_mode"] == "reuse"
    finally:
        trace.write_text(original)
