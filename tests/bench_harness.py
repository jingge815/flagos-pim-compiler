"""扫描脚本打桩测试的公用夹具：仓库的临时替身、记录参数并落盘假产物的桩 python。"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# 读写 test-results/ 的扫描脚本。并行与接力脚本在里面写日志、清目录，
# 必须在替身仓库里跑，不能碰真实仓库的结果目录。
SCAN_SCRIPTS = (
    "bench_model.sh", "run_ceva_bench.sh", "run_ceva_sweeps_parallel.sh",
    "run_phase_bench.sh")

# 桩 tune 的行为：按 --output-dir（没给时按配置自己的 output.dir）写出与真实落盘
# 同构的最小产物，泳道名记在 values 里。
_FAKE_TUNE = '''
import json
import os
import sys
from pathlib import Path

import yaml

args = sys.argv[1:]
entry = args[0]
if "--output-dir" in args:
    out = Path(args[args.index("--output-dir") + 1])
else:
    # 没给输出目录时与真实调优一致：用配置自己的 output.dir，
    # 按配置所在目录拼，不解析软链，产物才落在替身仓库里。
    config = Path(args[args.index("--config") + 1])
    out = Path(os.path.normpath(
        config.parent / yaml.safe_load(config.read_text())["output"]["dir"]))
lane = out.name


def results(sim, throughput):
    results_dir = sim / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "summary.json").write_text(json.dumps({
        "total_time_s": 10.0, "average_mean_tpot_s": 0.5,
        "average_ttft_s": 1.0, "throughput_tokens_per_s": throughput,
        "throughput_output_tokens_per_s": throughput / 2.0,
        "pipeline_utilization": 0.5, "communication_time_s": 1.0,
        "memory_service_time_s": 1.0,
        "pim_capacity_max_resident_bytes": 1_000_000_000,
        "result_maturity": "model_prediction"}))
    (results_dir / "batch_metrics.json").write_text(json.dumps({
        "group_size": 1, "group_count": 1, "groups": [{"decode_tokens": 9}]}))
    (results_dir / "run_manifest.json").write_text(json.dumps({
        "schema_version": "2",
        "inputs": {
            "model_ir": {"path": "m.ir", "sha256": "ee" * 32},
            "placement_sidecar": {"path": "p.json", "sha256": "dd" * 32},
            "request_trace": {"path": "t.json", "sha256": "cd" * 32}}}))
    for name in ("communication_metrics.json", "memory_metrics.json",
                 "pim_capacity_metrics.json"):
        (results_dir / name).write_text("{}")


out.mkdir(parents=True, exist_ok=True)
if entry.endswith("tune_sweep.py"):
    rows = []
    for index in range(2):
        sim_key = f"{lane}-point{index}"
        rows.append({"values": {"lane": lane, "point": index},
                     "status": "success", "sim_key": sim_key,
                     "sim_dir": f"{sim_key}/attempt-a1",
                     "metrics": {"throughput_tokens_per_s": 20.0 + index}})
        results(out / "sim" / sim_key / "attempt-a1", 20.0 + index)
    (out / "sweep.jsonl").write_text(
        "".join(json.dumps(row) + "\\n" for row in rows))
else:
    sim_key = f"{lane}-best"
    (out / "best.json").write_text(json.dumps({
        "status": "success", "score": 10.0, "candidate_id": "c1",
        "sim_key": sim_key, "paths": {"sim_dir": f"{sim_key}/attempt-a1"},
        "metrics": {"total_time_s": 10.0, "throughput_tokens_per_s": 30.0}}))
    results(out / "sim" / sim_key / "attempt-a1", 30.0)
'''


def make_bench_repo(tmp_path: Path, monkeypatch, *, write_products=False) -> Path:
    """建仓库的临时替身：复制扫描脚本、软链调优配置，PATH 前面放桩 python。

    write_products 为真时桩 python 还按 --output-dir 落盘假产物。桩 sleep 立即
    返回，并行脚本的批间等待不拖慢用例。调用记录在替身仓库的 calls.log。
    """
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in SCAN_SCRIPTS:
        shutil.copy(REPO / "scripts" / name, scripts / name)
    (tmp_path / "examples").mkdir()
    os.symlink(REPO / "examples" / "tune", tmp_path / "examples" / "tune")
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    body = f'echo "$*" >> "{tmp_path}/calls.log"\n'
    if write_products:
        helper = tmp_path / "fake_tune.py"
        helper.write_text(_FAKE_TUNE)
        body += f'exec "{sys.executable}" "{helper}" "$@"\n'
    else:
        body += "exit 0\n"
    for name, script in (("python", f"#!/bin/bash\n{body}"),
                         ("sleep", "#!/bin/bash\nexit 0\n")):
        (stubs / name).write_text(script)
        (stubs / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{stubs}:{os.environ['PATH']}")
    return tmp_path


def invocations(log: Path) -> list[list[str]]:
    """桩 python 记下的每次调用，按参数拆开。"""
    if not log.is_file():
        return []
    return [line.split() for line in log.read_text().splitlines()
            if line.strip()]


def run_in(repo: Path, *args: str):
    """在替身仓库里跑一份扫描脚本：args[0] 是 scripts/ 下的脚本名。"""
    return subprocess.run(["bash", f"scripts/{args[0]}", *args[1:]],
                          cwd=repo, capture_output=True, text=True)


def sentinel_baselines(repo: Path, *roots: str) -> None:
    """给每个结果根目录放一份内容不同的基线哨兵，用来核对谁被读、谁被动过。"""
    for index, root in enumerate(roots):
        best = repo / "test-results" / root / "baseline" / "best.json"
        best.parent.mkdir(parents=True)
        best.write_text(f"sentinel-{index}")


def config_lane(config: str) -> str:
    """配置文件 output.dir 的最后一段：泳道目录名的唯一出处。"""
    import yaml

    loaded = yaml.safe_load((REPO / config).read_text())
    return loaded["output"]["dir"].rsplit("/", 1)[-1]


def sweep_calls(calls: list[list[str]]) -> list[list[str]]:
    return [args for args in calls if args[0] == "scripts/tune_sweep.py"]


def tune_calls(calls: list[list[str]]) -> list[list[str]]:
    return [args for args in calls if args[0] == "scripts/tune_pipeline.py"]


def arg(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]
