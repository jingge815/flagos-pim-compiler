"""run_ceva_bench.sh 阶段分派的单测（round08 问题5）。

用 PATH 注入的桩 python 记录 tune/sweep 实际调用：覆盖 clock 五档展开、
all 完整集合不回归、未知阶段与零任务非零退出——阶段解析后必须有真实
任务被执行，禁止只打印完成信息。
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_ceva_bench.sh"


@pytest.fixture
def call_log(tmp_path, monkeypatch):
    """PATH 注入桩 python：记录每次 tune/sweep 的完整参数。"""
    log = tmp_path / "calls.log"
    stub = tmp_path / "python"
    stub.write_text(f'#!/bin/bash\necho "$*" >> "{log}"\nexit 0\n')
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    return log


def _run(stage=None, model=None):
    args = (["bash", str(_SCRIPT)] + ([stage] if stage else [])
            + ([model] if model else []))
    return subprocess.run(args, capture_output=True, text=True)


def _invocations(log):
    if not log.is_file():
        return []
    return [line.split() for line in log.read_text().splitlines()
            if line.strip()]


def _config_arg(args):
    return args[args.index("--config") + 1]


def _sweep_configs(log):
    return [_config_arg(args) for args in _invocations(log)
            if args and args[0] == "scripts/tune_sweep.py"]


def _tune_configs(log):
    return [_config_arg(args) for args in _invocations(log)
            if args and args[0] == "scripts/tune_pipeline.py"]


def test_clock_expands_five_tiers(call_log):
    # round08 问题5：帮助公开的 clock 阶段必须真实展开五个时钟档
    # （旧实现对 `clock` 零任务、只打印 done 且退出码 0）。
    result = _run("clock")
    assert result.returncode == 0, result.stderr
    assert _sweep_configs(call_log) == [
        f"examples/tune/ceva_sweep_clock_{mhz}.yaml"
        for mhz in (500, 600, 750, 900, 1000)]
    assert _tune_configs(call_log) == []


def test_strategy_stage_covers_all_lanes(call_log):
    # round17 问题3：公开 strategy 阶段必须实际覆盖 pp2/pp8/pp16/pp32
    # 四个独立泳道（各自独立输出目录；tp16_pp4 复用 baseline 目录的
    # 同候选结果）——修复前只跑聚合配置，报告引用的三个档无法再生。
    result = _run("strategy")
    assert result.returncode == 0, result.stderr
    assert _tune_configs(call_log) == [
        f"examples/tune/ceva_bench_strategy_pp{pp}.yaml"
        for pp in (2, 8, 16, 32)]
    assert _sweep_configs(call_log) == []


def test_all_full_set_not_regressed(call_log):
    # all 保持完整集合：6 个 tune（baseline、single、策略四泳道）+ 10 个
    # sweep（bandwidth、clock×5、ddr、comm、commrelay、int8sens），
    # 顺序即映射登记序。
    result = _run("all")
    assert result.returncode == 0, result.stderr
    assert _tune_configs(call_log) == [
        "examples/tune/ceva_bench_baseline.yaml",
        "examples/tune/ceva_bench_single.yaml",
        "examples/tune/ceva_bench_strategy_pp2.yaml",
        "examples/tune/ceva_bench_strategy_pp8.yaml",
        "examples/tune/ceva_bench_strategy_pp16.yaml",
        "examples/tune/ceva_bench_strategy_pp32.yaml"]
    assert len(_sweep_configs(call_log)) == 10


def test_single_stage_runs_its_own_tasks(call_log):
    result = _run("baseline")
    assert result.returncode == 0, result.stderr
    assert _tune_configs(call_log) == [
        "examples/tune/ceva_bench_baseline.yaml"]
    assert _sweep_configs(call_log) == []


def test_qwen3_uses_legal_strategies_and_isolated_outputs(call_log):
    """Qwen3 的全部扫描：切分只取 64 台 DPU 上合法的 pp8/pp16/pp32/pp64，输出与 Llama 分开。"""
    root = "test-results/ceva-bench-qwen3-32b/"
    result = _run("all", "qwen3-32b")
    assert result.returncode == 0, result.stderr
    calls = _invocations(call_log)
    # Llama 的 pp2 泳道（tp32_pp2）对 Qwen 没有合法对应，不进任务清单：5 次 tune 加 10 次 sweep。
    assert len(calls) == 15
    for args in calls:
        assert args[args.index("--model") + 1] == "qwen3-32b"
        output = args[args.index("--output-dir") + 1]
        assert output.startswith(root)
        assert "llama2" not in output
    tune_calls = [args for args in calls if args[0] == "scripts/tune_pipeline.py"]
    # 基线与单请求取推荐的 pp8，策略泳道依次是 pp16、pp32、pp64。
    assert [int(args[args.index("--num-stages") + 1])
            for args in tune_calls] == [8, 8, 16, 32, 64]
    assert [args[args.index("--output-dir") + 1] for args in tune_calls] == [
        root + "baseline", root + "single",
        root + "strategy-pp16", root + "strategy-pp32", root + "strategy-pp64"]
    outputs = [args[args.index("--output-dir") + 1] for args in calls]
    assert len(outputs) == len(set(outputs))
    sweep_calls = [args for args in calls if args[0] == "scripts/tune_sweep.py"]
    # 扫描都读 Qwen 自己的基线，并固定在基线策略 pp8。
    assert all(args[args.index("--best") + 1] == root + "baseline/best.json"
               for args in sweep_calls)
    assert all(int(args[args.index("--num-stages") + 1]) == 8
               for args in sweep_calls)


def test_qwen3_strategy_points_are_distinct_splits(call_log):
    """切分维度不少于三个有效点：Qwen3 的基线与三条策略泳道是四个不同的切分。"""
    result = _run("all", "qwen3-32b")
    assert result.returncode == 0, result.stderr
    tune = [args for args in _invocations(call_log)
            if args[0] == "scripts/tune_pipeline.py"]
    stages = {int(args[args.index("--num-stages") + 1]) for args in tune}
    assert len(stages) >= 3
    assert stages == {8, 16, 32, 64}


def test_qwen3_strategy_stage_runs_the_other_legal_points(call_log):
    result = _run("strategy", "qwen3-32b")
    assert result.returncode == 0, result.stderr
    calls = _invocations(call_log)
    assert [_config_arg(args) for args in calls] == [
        "examples/tune/ceva_bench_strategy_pp8.yaml",
        "examples/tune/ceva_bench_strategy_pp16.yaml",
        "examples/tune/ceva_bench_strategy_pp32.yaml"]
    assert [int(args[args.index("--num-stages") + 1]) for args in calls] == [16, 32, 64]


def test_unknown_stage_fails_nonzero(call_log):
    # 未知阶段非零退出且不启动任何任务（旧实现静默空跑、退出码 0）。
    result = _run("bogus")
    assert result.returncode != 0
    assert "未知阶段" in result.stderr
    assert _invocations(call_log) == []


def test_every_task_has_existing_config(call_log):
    # 映射登记的每个配置文件都真实存在：阶段名与配置集合单一来源，
    # 新增/改名阶段写错名字在入口测试即暴露。
    result = _run("all")
    assert result.returncode == 0, result.stderr
    repo = Path(__file__).resolve().parents[1]
    for args in _invocations(call_log):
        config = repo / _config_arg(args)
        assert config.is_file(), f"映射引用的配置不存在：{config}"


_REPO = Path(__file__).resolve().parents[1]

# 真实维度的模型配置：dry-run 只读 config.json 判断切分是否合法，不装载权重。
_REAL_DIMS = {
    "LLAMA2_7B_MODEL_DIR": {
        "hidden_size": 4096, "intermediate_size": 11008, "num_hidden_layers": 32,
        "num_attention_heads": 32, "num_key_value_heads": 32, "vocab_size": 32000},
    "QWEN3_32B_MODEL_DIR": {
        "hidden_size": 5120, "intermediate_size": 25600, "num_hidden_layers": 64,
        "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 128,
        "vocab_size": 151936},
}


def _real_dry_run(tmp_path, monkeypatch, *extra):
    """用仓内原始配置跑真实的 tune_pipeline --dry-run，只把模型目录与输出目录换到临时目录。"""
    import json
    import sys

    for env, dims in _REAL_DIMS.items():
        model_dir = tmp_path / env.lower()
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps(dims))
        monkeypatch.setenv(env, str(model_dir))
    return subprocess.run(
        [sys.executable, "scripts/tune_pipeline.py", "--config",
         "examples/tune/ceva_bench_baseline.yaml", "--dry-run", "--output-dir",
         str(tmp_path / "dry"), *extra],
        capture_output=True, text=True, cwd=_REPO)


def test_baseline_dry_run_loads_frozen_trace_from_genesim_repo(tmp_path, monkeypatch):
    """仓内原始配置的 dry-run 直接可用：饱和基准轨迹在 genesim 仓里，不靠仓外的归档副本。"""
    result = _real_dry_run(tmp_path, monkeypatch)
    assert result.returncode == 0, result.stderr
    assert "轨迹: 64 个请求，最长提示 128" in result.stdout
    assert "合法候选 1 个" in result.stdout and "tp16_pp4" in result.stdout


def test_qwen3_baseline_dry_run_enumerates_legal_candidate(tmp_path, monkeypatch):
    """Qwen3 的 dry-run 读同一份仓内冻结轨迹，合法候选是 tp8_pp8。"""
    result = _real_dry_run(
        tmp_path, monkeypatch, "--model", "qwen3-32b", "--num-stages", "8")
    assert result.returncode == 0, result.stderr
    assert "轨迹: 64 个请求，最长提示 128" in result.stdout
    assert "合法候选 1 个" in result.stdout and "tp8_pp8" in result.stdout


_QWEN3_ROOT = "test-results/ceva-bench-qwen3-32b"
_SEQUENTIAL_SWEEP_LANES = [
    "sweep-bandwidth", "sweep-clock-500", "sweep-clock-600", "sweep-clock-750",
    "sweep-clock-900", "sweep-clock-1000", "sweep-ddr", "sweep-comm",
    "sweep-comm-relay", "sweep-int8sens"]


def test_qwen3_sweep_outputs_use_lane_names_from_configs(call_log):
    """Qwen3 扫描的输出目录是模型根目录加配置里的泳道名，不另起名字。"""
    import yaml

    result = _run("all", "qwen3-32b")
    assert result.returncode == 0, result.stderr
    sweeps = [args for args in _invocations(call_log)
              if args[0] == "scripts/tune_sweep.py"]
    lanes = [Path(args[args.index("--output-dir") + 1]).name for args in sweeps]
    repo = Path(__file__).resolve().parents[1]
    assert lanes == [yaml.safe_load((repo / _config_arg(args)).read_text())[
        "output"]["dir"].rsplit("/", 1)[-1] for args in sweeps]
    assert lanes == _SEQUENTIAL_SWEEP_LANES


def test_qwen3_scan_outputs_are_collected_by_real_aggregator(
        tmp_path, monkeypatch, capsys):
    """打桩跑完 Qwen3 的 all，再让真实的汇总入口读临时产物。

    六类扫描每一条泳道都进汇总表，带宽与 DDR 两类还进 roofline 互证输入；
    修复前扫描目录叫 ceva_sweep_*，汇总器只认 sweep-*，一条都收不到。
    """
    import json

    from scripts.aggregate_ceva_bench import main as aggregate_main
    from tests.bench_harness import make_bench_repo

    repo = make_bench_repo(tmp_path, monkeypatch, write_products=True)
    result = subprocess.run(
        ["bash", "scripts/run_ceva_bench.sh", "all", "qwen3-32b"],
        cwd=repo, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    root = repo / _QWEN3_ROOT
    assert sorted(path.name for path in root.iterdir()) == sorted([
        "baseline", "single", "strategy-pp16", "strategy-pp32", "strategy-pp64",
        *_SEQUENTIAL_SWEEP_LANES])

    assert aggregate_main(["--root", str(root)]) == 0

    aggregate = json.loads((root / "aggregate.json").read_text())
    assert set(aggregate) == {
        "baseline", "single", "strategy-pp16", "strategy-pp32", "strategy-pp64",
        *_SEQUENTIAL_SWEEP_LANES}
    for name in ("baseline", "single", "strategy-pp16", "strategy-pp32",
                 "strategy-pp64"):
        assert aggregate[name]["best"]["status"] == "success", name
        assert aggregate[name]["best"]["validation"] == [], name
    for lane in _SEQUENTIAL_SWEEP_LANES:
        assert [row["status"] for row in aggregate[lane]] == ["success", "success"], lane
        assert all(row.get("missing_result_files", []) == []
                   for row in aggregate[lane]), lane
    roofline = [json.loads(line) for line in
                (root / "roofline_sweep_input.jsonl").read_text().splitlines()
                if line.strip()]
    # 带宽、DDR 两类属于带宽维度，是 roofline 互证输入的来源；时钟、通信、精度不混入。
    assert sorted({row["values"]["lane"] for row in roofline}) == [
        "sweep-bandwidth", "sweep-ddr"]
    assert len(roofline) == 4
    capsys.readouterr()


_LLAMA_SENTINEL = "sentinel-0"


def _sentinel_baselines(repo: Path) -> Path:
    """两个模型的基线 best.json 各放一份内容不同的哨兵，返回缺省模型那一份。"""
    from tests.bench_harness import sentinel_baselines

    sentinel_baselines(repo, "ceva-bench", "ceva-bench-qwen3-32b")
    return repo / "test-results" / "ceva-bench" / "baseline" / "best.json"


def test_qwen3_parallel_sweep_outputs_are_collected_by_real_aggregator(
        tmp_path, monkeypatch, capsys):
    """并行入口写出的扫描目录同样被真实汇总入口收到，带宽与 DDR 的六条进 roofline 互证输入。"""
    import json

    from scripts.aggregate_ceva_bench import main as aggregate_main
    from tests.bench_harness import (arg, invocations, make_bench_repo, run_in,
                                      sweep_calls)

    repo = make_bench_repo(tmp_path, monkeypatch, write_products=True)
    assert run_in(repo, "run_ceva_bench.sh", "baseline", "qwen3-32b").returncode == 0
    assert run_in(repo, "run_ceva_sweeps_parallel.sh", "qwen3-32b").returncode == 0
    root = repo / _QWEN3_ROOT

    assert aggregate_main(["--root", str(root)]) == 0

    sweeps = sweep_calls(invocations(tmp_path / "calls.log"))
    lanes = {Path(arg(args, "--output-dir")).name for args in sweeps}
    assert len(lanes) == 16 and all(lane.startswith("sweep-") for lane in lanes)
    aggregate = json.loads((root / "aggregate.json").read_text())
    assert set(aggregate) == lanes | {"baseline"}
    assert all(len(aggregate[lane]) == 2 for lane in lanes)
    roofline = [json.loads(line) for line in
                (root / "roofline_sweep_input.jsonl").read_text().splitlines()
                if line.strip()]
    assert sorted({row["values"]["lane"] for row in roofline}) == [
        "sweep-bandwidth-a", "sweep-bandwidth-b", "sweep-ddr-a-a1",
        "sweep-ddr-a-a2", "sweep-ddr-b-b1", "sweep-ddr-b-b2"]
    capsys.readouterr()


def test_parallel_sweeps_default_model_unchanged(tmp_path, monkeypatch):
    """反向对照：缺省模型的并行扫描不带任何模型参数，日志仍落原目录。"""
    from tests.bench_harness import invocations, make_bench_repo, run_in, sweep_calls

    repo = make_bench_repo(tmp_path, monkeypatch)
    llama_best = _sentinel_baselines(repo)
    result = run_in(repo, "run_ceva_sweeps_parallel.sh")
    assert result.returncode == 0, result.stderr
    sweeps = sweep_calls(invocations(tmp_path / "calls.log"))
    assert len(sweeps) == 16
    for args in sweeps:
        assert args == ["scripts/tune_sweep.py", "--config", args[2], "--best",
                        "test-results/ceva-bench/baseline/best.json"]
        assert (repo / "test-results" / "ceva-bench" / "logs"
                / f"{Path(args[2]).stem}.log").is_file()
    assert llama_best.read_text() == _LLAMA_SENTINEL


def test_parallel_sweeps_qwen3_reads_only_qwen_root(tmp_path, monkeypatch):
    """Qwen3 的并行扫描读自己的基线、写自己的目录，缺省模型的目录一个字节不动。"""
    from tests.bench_harness import arg, config_lane, invocations, make_bench_repo, run_in, sweep_calls

    repo = make_bench_repo(tmp_path, monkeypatch)
    llama_best = _sentinel_baselines(repo)
    llama_tree = sorted(path for path in (repo / "test-results" / "ceva-bench").rglob("*"))
    result = run_in(repo, "run_ceva_sweeps_parallel.sh", "qwen3-32b")
    assert result.returncode == 0, result.stderr
    sweeps = sweep_calls(invocations(tmp_path / "calls.log"))
    assert len(sweeps) == 16
    for args in sweeps:
        lane = config_lane(arg(args, "--config"))
        assert arg(args, "--best") == f"{_QWEN3_ROOT}/baseline/best.json"
        assert arg(args, "--model") == "qwen3-32b"
        assert arg(args, "--num-stages") == "8"
        assert arg(args, "--output-dir") == f"{_QWEN3_ROOT}/{lane}"
        assert (repo / _QWEN3_ROOT / "logs"
                / f"{Path(arg(args, '--config')).stem}.log").is_file()
    assert sorted(path for path in (repo / "test-results" / "ceva-bench").rglob("*")) == llama_tree
    assert llama_best.read_text() == _LLAMA_SENTINEL


def test_parallel_sweeps_qwen3_without_own_baseline_fails_before_launch(
        tmp_path, monkeypatch):
    """缺自己的 best.json 就在发射之前失败，不退回去读缺省模型的基线。"""
    from tests.bench_harness import invocations, make_bench_repo, run_in

    repo = make_bench_repo(tmp_path, monkeypatch)
    llama_best = _sentinel_baselines(repo)
    (repo / _QWEN3_ROOT / "baseline" / "best.json").unlink()
    result = run_in(repo, "run_ceva_sweeps_parallel.sh", "qwen3-32b")
    assert result.returncode != 0
    assert f"缺少 {_QWEN3_ROOT}/baseline/best.json" in result.stdout
    assert invocations(tmp_path / "calls.log") == []
    assert llama_best.read_text() == _LLAMA_SENTINEL


def test_parallel_and_sequential_sweeps_agree_on_shared_configs(tmp_path, monkeypatch):
    """并行与顺序入口对同一份扫描配置给出同一组参数：模型、段数、基线与输出目录。"""
    from tests.bench_harness import invocations, make_bench_repo, run_in, sentinel_baselines, sweep_calls

    for model in ("llama2-7b", "qwen3-32b"):
        work = tmp_path / model
        work.mkdir()
        repo = make_bench_repo(work, monkeypatch)
        sentinel_baselines(repo, "ceva-bench", "ceva-bench-qwen3-32b")
        assert run_in(repo, "run_ceva_bench.sh", "all", model).returncode == 0
        sequential = {args[2]: args for args in
                      sweep_calls(invocations(work / "calls.log"))}
        (work / "calls.log").unlink()
        assert run_in(repo, "run_ceva_sweeps_parallel.sh", model).returncode == 0
        parallel = {args[2]: args for args in sweep_calls(invocations(work / "calls.log"))}
        shared = sorted(set(sequential) & set(parallel))
        # 顺序入口用合并配置跑带宽、DDR、通信；时钟五档、通信接力与 INT8 敏感性两边各是同一份配置。
        assert shared == [
            "examples/tune/ceva_sweep_clock_1000.yaml",
            "examples/tune/ceva_sweep_clock_500.yaml",
            "examples/tune/ceva_sweep_clock_600.yaml",
            "examples/tune/ceva_sweep_clock_750.yaml",
            "examples/tune/ceva_sweep_clock_900.yaml",
            "examples/tune/ceva_sweep_comm_relay.yaml",
            "examples/tune/ceva_sweep_int8sens.yaml"]
        assert all(sequential[config] == parallel[config] for config in shared)


def _load_yaml(path: Path) -> dict:
    """最小 YAML 读取（只依赖缩进结构取 space.strategy/output.dir）。"""
    import yaml
    return yaml.safe_load(path.read_text())


def test_report_strategy_points_have_unique_lanes():
    """round17 问题3：报告表 2 的每个策略点都有唯一生成任务与输出目录。

    从 techdoc 表 2 反向核对：每个策略（tpW_ppS）必须由恰好一份泳道
    YAML（或 baseline 复用）生成，泳道输出目录互不相同且与策略一一
    对应——报告数据点→生成任务的覆盖关系由测试钉住，不再靠手工名单。
    """
    repo = Path(__file__).resolve().parents[1]
    techdoc = (repo / "docs/techdoc-ceva-perf-bottleneck-20261123.md"
               ).read_text()
    # 表 2 策略列形如 "| tp8_pp8 |" 或 "| tp16_pp4（基线） |"。
    import re
    strategies = sorted(set(re.findall(
        r"^\| (tp\d+_pp\d+)", techdoc, flags=re.MULTILINE)))
    assert strategies, "未从 techdoc 表 2 解析到策略点"
    lane_by_strategy = {}
    for lane in sorted((repo / "examples/tune").glob(
            "ceva_bench_strategy_pp*.yaml")):
        config = _load_yaml(lane)
        num_dpus = config["space"]["strategy"]["num_dpus"]
        stages_list = config["space"]["strategy"]["num_stages"]
        assert len(num_dpus) == 1 and len(stages_list) == 1, (
            f"泳道 {lane.name} 必须是单候选配置")
        tp = num_dpus[0] // stages_list[0]
        key = f"tp{tp}_pp{stages_list[0]}"
        assert key not in lane_by_strategy, f"策略 {key} 有多份泳道"
        lane_by_strategy[key] = lane
    baseline = _load_yaml(repo / "examples/tune/ceva_bench_baseline.yaml")
    baseline_stages = baseline["space"]["strategy"]["num_stages"]
    baseline_tp = (baseline["space"]["strategy"]["num_dpus"][0]
                   // baseline_stages[0])
    lane_by_strategy[f"tp{baseline_tp}_pp{baseline_stages[0]}"] = (
        repo / "examples/tune/ceva_bench_baseline.yaml")
    for strategy in strategies:
        assert strategy in lane_by_strategy, (
            f"表 2 策略 {strategy} 没有唯一生成泳道")
    # 泳道输出目录互不相同（同名目录会让聚合索引歧义）。
    output_dirs = {
        _load_yaml(lane)["output"]["dir"]
        for lane in lane_by_strategy.values()}
    assert len(output_dirs) == len(lane_by_strategy), "泳道输出目录重复"
