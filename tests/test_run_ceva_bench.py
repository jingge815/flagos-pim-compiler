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


def _run(stage=None):
    args = ["bash", str(_SCRIPT)] + ([stage] if stage else [])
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
