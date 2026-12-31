"""相位域矩阵收割：策略表要列全泳道，B=32 档不再写成容量拒绝。"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import harvest_phase_results as harvest  # noqa: E402


def _summary(total):
    return {"total_time_s": total, "average_mean_tpot_s": total / 100,
            "average_ttft_s": 1.0, "throughput_tokens_per_s": 50.0,
            "throughput_output_tokens_per_s": 10.0, "pipeline_utilization": 0.1,
            "communication_time_s": 5.0, "memory_service_time_s": 1.0,
            "pim_capacity_max_resident_bytes": 1_000_000_000}


def _lane(root: Path, name: str, total: float) -> None:
    """一条带成功 best.json 的泳道目录。"""
    sim = root / name / "sim" / f"key_{name}" / "attempt-1" / "results"
    sim.mkdir(parents=True)
    sim.joinpath("summary.json").write_text(json.dumps(_summary(total)))
    sim.joinpath("batch_metrics.json").write_text(json.dumps({
        "group_size": 1, "group_count": 1,
        "groups": [{"decode_tokens": 9}]}))
    root.joinpath(name, "best.json").write_text(json.dumps({
        "status": "success", "sim_key": f"key_{name}",
        "paths": {"sim_dir": str(sim.parent)}}))


def test_strategy_table_covers_every_strategy_lane():
    """策略表的目录清单与 run_phase_bench.sh 的策略任务一一对应，32 核三档在内。"""
    text = (Path(__file__).resolve().parent.parent / "scripts" / "run_phase_bench.sh").read_text()
    tasks = {f"strategy-{lane}" for lane in ("pp16", "pp8", "pp4", "pp2", "pp1-b32",
                                            "pp1-b16", "pp1-b1", "tp2-contrast",
                                            "32c-tp16_pp2", "32c-tp8_pp4", "32c-tp4_pp8")}
    dirs = {dname for dname, _ in harvest.STRATEGY_DIRS}
    assert tasks <= dirs, tasks - dirs
    assert dirs <= tasks | {"single", "single-smpu-out128"}, dirs - tasks


def test_b32_lane_is_no_longer_labelled_rejected(tmp_path, monkeypatch, capsys):
    """KV INT8 后单颗 SMPU 的 B=32 档放得下并实测，表里的展示名不再带容量拒绝。"""
    labels = dict(harvest.STRATEGY_DIRS)
    assert labels["strategy-pp1-b32"] == "pp1（B=32）"
    for name, total in (("baseline", 100.0), ("strategy-pp1-b32", 50.0),
                        ("strategy-32c-tp16_pp2", 60.0)):
        _lane(tmp_path, name, total)
    monkeypatch.setattr(harvest, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["harvest", "-o", str(tmp_path / "matrix.md")])
    harvest.main()
    text = (tmp_path / "matrix.md").read_text()
    row = next(line for line in text.splitlines() if line.startswith("| pp1（B=32）"))
    assert "50.00" in row and "-50.0%" in row
    assert "32c tp16_pp2" in text and "60.00" in text
    assert "容量拒绝" not in text


def _lane_files(root: Path, name: str, total: float, tpot: float, *,
                capacity: int | float | None = 6_000_000_000, group: int = 1,
                groups: list[dict] | None = None, ttft: float = 1.0,
                comm: dict | None = None, sweep: bool = False) -> None:
    """一条带摘要（与可选台账/批指标）的泳道目录。"""
    sim = root / name / "sim" / f"key_{name}" / "attempt-1" / "results"
    sim.mkdir(parents=True, exist_ok=True)
    summary = _summary(total)
    summary["average_mean_tpot_s"] = tpot
    summary["average_ttft_s"] = ttft
    if capacity is not None:
        summary["pim_capacity_max_resident_bytes"] = capacity
    sim.joinpath("summary.json").write_text(json.dumps(summary))
    batch = {"group_size": group}
    if groups is None:
        groups = [{"decode_tokens": 9}]
    batch["groups"] = groups
    batch["group_count"] = len(groups)
    sim.joinpath("batch_metrics.json").write_text(json.dumps(batch))
    if comm is not None:
        sim.joinpath("communication_metrics.json").write_text(json.dumps(comm))
    if sweep:
        root.joinpath(name, "sweep.jsonl").write_text(json.dumps({
            "status": "success", "sim_key": f"key_{name}",
            "sim_dir": str(sim.parent)}) + "\n")
    else:
        root.joinpath(name, "best.json").write_text(json.dumps({
            "status": "success", "sim_key": f"key_{name}",
            "paths": {"sim_dir": str(sim.parent)}}))


def _comm(total_bytes: int, links: dict, ports: dict | None = None) -> dict:
    out = {"total_bytes": total_bytes, "links": {
        key: {"busy_time_s": busy} for key, busy in links.items()}}
    if ports is not None:
        out["ports"] = {key: {"busy_time_s": busy}
                        for key, busy in ports.items()}
    return out


def test_harvest_reports_decode_throughput_capacity_and_new_lanes(
        tmp_path, monkeypatch, capsys):
    """新增厂商链合批泳道入表，补解码聚合吞吐与容量占用两列。"""
    _lane_files(tmp_path, "baseline", 10.0, 0.5)
    _lane_files(tmp_path, "smpu-vclosedbatch-2", 8.0, 0.004,
                capacity=5_000_000_000, group=2,
                groups=[{"decode_tokens": 1750.0},
                        {"decode_tokens": 1750.0}])
    monkeypatch.setattr(harvest, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["harvest", "-o", str(tmp_path / "m.md")])
    harvest.main()
    text = (tmp_path / "m.md").read_text()
    assert "## 厂商链真多 batch（单颗 SMPU）" in text
    row = next(line for line in text.splitlines()
               if line.startswith("| G=2 |"))
    # 解码聚合 = 各组 decode_tokens 之和 (3500) / (total 8 - TTFT 1)
    assert "500.0" in row
    assert "5.00 GB" in row


@pytest.mark.parametrize("lane,total,tpot,ttft,groups,expected", [
    ("fitted-64", 68.70897218347581, 0.6194813991498126,
     29.48737608462955, [{"decode_tokens": 63}] * 64, 102.8005),
    ("closedbatch-2", 72.75680684443604, 0.46871669302859875,
     43.10807878890137, [{"decode_tokens": 126}] * 32, 135.9923),
    ("smpu-fitted-b1", 828.1973991918503, 6.140864765472471,
     441.22675547289987, [{"decode_tokens": 63}] * 32, 5.2097),
    ("strategy-pp4", 15.362926731017282, 0.1444659954627416,
     6.233426370904461, [{"decode_tokens": 63}] * 64, 441.645),
    ("strategy-pp8", 19.506420635002613, 0.11490157213166997,
     12.236861607779312, [{"decode_tokens": 63}] * 64, 554.642),
])
def test_harvest_real_structure_decode_aggregate_matches_report(
        tmp_path, lane, total, tpot, ttft, groups, expected):
    """并发、整机合批与单颗拟合三类真实结构：多组合批组按总 token 求和计算。"""
    _lane_files(tmp_path, lane, total, tpot, ttft=ttft, groups=groups)
    summary = harvest.lane_summary(tmp_path / lane)
    assert summary["decode_aggregate_tokens_per_s"] == pytest.approx(
        expected, rel=1e-4)


def test_lane_report_rejects_invalid_source_fields(tmp_path):
    """源字段缺失、非正或非有限时直接判定不可判定，不用默认值横杠掩盖。"""
    cases = [
        {"average_mean_tpot_s": 0.0},
        {"average_mean_tpot_s": -1.0},
        {"average_mean_tpot_s": float("nan")},
        {"average_mean_tpot_s": float("inf")},
        {"pim_capacity_max_resident_bytes": -1},
        {"pim_capacity_max_resident_bytes": float("nan")},
        {"total_time_s": 1.0},  # 不大于 average_ttft_s=1.0
        {"throughput_output_tokens_per_s": -1.0},
        {"pim_capacity_max_resident_bytes": None},
    ]
    for index, override in enumerate(cases):
        name = f"bad-{index}"
        _lane_files(tmp_path, name, 10.0, 0.5)
        path = next((tmp_path / name).rglob("summary.json"))
        summary = json.loads(path.read_text())
        for key, value in override.items():
            if value is None:
                summary.pop(key, None)
            else:
                summary[key] = value
        path.write_text(json.dumps(summary))
        with pytest.raises(RuntimeError, match="不可判定|正数|非负|有限"):
            harvest.lane_summary(tmp_path / name)
    # 批量指标结构非法同样拒绝
    _lane_files(tmp_path, "bad-groups", 10.0, 0.5)
    batch = next((tmp_path / "bad-groups").rglob("batch_metrics.json"))
    for broken in (
            {"group_size": 1, "group_count": 1},
            {"group_size": 1, "group_count": 2,
             "groups": [{"decode_tokens": 9}]},
            {"group_size": 1, "group_count": 1, "groups": [{}]},
            {"group_size": 1, "group_count": 1,
             "groups": [{"decode_tokens": float("nan")}]},
            {"group_size": 1, "group_count": 1,
             "groups": [{"decode_tokens": -1}]}):
        batch.write_text(json.dumps(broken))
        with pytest.raises(RuntimeError, match="不可判定"):
            harvest.lane_summary(tmp_path / "bad-groups")


def test_harvest_closure_checks_pass_and_print_delta(tmp_path, monkeypatch):
    """闭合检查：字节相等、链路忙时不超过总时延、差值在界内且贴近最忙端口。"""
    base_comm = _comm(100, {"LINK:HOST": 1.5, "PIM_EXTERNAL:0:0": 0.5},
                      {"PIM_EXTERNAL:0:0": 0.5, "PIM_EXTERNAL:0:1": 1.2})
    free_comm = _comm(100, {"LINK:HOST": 0.0},
                      {"PIM_EXTERNAL:0:0": 0.0})
    _lane_files(tmp_path, "baseline", 10.0, 0.5, comm=base_comm)
    _lane_files(tmp_path, "sweep-commfree", 8.9, 0.4, comm=free_comm,
                sweep=True)
    lines = harvest.closure_report(tmp_path)
    text = "\n".join(lines)
    assert "通信总字节相等" in text and "通过" in text
    assert "每条链路忙碌时间不超过总时延" in text
    assert "差值在零与全部链路忙碌时间之和之间" in text
    assert "1.100" in text or "1.1" in text
    assert "提示" not in text


def test_harvest_closure_prints_hint_when_delta_far_from_busiest_port(
        tmp_path):
    """差值与最忙端口忙碌时间相差超过 15% 时打印提示，不当作硬失败。"""
    base_comm = _comm(100, {"LINK:HOST": 1.0},
                      {"PIM_EXTERNAL:0:0": 0.2})
    free_comm = _comm(100, {"LINK:HOST": 0.0},
                      {"PIM_EXTERNAL:0:0": 0.0})
    _lane_files(tmp_path, "baseline", 10.0, 0.5, comm=base_comm)
    _lane_files(tmp_path, "sweep-commfree", 9.0, 0.4, comm=free_comm,
                sweep=True)
    text = "\n".join(harvest.closure_report(tmp_path))
    assert "提示" in text and "15%" in text


def test_harvest_closure_flags_mismatched_bytes_and_overbusy_link(tmp_path):
    """字节不相等或链路忙碌时间超过总时延都判不通过。"""
    base_comm = _comm(100, {"LINK:HOST": 20.0},
                      {"PIM_EXTERNAL:0:0": 20.0})
    free_comm = _comm(90, {"LINK:HOST": 0.0},
                      {"PIM_EXTERNAL:0:0": 0.0})
    _lane_files(tmp_path, "baseline", 10.0, 0.5, comm=base_comm)
    _lane_files(tmp_path, "sweep-commfree", 8.0, 0.4, comm=free_comm,
                sweep=True)
    text = "\n".join(harvest.closure_report(tmp_path))
    assert "未通过" in text
    assert "通信总字节相等" in text


@pytest.mark.parametrize("missing", ["total_bytes", "links", "ports"])
def test_harvest_closure_requires_required_fields(tmp_path, missing):
    """基线与通信免费台账缺任一必需字段都判未通过并列出缺失项。"""
    base_comm = _comm(100, {"LINK:HOST": 1.0}, {"PIM_EXTERNAL:0:0": 0.5})
    free_comm = _comm(100, {"LINK:HOST": 0.0}, {"PIM_EXTERNAL:0:0": 0.0})
    free_comm.pop(missing)
    _lane_files(tmp_path, "baseline", 10.0, 0.5, comm=base_comm)
    _lane_files(tmp_path, "sweep-commfree", 9.0, 0.4, comm=free_comm,
                sweep=True)
    text = "\n".join(harvest.closure_report(tmp_path))
    assert "未通过" in text
    assert missing in text


def test_harvest_closure_rejects_empty_ports_ledger(tmp_path):
    """端口台账为空时不得回退到 links，直接判未通过。"""
    base_comm = _comm(100, {"LINK:HOST": 1.0}, {})
    free_comm = _comm(100, {"LINK:HOST": 0.0}, {"PIM_EXTERNAL:0:0": 0.0})
    _lane_files(tmp_path, "baseline", 10.0, 0.5, comm=base_comm)
    _lane_files(tmp_path, "sweep-commfree", 9.0, 0.4, comm=free_comm,
                sweep=True)
    text = "\n".join(harvest.closure_report(tmp_path))
    assert "未通过" in text
    assert "ports" in text


def test_harvest_closure_flags_overbusy_port(tmp_path):
    """端口忙碌时间超过总时延（即使链路都未超）也判未通过。"""
    base_comm = _comm(100, {"LINK:HOST": 1.0}, {"PIM_EXTERNAL:0:0": 20.0})
    free_comm = _comm(100, {"LINK:HOST": 0.0}, {"PIM_EXTERNAL:0:0": 0.0})
    _lane_files(tmp_path, "baseline", 10.0, 0.5, comm=base_comm)
    _lane_files(tmp_path, "sweep-commfree", 9.0, 0.4, comm=free_comm,
                sweep=True)
    text = "\n".join(harvest.closure_report(tmp_path))
    assert "未通过" in text
    assert "端口" in text


def test_harvest_closure_rejects_entry_missing_or_invalid_busy_time(tmp_path):
    """链路与端口条目缺 busy_time_s 或取值非法时判未通过并列出字段。"""
    base_comm = {"total_bytes": 100, "links": {
        "LINK:HOST": {"busy_time_s": 1.0},
        "PIM_EXTERNAL:0:0": {}}, "ports": {
        "PIM_EXTERNAL:0:0": {"busy_time_s": 0.5}}}
    free_comm = _comm(100, {"LINK:HOST": 0.0},
                      {"PIM_EXTERNAL:0:0": 0.0})
    _lane_files(tmp_path, "baseline", 10.0, 0.5, comm=base_comm)
    _lane_files(tmp_path, "sweep-commfree", 9.0, 0.4, comm=free_comm,
                sweep=True)
    text = "\n".join(harvest.closure_report(tmp_path))
    assert "未通过" in text and "busy_time_s" in text
    assert "PIM_EXTERNAL:0:0" in text
    for bad in (-1.0, True, "0.5", float("nan")):
        bad_comm = _comm(100, {"LINK:HOST": 1.0},
                         {"PIM_EXTERNAL:0:0": bad})
        _lane_files(tmp_path, "baseline", 10.0, 0.5, comm=bad_comm)
        text = "\n".join(harvest.closure_report(tmp_path))
        assert "未通过" in text and "busy_time_s" in text, bad


def test_harvest_lane_summary_requires_batch_metrics_group_size(tmp_path):
    """缺少 batch_metrics.json 或组大小非正整数时聚合吞吐不可判定。"""
    _lane_files(tmp_path, "smpu-vclosedbatch-16", 8.0, 0.01, group=16,
                groups=[{"decode_tokens": 2032}])
    lane = tmp_path / "smpu-vclosedbatch-16"
    summary = harvest.lane_summary(lane)
    assert summary["decode_aggregate_tokens_per_s"] == pytest.approx(
        2032 / 7.0)
    batch = next(lane.rglob("batch_metrics.json"))
    batch.unlink()
    with pytest.raises(RuntimeError, match="batch_metrics|不可判定"):
        harvest.lane_summary(lane)
    for bad in (0, -1, 16.0, "16", True):
        batch.write_text(json.dumps({
            "group_size": bad, "group_count": 1,
            "groups": [{"decode_tokens": 9}]}))
        with pytest.raises(RuntimeError, match="group_size|不可判定"):
            harvest.lane_summary(lane)


def test_audit_output_pins_task_sets_ratios_and_tp2c(tmp_path):
    """只读审计输出：任务集合计数、比值分子分母与 tp2c 手推分项可复核。"""
    root = harvest.ROOT
    if not (root / "strategy-tp2-contrast" / "best.json").is_file():
        pytest.skip("当前工作区缺少 phase 泳道产物")
    audit = harvest.audit_phase_results(root)
    sets = audit["sets"]
    assert sets["all"]["tasks"] == 69
    assert sets["all"]["directories"] == 69
    assert sets["all"]["success"] == 69
    assert sets["pp2closedbatch"]["directories"] == 9
    assert sets["pp2closedbatch"]["success"] == 6
    assert sets["pp2closedbatch"]["capacity_rejected"] == 2
    assert sets["pp2closedbatch"]["missing"] == ["pp2-fitted-64-out256"]
    assert sets["strategypp1"]["capacity_rejected"] == 1
    assert sets["required"]["directories"] == 79
    assert sets["required"]["success"] == 75
    assert sets["required"]["capacity_rejected"] == 3
    assert sets["required"]["missing"] == ["pp2-fitted-64-out256"]
    ratios = {item["name"]: item for item in audit["ratios"]}
    tpot_ratio = ratios["smpu_fitted_b1_tpot_over_single_smpu_tpot"]
    assert tpot_ratio["numerator_lane"] == "smpu-fitted-b1"
    assert tpot_ratio["denominator_lane"] == "single-smpu-out128"
    assert tpot_ratio["numerator_field"] == "average_mean_tpot_s"
    assert tpot_ratio["numerator_raw"] == pytest.approx(6.140864765472471)
    assert tpot_ratio["denominator_raw"] == pytest.approx(0.00831767152797172)
    assert tpot_ratio["ratio"] == pytest.approx(738.29, abs=0.05)
    closed_ratio = ratios["smpu_closedbatch_32_tpot_over_single_smpu_tpot"]
    assert closed_ratio["numerator_lane"] == "smpu-closedbatch-32"
    assert closed_ratio["ratio"] == pytest.approx(228.36, abs=0.05)
    assert ratios[
        "vclosedbatch16_base_decode_over_single_decode_rate"][
            "ratio"] == pytest.approx(2.07, abs=0.01)
    assert ratios[
        "vclosedbatch16_f747_decode_over_single_decode_rate"][
            "ratio"] == pytest.approx(1.61, abs=0.01)
    tp2c = audit["tp2c"]
    assert tp2c["num_pim_devices"] == 8
    assert tp2c["prefill_rows"] == 16384
    assert tp2c["decode_rows"] == 4032
    assert tp2c["ledger_total_bytes"] == 104_530_001_664
    assert tp2c["port_upload_bytes"] == 7 * 7_693_402_112 + 7_526_154_240
    assert tp2c["port_download_bytes"] == 8_027_979_520 + 7 * 8_362_393_600
    assert tp2c["formula_residual_bytes"] == 0
    aggregate = json.loads((root / "aggregate.json").read_text())
    expected_rate = aggregate["strategy-tp2-contrast"]["lane"][
        "decode_aggregate_tokens_per_s"]
    rate = tp2c["decode_aggregate_tokens_per_s"]
    assert math.isfinite(rate) and rate > 0
    assert rate == pytest.approx(expected_rate)


def test_audit_output_matches_module_and_implementation_docs():
    """审计输出与模块文档、实施文档第八节的数字与比值自动对拍。"""
    root = harvest.ROOT
    if not (root / "strategy-tp2-contrast" / "best.json").is_file():
        pytest.skip("当前工作区缺少 phase 泳道产物")
    audit = harvest.audit_phase_results(root)
    ratios = {item["name"]: item for item in audit["ratios"]}
    tpot_ratio = ratios["smpu_fitted_b1_tpot_over_single_smpu_tpot"]
    closed_ratio = ratios["smpu_closedbatch_32_tpot_over_single_smpu_tpot"]
    impl = (Path(__file__).resolve().parents[1] / "docs" /
            "implement-ceva-comm-mb-gpu-20261218.md").read_text()
    assert f"{tpot_ratio['ratio']:.2f}" in impl
    assert f"{closed_ratio['ratio']:.2f}" in impl
    assert f"{tpot_ratio['numerator_raw'] * 1000:.4f}" in impl
    assert f"{closed_ratio['numerator_raw'] * 1000:.4f}" in impl
    comm_doc = (Path(__file__).resolve().parents[1] / "docs" /
                "comm-accounting-fix-20261218.md").read_text()
    tp2c = audit["tp2c"]
    assert tp2c is not None
    assert f"{tp2c['port_upload_bytes']:,}" in comm_doc
    assert f"{tp2c['port_download_bytes']:,}" in comm_doc
    assert f"{tp2c['ledger_total_bytes']:,}" in comm_doc
    assert "79 条" in comm_doc and "75 条成功" in comm_doc
    assert "3 条为容量拒绝" in comm_doc and "8 台设备" in comm_doc
    assert "14.6822963" in comm_doc


def _harvest_lane(root: Path, name: str, total: float) -> None:
    lane = root / name
    results = lane / "sim" / f"key-{name}" / "attempt-a1" / "results"
    results.mkdir(parents=True)
    results.joinpath("summary.json").write_text(json.dumps({
        "total_time_s": total, "throughput_tokens_per_s": 10.0,
        "average_mean_tpot_s": 0.5, "average_ttft_s": 0.1,
        "pipeline_utilization": 0.5, "throughput_output_tokens_per_s": 5.0,
        "communication_time_s": 1.0, "memory_service_time_s": 1.0,
        "pim_capacity_max_resident_bytes": 1_000_000_000}))
    results.joinpath("batch_metrics.json").write_text(json.dumps({
        "group_size": 1, "group_count": 1, "groups": [{"decode_tokens": 9}]}))
    lane.joinpath("best.json").write_text(json.dumps({
        "status": "success", "score": total, "candidate_id": "c1",
        "sim_key": f"key-{name}", "paths": {"sim_dir": f"key-{name}/attempt-a1"},
        "metrics": {"total_time_s": total}}))


def _strategy_rows(text: str) -> list[str]:
    """策略维度表的行首列（去掉表头）。"""
    table = text.split("## 策略维度")[1].split("## 批量维度")[0]
    return [line.split("|")[1].strip() for line in table.splitlines()
            if line.startswith("| ")][1:]


def test_harvest_discovers_strategy_lanes_from_root_content(tmp_path, capsys):
    """收割按根目录里实际有的泳道出表：Qwen3 的 pp64 进表，Llama2 才有的泳道不报缺。"""
    from scripts import harvest_phase_results

    root = tmp_path / "ceva-phase-bench-qwen3-32b"
    for name, total in (("baseline", 100.0), ("single", 90.0),
                        ("strategy-pp64", 80.0), ("strategy-pp16", 70.0)):
        _harvest_lane(root, name, total)
    # 目录在、结果还没出来的泳道仍然记进缺产物清单。
    (root / "strategy-pp32").mkdir()

    assert harvest_phase_results.main(["--root", str(root)]) == 0

    text = capsys.readouterr().out
    strategy = text.split("## 策略维度")[1].split("## 批量维度")[0]
    assert _strategy_rows(text) == ["single（单请求）", "pp64", "pp16"]
    assert "**缺产物策略泳道**: strategy-pp32" in strategy
    assert "pp8" not in strategy and "tp2c" not in strategy


def test_harvest_keeps_default_root_and_llama_lane_order(tmp_path, monkeypatch, capsys):
    """反向对照：不带参数时仍读缺省根目录，Llama2 各泳道的展示名与行序不变。"""
    from scripts import harvest_phase_results

    root = tmp_path / "test-results" / "ceva-phase-bench"
    lanes = (("single", "single（单请求）"), ("strategy-pp16", "pp16"),
             ("strategy-pp8", "pp8"), ("strategy-pp4", "pp4"), ("strategy-pp2", "pp2"),
             ("strategy-pp1-b16", "pp1（B=16）"), ("strategy-pp1-b32", "pp1（B=32）"),
             ("strategy-pp1-b1", "pp1（B=1）"), ("single-smpu-out128", "pp1（B=1，O=128）"),
             ("strategy-tp2-contrast", "tp2c（对照）"))
    for index, (name, _) in enumerate(lanes):
        _harvest_lane(root, name, float(index + 1))
    monkeypatch.chdir(tmp_path)

    assert harvest_phase_results.main([]) == 0

    assert _strategy_rows(capsys.readouterr().out) == [label for _, label in lanes]



def test_external_root_with_output_file(tmp_path, monkeypatch, capsys):
    """--root 指向外部临时根、-o 指向输出目录时，产物写指定路径且字段一致。"""
    external_root = tmp_path / "external-root"
    external_root.mkdir()
    for name, total in (("baseline", 100.0), ("strategy-pp16", 50.0)):
        _lane(external_root, name, total)
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    output = output_dir / "matrix.md"
    monkeypatch.setattr(sys, "argv", [
        "harvest", "--root", str(external_root), "-o", str(output)])
    harvest.main()
    assert output.is_file()
    text = output.read_text()
    assert "**baseline**" in text
    assert "| 泳道 |" in text
    assert "50.00" in text and "-50.0%" in text
