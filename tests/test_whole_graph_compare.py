"""compare_whole_graph 的四组对账条目、通信全集与静默零成本判据。

整图与报告用 /tmp/wg_inspect 的现成产物（T5 保留件）；billing 与 summary
按约定格式手造，正例由报告与节点行推出，反例逐组破坏一处。
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.compare_whole_graph import compare_whole_graph

INSPECT_DIR = Path("/tmp/wg_inspect")
ARTIFACTS = (
    "tiny_tp4_placement.json",
    "tiny_tp4_whole_prefill.mlir",
    "tiny_tp4_whole_decode.mlir",
    "tiny_tp4_whole_report.json",
)


def _node_lines(text: str) -> dict:
    return {int(op): tmpl for op, tmpl in re.findall(
        r"pim\.node @op(\d+) = @(\w+)", text)}


def _collectives(text: str) -> list:
    return [(t, int(n)) for t, n in re.findall(
        r'pim\.collective @c\d+ \{type = "(\w+)", nbytes = (\d+)', text)]


def _phase_files(run_dir: Path) -> dict:
    sidecar = json.loads(
        (run_dir / "artifacts" / "tiny_tp4_placement.json").read_text())
    return {phase: Path(sidecar["whole_graph"][f"{phase}_path"]).read_text()
            for phase in ("prefill", "decode")}


@pytest.fixture()
def run_dir(tmp_path) -> Path:
    """搭 run_dir：拷现成整图产物，手造一致的 billing 与 summary。"""
    if not all((INSPECT_DIR / name).is_file() for name in ARTIFACTS):
        pytest.skip(f"/tmp/wg_inspect 产物不齐（{ARTIFACTS}），先跑整图导出")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir(parents=True)
    for name in ARTIFACTS:
        shutil.copy(INSPECT_DIR / name, artifacts / name)
    sidecar = json.loads((artifacts / "tiny_tp4_placement.json").read_text())
    for key in ("prefill_path", "decode_path", "report_path"):
        sidecar["whole_graph"][key] = str(artifacts / Path(
            sidecar["whole_graph"][key]).name)
    (artifacts / "tiny_tp4_placement.json").write_text(
        json.dumps(sidecar, indent=2))
    report = json.loads((artifacts / "tiny_tp4_whole_report.json").read_text())
    texts = {phase: Path(sidecar["whole_graph"][f"{phase}_path"]).read_text()
             for phase in ("prefill", "decode")}
    entries = []
    # prefill：每个节点一条，static 值取报告模板成本（包络全额的正例）。
    for op, tmpl in _node_lines(texts["prefill"]).items():
        entry = report["prefill"][tmpl]
        entries.append({"phase": "prefill", "op_id": op, "group_width": 32,
                        "static_bytes": entry["bytes"],
                        "static_flops": entry["flops"]})
    # decode：两请求各 3 步，每步合并成宽 2 的组 → 每算子行数合计 6。
    for op, tmpl in _node_lines(texts["decode"]).items():
        entry = report["decode"][tmpl]
        for step in range(3):
            item = {"phase": "decode", "op_id": op, "group_width": 2,
                    "static_bytes": entry["bytes"],
                    "static_flops": entry["flops"]}
            if op == 3 and step == 2:
                # 块阶梯：kv-slot-tokens=4，17 token 历史 → ceil = 5 块。
                item.update(hist_tokens=17, blocks=5)
            entries.append(item)
    # 通信：按整图文件里的 collective 全集逐条记账。
    for phase in ("prefill", "decode"):
        for comm_type, nbytes in _collectives(texts[phase]):
            entries.append({"phase": phase, "comm": {
                "type": comm_type, "nbytes": nbytes}})
    results = tmp_path / "results_whole"
    results.mkdir()
    (results / "whole_graph_billing.json").write_text(json.dumps(
        {"version": 1, "entries": entries}, indent=2))
    (results / "summary.json").write_text(json.dumps({
        "decode_steps_per_request": {"r0": 3, "r1": 3},
        "total_time_s": 1.0,
    }))
    return tmp_path


def _rewrite_billing(run_dir: Path, mutate) -> None:
    path = run_dir / "results_whole" / "whole_graph_billing.json"
    billing = json.loads(path.read_text())
    mutate(billing)
    path.write_text(json.dumps(billing, indent=2))


def test_all_groups_pass(run_dir) -> None:
    """四组条目与通信全集全部一致：报告 ok，无失配条目。"""
    report = compare_whole_graph(run_dir)
    assert report["ok"] is True, report
    for group in ("prefill_envelope", "decode_block_ladder", "group_width",
                  "conservation", "communication"):
        assert report[group]["ok"] is True, report[group]


def test_prefill_envelope_mismatch(run_dir) -> None:
    def mutate(billing):
        first = next(e for e in billing["entries"] if e["phase"] == "prefill")
        first["static_bytes"] += 1.0
    _rewrite_billing(run_dir, mutate)
    report = compare_whole_graph(run_dir)
    assert report["ok"] is False
    assert report["prefill_envelope"]["ok"] is False
    assert report["prefill_envelope"]["mismatches"]


def test_decode_block_ladder_mismatch(run_dir) -> None:
    def mutate(billing):
        entry = next(e for e in billing["entries"] if "blocks" in e)
        entry["blocks"] = 3  # ceil(17/4) 应为 5
    _rewrite_billing(run_dir, mutate)
    report = compare_whole_graph(run_dir)
    assert report["decode_block_ladder"]["ok"] is False


def test_group_width_mismatch(run_dir) -> None:
    def mutate(billing):
        entry = next(e for e in billing["entries"]
                     if e["phase"] == "decode" and "comm" not in e)
        entry["group_width"] = 1  # 合计变成 5，与请求行数 6 对不上
    _rewrite_billing(run_dir, mutate)
    report = compare_whole_graph(run_dir)
    assert report["group_width"]["ok"] is False


def test_conservation_mismatch(run_dir) -> None:
    def mutate(billing):
        entry = next(e for e in billing["entries"] if e["phase"] == "decode"
                     and "comm" not in e and "blocks" not in e)
        entry["static_flops"] += 1.0
    _rewrite_billing(run_dir, mutate)
    report = compare_whole_graph(run_dir)
    assert report["conservation"]["ok"] is False


def test_silent_zero_cost_flagged(run_dir) -> None:
    def mutate(billing):
        del billing["entries"][:]  # 没有任何计费条目也算静默
    _rewrite_billing(run_dir, mutate)
    report = compare_whole_graph(run_dir)
    assert report["ok"] is False
    # 报告里直接改出一个 0/0 模板同样要被点名。
    report_path = run_dir / "artifacts" / "tiny_tp4_whole_report.json"
    whole_report = json.loads(report_path.read_text())
    name = next(iter(whole_report["decode"]))
    whole_report["decode"][name].update(flops=0.0, bytes=0.0)
    report_path.write_text(json.dumps(whole_report, indent=2))
    report2 = compare_whole_graph(run_dir)
    silent = report2["conservation"]["silent_zero_cost"]
    assert any(item["template"] == name for item in silent), silent


def test_communication_missing_all_reduce(run_dir) -> None:
    def mutate(billing):
        billing["entries"] = [
            e for e in billing["entries"]
            if "comm" not in e or e["comm"]["type"] != "all_reduce"]
    _rewrite_billing(run_dir, mutate)
    report = compare_whole_graph(run_dir)
    assert report["communication"]["ok"] is False
    missing = {item["type"] for item in report["communication"]["mismatches"]}
    assert "all_reduce" in missing
