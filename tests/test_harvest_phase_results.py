"""相位域矩阵收割：策略表要列全泳道，B=32 档不再写成容量拒绝。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import harvest_phase_results as harvest  # noqa: E402


def _summary(total):
    return {"total_time_s": total, "average_mean_tpot_s": total / 100,
            "average_ttft_s": 1.0, "throughput_tokens_per_s": 50.0,
            "throughput_output_tokens_per_s": 10.0, "pipeline_utilization": 0.1,
            "communication_time_s": 5.0, "memory_service_time_s": 1.0}


def _lane(root: Path, name: str, total: float) -> None:
    """一条带成功 best.json 的泳道目录。"""
    sim = root / name / "sim" / f"key_{name}" / "attempt-1" / "results"
    sim.mkdir(parents=True)
    sim.joinpath("summary.json").write_text(json.dumps(_summary(total)))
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
