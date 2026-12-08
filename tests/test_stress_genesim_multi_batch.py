"""stress_genesim_multi_batch.py 报告生成与删除锁测试。

REPORT.md 由 write_report 整体重写，手写说明会被下次重出吞掉，退役与
改名记录必须在 write_report 里生成（2026-12-04 删 m 旋钮档案收口）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.stress_genesim_multi_batch import write_report


def _row(run_id: str) -> dict:
    return {
        "run_id": run_id, "group": "p2", "fixture": "b8s16",
        "bundle": "0123abcd0123abcd",
        "N": 10, "inflight": 8, "note": "note", "verdict": "PASS",
        "wall_s": 1.0, "rss_mb": 2.0, "merged_op_events": 3,
        "merged_req_execs": 3, "observed_inflight": 8,
    }


def test_report_carries_retire_and_rename_notes(tmp_path: Path):
    (tmp_path / "results.jsonl").write_text(
        json.dumps(_row("p2_ragged_n80")) + "\n"
        + json.dumps(_row("p2_ragged_merge")) + "\n")
    report = write_report(tmp_path).read_text()
    # 退役五档必须留档在报告里。
    for job in ("p2_m1", "p2_m2", "p2_m4", "p2_m8", "neg_c5_m16"):
        assert job in report
    # 四个改名档的新旧名字都要出现。
    for name in ("p2_m8_ragged", "p2_ragged_merge", "p2_m4_decmix",
                 "p2_decmix", "p3_heavy_m8", "p3_heavy", "p4_m8_n40",
                 "p4_n40"):
        assert name in report


def test_report_table_keeps_12_columns(tmp_path: Path):
    (tmp_path / "results.jsonl").write_text(
        json.dumps(_row("p2_ragged_n80")) + "\n")
    report = write_report(tmp_path).read_text()
    header = ("| 运行 | 夹具 | 束 | N | inflight | 判定 | 墙钟s | RSSMB | "
              "合并事件 | 省掉执行 | 峰值inflight | 备注 |")
    assert header in report
    assert "| p2_ragged_n80 | b8s16 | 0123abcd0123abcd | 10 | 8 | PASS |" in report


def test_driver_free_of_deleted_microbatch_knob_references():
    """删除锁：压测驱动不得再引用已删的 m 旋钮概念名与中文别名。"""
    driver = (Path(__file__).parent.parent / "scripts"
              / "stress_genesim_multi_batch.py")
    text = driver.read_text(encoding="utf-8")
    for name in ("microbatch", "merge_enabled", "合并开关",
                 "cross_request_tensor_batching"):
        assert name not in text, f"驱动残留已删旋钮引用：{name}"
