"""通信小图对账的慢用例（设计 4.6）：跑三种小图并核对全部对账项。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.check_comm_small_graph import (
    CASES, MODEL_FIELDS, PREFILL_TOKENS, PROFILE_64, _raise_failures, _reconcile,
    run_small_graph,
)


@pytest.mark.slow
def test_small_graph_reconciliation_passes(tmp_path) -> None:
    """三种小图逐项对账；任何一项不符脚本直接抛错。"""
    rows = run_small_graph(tmp_path)
    assert {row["case"] for row in rows} == {"甲", "乙", "丙"}
    assert all(row["ok"] for row in rows)
    items = [row["item"] for row in rows]
    assert any(item.startswith("端口 ") and item.endswith("上传字节")
               for item in items)
    assert any("分片聚合边数" in item for item in items)
    assert any("层间交接边数" in item for item in items)


def _reconcile_artifacts(sidecar: dict) -> dict:
    """只含边界字节与空台账的最小对账输入，供静检 RoPE 门禁。"""
    import json

    ir = {
        "operators": [
            {"op_id": 0, "op_type": "MODEL_INPUT"},
            {"op_id": 1, "op_type": "GATHER"},
        ],
        "dependencies": [
            {"src_op_id": -1, "dst_op_id": 0,
             "always_bytes_coeffs": {"Tq": 8192}},
            {"src_op_id": 0, "dst_op_id": 1,
             "always_bytes_coeffs": {"Tq": 4}},
        ],
    }
    return {
        "sidecar": sidecar,
        "ir": ir,
        "profile": json.loads(PROFILE_64.read_text()),
        "ledger": {"total_bytes": 0, "links": {}, "ports": {},
                   "skipped_downloads": 0},
    }


@pytest.mark.parametrize("leaked_index", [0, 2])
def test_rope_edge_in_exported_collectives_fails_reconciliation(
        leaked_index) -> None:
    """注入真实形状的 RoPE 边后对账必须失败（模型满足 head_dim != seq_len）。"""
    head_dim = (MODEL_FIELDS["hidden_size"]
                // MODEL_FIELDS["num_attention_heads"])
    assert head_dim != PREFILL_TOKENS
    def edge(kind, nbytes, src, dst):
        return {
            "type": kind, "nbytes": nbytes, "seq_len": PREFILL_TOKENS,
            "dpu_ids": sorted(set(src) | set(dst)),
            "src_dpu_ids": src, "dst_dpu_ids": dst,
            "from_placement": "Replicate", "to_placement": "Replicate",
            "src_op_id": None, "src_bytes": [], "dst_bytes": [],
        }

    skipped = [
        edge("scatter", PREFILL_TOKENS * head_dim * 4, [], [0]),
        edge("scatter", PREFILL_TOKENS * head_dim * 4, [], [0]),
        edge("all_gather", PREFILL_TOKENS * head_dim * 2, [0], [1]),
        edge("all_gather", PREFILL_TOKENS * head_dim * 2, [0], [1]),
    ]
    sidecar = {
        "skipped_rope_edges": skipped,
        "collectives": [dict(skipped[leaked_index])],
    }
    rows = _reconcile(CASES[0], _reconcile_artifacts(sidecar))
    by_item = {row["item"]: row for row in rows}
    assert by_item["RoPE 表边身份已登记"]["ok"]
    rope = by_item["RoPE 表不在导出产物里"]
    assert rope["expected"] == 0 and rope["actual"] == 1 and not rope["ok"]
    with pytest.raises(RuntimeError, match="RoPE 表不在导出产物里"):
        _raise_failures(rows)
