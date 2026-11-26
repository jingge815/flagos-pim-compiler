"""G4 并发参数出 CLI：export_pp_placement 与 run_full_pipeline 的透传映射。

审计 S-P1-2（编译并发旋钮没暴露到 CLI）与 S-P1-1（--max-requests 只进仿真配置）
的翻转点：CLI 设 B → 编译并发槽位 → sidecar 并发块一条线穿通。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts import export_pp_placement
from scripts import run_full_pipeline


def _parse(argv: list[str]):
    sys.argv = ["export_pp_placement.py", "--num-stages", "1", *argv]
    return export_pp_placement.parse_args()


def test_concurrency_flags_parse_and_map_to_compile_kwargs() -> None:
    args = _parse(["--num-request-slots", "4",
                   "--act-pool-slots", "8", "--num-parallel-slots", "2"])
    kwargs = export_pp_placement.concurrency_kwargs(args)
    assert kwargs == {
        "num_request_slots": 4,
        "act_pool_slots": 8,
        "num_parallel_slots": 2,
    }


def test_concurrency_flags_default_to_compile_defaults() -> None:
    """不给旋钮时与 compile_llama2 签名默认一致，行为不变。"""
    args = _parse([])
    kwargs = export_pp_placement.concurrency_kwargs(args)
    assert kwargs == {
        "num_request_slots": 1,
        "act_pool_slots": None,
        "num_parallel_slots": None,
    }


def test_pipeline_bcd_appends_request_slots() -> None:
    """--max-requests 映射成编译并发槽位；不给就不动编译默认。"""
    cmd = run_full_pipeline.bcd_export_extra_args(num_request_slots=4)
    assert cmd == ["--num-request-slots", "4"]
    assert run_full_pipeline.bcd_export_extra_args(num_request_slots=None) == []
