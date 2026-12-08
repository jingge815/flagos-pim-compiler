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
                   "--act-pool-slots", "8", "--num-parallel-slots", "2",
                   "--batch-size", "2"])
    kwargs = export_pp_placement.concurrency_kwargs(args)
    assert kwargs == {
        "num_request_slots": 4,
        "act_pool_slots": 8,
        "num_parallel_slots": 2,
        "batch_size": 2,
    }


def test_concurrency_flags_default_to_compile_defaults() -> None:
    """不给旋钮时与 compile_llama2 签名默认一致，行为不变。"""
    args = _parse([])
    kwargs = export_pp_placement.concurrency_kwargs(args)
    assert kwargs == {
        "num_request_slots": 1,
        "act_pool_slots": None,
        "num_parallel_slots": None,
        "batch_size": 1,
    }


def test_batch_size_flag_distinguishes_merge_capability() -> None:
    """--batch-size 是编译合并能力的唯一 CLI 来源：B=1/B=2 产物可区分。"""
    b1 = export_pp_placement.concurrency_kwargs(_parse([]))
    b2 = export_pp_placement.concurrency_kwargs(_parse(["--batch-size", "2"]))
    assert b1["batch_size"] == 1 and b2["batch_size"] == 2


def test_zero_parallel_slots_flag_passes_through_verbatim() -> None:
    """--num-parallel-slots 0 原样透传给编译边界，CLI 不在下游猜默认值。

    round05 问题 3：显式 0 是非法声明而不是缺省，改写或吞掉都会让
    sidecar 导出失真的并发契约；拒绝发生在 compile_llama2 入口。
    """
    kwargs = export_pp_placement.concurrency_kwargs(
        _parse(["--num-parallel-slots", "0"]))
    assert kwargs["num_parallel_slots"] == 0


def test_pipeline_bcd_appends_request_slots() -> None:
    """--max-requests 映射成编译并发槽位；不给就不动编译默认。"""
    cmd = run_full_pipeline.bcd_export_extra_args(num_request_slots=4)
    assert cmd == ["--num-request-slots", "4"]
    assert run_full_pipeline.bcd_export_extra_args(num_request_slots=None) == []


def test_pipeline_bcd_appends_compile_knobs() -> None:
    """批大小与池旋钮随桥透传；缺省值不拼参，走导出器自动定容。"""
    cmd = run_full_pipeline.bcd_export_extra_args(
        num_request_slots=16, batch_size=8, act_pool_slots=64,
        num_parallel_slots=8)
    assert cmd == [
        "--num-request-slots", "16", "--batch-size", "8",
        "--act-pool-slots", "64", "--num-parallel-slots", "8"]
    # 默认 B=1 与两个自动定容缺省都不拼参，与导出器 CLI 缺省对齐。
    assert run_full_pipeline.bcd_export_extra_args(num_request_slots=None) == []
    assert run_full_pipeline.bcd_export_extra_args(
        num_request_slots=4, batch_size=1,
        act_pool_slots=None, num_parallel_slots=None) == [
        "--num-request-slots", "4"]


def test_pipeline_batch_size_flag_parses(monkeypatch) -> None:
    """--batch-size 进管线参数；不给时 None（不动编译默认 B=1）。"""
    monkeypatch.setattr(
        sys, "argv", ["run_full_pipeline.py", "--batch-size", "2"])
    args = run_full_pipeline.parse_args()
    assert args.batch_size == 2
    assert args.arrival_interval_ns is None


def test_pipeline_arrival_interval_flag_parses(monkeypatch) -> None:
    """--arrival-interval-ns 进管线参数；不给时 None（保持 10ms 缺省）。"""
    monkeypatch.setattr(
        sys, "argv", ["run_full_pipeline.py", "--arrival-interval-ns", "1"])
    assert run_full_pipeline.parse_args().arrival_interval_ns == 1


def test_pipeline_bcd_appends_batch_size() -> None:
    """B 旋钮随并发槽位一起进 export 命令；不给就不追加。"""
    cmd = run_full_pipeline.bcd_export_extra_args(
        num_request_slots=4, batch_size=2)
    assert cmd == ["--num-request-slots", "4", "--batch-size", "2"]
    assert run_full_pipeline.bcd_export_extra_args(
        num_request_slots=None, batch_size=None) == []
