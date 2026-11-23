"""验证自管调度重放实验室的步级机制：组步、收窄、抢占、影子与准入。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from runtime.sched_sim import SimConfig, SimRequest, simulate


def _trace(*specs: tuple[str, int, int, int]) -> list[SimRequest]:
    return [SimRequest(req_id=rid, prompt_len=p, output_len=o, arrival=a)
            for rid, p, o, a in specs]


def test_fcfs_batching_two_waves_one_step() -> None:
    """宽度 2 时 4 条请求的两 wave 在同一步内完成 prefill，步数收紧。"""
    trace = _trace(("r1", 16, 2, 0), ("r2", 16, 2, 0),
                   ("r3", 16, 2, 0), ("r4", 16, 2, 0))
    result = simulate(trace, SimConfig(pool_blocks=16, max_width=2))
    s = result.summary()
    assert s["steps"] == 2          # 步 0：4 条 prefill（两 wave）；步 1：4 条 decode
    assert s["ttft_max"] == 0
    assert s["preemptions"] == 0 and s["recomputed_tokens"] == 0
    assert s["width_hist"] == {2: 2}


def test_serial_width_records_narrow_histogram() -> None:
    """宽度只影响 wave 结构（步内并行），步数由预算与块数决定。"""
    trace = _trace(("r1", 16, 2, 0), ("r2", 16, 2, 0),
                   ("r3", 16, 2, 0), ("r4", 16, 2, 0))
    narrow = simulate(trace, SimConfig(pool_blocks=16, max_width=1))
    wide = simulate(_trace(*[(r.req_id, r.prompt_len, r.output_len, r.arrival)
                             for r in trace]),
                    SimConfig(pool_blocks=16, max_width=4))
    assert narrow.summary()["width_hist"] == {1: 2}
    assert wide.summary()["width_hist"] == {4: 2}
    assert narrow.summary()["steps"] == wide.summary()["steps"] == 2


def test_reactive_preemption_wastes_progress() -> None:
    """池不够时按 vLLM 语义反应式抢占：最新的 victim 被挂起重算，浪费计数。"""
    trace = _trace(("r1", 32, 3, 0), ("r2", 32, 3, 0))
    result = simulate(trace, SimConfig(
        pool_blocks=3, token_budget=48, max_width=2))
    s = result.summary()
    assert s["preemptions"] == 1
    assert s["recomputed_tokens"] == 16     # r2 已算的 16 个 token 白算
    assert all(r.first_token_step >= 0 for r in result.requests)


def test_retain_preemption_copies_instead_of_recomputing() -> None:
    """影子区够时挂起走拷贝：重算浪费归零，拷贝块数入账。"""
    trace = _trace(("r1", 32, 3, 0), ("r2", 32, 3, 0))
    result = simulate(trace, SimConfig(
        pool_blocks=3, token_budget=48, max_width=2,
        retain=True, shadow_blocks=2))
    s = result.summary()
    assert s["recomputed_tokens"] == 0
    assert s["copied_blocks"] > 0
    assert s["preemptions"] == 1
    assert all(r.first_token_step >= 0 for r in result.requests)


def test_proactive_watermark_needs_demand() -> None:
    """低水位没有增长需求时不抢占：块内解码（不再跨界）不触发水位。"""
    trace = _trace(("r1", 16, 3, 0))
    result = simulate(trace, SimConfig(
        pool_blocks=2, low_water=1, token_budget=16))
    s = result.summary()
    assert s["preemptions"] == 0
    assert s["steps"] == 3              # prefill 出首 token + 2 步 decode


def test_predictive_admission_defers_behind_guard() -> None:
    """高水位准入：第二条请求的足迹越线时推迟，等第一条完成让块。"""
    trace = _trace(("r1", 112, 2, 0), ("r2", 16, 2, 0))
    deferred = simulate(trace, SimConfig(
        pool_blocks=10, high_guard=2, max_width=2))
    eager = simulate(_trace(*[(r.req_id, r.prompt_len, r.output_len, r.arrival)
                              for r in trace]),
                     SimConfig(pool_blocks=10, max_width=2))
    assert deferred.requests[1].first_token_step \
        > eager.requests[1].first_token_step
    assert deferred.summary()["steps"] >= eager.summary()["steps"]


def test_token_budget_shapes_prefill_chunks() -> None:
    """每步预算 16 时，两条 32 token 的 prompt 分两步各喂一半。"""
    trace = _trace(("r1", 32, 2, 0), ("r2", 32, 2, 0))
    result = simulate(trace, SimConfig(
        pool_blocks=8, token_budget=16, max_width=2))
    # 步 0：r1 首段 16（预算耗尽，r2 等）；步 1：r2 首段 + r1 次段……
    # 与预算无限（同配置 budget=0）相比步数更多，TTFT 被整形推迟。
    unbudgeted = simulate(_trace(*[(r.req_id, r.prompt_len, r.output_len,
                                    r.arrival) for r in trace]),
                          SimConfig(pool_blocks=8, max_width=2))
    assert result.requests[0].first_token_step \
        < result.requests[1].first_token_step
    assert result.summary()["steps"] > unbudgeted.summary()["steps"]


def test_same_trace_replay_is_bitwise_identical() -> None:
    """同种子重放：同 trace 同配置两次，摘要逐位一致。"""
    trace = _trace(("r1", 32, 3, 0), ("r2", 48, 2, 1), ("r3", 16, 4, 2))
    config = SimConfig(pool_blocks=6, token_budget=24, low_water=1,
                       retain=True, shadow_blocks=2, max_width=2)
    assert simulate([SimRequest(**vars(r)) for r in trace], config).summary() \
        == simulate([SimRequest(**vars(r)) for r in trace], config).summary()


def test_unreachable_footprint_raises() -> None:
    """足迹永远超过高水位的配置会在保险上限处暴露，而不是死循环。"""
    trace = _trace(("r1", 400, 2, 0))
    with pytest.raises(RuntimeError, match="保险上限"):
        simulate(trace, SimConfig(pool_blocks=8, high_guard=2))
