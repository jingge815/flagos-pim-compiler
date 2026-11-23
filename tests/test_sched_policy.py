"""验证弹性选宽策略纯函数：fill 基线、成本感知选优与滞回。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from runtime.sched_policy import (
    VictimView,
    admit_request,
    cost_aware_width,
    fill_width,
    parse_width_costs,
    pick_victims,
)


def test_admit_request_uses_predicted_footprint() -> None:
    """预测性记账：按请求预估足迹在高水位以下才接纳，否则等待。"""
    # 池 10，已用 5，新请求要 4 块，高水位保护 2 块：5+4 > 10-2，不接纳。
    assert not admit_request(used=5, total=10, footprint=4, high_guard=2)
    # 小请求 3 块：5+3 <= 8，接纳。
    assert admit_request(used=5, total=10, footprint=3, high_guard=2)


def test_admit_request_guard_zero_is_plain_capacity_check() -> None:
    """高水位为 0 时退化为普通容量判断（现状语义）。"""
    assert admit_request(used=5, total=10, footprint=5, high_guard=0)
    assert not admit_request(used=5, total=10, footprint=6, high_guard=0)


def _view(req: str, arrival: int, progress: int, held: int,
          remaining: int, now: int = 100) -> VictimView:
    return VictimView(req_id=req, arrival_step=arrival, progress=progress,
                      blocks_held=held, blocks_remaining=remaining,
                      step_now=now)


def test_pick_victims_latest_is_vllm_semantics() -> None:
    """latest 策略 = vLLM FCFS 语义：最新到达的先挂，凑够块数即停。"""
    views = [
        _view("a", arrival=0, progress=50, held=4, remaining=2),
        _view("b", arrival=10, progress=30, held=3, remaining=3),
        _view("c", arrival=20, progress=5, held=2, remaining=5),
    ]
    assert pick_victims(views, blocks_needed=4, policy="latest") == ["c", "b"]


def test_pick_victims_min_progress_protects_work_done() -> None:
    """min_progress：干得最少的先挂，保护已投入的计算。"""
    views = [
        _view("a", arrival=0, progress=50, held=4, remaining=2),
        _view("b", arrival=10, progress=30, held=3, remaining=3),
        _view("c", arrival=20, progress=5, held=2, remaining=5),
    ]
    assert pick_victims(views, blocks_needed=4,
                        policy="min_progress") == ["c", "b"]


def test_pick_victims_min_remaining_saves_near_completion() -> None:
    """min_remaining：剩余 KV 需求最小的先挂（恢复代价小、且它本来就要还块）。"""
    views = [
        _view("a", arrival=0, progress=50, held=4, remaining=2),
        _view("b", arrival=10, progress=30, held=3, remaining=3),
        _view("c", arrival=20, progress=5, held=2, remaining=5),
    ]
    # 顺序按 remaining 升序 a(2),b(3),c(5)，凑块按 held 累计：4+3=7 >= 6 即停。
    assert pick_victims(views, blocks_needed=6,
                        policy="min_remaining") == ["a", "b"]


def test_pick_victims_aging_guards_old_requests() -> None:
    """aging：年龄超过阈值的请求受保护，排到无保护请求之后；凑不齐仍会牺牲。"""
    # a 最老（年龄 100 > 50）且进度最小：min_progress 本该先挂它。
    views = [
        _view("a", arrival=0, progress=5, held=4, remaining=6),
        _view("b", arrival=60, progress=30, held=3, remaining=3),
        _view("c", arrival=99, progress=50, held=2, remaining=1),
    ]
    assert pick_victims(views, blocks_needed=2,
                        policy="min_progress") == ["a"]
    # 开 aging 后 a 受保护，先挂年轻的 b（held 3 已够 2 块）。
    assert pick_victims(views, blocks_needed=2, policy="min_progress",
                        age_guard=50) == ["b"]
    # 需要的块多到保护不过来时，受保护请求仍按原次序兜底。
    assert pick_victims(views, blocks_needed=9, policy="min_progress",
                        age_guard=50) == ["b", "c", "a"]


def test_pick_victims_never_overshoots_unnecessarily() -> None:
    """凑够 blocks_needed 即停，不多挂一个。"""
    views = [
        _view("a", arrival=0, progress=50, held=4, remaining=2),
        _view("b", arrival=10, progress=30, held=3, remaining=3),
    ]
    assert pick_victims(views, blocks_needed=5, policy="latest") == ["b", "a"]
    assert pick_victims(views, blocks_needed=1, policy="latest") == ["b"]


def test_pick_victims_rejects_unknown_policy() -> None:
    """未知策略名直接抛错。"""
    views = [_view("a", 0, 1, 1, 1)]
    with pytest.raises(ValueError, match="victim"):
        pick_victims(views, blocks_needed=1, policy="nope")


def test_fill_width_matches_current_behavior() -> None:
    """fill 策略 = 现状：宽 = min(上限, 请求数)，至少 1。"""
    assert fill_width(num_reqs=5, max_width=4) == 4
    assert fill_width(num_reqs=3, max_width=8) == 3
    assert fill_width(num_reqs=0, max_width=8) == 1


def test_cost_aware_picks_measured_sweet_spot() -> None:
    """单波成本 C(8) > 2*C(4)（batch8 事实）时，8 个请求选宽 4 分两 wave。"""
    curve = {1: 100.0, 2: 55.0, 4: 30.0, 8: 70.0}
    assert cost_aware_width(
        num_reqs=8, max_width=8, last_width=1, curve=curve) == 4


def test_cost_model_prorates_the_tail_wave() -> None:
    """尾波按比例折算：5 请求时「4+1」的混合步比 5 个串行波便宜。"""
    # C(4)+C(4)*1/4 = 30+7.5 = 37.5 < 5*C(1) = 500 < 2*C(4) = 60——
    # 若尾波按满宽计，宽 4 会被高估成 60，反而输给串行。
    curve = {1: 100.0, 2: 55.0, 4: 30.0, 8: 70.0}
    assert cost_aware_width(
        num_reqs=5, max_width=8, last_width=1, curve=curve) == 4


def test_cost_aware_without_curve_falls_back_to_fill() -> None:
    """没有实测曲线时不自造解析式，退回 fill。"""
    assert cost_aware_width(
        num_reqs=6, max_width=8, last_width=1, curve=None) == 6


def test_cost_aware_caps_by_requests() -> None:
    """候选宽度不超过本步请求数。"""
    curve = {1: 100.0, 2: 30.0, 4: 54.0, 8: 90.0}
    assert cost_aware_width(
        num_reqs=2, max_width=8, last_width=4, curve=curve) == 2


def test_hysteresis_requires_margin_to_widen() -> None:
    """加宽要走边际收益检验：步成本只降 10%（< 阈值 15%）时保持原宽。"""
    # n=8：cost(2)=4*30=120，cost(4)=2*54.5=109，只便宜 9.2%，不动。
    near = {1: 100.0, 2: 30.0, 4: 54.5, 8: 900.0}
    assert cost_aware_width(
        num_reqs=8, max_width=8, last_width=2, curve=near,
        up_margin=0.15) == 2
    # cost(4)=2*27.25=54.5，比 120 便宜 54.5%，跨过阈值，加宽。
    clear = {1: 100.0, 2: 30.0, 4: 27.25, 8: 900.0}
    assert cost_aware_width(
        num_reqs=8, max_width=8, last_width=2, curve=clear,
        up_margin=0.15) == 4


def test_hysteresis_shrinks_on_small_gain_only() -> None:
    """收宽阈值更低：现状成本高出 6.7%（> 下阈值 5%）就收，高出 3% 不收。"""
    # n=8：cost(4)=2*64=128，cost(2)=4*30=120，现状贵 6.7%，收宽。
    shrink = {1: 100.0, 2: 30.0, 4: 64.0, 8: 900.0}
    assert cost_aware_width(
        num_reqs=8, max_width=8, last_width=4, curve=shrink,
        down_margin=0.05) == 2
    # cost(4)=2*61.9=123.8，只贵 3.2%，不收。
    hold = {1: 100.0, 2: 30.0, 4: 61.9, 8: 900.0}
    assert cost_aware_width(
        num_reqs=8, max_width=8, last_width=4, curve=hold,
        down_margin=0.05) == 4


def test_staying_at_current_needs_no_margin() -> None:
    """候选就是当前宽时直接保持，不触发任何阈值。"""
    curve = {1: 100.0, 2: 55.0, 4: 30.0, 8: 70.0}
    assert cost_aware_width(
        num_reqs=4, max_width=8, last_width=4, curve=curve) == 4


def test_parse_width_costs_roundtrip() -> None:
    """环境变量形态的曲线 \"1:100,2:55.5,4:30\" 解析成 {int: float}。"""
    assert parse_width_costs("1:100,2:55.5,4:30") == {1: 100.0, 2: 55.5, 4: 30.0}
    assert parse_width_costs("") is None
    assert parse_width_costs(None) is None


def test_parse_width_costs_rejects_garbage() -> None:
    """拼错的曲线直接抛错，不静默退回 fill 掩盖配置错误。"""
    with pytest.raises(ValueError, match="PIM_WIDTH_COSTS"):
        parse_width_costs("garbage")
    with pytest.raises(ValueError, match="PIM_WIDTH_COSTS"):
        parse_width_costs("1:100,oops")


def test_width_below_one_raises() -> None:
    """宽度必须 >= 1，与 plan_wave 的防线一致。"""
    with pytest.raises(ValueError, match="宽度"):
        fill_width(num_reqs=3, max_width=0)
