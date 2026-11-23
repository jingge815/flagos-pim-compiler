"""运行期调度策略纯函数族：每步选宽的 fill 基线与成本感知弹性。

宽度决策只在这里：输入是本步请求数、编译期窗口上限、上一步宽度（滞回）
和实测的宽度-单波成本曲线；输出是本步宽度。wave 的划分仍由
`executor.plan_wave`（FCFS）负责，策略只决定切多宽。

成本口径：曲线 `C(w)` 是**一个 w 宽 wave 的墙钟**（由 bench_parallel 的
每步墙钟按 `step_ms(w) * w / requests` 折算——bench 一步含 ceil(n/w) 个
wave）。本步 n 个请求按宽 w 执行的成本是 `ceil(n/w) * C(w)`；batch8 的
非单调事实（C(8) > 2*C(4)，P8 比 P4 慢）就落在这一项里：8 请求选宽 4
分两 wave 反而更便宜。没有曲线时不自造解析式，退回 fill。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

# 滞回阈值：加宽要见到 15% 的成本下降才动（避免步间抖着加），收宽只要
# 5% 的成本优势（下行风险小）。两档分离是防振荡的核心。
DEFAULT_UP_MARGIN = 0.15
DEFAULT_DOWN_MARGIN = 0.05


def fill_width(num_reqs: int, max_width: int) -> int:
    """基线策略：宽 = min(上限, 请求数)，即现状「按请求数填满」。"""
    if max_width < 1:
        raise ValueError(f"宽度上限必须 >= 1，got {max_width}")
    return max(1, min(max_width, num_reqs))


def _step_cost(num_reqs: int, width: int, curve: Mapping[int, float]) -> float:
    """n 个请求按宽 w 执行的估算成本：满波 × C(w)，尾波按比例折算。

    尾波宽度常常不在测点上（比如 8 请求选宽 4 余 1），按 `C(w) * 尾数/w`
    线性折算——不折算（尾波按满宽计）会把中等宽度整体高估，排序偏向
    极窄或极宽两端的失真更大。
    """
    waves, tail = divmod(num_reqs, width)
    if waves == 0:
        return curve[width]
    return waves * curve[width] + (tail * curve[width] / width if tail else 0.0)


def cost_aware_width(
    num_reqs: int, max_width: int, last_width: int,
    curve: Mapping[int, float] | None,
    *, up_margin: float = DEFAULT_UP_MARGIN,
    down_margin: float = DEFAULT_DOWN_MARGIN,
) -> int:
    """成本感知选宽：在实测曲线的档位里最小化本步成本，滞回防抖。

    候选只取曲线上量过的档位（不超过 min(上限, 请求数)），不在测点之间
    插值。候选比当前宽时，成本要比现状低过 `up_margin` 才加宽；比当前窄
    时，现状成本高出 `down_margin` 以上才收宽。同成本取窄档（占资源少）。
    """
    if max_width < 1:
        raise ValueError(f"宽度上限必须 >= 1，got {max_width}")
    if num_reqs <= 0:
        return 1
    if not curve:
        return fill_width(num_reqs, max_width)
    cap = min(max_width, num_reqs)
    candidates = sorted(w for w in curve if 1 <= w <= cap)
    if not candidates:
        return cap
    best = min(candidates, key=lambda w: (_step_cost(num_reqs, w, curve), w))
    current = min(last_width, cap)
    if current in curve:
        cost_now = _step_cost(num_reqs, current, curve)
        cost_best = _step_cost(num_reqs, best, curve)
        if best > current and cost_now - cost_best < up_margin * cost_now:
            return current
        if best < current and cost_now - cost_best < down_margin * cost_now:
            return current
    return best


def parse_width_costs(raw: str | None) -> dict[int, float] | None:
    """解析 `PIM_WIDTH_COSTS` 形态 \"1:100,2:55,4:30\" 的宽度-成本曲线。

    空值返回 None（未配置）；格式错误直接抛错，不静默退回 fill 掩盖
    配置笔误。
    """
    if raw is None or not raw.strip():
        return None
    curve: dict[int, float] = {}
    for item in raw.split(","):
        piece = item.strip()
        if ":" not in piece:
            raise ValueError(f"PIM_WIDTH_COSTS 含无法解析的段：{piece!r}")
        width_text, cost_text = piece.split(":", 1)
        try:
            width, cost = int(width_text), float(cost_text)
        except ValueError as exc:
            raise ValueError(
                f"PIM_WIDTH_COSTS 含无法解析的段：{piece!r}") from exc
        if width < 1 or cost <= 0:
            raise ValueError(f"PIM_WIDTH_COSTS 段非法：{piece!r}")
        curve[width] = cost
    return curve


@dataclass(frozen=True)
class VictimView:
    """victim 选择时每个候选请求的快照。"""

    req_id: str
    arrival_step: int     # 到达步号（aging 用）
    progress: int         # 已写进 KV 的 token 数（重算浪费的口径）
    blocks_held: int      # 当前持有的 KV 块数（挂起它能腾出这么多）
    blocks_remaining: int  # 按 max_tokens 预估还要申请的块数
    step_now: int         # 当前步号


def pick_victims(views: list[VictimView], blocks_needed: int, *,
                 policy: str, age_guard: int = 0,
                 stop_at: str | None = None) -> list[str]:
    """选牺牲者：按策略排序，累计 held 块数到够用为止。

    策略语义：
    - `latest`：最新到达先挂（vLLM FCFS 抢占语义，跨层对齐的基线）；
    - `min_progress`：进度最小先挂（丢掉的重算最少）；
    - `min_remaining`：剩余 KV 需求最小先挂（恢复代价小、且即将还块）。
    `age_guard` 非 0 时，年龄（当前步 - 到达步）超过它的请求受保护，
    排到所有无保护请求之后；凑不齐块数时仍会被牺牲，防饿死不变成死锁。
    `stop_at` 是反应式抢占的发起者：轮到它时把它自己挂起即停（vLLM
    `preempted_req == request: break` 的语义——不让请求为凑块抢走
    比自己更早的人）。主动水位路径不传，纯按块数累计。
    """
    if policy not in ("latest", "min_progress", "min_remaining"):
        raise ValueError(f"未知 victim 策略：{policy!r}")

    def order_key(view: VictimView):
        if policy == "latest":
            rank = -view.arrival_step
        elif policy == "min_progress":
            rank = view.progress
        else:
            rank = view.blocks_remaining
        aged = (view.step_now - view.arrival_step) > age_guard if age_guard else False
        return (aged, rank)

    # 逆序后再稳定排序：同键时后进 active 的（更新）排前，对齐
    # vLLM 运行队列从尾弹出的人选顺序。
    ordered = sorted(reversed(views), key=order_key)
    victims: list[str] = []
    freed = 0
    for view in ordered:
        if blocks_needed <= 0:
            break
        # 不持块的请求抢了也腾不出地方，只有 stop_at 语义（自挂即止）需要它。
        if view.blocks_held == 0 and view.req_id != stop_at:
            continue
        victims.append(view.req_id)
        freed += view.blocks_held
        if view.req_id == stop_at or freed >= blocks_needed:
            break
    return victims


def footprint_blocks(prompt_len: int, max_tokens: int,
                      slot_tokens: int) -> int:
    """一条请求的预估 KV 足迹：prompt + 最大生成长度折块数。"""
    return -(-(prompt_len + max_tokens) // slot_tokens)


def admit_request(used: int, total: int, footprint: int, *,
                  high_guard: int) -> bool:
    """预测性准入：`used + footprint` 不越过高水位才接纳。

    高水位与抢占低水位（`PIM_KV_WATERMARK`）分离即滞回带：准入先停，
    压力再涨才触发抢占，两边阈值不同不会在边界上来回抖。`high_guard=0`
    退化为普通容量判断。
    """
    return used + footprint <= total - high_guard
