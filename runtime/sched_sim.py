"""自管调度重放实验室：策略族在同一请求流上的步级对照，不跑真实模型。

模拟器复刻 vLLM 路径的协议语义（准入按块、增长按块、RECOMPUTE 抢占回到
等待队列头、retain 走影子区不重算），但只做调度与块记账，不执行内核、
不生成 token——token 一致性由真实链路（bench_policy_replay）保证，这里
回答的是「策略改了时序之后谁受益谁受害」：TTFT/TPOT/等待/抢占/重算浪费
的分布对照。宽度策略与 victim/准入策略全部调用 `sched_policy` 的纯函数，
和生产路径同一份实现。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from runtime.executor import plan_wave
from runtime.sched_policy import (
    VictimView,
    admit_request,
    cost_aware_width,
    fill_width,
    footprint_blocks,
    pick_victims,
)

MAX_STEPS = 100_000  # 死循环保险：正常负载远用不到


@dataclass(frozen=True)
class SimConfig:
    """重放配置：全部是策略旋钮，语义与生产路径同名环境变量一致。"""

    pool_blocks: int = 16
    slot_tokens: int = 16
    max_width: int = 4
    width_policy: str = "fill"            # fill | cost_aware
    width_curve: dict[int, float] | None = None
    token_budget: int = 0                 # 每步 token 预算（0 = 不限）
    low_water: int = 0                    # 抢占低水位（0 = 只被动收窄）
    victim_policy: str = "latest"
    age_guard: int = 0
    retain: bool = False
    shadow_blocks: int = 0                # retain 影子区容量（对应水位块）
    high_guard: int = 0                   # 预测性准入高水位


@dataclass
class SimRequest:
    """重放里的一条请求：长度与逐步状态。"""

    req_id: str
    prompt_len: int
    output_len: int
    arrival: int                  # 到达步
    computed: int = 0             # 已写进 KV 的 token 数
    generated: int = 0
    held: int = 0                 # 持有块数
    admitted_step: int = -1
    first_token_step: int = -1
    scheduled_steps: int = 0
    last_scheduled: int = -1
    max_wait: int = 0
    preemptions: int = 0
    suspended: bool = False
    shadow_blocks: int = 0        # retain 挂起时占的影子块数
    done_step: int = -1


@dataclass
class SimResult:
    """一次重放的汇总指标。"""

    steps: int
    requests: list[SimRequest]
    preemptions: int = 0
    recomputed_tokens: int = 0
    copied_blocks: int = 0
    width_hist: dict[int, int] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        """后端无关主指标：TTFT/TPOT/等待的分布与浪费计数。"""
        ttfts = [r.first_token_step - r.arrival for r in self.requests
                 if r.first_token_step >= 0]
        tpots = []
        for r in self.requests:
            if r.first_token_step >= 0 and r.done_step > r.first_token_step:
                tpots.append((r.done_step - r.first_token_step)
                             / max(1, r.generated - 1))
        return {
            "steps": self.steps,
            "ttft_mean": sum(ttfts) / len(ttfts) if ttfts else 0.0,
            "ttft_max": max(ttfts) if ttfts else 0,
            "tpot_mean": sum(tpots) / len(tpots) if tpots else 0.0,
            "max_wait": max(r.max_wait for r in self.requests),
            "preemptions": self.preemptions,
            "recomputed_tokens": self.recomputed_tokens,
            "copied_blocks": self.copied_blocks,
            "width_hist": dict(self.width_hist),
        }


def simulate(trace: list[SimRequest], config: SimConfig) -> SimResult:
    """按配置重放一条请求流，返回步级指标。

    每步的顺序：到达→预测性准入→低水位抢占（挂起走影子或重算）→宽度选择
    →分 wave 执行（块不够的请求本步跳过，对应被动收窄）→挂起请求试恢复。
    """
    result = SimResult(steps=0, requests=trace)
    pending = sorted(trace, key=lambda r: (r.arrival, r.req_id))
    active: list[SimRequest] = []
    used = [0]          # 列表单元素：挂起闭包要改它
    shadow_used = [0]
    last_width = 1
    step = 0
    while pending or any(not _finished(r) for r in active):
        step += 1
        if step > MAX_STEPS:
            result.steps = step
            raise RuntimeError(
                "重放步数超过保险上限，配置可能死锁；末尾事件：\n  "
                + "\n  ".join(result.log[-12:]))

        # 1. 到达与预测性准入：新请求按「已准入者的预估足迹总和」在高水位
        #    以下才放行（准入时块还没落地，按持有数算等于没算）；挂起恢复
        #    的请求要影子块整段落位才重新准入（简化：不模拟逐块补齐）。
        while pending and pending[0].arrival <= step - 1:
            req = pending[0]
            first_chunk = min(req.prompt_len,
                              config.token_budget or req.prompt_len)
            need = (req.shadow_blocks
                    if req.shadow_blocks
                    else _blocks(first_chunk, config.slot_tokens))
            fresh = (req.admitted_step < 0 and config.high_guard
                     and not admit_request(
                         _reserved(active, config),
                         config.pool_blocks,
                         footprint_blocks(req.prompt_len, req.output_len,
                                          config.slot_tokens),
                         high_guard=config.high_guard))
            if fresh or used[0] + need > config.pool_blocks:
                break
            pending.pop(0)
            active.append(req)
            req.admitted_step = step - 1
            req.suspended = False
            result.log.append(
                f"s{step-1} admit {req.req_id} shadow={req.shadow_blocks}")
            if req.shadow_blocks:
                req.held = req.shadow_blocks
                shadow_used[0] -= req.shadow_blocks
                result.copied_blocks += req.shadow_blocks
                used[0] += req.shadow_blocks
                req.shadow_blocks = 0

        def _suspend_one(req: SimRequest) -> int:
            """挂起一个请求：影子区装得下走 retain，否则重算；返回释放块数。"""
            if (config.retain
                    and shadow_used[0] + req.held <= config.shadow_blocks):
                req.shadow_blocks = req.held
                shadow_used[0] += req.held
                result.copied_blocks += req.held
            else:
                result.recomputed_tokens += req.computed
                req.computed = 0
            result.log.append(
                f"s{step-1} suspend {req.req_id} held={req.held} "
                f"computed={req.computed} retain={bool(req.shadow_blocks)}")
            freed = req.held
            used[0] -= req.held
            req.held = 0
            req.preemptions += 1
            result.preemptions += 1
            req.suspended = True
            return freed

        # 2. 低水位主动抢占：余量低于水位且本步确有增长需求才挂起 victim
        #    （没有需求就抢是纯浪费；vLLM 从不无端抢占）。
        runnable_now = [r for r in active if not r.suspended
                        and not _finished(r)]
        demands_growth = any(
            _blocks(min(req.prompt_len - req.computed
                        if req.computed < req.prompt_len else 1,
                        config.token_budget or req.prompt_len)
                    + req.computed, config.slot_tokens) > req.held
            for req in runnable_now)
        free = config.pool_blocks - used[0]
        if config.low_water and demands_growth and free < config.low_water:
            for req_id in pick_victims(
                    _views(active, config, step),
                    config.low_water - free,
                    policy=config.victim_policy, age_guard=config.age_guard):
                _suspend_one(next(r for r in active if r.req_id == req_id))

        # 3. 宽度选择与执行：runnable 按 FCFS 组 wave；块不够时先按 vLLM 语义
        #    反应式抢占（挂起最少量其他运行请求凑块），凑不齐才跳过本步。
        runnable = [r for r in active if not r.suspended and not _finished(r)]
        if config.width_policy == "cost_aware":
            width = cost_aware_width(
                len(runnable), config.max_width, last_width,
                config.width_curve)
        else:
            width = fill_width(len(runnable), config.max_width)
        last_width = width
        if runnable:
            result.width_hist[width] = result.width_hist.get(width, 0) + 1
        budget = None if config.token_budget == 0 else config.token_budget
        for wave in plan_wave(runnable, width=width):
            for req in wave:
                # 本步中途被挂起/完成的请求不再执行（vLLM 在调度期就把它
                # 移出运行队列，不会带着重置后的状态再跑一遍）。
                if req.suspended or _finished(req):
                    continue
                remaining_prefill = (req.prompt_len - req.computed
                                     if req.computed < req.prompt_len else 1)
                chunk = (remaining_prefill if budget is None
                         else min(budget, remaining_prefill))
                if chunk <= 0:
                    continue
                need = (_blocks(req.computed + chunk, config.slot_tokens)
                        - req.held)
                if need > config.pool_blocks - used[0]:
                    # 反应式抢占（vLLM 运行队列语义）：从最新者起挂到凑够块，
                    # 轮到请求自己时自挂即止——绝不为了凑块抢走比自己早的人。
                    short = need - (config.pool_blocks - used[0])
                    for victim_id in pick_victims(
                            _views(active, config, step), short,
                            policy=config.victim_policy,
                            age_guard=config.age_guard,
                            stop_at=req.req_id):
                        _suspend_one(next(r for r in active
                                          if r.req_id == victim_id))
                if need > config.pool_blocks - used[0] or req.suspended:
                    result.log.append(
                        f"s{step-1} skip {req.req_id} need={need} "
                        f"free={config.pool_blocks - used[0]}")
                    continue            # 仍凑不齐（或自己被挂起）：晚一步
                if budget is not None:
                    budget -= chunk
                req.held += need
                used[0] += need
                req.computed += chunk
                if req.computed >= req.prompt_len:
                    if req.first_token_step < 0:
                        req.first_token_step = step - 1
                    # 生成数从进度推导（prefill 完成时 1 个，之后每步 1 个），
                    # 重算重放爬进度时不会重复计数。
                    req.generated = req.computed - req.prompt_len + 1
                req.scheduled_steps += 1
                result.log.append(
                    f"s{step-1} run {req.req_id} chunk={chunk} "
                    f"computed={req.computed} held={req.held}")
                if req.last_scheduled >= 0:
                    req.max_wait = max(req.max_wait,
                                       step - 1 - req.last_scheduled - 1)
                req.last_scheduled = step - 1
                if _finished(req):
                    req.done_step = step - 1
                    used[0] -= req.held       # 完成即还块
                    req.held = 0

        # 4. 挂起请求回等待队列头（vLLM 语义：resume 排在新到达前）。
        still = []
        for req in active:
            if req.suspended:
                pending.insert(0, req)
            else:
                still.append(req)
        active = still

    result.steps = step
    return result


def _views(active, config: SimConfig, step: int) -> list[VictimView]:
    """把活跃请求折成 victim 选择的快照视图（含不持块者：自挂候选）。"""
    return [VictimView(
        req_id=r.req_id, arrival_step=r.admitted_step,
        progress=r.computed, blocks_held=r.held,
        blocks_remaining=footprint_blocks(
            r.prompt_len + r.generated, r.output_len - r.generated,
            config.slot_tokens), step_now=step - 1)
        for r in active if not r.suspended]


def _reserved(active, config: SimConfig) -> int:
    """已准入未完成请求的预估足迹总和（准入水位用的记账口径）。"""
    return sum(footprint_blocks(r.prompt_len + r.generated,
                                r.output_len - r.generated,
                                config.slot_tokens)
               for r in active
               if not r.suspended and not _finished(r))


def _finished(req: SimRequest) -> bool:
    """请求完成 = 首 token 已出且生成长度达标。"""
    return (req.first_token_step >= 0
            and req.generated >= req.output_len)


def _blocks(tokens: int, slot_tokens: int) -> int:
    return -(-tokens // slot_tokens)
