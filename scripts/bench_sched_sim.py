"""调度策略重放对照（自管实验室）：同一请求流重放不同策略，输出步级指标表。

用法（先 source 环境）：
    python scripts/bench_sched_sim.py                # 全部四组对照
    python scripts/bench_sched_sim.py --json out.json

不跑真实模型：token 一致性由 bench_policy_replay 的真实链路保证，这里
回答策略对时序的影响（TTFT/TPOT/等待/抢占/重算浪费/拷贝）。同一 trace
与配置重放两次，摘要必须逐位一致（内置断言）。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runtime.sched_sim import SimConfig, SimRequest, simulate


def _trace(seed: int = 0, count: int = 12) -> list[SimRequest]:
    """混合长度的合成请求流：长 prompt 与短 prompt 交错，全批到达。"""
    rng = random.Random(seed)
    trace = []
    for i in range(count):
        prompt = rng.choice((16, 32, 48, 64))
        output = rng.choice((4, 8, 16))
        trace.append(SimRequest(req_id=f"r{i}", prompt_len=prompt,
                                output_len=output, arrival=0))
    return trace


def _run(name: str, trace: list[SimRequest], **kwargs) -> dict:
    config = SimConfig(slot_tokens=16, max_width=4, **kwargs)
    result = simulate([SimRequest(**vars(r)) for r in trace], config)
    replay = simulate([SimRequest(**vars(r)) for r in trace], config)
    assert result.summary() == replay.summary(), f"{name} 重放不一致"
    return {"name": name, **result.summary()}


def main() -> int:
    parser = argparse.ArgumentParser(description="自管调度策略对照")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    trace = _trace()

    groups: list[tuple[str, list[dict]]] = []

    # 1) victim 策略对照（低水位 + 反应式共用同一 victim 序）。
    groups.append(("victim 对照（pool=14, low_water=2, 反应式兜底）", [
        _run("latest", trace, pool_blocks=14, low_water=2,
             victim_policy="latest"),
        _run("min_progress", trace, pool_blocks=14, low_water=2,
             victim_policy="min_progress"),
        _run("min_remaining", trace, pool_blocks=14, low_water=2,
             victim_policy="min_remaining"),
        _run("latest+aging8", trace, pool_blocks=14, low_water=2,
             victim_policy="latest", age_guard=8),
    ]))

    # 2) 水位扫描：0 = 纯反应式（vLLM 现状），越大越早抢。
    groups.append(("水位扫描（pool=14）", [
        _run(f"low{w}", trace, pool_blocks=14, low_water=w)
        for w in (0, 1, 2, 4, 6)
    ]))

    # 3) 重算 vs retain：同样压力下影子恢复换掉重算浪费。
    groups.append(("RECOMPUTE vs retain（pool=14, low_water=3）", [
        _run("recompute", trace, pool_blocks=14, low_water=3),
        _run("retain", trace, pool_blocks=14, low_water=3,
             retain=True, shadow_blocks=3),
    ]))

    # 4) 预测性准入：高水位挡新请求，换更稳的存量推进。
    groups.append(("预测性准入（pool=20, low_water=2）", [
        _run("guard0", trace, pool_blocks=20, low_water=2),
        _run("guard2", trace, pool_blocks=20, low_water=2, high_guard=2),
        _run("guard6", trace, pool_blocks=20, low_water=2, high_guard=6),
    ]))

    header = ("| 臂 | 步数 | TTFT均值 | TTFT最大 | TPOT均值 | 最大等待 | "
              "抢占 | 重算token | 拷贝块 |")
    flat = []
    for title, rows in groups:
        print(f"\n## {title}\n")
        print(header)
        print("|---|---|---|---|---|---|---|---|---|")
        for row in rows:
            print(f"| {row['name']} | {row['steps']} | {row['ttft_mean']:.1f} | "
                  f"{row['ttft_max']} | {row['tpot_mean']:.2f} | "
                  f"{row['max_wait']} | {row['preemptions']} | "
                  f"{row['recomputed_tokens']} | {row['copied_blocks']} |")
            flat.append(row)
    if args.json is not None:
        args.json.write_text(json.dumps(flat, ensure_ascii=False, indent=2))
        print(f"\n结果写入 {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
