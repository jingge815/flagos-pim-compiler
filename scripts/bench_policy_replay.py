"""策略重放基准：同一条请求流按不同调度策略各跑一遍，输出后端无关指标对照表。

用法（先 source 环境）：
    python scripts/bench_policy_replay.py --json /tmp/replay.json
    python scripts/bench_policy_replay.py --arms-json scripts/policy_arms/example.json
    python scripts/bench_policy_replay.py --trace traces/mixed.trace.json

臂（arm）是一组环境变量加 vLLM 构造参数，schema：
    [{"name": "baseline", "env": {"PIM_...": "..."}, "llm": {"max_num_seqs": 8}}, ...]
不给 --arms-json 时默认两臂同名 baseline（同配置跑两遍），用于验证同种子重放
逐位一致。第一臂永远是无策略基线，后续各臂生成 token 必须与它逐 token 相同，
否则返回码非零——策略只改时序，不改结果。

指标口径：步数、每步请求数、最大并发、解码并行效率、TTFT/TPOT/P99（以步计，
请求全部在步 0 到达，故 TTFT 即首 token 步号）、每请求最大连续未调度步数、
窗口宽度分布、抢占次数。墙钟只做同批横向参考（NumpyBackend 受 GIL 限制）。

请求流：--trace 读 genesim trace JSON（按 arrival_time_ns 排序后依序提交，
同步 LLM 一次提交全部，到达间隔在批模式下只决定顺序）；不给 trace 时用
--synthetic 内联参数固定种子生成。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from profile_execution import profile_vllm  # noqa: E402

# 微型 Llama 的词表与上下文要能装下合成请求流。
VOCAB = 256
MAX_SEQ = 64
DEFAULT_SYNTH = {"reqs": 8, "seed": 0, "in_len": 12, "out_len": 4}


def _synthetic_trace(args) -> list[dict]:
    """固定种子生成请求流；可选共享前缀（前缀缓存臂的命中源）。"""
    rng = random.Random(args.seed)
    shared = [rng.randrange(1, VOCAB) for _ in range(args.share_prefix)]
    prompts = []
    for i in range(args.reqs):
        own = [rng.randrange(1, VOCAB) for _ in range(args.in_len - len(shared))]
        prompts.append(shared + own)
    return [{"prompt_token_ids": p, "max_tokens": args.out_len} for p in prompts]


def _genesim_trace(path: Path) -> list[dict]:
    """读 genesim trace JSON，按到达时间排序，截长到模型上下文。"""
    data = json.loads(path.read_text())
    requests = sorted(data["requests"], key=lambda r: r["arrival_time_ns"])
    prompts = []
    for req in requests:
        ids = [t % (VOCAB - 1) + 1 for t in req["input_tokens"]][:MAX_SEQ - 1]
        out_len = max(1, min(req["output_length"], MAX_SEQ - len(ids)))
        if not ids:
            continue
        prompts.append({"prompt_token_ids": ids, "max_tokens": out_len})
    if not prompts:
        raise ValueError(f"trace {path} 里没有可用请求")
    return prompts


def _model_dir(root: Path, max_seq: int, hidden: int = 64,
               layers: int = 4) -> Path:
    """存一个微型 Llama；上下文按请求流需要取，宽/层数可放大到 4L 趋势档。"""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    heads = max(4, hidden // 16)
    model = LlamaForCausalLM(LlamaConfig(
        hidden_size=hidden, intermediate_size=hidden * 2,
        num_hidden_layers=layers, num_attention_heads=heads,
        num_key_value_heads=heads, vocab_size=VOCAB,
        max_position_embeddings=max_seq,
    )).eval().half()
    path = root / "tiny-llama"
    model.save_pretrained(path)
    return path


def _token_steps(steps, req_id: str) -> tuple[list[int], list[int]]:
    """返回 (产出 token 的步号, 出现过的所有步号)。

    调度侧的请求号带本次尝试的后缀（输出侧是 `1`，步记录里是 `1-<hash>`），
    按前缀匹配。decode 步（调度 1 个 token）各产 1 个；prefill 的最后一段
    产第 1 个。长度为 1 的 prefill 分块会被并进 decode 口径，TTFT 至多多算一步。
    """

    def matches(rid: str) -> bool:
        return rid == req_id or rid.startswith(req_id + "-")

    produced: list[int] = []
    appeared: list[int] = []
    last_prefill: int | None = None
    for index, step in enumerate(steps):
        hits = [i for i, rid in enumerate(step.req_ids) if matches(rid)]
        if not hits:
            continue
        appeared.append(index)
        if step.tokens[hits[0]] > 1:
            last_prefill = index
        else:
            produced.append(index)
    if last_prefill is not None:
        produced = sorted({last_prefill, *produced})
    return produced, appeared


def _request_metrics(steps, req_ids: list[str]) -> dict:
    """每请求的 TTFT/TPOT（步计）与最大连续未调度步数。"""
    per_req = {}
    for req_id in req_ids:
        produced, appeared = _token_steps(steps, req_id)
        if not appeared:
            continue
        gaps = [b - a for a, b in zip(appeared, appeared[1:])]
        per_req[req_id] = {
            "ttft_steps": produced[0] if produced else appeared[-1],
            "tpot_steps": (sum(b - a for a, b in zip(produced, produced[1:]))
                           / (len(produced) - 1)) if len(produced) > 1 else 0.0,
            "max_wait": max(gaps) - 1 if gaps else 0,
        }
    values = [m["ttft_steps"] for m in per_req.values()]
    tpots = [m["tpot_steps"] for m in per_req.values() if m["tpot_steps"]]
    waits = [m["max_wait"] for m in per_req.values()]
    return {
        "per_req": per_req,
        "ttft_p99": sorted(values)[max(0, int(len(values) * 0.99) - 1)] if values else 0,
        "tpot_mean": sum(tpots) / len(tpots) if tpots else 0.0,
        "max_wait": max(waits) if waits else 0,
    }


def _run_arm(model_dir: Path, prompts: list[dict], arm: dict,
             max_seq: int) -> dict:
    """按一臂的 env/vllm 配置跑完整生成，收集调度指标。"""
    saved_env = {key: os.environ.get(key) for key in arm.get("env", {})}
    os.environ.update({str(k): str(v) for k, v in arm.get("env", {}).items()})
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("PIM_MRAM_BYTES", str(1 << 28))
    # 打开 StepStats 但间隔拉到天文数字：只要宽度分布统计，不要刷日志。
    os.environ.setdefault("PIM_LOG_STEPS", str(10 ** 9))
    try:
        from vllm import LLM, SamplingParams

        from backend.vllm_executor import PIMExecutor

        llm_kwargs = {
            "model": str(model_dir), "skip_tokenizer_init": True,
            "dtype": "float16", "max_model_len": max_seq,
            # 预算默认等于模型上下文：分块 prefill 预算不得超过 prefill 编译包络。
            "max_num_batched_tokens": max_seq,
            # 默认关前缀缓存：开着时完成请求的块成为可驱逐缓存，分配永不
            # 失败、抢占永不触发，水位/抢占实验失去控制变量（臂可覆盖）。
            "enable_prefix_caching": False,
            "gpu_memory_utilization": 0.2,
            # 抢占计数走 vllm:get_metrics，需要统计开关。
            "disable_log_stats": False,
            "distributed_executor_backend": PIMExecutor,
        }
        llm_kwargs.update(arm.get("llm", {}))
        llm = LLM(**llm_kwargs)
        # 预热：把首次编译挡在指标外，与 bench_vllm_scheduling 同法。
        llm.generate([{"prompt_token_ids": list(range(40, 52))}],
                     SamplingParams(max_tokens=1, temperature=0.0))
        worker = llm.llm_engine.model_executor.driver_worker.worker
        prof = profile_vllm(worker)
        t0 = time.perf_counter()
        outputs = llm.generate(
            prompts,
            [SamplingParams(max_tokens=p["max_tokens"], temperature=0.0)
             for p in prompts])
        wall = time.perf_counter() - t0
        result = prof.stop()
        preemptions = sum(
            metric.value for metric in llm.get_metrics()
            if metric.name == "vllm:num_preemptions")
        tokens = [list(o.outputs[0].token_ids) for o in outputs]
        req_ids = [o.request_id for o in outputs]
        width_steps = dict(worker.stats.width_steps) if worker.stats else {}
        recomputed = int(getattr(worker, "recomputed_tokens", 0))
        llm.llm_engine.engine_core.shutdown()
    finally:
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    metrics = _request_metrics(result.steps, req_ids)
    steps = result.steps
    return {
        "name": arm["name"],
        "wall_ms": wall * 1000,
        "steps": len(steps),
        "step_reqs": [len(s.req_ids) for s in steps],
        "max_concurrency": result.max_concurrency(),
        "decode_efficiency": result.mean_efficiency(False),
        "tokens": tokens,
        "tokens_total": sum(len(t) for t in tokens),
        "preemptions": int(preemptions),
        "recomputed_tokens": recomputed,
        "width_steps": width_steps,
        **metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="策略重放基准")
    parser.add_argument("--arms-json", type=Path, default=None,
                        help="臂配置列表 JSON；缺省为两遍 baseline 验证确定性")
    parser.add_argument("--trace", type=Path, default=None,
                        help="genesim trace JSON（.trace.json）")
    parser.add_argument("--reqs", type=int, default=DEFAULT_SYNTH["reqs"])
    parser.add_argument("--seed", type=int, default=DEFAULT_SYNTH["seed"])
    parser.add_argument("--in-len", type=int, default=DEFAULT_SYNTH["in_len"])
    parser.add_argument("--out-len", type=int, default=DEFAULT_SYNTH["out_len"])
    parser.add_argument("--share-prefix", type=int, default=0,
                        help="合成请求共享的前缀长度（前缀缓存臂用）")
    parser.add_argument("--hidden", type=int, default=64,
                        help="微型模型的隐藏宽度（4L 趋势档用 1024）")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    if args.arms_json is not None:
        arms = json.loads(args.arms_json.read_text())
    else:
        arms = [{"name": "baseline"}, {"name": "baseline_repeat"}]

    prompts = (_genesim_trace(args.trace) if args.trace is not None
               else _synthetic_trace(args))
    max_seq = min(MAX_SEQ, max(len(p["prompt_token_ids"]) + p["max_tokens"]
                               for p in prompts))

    results = []
    with tempfile.TemporaryDirectory() as tmp:
        model_dir = _model_dir(Path(tmp), max_seq, hidden=args.hidden,
                               layers=args.layers)
        # 先用默认配置空跑一遍，把算子编译的磁盘缓存焐热——否则首臂要为
        # 所有臂付冷缓存，墙钟失去同批可比性。
        print("预热编译缓存 ...", flush=True)
        _run_arm(model_dir, [{"prompt_token_ids": list(range(1, min(9, max_seq))),
                              "max_tokens": 1}], {"name": "prewarm"}, max_seq)
        for arm in arms:
            print(f"运行 {arm['name']} ...", flush=True)
            results.append(_run_arm(model_dir, prompts, arm, max_seq))

    baseline = results[0]["tokens"]
    failed = []
    for result in results[1:]:
        if result["tokens"] != baseline:
            failed.append(result["name"])
    if failed:
        print(f"token 与基线不一致：{failed}")
        return 1

    print("\n| 臂 | 步数 | 最大并发 | 解码效率 | TTFT p99 | TPOT 均值 | 最大等待 | 抢占 | token | 墙钟 ms |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in results:
        print(f"| {r['name']} | {r['steps']} | {r['max_concurrency']} | "
              f"{r['decode_efficiency']:.2f} | {r['ttft_p99']} | "
              f"{r['tpot_mean']:.2f} | {r['max_wait']} | {r['preemptions']} | "
              f"{r['tokens_total']} | {r['wall_ms']:.0f} |")
    print(f"\ntoken（{len(baseline)} 个请求）：{baseline}")
    if args.json is not None:
        args.json.write_text(json.dumps(results, ensure_ascii=False, indent=2))
        print(f"结果写入 {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
