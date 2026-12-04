"""验证抢占恢复：整段重放与命中缓存的续算都与不抢占基线一致。"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from vllm import SamplingParams

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.hal_numpy import NumpyBackend, NumpyBackendConfig
from backend.sampling import RequestSampler, SamplingConfig
from backend.vllm_worker import PIMWorker, _ShadowState
from contracts.op_contract import PIMHardwareConfig
from graph.strategy import llama_strategies
from memory.mem_planner import HwBudget
from runtime.compile import causal_mask_of, compile_llama2, load_weights
from runtime.executor import RequestTable, prefill_chunk, step_request
from runtime.kernels import register_all

NUM_DPUS = 4
MAX_SEQ = 16
KV_SLOT_TOKENS = 4
PROMPT = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
NEW_TOKENS = 3


def _worker(num_slots: int = 2) -> PIMWorker:
    """跳过 vLLM 初始化，只装配块表记账需要的字段。"""
    worker = object.__new__(PIMWorker)
    worker.table = RequestTable(num_slots)
    worker.eos_id = 2
    worker._samplers = {}
    worker._prompt_ids = {}
    worker._output_ids = {}
    worker._shadow = {}
    worker.recomputed_tokens = 0
    return worker


def _new_req() -> SimpleNamespace:
    """伪造一条新请求。"""
    return SimpleNamespace(
        req_id="r1", prompt_token_ids=list(PROMPT),
        sampling_params=SamplingParams(max_tokens=1, temperature=0.0),
        block_ids=([0, 1, 2],), lora_request=None, mm_features=[],
        num_computed_tokens=0,
    )


def _cached(computed: int, blocks, tokens, *, resumed: bool):
    """伪造一条 cached 请求；抢占恢复时 vLLM 会带全量 token 与新块号。"""
    return SimpleNamespace(scheduled_cached_reqs=SimpleNamespace(
        req_ids=["r1"], num_computed_tokens=[computed],
        new_block_ids=[tuple(blocks)], resumed_req_ids={"r1"} if resumed else set(),
        all_token_ids={"r1": list(tokens)}))


def test_preempted_mid_prefill_restarts_from_zero() -> None:
    """prefill 没跑完就被抢占：块表按新块号整段替换，从头重算。"""
    worker = _worker()
    worker._add_request(_new_req())
    slot = worker.table.get("r1")
    slot.valid_len = 4

    worker._sync_cached(_cached(0, [[5, 6, 7]], PROMPT, resumed=True))
    assert slot.blocks.block_ids == [5, 6, 7]
    assert slot.valid_len == 0 and not slot.is_prefill_done
    assert slot.prompt_ids == PROMPT


def test_resumed_with_cached_prefix_keeps_computed_length() -> None:
    """恢复时命中 8 个 token 的前缀缓存：从第 8 个位置接着算，不重跑前缀。"""
    worker = _worker()
    worker._add_request(_new_req())
    slot = worker.table.get("r1")
    slot.is_prefill_done = True
    slot.valid_len = len(PROMPT)

    worker._sync_cached(_cached(8, [[5, 6, 7]], PROMPT, resumed=True))
    assert slot.blocks.block_ids == [5, 6, 7]
    assert slot.valid_len == 8 and not slot.is_prefill_done


@pytest.fixture(scope="module")
def compiled_and_backend():
    """微型 Llama：KV 每块 4 个 token，8 个物理块。"""
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=4, vocab_size=128,
        max_position_embeddings=MAX_SEQ,
    )).eval().half()
    hw = HwBudget(mram_bytes=1 << 28, align=64, sys_reserve_bytes=1 << 20)
    hardware = PIMHardwareConfig(
        num_dpus=NUM_DPUS, num_tasklets=4, mram_bytes_per_dpu=hw.mram_bytes,
        wram_bytes_per_dpu=65536, dma_align=64)
    strategy = llama_strategies(
        NUM_DPUS, num_heads=4, num_kv_heads=4, intermediate_size=128,
        vocab_size=128, num_layers=4)[0]
    compiled = compile_llama2(
        model, strategy, prefill_seq_len=MAX_SEQ, max_seq=MAX_SEQ, hw=hw,
        hardware=hardware, num_request_slots=2, kv_slot_tokens=KV_SLOT_TOKENS,
        kv_pool_slots=8)
    backend = NumpyBackend(NumpyBackendConfig(
        num_dpus=NUM_DPUS, mram_bytes_per_dpu=hw.mram_bytes,
        num_parallel_slots=compiled.num_parallel_slots))
    register_all(backend)
    load_weights(compiled, backend)
    return compiled, backend


def _prefill_range(compiled, backend, slot, start: int, end: int) -> int:
    """把 `[start, end)` 写进 KV（与 worker 的分块 prefill 一致），返回末行采样 token。"""
    token = 0
    for pos in range(start, end, KV_SLOT_TOKENS):
        part = slot.prompt_ids[pos:min(pos + KV_SLOT_TOKENS, end)]
        logits = prefill_chunk(compiled, backend, slot, part, pos, causal_mask_of)
        token = int(np.argmax(logits[0, len(part) - 1]))
    slot.generated.append(token)
    return token


def _decode(compiled, backend, slot, count: int) -> list[int]:
    """解码若干个 token，返回新采出的序列。"""
    return [step_request(compiled, backend, slot, causal_mask_of)
            for _ in range(count)]


def _baseline(compiled, backend) -> list[int]:
    """不抢占的参照：整段 prefill 后解码。"""
    table = RequestTable(2, compiled.kv_pool_slots)
    slot = table.add_request("r", PROMPT)
    return _decode(compiled, backend, slot, NEW_TOKENS)


def test_preempted_decode_replays_and_matches_baseline(compiled_and_backend) -> None:
    """解码中途被抢占：按全量 token 重放 prefill，生成 token 与基线一致。"""
    compiled, backend = compiled_and_backend
    baseline = _baseline(compiled, backend)

    table = RequestTable(2)
    slot = table.add_request("r", PROMPT, block_ids=[4, 5, 6, 7])
    first = _prefill_range(compiled, backend, slot, 0, len(PROMPT))
    slot.is_prefill_done = True

    # 抢占：vLLM 收回块，恢复时给新块号并重发全量 token（prompt + 已生成的那个）。
    # 重放的末行是已生成的 token 本身，它采出的就是下一个 token。
    slot.reset(PROMPT + [first], 0)
    slot.blocks.adopt([4, 5, 6, 7], replace=True)
    replayed = _prefill_range(compiled, backend, slot, 0, len(PROMPT) + 1)
    slot.is_prefill_done = True
    rest = _decode(compiled, backend, slot, NEW_TOKENS - 2)
    assert [first, replayed, *rest] == baseline


def test_preempted_mid_prefill_replays_and_matches_baseline(
        compiled_and_backend) -> None:
    """prefill 只算了一半就被抢占：整段重放后生成 token 与基线一致。"""
    compiled, backend = compiled_and_backend
    baseline = _baseline(compiled, backend)

    table = RequestTable(2)
    slot = table.add_request("r", PROMPT, block_ids=[4, 5, 6, 7])
    _prefill_range(compiled, backend, slot, 0, 6)

    # 抢占时 KV 全被收回，vLLM 重发整段 prompt，只能从头重算。
    slot.reset(PROMPT, 0)
    slot.blocks.adopt([4, 5, 6, 7], replace=True)
    first = _prefill_range(compiled, backend, slot, 0, len(PROMPT))
    slot.is_prefill_done = True
    assert [first, *_decode(compiled, backend, slot, NEW_TOKENS - 1)] == baseline


def test_resume_from_shared_prefix_matches_baseline(compiled_and_backend) -> None:
    """恢复时命中 8 token 的前缀缓存：只算剩下半段，生成 token 与基线一致。"""
    compiled, backend = compiled_and_backend
    baseline = _baseline(compiled, backend)
    # 前半段的 KV 由上一次全量 prefill 写进块 0/1，模拟共享块。
    _baseline(compiled, backend)

    table = RequestTable(2)
    slot = table.add_request("r", PROMPT, block_ids=[0, 1, 2, 3])
    slot.reset(PROMPT, 8)
    slot.blocks.adopt([0, 1, 2, 3], replace=True)
    token = _prefill_range(compiled, backend, slot, 8, len(PROMPT))
    slot.is_prefill_done = True
    assert [token, *_decode(compiled, backend, slot, NEW_TOKENS - 1)] == baseline


def test_vllm_engine_preempts_and_matches_baseline(tmp_path, monkeypatch) -> None:
    """槽池只够一个半请求时 vLLM 必然抢占，两请求输出与不抢占时逐 token 一致。"""
    from backend.vllm_executor import PIMExecutor
    from vllm import LLM

    e2e_seq = 32
    monkeypatch.setenv("PIM_PREFILL_SEQ_LEN", str(e2e_seq))
    torch.manual_seed(0)
    config = LlamaConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=4, vocab_size=128,
        max_position_embeddings=e2e_seq)
    model_dir = tmp_path / "tiny-llama"
    LlamaForCausalLM(config).eval().half().save_pretrained(model_dir)
    prompts = [{"prompt_token_ids": [index % 100 + 1 for index in range(12)]},
               {"prompt_token_ids": [index % 100 + 1 for index in range(12)]}]
    params = SamplingParams(max_tokens=6, temperature=0.0)

    def _run(pool: int, *, with_metrics: bool,
             watermark: int = 0, retain: bool = False) -> tuple[list[list[int]], int]:
        # 块大小 16、max_model_len 32：每条请求最终占 2 块，池 3 块装不下
        # 两条，必然抢占；池 8 块时不抢。引擎与 worker 同进程，才能取到
        # worker 的上报块数做断言。
        monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        monkeypatch.setenv("PIM_KV_POOL_SLOTS", str(pool))
        if watermark:
            monkeypatch.setenv("PIM_KV_WATERMARK", str(watermark))
        else:
            monkeypatch.delenv("PIM_KV_WATERMARK", raising=False)
        if retain:
            monkeypatch.setenv("PIM_KV_RETAIN", "1")
        else:
            monkeypatch.delenv("PIM_KV_RETAIN", raising=False)
        llm = LLM(
            model=str(model_dir), skip_tokenizer_init=True, dtype="float16",
            block_size=16, max_model_len=e2e_seq, max_num_seqs=2,
            max_num_batched_tokens=e2e_seq, enable_prefix_caching=False,
            gpu_memory_utilization=0.2, distributed_executor_backend=PIMExecutor,
            disable_log_stats=not with_metrics)
        worker = llm.llm_engine.model_executor.driver_worker.worker
        outputs = llm.generate(prompts, params)
        preempted = sum(
            metric.value for metric in llm.get_metrics()
            if metric.name == "vllm:num_preemptions") if with_metrics else 0
        tokens = [list(output.outputs[0].token_ids) for output in outputs]
        llm.llm_engine.engine_core.shutdown()
        return tokens, preempted, worker

    tight, preempted, _ = _run(pool=3, with_metrics=True)
    roomy, _, _ = _run(pool=8, with_metrics=False)
    assert preempted > 0, "槽池紧张时没有发生抢占，用例没覆盖到恢复路径"
    assert tight == roomy

    # 低水位：物理池仍是 8（不抢占的余量），但上报视图扣掉 5 块——
    # vLLM 按上报视图在物理耗尽前就抢占；输出必须与无水位基线一致，
    # 且物理块池比 vLLM 的视图多出的正是水位块。
    marked, marked_preempted, worker = _run(
        pool=8, with_metrics=True, watermark=5)
    assert marked_preempted > 0, "水位收窄上报视图后没有触发抢占"
    assert marked == roomy
    assert worker.kv_pool_slots == 8
    assert worker.reported_pool_slots == 3

    # retain 挂起恢复：同样的水位与抢占，victim 的 KV 进影子区、恢复时
    # 拷回新块号，重算浪费为 0；输出仍与基线逐 token 一致。重算臂的
    # 浪费计数必须大于 0，证明两条路径都被真实走到。
    assert worker.recomputed_tokens > 0, "重算臂没有累计到重算浪费"
    retained, retained_preempted, retained_worker = _run(
        pool=8, with_metrics=True, watermark=5, retain=True)
    assert retained_preempted > 0
    assert retained == roomy
    assert retained_worker.recomputed_tokens == 0, "retain 臂不应有重算浪费"
    assert retained_worker._shadow == {}, "请求结束后影子区没有清空"


def test_repreempt_before_shadow_drained_keeps_block_ownership() -> None:
    """影子未排空再次抢占：旧块要么进新快照、要么回池，任何块不悬空。

    review round01 问题 7 的复现：旧快照被直接覆盖时，旧块号既不在新快照
    也不在空闲表，私有影子区逐步泄漏。
    """
    worker = _worker()
    worker.retain = True
    worker.kv_slot_tokens = KV_SLOT_TOKENS
    worker._shadow_free = list(range(16, 32))
    worker._copy_kv_blocks = lambda src, dst: None

    worker.table.add_request("r1", [1] * 12, block_ids=[10, 11, 12])
    slot = worker.table.get("r1")
    slot.valid_len = 12

    worker._retain_victim("r1")
    snap1 = worker._shadow["r1"]
    # 恢复只给 1 块新块：影子尾部 2 块未排空（这段 KV 的唯一副本）。
    slot.blocks.adopt([20], replace=True)
    worker._retain_victim("r1")
    snap2 = worker._shadow["r1"]

    # 新快照必须盖住 valid_len=12（3 块），且所有旧块号都有唯一所有者。
    assert len(snap2.blocks) >= 3
    owned = set(snap2.blocks) | set(worker._shadow_free)
    assert set(snap1.blocks) <= owned, "旧影子块泄漏"
    assert not (set(snap2.blocks) & set(worker._shadow_free)), "块双重持有"


def _copy_recorder(copies: list):
    """记录 (src,dst) 配对的假拷贝：核对拷贝区间与顺序，不依赖 hal。"""
    def record(src_ids, dst_ids):
        copies.extend(zip(src_ids, dst_ids))
    return record


def _retain_worker(shadow_free: list, copies: list) -> PIMWorker:
    """开启 retain 的影子 worker：拷贝走记录器，块表记账真实执行。"""
    worker = _worker()
    worker.retain = True
    worker.kv_slot_tokens = KV_SLOT_TOKENS
    worker._shadow_free = list(shadow_free)
    worker._copy_kv_blocks = _copy_recorder(copies)
    return worker


def test_shadow_restore_full_block_table_copies_every_block() -> None:
    """完整新块表恢复：每个影子块逐一拷进对应新块号，全部落位才回池。

    review round04 问题 1 的复现：旧实现把 len(slot.blocks.block_ids) 当已排空
    前缀，完整块表时零拷贝就释放全部影子块——KV 数据从未落进新块号。
    """
    copies: list = []
    worker = _retain_worker(range(16, 32), copies)
    worker.table.add_request("r1", [1] * 12, block_ids=[10, 11, 12])
    worker._prompt_ids["r1"] = [1] * 12
    slot = worker.table.get("r1")
    slot.valid_len = 12
    worker._retain_victim("r1")
    shadow = worker._shadow["r1"]
    assert len(shadow.blocks) == 3
    copies.clear()

    worker._sync_cached(_cached(0, [[20, 21, 22]], PROMPT, resumed=True))
    assert copies == [(shadow.blocks[0], 20), (shadow.blocks[1], 21),
                      (shadow.blocks[2], 22)]
    assert worker._shadow == {}
    assert set(shadow.blocks) <= set(worker._shadow_free)


def test_shadow_restore_partial_block_table_drains_step_by_step() -> None:
    """部分新块表恢复：只拷有落点的块并留住影子，后续步从游标继续不重拷。"""
    copies: list = []
    worker = _retain_worker(range(16, 32), copies)
    worker.table.add_request("r1", [1] * 12, block_ids=[10, 11, 12])
    worker._prompt_ids["r1"] = [1] * 12
    slot = worker.table.get("r1")
    slot.valid_len = 12
    worker._retain_victim("r1")
    copies.clear()

    shadow = worker._shadow["r1"]
    # 恢复第一步只给 1 块新块：只有第 0 块有落点，影子保留。
    worker._sync_cached(_cached(0, [[20]], PROMPT, resumed=True))
    assert copies == [(shadow.blocks[0], 20)]
    assert worker._shadow["r1"].blocks == shadow.blocks
    # 后续步追加新块：从游标继续，已落位的块不再重拷。
    worker._sync_cached(_cached(4, [(21,)], PROMPT, resumed=False))
    assert copies == [(shadow.blocks[0], 20), (shadow.blocks[1], 21)]
    assert worker._shadow["r1"].blocks == shadow.blocks
    worker._sync_cached(_cached(8, [(22,)], PROMPT, resumed=False))
    assert copies == [(shadow.blocks[0], 20), (shadow.blocks[1], 21),
                      (shadow.blocks[2], 22)]
    assert worker._shadow == {}


def test_repreempt_mid_drain_splices_unlanded_tail_only() -> None:
    """影子未排空再抢占：只有已落位前缀回池，未落位尾部拼进新快照。

    恢复时块表整段替换，新快照（含拼接尾部）恢复从第 0 块重拷。
    """
    copies: list = []
    worker = _retain_worker(range(16, 32), copies)
    worker.table.add_request("r1", [1] * 12, block_ids=[10, 11, 12])
    worker._prompt_ids["r1"] = [1] * 12
    slot = worker.table.get("r1")
    slot.valid_len = 12
    worker._retain_victim("r1")
    shadow = worker._shadow["r1"]
    worker._sync_cached(_cached(0, [[20]], PROMPT, resumed=True))
    copies.clear()

    landed = shadow.blocks[0]
    worker._retain_victim("r1")
    snap = worker._shadow["r1"]
    # 已落位前缀回池；live 块 20 换新影子块，未落位尾部原样拼接进新快照。
    assert snap.blocks[1:] == shadow.blocks[1:]
    assert snap.blocks[0] not in shadow.blocks
    assert copies == [(20, snap.blocks[0])]
    assert landed in worker._shadow_free
    assert not set(snap.blocks) & set(worker._shadow_free)

    # 新快照整体恢复（块表整段替换）：从第 0 块重拷，拼接尾部也在内。
    copies.clear()
    worker._sync_cached(_cached(0, [[24, 25, 26]], PROMPT, resumed=True))
    assert copies == [(snap.blocks[0], 24), (snap.blocks[1], 25),
                      (snap.blocks[2], 26)]
    assert worker._shadow == {}


def test_shadow_restore_lands_kv_bytes(compiled_and_backend) -> None:
    """恢复的数据面：影子字节真的落进 vLLM 新给的块号。

    每块写不同哨兵字节、影子与目的块号不相交，块号复用或内容巧合都
    无法制造假阳性（端到端用例曾因新块号碰巧等于旧块号而漏检）。
    """
    compiled, backend = compiled_and_backend
    worker = _worker()
    worker.compiled = compiled
    worker.hal = backend
    worker.kv_slot_tokens = compiled.kv_slot_tokens
    worker.retain = True
    worker._shadow_free = [4, 5]

    prompt8 = [1, 2, 3, 4, 5, 6, 7, 8]
    worker.table.add_request("r1", prompt8, block_ids=[0, 1])
    worker._prompt_ids["r1"] = list(prompt8)
    slot = worker.table.get("r1")
    slot.valid_len = 8
    sentinels = {}
    for spec in compiled.kv_specs.values():
        for block in (0, 1):
            data = np.full(spec.slot_bytes, block * 7 + spec.dpu_id + 1,
                           np.uint8)
            backend.copy_to_dpu(
                spec.dpu_id, spec.slots_base + block * spec.slot_bytes, data)
            sentinels[(spec.dpu_id, block)] = data

    worker._retain_victim("r1")
    assert len(worker._shadow["r1"].blocks) == 2
    worker._sync_cached(_cached(0, [[6, 7]], prompt8, resumed=True))
    assert worker._shadow == {}
    for spec in compiled.kv_specs.values():
        for src_block, dst_block in ((0, 6), (1, 7)):
            raw = backend.copy_from_dpu(
                spec.dpu_id,
                spec.slots_base + dst_block * spec.slot_bytes,
                (spec.slot_bytes,), np.uint8)
            assert np.array_equal(raw, sentinels[(spec.dpu_id, src_block)])


def test_shadow_restore_partial_lands_bytes_incrementally(
        compiled_and_backend) -> None:
    """分步给块的数据面：每次只落位有落点的块，未落位字节仍在影子。"""
    compiled, backend = compiled_and_backend
    worker = _worker()
    worker.compiled = compiled
    worker.hal = backend
    worker.kv_slot_tokens = compiled.kv_slot_tokens
    worker.retain = True
    worker._shadow_free = [4, 5]

    prompt8 = [1, 2, 3, 4, 5, 6, 7, 8]
    worker.table.add_request("r1", prompt8, block_ids=[0, 1])
    worker._prompt_ids["r1"] = list(prompt8)
    slot = worker.table.get("r1")
    slot.valid_len = 8
    sentinels = {}
    for spec in compiled.kv_specs.values():
        for block in (0, 1):
            # 上一用例已在块 6/7 落过自己的哨兵：换一组盐值，未落位
            # 断言才有判别力。
            data = np.full(spec.slot_bytes, block * 13 + spec.dpu_id + 3,
                           np.uint8)
            backend.copy_to_dpu(
                spec.dpu_id, spec.slots_base + block * spec.slot_bytes, data)
            sentinels[(spec.dpu_id, block)] = data

    def _bytes_at(spec, block):
        return backend.copy_from_dpu(
            spec.dpu_id, spec.slots_base + block * spec.slot_bytes,
            (spec.slot_bytes,), np.uint8)

    worker._retain_victim("r1")
    shadow = worker._shadow["r1"]
    worker._sync_cached(_cached(0, [[6]], prompt8, resumed=True))
    assert worker._shadow["r1"].blocks == shadow.blocks
    for spec in compiled.kv_specs.values():
        assert np.array_equal(
            _bytes_at(spec, 6), sentinels[(spec.dpu_id, 0)])
        # 第 1 块还没有落点：哨兵仍在影子尾块，新块 7 还不是它。
        assert not np.array_equal(
            _bytes_at(spec, 7), sentinels[(spec.dpu_id, 1)])
        assert np.array_equal(
            _bytes_at(spec, shadow.blocks[1]),
            sentinels[(spec.dpu_id, 1)])

    worker._sync_cached(_cached(4, [(7,)], prompt8, resumed=False))
    assert worker._shadow == {}
    for spec in compiled.kv_specs.values():
        assert np.array_equal(
            _bytes_at(spec, 7), sentinels[(spec.dpu_id, 1)])


def test_repreempt_when_shadow_exhausted_releases_old_snapshot() -> None:
    """影子区装不下新快照时放弃 retain：旧快照一并回池，走重算路径。"""
    worker = _worker()
    worker.retain = True
    worker.kv_slot_tokens = KV_SLOT_TOKENS
    worker._shadow_free = [16]
    worker._copy_kv_blocks = lambda src, dst: None

    worker.table.add_request("r2", [1] * 12, block_ids=[10, 11, 12])
    slot = worker.table.get("r2")
    slot.valid_len = 12

    # 第一次抢占装不下（3 块 > 空闲 1 块）：不建影子。
    worker._retain_victim("r2")
    assert "r2" not in worker._shadow
    # 人为放入一个旧快照后再抢占一次：放弃 retain 时旧块必须全部回池。
    worker._shadow["r2"] = _ShadowState(blocks=[30, 31], valid_len=12)
    worker._retain_victim("r2")
    assert "r2" not in worker._shadow
    assert set(worker._shadow_free) >= {16, 30, 31}


def test_replay_preempted_without_shadow_invalidates_replay() -> None:
    """重放中再抢占且影子装不下：放弃快照必须同步作废重放凭证。

    round10 问题 1：旧影子已部分恢复（replay_remaining=8）时再次抢占、
    空闲影子块为 0，放弃 retain 只回池块号、不动作重放状态——恢复把
    没有快照的新块继续当已恢复 KV，下一步重放直接吞掉调度额度、KV 缺失。
    放弃点必须原子地把「保留恢复」切换成「必须重算」。
    """
    worker = _worker()
    worker.retain = True
    worker.kv_slot_tokens = KV_SLOT_TOKENS
    worker._shadow_free = []
    worker._copy_kv_blocks = lambda src, dst: None

    worker.table.add_request("r1", PROMPT, block_ids=[10, 11, 12])
    slot = worker.table.get("r1")
    slot.valid_len = 12
    slot.is_prefill_done = True
    slot.replay_remaining = 8
    worker._shadow["r1"] = _ShadowState(
        blocks=[30, 31, 32], valid_len=12, drained=1)

    worker._retain_victim("r1")
    assert "r1" not in worker._shadow
    assert set(worker._shadow_free) >= {30, 31, 32}
    assert slot.replay_remaining == 0

    # 恢复（无快照）：按 computed=0 整体复位，与普通重算路径同一出口。
    worker._sync_cached(_cached(0, [[20, 21, 22]], PROMPT + [7], resumed=True))
    assert slot.valid_len == 0 and not slot.is_prefill_done
    assert slot.blocks.block_ids == [20, 21, 22]
    assert worker.recomputed_tokens == 12


def test_full_drained_replay_keeps_state_without_new_preemption() -> None:
    """对照：影子完整排空后的连续重放不得复位——合法路径保持不变。

    重放窗口内本机 valid_len 合法地高于 vLLM 的 computed，cached 刷新
    （resumed=False、无新抢占）不能把它误判成回退状态。
    """
    worker = _worker()
    worker.retain = True
    worker.kv_slot_tokens = KV_SLOT_TOKENS
    worker._shadow_free = []

    worker.table.add_request("r1", PROMPT, block_ids=[10, 11, 12])
    slot = worker.table.get("r1")
    slot.valid_len = 12
    slot.is_prefill_done = True
    slot.replay_remaining = 8

    worker._sync_cached(_cached(4, [(13,)], PROMPT + [7], resumed=False))
    assert slot.replay_remaining == 8 and slot.valid_len == 12
    assert slot.blocks.block_ids == [10, 11, 12, 13]


def test_replay_preempted_shadow_exhausted_recovers_by_recompute(
        compiled_and_backend) -> None:
    """全链：部分恢复→再抢占→影子耗尽→再次恢复，重算恢复与基线逐字一致。

    round10 问题 1 的端到端：旧实现把没有快照的新块当已恢复 KV，重放
    吞额度不执行、KV 缺失，后续步要么读失配 KV 分叉、要么块表不够炸出
    另一个错误。修复后与普通重算同一恢复路径；重算计数增加、末行采样
    非空、生成 token 与不抢占基线逐 token 一致。
    """
    compiled, backend = compiled_and_backend
    baseline = _baseline(compiled, backend)

    worker = _worker()
    worker.compiled = compiled
    worker.hal = backend
    worker.kv_slot_tokens = compiled.kv_slot_tokens
    worker.retain = True
    worker._shadow_free = [5, 6, 7]
    worker._samplers["r1"] = RequestSampler(SamplingConfig.from_vllm(
        SamplingParams(max_tokens=2, temperature=0.0)))
    worker._prompt_ids["r1"] = list(PROMPT)
    worker._output_ids["r1"] = []

    worker.table.add_request("r1", PROMPT, block_ids=[0, 1, 2])
    slot = worker.table.get("r1")
    first = _prefill_range(compiled, backend, slot, 0, len(PROMPT))
    assert first == baseline[0]
    slot.is_prefill_done = True
    worker._output_ids["r1"] = [first]

    # 第一次抢占：KV 进影子区；恢复只给 1 块（部分落位，重放未结束）。
    worker._retain_victim("r1")
    worker._sync_cached(_cached(4, [[3]], PROMPT + [first], resumed=True))
    assert slot.replay_remaining == 8 and slot.valid_len == 12

    # 重放中再次抢占，空闲影子块为 0：放弃 retain、作废重放凭证。
    worker._retain_victim("r1")
    assert "r1" not in worker._shadow
    assert slot.replay_remaining == 0

    # 恢复：无快照 → 整体复位重算；分块 prefill 逐段真实执行。
    worker._sync_cached(
        _cached(0, [[0, 1, 2, 3]], PROMPT + [first], resumed=True))
    assert slot.valid_len == 0 and not slot.is_prefill_done
    assert worker.recomputed_tokens == 12
    token = None
    for scheduled in (4, 4, 4, 1):
        token, _ = worker._step("r1", 0, None, scheduled)
    assert token == baseline[1], "恢复后首个采样不是重算出的末行 token"
    token, _ = worker._step("r1", 0, None, 1)
    assert token == baseline[2]


def test_replay_preempted_with_shadow_keeps_replay(compiled_and_backend) -> None:
    """对照：重放中再抢占但影子充足——合法 retain 恢复链保持零重算。

    新快照盖住已落位前缀与未落位尾部，恢复后重放继续吃额度、末行采样
    与基线一致；不能把合法 retain 路径一并改成重算。
    """
    compiled, backend = compiled_and_backend
    baseline = _baseline(compiled, backend)

    worker = _worker()
    worker.compiled = compiled
    worker.hal = backend
    worker.kv_slot_tokens = compiled.kv_slot_tokens
    worker.retain = True
    worker._shadow_free = [5, 6, 7]
    worker._samplers["r1"] = RequestSampler(SamplingConfig.from_vllm(
        SamplingParams(max_tokens=2, temperature=0.0)))
    worker._prompt_ids["r1"] = list(PROMPT)
    worker._output_ids["r1"] = []

    worker.table.add_request("r1", PROMPT, block_ids=[0, 1, 2])
    slot = worker.table.get("r1")
    first = _prefill_range(compiled, backend, slot, 0, len(PROMPT))
    slot.is_prefill_done = True
    worker._output_ids["r1"] = [first]

    worker._retain_victim("r1")
    worker._sync_cached(_cached(4, [[3]], PROMPT + [first], resumed=True))
    assert slot.replay_remaining == 8

    # 重放中再次抢占：空闲影子块还有 1 个（够容纳 live 的 1 块），
    # retain 成功——旧影子未落位尾部拼进新快照。
    worker._shadow_free = [4]
    worker._retain_victim("r1")
    snapshot = worker._shadow["r1"]
    assert len(snapshot.blocks) == 3 and snapshot.valid_len == 12

    worker._sync_cached(
        _cached(0, [[0, 1, 2, 3]], PROMPT + [first], resumed=True))
    assert slot.valid_len == 12 and slot.is_prefill_done
    assert worker.recomputed_tokens == 0
    assert worker._shadow == {}, "影子块恢复后未回池"
    token = None
    for scheduled in (4, 4, 4, 1):
        token, _ = worker._step("r1", 0, None, scheduled)
    assert token == baseline[1]
    token, _ = worker._step("r1", 0, None, 1)
    assert token == baseline[2]
