"""多请求执行：B_max 内动态 decode 与静态 prefill 都和逐请求参考一致。

decode 按真实组宽绑定，计划只跑一次；prefill 仍按 B_max 包络补齐。分组跨
wave 边界按 B_max 切块，注意力保留逐行位置与 KV 历史，所有真实行逐 token
对拍，部分组另检查实际 B 绑定以确认没有影子 decode。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.hal_numpy import NumpyBackend, NumpyBackendConfig
from contracts.op_contract import PIMHardwareConfig
from graph.strategy import llama_strategies
from memory.mem_planner import HwBudget
from runtime.compile import causal_mask_of, compile_llama2, load_weights
from runtime.executor import (
    RequestTable, run_decode_loop, run_one_step, step_wave_batched,
)
from runtime.kernels import register_all

NUM_DPUS = 4
NUM_LAYERS = 4
PREFILL_SEQ_LEN = 16
MAX_SEQ = 16
NUM_SLOTS = 4
MAX_NEW_TOKENS = 3

MODEL_KWARGS = dict(
    hidden_size=64, intermediate_size=128, num_hidden_layers=NUM_LAYERS,
    num_attention_heads=4, num_key_value_heads=4, vocab_size=128,
)
STRATEGY_KWARGS = dict(
    num_heads=4, num_kv_heads=4, intermediate_size=128, vocab_size=128,
    num_layers=NUM_LAYERS,
)

PROMPTS_EQUAL = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]
# 行 2/3 更长：decode 阶段各行 pos 不同，考验逐行位置回退。
PROMPTS_MIXED = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12, 13, 14],
                 [15, 16, 17, 18, 19, 20]]


def _greedy(logits):
    return int(np.argmax(logits))


@pytest.fixture(scope="module")
def small_model():
    # 不要改全局梯度开关：会让后续 torch.export 导出不同的图。
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(**MODEL_KWARGS)).eval().to(torch.float16)


@pytest.fixture(scope="module")
def hw_and_hardware():
    hw = HwBudget(mram_bytes=1 << 28, align=64, sys_reserve_bytes=1 << 20)
    hardware = PIMHardwareConfig(
        num_dpus=NUM_DPUS, num_tasklets=4, mram_bytes_per_dpu=hw.mram_bytes,
        wram_bytes_per_dpu=65536, dma_align=64,
    )
    return hw, hardware


def _backend_with_weights(compiled, hardware) -> NumpyBackend:
    backend = NumpyBackend(NumpyBackendConfig(
        num_dpus=NUM_DPUS, mram_bytes_per_dpu=hardware.mram_bytes_per_dpu,
    ))
    register_all(backend)
    load_weights(compiled, backend)
    return backend


def _compile(model, hw, hardware, batch_size=NUM_SLOTS, **kwargs):
    strategy = llama_strategies(NUM_DPUS, **STRATEGY_KWARGS)[0]
    return compile_llama2(
        model, strategy, prefill_seq_len=PREFILL_SEQ_LEN,
        max_seq=MAX_SEQ, hw=hw, hardware=hardware,
        num_request_slots=NUM_SLOTS, kv_slot_tokens=4,
        act_pool_slots=NUM_SLOTS, batch_size=batch_size, **kwargs)


def _arm_table(compiled, prompts) -> RequestTable:
    """每个请求占一槽：第一次 run_one_step 整批（或逐请求）prefill。"""
    table = RequestTable(NUM_SLOTS, compiled.kv_pool_slots)
    for index, prompt in enumerate(prompts):
        table.add_request(f"req{index}", prompt, eos_id=-1)
    return table


def _free_all(table: RequestTable) -> None:
    for slot in table.active_slots():
        table.free_slot(slot.request_id)


def _spy_batched(calls: list):
    """包一层计数器：记录每次整批执行的 wave 宽度，其余行为原样透传。"""
    def spy(compiled, hal, wave, causal_mask_of, *, sample_fn=None):
        calls.append(len(wave))
        return step_wave_batched(compiled, hal, wave, causal_mask_of,
                                 sample_fn=sample_fn)
    return spy


def _run_batched_arm(compiled, backend, prompts, *, decode_steps, monkeypatch,
                     calls):
    """批量臂：整批 prefill + N 步 decode，返回逐请求 token 序列。"""
    monkeypatch.setattr("runtime.executor.step_wave_batched", _spy_batched(calls))
    table = _arm_table(compiled, prompts)
    for _ in range(1 + decode_steps):
        run_one_step(compiled, backend, table, causal_mask_of, sample_fn=_greedy)
    got = {slot.request_id: list(slot.generated) for slot in table.active_slots()}
    _free_all(table)
    return got


def _reference_tokens(model, hw_and_hardware, prompts, *, max_new_tokens):
    """参照臂：同一模型权重的 B=1 编译产物逐请求单跑（M=1 GEMM，逐字对照）。"""
    hw, hardware = hw_and_hardware
    single = _compile(model, hw, hardware, batch_size=1)
    backend = _backend_with_weights(single, hardware)
    refs = {}
    for index, prompt in enumerate(prompts):
        refs[f"req{index}"] = run_decode_loop(
            single, backend, prompt_ids=prompt,
            max_new_tokens=max_new_tokens, eos_id=-1,
            sample_fn=_greedy, causal_mask_of=causal_mask_of)
    return refs


def test_full_batch_wave_merged_and_token_identical(
        small_model, hw_and_hardware, monkeypatch):
    """主等式：等长 prompt 满批执行（prefill+decode 都批量），token 逐字一致。"""
    hw, hardware = hw_and_hardware
    compiled = _compile(small_model, hw, hardware)
    backend = _backend_with_weights(compiled, hardware)

    calls = []
    got = _run_batched_arm(compiled, backend, PROMPTS_EQUAL,
                           decode_steps=MAX_NEW_TOKENS - 1,
                           monkeypatch=monkeypatch, calls=calls)
    # 每一步（1 次 prefill + 2 次 decode）都走了整批合并，批宽 = batch_size。
    assert calls == [NUM_SLOTS] * MAX_NEW_TOKENS
    refs = _reference_tokens(small_model, hw_and_hardware, PROMPTS_EQUAL,
                             max_new_tokens=MAX_NEW_TOKENS)
    assert got == refs


def test_mixed_prompt_lengths_decode_rows_keep_own_positions(
        small_model, hw_and_hardware, monkeypatch):
    """不等长 prompt：prefill 按长度分组整批，decode 各行 pos 独立仍逐字一致。"""
    hw, hardware = hw_and_hardware
    compiled = _compile(small_model, hw, hardware)
    backend = _backend_with_weights(compiled, hardware)

    calls = []
    got = _run_batched_arm(compiled, backend, PROMPTS_MIXED,
                           decode_steps=MAX_NEW_TOKENS - 1,
                           monkeypatch=monkeypatch, calls=calls)
    # 每步（prefill 1 + decode 2）整波批量；prefill 步内按长度分两组执行。
    assert calls == [NUM_SLOTS] * MAX_NEW_TOKENS
    refs = _reference_tokens(small_model, hw_and_hardware, PROMPTS_MIXED,
                             max_new_tokens=MAX_NEW_TOKENS)
    assert got == refs


def test_partial_decode_wave_binds_real_rows_without_shadows(
        small_model, hw_and_hardware, monkeypatch):
    """B_max=4 只剩 3 个请求：decode 绑定 B=3，不复制影子行且 token 一致。"""
    hw, hardware = hw_and_hardware
    compiled = _compile(small_model, hw, hardware)
    backend = _backend_with_weights(compiled, hardware)

    table = _arm_table(compiled, PROMPTS_EQUAL)
    run_one_step(compiled, backend, table, causal_mask_of, sample_fn=_greedy)
    table.free_slot("req3")

    import runtime.executor as executor_mod

    calls = []
    bindings = []
    monkeypatch.setattr("runtime.executor.step_wave_batched", _spy_batched(calls))
    real_execute = executor_mod.execute_plan

    def spy_execute(plan, hal, **kwargs):
        if kwargs.get("batch_size") is not None:
            bindings.append((kwargs["batch_size"], kwargs["envelope_shapes"],
                             len(kwargs["values"]["input_ids"])))
        return real_execute(plan, hal, **kwargs)

    monkeypatch.setattr("runtime.executor.execute_plan", spy_execute)
    for _ in range(MAX_NEW_TOKENS - 1):
        run_one_step(compiled, backend, table, causal_mask_of, sample_fn=_greedy)
    assert calls == [3, 3]
    assert bindings == [(3, False, 3), (3, False, 3)]

    refs = _reference_tokens(small_model, hw_and_hardware, PROMPTS_EQUAL[:3],
                             max_new_tokens=MAX_NEW_TOKENS)
    got = {slot.request_id: list(slot.generated) for slot in table.active_slots()}
    assert got == refs
    _free_all(table)


def test_batch_size_one_never_merges(small_model, hw_and_hardware, monkeypatch):
    """B=1 编译产物：wave 再宽也不合并（旧图形状 [1,*]），token 与单跑一致。"""
    hw, hardware = hw_and_hardware
    compiled = _compile(small_model, hw, hardware, batch_size=1)
    backend = _backend_with_weights(compiled, hardware)

    calls = []
    got = _run_batched_arm(compiled, backend, PROMPTS_EQUAL[:2],
                           decode_steps=MAX_NEW_TOKENS - 1,
                           monkeypatch=monkeypatch, calls=calls)
    assert calls == []
    refs = _reference_tokens(small_model, hw_and_hardware, PROMPTS_EQUAL[:2],
                             max_new_tokens=MAX_NEW_TOKENS)
    assert got == refs


def test_batch_two_three_active_requests_chunk_by_batch(
        small_model, hw_and_hardware, monkeypatch):
    """B=2 而活跃请求 3 个：(phase,length) 组按 B 连续切块（2+1），token 一致。

    review round01 问题 2 的复现：默认波宽只受窗口池限制、组宽不受 B 切分
    时，3 行写进 [B=2,*] 绑定直接 IndexError。
    """
    hw, hardware = hw_and_hardware
    compiled = _compile(small_model, hw, hardware, batch_size=2)
    backend = _backend_with_weights(compiled, hardware)

    # 块表窗口下标全程落在声明并行窗口上限内（round02 问题 2 的正向断言）。
    import runtime.executor as executor_mod
    windows = []
    orig_write = executor_mod.write_block_table

    def spy_write(spec, hal, block_table, window_index=0):
        windows.append(window_index)
        return orig_write(spec, hal, block_table, window_index)

    monkeypatch.setattr(executor_mod, "write_block_table", spy_write)

    prompts = PROMPTS_EQUAL[:3]
    got = _run_batched_arm(compiled, backend, prompts,
                           decode_steps=MAX_NEW_TOKENS - 1,
                           monkeypatch=monkeypatch, calls=[])
    assert windows, "块表写入应被观测到"
    assert all(0 <= index < compiled.num_parallel_slots for index in windows)
    refs = _reference_tokens(small_model, hw_and_hardware, prompts,
                             max_new_tokens=MAX_NEW_TOKENS)
    assert got == refs


def test_step_wave_rejects_batch_beyond_declared_windows(
        small_model, hw_and_hardware):
    """蓝图声明窗口上限小于 B 时执行入口直接拒绝（手搓蓝图与外部 wave 同一防线）。

    编译期校验只覆盖 compile_llama2 产物；错配蓝图（或事后改字段的产物）在
    step_wave_batched 入口断言同一契约，影子补齐前就失败。
    """
    hw, hardware = hw_and_hardware
    compiled = _compile(small_model, hw, hardware, batch_size=2)
    compiled.num_parallel_slots = 1  # 模拟手搓蓝图的错配声明
    backend = _backend_with_weights(compiled, hardware)

    table = _arm_table(compiled, PROMPTS_EQUAL[:3])
    with pytest.raises(ValueError, match="num_parallel_slots"):
        run_one_step(compiled, backend, table, causal_mask_of,
                     sample_fn=_greedy, waves=[table.active_slots()])


def _record_groups(compiled, backend, table, *, steps):
    """替换 `_exec_group_batched` 记录真实物理分组（阶段、长度键、真实请求）。

    评审 round07 的复现手法：不改分组逻辑，只观测每次整批执行的组员。
    """
    import runtime.executor as executor_mod
    groups = []
    orig = executor_mod._exec_group_batched

    def spy(compiled_, hal, group, phase, length, causal_mask_of_, *,
            sample_fn=None):
        groups.append((phase, length, [slot.request_id for slot in group]))
        return orig(compiled_, hal, group, phase, length, causal_mask_of_,
                    sample_fn=sample_fn)

    executor_mod._exec_group_batched = spy
    try:
        for _ in range(steps):
            run_one_step(compiled, backend, table, causal_mask_of,
                         sample_fn=_greedy)
    finally:
        executor_mod._exec_group_batched = orig
    return groups


def test_decode_different_prompt_lengths_share_one_group(
        small_model, hw_and_hardware):
    """round07 问题 1：decode 的兼容键不含 prompt 长度（跨仓物理组契约）。

    旧实现把 len(prompt_ids) 放进 decode 分组键：B=2、prompt 长 4/6 的两请求
    每步拆成两个单行组、各补一个影子行（两次 B 包络前向）；GeneSim 对相同
    请求按 (op, decode, tq=1) 只有一个双成员事件，固定项与影子服务账随之
    失真。decode 行各带 position/KV 历史，prompt 长度本就不是兼容条件；
    prefill 仍按实际长度分组（整批绑定共享 num_tokens 与采样下标）。
    """
    hw, hardware = hw_and_hardware
    compiled = _compile(small_model, hw, hardware, batch_size=2)
    backend = _backend_with_weights(compiled, hardware)
    prompts = [[1, 2, 3, 4], [5, 6, 7, 8, 9, 10]]

    table = _arm_table(compiled, prompts)
    groups = _record_groups(compiled, backend, table, steps=MAX_NEW_TOKENS)
    prefill = [(phase, ids) for phase, _, ids in groups if phase == "prefill"]
    decode = [(phase, ids) for phase, _, ids in groups if phase == "decode"]
    # prefill 异长各成一组（各补 1 影子行）；decode 两行同组、无影子行。
    assert prefill == [("prefill", ["req0"]), ("prefill", ["req1"])]
    assert decode == [("decode", ["req0", "req1"])] * (MAX_NEW_TOKENS - 1)
    _free_all(table)

    refs = _reference_tokens(small_model, hw_and_hardware, prompts,
                             max_new_tokens=MAX_NEW_TOKENS)
    table2 = _arm_table(compiled, prompts)
    for _ in range(MAX_NEW_TOKENS):
        run_one_step(compiled, backend, table2, causal_mask_of,
                     sample_fn=_greedy)
    got = {slot.request_id: list(slot.generated)
           for slot in table2.active_slots()}
    assert got == refs
    _free_all(table2)


def test_prefill_same_length_merge_across_wave_boundaries(
        small_model, hw_and_hardware):
    """round07 问题 1：同长 prefill 行跨 FCFS wave 凑组。

    B=2、长度 4/6/4 的三请求：默认波宽以 B 为上限切成 [req0,req1]/[req2]，
    旧实现 wave 内分组把 req0/req2 隔开（三组各补影子）；GeneSim 从就绪堆
    按 tq 凑组得 [0,2]+[1]。契约：wave 只决定本步谁执行，行的物理编组跨
    wave 边界，与编译 B 切块后的组计划一致。
    """
    hw, hardware = hw_and_hardware
    compiled = _compile(small_model, hw, hardware, batch_size=2)
    backend = _backend_with_weights(compiled, hardware)
    prompts = [[1, 2, 3, 4], [5, 6, 7, 8, 9, 10], [9, 8, 7, 6]]

    table = _arm_table(compiled, prompts)
    groups = _record_groups(compiled, backend, table, steps=1)
    plan = [(phase, ids) for phase, _, ids in groups]
    # 长度 4 的 req0/req2 跨 wave 合成一个满组，长度 6 的 req1 单组补影子。
    assert plan == [("prefill", ["req0", "req2"]), ("prefill", ["req1"])]
    _free_all(table)

    table2 = _arm_table(compiled, prompts)
    for _ in range(MAX_NEW_TOKENS):
        run_one_step(compiled, backend, table2, causal_mask_of,
                     sample_fn=_greedy)
    got = {slot.request_id: list(slot.generated)
           for slot in table2.active_slots()}
    refs = _reference_tokens(small_model, hw_and_hardware, prompts,
                             max_new_tokens=MAX_NEW_TOKENS)
    assert got == refs
    _free_all(table2)


class _CountingHal:
    """只统计 submit 次数的透传 HAL：验证越界请求没提交任何计划。"""

    def __init__(self, hal):
        self._hal = hal
        self.submits = 0

    def submit(self, cmd, ctx=None):
        self.submits += 1
        return self._hal.submit(cmd, ctx=ctx)

    def __getattr__(self, name):
        return getattr(self._hal, name)


def test_overlength_prompt_rejected_before_any_side_effect(
        small_model, hw_and_hardware):
    """静态 B 的 prefill 包络预检先于 KV 分配/影子行/计划提交（round04 问题 3）。

    旧实现在 `_exec_group_batched` 里先 ensure 块、写块表，越界才在输入
    复制处炸出张量 RuntimeError，留下已分配的 KV 块；单请求路径早在分配
    前就抛包络 ValueError。这里断言两条路径同一错误、且静态 B 失败时
    块表、空闲块和提交计数完全不动。
    """
    hw, hardware = hw_and_hardware
    compiled = _compile(small_model, hw, hardware, batch_size=2)
    backend = _backend_with_weights(compiled, hardware)
    counting = _CountingHal(backend)

    overlength = list(range(1, PREFILL_SEQ_LEN + 2))  # 17 > 包络 16
    table = _arm_table(compiled, [overlength, [1, 2, 3, 4]])
    free_before = table.kv_slots_free()
    state_before = [(slot.valid_len, list(slot.blocks.block_ids),
                     list(slot.generated), slot.is_prefill_done)
                    for slot in table.active_slots()]
    with pytest.raises(ValueError, match="prefill 编译包络"):
        run_one_step(compiled, counting, table, causal_mask_of,
                     sample_fn=_greedy)
    assert counting.submits == 0, "越界请求不应提交任何计划"
    assert table.kv_slots_free() == free_before, "失败前不得占用 KV 块"
    assert [(slot.valid_len, list(slot.blocks.block_ids), list(slot.generated),
             slot.is_prefill_done)
            for slot in table.active_slots()] == state_before

    # 同一输入在单请求路径（B=1）报同一个包络错误：两条执行路径共用预检。
    single = _compile(small_model, hw, hardware, batch_size=1)
    single_backend = _backend_with_weights(single, hardware)
    single_table = _arm_table(single, [overlength])
    with pytest.raises(ValueError, match="prefill 编译包络"):
        run_one_step(single, single_backend, single_table, causal_mask_of,
                     sample_fn=_greedy)


def test_external_overwide_wave_chunked_by_batch(
        small_model, hw_and_hardware):
    """外部给 3 行宽的 wave 而 B=2：按 B 切块执行，每个真实请求恰好推进一步。"""
    hw, hardware = hw_and_hardware
    compiled = _compile(small_model, hw, hardware, batch_size=2)
    backend = _backend_with_weights(compiled, hardware)

    prompts = PROMPTS_EQUAL[:3]
    table = _arm_table(compiled, prompts)
    for _ in range(MAX_NEW_TOKENS):
        run_one_step(compiled, backend, table, causal_mask_of,
                     sample_fn=_greedy, waves=[table.active_slots()])
    got = {slot.request_id: list(slot.generated)
           for slot in table.active_slots()}
    refs = _reference_tokens(small_model, hw_and_hardware, prompts,
                             max_new_tokens=MAX_NEW_TOKENS)
    assert got == refs
    assert all(len(tokens) == MAX_NEW_TOKENS for tokens in got.values())
    _free_all(table)


def test_run_decode_loop_dynamic_batch_routes_through_batched_orchestration(
        small_model, hw_and_hardware):
    """B_max=2 的单请求循环经批量编排，prefill 包络与动态 decode 都对拍。"""
    hw, hardware = hw_and_hardware
    compiled = _compile(small_model, hw, hardware, batch_size=2)
    backend = _backend_with_weights(compiled, hardware)
    prompt = PROMPTS_EQUAL[0]

    got = run_decode_loop(compiled, backend, prompt_ids=prompt,
                          max_new_tokens=MAX_NEW_TOKENS, eos_id=-1,
                          sample_fn=_greedy, causal_mask_of=causal_mask_of)
    assert len(got) == MAX_NEW_TOKENS

    # 与 run_one_step 驱动的同一产物对照：prefill 有影子，decode 只有真实行。
    table = _arm_table(compiled, [prompt])
    for _ in range(MAX_NEW_TOKENS):
        run_one_step(compiled, backend, table, causal_mask_of,
                     sample_fn=_greedy)
    stepped = list(table.active_slots()[0].generated)
    _free_all(table)
    assert got == stepped

    # 与 B=1 参考产物逐 token 对拍。
    refs = _reference_tokens(small_model, hw_and_hardware, [prompt],
                             max_new_tokens=MAX_NEW_TOKENS)
    assert got == refs["req0"]


def test_single_request_entries_reject_static_batch_product(
        small_model, hw_and_hardware):
    """step_request/prefill_chunk 声明并校验仅适用于 B=1 编译产物。

    单请求绑定入口把 [1,T] 输入和窗口 0 块表送进 [B,*] 计划必然形状
    错配；与其让下游张量复制炸出难懂的错误，不如在入口明确拒绝（B>1
    一律走 run_one_step/step_wave_batched 的批量编排）。
    """
    hw, hardware = hw_and_hardware
    compiled = _compile(small_model, hw, hardware, batch_size=2)
    backend = _backend_with_weights(compiled, hardware)
    table = _arm_table(compiled, [PROMPTS_EQUAL[0]])
    slot = table.active_slots()[0]

    from runtime.executor import prefill_chunk, step_request
    with pytest.raises(ValueError, match="batch_size"):
        step_request(compiled, backend, slot, causal_mask_of,
                     sample_fn=_greedy)
    with pytest.raises(ValueError, match="batch_size"):
        prefill_chunk(compiled, backend, slot, slot.prompt_ids, 0,
                      causal_mask_of)
    _free_all(table)
