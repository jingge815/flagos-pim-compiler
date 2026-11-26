"""G2-M1 执行侧：满 batch 的 wave 整批执行，与逐请求单跑 token 级一致。

审计 S-P0-2（A 轴）的执行器半边：静态 B 图整批绑定、计划只跑一次（线性层
B×T 折进 M 维，权重只读一遍），注意力内核逐行回退；不满一个 batch 或行状态
不齐整的 wave 回逐请求路径。判据是主等式：合并执行与 `run_decode_loop`
逐请求单跑 token 逐字一致。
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


def test_partial_wave_padded_with_shadows(
        small_model, hw_and_hardware, monkeypatch):
    """batch=4 只剩 3 个活跃请求：影子行补齐整批执行，真实行 token 仍逐字一致。"""
    hw, hardware = hw_and_hardware
    compiled = _compile(small_model, hw, hardware)
    backend = _backend_with_weights(compiled, hardware)

    table = _arm_table(compiled, PROMPTS_EQUAL)
    run_one_step(compiled, backend, table, causal_mask_of, sample_fn=_greedy)
    table.free_slot("req3")

    calls = []
    monkeypatch.setattr("runtime.executor.step_wave_batched", _spy_batched(calls))
    for _ in range(MAX_NEW_TOKENS - 1):
        run_one_step(compiled, backend, table, causal_mask_of, sample_fn=_greedy)
    assert calls == [3, 3]  # 每步整批执行（3 真实行 + 1 影子补齐）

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
