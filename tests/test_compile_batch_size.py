"""G2-M1 编译侧：batch_size 是静态编译参数，B 以字面值进编译产物。

审计 S-P0-2（A 轴结构性恒 1）的编译器半边：图导出 [B,T]/[B,1]，掩码按 batch
广播；权重区不随 B 增长、激活区随 B 增长；B 与 prefill_seq_len 同待遇，
不引入新的动态符号。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).parent.parent))

from contracts.op_contract import PIMHardwareConfig
from graph.strategy import llama_strategies
from memory.mem_planner import HwBudget
from runtime.compile import compile_llama2

ALIGN = 64
RESERVE = 1 << 20


def _tiny_compiled(batch_size: int = 1, **kwargs):
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=4, vocab_size=128,
        max_position_embeddings=16,
    )).eval().half()
    hw = HwBudget(mram_bytes=1 << 28, align=ALIGN, sys_reserve_bytes=RESERVE)
    hardware = PIMHardwareConfig(
        num_dpus=4, num_tasklets=4, mram_bytes_per_dpu=hw.mram_bytes,
        wram_bytes_per_dpu=65536, dma_align=64)
    strategy = llama_strategies(
        4, num_heads=4, num_kv_heads=4, intermediate_size=128,
        vocab_size=128, num_layers=4)[0]
    return compile_llama2(
        model, strategy, prefill_seq_len=16, max_seq=16, hw=hw,
        hardware=hardware, num_request_slots=4, kv_slot_tokens=4,
        batch_size=batch_size, **kwargs)


def _placeholder_shapes(gm) -> dict:
    return {
        node.name: list(node.meta["val"].shape)
        for node in gm.graph.nodes
        if node.op == "placeholder" and node.name in (
            "input_ids", "causal_mask", "position_ids")
    }


def test_batch_size_one_keeps_legacy_shapes() -> None:
    """B=1 是缺省：导出形状与历史逐维一致（[1,T]、[1,1,1,1]）。"""
    compiled = _tiny_compiled(batch_size=1)
    assert _placeholder_shapes(compiled.prefill_gm) == {
        "input_ids": [1, 16],
        "causal_mask": [1, 1, 16, 16],
        "position_ids": [1, 16],
    }
    assert _placeholder_shapes(compiled.decode_gm) == {
        "input_ids": [1, 1],
        "causal_mask": [1, 1, 1, 1],
        "position_ids": [1, 1],
    }


def test_batch_four_enters_graph_as_literal() -> None:
    """B=4：prefill [4,T]/[4,1,T,T]/[4,T]，decode [4,1]，掩码按 batch 广播。"""
    compiled = _tiny_compiled(batch_size=4)
    assert _placeholder_shapes(compiled.prefill_gm) == {
        "input_ids": [4, 16],
        "causal_mask": [4, 1, 16, 16],
        "position_ids": [4, 16],
    }
    assert _placeholder_shapes(compiled.decode_gm) == {
        "input_ids": [4, 1],
        "causal_mask": [4, 1, 1, 1],
        "position_ids": [4, 1],
    }


def test_activation_region_grows_with_batch_weights_do_not() -> None:
    """B 进内存蓝图：权重区（kv_base 前的区段）不动，激活区随 B 增长。"""
    one = _tiny_compiled(batch_size=1)
    four = _tiny_compiled(batch_size=4)
    plan_one = one.mem_plans[0]
    plan_four = four.mem_plans[0]
    assert plan_four.kv_base == plan_one.kv_base
    assert plan_four.total > plan_one.total


def test_batch_above_pool_depth_rejected() -> None:
    """B 超过窗口池深直接报错：静默截断并发是我们刚删掉的假支持形态。"""
    with pytest.raises(ValueError, match="batch_size"):
        _tiny_compiled(batch_size=16, act_pool_slots=8)
