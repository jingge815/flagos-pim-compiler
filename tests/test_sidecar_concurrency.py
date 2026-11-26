"""G1 sidecar 并发契约写侧：v4 并发块数值只来自 CompiledModel。

审计 S-P0-1 的编译器半边：编译期按并发规划的内存蓝图必须随产物跨仓，
并发数值从 CompiledModel 提取，接口不接受调用方自报（杜绝抄写错位）。
"""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).parent.parent))

from contracts.op_contract import PIMHardwareConfig
from genesim_bridge.placement_export import (
    concurrency_payload,
    export_placement_to_genesim,
)
from graph.strategy import llama_strategies
from memory.mem_planner import HwBudget
from runtime.compile import compile_llama2
from tests.test_placement_export import annotated_tiny_llama, _write_fixture_ir

ALIGN = 64
RESERVE = 1 << 20


def _tiny_compiled(**kwargs):
    """微型 Llama 的真编译结果（并发真值来源），与 test_auto_capacity 同款。"""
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
        hardware=hardware, num_request_slots=4, kv_slot_tokens=4, **kwargs)


def test_concurrency_payload_comes_from_compiled_model() -> None:
    compiled = _tiny_compiled(act_pool_slots=8)
    payload = concurrency_payload(compiled)
    spec = next(iter(compiled.kv_specs.values()))
    assert payload == {
        "num_request_slots": compiled.num_request_slots,
        "num_parallel_slots": compiled.num_parallel_slots,
        "act_pool_slots": compiled.act_pool_slots,
        "kv_pool_slots": compiled.kv_pool_slots,
        "blocks_per_request": spec.blocks_per_request,
        "kv_slot_tokens": compiled.kv_slot_tokens,
        "max_seq": spec.max_seq,
    }
    assert payload["num_request_slots"] == 4
    assert payload["act_pool_slots"] == 8


def test_export_bumps_version_and_writes_block(annotated_tiny_llama, tmp_path) -> None:
    """给了 CompiledModel 就写 v4 + 并发块；落盘文件与返回值一致。"""
    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)
    sidecar = export_placement_to_genesim(
        annotated_tiny_llama, ir_path, tmp_path / "placed.ir",
        tmp_path / "sidecar.json",
        compiled=_tiny_compiled(act_pool_slots=8),
    )
    assert sidecar["version"] == 4
    assert sidecar["concurrency"]["num_request_slots"] == 4
    on_disk = json.loads((tmp_path / "sidecar.json").read_text())
    assert on_disk["version"] == 4
    assert on_disk["concurrency"] == sidecar["concurrency"]


def test_no_compiled_keeps_v3_compat(annotated_tiny_llama, tmp_path) -> None:
    """不给 CompiledModel 时停在 v3：存量调用方行为逐字节不变。"""
    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)
    sidecar = export_placement_to_genesim(
        annotated_tiny_llama, ir_path, tmp_path / "placed.ir",
        tmp_path / "sidecar.json")
    assert sidecar["version"] == 3
    assert "concurrency" not in sidecar


def test_payload_rejects_mismatched_kv_specs() -> None:
    """各 DPU 的 KV 包络不一致时不产出并发块（防错配产物静默外流）。"""
    compiled = _tiny_compiled(act_pool_slots=8)
    spec = next(iter(compiled.kv_specs.values()))
    edited = dict(compiled.kv_specs)
    edited[0] = replace(spec, max_seq=spec.max_seq + 4)
    with pytest.raises(ValueError, match="max_seq"):
        concurrency_payload(replace(compiled, kv_specs=edited))
