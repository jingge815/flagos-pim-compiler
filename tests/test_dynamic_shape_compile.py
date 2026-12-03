"""验证动态图编译：单张符号 T 的 prefill 图与 HF PyTorch 贪心逐 token 一致。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.hal_numpy import NumpyBackend, NumpyBackendConfig
from comm.plan import t_axes_from_exprs
from contracts.runtime_graph import ShapeExpr
from contracts.unified_ir import SHAPE_EXPR_META_KEY, VAL_META_KEY
from contracts.op_contract import PIMHardwareConfig
from graph.strategy import llama_strategies
from memory.mem_planner import HwBudget
from runtime.compile import (
    causal_mask_of,
    compile_llama2,
    load_weights,
)
from runtime.executor import RequestTable, step_request
from runtime.kernels import register_all

NUM_DPUS = 4
NUM_LAYERS = 4
MAX_SEQ = 16
NUM_SLOTS = 2
MAX_NEW_TOKENS = 3

MODEL_KWARGS = dict(
    hidden_size=64, intermediate_size=128, num_hidden_layers=NUM_LAYERS,
    num_attention_heads=4, num_key_value_heads=4, vocab_size=128,
)
STRATEGY_KWARGS = dict(
    num_heads=4, num_kv_heads=4, intermediate_size=128, vocab_size=128,
    num_layers=NUM_LAYERS,
)


def _compile(model):
    hw = HwBudget(mram_bytes=1 << 28, align=64, sys_reserve_bytes=1 << 20)
    hardware = PIMHardwareConfig(
        num_dpus=NUM_DPUS, num_tasklets=4, mram_bytes_per_dpu=hw.mram_bytes,
        wram_bytes_per_dpu=65536, dma_align=64,
    )
    strategy = llama_strategies(NUM_DPUS, **STRATEGY_KWARGS)[0]
    return compile_llama2(
        model, strategy, prefill_seq_len=MAX_SEQ,
        max_seq=MAX_SEQ, hw=hw, hardware=hardware,
        num_request_slots=NUM_SLOTS, kv_slot_tokens=MAX_SEQ,
    )


def _backend(compiled) -> NumpyBackend:
    backend = NumpyBackend(NumpyBackendConfig(
        num_dpus=NUM_DPUS, mram_bytes_per_dpu=compiled.hardware.mram_bytes_per_dpu,
        num_parallel_slots=compiled.num_parallel_slots,
    ))
    register_all(backend)
    load_weights(compiled, backend)
    return backend


def _run(compiled, backend, prompt: list[int]) -> list[int]:
    table = RequestTable(NUM_SLOTS, compiled.kv_pool_slots)
    slot = table.add_request("r", prompt, eos_id=-1)
    return [step_request(compiled, backend, slot, causal_mask_of)
            for _ in range(MAX_NEW_TOKENS)]


def _hf_tokens(model, prompt: list[int]) -> list[int]:
    """HF 贪心参照：禁用提前停止，保证与我们逐 token 对齐。"""
    ref = model.generate(
        input_ids=torch.tensor([prompt], dtype=torch.long),
        max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
        min_new_tokens=MAX_NEW_TOKENS,
        return_dict_in_generate=True, output_scores=True,
    )
    return ref.sequences[0].tolist()[len(prompt):]


@pytest.fixture(scope="module")
def small_model():
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(**MODEL_KWARGS)).eval().to(torch.float16)


@pytest.fixture(scope="module")
def compiled(small_model):
    compiled = _compile(small_model)
    return compiled, _backend(compiled)


def test_dynamic_compile_builds_window_template(compiled) -> None:
    compiled_model, _ = compiled
    assert compiled_model.prefill_window_template is not None
    assert compiled_model.decode_window_template is not None


def test_dynamic_export_concretizes_meta_and_keeps_exprs(compiled) -> None:
    """规划用的 val 形状全为整数；符号维留的是真正的 T 表达式。"""
    compiled_model, _ = compiled
    symbolic = 0
    dim_exprs = 0
    for node in compiled_model.prefill_gm.graph.nodes:
        val = node.meta.get(VAL_META_KEY)
        if not isinstance(val, torch.Tensor):
            continue
        assert all(isinstance(d, int) for d in val.shape), node.name
        exprs = node.meta.get(SHAPE_EXPR_META_KEY)
        if exprs is None:
            continue
        symbolic += 1
        assert len(exprs) == len(val.shape)
        for expr, dim in zip(exprs, val.shape):
            if expr is not None:
                assert expr.eval({"T": MAX_SEQ}) == dim
                dim_exprs += expr.kind == "dim"
    assert symbolic > 0, "动态导出应至少在一个节点上记录符号维"
    assert dim_exprs > 0, "符号维必须记成 dim(T)，不能退化成包络常量"


def test_dynamic_plan_carries_shape_exprs(compiled) -> None:
    compiled_model, _ = compiled
    carriers = [
        cmd for cmd in compiled_model.prefill.plan.commands
        if "out_shape_expr" in cmd.payload
    ]
    assert carriers, "动态计划的 launch 命令应携带形状表达式"
    dims = [entry for entries in
            (cmd.payload["out_shape_expr"] for cmd in carriers)
            for entry in entries if entry is not None and entry["kind"] == "dim"]
    assert dims, "至少一个输出维是 dim(T) 表达式"
    expr = ShapeExpr.from_dict(dims[0])
    assert expr.eval({"T": 5}) == 5


def test_dynamic_export_annotates_shape_list_args(compiled) -> None:
    """view/reshape 的形状列表记下符号元素，并能在运行期改成实际 T。"""
    from contracts.unified_ir import ARG_EXPR_META_KEY

    compiled_model, _ = compiled
    annotated = []
    for node in compiled_model.prefill_gm.graph.nodes:
        ann = node.meta.get(ARG_EXPR_META_KEY)
        if ann is None:
            continue
        for arg, entry in zip(node.args, ann):
            if isinstance(arg, list) and isinstance(entry, list):
                for literal, expr in zip(arg, entry):
                    if expr is not None:
                        assert expr.kind == "dim"
                        annotated.append((literal, expr.eval({"T": 5})))
    assert annotated, "动态导出的形状列表实参应带符号元素"
    assert any(literal != value for literal, value in annotated)


def test_arg_shape_exprs_align_with_payload_positions(compiled) -> None:
    """携带表达式的命令：表达式长度等于实参数，非张量位为 None。

    运行期绑定按下标把 arg_shape_exprs 配到 arg_shapes；两组列表若在
    构建期错位，绑定会把错误表达式的结果写进相邻实参的形状。
    """
    compiled_model, _ = compiled
    checked = 0
    for cmd in compiled_model.prefill.plan.commands:
        exprs = cmd.payload.get("arg_shape_exprs")
        if exprs is None:
            continue
        checked += 1
        kinds = cmd.payload["arg_kinds"]
        shapes = cmd.payload["arg_shapes"]
        assert len(exprs) == len(shapes) == len(kinds)
        for kind, entries in zip(kinds, exprs):
            assert kind == "tensor" or entries is None
    assert checked > 0, "动态计划应至少有一条携带实参表达式的命令"


@pytest.mark.parametrize("prompt_len", [1, 2, 3, 5, 8, 12, MAX_SEQ - MAX_NEW_TOKENS])
def test_dynamic_tokens_match_hf(prompt_len, small_model, compiled) -> None:
    """单张符号 T 图在任意 prompt 长度下与 HF 贪心逐 token 一致。"""
    compiled_model, backend = compiled
    prompt = [1 + i for i in range(prompt_len)]
    assert _run(compiled_model, backend, prompt) == _hf_tokens(small_model, prompt)


def test_dynamic_execution_goes_through_event_scheduler(compiled,
                                                        monkeypatch) -> None:
    """动态执行统一走事件调度器。"""
    import runtime.scheduler as scheduler_mod

    compiled_model, backend = compiled
    real = scheduler_mod.EventScheduler
    used = []

    def _record(*args, **kwargs):
        used.append(args[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(scheduler_mod, "EventScheduler", _record)
    tokens = _run(compiled_model, backend, [1 + i for i in range(5)])
    assert tokens, "动态执行应有 token 产出"
    assert used, "动态路径应经事件调度器"


def test_capture_shape_exprs_propagates_conversion_errors(monkeypatch) -> None:
    """符号转换异常必须直接抛出，不得静默退化成包络常量掩盖绑定失效。"""
    import runtime.compile as compile_mod
    from torch.export import Dim

    class Cat(torch.nn.Module):
        def forward(self, x, y):
            return torch.cat([x, y], dim=1)

    prog = torch.export.export(
        Cat().eval(), (torch.empty(8, 16), torch.empty(8, 8)), strict=True,
        dynamic_shapes=({"x": {1: Dim("T", min=1, max=32)},
                         "y": {1: Dim("T2", min=1, max=32)}}),
    )

    def _boom(raw, hint, dyn_symbol, dim_name):
        raise RuntimeError("conversion sentinel")

    monkeypatch.setattr(compile_mod, "_sympy_to_shape_expr", _boom)
    with pytest.raises(RuntimeError, match="conversion sentinel"):
        compile_mod.capture_shape_exprs(prog.module())


def test_dynamic_prompt_over_envelope_raises(compiled) -> None:
    """prompt 超过 T_max 包络直接抛带处置建议的 ValueError。"""
    from runtime.executor import check_prefill_length

    compiled_model, backend = compiled
    with pytest.raises(ValueError, match="超过 prefill 编译包络"):
        check_prefill_length(compiled_model, MAX_SEQ + 1)
    with pytest.raises(ValueError, match="超过 prefill 编译包络"):
        _run(compiled_model, backend, [1 + i for i in range(MAX_SEQ + 1)])


def test_dynamic_comm_entries_carry_t_axes(compiled) -> None:
    """动态 prefill 的通信条目按源节点表达式标出 T 轴。"""
    from comm.plan import build_comm_plan
    from runtime.compile import _shape_exprs_of

    compiled_model, _ = compiled
    entries = build_comm_plan(
        compiled_model.prefill_edges, _shape_exprs_of(compiled_model.prefill_gm))
    assert any(entry.t_axes for entry in entries), \
        "动态 prefill 应至少有一条通信条目依赖 T"
    for entry in entries:
        if entry.shape_exprs:
            assert len(entry.shape_exprs) == len(entry.shape)
            assert entry.t_axes == t_axes_from_exprs(
                entry.shape, entry.shape_exprs)


def test_prefill_output_stays_envelope(compiled) -> None:
    """d2h 输出条目按契约保持包络行数，本段 token 占前 length 行。"""
    compiled_model, backend = compiled
    slot = RequestTable(NUM_SLOTS, compiled_model.kv_pool_slots).add_request(
        "r", [1, 2, 3, 4, 5], eos_id=-1)
    from runtime.executor import prefill_chunk

    logits = prefill_chunk(compiled_model, backend, slot, [1, 2, 3, 4, 5], 0,
                           causal_mask_of)
    assert logits.shape == (1, MAX_SEQ, 128)
