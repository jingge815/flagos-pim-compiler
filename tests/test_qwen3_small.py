"""Qwen3 小配置用例：结构参数、分组查询注意力、逐头归一化、图层分块与通信。

小配置取 2 层、hidden 384、16 个查询头、4 个 KV 头、head_dim 32、中间宽 576、
词表 512，保留真实模型的全部结构特征：head_dim 是 2 的幂但不等于 hidden 除以
头数，KV 头数是查询头数的四分之一，带 q_norm 与 k_norm，输出头与词嵌入不共享。
"""

from __future__ import annotations

import copy
import inspect
import re
import sys
import threading
import time
import traceback
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.fx import Graph, GraphModule
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).parent.parent))

import contracts.compile_slots as compile_slots
import runtime.compile as runtime_compile
from backend.dpu_sdk import dpu_alloc
from backend.hal_numpy import NumpyBackend, NumpyBackendConfig
from comm.lowering import DmaEngine, all_gather, all_reduce, scatter
from comm.plan import build_comm_plan, dma_sequence, plan_cost
from contracts.graph_meta import DEVICE_DPU, DEVICE_HOST, DEVICE_META_KEY, REDISTRIBUTE_META_KEY, SPEC_META_KEY
from contracts.op_contract import DpuShard, OpCompileRequest, PIMHardwareConfig
from contracts.pim_tensor_spec import Placement
from genesim_bridge.ir_cost import analyze_ir
from graph.partition import partition_graph
from graph.spec_prop import RULE_TABLE, propagate_specs
from graph.strategy import llama_strategy
from memory.kv_layout import kv_bytes, kv_specs_from_strategy
from memory.mem_planner import HwBudget, plan_dpu, weight_bytes
from opcompiler_bridge.driver import compile_op
from runtime import kernels as kernels_mod
from runtime.compile import (
    causal_mask_of,
    compile_llama2,
    export_annotated_graph,
    load_weights,
    sdpa_layer_map,
    write_weight_shards,
)
from runtime.exec_plan_gen import build_execution_plan
from runtime.executor import DecodeState, execute_plan
from runtime.kernels import _KERNELS, register_all, reset_route_counts, route_counts, sdpa_kv_info

HIDDEN = 384
NUM_LAYERS = 2
NUM_Q_HEADS = 16
NUM_KV_HEADS = 4
HEAD_DIM = 32
INTERMEDIATE = 576
VOCAB = 512
SEQ_LEN = 16
DECODE_STEPS = 2
MAX_SEQ = 32
KV_DTYPE_BYTES = 2  # fp16
DMA_ALIGN = 64

_SMALL_QWEN3 = dict(
    hidden_size=HIDDEN, num_attention_heads=NUM_Q_HEADS, num_key_value_heads=NUM_KV_HEADS,
    head_dim=HEAD_DIM, intermediate_size=INTERMEDIATE, vocab_size=VOCAB,
    num_hidden_layers=NUM_LAYERS, max_position_embeddings=128, rms_norm_eps=1e-6,
    bos_token_id=1, eos_token_id=2, pad_token_id=0,
)

# 设计表 5 的三种策略：纯张量、混合、纯流水各一种。中间宽 576 的小配置张量并行最宽到 4。
STRATEGIES = {"tp4_pp1": (4, 1), "tp2_pp2": (2, 2), "tp1_pp2": (1, 2)}

# Qwen3-32B 的真实结构参数；层数单独给，2 层足够看清 decode 图的分块。
REAL_LAYERS = 2
_REAL_DIM = dict(
    vocab_size=151936, hidden_size=5120, intermediate_size=25600,
    num_attention_heads=64, num_key_value_heads=8, head_dim=128,
    max_position_embeddings=40960, rms_norm_eps=1e-6, rope_theta=1000000,
    bos_token_id=151643, eos_token_id=151645, pad_token_id=151643,
)

# 设计表 2 的 E6：8 个投影的输入宽、输出宽、尾部激活，以及是否行切。
_E6_PROJECTIONS = (
    ("q_proj", 5120, 8192, None, False),
    ("k_proj", 5120, 1024, None, False),
    ("v_proj", 5120, 1024, None, False),
    ("o_proj", 8192, 5120, None, True),
    ("gate_proj", 5120, 25600, "silu", False),
    ("up_proj", 5120, 25600, None, False),
    ("down_proj", 25600, 5120, None, True),
    ("lm_head", 5120, 151936, None, False),
)

# logits 对拍容差，与 tests/test_executor_llama2_7b.py 同标准。
MAX_DIFF = 0.2
MEAN_DIFF = 0.02

_HW = HwBudget(mram_bytes=4 * 2**30, align=64, sys_reserve_bytes=64 * 2**20)


# 编译入口：调用它们的用例会做图编译，峰值内存见设计表 5，必须落在同策略的分组里。
_COMPILE_ENTRIES = ("_run", "_compile", "_compile_real")


def _group(name: str):
    """同策略的用例落在同一台 worker，共用模块级的编译结果。"""
    return pytest.mark.xdist_group(f"qwen3-small-{name}")


def _compile_reaching_functions() -> set:
    """本模块里会走到编译入口的函数：直接调用，或经别的函数间接调用。"""
    module = sys.modules[__name__]
    sources = {
        name: inspect.getsource(obj) for name, obj in vars(module).items()
        if inspect.isfunction(obj) and obj.__module__ == __name__
    }
    reaching = set(_COMPILE_ENTRIES)
    while True:
        grown = {
            name for name, source in sources.items() if name not in reaching and any(
                re.search(rf"(?<![A-Za-z0-9_]){entry}\(", source) for entry in reaching)
        }
        if not grown:
            return reaching
        reaching |= grown


def _strategy_params():
    return [pytest.param(*tp_pp, id=name, marks=_group(name)) for name, tp_pp in STRATEGIES.items()]


def _hardware(num_dpus: int) -> PIMHardwareConfig:
    return PIMHardwareConfig(
        num_dpus=num_dpus, num_tasklets=4, mram_bytes_per_dpu=_HW.mram_bytes,
        wram_bytes_per_dpu=65536, dma_align=DMA_ALIGN,
    )


def _strategy(tp: int, pp: int):
    return llama_strategy(
        tp * pp, num_stages=pp, num_heads=NUM_Q_HEADS, num_kv_heads=NUM_KV_HEADS,
        intermediate_size=INTERMEDIATE, vocab_size=VOCAB, num_layers=NUM_LAYERS,
    )


def _compile(model, strategy):
    return compile_llama2(
        model, strategy, prefill_seq_len=SEQ_LEN, max_seq=MAX_SEQ, hw=_HW,
        hardware=_hardware(strategy.num_dpus), kv_dtype_bytes=KV_DTYPE_BYTES,
    )


def _save_random_model(config, cls, directory: Path, *, dtype=torch.float16) -> None:
    """按固定种子 0 生成随机权重并存盘；权重精度跟随给定的 dtype。"""
    torch.manual_seed(0)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        model = cls(config).eval()
    finally:
        torch.set_default_dtype(previous)
    model.save_pretrained(directory)


def _weight_node(gm, pattern: str):
    (node,) = [n for n in gm.graph.nodes if n.op == "get_attr" and pattern in str(n.target)]
    return node


def _resident_tensor(gm, target: str) -> np.ndarray:
    """按 get_attr 的目标路径从导出图上取常驻张量，参数与缓冲区都覆盖。"""
    obj = gm
    for part in target.split("."):
        obj = getattr(obj, part)
    return obj.detach().numpy()


def _prompt_ids() -> torch.Tensor:
    """输入的 token 编号用固定种子生成，与参考实现共用同一份。"""
    generator = torch.Generator().manual_seed(0)
    return torch.randint(1, 500, (1, SEQ_LEN), generator=generator)


def _torch_reference(model, prompt: list[int], tokens: list[int]):
    """单卡 PyTorch 参考：prefill 全部位置的 logits，以及喂同一个 token 序列的各步 decode logits。"""
    ids = torch.tensor([prompt], dtype=torch.long)
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
        past = out.past_key_values
        prefill = out.logits[0].float().numpy()
        step_logits = []
        for token in tokens:
            out = model(input_ids=torch.tensor([[token]]), past_key_values=past, use_cache=True)
            past = out.past_key_values
            step_logits.append(out.logits[0, -1].float().numpy())
        greedy = model.generate(
            input_ids=ids, max_new_tokens=DECODE_STEPS, do_sample=False,
        )[0, SEQ_LEN:].tolist()
    return prefill, step_logits, greedy


def _execute(model, compiled, backend, prompt: torch.Tensor):
    """跑 prefill 与 DECODE_STEPS 步贪心解码，返回 prefill logits、各步 logits 与生成的 token。"""
    compiled.state.valid_len = 0
    events = execute_plan(
        compiled.prefill.plan, backend,
        values={"input_ids": prompt, "causal_mask": causal_mask_of(SEQ_LEN),
                "position_ids": torch.arange(SEQ_LEN, dtype=torch.long).unsqueeze(0)},
        pos=compiled.state.valid_len,
    )
    prefill_logits = np.asarray(backend.wait(events[compiled.prefill.output_cmd_id]))
    compiled.state.valid_len = SEQ_LEN
    step_logits, generated = [], []
    logits = prefill_logits[0, -1]
    for _ in range(DECODE_STEPS):
        token = int(np.argmax(logits))
        generated.append(token)
        events = execute_plan(
            compiled.decode.plan, backend,
            values={"input_ids": torch.tensor([[token]]), "causal_mask": causal_mask_of(1),
                    "position_ids": torch.tensor([[compiled.state.valid_len]])},
            pos=compiled.state.valid_len,
        )
        logits = np.asarray(backend.wait(events[compiled.decode.output_cmd_id]))[0, -1]
        compiled.state.valid_len += 1
        step_logits.append(logits)
    return prefill_logits, step_logits, generated


@dataclass
class _Run:
    """一次编译并执行的结果，按策略缓存给同组用例共用。"""

    compiled: object
    backend: NumpyBackend
    prefill_logits: np.ndarray     # [1, SEQ_LEN, VOCAB]
    step_logits: list[np.ndarray]  # 每步 decode 的 [VOCAB]
    generated: list[int]
    ref_prefill: np.ndarray
    ref_steps: list[np.ndarray]
    ref_generated: list[int]
    fallback: dict


def _run(model, cache, tp: int, pp: int, *, variant: str = "") -> _Run:
    key = (tp, pp, variant)
    if key not in cache:
        compiled = _compile(model, _strategy(tp, pp))
        backend = NumpyBackend(NumpyBackendConfig(
            num_dpus=compiled.strategy.num_dpus, mram_bytes_per_dpu=_HW.mram_bytes))
        register_all(backend)
        load_weights(compiled, backend)
        prompt = _prompt_ids()
        reset_route_counts()
        prefill_logits, step_logits, generated = _execute(model, compiled, backend, prompt)
        ref_prefill, ref_steps, ref_generated = _torch_reference(model, prompt[0].tolist(), generated)
        cache[key] = _Run(
            compiled=compiled, backend=backend, prefill_logits=prefill_logits,
            step_logits=step_logits, generated=generated, ref_prefill=ref_prefill,
            ref_steps=ref_steps, ref_generated=ref_generated,
            fallback={k: v for k, v in route_counts().items() if k[1] == "fallback"},
        )
    return cache[key]


def _assert_regions_disjoint(compiled) -> None:
    """权重区、KV 区、激活区地址无重叠且不超预算，判法同 tests/test_mem_planner_llama2_7b.py。"""
    for dpu_id, plan in compiled.mem_plans.items():
        assert max(plan.weight.values(), default=0) < plan.kv_base
        assert plan.kv_base + compiled.kv_specs[dpu_id].kv_allocated_bytes == plan.act_base
        assert plan.act_base <= plan.total
        for offsets in (plan.act_prefill, plan.act_decode):
            for off in offsets.values():
                assert plan.act_base <= off < plan.total or not offsets
        assert plan.total + plan.kernel_mram_bytes <= _HW.mram_bytes - _HW.sys_reserve_bytes


def _prefill_comm_plan(model, strategy):
    """导出 prefill 图并做切分传播，返回图、重分布边与通信计划表。"""
    gm = export_annotated_graph(
        model, SEQ_LEN, torch.arange(SEQ_LEN, dtype=torch.long).unsqueeze(0))
    edges = propagate_specs(gm, strategy)
    return gm, edges, {e.edge_id: e for e in build_comm_plan(edges)}


def _all_reduce_entry(gm, edges, entries, pattern: str):
    """某权重（如 layers.0.mlp.down_proj.weight）行切 linear 后的 all_reduce 条目。"""
    (linear,) = _weight_node(gm, pattern).users
    (edge,) = [e for e in edges if e.type == "all_reduce" and e.src == linear.name]
    return entries[edge.edge_id]


@pytest.fixture(scope="module")
def small_model(tmp_path_factory):
    """合成小 Qwen3：梯度关闭，经 save_pretrained → load_causal_lm 装载，与真模型同一条装载路径。"""
    torch.set_grad_enabled(False)
    directory = tmp_path_factory.mktemp("qwen3-small")
    _save_random_model(Qwen3Config(**_SMALL_QWEN3), Qwen3ForCausalLM, directory)
    from runtime.compile import load_causal_lm

    return load_causal_lm(directory)


@pytest.fixture(scope="module")
def real_dim_model():
    """2 层真实维度的零权重 fp16 模型：先在 meta 设备上建骨架，再落到全零的内存。"""
    torch.set_grad_enabled(False)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float16)
    try:
        with torch.device("meta"):
            model = Qwen3ForCausalLM(Qwen3Config(num_hidden_layers=REAL_LAYERS, **_REAL_DIM))
    finally:
        torch.set_default_dtype(previous)
    model.to_empty(device="cpu")
    with torch.no_grad():
        for tensor in (*model.parameters(), *model.buffers()):
            tensor.zero_()
    assert all(p.dtype == torch.float16 for p in model.parameters())
    return model.eval()


@pytest.fixture(scope="module")
def run_cache():
    return {}


def test_loader_picks_class_from_architectures(tmp_path) -> None:
    """`load_causal_lm` 按 config.json 的 architectures 选模型类，并按 fp16 装载。"""
    from runtime.compile import load_causal_lm

    qwen3_dir, llama_dir, bf16_dir = (tmp_path / name for name in ("qwen3", "llama", "qwen3-bf16"))
    _save_random_model(Qwen3Config(**_SMALL_QWEN3), Qwen3ForCausalLM, qwen3_dir)
    _save_random_model(
        LlamaConfig(hidden_size=256, num_attention_heads=8, num_key_value_heads=2,
                    intermediate_size=512, num_hidden_layers=2, vocab_size=VOCAB,
                    max_position_embeddings=128, bos_token_id=1, eos_token_id=2,
                    pad_token_id=0),
        LlamaForCausalLM, llama_dir,
    )
    # 真权重是 bf16，numpy 没有 bf16，装载时转成 fp16（设计 E1）。
    _save_random_model(Qwen3Config(**_SMALL_QWEN3), Qwen3ForCausalLM, bf16_dir,
                       dtype=torch.bfloat16)

    qwen3 = load_causal_lm(qwen3_dir)
    llama = load_causal_lm(llama_dir)
    bf16 = load_causal_lm(bf16_dir)

    assert type(qwen3) is Qwen3ForCausalLM
    assert type(llama) is LlamaForCausalLM
    assert type(bf16) is Qwen3ForCausalLM
    for model in (qwen3, llama, bf16):
        assert not model.training
        dtypes = sorted({str(p.dtype) for p in model.parameters()})
        assert all(p.dtype == torch.float16 for p in model.parameters()), (
            f"{type(model).__name__} 的参数 dtype 是 {dtypes}")


def test_head_dim_of_reads_config(small_model, monkeypatch) -> None:
    """head_dim 一律读 config：小 Qwen3 是 32；去掉字段才回退到 hidden 除以头数的 24。"""
    from contracts.compile_slots import CompileSlots, head_dim_of

    config = small_model.config
    assert config.hidden_size // config.num_attention_heads == 24
    assert head_dim_of(config) == HEAD_DIM
    assert CompileSlots.from_config(config).head_dim == HEAD_DIM

    no_field = copy.copy(config)
    del no_field.head_dim
    null_field = copy.copy(config)
    null_field.head_dim = None  # Llama-2-7b-hf 的 config.json 把这个字段写成 null
    for fallback in (no_field, null_field):
        assert head_dim_of(fallback) == 24
        assert CompileSlots.from_config(fallback).head_dim == 24


def test_compile_slots_separates_query_and_kv_heads(small_model) -> None:
    from contracts.compile_slots import CompileSlots, DEFAULT_SLOTS
    from gml_bridge.ceva import shard_ceva_spec
    from gml_bridge.from_fx import _slot_dims

    config = copy.copy(small_model.config)
    config.num_attention_heads = 64
    config.num_key_value_heads = 8
    config.head_dim = 128
    slots = CompileSlots.from_config(config, max_seq=1024)
    assert slots.heads == 64
    assert slots.kv_heads == 8
    assert slots.kv_cache_elems == 1_048_576
    assert slots.kv_index_elems == 24
    assert slots.kv_new_elems == 1_024
    assert _slot_dims("KV_Cache_DMA", None, slots, None, rewrite=True) == \
        "1x8x1024x128"

    spec = shard_ceva_spec(
        "decode", 0, "attn", core_id=0, slots=slots)
    bindings = {binding.name: binding for binding in spec.io}
    assert bindings["nprm_0_i1"].shape == (1, 8, 1024, 128)
    assert bindings["nprm_0_i4"].shape == (3, 1, 8, 1)
    outputs = {binding.label: binding for binding in spec.io}
    assert outputs["key_cache_out"].shape == (1, 8, 1024, 128)
    assert outputs["value_cache_out"].shape == (1, 8, 1024, 128)

    assert DEFAULT_SLOTS.kv_heads == DEFAULT_SLOTS.heads
    no_kv_field = copy.copy(config)
    del no_kv_field.num_key_value_heads
    assert CompileSlots.from_config(no_kv_field).kv_heads == 64


@_group("tp4_pp1")
def test_compile_reports_config_widths(small_model, run_cache) -> None:
    """tp4_pp1 编译：宽度取自 config，每个张量节点有规格，每台 DPU 的三区无重叠。"""
    run = _run(small_model, run_cache, *STRATEGIES["tp4_pp1"])
    compiled = run.compiled

    q_proj = _weight_node(compiled.prefill_gm, "layers.0.self_attn.q_proj.weight")
    k_proj = _weight_node(compiled.prefill_gm, "layers.0.self_attn.k_proj.weight")
    assert tuple(q_proj.meta["val"].shape) == (512, 384)
    assert tuple(k_proj.meta["val"].shape) == (128, 384)

    spec0 = compiled.kv_specs[0]
    assert spec0.head_dim == HEAD_DIM
    assert spec0.q_heads_by_kv[0] == [0, 1, 2, 3]
    assert spec0.kv_heads == [0]  # 张量并行宽 4：每台一个 KV 头

    # 每 token 的 KV 字节等于手推值：每个 KV 头每层每 token 的 K、V 各 32×2 字节，
    # 共 128 字节；tp4_pp1 下每台每段 2 层、1 个 KV 头，共 256 字节。
    kv_per_token = kv_bytes(spec0) // spec0.max_seq
    assert kv_per_token // NUM_LAYERS == 2 * HEAD_DIM * KV_DTYPE_BYTES == 128
    assert kv_per_token == 256
    assert spec0.kv_allocated_bytes >= kv_bytes(spec0)  # 对齐填充只会多占
    # 反向对照：元素宽度换成 4 字节，这个数随之翻倍。
    assert kv_bytes(replace(spec0, dtype_bytes=4)) // spec0.max_seq == 2 * kv_per_token

    for gm in (compiled.prefill_gm, compiled.decode_gm):
        missing = [n.name for n in gm.graph.nodes
                   if n.meta.get("val") is not None and n.meta.get(SPEC_META_KEY) is None]
        assert not missing, f"这些张量节点没有切分规格：{missing}"
    _assert_regions_disjoint(compiled)


def test_every_device_op_has_rule_and_kernel(small_model) -> None:
    """设备算子都有切分规则与内核；留主机的 aten 算子只有脚手架与分组查询的 expand。"""
    scaffold = {"aten._assert_tensor_metadata.default", "aten.arange.start", "aten.arange.default"}
    graphs = (
        (SEQ_LEN, torch.arange(SEQ_LEN, dtype=torch.long).unsqueeze(0)),
        (1, torch.zeros(1, 1, dtype=torch.long)),
    )
    for seq_len, position_ids in graphs:
        gm = export_annotated_graph(small_model, seq_len, position_ids)
        nodes = list(gm.graph.nodes)
        device_targets = {
            n.target for n in nodes
            if n.op == "call_function" and n.meta[DEVICE_META_KEY] == DEVICE_DPU
        }
        assert device_targets, "这张图上应当有设备侧算子"
        assert not device_targets - set(RULE_TABLE), (
            f"seq={seq_len} 这些算子被判为设备侧但没有切分规则："
            f"{sorted(str(t) for t in device_targets - set(RULE_TABLE))}")
        assert not [t for t in device_targets if str(t) not in _KERNELS], (
            f"seq={seq_len} 这些算子被判为设备侧但没有内核："
            f"{sorted(str(t) for t in device_targets if str(t) not in _KERNELS)}")

        host_aten = {
            str(n.target) for n in nodes
            if n.op == "call_function" and n.meta[DEVICE_META_KEY] == DEVICE_HOST
            and str(n.target).startswith("aten.")
        }
        allowed = scaffold | {"aten.expand.default"}
        assert host_aten <= allowed, (
            f"seq={seq_len} 这些 aten 算子留在了主机，超出脚手架加 expand：{sorted(host_aten - allowed)}")
        expands = [n for n in nodes if n.target is torch.ops.aten.expand.default]
        # 分组查询把 KV 头广播到查询头：每层 k、v 各一次，形状是五维。
        assert len([n for n in expands if n.meta["val"].ndim == 5]) == 2 * NUM_LAYERS


@pytest.mark.parametrize("tp, pp", _strategy_params())
def test_gqa_logits_and_greedy_match_torch(small_model, run_cache, tp, pp) -> None:
    """三种切分下 prefill 与贪心解码的 logits 都与单卡 PyTorch 对齐，退回计数为空。"""
    run = _run(small_model, run_cache, tp, pp)
    strategy = run.compiled.strategy

    diff = np.abs(run.prefill_logits.astype(np.float32) - run.ref_prefill)
    print(f"\n[{strategy.name}] prefill 最大偏差 {diff.max():.4f}，平均偏差 {diff.mean():.5f}")
    assert diff.max() < MAX_DIFF, f"{strategy.name} prefill 最大偏差 {diff.max():.4f}"
    assert diff.mean() < MEAN_DIFF, f"{strategy.name} prefill 平均偏差 {diff.mean():.5f}"
    for step, (ours, theirs) in enumerate(zip(run.step_logits, run.ref_steps)):
        step_diff = np.abs(ours - theirs)
        assert step_diff.max() < MAX_DIFF, f"{strategy.name} decode 第 {step} 步最大偏差 {step_diff.max():.4f}"
        assert step_diff.mean() < MEAN_DIFF, f"{strategy.name} decode 第 {step} 步平均偏差 {step_diff.mean():.5f}"
    assert len(run.step_logits) == DECODE_STEPS

    assert run.generated == run.ref_generated, (
        f"{strategy.name} 贪心 token 与 model.generate 不一致：{run.generated} vs {run.ref_generated}")
    assert run.fallback == {}, f"{strategy.name} 有内核退回 numpy：{run.fallback}"


@_group("tp2_pp2")
def test_per_head_norm_weights_replicated(small_model, run_cache) -> None:
    """tp2_pp2 编译：q_norm 权重按 replicate 落在所在段的每台 DPU 上，各 64 字节。"""
    run = _run(small_model, run_cache, *STRATEGIES["tp2_pp2"])
    compiled = run.compiled
    strategy = compiled.strategy
    for layer in range(NUM_LAYERS):
        stage = list(strategy.dpus_of_layer(layer, NUM_LAYERS))
        for name in ("q_norm", "k_norm"):
            node = _weight_node(compiled.prefill_gm, f"layers.{layer}.self_attn.{name}.weight")
            spec = node.meta[SPEC_META_KEY]
            assert strategy.match(node.target) == "replicate", node.target
            assert spec.device == DEVICE_DPU
            assert spec.placement == Placement("Replicate"), f"{node.target} 的布局是 {spec.placement}"
            assert sorted(spec.shard_map) == sorted(stage)
            weight = _resident_tensor(compiled.prefill_gm, node.target)
            for dpu_id, detail in spec.shard_map.items():
                assert weight_bytes(detail, spec) == HEAD_DIM * KV_DTYPE_BYTES
                offset = compiled.mem_plans[dpu_id].weight[node.target]
                on_device = run.backend.read_local(dpu_id, offset, (HEAD_DIM,), np.float16)
                assert np.array_equal(on_device, weight), f"dpu{dpu_id} 上的 {node.target} 与原权重不一致"
            for dpu_id in strategy.dpu_ids:
                if dpu_id not in stage:
                    assert node.target not in compiled.mem_plans[dpu_id].weight

    # 反向对照：规则给 q_norm 配 replicate 却被 linear 消费时必须报错，不能当成行切权重切开。
    root = torch.nn.Module()
    root.model = torch.nn.Module()
    layers = torch.nn.Module()
    layer = torch.nn.Module()
    layer.self_attn = torch.nn.Module()
    layer.self_attn.q_norm = torch.nn.Module()
    layer.self_attn.q_norm.register_buffer("weight", torch.empty(HEAD_DIM))
    layers.add_module("0", layer)
    root.model.layers = layers
    graph = Graph()
    x = graph.placeholder("x")
    w = graph.get_attr("model.layers.0.self_attn.q_norm.weight")
    y = graph.call_function(torch.ops.aten.linear.default, (x, w))
    graph.output(y)
    gm = GraphModule(root, graph)
    x.meta["val"] = torch.empty(1, HEAD_DIM)
    w.meta["val"] = layer.self_attn.q_norm.weight
    y.meta["val"] = torch.empty(1, HEAD_DIM)
    partition_graph(gm)
    # 这张图只有 1 层，策略也只能分 1 段。
    with pytest.raises(ValueError, match="replicate"):
        propagate_specs(gm, _strategy(2, 1))


@pytest.mark.parametrize(
    "kind, wrong_head_dim",
    [
        pytest.param("small", HIDDEN // NUM_Q_HEADS,
                     id="small-config", marks=_group("tp4_pp1")),
        pytest.param("real", _REAL_DIM["hidden_size"] // _REAL_DIM["num_attention_heads"],
                     id="real-dimensions", marks=_group("real-dim")),
    ],
)
def test_wrong_head_dim_is_rejected(monkeypatch, request, kind, wrong_head_dim) -> None:
    """反向对照：把 head_dim 按 hidden 除以头数取值后，编译必须报“未对齐 head_dim”。"""
    is_small = kind == "small"
    model = request.getfixturevalue("small_model" if is_small else "real_dim_model")
    calls = []

    def hidden_over_heads(config):
        calls.append(1)
        return config.hidden_size // config.num_attention_heads

    monkeypatch.setattr(compile_slots, "head_dim_of", hidden_over_heads)
    if hasattr(runtime_compile, "head_dim_of"):
        # 按名导入时，compile_llama2 查的是 runtime.compile 里的这个名字。
        monkeypatch.setattr(runtime_compile, "head_dim_of", hidden_over_heads)

    with pytest.raises(ValueError) as exc_info:
        if is_small:
            _compile(model, _strategy(*STRATEGIES["tp4_pp1"]))
        else:
            _compile_real(model)

    message = str(exc_info.value)
    print(f"\n[{kind}] 注入错误的 head_dim 后编译报错：{message}")
    assert calls, "compile_llama2 没有经过 head_dim_of 取 head_dim"
    assert f"未对齐 head_dim={wrong_head_dim}" in message
    frame = traceback.extract_tb(exc_info.tb)[-1]
    assert frame.name == "kv_specs_from_placement", frame
    assert frame.filename.endswith("memory/kv_layout.py"), frame.filename


def _real_strategy():
    return llama_strategy(
        1, num_stages=1, num_heads=_REAL_DIM["num_attention_heads"],
        num_kv_heads=_REAL_DIM["num_key_value_heads"],
        intermediate_size=_REAL_DIM["intermediate_size"], vocab_size=_REAL_DIM["vocab_size"],
        num_layers=REAL_LAYERS,
    )


_REAL_HW = HwBudget(mram_bytes=8_000_000_000, align=64, sys_reserve_bytes=0)


def _compile_real(model):
    """真实维度模型在 tp1_pp1 下编译，预算同设计表 3 的 8 GB。"""
    hardware = PIMHardwareConfig(
        num_dpus=1, num_tasklets=4, mram_bytes_per_dpu=_REAL_HW.mram_bytes,
        wram_bytes_per_dpu=65536, dma_align=DMA_ALIGN,
    )
    return compile_llama2(
        model, _real_strategy(), prefill_seq_len=SEQ_LEN, max_seq=MAX_SEQ, hw=_REAL_HW,
        hardware=hardware, kv_dtype_bytes=KV_DTYPE_BYTES,
    )


@_group("tp1_pp2")
def test_removing_q_norm_changes_logits(small_model, run_cache) -> None:
    """反向对照：把各层 q_norm 换成恒等后，logits 与原模型的偏差必须超过 0.2。"""
    without_q_norm = copy.deepcopy(small_model)
    for layer in without_q_norm.model.layers:
        layer.self_attn.q_norm = torch.nn.Identity()
    baseline = _run(small_model, run_cache, *STRATEGIES["tp1_pp2"])
    variant = _run(without_q_norm, run_cache, *STRATEGIES["tp1_pp2"], variant="no-qnorm")

    # 被改过的模型在功能仿真上仍与它自己的参考一致，偏差只来自去掉的 q_norm。
    own = np.abs(variant.prefill_logits.astype(np.float32) - variant.ref_prefill)
    assert own.max() < MAX_DIFF, f"去掉 q_norm 的模型与自己的 PyTorch 参考偏差 {own.max():.4f}"
    gap = np.abs(variant.prefill_logits.astype(np.float32) - baseline.ref_prefill).max()
    print(f"\n去掉 q_norm 后 prefill logits 与原模型的最大偏差 {gap:.4f}")
    assert gap > MAX_DIFF, f"去掉 q_norm 只让 logits 变了 {gap:.4f}，用例分辨不出 q_norm"


@pytest.mark.parametrize("tp, pp", _strategy_params())
def test_weight_shards_reassemble(small_model, run_cache, tp, pp) -> None:
    """沿切分维把各 DPU 上的权重分片拼回去，等于原权重。"""
    run = _run(small_model, run_cache, tp, pp)
    compiled = run.compiled
    reassembled = {}

    for node in compiled.prefill_gm.graph.nodes:
        if node.op != "get_attr" or node.meta.get("val") is None:
            continue  # 非张量的图属性（子模块引用）没有规格
        spec = node.meta[SPEC_META_KEY]
        if spec.device != DEVICE_DPU:
            continue
        weight = _resident_tensor(compiled.prefill_gm, node.target)
        shards = {}
        for dpu_id, detail in spec.shard_map.items():
            offset = compiled.mem_plans[dpu_id].weight[node.target]
            local = run.backend.read_local(dpu_id, offset, tuple(detail.local_shape), np.dtype(spec.dtype))
            shards[dpu_id] = local
        if spec.placement.kind == "Shard":
            dim = spec.placement.dim
            order = sorted(shards, key=lambda d: spec.shard_map[d].start_idx)
            starts = [spec.shard_map[d].start_idx for d in order]
            ends = [spec.shard_map[d].end_idx for d in order]
            assert starts[0] == 0 and ends[-1] == weight.shape[dim]
            assert all(end == start for end, start in zip(ends[:-1], starts[1:])), f"{node.target} 的分片没有首尾相接"
            merged = np.concatenate([shards[d] for d in order], axis=dim)
        else:
            assert spec.placement == Placement("Replicate"), f"{node.target} 的布局是 {spec.placement}"
            for dpu_id, local in shards.items():
                assert local.shape == weight.shape, f"{node.target} 在 dpu{dpu_id} 上的形状 {local.shape}"
                assert np.array_equal(local, weight), f"{node.target} 在 dpu{dpu_id} 上与原权重不一致"
            merged = next(iter(shards.values()))
        assert merged.shape == weight.shape, f"{node.target} 拼回得到 {merged.shape}，原权重 {weight.shape}"
        assert np.array_equal(merged, weight), f"{node.target} 的分片拼回去与原权重不一致"
        reassembled[node.target] = merged.shape

    parameters = set(dict(compiled.prefill_gm.named_parameters()))
    assert parameters <= set(reassembled), f"这些模型参数没有常驻在 DPU 上：{sorted(parameters - set(reassembled))}"


def test_all_local_shard_shapes_compile() -> None:
    """设计表 2 的 E6：四种张量并行宽度下 64 个本地分片形状都编得出 pim mlir。"""
    hardware = PIMHardwareConfig(
        num_dpus=64, num_tasklets=4, mram_bytes_per_dpu=8_000_000_000,
        wram_bytes_per_dpu=65536, dma_align=DMA_ALIGN,
    )
    failures = []
    compiled = 0
    for tp in (1, 2, 4, 8):
        for name, in_features, out_features, activation, row_sharded in _E6_PROJECTIONS:
            shard = None
            if tp > 1:
                shard = (DpuShard(dim=-1, num_dpus=tp, kind="partial", reduce="sum")
                         if row_sharded else DpuShard(dim=1, num_dpus=tp, kind="shard"))
            for m in (1, 16):
                label = f"tp{tp} {name} M={m}"
                try:
                    result = compile_op(OpCompileRequest(
                        op="linear", arg_shapes=[(m, in_features), (out_features // tp, in_features)],
                        hardware=hardware, dtype="float16", num_tasklets=4,
                        shard=shard, activation=activation,
                    ))
                    text = (result.pimir if result.pimir is not None
                            else Path(result.pimir_path).read_text())
                    cost = analyze_ir(text, kernel_name="linear_kernel", grid=(1,),
                                      arg_values={}, ir_level="pimir")
                except (RuntimeError, ValueError) as exc:  # 失败的形状逐个记下，最后统一报错
                    failures.append(f"{label}: {type(exc).__name__}: {exc}")
                    continue
                compiled += 1
                if not text.strip():
                    failures.append(f"{label}: 没有产出 pim mlir")
                elif not cost.tile_n:
                    failures.append(f"{label}: tile_n={cost.tile_n}")
    assert compiled == 64, f"只编成了 {compiled} 个形状"
    assert not failures, "\n".join(failures)


@_group("real-dim")
def test_decode_graph_has_no_uncompilable_blocks(monkeypatch, real_dim_model) -> None:
    """真实维度的 decode 图不再把 k、v 投影切成 2 行块。"""
    real_optimize = runtime_compile.optimize_graph
    aligns: list = []

    def recording_optimize(gm, **kwargs):
        aligns.append(kwargs.get("dma_align"))
        return real_optimize(gm, **kwargs)

    monkeypatch.setattr(runtime_compile, "optimize_graph", recording_optimize)
    compiled = _compile_real(real_dim_model)
    assert aligns and all(align == DMA_ALIGN for align in aligns), (
        f"compile_llama2 传给 optimize_graph 的 dma_align 是 {aligns}，应当都是 {DMA_ALIGN}")

    weights = _plan_linear_weights(compiled)
    rows = {name: {count for candidate, count in weights if candidate == name} for name, _ in weights}
    assert set(count for _, count in weights) == {8192, 1024, 5120, 25600, 151936}, (
        {name: sorted(counts) for name, counts in rows.items()})
    assert set(rows) == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head"}

    # 反向对照：不约束 DMA 对齐时，k、v 投影被切成每层 512 个 2 行块。
    def unaligned_optimize(gm, **kwargs):
        return real_optimize(gm, **{**kwargs, "dma_align": 0})

    monkeypatch.setattr(runtime_compile, "optimize_graph", unaligned_optimize)
    blocks = Counter(
        name for name, count in _plan_linear_weights(_compile_real(real_dim_model)) if count == 2)
    print(f"\n把 dma_align 换成 0 后 decode 计划里的 2 行块：{dict(blocks)}")
    assert blocks == Counter({"k_proj": 512 * REAL_LAYERS, "v_proj": 512 * REAL_LAYERS})


def _plan_linear_weights(compiled):
    """decode 计划里每条线性命令的 (投影名, 本地权重行数)。"""
    by_name = {node.name: node for node in compiled.decode_gm.graph.nodes}
    linear = str(torch.ops.aten.linear.default)
    out = []
    for cmd in compiled.decode.plan.commands:
        if cmd.op != "launch" or cmd.payload["kernel"] != linear:
            continue
        weight = by_name[cmd.payload["node"]].args[1]
        while weight.op != "get_attr":
            weight = weight.args[0]  # 分块后权重先经切片再到 linear
        out.append((str(weight.target).split(".")[-2], cmd.payload["arg_shapes"][1][0]))
    return out


def test_compiling_tests_sit_in_their_strategy_group(request) -> None:
    """收集检查：调用编译入口的用例都落在它所编译的策略分组里，四组齐全，没有漏网用例。

    新增的编译用例没打分组标记，或标记与它编译的策略不符，这里会列出来；
    分组只挂在参数化辅助函数上时，直接调用编译入口的用例会逃出分组。
    核对的是整个文件里重新收集到的用例，与当前会话用 `-k`、`-m` 选中了什么无关。
    """
    reaching = _compile_reaching_functions()
    group_of = {}
    for item in request.node.parent.collect():
        function = getattr(item, "function", None)
        if getattr(function, "__name__", "") not in reaching:
            continue
        source = inspect.getsource(function)
        expected = set(re.findall(r'STRATEGIES\["(tp\d+_pp\d+)"\]', source))
        params = getattr(getattr(item, "callspec", None), "params", {})
        if "tp" in params:  # 参数化的用例按它这一项的策略分组
            expected = {f"tp{params['tp']}_pp{params['pp']}"}
        if "_compile_real" + "(" in source:  # 拼接是为了不让本用例把自己认成编译用例
            expected.add("real-dim")
        marks = [mark.args[0] for mark in item.iter_markers("xdist_group")]
        assert len(marks) == 1 and marks[0] in {"qwen3-small-" + name for name in expected}, (
            f"{item.nodeid} 做了 {sorted(expected)} 的编译，分组标记却是 {marks}；"
            '请在用例上打 @_group("策略名")')
        group_of[item.nodeid] = marks[0]
    print("\n编译用例的分组：" + ", ".join(f"{nodeid.split('::')[-1]}→{group}" for nodeid, group in group_of.items()))
    assert set(group_of.values()) == {"qwen3-small-" + name for name in ("tp4_pp1", "tp2_pp2", "tp1_pp2", "real-dim")}


def test_comm_plan_covers_tp_collectives_and_gqa_broadcast(small_model) -> None:
    """tp2_pp2 的通信计划：条目与边一一对应，all_reduce 每层两条，GQA 广播留主机。"""
    strategy = _strategy(*STRATEGIES["tp2_pp2"])
    gm, edges, entries = _prefill_comm_plan(small_model, strategy)

    assert sorted(entries) == [e.edge_id for e in edges]
    for edge in edges:
        assert entries[edge.edge_id].type == edge.type

    stage_dpus = [list(strategy.dpus_of_stage(stage)) for stage in range(strategy.num_stages)]
    layers_per_stage = NUM_LAYERS // strategy.num_stages
    reduce_entries = [entries[e.edge_id] for e in edges if e.type == "all_reduce"]
    assert len(reduce_entries) == 2 * NUM_LAYERS
    assert Counter(entry.wait_for for entry in reduce_entries) == Counter(
        {tuple(members): 2 * layers_per_stage for members in stage_dpus})
    for entry in reduce_entries:
        width = len(entry.wait_for)
        collect, writeback = entry.collect_segments, entry.writeback_segments
        assert len(collect) == width and len(writeback) == width
        assert {s.src_dpu for s in collect} == set(entry.wait_for)
        assert {s.dst_dpu for s in writeback} == set(entry.wait_for)
        numel = entry.numel
        for seg in collect:  # Partial：每台全量部分和，去向 host
            assert seg.dst_dpu is None and seg.reduce == "sum"
            assert seg.global_range == (0, numel) and seg.src_local_range == (0, numel)
            assert seg.nbytes == numel * KV_DTYPE_BYTES
        for seg in writeback:  # 残差 add 要求 Replicate@dpu：回写全体
            assert seg.src_dpu is None
            assert seg.global_range == (0, numel) and seg.dst_local_offset == 0
        assert [(op.kind, len(op.segments)) for op in dma_sequence(entry)] == [
            ("push_from", width), ("broadcast_to", width)]
        cost = plan_cost(entry)
        assert cost.transfers == 2 and cost.nbytes == 2 * width * numel * KV_DTYPE_BYTES

    # 每层 expand 的输入和输出各带一条设备到主机、主机到设备的条目。
    expands = [n for n in gm.graph.nodes
               if n.target is torch.ops.aten.expand.default and n.meta["val"].ndim == 5]
    assert len(expands) == 2 * NUM_LAYERS
    for node in expands:
        into = [e for e in edges if e.dst == node.name]
        out_of = [e for e in edges if e.src == node.name]
        assert len(into) == 1 and len(out_of) == 1, node.name
        assert into[0].src_loc["device"] == DEVICE_DPU and into[0].dst_loc == {"device": "host"}
        assert out_of[0].src_loc == {"device": "host"} and out_of[0].dst_loc["device"] == DEVICE_DPU
        assert into[0].type == "all_gather" and out_of[0].type == "scatter"

    # lm_head 的 all_gather：每台每行一段。
    output = next(n for n in gm.graph.nodes if n.op == "output")
    (edge,) = output.meta[REDISTRIBUTE_META_KEY]
    entry = entries[edge.edge_id]
    assert entry.type == "all_gather" and entry.dst_loc == {"device": "host"}
    assert entry.writeback_segments == []  # dst host：无广播段，结果只落 host
    assert len(entry.collect_segments) == strategy.tp_width * SEQ_LEN
    vocab_per_dpu = VOCAB // strategy.tp_width
    last_stage = stage_dpus[-1]
    for shard_index, dpu_id in enumerate(last_stage):
        segs = [s for s in entry.collect_segments if s.src_dpu == dpu_id]
        assert len(segs) == SEQ_LEN
        for row, seg in enumerate(segs):
            start = row * VOCAB + shard_index * vocab_per_dpu
            assert seg.global_range == (start, start + vocab_per_dpu)
            assert seg.src_local_range == (row * vocab_per_dpu, (row + 1) * vocab_per_dpu)
            assert seg.dst_local_offset == start and seg.nbytes == vocab_per_dpu * KV_DTYPE_BYTES


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _engine(num_dpus: int) -> DmaEngine:
    return DmaEngine(dpu_alloc(num_dpus, mram_bytes=2**22))


def test_tp_collectives_match_torch(small_model) -> None:
    """按分片算第 0 层 MLP 再归约、logits 的 all_gather 与一条 scatter，数值与 PyTorch 对齐。"""
    strategy = _strategy(*STRATEGIES["tp2_pp2"])
    gm, edges, entries = _prefill_comm_plan(small_model, strategy)
    width = strategy.tp_width

    # 1. 第 0 层 MLP：列切的 gate、up 与行切的 down，归约后与 PyTorch 对拍。
    entry = _all_reduce_entry(gm, edges, entries, "layers.0.mlp.down_proj.weight")
    mlp = small_model.model.layers[0].mlp
    w_gate = mlp.gate_proj.weight.detach().float().numpy()
    w_up = mlp.up_proj.weight.detach().float().numpy()
    w_down = mlp.down_proj.weight.detach().float().numpy()
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, SEQ_LEN, HIDDEN), dtype=np.float32)
    ref = torch.nn.functional.linear(
        torch.nn.functional.silu(torch.from_numpy(x) @ torch.from_numpy(w_gate).T)
        * (torch.from_numpy(x) @ torch.from_numpy(w_up).T),
        torch.from_numpy(w_down),
    ).numpy()
    engine = _engine(strategy.num_dpus)
    local = INTERMEDIATE // width
    stage = list(strategy.dpus_of_layer(0, NUM_LAYERS))
    for shard_index, dpu_id in enumerate(stage):
        cols = slice(shard_index * local, (shard_index + 1) * local)
        hidden = _silu(x @ w_gate[cols].T) * (x @ w_up[cols].T)
        partial = hidden @ w_down[:, cols].T  # 行切 → 全形部分和
        engine.copy_to_dpu(dpu_id, 0, partial.astype(entry.dtype).reshape(-1))
    acc = all_reduce(entry, engine)
    assert acc.shape == ref.shape
    assert np.allclose(acc.astype(np.float32), ref, rtol=2e-2, atol=1e-2), (
        f"MLP 归约结果与 PyTorch 的最大差 {np.abs(acc.astype(np.float32) - ref).max():.4f}")

    # 2. logits 的 all_gather：纯搬运，逐字节相等。
    output = next(n for n in gm.graph.nodes if n.op == "output")
    (edge,) = output.meta[REDISTRIBUTE_META_KEY]
    entry = entries[edge.edge_id]
    global_logits = rng.standard_normal((1, SEQ_LEN, VOCAB)).astype(entry.dtype)
    engine = _engine(strategy.num_dpus)
    vocab_per_dpu = VOCAB // width
    for shard_index, dpu_id in enumerate(strategy.dpus_of_stage(strategy.num_stages - 1)):
        shard = global_logits[:, :, shard_index * vocab_per_dpu : (shard_index + 1) * vocab_per_dpu]
        engine.copy_to_dpu(dpu_id, 0, np.ascontiguousarray(shard).reshape(-1))
    assert np.array_equal(all_gather(entry, engine), global_logits)

    # 3. 一条 scatter：各台收到的就是自己的那一段。
    entry = next(entries[e.edge_id] for e in edges if e.type == "scatter")
    host_tensor = rng.standard_normal(entry.shape).astype(entry.dtype)
    engine = _engine(strategy.num_dpus)
    scatter(entry, engine, host_tensor)
    flat = host_tensor.reshape(-1)
    for seg in entry.segments:
        got = engine.copy_from_dpu(
            seg.dst_dpu, seg.dst_addr, seg.nbytes // entry.dtype.itemsize, entry.dtype)
        assert np.array_equal(got, flat[seg.global_range[0] : seg.global_range[1]])


def test_independent_launches_overlap_and_dependent_waits(small_model) -> None:
    """给镜像内核包一层 10 毫秒延时后执行 prefill，核对并发与依赖等待。"""
    from contracts.compile_slots import head_dim_of

    tp, pp = STRATEGIES["tp2_pp2"]
    strategy = _strategy(tp, pp)
    num_dpus = strategy.num_dpus
    prompt = _prompt_ids()
    gm = export_annotated_graph(
        small_model, SEQ_LEN, torch.arange(SEQ_LEN, dtype=torch.long).unsqueeze(0))
    edges = propagate_specs(gm, strategy)

    # 两段流水：层 0 在 dpu0、1，层 1 在 dpu2、3，KV 规格要按段各生成一份。
    kv_specs = kv_specs_from_strategy(
        gm, strategy, num_layers=NUM_LAYERS, num_kv_heads=NUM_KV_HEADS,
        num_q_heads=NUM_Q_HEADS, head_dim=head_dim_of(small_model.config),
        max_seq=MAX_SEQ, dtype_bytes=KV_DTYPE_BYTES, kv_base=0,
    )
    hardware = _hardware(num_dpus)
    nodes = list(gm.graph.nodes)
    plans = {d: plan_dpu(d, nodes, nodes, kv_specs, _HW) for d in range(num_dpus)}
    entries_by_id = {e.edge_id: e for e in build_comm_plan(edges)}
    pending = {}
    for plan in plans.values():
        pending.update(plan.pending_readers_prefill)

    state = DecodeState(valid_len=0)
    sdpa_layer = sdpa_layer_map(gm)

    def sdpa_info_of(node):
        if "scaled_dot_product_attention" not in str(node.target):
            return None
        return sdpa_kv_info(node, kv_specs, sdpa_layer, np.dtype(np.float16))

    compiled = build_execution_plan(
        nodes, gm, entries_by_id, pending, hardware=hardware, sdpa_info_of=sdpa_info_of,
    )
    backend = NumpyBackend(NumpyBackendConfig(num_dpus=num_dpus, mram_bytes_per_dpu=_HW.mram_bytes))

    intervals: list[tuple[int, int, float, float]] = []
    lock = threading.Lock()

    def wrap(fn):
        def wrapped(hal, dpu_id, cmd):
            start = time.perf_counter()
            time.sleep(0.01)
            fn(hal, dpu_id, cmd)
            end = time.perf_counter()
            with lock:
                intervals.append((cmd.id, dpu_id, start, end))
        return wrapped

    # `_KERNELS` 的值是 `KernelEntry`，真正的可调用体在 `.mirror` 上。
    for name, entry in kernels_mod._KERNELS.items():
        backend.register_kernel(name, wrap(entry.mirror))

    write_weight_shards(gm, plans, backend)
    events = execute_plan(
        compiled.plan, backend,
        values={"input_ids": prompt, "causal_mask": causal_mask_of(SEQ_LEN),
                "position_ids": torch.arange(SEQ_LEN, dtype=torch.long).unsqueeze(0)},
        pos=state.valid_len,
    )
    backend.wait(events[compiled.output_cmd_id])

    # 同一层各台的 q 投影 launch：互不等待，时间区间有重叠。
    (q_linear,) = _weight_node(gm, "layers.0.self_attn.q_proj.weight").users
    q_proj_cmds = [c for c in compiled.plan.commands
                   if c.op == "launch" and c.payload.get("node") == q_linear.name]
    assert len(q_proj_cmds) == tp
    assert {c.dpu_id for c in q_proj_cmds} == set(strategy.dpus_of_layer(0, NUM_LAYERS))
    ids = {c.id for c in q_proj_cmds}
    assert all(not (set(c.waits) & ids) for c in q_proj_cmds), "这几条 q 投影 launch 之间不该互相等待"
    by_id = {cid: (dpu, start, end) for cid, dpu, start, end in intervals}
    assert all(c.id in by_id for c in q_proj_cmds)
    windows = [by_id[c.id] for c in q_proj_cmds]
    assert any(
        a0 < b1 and b0 < a1
        for i, (_, a0, a1) in enumerate(windows)
        for _, b0, b1 in windows[i + 1:]
    ), "各台的 q 投影 launch 没有时间区间重叠"

    # 每条 launch 的开始时刻不早于它等待的命令的完成时刻。
    checked = 0
    for cmd in compiled.plan.commands:
        if cmd.op != "launch" or cmd.id not in by_id:
            continue
        _, start, _ = by_id[cmd.id]
        for waited in cmd.waits:
            if waited not in by_id:
                continue
            _, _, waited_end = by_id[waited]
            assert start >= waited_end, (
                f"命令 {cmd.id} 等待命令 {waited}，但 {cmd.id} 的开始时刻 {start} "
                f"早于 {waited} 的完成时刻 {waited_end}")
            checked += 1
    assert checked > 0, "至少要找到一对有真实依赖的 launch 命令用于验证"
