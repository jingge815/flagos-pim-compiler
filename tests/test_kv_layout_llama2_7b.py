"""验证 Llama-2-7B 的 KV 槽布局和运行时读写。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.hal_numpy import NumpyBackend, NumpyBackendConfig
from contracts.graph_meta import SPEC_META_KEY
from genesim_bridge.paths import llama2_7b_model_dir
from graph.partition import partition_graph
from graph.spec_prop import propagate_specs
from graph.strategy import llama_strategy
from memory.kv_layout import (
    build_kv_layout,
    format_kv_layout,
    kv_bytes,
    kv_specs_from_placement,
    write_block_table,
)
from tests.kv_helpers import read_rows, write_row
from tests.test_partition import _FixedMaskLlama

MODEL_DIR = llama2_7b_model_dir(required=False)
NUM_DPUS = 8  # 与 test_spec_prop_llama2_7b 一致：8 整除 32 heads，KV 按 head 均分
SEQ_LEN = 16
MAX_SEQ = 256
SLOT_TOKENS = 16
DTYPE_BYTES = 2  # fp16
HEAD_DIM = 128
ROW_BYTES = HEAD_DIM * DTYPE_BYTES  # 256 B
PLANE_STRIDE = SLOT_TOKENS * ROW_BYTES  # 4096 B

pytestmark = pytest.mark.skipif(
    MODEL_DIR is None or not MODEL_DIR.is_dir(),
    reason="需要在 paths.json 配置 llama2_7b_model_dir",
)

# 同文件用例固定在同一 worker：共享 module 级 7B 夹具，也避免多 worker 各持一份模型
pytestmark = [pytestmark, pytest.mark.xdist_group("llama2-kv-layout")]


@pytest.fixture(scope="module")
def annotated_llama2():
    """构建一次带分片规格的 Llama-2-7B 图。"""
    model = LlamaForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float16).eval()
    cfg = model.config
    input_ids = torch.arange(SEQ_LEN, dtype=torch.long).unsqueeze(0)
    blocked = torch.triu(torch.ones(SEQ_LEN, SEQ_LEN, dtype=torch.bool), diagonal=1)
    causal_mask = torch.zeros((1, 1, SEQ_LEN, SEQ_LEN), dtype=torch.float16)
    causal_mask.masked_fill_(blocked, torch.finfo(causal_mask.dtype).min)
    gm = torch.export.export(
        _FixedMaskLlama(model), (input_ids, causal_mask), strict=True
    ).module()
    partition_graph(gm)
    edges = propagate_specs(gm, llama_strategy(
        NUM_DPUS,
        num_stages=1,
        num_heads=cfg.num_attention_heads,
        num_kv_heads=cfg.num_key_value_heads,
        intermediate_size=cfg.intermediate_size,
        vocab_size=cfg.vocab_size,
        num_layers=1,
    ))
    return gm, cfg, edges


def _weight_spec(gm, pattern: str):
    (node,) = [n for n in gm.graph.nodes if n.op == "get_attr" and pattern in n.target]
    return node.meta[SPEC_META_KEY]


@pytest.fixture(scope="module")
def kv_specs(annotated_llama2):
    gm, cfg, _ = annotated_llama2
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    specs = kv_specs_from_placement(
        _weight_spec(gm, "layers.0.self_attn.k_proj.weight"),
        layers=list(range(cfg.num_hidden_layers)),
        num_kv_heads=cfg.num_key_value_heads,
        num_q_heads=cfg.num_attention_heads,
        head_dim=head_dim,
        max_seq=MAX_SEQ,
        dtype_bytes=DTYPE_BYTES,
        kv_base=0,
        kv_slot_tokens=SLOT_TOKENS,
    )
    return {d: build_kv_layout(s, align=1024) for d, s in specs.items()}


def test_kv_sharding_follows_problem2_placement(annotated_llama2, kv_specs) -> None:
    """验证 KV 分片跟随 k_proj 和 v_proj 的放置。"""
    gm, cfg, _ = annotated_llama2
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    ref = {d: (det.start_idx, det.end_idx)
           for d, det in _weight_spec(gm, "layers.0.self_attn.k_proj.weight").shard_map.items()}
    for layer in range(cfg.num_hidden_layers):
        for proj in ("k_proj", "v_proj"):
            sm = _weight_spec(gm, f"layers.{layer}.self_attn.{proj}.weight").shard_map
            assert {d: (det.start_idx, det.end_idx) for d, det in sm.items()} == ref
    assert set(kv_specs) == set(range(NUM_DPUS))
    heads_per_dpu = cfg.num_key_value_heads // NUM_DPUS  # 32/8 = 4
    for d in range(NUM_DPUS):
        spec = kv_specs[d]
        assert spec.kv_heads == list(range(heads_per_dpu * d, heads_per_dpu * (d + 1)))
        assert spec.kv_heads[0] == ref[d][0] // head_dim
        assert spec.layers == list(range(cfg.num_hidden_layers))
        assert spec.q_heads_by_kv == {h: [h] for h in spec.kv_heads}


def test_kv_bytes_and_slot_geometry_llama2(kv_specs) -> None:
    """验证一个请求的逻辑字节数和固定槽几何。"""
    for spec in kv_specs.values():
        assert kv_bytes(spec) == 2 * 32 * MAX_SEQ * 4 * HEAD_DIM * DTYPE_BYTES == 16 * 2**20
        assert spec.kv_slot_tokens == SLOT_TOKENS
        assert spec.slot_bytes == 2 * 32 * 4 * PLANE_STRIDE == 2**20  # 1 MiB
        assert spec.blocks_per_request == MAX_SEQ // SLOT_TOKENS == 16
        assert spec.pool_slots == 16
        assert spec.block_table_bytes == 1024
        assert spec.kv_allocated_bytes == 1024 + 16 * 2**20
        assert len(spec.kv_off) == 32 * 4 * 2
        assert all(off % 1024 == 0 for off in spec.kv_off.values())
        last = max(spec.kv_off.values())
        assert last + PLANE_STRIDE == spec.slots_base + spec.slot_bytes
    print("\n" + "\n".join(format_kv_layout(kv_specs).splitlines()[:3]))


def test_kv_runtime_smoke_on_numpy_backend(kv_specs) -> None:
    """验证写页表后按槽写入、按逻辑顺序读回和物理地址。"""
    backend = NumpyBackend(NumpyBackendConfig(num_dpus=NUM_DPUS, mram_bytes_per_dpu=2**26))
    rng = np.random.default_rng(0)
    ref = {}
    for dpu_id, spec in kv_specs.items():
        write_block_table(spec, backend, list(range(spec.blocks_per_request)))
    for pos in range(3):
        for layer in (0, 31):
            for dpu_id, spec in kv_specs.items():
                for head in spec.kv_heads:
                    k = rng.standard_normal(HEAD_DIM).astype(np.float16)
                    v = rng.standard_normal(HEAD_DIM).astype(np.float16)
                    write_row(backend, spec, 0, layer, head, "k", pos, k)
                    write_row(backend, spec, 0, layer, head, "v", pos, v)
                    ref[(layer, dpu_id, head, pos)] = (k, v)
    for (layer, dpu_id, head, pos), (k, v) in ref.items():
        spec = kv_specs[dpu_id]
        K_row = read_rows(backend, spec, layer, head, "k", pos + 1)[pos]
        V_row = read_rows(backend, spec, layer, head, "v", pos + 1)[pos]
        assert np.array_equal(K_row, k) and np.array_equal(V_row, v)
        raw = backend.read_local(dpu_id, spec.kv_off[(layer, head, "k")] + pos * ROW_BYTES,
                                 (HEAD_DIM,), np.float16)
        assert np.array_equal(raw, k)
