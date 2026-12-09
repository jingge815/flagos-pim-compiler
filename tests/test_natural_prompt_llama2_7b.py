"""验证自然语言提示词的编排器生成结果。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.hal_numpy import NumpyBackend, NumpyBackendConfig
from comm.plan import build_comm_plan
from contracts.graph_meta import SPEC_META_KEY
from contracts.op_contract import PIMHardwareConfig
from genesim_bridge.paths import llama2_7b_model_dir
from graph.partition import partition_graph
from graph.spec_prop import propagate_specs
from graph.strategy import llama_strategy
from memory.kv_layout import kv_specs_from_placement
from memory.mem_planner import HwBudget, plan_dpu
from runtime.compile import CompiledModel, sdpa_layer_map, write_weight_shards
from runtime.exec_plan_gen import build_execution_plan
from runtime.executor import run_decode_loop
from runtime.kernels import register_all, sdpa_kv_info

MODEL_DIR = llama2_7b_model_dir(required=False)
NUM_DPUS = 8
PROMPT = "The capital of France is"
DECODE_STEPS = 16
MAX_SEQ = 64
KV_DTYPE_BYTES = 2  # fp16
SLOT_TOKENS = 16
# top-2 间距小于这个值的 decode 步算打平：编排器与 HF 的 fp16 logits 只差
# 1 ulp 量级（实测 max|Δ| ≈ 0.012），而本仓 logits 判据的容差是 0.2
# （tests/test_executor_llama2_7b.py）。间距 0.047 的实测步（第 9 步）远在
# 噪声之内，argmax 取 top-2 里任何一个都合法，不能按逐 token 精确相等判。
_TIE_GAP = 0.1

pytestmark = pytest.mark.skipif(
    MODEL_DIR is None or not MODEL_DIR.is_dir(),
    reason="需要在 paths.json 配置 llama2_7b_model_dir",
)

# 同文件用例固定在同一 worker：共享 module 级 7B 夹具，也避免多 worker 各持一份模型
pytestmark = [pytestmark, pytest.mark.xdist_group("llama2-natural-prompt")]


class _PositionalLlama(torch.nn.Module):
    """将 RoPE 位置作为图输入的 Llama 包装。"""

    def __init__(self, model: LlamaForCausalLM) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, causal_mask: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        return self.model(
            input_ids=input_ids, attention_mask=causal_mask, position_ids=position_ids,
            use_cache=False, return_dict=True,
        ).logits


def _causal_mask_of(seq_len: int) -> torch.Tensor:
    if seq_len == 1:
        return torch.zeros(1, 1, 1, 1, dtype=torch.float16)
    blocked = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
    mask = torch.zeros(1, 1, seq_len, seq_len, dtype=torch.float16)
    mask.masked_fill_(blocked, torch.finfo(mask.dtype).min)
    return mask


def _export_graph(model: LlamaForCausalLM, seq_len: int, position_ids: torch.Tensor):
    input_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    gm = torch.export.export(
        _PositionalLlama(model), (input_ids, _causal_mask_of(seq_len), position_ids), strict=True
    ).module()
    partition_graph(gm)
    return gm



def _assert_tokens_match_hf(generated, ref_ids, scores, prefill_seq_len,
                            our_ids, our_text, ref_text) -> None:
    """逐步对拍编排器与 HF 的贪心 token。

    打平步（HF 自己 top-2 间距小于 `_TIE_GAP`）上两侧 argmax 可以各取一个；
    打平步之后两侧按各自的 token 续跑，序列不再可比，对拍到此为止。
    非打平步上的分歧是真回归，带上退回计数再报错，看得出是哪个算子退回了主机。
    """
    for step, (ours, theirs, step_scores) in enumerate(
            zip(generated, ref_ids[prefill_seq_len:], scores)):
        if ours == theirs:
            continue
        top2 = torch.topk(step_scores[0].float(), 2)
        gap = float(top2.values[0] - top2.values[1])
        if gap < _TIE_GAP and ours in (int(top2.indices[0]), int(top2.indices[1])):
            print(f"第 {step} 步 top-2 间距 {gap:.4f} 小于 {_TIE_GAP}，"
                  f"argmax 取 {ours} 或 {theirs} 都在 fp16 噪声内，后续不再对拍")
            return
        from runtime.kernels import route_counts
        print(f"token 不一致：step {step} ours={ours} ref={theirs}（top-2 间距 {gap:.4f}）")
        print(f"ours={our_ids} ref={ref_ids}")
        print(f"route_counts={route_counts()}")
        raise AssertionError(
            f"decode 第 {step} 步偏离 HF 且不是近平分：ours={ours} ref={theirs} gap={gap:.4f}")
    assert our_ids == ref_ids
    assert our_text == ref_text


def test_real_prompt_produces_readable_text_matching_hf_generate() -> None:
    """验证自然语言提示词的生成 token 和文本与 HF 一致。

    top-2 打平的 decode 步（hf 自己 logits 间距 < `_TIE_GAP`）上 argmax 选谁
    都在 fp16 噪声内，那种步上允许两侧各取一个，打平步之后不再逐 token 对拍。
    """
    torch.set_grad_enabled(False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = LlamaForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float16).eval()
    cfg = model.config

    prompt_ids_list = tokenizer(PROMPT, return_tensors="pt")["input_ids"][0].tolist()
    prefill_seq_len = len(prompt_ids_list)

    prefill_gm = _export_graph(model, prefill_seq_len, torch.arange(prefill_seq_len, dtype=torch.long).unsqueeze(0))
    decode_gm = _export_graph(model, 1, torch.tensor([[0]], dtype=torch.long))

    shard_config = llama_strategy(
        NUM_DPUS, num_stages=1, num_heads=cfg.num_attention_heads,
        num_kv_heads=cfg.num_key_value_heads,
        intermediate_size=cfg.intermediate_size, vocab_size=cfg.vocab_size,
        num_layers=1,
    )
    prefill_edges = propagate_specs(prefill_gm, shard_config)
    decode_edges = propagate_specs(decode_gm, shard_config)

    head_dim = cfg.hidden_size // cfg.num_attention_heads
    (k_proj,) = [n for n in prefill_gm.graph.nodes if n.op == "get_attr" and "layers.0.self_attn.k_proj.weight" in n.target]
    kv_specs = kv_specs_from_placement(
        k_proj.meta[SPEC_META_KEY], layers=list(range(cfg.num_hidden_layers)), num_kv_heads=cfg.num_key_value_heads,
        num_q_heads=cfg.num_attention_heads, head_dim=head_dim, max_seq=MAX_SEQ, dtype_bytes=KV_DTYPE_BYTES, kv_base=0,
        kv_slot_tokens=SLOT_TOKENS,
    )
    hw = HwBudget(mram_bytes=4 * 2**30, align=64, sys_reserve_bytes=64 * 2**20)
    hardware = PIMHardwareConfig(
        num_dpus=NUM_DPUS,
        num_tasklets=4,
        mram_bytes_per_dpu=hw.mram_bytes,
        wram_bytes_per_dpu=65536,
        # DMA 分块使用独立于 MRAM 布局的字节对齐。
        dma_align=64,
    )
    prefill_nodes = list(prefill_gm.graph.nodes)
    decode_nodes = list(decode_gm.graph.nodes)
    plans = {d: plan_dpu(d, prefill_nodes, decode_nodes, kv_specs, hw)
             for d in range(NUM_DPUS)}

    prefill_entries = {e.edge_id: e for e in build_comm_plan(prefill_edges)}
    decode_entries = {e.edge_id: e for e in build_comm_plan(decode_edges)}
    pending_prefill, pending_decode = {}, {}
    for plan in plans.values():
        pending_prefill.update(plan.pending_readers_prefill)
        pending_decode.update(plan.pending_readers_decode)

    def sdpa_info_for(gm):
        layer_map = sdpa_layer_map(gm)

        def sdpa_info_of(node):
            if "scaled_dot_product_attention" not in str(node.target):
                return None
            return sdpa_kv_info(node, kv_specs, layer_map, np.dtype(np.float16))

        return sdpa_info_of

    prefill_compiled = build_execution_plan(
        prefill_nodes, prefill_gm, prefill_entries, pending_prefill,
        hardware=hardware, sdpa_info_of=sdpa_info_for(prefill_gm),
    )
    decode_compiled = build_execution_plan(
        decode_nodes, decode_gm, decode_entries, pending_decode,
        hardware=hardware, sdpa_info_of=sdpa_info_for(decode_gm),
    )

    backend = NumpyBackend(NumpyBackendConfig(num_dpus=NUM_DPUS, mram_bytes_per_dpu=hw.mram_bytes))
    register_all(backend)

    write_weight_shards(prefill_gm, plans, backend)

    compiled = CompiledModel(
        strategy=shard_config,
        prefill_gm=prefill_gm,
        decode_gm=decode_gm,
        prefill_edges=prefill_edges,
        decode_edges=decode_edges,
        kv_specs=kv_specs,
        mem_plans=plans,
        prefill=prefill_compiled,
        decode=decode_compiled,
        hw=hw,
        hardware=hardware,
        num_request_slots=1,
        kv_slot_tokens=SLOT_TOKENS,
        kv_pool_slots=next(iter(kv_specs.values())).pool_slots,
        prefill_seq_len=prefill_seq_len,
    )

    def greedy(logits_1d):
        return int(np.argmax(logits_1d))

    prompt_ids = torch.tensor(prompt_ids_list, dtype=torch.long)
    generated = run_decode_loop(
        compiled, backend,
        prompt_ids=prompt_ids, max_new_tokens=DECODE_STEPS, eos_id=tokenizer.eos_token_id,
        sample_fn=greedy, causal_mask_of=_causal_mask_of,
    )

    our_ids = prompt_ids_list + generated
    our_text = tokenizer.decode(our_ids, skip_special_tokens=True)

    ref_out = model.generate(
        input_ids=torch.tensor([prompt_ids_list], dtype=torch.long),
        max_new_tokens=DECODE_STEPS, do_sample=False,
        output_scores=True, return_dict_in_generate=True,
    )
    ref_ids = ref_out.sequences[0].tolist()
    ref_text = tokenizer.decode(ref_ids, skip_special_tokens=True)

    print(f"\nprompt: {PROMPT!r}")
    print(f"generated (our orchestrator): {our_text!r}")
    print(f"generated (HF model.generate): {ref_text!r}")

    _assert_tokens_match_hf(generated, ref_ids, ref_out.scores, prefill_seq_len,
                            our_ids, our_text, ref_text)
    assert our_text.startswith(PROMPT)
