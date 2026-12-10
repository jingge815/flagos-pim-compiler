"""真实 Qwen3-32B 的功能对拍：全模型与真权重截断模型对单卡 PyTorch。

用例带 `qwen3_32b` 标记，默认回归不跑（要装载 62GB 真实权重），单独运行：

    python -m pytest tests/ -q -m qwen3_32b -n 0

必须带 `-n 0`：62GB 权重只装进一个进程。全模型用例共用一次运行（约一小时，
解码 8 步）；真权重截断模型要落盘约 11GB 临时文件，根分区紧张时用
`--basetemp` 把临时目录指到大盘。
"""

from __future__ import annotations

import gc
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, Qwen3ForCausalLM
from transformers.cache_utils import Cache

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.hal_numpy import NumpyBackend, NumpyBackendConfig
from contracts.op_contract import PIMHardwareConfig
from genesim_bridge.paths import qwen3_32b_model_dir
from graph.strategy import ShardStrategy, llama_strategy
from memory.kv_layout import PIMStaticKVCache, kv_bytes
from memory.mem_planner import HwBudget
from runtime.compile import CompiledModel, causal_mask_of, compile_llama2, load_weights
from runtime.executor import execute_plan
from runtime.kernels import register_all, reset_route_counts, route_counts
from tests.test_natural_prompt_llama2_7b import _assert_tokens_match_hf
from tests.test_opcompiler_e2e_llama2_7b import _pim_passes_available

MODEL_DIR = qwen3_32b_model_dir(required=False)
NUM_LAYERS = 64
FULL_MODEL_DPUS = 64
FULL_MODEL_STAGES = 8
TRUNCATED_LAYERS = 4
SEQ_LEN = 16
FULL_DECODE_STEPS = 8
TRUNCATED_DECODE_STEPS = 2
MAX_SEQ = 64
KV_DTYPE_BYTES = 2  # fp16
# build_execution_plan 的默认 tasklet 数，compile_llama2 不另传，硬件配置必须一致。
NUM_TASKLETS = 4
PROMPT = "The capital of France is"
# top-2 间距小于这个值的位置或解码步算打平，与 llama2 自然语言用例同值。
_TIE_GAP = 0.1
# CEVA 64 核画像的单核预算：每核 8,000,000,000 字节，无系统预留。
MRAM_BYTES = 8_000_000_000
# tp8_pp8 下每台的权重字节，按 config.json 手推：
# 每层每台 2×(1024×5120+2×128×5120+5120×1024+3×3200×5120)+2×(2×5120+2×128)=121,917,952；
# 首段另加词嵌入 151936×5120×2 与旋转频率表 256 字节，末段另加输出头 18992×5120×2
# 与末层归一化 10,240 字节。
_WEIGHT_BYTES_FIRST_STAGE = 2_531_168_512
_WEIGHT_BYTES_MIDDLE_STAGE = 975_343_616
_WEIGHT_BYTES_LAST_STAGE = 1_169_831_936
# tp8_pp8 下每台每 token 的 KV 字节，按 config.json 手推：8 个 KV 头分给 8 台，每台
# 每层 1 个 KV 头，K、V 各 128×2 字节，共 512 字节；每段 8 层，共 4096 字节。
_KV_BYTES_PER_LAYER_PER_TOKEN = 2 * 128 * KV_DTYPE_BYTES
_KV_BYTES_PER_STAGE_PER_TOKEN = (NUM_LAYERS // FULL_MODEL_STAGES) * _KV_BYTES_PER_LAYER_PER_TOKEN

pytestmark = [
    pytest.mark.qwen3_32b,
    pytest.mark.skipif(
        MODEL_DIR is None or not MODEL_DIR.is_dir(),
        reason="需要在 paths.json 配置 qwen3_32b_model_dir",
    ),
    pytest.mark.skipif(
        not _pim_passes_available(),
        reason="当前 triton 没有 PIM pass，需重跑 0-install-flagtree.sh",
    ),
    # 同文件用例固定在同一 worker：共享 62GB 模型夹具，也避免多 worker 各持一份。
    pytest.mark.xdist_group("qwen3-32b-real"),
]


def _strategy(num_dpus: int, num_stages: int, num_layers: int) -> ShardStrategy:
    """按 Qwen3-32B 的结构参数构造切分策略。"""
    return llama_strategy(
        num_dpus, num_stages=num_stages, num_heads=64, num_kv_heads=8,
        intermediate_size=25600, vocab_size=151936, num_layers=num_layers,
    )


def _hardware(num_dpus: int) -> tuple[HwBudget, PIMHardwareConfig]:
    """单台 DPU 的内存预算与硬件配置。"""
    hw = HwBudget(mram_bytes=MRAM_BYTES, align=64, sys_reserve_bytes=0)
    hardware = PIMHardwareConfig(
        num_dpus=num_dpus, num_tasklets=NUM_TASKLETS,
        mram_bytes_per_dpu=hw.mram_bytes,
        wram_bytes_per_dpu=65536, dma_align=64,
    )
    return hw, hardware


def _prompt_ids() -> list[int]:
    """固定种子生成的 16 个 token 编号，避开特殊符号所在的低位区段。"""
    generator = torch.Generator().manual_seed(0)
    return torch.randint(1000, 150000, (SEQ_LEN,), generator=generator).tolist()


def _layer_of(name: str) -> int | None:
    """权重名所属的层号；词嵌入、末层归一化与输出头不属于任何层。"""
    parts = name.split(".")
    return int(parts[2]) if parts[:2] == ["model", "layers"] else None


def _save_truncated_real_weights(model_dir: Path, num_layers: int, out_dir: Path) -> None:
    """把真权重截断到前 `num_layers` 层，按 fp16 存成 HF 目录。

    模型目录只读：只从 safetensors 分片读出词嵌入、所需的层、末层归一化与
    输出头，组成 fp16 模型后 `save_pretrained`，之后由 `load_causal_lm` 装载，
    与真模型走同一条装载路径。
    """
    config = AutoConfig.from_pretrained(model_dir)
    config.num_hidden_layers = num_layers
    # layer_types 的长度要与层数一致，否则存盘后重新装载时被拒。
    config.layer_types = ["full_attention"] * num_layers
    model = Qwen3ForCausalLM(config).to(torch.float16)
    weight_map = json.loads(
        (model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    keep: dict[str, list[str]] = {}
    for name, shard in weight_map.items():
        layer = _layer_of(name)
        if layer is None or layer < num_layers:
            keep.setdefault(shard, []).append(name)
    # 这里可能先于装载夹具执行，梯度还开着：原地写入参数要在 no_grad 下做。
    with torch.no_grad():
        for shard, names in keep.items():
            with safe_open(model_dir / shard, framework="pt", device="cpu") as handle:
                for name in names:
                    param = model.get_parameter(name)
                    param.copy_(handle.get_tensor(name).to(param.dtype))
    model.save_pretrained(out_dir)


def _load(model_dir: Path) -> torch.nn.Module:
    """按入口脚本的装载路径读模型：fp16、推理模式。"""
    from runtime.compile import load_causal_lm

    torch.set_grad_enabled(False)
    return load_causal_lm(model_dir, dtype=torch.float16)


def _orchestrator_run(compiled: CompiledModel, backend: NumpyBackend,
                      prompt_ids: list[int], decode_steps: int):
    """跑 prefill 与逐步贪心解码，返回全部位置的 prefill logits、token 与每步 logits。

    不用 `run_decode_loop`：它只返回 token，拿不到全部位置的 prefill logits。
    """
    state = compiled.state
    events = execute_plan(
        compiled.prefill.plan, backend,
        values={
            "input_ids": torch.tensor([prompt_ids], dtype=torch.long),
            "causal_mask": causal_mask_of(len(prompt_ids)),
            "position_ids": torch.arange(len(prompt_ids), dtype=torch.long).unsqueeze(0),
        },
        pos=tuple(state.valid_lens),
    )
    prefill_logits = np.asarray(backend.wait(events[compiled.prefill.output_cmd_id]))
    state.valid_lens = (len(prompt_ids),)
    tokens = [int(np.argmax(prefill_logits[0, -1]))]
    step_logits = []
    for _ in range(decode_steps - 1):
        events = execute_plan(
            compiled.decode.plan, backend,
            values={
                "input_ids": torch.tensor([[tokens[-1]]], dtype=torch.long),
                "causal_mask": causal_mask_of(1),
                "position_ids": torch.tensor(state.valid_lens).reshape(-1, 1),
            },
            pos=tuple(state.valid_lens),
        )
        logits = np.asarray(backend.wait(events[compiled.decode.output_cmd_id]))
        state.commit_one_position()
        step_logits.append(logits[0, -1])
        tokens.append(int(np.argmax(logits[0, -1])))
    return prefill_logits, tokens, step_logits


def _torch_greedy_reference(model: torch.nn.Module, prompt_ids: list[int],
                            decode_steps: int):
    """单卡 PyTorch 的参考：prefill logits、贪心 token、每步 logits 与最终 KV 缓存。"""
    out = model(
        input_ids=torch.tensor([prompt_ids], dtype=torch.long),
        attention_mask=causal_mask_of(len(prompt_ids)), use_cache=True)
    prefill_logits, past = out.logits, out.past_key_values
    tokens = [int(prefill_logits[0, -1].argmax())]
    step_logits = []
    for _ in range(decode_steps - 1):
        out = model(input_ids=torch.tensor([[tokens[-1]]], dtype=torch.long),
                    past_key_values=past, use_cache=True)
        past = out.past_key_values
        step_logits.append(out.logits[0, -1])
        tokens.append(int(out.logits[0, -1].argmax()))
    return prefill_logits, tokens, step_logits, past


def _assert_logits_close(ours: np.ndarray, ref: torch.Tensor, label: str) -> None:
    """逐元素对拍：最大偏差小于 0.2、平均偏差小于 0.02。"""
    diff = np.abs(ours.astype(np.float32) - ref.numpy().astype(np.float32))
    print(f"{label}: max|Δ|={diff.max():.4f} mean|Δ|={diff.mean():.5f}")
    assert diff.max() < 0.2, f"{label} 最大偏差 {diff.max():.4f}"
    assert diff.mean() < 0.02, f"{label} 平均偏差 {diff.mean():.5f}"


def _assert_no_fallback(label: str) -> None:
    """本该走编译内核却退回 numpy 实现的次数必须为 0。"""
    bad = [op for (op, route), count in route_counts().items()
           if route == "fallback" and count]
    assert not bad, f"{label} 这些算子退回了主机：{bad}"


@dataclass
class _FullModelRun:
    """全模型一次运行的全部产物：被测侧对象与单卡 PyTorch 的参考。"""

    compiled: CompiledModel
    backend: NumpyBackend
    prompt_ids: list[int]
    prefill_logits: np.ndarray               # [1, 提示词长度, 词表]
    generated: list[int]                     # 编排器贪心解码得到的 token
    ref_prefill_logits: torch.Tensor         # [1, 提示词长度, 词表]
    ref_ids: list[int]                       # 提示词加 model.generate 生成的 token
    ref_scores: tuple[torch.Tensor, ...]     # model.generate 每步的 logits
    ref_text: str
    ref_past: Cache                          # model.generate 结束时的 KV 缓存


@pytest.fixture(scope="module")
def tokenizer():
    """Qwen3 的分词器，提示词编码与生成结果解码共用。"""
    return AutoTokenizer.from_pretrained(MODEL_DIR)


class TestFullModel:
    """全模型只在推荐的 tp8_pp8 下跑一次，线性算子走编译内核。"""

    @pytest.fixture(scope="class")
    def full_model_run(self, tokenizer) -> _FullModelRun:
        """编译、装载并执行一次全模型，再算单卡 PyTorch 的参考。"""
        model = _load(MODEL_DIR)
        prompt_ids = tokenizer(PROMPT, return_tensors="pt")["input_ids"][0].tolist()
        hw, hardware = _hardware(FULL_MODEL_DPUS)
        reset_route_counts()
        compiled = compile_llama2(
            model, _strategy(FULL_MODEL_DPUS, FULL_MODEL_STAGES, NUM_LAYERS),
            prefill_seq_len=len(prompt_ids), max_seq=MAX_SEQ,
            hw=hw, hardware=hardware, kv_dtype_bytes=KV_DTYPE_BYTES,
        )
        backend = NumpyBackend(NumpyBackendConfig(
            num_dpus=FULL_MODEL_DPUS, mram_bytes_per_dpu=hw.mram_bytes))
        register_all(backend, use_compiled_linear=True)
        load_weights(compiled, backend)
        compiled.state.valid_len = 0
        prefill_logits, generated, _ = _orchestrator_run(
            compiled, backend, prompt_ids, FULL_DECODE_STEPS)

        prompt = torch.tensor([prompt_ids], dtype=torch.long)
        ref_prefill_logits = model(
            input_ids=prompt, attention_mask=causal_mask_of(len(prompt_ids)),
            use_cache=False).logits
        ref_out = model.generate(
            input_ids=prompt, max_new_tokens=FULL_DECODE_STEPS, do_sample=False,
            output_scores=True, return_dict_in_generate=True)
        run = _FullModelRun(
            compiled=compiled, backend=backend, prompt_ids=prompt_ids,
            prefill_logits=prefill_logits, generated=generated,
            ref_prefill_logits=ref_prefill_logits,
            ref_ids=ref_out.sequences[0].tolist(), ref_scores=ref_out.scores,
            ref_text=tokenizer.decode(ref_out.sequences[0], skip_special_tokens=True),
            ref_past=ref_out.past_key_values,
        )
        yield run
        # 类内用例一结束就释放 62GB 模型与 64 台 DPU 的内存，不与后面的截断用例叠峰。
        # pytest 要等清理函数返回才丢弃夹具的返回值，所以这里先把它持有的大对象摘掉。
        run.compiled = None
        run.backend = None
        del model, compiled, backend, ref_out, run
        gc.collect()

    def test_full_model_prefill_logits_match_torch(self, full_model_run) -> None:
        """全模型 prefill 的 logits 与单卡 PyTorch 逐元素对齐，各位置的 argmax 除打平位外一致。"""
        run = full_model_run
        _assert_logits_close(run.prefill_logits[0], run.ref_prefill_logits[0], "全模型 prefill")
        ours_top = run.prefill_logits[0].argmax(-1)
        ref_top = run.ref_prefill_logits[0].argmax(-1)
        ties = 0
        for pos in range(len(ours_top)):
            if ours_top[pos] == int(ref_top[pos]):
                continue
            # 参考 top-2 间距小于 0.1 的位置算打平，取 top-2 里任何一个都算一致。
            top2 = torch.topk(run.ref_prefill_logits[0, pos].float(), 2)
            gap = float(top2.values[0] - top2.values[1])
            assert gap < _TIE_GAP and int(ours_top[pos]) in (
                int(top2.indices[0]), int(top2.indices[1])), (
                f"prefill 第 {pos} 个位置 argmax 不一致且不是打平位："
                f"ours={int(ours_top[pos])} ref={int(ref_top[pos])} top-2 间距 {gap:.4f}")
            ties += 1
        print(f"prefill 共 {len(ours_top)} 个位置，其中打平位 {ties} 个")

    def test_full_model_greedy_decode_matches_hf_generate(self, full_model_run, tokenizer) -> None:
        """8 步贪心解码与 model.generate 逐个一致，打平步的判法与 llama2 自然语言用例相同。"""
        run = full_model_run
        # 参考必须真跑满 8 步，否则“解码 8 步”的对拍前提不成立。
        assert len(run.ref_scores) == FULL_DECODE_STEPS, len(run.ref_scores)
        our_ids = run.prompt_ids + run.generated
        _assert_tokens_match_hf(
            run.generated, run.ref_ids, run.ref_scores, len(run.prompt_ids),
            our_ids, tokenizer.decode(our_ids, skip_special_tokens=True), run.ref_text)

    def test_full_model_kv_region_matches_hf_cache(self, full_model_run) -> None:
        """首、中、末三层的 KV 区与 HF 缓存逐台逐头对齐。

        atol=0.24 是 Qwen3-32B 专用口径（用户批准），rtol 仍是 2e-2；llama2 的用例沿用
        atol=3e-2，不随 Qwen3 调整。依据是 64 层 fp16 累积舍入的实测分布：末层 V 区的
        最大绝对偏差，编排器对 HF 是 0.2544，PyTorch 的 fp16 对 fp32 是 0.2342，HF 的
        eager 对 sdpa 是 0.3828。
        """
        run = full_model_run
        cache = PIMStaticKVCache(run.backend, run.compiled.kv_specs,
                                 wram_budget_bytes=2**20)
        # 编排器与 generate 都在最后一个 token 处停下：它只产出、不再前向，
        # 所以两边 KV 的有效长度相同，都是提示词长度加解码步数减一。
        total_len = run.ref_past.get_seq_length()
        assert run.compiled.state.valid_len == total_len
        assert total_len == len(run.prompt_ids) + FULL_DECODE_STEPS - 1
        for layer in (0, NUM_LAYERS // 2, NUM_LAYERS - 1):
            ref_k = run.ref_past.layers[layer].keys
            ref_v = run.ref_past.layers[layer].values
            owners = [dpu_id for dpu_id, spec in run.compiled.kv_specs.items()
                      if layer in spec.layers]
            assert len(owners) == FULL_MODEL_DPUS // FULL_MODEL_STAGES
            for dpu_id in owners:
                for head in run.compiled.kv_specs[dpu_id].kv_heads:
                    k_tile, v_tile = cache.read_tile(layer, dpu_id, head, 0, total_len)
                    ref_k_head = ref_k[0, head].numpy().astype(np.float32)
                    ref_v_head = ref_v[0, head].numpy().astype(np.float32)
                    assert np.allclose(k_tile.astype(np.float32), ref_k_head,
                                       rtol=2e-2, atol=0.24), (
                        f"layer{layer} dpu{dpu_id} head{head} K 区不匹配: max diff "
                        f"{np.abs(k_tile.astype(np.float32) - ref_k_head).max()}")
                    assert np.allclose(v_tile.astype(np.float32), ref_v_head,
                                       rtol=2e-2, atol=0.24), (
                        f"layer{layer} dpu{dpu_id} head{head} V 区不匹配: max diff "
                        f"{np.abs(v_tile.astype(np.float32) - ref_v_head).max()}")

    def test_full_model_memory_footprint_matches_hand_values(self, full_model_run) -> None:
        """每台权重字节与每 token 的 KV 字节等于手推值，三区地址无重叠，容量不超预算。"""
        strategy = full_model_run.compiled.strategy
        for stage in range(strategy.num_stages):
            if stage == 0:
                expected = _WEIGHT_BYTES_FIRST_STAGE
            elif stage == strategy.num_stages - 1:
                expected = _WEIGHT_BYTES_LAST_STAGE
            else:
                expected = _WEIGHT_BYTES_MIDDLE_STAGE
            for dpu_id in strategy.dpus_of_stage(stage):
                plan = full_model_run.compiled.mem_plans[dpu_id]
                assert plan.kv_base == expected, (
                    f"stage{stage} dpu{dpu_id} 权重字节 {plan.kv_base}，手推值 {expected}")
                # 每 token 的 KV 字节：每层 512，每段 8 层共 4096。
                spec = full_model_run.compiled.kv_specs[dpu_id]
                kv_per_token = kv_bytes(spec) // spec.max_seq
                assert kv_per_token // len(spec.layers) == _KV_BYTES_PER_LAYER_PER_TOKEN == 512
                assert kv_per_token == _KV_BYTES_PER_STAGE_PER_TOKEN == 4096
                assert spec.kv_allocated_bytes >= kv_bytes(spec)  # 对齐填充只会多占
                # 三区依次是权重区、KV 区与激活区，前一段的末尾不超过后一段的基址。
                assert max(plan.weight.values()) < plan.kv_base
                assert plan.kv_base + spec.kv_allocated_bytes == plan.act_base
                assert plan.act_base <= plan.total
                for offsets in (plan.act_prefill, plan.act_decode):
                    for offset in offsets.values():
                        assert plan.act_base <= offset < plan.total
                assert plan.total <= MRAM_BYTES

    def test_full_model_compiled_linear_has_no_fallback(self, full_model_run) -> None:
        """线性算子走编译内核，整次运行没有任何算子退回 numpy 实现。"""
        _assert_no_fallback("tp8_pp8 全模型")


def _truncated_strategy_params():
    """真权重截断到 4 层的三类代表策略：纯张量、混合、纯流水。"""
    params = []
    for num_dpus, num_stages in ((2, 1), (4, 2), (2, 2)):
        strategy = _strategy(num_dpus, num_stages, TRUNCATED_LAYERS)
        params.append(pytest.param(strategy, id=strategy.name))
    return params


@pytest.fixture(scope="module")
def truncated_model_dir(tmp_path_factory) -> Path:
    """真权重截断到前 4 层，按 fp16 存进临时目录。"""
    out_dir = tmp_path_factory.mktemp("qwen3-32b-truncated4")
    _save_truncated_real_weights(MODEL_DIR, TRUNCATED_LAYERS, out_dir)
    return out_dir


@pytest.fixture(scope="module")
def truncated4(truncated_model_dir):
    """装载截断模型并算好单卡 PyTorch 的参考，三种切分共用。"""
    model = _load(truncated_model_dir)
    return model, _torch_greedy_reference(model, _prompt_ids(), TRUNCATED_DECODE_STEPS)


@pytest.mark.parametrize("strategy", _truncated_strategy_params())
def test_truncated_real_weights_match_torch_under_three_shardings(
    strategy, truncated4
) -> None:
    """真权重截断到 4 层：三类切分下 prefill 与 decode 的 logits、贪心 token 都与单卡 PyTorch 一致。"""
    model, reference = truncated4
    prompt_ids = _prompt_ids()
    hw, hardware = _hardware(strategy.num_dpus)
    reset_route_counts()
    compiled = compile_llama2(
        model, strategy, prefill_seq_len=SEQ_LEN, max_seq=MAX_SEQ,
        hw=hw, hardware=hardware, kv_dtype_bytes=KV_DTYPE_BYTES,
    )
    backend = NumpyBackend(NumpyBackendConfig(
        num_dpus=strategy.num_dpus, mram_bytes_per_dpu=hw.mram_bytes))
    register_all(backend)
    load_weights(compiled, backend)
    compiled.state.valid_len = 0
    prefill_logits, generated, step_logits = _orchestrator_run(
        compiled, backend, prompt_ids, TRUNCATED_DECODE_STEPS)
    ref_prefill, ref_tokens, ref_step_logits, _ = reference

    _assert_logits_close(prefill_logits[0], ref_prefill[0], f"{strategy.name} prefill")
    assert generated == ref_tokens, (
        f"策略 {strategy.name} 解码序列偏离单卡 PyTorch: {generated} vs {ref_tokens}")
    for step, (ours, theirs) in enumerate(zip(step_logits, ref_step_logits)):
        _assert_logits_close(ours, theirs, f"{strategy.name} decode 第 {step} 步")
    _assert_no_fallback(f"截断 4 层 {strategy.name}")


def test_layer0_real_weight_qnorm_reverse_control(tmp_path_factory) -> None:
    """反向对照：只装载第 0 层真权重，去掉 q_norm 后偏差必须超过 0.2，证明对拍有分辨力。"""
    model_dir = tmp_path_factory.mktemp("qwen3-32b-layer0")
    _save_truncated_real_weights(MODEL_DIR, 1, model_dir)
    model = _load(model_dir)
    prompt_ids = _prompt_ids()
    ref = model(
        input_ids=torch.tensor([prompt_ids], dtype=torch.long),
        attention_mask=causal_mask_of(SEQ_LEN), use_cache=False).logits
    # 参考算完之后再把各层 q_norm 换成恒等。
    model.model.layers[0].self_attn.q_norm = torch.nn.Identity()
    strategy = _strategy(2, 1, 1)
    hw, hardware = _hardware(strategy.num_dpus)
    compiled = compile_llama2(
        model, strategy, prefill_seq_len=SEQ_LEN, max_seq=MAX_SEQ,
        hw=hw, hardware=hardware, kv_dtype_bytes=KV_DTYPE_BYTES,
    )
    backend = NumpyBackend(NumpyBackendConfig(
        num_dpus=strategy.num_dpus, mram_bytes_per_dpu=hw.mram_bytes))
    register_all(backend)
    load_weights(compiled, backend)
    compiled.state.valid_len = 0
    ours, _, _ = _orchestrator_run(compiled, backend, prompt_ids, 1)
    diff = np.abs(ours[0].astype(np.float32) - ref[0].numpy().astype(np.float32))
    print(f"去掉 q_norm 后 prefill 最大偏差 {diff.max():.4f}、平均偏差 {diff.mean():.5f}")
    assert diff.max() > 0.2, (
        f"去掉 q_norm 后偏差仍然只有 {diff.max():.4f}，对拍分辨不出逐头归一化")
