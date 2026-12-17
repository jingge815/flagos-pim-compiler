"""验证 DPU、层和张量并行宽度的切分关系。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from graph.strategy import (
    LLAMA_WEIGHT_RULES,
    ShardStrategy,
    format_strategy,
    llama_strategies,
    llama_strategy,
)

# Llama-2-7B 结构参数。
LLAMA2_7B = dict(
    num_heads=32, num_kv_heads=32, intermediate_size=11008, vocab_size=32000, num_layers=32
)


def test_tensor_parallel_covers_every_dpu_in_one_stage() -> None:
    """验证单流水段包含全部 DPU 和层。"""
    strategy = ShardStrategy(name="tp8", num_dpus=8, num_stages=1)

    assert strategy.tp_width == 8
    assert strategy.kind == "tensor"
    assert strategy.dpus_of_stage(0) == (0, 1, 2, 3, 4, 5, 6, 7)
    for layer in range(32):
        assert strategy.dpus_of_layer(layer, 32) == tuple(range(8))
        assert strategy.stage_of_layer(layer, 32) == 0
    assert strategy.layers_of_dpu(3, 32) == list(range(32))


def test_pure_pipeline_gives_each_dpu_one_stage_and_a_layer_slice() -> None:
    """tp_width=1：8 stage × 1 台，32 层每台 4 层，段内不切。"""
    strategy = ShardStrategy(name="pp8", num_dpus=8, num_stages=8)

    assert strategy.tp_width == 1
    assert strategy.kind == "pipeline"
    assert strategy.dpus_of_layer(0, 32) == (0,)
    assert strategy.dpus_of_layer(3, 32) == (0,)
    assert strategy.dpus_of_layer(4, 32) == (1,)
    assert strategy.dpus_of_layer(31, 32) == (7,)
    assert strategy.layers_of_dpu(0, 32) == [0, 1, 2, 3]
    assert strategy.layers_of_dpu(7, 32) == [28, 29, 30, 31]


def test_hybrid_splits_layers_across_stages_and_tensors_within() -> None:
    """2 stage × tp4：前 16 层在 dpu0-3、后 16 层在 dpu4-7。"""
    strategy = ShardStrategy(name="tp4_pp2", num_dpus=8, num_stages=2)

    assert (strategy.tp_width, strategy.kind) == (4, "hybrid")
    assert strategy.dpus_of_layer(0, 32) == (0, 1, 2, 3)
    assert strategy.dpus_of_layer(15, 32) == (0, 1, 2, 3)
    assert strategy.dpus_of_layer(16, 32) == (4, 5, 6, 7)
    assert strategy.layers_of_dpu(2, 32) == list(range(16))
    assert strategy.layers_of_dpu(6, 32) == list(range(16, 32))


@pytest.mark.parametrize("num_stages", [1, 2, 4, 8])
def test_partition_is_exact_every_dpu_and_layer_belongs_to_one_stage(num_stages: int) -> None:
    """划分自洽性：stage 的 DPU 集合两两不交且并集为全体；层同理。"""
    strategy = ShardStrategy(name="s", num_dpus=8, num_stages=num_stages)

    seen_dpus: list[int] = []
    seen_layers: list[int] = []
    for stage in range(num_stages):
        seen_dpus.extend(strategy.dpus_of_stage(stage))
        seen_layers.extend(strategy.layers_of_stage(stage, 32))
    assert sorted(seen_dpus) == list(range(8))  # 无重复、无遗漏
    assert sorted(seen_layers) == list(range(32))
    # DPU 与流水段的双向映射。
    for dpu_id in range(8):
        stage = strategy.stage_of_dpu(dpu_id)
        assert dpu_id in strategy.dpus_of_stage(stage)
        assert strategy.layers_of_dpu(dpu_id, 32) == strategy.layers_of_stage(stage, 32)


def test_physical_dpu_ids_are_grouped_in_given_order() -> None:
    """自定义物理编号：按 dpu_ids 的顺序切段，不重排。"""
    strategy = ShardStrategy(name="s", num_dpus=4, num_stages=2, dpu_ids=(5, 2, 7, 3))

    assert strategy.dpus_of_stage(0) == (5, 2)
    assert strategy.dpus_of_stage(1) == (7, 3)
    assert strategy.stage_of_dpu(2) == 0
    assert strategy.stage_of_dpu(7) == 1


@pytest.mark.parametrize("dpu_ids", [(), (2,), (2, 2), (2, -1)])
def test_invalid_physical_dpu_ids_are_rejected(dpu_ids: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="dpu_ids"):
        ShardStrategy(name="s", num_dpus=2, dpu_ids=dpu_ids)


def test_num_stages_must_divide_num_dpus() -> None:
    """每个 stage 必须持同样多的 DPU，否则各段算力不等、切分契约无从表达。"""
    with pytest.raises(ValueError, match="不能整除 num_dpus"):
        ShardStrategy(name="s", num_dpus=8, num_stages=3)


def test_num_stages_must_divide_num_layers() -> None:
    """层数不整除时各 stage 层数不等，权重/KV 分布随之不均——抛错不静默取整。"""
    strategy = ShardStrategy(name="s", num_dpus=8, num_stages=8)
    with pytest.raises(ValueError, match="不能被 num_stages"):
        strategy.stage_of_layer(0, 30)


@pytest.mark.parametrize("bad", [(-1, 32), (32, 32), (0, 0)])
def test_out_of_range_layer_is_rejected(bad: tuple[int, int]) -> None:
    strategy = ShardStrategy(name="s", num_dpus=8, num_stages=2)
    with pytest.raises(ValueError):
        strategy.stage_of_layer(*bad)


def test_out_of_range_stage_is_rejected() -> None:
    strategy = ShardStrategy(name="s", num_dpus=8, num_stages=2)
    with pytest.raises(ValueError, match="stage=2 越界"):
        strategy.dpus_of_stage(2)


# Llama 策略构造和枚举。


def test_llama_strategy_carries_the_megatron_pairing() -> None:
    strategy = llama_strategy(8, num_stages=2, **LLAMA2_7B)

    assert strategy.weight_rules == LLAMA_WEIGHT_RULES
    assert strategy.match("model.layers.0.self_attn.q_proj.weight") == "col"
    assert strategy.match("model.layers.0.self_attn.o_proj.weight") == "row"
    assert strategy.match("model.layers.0.input_layernorm.weight") is None


def test_llama_strategy_validates_contract_against_tp_width_not_num_dpus() -> None:
    """验证 Llama 维度按每个流水段的张量并行宽度校验。"""
    kwargs = dict(num_heads=4, num_kv_heads=4, intermediate_size=176, vocab_size=32000, num_layers=8)

    with pytest.raises(ValueError, match="num_heads=4 不能被 tp_width=8 整除"):
        llama_strategy(8, num_stages=1, **kwargs)

    strategy = llama_strategy(8, num_stages=4, **kwargs)
    assert strategy.tp_width == 2


def test_llama_strategy_rejects_non_power_of_two_tp_width() -> None:
    with pytest.raises(ValueError, match="tp_width=3 不是 2 的整数次幂"):
        llama_strategy(6, num_stages=2, **{**LLAMA2_7B, "num_layers": 32})


def test_llama_strategies_enumerates_four_points_for_llama2_7b() -> None:
    """真实 7B / 8 DPU 的搜索空间：tp8、tp4×pp2、tp2×pp4、tp1×pp8。"""
    strategies = llama_strategies(8, **LLAMA2_7B)

    assert [(s.num_stages, s.tp_width) for s in strategies] == [(1, 8), (2, 4), (4, 2), (8, 1)]
    assert [s.kind for s in strategies] == ["tensor", "hybrid", "hybrid", "pipeline"]
    assert [s.name for s in strategies] == ["tp8_pp1", "tp4_pp2", "tp2_pp4", "tp1_pp8"]


def test_llama_strategies_skips_contract_violating_stage_counts() -> None:
    """验证策略枚举排除无法均分层数的流水段数量。"""
    wide = llama_strategies(4, num_heads=4, num_kv_heads=4, intermediate_size=128,
                            vocab_size=128, num_layers=4)
    assert [s.num_stages for s in wide] == [1, 2, 4]

    narrow = llama_strategies(4, num_heads=4, num_kv_heads=4, intermediate_size=128,
                              vocab_size=128, num_layers=2)
    assert [s.num_stages for s in narrow] == [1, 2]  # 2 层不能均分到 4 个流水段。


def test_llama_strategies_raises_when_nothing_is_legal() -> None:
    with pytest.raises(ValueError, match="没有任何契约内的切分策略"):
        llama_strategies(8, num_heads=1, num_kv_heads=1, intermediate_size=1,
                         vocab_size=1, num_layers=1)


def test_format_strategy_is_readable() -> None:
    text = format_strategy(llama_strategy(8, num_stages=4, **LLAMA2_7B), 32)

    assert "4 stage × tp2" in text
    assert "stage0: dpus=[0, 1] layers=[0..7]（8 层）" in text
    assert "stage3: dpus=[6, 7] layers=[24..31]（8 层）" in text


# --- DP 副本维度（R8 多 batch 并行：副本 × 现有 TP/PP 正交组合） --------------------


def test_replicas_default_one_keeps_legacy_identity() -> None:
    """缺省 replicas=1：total_dpus==num_dpus、副本 0 即原 DPU 集，等价现状。"""
    strategy = ShardStrategy(name="tp2", num_dpus=2, num_stages=1)

    assert strategy.replicas == 1
    assert strategy.total_dpus == 2
    assert strategy.dpus_of_replica(0) == (0, 1)


def test_replicas_partition_physical_dpus_into_disjoint_blocks() -> None:
    """G 副本各持一段连续物理 DPU 块：offset 不重叠、并集=total_dpus。"""
    strategy = ShardStrategy(name="tp2_dp2", num_dpus=2, num_stages=1, replicas=2)

    assert strategy.total_dpus == 4
    assert strategy.dpus_of_replica(0) == (0, 1)
    assert strategy.dpus_of_replica(1) == (2, 3)
    blocks = [strategy.dpus_of_replica(g) for g in range(strategy.replicas)]
    flat = [d for block in blocks for d in block]
    assert len(flat) == len(set(flat)), "副本 DPU 块必须互不重叠"
    assert sorted(flat) == list(range(strategy.total_dpus))


def test_replicas_reject_non_positive_and_overlapping_dpu_ids() -> None:
    """replicas<=0 拒绝；replicas>1 时 dpu_ids 越界（块会重叠）拒绝。"""
    with pytest.raises(ValueError):
        ShardStrategy(name="bad", num_dpus=2, num_stages=1, replicas=0)
    # dpu_ids 跨出 [0,num_dpus) 时 +g*num_dpus 的块会重叠，必须拒绝。
    with pytest.raises(ValueError):
        ShardStrategy(name="bad", num_dpus=2, num_stages=1, replicas=2,
                      dpu_ids=(2, 3))
    with pytest.raises(ValueError):
        ShardStrategy(name="tp2_dp2", num_dpus=2, num_stages=1, replicas=2
                      ).dpus_of_replica(2)


def test_llama_strategy_with_replicas_names_and_formats() -> None:
    """llama_strategy 透传 replicas：策略名带 dp 后缀（缺省不带）、format 可读。"""
    plain = llama_strategy(8, num_stages=4, **LLAMA2_7B)
    dipped = llama_strategy(8, num_stages=4, replicas=2, **LLAMA2_7B)

    assert plain.name == "tp2_pp4"
    assert dipped.name == "tp2_pp4_dp2"
    assert dipped.total_dpus == 16
    # 段/层归属仍是每副本视角：dpus_of_stage 返回副本 0 的物理块。
    assert dipped.dpus_of_stage(0) == (0, 1)
    text = format_strategy(dipped, 32)
    assert "DP 副本 ×2（物理 16 DPU" in text


@pytest.mark.parametrize("stages,tp", [(2, 16), (4, 8), (8, 4)])
def test_32core_pp2_pp4_pp8_tp_widths(stages: int, tp: int) -> None:
    """固定 32 核时，2/4/8 级流水的张量并行宽度为 16/8/4。"""
    strategy = llama_strategy(32, num_stages=stages, **LLAMA2_7B)
    assert strategy.num_dpus == 32
    assert strategy.num_stages == stages
    assert strategy.tp_width == tp
    assert strategy.kind == "hybrid"


def test_phase_bench_32core_configs_are_consistent() -> None:
    """三份 32 核配置的 DPU 数、流水级数与 sidecar/输出目录命名一致。"""
    import yaml

    root = Path(__file__).parent.parent / "examples" / "tune"
    expected = {
        "phase_bench_32c_tp16_pp2.yaml": (2, "tp16_pp2"),
        "phase_bench_32c_tp8_pp4.yaml": (4, "tp8_pp4"),
        "phase_bench_32c_tp4_pp8.yaml": (8, "tp4_pp8"),
    }
    for name, (stages, suffix) in expected.items():
        config = yaml.safe_load((root / name).read_text())
        assert config["space"]["strategy"]["num_dpus"] == [32]
        assert config["space"]["strategy"]["num_stages"] == [stages]
        assert config["simulation"]["vendor_phase_file"].endswith(
            f"_{suffix}.json")
        assert config["output"]["dir"].endswith(f"strategy-32c-{suffix}")
        from contracts.hardware_profile import load_profile
        profile = load_profile(
            (root / config["profile"]["path"]).resolve())
        assert profile.num_pim_devices * profile.clusters_per_device == 32
