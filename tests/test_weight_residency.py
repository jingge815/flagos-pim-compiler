"""部署常驻位宽：契约、规格标注、内存规划折算与编排器拒绝。"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from contracts.dtypes import WeightResidency, residency_bytes
from contracts.graph_meta import SPEC_META_KEY
from graph.partition import partition_graph
from graph.spec_prop import propagate_specs
from memory.mem_planner import _pack_weights, weight_bytes
from runtime.compile import write_weight_shards
from tests.test_spec_prop import _appendix_a_config, _appendix_a_graph


def _built(residency: WeightResidency | None):
    gm, nodes = _appendix_a_graph()
    partition_graph(gm)
    propagate_specs(gm, _appendix_a_config(), weight_residency=residency)
    return gm, nodes


def test_bits_for_classifies_llama_weights() -> None:
    policy = WeightResidency()
    assert policy.bits_for("model.layers.3.self_attn.q_proj.weight") == 4
    assert policy.bits_for("model.layers.3.mlp.down_proj.weight") == 4
    assert policy.bits_for("lm_head.weight") == 8
    assert policy.bits_for("model.embed_tokens.weight") == 8
    assert policy.bits_for("model.layers.3.input_layernorm.weight") is None
    assert policy.bits_for("model.norm.weight") is None


def test_residency_bytes_rounds_up_per_tensor() -> None:
    assert residency_bytes(12, 4) == 6
    assert residency_bytes(7, 4) == 4
    assert residency_bytes(9, 8) == 9


def test_payload_roundtrip_and_validation() -> None:
    policy = WeightResidency(linear=4, lm_head=8, embedding=4)
    assert WeightResidency.from_payload(policy.to_payload()) == policy
    with pytest.raises(ValueError, match="三个键"):
        WeightResidency.from_payload({"linear": 4, "lm_head": 8, "embedding": 8, "x": 4})
    with pytest.raises(ValueError, match="不在"):
        WeightResidency.from_payload({**policy.to_payload(), "linear": 16})


def test_spec_rejects_residency_outside_pinned_dpu_weights() -> None:
    gm, nodes = _built(WeightResidency())
    host_spec = nodes["x"].meta[SPEC_META_KEY]
    with pytest.raises(ValueError, match="常驻 DPU 的权重"):
        replace(host_spec, residency_bits=4).validate()
    w1 = nodes["w1"].meta[SPEC_META_KEY]
    with pytest.raises(ValueError, match="不在"):
        replace(w1, residency_bits=16).validate()


def test_propagate_specs_stamps_residency_only_with_policy() -> None:
    gm, nodes = _built(None)
    assert nodes["w1"].meta[SPEC_META_KEY].residency_bits is None
    gm, nodes = _built(WeightResidency())
    assert nodes["w1"].meta[SPEC_META_KEY].residency_bits == 4
    assert nodes["w2"].meta[SPEC_META_KEY].residency_bits == 4
    # 激活与输入不带常驻位宽。
    assert nodes["y1"].meta[SPEC_META_KEY].residency_bits is None


def test_pack_weights_shrinks_zone_by_residency_bits() -> None:
    (gm1, nodes1), (gm2, nodes2) = _built(WeightResidency()), _built(WeightResidency())
    # 附录 A 图两张：w1 本地 (3,4)、w2 本地 (4,3)，各 12 个元素。
    for nodes in (nodes1, nodes2):
        nodes["w2"].meta[SPEC_META_KEY].residency_bits = 8
    _, total = _pack_weights(0, list(gm1.graph.nodes), list(gm2.graph.nodes), align=1)
    # 12 个元素 4 位占 6 字节，8 位占 12 字节。
    assert total == 6 + 12
    (gm1, nodes1), (gm2, nodes2) = _built(None), _built(None)
    _, total = _pack_weights(0, list(gm1.graph.nodes), list(gm2.graph.nodes), align=1)
    assert total == 48 + 48


def test_weight_bytes_follows_spec_bits() -> None:
    _, nodes = _built(WeightResidency())
    spec = nodes["w1"].meta[SPEC_META_KEY]
    assert weight_bytes(spec.shard_map[0], spec) == 6
    spec.residency_bits = None
    assert weight_bytes(spec.shard_map[0], spec) == 48


def test_write_weight_shards_refuses_compressed_residency() -> None:
    gm, nodes = _built(WeightResidency())
    plans = {0: SimpleNamespace(weight={nodes["w1"].target: 0})}
    with pytest.raises(ValueError, match="压缩常驻的蓝图只用于仿真评估"):
        write_weight_shards(gm, plans, backend=None)
