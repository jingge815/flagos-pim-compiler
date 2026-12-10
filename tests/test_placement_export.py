"""验证图编译器放置结果写入 GeneSim IR 的逻辑。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from torch.fx import GraphModule
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).parent.parent))

from graph.partition import partition_graph
from graph.spec_prop import propagate_specs
from graph.strategy import llama_strategy
from genesim_bridge.placement_export import export_placement_to_genesim
from tests.test_partition import _FixedMaskLlama

NUM_DPUS = 4
HIDDEN_SIZE = 64
INTERMEDIATE_SIZE = 176
NUM_HEADS = 4
REPO_ROOT = Path(__file__).resolve().parent.parent


def _tiny_llama_at_batch(batch: int) -> GraphModule:
    """同款 tiny 模型按 [batch, S] 导出：batch 维进图后同链标注与传播。"""
    sequence_length = 16
    torch.manual_seed(0)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32000,
            hidden_size=HIDDEN_SIZE,
            intermediate_size=INTERMEDIATE_SIZE,
            num_hidden_layers=1,
            num_attention_heads=NUM_HEADS,
            num_key_value_heads=NUM_HEADS,
            max_position_embeddings=sequence_length,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()
    input_ids = (
        torch.arange(sequence_length, dtype=torch.long)
        .unsqueeze(0).repeat(batch, 1)
    )
    blocked = torch.triu(torch.ones(sequence_length, sequence_length, dtype=torch.bool), diagonal=1)
    causal_mask = torch.zeros((1, 1, sequence_length, sequence_length), dtype=torch.float32)
    causal_mask.masked_fill_(blocked, torch.finfo(causal_mask.dtype).min)
    gm = torch.export.export(
        _FixedMaskLlama(model), (input_ids, causal_mask), strict=True
    ).module()
    partition_graph(gm)
    shard_config = llama_strategy(
        NUM_DPUS,
        num_stages=1,
        num_heads=NUM_HEADS,
        num_kv_heads=NUM_HEADS,
        intermediate_size=INTERMEDIATE_SIZE,
        vocab_size=32000,
        num_layers=1,
    )
    propagate_specs(gm, shard_config)
    return gm


@pytest.fixture(scope="module")
def annotated_tiny_llama() -> GraphModule:
    sequence_length = 16
    torch.manual_seed(0)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32000,
            hidden_size=HIDDEN_SIZE,
            intermediate_size=INTERMEDIATE_SIZE,
            num_hidden_layers=1,
            num_attention_heads=NUM_HEADS,
            num_key_value_heads=NUM_HEADS,
            max_position_embeddings=sequence_length,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()
    input_ids = torch.arange(sequence_length, dtype=torch.long).unsqueeze(0)
    blocked = torch.triu(torch.ones(sequence_length, sequence_length, dtype=torch.bool), diagonal=1)
    causal_mask = torch.zeros((1, 1, sequence_length, sequence_length), dtype=torch.float32)
    causal_mask.masked_fill_(blocked, torch.finfo(causal_mask.dtype).min)
    gm = torch.export.export(
        _FixedMaskLlama(model), (input_ids, causal_mask), strict=True
    ).module()
    partition_graph(gm)
    shard_config = llama_strategy(
        NUM_DPUS,
        num_stages=1,
        num_heads=NUM_HEADS,
        num_kv_heads=NUM_HEADS,
        intermediate_size=INTERMEDIATE_SIZE,
        vocab_size=32000,
        num_layers=1,
    )
    propagate_specs(gm, shard_config)
    return gm


GQA_NUM_HEADS = 8
GQA_NUM_KV_HEADS = 4
GQA_TP_WIDTH = 2
GQA_HIDDEN_SIZE = 64
GQA_INTERMEDIATE_SIZE = 176


@pytest.fixture(scope="module")
def annotated_gqa_llama() -> GraphModule:
    """分组查询注意力的小模型：k/v 头数少于 q，三者本地宽度并不相同。"""
    sequence_length = 16
    torch.manual_seed(0)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32000,
            hidden_size=GQA_HIDDEN_SIZE,
            intermediate_size=GQA_INTERMEDIATE_SIZE,
            num_hidden_layers=1,
            num_attention_heads=GQA_NUM_HEADS,
            num_key_value_heads=GQA_NUM_KV_HEADS,
            max_position_embeddings=sequence_length,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()
    input_ids = torch.arange(sequence_length, dtype=torch.long).unsqueeze(0)
    blocked = torch.triu(
        torch.ones(sequence_length, sequence_length, dtype=torch.bool), diagonal=1
    )
    causal_mask = torch.zeros(
        (1, 1, sequence_length, sequence_length), dtype=torch.float32
    )
    causal_mask.masked_fill_(blocked, torch.finfo(causal_mask.dtype).min)
    gm = torch.export.export(
        _FixedMaskLlama(model), (input_ids, causal_mask), strict=True
    ).module()
    partition_graph(gm)
    # tp_width=2：GQA 下 num_kv_heads=4 也能被整除。
    strategy = llama_strategy(
        GQA_TP_WIDTH,
        num_stages=1,
        num_heads=GQA_NUM_HEADS,
        num_kv_heads=GQA_NUM_KV_HEADS,
        intermediate_size=GQA_INTERMEDIATE_SIZE,
        vocab_size=32000,
        num_layers=1,
    )
    propagate_specs(gm, strategy)
    return gm


# 每层的七个投影各自一个 GEMM，与当前 model_parser 的产出一致。每个 GEMM 的身份
# 由 IR 自带的 `semantic_role` 给出。
#
# op_id 的升序**故意不等于** _ROLE_TO_WEIGHT_PATTERN 的声明顺序：导出侧必须按
# 语义标签匹配，如果退回"按 subgraph 顺序 zip"，这里就会把 down_proj 的分片宽度
# 套到 q_proj 上，测试随即失败。顺序一致的 fixture 测不出这个区别。
_FIXTURE_GEMM_ROLES = (
    (0, "down_proj"),
    (4, "up_proj"),
    (5, "gate_proj"),
    (7, "o_proj"),
    (8, "v_proj"),
    (9, "k_proj"),
    (10, "q_proj"),
)


def _write_fixture_ir(
    path: Path, *, roles: dict[int, str] | None = None,
    lm_head: bool = False,
) -> None:
    """写入每层七个 GEMM 加注意力算子的最小 GeneSim IR。

    GEMM 的身份由 `semantic_role` 给出，导出侧按它匹配，不依赖 subgraph 里的出现
    顺序——所以这里故意把 op_id 打散排列。`roles` 可覆盖默认标签，用于构造标签
    缺失或未知的负例。
    """
    role_by_id = dict(_FIXTURE_GEMM_ROLES) if roles is None else roles
    gemm_ids = set(role_by_id)
    # 每个投影的全局形状 (in_features, out_features)，与真实 IR 的口径一致：
    # 导出侧要读它的前导符号维 Tq 来拼本地分片形状。
    global_features = {
        "q_proj": (HIDDEN_SIZE, HIDDEN_SIZE),
        "k_proj": (HIDDEN_SIZE, HIDDEN_SIZE),
        "v_proj": (HIDDEN_SIZE, HIDDEN_SIZE),
        "o_proj": (HIDDEN_SIZE, HIDDEN_SIZE),
        "gate_proj": (HIDDEN_SIZE, INTERMEDIATE_SIZE),
        "up_proj": (HIDDEN_SIZE, INTERMEDIATE_SIZE),
        "down_proj": (INTERMEDIATE_SIZE, HIDDEN_SIZE),
    }
    operators = []
    for op_id in range(11):
        role = ""
        in_shapes: list = []
        out_shapes: list = []
        if op_id in gemm_ids:
            op_type, hint = "GEMM", "gpu"
            role = role_by_id[op_id]
            # 负例里 role 可能是空串或未知名字，此时退回 hidden_size 的方阵——
            # 那些用例在读形状之前就该报错，形状取值不影响结论。
            in_features, out_features = global_features.get(
                role, (HIDDEN_SIZE, HIDDEN_SIZE)
            )
            in_shapes = [["Tq", in_features]]
            out_shapes = [["Tq", out_features]]
        elif op_id == 1:
            op_type, hint = "GEMV_SCORE", "pim"
            in_shapes = [["Tq", HIDDEN_SIZE]]
            out_shapes = [["Tq", HIDDEN_SIZE]]
        elif op_id == 2:
            op_type, hint = "SOFTMAX", "pim"
            in_shapes = [["Tq", HIDDEN_SIZE]]
            out_shapes = [["Tq", HIDDEN_SIZE]]
        elif op_id == 3:
            op_type, hint = "GEMV_CONTEXT", "pim"
            in_shapes = [["Tq", HIDDEN_SIZE]]
            out_shapes = [["Tq", HIDDEN_SIZE]]
        else:
            op_type, hint = "GELU", "cpu"
        operators.append({
            "op_id": op_id, "op_type": op_type, "device_hint": hint,
            "input_shapes": in_shapes, "output_shapes": out_shapes,
            "semantic_role": role,
        })
    if lm_head:
        # 模型级输出头：不属于任何一层，逐层循环看不到它。
        operators.append({
            "op_id": len(operators), "op_type": "GEMM", "device_hint": "gpu",
            "input_shapes": [["Tq", HIDDEN_SIZE]],
            "output_shapes": [["Tq", 32000]],
            "semantic_role": "lm_head",
        })

    # 权重 tensor_id 故意与 semantic_role **不一致**（循环错位一位）。
    #
    # 这一点是必要的：导出侧不再解析 tensor_id，只认 semantic_role。如果让两者
    # 一致，退回按 tensor_id 匹配也能得到同样结果，测试就分辨不出机制换没换——
    # 实测过，那样五个用例全过。错位之后按 tensor_id 匹配会把 down_proj 的分片
    # 宽度套到别的投影上，local_shard_widths 那条断言立刻失败。
    #
    # 真实 IR 里两者本来是一致的，这里的错位纯粹是为了锚定「只读 semantic_role」。
    ordered = sorted(role_by_id.items())
    dependencies = [
        {
            "src_op_id": -1,
            "dst_op_id": op_id,
            "tensor_id": f"layer.0.{ordered[(index + 1) % len(ordered)][1]}.weight",
        }
        for index, (op_id, _role) in enumerate(ordered)
    ]

    ir = {
        "model_id": "tiny-llama-fixture",
        "num_layers": 1,
        "num_heads": NUM_HEADS,
        "head_dim": HIDDEN_SIZE // NUM_HEADS,
        "hidden_size": HIDDEN_SIZE,
        "operators": operators,
        "dependencies": dependencies,
        # 输出头是模型级算子，不能混进层子图。
        "subgraphs": [[
            op["op_id"] for op in operators
            if not (lm_head and op["semantic_role"] == "lm_head")
        ]],
    }
    path.write_text(json.dumps(ir))


def test_gemm_device_hint_overwritten_to_pim(annotated_tiny_llama, tmp_path) -> None:
    ir_path = tmp_path / "base.ir"
    out_ir_path = tmp_path / "placed.ir"
    sidecar_path = tmp_path / "placed_sidecar.json"
    _write_fixture_ir(ir_path)

    sidecar = export_placement_to_genesim(annotated_tiny_llama, ir_path, out_ir_path, sidecar_path)

    placed = json.loads(out_ir_path.read_text())
    ops_by_id = {op["op_id"]: op for op in placed["operators"]}

    for op_id, role in _FIXTURE_GEMM_ROLES:
        assert ops_by_id[op_id]["device_hint"] == "pim", op_id
        entry = sidecar["operators"].get(str(op_id))
        assert entry is not None, op_id
        assert entry["shards"], entry
        for shard in entry["shards"]:
            assert 0 <= shard["dpu_id"] < NUM_DPUS, entry
        # 身份由 semantic_role 确定，与 subgraph 里的出现顺序无关。
        assert entry["semantic_role"] == role
        # 记录的是实际匹配到的 fx 节点，据此可核对 role 落在了正确的权重上。
        assert entry["weight"].endswith(f"{role}.weight")
        assert f"layers.0." in entry["weight"]

    for op_id in (1, 2, 3, 6):
        assert ops_by_id[op_id]["device_hint"] == {
            1: "pim", 2: "pim", 3: "pim", 6: "cpu",
        }[op_id], op_id
        assert str(op_id) not in sidecar["operators"], op_id


def test_collectives_lists_only_unexpanded_cross_dpu_edges(
    annotated_tiny_llama, tmp_path
) -> None:
    """sidecar 只带 GeneSim 没展开的那两类跨 DPU 边。

    all_reduce 已由 GeneSim 的归约节点覆盖，再写一遍会双计；local_slice
    留在 DPU 内部，不产生通信。
    """
    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)

    sidecar = export_placement_to_genesim(
        annotated_tiny_llama, ir_path, tmp_path / "placed.ir",
        tmp_path / "sidecar.json",
    )

    collectives = sidecar["collectives"]
    kinds = {entry["type"] for entry in collectives}
    assert kinds <= {"all_gather", "scatter"}, kinds
    assert kinds == {"all_gather", "scatter"}, kinds
    for entry in collectives:
        assert entry["nbytes"] > 0, entry
        assert entry["dpu_ids"], entry
        assert entry["dpu_ids"] == sorted(set(entry["dpu_ids"])), entry


def test_export_rejects_a_graph_without_input_ids(
    annotated_tiny_llama, tmp_path
) -> None:
    """导出序列长度取自 input_ids，缺了就说清缺的是什么。

    没有这个 placeholder 与有它但没带 val 是两种原因，报错混成一句时，
    现场只能看到「没有 input_ids」，看不出是哪一种。
    """
    from copy import deepcopy

    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)

    # fixture 是 module 级的，改它会污染同文件后面的用例，所以在副本上改。
    renamed = deepcopy(annotated_tiny_llama)
    for node in renamed.graph.nodes:
        if node.op == "placeholder" and node.name == "input_ids":
            node.name = "tokens"
            break
    with pytest.raises(ValueError, match="没有 input_ids"):
        export_placement_to_genesim(
            renamed, ir_path, tmp_path / "placed.ir", tmp_path / "sc.json",
        )

    for node in renamed.graph.nodes:
        if node.op == "placeholder" and node.name == "tokens":
            node.name = "input_ids"
            node.meta.pop("val", None)
            break
    with pytest.raises(ValueError, match="没有 val"):
        export_placement_to_genesim(
            renamed, ir_path, tmp_path / "placed.ir", tmp_path / "sc.json",
        )


def test_only_sequence_shaped_edges_carry_the_export_length(
    annotated_tiny_llama, tmp_path
) -> None:
    """只有带序列维的边才记导出长度，整份字节必须能被它整除。

    激活张量的字节在导出时已按序列长度乘过一次，仿真侧要先除回去。
    token id 与 attention mask 不随 token 数线性变化，记了就会被错除。
    """
    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)
    sidecar = export_placement_to_genesim(
        annotated_tiny_llama, ir_path,
        tmp_path / "placed.ir", tmp_path / "sc.json",
    )

    with_seq = [e for e in sidecar["collectives"] if e["seq_len"] is not None]
    without_seq = [e for e in sidecar["collectives"] if e["seq_len"] is None]
    assert with_seq and without_seq, (len(with_seq), len(without_seq))
    for entry in with_seq:
        assert entry["nbytes"] % entry["seq_len"] == 0, entry
        assert entry["seq_len"] == 16, entry
    # token id 是整型、attention mask 的序列维出现两次，两者都不随 token 数
    # 线性变化，必须被排除。tiny 模型上是 3 条 token id 加 3 条 mask。
    # 排除靠显式写 null，不是省略键：调度器把缺键当成旧 sidecar 直接报错，
    # 省略键的边重新导出后仿真仍会在第一条 token id 边上报错。
    assert len(without_seq) == 6, without_seq
    assert all(e["seq_len"] is None for e in without_seq), without_seq
    assert sum(e["nbytes"] for e in without_seq) == 128 * 3 + 1024 * 3


def test_kv_writeback_never_enters_the_communication_account(
    annotated_tiny_llama, tmp_path
) -> None:
    """片内搬运（KV 写回走的 local_slice）不得进通信项。

    KV 写回已经按搬运字节计入访存，再并进通信会双计。通信账目里只该有
    真正跨 DPU 的那两类边，逐类与图上的 redistribute 边对账。
    """
    from contracts.graph_meta import REDISTRIBUTE_META_KEY

    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)

    sidecar = export_placement_to_genesim(
        annotated_tiny_llama, ir_path,
        tmp_path / "placed.ir", tmp_path / "sc.json",
    )

    on_graph: dict[str, int] = {}
    seen = set()
    for node in annotated_tiny_llama.graph.nodes:
        for edge in node.meta.get(REDISTRIBUTE_META_KEY, []):
            if edge.edge_id in seen:
                continue
            seen.add(edge.edge_id)
            on_graph[edge.type] = on_graph.get(edge.type, 0) + int(edge.nbytes)

    # 图上确实有片内搬运，否则这条断言是空转。
    assert on_graph.get("local_slice"), on_graph
    account: dict[str, int] = {}
    for entry in sidecar["collectives"]:
        account[entry["type"]] = account.get(entry["type"], 0) + entry["nbytes"]

    assert set(account) == {"all_gather", "scatter"}, account
    for kind, total in account.items():
        assert total == on_graph.get(kind), (kind, total, on_graph.get(kind))
    assert "local_slice" not in account


def _export_with_one_collective(
    annotated_tiny_llama, tmp_path, **overrides
):
    """在清空原重分布边后注入一条集合通信边，验证导出侧数值契约。"""
    from copy import deepcopy
    from types import SimpleNamespace

    from contracts.graph_meta import REDISTRIBUTE_META_KEY

    gm = deepcopy(annotated_tiny_llama)
    for node in gm.graph.nodes:
        if REDISTRIBUTE_META_KEY in node.meta:
            node.meta[REDISTRIBUTE_META_KEY] = []
    carrier = next(
        node for node in gm.graph.nodes if node.op == "call_function")
    edge = SimpleNamespace(
        edge_id=9001,
        type="all_gather",
        nbytes=4096,
        src_loc={"device": "DPU", "dpus": [0, 1]},
        dst_loc={"device": "DPU", "dpus": [0, 1]},
        dtype="float16",
        shape=(16, 64),
    )
    for name, value in overrides.items():
        setattr(edge, name, value)
    carrier.meta[REDISTRIBUTE_META_KEY] = [edge]

    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)
    return export_placement_to_genesim(
        gm, ir_path, tmp_path / "placed.ir", tmp_path / "sidecar.json",
    )


@pytest.mark.parametrize("overrides", [
    {"nbytes": True},
    {"nbytes": 4096.9},
    {"nbytes": -4096},
    {"nbytes": 0},
    {"nbytes": 10 ** 1000},
    {"src_loc": {"device": "DPU", "dpus": [0.0]}},
    {"src_loc": {"device": "DPU", "dpus": [True]}},
    {"src_loc": {"device": "DPU", "dpus": [-1]}},
    {"src_loc": {"device": "DPU", "dpus": []},
     "dst_loc": {"device": "DPU", "dpus": []}},
])
def test_export_rejects_malformed_collective_fields(
    annotated_tiny_llama, tmp_path, overrides
) -> None:
    """畸形 nbytes/dpu_ids 必须在写 sidecar 之前被拒绝。"""
    with pytest.raises(ValueError):
        _export_with_one_collective(
            annotated_tiny_llama, tmp_path, **overrides)
    assert not (tmp_path / "sidecar.json").exists()


def test_collective_number_contract_matches_the_cost_model() -> None:
    """字节量与派生系数必须能被 GeneSim 的浮点成本模型表示。

    任意精度整数能通过正整数检查，但常量分支的 float() 会溢出，
    序列分支的除法也会溢出或下溢成 0；导出侧必须与消费端拒绝同一批值。
    """
    from genesim_bridge.placement_export import _collective_number_errors

    for nbytes, seq_len in (
        (10 ** 1000, None),
        (10 ** 1000, 16),
        (4096, 10 ** 1000),
    ):
        assert _collective_number_errors(nbytes, seq_len), (nbytes, seq_len)
    for nbytes, seq_len in (
        (4096, None),
        (4096, 16),
        (2 ** 100, None),
        (2 ** 100, 2 ** 20),
    ):
        assert _collective_number_errors(nbytes, seq_len) == []


def test_export_accepts_large_representable_collective_numbers(
    annotated_tiny_llama, tmp_path
) -> None:
    """可表示的大整数原样导出，不能被新契约误拒。"""
    big = 2 ** 100
    sidecar = _export_with_one_collective(
        annotated_tiny_llama, tmp_path, nbytes=big)
    assert sidecar["collectives"] == [{
        "type": "all_gather",
        "nbytes": big,
        "dpu_ids": [0, 1],
        "seq_len": 16,
    }]


def test_export_writes_legal_collective_fields_exactly(
    annotated_tiny_llama, tmp_path
) -> None:
    """合法整数原样写出，不做 int() 之外的静默改写。"""
    sidecar = _export_with_one_collective(annotated_tiny_llama, tmp_path)
    assert sidecar["collectives"] == [{
        "type": "all_gather",
        "nbytes": 4096,
        "dpu_ids": [0, 1],
        "seq_len": 16,
    }]


def _export_with_collectives(gm, tmp_path, edges):
    """清空图上原重分布边后注入给定边列表，返回导出 sidecar。"""
    from copy import deepcopy

    from contracts.graph_meta import REDISTRIBUTE_META_KEY

    gm = deepcopy(gm)
    for node in gm.graph.nodes:
        if REDISTRIBUTE_META_KEY in node.meta:
            node.meta[REDISTRIBUTE_META_KEY] = []
    carrier = next(node for node in gm.graph.nodes if node.op == "call_function")
    carrier.meta[REDISTRIBUTE_META_KEY] = list(edges)
    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)
    return export_placement_to_genesim(
        gm, ir_path, tmp_path / "placed.ir", tmp_path / "sidecar.json",
    )


def test_collectives_bytes_stay_per_row_across_export_batches(tmp_path) -> None:
    """K6 不变性（导出侧）：集合通信字节不得携带编译档 batch 维。

    多档扫参按档列表最大档编译图，[B_export, S] 图上量出的激活与 token id
    字节乘过 batch 维；sidecar 必须写单行口径（消费侧按本次 forward 的
    真实行数计价），否则同一 B 运行的通信量正比于档列表里的最大档
    （round12–14 严重问题 2，b4g1 两代 sidecar 下 wall 差 16.5% 的根因）。
    """
    baseline = None
    for batch in (1, 4, 8):
        gm = _tiny_llama_at_batch(batch)
        sidecar = _export_with_collectives(
            gm, tmp_path, _real_collective_edges(gm))
        got = [
            (e["type"], tuple(e["dpu_ids"]), e["seq_len"], e["nbytes"])
            for e in sidecar["collectives"]
        ]
        assert got, "fixture 图上应有集合通信边"
        if baseline is None:
            baseline = got
        else:
            assert got == baseline, f"B_export={batch} 的通信字节不是单行口径"


def _real_collective_edges(gm: GraphModule):
    """取出图上真实的 all_gather/scatter 重分布边（注入用原样保留）。"""
    from contracts.graph_meta import REDISTRIBUTE_META_KEY

    edges = [
        edge
        for node in gm.graph.nodes
        for edge in node.meta.get(REDISTRIBUTE_META_KEY, [])
        if edge.type in ("all_gather", "scatter")
    ]
    return edges


def test_sidecar_version_declares_per_row_collectives_contract(tmp_path) -> None:
    """sidecar 版本必须钉住单行通信口径的契约代（round15 问题 2）。

    v6 起 collectives[].nbytes 语义为单行口径；口径变更不递增版本会让
    旧口径产物与新计价公式静默混用（K6 的隐蔽形态）。导出侧版本必须与
    消费侧契约常量一致（refine_profile.SIDECAR_SCHEMA_VERSION 与 genesim
    的 PLACEMENT_SCHEMA_VERSION），口径变更 = 显式递增版本并同步两侧。
    """
    from genesim_bridge.refine_profile import SIDECAR_SCHEMA_VERSION

    gm = _tiny_llama_at_batch(4)
    sidecar = _export_with_collectives(
        gm, tmp_path, _real_collective_edges(gm))
    assert sidecar["version"] == SIDECAR_SCHEMA_VERSION == 6


def test_collective_batch_dim_division_rule(tmp_path) -> None:
    """按形状首维识别 batch 维：激活与 token id 除回单行，掩码不除。"""
    from types import SimpleNamespace

    def edge(edge_id, type_, nbytes, dtype, shape):
        return SimpleNamespace(
            edge_id=edge_id, type=type_, nbytes=nbytes,
            src_loc={"device": "DPU", "dpus": [0, 1]},
            dst_loc={"device": "DPU", "dpus": [0, 1]},
            dtype=dtype, shape=shape,
        )

    activation = edge(9001, "all_gather", 8 * 16 * 64 * 2, "float16", (8, 16, 64))
    token_ids = edge(9002, "scatter", 8 * 16 * 8, "int64", (8, 16))
    mask = edge(9003, "all_gather", 16 * 16 * 2, "float16", (1, 1, 16, 16))
    sidecar = _export_with_collectives(
        _tiny_llama_at_batch(8), tmp_path, [activation, token_ids, mask])
    by_id = {e["nbytes"]: e for e in sidecar["collectives"]}
    # [8,16,64] 激活与 [8,16] token id 携带 batch 因子：除 8 后写单行字节。
    assert 16 * 64 * 2 in by_id and by_id[16 * 64 * 2]["seq_len"] == 16
    assert 16 * 8 in by_id and by_id[16 * 8]["seq_len"] is None
    # [1,1,16,16] 掩码是广播形状、不含 batch 因子，原值保留。
    assert 16 * 16 * 2 in by_id and by_id[16 * 16 * 2]["seq_len"] is None
    assert 8 * 16 * 64 * 2 not in by_id and 8 * 16 * 8 not in by_id


def _two_layer_graph() -> GraphModule:
    """两层的小模型图，用来验证层到流水段的钉死。"""
    sequence_length = 16
    torch.manual_seed(0)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32000, hidden_size=HIDDEN_SIZE,
            intermediate_size=INTERMEDIATE_SIZE, num_hidden_layers=2,
            num_attention_heads=NUM_HEADS, num_key_value_heads=NUM_HEADS,
            max_position_embeddings=sequence_length,
            bos_token_id=1, eos_token_id=2, pad_token_id=0,
        )
    ).eval()
    input_ids = torch.arange(sequence_length, dtype=torch.long).unsqueeze(0)
    blocked = torch.triu(
        torch.ones(sequence_length, sequence_length, dtype=torch.bool), diagonal=1
    )
    causal_mask = torch.zeros(
        (1, 1, sequence_length, sequence_length), dtype=torch.float32
    )
    causal_mask.masked_fill_(blocked, torch.finfo(causal_mask.dtype).min)
    gm = torch.export.export(
        _FixedMaskLlama(model), (input_ids, causal_mask), strict=True
    ).module()
    partition_graph(gm)
    strategy = llama_strategy(
        NUM_DPUS, num_stages=2,
        num_heads=NUM_HEADS, num_kv_heads=NUM_HEADS,
        intermediate_size=INTERMEDIATE_SIZE, vocab_size=32000, num_layers=2,
    )
    propagate_specs(gm, strategy)
    return gm


def test_non_gemm_ops_are_pinned_to_their_layer_stage(tmp_path) -> None:
    """非 GEMM 算子要钉到所在层流水段的第一台 DPU。

    放置 sidecar 里只有 GEMM 带 `shards`，其余算子是空列表。GeneSim 的钉死
    只认 `shards` 或顶层 `dpu_id`，空列表的算子一个都钉不住，贪心把它们分到
    GPU。两层、两段流水时，第 0 层的算子钉到段 0 的第一台 DPU，第 1 层钉到
    段 1 的第一台；GEMM 的分片不受影响。
    """
    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)
    ir = json.loads(ir_path.read_text())
    layer0 = [op["op_id"] for op in ir["operators"]]
    layer1 = [op_id + 100 for op_id in layer0]
    ir["operators"] += [
        {**op, "op_id": op["op_id"] + 100} for op in ir["operators"]
    ]
    ir["num_layers"] = 2
    ir["subgraphs"] = [layer0, layer1]
    ir_path.write_text(json.dumps(ir))

    strategy = llama_strategy(
        NUM_DPUS, num_stages=2,
        num_heads=NUM_HEADS, num_kv_heads=NUM_HEADS,
        intermediate_size=INTERMEDIATE_SIZE, vocab_size=32000, num_layers=2,
    )
    sidecar = export_placement_to_genesim(
        _two_layer_graph(), ir_path,
        tmp_path / "placed.ir", tmp_path / "sc.json",
        measure_kernel_tiles=True,
        strategy=strategy,
    )

    # 段 0 持有 dpu 0、1，段 1 持有 dpu 2、3；层内不切分的算子落在段首。
    for op_id, entry in sidecar["operators"].items():
        if entry["shards"]:
            continue
        expected = 0 if int(op_id) in ir["subgraphs"][0] else 2
        assert entry["dpu_id"] == expected, (op_id, entry["op_type"], entry["dpu_id"])

    gemm = sidecar["operators"]["0"]
    assert gemm["shards"], "GEMM 的分片被钉层逻辑冲掉了"
    assert gemm["pimir_route"] == "a", gemm
    header = Path(gemm["pimir_path"]).read_text().split("}", 1)[0]
    for name in ("pim.num-dpus", "pim.num-tasklets", "pim.mram-bytes",
                 "pim.wram-bytes", "pim.dma-align", "pim.target"):
        assert name in header, (name, header)


def test_bpath_entries_keep_the_sidecar_shape() -> None:
    """B 路条目并进 sidecar 后，每条都必须带 `shards`。

    `export_pp_placement.py` 逐条遍历 `entry["shards"]` 统计每台 DPU 的分片数。
    B 路回填（`_attach_bpath_pimir`）给非 GEMM 节点新建的条目若缺 `shards`，
    那次遍历直接抛 KeyError，全链路导出中断。
    """
    from genesim_bridge.placement_export import _attach_bpath_pimir

    operators = {
        0: {"op_id": 0, "op_type": "GEMM", "input_shapes": [["Tq", 64]],
            "output_shapes": [["Tq", 64]]},
        1: {"op_id": 1, "op_type": "SOFTMAX", "input_shapes": [["Tq", 64]],
            "output_shapes": [["Tq", 64]]},
        2: {"op_id": 2, "op_type": "ROPE", "input_shapes": [["Tq", 64]],
            "output_shapes": [["Tq", 64]]},
    }
    sidecar = {"operators": {
        "0": {"op_type": "GEMM", "shards": [{"dpu_id": 0}]},
    }}

    _attach_bpath_pimir(operators, sidecar, {"dependencies": []})

    # 非 GEMM 的算子级节点也要进 sidecar，且带上 B 路产物。
    for op_id, op_type in (("1", "SOFTMAX"), ("2", "ROPE")):
        entry = sidecar["operators"].get(op_id)
        assert entry is not None, f"{op_type} 没进 sidecar"
        assert entry["op_type"] == op_type
        assert "pimir_path" in entry, f"{op_type} 没有 pimir_path"
        # 消费方按路由核对实际写出的预算属性；B 路也必须写 DPU/tasklet，
        # 否则改 tasklet 时 B 路 PIMIR 字节不变，无法证明参数进了产物。
        assert entry["pimir_route"] == "b", entry
        header = Path(entry["pimir_path"]).read_text().split("}", 1)[0]
        for name in ("pim.num-dpus", "pim.num-tasklets", "pim.mram-bytes",
                     "pim.wram-bytes", "pim.dma-align", "pim.target"):
            assert name in header, (op_type, name, header)
        assert "kind = replicate" in header, (op_type, header)
        # 关键：缺了它，消费方 `entry["shards"]` 会抛 KeyError。
        assert "shards" in entry, f"{op_type} 的条目没有 shards"

    # 消费方的遍历口径：每条都要能取到 shards，GEMM 的分片不能被冲掉。
    for entry in sidecar["operators"].values():
        assert isinstance(entry["shards"], list), entry["op_type"]
    assert sidecar["operators"]["0"]["shards"] == [{"dpu_id": 0}]


def test_bpath_entry_records_symbolic_dim_placeholders() -> None:
    """B 路条目要登记符号维的占位值。

    仿真侧靠它把整算子相位轨迹的静态形状缩放到实际请求；缺了它，运行时
    要么按请求行数重复整条轨迹（128 倍失真），要么拒绝执行。
    """
    from genesim_bridge.placement_export import (
        _SYMBOLIC_DIM, _attach_bpath_pimir,
    )

    operators = {
        0: {"op_id": 0, "op_type": "GEMV_SCORE",
            "input_shapes": [["Tq", 128], ["Tp+Tq", 128]],
            "output_shapes": [["Tq", "Tp+Tq"]]},
        1: {"op_id": 1, "op_type": "SILU",
            "input_shapes": [[8, 64]], "output_shapes": [[8, 64]]},
    }
    sidecar = {"operators": {}}
    ir = {"operators": list(operators.values()),
          "dependencies": [], "subgraphs": []}
    _attach_bpath_pimir(operators, sidecar, ir)

    assert sidecar["operators"]["0"]["symbolic_dim_placeholder"] == {
        "Tq": _SYMBOLIC_DIM,
        "Tp+Tq": _SYMBOLIC_DIM,
    }
    assert sidecar["operators"]["1"]["symbolic_dim_placeholder"] == {}


def test_bpath_matmul_ignores_fused_activation() -> None:
    """放置导出看不到 fused_activation，B 路不得按它分叉。

    该字段只在精化过程内部出现，且注意力矩阵乘不在融合清单里。
    """
    import inspect

    from genesim_bridge.op_classify import _attention_matmul_body
    from genesim_bridge.placement_export import _attach_bpath_pimir, _bpath_pimir

    assert "activation" not in inspect.signature(_bpath_pimir).parameters
    assert "activation" not in inspect.signature(_attention_matmul_body).parameters

    operators = {
        0: {"op_id": 0, "op_type": "GEMV_SCORE", "semantic_role": "",
            "input_shapes": [["Tq", 64]], "output_shapes": [["Tq", 64]],
            "fused_activation": "silu"},
        1: {"op_id": 1, "op_type": "GEMV_SCORE", "semantic_role": "",
            "input_shapes": [["Tq", 64]], "output_shapes": [["Tq", 64]]},
    }
    sidecar = {"operators": {}}
    _attach_bpath_pimir(operators, sidecar, {"dependencies": []})
    fused = Path(sidecar["operators"]["0"]["pimir_path"]).read_text()
    plain = Path(sidecar["operators"]["1"]["pimir_path"]).read_text()
    assert fused == plain
    assert "act_spec" not in fused


def test_bpath_eltwise_keeps_operator_kind() -> None:
    """VECTOR_MUL 的 B 路产物必须是乘法，不能一律降成加法。

    B 路构造器原先只拿到 mnemonic（`eltwise`）和形状，VECTOR_ADD 与
    VECTOR_MUL 共用同一条 `eltwise_kernel(..., "add")`，专家 SwiGLU 的中间
    乘法被记成了加法，GeneSim 消费的也是这份错误原语。
    """
    from genesim_bridge.placement_export import _attach_bpath_pimir

    operators = {
        0: {"op_id": 0, "op_type": "VECTOR_ADD",
            "input_shapes": [["Tq", 768]], "output_shapes": [["Tq", 768]]},
        1: {"op_id": 1, "op_type": "VECTOR_MUL",
            "input_shapes": [["Tq", 768]], "output_shapes": [["Tq", 768]]},
    }
    sidecar = {"operators": {}}
    _attach_bpath_pimir(operators, sidecar, {"dependencies": []})

    add_text = Path(sidecar["operators"]["0"]["pimir_path"]).read_text()
    mul_text = Path(sidecar["operators"]["1"]["pimir_path"]).read_text()
    assert "#pim.eltwise<add>" in add_text
    assert "#pim.eltwise<mul>" in mul_text, (
        f"VECTOR_MUL 的 pimir 不是乘法：\n{mul_text[:400]}")
    assert "#pim.eltwise<add>" not in mul_text


def test_bpath_rejects_unknown_eltwise_operator() -> None:
    """未知逐元素算子直接拒绝，不能按加法编出一份看似合法的产物。"""
    from genesim_bridge.placement_export import _bpath_pimir

    with pytest.raises((ValueError, KeyError)) as ctx:
        _bpath_pimir("eltwise", [("Tq", 768)], [("Tq", 768)],
                     op_type="VECTOR_EXP")
    assert "VECTOR_EXP" in str(ctx.value)


def test_bpath_kv_cache_declares_a_cache_big_enough_for_one_write() -> None:
    """KV 缓存的容量要盖得住一次写入，否则整条 B 路导出被 verifier 拦下。

    `pim.kv_cache` 的 memdesc 必须装得下一次写的元素数。B 路 pimir 以
    1 个 token 为单位，`[Tq, 4096]` 的单位形状是 `[1, 4096]`；写死 128 个
    token 会让 trace 的内部形状与运行期重复次数各算一遍 token。这条路径是
    直接发 IR 文本给 `triton-opt`，绕开了 `driver` 里同名的守卫。
    """
    import re

    from genesim_bridge.placement_export import _bpath_pimir

    text = Path(_bpath_pimir("kv_cache", [("Tq", 4096)], [("Tq", 4096)])).read_text()
    assert "pim.kv_cache" in text, "B 路产物里没有 kv_cache"
    assert "tensor<1x4096xi8>" in text, text
    match = re.search(r"!pim\.memdesc<(\d+)xi8", text)
    assert match, f"没找到缓存 memdesc：\n{text}"
    assert int(match.group(1)) >= 4096, (
        f"缓存只声明了 {match.group(1)} 个元素，装不下一次写的 4096 个"
    )


def test_local_shard_widths_follow_each_projection(
    annotated_tiny_llama, tmp_path
) -> None:
    """每个投影的本地分片宽度都要如实写进 sidecar。

    IR 里七个投影各自是一个 GEMM，所以每个 GEMM 的宽度直接取自它自己的权重，
    不需要累加或折算。切分方向决定哪一侧变窄：按输出维切（q/k/v/gate/up）是
    出口变窄，按规约维切（o_proj/down）是入口变窄。
    """
    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)

    sidecar = export_placement_to_genesim(
        annotated_tiny_llama, ir_path,
        tmp_path / "placed.ir", tmp_path / "sc.json",
    )

    tp = NUM_DPUS            # 该 fixture 是纯张量并行，段内宽度即 DPU 数
    ops = sidecar["operators"]
    H, I = HIDDEN_SIZE, INTERMEDIATE_SIZE

    # (op_id, 期望 in_features, 期望 out_features)
    # op_id 与投影的对应见 _FIXTURE_GEMM_ROLES —— 那里的顺序是打散的。
    expected = [
        (0, I // tp, H),          # down_proj：按规约维切
        (4, H, I // tp),          # up_proj：按输出维切，不再被漏掉
        (5, H, I // tp),          # gate_proj：按输出维切
        (7, H // tp, H),          # o_proj：按规约维切
        (8, H, H // tp),          # v_proj：按输出维切
        (9, H, H // tp),          # k_proj：同上
        (10, H, H // tp),         # q_proj：同上
    ]
    for op_id, want_in, want_out in expected:
        entry = ops[str(op_id)]
        # 该 fixture 是纯张量并行（num_stages=1），每个 shard 的本地宽度一致，
        # 取哪个都行。
        for shard in entry["shards"]:
            assert shard["local_in_features"] == want_in, (op_id, entry)
            assert shard["local_out_features"] == want_out, (op_id, entry)

    assert sidecar["version"] == 6
    assert sidecar["ir_num_operators"] == 11


def test_sidecar_exports_the_same_byte_budget(
    annotated_tiny_llama, tmp_path
) -> None:
    """放置 sidecar 必须带物理 MRAM、系统预留和可用量。

    GeneSim 的 CEVA 严格模式据此核对 `ceva.local_memory_bytes` 与
    `ceva.sys_reserve_bytes`；缺了这三项，按另一套预算搜索的分块、放置和
    计时输入就会被当成当前硬件的产物。
    """
    from contracts.op_contract import PIMHardwareConfig

    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)
    reserve = 64 * 2**20
    hardware = PIMHardwareConfig(
        num_dpus=NUM_DPUS,
        num_tasklets=16,
        mram_bytes_per_dpu=8000000000,
        wram_bytes_per_dpu=65536,
        dma_align=64,
    )

    sidecar = export_placement_to_genesim(
        annotated_tiny_llama, ir_path,
        tmp_path / "placed.ir", tmp_path / "sc.json",
        hardware=hardware,
        sys_reserve_bytes=reserve,
    )

    assert sidecar["version"] == 6
    assert sidecar["hardware"] == {
        "mram_bytes_per_dpu": 8000000000,
        "sys_reserve_bytes": reserve,
        "usable_mram_bytes": 8000000000 - reserve,
    }


def test_sidecar_rejects_a_reserve_larger_than_capacity(
    annotated_tiny_llama, tmp_path
) -> None:
    """预留不能吃掉整份预算，否则导出的可用量没有意义。"""
    from contracts.op_contract import PIMHardwareConfig

    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)
    hardware = PIMHardwareConfig(
        num_dpus=NUM_DPUS,
        num_tasklets=16,
        mram_bytes_per_dpu=1 << 20,
        wram_bytes_per_dpu=65536,
        dma_align=64,
    )

    with pytest.raises(ValueError):
        export_placement_to_genesim(
            annotated_tiny_llama, ir_path,
            tmp_path / "placed.ir", tmp_path / "sc.json",
            hardware=hardware,
            sys_reserve_bytes=1 << 20,
        )


def test_shard_widths_sum_to_the_global_width(
    annotated_tiny_llama, tmp_path
) -> None:
    """各分片的本地宽度之和等于全局宽度。

    逐片断言只能证明每个数看着对；分片丢了一片、或者两片重叠，逐片断言
    照样通过，只有把各片加起来与全局对账才看得出来。
    """
    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)
    global_features = {
        "q_proj": (HIDDEN_SIZE, HIDDEN_SIZE),
        "k_proj": (HIDDEN_SIZE, HIDDEN_SIZE),
        "v_proj": (HIDDEN_SIZE, HIDDEN_SIZE),
        "o_proj": (HIDDEN_SIZE, HIDDEN_SIZE),
        "gate_proj": (HIDDEN_SIZE, INTERMEDIATE_SIZE),
        "up_proj": (HIDDEN_SIZE, INTERMEDIATE_SIZE),
        "down_proj": (INTERMEDIATE_SIZE, HIDDEN_SIZE),
    }

    sidecar = export_placement_to_genesim(
        annotated_tiny_llama, ir_path,
        tmp_path / "placed.ir", tmp_path / "sc.json",
    )

    ir = json.loads(ir_path.read_text())
    role_of = {op["op_id"]: op["semantic_role"] for op in ir["operators"]}
    checked = 0
    for raw_op_id, entry in sidecar["operators"].items():
        shards = entry.get("shards") or []
        if not shards:
            continue
        checked += 1
        global_in, global_out = global_features[role_of[int(raw_op_id)]]
        in_sum = sum(s["local_in_features"] for s in shards)
        out_sum = sum(s["local_out_features"] for s in shards)
        axis = entry.get("shard_axis")
        if axis == "output_channel":
            assert out_sum == global_out, (raw_op_id, entry)
            assert all(s["local_in_features"] == global_in for s in shards)
        elif axis == "input_channel":
            assert in_sum == global_in, (raw_op_id, entry)
            assert all(s["local_out_features"] == global_out for s in shards)
        else:
            # 纯流水线：不切分，单片就是全局。
            assert len(shards) == 1, (raw_op_id, entry)
            assert (in_sum, out_sum) == (global_in, global_out), (raw_op_id, entry)
    assert checked == len(_FIXTURE_GEMM_ROLES), checked


def test_tp_width_halves_the_shard_and_spreads_it_across_dpus(
    annotated_tiny_llama, tmp_path
) -> None:
    """tp_width 翻倍，单分片宽度减半，且各分片落在不同 DPU 上。

    并行项只认 tp_width：切分宽度决定单分片的形状，也决定分片是否真的分到
    不同的 DPU 上同时跑。直接喂本地宽度的测试证明不了切分确实缩了半。
    """
    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)
    wide = export_placement_to_genesim(
        annotated_tiny_llama, ir_path,
        tmp_path / "wide.ir", tmp_path / "wide.json",
    )
    strategy = llama_strategy(
        NUM_DPUS // 2, num_stages=1,
        num_heads=NUM_HEADS, num_kv_heads=NUM_HEADS,
        intermediate_size=INTERMEDIATE_SIZE, vocab_size=32000, num_layers=1,
    )
    narrow_gm = _export_with_strategy(annotated_tiny_llama, strategy)
    narrow = export_placement_to_genesim(
        narrow_gm, ir_path,
        tmp_path / "narrow.ir", tmp_path / "narrow.json",
        strategy=strategy,
    )

    checked = 0
    for raw_op_id, wide_entry in wide["operators"].items():
        wide_shards = wide_entry.get("shards") or []
        narrow_shards = narrow["operators"][raw_op_id].get("shards") or []
        if not wide_shards:
            continue
        checked += 1
        # 宽度减半：tp_width 从 4 收到 2，单分片宽度正好翻倍。
        for axis in ("local_in_features", "local_out_features"):
            wide_w = wide_shards[0][axis]
            narrow_w = narrow_shards[0][axis]
            if wide_w != narrow_w:
                assert narrow_w == 2 * wide_w, (raw_op_id, axis, wide_w, narrow_w)
        # 分片各钉一台 DPU：dpu 数等于分片数，没有两片挤在一台。
        for entry in (wide_entry, narrow["operators"][raw_op_id]):
            dpus = [s["dpu_id"] for s in entry["shards"]]
            assert len(set(dpus)) == len(dpus), (raw_op_id, dpus)
        assert len(wide_shards) == 2 * len(narrow_shards), raw_op_id
    assert checked == len(_FIXTURE_GEMM_ROLES), checked


def test_tp_width_doubling_shrinks_shard_bytes_within_bound(
    annotated_tiny_llama, tmp_path
) -> None:
    """tp_width 放大为 2 倍，单分片搬运字节的下降比例落在 (1, 2]。

    只比本地宽度证明不了字节：未切分一侧的激活在各片重复出现，字节
    并不严格减半，比例要按字节公式算出来才锁得住。
    """
    from genesim_bridge.cost_extractor import ShapePoint, _net_data_bytes

    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)
    wide = export_placement_to_genesim(
        annotated_tiny_llama, ir_path,
        tmp_path / "wide.ir", tmp_path / "wide.json",
    )
    strategy = llama_strategy(
        NUM_DPUS // 2, num_stages=1,
        num_heads=NUM_HEADS, num_kv_heads=NUM_HEADS,
        intermediate_size=INTERMEDIATE_SIZE, vocab_size=32000, num_layers=1,
    )
    narrow = export_placement_to_genesim(
        _export_with_strategy(annotated_tiny_llama, strategy), ir_path,
        tmp_path / "narrow.ir", tmp_path / "narrow.json", strategy=strategy,
    )

    ir = json.loads(ir_path.read_text())
    op_of = {op["op_id"]: op for op in ir["operators"]}
    point = ShapePoint(tq=1, tp=0)
    checked = 0
    for raw_op_id, wide_entry in wide["operators"].items():
        wide_shards = wide_entry.get("shards") or []
        narrow_shards = narrow["operators"][raw_op_id].get("shards") or []
        if not wide_shards:
            continue
        op = op_of[int(raw_op_id)]
        wide_bytes = _net_data_bytes(
            op, point, 2,
            (wide_shards[0]["local_in_features"],
             wide_shards[0]["local_out_features"]),
        )
        narrow_bytes = _net_data_bytes(
            op, point, 2,
            (narrow_shards[0]["local_in_features"],
             narrow_shards[0]["local_out_features"]),
        )
        ratio = narrow_bytes / wide_bytes
        assert 1.0 < ratio <= 2.0, (raw_op_id, ratio)
        checked += 1
    assert checked == len(_FIXTURE_GEMM_ROLES), checked


def _export_with_strategy(gm, strategy):
    """同一张图按另一个切分宽度重新传播规格。"""
    from copy import deepcopy

    from contracts.graph_meta import REDISTRIBUTE_META_KEY, SPEC_META_KEY

    fresh = deepcopy(gm)
    for node in fresh.graph.nodes:
        node.meta.pop(SPEC_META_KEY, None)
        node.meta.pop(REDISTRIBUTE_META_KEY, None)
    propagate_specs(fresh, strategy)
    return fresh


def test_requires_pimir_declares_whether_opcompiler_products_are_carried(
    annotated_tiny_llama, tmp_path
) -> None:
    """sidecar 要自己声明带没带算子编译产物。

    GeneSim 据此自动进入严格模式（pim mlir 读不到就报错），不再依赖配置文件写对
    `require_compiler_pimir`——tp4pp2 的配置就漏写过那一行，后果是实测分块不进
    代价链、仿真照样跑完但数字悄悄偏掉。

    这里只验纯放置导出（不带产物）声明为 false；带产物那条路径要真编 FlagTree，
    由 scripts/run_full_pipeline.py 覆盖。
    """
    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)

    sidecar = export_placement_to_genesim(
        annotated_tiny_llama, ir_path,
        tmp_path / "placed.ir", tmp_path / "sc.json",
    )

    assert sidecar["requires_pimir"] is False
    # 没带产物时也不该出现这两个字段，否则消费侧会去找不存在的文件。
    for entry in sidecar["operators"].values():
        assert "pimir_path" not in entry
        assert "kernel_tile_n" not in entry


def test_local_shapes_written_into_ir_without_touching_global(
    annotated_tiny_llama, tmp_path
) -> None:
    """本地分片形状写进 IR 的新字段，原全局形状一个都不许改。

    这是切分影响仿真时间的入口：GeneSim 的 compile_gemm 和 _execute_runtime 优先
    读 local_*_shapes。同时原字段必须保持模型级全局语义，这样同一份 IR 既读得出
    模型结构、也读得出实际执行规模。
    """
    ir_path = tmp_path / "base.ir"
    out_ir_path = tmp_path / "placed.ir"
    _write_fixture_ir(ir_path)

    before = {op["op_id"]: op for op in json.loads(ir_path.read_text())["operators"]}
    export_placement_to_genesim(
        annotated_tiny_llama, ir_path, out_ir_path, tmp_path / "sc.json"
    )
    after = {op["op_id"]: op for op in json.loads(out_ir_path.read_text())["operators"]}

    tp = NUM_DPUS
    H, I = HIDDEN_SIZE, INTERMEDIATE_SIZE
    expected = [
        (0, I // tp, H),          # down_proj
        (4, H, I // tp),          # up_proj
        (5, H, I // tp),          # gate_proj
        (7, H // tp, H),          # o_proj
        (8, H, H // tp),          # v_proj
        (9, H, H // tp),          # k_proj
        (10, H, H // tp),         # q_proj
    ]
    for op_id, want_in, want_out in expected:
        op = after[op_id]
        # 前导维保持 IR 原本的符号维，不被解析成数字。
        assert op["local_input_shapes"] == [["Tq", want_in]], (op_id, op)
        assert op["local_output_shapes"] == [["Tq", want_out]], (op_id, op)
        # 全局形状原样保留。
        assert op["input_shapes"] == before[op_id]["input_shapes"], op_id
        assert op["output_shapes"] == before[op_id]["output_shapes"], op_id

    # 非 GEMM 算子不该被写上本地形状。
    for op_id in (1, 2, 3, 6):
        assert not after[op_id].get("local_input_shapes"), op_id
        assert not after[op_id].get("local_output_shapes"), op_id


def test_kv_projections_keep_their_own_width_under_gqa(
    annotated_gqa_llama, tmp_path
) -> None:
    """分组查询注意力下，k/v 的本地宽度比 q 窄，各自如实写出。

    这里曾经踩过一个坑：那时 IR 把 q/k/v 合并成一个 GEMM，导出侧只好拿 q_proj
    的宽度乘三来凑。GQA 下 k/v 的头数少于 q，乘三会高估——8 个 q 头、4 个 kv 头
    的模型，真实宽度之和是 32+16+16=64，乘三却算出 96。llama2-7b 恰好是 32/32
    掩盖了这个缺陷，但 `llama_strategy` 是接受 num_kv_heads != num_heads 的。

    现在每个投影独立成 GEMM，各取自己的 local_shape，这类折算不再存在。
    """
    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)

    sidecar = export_placement_to_genesim(
        annotated_gqa_llama, ir_path,
        tmp_path / "placed.ir", tmp_path / "sc.json",
    )

    head_dim = GQA_HIDDEN_SIZE // GQA_NUM_HEADS
    q_out = GQA_HIDDEN_SIZE // GQA_TP_WIDTH                       # 32
    kv_out = (GQA_NUM_KV_HEADS * head_dim) // GQA_TP_WIDTH        # 16
    assert kv_out < q_out, "fixture 必须真的是 GQA，否则测不到这件事"

    ops = sidecar["operators"]
    # op_id 与投影的对应见 _FIXTURE_GEMM_ROLES：q 是 op10，k 是 op9，v 是 op8。
    assert ops["10"]["shards"][0]["local_out_features"] == q_out      # q_proj
    assert ops["9"]["shards"][0]["local_out_features"] == kv_out      # k_proj，更窄
    assert ops["8"]["shards"][0]["local_out_features"] == kv_out      # v_proj，更窄


def test_tp_shards_cover_every_participating_dpu(annotated_gqa_llama, tmp_path) -> None:
    """TP 宽度 > 1 时，sidecar 必须记下组内每一台 DPU，不能只留一个代表。

    之前这里只取 `min(spec.shard_map)`，GQA_TP_WIDTH=2 的组里另一台 DPU 会被
    直接丢弃。这里用同一个 fixture 核对 `shards` 列表覆盖了两台不同的 DPU，
    并且列切（q/k/v/gate/up）标 `output_channel`、行切（o_proj/down_proj）标
    `input_channel`——这两个标签之后决定要不要插入 all_reduce。
    """
    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)

    sidecar = export_placement_to_genesim(
        annotated_gqa_llama, ir_path,
        tmp_path / "placed.ir", tmp_path / "sc.json",
    )

    ops = sidecar["operators"]
    for op_id, role in _FIXTURE_GEMM_ROLES:
        entry = ops[str(op_id)]
        assert len(entry["shards"]) == GQA_TP_WIDTH, (op_id, entry)
        dpu_ids = {shard["dpu_id"] for shard in entry["shards"]}
        assert len(dpu_ids) == GQA_TP_WIDTH, (op_id, entry)

        want_axis = "input_channel" if role in ("o_proj", "down_proj") else "output_channel"
        assert entry["shard_axis"] == want_axis, (op_id, role, entry)


def test_gemm_without_semantic_role_raises(annotated_tiny_llama, tmp_path) -> None:
    """GEMM 缺 semantic_role 时必须报错，而不是静默跳过。

    身份靠语义标签确定；缺了它就无法判断这个 GEMM 是哪个投影，继续下去只会把某个
    投影的分片宽度套到别的算子上。用旧版 model_parser 生成的 IR 会命中这一条。
    """
    ir_path = tmp_path / "bad.ir"
    # 七个投影里去掉 down_proj 的标签，其余保持正常——只有一个算子缺标签也要拦下。
    roles = {op_id: role for op_id, role in _FIXTURE_GEMM_ROLES}
    roles[0] = ""
    _write_fixture_ir(ir_path, roles=roles)

    with pytest.raises(ValueError, match="没有 semantic_role"):
        export_placement_to_genesim(
            annotated_tiny_llama, ir_path, tmp_path / "out.ir", tmp_path / "out_sidecar.json"
        )


def test_unknown_semantic_role_raises(annotated_tiny_llama, tmp_path) -> None:
    """semantic_role 不在已知投影表里时必须报错，提示同步那张表。

    上游给 model_parser 新增一种投影时会命中这一条，而不是等到取 fx 节点时才撞上
    「应恰好匹配 1 个」——那个报错指向的位置是错的。
    """
    ir_path = tmp_path / "unknown.ir"
    roles = {op_id: role for op_id, role in _FIXTURE_GEMM_ROLES}
    roles[0] = "some_new_proj"
    _write_fixture_ir(ir_path, roles=roles)

    with pytest.raises(ValueError, match="不在已知投影列表里"):
        export_placement_to_genesim(
            annotated_tiny_llama, ir_path, tmp_path / "out.ir", tmp_path / "out_sidecar.json"
        )


# --- 全链路 sidecar 校验的分流口径 -------------------------------------
#
# sidecar 里有两类条目，契约不同：
#
#   GEMM（A 路）  按图切分归属到各台 DPU，有 shards / semantic_role /
#                 kernel_tile_n，pim mlir 是分块 GEMM
#   算子级（B 路） 不做张量并行切分，shards 是空列表，没有投影身份，pim mlir
#                 是整算子级的相位链或单相 op
#
# `run_full_pipeline.py` 的校验若把 GEMM 那套字段要求套到全部条目，B 路的
# 6626 条会全部判失败，全链路验收命令跑不通——而它们本身是完好的。

def test_the_measured_tile_carries_the_returned_footprint() -> None:
    """测分块时必须同时带回传的单台占用。

    `placed_mram_bytes` 与 `kernel_tile_n` 出自同一次 A 路编译，只写后者会让
    GeneSim 的容量核对在真实 sidecar 上一次都核对不了。
    """
    from contracts.op_contract import PIMHardwareConfig
    from genesim_bridge.placement_export import _measure_kernel_tile_n

    hw = PIMHardwareConfig(num_dpus=1, num_tasklets=4, mram_bytes_per_dpu=1 << 32,
                           wram_bytes_per_dpu=65536, dma_align=64)
    tile_n, _path, placed, _tile_m = _measure_kernel_tile_n(4096, 4096, "float16", hw, {})
    assert tile_n > 0
    assert placed is not None and placed > 0, (
        "测出了分块却没有回传单台占用，sidecar 写不出 placed_mram_bytes")


def test_sidecar_checks_split_by_entry_class() -> None:
    """GEMM 条目查五项，B 路条目查自己那套，都要通过。"""
    from scripts.run_full_pipeline import check_sidecar_entries

    ops = {
        "0": {
            "op_type": "GEMM", "semantic_role": "q_proj",
            "shards": [{"dpu_id": 0, "local_in_features": 4096,
                        "local_out_features": 2048}],
            "kernel_tile_n": 512, "pimir_path": "/tmp/a.mlir",
        },
        "1": {
            "op_type": "SOFTMAX", "device_hint": "pim", "shards": [],
            "pimir_path": "/tmp/b.mlir",
        },
    }
    ir_ops = {0: {"op_id": 0, "op_type": "GEMM",
                   "semantic_role": "q_proj"},
              1: {"op_id": 1, "op_type": "SOFTMAX"}}
    # 不抛错即通过，并报出两类各有几条。
    gemm_count, bpath_count = check_sidecar_entries(
        ir_ops, ops, {"q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"})
    assert (gemm_count, bpath_count) == (1, 1)


def test_gemm_entry_still_needs_all_of_its_fields() -> None:
    """分流不是放松：GEMM 条目缺 kernel_tile_n 仍要失败。"""
    from scripts.run_full_pipeline import StepFailed, check_sidecar_entries

    ops = {
        "0": {
            "op_type": "GEMM", "semantic_role": "q_proj",
            "shards": [{"dpu_id": 0, "local_in_features": 4096,
                        "local_out_features": 2048}],
            "pimir_path": "/tmp/a.mlir",
        },
    }
    with pytest.raises(StepFailed, match="kernel_tile_n"):
        check_sidecar_entries(
            {0: {"op_id": 0, "op_type": "GEMM",
                 "semantic_role": "q_proj"}}, ops,
            {"q_proj", "k_proj", "v_proj", "o_proj",
             "gate_proj", "up_proj", "down_proj"})


def test_bpath_entry_without_pimir_path_fails() -> None:
    """B 路条目的判据是 pim mlir 落盘路径，缺了要失败。

    缺路径意味着这个算子的原语没进 GeneSim，仿真会静默退回手写模板——正是
    全链路脚本要防的那种静默退化。
    """
    from scripts.run_full_pipeline import StepFailed, check_sidecar_entries

    ops = {"1": {"op_type": "SOFTMAX", "device_hint": "pim", "shards": []}}
    with pytest.raises(StepFailed, match="pimir_path"):
        check_sidecar_entries(
            {1: {"op_id": 1, "op_type": "SOFTMAX"}}, ops,
            {"q_proj", "k_proj", "v_proj", "o_proj",
             "gate_proj", "up_proj", "down_proj"})


def test_bpath_entry_with_unknown_op_type_fails() -> None:
    """B 路条目的 op_type 必须是 mnemonic 单表认得的名字。

    认不出来就说明上游新增了算子而映射表没跟上，此时它在 GeneSim 侧没有原语
    落点，必须报错而不是当成一条普通条目放过。
    """
    from scripts.run_full_pipeline import StepFailed, check_sidecar_entries

    ops = {
        "1": {"op_type": "BRAND_NEW_OP", "device_hint": "pim", "shards": [],
              "pimir_path": "/tmp/b.mlir"},
    }
    with pytest.raises(StepFailed, match="op_type"):
        check_sidecar_entries(
            {1: {"op_id": 1, "op_type": "BRAND_NEW_OP"}}, ops,
            {"q_proj", "k_proj", "v_proj", "o_proj",
             "gate_proj", "up_proj", "down_proj"})


def test_bpath_entry_with_a_fake_shard_fails_classification() -> None:
    """B 路条目塞假分片不能把类别改成 GEMM、跳过编译单位核对。"""
    from scripts.run_full_pipeline import StepFailed, check_sidecar_entries

    ops = {"1": {"op_type": "RMSNORM", "device_hint": "pim",
                 "shards": [{"dpu_id": 0, "local_in_features": 1,
                             "local_out_features": 1}],
                 "pimir_path": "/tmp/b.mlir"}}
    with pytest.raises(StepFailed, match="非 GEMM 却带分片"):
        check_sidecar_entries(
            {1: {"op_id": 1, "op_type": "RMSNORM"}}, ops,
            {"q_proj", "k_proj", "v_proj", "o_proj",
             "gate_proj", "up_proj", "down_proj"})


def test_device_gemm_without_shards_fails_classification() -> None:
    """设备 GEMM 没有分片时不能被当成算子级条目放过。"""
    from scripts.run_full_pipeline import StepFailed, check_sidecar_entries

    ops = {"0": {"op_type": "GEMM", "device_hint": "pim",
                 "semantic_role": "q_proj", "kernel_tile_n": 512,
                 "pimir_path": "/tmp/a.mlir"}}
    with pytest.raises(StepFailed, match="设备 GEMM 却没有分片"):
        check_sidecar_entries(
            {0: {"op_id": 0, "op_type": "GEMM",
                 "semantic_role": "q_proj"}}, ops,
            {"q_proj", "k_proj", "v_proj", "o_proj",
             "gate_proj", "up_proj", "down_proj"})


def test_sidecar_counts_report_the_two_classes_apart() -> None:
    """统计口径要把 GEMM 与算子级条目分开数。

    `export_pp_placement.py` 打印「放置的 GEMM 算子数」时若取 sidecar 条目总数，
    B 路的算子级节点会被算成 GEMM——llama2-7B 的 tp2_pp4 下是 224 个 GEMM 被报成
    6850 个，数字看着对、含义已经错了。
    """
    from genesim_bridge.placement_export import count_sidecar_classes

    sidecar = {"operators": {
        "0": {"op_type": "GEMM", "shards": [{"dpu_id": 0}, {"dpu_id": 1}]},
        "1": {"op_type": "GEMM", "shards": [{"dpu_id": 0}]},
        "2": {"op_type": "SOFTMAX", "shards": []},
        "3": {"op_type": "ROPE", "shards": []},
    }}

    gemm_count, bpath_count, by_dpu = count_sidecar_classes(sidecar)

    assert (gemm_count, bpath_count) == (2, 2)
    # 分片数按每台参与的 DPU 各记一次：dpu0 拿到 op0 与 op1，dpu1 只有 op0。
    assert by_dpu == {0: 2, 1: 1}


def test_bpath_compile_failure_is_reported_not_swallowed() -> None:
    """编不出 pim mlir 的算子级节点必须报错，不能静默跳过。

    静默跳过的后果是这条条目没有 `pimir_path`，仿真侧退回手写模板，而现场看不到
    是谁、为什么编不出——全链路校验只会报一句「缺 pimir_path」，信息量不足以定位。
    契约不满足就直接抛，让原因立刻暴露。
    """
    import genesim_bridge.placement_export as pe

    operators = {
        7: {"op_id": 7, "op_type": "SOFTMAX", "input_shapes": [[1, 64]],
            "output_shapes": [[1, 64]]},
    }
    sidecar = {"operators": {}}

    def boom(mnemonic, input_shapes, output_shapes):
        raise RuntimeError("triton-opt 挂了")

    original = pe._bpath_pimir
    pe._bpath_pimir = boom
    try:
        with pytest.raises(RuntimeError, match="op7"):
            pe._attach_bpath_pimir(operators, sidecar, {"dependencies": []})
    finally:
        pe._bpath_pimir = original


def test_bpath_matmul_carries_stationarity_and_a_one_token_unit(tmp_path) -> None:
    """GEMV_SCORE/GEMV_CONTEXT 走 B 路 matmul 时，IR 必须带 stationarity 标记，
    且查询 token 维是 1、历史维保留一块 KV 的占位长度。

    这两类 op_type 映射到 matmul mnemonic，但不属于 `_BPATH_MNEMONIC` 排除的
    GEMM，所以真实会走到 `_bpath_pimir` 的 matmul builder。那条 builder 若直接
    调 `matmul_kernel` 而不走 `_attention_matmul_body`，产出的 IR 就缺
    `stationarity = #pim.stationarity<kv>`——搬运量算得一样，但 KV 缓存被说成
    模型权值，校验器要求三者一致时对不上。查询维写成 128 同理：运行期还会按
    实际 Tq 重复整份 trace，token 被算两遍，代价放大两个数量级。
    """
    from genesim_bridge.placement_export import _bpath_pimir

    path = _bpath_pimir(
        "matmul",
        [["Tq", 64], [64, "Tp+Tq"]],
        [["Tq", "Tp+Tq"]],
    )
    text = Path(path).read_text()
    assert "stationarity = #pim.stationarity<kv>" in text, text
    assert "tensor<1x64x" in text, text
    assert "tensor<64x128x" in text, text
    assert "tensor<128x64x" not in text, text


def test_attention_matmul_declares_what_does_not_repeat_over_the_history():
    """四个注意力节点的 pimir 要说明自己按一块历史编的，以及哪部分只读写一次。

    GeneSim 只认「相位链里的 perBlock 相」按块计费；这四份 pimir 没有相位链，
    不打这个标注，它们的代价就与历史长度无关——同口径对照里四节点会被算得
    便宜一个数量级（见 genesim/docs/paged-attn-vs-four-node-20261030.md）。

    判据是**两份形状一模一样的产物标注不同**：得分乘的 q 只读一次，上下文乘
    的累加结果只写一次，混用一份会把固定开销记到错误的算子上。
    """
    from genesim_bridge.placement_export import _bpath_pimir

    shapes = [[128, 128], [128, 128]], [[128, 128]]
    score = Path(_bpath_pimir("matmul", *shapes, op_type="GEMV_SCORE")).read_text()
    context = Path(_bpath_pimir("matmul", *shapes, op_type="GEMV_CONTEXT")).read_text()

    assert "pim.kvBlockTokens = 128 : i64" in score, score
    assert "pim.kvFixedIn = 16384 : i64" in score, score
    assert "pim.kvFixedOut = 0 : i64" in score, score
    assert "pim.kvFixedIn = 0 : i64" in context, context
    assert "pim.kvFixedOut = 16384 : i64" in context, context


def test_mask_and_softmax_repeat_whole_over_the_history():
    """掩码与 softmax 没有固定部分：整份算子逐块跑，两个固定量都是 0。"""
    from genesim_bridge.placement_export import _bpath_pimir

    mask = Path(_bpath_pimir("mask", [[128, 128], [128, 128]],
                             [[128, 128]], op_type="MASK")).read_text()
    assert "pim.kvBlockTokens = 128 : i64" in mask, mask
    assert "pim.kvFixedIn = 0 : i64" in mask and "pim.kvFixedOut = 0 : i64" in mask


def test_ops_without_kv_history_carry_no_block_annotation():
    """不读 KV 历史的算子不被标成块循环：rope 整份只跑一次。"""
    from genesim_bridge.placement_export import _bpath_pimir

    text = Path(_bpath_pimir("rope", [["Tq", 128]], [["Tq", 128]],
                             op_type="ROPE")).read_text()
    assert "pim.kvBlockTokens" not in text, text


def test_block_annotation_lands_on_the_function_not_the_op():
    """标注必须写在 `tt.func` 上：softmax 展开成六个 op，写在 op 上会丢。"""
    from genesim_bridge.placement_export import _bpath_pimir

    text = Path(_bpath_pimir("softmax", [[128, 128]], [[128, 128]],
                             op_type="SOFTMAX")).read_text()
    func_line = next(line for line in text.splitlines()
                     if line.strip().startswith("tt.func"))
    assert "pim.kvBlockTokens" in func_line, func_line
    # 函数体里的 pim.* 行不该各挂一份。
    assert text.count("pim.kvBlockTokens") == 1, text


def test_template_trace_is_rejected_without_an_opt_out(tmp_path) -> None:
    """来源校验没有放宽开关，模板 trace 在默认调用下就被拒。

    评审 r2 问题 5：`expect_pimir` 全仓没有调用点传 False，是死参数。
    校验函数不带这个开关，模板产物一律拒绝。
    """
    import json
    import struct

    from scripts.run_full_pipeline import StepFailed, verify_trace_provenance

    traces = tmp_path / "pim_traces"
    traces.mkdir()
    meta = {"op_id": 7, "op_type": "ROPE",
            "compile_signature": {"trace_source": "template"}}
    body = json.dumps(meta).encode()
    header = b"PIMT" + struct.pack("<I", 1) + struct.pack("<Q", 0) \
        + struct.pack("<I", len(body))
    (traces / "op_7_ROPE.pim_trace").write_bytes(header + body)
    config = tmp_path / "sim.yaml"
    config.write_text("{}\n")

    with pytest.raises(StepFailed, match="ROPE"):
        verify_trace_provenance(tmp_path, config)


def test_template_trace_of_a_non_gemm_is_rejected(tmp_path) -> None:
    """非 GEMM 的 trace 走了手写模板也要被拒绝。

    校验原先只扫 op_*_GEMM.pim_trace，注意力那一组（ROPE、MASK、SOFTMAX、
    GEMV）退回模板时照样通过，算子编译器的分块进不了代价链。
    """
    import json
    import struct

    from scripts.run_full_pipeline import StepFailed, verify_trace_provenance

    traces = tmp_path / "pim_traces"
    traces.mkdir()
    meta = {"op_id": 7, "op_type": "ROPE",
            "compile_signature": {"trace_source": "template"}}
    # 与 genesim `save_trace_file` 同一布局：PIMT + version(4) + 指令条数(8)
    # + 元数据长度(4)。简化头会在「头部损坏」分支被拒，测不到来源校验。
    body = json.dumps(meta).encode()
    header = b"PIMT" + struct.pack("<I", 1) + struct.pack("<Q", 0) \
        + struct.pack("<I", len(body))
    (traces / "op_7_ROPE.pim_trace").write_bytes(header + body)
    config = tmp_path / "sim.yaml"
    config.write_text("{}\n")

    with pytest.raises(StepFailed, match="ROPE"):
        verify_trace_provenance(tmp_path, config)


def test_trace_metadata_rejects_a_truncated_file(tmp_path) -> None:
    """损坏的 trace 文件要给出可读的错误，不能抛解码异常。

    仿真中断时留下的半截文件没有 `{`，按字节扫描会抛 `ValueError`，
    流水线的错误口径是 `StepFailed`。
    """
    from scripts.run_full_pipeline import StepFailed, _trace_metadata

    traces = tmp_path / "pim_traces"
    traces.mkdir()
    path = traces / "op_7_ROPE.pim_trace"
    path.write_bytes(b"PIMT" + b"\x00" * 8)
    with pytest.raises(StepFailed, match="op_7_ROPE"):
        _trace_metadata(path)


def test_trace_metadata_rejects_a_header_whose_length_overruns(tmp_path) -> None:
    """头部是 PIMT 但元数据长度超出文件时要报错，不能退回扫描。

    长度字段与文件实际大小矛盾说明头部损坏。文件后面碰巧有一段 JSON 时，
    按字节扫描会把它当成元数据返回，损坏被静默放过。
    """
    import json
    import struct

    from scripts.run_full_pipeline import StepFailed, _trace_metadata

    traces = tmp_path / "pim_traces"
    traces.mkdir()
    path = traces / "op_7_ROPE.pim_trace"
    body = json.dumps({"op_id": 7}).encode()
    header = b"PIMT" + struct.pack("<I", 1) + struct.pack("<Q", 0) \
        + struct.pack("<I", len(body) + 100)
    path.write_bytes(header + body)
    with pytest.raises(StepFailed, match="op_7_ROPE"):
        _trace_metadata(path)


def test_trace_metadata_survives_a_header_byte_of_0x7b(tmp_path) -> None:
    """头部字节恰好是 `{` 时，元数据解析不能错位。

    trace 头是 `PIMT` + version(4) + 指令条数(8) + 元数据长度(4)。解析按
    "找第一个 `{`" 定位时，这 12 个字节里任意一个等于 0x7B 就会落到 JSON
    之前，`verify_trace_provenance` 直接抛解码错误。
    """
    import json
    import struct

    from scripts.run_full_pipeline import _trace_metadata

    traces = tmp_path / "pim_traces"
    traces.mkdir()
    meta = {"op_id": 7, "op_type": "ROPE",
            "compile_signature": {"trace_source": "pimir"}}
    body = json.dumps(meta).encode()
    # 指令条数取 0x7B，落在 8 字节小端计数的最低字节上。
    header = b"PIMT" + struct.pack("<I", 1) + struct.pack("<Q", 0x7B) \
        + struct.pack("<I", len(body))
    (traces / "op_7_ROPE.pim_trace").write_bytes(header + body)

    parsed = _trace_metadata(traces / "op_7_ROPE.pim_trace")
    assert parsed["op_id"] == 7
    assert parsed["compile_signature"]["trace_source"] == "pimir"


def test_simulation_step_rejects_a_stale_sidecar(tmp_path, monkeypatch) -> None:
    """仿真步骤要拒绝与磁盘产物对不上的 sidecar，不能只在主流程里才查。

    sidecar 记的是绝对路径。缓存被重建过、而 sidecar 还是旧的时，路径还在、
    内容已经变了，`pimir_sha256` 与磁盘对不上。只查 trace 来源发现不了这个：
    仿真照样跑完，代价链吃的却不是当前的算子编译产物。
    """
    import json

    import scripts.run_full_pipeline as pipeline
    from scripts.run_full_pipeline import StepFailed

    pimir = tmp_path / "cache.pimir.mlir"
    pimir.write_text("module {}\n")
    sidecar = tmp_path / "models" / "llama2_7b_placement.json"
    sidecar.parent.mkdir()
    sidecar.write_text(json.dumps({
        "operators": {"4": {
            "op_type": "GEMM",
            "pimir_path": str(pimir),
            "pimir_sha256": "0" * 64,
        }},
    }))
    from genesim_bridge.product_bundle import (
        ProductBundle, compute_lineage_id)

    sidecar_data = json.loads(sidecar.read_text())
    sidecar_data["requires_pimir"] = True
    sidecar_data["hw_budget"] = {
        "mram_bytes_per_dpu": 8 * 1024 ** 3,
        "sys_reserve_bytes": 64 * 1024 ** 2, "align": 64}
    bundle = ProductBundle(tmp_path / "products", "stale")
    (bundle.dir / "llama2_7b_placement.json").write_text(
        json.dumps(sidecar_data))
    (bundle.dir / "entry.ir").write_text(json.dumps(
        {"operators": [{"op_id": 4, "op_type": "GEMM"}]}))
    (bundle.dir / "ext.json").write_text("{}")
    for name in ("llama2_7b_placement.json", "entry.ir", "ext.json"):
        bundle.register_member(name)
    inputs = {"model_id": "m", "ir_fingerprint": "f" * 64,
              "compile_params": {"num_stages": 1},
              "opcompiler_fingerprint": "c"}
    bundle_dir = bundle.finalize(
        lineage_id=compute_lineage_id(**inputs), lineage_inputs=inputs,
        entry_ir="entry.ir",
        placement="llama2_7b_placement.json",
        extensions="ext.json")
    config = tmp_path / "conf" / "conf.yaml"
    config.parent.mkdir()
    config.write_text(
        f"scheduler:\n  product_bundle: {bundle_dir}\n")

    monkeypatch.setattr(pipeline, "_genesim_sim_command", lambda *a, **k: ["true"])
    monkeypatch.setattr(pipeline, "_run", lambda *a, **k: None)
    summary = tmp_path / "results" / "summary.json"
    summary.parent.mkdir()
    summary.write_text(json.dumps({"total_time_s": 1.0, "throughput_tokens_per_s": 1.0}))

    with pytest.raises(StepFailed, match="哈希不符"):
        pipeline.step_e_simulate(
            tmp_path, "conf.yaml", tmp_path / "logs", label="pytest")


def test_simulation_step_rejects_a_template_trace(tmp_path, monkeypatch) -> None:
    """仿真步骤本身要拒绝模板 trace，不能只在流水线主流程里才查。

    `verify_trace_provenance` 原先只挂在 `run_full_pipeline.py` 的主流程上，
    慢速仿真测试走 `step_e_simulate`，绕开了它。于是整批 trace 退回手写模板
    时，这条测试照样是绿的。
    """
    import json
    import struct

    import scripts.run_full_pipeline as pipeline
    from scripts.run_full_pipeline import StepFailed

    traces = tmp_path / "logs" / "pim_traces_pytest"
    meta = {"op_id": 7, "op_type": "ROPE",
            "compile_signature": {"trace_source": "template"}}
    body = json.dumps(meta).encode()
    header = b"PIMT" + struct.pack("<I", 1) + struct.pack("<Q", 0) \
        + struct.pack("<I", len(body))

    def fake_run(cmd, *, cwd, log_path) -> None:
        # E 阶段使用本次运行号下的独立空 trace 目录，模板产物在运行期间写入。
        traces.mkdir(exist_ok=True)
        (traces / "op_7_ROPE.pim_trace").write_bytes(header + body)

    config = tmp_path / "conf" / "conf.yaml"
    config.parent.mkdir()
    config.write_text("{}\n")

    monkeypatch.setattr(pipeline, "_genesim_sim_command", lambda *a, **k: ["true"])
    monkeypatch.setattr(pipeline, "_run", fake_run)

    with pytest.raises(StepFailed, match="ROPE"):
        pipeline.step_e_simulate(
            tmp_path, "conf.yaml", tmp_path / "logs", label="pytest")


def test_the_no_consumer_sidecar_fields_are_registered() -> None:
    """三个无消费者字段必须显式登记理由（需求 P1-2 的豁免机制）。

    缺了这条登记就无法区分「有意为之的调试字段」与「漏接的语义字段」，
    后续清理死字段时会把它们一起删掉。登记内容要与真实写入的字段对齐：
    登记表漏一个、或登记了并不写入的名字，两种漂移都要报出来。
    """
    import re

    from genesim_bridge.placement_export import DEBUG_ONLY_SIDECAR_FIELDS

    assert DEBUG_ONLY_SIDECAR_FIELDS == {"semantic_role", "weight", "shard_axis"}
    text = (Path(__file__).parent.parent
            / "genesim_bridge" / "placement_export.py").read_text(encoding="utf-8")
    # 只看**写入点**形态，并排除登记表自己那一行：按子串扫的话
    # `"semantic_role"` 在 `frozenset({...})` 里就命中了，写入点删光也照样通过。
    body = "\n".join(
        line for line in text.splitlines()
        if not line.lstrip().startswith("DEBUG_ONLY_SIDECAR_FIELDS"))
    for name in DEBUG_ONLY_SIDECAR_FIELDS:
        write = (re.search(rf'"{name}"\s*:', body)
                 or re.search(rf'\[\s*"{name}"\s*\]\s*=', body))
        assert write, f"{name} 登记了但没有写入点"


def test_fused_activations_follow_the_graph(annotated_tiny_llama, tmp_path) -> None:
    """融合清单来自图上的标记，而不是从模型 IR 的形状猜。

    图编译器折了激活才有条目；没跑融合 pass 的图一份都没有，即使 IR 里
    gate 投影后紧接 silu。
    """
    from graph.fuse_pim import fuse_for_pim

    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)

    unfused = export_placement_to_genesim(
        annotated_tiny_llama, ir_path, tmp_path / "placed.ir",
        tmp_path / "unfused.json",
    )
    assert unfused["fused_activations"] == []

    fuse_for_pim(annotated_tiny_llama)
    fused = export_placement_to_genesim(
        annotated_tiny_llama, ir_path, tmp_path / "placed.ir",
        tmp_path / "fused.json",
    )
    entries = fused["fused_activations"]
    assert entries, "图上折了激活，sidecar 却没有记录"
    assert all(entry["activation"] == "silu" for entry in entries)
    assert {entry["layer"] for entry in entries} == {0}
    assert all(entry["role"] == "gate_proj" for entry in entries)


def test_fused_gate_kernel_carries_the_activation(annotated_tiny_llama, tmp_path) -> None:
    """图上折了激活的投影，编出的 kernel 必须带上激活属性。

    同形状的两个投影共用一份 kernel：gate 折了 silu、up 没折，编出来却是
    同一份不带激活的文本。仿真时延取自这份 kernel 的 trace，激活代价因此
    一分不付，融合只剩「被吸收节点不计费」的收益。
    """
    from graph.fuse_pim import fuse_for_pim

    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)
    fuse_for_pim(annotated_tiny_llama)

    # 这个夹具的 K 只有 16（fp16 一行 32 字节），装不下 64 字节对齐的分块；
    # 本用例只核对激活属性，用小对齐的显式硬件配置，真实产物的 64 字节
    # 对齐由主链导出用例覆盖。
    from contracts.op_contract import PIMHardwareConfig
    hardware = PIMHardwareConfig(
        num_dpus=4, num_tasklets=4, mram_bytes_per_dpu=1 << 28,
        wram_bytes_per_dpu=65536, dma_align=8)
    sidecar = export_placement_to_genesim(
        annotated_tiny_llama, ir_path, tmp_path / "placed.ir",
        tmp_path / "sc.json", measure_kernel_tiles=True, hardware=hardware,
    )

    gate = next(
        op_id for op_id, role in _FIXTURE_GEMM_ROLES if role == "gate_proj")
    up = next(op_id for op_id, role in _FIXTURE_GEMM_ROLES if role == "up_proj")
    gate_text = Path(sidecar["operators"][str(gate)]["pimir_path"]).read_text()
    up_text = Path(sidecar["operators"][str(up)]["pimir_path"]).read_text()
    assert "act_spec" in gate_text, "折了激活的投影 kernel 里没有激活属性"
    assert "act_spec" not in up_text, "没折激活的投影不该带激活属性"
    # 融合只加激活，不得把分块 GEMM 换成相位链：那样计算项归零、字节口径也变。
    assert "tt.dot" in gate_text, "折了激活的投影丢掉了分块 GEMM"
    assert "tt.dot" in up_text
    import sys
    from genesim_bridge.paths import genesim_root
    root = str(genesim_root() / "src")
    if root not in sys.path:
        sys.path.insert(0, root)
    from pim.pim_isa import OPCODE_LUT, OPCODE_MAC, decode_instruction
    from pim.pimir_trace import compile_from_pimir

    gate_ops = [decode_instruction(raw)["opcode"]
                for raw in compile_from_pimir(gate_text)]
    up_ops = [decode_instruction(raw)["opcode"]
              for raw in compile_from_pimir(up_text)]
    assert gate_ops.count(OPCODE_MAC) == up_ops.count(OPCODE_MAC) > 0
    assert gate_ops.count(OPCODE_LUT) == 1
    assert up_ops.count(OPCODE_LUT) == 0


def test_sidecar_records_compiler_strategy_and_profile_hash(
        annotated_tiny_llama, tmp_path) -> None:
    """sidecar 要能回读策略、DPU 映射、三档容量与编译画像摘要。"""
    from contracts.hardware_profile import load_profile
    from graph.strategy import llama_strategy

    profile = load_profile(
        Path(__file__).resolve().parent.parent / "contracts" / "profiles"
        / "generic.json")
    strategy = llama_strategy(
        4, num_stages=1, num_heads=NUM_HEADS, num_kv_heads=NUM_HEADS,
        intermediate_size=INTERMEDIATE_SIZE, vocab_size=32000, num_layers=1)
    hardware = profile.to_pim_hardware_config(4, 4)
    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)
    sidecar = export_placement_to_genesim(
        annotated_tiny_llama, ir_path, tmp_path / "placed.ir",
        tmp_path / "sc.json", hardware=hardware, strategy=strategy,
        profile=profile, sys_reserve_bytes=0,
        dpu_to_cluster=((0, 0), (0, 1), (0, 2), (0, 3)))
    compiler = sidecar["compiler"]
    assert compiler["strategy"]["name"] == strategy.name
    assert compiler["strategy"]["tp_width"] == 4
    assert compiler["hardware"]["optimizations"] == (
        hardware.optimizations.to_payload())
    assert compiler["compile_profile_sha256"] == profile.compile_profile_sha256()
    assert compiler["physical_mram_bytes"] == profile.cluster_memory_bytes
    assert compiler["usable_mram_bytes"] == profile.cluster_memory_bytes
    assert sidecar["dpu_to_cluster"] == [[0, 0], [0, 1], [0, 2], [0, 3]]


def test_placement_export_prepares_fusion_before_sidecar(annotated_tiny_llama, tmp_path) -> None:
    """放置导出入口应先运行图融合，sidecar 才能带上融合清单。"""
    from scripts.export_pp_placement import _fuse_for_placement

    _fuse_for_placement(annotated_tiny_llama)
    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)
    sidecar = export_placement_to_genesim(
        annotated_tiny_llama, ir_path, tmp_path / "placed.ir",
        tmp_path / "fused.json",
    )
    assert sidecar["fused_activations"]


def test_kv_operators_are_attributed_to_the_kv_zone(tmp_path) -> None:
    """读 KV 缓存的注意力算子标成 kv 区，归属来自内存规划的 KV 规格。

    没给 KV 规格就一个都不标：区间归属是图编译器内存决策的一部分。
    """
    from memory.kv_layout import KVRegionSpec

    from genesim_bridge.placement_export import _mark_kv_zone

    ir = {
        "num_layers": 1,
        "subgraphs": [[0, 1, 2]],
        "operators": [
            {"op_id": 0, "op_type": "GEMV_SCORE"},
            {"op_id": 1, "op_type": "GEMV_CONTEXT"},
            {"op_id": 2, "op_type": "SOFTMAX"},
        ],
    }
    sidecar = {"operators": {
        str(op_id): {"op_type": op["op_type"], "shards": []}
        for op_id, op in enumerate(ir["operators"])
    }}

    _mark_kv_zone(ir, sidecar, None)
    assert not [e for e in sidecar["operators"].values() if e.get("zone")]

    kv_specs = {
        dpu_id: KVRegionSpec(
            dpu_id=dpu_id, layers=[0], kv_heads=[0], q_heads_by_kv={0: [0]},
            max_seq=16, head_dim=HIDDEN_SIZE // NUM_HEADS, dtype_bytes=2,
            kv_base=0,
        )
        for dpu_id in range(NUM_DPUS)
    }
    _mark_kv_zone(ir, sidecar, kv_specs)
    zoned = {op_id: e for op_id, e in sidecar["operators"].items()
             if e.get("zone")}
    assert set(zoned) == {"0", "1"}, zoned
    assert all(e["zone"] == "kv" for e in zoned.values())


def test_a_layer_without_kv_gets_no_zone() -> None:
    """只持有其它层 KV 的 DPU 不该把这一层的注意力算子标成 kv。"""
    from memory.kv_layout import KVRegionSpec

    from genesim_bridge.placement_export import _mark_kv_zone

    ir = {
        "num_layers": 1,
        "subgraphs": [[0]],
        "operators": [{"op_id": 0, "op_type": "GEMV_SCORE"}],
    }
    sidecar = {"operators": {"0": {"op_type": "GEMV_SCORE", "shards": []}}}
    kv_specs = {0: KVRegionSpec(
        dpu_id=0, layers=[7], kv_heads=[0], q_heads_by_kv={0: [0]},
        max_seq=16, head_dim=HIDDEN_SIZE // NUM_HEADS, dtype_bytes=2,
        kv_base=0,
    )}

    _mark_kv_zone(ir, sidecar, kv_specs)

    assert "zone" not in sidecar["operators"]["0"]


def test_measured_gate_kernel_is_fused_by_the_operator_compiler(monkeypatch) -> None:
    """带激活的投影要让 A 路编译请求带上 activation，由 FlagTree 融合。

    原来先编不带激活的内核，再用正则往 tt.dot 上贴属性，算子层融合在
    GeneSim 旁支上从来不触发。
    """
    import opcompiler_bridge.driver as driver
    from contracts.op_contract import PIMHardwareConfig
    from genesim_bridge.placement_export import _measure_kernel_tile_n

    seen = []
    real = driver.compile_op

    def spy(request, **kwargs):
        seen.append(request)
        return real(request, **kwargs)

    monkeypatch.setattr(driver, "compile_op", spy)
    hw = PIMHardwareConfig(num_dpus=1, num_tasklets=4, mram_bytes_per_dpu=1 << 32,
                           wram_bytes_per_dpu=65536, dma_align=64)
    _tile, path, _placed, _tile_m = _measure_kernel_tile_n(
        256, 512, "float16", hw, {}, activation="silu")
    assert [r.activation for r in seen] == ["silu"], seen
    text = Path(path).read_text()
    assert "activation = #pim.act_spec<kind = silu>" in text
    assert "math.exp" not in text


def test_fused_activations_follow_tiled_gate_blocks() -> None:
    """图层分块后权重的直接用户是切片，融合清单要穿过切片找到带标记的子块。"""
    from torch.fx import Graph

    from genesim_bridge.placement_export import _activation_of, _fused_activations
    from graph.opt_passes import fuse_linear_activation, optimize_graph

    name = "layers.0.mlp.gate_proj.weight"
    graph = Graph()
    x = graph.placeholder("x")
    w = graph.get_attr(name)
    lin = graph.call_function(torch.ops.aten.linear.default, (x, w))
    out = graph.call_function(torch.ops.aten.silu.default, (lin,))
    graph.output(out)
    gm = GraphModule({name: torch.empty(128, 64, dtype=torch.float16)}, graph)
    x.meta["val"] = torch.empty(4, 64, dtype=torch.float16)
    w.meta["val"] = torch.empty(128, 64, dtype=torch.float16)
    lin.meta["val"] = torch.empty(4, 128, dtype=torch.float16)
    out.meta["val"] = torch.empty(4, 128, dtype=torch.float16)

    assert optimize_graph(gm, wram_bytes=2048).tiled == 1
    assert fuse_linear_activation(gm) == 1
    assert _fused_activations(gm) == [
        {"layer": 0, "role": "gate_proj", "activation": "silu"}]
    (weight,) = [n for n in gm.graph.nodes if n.op == "get_attr"]
    assert _activation_of(weight) == "silu"


def test_moe_weight_patterns_cover_router_and_every_expert() -> None:
    """MoE 的权重匹配：router 独立，专家投影按 expert_id 精确定位。"""
    from genesim_bridge.placement_export import _role_of_weight, _weight_pattern

    assert _weight_pattern(7, "router") == "layers.7.mlp.gate.weight"
    assert _weight_pattern(7, "gate_proj", 3) == (
        "layers.7.mlp.experts.3.gate_proj.weight")
    assert _weight_pattern(7, "down_proj", 127) == (
        "layers.7.mlp.experts.127.down_proj.weight")
    assert _role_of_weight(
        "model.model.layers.7.mlp.experts.3.gate_proj.weight") == ("gate_proj", 3)
    assert _role_of_weight(
        "model.model.layers.7.mlp.gate.weight") == ("router", -1)
    assert _role_of_weight(
        "model.model.layers.7.self_attn.q_proj.weight") == ("q_proj", -1)
    assert _role_of_weight("model.model.embed_tokens.weight") is None


def test_moe_gemm_must_carry_expert_id() -> None:
    """MoE IR 里同层同角色的 128 个专家 GEMM 必须靠 expert_id 区分。"""
    from genesim_bridge.placement_export import _assert_every_gemm_has_known_role

    ir = {
        "moe_num_experts": 4,
        "operators": [
            {"op_id": 0, "op_type": "GEMM", "semantic_role": "gate_proj"},
            {"op_id": 1, "op_type": "GEMM", "semantic_role": "gate_proj",
             "expert_id": 1},
            {"op_id": 2, "op_type": "GEMM", "semantic_role": "router",
             "expert_id": 0},
        ],
    }
    with pytest.raises(ValueError, match="expert_id"):
        _assert_every_gemm_has_known_role(ir)


def test_dense_llama_gemm_rejects_expert_id() -> None:
    """稠密 IR 的 gate/up/down 是层内唯一的 FFN，不该带专家号。"""
    from genesim_bridge.placement_export import _assert_every_gemm_has_known_role

    ir = {
        "operators": [
            {"op_id": 0, "op_type": "GEMM", "semantic_role": "q_proj"},
            {"op_id": 1, "op_type": "GEMM", "semantic_role": "gate_proj",
             "expert_id": 3},
        ],
    }
    with pytest.raises(ValueError, match="稠密模型"):
        _assert_every_gemm_has_known_role(ir)


def test_unknown_device_op_is_not_silently_exempted() -> None:
    """未知设备算子不能自动进豁免清单。

    原实现对任何非 GEMM 的缺产物算子都写一条「该算子类型没有 pim mlir 原语」，
    `BRAND_NEW_OP` 也能被豁免、随后按 dpu_id 钉到设备上，严格模式的缺项预检
    只查 PIM 算子，于是整条绕过。
    """
    from genesim_bridge.placement_export import _build_pimir_exempt_ops

    ir = {"operators": [
        {"op_id": 0, "op_type": "MODEL_INPUT", "device_hint": "auto"},
        {"op_id": 1, "op_type": "BRAND_NEW_OP", "device_hint": "pim"},
    ]}
    with pytest.raises(ValueError, match="BRAND_NEW_OP"):
        _build_pimir_exempt_ops(ir, {"operators": {}})


def test_legitimate_exemptions_are_registered() -> None:
    """host 与模型边界是合法豁免，host GEMM 必须带导出时的落点证据。"""
    from genesim_bridge.placement_export import _build_pimir_exempt_ops

    ir = {"operators": [
        {"op_id": 0, "op_type": "MODEL_INPUT", "device_hint": "auto"},
        {"op_id": 1, "op_type": "MODEL_OUTPUT", "device_hint": "auto"},
        {"op_id": 2, "op_type": "MOE_ROUTE", "device_hint": "cpu"},
        {"op_id": 3, "op_type": "GEMM", "semantic_role": "gate_proj",
         "expert_id": -1, "device_hint": "cpu"},
        {"op_id": 4, "op_type": "SOFTMAX", "device_hint": "pim"},
    ]}
    sidecar = {
        "operators": {
            "4": {"op_type": "SOFTMAX", "pimir_path": "/tmp/x.pimir.mlir"},
        },
        "host_gemms": {"3": {
            "op_type": "GEMM", "device_hint": "cpu",
            "semantic_role": "gate_proj",
            "weight": "model.layers.0.mlp.gate_proj.weight",
        }},
    }
    exempt = _build_pimir_exempt_ops(ir, sidecar)
    assert set(exempt) == {"0", "1", "2", "3"}
    assert exempt["0"]["reason"].startswith("模型入口")
    assert exempt["2"]["reason"].startswith("host")
    assert exempt["2"]["device_hint"] == "cpu"
    assert exempt["3"]["weight"].endswith("gate_proj.weight")


def test_device_gemm_without_pimir_cannot_be_exempted() -> None:
    """router/注意力投影/输出头落在 DPU 上，缺 pimir 必须导出失败。"""
    from genesim_bridge.placement_export import _build_pimir_exempt_ops

    ir = {"operators": [
        {"op_id": 0, "op_type": "GEMM", "semantic_role": "router",
         "expert_id": -1, "device_hint": "pim"},
    ]}
    with pytest.raises(ValueError, match="op0"):
        _build_pimir_exempt_ops(ir, {"operators": {}})


def test_host_gemm_exemption_without_export_evidence_is_rejected() -> None:
    """IR 标了 host，但导出条目没有落点证据（手写豁免）时拒绝。"""
    from genesim_bridge.placement_export import _build_pimir_exempt_ops

    ir = {"operators": [
        {"op_id": 0, "op_type": "GEMM", "semantic_role": "gate_proj",
         "expert_id": -1, "device_hint": "cpu"},
    ]}
    with pytest.raises(ValueError, match="落点证据"):
        _build_pimir_exempt_ops(ir, {"operators": {}})


def test_export_step_rejects_a_fresh_sidecar_without_hashes(
    tmp_path, monkeypatch,
) -> None:
    """导出步骤自己产出的 sidecar 缺 pimir_sha256 必须失败。

    `--skip-simulation` 只跑到导出，旧实现遇到缺哈希就打印一句"旧产物"并
    跳过核对，严格模式在只编译到 sidecar 的路径上完全失效。
    """
    import scripts.run_full_pipeline as pipeline
    from backend.architectures import ARCHITECTURES
    from scripts.run_full_pipeline import StepFailed

    models = tmp_path / "models"
    models.mkdir()
    pimir = tmp_path / "cache.pimir.mlir"
    pimir.write_text("module {}\n")
    # 覆盖校验对着源 IR 做：sidecar 的 op_id/角色必须能在图骨架里找到。
    (models / "llama2_7b.ir").write_text(json.dumps({
        "operators": [
            {"op_id": 4, "op_type": "GEMM", "semantic_role": "q_proj",
             "expert_id": -1, "input_shapes": [["Tq", 64]],
             "output_shapes": [["Tq", 64]]},
        ],
        "dependencies": [], "subgraphs": [[4]],
    }))
    sidecar = models / "llama2_7b_tp2_pp2_placement.json"
    sidecar.write_text(json.dumps({
        "version": 3,
        "requires_pimir": True,
        "operators": {"4": {
            "op_type": "GEMM",
            "shards": [{"dpu_id": 0, "local_in_features": 64,
                        "local_out_features": 64}],
            "semantic_role": "q_proj",
            "kernel_tile_n": 32,
            "pimir_path": str(pimir),
        }},
        "collectives": [],
        "fused_activations": [],
        "hw_budget": {"mram_bytes_per_dpu": 8 * 2**30,
                      "sys_reserve_bytes": 64 * 2**20, "align": 64},
    }))

    import scripts.export_pp_placement as epp
    monkeypatch.setattr(epp, "export_compiled", lambda *a, **k: None)
    from types import SimpleNamespace

    with pytest.raises(StepFailed, match="pimir_sha256"):
        pipeline.step_bcd_export(
            tmp_path / "model", ARCHITECTURES["llama"],
            ir_path=models / "llama2_7b.ir", out_dir=models,
            build={"compiled": None, "strategy": SimpleNamespace(name="tp2_pp2"),
                   "hw": None, "hardware": None})


def test_pipeline_resolves_one_moe_execution_for_all_stages(tmp_path) -> None:
    """主链只解析一次执行语义：MoE 缺省精确行数（2026-11-19 转默认），非 MoE 为空。"""
    import scripts.run_full_pipeline as pipeline

    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "model_type": "qwen3_moe", "num_experts": 128,
        "num_experts_per_tok": 8}))
    assert pipeline._resolve_moe_execution(tmp_path) == "exact_dispatch"

    config.write_text(json.dumps({"model_type": "llama"}))
    assert pipeline._resolve_moe_execution(tmp_path) == ""


def test_model_level_lm_head_is_exported_with_its_own_weight(
    annotated_tiny_llama, tmp_path
) -> None:
    """输出头不属于任何一层，但必须拿到自己的放置、分片与权重。

    逐层循环只看 subgraph，模型级 GEMM 会整条漏掉：sidecar 里没有条目、
    GeneSim 没有 pimir、trace 与词表 FLOPs 都缺。这里锚定它真的被导出。
    """
    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path, lm_head=True)

    sidecar = export_placement_to_genesim(
        annotated_tiny_llama, ir_path,
        tmp_path / "placed.ir", tmp_path / "sc.json",
    )

    lm_id = str(len(_FIXTURE_GEMM_ROLES) + 4)
    entry = sidecar["operators"][lm_id]
    assert entry["op_type"] == "GEMM"
    assert entry["semantic_role"] == "lm_head"
    assert entry["weight"].endswith("lm_head.weight")
    assert len(entry["shards"]) == NUM_DPUS
    assert entry["shard_axis"] == "output_channel"
    # 输出头的本地分片必须按词表维切，不能落到别的投影形状上。
    assert sum(
        shard["local_out_features"] for shard in entry["shards"]
    ) == 32000
    placed = json.loads((tmp_path / "placed.ir").read_text())
    lm_op = next(op for op in placed["operators"]
                 if op["semantic_role"] == "lm_head")
    assert lm_op["device_hint"] == "pim"
    assert lm_op["local_output_shapes"] == [["Tq", 32000 // NUM_DPUS]]
    # 融合清单只描述层内投影，模型级输出头不能被当成层权重去解析层号。
    assert all(
        entry["role"] != "lm_head"
        for entry in sidecar["fused_activations"])


def test_lm_head_with_expert_id_is_rejected() -> None:
    """输出头是整图一份的权重，带专家号说明身份已经错位。"""
    from genesim_bridge.placement_export import (
        _assert_every_gemm_has_known_role)

    ir = {
        "moe_num_experts": 4,
        "operators": [{
            "op_id": 0, "op_type": "GEMM",
            "semantic_role": "lm_head", "expert_id": 1,
        }],
    }
    with pytest.raises(ValueError, match="lm_head"):
        _assert_every_gemm_has_known_role(ir)


def test_sidecar_carries_the_single_capacity_contract(
    annotated_tiny_llama, tmp_path
) -> None:
    """sidecar 回传容量契约，GeneSim 用它核对两侧不是 4/8/16 GiB 三套预算。"""
    from memory.mem_planner import default_hw_budget

    hw = default_hw_budget()
    assert hw.mram_bytes == 8 * 2**30
    assert hw.sys_reserve_bytes == 64 * 2**20
    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)
    sidecar = export_placement_to_genesim(
        annotated_tiny_llama, ir_path,
        tmp_path / "placed.ir", tmp_path / "sc.json",
        hw_budget=hw,
    )
    assert sidecar["hw_budget"] == {
        "mram_bytes_per_dpu": 8 * 2**30,
        "sys_reserve_bytes": 64 * 2**20,
        "align": 64,
    }
    # 两仓各自持有同一份容量契约，跨仓测试钉住逐值相等：只改一侧会在这里
    # 失败，而不是等仿真启动时才发现两侧预算不一致。
    from genesim_bridge.paths import genesim_root
    genesim_src = genesim_root() / "src"
    if str(genesim_src) not in sys.path:
        sys.path.insert(0, str(genesim_src))
    from pim.capacity import (
        DPU_DMA_ALIGN, DPU_MRAM_BYTES, DPU_SYS_RESERVE_BYTES,
    )
    assert (DPU_MRAM_BYTES, DPU_SYS_RESERVE_BYTES, DPU_DMA_ALIGN) == (
        hw.mram_bytes, hw.sys_reserve_bytes, hw.align)


def test_default_hardware_and_budget_share_one_alignment() -> None:
    """默认硬件、容量预算与 pim_options 的对齐取自同一契约。"""
    from contracts.op_contract import (
        DEFAULT_HARDWARE_CONFIG, DPU_DMA_ALIGN, default_hardware_config)
    from genesim_bridge.paths import pim_options
    from memory.mem_planner import default_hw_budget, default_site_capacity

    assert DPU_DMA_ALIGN == 64
    assert DEFAULT_HARDWARE_CONFIG.dma_align == DPU_DMA_ALIGN
    assert default_hardware_config().dma_align == DPU_DMA_ALIGN
    assert default_hw_budget().align == DPU_DMA_ALIGN
    assert pim_options()["pim_dma_align"] == DPU_DMA_ALIGN
    hw, hardware = default_site_capacity(num_dpus=8, num_tasklets=4)
    assert hw.align == hardware.dma_align == DPU_DMA_ALIGN
    assert hw.mram_bytes == hardware.mram_bytes_per_dpu


def test_vllm_compile_capacity_uses_the_site_factory() -> None:
    """vLLM 入口的容量/硬件也从同一工厂派生，对齐不能另写 256。"""
    from backend.vllm_worker import vllm_compile_capacity
    from contracts.op_contract import DPU_DMA_ALIGN

    hw, hardware = vllm_compile_capacity(4, 1 << 30, 1 << 20)
    assert hw.align == hardware.dma_align == DPU_DMA_ALIGN == 64
    assert hw.mram_bytes == hardware.mram_bytes_per_dpu == 1 << 30
    assert hardware.num_dpus == 4


def test_compile_rejects_misaligned_budget() -> None:
    """编译入口拒绝 HwBudget.align 与硬件 dma_align 各写一套。"""
    from types import SimpleNamespace

    from contracts.op_contract import PIMHardwareConfig
    from memory.mem_planner import HwBudget
    from runtime.compile import compile_llama2

    hw = HwBudget(mram_bytes=1 << 28, align=256, sys_reserve_bytes=1 << 20)
    hardware = PIMHardwareConfig(
        num_dpus=4, num_tasklets=4, mram_bytes_per_dpu=hw.mram_bytes,
        wram_bytes_per_dpu=65536, dma_align=64)
    model = SimpleNamespace(config=SimpleNamespace(model_type="llama"))
    with pytest.raises(ValueError, match="align"):
        compile_llama2(
            model, None, prefill_seq_len=1, max_seq=1, hw=hw,
            hardware=hardware)


def test_with_budget_rejects_conflicting_module_attributes() -> None:
    """B 路文本已带 8 字节对齐时不能被本次硬件配置静默保留。"""
    from types import SimpleNamespace

    from opcompiler_bridge.pipeline import with_budget

    text = ('module attributes {"pim.dma-align" = 8 : i64, '
            '"pim.mram-bytes" = 8589934592 : i64} {\n}\n')
    hardware = SimpleNamespace(
        wram_bytes_per_dpu=65536, mram_bytes_per_dpu=8589934592,
        dma_align=64)
    with pytest.raises(ValueError, match="dma-align"):
        with_budget(text, hardware)


def test_pimir_hardware_contract_reads_the_real_module_attributes(
    tmp_path: Path) -> None:
    """导出侧核对每份 pim mlir 的对齐/容量，而不是只看 sidecar 自报。"""
    from genesim_bridge.placement_export import _assert_pimir_hardware_contract
    from memory.mem_planner import default_site_capacity

    _, hardware = default_site_capacity()
    good = tmp_path / "good.pimir.mlir"
    good.write_text(
        'module attributes {"pim.dma-align" = 64 : i64, '
        '"pim.mram-bytes" = 8589934592 : i64} {\n}\n')
    bad = tmp_path / "bad.pimir.mlir"
    bad.write_text(
        'module attributes {"pim.dma-align" = 8 : i64, '
        '"pim.mram-bytes" = 8589934592 : i64} {\n}\n')
    _assert_pimir_hardware_contract(
        {"operators": {"0": {"pimir_path": str(good)}}}, hardware)
    with pytest.raises(ValueError, match="dma-align"):
        _assert_pimir_hardware_contract(
            {"operators": {"0": {"pimir_path": str(bad)}}}, hardware)


def test_hw_budget_payload_rejects_weakened_contract() -> None:
    """容量契约在写出时就校验：0 预留、1 字节对齐都不能进 sidecar。"""
    from genesim_bridge.placement_export import _hw_budget_payload
    from memory.mem_planner import HwBudget, default_hw_budget

    assert _hw_budget_payload(default_hw_budget()) == {
        "mram_bytes_per_dpu": default_hw_budget().mram_bytes,
        "sys_reserve_bytes": default_hw_budget().sys_reserve_bytes,
        "align": default_hw_budget().align,
    }
    for bad in (
            HwBudget(mram_bytes=1 << 30, align=64, sys_reserve_bytes=0),
            HwBudget(mram_bytes=1 << 30, align=1, sys_reserve_bytes=1 << 20),
            HwBudget(mram_bytes=1 << 20, align=64, sys_reserve_bytes=1 << 20)):
        with pytest.raises(ValueError):
            _hw_budget_payload(bad)


def _mlp_chain_operators() -> dict:
    """一个 TP=2 的 MLP 三件套：gate/up 列切、down 行切，act/mul 夹在中间。"""
    return {
        0: {"op_id": 0, "op_type": "GEMM", "semantic_role": "gate_proj",
            "input_shapes": [["Tq", 64]], "output_shapes": [["Tq", 64]]},
        1: {"op_id": 1, "op_type": "SILU",
            "input_shapes": [["Tq", 64]], "output_shapes": [["Tq", 64]]},
        2: {"op_id": 2, "op_type": "GEMM", "semantic_role": "up_proj",
            "input_shapes": [["Tq", 64]], "output_shapes": [["Tq", 64]]},
        3: {"op_id": 3, "op_type": "VECTOR_MUL",
            "input_shapes": [["Tq", 64], ["Tq", 64]],
            "output_shapes": [["Tq", 64]]},
        4: {"op_id": 4, "op_type": "GEMM", "semantic_role": "down_proj",
            "input_shapes": [["Tq", 64]], "output_shapes": [["Tq", 64]]},
        5: {"op_id": 5, "op_type": "RMSNORM",
            "input_shapes": [["Tq", 64]], "output_shapes": [["Tq", 64]]},
    }


def _mlp_chain_sidecar() -> dict:
    shards_out = [
        {"dpu_id": 0, "local_in_features": 64, "local_out_features": 32},
        {"dpu_id": 1, "local_in_features": 64, "local_out_features": 32},
    ]
    shards_in = [
        {"dpu_id": 0, "local_in_features": 32, "local_out_features": 64},
        {"dpu_id": 1, "local_in_features": 32, "local_out_features": 64},
    ]
    return {"operators": {
        "0": {"op_type": "GEMM", "shards": shards_out},
        "2": {"op_type": "GEMM", "shards": shards_out},
        "4": {"op_type": "GEMM", "shards": shards_in},
    }}


def _mlp_chain_ir() -> dict:
    return {"dependencies": [
        {"src_op_id": 0, "dst_op_id": 1},
        {"src_op_id": 1, "dst_op_id": 3},
        {"src_op_id": 2, "dst_op_id": 3},
        {"src_op_id": 3, "dst_op_id": 4},
    ]}


def test_bpath_uses_one_token_and_the_mlp_local_width() -> None:
    """B 路 pimir 是一个运行期单位：1 个 token × 该 DPU 的本地宽度。

    trace 运行期按实际 Tq 重复整份单位；若 pimir 自己就按 128 token 和全局
    768 宽编，运行期再乘一遍 Tq，代价会放大两个数量级。只有被 GeneSim TP
    展开按 elementwise 切分的 MLP act/mul 才用本地宽，其余算子保持全局宽。
    """
    from genesim_bridge.placement_export import _attach_bpath_pimir

    operators = _mlp_chain_operators()
    sidecar = _mlp_chain_sidecar()
    _attach_bpath_pimir(operators, sidecar, _mlp_chain_ir())

    for op_id in ("1", "3"):
        entry = sidecar["operators"][op_id]
        assert entry["trace_tokens"] == 1, entry
        # 编译单位保留 IR 的符号维：Tq 表示 token 维、本地宽是特征维。
        expected_inputs = ([["Tq", 32]] if op_id == "1"
                           else [["Tq", 32], ["Tq", 32]])
        assert entry["local_input_shapes"] == expected_inputs, entry
    assert sidecar["operators"]["3"]["local_output_shapes"] == [["Tq", 32]]

    mul_text = Path(sidecar["operators"]["3"]["pimir_path"]).read_text()
    assert "tensor<1x32xf16>" in mul_text, mul_text
    assert "tensor<1x64xf16>" not in mul_text, mul_text
    assert "tensor<128x" not in mul_text, mul_text
    # token 数写进函数属性：形状维序被 TRANSPOSE 挪动后仍能读到正确单位。
    assert "pim.traceTokens = 1 : i64" in mul_text, mul_text

    # 不挨着 MLP 三件套的算子（RMSNORM）保持全局宽，token 维同样是 1。
    rms = sidecar["operators"]["5"]
    assert rms["trace_tokens"] == 1
    assert rms["local_input_shapes"] == [["Tq", 64]]
    rms_text = Path(rms["pimir_path"]).read_text()
    assert "tensor<1x64xf16>" in rms_text, rms_text
    assert "tensor<128x" not in rms_text, rms_text


def test_bpath_view_ops_keep_the_global_width_next_to_tp_gemms() -> None:
    """attention 视图族挨着多分片投影，但 GeneSim 不切它们，宽度必须保持全局。

    只按「相邻 GEMM 的本地宽×片数 == 本算子宽度」匹配会把 RESHAPE 也编成
    1/4 宽，而运行时它仍按整层全局形状执行，trace 与执行形状再次脱节。
    """
    from genesim_bridge.placement_export import _attach_bpath_pimir

    operators = {
        0: {"op_id": 0, "op_type": "GEMM", "semantic_role": "q_proj",
            "input_shapes": [["Tq", 64]], "output_shapes": [["Tq", 64]]},
        1: {"op_id": 1, "op_type": "RESHAPE",
            "input_shapes": [["Tq", 64]],
            "output_shapes": [["Tq", 2, 32]]},
    }
    sidecar = {"operators": {
        "0": {"op_type": "GEMM", "shards": [
            {"dpu_id": 0, "local_in_features": 64, "local_out_features": 32},
            {"dpu_id": 1, "local_in_features": 64, "local_out_features": 32},
        ]},
    }}
    _attach_bpath_pimir(
        operators, sidecar,
        {"dependencies": [{"src_op_id": 0, "dst_op_id": 1}]})

    entry = sidecar["operators"]["1"]
    assert entry["local_input_shapes"] == [["Tq", 64]], entry
    assert entry["local_output_shapes"] == [["Tq", 2, 32]], entry
    text = Path(entry["pimir_path"]).read_text()
    assert "tensor<1x64xf16>" in text, text


def test_bpath_kv_ops_keep_symbolic_history_dims() -> None:
    """四节点注意力的历史维是符号维，不能在 sidecar 单位里固化成占位 128。

    MASK/SOFTMAX 的末维、GEMV_SCORE 的输出末维都是 Tp+Tq；运行期按真实
    历史长度绑定块循环。侧车若只写 128，任何按绑定形状复核的消费方都会把
    合法 trace 当成宽度错配。
    """
    from genesim_bridge.placement_export import _attach_bpath_pimir

    operators = {
        0: {"op_id": 0, "op_type": "GEMV_SCORE",
            "input_shapes": [["Tq", 128], ["Tp+Tq", 128]],
            "output_shapes": [["Tq", "Tp+Tq"]]},
        1: {"op_id": 1, "op_type": "MASK",
            "input_shapes": [["Tq", "Tp+Tq"]],
            "output_shapes": [["Tq", "Tp+Tq"]]},
        2: {"op_id": 2, "op_type": "SOFTMAX",
            "input_shapes": [["Tq", "Tp+Tq"]],
            "output_shapes": [["Tq", "Tp+Tq"]]},
        3: {"op_id": 3, "op_type": "GEMV_CONTEXT",
            "input_shapes": [["Tq", "Tp+Tq"], ["Tp+Tq", 128]],
            "output_shapes": [["Tq", 128]]},
    }
    sidecar = {"operators": {}}
    _attach_bpath_pimir(operators, sidecar, {"dependencies": []})

    score = sidecar["operators"]["0"]
    assert score["local_input_shapes"] == [["Tq", 128], ["Tp+Tq", 128]], score
    assert score["local_output_shapes"] == [["Tq", "Tp+Tq"]], score
    assert sidecar["operators"]["1"]["local_input_shapes"] == [
        ["Tq", "Tp+Tq"]]
    assert sidecar["operators"]["3"]["local_input_shapes"] == [
        ["Tq", "Tp+Tq"], ["Tp+Tq", 128]]
    # 编译时历史维仍取一块 KV 的占位长度，符号只用于声明角色。
    text = Path(score["pimir_path"]).read_text()
    assert "tensor<1x128xi8>" in text, text
    assert "tensor<128x128xi8>" in text, text

def test_export_declares_toolchain_identity(annotated_tiny_llama, tmp_path):
    """外置输出目录也要能从 sidecar 读出编译源码与工具内容身份。"""
    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)
    sidecar = export_placement_to_genesim(
        annotated_tiny_llama, ir_path, tmp_path / "placed.ir",
        tmp_path / "sidecar.json")
    toolchain = sidecar["compiler"]["toolchain"]
    assert len(toolchain["graph_compiler"]["source_sha256"]) == 64
    assert toolchain["tools"]["triton_opt"]["sha256"]
    assert toolchain["tools"]["gcc"]["path"]


def test_tensor_pu_capacity_aggregates_residents_on_the_same_pu() -> None:
    """两个单块都合法但落在同一 TensorPU 时，合计超限必须拒绝。"""
    from types import SimpleNamespace

    from contracts.hardware_profile import load_profile
    from genesim_bridge.placement_export import validate_tensor_pu_capacity
    from memory.mem_planner import ResidentAllocation

    generic = load_profile(REPO_ROOT / "contracts" / "profiles" / "generic.json")
    profile = generic.with_fields(tensors_per_cluster=2)
    capacity = profile.tensor_pu_memory_bytes
    six_tenths = capacity * 6 // 10

    def plan(*allocations):
        return SimpleNamespace(resident_allocations=tuple(allocations))

    # 索引 0 与 1 轮转到不同 TPU：同量分散合法，不能按整簇占用误拒。
    spread = SimpleNamespace(mem_plans={0: plan(
        ResidentAllocation("w0", "w0", six_tenths),
        ResidentAllocation("w1", "w1", six_tenths))})
    assert validate_tensor_pu_capacity(profile, spread) == six_tenths

    # 索引 0 与 2 轮转到同一 TPU：单块都小于限额，合计 1.2 倍必须拒绝。
    together = SimpleNamespace(mem_plans={0: plan(
        ResidentAllocation("w0", "w0", six_tenths),
        ResidentAllocation("w1", "w1", 0),
        ResidentAllocation("w2", "w2", six_tenths))})
    with pytest.raises(ValueError, match="TensorPU"):
        validate_tensor_pu_capacity(profile, together)


def test_tensor_pu_capacity_rejects_one_oversized_block() -> None:
    from types import SimpleNamespace

    from contracts.hardware_profile import load_profile
    from genesim_bridge.placement_export import validate_tensor_pu_capacity
    from memory.mem_planner import ResidentAllocation

    generic = load_profile(REPO_ROOT / "contracts" / "profiles" / "generic.json")
    capacity = generic.tensor_pu_memory_bytes
    compiled = SimpleNamespace(mem_plans={0: SimpleNamespace(
        resident_allocations=(
            ResidentAllocation("w0", "w0", capacity + 1),))})
    with pytest.raises(ValueError, match="TensorPU"):
        validate_tensor_pu_capacity(generic, compiled)


def test_export_rejects_single_tensor_pu_overflow_before_products(
        tmp_path, monkeypatch) -> None:
    """图编译导出在写放置产物之前就拒绝单 PU 装不下的方案。"""
    from types import SimpleNamespace

    import runtime.compile as runtime_compile
    from contracts.hardware_profile import load_profile
    from genesim_bridge.placement_export import export_placement_for_strategy
    from memory.mem_planner import ResidentAllocation

    generic = load_profile(REPO_ROOT / "contracts" / "profiles" / "generic.json")
    capacity = generic.tensor_pu_memory_bytes
    compiled = SimpleNamespace(mem_plans={0: SimpleNamespace(
        resident_allocations=(
            ResidentAllocation("w0", "w0", capacity + 1),))})
    monkeypatch.setattr(
        runtime_compile, "compile_llama2", lambda *args, **kwargs: compiled)

    strategy = SimpleNamespace(
        num_dpus=8, num_stages=4, replicas=1, weight_rules=(),
        dpu_ids=tuple(range(8)))
    with pytest.raises(ValueError, match="TensorPU"):
        export_placement_for_strategy(
            object(), tmp_path / "base.ir", tmp_path / "out",
            strategy=strategy, hw=generic.to_hw_budget(),
            hardware=generic.to_pim_hardware_config(8, 4),
            prefill_seq_len=16, max_seq=32, profile=generic)
    assert not (tmp_path / "out" / "placement.json").exists()


# ---- 评审 round05：逐请求 KV 峰值与并发上限进入单 PU 容量判据 ----

def test_tensor_pu_capacity_uses_the_request_concurrency() -> None:
    """并发上限改变请求峰值；编译前置与仿真用同一 top-N 口径。"""
    from types import SimpleNamespace

    from contracts.hardware_profile import load_profile
    from genesim_bridge.placement_export import validate_tensor_pu_capacity
    from memory.mem_planner import ResidentAllocation

    generic = load_profile(REPO_ROOT / "contracts" / "profiles" / "generic.json")
    capacity = generic.tensor_pu_memory_bytes
    tensor = ResidentAllocation(
        "kv-unit", "kv:0:0:k", 0,
        (capacity * 6 // 10, capacity * 6 // 10))
    compiled = SimpleNamespace(mem_plans={0: SimpleNamespace(
        resident_allocations=(tensor,))})
    assert validate_tensor_pu_capacity(
        generic, compiled, concurrency=1) == capacity * 6 // 10
    with pytest.raises(ValueError, match="TensorPU"):
        validate_tensor_pu_capacity(generic, compiled, concurrency=2)


def test_export_single_pu_limit_is_the_usable_capacity_share() -> None:
    """导出前置消费画像的单 PU 限额，预留后的物理均分不再被接受。"""
    from types import SimpleNamespace

    from contracts.hardware_profile import load_profile
    from genesim_bridge.placement_export import validate_tensor_pu_capacity
    from memory.mem_planner import ResidentAllocation

    profile = load_profile(
        REPO_ROOT / "contracts" / "profiles" / "generic.json").with_fields(
        sys_reserve_bytes=1024)
    limit = profile.tensor_pu_memory_bytes
    legacy = profile.cluster_memory_bytes // profile.tensors_per_cluster
    assert legacy > limit

    def compiled(size):
        return SimpleNamespace(mem_plans={0: SimpleNamespace(
            resident_allocations=(ResidentAllocation("w", "w", size),))})

    assert validate_tensor_pu_capacity(profile, compiled(limit)) == limit
    with pytest.raises(ValueError, match="TensorPU"):
        validate_tensor_pu_capacity(profile, compiled(legacy))
