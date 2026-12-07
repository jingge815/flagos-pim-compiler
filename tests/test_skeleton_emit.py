"""自产骨架发射：编译产物 FX 图 → GeneSim 骨架 schema（U1）。

整图模式不再调 genesim 的 model_parser，骨架由编译器仓从 compiled.prefill_gm
自产。判据：与 genesim 骨架同 schema、能过 _pl_head 的全部校验、算子按 FX
节点序编号且数量与被分类的 FX 计算节点一致。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from genesim_bridge.ir_fingerprint import fingerprint_ir


@pytest.fixture(scope="module")
def dense_compiled():
    """1 层微型 Llama（batch 包络 2、seq 8），骨架发射的 dense 夹具。

    seq 取 8 与 heads(4)/head_dim(16)/hidden(64) 都不同：形状归一按数值把
    序列维换成符号 Tq，撞数的配置分不出语义，夹具避开这种撞数。
    """
    from transformers import LlamaConfig, LlamaForCausalLM

    from contracts.op_contract import PIMHardwareConfig
    from graph.strategy import llama_strategy
    from memory.mem_planner import HwBudget
    from runtime.compile import compile_llama2

    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=32000, hidden_size=64, intermediate_size=128,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=32, bos_token_id=1, eos_token_id=2,
        pad_token_id=0,
    )).eval().half()
    hw = HwBudget(mram_bytes=1 << 28, align=8, sys_reserve_bytes=1 << 20)
    hardware = PIMHardwareConfig(
        num_dpus=4, num_tasklets=4, mram_bytes_per_dpu=hw.mram_bytes,
        wram_bytes_per_dpu=65536, dma_align=8)
    strategy = llama_strategy(
        4, num_stages=1, num_heads=4, num_kv_heads=4,
        intermediate_size=128, vocab_size=32000, num_layers=1)
    return compile_llama2(
        model, strategy, prefill_seq_len=8, max_seq=32,
        hw=hw, hardware=hardware, batch_size=2, num_request_slots=2,
        kv_slot_tokens=4, kv_pool_slots=8), model.config


@pytest.fixture(scope="module")
def dense_ir(dense_compiled):
    from genesim_bridge.skeleton_emit import emit_skeleton_ir

    compiled, config = dense_compiled
    return emit_skeleton_ir(compiled, config)


def test_skeleton_emit_schema_and_identity(dense_ir, dense_compiled) -> None:
    """模型身份字段与编译配置一致，schema 键与 genesim 骨架相同。"""
    compiled, config = dense_compiled
    ir = dense_ir
    genesim_keys = {
        "model_id", "num_layers", "num_heads", "head_dim", "hidden_size",
        "operators", "dependencies", "subgraphs", "parameter_bytes",
        "num_parameters", "hf_repo_url", "model_type", "vocab_size",
        "num_kv_heads", "execution_dtype", "tie_word_embeddings",
        "model_fingerprint", "moe_num_experts", "moe_top_k",
        "moe_intermediate_size", "moe_execution",
    }
    assert genesim_keys <= set(ir)
    assert ir["model_type"] == "llama"
    assert ir["num_layers"] == 1
    assert ir["num_heads"] == config.num_attention_heads
    assert ir["num_kv_heads"] == config.num_key_value_heads
    expected_head_dim = config.head_dim or (
        config.hidden_size // config.num_attention_heads)
    assert ir["head_dim"] == expected_head_dim
    assert ir["hidden_size"] == config.hidden_size
    assert ir["vocab_size"] == config.vocab_size
    assert ir["execution_dtype"] == "float16"
    assert ir["tie_word_embeddings"] is False
    assert ir["moe_num_experts"] == 0 and ir["moe_top_k"] == 0
    assert ir["moe_execution"] == ""
    # 权重字节按 fp16 参数逐个计：步骤断言与 step_a 的参数量校验同式。
    assert ir["num_parameters"] == sum(
        p.numel() for p in _distinct_params(dense_compiled))
    assert ir["parameter_bytes"] == ir["num_parameters"] * 2
    # 指纹自洽：自报值与内容重算一致，model_id 沿用 genesim 的命名式。
    assert ir["model_fingerprint"] == fingerprint_ir(ir)
    assert ir["model_id"] == f"llama:{ir['model_fingerprint'][:16]}"


def _distinct_params(dense_compiled):
    """图上 get_attr 引用的去重 Parameter（tied 权重只算一次）。"""
    compiled, _config = dense_compiled
    gm = compiled.prefill_gm
    seen = {}
    for node in gm.graph.nodes:
        if node.op != "get_attr":
            continue
        value = _fetch_attr(gm, node.target)
        if isinstance(value, torch.nn.Parameter):
            seen.setdefault(id(value), value)
    return list(seen.values())


def _fetch_attr(gm, target: str):
    """按 dotted 路径取 GraphModule 上的属性值。"""
    value = gm
    for part in target.split("."):
        value = getattr(value, part)
    return value


def test_skeleton_emit_ops_follow_fx_nodes(dense_ir, dense_compiled) -> None:
    """算子按 FX 节点序编号：GEMM 与权重一一对应，数量与分类节点一致。"""
    compiled, _config = dense_compiled
    ir = dense_ir
    gemms = [op for op in ir["operators"] if op["op_type"] == "GEMM"]
    roles = [op["semantic_role"] for op in gemms]
    # FX 节点序：先层内七投影，再模型级输出头；分块 lm_head 折叠成一个。
    assert roles == ["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj", "lm_head"]
    # 被分类的 FX 计算节点数（嵌入 1 + GEMM 8 + 归一 3 + 视图 8 + RoPE 2 +
    # 融合注意力 1 + 残差加 2 + 逐元素乘 1 = 26），加出入口/出口两个边界算子。
    assert len(ir["operators"]) == 26 + 2
    assert ir["operators"][0]["op_type"] == "MODEL_INPUT"
    assert ir["operators"][-1]["op_type"] == "MODEL_OUTPUT"
    # op_id 即 FX 序：0..N-1 连续。
    assert [op["op_id"] for op in ir["operators"]] == list(
        range(len(ir["operators"])))
    # 形状用符号维：token 维是 Tq，特征维是编译配置的实际宽度。
    by_role = {op["semantic_role"]: op for op in gemms}
    assert by_role["q_proj"]["input_shapes"] == [["Tq", 64]]
    assert by_role["q_proj"]["output_shapes"] == [["Tq", 64]]
    assert by_role["up_proj"]["output_shapes"] == [["Tq", 128]]
    assert by_role["lm_head"]["output_shapes"] == [["Tq", 32000]]
    attn = [op for op in ir["operators"] if op["op_type"] == "PAGED_ATTN"]
    assert len(attn) == 1
    assert attn[0]["input_shapes"] == [["Tq", 16], ["Tp+Tq", 16]]
    assert attn[0]["output_shapes"] == [["Tq", 16]]
    # 层归属：全部算子进层组（边界与输出头按模板惯例并入首/末层）。
    assert ir["subgraphs"] == [[op["op_id"] for op in ir["operators"]]]


def test_skeleton_emit_dependencies(dense_ir, dense_compiled) -> None:
    """依赖全集：激活边按 FX 数据流，权重边带常驻字节供 PU 映射核算。"""
    ir = dense_ir
    by_id = {op["op_id"]: op for op in ir["operators"]}
    gemm_roles = {op["semantic_role"]: op["op_id"]
                  for op in ir["operators"] if op["op_type"] == "GEMM"}
    # q_proj 依赖前面的 RMSNORM（激活）与 host 的权重常驻边。
    q = gemm_roles["q_proj"]
    producers = {d["src_op_id"] for d in ir["dependencies"]
                 if d["dst_op_id"] == q}
    rms = [op for op in ir["operators"] if op["op_type"] == "RMSNORM"]
    assert producers == {rms[0]["op_id"], -1}
    weight_dep = [d for d in ir["dependencies"]
                  if d["dst_op_id"] == q and d["src_op_id"] == -1][0]
    assert weight_dep["tensor_id"] == "layer.0.q_proj.weight"
    assert weight_dep["resident_bytes_coeffs"] == {"constant": 64 * 64 * 2}
    assert weight_dep["first_use_scope"] == "model"
    # 步骤 0 的容量核算只认 layer.0.*.weight 的常驻系数。
    layer0_weights = {
        d["tensor_id"]: d["resident_bytes_coeffs"]["constant"]
        for d in ir["dependencies"]
        if d["src_op_id"] == -1
        and str(d.get("tensor_id", "")).startswith("layer.0.")
        and str(d.get("tensor_id", "")).endswith(".weight")}
    assert layer0_weights["layer.0.attention_norm.weight"] == 64 * 2
    assert layer0_weights["layer.0.up_proj.weight"] == 128 * 64 * 2
    # 每条依赖端点都在算子表或 host 上，tensor_id 非空。
    valid = set(by_id) | {-1}
    for dep in ir["dependencies"]:
        assert dep["src_op_id"] in valid and dep["dst_op_id"] in valid
        assert dep["tensor_id"]


def test_skeleton_emit_pl_head_reads_it(
    dense_ir, dense_compiled, tmp_path: Path,
) -> None:
    """_pl_head 全部校验通过：指纹、subgraphs/num_layers、模型身份。"""
    from genesim_bridge.placement_export import _pl_head

    compiled, _config = dense_compiled
    path = tmp_path / "self.ir"
    path.write_text(json.dumps(dense_ir))
    ir, operators_by_id, sidecar, _hw = _pl_head(
        path, measure_kernel_tiles=False, hardware=None, hw_budget=None,
        compiled=compiled, moe_execution=None, dpu_to_cluster=None)
    assert len(operators_by_id) == len(dense_ir["operators"])
    assert sidecar["ir_num_operators"] == len(dense_ir["operators"])
    assert sidecar["ir_fingerprint"] == dense_ir["model_fingerprint"]
    assert sidecar["model_id"] == dense_ir["model_id"]
    assert "moe_config" not in sidecar


def test_skeleton_emit_genesim_load_roundtrip(
    dense_ir, dense_compiled, tmp_path: Path,
) -> None:
    """genesim 侧 ModelIR 能加载：指纹与 MoE 契约在仿真器仓同样成立。"""
    import sys

    from genesim_bridge.paths import genesim_root

    src = genesim_root() / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from ir.model_ir import ModelIR

    path = tmp_path / "self.ir"
    path.write_text(json.dumps(dense_ir))
    loaded = ModelIR.load(path)
    assert loaded.num_layers == dense_ir["num_layers"]
    assert loaded.structural_fingerprint() == dense_ir["model_fingerprint"]
    assert len(loaded.operators) == len(dense_ir["operators"])


@pytest.fixture(scope="module")
def moe_ir():
    """2 层 4 专家 tiny Qwen3MoE 的自产骨架（复用 exact 派发夹具）。"""
    from tests.test_moe_exact_dispatch import _compile, _moe_model

    from genesim_bridge.skeleton_emit import emit_skeleton_ir

    # seq 取 8：避开 heads(4)/head_dim(32) 的撞数。
    model = _moe_model()
    compiled = _compile(model, prefill_seq_len=8)
    return emit_skeleton_ir(compiled, model.config)


def test_skeleton_emit_moe(moe_ir) -> None:
    """MoE 骨架：MOE_ROUTE 逐层、专家 GEMM 带号与角色、身份与配置一致。"""
    ir = moe_ir
    assert ir["model_type"] == "qwen3_moe"
    assert ir["num_layers"] == 2
    assert ir["moe_num_experts"] == 4
    assert ir["moe_top_k"] == 2
    assert ir["moe_intermediate_size"] == 32
    assert ir["moe_execution"] == "exact_dispatch"
    assert ir["model_fingerprint"] == fingerprint_ir(ir)
    routes = [op for op in ir["operators"] if op["op_type"] == "MOE_ROUTE"]
    assert len(routes) == 2
    assert all(op["device_hint"] == "cpu" for op in routes)
    expert_gemms = [op for op in ir["operators"]
                    if op["op_type"] == "GEMM" and op.get("expert_id", -1) >= 0]
    # 层数 × 专家数 × 3（gate/up/down）。
    assert len(expert_gemms) == 2 * 4 * 3
    assert all(op["moe_cost_role"] == "expert_work" for op in expert_gemms)
    routers = [op for op in ir["operators"]
               if op.get("semantic_role") == "router"]
    assert len(routers) == 1 * 2
    assert all(op.get("expert_id", -1) < 0 for op in routers)
    # 每层两组：router 的 MOE_ROUTE 消费 router GEMM。
    by_id = {op["op_id"]: op for op in ir["operators"]}
    for route in routes:
        producers = [d["src_op_id"] for d in ir["dependencies"]
                     if d["dst_op_id"] == route["op_id"]]
        assert len(producers) == 1
        assert by_id[producers[0]].get("semantic_role") == "router"
    assert len(ir["subgraphs"]) == 2


def test_skeleton_emit_moe_pl_head(moe_ir, tmp_path: Path) -> None:
    """MoE 骨架过 _pl_head：moe_config 与编译语义一致。"""
    from genesim_bridge.placement_export import _pl_head

    path = tmp_path / "moe_self.ir"
    path.write_text(json.dumps(moe_ir))
    _ir, _ops, sidecar, _hw = _pl_head(
        path, measure_kernel_tiles=False, hardware=None, hw_budget=None,
        compiled=None, moe_execution="exact_dispatch", dpu_to_cluster=None)
    assert sidecar["moe_config"] == {
        "num_experts": 4, "top_k": 2,
        "intermediate_size": 32, "execution": "exact_dispatch"}
