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
        "batch_size": compiled.batch_size,
        "decode_dynamic_batch": compiled.decode_dynamic_batch,
        "prefill_seq_len": compiled.prefill_seq_len,
    }
    assert payload["num_request_slots"] == 4
    assert payload["act_pool_slots"] == 8


def test_concurrency_payload_carries_prefill_envelope() -> None:
    """并发块携带 prefill 包络：静态 B prefill 的每行物理长度随产物跨仓。

    round10 问题 2：(batch_size, prefill_seq_len) 是不可分割的静态 B
    prefill 物理包络——编译器把每行 prefill 补齐到 prefill_seq_len 个
    查询 token，GeneSim 的合并绑定、逐行影子、exact 与 trace 重复数
    统一按它计；v4 缺该字段在读侧明确失败，v3 保持实际 T 兼容口径。
    """
    compiled = _tiny_compiled(act_pool_slots=8, batch_size=2)
    payload = concurrency_payload(compiled)
    assert payload["prefill_seq_len"] == compiled.prefill_seq_len == 16


def test_concurrency_payload_carries_compiled_batch_size() -> None:
    """并发块携带编译静态 B：仿真侧据此核对 microbatch 合并能力（round04 问题 2）。

    只差 batch_size 的两份编译产物，并发块必须能区分——容量字段相同不代表
    这份产物真的能做 B 行张量合并（B=1 时执行器只走逐请求路径）。
    """
    b1 = concurrency_payload(_tiny_compiled(act_pool_slots=8))
    b2 = concurrency_payload(_tiny_compiled(act_pool_slots=8, batch_size=2))
    assert b1["batch_size"] == 1 and b2["batch_size"] == 2
    assert b1["decode_dynamic_batch"] is False
    assert b2["decode_dynamic_batch"] is True
    rest = {key for key in b1
            if key not in ("batch_size", "decode_dynamic_batch")}
    assert {key: b1[key] for key in rest} == {key: b2[key] for key in rest}


def test_export_bumps_version_and_writes_block(annotated_tiny_llama, tmp_path) -> None:
    """给了 CompiledModel 就写 v4 + 并发块；落盘文件与返回值一致。"""
    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)
    sidecar = export_placement_to_genesim(
        annotated_tiny_llama, ir_path, tmp_path / "placed.ir",
        tmp_path / "sidecar.json",
        compiled=_tiny_compiled(act_pool_slots=8),
    )
    assert sidecar["version"] == 6
    assert sidecar["concurrency"]["num_request_slots"] == 4
    assert sidecar["concurrency"]["batch_size"] == 1
    on_disk = json.loads((tmp_path / "sidecar.json").read_text())
    assert on_disk["version"] == 6
    assert on_disk["concurrency"] == sidecar["concurrency"]


def test_export_normalizes_non_builtin_integers_on_disk(
        annotated_tiny_llama, tmp_path) -> None:
    """round08 问题 2：np.int64 编译参数经真实导出链落盘往返仍是内置 int。

    旧实现 Integral 原值透传，导出内部的 json.dumps 在写盘时才抛
    TypeError；GeneSim 读侧只接受内置 int（round07 问题 3）。这里从
    编译入口到 sidecar 写盘、读回完成全链核对。
    """
    import numpy as np

    compiled = _tiny_compiled(
        act_pool_slots=8, batch_size=np.int64(2),
        num_parallel_slots=np.int64(2), kv_pool_slots=np.int64(64))
    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)
    sidecar = export_placement_to_genesim(
        annotated_tiny_llama, ir_path, tmp_path / "placed.ir",
        tmp_path / "sidecar.json", compiled=compiled)
    on_disk = json.loads((tmp_path / "sidecar.json").read_text())
    block = on_disk["concurrency"]
    assert block == sidecar["concurrency"]
    for key, value in block.items():
        expected_type = bool if key == "decode_dynamic_batch" else int
        assert type(value) is expected_type, key
    assert block["batch_size"] == 2
    assert block["kv_pool_slots"] == 64


def test_no_compiled_still_declares_v6(annotated_tiny_llama, tmp_path) -> None:
    """不给 CompiledModel 也声明 v6：collectives 单行契约两条路径同发。"""
    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)
    sidecar = export_placement_to_genesim(
        annotated_tiny_llama, ir_path, tmp_path / "placed.ir",
        tmp_path / "sidecar.json")
    assert sidecar["version"] == 6
    assert "concurrency" not in sidecar


def test_payload_rejects_mismatched_kv_specs() -> None:
    """各 DPU 的 KV 包络不一致时不产出并发块（防错配产物静默外流）。"""
    compiled = _tiny_compiled(act_pool_slots=8)
    spec = next(iter(compiled.kv_specs.values()))
    edited = dict(compiled.kv_specs)
    edited[0] = replace(spec, max_seq=spec.max_seq + 4)
    with pytest.raises(ValueError, match="max_seq"):
        concurrency_payload(replace(compiled, kv_specs=edited))


def test_payload_rejects_non_builtin_int_fields() -> None:
    """round12 问题 2：并发块对完整字段清单做类型终检。

    任何字段以非内置 int（如 np.int64）到达导出边界即失败——即使编译
    入口的规范化被新字段绕过，导出边界也不再放行，而不是只在 max_seq
    一处强转。
    """
    import numpy as np

    compiled = _tiny_compiled(act_pool_slots=8, batch_size=2)
    with pytest.raises(ValueError, match="batch_size"):
        concurrency_payload(replace(compiled, batch_size=np.int64(2)))
    with pytest.raises(ValueError, match="decode_dynamic_batch"):
        concurrency_payload(replace(compiled, decode_dynamic_batch=1))
    with pytest.raises(ValueError, match="decode_dynamic_batch"):
        concurrency_payload(replace(compiled, decode_dynamic_batch=False))


def test_payload_rejects_cross_field_geometry_mismatch() -> None:
    """round12 问题 1 写侧镜像（round13 问题 2 扩第四条、round20 问题 1 扩
    并行宽派生关系）：整体不变量导出终检。

    batch_size 超窗口、blocks_per_request 与 ceil(max_seq/kv_slot_tokens)
    派生关系错配、kv_pool_slots 装不下满长请求、prefill_seq_len 超过
    max_seq（prefill 前向包络越过 KV 序列包络），以及 num_parallel_slots
    超过 min(num_request_slots, act_pool_slots)（编译入口把实际并行宽收敛
    到两者取小后才写盘，超出的蓝图不可能来自真实编译），五类错配产物
    都在写侧拒绝外流（读侧同款核对见 GeneSim test_compiler_placement）。
    """
    compiled = _tiny_compiled(act_pool_slots=8, batch_size=2)
    with pytest.raises(ValueError, match="batch_size"):
        concurrency_payload(replace(compiled, num_parallel_slots=1))
    spec = next(iter(compiled.kv_specs.values()))
    edited = {
        dpu: replace(spec, blocks_per_request=spec.blocks_per_request + 1)
        for dpu in compiled.kv_specs}
    with pytest.raises(ValueError, match="blocks_per_request"):
        concurrency_payload(replace(compiled, kv_specs=edited))
    with pytest.raises(ValueError, match="kv_pool_slots"):
        concurrency_payload(replace(compiled, kv_pool_slots=1))
    with pytest.raises(ValueError, match="prefill_seq_len"):
        concurrency_payload(
            replace(compiled, prefill_seq_len=spec.max_seq + 1))
    # 并行宽派生三类负例：超请求槽、超激活窗口、以及评审探针伪造的静态 B
    # 组合（batch_size 绕过请求槽约束的虚假包络）。
    with pytest.raises(ValueError, match="num_parallel_slots"):
        concurrency_payload(replace(compiled, num_request_slots=2))
    with pytest.raises(ValueError, match="num_parallel_slots"):
        concurrency_payload(
            replace(compiled, num_request_slots=16, num_parallel_slots=9))
    with pytest.raises(ValueError, match="num_parallel_slots"):
        concurrency_payload(replace(
            compiled, num_request_slots=1, num_parallel_slots=2,
            act_pool_slots=2, batch_size=2))
    # 相等边界：并行宽恰好等于 min(请求槽, 激活窗口) 的合法产物放行。
    boundary = concurrency_payload(
        replace(compiled, num_parallel_slots=2, act_pool_slots=2))
    assert boundary["num_parallel_slots"] == 2


# ---- MoE 执行语义三方同源（round17/round18 问题 1）----

_MOE_HIDDEN = 64
_MOE_INTERMEDIATE = 32
_MOE_LAYERS = 2
_MOE_EXPERTS = 4


@pytest.fixture(scope="module")
def moe_compiled():
    """微型 Qwen3 MoE 的真编译结果：moe_execution 蓝图真源与导出图。

    MoE 前向先换静态稠密模拟版（backend/architectures 的同款改写），
    torch.export 才吃得下稀疏路由。
    """
    from backend.architectures import make_static_moe_forward
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(3)
    model = Qwen3MoeForCausalLM(Qwen3MoeConfig(
        max_position_embeddings=16, hidden_size=_MOE_HIDDEN,
        moe_intermediate_size=_MOE_INTERMEDIATE, num_hidden_layers=_MOE_LAYERS,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        vocab_size=128, num_experts=_MOE_EXPERTS, num_experts_per_tok=2,
        norm_topk_prob=True)).eval().to(torch.float16)
    for layer in model.model.layers:
        layer.mlp.forward = make_static_moe_forward(layer.mlp)
    hw = HwBudget(mram_bytes=1 << 28, align=ALIGN, sys_reserve_bytes=RESERVE)
    hardware = PIMHardwareConfig(
        num_dpus=4, num_tasklets=4, mram_bytes_per_dpu=hw.mram_bytes,
        wram_bytes_per_dpu=65536, dma_align=64)
    from backend.architectures import ARCHITECTURES
    strategy = ARCHITECTURES["qwen3_moe"].strategy(4, model.config)
    return compile_llama2(
        model, strategy, prefill_seq_len=16, max_seq=16, hw=hw,
        hardware=hardware, num_request_slots=2, kv_slot_tokens=4)


def _write_moe_fixture_ir(path: Path, execution: str) -> None:
    """写与微型 Qwen3 MoE 编译图同构的最小 IR：注意力/路由 + 每专家三投影。"""
    operators, subgraphs = [], []
    op_id = 0
    for layer in range(_MOE_LAYERS):
        group = []
        for role in ("q_proj", "k_proj", "v_proj", "o_proj", "router"):
            operators.append({
                "op_id": op_id, "op_type": "GEMM", "device_hint": "gpu",
                "semantic_role": role,
                "input_shapes": [["Tq", _MOE_HIDDEN]],
                "output_shapes": [["Tq", _MOE_HIDDEN]]})
            group.append(op_id)
            op_id += 1
        for expert in range(_MOE_EXPERTS):
            for role, out_features in (
                    ("gate_proj", _MOE_INTERMEDIATE),
                    ("up_proj", _MOE_INTERMEDIATE),
                    ("down_proj", _MOE_HIDDEN)):
                operators.append({
                    "op_id": op_id, "op_type": "GEMM", "device_hint": "gpu",
                    "semantic_role": role, "expert_id": expert,
                    "input_shapes": [["Tq", _MOE_HIDDEN]],
                    "output_shapes": [["Tq", out_features]]})
                group.append(op_id)
                op_id += 1
        subgraphs.append(group)
        operators.append({
            "op_id": op_id, "op_type": "SOFTMAX", "device_hint": "pim",
            "input_shapes": [["Tq", _MOE_HIDDEN]],
            "output_shapes": [["Tq", _MOE_HIDDEN]]})
        op_id += 1
    path.write_text(json.dumps({
        "model_id": "tiny-qwen3-moe-fixture", "num_layers": _MOE_LAYERS,
        "num_heads": 4, "head_dim": 16, "hidden_size": _MOE_HIDDEN,
        "moe_num_experts": _MOE_EXPERTS, "moe_top_k": 2,
        "moe_intermediate_size": _MOE_INTERMEDIATE, "moe_execution": execution,
        "operators": operators, "dependencies": [], "subgraphs": subgraphs}))


def _export_moe(tmp_path, tag, execution, *, moe_execution, compiled, gm):
    ir_path = tmp_path / f"{tag}.ir"
    _write_moe_fixture_ir(ir_path, execution)
    return export_placement_to_genesim(
        gm, ir_path, tmp_path / f"{tag}.placed.ir", tmp_path / f"{tag}.json",
        moe_execution=moe_execution, compiled=compiled)


def test_export_moe_semantics_use_compiled_blueprint_as_sole_source(
        moe_compiled, tmp_path) -> None:
    """round17/18 问题 1：v4 写侧以 compiled.moe_execution 为唯一编译真源。

    合法 exact 正常写出；蓝图为空/IR 与蓝图错配/独立参数错配/蓝图携带
    dynamic_dispatch 等已删除语义，全部在写盘前指名拒绝（IR 与 sidecar
    字面一致也救不了蓝图第三方错配——GeneSim 读侧看不到 CompiledModel）。
    """
    gm = moe_compiled.prefill_gm
    # 合法 v4 exact：蓝图、IR、缺省参数三方一致。
    sidecar = _export_moe(
        tmp_path, "legal", "exact_dispatch",
        moe_execution=None, compiled=moe_compiled, gm=gm)
    assert sidecar["version"] == 6
    assert sidecar["moe_config"]["execution"] == "exact_dispatch"
    # 蓝图为空（非 MoE 编译产物）+ IR exact：旧实现回退 IR 仍生成 exact v4。
    with pytest.raises(ValueError, match="蓝图"):
        _export_moe(
            tmp_path, "empty_blueprint", "exact_dispatch",
            moe_execution=None, compiled=replace(moe_compiled, moe_execution=""),
            gm=gm)
    # 蓝图 exact + IR 与独立参数都是 dynamic_dispatch：旧实现照写 dynamic v4。
    with pytest.raises(ValueError, match="dynamic_dispatch"):
        _export_moe(
            tmp_path, "ir_dynamic", "dynamic_dispatch",
            moe_execution="dynamic_dispatch", compiled=moe_compiled, gm=gm)
    # 蓝图手改成已删除语义：写侧指名拒绝，不给旧语义留出口。
    with pytest.raises(ValueError, match="exact_dispatch"):
        _export_moe(
            tmp_path, "blueprint_dynamic", "dynamic_dispatch",
            moe_execution="dynamic_dispatch",
            compiled=replace(moe_compiled, moe_execution="dynamic_dispatch"),
            gm=gm)
    # 蓝图 exact + 独立参数错配：参数必须与蓝图一致，不能各自声明。
    with pytest.raises(ValueError, match="独立参数"):
        _export_moe(
            tmp_path, "param_dynamic", "exact_dispatch",
            moe_execution="dynamic_dispatch", compiled=moe_compiled, gm=gm)
    # 失败在写盘前发生：不留下半份产物。
    assert not (tmp_path / "empty_blueprint.placed.ir").exists()
    assert not (tmp_path / "empty_blueprint.json").exists()


def test_export_rejects_moe_blueprint_with_non_moe_ir(
        annotated_tiny_llama, tmp_path) -> None:
    """蓝图声明 MoE 而 IR 非 MoE（或反向）都是错配，非 MoE 分支不得免检。

    旧实现只在 IR 专家数大于零时核对，dense IR 直接跳过——蓝图 exact +
    dense IR 会生成不带 moe_config 的 v4，MoE 身份静默丢失。
    """
    ir_path = tmp_path / "dense.ir"
    _write_fixture_ir(ir_path)
    compiled = replace(
        _tiny_compiled(act_pool_slots=8), moe_execution="exact_dispatch")
    with pytest.raises(ValueError, match="moe_num_experts"):
        export_placement_to_genesim(
            annotated_tiny_llama, ir_path, tmp_path / "placed.ir",
            tmp_path / "sc.json", compiled=compiled)
    assert not (tmp_path / "placed.ir").exists()
    assert not (tmp_path / "sc.json").exists()
    # 合法非 MoE v4 对照：蓝图为空 + dense IR，不写 moe_config。
    sidecar = export_placement_to_genesim(
        annotated_tiny_llama, ir_path, tmp_path / "ok.ir",
        tmp_path / "ok.json", compiled=_tiny_compiled(act_pool_slots=8))
    assert sidecar["version"] == 6 and "moe_config" not in sidecar


def test_export_v3_channel_rejects_deleted_semantics_and_param_misuse(
        moe_compiled, tmp_path) -> None:
    """compiled=None 的 v3 兼容只保留合法 exact 与非 MoE。

    旧实现允许 dynamic_dispatch/dense_sim 从 v3 写侧流出，还允许对 dense IR
    传 moe_execution 参数静默忽略——同为写边界缺口，一并拒绝。
    """
    gm = moe_compiled.prefill_gm
    with pytest.raises(ValueError, match="exact_dispatch"):
        _export_moe(
            tmp_path, "v3_dynamic", "dynamic_dispatch",
            moe_execution=None, compiled=None, gm=gm)
    with pytest.raises(ValueError, match="exact_dispatch"):
        _export_moe(
            tmp_path, "v3_dense_sim", "dense_sim",
            moe_execution=None, compiled=None, gm=gm)
    ir_path = tmp_path / "dense.ir"
    _write_fixture_ir(ir_path)
    with pytest.raises(ValueError, match="moe_execution"):
        export_placement_to_genesim(
            annotated_tiny_llama, ir_path, tmp_path / "p.ir",
            tmp_path / "p.json", moe_execution="exact_dispatch")
    # 合法 exact 无编译对照：IR 声明 exact、无编译配置，正常写出 moe_config。
    sidecar = _export_moe(
        tmp_path, "plain_exact", "exact_dispatch",
        moe_execution=None, compiled=None, gm=gm)
    assert sidecar["version"] == 6
    assert sidecar["moe_config"]["execution"] == "exact_dispatch"


def test_export_rejects_non_moe_ir_self_declared_moe_metadata(
        annotated_tiny_llama, moe_compiled, tmp_path) -> None:
    """round19 问题 1：非 MoE IR 自带的 MoE 声明在写盘前拒绝。

    旧实现只在 IR 专家数大于零时读取 IR 声明，非 MoE IR 的自声明被无条件
    置空——非法产物越过 v3/v4 写边界，直到 GeneSim 加载 placed IR 才报
    「非 MoE 模型不应带执行语义」。moe_top_k/moe_intermediate_size 是
    GeneSim 同一条非 MoE 纯度契约的字段，一并核对，不留换个字段绕过的口子。
    """
    compiled = _tiny_compiled(act_pool_slots=8)

    def dense_ir(tag, **extra):
        ir_path = tmp_path / f"{tag}.ir"
        _write_fixture_ir(ir_path)
        ir = json.loads(ir_path.read_text())
        ir.update(extra)
        ir_path.write_text(json.dumps(ir))
        return ir_path

    # v3/v4 × 自声明矩阵：合法值 exact 与已删除值同样拒绝，失败不落盘。
    for execution in ("exact_dispatch", "dynamic_dispatch", "dense_sim"):
        for tag, kwargs in (("v4", {"compiled": compiled}), ("v3", {})):
            ir_path = dense_ir(f"{tag}_{execution}", moe_execution=execution)
            with pytest.raises(ValueError, match="moe_execution"):
                export_placement_to_genesim(
                    annotated_tiny_llama, ir_path,
                    tmp_path / f"{tag}_{execution}.placed.ir",
                    tmp_path / f"{tag}_{execution}.json", **kwargs)
            assert not (tmp_path / f"{tag}_{execution}.placed.ir").exists()
            assert not (tmp_path / f"{tag}_{execution}.json").exists()
    # 同一纯度契约的另两个字段：非零值同样写盘前拒绝。
    for field in ("moe_top_k", "moe_intermediate_size"):
        ir_path = dense_ir(f"v4_{field}", **{field: 2})
        with pytest.raises(ValueError, match=field):
            export_placement_to_genesim(
                annotated_tiny_llama, ir_path,
                tmp_path / f"v4_{field}.placed.ir",
                tmp_path / f"v4_{field}.json", compiled=compiled)
        assert not (tmp_path / f"v4_{field}.placed.ir").exists()
    # 合法对照 1：干净非 MoE IR（声明全空）有编译与无编译都正常写出。
    clean = dense_ir("clean")
    sidecar_compiled = export_placement_to_genesim(
        annotated_tiny_llama, clean, tmp_path / "ok_compiled.ir",
        tmp_path / "ok_compiled.json", compiled=compiled)
    assert sidecar_compiled["version"] == 6 and "moe_config" not in sidecar_compiled
    sidecar_plain = export_placement_to_genesim(
        annotated_tiny_llama, clean, tmp_path / "ok_plain.ir",
        tmp_path / "ok_plain.json")
    assert sidecar_plain["version"] == 6 and "moe_config" not in sidecar_plain
    # 合法对照 2：MoE 蓝图 exact + IR 声明为空，仍以蓝图为准写出 exact。
    sidecar_moe = _export_moe(
        tmp_path, "moe_no_decl", "", moe_execution=None,
        compiled=moe_compiled, gm=moe_compiled.prefill_gm)
    assert sidecar_moe["version"] == 6
    assert sidecar_moe["moe_config"]["execution"] == "exact_dispatch"
