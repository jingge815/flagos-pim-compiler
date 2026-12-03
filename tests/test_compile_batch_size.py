"""批大小编译契约：prefill 使用静态 B_max，decode 使用有上限的动态 B。

图与显存按 B_max 包络规划，decode 节点保留 B 形状表达式供运行期绑定；
B=1 保持历史静态 decode 图。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).parent.parent))

from contracts.op_contract import PIMHardwareConfig
from graph.strategy import llama_strategies
from memory.mem_planner import HwBudget
from runtime.compile import compile_llama2

ALIGN = 64
RESERVE = 1 << 20


def _tiny_compiled(batch_size: int = 1, *, mram_bytes: int = 1 << 28, **kwargs):
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=4, vocab_size=128,
        max_position_embeddings=16,
    )).eval().half()
    hw = HwBudget(mram_bytes=mram_bytes, align=ALIGN, sys_reserve_bytes=RESERVE)
    hardware = PIMHardwareConfig(
        num_dpus=4, num_tasklets=4, mram_bytes_per_dpu=hw.mram_bytes,
        wram_bytes_per_dpu=65536, dma_align=64)
    strategy = llama_strategies(
        4, num_heads=4, num_kv_heads=4, intermediate_size=128,
        vocab_size=128, num_layers=4)[0]
    kwargs.setdefault("num_request_slots", 4)
    kwargs.setdefault("kv_slot_tokens", 4)
    kwargs.setdefault("prefill_seq_len", 16)
    kwargs.setdefault("max_seq", 16)
    return compile_llama2(
        model, strategy, hw=hw, hardware=hardware,
        batch_size=batch_size, **kwargs)


def _placeholder_shapes(gm) -> dict:
    return {
        node.name: list(node.meta["val"].shape)
        for node in gm.graph.nodes
        if node.op == "placeholder" and node.name in (
            "input_ids", "causal_mask", "position_ids")
    }


def test_batch_size_one_keeps_legacy_shapes() -> None:
    """B=1 是缺省：导出形状与历史逐维一致（[1,T]、[1,1,1,1]）。"""
    compiled = _tiny_compiled(batch_size=1)
    assert _placeholder_shapes(compiled.prefill_gm) == {
        "input_ids": [1, 16],
        "causal_mask": [1, 1, 16, 16],
        "position_ids": [1, 16],
    }
    assert _placeholder_shapes(compiled.decode_gm) == {
        "input_ids": [1, 1],
        "causal_mask": [1, 1, 1, 1],
        "position_ids": [1, 1],
    }
    assert compiled.decode_dynamic_batch is False


def test_batch_four_prefill_literal_decode_keeps_dynamic_exprs() -> None:
    """B_max=4：prefill 保持静态包络，decode 元数据按 4 规划并保留 B 表达式。"""
    from contracts.unified_ir import SHAPE_EXPR_META_KEY

    compiled = _tiny_compiled(batch_size=4)
    assert _placeholder_shapes(compiled.prefill_gm) == {
        "input_ids": [4, 16],
        "causal_mask": [4, 1, 16, 16],
        "position_ids": [4, 16],
    }
    assert _placeholder_shapes(compiled.decode_gm) == {
        "input_ids": [4, 1],
        "causal_mask": [4, 1, 1, 1],
        "position_ids": [4, 1],
    }
    assert compiled.decode_dynamic_batch is True
    placeholders = {
        node.name: node for node in compiled.decode_gm.graph.nodes
        if node.op == "placeholder"
    }
    for name in ("input_ids", "causal_mask", "position_ids"):
        expr = placeholders[name].meta[SHAPE_EXPR_META_KEY][0]
        assert expr.free_dims() == {"B"}
        assert expr.eval({"B": 3}) == 3


def test_activation_region_grows_with_batch_weights_do_not() -> None:
    """B 进内存蓝图：权重区（kv_base 前的区段）不动，激活区随 B 增长。"""
    one = _tiny_compiled(batch_size=1)
    four = _tiny_compiled(batch_size=4)
    plan_one = one.mem_plans[0]
    plan_four = four.mem_plans[0]
    assert plan_four.kv_base == plan_one.kv_base
    assert plan_four.total > plan_one.total


def test_batch_above_pool_depth_rejected() -> None:
    """B 超过窗口池深直接报错：静默截断并发是我们刚删掉的假支持形态。"""
    with pytest.raises(ValueError, match="batch_size"):
        _tiny_compiled(batch_size=16, act_pool_slots=8)


def test_batch_above_declared_parallel_slots_rejected() -> None:
    """B 超过声明的并行窗口上限在编译期指名失败，不能运行期越限执行。

    review round02 问题 2 的复现：B=2、池深 2、num_parallel_slots=1 时编译
    成功，执行器补影子行后块表写入窗口 [0,1]，越过声明硬上限 1。
    """
    with pytest.raises(ValueError, match="num_parallel_slots"):
        _tiny_compiled(batch_size=2, act_pool_slots=2, num_parallel_slots=1)


def test_batch_above_auto_shrunk_pool_rejected() -> None:
    """自动池深收缩把窗口池收到 B 之下：容量规划完成后统一复查，编译期失败。

    1220608 字节下自动定容把窗口池从 8 收缩到 1，而 batch_size=2——收缩
    前的旧检查看不到这个结果，运行期才会在块表窗口 1 越界。
    """
    with pytest.raises(ValueError, match="batch_size"):
        _tiny_compiled(batch_size=2, mram_bytes=1220608)


def test_non_positive_parallel_slots_rejected_none_defaults() -> None:
    """num_parallel_slots 边界：显式 0/负值拒绝，None 才取默认（round05 问题 3）。

    旧实现 `num_parallel_slots or 4` 把显式 0 当未配置静默改写成 4，
    sidecar 随之外流失真的并发声明；None 与合法正整数行为不变。
    """
    with pytest.raises(ValueError, match="num_parallel_slots=0 必须为正整数"):
        _tiny_compiled(num_parallel_slots=0)
    with pytest.raises(ValueError, match="num_parallel_slots=-2 必须为正整数"):
        _tiny_compiled(num_parallel_slots=-2)
    # None 取默认 min(4, 窗口池, 请求槽)；合法正整数原样生效。
    assert _tiny_compiled().num_parallel_slots == 4
    assert _tiny_compiled(num_parallel_slots=2).num_parallel_slots == 2


def test_concurrency_params_reject_non_integer_types() -> None:
    """round07 问题 3：并发参数必须是真整数，浮点/布尔/数字串编译边界即拒。

    旧实现只做 `<1` 比较：num_parallel_slots=1.5 编译成功并原样导出进
    sidecar，GeneSim 加载侧再 int() 截断成 1——非法类型被静默改写成另
    一份声明。同一根因覆盖全部并发参数（含固定默认的 batch_size 等），
    这里逐参数核对类型矩阵；合法整数路径由既有用例覆盖。
    """
    bad = [
        {"num_parallel_slots": 1.5}, {"num_parallel_slots": True},
        {"num_parallel_slots": "4"},
        {"act_pool_slots": 2.5}, {"act_pool_slots": True},
        {"kv_pool_slots": 8.0}, {"kv_pool_slots": "8"},
        {"block_table_slots": 2.5},
        {"num_request_slots": 1.5}, {"kv_slot_tokens": 4.5},
    ]
    for kwargs in bad:
        with pytest.raises(ValueError, match="必须为正整数"):
            _tiny_compiled(**kwargs)
    with pytest.raises(ValueError, match="batch_size=1.5 必须为正整数"):
        _tiny_compiled(batch_size=1.5)
    with pytest.raises(ValueError, match="batch_size=True 必须为正整数"):
        _tiny_compiled(batch_size=True)


def test_concurrency_params_normalize_non_builtin_integers() -> None:
    """round08 问题 2：Integral 整型（如 np.int64）校验后规范化为内置 int。

    旧实现接受 numbers.Integral 却原值透传：np.int64 编译成功、随
    concurrency_payload 落 sidecar 时 json.dumps 抛 TypeError——编译的
    接受集合大于 JSON 边界的接受集合。规范化后 CompiledModel、并发块与
    标准 JSON 序列化全链只消费内置 int；内置整数正例不受影响。
    """
    import json

    import numpy as np

    from genesim_bridge.placement_export import concurrency_payload

    compiled = _tiny_compiled(
        num_request_slots=np.int64(4), batch_size=np.int64(2),
        kv_slot_tokens=np.int64(4), kv_pool_slots=np.int64(64),
        num_parallel_slots=np.int64(2), block_table_slots=np.int64(8),
        act_pool_slots=np.int64(8))
    assert type(compiled.batch_size) is int
    payload = concurrency_payload(compiled)
    for key, value in payload.items():
        expected_type = bool if key == "decode_dynamic_batch" else int
        assert type(value) is expected_type, key
    assert json.loads(json.dumps(payload)) == payload

    plain = _tiny_compiled(
        num_request_slots=4, batch_size=2, kv_slot_tokens=4,
        kv_pool_slots=64, num_parallel_slots=2, block_table_slots=8,
        act_pool_slots=8)
    assert concurrency_payload(plain) == payload


def test_sequence_params_normalize_non_builtin_integers() -> None:
    """round12 问题 2：序列参数（max_seq/prefill_seq_len）同样规范化为内置 int。

    旧实现只规范化七个并发参数：max_seq=np.int64 编译成功、经 KVRegionSpec
    与并发块原值外流，json.dumps 在落盘时才抛 TypeError；prefill_seq_len=
    np.int64 更早在 torch.export 的 sympy 处炸出 AssertionError。序列参数
    与并发参数复用同一「校验并规范化」边界后，torch.export、KV 规划、
    CompiledModel 与 JSON 全链只消费内置 int。
    """
    import json

    import numpy as np

    from genesim_bridge.placement_export import concurrency_payload

    compiled = _tiny_compiled(max_seq=np.int64(16),
                              prefill_seq_len=np.int64(16))
    assert type(compiled.prefill_seq_len) is int
    spec = next(iter(compiled.kv_specs.values()))
    assert type(spec.max_seq) is int
    payload = concurrency_payload(compiled)
    for key, value in payload.items():
        expected_type = bool if key == "decode_dynamic_batch" else int
        assert type(value) is expected_type, key
    assert json.loads(json.dumps(payload)) == payload

    plain = _tiny_compiled(max_seq=16, prefill_seq_len=16)
    assert concurrency_payload(plain) == payload


def test_sequence_params_reject_non_integer_types() -> None:
    """序列参数的非法类型在编译边界即拒，与并发参数同款错误。"""
    bad = [
        {"max_seq": 16.0}, {"max_seq": True}, {"max_seq": "16"},
        {"prefill_seq_len": 16.5}, {"prefill_seq_len": False},
        {"prefill_seq_len": "16"},
    ]
    for kwargs in bad:
        with pytest.raises(ValueError, match="必须为正整数"):
            _tiny_compiled(**kwargs)


def test_prefill_envelope_beyond_max_seq_rejected() -> None:
    """round13 问题 2：prefill 前向包络必须落在 KV 序列包络内。

    旧实现接受 prefill_seq_len>max_seq（vLLM worker 的同一契约早有检查）：
    编译、sidecar 写读两侧都放行，直到执行期写块表才晚失败。直接编译入口
    在图导出与 KV 规划前拒绝该组合；prefill=max 边界与 prefill<max 是
    合法编译的反向对照。
    """
    with pytest.raises(ValueError, match="prefill_seq_len=16.*max_seq=4"):
        _tiny_compiled(prefill_seq_len=16, max_seq=4)
    boundary = _tiny_compiled(prefill_seq_len=16, max_seq=16)
    spec = next(iter(boundary.kv_specs.values()))
    assert boundary.prefill_seq_len == spec.max_seq == 16
    narrower = _tiny_compiled(prefill_seq_len=4, max_seq=16)
    assert narrower.prefill_seq_len < next(
        iter(narrower.kv_specs.values())).max_seq
