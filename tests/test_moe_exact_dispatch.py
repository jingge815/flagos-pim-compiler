"""exact_dispatch 的验证：dispatch v2、行级命令、路由表逐位与 HF 对拍。

dense_sim / dynamic_dispatch 两路旧模式已于 2026-11-24 移除，
本文件只覆盖 exact 这一条路径。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


def _moe_model(num_layers=2, num_experts=4, norm_topk_prob=True):
    """tiny Qwen3MoE：默认 2 层 × 4 专家，top_k=2，norm_topk_prob=True。"""
    import torch
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(5)
    return Qwen3MoeForCausalLM(Qwen3MoeConfig(
        max_position_embeddings=16, hidden_size=64, moe_intermediate_size=32,
        num_hidden_layers=num_layers, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, vocab_size=128,
        num_experts=num_experts, num_experts_per_tok=2,
        norm_topk_prob=norm_topk_prob)).eval().to(torch.float16)


def _hf_reference(model, prompt=(1, 2, 3, 4), steps=3):
    """同一份权重跑 HF 贪心解码，产出参考 token。"""
    import torch

    ref = model.generate(torch.tensor([list(prompt)]),
                         max_new_tokens=steps, do_sample=False)
    return ref[0][len(prompt):].tolist()


def _dispatch_cmds_of(compiled):
    """decode 计划里的 dispatch v2（exact 每层一条 host_op）。"""
    return [c for c in compiled.decode.plan.commands
            if c.op == "host_op"
            and str(c.payload.get("node", "")).startswith("moe_dispatch_")]


def _compile(model, *, num_dpus=2, num_stages=1, num_windows=1,
             batch_size=1, prefill_seq_len=4):
    from contracts.op_contract import PIMHardwareConfig
    from graph.strategy import llama_strategy
    from memory.mem_planner import HwBudget
    from runtime.compile import compile_llama2

    import tempfile

    path = tempfile.mkdtemp() + "/mdl"
    model.save_pretrained(path)
    from backend.architectures import ARCHITECTURES
    loaded = ARCHITECTURES["qwen3_moe"].load(str(path))
    strategy = llama_strategy(num_dpus, num_stages=num_stages, num_heads=4,
                              num_kv_heads=2, intermediate_size=32,
                              vocab_size=128,
                              num_layers=model.config.num_hidden_layers)
    hw = HwBudget(mram_bytes=1 << 28, align=64, sys_reserve_bytes=1 << 20)
    hardware = PIMHardwareConfig(
        num_dpus=num_dpus, num_tasklets=4, mram_bytes_per_dpu=hw.mram_bytes,
        wram_bytes_per_dpu=65536, dma_align=64)
    return compile_llama2(
        loaded, strategy, prefill_seq_len=prefill_seq_len, max_seq=16,
        hw=hw, hardware=hardware,
        num_request_slots=num_windows, num_parallel_slots=num_windows,
        batch_size=batch_size)


def _run_static_batch(compiled, prompts, steps, *, num_dpus=2):
    """静态 B 编译产物跑多请求，返回逐请求生成 token（与 HF 对拍用）。"""
    import numpy as np
    from backend.hal_numpy import NumpyBackend, NumpyBackendConfig
    from runtime.compile import causal_mask_of, load_weights
    from runtime.executor import RequestTable, run_one_step
    from runtime.kernels import register_all

    backend = NumpyBackend(NumpyBackendConfig(
        num_dpus=num_dpus, mram_bytes_per_dpu=1 << 28))
    register_all(backend)
    load_weights(compiled, backend)
    table = RequestTable(len(prompts), compiled.kv_pool_slots)
    for index, prompt in enumerate(prompts):
        table.add_request(f"req{index}", list(prompt), eos_id=-1)
    for _ in range(steps):
        run_one_step(compiled, backend, table, causal_mask_of,
                     sample_fn=lambda logits: int(np.argmax(logits)))
    got = {slot.request_id: list(slot.generated)
           for slot in table.active_slots()}
    for slot in table.active_slots():
        table.free_slot(slot.request_id)
    return [got[f"req{index}"] for index in range(len(prompts))]


@pytest.fixture(scope="module")
def exact_compiled():
    """tiny 模型编译出的 exact_dispatch 计划。"""
    return _compile(_moe_model())


# ---------- 模式解析 ----------


def test_exact_dispatch_is_the_only_mode() -> None:
    """MoE 只支持 exact_dispatch：显式回退值与未知值都在 resolve 处被拒。"""
    import pytest

    from runtime.exec_plan_gen import EXACT_DISPATCH, resolve_moe_execution

    # 最小 qwen3_moe 配置桩：resolve 只看 model_type 与专家数。
    cfg = type("C", (), {"model_type": "qwen3_moe",
                         "num_experts": 4, "num_experts_per_tok": 2})()

    assert EXACT_DISPATCH == "exact_dispatch"
    assert resolve_moe_execution(cfg) == "exact_dispatch"
    assert resolve_moe_execution(cfg, "exact_dispatch") == "exact_dispatch"
    with pytest.raises(ValueError, match="只支持 exact_dispatch"):
        resolve_moe_execution(cfg, "dense_sim")
    with pytest.raises(ValueError, match="只支持 exact_dispatch"):
        resolve_moe_execution(cfg, "dynamic_dispatch")


# ---------- 计划结构 ----------


def test_exact_plan_replaces_where_tail(exact_compiled) -> None:
    """exact 计划：where 闭包与融合累加退役，行级命令三明治专家链。"""
    import torch

    from contracts.op_semantics import GATHER_ROWS_KERNEL, SCATTER_ADD_KERNEL

    compiled = exact_compiled
    nodes = {n.name: n for n in compiled.decode_gm.graph.nodes}
    cmds = compiled.decode.plan.commands

    # 尾链退役：没有 where 主机闭包，也没有融合加法闭包。
    where_nodes = {n.name for n in nodes.values()
                   if n.target == torch.ops.aten.where.ScalarOther}
    emitted = {c.payload.get("node") for c in cmds if c.op == "host_op"}
    assert not (where_nodes & emitted), "exact 模式不应发射 where 主机闭包"
    fused = [name for name in emitted
             if isinstance(name, str) and name.startswith("fused_")]
    assert not fused, f"exact 模式不应发射融合累加闭包：{fused}"

    # 行级命令：每层每专家每台 DPU 各一条 gather 与 scatter。
    for name in (GATHER_ROWS_KERNEL, SCATTER_ADD_KERNEL):
        row_cmds = [c for c in cmds
                    if c.op == "launch" and c.payload.get("kernel") == name]
        assert row_cmds, f"exact 计划缺少 {name} 命令"
        # 2 层 × 4 专家 × 2 DPU（被门控跳过是运行期行为，计划里都在）。
        assert len(row_cmds) == 2 * 4 * 2, (
            f"{name} 应为 2层×4专家×2DPU=16 条，实际 {len(row_cmds)}")
        assert all("gate" in c.payload and "expert" in c.payload
                   for c in row_cmds)


def test_exact_expert_chain_reads_compact(exact_compiled) -> None:
    """专家链首层 linear 不再读 xs 原缓冲，改读 gather 写的紧凑缓冲。"""
    compiled = exact_compiled
    nodes = {n.name: n for n in compiled.decode_gm.graph.nodes}
    cmds = compiled.decode.plan.commands

    # xs = gate linear 的输入（MoE 公共输入）；dense 计划里专家 gate/up_proj
    # 直接读它。exact 里同形状不同偏移——每台 DPU 一条输入读访问，且不等于
    # xs 自己的规划偏移。
    gate_linears = [
        n for n in nodes.values()
        if str(n.target) == "aten.linear.default"
        and any(".mlp.experts." in str(a.target) and "gate_proj" in str(a.target)
                for a in n.args if hasattr(a, "target"))]
    assert gate_linears
    by_node = {}
    for c in cmds:
        by_node.setdefault(c.payload.get("node"), []).append(c)
    all_input_offsets = set()
    for layer_gate in gate_linears:
        xs = layer_gate.args[0]
        xs_spec = xs.meta.get("spec")
        # reads[0] 是第一个张量实参（输入）；第二条是权重，不参比对拍。
        offsets = {(c.reads[0].loc, c.reads[0].offset)
                   for c in by_node.get(layer_gate.name, [])}
        assert len(offsets) == 2, f"每台 DPU 一条输入读访问，实际 {offsets}"
        if xs_spec is not None:
            xs_off = {(("dpu", dpu_id), detail.mram_offset)
                      for dpu_id, detail in xs_spec.shard_map.items()}
            assert not (offsets & xs_off), (
                f"{layer_gate.name} 仍直接读 xs 原缓冲")
        all_input_offsets |= offsets
    # 紧凑缓冲全专家共享一份地址（共享化后）：4 个 gate_proj（2 层）× 2 台
    # DPU，每台一个偏移，层间因生命周期相邻可与别层叠址。
    per_dpu = {}
    for loc, offset in all_input_offsets:
        per_dpu.setdefault(loc[1], set()).add(offset)
    assert all(len(s) <= 2 for s in per_dpu.values()), (
        f"每台 DPU 至多 2 个紧凑缓冲地址（2 层），实际 {per_dpu}")


def test_exact_dispatch_writes_rows_and_tables(exact_compiled) -> None:
    """运行一步：moe_rows 全专家登记行数，零命中进 gate_skips，行数守恒。"""
    import torch

    from backend.hal_numpy import NumpyBackend, NumpyBackendConfig
    from runtime.compile import causal_mask_of, load_weights
    from runtime.executor import run_decode_loop
    from runtime.kernels import register_all

    compiled = exact_compiled
    backend = NumpyBackend(NumpyBackendConfig(num_dpus=2, mram_bytes_per_dpu=1 << 28))
    register_all(backend)
    load_weights(compiled, backend)
    run_decode_loop(compiled, backend, prompt_ids=torch.tensor([1, 2, 3, 4]),
                    max_new_tokens=1, eos_id=-1,
                    sample_fn=lambda logits: int(np.argmax(logits)),
                    causal_mask_of=causal_mask_of)
    assert backend.moe_rows, "dispatch v2 应写 moe_rows"
    for (lane, dispatch_id, expert), rows in backend.moe_rows.items():
        # 4 token 的 prompt 先走 T=4 的 prefill（每专家至多 4 行），再是
        # T=1 的 decode（至多 1 行）；上限取两者中大的。
        assert 0 <= rows <= 4
    # 每层每泳道的行数守恒：Σ_e k_e == top_k × T。prompt prefill T=4 → 8，
    # decode T=1 → 2，一步一个 dispatch。
    by_lane: dict[tuple, int] = {}
    for (lane, dispatch_id, _expert), rows in backend.moe_rows.items():
        by_lane[(lane, dispatch_id)] = by_lane.get((lane, dispatch_id), 0) + rows
    assert by_lane and all(total in (2, 8) for total in by_lane.values()), (
        f"行数守恒失败：{by_lane}")


# ---------- 数值对拍 ----------


def _decode_tokens(compiled, prompt, steps, num_dpus=2):
    import torch

    from backend.hal_numpy import NumpyBackend, NumpyBackendConfig
    from runtime.compile import causal_mask_of, load_weights
    from runtime.executor import run_decode_loop
    from runtime.kernels import register_all

    backend = NumpyBackend(NumpyBackendConfig(
        num_dpus=num_dpus, mram_bytes_per_dpu=1 << 28))
    register_all(backend)
    load_weights(compiled, backend)
    got = run_decode_loop(
        compiled, backend, prompt_ids=torch.tensor(prompt),
        max_new_tokens=steps, eos_id=-1,
        sample_fn=lambda logits: int(np.argmax(logits)),
        causal_mask_of=causal_mask_of)
    return list(got), backend


def test_exact_matches_hf_sparse(exact_compiled) -> None:
    """exact 解码与 HF 稀疏前向参考一致——精确行数不丢 token。"""
    import torch
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(5)
    ref_model = Qwen3MoeForCausalLM(Qwen3MoeConfig(
        max_position_embeddings=16, hidden_size=64, moe_intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, vocab_size=128, num_experts=4, num_experts_per_tok=2,
        norm_topk_prob=True)).eval().to(torch.float16)
    ref = ref_model.generate(torch.tensor([[1, 2, 3, 4]]),
                             max_new_tokens=3, do_sample=False)

    exact = exact_compiled
    got, backend = _decode_tokens(exact, [1, 2, 3, 4], 3)
    assert got == ref[0][4:].tolist(), f"exact={got} hf={ref[0][4:].tolist()}"
    # 零命中专家真的零提交：跳过集非空且每层跳过 E-topk 个。
    assert backend.gate_skips


# ---------- 路由矩阵逐位（M2⑥） ----------


def _decode_dispatch_rows(backend, compiled):
    """取各层 dispatch 的（泳道，每专家行数，跳过集）——读终态，供全命中态用。"""
    out = {}
    for cmd in _dispatch_cmds_of(compiled):
        lanes = {k[0] for k in backend.moe_rows if k[1] == cmd.id}
        assert len(lanes) == 1, f"dispatch {cmd.id} 泳道不唯一：{lanes}"
        lane = lanes.pop()
        rows = {e: backend.moe_rows[(lane, cmd.id, e)]
                for (_, _d, e) in backend.moe_rows if _d == cmd.id}
        out[cmd.payload["node"]] = (
            lane, cmd.id, rows, backend.gate_skips[(lane, cmd.id)])
    return out


def _step_snapshots(compiled, steps):
    """每步执行完抓一份（行数、跳过集、门控统计）快照，供逐步断言。"""
    import torch

    from backend.hal_numpy import NumpyBackend, NumpyBackendConfig
    from runtime.compile import causal_mask_of, load_weights
    from runtime.executor import run_decode_loop
    from runtime.kernels import register_all

    backend = NumpyBackend(NumpyBackendConfig(num_dpus=2, mram_bytes_per_dpu=1 << 28))
    register_all(backend)
    load_weights(compiled, backend)
    snaps = []

    def sample(logits):
        snaps.append({"rows": dict(backend.moe_rows),
                      "skips": {k: set(v) for k, v in backend.gate_skips.items()},
                      "stats": {k: dict(v) for k, v in backend.gate_stats.items()}})
        return int(np.argmax(logits))

    run_decode_loop(compiled, backend, prompt_ids=torch.tensor([1, 2, 3, 4]),
                    max_new_tokens=steps, eos_id=-1, sample_fn=sample,
                    causal_mask_of=causal_mask_of)
    return backend, snaps


def test_exact_skip_set_matches_moe_rows(exact_compiled) -> None:
    """零命中一致性：T=1 decode 必有 E-topk=2 个零命中专家，且真的零提交。

    第 0 步是 T=4 的 prompt（可能全命中），第 1 步起是 T=1 decode；快照取
    第 1 步。moe_rows/gate_skips 每步覆写，事后读只剩末步终态，必须在执行
    中抓。零提交用内核执行计数证：被跳过专家的 gather/scatter 一条都没跑。
    """
    import torch

    from contracts.op_semantics import GATHER_ROWS_KERNEL, SCATTER_ADD_KERNEL
    from runtime.kernels import register_all

    compiled = exact_compiled
    backend, snaps = _step_snapshots(compiled, steps=2)
    assert len(snaps) == 2, "每步应各有一份快照"

    dispatch_ids = {c.id for c in _dispatch_cmds_of(compiled)}
    cur = snaps[1]
    zero_hit = {}
    for (lane, gate_id), skips in sorted(cur["skips"].items()):
        if gate_id not in dispatch_ids:
            continue  # 只看 dispatch v2，不是本层门控的统计跳过
        rows = {e: cur["rows"].get((lane, gate_id, e)) for e in range(4)}
        assert None not in rows.values(), f"dispatch {gate_id} 行数登记不全"
        assert skips == {e for e, k in rows.items() if k == 0}, (
            f"gate_skips 与 moe_rows 不一致：{skips} vs {rows}")
        assert len(skips) == 2, f"T=1 应恰好跳过 2 个专家：{skips}"
        assert all(k in (0, 1) for k in rows.values()), f"行数应为 0/1：{rows}"
        assert sum(rows.values()) == 2, f"行数守恒（topk=2×T=1）失败：{rows}"
        zero_hit.setdefault(len(zero_hit), skips)
    assert zero_hit, "T=1 decode 应有零命中专家"

    # 零提交：重跑一步，按步计数每专家 gather/scatter 的实际执行次数；
    # 末步（T=1 decode）被跳过专家应为 0 次，命中专家为 4 次
    # （gather+scatter × 2 DPU）。
    import numpy as np
    from backend.hal_numpy import NumpyBackend, NumpyBackendConfig
    from runtime.compile import causal_mask_of, load_weights
    from runtime.executor import run_decode_loop

    backend2 = NumpyBackend(NumpyBackendConfig(num_dpus=2, mram_bytes_per_dpu=1 << 28))
    register_all(backend2)
    load_weights(compiled, backend2)
    state = {"step": 0}
    executed: dict[tuple, int] = {}
    for kernel in (GATHER_ROWS_KERNEL, SCATTER_ADD_KERNEL):
        orig = backend2._kernels.lookup(kernel)

        def wrapper(hal, dpu_id, cmd, _orig=orig):
            key = (state["step"], cmd.payload["gate"], cmd.payload["expert"])
            executed[key] = executed.get(key, 0) + 1
            _orig(hal, dpu_id, cmd)
        backend2._kernels.register(kernel, wrapper)

    last_skips = {}
    dispatch_by_id = {c.id: c for c in _dispatch_cmds_of(compiled)}

    def sample2(logits):
        last_skips.clear()
        for (lane, gate_id), skips in backend2.gate_skips.items():
            if gate_id in dispatch_by_id:
                last_skips[gate_id] = skips
        state["step"] += 1
        return int(np.argmax(logits))

    run_decode_loop(compiled, backend2, prompt_ids=torch.tensor([1, 2, 3, 4]),
                    max_new_tokens=2, eos_id=-1, sample_fn=sample2,
                    causal_mask_of=causal_mask_of)
    assert last_skips, "T=1 decode 应有零命中专家"
    last = state["step"] - 1
    for gate_id, skips in sorted(last_skips.items()):
        for expert in range(4):
            n = sum(v for (s, g, _e), v in executed.items()
                    if s == last and g == gate_id and _e == expert)
            if expert in skips:
                assert n == 0, f"被跳过专家 {expert} 仍有 {n} 次内核执行"
            else:
                assert n == 4, (
                    f"命中专家 {expert} 应执行 gather+scatter×2DPU=4 次，实得 {n}")


# ---------- 专家链有效行数对账（round14） ----------
#
# 契约：payload 带 (gate, expert) 的命令，激活实参与输出的首维有效行数 =
# hal.moe_rows 里的 k_e；包络形状只管缓冲分配与编译缓存键。编译器按
# Σk_e == top_k×T 记账，GeneSim 的 exact 计费按同一恒等式逐专家折算
# （genesim tests/sim/test_moe_execution_cost.py::
# test_row_counts_conserve_topk_times_tokens）——两仓对同一字面值。

_CHAIN_ROW_READS = {
    # 内核 → 行携带实参位（read_local 实测首维必须等于 k_e）
    "aten.linear.default": (0,),
    "aten.mul.Tensor": (0, 1),
    "pim.gather_rows": (1,),
    "pim.scatter_add": (1, 2, 3),
}
# compute/gather 的写出首维也必须等于 k_e；scatter 写的是共享累加器（包络）。
_CHAIN_ROW_WRITES = {"aten.linear.default", "aten.mul.Tensor", "pim.gather_rows"}


def _instrument_chain_rows(backend):
    """包装专家链内核：每条命令记录执行期实际读写形状与当时 k_e。

    并发执行线程共用一个后端实例，读写观测走 thread-local 归集——内核体
    与它的 read/write_local 在同一线程上，按命令隔离。
    """
    import threading

    from contracts.op_semantics import GATHER_ROWS_KERNEL, SCATTER_ADD_KERNEL

    records = []
    local = threading.local()
    orig_read, orig_write = backend.read_local, backend.write_local

    def read(dpu, offset, shape, dtype):
        buf = getattr(local, "buf", None)
        if buf is not None:
            buf["reads"].append((offset, tuple(shape)))
        return orig_read(dpu, offset, shape, dtype)

    def write(dpu, offset, data):
        buf = getattr(local, "buf", None)
        if buf is not None:
            buf["writes"].append((offset, np.asarray(data).shape))
        return orig_write(dpu, offset, data)

    backend.read_local, backend.write_local = read, write
    for name in ("aten.linear.default", "aten.mul.Tensor",
                 GATHER_ROWS_KERNEL, SCATTER_ADD_KERNEL):
        orig = backend._kernels.lookup(name)

        def wrapper(hal, dpu_id, cmd, _orig=orig, _name=name):
            if "gate" not in cmd.payload:
                return _orig(hal, dpu_id, cmd)  # 同名内核的非专家命令不记录
            local.buf = {"reads": [], "writes": []}
            try:
                return _orig(hal, dpu_id, cmd)
            finally:
                buf, local.buf = local.buf, None
                lane = hal.current_lane_key()
                k_e = hal.moe_rows.get((lane, int(cmd.payload["gate"]),
                                        int(cmd.payload["expert"])))
                records.append({"kernel": _name, "node": cmd.payload.get("node"),
                                "cmd": cmd, "k_e": k_e, "lane": lane,
                                "reads": buf["reads"], "writes": buf["writes"]})

        backend._kernels.register(name, wrapper)
    return records


def _assert_chain_rows_match_dispatch(records):
    """逐命令核对有效行数，并按 (泳道, dispatch) 对账 Σk_e == top_k×M。

    同一命令可能在多条泳道各执行一次（B=1 多请求），守恒按泳道分组。
    gather/scatter 的首维是路由缓冲容量 B_max，不作为实际 M；M 取专家
    投影命令绑定后的首维，动态 decode 因而按真实行数对账。
    """
    by_gate: dict[tuple, dict] = {}
    for rec in records:
        cmd = rec["cmd"]
        gate = int(cmd.payload["gate"])
        m_rows = int(cmd.payload["arg_shapes"][0][0])
        k_e = rec["k_e"]
        assert k_e is not None, f"{rec['node']} 执行时拿不到 moe_rows"
        assert 0 < k_e <= m_rows, (
            f"{rec['node']} k_e={k_e} 越界（零命中专家应整支跳过，不应有记录）")
        for pos in _CHAIN_ROW_READS[rec["kernel"]]:
            offset = cmd.reads[pos].offset
            shape = next(s for o, s in rec["reads"] if o == offset)
            assert shape[0] == k_e, (
                f"{rec['node']} 实参 {pos} 读 {shape[0]} 行 ≠ k_e={k_e}")
        if rec["kernel"] in _CHAIN_ROW_WRITES:
            offset = cmd.writes[0].offset
            shape = next(s for o, s in rec["writes"] if o == offset)
            assert shape[0] == k_e, (
                f"{rec['node']} 写出 {shape[0]} 行 ≠ k_e={k_e}")
        slot = by_gate.setdefault((rec["lane"], gate), {"m": None, "rows": {}})
        if not rec["node"].startswith("moe:"):
            assert slot["m"] in (None, m_rows), "同一专家组绑定了不同的实际行数"
            slot["m"] = m_rows
        slot["rows"][int(cmd.payload["expert"])] = k_e
    # 守恒：同一 (泳道, gate) 内唯一专家的 k_e 合计 == top_k×M（top_k=2）。
    for (lane, gate), slot in by_gate.items():
        assert slot["m"] is not None, "专家组缺少投影命令，无法确定实际行数"
        total = sum(slot["rows"].values())
        assert total == 2 * slot["m"], (
            f"泳道 {lane} gate {gate} 行数守恒失败："
            f"Σk_e={total} ≠ top_k×T={2 * slot['m']}")


def _assert_chain_rows_by_step(records, marks):
    """按 sample 边界把记录切成单次前向，逐组对账。

    prefill 与 decode 计划复用同一批 dispatch 命令号，逐命令行数核对不受
    影响，但 Σk_e 守恒必须按「一次前向」分组——跨步合并会把两步的行数
    混进同一个专家键。
    """
    bounds = [0] + list(marks) + [len(records)]
    groups = [records[a:b] for a, b in zip(bounds, bounds[1:]) if b > a]
    assert groups, "没有按步划分到任何记录"
    for group in groups:
        _assert_chain_rows_match_dispatch(group)


def test_exact_expert_chain_rows_billed_by_k_e(exact_compiled) -> None:
    """部分命中专家链的实际行数 == k_e：prefill/decode 逐命令核对 + Σ 对账。

    评审 round14 的探针（修复前）：36 条非零命中 linear 全部按包络 M=4
    计算，ΣM=144 而 Σk_e=96。本用例把「每个专家链节点的有效计算/访问
    行数」钉进常驻回归，覆盖部分命中、全命中（k_e==M 原样）、零命中
    （整支无记录）与 decode T=1（截断 no-op）。
    """
    import torch

    from backend.hal_numpy import NumpyBackend, NumpyBackendConfig
    from runtime.compile import causal_mask_of, load_weights
    from runtime.executor import run_decode_loop
    from runtime.kernels import register_all

    compiled = exact_compiled
    backend = NumpyBackend(NumpyBackendConfig(num_dpus=2, mram_bytes_per_dpu=1 << 28))
    register_all(backend)
    load_weights(compiled, backend)
    records = _instrument_chain_rows(backend)
    marks: list[int] = []

    def sample(logits):
        marks.append(len(records))
        return int(np.argmax(logits))

    got = run_decode_loop(compiled, backend, prompt_ids=torch.tensor([1, 2, 3, 4]),
                          max_new_tokens=2, eos_id=-1, sample_fn=sample,
                          causal_mask_of=causal_mask_of)
    assert got, "对拍运行应产出 token"
    _assert_chain_rows_by_step(records, marks)
    # prefill 步（M=4）与 decode 步（M=1）都要有记录，且 prefill 存在部分
    # 命中（k_e<M）与全命中（k_e==M）两种形态。
    prefill = [r for r in records
               if int(r["cmd"].payload["arg_shapes"][0][0]) == 4]
    decode = [r for r in records
              if int(r["cmd"].payload["arg_shapes"][0][0]) == 1]
    assert prefill and decode, f"prefill/decode 记录缺失：{len(prefill)}/{len(decode)}"
    assert any(int(r["cmd"].payload["arg_shapes"][0][0]) > r["k_e"] for r in prefill), (
        "prefill 步应存在部分命中（k_e<M）专家")
    assert any(r["k_e"] == int(r["cmd"].payload["arg_shapes"][0][0])
               for r in prefill), "prefill 步应存在全命中（k_e==M）专家"


def test_exact_static_batch_chain_rows_billed_by_k_e() -> None:
    """静态 B=2 扁平 prefill/decode：专家链逐命令行数 == k_e，Σ == top_k×B×T。"""
    import torch

    from backend.hal_numpy import NumpyBackend, NumpyBackendConfig
    from runtime.compile import causal_mask_of, load_weights
    from runtime.executor import RequestTable, run_one_step
    from runtime.kernels import register_all

    compiled = _compile(_moe_model(), num_windows=2, batch_size=2)
    backend = NumpyBackend(NumpyBackendConfig(num_dpus=2, mram_bytes_per_dpu=1 << 28))
    register_all(backend)
    load_weights(compiled, backend)
    records = _instrument_chain_rows(backend)
    table = RequestTable(2, compiled.kv_pool_slots)
    for index, prompt in enumerate([(1, 2, 3, 4), (4, 7, 6, 8)]):
        table.add_request(f"req{index}", list(prompt), eos_id=-1)
    marks: list[int] = []
    run_one_step(compiled, backend, table, causal_mask_of,
                 sample_fn=lambda logits: (marks.append(len(records)),
                                           int(np.argmax(logits)))[1])
    run_one_step(compiled, backend, table, causal_mask_of,
                 sample_fn=lambda logits: (marks.append(len(records)),
                                           int(np.argmax(logits)))[1])
    _assert_chain_rows_by_step(records, marks)
    # prefill 扁平包络 M = B×T = 8，decode 扁平包络 M = B = 2；每命令按
    # k_e 截断，部分命中与全命中并存。
    prefill = [r for r in records if int(r["cmd"].payload["arg_shapes"][0][0]) == 8]
    decode = [r for r in records if int(r["cmd"].payload["arg_shapes"][0][0]) == 2]
    assert prefill and decode, (
        f"prefill/decode 记录缺失：{len(prefill)}/{len(decode)}")
    assert any(r["k_e"] < 8 for r in prefill), "prefill 应存在部分命中专家"
    assert any(r["k_e"] == 8 for r in prefill), "prefill 应存在全命中专家"
    assert any(r["k_e"] < 2 for r in decode), "decode 应存在部分命中专家"


def test_exact_group_dispatch_is_one_command_per_expert_projection() -> None:
    """round15 问题 1 编译器侧锚点：静态 B 的整批一次 dispatch。

    top_k==E、B=2 两真实行：每个 (层, 专家, DPU, 投影) 的 linear 每前向
    恰一条、权重整份只读一次，命令数不随请求数增长——GeneSim 的组级
    固定项计费（固定一次 + B 行行项）以这一执行粒度为前提。
    """
    import torch

    from backend.hal_numpy import NumpyBackend, NumpyBackendConfig
    from runtime.compile import causal_mask_of, load_weights
    from runtime.executor import RequestTable, run_one_step
    from runtime.kernels import register_all

    compiled = _compile(_moe_model(num_experts=2), num_windows=2, batch_size=2)
    backend = NumpyBackend(NumpyBackendConfig(num_dpus=2, mram_bytes_per_dpu=1 << 28))
    register_all(backend)
    load_weights(compiled, backend)
    records = _instrument_chain_rows(backend)
    table = RequestTable(2, compiled.kv_pool_slots)
    for index, prompt in enumerate([(1, 2, 3, 4), (4, 7, 6, 8)]):
        table.add_request(f"req{index}", list(prompt), eos_id=-1)
    marks: list[int] = []
    for _ in range(2):
        run_one_step(compiled, backend, table, causal_mask_of,
                     sample_fn=lambda logits: (marks.append(len(records)),
                                               int(np.argmax(logits)))[1])
    _assert_chain_rows_by_step(records, marks)
    # 每真实行采样一次（marks 成对重复）；按去重边界切前向。
    steps = sorted(set(marks))
    assert len(steps) == 2, "应恰好一个 prefill 前向 + 一个 decode 前向"
    # 每前向的 linear 命令数 = 层 × 专家 × DPU × 投影，与行数（请求数）
    # 无关：B=2 两真实行共享同一条命令（top_k==E 时 k_e=M），没有再乘
    # 请求数——权重（组级固定项）每前向只读一次。
    for lo, hi in zip((0, steps[0]), (steps[0], steps[1])):
        linear = [r for r in records[lo:hi]
                  if r["kernel"] == "aten.linear.default"]
        assert len(linear) == 24, (
            f"前向 linear 命令数 {len(linear)} != 2 层×2 专家×2 DPU×3 投影")
        keys = set()
        for rec in linear:
            cmd = rec["cmd"]
            keys.add((cmd.dpu_id, int(cmd.payload["gate"]),
                      int(cmd.payload["expert"]), rec["node"]))
            w_shape = tuple(cmd.payload["arg_shapes"][1])
            offset = cmd.reads[1].offset
            shape = next(s for o, s in rec["reads"] if o == offset)
            assert shape == w_shape, (
                f"{rec['node']} 权重读 {shape} != 声明 {w_shape}")
        assert len(keys) == len(linear), "同一专家投影在前向内被重复发射"


def test_exact_multi_request_rows_isolated_by_lane() -> None:
    """B=1 两请求并发（各自泳道）：行数按泳道取键，各泳道独立守恒。"""
    import torch

    from backend.hal_numpy import NumpyBackend, NumpyBackendConfig
    from runtime.compile import causal_mask_of, load_weights
    from runtime.executor import RequestTable, run_one_step
    from runtime.kernels import register_all

    compiled = _compile(_moe_model(), num_windows=2, batch_size=1)
    backend = NumpyBackend(NumpyBackendConfig(num_dpus=2, mram_bytes_per_dpu=1 << 28))
    register_all(backend)
    load_weights(compiled, backend)
    records = _instrument_chain_rows(backend)
    table = RequestTable(2, compiled.kv_pool_slots)
    for index, prompt in enumerate([(1, 2, 3, 4), (4, 7, 6, 8)]):
        table.add_request(f"req{index}", list(prompt), eos_id=-1)
    run_one_step(compiled, backend, table, causal_mask_of,
                 sample_fn=lambda logits: int(np.argmax(logits)))
    _assert_chain_rows_match_dispatch(records)
    # 两个泳道各自有记录且独立守恒（守恒按 (泳道, dispatch) 分组在 helper 内）。
    lanes = {rec["lane"] for rec in records}
    assert lanes == {0, 1}, f"两请求应各占一条泳道：{lanes}"


def test_exact_routing_tables_bitwise(exact_compiled) -> None:
    """路由表逐位：idx/w 表段内容与 dispatch 实读的 mask 重算按字节一致。

    dispatch 闭包前两个 int 是（掩码、路由权重）两条 scatter 的命令号；
    waits 经 fold_waits 排序折叠，不能按位置取。mask/routing 是每步执行的
    中间结果，事件表跨步清理，只能包装 result_of 在执行中抓快照。
    """
    import torch

    from backend.hal_numpy import NumpyBackend, NumpyBackendConfig
    from contracts.dtypes import dtype_bytes
    from runtime.compile import causal_mask_of, load_weights
    from runtime.executor import run_decode_loop
    from runtime.kernels import register_all

    compiled = exact_compiled
    dispatch = _dispatch_cmds_of(compiled)
    assert dispatch
    closure_ids = {}
    for cmd in dispatch:
        ints = []
        for cell in cmd.payload["fn"].__closure__ or ():
            try:
                v = cell.cell_contents
            except ValueError:
                continue
            if isinstance(v, int) and not isinstance(v, bool):
                ints.append(v)
        closure_ids[cmd.id] = ints[:2]

    backend = NumpyBackend(NumpyBackendConfig(num_dpus=2, mram_bytes_per_dpu=1 << 28))
    register_all(backend)
    load_weights(compiled, backend)
    seen = {}
    orig_result = backend.result_of

    def spy(cmd_id):
        v = orig_result(cmd_id)
        seen[cmd_id] = v.clone() if hasattr(v, "clone") else v
        return v

    backend.result_of = spy
    # 表段生命周期到块尾为止——紧凑缓冲共享后 greedy_reuse 允许块后缓冲
    # 复用 idx/w 地址，终态读回会读到复用者。包装 scatter 内核在执行时
    # （表存活期内，它同时读 w 段与 idx 段）快照两表逐位核对。
    snap: dict[tuple, tuple] = {}
    from contracts.op_semantics import SCATTER_ADD_KERNEL
    orig_scatter = backend._kernels.lookup(SCATTER_ADD_KERNEL)

    def scatter_wrap(hal, dpu_id, cmd, _orig=orig_scatter):
        seg_w, seg_idx = cmd.reads[2], cmd.reads[3]
        n = seg_idx.length // dtype_bytes("int64")
        parts = str(cmd.payload["node"]).split(":")
        snap[(int(parts[2]), int(parts[3]), dpu_id)] = (
            np.asarray(hal.copy_from_dpu(dpu_id, seg_idx.offset,
                                          (n,), np.int64)).copy(),
            np.asarray(hal.copy_from_dpu(dpu_id, seg_w.offset,
                                          (n,), np.float16)).copy())
        return _orig(hal, dpu_id, cmd)
    backend._kernels.register(SCATTER_ADD_KERNEL, scatter_wrap)

    # 跑 2 步：第 0 步是 prefill 计划（T=4，地址偏移与 decode 计划不同），
    # 末步是 decode 计划——正是 _dispatch_cmds_of 读的这份；快照与掩码都
    # 取末次执行。
    run_decode_loop(compiled, backend, prompt_ids=torch.tensor([1, 2, 3, 4]),
                    max_new_tokens=2, eos_id=-1,
                    sample_fn=lambda logits: int(np.argmax(logits)),
                    causal_mask_of=causal_mask_of)

    num_dpus, num_experts = 2, 4
    idx_b = dtype_bytes("int64")
    for cmd in dispatch:
        mask_id, routing_id = closure_ids[cmd.id]
        mask, routing = seen.get(mask_id), seen.get(routing_id)
        assert mask is not None and routing is not None, (
            f"{cmd.payload['node']} 的 mask/routing 未在执行中产生")
        assert mask.dtype == torch.bool, (
            f"闭包首 int 应是布尔掩码命令号，实得 dtype={mask.dtype}")
        t_rows = cmd.writes[0].length // (num_experts * idx_b)
        layer = int(str(cmd.payload["node"]).rsplit("_", 1)[1])
        lane = {k[0] for k in backend.moe_rows if k[1] == cmd.id}.pop()
        for expert in range(num_experts):
            rows = mask[:, expert].nonzero(as_tuple=True)[0]
            k_e = backend.moe_rows[(lane, cmd.id, expert)]
            assert int(rows.numel()) == k_e, "moe_rows 与掩码重算不一致"
            if k_e == 0:
                continue    # 零命中专家整支跳过，scatter 不执行、无快照
            expect_w = routing[rows, expert].to(torch.float16).numpy()
            for dpu in range(num_dpus):
                got_idx, got_w = snap[(layer, expert, dpu)]
                assert np.array_equal(got_idx[:k_e], rows.numpy()), (
                    f"{cmd.payload['node']} 专家 {expert} DPU{dpu} idx 表不符")
                assert np.all(np.diff(got_idx[:k_e]) > 0), "行号应按 token 升序"
                assert np.array_equal(got_w[:k_e], expect_w), (
                    f"{cmd.payload['node']} 专家 {expert} DPU{dpu} w 表不符")


def test_exact_compact_buffers_shared(exact_compiled) -> None:
    """紧凑缓冲共享：同层各专家 compact 规划到同一地址；gather 随链惰性
    发射（前序专家命令之后、waits 含前序专家命令），不再 dispatch 后整批预发。"""
    from collections import defaultdict

    compiled = exact_compiled
    for plan_field in ("moe_prefill", "moe_decode"):
        for plan in compiled.mem_plans.values():
            by_layer = defaultdict(set)
            for name, buf in (getattr(plan, plan_field) or {}).items():
                if name.startswith("moe:compact:"):
                    by_layer[name.split(":")[2]].add(buf.offset)
            assert by_layer, f"{plan_field} 未规划紧凑缓冲"
            for layer, offsets in by_layer.items():
                assert len(offsets) == 1, (
                    f"{plan_field} 层 {layer} 紧凑缓冲未共享: {sorted(offsets)}")

    cmds = compiled.decode.plan.commands
    pos = {c.id: i for i, c in enumerate(cmds)}
    by_id = {c.id: c for c in cmds}
    gathers = sorted(
        (c for c in cmds
         if str(c.payload.get("node", "")).startswith("moe:gather:")),
        key=lambda c: pos[c.id])
    assert len(gathers) >= 4, "两层 × 两台 × 四专家应有不少于 4 条 gather"
    # 惰性发射：相邻 gather 之间隔着链命令，不是 dispatch 后连续整批。
    assert pos[gathers[-1].id] - pos[gathers[0].id] > len(gathers), (
        "gather 仍集中发射，未随链惰性化")
    # WAR 边：每条 gather 的 waits 至少含一条前序专家的命令（共享地址的
    # 写前等待），专家 0 只等 dispatch。
    for g in gathers:
        expert = int(str(g.payload["node"]).split(":")[3])
        if expert == 0:
            continue
        prev_waits = {w for w in g.waits
                      if by_id[w].payload.get("expert") == expert - 1}
        assert prev_waits, f"{g.payload['node']} 缺前序专家的 WAR 等待"


def test_exact_scatter_waw_chain(exact_compiled) -> None:
    """scatter 的 WAW 链：发射序专家升序，RAW 地址依赖找到前一条写者。

    静态 waits 经 fold_waits 折叠——同 DPU 前驱只留末位（同泳道按计划序
    FIFO 执行），链不体现在 waits 里；用计划序重放 writers 表，在依赖层
    断言每条 scatter 读的 acc 都能找到前一条 scatter 的写。
    """
    from collections import defaultdict

    from contracts.op_semantics import SCATTER_ADD_KERNEL
    from runtime.dependency import deps_of

    plan = exact_compiled.decode.plan.commands
    cmds = [c for c in plan
            if c.op == "launch" and c.payload.get("kernel") == SCATTER_ADD_KERNEL]
    by_chain = defaultdict(list)
    for c in cmds:
        by_chain[(c.payload["node"].rsplit(":", 1)[0], c.dpu_id)].append(c)
    for key, chain in sorted(by_chain.items()):
        chain.sort(key=lambda c: c.payload["expert"])
        experts = [c.payload["expert"] for c in chain]
        assert experts == sorted(experts), f"{key} 发射序非专家升序：{experts}"
        for prev, cur in zip(chain, chain[1:]):
            writers = defaultdict(list)
            for c in plan:
                if c.id == cur.id:
                    break
                for w in c.writes:
                    writers[w.loc].append((w, c.id))
            acc_read = next(r for r in cur.reads
                            if r.loc == cur.writes[0].loc
                            and r.offset == cur.writes[0].offset)
            assert prev.id in deps_of([acc_read], writers), (
                f"{key} 专家 {cur.payload['expert']} 的 acc 读在依赖层找不到"
                f"前序写者（专家 {prev.payload['expert']}，id={prev.id}）")


def test_exact_kernel_cache_bounded(exact_compiled) -> None:
    """行级内核按包络形状编一次：多跑几步缓存条目数不涨，形状签名全同。"""
    import torch

    from runtime.kernels import _COMPILED_KERNEL_CACHE, register_all
    from contracts.op_semantics import GATHER_ROWS_KERNEL, SCATTER_ADD_KERNEL
    from backend.hal_numpy import NumpyBackend, NumpyBackendConfig
    from runtime.compile import causal_mask_of, load_weights
    from runtime.executor import run_decode_loop

    compiled = exact_compiled
    # 结构：同一内核的所有命令形状键一致——缓存键只含包络，行数不进键。
    for kernel in (GATHER_ROWS_KERNEL, SCATTER_ADD_KERNEL):
        sigs = {(tuple(c.payload["arg_shapes"]), c.payload["out_shape"])
                for c in compiled.decode.plan.commands
                if c.op == "launch" and c.payload.get("kernel") == kernel}
        assert len(sigs) == 1, f"{kernel} 形状签名不唯一：{sigs}"

    def one_run(steps):
        backend = NumpyBackend(NumpyBackendConfig(
            num_dpus=2, mram_bytes_per_dpu=1 << 28))
        register_all(backend)
        load_weights(compiled, backend)
        run_decode_loop(compiled, backend, prompt_ids=torch.tensor([1, 2, 3, 4]),
                        max_new_tokens=steps, eos_id=-1,
                        sample_fn=lambda logits: int(np.argmax(logits)),
                        causal_mask_of=causal_mask_of)

    # 预热要覆盖 T=4（prompt 步）与 T=1（decode 步）两种形状绑定，再断言
    # 同形状重跑零增长——增长只能来自新形状，不能来自步数。
    one_run(4)
    warm = len(_COMPILED_KERNEL_CACHE)
    one_run(4)
    assert len(_COMPILED_KERNEL_CACHE) == warm, (
        f"内核缓存随步数增长：{warm} -> {len(_COMPILED_KERNEL_CACHE)}")


def test_exact_topk_equals_experts() -> None:
    """top_k == E 极端态（E=2）：单 token 全命中，无跳过，token 对 HF 一致。"""
    import torch

    from backend.hal_numpy import NumpyBackend, NumpyBackendConfig
    from runtime.compile import causal_mask_of, load_weights
    from runtime.executor import run_decode_loop
    from runtime.kernels import register_all

    model = _moe_model(num_experts=2)
    expect = _hf_reference(model)
    compiled = _compile(model)

    backend = NumpyBackend(NumpyBackendConfig(num_dpus=2, mram_bytes_per_dpu=1 << 28))
    register_all(backend)
    load_weights(compiled, backend)
    # 全命中（top_k==E）不被误改：每个专家链节点都按整包络执行（k_e==M）。
    records = _instrument_chain_rows(backend)
    marks: list[int] = []
    got = run_decode_loop(compiled, backend, prompt_ids=torch.tensor([1, 2, 3, 4]),
                          max_new_tokens=3, eos_id=-1,
                          sample_fn=lambda logits: (marks.append(len(records)),
                                                    int(np.argmax(logits)))[1],
                          causal_mask_of=causal_mask_of)
    assert list(got) == expect, f"exact={list(got)} hf={expect}"
    _assert_chain_rows_by_step(records, marks)
    assert all(r["k_e"] == int(r["cmd"].payload["arg_shapes"][0][0])
               for r in records), "全命中配置下 k_e 应恒等于包络 M"

    # 计划里行级命令减半：2 层 × 2 专家 × 2 DPU = 8 条 gather。
    gathers = [c for c in compiled.decode.plan.commands
               if c.op == "launch"
               and c.payload.get("kernel") == "pim.gather_rows"]
    assert len(gathers) == 8
    # 全命中：decode 每专家 k_e == 1，跳过集全空。
    for _name, (_lane, _id, rows, skips) in _decode_dispatch_rows(
            backend, compiled).items():
        assert skips == set(), f"全命中配置不应有跳过：{skips}"
        assert all(k == 1 for k in rows.values()), f"行数应为 T=1：{rows}"


def test_exact_norm_topk_prob_false() -> None:
    """norm_topk_prob=False 语义：不重归一的原始 softmax 权重照样逐位对 HF。"""
    model = _moe_model(norm_topk_prob=False)
    expect = _hf_reference(model)
    compiled = _compile(model)
    got, _backend = _decode_tokens(compiled, [1, 2, 3, 4], 3)
    assert got == expect, f"exact={got} hf={expect}"


def test_exact_pp_hosting_subset_matches_hf() -> None:
    """PP 放置（tp2×pp2）：层宿主在 DPU 子集，exact 仍与 HF 逐位一致。

    曾因路由缓冲按「每层 xs 全复制」规划，在真实 8-DPU（tp4×pp2）编译期
    KeyError；tiny 全复制（pp=1）测不出，此处锁住宿主子集路径。
    """
    model = _moe_model(num_layers=4, num_experts=4)
    compiled = _compile(model,
                        num_dpus=4, num_stages=2)
    # 结构断言：4 层各宿主在两个 DPU 上，前后段宿主集不相交——否则本
    # 测试退化成全复制，锁不住 PP 路径。
    hosts: dict[int, set] = {}
    for c in compiled.decode.plan.commands:
        node = str(c.payload.get("node", ""))
        if node.startswith("moe:gather:"):
            hosts.setdefault(int(node.split(":")[2]), set()).add(c.dpu_id)
    assert sorted(hosts) == [0, 1, 2, 3], f"4 层都该有行级命令：{sorted(hosts)}"
    assert all(len(d) == 2 for d in hosts.values()), f"宿主集应为 2 台：{hosts}"
    assert hosts[0].isdisjoint(hosts[2]), f"两段宿主集应不相交：{hosts}"
    got, _backend = _decode_tokens(compiled, [1, 2, 3, 4], 3, num_dpus=4)
    assert got == _hf_reference(model, steps=3), f"exact={got}"


def test_exact_pp_no_grad_export_acc_land_on_consumers() -> None:
    """生产导出路径（no_grad，export_pp_placement 同款）下 exact×PP 编译。

    曾因 no_grad 图把图首只吃权重的 RoPE 频率链误吸进 MoE 闭包，出口消费
    者误判成 wrap_with_autocast（stage0 的 to_1），出口读 acc_land 跨段，
    编译期 KeyError 'moe:acc_land:3'（grad 开着的单测路径测不出）。断言：
    每层出口投影所在 shard_map 的每台 DPU 都规划了该层 acc_land；no_grad
    与 grad 两种导出图的 token 都与 HF 参考逐位一致。
    """
    import torch

    from contracts.graph_meta import DEVICE_DPU, DEVICE_META_KEY, SPEC_META_KEY
    from graph.moe_exact import moe_exact_topology

    model = _moe_model(num_layers=4, num_experts=4)
    expect = _hf_reference(model, steps=3)
    with torch.set_grad_enabled(False):
        exact = _compile(model,
                         num_dpus=4, num_stages=2)
    exact_grad = _compile(model,
                          num_dpus=4, num_stages=2)

    for gm, plan_field in ((exact.prefill_gm, "moe_prefill"),
                           (exact.decode_gm, "moe_decode")):
        nodes = list(gm.graph.nodes)
        by_name = {n.name: n for n in nodes}
        for layer, topo in moe_exact_topology(nodes).items():
            for name in topo.exits:
                node = by_name[name]
                if node.meta.get(DEVICE_META_KEY) != DEVICE_DPU:
                    continue
                shard = node.meta[SPEC_META_KEY].shard_map
                for dpu_id in shard:
                    bufs = getattr(exact.mem_plans[dpu_id], plan_field)
                    assert f"moe:acc_land:{layer}" in bufs, (
                        f"{plan_field} 出口 {name}（层 {layer}）读 dpu{dpu_id}，"
                        f"但该台未规划 acc_land（shard={sorted(shard)}）")

    got, _ = _decode_tokens(exact, [1, 2, 3, 4], 3, num_dpus=4)
    got_grad, _ = _decode_tokens(exact_grad, [1, 2, 3, 4], 3, num_dpus=4)
    assert got == expect, f"no_grad exact={got} hf={expect}"
    assert got_grad == expect, f"grad exact={got_grad} hf={expect}"


# ---------- 静态 B 多请求 ----------


def test_static_batch_two_multi_request_tokens_match_hf() -> None:
    """静态 B=2 的 exact MoE 两请求（满包络）：token 与 HF 贪心逐字一致。

    扁平 [B*T,H] 通信边的物理行数是 B*T；按裸 T 裁剪会砍掉后部请求的
    路由/收集段，第二请求 logits 归零（review round01 问题 1 的复现）。
    """
    model = _moe_model()
    # 第二个 prompt 选了 MoE 敏感样本：路由被砍掉时它的 token 会变（避免
    # tiny 模型 argmax 对 MoE 归零不敏感造成的假阳性）。
    prompts = [(1, 2, 3, 4), (4, 7, 6, 8)]
    compiled = _compile(model, num_windows=2, batch_size=2)
    got = _run_static_batch(compiled, prompts, steps=2)
    refs = [_hf_reference(model, prompt=p, steps=2) for p in prompts]
    assert got == refs, f"static-B={got} hf={refs}"


def test_static_batch_two_shorter_than_envelope_matches_hf() -> None:
    """静态 B=2、实际 T < 编译包络：补齐执行仍与 HF 逐字一致。

    包络 8、实际 4：扁平缓冲是补齐 padded 布局，实际行不是包络行前缀，
    符号形状与通信行数都必须按包络执行（不允许按 T 前缀收缩）。
    """
    model = _moe_model()
    prompts = [(2, 5, 4, 6), (7, 14, 9, 15)]
    compiled = _compile(model, num_windows=2, batch_size=2,
                        prefill_seq_len=8)
    got = _run_static_batch(compiled, prompts, steps=2)
    refs = [_hf_reference(model, prompt=p, steps=2) for p in prompts]
    assert got == refs, f"static-B envelope={got} hf={refs}"


def test_static_batch_beyond_declared_windows_rejected() -> None:
    """exact 静态 B 超过声明并行窗口上限：编译期指名失败，不留越限执行。"""
    model = _moe_model()
    with pytest.raises(ValueError, match="num_parallel_slots"):
        _compile(model, num_windows=1, batch_size=2)


def test_static_batch_two_run_decode_loop_matches_hf() -> None:
    """B_max=2 单请求：prefill 补影子，decode 动态绑定一行，与 HF 一致。

    run_decode_loop 统一经 run_one_step 批量编排；专家链同时核对 decode 的
    命令包络与实际 k_e 都按一行计算，不再附带影子行。
    """
    import torch
    from backend.hal_numpy import NumpyBackend, NumpyBackendConfig
    from runtime.compile import causal_mask_of, load_weights
    from runtime.executor import run_decode_loop
    from runtime.kernels import register_all

    model = _moe_model()
    prompt = (1, 2, 3, 4)
    compiled = _compile(model, num_windows=2, batch_size=2)
    backend = NumpyBackend(NumpyBackendConfig(
        num_dpus=2, mram_bytes_per_dpu=1 << 28))
    register_all(backend)
    load_weights(compiled, backend)
    records = _instrument_chain_rows(backend)
    marks = []

    def sample(logits):
        marks.append(len(records))
        return int(np.argmax(logits))

    got = run_decode_loop(
        compiled, backend, prompt_ids=torch.tensor(list(prompt)),
        max_new_tokens=2, eos_id=-1,
        sample_fn=sample,
        causal_mask_of=causal_mask_of)
    _assert_chain_rows_by_step(records, marks)
    decode = [r for r in records
              if int(r["cmd"].payload["arg_shapes"][0][0]) == 1]
    assert decode, "动态 decode 应按一个真实行发射专家链"
    assert got == _hf_reference(model, prompt=prompt, steps=2), \
        f"dynamic-B decode-loop={got} hf={_hf_reference(model, prompt=prompt, steps=2)}"
