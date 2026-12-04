"""行级路由内核（gather_rows / scatter_add）与运行期行数通道的单元测试。

exact_dispatch 的地基：镜像语义对齐稠密 where 路径（routing 先落 fp16、
专家升序累加）、行数来自 `hal.moe_rows` 缺了就抛、包络形状进编译缓存键。
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import runtime.kernels_pim as kernels_pim
from backend.hal_numpy import ExecutionContext, NumpyBackend, NumpyBackendConfig
from contracts.exec_plan import Access, Command
from contracts.op_semantics import GATHER_ROWS_KERNEL, SCATTER_ADD_KERNEL
from runtime import kernels as K
from runtime.kernels import DEFAULT_OPS_CONTEXT, register_all, reset_route_counts


def _backend() -> NumpyBackend:
    backend = NumpyBackend(NumpyBackendConfig(num_dpus=1, mram_bytes_per_dpu=65536))
    # 空内核给假的 dispatch 门控命令用，不跑真算子。
    backend.register_kernel("noop_dispatch", lambda hal, dpu_id, cmd: None)
    return backend


def _submit_dispatch(backend, gate=77, ctx=None):
    """提交一个假的 dispatch 命令：行级命令带 gate 标签，submit 要求它先在
    事件表里（真实流程中 dispatch 就是先行命令）。空内核即可，不跑真算子。
    已在表里就复用，同表多次提交行级命令不会撞 id。"""
    events = backend.events_table(ctx)
    if gate in events:
        return events[gate]
    return backend.submit(Command(
        id=gate, op="launch", dpu_id=0,
        payload={"kernel": "noop_dispatch"},
        reads=[], writes=[], waits=[]), ctx)


def _launch(backend, kernel_name, reads_data, arg_shapes, arg_dtypes,
            out_shape, dtype, *, gate=77, expert=3,
            cmd_id=0, waits=None, lane_key=0, gated=True, arg_kinds=None,
            num_tasklets=4):
    """写张量、构造 launch 命令、submit/wait，返回 (结果, 写地址)。

    `gated=False` 造非专家命令（无 gate 标签，对照用）；`arg_kinds` 缺省
    全张量，传列表可混入标量实参（如 mul 的常数）。
    """
    off = 0
    accesses = []
    for data, name in zip(reads_data, arg_dtypes):
        blob = np.ascontiguousarray(data, dtype=np.dtype(name))
        backend.write_local(0, off, blob)
        accesses.append((("dpu", 0), off, blob.nbytes))
        off += 512
    write_off = off
    write_nbytes = int(np.prod(out_shape)) * np.dtype(dtype).itemsize
    payload = {"kernel": kernel_name, "node": "n",
               "arg_kinds": arg_kinds if arg_kinds is not None
               else ["tensor"] * len(reads_data),
               "arg_shapes": arg_shapes, "arg_dtypes": arg_dtypes,
               "dtype": dtype, "out_shape": out_shape}
    if gated:
        payload["gate"] = gate
        payload["expert"] = expert
    cmd = Command(
        id=cmd_id, op="launch", dpu_id=0, payload=payload,
        reads=[Access(loc, o, n) for loc, o, n in accesses],
        writes=[Access(("dpu", 0), write_off, write_nbytes)],
        waits=waits or [], num_tasklets=num_tasklets,
    )
    ctx = ExecutionContext(lane_key=lane_key) if lane_key else None
    if gated:
        _submit_dispatch(backend, gate, ctx)
    event = backend.submit(cmd, ctx)
    backend.wait(event)
    return (backend.read_local(0, write_off, out_shape, np.dtype(dtype)),
            write_off)


def _instrument(backend, kernel_name):
    """包装内核：记录每条命令执行期间的 read_local/write_local 形状。

    返回日志列表，每项 (cmd, reads, writes)；reads 项 (offset, shape)，
    writes 项 (offset, data.shape)。专家链有效行数的观测口径：内核实际
    读入/写出的首维，而不是命令 payload 里声明的包络形状。
    """
    orig = backend._kernels.lookup(kernel_name)
    log = []

    def wrapper(hal, dpu_id, cmd):
        reads, writes = [], []
        orig_read, orig_write = hal.read_local, hal.write_local

        def read(dpu, offset, shape, dtype):
            reads.append((offset, tuple(shape)))
            return orig_read(dpu, offset, shape, dtype)

        def write(dpu, offset, data):
            writes.append((offset, np.asarray(data).shape))
            return orig_write(dpu, offset, data)

        hal.read_local, hal.write_local = read, write
        try:
            return orig(hal, dpu_id, cmd)
        finally:
            hal.read_local, hal.write_local = orig_read, orig_write
            log.append((cmd, reads, writes))

    backend._kernels.register(kernel_name, wrapper)
    return log


def _set_rows(backend, rows, *, gate=77, expert=3, lane_key=0):
    backend.moe_rows[(lane_key, gate, expert)] = rows


# ---------- scatter_add 镜像语义 ----------


def test_scatter_add_mirror_matches_manual_loop() -> None:
    """`acc[idx[i]] += w[i]*out[i]` 逐位等于手写循环（fp16 同宽）。"""
    rng = np.random.default_rng(3)
    acc = rng.standard_normal((6, 4)).astype(np.float16)
    out = rng.standard_normal((5, 4)).astype(np.float16)
    w = rng.random(5).astype(np.float16)
    idx = np.array([5, 1, 3, 1, 0], dtype=np.int64)  # 不同专家内才去重；镜像允许重复
    orig = acc.copy()
    got = kernels_pim.scatter_add(acc, out, w, idx, 3)
    want = acc.copy()
    for i in range(3):
        want[idx[i]] = want[idx[i]] + w[i] * out[i]
    assert np.array_equal(got, want)
    assert np.array_equal(acc, orig)  # 镜像不原地改输入


def test_scatter_add_mirror_matches_dense_where_accumulation() -> None:
    """镜像累加与稠密 where 路径（routing 落 fp16、专家升序）数值一致。

    未选中专家在稠密侧贡献恰为 +0.0，加与不加数值相同（±0.0 差异不参与
    判等，随机量级下也不会出现）。
    """
    rng = np.random.default_rng(5)
    n_exp, rows, h = 5, 1, 4
    out = rng.standard_normal((n_exp, rows, h))
    out /= max(np.abs(out).min(), 1e-6)          # 避开 fp16 下溢的 ±0.0 边缘
    out = out.astype(np.float16)
    out[1] = 0.0                                  # 未选中行：where 后恰为 0
    out[3] = 0.0
    w = rng.random(n_exp).astype(np.float16)
    w[1] = 0.0
    w[3] = 0.0
    # 稠密：acc = t0；acc = acc + t_e，e 升序（make_static_moe_forward 的顺序）
    dense = out[0] * w[0]
    for e in range(1, n_exp):
        dense = dense + out[e] * w[e]
    # exact：命中专家升序各散写一次
    idx = np.zeros(rows, dtype=np.int64)
    exact = np.zeros((rows, h), np.float16)
    for e in (0, 2, 4):
        exact = kernels_pim.scatter_add(exact, out[e], np.array([w[e]], np.float16),
                                        idx, rows)
    assert np.array_equal(dense.astype(np.float16), exact)


def test_scatter_add_mirror_rejects_rows_out_of_range() -> None:
    acc = np.zeros((4, 4), np.float16)
    out = np.zeros((3, 4), np.float16)
    w = np.ones(3, np.float16)
    idx = np.zeros(3, np.int64)
    with pytest.raises(ValueError, match="超出索引表长度"):
        kernels_pim.scatter_add(acc, out, w, idx, 4)
    with pytest.raises(ValueError, match="超出索引表长度"):
        kernels_pim.scatter_add(acc, out, w, idx, -1)


# ---------- gather_rows 内核 ----------


def test_gather_rows_kernel_prefix_and_clamped_tail() -> None:
    """前 k_e 行 = table[idx[:k_e]]；索引段尾部（dispatch 未写的旧值）不进内核。

    行数之外的旧索引曾经被钳到 0 行、把补尾行当真实工作——按有效行数契约
    改为只读前 k_e 个索引、只写 k_e 行，哨兵根本不被碰。
    """
    backend = _backend()
    register_all(backend)
    rng = np.random.default_rng(7)
    table = rng.standard_normal((8, 4)).astype(np.float16)
    idx = np.array([3, 1, 4, 0, 999, 999, 7, 2], dtype=np.int64)  # 尾部旧值哨兵
    _set_rows(backend, 4)
    log = _instrument(backend, GATHER_ROWS_KERNEL)
    got, _ = _launch(backend, GATHER_ROWS_KERNEL, [table, idx],
                     [(8, 4), (8,)], ["float16", "int64"], (8, 4), "float16")
    assert np.array_equal(got[:4], table[idx[:4]])
    cmd, reads, writes = log[0]
    # 索引段只读前 k_e 个（dispatch 写的段前缀）；表整块读（按值取行）。
    assert reads[1] == (cmd.reads[1].offset, (4,))
    assert writes == [(cmd.writes[0].offset, (4, 4))]


def _ptr_view(ptr, shape, dtype):
    n = int(np.prod(shape)) * np.dtype(dtype).itemsize
    return np.frombuffer((ctypes.c_ubyte * n).from_address(ptr),
                         dtype=np.dtype(dtype)).reshape(shape)


def test_gather_rows_compiled_and_mirror_routes_agree() -> None:
    """编译路由只服务全命中（k_e==包络），部分命中退镜像只搬 k_e 行。

    全命中两条路由仍逐字节同包络（注入伪编译内核对拍）；部分命中即使
    编译内核在位也走镜像——按包络整块查表会把补尾行当真实工作。
    """
    backend = _backend()
    register_all(backend)
    rng = np.random.default_rng(9)
    table = rng.standard_normal((8, 4)).astype(np.float16)
    idx = np.array([2, 0, 5, 2, 3, 6, 1, 4], dtype=np.int64)
    key = (DEFAULT_OPS_CONTEXT, "gather_rows", (8, 4), (8,), "int64")
    reset_route_counts()
    try:
        def fake(tp, ip, op):  # 模拟编出来的包络整块查表（实参是 c_void_p）
            table_view = _ptr_view(tp.value, (8, 4), np.float16)
            ids_view = _ptr_view(ip.value, (8,), np.int64)
            np.copyto(_ptr_view(op.value, (8, 4), np.float16), table_view[ids_view])
        K._COMPILED_KERNEL_CACHE[key] = fake
        _set_rows(backend, 8)
        hit, _ = _launch(backend, GATHER_ROWS_KERNEL, [table, idx],
                         [(8, 4), (8,)], ["float16", "int64"], (8, 4), "float16")
        assert K.route_counts().get(("gather_rows", "hit"), 0) >= 1

        K._COMPILED_KERNEL_CACHE[key] = None
        _set_rows(backend, 8)
        fell, _ = _launch(backend, GATHER_ROWS_KERNEL, [table, idx],
                          [(8, 4), (8,)], ["float16", "int64"], (8, 4), "float16",
                          cmd_id=1)
        assert K.route_counts().get(("gather_rows", "fallback"), 0) >= 1
        assert np.array_equal(hit, fell)
        assert np.array_equal(hit[:8], table[idx[:8]])
    finally:
        K._COMPILED_KERNEL_CACHE.pop(key, None)


def test_gather_rows_partial_hit_bypasses_compiled_route() -> None:
    """部分命中（k_e<包络）：编译内核在位也不走，镜像只搬 k_e 行。"""
    backend = _backend()
    register_all(backend)
    rng = np.random.default_rng(19)
    table = rng.standard_normal((8, 4)).astype(np.float16)
    idx = np.array([2, 0, 5, 2, 3, 6, 1, 4], dtype=np.int64)
    key = (DEFAULT_OPS_CONTEXT, "gather_rows", (8, 4), (8,), "int64")
    reset_route_counts()
    try:
        def fake(tp, ip, op):
            table_view = _ptr_view(tp.value, (8, 4), np.float16)
            ids_view = _ptr_view(ip.value, (8,), np.int64)
            np.copyto(_ptr_view(op.value, (8, 4), np.float16), table_view[ids_view])
        K._COMPILED_KERNEL_CACHE[key] = fake
        _set_rows(backend, 3)
        got, _ = _launch(backend, GATHER_ROWS_KERNEL, [table, idx],
                         [(8, 4), (8,)], ["float16", "int64"], (8, 4), "float16")
        assert K.route_counts().get(("gather_rows", "fallback"), 0) >= 1
        assert K.route_counts().get(("gather_rows", "hit"), 0) == 0
        assert np.array_equal(got[:3], table[idx[:3]])
    finally:
        K._COMPILED_KERNEL_CACHE.pop(key, None)


def test_compiled_cache_key_stable_across_rows() -> None:
    """行数不进缓存键：同一包络形状跑不同行数，编译条目数不增长。"""
    def gather_rows_keys():
        return {k for k in K._COMPILED_KERNEL_CACHE
                if isinstance(k, tuple) and len(k) == 5 and k[1] == "gather_rows"}

    rng = np.random.default_rng(11)
    table = rng.standard_normal((8, 4)).astype(np.float16)
    idx = np.arange(8, dtype=np.int64)
    before = gather_rows_keys()
    for rows in (2, 5, 8):
        backend = _backend()  # 换后端模拟每步，moe_rows 各自重设
        register_all(backend)
        _set_rows(backend, rows)
        _launch(backend, GATHER_ROWS_KERNEL, [table, idx],
                [(8, 4), (8,)], ["float16", "int64"], (8, 4), "float16")
    # 行数只影响内核实参：三种行数至多新增一条包络键。
    assert len(gather_rows_keys() - before) <= 1


def test_missing_moe_rows_raises() -> None:
    """dispatch 没写行数就执行行级内核，直接抛不猜包络。"""
    backend = _backend()
    register_all(backend)
    table = np.zeros((4, 4), np.float16)
    idx = np.zeros(4, np.int64)
    with pytest.raises(ValueError, match="moe_rows 里没有"):
        _launch(backend, GATHER_ROWS_KERNEL, [table, idx],
                [(4, 4), (4,)], ["float16", "int64"], (4, 4), "float16")


def test_moe_rows_isolated_by_lane() -> None:
    """行数表按 (泳道, dispatch, 专家) 取键：别的泳道写了也读不到。"""
    backend = _backend()
    register_all(backend)
    table = np.arange(16, dtype=np.float16).reshape(4, 4)
    idx = np.array([1, 0, 2, 3], dtype=np.int64)
    _set_rows(backend, 2, lane_key=1)
    with pytest.raises(ValueError, match="moe_rows 里没有"):
        _launch(backend, GATHER_ROWS_KERNEL, [table, idx],
                [(4, 4), (4,)], ["float16", "int64"], (4, 4), "float16")
    got, _ = _launch(backend, GATHER_ROWS_KERNEL, [table, idx],
                     [(4, 4), (4,)], ["float16", "int64"], (4, 4), "float16",
                     lane_key=1)
    assert np.array_equal(got[:2], table[idx[:2]])


# ---------- scatter_add 内核与多专家写序 ----------


def test_scatter_add_kernel_accumulates_experts_in_waits_order() -> None:
    """两个专家先后散写同一累加器：结果等于专家升序的手写累加。

    两份专家数据用互不重叠的 MRAM 偏移，避免提交后覆盖读数据的竞态。
    """
    backend = _backend()
    register_all(backend)
    rng = np.random.default_rng(13)
    acc = np.zeros((6, 4), np.float16)
    out_e0 = rng.standard_normal((8, 4)).astype(np.float16)
    out_e2 = rng.standard_normal((8, 4)).astype(np.float16)
    w0 = rng.random(8).astype(np.float16)
    w2 = rng.random(8).astype(np.float16)
    idx_e0 = np.array([0, 3, 5, 0, 0, 0, 0, 0], dtype=np.int64)   # 尾部被钳
    idx_e2 = np.array([1, 4, 5, 0, 0, 0, 0, 0], dtype=np.int64)
    # acc@0  out_e0@512  w0@1024  idx_e0@1536  out_e2@2048  w2@2560  idx_e2@3072
    backend.write_local(0, 0, acc)
    for off, data in ((512, out_e0), (1024, w0), (1536, idx_e0),
                      (2048, out_e2), (2560, w2), (3072, idx_e2)):
        backend.write_local(0, off, np.ascontiguousarray(data))
    _set_rows(backend, 3, expert=0)
    _set_rows(backend, 3, expert=2)
    _submit_dispatch(backend)
    args = dict(arg_shapes=[(6, 4), (8, 4), (8,), (8,)],
                arg_dtypes=["float16", "float16", "float16", "int64"],
                out_shape=(6, 4), dtype="float16")

    def expert_cmd(cmd_id, expert, base, waits):
        return Command(
            id=cmd_id, op="launch", dpu_id=0,
            payload={"kernel": SCATTER_ADD_KERNEL, "node": "n",
                     "arg_kinds": ["tensor"] * 4, **args,
                     "gate": 77, "expert": expert},
            reads=[Access(("dpu", 0), 0, acc.nbytes),
                   Access(("dpu", 0), base, out_e0.nbytes),
                   Access(("dpu", 0), base + 512, w0.nbytes),
                   Access(("dpu", 0), base + 1024, idx_e0.nbytes)],
            writes=[Access(("dpu", 0), 0, acc.nbytes)],
            waits=waits, num_tasklets=4)

    backend.submit(expert_cmd(0, 0, 512, []))
    backend.submit(expert_cmd(1, 2, 2048, [0]))
    backend.wait(backend.events_table()[0])
    backend.wait(backend.events_table()[1])
    got = backend.read_local(0, 0, (6, 4), np.float16)
    want = acc.copy()
    for i in range(3):
        want[idx_e0[i]] += w0[i] * out_e0[i]
    for i in range(3):
        want[idx_e2[i]] += w2[i] * out_e2[i]
    assert np.array_equal(got, want.astype(np.float16))


def test_row_kernels_registered_under_contract_names() -> None:
    backend = _backend()
    register_all(backend)
    assert backend._kernels.lookup(GATHER_ROWS_KERNEL).__name__ == "gather_rows_kernel"
    assert backend._kernels.lookup(SCATTER_ADD_KERNEL).__name__ == "scatter_add_kernel"


# ---------- 专家链有效行数契约 ----------
#
# 命令 payload 带 (gate, expert) 标签 ⇒ 激活实参与输出的首维有效行数 =
# hal.moe_rows[(lane, gate, expert)]；内核按它截断读入/计算/写出。包络形状
# 只用于缓冲分配与编译缓存键，补尾行不是真实工作。


def test_chain_linear_reads_and_writes_only_valid_rows() -> None:
    """部分命中的专家链 linear：激活读入与结果写出都只有 k_e 行。"""
    backend = _backend()
    register_all(backend)
    rng = np.random.default_rng(17)
    x = rng.standard_normal((4, 8)).astype(np.float16)
    w = rng.standard_normal((6, 8)).astype(np.float16)
    _set_rows(backend, 2)
    log = _instrument(backend, "aten.linear.default")
    got, _ = _launch(backend, "aten.linear.default", [x, w],
                     [(4, 8), (6, 8)], ["float16", "float16"], (4, 6), "float16")
    cmd, reads, writes = log[0]
    want = (x[:2].astype(np.float32) @ w.astype(np.float32).T).astype(np.float16)
    assert np.array_equal(got[:2], want)
    assert reads[0] == (cmd.reads[0].offset, (2, 8)), "激活应只读 k_e 行"
    assert reads[1] == (cmd.reads[1].offset, (6, 8)), "权重整块读"
    assert writes == [(cmd.writes[0].offset, (2, 6))], "结果只写 k_e 行"


def test_chain_linear_full_hit_and_ungated_keep_envelope() -> None:
    """全命中（k_e==M）与非专家命令按包络执行，行数截断是 no-op。"""
    backend = _backend()
    register_all(backend)
    rng = np.random.default_rng(23)
    x = rng.standard_normal((4, 8)).astype(np.float16)
    w = rng.standard_normal((6, 8)).astype(np.float16)
    # 全命中：k_e == M == 4。
    _set_rows(backend, 4)
    log = _instrument(backend, "aten.linear.default")
    got, _ = _launch(backend, "aten.linear.default", [x, w],
                     [(4, 8), (6, 8)], ["float16", "float16"], (4, 6), "float16")
    cmd, reads, writes = log[0]
    assert reads[0] == (cmd.reads[0].offset, (4, 8))
    assert writes == [(cmd.writes[0].offset, (4, 6))]
    assert np.array_equal(got, (x.astype(np.float32)
                                @ w.astype(np.float32).T).astype(np.float16))
    # 非专家对照：无 gate 标签，包络执行。
    log.clear()
    got2, _ = _launch(backend, "aten.linear.default", [x, w],
                      [(4, 8), (6, 8)], ["float16", "float16"], (4, 6), "float16",
                      gated=False, cmd_id=1)
    (cmd2, reads2, writes2), = log
    assert reads2[0] == (cmd2.reads[0].offset, (4, 8))
    assert writes2 == [(cmd2.writes[0].offset, (4, 6))]
    assert np.array_equal(got2, got)


def test_chain_linear_missing_rows_raises() -> None:
    """带 gate 标签却拿不到行数（dispatch 没跑/泳道对不上）直接抛，不猜包络。"""
    backend = _backend()
    register_all(backend)
    x = np.zeros((4, 8), np.float16)
    w = np.zeros((6, 8), np.float16)
    with pytest.raises(ValueError, match="moe_rows 里没有"):
        _launch(backend, "aten.linear.default", [x, w],
                [(4, 8), (6, 8)], ["float16", "float16"], (4, 6), "float16")


def test_chain_linear_rows_isolated_by_lane() -> None:
    """行数按 (泳道, dispatch, 专家) 取键：各泳道按自己的 k_e 截断。"""
    backend = _backend()
    register_all(backend)
    rng = np.random.default_rng(29)
    x = rng.standard_normal((4, 8)).astype(np.float16)
    w = rng.standard_normal((6, 8)).astype(np.float16)
    _set_rows(backend, 2, lane_key=1)
    log = _instrument(backend, "aten.linear.default")
    with pytest.raises(ValueError, match="moe_rows 里没有"):
        _launch(backend, "aten.linear.default", [x, w],
                [(4, 8), (6, 8)], ["float16", "float16"], (4, 6), "float16")
    got, _ = _launch(backend, "aten.linear.default", [x, w],
                     [(4, 8), (6, 8)], ["float16", "float16"], (4, 6), "float16",
                     lane_key=1, cmd_id=1)
    cmd, reads, _writes = log[-1]
    assert reads[0] == (cmd.reads[0].offset, (2, 8))
    assert np.array_equal(got[:2], (x[:2].astype(np.float32)
                                    @ w.astype(np.float32).T).astype(np.float16))


def test_chain_eltwise_truncates_row_aligned_operands() -> None:
    """链上 mul：与输出同形的操作数按 k_e 截断，结果只写 k_e 行。"""
    backend = _backend()
    register_all(backend)
    rng = np.random.default_rng(31)
    x = rng.standard_normal((4, 8)).astype(np.float16)
    y = rng.standard_normal((4, 8)).astype(np.float16)
    _set_rows(backend, 2)
    log = _instrument(backend, "aten.mul.Tensor")
    got, _ = _launch(backend, "aten.mul.Tensor", [x, y],
                     [(4, 8), (4, 8)], ["float16", "float16"], (4, 8), "float16")
    cmd, reads, writes = log[0]
    assert reads == [(cmd.reads[0].offset, (2, 8)), (cmd.reads[1].offset, (2, 8))]
    assert writes == [(cmd.writes[0].offset, (2, 8))]
    assert np.array_equal(got[:2], (x[:2].astype(np.float32)
                                    * y[:2].astype(np.float32)).astype(np.float16))


def test_chain_eltwise_broadcast_operand_stays_full() -> None:
    """广播操作数（标量或 (1,H)）不按行截断，只有行携带实参收缩。"""
    backend = _backend()
    register_all(backend)
    rng = np.random.default_rng(37)
    x = rng.standard_normal((4, 8)).astype(np.float16)
    row = rng.standard_normal((1, 8)).astype(np.float16)
    _set_rows(backend, 2)
    log = _instrument(backend, "aten.mul.Tensor")
    got, _ = _launch(backend, "aten.mul.Tensor", [x, row],
                     [(4, 8), (1, 8)], ["float16", "float16"], (4, 8), "float16",
                     arg_kinds=["tensor", "tensor"], cmd_id=1)
    cmd, reads, writes = log[0]
    assert reads == [(cmd.reads[0].offset, (2, 8)), (cmd.reads[1].offset, (1, 8))]
    assert writes == [(cmd.writes[0].offset, (2, 8))]
    assert np.array_equal(
        got[:2], (x[:2].astype(np.float32) * row.astype(np.float32)).astype(np.float16))
    # 标量操作数：arg_kinds 混入常数，镜像分支按截断后的自然形状写出。
    log.clear()
    got2, _ = _launch(backend, "aten.mul.Tensor", [x],
                      [(4, 8), None], ["float16", None], (4, 8), "float16",
                      arg_kinds=["tensor", 2.0], cmd_id=2)
    _cmd2, reads2, writes2 = log[0]
    assert reads2 == [(_cmd2.reads[0].offset, (2, 8))]
    assert writes2 == [(_cmd2.writes[0].offset, (2, 8))]
    assert np.array_equal(got2[:2], (x[:2].astype(np.float32) * 2.0).astype(np.float16))


def test_chain_unary_truncates_to_valid_rows() -> None:
    """链上一元激活（silu）：按 k_e 截断读入与写出。"""
    backend = _backend()
    register_all(backend)
    rng = np.random.default_rng(41)
    x = rng.standard_normal((4, 8)).astype(np.float16)
    _set_rows(backend, 2)
    log = _instrument(backend, "aten.silu.default")
    got, _ = _launch(backend, "aten.silu.default", [x],
                     [(4, 8)], ["float16"], (4, 8), "float16")
    cmd, reads, writes = log[0]
    assert reads == [(cmd.reads[0].offset, (2, 8))]
    assert writes == [(cmd.writes[0].offset, (2, 8))]
    y = x[:2].astype(np.float32)
    assert np.allclose(got[:2], (y / (1.0 + np.exp(-y))).astype(np.float16),
                       atol=1e-3)


def test_silu_cache_key_stays_envelope_across_row_counts(monkeypatch) -> None:
    """独立 silu 的编译缓存键只认包络形状：k_e 变化不新增编译请求。

    round15 问题 2：截断后的数组形状曾直接进 `_compiled_lut` 的缓存键，
    同一 (4,8) 包络跑 k_e=2,3,2,4,4 会编出 (2,8)/(3,8)/(4,8) 三份 LUT。
    契约与编译 linear/gather 同款：部分命中走按 k_e 截断的镜像，全命中
    与非专家才用包络编译内核；编译请求数不随命中行数增长。
    """
    import opcompiler_bridge.driver as driver

    compiles: list[tuple] = []

    def fake_compile(request):
        shape = tuple(request.arg_shapes[0])
        compiles.append(shape)
        return SimpleNamespace(shape=shape)

    def fake_load(result):
        shape = result.shape
        def fn(a, b):
            src = _ptr_view(a.value, shape, np.float16)
            dst = _ptr_view(b.value, shape, np.float16)
            y = src.astype(np.float32)
            np.copyto(dst, (y / (1.0 + np.exp(-y))).astype(np.float16))
        return fn

    monkeypatch.setattr(driver, "compile_op", fake_compile)
    monkeypatch.setattr(driver, "load_kernel", fake_load)

    def lut_keys():
        return {key for key in K._COMPILED_KERNEL_CACHE
                if isinstance(key, tuple) and len(key) == 5
                and key[1] == "lut" and key[3] == "silu"}

    rng = np.random.default_rng(59)
    x = rng.standard_normal((4, 8)).astype(np.float16)
    before = lut_keys()
    reset_route_counts()
    try:
        for rows in (2, 3, 2, 4, 4):
            backend = _backend()
            register_all(backend)
            _set_rows(backend, rows)
            got, _ = _launch(backend, "aten.silu.default", [x],
                             [(4, 8)], ["float16"], (4, 8), "float16")
            y = x[:rows].astype(np.float32)
            assert np.allclose(
                got[:rows], (y / (1.0 + np.exp(-y))).astype(np.float16),
                atol=1e-3), f"k_e={rows} 的 silu 数值不符"
        # 编译请求只有包络一份；LUT 缓存也只新增包络键。
        assert compiles == [(4, 8)], f"编译请求随 k_e 增长：{compiles}"
        assert len(lut_keys() - before) == 1
        # 部分命中走镜像（截断读写），全命中（k_e==4）走编译内核。
        assert K.route_counts().get(("lut", "fallback"), 0) >= 1
        assert K.route_counts().get(("lut", "hit"), 0) >= 1
    finally:
        for key in lut_keys() - before:
            K._COMPILED_KERNEL_CACHE.pop(key, None)


def test_chain_tasklet_linear_truncates_to_valid_rows() -> None:
    """tasklet linear 同契约：m=k_e 驱动分片，读写都只有 k_e 行。"""
    backend = _backend()
    register_all(backend)
    backend.register_kernel("tasklet_linear", K.tasklet_linear_kernel)
    rng = np.random.default_rng(43)
    x = rng.standard_normal((4, 8)).astype(np.float16)
    w = rng.standard_normal((6, 8)).astype(np.float16)
    _set_rows(backend, 2)
    log = _instrument(backend, "tasklet_linear")
    got, _ = _launch(backend, "tasklet_linear", [x, w],
                     [(4, 8), (6, 8)], ["float16", "float16"], (4, 6), "float16",
                     num_tasklets=4)
    _cmd, _reads, writes = log[0]
    # 每 tasklet 写自己的行块：两个有效行 → 两条 (1,6) 写，包络尾部没人碰。
    assert [shape for _, shape in writes] == [(1, 6), (1, 6)]
    assert all(offset == _cmd.writes[0].offset + i * 12
               for i, (offset, _) in enumerate(writes))
    assert np.allclose(got[:2], x[:2].astype(np.float32) @ w.astype(np.float32).T,
                       atol=1e-2)


def test_compiled_linear_falls_back_for_partial_hit() -> None:
    """编译 linear 的 ABI 只有包络指针：部分命中的链上命令退回镜像。"""
    backend = _backend()
    register_all(backend)
    backend.register_kernel("aten.linear.default", K.compiled_linear_kernel)
    rng = np.random.default_rng(47)
    x = rng.standard_normal((4, 16)).astype(np.float16)
    w = rng.standard_normal((6, 16)).astype(np.float16)
    _set_rows(backend, 2)
    reset_route_counts()
    got, _ = _launch(backend, "aten.linear.default", [x, w],
                     [(4, 16), (6, 16)], ["float16", "float16"], (4, 6), "float16")
    assert K.route_counts().get(("linear", "fallback"), 0) >= 1
    assert K.route_counts().get(("linear", "hit"), 0) == 0
    assert np.array_equal(got[:2], (x[:2].astype(np.float32)
                                    @ w.astype(np.float32).T).astype(np.float16))


def test_scatter_add_kernel_reads_only_valid_rows() -> None:
    """scatter 的专家输出/权重/索引段只读前 k_e 行；acc 整块读改写。"""
    backend = _backend()
    register_all(backend)
    rng = np.random.default_rng(53)
    acc = rng.standard_normal((4, 4)).astype(np.float16)
    out = rng.standard_normal((4, 4)).astype(np.float16)
    out[2:] = np.nan                      # k_e 之外的旧值，不该被碰
    w = rng.random(4).astype(np.float16)
    idx = np.array([1, 3, 999, 999], dtype=np.int64)
    _set_rows(backend, 2, expert=0)
    log = _instrument(backend, SCATTER_ADD_KERNEL)
    off = 0
    for blob in (acc, out, w, idx):
        backend.write_local(0, off, np.ascontiguousarray(blob))
        off += 512
    cmd = Command(
        id=0, op="launch", dpu_id=0,
        payload={"kernel": SCATTER_ADD_KERNEL, "node": "n",
                 "arg_kinds": ["tensor"] * 4,
                 "arg_shapes": [(4, 4), (4, 4), (4,), (4,)],
                 "arg_dtypes": ["float16", "float16", "float16", "int64"],
                 "dtype": "float16", "out_shape": (4, 4),
                 "gate": 77, "expert": 0},
        reads=[Access(("dpu", 0), i * 512, 512) for i in range(4)],
        writes=[Access(("dpu", 0), 2048, acc.nbytes)],
        waits=[], num_tasklets=4)
    _submit_dispatch(backend)
    backend.wait(backend.submit(cmd))
    c, reads, _writes = log[0]
    assert reads[0] == (c.reads[0].offset, (4, 4)), "acc 共享累加器整块读"
    assert reads[1] == (c.reads[1].offset, (2, 4)), "专家输出只读 k_e 行"
    assert reads[2] == (c.reads[2].offset, (2,)), "权重段只读 k_e 个"
    assert reads[3] == (c.reads[3].offset, (2,)), "索引段只读 k_e 个"
    got = backend.read_local(0, 2048, (4, 4), np.float16)
    want = acc.astype(np.float32).copy()
    for i in range(2):
        want[idx[i]] += w[i] * out[i]
    assert np.allclose(got, want.astype(np.float16), atol=1e-2)
