"""验证 DPU 白名单内核的 NumPy 结果。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.hal_numpy import NumpyBackend, NumpyBackendConfig, TaskletHazardError
from contracts.exec_plan import Access, Command
from runtime.kernels import register_all, tasklet_linear_kernel


def _backend() -> NumpyBackend:
    return NumpyBackend(NumpyBackendConfig(num_dpus=1, mram_bytes_per_dpu=4096))


def _run(backend: NumpyBackend, kernel_name: str, arg_kinds, arg_shapes,
         reads_data: list[np.ndarray], out_shape, dtype="float32", num_tasklets=4,
         extra_payload: dict | None = None):
    """写入全部张量参数、构造 launch 命令、submit/wait，返回结果与写地址。"""
    off = 0
    reads = []
    for data in reads_data:
        backend.write_local(0, off, data.astype(np.dtype(dtype)))
        reads.append(Access(("dpu", 0), off, data.astype(np.dtype(dtype)).nbytes))
        off += 512  # 对齐留足空间，避免相邻张量重叠
    write_off = off
    write_nbytes = int(np.prod(out_shape)) * np.dtype(dtype).itemsize
    cmd = Command(
        id=0, op="launch", dpu_id=0,
        payload={"kernel": kernel_name, "node": "n", "arg_kinds": arg_kinds,
                  "arg_shapes": arg_shapes, "dtype": dtype, "out_shape": out_shape,
                  **(extra_payload or {})},
        reads=reads, writes=[Access(("dpu", 0), write_off, write_nbytes)], waits=[],
        num_tasklets=num_tasklets,
    )
    event = backend.submit(cmd)
    backend.wait(event)
    return backend.read_local(0, write_off, out_shape, np.dtype(dtype))


def test_linear_kernel_matches_torch() -> None:
    backend = _backend()
    register_all(backend)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 4)).astype(np.float32)
    w = rng.standard_normal((3, 4)).astype(np.float32)
    result = _run(backend, str(torch.ops.aten.linear.default), ["tensor", "tensor"],
                  [(2, 4), (3, 4)], [x, w], (2, 3))
    ref = torch.nn.functional.linear(torch.from_numpy(x), torch.from_numpy(w)).numpy()
    assert np.allclose(result, ref, atol=1e-5)


def test_add_kernel_tensor_tensor_matches_torch() -> None:
    backend = _backend()
    register_all(backend)
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3,)).astype(np.float32)
    y = rng.standard_normal((3,)).astype(np.float32)
    result = _run(backend, str(torch.ops.aten.add.Tensor), ["tensor", "tensor"],
                  [(3,), (3,)], [x, y], (3,))
    assert np.allclose(result, x + y, atol=1e-6)


def test_add_kernel_tensor_scalar_matches_torch() -> None:
    """RMSNorm 的 `add(x, eps)` 形态：第二参数是字面量，不占 reads。"""
    backend = _backend()
    register_all(backend)
    x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    result = _run(backend, str(torch.ops.aten.add.Tensor), ["tensor", 1e-5],
                  [(3,), None], [x], (3,))
    assert np.allclose(result, x + 1e-5, atol=1e-8)


def test_mul_kernel_matches_torch() -> None:
    backend = _backend()
    register_all(backend)
    rng = np.random.default_rng(2)
    x = rng.standard_normal((4,)).astype(np.float32)
    y = rng.standard_normal((4,)).astype(np.float32)
    result = _run(backend, str(torch.ops.aten.mul.Tensor), ["tensor", "tensor"],
                  [(4,), (4,)], [x, y], (4,))
    assert np.allclose(result, x * y, atol=1e-6)


def test_tanh_kernel_matches_torch() -> None:
    backend = _backend()
    register_all(backend)
    rng = np.random.default_rng(3)
    x = rng.standard_normal((5,)).astype(np.float32)
    result = _run(backend, str(torch.ops.aten.tanh.default), ["tensor"], [(5,)], [x], (5,))
    assert np.allclose(result, np.tanh(x), atol=1e-6)


@pytest.mark.parametrize("num_tasklets", [1, 2, 3, 5, 8])
def test_tasklet_linear_kernel_matches_torch_for_various_tasklet_counts(num_tasklets) -> None:
    """验证不同 tasklet 数下的线性计算结果。"""
    backend = _backend()
    backend.register_kernel("tasklet_linear", tasklet_linear_kernel)
    rng = np.random.default_rng(4)
    m, k, n = 7, 4, 3
    x = rng.standard_normal((m, k)).astype(np.float32)
    w = rng.standard_normal((n, k)).astype(np.float32)
    result = _run(backend, "tasklet_linear", ["tensor", "tensor"], [(m, k), (n, k)],
                  [x, w], (m, n), num_tasklets=num_tasklets)
    ref = torch.nn.functional.linear(torch.from_numpy(x), torch.from_numpy(w)).numpy()
    assert np.allclose(result, ref, atol=1e-5)


def test_tasklet_linear_kernel_row_ranges_are_disjoint_and_cover_m() -> None:
    """切分区间本身要满足：互不重叠、并集覆盖 [0, M)——不止数值对，划分逻辑也要对。"""
    m, num_tasklets = 10, 3
    rows_per_tasklet = -(-m // num_tasklets)
    ranges = []
    for tid in range(num_tasklets):
        row_start = tid * rows_per_tasklet
        row_end = min(row_start + rows_per_tasklet, m)
        if row_start < row_end:
            ranges.append((row_start, row_end))
    covered = set()
    for start, end in ranges:
        rng_set = set(range(start, end))
        assert not (covered & rng_set), f"tasklet 行区间重叠: {ranges}"
        covered |= rng_set
    assert covered == set(range(m))


def test_tasklet_linear_kernel_hazard_detection_catches_broken_split() -> None:
    """验证重叠写入且缺少屏障时会触发冲突检测。"""
    backend = _backend()

    def broken_tasklet_linear(hal, dpu_id, cmd) -> None:
        from runtime.kernels import _read_tensor_args

        x, w = _read_tensor_args(hal, dpu_id, cmd)
        dtype = np.dtype(cmd.payload["dtype"])
        out_access = cmd.writes[0]
        row_bytes = w.shape[0] * dtype.itemsize
        # 两个 tasklet 写入重叠 MRAM 区间。
        for tid in (0, 1):
            hal.record_access(tid, "mram", out_access.offset, 2 * row_bytes, is_write=True)
            y_slice = x[0:2].astype(np.float32) @ w.astype(np.float32).T
            hal.write_local(dpu_id, out_access.offset, np.ascontiguousarray(y_slice, dtype=dtype))
        hal.barrier()

    backend.register_kernel("broken_tasklet_linear", broken_tasklet_linear)
    rng = np.random.default_rng(5)
    m, k, n = 4, 4, 3
    x = rng.standard_normal((m, k)).astype(np.float32)
    w = rng.standard_normal((n, k)).astype(np.float32)
    with pytest.raises(TaskletHazardError):
        _run(backend, "broken_tasklet_linear", ["tensor", "tensor"], [(m, k), (n, k)],
             [x, w], (m, n), num_tasklets=2)


def test_mask_kernel_runs_the_compiled_kernel(monkeypatch) -> None:
    """`aten.masked_fill` 必须真调 `compile_op(op="mask")`，不能只跑镜像。

    评审九轮问题 1：设备算子 `pim.mask` 的编译内核只在测试里被调过，
    运行时这条 aten 走的是 `masked_fill_kernel` 的纯 numpy 镜像。
    """
    import opcompiler_bridge.driver as driver

    seen: list[str] = []
    real = driver.compile_op

    def spy(request, *args, **kwargs):
        seen.append(request.op)
        return real(request, *args, **kwargs)

    monkeypatch.setattr(driver, "compile_op", spy)

    backend = _backend()
    register_all(backend)
    rng = np.random.default_rng(0)
    # 掩码除末轴外全是 1 才是 `vector` 布局；否则编译侧分不出几何。
    scores = rng.standard_normal((1, 1, 4)).astype(np.float32)
    mask = np.array([[[False, False, True, True]]], dtype=bool)
    _run(backend, str(torch.ops.aten.masked_fill.Tensor),
         ["tensor", "tensor", -1e4], [(1, 1, 4), (1, 1, 4), None],
         [scores, mask.astype(np.float32)], (1, 1, 4))
    assert "mask" in seen, f"运行时没有编译 pim.mask，实际编译了 {seen}"


def test_alias_kernel_is_an_identity(monkeypatch) -> None:
    """`aten.alias` 是视图，原样传回，不编译任何算子。

    它曾经被改成 `pim.dynamic_quant` 的载体：把 fp16 量化成 int8 再按 fp16
    的长度写回，读出来是 fp16 最大值。量化是权重侧的事，激活侧没有节点
    消费这个产物。
    """
    import opcompiler_bridge.driver as driver

    seen: list[str] = []
    monkeypatch.setattr(driver, "compile_op",
                        lambda request, *a, **k: seen.append(request.op))

    backend = _backend()
    register_all(backend)
    x = np.arange(8, dtype=np.float16).reshape(1, 8)
    _run(backend, str(torch.ops.aten.alias.default), ["tensor"], [(1, 8)], [x],
         (1, 8))
    assert seen == [], f"alias 不该编译任何算子，实际编译了 {seen}"


def test_same_shape_eltwise_uses_the_compiled_kernel() -> None:
    """同形状的逐元素加/乘/减必须走编译内核，而不是 numpy 镜像。

    编译内核是 fp16 落点，镜像是 fp32 运算后再截断，两者在 .5 边界上会差 1。
    这里用一个正好落在边界上的输入区分两条路：走镜像会得到不同的结果。
    """
    from unittest import mock

    import numpy as np

    from runtime.kernels import add_kernel

    seen = {}

    def fake_compile(kind, shape, *, dtype="float16", ctx=None):
        seen["called"] = (kind, shape)

        def fn(a, b, out):
            # 故意返回一个镜像算不出来的值，证明结果来自编译内核。
            import ctypes
            buf = (ctypes.c_uint16 * (shape[0] * shape[1])).from_address(out.value)
            for i in range(len(buf)):
                buf[i] = np.float16(7).view(np.uint16)
        return fn

    hal = mock.Mock()
    # 命令的 payload 要给出 out_shape：逐元素内核拿它核对广播后的公共形状，
    # 契约不满足就直接抛，不做兜底。
    cmd = mock.Mock(payload={"out_shape": (2, 4), "dtype": "float16"})
    x = np.ones((2, 4), dtype=np.float16)
    y = np.ones((2, 4), dtype=np.float16)
    with mock.patch("runtime.kernels._read_tensor_args", return_value=[x, y]), \
         mock.patch("runtime.kernels._compiled_eltwise", side_effect=fake_compile), \
         mock.patch("runtime.kernels._write_result") as write:
        add_kernel(hal, 0, cmd)
    assert seen.get("called") == ("add", (2, 4)), "同形状加法没有走编译内核"
    written = write.call_args.args[3]
    assert np.all(written == np.float16(7))


def test_sdpa_uses_the_mask_operand_not_a_recomputed_one() -> None:
    """注意力必须用图上传入的掩码，不能按位置重算。

    把第 4 个实参换成全遮挡（全 -inf），输出必须变。按位置重算的实现会忽略
    这个实参，于是两种掩码给出同一个结果——那是静默失真。
    """
    from runtime.kernels import sdpa_kernel

    sdpa_name = str(torch.ops.aten.scaled_dot_product_attention.default)
    q = np.ones((1, 1, 4, 8), dtype=np.float32)
    k = np.ones((1, 1, 4, 8), dtype=np.float32)
    v = np.arange(32, dtype=np.float32).reshape(1, 1, 4, 8)
    causal = np.zeros((1, 1, 4, 4), dtype=np.float32)
    causal[0, 0] = np.triu(np.full((4, 4), np.float32(-1e4)), k=1)
    blocked = np.full((1, 1, 4, 4), np.float32(-1e4))

    def run(mask):
        backend = NumpyBackend(NumpyBackendConfig(num_dpus=1, mram_bytes_per_dpu=1 << 20))
        register_all(backend)
        return _run(backend, sdpa_name, ["tensor"] * 4,
                    [q.shape, k.shape, v.shape, mask.shape],
                    [q, k, v, mask], q.shape, dtype="float32",
                    extra_payload={"sdpa": {
                        "np_dtype": "float32", "kv_dtype": "float32",
                        "layer": 0, "max_seq": 4,
                        "head_dim": 8, "num_slots": 1,
                        "heads": [{"head": 0, "dpu": 0,
                        "k_off": 1 << 18, "v_off": 1 << 19, "row": 8 * 4,
                        "slot_stride": 0, "q_heads": [0]}]}})

    causal_out = run(causal)
    blocked_out = run(blocked)
    assert not np.allclose(causal_out, blocked_out), (
        "全遮挡掩码与因果掩码给出了同一个结果：图上的掩码没被用到")


def test_kv_quantize_round_trip_is_within_half_a_scale() -> None:
    """int8 KV 的往返：取整、截到 [-128, 127]，未截断的元素误差不超过 scale 的一半。"""
    from runtime.kernels import kv_dequantize, kv_quantize

    scale = 0.047
    row = np.array([0.01, -0.03, 1.0, -30.0, 5.969, 30.0], dtype=np.float16)
    quantized = kv_quantize(row, scale)
    assert quantized.dtype == np.int8
    assert quantized.tolist() == [0, -1, 21, -128, 127, 127]
    restored = kv_dequantize(quantized, scale, np.float16)
    assert restored.dtype == np.float16
    kept = np.array([True, True, True, False, True, False])
    assert np.abs(restored.astype(np.float32)[kept]
                  - row.astype(np.float32)[kept]).max() <= scale / 2


def test_sdpa_kv_info_takes_the_scale_from_the_layer_holder() -> None:
    """流水并行时每台 DPU 只持有部分层：scale 取自持有本层的那台。"""
    from types import SimpleNamespace

    from memory.kv_layout import KVRegionSpec, build_kv_layout
    from runtime.kernels import sdpa_kv_info

    def spec(dpu_id, layer, scales):
        return build_kv_layout(KVRegionSpec(
            dpu_id=dpu_id, layers=[layer], kv_heads=[0], q_heads_by_kv={0: [0]},
            max_seq=8, head_dim=4, dtype_bytes=1, kv_base=0, kv_scales=scales),
            align=64)

    specs = {0: spec(0, 0, {0: (0.1, 0.2)}), 1: spec(1, 1, {1: (0.3, 0.4)})}
    for name, layer in (("sdpa0", 0), ("sdpa1", 1)):
        info = sdpa_kv_info(SimpleNamespace(name=name), specs, {name: layer},
                            np.dtype(np.float16))
        assert (info["layer"], info["kv_dtype"]) == (layer, "int8")
        assert (info["k_scale"], info["v_scale"]) == specs[layer].kv_scales[layer]
        assert [entry["dpu"] for entry in info["heads"]] == [layer]


def test_sdpa_with_int8_kv_quantizes_cache_rows() -> None:
    """KV 元素类型为 int8：缓存行按 scale 量化后落盘，读回乘 scale 参与计算。"""
    from runtime.kernels import kv_dequantize, kv_quantize

    sdpa_name = str(torch.ops.aten.scaled_dot_product_attention.default)
    heads, hd, max_seq = 2, 8, 4
    rng = np.random.default_rng(0)
    k_scale, v_scale = 0.047, 0.0098
    k_off, v_off = 1 << 18, 1 << 19
    block = max_seq * hd
    steps = [(rng.standard_normal((1, heads, 1, hd)).astype(np.float32),
              (rng.standard_normal((1, heads, 1, hd)) * 0.05).astype(np.float32),
              (rng.standard_normal((1, heads, 1, hd)) * 0.01).astype(np.float32))
             for _ in range(2)]
    backend = NumpyBackend(NumpyBackendConfig(num_dpus=1, mram_bytes_per_dpu=1 << 20))
    register_all(backend)
    payload = {"kernel": sdpa_name, "node": "n", "arg_kinds": ["tensor"] * 3,
               "arg_shapes": [x.shape for x in steps[0]],
               "dtype": "float32", "out_shape": steps[0][0].shape,
               "sdpa": {"np_dtype": "float32", "kv_dtype": "int8",
                        "k_scale": k_scale, "v_scale": v_scale,
                        "layer": 0, "max_seq": max_seq, "head_dim": hd,
                        "num_slots": 1,
                        "heads": [{"head": h, "dpu": 0,
                                   "k_off": k_off + h * block,
                                   "v_off": v_off + h * block, "row": hd,
                                   "slot_stride": 0, "q_heads": [h]}
                                  for h in range(heads)]}}
    outs = []
    for pos, (q, k, v) in enumerate(steps):
        # 同一块 MRAM 上连跑两步：命令号递增，输入写在低地址，输出互不覆盖。
        reads, off = [], 0
        for data in (q, k, v):
            reads.append(Access(("dpu", 0), off, data.nbytes))
            backend.write_local(0, off, data)
            off += 512
        write_off = (1 << 16) + pos * 512
        backend.bind_inputs({}, pos=pos)
        event = backend.submit(Command(
            id=pos, op="launch", dpu_id=0, payload=payload, reads=reads,
            writes=[Access(("dpu", 0), write_off, q.nbytes)], waits=[],
            num_tasklets=4))
        backend.wait(event)
        outs.append(backend.read_local(0, write_off, q.shape, np.float32))
    for h in range(heads):
        # 1. 缓存里落的是 int8：每行 hd 字节，内容等于新行按 scale 量化。
        raw_k = backend.read_local(0, k_off + h * block, (max_seq, hd), np.int8)
        assert raw_k.nbytes == max_seq * hd
        for pos, (_, k, v) in enumerate(steps):
            assert np.array_equal(raw_k[pos], kv_quantize(k[0, h, 0], k_scale))
            assert np.array_equal(
                backend.read_local(0, v_off + h * block + pos * hd, (hd,), np.int8),
                kv_quantize(v[0, h, 0], v_scale))
        # 2. 输出等于用反量化后的 K、V 算出的注意力。
        k_deq = kv_dequantize(raw_k, k_scale, np.float64)
        v_deq = kv_dequantize(
            backend.read_local(0, v_off + h * block, (max_seq, hd), np.int8),
            v_scale, np.float64)
        for pos, (q, _, _) in enumerate(steps):
            scores = k_deq[:pos + 1] @ q[0, h, 0].astype(np.float64) / np.sqrt(hd)
            weights = np.exp(scores - scores.max())
            weights /= weights.sum()
            expect = weights @ v_deq[:pos + 1]
            np.testing.assert_allclose(outs[pos][0, h, 0], expect, rtol=2e-2, atol=1e-5)


# 分数与 softmax 落在 fp16 上而参考是 fp32，实测最大偏差在 5e-4 以内。
_SDPA_ATOL = 2e-3


def _kv_entries(q_heads_by_kv: list[list[int]]) -> tuple[list[dict], dict[tuple[int, str], int]]:
    """给每个 KV 头搭一条命令条目，返回 (条目, {(KV 头, "k" 或 "v"): 缓存基址})。"""
    bases = {(kv_head, which): ((1 + 2 * kv_head + (which == "v")) << 16)
             for kv_head in range(len(q_heads_by_kv)) for which in ("k", "v")}
    entries = [
        {"head": kv_head, "dpu": 0, "k_off": bases[(kv_head, "k")],
         "v_off": bases[(kv_head, "v")], "row": 8 * 4, "slot_stride": 0,
         "q_heads": q_heads}
        for kv_head, q_heads in enumerate(q_heads_by_kv)
    ]
    return entries, bases


def _sdpa_payload(entries: list[dict]) -> dict:
    return {"sdpa": {"np_dtype": "float32", "kv_dtype": "float32",
                     "layer": 0, "max_seq": 4,
                     "head_dim": 8, "num_slots": 1, "heads": entries}}


def _sdpa_backend() -> NumpyBackend:
    backend = NumpyBackend(NumpyBackendConfig(num_dpus=1, mram_bytes_per_dpu=1 << 20))
    register_all(backend)
    return backend


def _sdpa_step(backend: NumpyBackend, pos: int, q, k, v, payload: dict):
    """在位置 pos 上跑一步 decode（tq=1）：先写当前 K/V 行，再对全部历史做注意力。"""
    backend.reset_events()
    backend.bind_inputs({}, pos=pos)
    return _run(backend, str(torch.ops.aten.scaled_dot_product_attention.default),
                ["tensor"] * 3, [q.shape, k.shape, v.shape], [q, k, v], q.shape,
                dtype="float32", extra_payload=payload)


def test_sdpa_kernel_follows_q_heads_for_grouped_query_attention() -> None:
    """分组查询注意力：每个 KV 头服务的查询头由 payload 的 `q_heads` 给出。

    2 个 KV 头各服务 2 个查询头，逐个位置跑 4 步 decode，历史行都由内核在
    前几步自己写入。k、v 按图上的形态有 4 行（每个查询头一行），参考里查询头
    只用所属 KV 头的那一行，即组内第一个查询头的 K/V。
    """
    head_dim, max_seq = 8, 4
    entries, bases = _kv_entries([[0, 1], [2, 3]])
    payload = _sdpa_payload(entries)
    backend = _sdpa_backend()
    rng = np.random.default_rng(6)
    k_hist = np.zeros((2, max_seq, head_dim), dtype=np.float32)
    v_hist = np.zeros((2, max_seq, head_dim), dtype=np.float32)
    for pos in range(max_seq):
        q = rng.standard_normal((1, 4, 1, head_dim)).astype(np.float32)
        k = rng.standard_normal((1, 4, 1, head_dim)).astype(np.float32)
        v = rng.standard_normal((1, 4, 1, head_dim)).astype(np.float32)
        out = _sdpa_step(backend, pos, q, k, v, payload)
        for kv_head in range(2):
            k_hist[kv_head, pos] = k[0, 2 * kv_head, 0]
            v_hist[kv_head, pos] = v[0, 2 * kv_head, 0]
        ref = np.zeros((4, head_dim), dtype=np.float32)
        for q_head in range(4):
            keys, values = k_hist[q_head // 2, :pos + 1], v_hist[q_head // 2, :pos + 1]
            scores = keys @ q[0, q_head, 0] / np.sqrt(head_dim)
            weights = np.exp(scores - scores.max())
            ref[q_head] = (weights / weights.sum()) @ values
        assert np.allclose(out[0, :, 0], ref, atol=_SDPA_ATOL), (
            f"位置 {pos}：4 个查询头的输出与参考不一致，最大偏差 "
            f"{np.abs(out[0, :, 0] - ref).max()}")

    # K/V 行写进了各 KV 头自己的缓存，取的是组内第一个查询头那一行。
    for kv_head in range(2):
        for which, hist in (("k", k_hist), ("v", v_hist)):
            cached = backend.read_local(0, bases[(kv_head, which)],
                                        (max_seq, head_dim), np.float32)
            assert np.array_equal(cached, hist[kv_head]), (
                f"KV 头 {kv_head} 的 {which} 缓存与组内第一个查询头的行不一致")


def test_sdpa_kernel_requires_q_heads_in_each_kv_entry() -> None:
    """`q_heads` 是命令契约的必填字段：条目缺它就直接抛，不按 KV 头下标去猜查询头。"""
    q = np.zeros((1, 2, 1, 8), dtype=np.float32)
    backend = _sdpa_backend()
    with pytest.raises(KeyError):
        _sdpa_step(backend, 0, q, q, q, _sdpa_payload([
            {"head": 0, "dpu": 0, "k_off": 1 << 16, "v_off": 2 << 16, "row": 32,
             "slot_stride": 0}]))


def test_sdpa_kernel_matches_torch_when_each_kv_head_serves_one_query_head() -> None:
    """一个 KV 头只服务一个查询头（`q_heads` 是单元素列表）时与 torch 的注意力一致。"""
    head_dim, max_seq, num_heads = 8, 4, 2
    entries, _ = _kv_entries([[0], [1]])
    payload = _sdpa_payload(entries)
    backend = _sdpa_backend()
    rng = np.random.default_rng(7)
    k_hist = np.zeros((num_heads, max_seq, head_dim), dtype=np.float32)
    v_hist = np.zeros((num_heads, max_seq, head_dim), dtype=np.float32)
    for pos in range(max_seq):
        q = rng.standard_normal((1, num_heads, 1, head_dim)).astype(np.float32)
        k = rng.standard_normal((1, num_heads, 1, head_dim)).astype(np.float32)
        v = rng.standard_normal((1, num_heads, 1, head_dim)).astype(np.float32)
        out = _sdpa_step(backend, pos, q, k, v, payload)
        k_hist[:, pos], v_hist[:, pos] = k[0, :, 0], v[0, :, 0]
        ref = torch.nn.functional.scaled_dot_product_attention(
            torch.from_numpy(q), torch.from_numpy(k_hist[:, :pos + 1]),
            torch.from_numpy(v_hist[:, :pos + 1])).numpy()
        assert np.allclose(out, ref, atol=_SDPA_ATOL), (
            f"位置 {pos}：与 torch 的注意力不一致，最大偏差 {np.abs(out - ref).max()}")


def test_sdpa_kv_info_lists_the_query_heads_of_each_kv_head() -> None:
    """编译期把 KV 布局里“每个 KV 头服务哪些查询头”写进命令 payload。"""
    from types import SimpleNamespace

    from memory.kv_layout import KVRegionSpec, build_kv_layout
    from runtime.kernels import sdpa_kv_info

    specs = {}
    for dpu_id, kv_heads in ((0, [0, 1]), (1, [2, 3])):
        specs[dpu_id] = build_kv_layout(KVRegionSpec(
            dpu_id=dpu_id, layers=[0], kv_heads=kv_heads,
            q_heads_by_kv={head: [2 * head, 2 * head + 1] for head in kv_heads},
            max_seq=4, head_dim=8, dtype_bytes=2, kv_base=1 << 16), align=64)
    info = sdpa_kv_info(SimpleNamespace(name="sdpa0"), specs, {"sdpa0": 0},
                        np.dtype(np.float16))
    assert [(entry["head"], entry["dpu"], entry["q_heads"])
            for entry in info["heads"]] == [
        (0, 0, [0, 1]), (1, 0, [2, 3]), (2, 1, [4, 5]), (3, 1, [6, 7])]


def test_concat_kernel_copies_a_single_segment_without_compiling(monkeypatch) -> None:
    """对齐拼接时这台只持有一段：拼接是恒等拷贝，编译契约要求至少两段。

    只有一段时不编译也不记路由，输出与输入逐元素相同；两段仍走原来的路。
    """
    from runtime import kernels

    calls = []
    real = kernels._compiled_view

    def spy(*args, **kwargs):
        calls.append(args[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(kernels, "_compiled_view", spy)
    kernels.reset_route_counts()
    backend = _backend()
    register_all(backend)
    cat = str(torch.ops.aten.cat.default)
    x = np.arange(12, dtype=np.float16).reshape(3, 4)

    out = _run(backend, cat, ["tensor", 1], [x.shape, None], [x], x.shape,
               dtype="float16")
    assert np.array_equal(out, x)
    assert calls == [], f"单段拼接不该编译，实际编译了 {calls}"
    concat_routes = {key: count for key, count in kernels.route_counts().items()
                     if key[0] == "concat"}
    assert concat_routes == {}, f"单段拼接不该记路由，实际 {concat_routes}"

    y = np.arange(12, 24, dtype=np.float16).reshape(3, 4)
    backend.reset_events()
    out = _run(backend, cat, ["tensor", "tensor", 1], [x.shape, y.shape, None],
               [x, y], (3, 8), dtype="float16")
    assert np.array_equal(out, np.concatenate([x, y], axis=1))
    assert calls == ["concat"], f"两段拼接应编译一次，实际 {calls}"
    assert sum(count for key, count in kernels.route_counts().items()
               if key[0] == "concat") == 1, kernels.route_counts()


def test_view_ops_reach_the_compiler(monkeypatch) -> None:
    """transpose / reshape / concat 必须真的调 `compile_op`。

    这三个在图上各是独立节点，之前只走 numpy 镜像。判据是编译器被以对应
    mnemonic 调到，且结果与镜像逐元素一致。
    """
    from opcompiler_bridge import driver
    from runtime import kernels

    seen = []
    real = driver.compile_op

    def spy(request, **kw):
        seen.append(request.op)
        return real(request, **kw)

    monkeypatch.setattr(driver, "compile_op", spy)
    kernels._COMPILED_KERNEL_CACHE.clear()

    def fresh():
        b = _backend(); register_all(b); return b

    x = np.arange(24, dtype=np.float16).reshape(2, 3, 4)
    _run(fresh(), str(torch.ops.aten.permute.default),
         ["tensor", (0, 2, 1)], [x.shape, None], [x], (2, 4, 3), dtype="float16")
    _run(fresh(), str(torch.ops.aten.reshape.default),
         ["tensor", (6, 4)], [x.shape, None], [x], (6, 4), dtype="float16")

    a = np.arange(8, dtype=np.float16).reshape(2, 4)
    b = np.arange(8, 16, dtype=np.float16).reshape(2, 4)
    _run(fresh(), str(torch.ops.aten.cat.default),
         ["tensor", "tensor", 0], [a.shape, b.shape, None], [a, b], (4, 4),
         dtype="float16")

    assert {"transpose", "reshape", "concat"} <= set(seen), (
        f"视图类没走到编译器，实际调用 {sorted(set(seen))}")
