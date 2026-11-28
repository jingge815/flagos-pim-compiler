"""提供 DPU 白名单算子的 NumPy 镜像内核和已编译内核调用。"""

from __future__ import annotations

import ctypes
import glob
import os
import threading
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from contracts.op_semantics import (
    GATHER_ROWS_KERNEL, RMS_NORM_KERNEL, SCATTER_ADD_KERNEL)
from memory.kv_layout import prefill_mask
from runtime import kernels_pim


@dataclass(frozen=True)
class _OpContext:
    """一次算子编译的硬件、切分与排布上下文。"""

    hardware: object
    shard: object | None = None
    # 结果分片的排布（`TensorShardDetail.elem_strides`）。切分与排布同源，
    # 但排布在单 DPU 上也有内容，所以不跟 `shard` 合用「None = 不下发」。
    elem_strides: tuple[int, ...] = ()
    mram_offset: int = 0
    align_bytes: int = 0


def _default_context() -> _OpContext:
    """没有命令上下文时用的默认硬件与单 DPU 切分。"""
    from contracts.op_contract import DEFAULT_HARDWARE_CONFIG

    return _OpContext(hardware=DEFAULT_HARDWARE_CONFIG)


DEFAULT_OPS_CONTEXT = _default_context()


def _ctx_of(cmd) -> _OpContext:
    """命令上的硬件配置与跨 DPU 切分决策。

    payload 里没有 `hardware`（手搓的最小命令、测试夹具）时退回默认硬件 ——
    与这些调用点在改动前一律用 `DEFAULT_HARDWARE_CONFIG` 的行为一致。
    没有 `shard` 就是单 DPU，下发的文本与改动前逐字节相同。
    """
    from contracts.op_contract import DpuShard, PIMHardwareConfig

    raw_hw = cmd.payload.get("hardware")
    raw_shard = cmd.payload.get("shard")
    return _OpContext(
        hardware=(DEFAULT_OPS_CONTEXT.hardware if raw_hw is None
                  else PIMHardwareConfig.from_payload(raw_hw)),
        # `from_payload` 兼容两元素的旧形态（按 shard 读），所以编译期产的旧蓝图
        # 在新运行时上照旧能跑。
        shard=None if raw_shard is None else DpuShard.from_payload(raw_shard),
        # 旧蓝图没有这一项，退回行主序 —— 与改动前一致。
        elem_strides=tuple(cmd.payload.get("elem_strides") or ()),
        mram_offset=int(cmd.payload.get("mram_offset") or 0),
        align_bytes=int(cmd.payload.get("align_bytes") or 0),
    )


def _limit_blas_threads(n: int = 1) -> bool:
    """将 OpenBLAS 线程数设为 ``n``；未找到库时返回 ``False``。"""
    try:
        numpy_libs_dir = os.path.join(os.path.dirname(np.__file__), "..", "numpy.libs")
        candidates = glob.glob(os.path.join(numpy_libs_dir, "*openblas*"))
        if not candidates:
            return False
        lib = ctypes.CDLL(candidates[0])
        for name in ("scipy_openblas_set_num_threads64_", "openblas_set_num_threads64_",
                     "openblas_set_num_threads"):
            fn = getattr(lib, name, None)
            if fn is not None:
                fn(n)
                return True
        return False
    except OSError:
        return False


_limit_blas_threads(1)

# 配置 PyTorch 的 MKL 线程数。
torch.set_num_threads(1)


def _read_tensor_args(hal, dpu_id: int, cmd, *, trunc_rows: int | None = None,
                      trunc_positions: tuple[int, ...] = ()) -> list:
    """按 `arg_kinds`/`arg_shapes`/`arg_dtypes` 还原成完整调用参数列表。

    输入 dtype 逐参取 `arg_dtypes`，**不能**用 payload 的 `dtype`（那是输出
    的）：`to.dtype` 的 f16→f32 会按 f32 去读 f16 缓冲，整块读成垃圾。
    老 payload 没有这个键时退回输出 dtype，行为不变。`trunc_positions`
    点名的实参在 `trunc_rows` 小于声明首维时按它截断——专家链命令的
    行携带实参只读 k_e 行，包络尾部不进内核。
    """
    dtypes = cmd.payload.get("arg_dtypes")
    default_dtype = np.dtype(cmd.payload["dtype"])
    args = []
    read_i = 0
    for index, (kind, shape) in enumerate(
            zip(cmd.payload["arg_kinds"], cmd.payload["arg_shapes"])):
        if kind == "tensor":
            access = cmd.reads[read_i]
            name = dtypes[index] if dtypes else None
            dtype = np.dtype(name) if name else default_dtype
            shape_t = tuple(shape)
            if (trunc_rows is not None and index in trunc_positions
                    and shape_t and shape_t[0] > trunc_rows):
                shape_t = (trunc_rows,) + shape_t[1:]
            args.append(hal.read_local(dpu_id, access.offset, shape_t, dtype))
            read_i += 1
        else:
            args.append(kind)
    return args


def _write_result(hal, dpu_id: int, cmd, result: np.ndarray) -> None:
    dtype = np.dtype(cmd.payload["dtype"])
    hal.write_local(dpu_id, cmd.writes[0].offset, np.ascontiguousarray(result, dtype=dtype))


# 折进 linear 的尾部激活，种类与 contracts.fusion_contract.LINEAR_TAIL_ACTIVATIONS 一致。
_LINEAR_TAIL = {
    "silu": lambda y: y / (1.0 + np.exp(-y)),
    "relu": lambda y: np.maximum(y, 0.0),
    "sigmoid": lambda y: 1.0 / (1.0 + np.exp(-y)),
}


def linear_kernel(hal, dpu_id: int, cmd) -> None:
    """计算 ``aten.linear(x, w[, bias])``，再应用可选的尾部激活。

    专家链命令（payload 带 gate/expert）只算 k_e 行：激活按有效行数截断
    读入，结果也只写 k_e 行；下游链节点同样按 k_e 消费，包络尾部无人读。
    """
    args = _read_tensor_args(hal, dpu_id, cmd,
                             trunc_rows=_valid_rows_of(hal, cmd),
                             trunc_positions=(0,))
    x, w = args[0], args[1]
    y = x.astype(np.float32) @ w.astype(np.float32).T
    if len(args) > 2:
        y = y + args[2].astype(np.float32)
    activation = cmd.payload.get("activation")
    if activation is not None:
        y = _LINEAR_TAIL[activation](y)
    _write_result(hal, dpu_id, cmd, y)


def tasklet_linear_kernel(hal, dpu_id: int, cmd) -> None:
    """按行将线性计算分给各 tasklet，并记录读写区间。

    与镜像 linear 同契约：专家链命令的 m 取运行期有效行数 k_e，tasklet
    分片与 access 记录都只覆盖有效行。
    """
    args = _read_tensor_args(hal, dpu_id, cmd,
                             trunc_rows=_valid_rows_of(hal, cmd),
                             trunc_positions=(0,))
    x, w = args[0], args[1]
    num_tasklets = cmd.num_tasklets
    m = x.shape[0]
    rows_per_tasklet = -(-m // num_tasklets)  # 向上取整

    dtype = np.dtype(cmd.payload["dtype"])
    out_access = cmd.writes[0]
    x_access = cmd.reads[0]
    k = x.shape[1]
    row_bytes_x = k * dtype.itemsize
    row_bytes_out = w.shape[0] * dtype.itemsize

    for tid in range(num_tasklets):
        row_start = tid * rows_per_tasklet
        row_end = min(row_start + rows_per_tasklet, m)
        if row_start >= row_end:
            continue
        hal.record_access(tid, "mram", x_access.offset + row_start * row_bytes_x,
                           (row_end - row_start) * row_bytes_x, is_write=False)
        y_slice = x[row_start:row_end].astype(np.float32) @ w.astype(np.float32).T
        if len(args) > 2:
            y_slice = y_slice + args[2].astype(np.float32)
        activation = cmd.payload.get("activation")
        if activation is not None:
            y_slice = _LINEAR_TAIL[activation](y_slice)
        hal.record_access(tid, "mram", out_access.offset + row_start * row_bytes_out,
                           (row_end - row_start) * row_bytes_out, is_write=True)
        hal.write_local(dpu_id, out_access.offset + row_start * row_bytes_out,
                         np.ascontiguousarray(y_slice, dtype=dtype))
    hal.barrier()


# 已加载编译内核的缓存。
_COMPILED_KERNEL_CACHE: dict[tuple, object] = {}

# 保护编译缓存的互斥锁。
_COMPILE_LOCK = threading.Lock()

# 每个算子走编译内核还是退回镜像的次数。键是 (算子名, "hit" 或 "fallback")。
_KERNEL_ROUTE: dict[tuple[str, str], int] = {}


def _float_dtype_name(dtype) -> str | None:
    """浮点 dtype 的契约名。`x.dtype` 是 `dtype` 对象，与 `np.float32` 不相等，
    所以按 kind 判断，不拿它当字典键。"""
    dt = np.dtype(dtype)
    if dt.kind != "f":
        return None
    return {2: "float16", 4: "float32"}.get(dt.itemsize)


def record_route(op: str, route: str) -> None:
    """记一次路由。hit 是调用编译内核前，fallback 是调用镜像前。"""
    key = (op, route)
    _KERNEL_ROUTE[key] = _KERNEL_ROUTE.get(key, 0) + 1


def route_counts() -> dict[tuple[str, str], int]:
    """返回到目前为止的路由计数，调用方不要改这份拷贝。"""
    return dict(_KERNEL_ROUTE)


def reset_route_counts() -> None:
    """清空路由计数，测试在每次运行前调用。"""
    _KERNEL_ROUTE.clear()


def _compiled_linear_supports(arg_shapes, dtype: str = "float32") -> bool:
    """判断线性算子是否可由已编译内核处理。

    形状不再是拒绝理由：三个维度都按分块遍历，最后一块由掩码处理。
    K 的下限是 Triton `tl.dot` 的硬约束，低于它编译器直接报错。
    """
    from contracts.op_contract import flatten_leading_dims

    if dtype not in ("float16", "float32"):
        return False
    _m, k = flatten_leading_dims(arg_shapes[0])
    return k >= 16


def compiled_linear_kernel(hal, dpu_id: int, cmd) -> None:
    """运行已编译的线性内核；不支持的形状改用 NumPy 内核。"""
    arg_shapes = tuple(tuple(s) for s in cmd.payload["arg_shapes"])
    dtype = str(cmd.payload["dtype"])
    # 编译内核只出 `x @ w`，带偏置的线性算子没有对应的模板，退回镜像。
    if len(arg_shapes) != 2 or not _compiled_linear_supports(arg_shapes, dtype):
        record_route("linear", "fallback")
        linear_kernel(hal, dpu_id, cmd)
        return
    # 编译内核 ABI 只有包络指针、按整块行数跑：部分命中的专家链命令退回
    # 镜像按 k_e 截断；全命中（k_e==M）与非专家命令仍走编译内核。
    valid = _valid_rows_of(hal, cmd)
    if valid is not None and valid < arg_shapes[0][0]:
        record_route("linear", "fallback")
        linear_kernel(hal, dpu_id, cmd)
        return
    record_route("linear", "hit")

    from contracts.op_contract import OpCompileRequest, PIMHardwareConfig
    from opcompiler_bridge.driver import compile_op, load_kernel

    hardware = PIMHardwareConfig.from_payload(cmd.payload["hardware"])
    if cmd.num_tasklets != hardware.num_tasklets:
        raise ValueError(
            f"cmd.num_tasklets ({cmd.num_tasklets}) must match hardware.num_tasklets ({hardware.num_tasklets})"
        )
    num_tasklets = hardware.num_tasklets
    # 键包含数据类型、tasklet 数和硬件配置；activation 变了要重编。
    ctx = _ctx_of(cmd)
    key = (ctx, "linear", arg_shapes, dtype, cmd.payload.get("activation"),
           tuple(hardware.to_payload().items()))
    fn = _COMPILED_KERNEL_CACHE.get(key)
    if fn is None:
        # 锁内检查编译缓存。
        with _COMPILE_LOCK:
            fn = _COMPILED_KERNEL_CACHE.get(key)
            if fn is None:
                result = compile_op(
                    OpCompileRequest(
                        op="linear", arg_shapes=list(arg_shapes), hardware=hardware,
                        dtype=dtype, num_tasklets=num_tasklets, shard=ctx.shard,
                        elem_strides=ctx.elem_strides,
                        mram_offset=ctx.mram_offset, align_bytes=ctx.align_bytes,
                        activation=cmd.payload.get("activation"),
                    )
                )
                fn = load_kernel(result)
                _COMPILED_KERNEL_CACHE[key] = fn

    x_access, w_access = cmd.reads
    (out_access,) = cmd.writes
    base = hal.raw_mram_ptr(dpu_id)
    fn(
        ctypes.c_void_p(base + x_access.offset),
        ctypes.c_void_p(base + w_access.offset),
        ctypes.c_void_p(base + out_access.offset),
    )


def _compiled_eltwise(kind: str, shape: tuple[int, ...], *,
                      dtype: str = "float16", ctx: _OpContext | None = None):
    """按形状编一个逐元素算子（带缓存）；工具链不在位时返回 None。

    只回退工具链缺失。编译器自己报的错往上抛——静默回退镜像会让
    「编译内核与镜像一致」这条判据在编译失败时也通过。
    fp16 与 fp32 各有一种内核形态，缓存键带上类型，两种不能混用。
    """
    key = (ctx, "eltwise", kind, shape, dtype)
    if key in _COMPILED_KERNEL_CACHE:
        return _COMPILED_KERNEL_CACHE[key]

    from contracts.op_contract import DEFAULT_HARDWARE_CONFIG, OpCompileRequest
    from opcompiler_bridge.driver import (
        ToolchainUnavailable, compile_op, load_kernel)

    try:
        result = compile_op(OpCompileRequest(
            op="eltwise", arg_shapes=[shape, shape],
            hardware=(ctx or DEFAULT_OPS_CONTEXT).hardware, dtype=dtype, kind=kind,
            shard=(ctx or DEFAULT_OPS_CONTEXT).shard,
            elem_strides=(ctx or DEFAULT_OPS_CONTEXT).elem_strides,
            mram_offset=(ctx or DEFAULT_OPS_CONTEXT).mram_offset,
            align_bytes=(ctx or DEFAULT_OPS_CONTEXT).align_bytes,
        ))
    except ToolchainUnavailable:
        _COMPILED_KERNEL_CACHE[key] = None
        return None
    fn = load_kernel(result)
    _COMPILED_KERNEL_CACHE[key] = fn
    return fn


def _align_broadcast(x, y, out_shape: tuple[int, ...], dtype):
    """把两个操作数展开成输出契约的形状与类型。

    编译内核只收同形输入，广播要在进编译前做完。标量铺成整块常数。
    """
    np_dtype = np.dtype(dtype)
    def expand(value):
        if isinstance(value, np.ndarray):
            return np.ascontiguousarray(
                np.broadcast_to(value.astype(np_dtype), out_shape))
        return np.full(out_shape, value, dtype=np_dtype)
    return expand(x), expand(y)


def _eltwise(kind: str, numpy_op):
    """逐元素二元算子：先广播到输出形状，再按输出类型走编译内核。

    编译内核只覆盖两槽同形（`driver.py` 的契约），所以广播在进内核前展开。
    类型取命令 payload 的 `dtype`，那是输出契约，两侧类型不同时不能降到
    第一槽的精度。专家链命令按 k_e 截断行携带操作数并走镜像分支——编译
    内核按包络整块处理会把补尾行当真实工作；结果写截断后的自然形状。
    """
    def kernel(hal, dpu_id: int, cmd) -> None:
        valid = _valid_rows_of(hal, cmd)
        args = _read_tensor_args(hal, dpu_id, cmd, trunc_rows=valid,
                                 trunc_positions=_eltwise_row_args(cmd))
        x, y = args[0], args[1]
        out_shape = tuple(int(d) for d in cmd.payload["out_shape"])
        dtype = str(cmd.payload["dtype"])
        truncated = valid is not None and out_shape and out_shape[0] > valid
        ctx = _ctx_of(cmd)
        if not truncated and dtype in ("float16", "float32"):
            left, right = _align_broadcast(x, y, out_shape, dtype)
            fn = _compiled_eltwise(kind, out_shape, dtype=dtype, ctx=ctx)
            if fn is not None:
                record_route("eltwise", "hit")
                out = np.zeros(out_shape, dtype=dtype)
                fn(left.ctypes.data_as(ctypes.c_void_p),
                   right.ctypes.data_as(ctypes.c_void_p),
                   out.ctypes.data_as(ctypes.c_void_p))
                _write_result(hal, dpu_id, cmd, out)
                return
        record_route("eltwise", "fallback")
        y_value = y.astype(np.float32) if isinstance(y, np.ndarray) else y
        x_value = x.astype(np.float32) if isinstance(x, np.ndarray) else x
        # 两个操作数都可能是标量（部分和在这台不存在时按 0 传），结果铺满输出形状。
        result = numpy_op(x_value, y_value)
        _write_result(hal, dpu_id, cmd,
                      result if truncated
                      else np.broadcast_to(result, out_shape))

    return kernel


def add_kernel(hal, dpu_id: int, cmd) -> None:
    """计算逐元素加法。"""
    _eltwise("add", lambda x, y: x + y)(hal, dpu_id, cmd)


def mul_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten.mul.Tensor(x, y_or_scalar)`：逐元素乘。"""
    _eltwise("mul", lambda x, y: x * y)(hal, dpu_id, cmd)


def tanh_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten.tanh(x)`：逐元素 tanh。"""
    (x,) = _read_tensor_args(hal, dpu_id, cmd,
                             trunc_rows=_valid_rows_of(hal, cmd),
                             trunc_positions=(0,))
    _write_result(hal, dpu_id, cmd, np.tanh(x.astype(np.float32)))


def sub_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten.sub.Tensor(x, y_or_scalar)`：逐元素减。"""
    _eltwise("sub", lambda x, y: x - y)(hal, dpu_id, cmd)


def div_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten.div.Tensor(x, y_or_scalar)`：逐元素除。"""
    args = _read_tensor_args(hal, dpu_id, cmd)
    x = args[0].astype(np.float32)
    y = args[1].astype(np.float32) if isinstance(args[1], np.ndarray) else args[1]
    _write_result(hal, dpu_id, cmd, x / y)


def neg_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten.neg`：`0 - x`，走 `pim.eltwise` 的减法。

    取负没有单独的编译种类，但减法在覆盖范围内。RoPE 的 rotate_half
    对每一层的后半段都做一次取负，记成退回会让计数判据失败。
    """
    (x,) = _read_tensor_args(hal, dpu_id, cmd)
    dtype = _float_dtype_name(x.dtype)
    if dtype is not None:
        shape = tuple(int(d) for d in x.shape)
        fn = _compiled_eltwise("sub", shape, dtype=dtype, ctx=_ctx_of(cmd))
        if fn is not None:
            record_route("eltwise", "hit")
            src = np.ascontiguousarray(x, dtype=dtype)
            zero = np.zeros(shape, dtype=dtype)
            out = np.zeros(shape, dtype=dtype)
            fn(zero.ctypes.data_as(ctypes.c_void_p),
               src.ctypes.data_as(ctypes.c_void_p),
               out.ctypes.data_as(ctypes.c_void_p))
            _write_result(hal, dpu_id, cmd, out)
            return
    record_route("neg", "fallback")
    _write_result(hal, dpu_id, cmd, np.negative(x.astype(np.float32)))


def _unary(fn, op: str):
    """把一个 numpy 一元函数包成内核，并记一次退回。

    运算一律在 fp32 里做，存储 dtype 由 `_write_result` 按 payload 决定——与
    `linear_kernel` 同口径，也是硬件的口径（fp16 存、fp32 算）。这些算子没有
    编译形态，退回计数是唯一能看见它们在主机上算的地方。
    """

    def kernel(hal, dpu_id: int, cmd) -> None:
        record_route(op, "fallback")
        (x,) = _read_tensor_args(hal, dpu_id, cmd,
                                 trunc_rows=_valid_rows_of(hal, cmd),
                                 trunc_positions=(0,))
        _write_result(hal, dpu_id, cmd, fn(x.astype(np.float32)))

    return kernel


def pow_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten.pow.Tensor_Scalar(x, exponent)`：逐元素幂。

    指数是标量（`_read_tensor_args` 会把非张量实参原样带回来）。指数为 2 时
    就是自己乘自己，走 `pim.eltwise` 的乘；其它指数没有对应的编译形态。
    隐藏状态到几百时单个平方超过 fp16 上限，平方在 fp32 上做完再按输出类型存。
    """
    x, exponent = _read_tensor_args(hal, dpu_id, cmd)
    if exponent == 2 and _float_dtype_name(x.dtype) is not None:
        shape = tuple(int(d) for d in x.shape)
        fn = _compiled_eltwise("mul", shape, dtype="float32", ctx=_ctx_of(cmd))
        if fn is not None:
            record_route("eltwise", "hit")
            src = np.ascontiguousarray(x, dtype=np.float32)
            out = np.zeros(shape, dtype=np.float32)
            fn(src.ctypes.data_as(ctypes.c_void_p),
               src.ctypes.data_as(ctypes.c_void_p),
               out.ctypes.data_as(ctypes.c_void_p))
            _write_result(hal, dpu_id, cmd, out)
            return
    record_route("pow", "fallback")
    _write_result(hal, dpu_id, cmd, np.power(x.astype(np.float32), exponent))


def mean_dim_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten.mean.dim(x, dim, keepdim)`：沿给定维求均值。

    切分规则（`spec_prop._rule_reduce_last`）只放行沿最后一维、keepdim=True 的
    形态，所以这里拿到的 `dim` 必然是最后一维；仍按实参算而不是写死 -1，免得
    规则将来放宽了这里悄悄算错。4096 宽的平方和超过 fp16 上限，求和在 fp32 上
    做完再按输出类型存，其余类型退回 numpy。
    """
    args = _read_tensor_args(hal, dpu_id, cmd)
    x = args[0]
    dim = args[1] if len(args) > 1 else -1
    keepdim = bool(args[2]) if len(args) > 2 else False
    axis = tuple(dim) if isinstance(dim, (list, tuple)) else dim
    single = axis[0] if isinstance(axis, tuple) and len(axis) == 1 else axis
    if isinstance(single, int) and _float_dtype_name(x.dtype) is not None:
        fn = _compiled_reduce(tuple(int(d) for d in x.shape), single,
                              dtype="float32", ctx=_ctx_of(cmd))
        if fn is not None:
            record_route("reduce", "hit")
            reduced = single if single >= 0 else x.ndim + single
            out_shape = tuple(1 if i == reduced else d
                              for i, d in enumerate(x.shape))
            src = np.ascontiguousarray(x, dtype=np.float32)
            out = np.zeros(out_shape, dtype=np.float32)
            scale = np.array([1.0 / x.shape[reduced]], dtype=np.float32)
            fn(src.ctypes.data_as(ctypes.c_void_p),
               scale.ctypes.data_as(ctypes.c_void_p),
               out.ctypes.data_as(ctypes.c_void_p))
            if not keepdim:
                out = np.squeeze(out, axis=reduced)
            _write_result(hal, dpu_id, cmd, out)
            return
    record_route("reduce", "fallback")
    _write_result(hal, dpu_id, cmd,
                  np.mean(x.astype(np.float32), axis=axis, keepdims=keepdim))


def rsqrt_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten.rsqrt`：走 `pim.lut` 的 rsqrt，镜像兜底。

    RMSNorm 的倒数平方根在 fp32 上算，fp16 与 fp32 都要能编，降到另一种
    精度再求会丢掉尾数。
    """
    (x,) = _read_tensor_args(hal, dpu_id, cmd)
    dtype = _float_dtype_name(x.dtype)
    if dtype is not None:
        fn = _compiled_lut(tuple(int(d) for d in x.shape), "rsqrt",
                           dtype=dtype, ctx=_ctx_of(cmd))
        if fn is not None:
            record_route("lut", "hit")
            src = np.ascontiguousarray(x, dtype=dtype)
            out = np.zeros(src.shape, dtype=dtype)
            fn(src.ctypes.data_as(ctypes.c_void_p),
               out.ctypes.data_as(ctypes.c_void_p))
            _write_result(hal, dpu_id, cmd, out)
            return
    record_route("rsqrt", "fallback")
    _write_result(hal, dpu_id, cmd, 1.0 / np.sqrt(x.astype(np.float32)))


def _silu(x: np.ndarray, *, ctx: _OpContext | None = None) -> np.ndarray:
    """silu 走 `pim.lut`，求值用闭式 `x/(1+exp(-x))`。

    编译内核与 numpy 镜像同一条公式，也是 torch 的公式。31 段弦线表在
    32 层里累积后，logits 与 torch 差到 1 以上。
    """
    array = np.ascontiguousarray(x, dtype=np.float16)
    fn = _compiled_lut(tuple(array.shape), "silu", ctx=ctx)
    if fn is None:
        record_route("lut", "fallback")
        return kernels_pim._apply_activation(array, "silu")
    record_route("lut", "hit")
    out = np.zeros(array.shape, dtype=np.float16)
    fn(array.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p))
    return out


def _compiled_reduce(shape: tuple[int, ...], axis: int, *,
                     dtype: str = "float16", ctx: _OpContext | None = None):
    """按形状编一个沿单轴求均值的 `pim.reduce`；工具链不在位时返回 None。

    RMSNorm 的均方在 fp32 上算，所以类型要跟着输入走。两种类型各有一份内核，
    缓存键带上类型，fp16 与 fp32 不能混用。
    """
    key = (ctx, "reduce", shape, axis, dtype)
    if key in _COMPILED_KERNEL_CACHE:
        return _COMPILED_KERNEL_CACHE[key]

    from contracts.op_contract import OpCompileRequest
    from opcompiler_bridge.driver import (
        ToolchainUnavailable, compile_op, load_kernel)

    try:
        result = compile_op(OpCompileRequest(
            op="reduce", arg_shapes=[shape], group_size=axis,
            hardware=(ctx or DEFAULT_OPS_CONTEXT).hardware, dtype=dtype,
            shard=(ctx or DEFAULT_OPS_CONTEXT).shard,
            elem_strides=(ctx or DEFAULT_OPS_CONTEXT).elem_strides,
            mram_offset=(ctx or DEFAULT_OPS_CONTEXT).mram_offset,
            align_bytes=(ctx or DEFAULT_OPS_CONTEXT).align_bytes,
        ))
    except ToolchainUnavailable:
        _COMPILED_KERNEL_CACHE[key] = None
        return None
    fn = load_kernel(result)
    _COMPILED_KERNEL_CACHE[key] = fn
    return fn


def _compiled_lut(shape: tuple[int, ...], kind: str, *,
                  dtype: str = "float16", ctx: _OpContext | None = None):
    """按形状编一个 `pim.lut` 查表激活；工具链不在位时返回 None。

    RMSNorm 的 rsqrt 在 fp32 上算，类型跟着输入走。缓存键带上类型，两种
    内核形态不能混用。
    """
    key = (ctx, "lut", shape, kind, dtype)
    if key in _COMPILED_KERNEL_CACHE:
        return _COMPILED_KERNEL_CACHE[key]

    from contracts.op_contract import DEFAULT_HARDWARE_CONFIG, OpCompileRequest
    from opcompiler_bridge.driver import (
        ToolchainUnavailable, compile_op, load_kernel)

    try:
        result = compile_op(OpCompileRequest(
            op="lut", arg_shapes=[shape],
            hardware=(ctx or DEFAULT_OPS_CONTEXT).hardware, dtype=dtype,
            activation=kind,
            shard=(ctx or DEFAULT_OPS_CONTEXT).shard,
            elem_strides=(ctx or DEFAULT_OPS_CONTEXT).elem_strides,
            mram_offset=(ctx or DEFAULT_OPS_CONTEXT).mram_offset,
            align_bytes=(ctx or DEFAULT_OPS_CONTEXT).align_bytes,
        ))
    except ToolchainUnavailable:
        _COMPILED_KERNEL_CACHE[key] = None
        return None
    fn = load_kernel(result)
    _COMPILED_KERNEL_CACHE[key] = fn
    return fn


def silu_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten.silu` 的 DPU 内核：走 `pim.lut`，闭式求值。

    专家链命令按 k_e 截断行携带实参；部分命中退镜像（与编译 linear
    同契约）——编译缓存键只认包络形状，k_e 进键会让不同命中行数
    各编一份 LUT。
    """
    valid = _valid_rows_of(hal, cmd)
    (x,) = _read_tensor_args(hal, dpu_id, cmd, trunc_rows=valid,
                             trunc_positions=(0,))
    if valid is not None and int(cmd.payload["arg_shapes"][0][0]) > valid:
        record_route("lut", "fallback")
        _write_result(hal, dpu_id, cmd,
                      kernels_pim._apply_activation(x, "silu"))
        return
    _write_result(hal, dpu_id, cmd, _silu(x, ctx=_ctx_of(cmd)))


def rmsnorm_kernel(hal, dpu_id: int, cmd) -> None:
    """RMSNorm 融合命令：一条命令算完 `pow/mean/加 ε/rsqrt/乘/乘缩放`。

    ε 由执行计划从图上读出来放进 payload，不在这里发明默认值。
    """
    x, gamma = _read_tensor_args(hal, dpu_id, cmd)
    _write_result(hal, dpu_id, cmd, _normalize(
        x, gamma, epsilon=float(cmd.payload["epsilon"])))


def _normalize(x: np.ndarray, gamma: np.ndarray, *, epsilon: float = 1e-5) -> np.ndarray:
    """按图上的顺序算：f32 归一化 → 落 f16 → 用 f16 的缩放乘。

    中间结果必须先落到 f16 再乘缩放，位置正是图上那个 `to` 节点。在 f32 里
    乘完再落盘会少一次取整，解码 token 会跟着变（实测 4 条请求里第 3 条分叉）。
    """
    x32 = x.astype(np.float32)
    mean_sq = np.mean(x32 * x32, axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(mean_sq + np.float32(epsilon))
    return (x32 * inv).astype(np.float16) * gamma.astype(np.float16)


def rope_kernel(hal, dpu_id: int, cmd) -> None:
    """RoPE：走 `pim.rope` 三相链，不再拆成 neg/mul/add。"""
    x, cos, sin = _read_tensor_args(hal, dpu_id, cmd)
    _write_result(hal, dpu_id, cmd, _rope(x, cos, sin, ctx=_ctx_of(cmd)))


def _rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray, *, ctx: _OpContext | None = None) -> np.ndarray:
    array = np.ascontiguousarray(x, dtype=np.float16)
    c = np.ascontiguousarray(cos, dtype=np.float16)
    s = np.ascontiguousarray(sin, dtype=np.float16)
    fn = _compiled_rope(tuple(array.shape), ctx=ctx)
    if fn is None:
        record_route("rope", "fallback")
        return kernels_pim.rope(array, c, s)
    record_route("rope", "hit")
    out = np.zeros(array.shape, dtype=np.float16)
    fn(array.ctypes.data_as(ctypes.c_void_p),
       c.ctypes.data_as(ctypes.c_void_p),
       s.ctypes.data_as(ctypes.c_void_p),
       out.ctypes.data_as(ctypes.c_void_p))
    return out


def _compiled_rope(shape: tuple[int, ...], *, ctx: _OpContext | None = None):
    """按形状编一个 `pim.rope`；工具链不在位时返回 None。"""
    key = (ctx, "rope", shape)
    if key in _COMPILED_KERNEL_CACHE:
        return _COMPILED_KERNEL_CACHE[key]

    from contracts.op_contract import DEFAULT_HARDWARE_CONFIG, OpCompileRequest
    from opcompiler_bridge.driver import (
        ToolchainUnavailable, compile_op, load_kernel)

    try:
        result = compile_op(OpCompileRequest(
            op="rope", arg_shapes=[shape, shape, shape],
            hardware=(ctx or DEFAULT_OPS_CONTEXT).hardware, dtype="float16",
            shard=(ctx or DEFAULT_OPS_CONTEXT).shard,
            elem_strides=(ctx or DEFAULT_OPS_CONTEXT).elem_strides,
            mram_offset=(ctx or DEFAULT_OPS_CONTEXT).mram_offset,
            align_bytes=(ctx or DEFAULT_OPS_CONTEXT).align_bytes,
        ))
    except ToolchainUnavailable:
        _COMPILED_KERNEL_CACHE[key] = None
        return None
    fn = load_kernel(result)
    _COMPILED_KERNEL_CACHE[key] = fn
    return fn


def _mirror(fn: Callable) -> Callable:
    """把一个 numpy 镜像（吃张量实参、吐张量）包成 HAL 内核。

    与 `_unary` 同口径：实参由 `_read_tensor_args` 按 `arg_kinds`/`arg_shapes`
    还原，结果按 payload 的 dtype 写回。非张量实参（轴号、形状、dim）原样传进去。
    """
    def kernel(hal, dpu_id: int, cmd) -> None:
        _write_result(hal, dpu_id, cmd, fn(*_read_tensor_args(hal, dpu_id, cmd)))

    return kernel


def softmax_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten._softmax` 的 DPU 内核：走算子编译器的 `pim.softmax` 五相链。

    **不是 `np.exp`**。设备侧的 softmax 是"求最大值 → 查表取指数 → 求和 →
    查表取倒数 → 逐元素乘"五相，指数是 288 B 表上插值出来的，本来就不是
    `expf`。在主机上现算等于把这个误差凭空抹掉，而对拍器比的就是这个误差。
    """
    (x,) = _read_tensor_args(hal, dpu_id, cmd)
    _write_result(hal, dpu_id, cmd, softmax(x, ctx=_ctx_of(cmd)))


def softmax(x: np.ndarray, *, ctx: _OpContext | None = None) -> np.ndarray:
    """对一个张量沿最后一维做 softmax：编译内核优先，镜像兜底。

    `pim.softmax` 只沿最后一维归约（相位链把轴写死在展开里），所以这里也只
    认最后一维；调用方给错轴会拿到一个形状对、语义错的结果，所以把轴写进函数
    名而不是参数。

    回退的是 `runtime.kernels_pim.softmax`——同一个算子的 numpy 镜像，仍然不是
    主机上现算。
    """
    array = np.ascontiguousarray(x, dtype=_SOFTMAX_DTYPE)
    cols = int(array.shape[-1])
    rows = int(array.size // cols)
    fn = _compiled_softmax(rows, cols, ctx=ctx)
    if fn is None:
        record_route("softmax", "fallback")
        return kernels_pim.softmax(x)
    record_route("softmax", "hit")
    source = array.reshape(rows, cols)
    out = np.zeros((rows, cols), dtype=_SOFTMAX_DTYPE)
    fn(source.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p))
    return out.reshape(array.shape)


# softmax 的存储类型。相位链按 fp16 落盘（`phase_data.py` 的每个相位都截回
# fp16），编译内核也只认这一种。
_SOFTMAX_DTYPE = np.float16


def _compiled_softmax(rows: int, cols: int, *, ctx: _OpContext | None = None):
    """按 `[rows, cols]` 编一个 softmax（带缓存）；工具链不在位时返回 None。

    **只回退工具链缺失这一种**（评审 20260923 的 P1-5）。原来这里捕获
    `(ValueError, NotImplementedError, RuntimeError)` 三类一起回退镜像，于是
    「编译失败」与「编译成功且与镜像一致」给出同一个结果——`test_opcompiler_ops`
    那条「编译内核 vs numpy 镜像逐元素一致」的判据在编译静默失败时照样通过，
    因为两边比的是同一份镜像。实测 softmax 对 `1x16` / `4x7` / `3x1024` /
    `1x1` / `2x13` 全都编得出来，所以那两个宽泛的异常类型捕的不是形状边界，
    只是把真正的编译错误盖住了。

    环境缺失是真实边界（CI 上可能没重建 FlagTree），所以它仍回退镜像；
    编译器本身报的错一律往上抛。
    """
    key = (ctx, rows, cols)
    if key in _COMPILED_KERNEL_CACHE:
        return _COMPILED_KERNEL_CACHE[key]

    from contracts.op_contract import DEFAULT_HARDWARE_CONFIG, OpCompileRequest
    from opcompiler_bridge.driver import (
        ToolchainUnavailable, compile_op, load_kernel)

    try:
        result = compile_op(OpCompileRequest(
            op="softmax", arg_shapes=[(rows, cols)],
            hardware=(ctx or DEFAULT_OPS_CONTEXT).hardware, dtype="float16",
            shard=(ctx or DEFAULT_OPS_CONTEXT).shard,
            elem_strides=(ctx or DEFAULT_OPS_CONTEXT).elem_strides,
            mram_offset=(ctx or DEFAULT_OPS_CONTEXT).mram_offset,
            align_bytes=(ctx or DEFAULT_OPS_CONTEXT).align_bytes,
        ))
    except ToolchainUnavailable:
        _COMPILED_KERNEL_CACHE[key] = None
        return None
    fn = load_kernel(result)
    _COMPILED_KERNEL_CACHE[key] = fn
    return fn


def matmul_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten.matmul` / `aten.bmm`：交给 `matmul`。"""
    x, w = _read_tensor_args(hal, dpu_id, cmd)
    _write_result(hal, dpu_id, cmd, matmul(x, w, ctx=_ctx_of(cmd)))


def _compiled_matmul(a: np.ndarray, b: np.ndarray, *, ctx: _OpContext | None = None):
    """按两个操作数的形状编一个 fp16 `pim.matmul`；条件不满足时返回 None。

    只走二维：矩阵单元乘的就是那两个维度，`pim.matmul` 是整算子级 op，
    三维的 `bmm` 要先把头展开成逐头二维乘，那是展开 pass 的事。

    回退口径与 `_compiled_softmax` 一致：只回退 `ToolchainUnavailable`，
    编译器自己报的错往上抛。
    """
    if a.ndim != 2 or b.ndim != 2 or a.dtype != np.float16 or b.dtype != np.float16:
        return None
    key = (ctx, "matmul", a.shape, b.shape)
    if key in _COMPILED_KERNEL_CACHE:
        return _COMPILED_KERNEL_CACHE[key]

    from contracts.op_contract import DEFAULT_HARDWARE_CONFIG, OpCompileRequest
    from opcompiler_bridge.driver import (
        ToolchainUnavailable, compile_op, load_kernel)

    try:
        result = compile_op(OpCompileRequest(
            op="matmul", arg_shapes=[tuple(a.shape), tuple(b.shape)],
            hardware=(ctx or DEFAULT_OPS_CONTEXT).hardware, dtype="float16",
            shard=(ctx or DEFAULT_OPS_CONTEXT).shard,
            elem_strides=(ctx or DEFAULT_OPS_CONTEXT).elem_strides,
            mram_offset=(ctx or DEFAULT_OPS_CONTEXT).mram_offset,
            align_bytes=(ctx or DEFAULT_OPS_CONTEXT).align_bytes,
        ))
    except ToolchainUnavailable:
        _COMPILED_KERNEL_CACHE[key] = None
        return None
    fn = load_kernel(result)
    _COMPILED_KERNEL_CACHE[key] = fn
    return fn


def matmul(a: np.ndarray, b: np.ndarray, *, ctx: _OpContext | None = None) -> np.ndarray:
    """fp16 矩阵乘：编译内核优先，`x @ w` 兜底。

    设备侧的矩阵乘按 fp16 存、f32 累加（与 EmitC 的 `pim_f16_to_f32` /
    `pim_f32_to_f16` 一致）。三维 bmm 逐批拆成二维再折回；fp32、四维、
    两侧类型不同的形状没有对应的编译内核，退回同口径的 numpy 乘。
    """
    if (a.ndim == 3 and b.ndim == 3 and a.shape[0] == b.shape[0]
            and a.dtype == np.float16 and b.dtype == np.float16):
        batches = [matmul(a[i], b[i], ctx=ctx) for i in range(a.shape[0])]
        return np.stack(batches, axis=0)
    a16 = np.ascontiguousarray(a, dtype=np.float16) if a.dtype == np.float16 else a
    b16 = np.ascontiguousarray(b, dtype=np.float16) if b.dtype == np.float16 else b
    fn = _compiled_matmul(a16, b16, ctx=ctx)
    if fn is None:
        record_route("matmul", "fallback")
        return a.astype(np.float32) @ b.astype(np.float32)
    record_route("matmul", "hit")
    out = np.zeros((a16.shape[0], b16.shape[1]), dtype=np.float16)
    fn(ctypes.c_void_p(a16.ctypes.data), ctypes.c_void_p(b16.ctypes.data),
       ctypes.c_void_p(out.ctypes.data))
    return out


def _compiled_mask(scores_shape: tuple[int, ...], mask_shape: tuple[int, ...], *, ctx: _OpContext | None = None):
    """按分数与掩码的形状编一个 `pim.mask`；工具链不在位时返回 None。

    回退口径与 `_compiled_softmax` 一致：只回退 `ToolchainUnavailable`，
    编译器自己报的错往上抛。
    """
    key = (ctx, "mask", scores_shape, mask_shape)
    if key in _COMPILED_KERNEL_CACHE:
        return _COMPILED_KERNEL_CACHE[key]

    from contracts.op_contract import DEFAULT_HARDWARE_CONFIG, OpCompileRequest
    from opcompiler_bridge.driver import (
        ToolchainUnavailable, compile_op, load_kernel)

    try:
        result = compile_op(OpCompileRequest(
            op="mask", arg_shapes=[scores_shape, mask_shape],
            hardware=(ctx or DEFAULT_OPS_CONTEXT).hardware, dtype="float16",
            shard=(ctx or DEFAULT_OPS_CONTEXT).shard,
            elem_strides=(ctx or DEFAULT_OPS_CONTEXT).elem_strides,
            mram_offset=(ctx or DEFAULT_OPS_CONTEXT).mram_offset,
            align_bytes=(ctx or DEFAULT_OPS_CONTEXT).align_bytes,
        ))
    except ToolchainUnavailable:
        _COMPILED_KERNEL_CACHE[key] = None
        return None
    fn = load_kernel(result)
    _COMPILED_KERNEL_CACHE[key] = fn
    return fn


def masked_fill_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten.masked_fill(x, mask, value)`：走编出来的 `pim.mask`。

    设备算子做的是 `scores + mask`——掩码在浮点域里是偏置，布尔掩码在这里折算
    成同一个加法（被掩的位置加 `value - scores`）。公式只有这一份，编译内核与
    镜像对的是同一笔加法。
    """
    scores, mask, value = _read_tensor_args(hal, dpu_id, cmd)
    scores = scores.astype(np.float32)
    offset = np.where(np.asarray(mask, dtype=bool),
                      np.float32(value) - scores, np.float32(0.0))
    _write_result(hal, dpu_id, cmd, add_mask(scores, offset, ctx=_ctx_of(cmd)))


def add_mask(scores: np.ndarray, offset: np.ndarray, *, ctx: _OpContext | None = None) -> np.ndarray:
    """`scores + offset` 的加性掩码：编译内核优先，镜像兜底。

    `pim.mask` 做的就是这一笔加法（掩码在浮点域里是偏置），所以注意力把它
    遮在分数上、`aten.where` 把它加在别处，走的是同一个算子。
    """
    scores16 = np.ascontiguousarray(scores, dtype=np.float16)
    offset16 = np.ascontiguousarray(offset, dtype=np.float16)
    fn = _compiled_mask(scores16.shape, offset16.shape, ctx=ctx)
    if fn is None:
        record_route("mask", "fallback")
        return kernels_pim.mask(np.asarray(scores, dtype=np.float32),
                                np.asarray(offset, dtype=np.float32))
    record_route("mask", "hit")
    out = np.zeros(scores16.shape, dtype=np.float16)
    fn(ctypes.c_void_p(scores16.ctypes.data),
       ctypes.c_void_p(offset16.ctypes.data),
       ctypes.c_void_p(out.ctypes.data))
    return out


def gather_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten.embedding` 的 DPU 内核：编出来的 `pim.gather`，查表不走主机。

    查表是纯访存，在设备上做和在主机上做的区别是那 256 MiB 的嵌入表要不要搬
    过去——这正是编排器要规划的东西，所以不能回退主机 embedding。编不出来
    （没有 PIM pass 之类）才回退 `kernels_pim.gather`，那还是设备算子。
    """
    from contracts.op_contract import DEFAULT_HARDWARE_CONFIG, OpCompileRequest
    from opcompiler_bridge.driver import compile_op, load_kernel

    # `aten.embedding` 的实参不止两个：`F.embedding` 会把 `padding_idx` 与
    # 后面三个开关一并带上（config 里 `pad_token_id` 非空时就在）。查表只用
    # 前两个，其余按定义不影响前向结果，多读一遍只会拿到用不上的缓冲。
    table, indices = _read_tensor_args(hal, dpu_id, cmd)[:2]
    # 索引保持它在设备上的存储宽度。scatter 按图上的 dtype 落盘（token id 是
    # int64，8 字节一个），而编译内核按它自己的索引类型读——宽度不一致时一个
    # 索引会吃进相邻索引的字节，查到的全是错行。
    declared = cmd.payload.get("arg_dtypes")
    index_dtype = (np.dtype(declared[1]) if declared and declared[1]
                   else np.dtype(indices.dtype))
    ids = np.ascontiguousarray(indices, dtype=index_dtype)
    expected = kernels_pim.gather(table, ids)
    key = (_ctx_of(cmd), "gather", table.shape, ids.shape, index_dtype.name)
    fn = _COMPILED_KERNEL_CACHE.get(key)
    if fn is None:
        result = compile_op(OpCompileRequest(
            op="gather", arg_shapes=[table.shape, ids.shape],
            hardware=(_ctx_of(cmd) or DEFAULT_OPS_CONTEXT).hardware,
            dtype="float16", out_dtype=index_dtype.name,
            shard=_ctx_of(cmd).shard,
        ))
        fn = load_kernel(result)
        _COMPILED_KERNEL_CACHE[key] = fn
    record_route("gather", "hit")
    out = np.zeros(expected.shape, dtype=np.float16)
    fn(ctypes.c_void_p(np.ascontiguousarray(table, np.float16).ctypes.data),
       ctypes.c_void_p(ids.ctypes.data), ctypes.c_void_p(out.ctypes.data))
    _write_result(hal, dpu_id, cmd, out)


def _moe_rows_of(hal, cmd) -> int:
    """命令的运行期专家行数：dispatch 写进 `hal.moe_rows`，行级内核按需读取。

    exact 模式下行数只有 dispatch 知道；缺了说明它没跑或泳道对不上。回退
    包络等于悄悄丢正确性，直接抛。
    """
    key = (hal.current_lane_key(), int(cmd.payload["gate"]),
           int(cmd.payload["expert"]))
    rows = hal.moe_rows.get(key)
    if rows is None:
        raise ValueError(f"命令 {cmd.id} 拿不到运行期行数：moe_rows 里没有 {key}")
    return int(rows)


def _valid_rows_of(hal, cmd) -> int | None:
    """专家链命令的运行期有效行数 k_e；非专家命令返回 None。

    契约：payload 带 (gate, expert) 标签的命令，激活实参与输出的首维有效
    行数由 dispatch 写进 `hal.moe_rows`——内核按它截断读入/计算/写出，
    包络形状只管缓冲分配与编译缓存键，补尾行不是真实工作。
    """
    if "gate" not in cmd.payload:
        return None
    return _moe_rows_of(hal, cmd)


def _eltwise_row_args(cmd) -> tuple[int, ...]:
    """逐元素命令里「按行携带激活」的实参位：声明形状与输出相同的张量实参。

    链上 mul 的两个操作数与输出同形，都按 k_e 截断；广播操作数（标量、
    (1,H)）与权重形状不同，不截断。payload 缺实参清单（手搓最小命令）
    时没有可截断的行实参。
    """
    out_shape = tuple(int(d) for d in cmd.payload["out_shape"])
    return tuple(
        index for index, (kind, shape) in enumerate(
            zip(cmd.payload.get("arg_kinds") or (),
                cmd.payload.get("arg_shapes") or ()))
        if kind == "tensor" and shape and tuple(shape) == out_shape)


def _compiled_gather_rows(table_shape, ids_shape, *, ctx: _OpContext | None = None,
                          dtype: str = "float16", index_dtype: str = "int64"):
    """按包络形状编一个行级 gather（复用 `gather` 入口）；工具链不在位返回 None。

    缓存键只有包络形状与索引类型：行数是运行期值，进键每步都要重编。
    """
    key = (ctx, "gather_rows", table_shape, ids_shape, index_dtype)
    if key in _COMPILED_KERNEL_CACHE:
        return _COMPILED_KERNEL_CACHE[key]

    from contracts.op_contract import DEFAULT_HARDWARE_CONFIG, OpCompileRequest
    from opcompiler_bridge.driver import (
        ToolchainUnavailable, compile_op, load_kernel)

    try:
        result = compile_op(OpCompileRequest(
            op="gather", arg_shapes=[table_shape, ids_shape],
            hardware=(ctx or DEFAULT_OPS_CONTEXT).hardware, dtype=dtype,
            out_dtype=index_dtype,
            shard=(ctx or DEFAULT_OPS_CONTEXT).shard,
            elem_strides=(ctx or DEFAULT_OPS_CONTEXT).elem_strides,
            mram_offset=(ctx or DEFAULT_OPS_CONTEXT).mram_offset,
            align_bytes=(ctx or DEFAULT_OPS_CONTEXT).align_bytes,
        ))
    except ToolchainUnavailable:
        _COMPILED_KERNEL_CACHE[key] = None
        return None
    fn = load_kernel(result)
    _COMPILED_KERNEL_CACHE[key] = fn
    return fn


def gather_rows_kernel(hal, dpu_id: int, cmd) -> None:
    """exact_dispatch 的行级路由 gather：命中 token 的行抄进紧凑输入区。

    查表就是 `pim.gather`，复用它的编译入口与镜像。索引段只读前 k_e 个
    （dispatch 写的段前缀，尾部旧值不进内核），部分命中走镜像只搬 k_e 行、
    补尾不再复制行 0；全命中（k_e==包络）两条路由产出逐字节相同的包络。
    """
    rows = _moe_rows_of(hal, cmd)
    # 索引段（实参 1）按行数截断；表（实参 0）整块读——按值取行，行前缀
    # 截不出去。
    table, indices = _read_tensor_args(
        hal, dpu_id, cmd, trunc_rows=rows, trunc_positions=(1,))[:2]
    declared = cmd.payload.get("arg_dtypes")
    index_dtype = (np.dtype(declared[1]) if declared and declared[1]
                   else np.dtype(indices.dtype))
    ids = np.ascontiguousarray(indices, dtype=index_dtype)
    # 编译入口只按包络形状进缓存键（行数是运行期值，进键每步都要重编）；
    # 部分命中即使编译内核在位也走镜像——按包络整块查表会把补尾行当真实
    # 工作。
    fn = None
    if ids.shape[0] == table.shape[0]:
        fn = _compiled_gather_rows(
            tuple(table.shape), ids.shape, ctx=_ctx_of(cmd),
            dtype=table.dtype.name, index_dtype=index_dtype.name)
    if fn is None:
        record_route("gather_rows", "fallback")
        out = kernels_pim.gather(table, ids)
    else:
        record_route("gather_rows", "hit")
        out = np.zeros(table.shape, dtype=table.dtype)
        fn(ctypes.c_void_p(np.ascontiguousarray(table, out.dtype).ctypes.data),
           ctypes.c_void_p(ids.ctypes.data), ctypes.c_void_p(out.ctypes.data))
    _write_result(hal, dpu_id, cmd, out)


def scatter_add_kernel(hal, dpu_id: int, cmd) -> None:
    """exact_dispatch 的加权散写累加：专家输出按命中行加回累加器。

    设备侧没有「按索引累加」的编译入口（散写只有 kv_cache 的不加重），先走
    镜像。累加器整块读改写（共享 (T,h) 输出，包络行）；专家输出/权重/索引
    段只读前 k_e 行。多专家的写序靠同 DPU 的 WAW waits 链（发射序 =
    专家号升序）串行化。
    """
    rows = _moe_rows_of(hal, cmd)
    acc, expert_out, weights, indices = _read_tensor_args(
        hal, dpu_id, cmd, trunc_rows=rows, trunc_positions=(1, 2, 3))
    _write_result(hal, dpu_id, cmd,
                  kernels_pim.scatter_add(acc, expert_out, weights, indices, rows))


def dynamic_quant_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten.alias` 的内核：恒等传递。

    `alias` 在图上是视图，不改数值。导出的 Llama 图里它出现在两处：每层把
    因果掩码传给注意力，以及 `mul` 结果的一次别名。两者的输出 dtype 都是
    fp16，缓冲区也按 fp16 分配。

    这里曾经改成走 `pim.dynamic_quant`，把输入量化成 int8 再按 fp16 的长度写回
    ——写进去的是半截 int8 字节，读出来是 fp16 最大值。量化是权重侧的事，
    激活侧没有节点消费它的产物。
    """
    (x,) = _read_tensor_args(hal, dpu_id, cmd)
    _write_result(hal, dpu_id, cmd, x)


def where_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten.where(cond, a, b)`：折算成同一个加性偏置。

    与 `masked_fill_kernel` 同理：设备算子 `pim.mask` 只有加法这一条路径，
    条件选择化成"被选中的位置加上 `a - b`"，公式不动。
    """
    def mirror(cond, a, b):
        a32 = np.asarray(a, dtype=np.float32)
        base = np.asarray(b, dtype=np.float32)
        offset = np.where(np.asarray(cond, dtype=bool),
                          a32 - base, np.float32(0.0))
        return kernels_pim.mask(base, offset)

    _mirror(mirror)(hal, dpu_id, cmd)


def _compiled_view(op: str, arg_shapes: list, *, group_size: int | None = None,
                   ctx: _OpContext | None = None):  # op 取 "transpose" / "reshape" / "concat"
    """按形状编一个视图类算子；工具链不在位时返回 None。"""
    key = (ctx, op, tuple(tuple(s) if isinstance(s, (list, tuple)) else s
                     for s in arg_shapes), group_size)
    if key in _COMPILED_KERNEL_CACHE:
        return _COMPILED_KERNEL_CACHE[key]
    from contracts.op_contract import DEFAULT_HARDWARE_CONFIG, OpCompileRequest
    from opcompiler_bridge.driver import (
        ToolchainUnavailable, compile_op, load_kernel)
    try:
        result = compile_op(OpCompileRequest(
            op=op, arg_shapes=arg_shapes, group_size=group_size,
            hardware=(ctx or DEFAULT_OPS_CONTEXT).hardware, dtype="float16",
            shard=(ctx or DEFAULT_OPS_CONTEXT).shard,
            elem_strides=(ctx or DEFAULT_OPS_CONTEXT).elem_strides,
            mram_offset=(ctx or DEFAULT_OPS_CONTEXT).mram_offset,
            align_bytes=(ctx or DEFAULT_OPS_CONTEXT).align_bytes))
    except ToolchainUnavailable:
        _COMPILED_KERNEL_CACHE[key] = None
        return None
    fn = load_kernel(result)
    _COMPILED_KERNEL_CACHE[key] = fn
    return fn


def transpose_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten.permute`：编出来的 `pim.transpose`，镜像兜底。"""
    args = _read_tensor_args(hal, dpu_id, cmd)
    x, order = args[0], tuple(args[1])
    fn = _compiled_view("transpose", [tuple(x.shape), order], ctx=_ctx_of(cmd))
    if fn is None:
        record_route("transpose", "fallback")
        _write_result(hal, dpu_id, cmd, kernels_pim.transpose(x, order))
        return
    record_route("transpose", "hit")
    out = np.zeros(tuple(x.shape[i] for i in order), dtype=np.float16)
    fn(ctypes.c_void_p(np.ascontiguousarray(x, np.float16).ctypes.data),
       ctypes.c_void_p(out.ctypes.data))
    _write_result(hal, dpu_id, cmd, out)


def _swap_order(ndim: int, dim0, dim1) -> tuple[int, ...]:
    """两个轴号对换成全轴序，`pim.transpose` 收的是全轴序。"""
    order = list(range(ndim))
    order[int(dim0)], order[int(dim1)] = order[int(dim1)], order[int(dim0)]
    return tuple(order)


def transpose_int_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten.transpose.int(x, dim0, dim1)`：换两轴，走 `pim.transpose`。"""
    args = _read_tensor_args(hal, dpu_id, cmd)
    x, dim0, dim1 = args[0], args[1], args[2]
    order = _swap_order(x.ndim, dim0, dim1)
    fn = _compiled_view("transpose", [tuple(x.shape), order], ctx=_ctx_of(cmd))
    if fn is None:
        record_route("transpose", "fallback")
        _write_result(hal, dpu_id, cmd, kernels_pim.transpose(x, order))
        return
    record_route("transpose", "hit")
    out = np.zeros(tuple(x.shape[i] for i in order), dtype=np.float16)
    fn(ctypes.c_void_p(np.ascontiguousarray(x, np.float16).ctypes.data),
       ctypes.c_void_p(out.ctypes.data))
    _write_result(hal, dpu_id, cmd, out)


def reshape_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten.view` / `aten.reshape`：编出来的 `pim.reshape`，镜像兜底。"""
    args = _read_tensor_args(hal, dpu_id, cmd)
    x = args[0]
    raw = [int(d) for d in args[1]]
    # `-1` 是推断维：图上的 view 常写成 (-1, n)，契约要两侧元素数相同，
    # 所以在这里算出来再传给编译器。
    if raw.count(-1) == 1:
        known = 1
        for d in raw:
            if d != -1:
                known *= d
        raw[raw.index(-1)] = int(np.prod(x.shape)) // known
    shape = tuple(raw)
    fn = _compiled_view("reshape", [tuple(x.shape), shape], ctx=_ctx_of(cmd))
    if fn is None:
        record_route("reshape", "fallback")
        _write_result(hal, dpu_id, cmd, kernels_pim.reshape(x, shape))
        return
    record_route("reshape", "hit")
    out = np.zeros(shape, dtype=np.float16)
    fn(ctypes.c_void_p(np.ascontiguousarray(x, np.float16).ctypes.data),
       ctypes.c_void_p(out.ctypes.data))
    _write_result(hal, dpu_id, cmd, out)


def _slice_bounds(length: int, start, end) -> tuple[int, int]:
    """切片的起止下标，None 取整轴，越界夹回轴内。"""
    lo = 0 if start is None else max(int(start), 0)
    hi = length if end is None else min(int(end), length)
    return lo, hi


def _compiled_slice(x: np.ndarray, dim: int, lo: int, hi: int, *,
                    ctx: _OpContext | None):
    """用两次转置加一次连续拷贝切出一段；编不出时返回 None。

    被切的轴先转到轴首，目标区间就成了连续前缀，`pim.reshape` 按元素数
    拷这段前缀，再转回原轴序。步长不是 1 的切片没有对应的编译形态。
    """
    axis = int(dim)
    order = (axis,) + tuple(i for i in range(x.ndim) if i != axis)
    moved_shape = tuple(x.shape[i] for i in order)
    moved = _compiled_view("transpose", [tuple(x.shape), order], ctx=ctx)
    if moved is None:
        return None
    prefix_shape = (hi - lo,) + moved_shape[1:]
    copied = _compiled_view("reshape", [prefix_shape, prefix_shape], ctx=ctx)
    if copied is None:
        return None
    back_order = tuple(sorted(range(x.ndim), key=lambda i: order[i]))
    back = _compiled_view("transpose", [prefix_shape, back_order], ctx=ctx)
    if back is None:
        return None

    src = np.ascontiguousarray(x, dtype=np.float16)
    moved_out = np.zeros(moved_shape, dtype=np.float16)
    moved(src.ctypes.data_as(ctypes.c_void_p),
          moved_out.ctypes.data_as(ctypes.c_void_p))
    prefix = np.ascontiguousarray(moved_out[lo:hi])
    copied_out = np.zeros(prefix_shape, dtype=np.float16)
    copied(prefix.ctypes.data_as(ctypes.c_void_p),
           copied_out.ctypes.data_as(ctypes.c_void_p))
    out = np.zeros(tuple(prefix_shape[i] for i in back_order), dtype=np.float16)
    back(copied_out.ctypes.data_as(ctypes.c_void_p),
         out.ctypes.data_as(ctypes.c_void_p))
    return out


def slice_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten.slice.Tensor(x, dim, start, end, step)`：按维切一段。

    步长为 1 的切片走编译：被切的轴转到轴首后目标区间是连续前缀，
    `pim.reshape` 按元素数拷这段前缀，再转回原轴序。其余形态退回镜像。
    """
    def mirror(x, dim, start, end, step=1):
        lo, hi = _slice_bounds(x.shape[int(dim)], start, end)
        index = [slice(None)] * x.ndim
        index[int(dim)] = slice(lo, hi, 1 if step is None else int(step))
        return x[tuple(index)]

    args = _read_tensor_args(hal, dpu_id, cmd)
    x, dim, start, end = args[0], args[1], args[2], args[3]
    step = args[4] if len(args) > 4 else 1
    if x.dtype == np.float16 and (step is None or int(step) == 1):
        lo, hi = _slice_bounds(x.shape[int(dim)], start, end)
        out = _compiled_slice(x, int(dim), lo, hi, ctx=_ctx_of(cmd))
        if out is not None:
            record_route("reshape", "hit")
            _write_result(hal, dpu_id, cmd, out)
            return
    record_route("slice", "fallback")
    _mirror(mirror)(hal, dpu_id, cmd)


def concat_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten.cat` 的镜像：沿一根轴把若干张量接起来。

    实参形态与图上的 `aten.cat(tensors, dim)` 不同——命令按位置编码 `Node`
    实参，列表实参收不了（`partition.HOST_ONLY` 里写的正是这条理由）。所以这里
    按 `pim.concat(张量..., axis)` 的形态收实参。
    """
    args = _read_tensor_args(hal, dpu_id, cmd)
    tensors, axis = list(args[:-1]), int(args[-1])
    # `-1` 是末轴：图上的 cat 常写 dim=-1，契约要的是非负轴。
    if axis < 0:
        axis += tensors[0].ndim
    # 单段 cat 是恒等拷贝：分块拼回的 cat 被 TP 列分片后，本机可能只剩一段，
    # 编译器契约要求至少两段，这类命令直接走镜像路径。
    fn = (_compiled_view("concat", [tuple(t.shape) for t in tensors],
                         group_size=axis, ctx=_ctx_of(cmd))
          if len(tensors) > 1 else None)
    if fn is None:
        record_route("concat", "fallback")
        _write_result(hal, dpu_id, cmd, kernels_pim.concat(tensors, axis))
        return
    record_route("concat", "hit")
    out_shape = list(tensors[0].shape)
    out_shape[axis] = sum(t.shape[axis] for t in tensors)
    out = np.zeros(tuple(out_shape), dtype=np.float16)
    # 转换出的数组要留住引用：非 float16 输入会复制一份临时数组，只取指针时
    # 它立刻被回收，各段指针落到同一块复用的内存上。
    halves = [np.ascontiguousarray(t, np.float16) for t in tensors]
    ptrs = [ctypes.c_void_p(h.ctypes.data) for h in halves]
    fn(*ptrs, ctypes.c_void_p(out.ctypes.data))
    _write_result(hal, dpu_id, cmd, out)


def split_heads_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten.split` 的 DPU 内核：走 `pim.split_heads`，不再是纯 numpy 切分。

    `pim.split_heads` 是"按头数均分"，所以这里要求能被份数整除——切不出整份
    就报错，不悄悄多切一份出来。
    """
    args = _read_tensor_args(hal, dpu_id, cmd)
    x, pieces, dim = args[0], int(args[1]), int(args[2]) if len(args) > 2 else 1
    axis = dim if dim >= 0 else dim + x.ndim
    if x.shape[axis] % pieces:
        raise ValueError(f"轴 {axis} 长 {x.shape[axis]} 分不出 {pieces} 个整份")
    fn = _compiled_split_heads(tuple(x.shape), axis, pieces, ctx=_ctx_of(cmd))
    if fn is None:
        record_route("split_heads", "fallback")
        _write_result(hal, dpu_id, cmd, np.split(x, pieces, axis=axis))
        return
    record_route("split_heads", "hit")
    head = x.shape[axis] // pieces
    piece_shape = list(x.shape)
    piece_shape[axis] = head
    outs = [np.zeros(tuple(piece_shape), dtype=np.float16) for _ in range(pieces)]
    ptrs = [ctypes.c_void_p(np.ascontiguousarray(x, np.float16).ctypes.data)]
    ptrs += [ctypes.c_void_p(o.ctypes.data) for o in outs]
    fn(*ptrs)
    _write_result(hal, dpu_id, cmd, outs)


def _compiled_split_heads(shape: tuple[int, ...], axis: int, num_heads: int, *, ctx: _OpContext | None = None):
    """按形状编一个 `pim.split_heads`；工具链不在位时返回 None。"""
    key = (ctx, "split_heads", shape, axis, num_heads)
    if key in _COMPILED_KERNEL_CACHE:
        return _COMPILED_KERNEL_CACHE[key]

    from contracts.op_contract import DEFAULT_HARDWARE_CONFIG, OpCompileRequest
    from opcompiler_bridge.driver import (
        ToolchainUnavailable, compile_op, load_kernel)

    try:
        result = compile_op(OpCompileRequest(
            op="split_heads", arg_shapes=[shape],
            hardware=(ctx or DEFAULT_OPS_CONTEXT).hardware, dtype="float16",
            group_size=num_heads,
            shard=(ctx or DEFAULT_OPS_CONTEXT).shard,
            elem_strides=(ctx or DEFAULT_OPS_CONTEXT).elem_strides,
            mram_offset=(ctx or DEFAULT_OPS_CONTEXT).mram_offset,
            align_bytes=(ctx or DEFAULT_OPS_CONTEXT).align_bytes,
        ))
    except ToolchainUnavailable:
        _COMPILED_KERNEL_CACHE[key] = None
        return None
    fn = load_kernel(result)
    _COMPILED_KERNEL_CACHE[key] = fn
    return fn


def sdpa_kv_info(node, kv_specs, layer_of_node, np_dtype) -> dict | None:
    """把一个注意力节点要用的 KV 槽几何整理成可进命令 payload 的形式。

    编译期算好、烘进命令，而不是让内核去查全局：三种切分策略连着编译时，
    模块级的那份会被后一次覆盖，前面那些 plan 再执行就用了**别人**的 KV
    规格——实测解码结果因此错成另一个 token。

    `k_off`/`v_off` 是物理槽 0 中的绝对地址；运行时由块表把逻辑块映射到
    物理槽，再按 `k_off + s * slot_bytes` 定位。
    """
    layer = layer_of_node.get(node.name)
    if layer is None:
        return None
    heads = []
    dpus: dict[int, dict] = {}
    for dpu_id, spec in sorted(kv_specs.items()):
        if layer not in spec.layers:
            continue
        dpus[int(dpu_id)] = {
            "bt_base": int(spec.block_table_base),
            # 批量执行时行 b 的块表在窗口 0 基址上平移 b 份块表步长。
            "bt_stride": int(spec.block_table_bytes),
            "slots_base": int(spec.slots_base),
            "slot_bytes": int(spec.slot_bytes),
            # 物理槽总数：块表项的合法集合是 [0, pool_slots)，主机会逐项预检。
            "pool_slots": int(spec.pool_slots),
            # 槽池的元素数：`pim.paged_attn` 用它除出物理槽总数。
            "cache_elems": int(spec.pool_slots * spec.slot_bytes // spec.dtype_bytes),
            "max_blocks": int(spec.blocks_per_request),
        }
        for head in spec.kv_heads:
            # 一个 KV 头服务一组 Q 头：结果按 Q 头出，缓存的读写落在 KV 头的区域。
            for q_head in spec.q_heads_by_kv[head]:
                heads.append({
                    "head": int(q_head),
                    "kv_head": int(head),
                    "dpu": int(dpu_id),
                    "row": int(spec.head_dim * spec.dtype_bytes),
                    "k_off": int(spec.kv_off[(layer, head, "k")]),
                    "v_off": int(spec.kv_off[(layer, head, "v")]),
                })
    if not heads:
        return None
    first = next(iter(kv_specs.values()))
    return {
        "layer": int(layer),
        "head_dim": int(first.head_dim),
        "np_dtype": str(np_dtype),
        "slot_tokens": int(first.slot_tokens),
        "heads": heads,
        "dpus": dpus,
    }


def _kv_row_write(hal, owner: int, base: int, row_index: int,
                  row: np.ndarray, plane_elems: int,
                  ctx: _OpContext | None = None) -> None:
    """把一行 K 或 V 写进缓存：走 `pim.kv_cache` 的散写相，不再直连 HAL。

    散写的目的行由**索引**给出（校验器要求 scatter 必须有 indices，`pos` 不是
    目的地），所以缓存基址传区域头、行号传 `row_index`（块内行号），落点与直写
    `base + row_index*head_dim` 一致。

    编译不出来（工具链缺失）才回退 `hal.write_local`——回退口径与其它
    `_compiled_*` 一致，只挡工具链缺失这一种。
    """
    row = np.ascontiguousarray(row)
    fn = _compiled_kv_cache(tuple(row.shape), plane_elems,
                            row.dtype, ctx=ctx)
    if fn is None:
        record_route("kv_cache", "fallback")
        hal.write_local(owner, base + row_index * row.nbytes, row)
        return
    record_route("kv_cache", "hit")
    slot = np.zeros((1,), dtype=np.int16)
    slot[0] = row_index
    fn(ctypes.c_void_p(row.ctypes.data),
       ctypes.c_void_p(hal.raw_mram_ptr(owner) + base),
       ctypes.c_int32(0),
       ctypes.c_void_p(slot.ctypes.data))


def _compiled_kv_cache(value_shape: tuple[int, ...], cache_elems: int,
                       dtype: np.dtype, *, ctx: _OpContext | None = None):
    """按一行新值的形状编一个 `pim.kv_cache` 散写；工具链不在位时返回 None。

    元素类型跟着 KV 区域的 dtype 走（运行时存 fp16），不是量化后的 i8。
    """
    key = (ctx, "kv_cache", value_shape, cache_elems, str(dtype))
    if key in _COMPILED_KERNEL_CACHE:
        return _COMPILED_KERNEL_CACHE[key]

    from contracts.op_contract import DEFAULT_HARDWARE_CONFIG, OpCompileRequest
    from opcompiler_bridge.driver import (
        ToolchainUnavailable, compile_op, load_kernel)

    try:
        result = compile_op(OpCompileRequest(
            op="kv_cache", arg_shapes=[value_shape, (cache_elems,)],
            hardware=(ctx or DEFAULT_OPS_CONTEXT).hardware, dtype=str(dtype),
            group_size=1,
            shard=(ctx or DEFAULT_OPS_CONTEXT).shard,
            elem_strides=(ctx or DEFAULT_OPS_CONTEXT).elem_strides,
            mram_offset=(ctx or DEFAULT_OPS_CONTEXT).mram_offset,
            align_bytes=(ctx or DEFAULT_OPS_CONTEXT).align_bytes,
        ))
    except ToolchainUnavailable:
        _COMPILED_KERNEL_CACHE[key] = None
        return None
    fn = load_kernel(result)
    _COMPILED_KERNEL_CACHE[key] = fn
    return fn


def sdpa_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten.scaled_dot_product_attention` 的 DPU 内核。

    `compile_llama2` 不拆头，导出的图里 SDPA 仍是一个节点，所以 Llama 的
    执行计划走这里。每个头交给 `_paged_attention`：块表地址直接进内核，
    由它在设备上逐物理槽算完 QK / softmax / PV；内核编不出来时才回退
    主机两遍（逐块算 QKᵀ 填分数矩阵、逐行 mask + softmax、逐块 PV 累加）。
    两条路径都不把 K/V 历史拼成整条连续数组（见 `_iter_kv_blocks`）。
    """
    info = cmd.payload.get("sdpa")
    if info is None:
        raise RuntimeError(
            "注意力命令里没有 KV 区域信息；build_execution_plan 要传 sdpa_info_of")
    np_dtype = np.dtype(info["np_dtype"])
    head_dim = int(info["head_dim"])
    slot_tokens = int(info["slot_tokens"])

    args = _read_tensor_args(hal, dpu_id, cmd)
    q, k, v = args[0], args[1], args[2]
    scale = 1.0 / np.sqrt(q.shape[-1])
    num_heads, tq = q.shape[1], q.shape[2]

    pos = hal.bound_pos if hal.bound_pos is not None else 0
    num_tokens = hal.bound_num_tokens if hal.bound_num_tokens is not None else tq
    num_tokens = min(num_tokens, tq)

    batch = q.shape[0]
    # 单请求一个标量位置；批量执行时 pos 是逐行位置数组，行 b 的块表在窗口 0
    # 基址上平移 b 份块表步长。
    if batch == 1:
        positions = [pos]
    else:
        positions = list(np.asarray(pos).reshape(batch))
    geometry: dict[int, dict] = info["dpus"]
    block_tables = {
        owner: [hal.read_local(owner, geo["bt_base"] + r * int(geo["bt_stride"]),
                               (geo["max_blocks"],), np.int32)
                for r in range(batch)]
        for owner, geo in geometry.items()
    }

    def physical_slot(owner: int, row: int, block: int) -> int:
        return _physical_slot(
            block_tables[owner][row], block,
            int(geometry[owner]["pool_slots"]), owner)

    written: set[tuple[int, int]] = set()
    for entry in info["heads"]:
        head, owner = entry["head"], entry["dpu"]
        if head >= num_heads:
            continue
        # 一个 KV 头服务多个 Q 头，图上的 K/V 已按 Q 头复制过，只写一次。
        group = (entry["kv_head"], owner)
        if group in written:
            continue
        written.add(group)
        geo = geometry[owner]
        plane_elems = slot_tokens * head_dim
        for r in range(batch):
            for t in range(num_tokens):
                position = positions[r] + t
                block, row_index = divmod(position, slot_tokens)
                slot = physical_slot(owner, r, block)
                base = entry["k_off"] + slot * geo["slot_bytes"]
                _kv_row_write(hal, owner, base, row_index,
                              np.ascontiguousarray(k[r, head, t], np_dtype),
                              plane_elems, ctx=_ctx_of(cmd))
                base = entry["v_off"] + slot * geo["slot_bytes"]
                _kv_row_write(hal, owner, base, row_index,
                              np.ascontiguousarray(v[r, head, t], np_dtype),
                              plane_elems, ctx=_ctx_of(cmd))

    out = np.zeros((batch, num_heads, tq, head_dim), dtype=np.float32)
    # 掩码优先用图上传入的第 4 个实参。按位置重算只是没有这个实参时的兜底：
    # 图上换成滑动窗口或自定义 bias 时，重算会静默给出错误结果。
    graph_mask = args[3] if len(args) > 3 else None
    # 执行器在掩码就是 `causal_mask_of()` 时置位；只有那种掩码才允许融合内核。
    standard_mask = hal.bound_flag("causal_mask_standard")
    for entry in info["heads"]:
        head, owner = entry["head"], entry["dpu"]
        if head >= num_heads:
            continue
        for r in range(batch):
            # 批量时掩码带 batch 维，逐行切；单请求保持整份不变。
            mask_r = graph_mask[r] if batch > 1 else graph_mask
            out[r, head] = _paged_attention(
                hal, owner, entry, geometry[owner], block_tables[owner][r],
                q[r, head], positions[r], num_tokens, head_dim, slot_tokens,
                np_dtype, mask_r, scale,
                table_addr=geometry[owner]["bt_base"]
                + r * int(geometry[owner]["bt_stride"]),
                standard_mask=standard_mask, ctx=_ctx_of(cmd))
    _write_result(hal, dpu_id, cmd, out.astype(np_dtype))


def _physical_slot(block_table: np.ndarray, block: int, pool_slots: int,
                   owner: int) -> int:
    """块表项的合法集合是 [0, pool_slots)：负值未分配、上界越出槽池。

    设备 lowering 与主机镜像共用这一条不变式；非法项不能夹成槽 0 继续算。
    """
    slot = int(block_table[block])
    if not 0 <= slot < pool_slots:
        raise RuntimeError(
            f"dpu{owner} 块表项 block={block} 的物理槽 {slot} 越界 "
            f"[0,{pool_slots})")
    return slot


def _validate_block_table(block_table: np.ndarray, num_blocks: int,
                          pool_slots: int, owner: int) -> None:
    """启动前逐项校验本次历史实际读取的块表项，表尾哨兵不参与。"""
    for block in range(num_blocks):
        _physical_slot(block_table, block, pool_slots, owner)


def _paged_attention(hal, owner: int, entry: dict, geo: dict,
                     table: np.ndarray, q_head: np.ndarray, pos: int,
                     num_tokens: int, head_dim: int, slot_tokens: int,
                     np_dtype: np.dtype, graph_mask, scale: float, *,
                     table_addr: int | None = None,
                     standard_mask: bool = False,
                     ctx: _OpContext | None = None) -> np.ndarray:
    """一个头的注意力：融合内核优先，主机两遍兜底。

    融合路径把槽池与块表的指针直接交给 `pim.paged_attn`，逻辑块到物理槽的
    解析和单遍在线 softmax 都在设备上做；批量执行时行 b 的块表地址经
    `table_addr` 平移，缺省仍是本窗口的块表基址。图上传来的掩码只在长度与
    KV 历史一致时才有意义；`standard_mask` 为真表示它就是标准因果掩码，可见性
    与内核按位置算的一致，可以融合。其余掩码（滑动窗口、自定义 bias）走主机路径。
    """
    tq = q_head.shape[0]
    hist_len = pos + num_tokens
    uses_graph_mask = (graph_mask is not None
                       and graph_mask.shape[-1] == hist_len
                       and not standard_mask)
    dtype_bytes = np_dtype.itemsize
    slot_elems = int(geo["slot_bytes"]) // dtype_bytes
    num_blocks = -(-hist_len // slot_tokens)
    # 表只有 max_blocks 项：多了就是执行器漏了步骤，读下去会拿到池里的垃圾。
    if num_blocks > int(geo["max_blocks"]):
        raise RuntimeError(
            f"历史长度 {hist_len} 需要 {num_blocks} 个块，块表只有 {geo['max_blocks']} 项")
    # 融合内核在设备上查块表，主机兜底在 `_iter_kv_blocks` 里查；两条路径
    # 在启动前先过同一份预检，非法项明确失败而不是落到别的物理槽。
    _validate_block_table(table, num_blocks, int(geo["pool_slots"]), owner)
    # 融合内核的分数与指数按 fp16 落盘，f32 的 KV（只有测试会造）走主机路径。
    fn = None
    if np_dtype == np.dtype(np.float16) and not uses_graph_mask:
        fn = _compiled_paged_attn(
            (tq, head_dim), int(geo["cache_elems"]), int(geo["max_blocks"]),
            slot_tokens, slot_elems, float(scale), ctx=ctx)
    if fn is not None:
        record_route("paged_attn", "hit")
        out = np.zeros((tq, head_dim), dtype=np_dtype)
        q_head = np.ascontiguousarray(q_head, np_dtype)
        base = hal.raw_mram_ptr(owner)
        # 内核的缓存基址是槽池起点，而 `k_off`/`v_off` 是块表之前的绝对地址。
        if table_addr is None:
            table_addr = geo["bt_base"]
        fn(ctypes.c_void_p(q_head.ctypes.data),
           ctypes.c_void_p(base + geo["slots_base"]),
           ctypes.c_void_p(base + table_addr),
           ctypes.c_int32((entry["k_off"] - geo["slots_base"]) // dtype_bytes),
           ctypes.c_int32((entry["v_off"] - geo["slots_base"]) // dtype_bytes),
           ctypes.c_int32(pos), ctypes.c_int32(num_blocks),
           ctypes.c_int32(num_tokens),
           ctypes.c_void_p(out.ctypes.data))
        return out
    record_route("paged_attn", "fallback")
    return _host_paged_attention(
        hal, owner, entry, geo, table, q_head, tq, pos, hist_len, head_dim,
        slot_tokens, np_dtype, graph_mask, scale)


def _host_paged_attention(hal, owner: int, entry: dict, geo: dict,
                          table: np.ndarray, q_head: np.ndarray, tq: int,
                          pos: int, hist_len: int, head_dim: int,
                          slot_tokens: int, np_dtype: np.dtype,
                          graph_mask, scale: float) -> np.ndarray:
    """主机兜底：逐块算 QKᵀ、逐行掩码与 softmax、逐块 PV 累加。

    相位存储边界与融合内核共用同一张表（见 `LowerPIMToEmitC.cpp` 的
    paged_attn 段）：QK 点积落 f16 后乘 scale 再落 f16，exp 落 f16，每块 PV
    乘积落 f16 后在 f32 里累加，最后除以 running sum 落 f16。取整在主机代码
    里显式完成，不依赖 `matmul` 的返回 dtype——工具链缺席时它按 f32 兜底，
    委托给它会让这条正是为主机回退准备的路径丢掉全部存储边界。
    """
    # 第一遍：逐物理块算 QKᵀ，把分数填进预分配矩阵，不拼 KV 历史。
    # 按 query 整批算（M=tq）是关键：逐 query 逐块重读 K 会把 K 的读放大
    # tq 倍；整批仍只读一遍，与改动前是同一份流量。
    scores = np.empty((tq, hist_len), dtype=np.float16)
    for start, rows, k_block in _iter_kv_blocks(
            hal, owner, entry["k_off"], geo, table, hist_len,
            head_dim, slot_tokens, np_dtype):
        dot = matmul(q_head, k_block.T).astype(np.float16).astype(np.float32)
        scores[:, start:start + rows] = (dot * scale).astype(np.float16)

    # 掩码与 softmax 仍逐行，与改动前逐元素同一口径：`pim.mask` 一次、
    # `pim.softmax` 一次。全局 softmax 要看整行分数，所以分数矩阵仍按行
    # 保留——它是 O(tq·hist)，不含 KV 的 head_dim 那一维。
    weights = np.empty((tq, hist_len), dtype=np.float16)
    for t in range(tq):
        # 图上的掩码只有在长度与分数一致时才用得上：分数含 KV 历史，
        # 而图上的掩码只覆盖当前 query，短一截时补零会把历史位置当成可见，
        # 结果就错了。长度对不上就退回按位置重算。
        if graph_mask is not None and graph_mask.shape[-1] == hist_len:
            # 掩码覆盖整段历史时按绝对位置取行（第 t 行 = 位置 pos+t）。
            row = graph_mask.reshape(-1, hist_len)
            mask_row = row[min(pos + t, row.shape[0] - 1)].astype(scores.dtype)
        else:
            # 第 t 行是绝对位置 pos+t，可见到它自己为止；分块 prefill 时
            # pos>0，前半段历史已在 KV 里。补齐行（pos+t 越界）只算不用，
            # 按全部可见处理。解码（tq=1）时 pos=hist_len-1，同样成立。
            mask = prefill_mask(hist_len, hist_len)
            mask_row = mask[min(pos + t, hist_len - 1)]
        weights[t] = softmax(add_mask(scores[t], mask_row).astype(np.float32))

    # 第二遍：逐物理块算 PV，f32 累加后合并；V 历史同样不落地。
    # 每块乘积先落 f16 再加进 f32 累加器：多块历史下这次取整会进入下一块
    # 的累加输入，融合内核的 `roundF16(blockProduct)` 是同一条边界。
    acc = np.zeros((tq, head_dim), dtype=np.float32)
    for start, rows, v_block in _iter_kv_blocks(
            hal, owner, entry["v_off"], geo, table, hist_len,
            head_dim, slot_tokens, np_dtype):
        product = matmul(
            weights[:, start:start + rows], v_block).astype(np.float16)
        acc += product.astype(np.float32)
    return acc


def _compiled_paged_attn(q_shape: tuple[int, int], cache_elems: int,
                         max_blocks: int, slot_tokens: int, slot_elems: int,
                         scale: float, *, ctx: _OpContext | None = None):
    """按一个头的几何编一个 `pim.paged_attn`；工具链不在位时返回 None。

    内核的输入是槽池与块表的裸指针，所以缓存键只需形状与槽几何——同一台
    DPU 上所有层、所有头、所有步共用同一个内核，层与头的差别只是调用时
    给的 `k_off` / `v_off`。
    """
    key = (ctx, "paged_attn", q_shape, cache_elems, max_blocks,
           slot_tokens, slot_elems, scale)
    if key in _COMPILED_KERNEL_CACHE:
        return _COMPILED_KERNEL_CACHE[key]

    from contracts.op_contract import DEFAULT_HARDWARE_CONFIG, OpCompileRequest
    from opcompiler_bridge.driver import (
        ToolchainUnavailable, compile_op, load_kernel)

    try:
        result = compile_op(OpCompileRequest(
            op="paged_attn",
            arg_shapes=[q_shape, (cache_elems,), (max_blocks,)],
            hardware=(ctx or DEFAULT_OPS_CONTEXT).hardware, dtype="float16",
            slot_tokens=slot_tokens, slot_elems=slot_elems, scale=scale,
        ))
    except ToolchainUnavailable:
        _COMPILED_KERNEL_CACHE[key] = None
        return None
    fn = load_kernel(result)
    _COMPILED_KERNEL_CACHE[key] = fn
    return fn


def _iter_kv_blocks(hal, owner: int, plane_off: int, geo: dict,
                    block_table: np.ndarray, n_tokens: int, head_dim: int,
                    slot_tokens: int, np_dtype):
    """按逻辑块顺序逐块读出 K 或 V 的一段，不拼成整条历史。

    物理槽由块表间接给出，只读到覆盖 `n_tokens` 为止，表尾的 `-1` 不会被读。
    调用方逐块算完即丢，峰值只占一个块。
    """
    for block in range(len(block_table)):
        start = block * slot_tokens
        if start >= n_tokens:
            break
        rows = min(slot_tokens, n_tokens - start)
        slot = _physical_slot(block_table, block, int(geo["pool_slots"]), owner)
        offset = plane_off + slot * geo["slot_bytes"]
        yield start, rows, hal.read_local(owner, offset, (rows, head_dim), np_dtype)


def unsqueeze_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten.unsqueeze.default(x, dim)`：在 dim 处插一根长度为 1 的轴。

    插轴不改元素，走 `pim.reshape`；镜像是 `expand_dims`。
    """
    args = _read_tensor_args(hal, dpu_id, cmd)
    x, dim = args[0], int(args[1])
    axis = dim if dim >= 0 else x.ndim + dim + 1
    out_shape = x.shape[:axis] + (1,) + x.shape[axis:]
    fn = _compiled_view("reshape", [tuple(x.shape), out_shape], ctx=_ctx_of(cmd))
    if fn is None:
        record_route("reshape", "fallback")
        _write_result(hal, dpu_id, cmd, np.expand_dims(x, dim))
        return
    record_route("reshape", "hit")
    out = np.zeros(out_shape, dtype=np.float16)
    fn(ctypes.c_void_p(np.ascontiguousarray(x, np.float16).ctypes.data),
       ctypes.c_void_p(out.ctypes.data))
    _write_result(hal, dpu_id, cmd, out)


def convert_kernel(hal, dpu_id: int, cmd) -> None:
    """`aten.to.dtype` / `to.dtype_layout`：只换元素类型。

    `to.dtype` 的目标类型是第二位置实参；`to.dtype_layout` 走 kwargs，
    命令编码只收位置实参，那种形态按输出缓冲的 dtype 转。
    """
    args = _read_tensor_args(hal, dpu_id, cmd)
    x = args[0]
    if len(args) >= 2 and args[1] is not None and not isinstance(args[1], np.ndarray):
        dtype = _NP_DTYPE[str(args[1])]
    else:
        out = cmd.payload.get("dtype", "float32")
        key = f"torch.{out}" if not str(out).startswith("torch.") else str(out)
        dtype = _NP_DTYPE.get(key, np.dtype(out))
    _write_result(hal, dpu_id, cmd, convert(x, dtype, ctx=_ctx_of(cmd)))


def convert(source: np.ndarray, dtype, *, ctx: _OpContext | None = None) -> np.ndarray:
    """换元素类型：编译内核优先，`astype` 兜底。

    `pim.convert` 的源侧按 fp16 读（相位缓冲按 fp16 落盘），所以只有 fp16
    输入才走编译内核；别的 dtype 没有对应的内核形态，退回同一个语义的
    `astype`。

    两侧类型相同就是恒等，**不编**：图上 `to.dtype` 有一半是这种空转（同一个
    类型再转一次），而 `pim.convert` 的 verifier 明确拒绝同类型——那不是一次
    转换，硬发出去只会得到一个语义上不存在的算子。
    """
    if np.dtype(dtype) == source.dtype:
        return source
    fn = _compiled_convert(source.shape, source.dtype.name, np.dtype(dtype).name, ctx=ctx)
    if fn is None:
        record_route("convert", "fallback")
        return kernels_pim.convert(source, dtype)
    record_route("convert", "hit")
    src = np.ascontiguousarray(source)
    out = np.zeros(src.shape, dtype=dtype)
    fn(ctypes.c_void_p(src.ctypes.data), ctypes.c_void_p(out.ctypes.data))
    return out


def _compiled_convert(shape: tuple[int, ...], source: str, target: str, *, ctx: _OpContext | None = None):
    """按形状与两侧类型编一个 `pim.convert`；没有对应形态时返回 None。"""
    supported = ("float16", "float32", "int8", "int32", "int64")
    if source not in supported or target not in supported or source == target:
        return None
    key = (ctx, "convert", tuple(shape), source, target)
    if key in _COMPILED_KERNEL_CACHE:
        return _COMPILED_KERNEL_CACHE[key]

    from contracts.op_contract import DEFAULT_HARDWARE_CONFIG, OpCompileRequest
    from opcompiler_bridge.driver import (
        ToolchainUnavailable, compile_op, load_kernel)

    try:
        result = compile_op(OpCompileRequest(
            op="convert", arg_shapes=[tuple(shape)],
            hardware=(ctx or DEFAULT_OPS_CONTEXT).hardware, dtype=source,
            out_dtype=target,
            shard=(ctx or DEFAULT_OPS_CONTEXT).shard,
            elem_strides=(ctx or DEFAULT_OPS_CONTEXT).elem_strides,
            mram_offset=(ctx or DEFAULT_OPS_CONTEXT).mram_offset,
            align_bytes=(ctx or DEFAULT_OPS_CONTEXT).align_bytes,
        ))
    except ToolchainUnavailable:
        _COMPILED_KERNEL_CACHE[key] = None
        return None
    fn = load_kernel(result)
    _COMPILED_KERNEL_CACHE[key] = fn
    return fn


_NP_DTYPE = {
    "torch.int8": np.int8,
    "torch.float16": np.float16,
    "torch.float32": np.float32,
}


@dataclass(frozen=True)
class KernelEntry:
    """一个 aten 目标的实现：numpy 镜像 + 可选的编译内核。

    `mirror` 任何形状都能跑，是"缺名字就报错"这条判据的落点——设备侧算子少了
    它，后端 `submit` 时就会找不到内核。`compiled` 是本模块里编译包装的函数名，
    有值表示这个名字有算子编译器编出来的 `.so` 可用。
    """

    mirror: Callable
    compiled: str | None = None


# 设备侧算子的持有表：aten 目标 -> 一对实现。缺名字时后端 `submit` 找不到
# 内核，直接失败，所以设备侧算子必须都在这张表里。
#
# `compiled=None` 表示这个名字目前走 numpy 镜像。视图、切片、cat 这些没有
# 对应的编译内核；加、乘、减、softmax、掩码、动态量化、gather 在各自的内核
# 函数里调 `compile_op`，不经过这个字段。
_LINEAR = str(torch.ops.aten.linear.default)

_KERNELS = {
    _LINEAR: KernelEntry(linear_kernel, "compiled_linear_kernel"),
    str(torch.ops.aten.add.Tensor): KernelEntry(add_kernel),
    str(torch.ops.aten.mul.Tensor): KernelEntry(mul_kernel),
    str(torch.ops.aten.sub.Tensor): KernelEntry(sub_kernel),
    str(torch.ops.aten.div.Tensor): KernelEntry(div_kernel),
    str(torch.ops.aten.tanh.default): KernelEntry(tanh_kernel),
    # RMSNorm 拆开后的三步、RoPE 的取负、MLP 的 SiLU——原来这些全落在主机上。
    str(torch.ops.aten.pow.Tensor_Scalar): KernelEntry(pow_kernel),
    str(torch.ops.aten.mean.dim): KernelEntry(mean_dim_kernel),
    str(torch.ops.aten.rsqrt.default): KernelEntry(rsqrt_kernel),
    str(torch.ops.aten.neg.default): KernelEntry(neg_kernel),
    str(torch.ops.aten.silu.default): KernelEntry(silu_kernel),
    str(torch.ops.aten.relu.default): KernelEntry(_unary(lambda x: np.maximum(x, 0.0), "relu")),
    str(torch.ops.aten.sigmoid.default): KernelEntry(
        _unary(lambda x: 1.0 / (1.0 + np.exp(-x)), "sigmoid")),
    str(torch.ops.aten.exp.default): KernelEntry(_unary(np.exp, "exp")),
    str(torch.ops.aten.sqrt.default): KernelEntry(_unary(np.sqrt, "sqrt")),
    str(torch.ops.aten.reciprocal.default): KernelEntry(_unary(np.reciprocal, "reciprocal")),
    # 算子级 mnemonic 对应的 aten（方案 4.8 的映射表）。
    str(torch.ops.aten.matmul.default): KernelEntry(matmul_kernel),
    str(torch.ops.aten.bmm.default): KernelEntry(matmul_kernel),
    str(torch.ops.aten._softmax.default): KernelEntry(softmax_kernel),
    str(torch.ops.aten.masked_fill.Tensor): KernelEntry(masked_fill_kernel),
    str(torch.ops.aten.where.self): KernelEntry(where_kernel),
    str(torch.ops.aten.split.Tensor): KernelEntry(split_heads_kernel),
    str(torch.ops.aten.slice.Tensor): KernelEntry(slice_kernel),
    str(torch.ops.aten.cat.default): KernelEntry(concat_kernel),
    str(torch.ops.aten.embedding.default): KernelEntry(gather_kernel),
    str(torch.ops.aten.scaled_dot_product_attention.default): KernelEntry(sdpa_kernel),
    # `alias` 是视图，数值上恒等传递。量化是权重侧的事。
    str(torch.ops.aten.alias.default): KernelEntry(dynamic_quant_kernel),
    str(torch.ops.aten.view.default): KernelEntry(reshape_kernel),
    str(torch.ops.aten.reshape.default): KernelEntry(reshape_kernel),
    str(torch.ops.aten.transpose.int): KernelEntry(transpose_int_kernel),
    str(torch.ops.aten.permute.default): KernelEntry(transpose_kernel),
    str(torch.ops.aten.unsqueeze.default): KernelEntry(unsqueeze_kernel),
    str(torch.ops.aten.to.dtype): KernelEntry(convert_kernel),
    str(torch.ops.aten.to.dtype_layout): KernelEntry(convert_kernel),
    # 分块把低精度提升到 float32 用的是这个，与 to.dtype 一样只换元素类型。
    str(torch.ops.aten._to_copy.default): KernelEntry(convert_kernel),
    # 融合命令是非 aten 名字：执行计划把 RMSNorm 链接成一条命令。
    RMS_NORM_KERNEL: KernelEntry(rmsnorm_kernel),
    # exact_dispatch 的行级路由也是非 aten 名字：运行时按 MoE 节点下发，
    # 语义登记在 op_semantics（同 paged_attn 口径）。
    GATHER_ROWS_KERNEL: KernelEntry(gather_rows_kernel),
    SCATTER_ADD_KERNEL: KernelEntry(scatter_add_kernel),
}
# 下面这些 aten 目标 **故意不在表里**：它们仍在主机侧口径里，放进这张表
# 就是按构造永不执行的死代码。反向闭合测试
# `test_no_kernel_is_registered_for_a_host_only_op` 守着这条。
#
#
#   view / reshape / transpose / permute / unsqueeze / to.dtype
#              已下设备（见 `_KERNELS`）。
# `concat_kernel` / `slice_kernel` / `gather_kernel` 仍留给算子编译器按
# mnemonic 调，不经过这张 aten 表。
# MoE 门控选择 `where.ScalarOther`/`ne.Scalar` 按 `graph/partition.HOST_ONLY`
# 留在主机闭包，没有设备内核，也不在这张表里。


def register_all(hal, *, use_compiled_linear: bool = False) -> None:
    """向后端注册白名单内核。

    注册的是镜像；`use_compiled_linear` 只管线性的位置，开着就换成 A 路编出来的
    `compiled_linear_kernel`——`test_opcompiler_linear.py` 要同时跑这两种对拍。
    其余名字的编译内核不受它控制：那条路没有"A 路对照"这回事。
    """
    for name, entry in _KERNELS.items():
        compiled = entry.compiled
        if name == _LINEAR and not use_compiled_linear:
            compiled = None
        hal.register_kernel(name, globals()[compiled] if compiled else entry.mirror)
