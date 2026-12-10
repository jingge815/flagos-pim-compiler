"""将算子编译请求转换为可由 `ctypes` 加载的共享库。"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import threading
import re
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from contracts.op_semantics import oplevel_ops
from contracts.op_contract import (
    DEFAULT_HARDWARE_CONFIG,
    OpCompileRequest,
    OpCompileResult,
    PIMHardwareConfig,
    flatten_leading_dims,
    flatten_shard_dim,
)
from genesim_bridge.paths import flagtree_prefix, pim_options
from contracts import mlir_layout
from opcompiler_bridge.oplevel_kernel import (
    _CONTRACT_DTYPES,
    concat_kernel,
    convert_kernel,
    reduce_kernel,
    dynamic_quant_kernel,
    eltwise_kernel,
    gather_kernel,
    kv_cache_kernel,
    lut_kernel,
    mask_kernel,
    matmul_kernel,
    normalize_kernel,
    paged_attn_kernel,
    reshape_kernel,
    rope_kernel,
    softmax_kernel,
    split_heads_kernel,
    transpose_kernel,
)

# 保存按编译请求区分的共享库缓存。
_CACHE_DIR = Path(
    os.environ.get(
        "OPCOMPILER_CACHE_DIR",
        str(Path(__file__).resolve().parent.parent / ".opcompiler_cache"),
    )
)

# 匹配生成的 C 函数名和裸指针参数。
_SIG_RE = re.compile(r"void\s+(\w+)\s*\(([^)]*)\)")
# 按值标量参数，带不带形参名都算：`int32_t` 或 `int32_t v3`。
_SCALAR_PARAM_RE = re.compile(
    r"^(int(?:8|16|32|64)_t|float|double)(?:\s+\w+)?$")
_PARAM_RE = re.compile(r"^\s*(\w+)\s*\*\s*\w+\s*$")

_CTYPE_BY_C_ELEM = {
    "float": ctypes.c_float,
    "double": ctypes.c_double,
    "int16_t": ctypes.c_int16,   # f16 存储：C 里没有可移植的 half，见新 pass
    "int8_t": ctypes.c_int8,     # 量化输出
    "int32_t": ctypes.c_int32,
    "int64_t": ctypes.c_int64,
}

class ToolchainUnavailable(RuntimeError):
    """算子编译器的工具链不在位（`triton-opt` / `mlir-translate` 缺失或没有 PIM pass）。

    单独一个类型，是为了让调用方能把「这台机器上编不了」与「这个算子编错了」
    分开处理（评审 20260923 的 P1-5）。`runtime/kernels.py` 原来对 softmax
    捕获 `(ValueError, NotImplementedError, RuntimeError)` 三类一起回退镜像，
    于是「编译失败」和「编译成功且与镜像一致」给出同一个结果——那条对拍判据
    在编译静默失败时照样通过，因为两边比的是同一份镜像。

    环境缺失是真实边界（CI 上可能没重建 FlagTree），所以它该回退；
    其余一律往上抛。
    """


# 算子级（B 路）能编的 mnemonic。与 A 路是两条不同的入口：那条从 Triton
# kernel 出发经 TTIR 与显式 DMA，这条从整算子级 PIM IR 出发，没有 DMA。
# 图上 14 类设备侧算子各自的 mnemonic。缺一个名字 = 那个算子执行失败，
# 而不是悄悄跑回主机 numpy：静默回退会让「两端对齐」这个判据失去意义。
_OPLEVEL_OPS = oplevel_ops()

# 将存储数据类型映射为 Triton 实参的 PyTorch 数据类型。
_TORCH_DTYPES: dict[str, object] = {}


def _torch_dtypes() -> dict:
    global _TORCH_DTYPES
    if not _TORCH_DTYPES:
        import torch

        _TORCH_DTYPES = {"float16": torch.float16, "float32": torch.float32}
    return _TORCH_DTYPES


def triton_opt_path() -> Path:
    """返回带有 PIM 降级 pass 的 ``triton-opt`` 路径；OPCOMPILER_TRITON_OPT 覆盖。"""
    override = os.environ.get("OPCOMPILER_TRITON_OPT")
    if override:
        return Path(override)
    return flagtree_prefix() / "build" / "flagtree-cmake" / "bin" / "triton-opt"


def _mlir_translate() -> Path:
    return flagtree_prefix() / "llvm-7d5de303" / "bin" / "mlir-translate"


# 指纹要覆盖的内核源文件：kernel_src 是 A 路，oplevel_* 是 B 路。漏掉后两份时，
# 改了 convert 类型表或 eltwise dtype 也不会让指纹失效。
_FINGERPRINT_SOURCE_FILES = ("kernel_src.py", "oplevel_kernel.py",
                             "oplevel_emitter.py")


def _compiler_fingerprint() -> str:
    """内核源码与降级工具链的内容摘要，让缓存随编译器一起失效。

    缓存键原先只含请求参数。改了内核源码或 FlagTree 的降级 pass 之后，磁盘上的
    `.pimir.mlir` 与 `.so` 不会被判失效，新的形状请求可能命中旧内核编出来的
    产物。这里全部按**内容**计算，不只看文件大小或修改时间：同尺寸同时间戳的
    替换二进制也能被发现。

    工具链内容在一个进程内只算一次：已加载的 `libtriton.so` 本来就不能中途
    刷新，工具变化必须新起进程，摘要跟着进程走即可。
    """
    digest = hashlib.sha256()
    for name in _FINGERPRINT_SOURCE_FILES:
        digest.update(Path(__file__).with_name(name).read_bytes())
    digest.update(Path(mlir_layout.__file__).read_bytes())
    digest.update(_tool_content_digest().encode())
    return digest.hexdigest()[:16]


@lru_cache(maxsize=1)
def _tool_content_digest() -> str:
    """实际编译/翻译/链接工具的内容摘要；每个进程只算一次。"""
    digest = hashlib.sha256()
    # 降级 pass 编进两份产物：`triton-opt` 给离线编译用，`libtriton.so` 是
    # 进程内实际加载的那份。只盯其中一个，另一个被单独重编时缓存不会失效，
    # 运行时就会拿旧内核的产物去对拍。
    for tool in (triton_opt_path(), _loaded_libtriton(),
                 _mlir_translate(), _gcc()):
        if tool is not None and tool.is_file():
            digest.update(tool.read_bytes())
    return digest.hexdigest()


def _content_digest(path: Path) -> str:
    """流式计算文件内容 sha256，十六进制串定长，拼接进摘要无歧义。"""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bundle_identity_fingerprint() -> str:
    """束身份原料用的算子编译器指纹：只按文件内容，跨机重算一致。

    `_compiler_fingerprint` 掺了工具链文件的 st_mtime_ns，重装工具链即漂移，
    只配给编译缓存键。束身份要求同一份源码与工具链在任何机器上得到同一
    身份（需求第四章），这里只拼各文件内容的 sha256，不含路径与时间戳。
    """
    digest = hashlib.sha256()
    for name in _FINGERPRINT_SOURCE_FILES:
        digest.update(
            _content_digest(Path(__file__).with_name(name)).encode())
    for tool in (triton_opt_path(), _loaded_libtriton(),
                 _mlir_translate(), _gcc()):
        if tool is not None and tool.is_file():
            digest.update(_content_digest(tool).encode())
    return digest.hexdigest()[:16]


def _loaded_libtriton() -> Path | None:
    """进程实际加载的 `libtriton.so`。导入失败时返回 None，指纹只看工具链。"""
    try:
        import triton
    except ImportError:
        return None
    return Path(triton.__file__).parent / "_C" / "libtriton.so"


def _gcc() -> Path | None:
    """实际参与编译 C 文本的 gcc；解析失败时返回 None。"""
    import shutil

    override = os.environ.get("CC")
    if override:
        resolved = shutil.which(override)
        return Path(resolved) if resolved else Path(override)
    resolved = shutil.which("gcc")
    return Path(resolved) if resolved else None


def _file_digest(path: Path | None) -> tuple[str | None, str | None]:
    if path is None or not path.is_file():
        return None, None
    return str(path.resolve()), hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def _tool_identity() -> dict:
    """降级、翻译、进程内库与末段链接工具的内容身份。

    工具内容在一个进程内只读一次；产物核对与身份导出共用同一份摘要。
    """
    tools = {
        "triton_opt": triton_opt_path(),
        "libtriton": _loaded_libtriton(),
        "mlir_translate": _mlir_translate(),
        "gcc": _gcc(),
    }
    identity = {}
    for name, path in tools.items():
        resolved, digest = _file_digest(path)
        identity[name] = {"path": resolved, "sha256": digest}
    return identity


_COMPILE_SOURCE_DIRS = (
    "contracts", "graph", "comm", "memory", "runtime",
    "opcompiler_bridge", "genesim_bridge",
)


def _graph_source_digest() -> str:
    """参与编译的图/算子源码内容摘要；未提交改动也会改变身份。"""
    root = Path(__file__).resolve().parent.parent
    digest = hashlib.sha256()
    for name in _COMPILE_SOURCE_DIRS:
        for path in sorted((root / name).rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(path.read_bytes())
    digest.update((root / "paths.json").read_bytes())
    return digest.hexdigest()


def compiler_identity() -> dict:
    """图编译器显式写进产物的内容身份，供 GeneSim 在外置目录消费。

    身份只由源码与工具内容决定，不依赖产物所在路径，也不以 HEAD 或
    dirty 标记代替未提交内容。
    """
    root = Path(__file__).resolve().parent.parent
    try:
        prefix = flagtree_prefix()
    except Exception:
        prefix = None
    return {
        "version": 1,
        "graph_compiler": {
            "root": str(root),
            "source_sha256": _graph_source_digest(),
            "source_dirs": list(_COMPILE_SOURCE_DIRS),
        },
        "flagtree": {"prefix": None if prefix is None else str(prefix)},
        "tools": _tool_identity(),
        "compiler_fingerprint": _compiler_fingerprint(),
    }


def _cache_key(request: OpCompileRequest) -> str:
    # 缓存键包含数据类型、目标类型、tasklet 数、组大小和硬件配置。
    # `out_dtype` 必须在内：`convert` 的 f16→i8 与 f16→f32 只有这一位不同，
    # 漏掉它两条请求会落到同一个 `.so` 上——而 `ctypes.CDLL` 按路径缓存句柄，
    # 第二次 `load_kernel` 拿到的是第一份的代码，数值全错而形状全对。
    payload = (
        f"{request.op}:{request.arg_shapes}:{request.dtype}:"
        f"{request.num_tasklets}:{request.group_size}:{request.activation}:"
        f"{request.variant}:{request.tail_card_value}:{request.sf_multiplier}:"
        f"{request.out_dtype}:"
        f"{request.hardware.to_payload()}:"
        # `shard` 必须在内：它改变下发文本（多 DPU 时加硬件属性与
        # `dpusPerDevice` 编码）。漏掉它，先编的单 DPU 与后来的 tp2 会落到同
        # 一份 `.so` 与同一份 pimir 上，多 DPU 请求拿回不带编码的旧文本 ——
        # P1-1 的「多 DPU 时 dpusPerDevice 出现」在热缓存上静默不成立。
        f"{request.shard}"
        # `elem_strides` 决定 `order`，`mram_offset` / `align_bytes` 决定 DMA 的
        # 起始地址与步幅，三者都是下发文本的一部分，漏掉就会拿回旧文本。
        f"{request.elem_strides}:{request.mram_offset}:{request.align_bytes}:"
        # 编译器指纹放末尾：前面几位不变时，换编译器仍会得到不同的键。
        f"{_compiler_fingerprint()}"
    ).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def _matmul_extents(request: OpCompileRequest) -> tuple[int, int, int]:
    """返回 linear 的 `(M, N, K)`，并校验 x 与权重的 K 维一致。"""
    if len(request.arg_shapes) != 2:
        raise ValueError(
            f"linear 契约要求 arg_shapes=[x.shape, weight.shape]，收到: "
            f"{request.arg_shapes!r}"
        )
    m, k = flatten_leading_dims(request.arg_shapes[0])
    n, k2 = request.arg_shapes[1]
    if k != k2:
        raise ValueError(
            f"x 和 weight 的 K 维不一致: x.shape={request.arg_shapes[0]!r} "
            f"weight.shape={request.arg_shapes[1]!r}"
        )
    return m, n, k


def _kernel_launcher(request: OpCompileRequest):
    if request.op != "linear":
        raise NotImplementedError(
            f"opcompiler_bridge 第一期只覆盖 linear，收到: {request.op!r}"
        )
    # 将输入前导维合并为 M，权重保持二维。
    m, n, k = _matmul_extents(request)
    if k < 16:
        raise ValueError(
            f"tl.dot 要求 K>=16（Triton 自身对 tensor-core 输入的硬约束），"
            f"收到 K={k}。llama2-7b 的真实 K 远超这个下限，仅在自验证等极小 "
            f"shape 测试时可能触发。"
        )
    # M、K、N 都按分块遍历，最后一块由掩码处理，不再要求维度是 2 的幂
    # 或能被分块整除。
    from contracts.fusion_contract import LINEAR_TAIL_ACTIVATIONS

    if (request.activation is not None
            and request.activation not in LINEAR_TAIL_ACTIVATIONS.values()):
        raise ValueError(
            f"A 路 linear 不支持折入 activation={request.activation!r}，"
            f"可折的是 {sorted(LINEAR_TAIL_ACTIVATIONS.values())}")
    from .kernel_src import make_kernel_launcher

    return make_kernel_launcher(m, k, n, request.activation)


_TRITON_DTYPE_BY_NAME = {"float16": "fp16", "float32": "fp32"}


def _make_ttir(request: OpCompileRequest) -> str:
    """编译目标形状并返回 TTIR 文本。

    有 GPU 时走原生路径（真实 launch 取 `asm["ttir"]`）；没有 GPU 时走
    `cpu_host.make_ttir` 的纯前端路径。TTIR 是 AST → IR 的产物，本来就不需要设备，
    两条路径产出的 pim mlir 一致（同形状同硬件参数下 sha256 相同，见
    `opcompiler_bridge/cpu_host.py` 的说明）。

    保留原生路径而不是一律走前端：有卡时 `asm["ttir"]` 是 Triton 自己维护的口径，
    跟着上游演进最稳妥；前端路径要自己拼 signature 和特化，是无卡机器的补偿实现。
    """
    from .cpu_host import gpu_hardware_present

    m, k = flatten_leading_dims(request.arg_shapes[0])
    n, _ = request.arg_shapes[1]
    dtypes = _torch_dtypes()
    if request.dtype not in dtypes:
        raise ValueError(
            f"opcompiler_bridge 只支持 float16/float32 存储（新 pass 的 "
            f"checkElementType 同样），收到 dtype={request.dtype!r}"
        )

    if not gpu_hardware_present():
        return _make_ttir_without_gpu(request, m, k, n)

    import torch

    launch = _kernel_launcher(request)
    torch_dtype = dtypes[request.dtype]
    x = torch.empty((m, k), dtype=torch_dtype, device="cuda")
    w = torch.empty((n, k), dtype=torch_dtype, device="cuda")
    out = torch.empty((m, n), dtype=torch_dtype, device="cuda")
    compiled = launch(x, w, out)
    return compiled.asm["ttir"]


def _make_ttir_without_gpu(
    request: OpCompileRequest, m: int, k: int, n: int
) -> str:
    """无 GPU 机器上的 TTIR：不构造设备张量，直接前端编译。"""
    from .cpu_host import make_ttir
    from .kernel_src import NUM_STAGES, linear_kernel, pick_blocks

    _kernel_launcher(request)
    block_m, block_n, block_k = pick_blocks(k, n, m)
    elem = _TRITON_DTYPE_BY_NAME[request.dtype]
    return make_ttir(
        linear_kernel,
        signature={
            "x_ptr": f"*{elem}",
            "w_ptr": f"*{elem}",
            "out_ptr": f"*{elem}",
            "M": "constexpr",
            "K": "constexpr",
            "N": "constexpr",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
            "BLOCK_K": "constexpr",
            "ACTIVATION": "constexpr",
        },
        constexprs={
            "M": m, "K": k, "N": n,
            "BLOCK_M": block_m, "BLOCK_N": block_n, "BLOCK_K": block_k,
            "ACTIVATION": request.activation or "none",
        },
        num_stages=NUM_STAGES,
    )


def _run_triton_opt(ttir: str, hardware: PIMHardwareConfig,
                    shard=None,
                    elem_strides: tuple[int, ...] = (),
                    mram_offset: int = 0,
                    align_bytes: int = 0,
                    full_m: int = -1, full_n: int = -1,
                    full_k: int = -1) -> tuple[str, str]:
    """将 TTIR 转换为 PIM IR 和 EmitC 文本，两者都返回。

    分两次调用 `triton-opt`，而不是把五个 pass 串成一条命令：pim mlir 是
    `-pim-lower-to-emitc` 的输入，串起来跑就只剩最后的 EmitC，中间态拿不到。
    拆开后多一次进程启动，换来的是 pim mlir 文本——GeneSim 的代价模型要靠它
    拿到真实分块和 DMA 结构（见 genesim_bridge/ir_cost.py 的 analyze_ir）。

    两段的产物与合并跑完全一致：pass 顺序没变，只是在中间落了一次盘。
    """
    # 跨 DPU 切分决策先写进 TTIR 模块头：A 路的张量编码由 FlagTree 生成，
    # 那个 builder 把 `dpusPerDevice` 固定为全 1，图编译器碰不到。不写的话
    # `request.shard` 在主算子上被整条丢掉（llama tp2 里 3/4 的带切分命令是
    # linear），正是需求 P1-2 反面判据禁止的「只写不读」。
    # 传进来的 `shard` 已由 `_a_path_shard` 换算到 kernel 的二维坐标系。
    ttir = _with_placement_attr(ttir, shard, rank=_A_PATH_TENSOR_RANK,
                                 elem_strides=elem_strides,
                                 mram_offset=mram_offset,
                                 align_bytes=align_bytes)
    opts = pim_options()
    triton_opt = triton_opt_path()
    if not triton_opt.is_file():
        raise ToolchainUnavailable(
            f"找不到带 pim-lower-to-emitc 的 triton-opt: {triton_opt}\n"
            "需要先在 FlagTree 里重新编译（该 pass 是本次新增，若安装未重建会"
            "缺这个 pass）。"
        )

    # 第一段到 pim mlir：这一层带 !pim.memdesc、pim.dma_load/store 和真实分块。
    # pass 顺序的真源在 pipeline.py，五类优化插在转换与显式 DMA 之间。
    # 目标只取请求级契约，不再读全局 `pim_options()`：后者会让环境把另一套
    # 目标产物写进同一缓存身份，而候选键与续跑身份看不到这条旁路。
    from opcompiler_bridge.pipeline import a_path_passes

    pimir = _run_passes(
        triton_opt, ttir,
        a_path_passes(hardware, target=hardware.compiler_target,
                      full_m=full_m, full_n=full_n, full_k=full_k,
                      optimizations=getattr(hardware, "optimizations", None)),
        "pim mlir",
    )
    # 第二段到 EmitC：后续 mlir-translate 生成 C 的输入。
    emitc = _run_passes(
        triton_opt,
        pimir,
        ["-pim-lower-to-emitc", "-convert-func-to-emitc"],
        "emitc",
    )
    return pimir, emitc


# A 路 kernel 里张量的秩：`_make_ttir` 把 x 压成 (M, K)、权重是 (N, K)、输出是
# (M, N)，全是二维。切分决策的维号必须先换算到这个坐标系再下发。
_A_PATH_TENSOR_RANK = 2


def _a_path_shard(request: OpCompileRequest):
    """把请求里的切分决策换算到 A 路 kernel 的坐标系。

    `request.shard.dim` 是**图张量**输出的维号（llama tp2 的 linear 输出是三维、
    维号是 2），而 kernel 里的张量是压平后的二维。`linear` 保留前导维，所以图输出
    的秩等于 `arg_shapes[0]` 的秩，按这个秩换算。

    不换算的后果是维号越界：FlagTree 的 placement 版 builder 对越界维号静默跳过，
    `dpusPerDevice` 恒为全 1 —— 真实 tp2 主算子的切分决策整条丢掉而无任何诊断。
    """
    shard = request.shard
    if shard is None or shard.num_dpus <= 1:
        return shard
    # 只有 shard 档有维号要换算。`replicate` / `partial` 的 `dim` 恒为 -1
    # （「不按某一维切开」），拿 -1 去换算会被 `flatten_shard_dim` 的范围检查
    # 挡下 —— 那是误报：它们本来就没有轴。
    if shard.kind != "shard":
        return shard
    graph_rank = len(request.arg_shapes[0])
    return replace(shard,
                   dim=flatten_shard_dim(shard.dim, graph_rank))


def _with_placement_attr(ttir: str, shard, *, rank: int,
                           elem_strides: tuple[int, ...] = (),
                           mram_offset: int = 0, align_bytes: int = 0) -> str:
    """把切分决策写进 TTIR 的模块头。没有切分时原样返回。

    Triton 前端出来的 TTIR 模块头是 `module {` 或 `module attributes {...} {`
    两种形态，两种都要能接。

    `rank` 是这个 kernel 里张量的秩，用来把图张量的维号换算过来并挡住越界。

    这是交接点：`convert-triton-to-pim` 读这个属性，把切分决策落进它自己生成的
    每个张量编码的 `dpusPerDevice`，再穿过 `-pim-tile-to-budget` →
    `-pim-explicit-dma` 存活到成本模型与仿真侧。
    """
    attrs = mlir_layout.placement_attribute(
        shard, rank=rank, elem_strides=elem_strides,
        mram_offset=mram_offset, align_bytes=align_bytes)
    if not attrs:
        return ttir                     # 单 DPU：文本与改动前逐字节相同
    joined = ", ".join(attrs)
    marker = "module attributes {"
    index = ttir.find(marker)
    if index >= 0:
        cut = index + len(marker)
        return f"{ttir[:cut]}{joined}, {ttir[cut:]}"
    marker = "module {"
    index = ttir.find(marker)
    if index < 0:
        raise ValueError(f"TTIR 里找不到模块头，无法下发切分决策：\n{ttir[:200]}")
    return (f"{ttir[:index]}module attributes {{{joined}}} {{"
            f"{ttir[index + len(marker):]}")


def _run_passes(triton_opt: Path, input_text: str, passes: list[str],
                stage: str) -> str:
    """跑一遍 `triton-opt`，返回它的输出文本。"""
    with tempfile.NamedTemporaryFile("w", suffix=".mlir", delete=False) as handle:
        handle.write(input_text)
        path = handle.name
    try:
        proc = subprocess.run(
            [str(triton_opt), path, *passes],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"triton-opt {stage} 阶段失败 (exit {proc.returncode}):\n"
                f"{proc.stderr}"
            )
        return proc.stdout
    finally:
        os.unlink(path)


def _module_text(body: str, request: OpCompileRequest) -> str:
    """拼模块头并把四维下发给算子编译器。

    - `pim.target` 必须在：手写的 MLIR 不经过 `convert-triton-to-pim`，
      没有它 Triton 的 tensor 元素数 2 的幂限制会挡下 11008 这类维度。
    - 有跨 DPU 放置决策时补硬件属性与 `#pim.placement`，并把
      `#pim.tasklet_tiled` 编码贴到算子的**结果**类型上。单 DPU 时一个字都不加
      —— 文本与改动前逐字节相同。

    `#pim.placement` 两条路都发：早先只有 A 路发模块级 placement，B 路只贴张量
    编码，于是跨载体漂移校验（`verifyLayoutsMatchPlacement`）在 B 路恒不触发 ——
    它比的是「模块说的」与「编码记的」，少了一边就无从比较。两路都发之后那条
    校验在两条路上都活。
    """
    attrs = [f'pim.target = "{request.hardware.compiler_target}"']
    shard = request.shard
    if shard is not None and shard.num_dpus > 1:
        attrs.extend(mlir_layout.module_attributes(request.hardware))
        # tasklet 数与模块属性同源取 `hardware`：两处若各取一边会互相矛盾
        # （模块头声明 16 个，编码同时声明每 DPU 4 个）。`request.num_tasklets`
        # 只剩缓存键用途，不参与文本生成。
        #
        # 秩从**结果类型文本**数出来，与 `_attach_layout` 同一个来源：B 路的
        # 算子级 IR 不压平形状，但输入输出不同形的算子（gather / reshape /
        # transpose / concat）的结果秩并不等于 `arg_shapes[0]` 的秩 ——
        # 按实参猜会让下发的 placement 与贴上的编码落在两个坐标系上。
        if request.op not in _NO_RESULT_OPS:
            rank = len(_dims_of_type(_result_type_of(body)))
            attrs.extend(mlir_layout.placement_attribute(
                shard, rank=rank, elem_strides=request.elem_strides,
                mram_offset=request.mram_offset,
                align_bytes=request.align_bytes))
            body = _attach_layout(body, shard=shard,
                                  num_tasklets=request.hardware.num_tasklets)
        elif shard.kind != "shard":
            # 没有张量结果的算子没有挂载点（目标缓冲由调用方持有），贴不了编码，
            # 于是 **shard 档一个 placement 都不发**：FlagTree 的跨载体漂移校验
            # 要求 shard 必须有某个张量编码记下切分，没有挂载点却发模块属性等于
            # 自报「切分整条丢失」，整个模块被拒（实测 rc=1）。
            #
            # `replicate` / `partial` 没有这个要求（它们本就不该有任何张量被
            # 切开），仍然要发：这两档与单 DPU 的区别只在模块属性上表达得出，
            # 容量与归约口径要用它。秩按首个实参取 —— 这类算子的切分由调用方
            # 那侧的编码描述，这里只记档位。
            attrs.extend(mlir_layout.placement_attribute(
                shard, rank=max(len(request.arg_shapes[0]), 1),
                elem_strides=request.elem_strides,
                mram_offset=request.mram_offset,
                align_bytes=request.align_bytes))
    from opcompiler_bridge.pipeline import with_budget

    text = f"module attributes {{{', '.join(attrs)}}} {{\n{body}\n}}\n"
    return with_budget(text, request.hardware)


# 把结果写进 memdesc、没有张量结果的算子。`#pim.tasklet_tiled` 是**张量类型的
# 编码**，没有结果类型就没有挂载点，所以这些算子不下发布局编码 —— 它们的目标
# 缓冲由调用方持有，跨 DPU 切分由调用方那侧的编码描述。
#
# 登记成集合而不是「没有 `->` 就跳过」：后者会让将来任何一个漏写结果类型的
# 算子静默不下发编码。不在这张表里而又取不到结果类型的，`_result_type_of`
# 照旧抛错。
_NO_RESULT_OPS = frozenset({"kv_cache"})


def _result_type_of(body: str) -> str:
    """算子结果的张量类型文本（`->` 右边第一个）。

    多结果算子（`dynamic_quant` 的值与标度、`split_heads` 的 32 个头）取第一个：
    切分决策描述的是主输出那块数据。
    """
    arrow = body.find("->")
    if arrow < 0:
        raise ValueError(f"算子正文里没有 `->`，取不到结果类型：\n{body}")
    match = re.search(r"tensor<([^<>]*)>", body[arrow:])
    if match is None:
        raise ValueError(f"算子正文的结果不是张量类型：\n{body}")
    return match.group(0)


def _dims_of_type(type_text: str) -> tuple[int, ...]:
    """从类型文本取形状：`tensor<1x16x4096xf16>` → `(1, 16, 4096)`。

    末段是元素类型（`f16` / `i8`），不是维度，所以只收纯数字段。
    """
    inner = type_text[len("tensor<"):-1].split(",")[0]
    return tuple(int(seg) for seg in inner.split("x") if seg.isdigit())


def _attach_layout(body: str, *, shard, num_tasklets: int) -> str:
    """把布局编码贴到**结果**类型，以及与它同形的那些类型上。

    以结果为准而不是第一个实参：切分决策取自输出的 `shard_map`
    （`runtime/exec_plan_gen._shard_decision_of` 收的是 `out_detail`），
    两者必须同一个坐标系。贴到实参上时，输入输出不同形的算子
    （reshape / transpose / concat / gather）会把决策标到另一块张量的另一根轴上。

    秩也从结果这一段类型文本数出来，不从 `arg_shapes` 取 —— 否则秩与轴各有
    来源，切分维越界时会静默贴到错误的轴上而不是抛错。

    与结果同形的操作数一起贴：同一个算子里形状相同的张量按同一个决策切分
    （`dynamic_quant` 的输入 f16 与输出 i8 就是这种，只差元素类型）。
    不贴的话展开 pass 重建结果类型时编码会整个丢掉，信息传不下去。
    形状不同的操作数不碰：它们各有自己的决策，替它们编一个就是造假值。

    MLIR 要求同值同型，所以每一段类型文本的所有出现处必须一起替换 ——
    只贴形参不贴正文里的用法，`triton-opt` 会以
    「expects different type than prior uses」直接拒绝。
    """
    plain = _result_type_of(body)
    dims = _dims_of_type(plain)
    # 张量编码的 order 固定行主序：B 路没有 pass 读它。排布走模块属性
    # `#pim.placement` 的 order，A 路的 `-pim-explicit-dma` 才读它。
    layout = mlir_layout.tasklet_tiled(dims, shard=shard,
                                       num_tasklets=num_tasklets)
    # 空串 = 这一档没有编码可发（replicate / partial 每台持有完整形状，编码全 1，
    # 与不发逐字节相同）。拼进去会得到 `tensor<...f16, >` 这种空编码槽。
    if not layout:
        return body
    same_shape = {t for t in re.findall(r"tensor<[^<>]*>", body)
                  if _dims_of_type(t) == dims}
    for text in same_shape:
        body = body.replace(text, f"{text[:-1]}, {layout}>")
    return body


def _mlir_matmul(request: OpCompileRequest) -> str:
    """matmul：int8+group_size 走 w4a8 投影，float16 走注意力矩阵乘。"""
    # 两个操作数都是 i8，所以不走下面那条 fp16 检查：int4 按 1 字节/元素
    # 存、符号扩展到 [-8, 7]，相位缓冲那一套与它无关。
    if len(request.arg_shapes) != 2:
        raise ValueError(
            f"matmul 契约要求 arg_shapes=[(M, K), (K, N)]，收到 "
            f"{request.arg_shapes!r}"
        )
    (m, k), (k2, n) = request.arg_shapes
    if k != k2:
        raise ValueError(
            f"matmul 两个操作数的收缩维对不上：{k} != {k2}")
    if request.group_size and k % request.group_size:
        raise ValueError(
            f"收缩维 {k} 不是 group_size {request.group_size} 的整数倍，"
            f"最后一组会短一截"
        )
    # 元素类型由 `dtype` 定：`int8` 是 w4a8 投影（两个操作数都是 i8，
    # int4 按 1 字节/元素存、符号扩展到 [-8, 7]），`float16` 是注意力
    # 那两个矩阵乘（两个操作数都是 fp16 激活，没有权值侧）。
    fp16 = request.dtype in ("float16", "bfloat16")
    if fp16 and request.group_size:
        raise ValueError("fp16 的矩阵乘没有权值侧，不能带 group_size")
    body = matmul_kernel("kernel", m, k, n, request.group_size,
                         activation=request.activation,
                         sf_multiplier=request.sf_multiplier,
                         fp16=fp16)
    return _module_text(body, request)


def _mlir_reduce(request: OpCompileRequest) -> str:
    """reduce：group_size 给归约轴，缺省沿最后一维。"""
    if len(request.arg_shapes) != 1:
        raise ValueError(
            f"reduce 契约要求 arg_shapes=[输入形状]，收到 {request.arg_shapes!r}")
    shape = tuple(request.arg_shapes[0])
    axis = request.group_size if request.group_size is not None else -1
    if axis < 0:
        axis += len(shape)
    if not 0 <= axis < len(shape):
        raise ValueError(f"reduce 的轴 {axis} 超出形状 {shape}")
    body = reduce_kernel("kernel", shape, axis,
                         _CONTRACT_DTYPES[request.dtype])
    return _module_text(body, request)


def _mlir_lut(request: OpCompileRequest) -> str:
    """lut：activation 给查表种类，缺省 silu。"""
    if len(request.arg_shapes) != 1:
        raise ValueError(
            f"lut 契约要求 arg_shapes=[输入形状]，收到 {request.arg_shapes!r}")
    kind = request.activation or "silu"
    body = lut_kernel("kernel", tuple(request.arg_shapes[0]), kind,
                      _CONTRACT_DTYPES[request.dtype])
    return _module_text(body, request)


def _mlir_eltwise(request: OpCompileRequest) -> str:
    """eltwise：kind 给运算种类（add/mul/sub），两槽必须同形。"""
    if len(request.arg_shapes) != 2:
        raise ValueError(
            f"eltwise 契约要求 arg_shapes=[左, 右]，收到 {request.arg_shapes!r}")
    if tuple(request.arg_shapes[0]) != tuple(request.arg_shapes[1]):
        raise ValueError(
            f"eltwise 两槽同形；收到 {request.arg_shapes!r}。广播形态没有"
            f"编译内核——广播索引要按两个形状算，不是一层循环能覆盖的")
    # 运算变体由请求给。缺省是 `add`（残差加那条路径的既有行为），
    # 但 `mul` 必须能表达——门控乘与 RoPE 乘都在图上。
    variant = request.variant or "add"
    if variant not in ("add", "mul", "sub"):
        raise ValueError(
            f"eltwise 只覆盖 add / mul / sub，收到 variant={variant!r}")
    body = eltwise_kernel("kernel", tuple(request.arg_shapes[0]), variant,
                          _CONTRACT_DTYPES[request.dtype])
    return _module_text(body, request)


def _mlir_kv_cache(request: OpCompileRequest) -> str:
    """kv_cache：新值散写进缓存槽；group_size 非 0 表示散写。"""
    # arg_shapes=[新值形状, (缓存元素数,)]；group_size 非 0 表示散写。
    if len(request.arg_shapes) != 2:
        raise ValueError(
            f"kv_cache 契约要求 arg_shapes=[新值形状, (缓存元素数,)]，收到 "
            f"{request.arg_shapes!r}")
    value_shape = tuple(request.arg_shapes[0])
    cache_shape = request.arg_shapes[1]
    if len(cache_shape) != 1:
        raise ValueError(
            f"kv_cache 第二个形状只放缓存元素数，收到 {cache_shape!r}")
    cache_elems = int(cache_shape[0])
    if cache_elems < _prod(value_shape):
        raise ValueError(
            f"缓存 {cache_elems} 个元素装不下一次写的 {_prod(value_shape)} 个")
    # 元素类型跟着请求的 dtype 走：量化后的 KV 是 i8，运行时那条
    # 浮点 KV 路径是 f16。写死 i8 会让后者的元素数差一倍。
    elem = {"float16": "f16", "float32": "f32"}.get(request.dtype, "i8")
    body = kv_cache_kernel("kernel", value_shape, cache_elems,
                           indexed=bool(request.group_size), elem=elem)
    return _module_text(body, request)


def _mlir_paged_attn(request: OpCompileRequest) -> str:
    """paged_attn：一个头的分页注意力；槽几何三字段必须齐且整除。"""
    # arg_shapes=[q 形状, (缓存元素数,), (块表表项数,)]。q 是一个头的
    # `(tokens, head_dim)`：每个头单独调一次，内核缓存才能在头之间共用。
    if len(request.arg_shapes) != 3:
        raise ValueError(
            f"paged_attn 契约要求 arg_shapes=[(tokens, head_dim), "
            f"(缓存元素数,), (块表表项数,)]，收到 {request.arg_shapes!r}")
    q_shape = tuple(request.arg_shapes[0])
    if len(q_shape) != 2:
        raise ValueError(f"paged_attn 的 q 必须是二维，收到 {q_shape!r}")
    cache_elems = int(tuple(request.arg_shapes[1])[0])
    max_blocks = int(tuple(request.arg_shapes[2])[0])
    kv_slot_tokens = request.kv_slot_tokens
    slot_elems = request.slot_elems
    if kv_slot_tokens is None or slot_elems is None or request.scale is None:
        raise ValueError(
            "paged_attn 需要 kv_slot_tokens / slot_elems / scale 三个字段")
    if kv_slot_tokens <= 0 or slot_elems <= 0:
        raise ValueError(
            f"槽几何必须是正数，收到 kv_slot_tokens={kv_slot_tokens}, "
            f"slot_elems={slot_elems}")
    if slot_elems % kv_slot_tokens:
        raise ValueError(
            f"槽元素数 {slot_elems} 不是槽 token 数 {kv_slot_tokens} 的整数倍")
    row_elems = slot_elems // kv_slot_tokens
    if row_elems % q_shape[1]:
        raise ValueError(
            f"一槽一行 {row_elems} 个元素装不下 head_dim {q_shape[1]} 的整头")
    if cache_elems % slot_elems:
        raise ValueError(
            f"缓存 {cache_elems} 个元素不是槽长 {slot_elems} 的整数倍")
    # 内核里的地址是 i32 元素偏移：槽号乘槽长再加平面偏移，最坏接近两倍。
    # 超出就编不下来——静默回绕会把读写落到池子之外。
    if cache_elems > 2**30:
        raise ValueError(
            f"槽池 {cache_elems} 个元素超出 paged_attn 的 i32 寻址范围")
    body = paged_attn_kernel("kernel", q_shape, cache_elems, max_blocks,
                             kv_slot_tokens, slot_elems, request.scale)
    return _module_text(body, request)


def _mlir_split_heads(request: OpCompileRequest) -> str:
    """split_heads：group_size 给头数，沿轴 1（一维输入沿轴 0）。"""
    if len(request.arg_shapes) != 1:
        raise ValueError(
            f"split_heads 契约要求 arg_shapes=[输入形状]，收到 "
            f"{request.arg_shapes!r}")
    shape = tuple(request.arg_shapes[0])
    heads = request.group_size or 0
    if heads <= 0:
        raise ValueError(f"split_heads 需要 group_size 给头数，收到 {heads!r}")
    axis = 1 if len(shape) > 1 else 0
    if shape[axis] % heads:
        raise ValueError(
            f"轴 {axis} 长 {shape[axis]} 分不出 {heads} 个整头")
    body = split_heads_kernel("kernel", shape, axis, heads)
    return _module_text(body, request)


def _mlir_transpose(request: OpCompileRequest) -> str:
    """transpose：arg_shapes=[形状, 轴序]，轴序必须是排列。"""
    if len(request.arg_shapes) != 2:
        raise ValueError(
            f"transpose 契约要求 arg_shapes=[形状, 轴序]，收到 "
            f"{request.arg_shapes!r}"
        )
    shape, axes = request.arg_shapes
    if sorted(axes) != list(range(len(shape))):
        raise ValueError(f"轴序 {axes} 不是 {len(shape)} 维的排列")
    body = transpose_kernel("kernel", tuple(shape), tuple(axes))
    return _module_text(body, request)


def _mlir_reshape(request: OpCompileRequest) -> str:
    """reshape：arg_shapes=[原形状, 新形状]，两侧元素数相同。"""
    if len(request.arg_shapes) != 2:
        raise ValueError(
            f"reshape 契约要求 arg_shapes=[原形状, 新形状]，收到 "
            f"{request.arg_shapes!r}"
        )
    shape, out_shape = request.arg_shapes
    if _prod(shape) != _prod(out_shape):
        raise ValueError(
            f"reshape 两侧元素数必须相同：{_prod(shape)} != {_prod(out_shape)}")
    body = reshape_kernel("kernel", tuple(shape), tuple(out_shape))
    return _module_text(body, request)


def _mlir_concat(request: OpCompileRequest) -> str:
    """concat：group_size 给拼接轴，其余维必须一致。"""
    # 最后一维是轴号；前面若干维是各输入的形状。
    if len(request.arg_shapes) < 2:
        raise ValueError(
            f"concat 契约要求 arg_shapes=[形状0, 形状1, ...] 且 axis 由 "
            f"group_size 之外的字段给；收到 {request.arg_shapes!r}"
        )
    shapes = [tuple(s) for s in request.arg_shapes]
    if request.group_size is None:
        raise ValueError(
            "concat 需要 group_size 给拼接轴，省略会静默沿轴 0 拼")
    axis = request.group_size
    if len({s[:axis] + s[axis + 1:] for s in shapes}) != 1:
        raise ValueError(f"concat 除轴 {axis} 外的维度必须一致：{shapes}")
    body = concat_kernel("kernel", shapes, axis)
    return _module_text(body, request)


def _mlir_convert(request: OpCompileRequest) -> str:
    """convert：out_dtype 给目标元素类型。"""
    if len(request.arg_shapes) != 1:
        raise ValueError(
            f"convert 契约要求 arg_shapes=[输入形状]，收到 "
            f"{request.arg_shapes!r}")
    if not request.out_dtype:
        raise ValueError(
            "convert 契约要求 out_dtype 给出目标元素类型；缺了它降级侧"
            "只能猜一个，而猜错的后果是整块按另一种类型重解释")
    body = convert_kernel("kernel", tuple(request.arg_shapes[0]),
                          request.out_dtype, src_dtype=request.dtype)
    return _module_text(body, request)


def _mlir_mask(request: OpCompileRequest) -> str:
    """mask：分数与掩码两形状。"""
    if len(request.arg_shapes) != 2:
        raise ValueError(
            f"mask 契约要求 arg_shapes=[分数形状, 掩码形状]，收到 "
            f"{request.arg_shapes!r}")
    body = mask_kernel("kernel", tuple(request.arg_shapes[0]),
                       tuple(request.arg_shapes[1]))
    return _module_text(body, request)


def _mlir_normalize(request: OpCompileRequest) -> str:
    """normalize：arg_shapes=[(rows, cols)] 的行归一化。"""
    if len(request.arg_shapes) != 1 or len(request.arg_shapes[0]) != 2:
        raise ValueError(
            f"normalize 契约要求 arg_shapes=[(rows, cols)]，收到 "
            f"{request.arg_shapes!r}")
    rows, cols = request.arg_shapes[0]
    body = normalize_kernel("kernel", rows, cols, cols)
    return _module_text(body, request)


def _mlir_gather(request: OpCompileRequest) -> str:
    """gather：arg_shapes=[表形状, 索引形状]；索引宽度跟 out_dtype。"""
    # 两个输入：表与索引。其余算子只有一个，所以形状校验按算子分。
    if len(request.arg_shapes) != 2:
        raise ValueError(
            f"gather 契约要求 arg_shapes=[表形状, 索引形状]，收到 "
            f"{request.arg_shapes!r}"
        )
    (vocab, hidden), ids_shape = request.arg_shapes
    # 索引宽度跟着请求走：图上的 token id 是 int64，按 int32 读会把
    # 相邻两个 id 的字节拼成一个行号，整张表查错。
    index_dtype = {"int32": "i32", "int64": "i64"}.get(request.out_dtype, "i32")
    body = gather_kernel("kernel", vocab, hidden, _prod(ids_shape),
                         index_dtype=index_dtype)
    return _module_text(body, request)


def _mlir_rope(request: OpCompileRequest) -> str:
    """rope：保留 rank-4，广播沿 head 轴发生。"""
    # 保留 rank-4：广播沿 head 轴发生，压平会把那个轴抹掉。
    if len(request.arg_shapes) != 1 or len(request.arg_shapes[0]) != 4:
        raise ValueError(
            f"rope 契约要求 arg_shapes=[(1, heads, seq, head_dim)]，收到 "
            f"{request.arg_shapes!r}"
        )
    _, heads, seq, head_dim = request.arg_shapes[0]
    body = rope_kernel("kernel", heads, seq, head_dim,
                       tail_card_value=request.tail_card_value)
    return _module_text(body, request)


def _mlir_softmax(request: OpCompileRequest) -> str:
    """softmax：沿最后一维，前导维摊平成行。"""
    *leading, cols = request.arg_shapes[0]
    body = softmax_kernel("kernel", _prod(leading), cols)
    return _module_text(body, request)


def _mlir_dynamic_quant(request: OpCompileRequest) -> str:
    """dynamic_quant：group_size 整分全量元素。"""
    numel = _prod(request.arg_shapes[0])
    group_size = request.group_size
    if not group_size or group_size <= 0 or numel % group_size:
        raise ValueError(
            f"dynamic_quant 需要能整除 {numel} 个元素的 group_size，"
            f"收到 {group_size!r}"
        )
    body = dynamic_quant_kernel("kernel", numel, numel // group_size,
                                group_size)
    return _module_text(body, request)


def _make_oplevel_mlir(request: OpCompileRequest) -> str:
    """按请求拼一小段**算子级** PIM IR。

    与 `_make_ttir` 对称：那条路是「一个算子 = 一段 Triton 源码」，这条路是
    「一个算子 = 一段算子级 MLIR」。文本由 `oplevel_kernel` 出，与图编译器
    `oplevel_emitter` 共用同一份——两条路径编出的 IR 是同一份，GML 与 C 才
    不会各说各话。

    形状约定（压平/不压平）的来由见 `oplevel_kernel` 的模块说明。

    各算子的拼装在 `_mlir_<op>`；本函数只做分发与两段公共守卫，分支顺序即报错优先级。
    """
    if request.op == "matmul":
        return _mlir_matmul(request)
    if request.op == "reduce":
        return _mlir_reduce(request)
    if request.op == "lut":
        return _mlir_lut(request)
    if request.op == "eltwise":
        return _mlir_eltwise(request)
    if request.op == "kv_cache":
        return _mlir_kv_cache(request)
    if request.op == "paged_attn":
        return _mlir_paged_attn(request)
    if request.op == "split_heads":
        return _mlir_split_heads(request)
    if request.op == "transpose":
        return _mlir_transpose(request)
    if request.op == "reshape":
        return _mlir_reshape(request)
    if request.op == "concat":
        return _mlir_concat(request)
    if request.op == "convert":
        return _mlir_convert(request)
    if request.op == "mask":
        return _mlir_mask(request)
    # 尾部五个分支要求 float16 存储：dtype 错误优先于形状错误报告。
    if request.dtype != "float16":
        raise ValueError(
            f"算子级路径只支持 float16 存储（相位缓冲按 fp16 落盘），"
            f"收到 dtype={request.dtype!r}"
        )
    if request.op == "normalize":
        return _mlir_normalize(request)
    if request.op == "gather":
        return _mlir_gather(request)
    if request.op == "rope":
        return _mlir_rope(request)
    if len(request.arg_shapes) != 1:
        raise ValueError(
            f"{request.op} 契约要求 arg_shapes=[输入形状]，收到 "
            f"{request.arg_shapes!r}"
        )
    if request.op == "softmax":
        return _mlir_softmax(request)
    if request.op == "dynamic_quant":
        return _mlir_dynamic_quant(request)
    raise NotImplementedError(
        f"算子级路径还不覆盖 {request.op!r}；已覆盖："
        f"{sorted(_OPLEVEL_OPS)}"
    )


def _run_oplevel_triton_opt(
    mlir_text: str, hardware: "PIMHardwareConfig | None" = None,
) -> tuple[str, str]:
    """算子级 IR 走一遍：融合 → 展开 → 折叠 → CSE → DCE → 分块 → 校验 → 降到 EmitC。

    与 A 路的两次调用同构，只是 pass 列表不同：这条没有 DMA，也就没有
    `convert-triton-to-pim` / `explicit-dma` 两段。显式传入的硬件参数或缺预算
    属性的模块头由 `with_budget` 补上；只拿到文本时沿用模块头已写的预算，
    两者冲突仍由 `with_budget` 拒绝。
    """
    triton_opt = triton_opt_path()
    if not triton_opt.is_file():
        raise ToolchainUnavailable(
            f"找不到带 pim-lower-to-emitc 的 triton-opt: {triton_opt}\n"
            "需要先在 FlagTree 里重新编译。"
        )
    from opcompiler_bridge.pipeline import b_path_passes, with_budget

    mlir_text = with_budget(
        mlir_text,
        _options_hardware(mlir_text) if hardware is None else hardware)
    pimir = _run_passes(triton_opt, mlir_text, b_path_passes(), "pim mlir")
    emitc = _run_passes(
        triton_opt, pimir,
        ["-pim-lower-to-emitc", "-convert-func-to-emitc"],
        "emitc",
    )
    return pimir, emitc


def _options_hardware(mlir_text: str = ""):
    """只拿到 IR 文本、没有请求时用的预算，供补模块属性。

    模块头已写的属性是产这份 IR 的请求留下的，优先沿用；缺失项才取
    `pim_options()`。显式传 hardware 的调用方仍由 `with_budget` 严格校验。
    """
    import types

    from opcompiler_bridge.pipeline import module_budget

    opts = pim_options()
    budget = module_budget(mlir_text)
    return types.SimpleNamespace(
        wram_bytes_per_dpu=budget.get("pim.wram-bytes", opts["pim_wram_bytes"]),
        mram_bytes_per_dpu=budget.get("pim.mram-bytes", opts["pim_mram_bytes"]),
        dma_align=budget.get("pim.dma-align", opts["pim_dma_align"]))


def _prod(shape) -> int:
    result = 1
    for dim in shape:
        result *= dim
    return result


def _translate_to_c(emitc_text: str) -> str:
    mlir_translate = _mlir_translate()
    if not mlir_translate.is_file():
        raise ToolchainUnavailable(f"找不到 mlir-translate: {mlir_translate}")
    proc = subprocess.run(
        [str(mlir_translate), "--mlir-to-cpp"],
        input=emitc_text,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"mlir-translate 失败:\n{proc.stderr}")
    return proc.stdout


def _parse_signature(
    c_source: str,
) -> tuple[str, list[str], list[bool]]:
    """从生成的 C 源码解析函数名、参数元素类型、以及哪些是**按值**标量。

    第三项必须带上：`argtypes` 只记元素类型，`int32_t` 既可能是
    `int32_t*`（缓冲）也可能是 `int32_t`（按值）。丢了这一位，调用方只能
    把标量也按指针塞进去，C 侧读到的就是那个地址的低 32 位。
    """
    match = _SIG_RE.search(c_source)
    if not match:
        raise RuntimeError(
            f"无法从生成的 C 源码中解析出函数签名:\n{c_source}"
        )
    symbol, params_str = match.group(1), match.group(2)
    argtypes: list[str] = []
    by_value: list[bool] = []
    for param in (p.strip() for p in params_str.split(",") if p.strip()):
        # 一条按值标量：步计数器这类，它是个数不是缓冲，传指针反而要调用方
        # 先找地方把它存起来。守卫要挡的是偏移量与 memref descriptor —— 多字段
        # 的聚合类型，那种签名说明降级把地址算错了。
        if m := _SCALAR_PARAM_RE.match(param):
            argtypes.append(m.group(1))
            by_value.append(True)
            continue
        m = _PARAM_RE.match(param)
        if not m:
            raise RuntimeError(
                f"生成的 C 函数签名带有非裸指针参数，超出本 pass 的 ABI 设计"
                f"（不应该出现偏移量或 memref descriptor）: {param!r}\n"
                f"完整签名: {c_source[match.start():match.end()]}"
            )
        elem = m.group(1)
        if elem not in _CTYPE_BY_C_ELEM:
            raise RuntimeError(f"未知的 C 元素类型: {elem!r}（参数 {param!r}）")
        argtypes.append(elem)
        by_value.append(False)
    return symbol, argtypes, by_value


def _read_cached_result(
    so_path: Path, meta_path: Path, pimir_path: Path,
) -> OpCompileResult | None:
    """读取一份完整缓存；并发写入留下的半成品视为未命中。"""
    if (not so_path.is_file() or not meta_path.is_file()
            or not pimir_path.is_file()):
        return None
    try:
        lines = meta_path.read_text().splitlines()
        if len(lines) < 2 or not lines[0] or not lines[1]:
            return None
        symbol, argtypes_str = lines[0], lines[1]
        flags = lines[2] if len(lines) > 2 else ""
        # pim mlir 与 `.so` 一起缓存，命中时直接读回来，成本模型不必重编。
        cached_pimir = pimir_path.read_text()
    except (OSError, UnicodeError):
        return None
    return OpCompileResult(
        so_path=str(so_path),
        symbol=symbol,
        argtypes=argtypes_str.split(","),
        by_value=[c == "1" for c in flags.split(",")] if flags else [],
        pimir=cached_pimir,
        pimir_path=str(pimir_path) if cached_pimir is not None else None,
    )


@contextmanager
def _cache_key_lock(key: str):
    """跨进程串行化同一缓存 key 的编译和缓存读取。"""
    lock_path = _CACHE_DIR / f"{key}.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o664)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _write_cache_text(path: Path, text: str) -> None:
    """原子替换缓存文本，避免读者看到半份 meta 或 pim mlir。"""
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        temporary.write_text(text)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def compile_op(request: OpCompileRequest, *, force: bool = False) -> OpCompileResult:
    """编译算子请求并返回共享库描述，结果按请求参数缓存。"""
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = _cache_key(request)
    so_path = _CACHE_DIR / f"{key}.so"
    meta_path = _CACHE_DIR / f"{key}.meta"
    pimir_path = _CACHE_DIR / f"{key}.pimir.mlir"

    # 锁住整个「检查→编译→发布」事务。不同 key 可以并行；同一 key 的第二个
    # 进程拿锁后再次检查，直接复用第一份完整产物，不会把旧 meta/pimir 与新 .so
    # 拼在一起。force 仍表示即使已有缓存也要重编，但重编过程同样不可交错。
    # 发布一律用原子替换覆盖旧文件：先删再编会让并发读者（已拿到 so_path 正在
    # dlopen 的进程）短暂看到文件缺失。
    with _cache_key_lock(key):
        if not force:
            cached = _read_cached_result(so_path, meta_path, pimir_path)
            if cached is not None:
                return cached
        return _compile_op_uncached(
            request, key, so_path, meta_path, pimir_path)


def _compile_op_uncached(
    request: OpCompileRequest, key: str,
    so_path: Path, meta_path: Path, pimir_path: Path,
) -> OpCompileResult:
    if request.op in _OPLEVEL_OPS:
        # B 路：整算子级 IR → 融合/展开/校验 → EmitC。没有 DMA 可显式化，
        # 所以不走 A 路那三段；降级 pass 是同一个。硬件预算用本次请求的画像。
        mlir_text = _make_oplevel_mlir(request)
        pimir_text, emitc_text = _run_oplevel_triton_opt(
            mlir_text, request.hardware)
    elif request.op == "linear":
        ttir = _make_ttir(request)
        full_m, full_n, full_k = _matmul_extents(request)
        pimir_text, emitc_text = _run_triton_opt(
            ttir, request.hardware, _a_path_shard(request),
            elem_strides=request.elem_strides,
            mram_offset=request.mram_offset, align_bytes=request.align_bytes,
            full_m=full_m, full_n=full_n, full_k=full_k)
    else:
        # 名字不认识就在这里断掉。放到 A 路里面判会让 `arg_shapes[1]` 先解包，
        # 未知名拿到的是 IndexError，看现场只看到"列表越界"，看不出是名字错了。
        raise NotImplementedError(
            f"没有 {request.op!r} 的编译路径：既不在整算子级表"
            f"（{sorted(_OPLEVEL_OPS)}），也不是 A 路的 linear"
        )
    c_source = _translate_to_c(emitc_text)
    symbol, argtypes, by_value = _parse_signature(c_source)

    # 使用进程和线程唯一的临时路径编译共享库。
    tmp_tag = f"{os.getpid()}.{threading.get_ident()}"
    c_path = _CACHE_DIR / f"{key}.{tmp_tag}.c"
    so_tmp_path = _CACHE_DIR / f"{key}.{tmp_tag}.so"
    # 生成的 C 代码需要 `malloc` 和 `free`。
    try:
        # `stdbool.h`：比较运算降出来的是 C 的 `bool`（RoPE 半旋转要按半区选边）。
        c_path.write_text(
            "#include <stdint.h>\n#include <stdlib.h>\n#include <math.h>\n"
            "#include <stdbool.h>\n"
            + c_source)
        proc = subprocess.run(
            # `-lm`：算子级的 LUT 相用 `expf`。glibc 新版已把 libm 并进 libc，
            # 显式带上，老环境也不会漏。
            [str(_gcc() or "gcc"), "-shared", "-fPIC", "-O2",
             "-o", str(so_tmp_path), str(c_path), "-lm"],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"gcc 编译生成的 C 失败:\n{proc.stderr}")
        os.replace(so_tmp_path, so_path)
    finally:
        c_path.unlink(missing_ok=True)
        so_tmp_path.unlink(missing_ok=True)  # no-op if os.replace already moved it

    _write_cache_text(meta_path,
        f"{symbol}\n{','.join(argtypes)}\n"
        f"{','.join('1' if v else '0' for v in by_value)}")
    # pim mlir 与 `.so` 一起落盘：下次命中缓存时成本模型直接读它，不必重编。
    _write_cache_text(pimir_path, pimir_text)
    return OpCompileResult(
        so_path=str(so_path),
        symbol=symbol,
        argtypes=argtypes,
        by_value=by_value,
        pimir=pimir_text,
        pimir_path=str(pimir_path),
    )


def load_kernel(result: OpCompileResult):
    """加载共享库并返回已设置参数类型的 ``ctypes`` 函数。"""
    lib = ctypes.CDLL(result.so_path)
    fn = getattr(lib, result.symbol)
    # 按值标量要用它自己的 ctypes 类型：设成 `c_void_p` 会把一个数当指针
    # 传，C 侧读到的就是那个地址的低位。`by_value` 为空（旧产物）时按
    # 全指针处理，与原先一致。
    fn.argtypes = [
        _CTYPE_BY_C_ELEM[t] if by_value else ctypes.c_void_p
        for t, by_value in zip(result.argtypes,
                               result.by_value or [False] * len(result.argtypes))
    ]
    fn.restype = None
    return fn


def _selftest() -> None:
    """编译固定形状的线性算子并与 NumPy 结果比较。"""
    import dataclasses
    import numpy as np

    os.environ.setdefault("FLAGTREE_PIM_NUM_DPUS", "1")
    os.environ.setdefault("FLAGTREE_PIM_NUM_TASKLETS", "1")

    request = OpCompileRequest(
        op="linear",
        arg_shapes=[(2, 16), (4, 16)],
        hardware=dataclasses.replace(
            DEFAULT_HARDWARE_CONFIG, num_dpus=1, num_tasklets=1, mram_bytes_per_dpu=1 << 20
        ),
    )
    result = compile_op(request, force=True)
    print(f"compiled: {result}")

    fn = load_kernel(result)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 16)).astype(np.float32)
    w = rng.standard_normal((4, 16)).astype(np.float32)
    out = np.zeros((2, 4), dtype=np.float32)
    fn(
        x.ctypes.data_as(ctypes.c_void_p),
        w.ctypes.data_as(ctypes.c_void_p),
        out.ctypes.data_as(ctypes.c_void_p),
    )
    ref = x @ w.T
    ok = np.allclose(out, ref, atol=1e-4)
    print(f"out={out.tolist()}")
    print(f"ref={ref.tolist()}")
    print("PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        _selftest()
    else:
        print(__doc__)
