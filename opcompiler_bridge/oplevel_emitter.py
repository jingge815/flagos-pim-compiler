"""把融合后的 FX 图发射成整算子级 PIM MLIR，喂给算子编译器展开相位。

这是「图编译器 → 算子编译器」链路上原先缺的一环。在此之前相位结构写死在
`contracts/gml_hw_table.py` 的静态表里；现在真实模型的算子能走到 FlagTree 的
`-pim-expand-phases` 面前，由它给出相位模板。

发射三类有内部相位结构的算子，其余跳过（单相算子不需要展开）：

    DQ（DynamicScaling）   -> pim.quantize {dynamic, per_group}   4 相
    Softmax                -> pim.softmax                          5 相
    RoPE（Llama2Activation）-> pim.rope                             3 相

**每个算子一个 `tt.func`**，函数名是 `<FX 节点名>__<category>`。后缀不是装饰：
K 路 RoPE 的锚点同时带 `ROPE_META_KEY` 和 `DQ_META_KEY`（对应 GML 的
`Llama2ActivationDQ`，实测参考产物里那个节点**同时**有 4 个相位号和
`Llama2Activation_*` 子块），一个节点要发两个算子，不加后缀第二个会同名。

对回 FX 节点用 `EmittedOp.fx_name`（保存的是不带后缀的原名），再顺着 GML 的
`label` 字段对回 node_id（`gml_bridge/export.py::_dq_specs` 已经在用同一条
反查）。一算子一函数还有个好处：单个算子发射有问题不会连带其余，整图一函数
会一损俱损。

**module 必须带 `pim.target`**：手写的 MLIR 不经过 `convert-triton-to-pim`，
而 Triton 的 `verifyTensorSize` 靠这个属性放开 2 的幂限制
（`lib/Dialect/Triton/IR/Traits.cpp`）。不写它，llama2 的 11008 宽张量会被
`tt.store` 的校验拒掉。

**形状口径按算子分别定**，逐条实测过：

    DQ       压成 [1, numel]    让校验器算出的组数与 DynamicScalingSpec 一致
    Softmax  压成 [rows, S]     保住归约轴；压成 [1, rows*S] 会让归约跨行
    RoPE     保留原 rank-4      广播沿 head 轴，压平会把那个轴抹掉

RoPE 那条是反直觉的：src 有 65536 个元素而 cos/sin 只有 2048，压平后
`[1,65536]` 与 `[1,2048]` 不可广播，校验器直接拒。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from torch.fx import GraphModule, Node as FxNode

from contracts import gml_hw_table as hw_table
from contracts.graph_meta import FUSED_TAIL_META_KEY
from contracts.unified_ir import STAGE_FUSED, STATIC_QUANT_META_KEY, require_stage
from graph.fuse_pim import RMS_NORM_META_KEY
from graph.fuse_rope import ROPE_META_KEY
from graph.quant_pass import DQ_META_KEY
from graph.split_heads import HEAD_ROLE_META_KEY, ROLE_SOFTMAX
from opcompiler_bridge.oplevel_kernel import (
    dynamic_quant_kernel,
    eltwise_kernel,
    lut_kernel,
    matmul_kernel,
    normalize_kernel,
    rope_kernel,
    softmax_kernel,
)

# K 路 RoPE 的判据。复用 GML 侧同一个函数，两边对「哪条是 K」必须一致 ——
# 各自判会在 Q/K 顺序变化时静默分叉。
from gml_bridge.from_fx import _is_second_rope

# 目标串。`verifyTensorSize` 认这个属性放开 2 的幂限制。
PIM_TARGET = "pim:v1"

# `FusedTail.activation` → FlagTree `ActivationKind` 的助记符。
#
# 两个融合 pass 的大小写不统一（`fuse_pim.py:48` 写 `"Silu"`，
# `fuse.py:39` 写 `"relu"`），所以这里统一按小写查。
_ACTIVATION_KINDS = frozenset({
    "relu", "relu_x", "leaky_relu", "sigmoid", "silu",
    "tanh", "gelu", "exp", "reciprocal", "sqrt", "rsqrt",
})

# K 路 RoPE 尾部量化的分组宽度。GML 侧 `from_fx.py` 发 `Llama2ActivationDQ`
# 时固定用 128，这里跟它一致（那个锚点上没有 DynamicScalingSpec 可查）。
ROPE_DQ_GROUP_SIZE = 128

# fp16 是参考产物里激活与中间态的存储类型（W4A8 的 A8 指量化后的 int8，
# 量化前的激活是 fp16）。
_F16 = "f16"
_I8 = "i8"


@dataclass
class EmittedOp:
    """发射出的一个算子。

    `func` 是 MLIR 函数名（= FX 节点名）；`category` 标明算子大类，
    供调用方核对相位数（DQ 4 / Softmax 5 / RoPE 3 / RMSNorm 0）。
    """

    func: str
    category: str            # "dq" / "softmax" / "rope" / "normalize"
    fx_name: str
    expected_phases: int


@dataclass
class EmitReport:
    """一次发射的统计。"""

    text: str = ""
    ops: list[EmittedOp] = field(default_factory=list)
    # 仅 conftest 与测试断言消费，发射流程自身不读。
    skipped: list[str] = field(default_factory=list)

    def by_category(self, category: str) -> list[EmittedOp]:
        return [op for op in self.ops if op.category == category]

    def __str__(self) -> str:
        counts = {k: len(self.by_category(k)) for k in ("dq", "softmax", "rope")}
        return (f"发射 {len(self.ops)} 个算子"
                f"（DQ {counts['dq']}、Softmax {counts['softmax']}、"
                f"RoPE {counts['rope']}）")


def _node_shape_of(node: object) -> tuple[int, ...] | None:
    """节点输出的静态形状。取不到就不发射——宁可少发也不要瞎猜。"""
    if not isinstance(node, FxNode):
        return None
    value = node.meta.get("val")
    shape = getattr(value, "shape", None)
    if shape is None:
        return None
    try:
        return tuple(int(extent) for extent in shape)
    except (TypeError, ValueError):
        # 动态维（SymInt）取不到 int，MLIR 需要静态类型，只能跳过。
        return None


def _numel(shape: tuple[int, ...]) -> int:
    count = 1
    for extent in shape:
        count *= extent
    return count


def _tensor(shape: tuple[int, ...], dtype: str) -> str:
    """MLIR 张量类型字面量，如 `tensor<1x4096xf16>`。"""
    return f"tensor<{'x'.join(str(d) for d in shape)}x{dtype}>"


def _sanitize(name: str) -> str:
    """FX 节点名转成合法的 MLIR 符号名。

    FX 的名字本来就是 `[A-Za-z0-9_]`，但保险起见把其余字符换成下划线 ——
    名字要能原样对回 FX 节点，所以只做替换、不做截断。
    """
    return "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in name)


def _emit_dq(node: FxNode) -> tuple[str, EmittedOp] | None:
    """DQ -> `pim.quantize {dynamic, per_group}`，压成 `[1, numel]`。

    压平的理由：校验器（`Ops.cpp::verifyQuantOperand`）按**单轴**算组数，
    对 `(1,16,4096)` axis=2 得 4096/128 = 32，而 spec 要 512 组（16 行各
    32 组）。压成 `[1,65536]` 后校验器算 65536/128 = 512，与 spec 一致。
    行主序下「第 r 行第 g 组」就是扁平的第 `r*32+g` 组，语义等价。
    """
    spec = node.meta[DQ_META_KEY]
    shape = _node_shape_of(node)
    if shape is None:
        return None

    numel = _numel(shape)
    # spec.numel 来自图编译器的量化 pass；与形状不符说明有一侧算错了，
    # 这种情况宁可跳过也不要发一份错的 IR 出去。
    if numel != spec.numel:
        return None
    group_size = spec.group_size
    if group_size <= 0 or numel % group_size:
        return None
    groups = numel // group_size

    # 后缀 `__dq`：K 路 RoPE 的锚点同时要发 RoPE 和 DQ 两个算子，
    # 不加后缀两者同名，第二个会被去重吃掉。
    func = f"{_sanitize(node.name)}__dq"
    body = dynamic_quant_kernel(func, numel, groups, group_size)
    return body, EmittedOp(func=func, category="dq", fx_name=node.name,
                           expected_phases=4)


def _emit_dq_for_rope(node: FxNode) -> tuple[str, EmittedOp] | None:
    """K 路 RoPE 尾部那一段量化 -> `pim.quantize {dynamic, per_group}`。

    与 `_emit_dq` 的区别只在 **group_size 的来源**：RoPE 锚点上没有
    `DynamicScalingSpec`（那是量化 pass 给 DQ 载体节点打的），而 GML 侧
    `from_fx.py` 对这一段固定用 128（见它发 `Llama2ActivationDQ` 时
    `phase_fields(..., group_size=128)` 那处）。这里跟它保持一致。
    """
    shape = _node_shape_of(node)
    if shape is None:
        return None
    numel = _numel(shape)
    group_size = ROPE_DQ_GROUP_SIZE
    if numel % group_size:
        return None
    groups = numel // group_size

    func = f"{_sanitize(node.name)}__dq"
    body = dynamic_quant_kernel(func, numel, groups, group_size)
    return body, EmittedOp(func=func, category="dq", fx_name=node.name,
                           expected_phases=4)


def _emit_softmax(node: FxNode) -> tuple[str, EmittedOp] | None:
    """Softmax -> `pim.softmax`，压成 `[rows, S]`。

    **不能压成 `[1, rows*S]`**：softmax 沿最后一维归约，压平会让归约跨行，
    32 个头的分数混在一起。`(1,1,16,16)` -> `[16,16]` axis=1。
    """
    shape = _node_shape_of(node)
    if shape is None or len(shape) < 2:
        return None
    last = shape[-1]
    rows = _numel(shape) // last

    func = f"{_sanitize(node.name)}__softmax"
    body = softmax_kernel(func, rows, last)
    return body, EmittedOp(func=func, category="softmax", fx_name=node.name,
                           expected_phases=5)


def _emit_rope(node: FxNode) -> tuple[str, EmittedOp] | None:
    """RoPE -> `pim.rope`，**保留原 rank-4 形状**。

    这一条与另外两类相反，压平会坏掉：src `(1,32,16,128)` 有 65536 个元素，
    cos/sin `(1,1,16,128)` 只有 2048 个，压成 rank-2 后 `[1,65536]` 与
    `[1,2048]` 不可广播，`pim.eltwise` 的校验器直接拒。广播必须沿 head 轴
    发生（32 个头共用一份 cos/sin），压平把那个轴抹掉了。
    """
    match = node.meta[ROPE_META_KEY]
    src_shape = _node_shape_of(match.source)
    cos_shape = _node_shape_of(match.cos)
    sin_shape = _node_shape_of(match.sin)
    if src_shape is None or cos_shape is None or sin_shape is None:
        return None
    if cos_shape != sin_shape:
        return None
    # 广播要求 cos/sin 的每一维要么等于 src，要么是 1。
    if len(cos_shape) != len(src_shape):
        return None
    if any(c not in (1, s) for c, s in zip(cos_shape, src_shape)):
        return None

    # head 数取 src 里被 cos/sin 广播掉的那一维；取不到就按整条一头算。
    num_heads = next((s for c, s in zip(cos_shape, src_shape) if c == 1 and s > 1), 1)

    func = f"{_sanitize(node.name)}__rope"
    src_ty = _tensor(src_shape, _F16)
    tab_ty = _tensor(cos_shape, _F16)
    # 两条 RoPE 链的**末相**配置不同，而这件事只有图编译器知道（谁是 K）：
    # K 路的 add 要在写进 cache 前重定标（层卡值 3），Q 路留 fp16 交给紧随的
    # DQ（层卡值 0）。把它标在 `pim.rope` 上，展开 pass 照抄，不必自己猜在展开
    # 哪条链 —— 猜的话两条链只能同值，`rope_add_q` 就错。
    #
    # `tailCardValue` 是 ODS 属性，不是裸字符串（评审 20260923 的 P1-1）。
    # 原来发的是 `"pim.kantor-mode"`，靠 FlagTree 侧按**名字**查回去：任一侧
    # 改名，那边 `getAttrOfType` 返回空、卡值落回 0，K 路写进 cache 前的重定标
    # 与 flat `contraction` 标记一起消失，而 IR 仍合法、图仍跑完。现在它有
    # verifier（只收 0 或 3），发错值当场报错。
    # 文本只此一处：`rope_kernel` 是 driver 路径和本路径共用的出文本函数。
    # 两处各写一份就会让 GML 与 C 各说各话（评审第六轮问题 11）。
    body = rope_kernel(func, num_heads, src_shape[-2], src_shape[-1],
                       tail_card_value=3 if _is_second_rope(node) else 0)
    return body, EmittedOp(func=func, category="rope", fx_name=node.name,
                           expected_phases=3)


def _emit_normalize(node: FxNode) -> tuple[str, EmittedOp] | None:
    """RMSNorm -> `pim.normalize`，压成 `[rows, cols]`。

    单相算子，不产相位，发它是为了把 `vpuParams` 交给算子编译器、再读回 GML。
    压成二维保住归约轴：压平会让沿末轴的归约跨行。
    """
    shape = _node_shape_of(node)
    if shape is None or len(shape) < 2:
        return None
    cols = shape[-1]
    rows = _numel(shape) // cols

    func = f"{_sanitize(node.name)}__normalize"
    body = normalize_kernel(func, rows, cols, cols)
    return body, EmittedOp(func=func, category="normalize", fx_name=node.name,
                           expected_phases=0)


def _emit_static_matmul(node: FxNode) -> tuple[str, EmittedOp] | None:
    """静态量化矩阵乘：int8 激活乘 int8 权重，定点累加，FPSU 转回 fp16。"""
    out_shape = _node_shape_of(node)
    src_shape = _node_shape_of(node.args[0])
    if out_shape is None or src_shape is None:
        return None
    n = out_shape[-1]
    m = _numel(out_shape) // n
    func = f"{_sanitize(node.name)}__static_matmul"
    body = matmul_kernel(func, m, src_shape[-1], n, elem_bits=8, out_dtype="f16",
                         nmu_mode="fixed_point", scale_mode="fixed_point",
                         fpsu_mode="fixed2float")
    return body, EmittedOp(func=func, category="static_matmul", fx_name=node.name,
                           expected_phases=0)


def _emit_fused_matmul(node: FxNode) -> tuple[str, EmittedOp] | None:
    """带尾部激活的矩阵乘 -> `pim.matmul` 加独立 `pim.lut`。

    矩阵乘是单相，不产出相位。激活按图上真实拓扑发成矩阵乘的唯一用户，
    由算子层 `-pim-fuse-activation` 折回矩阵乘，两层融合口径由
    activation 计数核对：折完后带 activation 的矩阵乘数应等于图层融合数。
    """
    tail = node.meta[FUSED_TAIL_META_KEY]
    variant = str(tail.activation).lower()
    if variant not in _ACTIVATION_KINDS or tail.pool is not None:
        return None
    # pim.matmul 只有 x、w 两个操作数：带 bias 的 linear 与 addmm 表达不了，不发。
    # bias 可以按位置或关键字传入，显式写 None 的也算没有 bias。
    target = str(node.target)
    if "linear" in target:
        bias = node.args[2] if len(node.args) > 2 else node.kwargs.get("bias")
        if len(node.args) > 3 or bias is not None:
            return None
    elif "aten.mm" not in target:
        return None

    out_shape = _node_shape_of(node)
    if out_shape is None or len(out_shape) < 2:
        return None
    # 压成 [M, N]：矩阵乘的前导维在目标格式里同样是压平的。
    n = out_shape[-1]
    m = _numel(out_shape) // n
    # 收缩维取激活输入的末维；取不到就不发（宁可少发也不猜）。
    src_shape = _node_shape_of(node.args[0])
    if src_shape is None:
        return None
    k = src_shape[-1]

    func = f"{_sanitize(node.name)}__matmul"
    # 文本只此一处：转调 `matmul_kernel`，否则图路径与 driver 路径会各说各话。
    # 激活发成独立 pim.lut，由算子层融合折回矩阵乘，B 路融合才有真实对象。
    body = matmul_kernel(func, m, k, n, trailing_activation=variant)
    return body, EmittedOp(func=func, category="fused_matmul", fx_name=node.name,
                           expected_phases=0)


# 逐元素主算子到 pim.eltwise 的运算种类。其余逐元素算子不在 B 路的覆盖里。
_ELTWISE_KINDS = {
    "add.Tensor": "add",
    "sub.Tensor": "sub",
    "mul.Tensor": "mul",
}


def _eltwise_kind(node: FxNode) -> str | None:
    """节点对应的 pim.eltwise 种类；不是逐元素主算子就返回 None。"""
    text = str(node.target)
    marker = "aten."
    pos = text.find(marker)
    name = text[pos + len(marker):] if pos >= 0 else ""
    return _ELTWISE_KINDS.get(name)


def _emit_unfused_activation(node: FxNode) -> tuple[str, EmittedOp] | None:
    """带尾部激活的逐元素主算子 -> `pim.eltwise` 加独立 `pim.lut`。

    与矩阵乘同一口径：图层把激活记在主算子的融合标记上，这里按标记把激活
    发成主算子的唯一用户，由算子层 `-pim-fuse-activation` 折回主算子。
    """
    tail = node.meta[FUSED_TAIL_META_KEY]
    if len(tail.nodes) != 1 or tail.pool is not None:
        return None
    activation = tail.nodes[0]
    kind = _eltwise_kind(node)
    if kind is None or not isinstance(activation, FxNode):
        return None
    shape = _node_shape_of(node)
    if shape is None or _node_shape_of(activation) != shape:
        return None
    # pim.eltwise 只有两个同形操作数：标量、广播与 alpha 都表达不了，不发。
    if (len(node.args) != 2 or node.kwargs.get("alpha", 1) != 1
            or any(_node_shape_of(arg) != shape for arg in node.args)):
        return None

    func = f"{_sanitize(node.name)}__eltwise"
    # 激活与主算子放在同一个函数里：融合按「主算子的唯一用户是 pim.lut」判定，
    # 分开两个函数就看不到这条使用关系。
    body = eltwise_kernel(func, shape, kind, trailing_activation=tail.activation)
    return body, EmittedOp(func=func, category="eltwise", fx_name=node.name,
                           expected_phases=0)


def _is_softmax(node: FxNode) -> bool:
    """逐头展开后的 softmax。

    两条判据都要：`ROLE_SOFTMAX` 是 `split_attention_heads` 打的标记，
    而未展开的图里 softmax 还是裸的 aten 目标。
    """
    if node.meta.get(HEAD_ROLE_META_KEY) == ROLE_SOFTMAX:
        return True
    return "softmax" in str(node.target)


def emit_oplevel_mlir(gm: GraphModule) -> EmitReport:
    """把融合后的图发射成整算子级 PIM MLIR。

    只发 DQ / Softmax / RoPE 三类。**要求 `gm` 已经跑过
    `gml_bridge.export.fuse_for_gml` 的那串融合 pass**，否则 RoPE 还没折成
    单节点、DQ 还没插进去。

    注意那串 pass **从不删节点**：被折叠/吸收的算子仍留在图里（打
    `ABSORBED_META_KEY`），DQ / KV-DMA / Split 由新插的 `alias` 节点承载。
    所以这里按 meta 标记认算子，不按 aten 目标扫——否则同一条 RoPE 会既按
    3 相发一次、又按散落的 mul/add 发若干次。
    """
    require_stage(gm, STAGE_FUSED, who="emit_oplevel_mlir")
    report = EmitReport()
    bodies: list[str] = []
    seen: set[str] = set()

    for node in gm.graph.nodes:
        if node.op != "call_function":
            continue

        # **一个节点可能要发两个算子**：K 路的 RoPE 尾部带量化，对应 GML 的
        # `Llama2ActivationDQ` —— 实测参考产物里那个节点**同时**有
        # `_phase_0..3` 四个相位号和 `Llama2Activation_*` 子块，所以它是
        # 「3 连 + 4 相」而不是二选一。
        #
        # K 路身份用 `_is_second_rope` 自己判，**不看 `DQ_META_KEY`**：
        # 那个标记是 `gml_bridge.from_fx.convert()` 的副作用（它为复用 DQ 的
        # 写盘路径补上去的），依赖它就意味着 emitter 的产出取决于序列化跑过
        # 没有 —— 实测老流程先序列化再融合时 DQ 数是 41，改成只融合后
        # 变 40，而 40 才是对的。
        candidates: list[tuple[str, EmittedOp] | None] = []
        if ROPE_META_KEY in node.meta:
            candidates.append(_emit_rope(node))
            if not _is_second_rope(node):
                candidates.append(_emit_dq_for_rope(node))
        elif DQ_META_KEY in node.meta:
            candidates.append(_emit_dq(node))
        if not candidates and node.meta.get(STATIC_QUANT_META_KEY):
            candidates.append(_emit_static_matmul(node))
        if not candidates and _is_softmax(node):
            candidates.append(_emit_softmax(node))
        # 带尾部激活的主算子：激活一律发成独立 pim.lut，由算子层融合折回。
        if not candidates and FUSED_TAIL_META_KEY in node.meta:
            if _eltwise_kind(node) is not None:
                candidates.append(_emit_unfused_activation(node))
            else:
                candidates.append(_emit_fused_matmul(node))
        # RMSNorm：单相，发它是为了把 vpuParams 读回 GML，而不是由图编译器写死。
        if not candidates and RMS_NORM_META_KEY in node.meta:
            candidates.append(_emit_normalize(node))
        if not candidates:
            continue

        for emitted in candidates:
            if emitted is None:
                report.skipped.append(node.name)
                continue
            body, op = emitted
            # 同名函数会让 MLIR 解析失败。同一节点发两个算子时，函数名
            # 已在各 _emit_* 里按 category 加了后缀区分。
            if op.func in seen:
                report.skipped.append(node.name)
                continue
            seen.add(op.func)
            bodies.append(body)
            report.ops.append(op)

    report.text = (
        f'module attributes {{pim.target = "{PIM_TARGET}", '
        f'"pim.rtl-version" = "{hw_table.RTL_VERSION}"}} {{\n'
        + "\n\n".join(bodies)
        + "\n}\n"
    )
    return report
