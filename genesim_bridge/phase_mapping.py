"""原始算子↔phase 算子映射器（设计 4.2）。

两阶段 join：先把每个厂商 phase 层还原到 GML 节点（单相层同名直配、
多相层/厂商子算子段/嵌套段剥尾部 `_params_<N>` 后按最长前缀还原），再把
GML 节点对齐到 genesim op_id（逐头身份、semantic_role、家族表、gml 边
数据流），实测 block 之外的同构算子按块内结构签名复制实测档位。归属不到
的算子与层显式进 gaps，禁止自称对上。
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from contracts import gml_names
from contracts.vendor_phase import OperatorPhaseCost, entry_from_dict
from genesim_bridge.vendor_phase_costs import BufferDim, aggregate_stage_costs

# 逐头四族：gml label 语义段 → genesim op_type，按 _head<N> 与 q_head_id 对位。
_HEAD_FAMILIES = (
    ("mha_batch_matmul1", "GEMV_SCORE"),
    ("mha_batch_matmul2", "GEMV_CONTEXT"),
    ("mha_masking", "MASK"),
    ("mha_softmax", "SOFTMAX"),
)
_GEMM_ROLES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
               "up_proj", "down_proj")
# 视图类家族：厂商图没有对应层，不参与厂商层匹配（QUANT 不在其中，它对到块首量化层）。
VIEW_OP_TYPES = frozenset({
    "MODEL_INPUT", "MODEL_OUTPUT", "GATHER", "SPLIT",
    "MEM_COPY", "RESHAPE", "TRANSPOSE", "CONCAT"})
# 视图类算子的零代价依据：物理搬运已计入相邻厂商层的字节账。
VIEW_PRICE = {
    op_type: {"source": "view", "net_bytes": 0, "evidence": evidence}
    for op_type, evidence in (
        ("RESHAPE", "只改逻辑形状；生产者投影层的输出字节覆盖整个张量"),
        ("TRANSPOSE", "布局由逐头层直接读取决定，没有独立的转置层"),
        ("SPLIT", "逐头切片由消费层直接读取；注意力矩阵乘的权重就是本头 KV 缓存"),
        ("MEM_COPY", "写入 K、V 行；投影层的输出字节已含这两行写入"),
        ("CONCAT", "各头输出直接作投影层输入；投影层的输入字节等于各头输出之和"),
        ("GATHER", "embedding 不在厂商图内，由厂商 InputBinCreator 在图外生成"),
        ("MODEL_INPUT", "模型入口，不搬运数据"),
        ("MODEL_OUTPUT", "模型出口，不搬运数据"),
    )}
# 厂商图把编译期常量表画成额外输入边、而 IR 不建模为算子输入的家族：
# rope 的 cos/sin 表与 mha_masking 的因果掩码表都来自 is_buffer 图输入
# 节点（真实图实测 decode rope 3 条入边对 IR 1 个输入、mask 2 对 1，
# prompt 则无表边——数量随编译形态浮动，按「buffer 边豁免」而非固定数）。
# 其余家族的 buffer 边是块边界激活（如 RMSNorm 的 nprm_0_i0、residual
# 流入 VECTOR_ADD），是真实 IR 操作数，不豁免（round08 问题1）。
_GML_CONST_EDGE_FAMILIES = frozenset({"rope", "mask"})
_HEAD_RE = re.compile(r"_head(\d+)(?:_|$)")
_PHASE_RE = re.compile(r"^(.*)_params_\d+$")
# 缓冲名规则（contracts/gml_names.py）：边缓冲按消费者编号，另有生产者侧
# output_buffer 变体；规则之外的命名是悬空引用。
_BUFFER_RE = re.compile(
    r"^(input_buffer_\d+\.bin|input_buffer_\d+_\d+\.bin"
    r"|output_buffer_\d+\.bin)$")


def parse_gml(path: Path) -> Tuple[Dict[str, int], Dict[int, List[int]],
                 Dict[int, Tuple[int, ...]], set]:
    """解析 gml 文本，返回 label→node_id、source→targets 邻接表、
    node_id→original_shape（携带形状身份的节点，round05 问题3）与
    is_buffer 图输入节点集合（round08 问题1 的输入数量核对用）。"""
    labels: Dict[str, int] = {}
    by_src: Dict[int, List[int]] = defaultdict(list)
    node_shapes: Dict[int, Tuple[int, ...]] = {}
    buffer_nodes: set = set()
    section = None
    attrs: Dict[str, str] = {}
    for raw in Path(path).read_text().splitlines():
        stripped = raw.strip()
        if stripped == "node [":
            section, attrs = "node", {}
        elif stripped == "edge [":
            section, attrs = "edge", {}
        elif stripped == "]":
            if section == "node" and "node_id" in attrs and "label" in attrs:
                labels[attrs["label"]] = int(attrs["node_id"])
                if "original_shape" in attrs:
                    node_shapes[int(attrs["node_id"])] = tuple(
                        int(x) for x in
                        attrs["original_shape"].strip("[]").split(","))
                if attrs.get("is_buffer") == "1":
                    buffer_nodes.add(int(attrs["node_id"]))
            elif section == "edge" and "source" in attrs and "target" in attrs:
                by_src[int(attrs["source"])].append(int(attrs["target"]))
            section = None
        elif section:
            # original_shape 值内含空格（"[1, 1, 1024, 4096]"），须整段
            # 取引号内容；其余属性沿用无空格约定。
            match = re.match(r'(\w+)\s+"([^"]*)"$', stripped)
            if match is None:
                match = re.match(r'(\w+)\s+([^\s"]+)$', stripped)
            if match:
                attrs[match.group(1)] = match.group(2)
    return labels, dict(by_src), node_shapes, buffer_nodes


def _op_signature(op: Dict[str, Any]) -> tuple:
    """规范化映射签名：类型/角色/头号 + 全局输入输出形状（round05 问题3）。

    直接 join、同构复制与独立导出共用这一签名——只有结构同构（形状一致）
    的块才能复制实测档位；形状里的符号维（如 'Tq'）按字符串比较，同域
    IR 之间可比。
    """
    return (op["op_type"], op.get("semantic_role"), op.get("q_head_id"),
            tuple(tuple(s) for s in op.get("input_shapes") or ()),
            tuple(tuple(s) for s in op.get("output_shapes") or ()))


def _op_has_shapes(op: Dict[str, Any]) -> bool:
    """直接映射的算子必须携带输入/输出形状身份，缺失即 gap。"""
    return bool(op.get("input_shapes")) and bool(op.get("output_shapes"))


def _stage_window(node_shapes: Dict[int, Tuple[int, ...]]) -> Dict[str, int]:
    """DQ 形状 → 编译窗口 {Tq, KV}（与采集器 extract_stage_shape 同规则）。

    query 取各 DQ 形状查询轴最大值（单行/预填充在第三维，合批帧轴在首维），
    kv_slots 取出现次数最多的形状族末维；提不出唯一窗口返回空 dict——符号维
    无法具体化时直接映射按「证据缺失」进 gaps（round06 问题2）。
    """
    families: Dict[Tuple[int, ...], int] = {}
    queries = {max(shape[0], shape[2]) for shape in node_shapes.values()
               if len(shape) == 4}
    for shape in node_shapes.values():
        if len(shape) == 4:
            families[shape] = families.get(shape, 0) + 1
    if not families or len(queries - {1}) > 1:
        return {}
    counts = sorted(families.values(), reverse=True)
    if len(counts) > 1 and counts[0] == counts[1]:
        return {}
    return {"Tq": max(queries),
            "KV": max(families, key=lambda dims: families[dims])[3]}


def _concretize_dim(dim: Any, window: Dict[str, int]) -> Optional[int]:
    """符号维按编译窗口具体化：Tq→query_tokens、Tp+Tq→kv_slots。"""
    if isinstance(dim, int):
        return dim
    if isinstance(dim, str) and window:
        if dim == "Tq":
            return window["Tq"]
        if dim == "Tp+Tq":
            return window["KV"]
    return None


def _canonical_dims(dims, *, drop_ones: bool = False) -> Tuple[int, ...]:
    """规范形状：默认剥前导 1 维，合批帧模式再折叠所有 1 维。"""
    values = [int(d) for d in dims]
    if drop_ones:
        kept = [value for value in values if value != 1]
        return tuple(kept or [1])
    start = 0
    while start < len(values) - 1 and values[start] == 1:
        start += 1
    return tuple(values[start:])


def _domains_compatible(ir_canon: Tuple[int, ...],
                        vendor_canon: Tuple[int, ...],
                        slice_ok: bool, num_heads: int) -> bool:
    if ir_canon == vendor_canon:
        return True
    if not slice_ok or not ir_canon or not vendor_canon:
        return False
    return (len(ir_canon) == len(vendor_canon)
            and ir_canon[:-1] == vendor_canon[:-1]
            and all(dim > 0 for dim in ir_canon)
            and vendor_canon[-1] == ir_canon[-1] * num_heads)


def _dims_domain_ok(ir_dims: List[int], vendor_dims: List[int],
                    slice_ok: bool, num_heads: int = 1,
                    *, frames_batch: int = 1, kv_heads: int = 1) -> bool:
    """IR 具体化形状与厂商层缓冲形状是否同域（round06 问题2）。

    非 head 家族要求规范维全等（体积与逐维都一致）；head/rope 家族允许
    「逐头切片」关系——秩相同、前缀维全等且厂商末维恰为 IR 末维 ×
    num_heads（逐头张量是全张量沿末维按模型头数的等分切片，实测
    [1,128] ⊂ [1,1,1,4096] 即 32 头切片）。任意体积整除的子切片不是
    对应头的真实切片（round09 问题1：128 维改 64 维同被整除接受），
    合法域由 IR 声明的头数推导，不再用整除替代。合批解码的帧轴
    （frames_batch=G）允许厂商逐请求缓冲省略批次维，按去掉批次维比对。

    GQA 的 K/V 缓冲还支持两种 kv 头切片：末维按 kv_heads 展开
    （[Tq,KV] 对 [1,1,KV,kv_heads*head_dim]），或解码 KV 缓存把 kv 头
    放在解码批次维之后的独立维（[KV,head_dim] 对 [1,kv_heads,KV,head_dim]）。
    """
    def compatible(ir_canon, vendor_canon):
        if _domains_compatible(ir_canon, vendor_canon, slice_ok, num_heads):
            return True
        if not slice_ok or kv_heads <= 1:
            return False
        if _domains_compatible(ir_canon, vendor_canon, True, kv_heads):
            return True
        return (len(vendor_canon) == len(ir_canon) + 1
                and vendor_canon[0] == kv_heads
                and vendor_canon[1:] == ir_canon)

    drop = frames_batch > 1
    ir_canon = _canonical_dims(ir_dims, drop_ones=drop)
    vendor_canon = _canonical_dims(vendor_dims, drop_ones=drop)
    if compatible(ir_canon, vendor_canon):
        return True
    if frames_batch > 1 and slice_ok:
        if ir_canon and ir_canon[0] == frames_batch:
            ir_canon = ir_canon[1:]
        if vendor_canon and vendor_canon[0] == frames_batch:
            vendor_canon = vendor_canon[1:]
        return compatible(ir_canon, vendor_canon)
    return False


def _consumes_dq_slice(op: Dict[str, Any], dq_shape: Tuple[int, ...],
                       window: Dict[str, int], num_heads: int,
                       *, frames_batch: int = 1) -> bool:
    """算子输入是否是 DQ 量化张量的合法消费（round05/round09 问题1）。

    与 _dims_domain_ok 共用同一合法域：全量消费要求规范维全等，逐头
    消费要求头切片关系——体积整除的任意子切片不可归属量化代价。
    """
    for shape in (op.get("input_shapes") or ()):
        dims = [_concretize_dim(dim, window) for dim in shape]
        if None not in dims and _dims_domain_ok(
                dims, list(dq_shape), True, num_heads,
                frames_batch=frames_batch):
            return True
    return False


def _bijective_match(ir_shapes: List[List[int]], buffers: List[List[int]],
                     slice_ok: bool, num_heads: int,
                     *, frames_batch: int = 1,
                     kv_heads: int = 1) -> bool:
    """IR 具体化形状与厂商主缓冲的角色明确一一匹配（round10 问题1）。

    每个 IR 形状必须认领一个不同的主缓冲、每个主缓冲必须被认领——
    两个输入重复命中同一缓冲、或另一个主缓冲完全失配，都不再放行。
    规模至多几个缓冲，回溯枚举即可。
    """
    if len(ir_shapes) != len(buffers):
        return False

    def assign(index: int, remaining: List[List[int]]) -> bool:
        if index == len(ir_shapes):
            return True
        for pos, dims in enumerate(remaining):
            rest = remaining[:pos] + remaining[pos + 1:]
            if _dims_domain_ok(ir_shapes[index], dims, slice_ok, num_heads,
                               frames_batch=frames_batch, kv_heads=kv_heads) \
                    and assign(index + 1, rest):
                return True
        return False

    return assign(0, list(buffers))


def reduce_to_node(layer_name: str, labels: Dict[str, int]) -> Optional[int]:
    """层名归位到 gml node_id：先按完整名直配（单相层），失败才剥尾部
    `_params_<N>` 做 label 集最长前缀匹配（多相层/厂商子算子段/嵌套段）。

    多相层的末相层号沿用原图 node_id、前相从 201 起发号。还原无命中返回 None。
    """
    # qwen3 的 prefill profile 把掩码层记作 mha_mask_*，GML 节点名是
    # mha_masking_*；按同一语义名前缀对齐。
    aliases = [layer_name]
    if layer_name.startswith("mha_mask_"):
        aliases.append("mha_masking_" + layer_name[len("mha_mask_"):])
    for alias in aliases:
        if alias in labels:
            return labels[alias]
    match = _PHASE_RE.match(layer_name)
    stem = match.group(1) if match else layer_name
    stems = [stem]
    if stem.startswith("mha_mask_"):
        stems.append("mha_masking_" + stem[len("mha_mask_"):])
    best: Optional[str] = None
    for candidate in stems:
        for label in labels:
            if candidate.startswith(label) and (
                    best is None or len(label) > len(best)):
                best = label
    return labels[best] if best is not None else None


def _classify(label: str) -> Tuple[str, Any]:
    """按 label 语义段给出 (家族, 身份)；家族表锚定命名规则，不做 case 适配。"""
    head = _HEAD_RE.search(label)
    for segment, op_type in _HEAD_FAMILIES:
        if label.startswith(segment) and head:
            return ("head", (op_type, int(head.group(1))))
    if label.startswith("dynamic_quantization"):
        return ("dq", None)
    if label.startswith("self_attn_Reshape"):
        return ("rope", None)
    if label.startswith("RMSNorm"):
        return ("rmsnorm", None)
    if label.startswith("mlp_mul_"):
        return ("vector_mul", None)
    if label.startswith("add_"):
        return ("vector_add", None)
    for role in _GEMM_ROLES:
        if f"_{role}_" in label and ("_MatMul" in label or "_Gemm" in label):
            return ("gemm", role)
    return ("unknown", None)


def _share_entry(layer: Dict[str, Any], share: float,
                 memory_bytes: int) -> Dict[str, Any]:
    """按分摊比例复制一份层代价条目（RoPE/DQ 组的按份归属）。

    share 同时进引用结构：聚合值由 Σ share×层值重算（memory 按同表达式
    取整），消费端可独立核验（round04 问题4）。
    """
    entry = dict(layer)
    entry["engine_cycles"] = layer["engine_cycles"] * share
    entry["compute_cycles"] = layer["compute_cycles"] * share
    entry["dma_cycles"] = layer["dma_cycles"] * share
    entry["memory_bytes"] = memory_bytes
    return entry


def _split_int(total: int, parts: int) -> List[int]:
    """整数均分成 parts 份，余数从前往后逐份加一，总量不变。"""
    base, extra = divmod(total, parts)
    return [base + (1 if i < extra else 0) for i in range(parts)]


def _stage_agg(entries: List[Dict[str, Any]],
               aggregate: str) -> Dict[str, Dict[str, Any]]:
    """按 stage 分组聚合；聚合逻辑真源在采集器模块。"""
    by_stage: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        by_stage[entry["stage"]].append(entry)
    return {stage: aggregate_stage_costs(
        [entry_from_dict(e) for e in group], aggregate)
        for stage, group in by_stage.items()}


def map_operators(vendor_phases: Dict[str, Dict[str, Any]],
                  layer_parameters: Dict[str, Dict[str, Any]],
                  gml_path: Path, ir: Dict[str, Any],
                  placement: Dict[str, Any], *,
                  aggregate: str = "sum",
                  allow_formula: bool = False,
                  layer_input_dims: Optional[Dict[str, List[BufferDim]]] = None,
                  layer_output_dims: Optional[Dict[str, List[BufferDim]]] = None,
                  ) -> Dict[str, Any]:
    """产出 sidecar 的 operators 映射表与 coverage 账目。

    allow_formula 打开时，实测块外且无厂商层的算子按同型参考折算（join
    为 formula）；关闭时这类算子进 gaps。视图类算子一律记 view（代价为零）。

    vendor_phases 是采集器的逐层代价表；layer_parameters 是同一次采集的
    original_parameters（缓冲名交叉核对用）；layer_input_dims 与
    layer_output_dims 是同一次采集的逐层输入/输出缓冲形状证据（M1
    original_input_buffers_data / original_output_buffer_data，BufferDim
    携带缓冲名与量化元数据旗标，round06 问题2/round07 问题1/round08
    问题1/round10 问题1：直接映射与 RoPE 份额归属共用同一验证器，按
    主输入/主输出集合与 IR 具体化形状做角色明确的一一匹配——输入数量、
    全部输入与全部输出都要有同域证据且不可重复认领，缺证据或不一致
    即 gaps）；
    gml_path 是 bundle 里被实测子图的 gml 文本；ir/placement 是 genesim
    的 pimir.ir 与放置 sidecar（IR 顶层 num_heads 是逐头合法域的推导
    真源，round09 问题1）。
    """
    if aggregate not in ("sum", "max"):
        raise ValueError(f"未知聚合方式 {aggregate!r}，可选 'sum' 或 'max'")
    labels, by_src, node_shapes, buffer_nodes = parse_gml(gml_path)
    window = _stage_window(node_shapes)
    tq = int(window.get("Tq", 1))
    frames_batch = tq if tq > 1 and any(
        len(shape) == 4 and shape[0] == tq and shape[2] == 1
        for shape in node_shapes.values()) else 1
    by_dst: Dict[int, List[int]] = defaultdict(list)
    for src, targets in by_src.items():
        for target in targets:
            by_dst[target].append(src)
    node_label: Dict[int, str] = {v: k for k, v in labels.items()}
    for name, params in layer_parameters.items():
        buffer = params.get("input_buffer")
        if buffer is not None and not _BUFFER_RE.match(str(buffer)):
            raise RuntimeError(
                f"phase 层 {name} 的 input_buffer {buffer!r} 不符合 "
                "contracts/gml_names.py 的缓冲命名规则，是悬空引用。")

    # 1. 层 → GML 节点（阶段一）：还原不命中的层显式进 gaps。
    layer_node: Dict[str, int] = {}
    unreduced: List[str] = []
    for name in vendor_phases:
        node = reduce_to_node(name, labels)
        if node is None:
            unreduced.append(name)
        else:
            layer_node[name] = node
    node_layers: Dict[int, List[str]] = defaultdict(list)
    for name, node in layer_node.items():
        node_layers[node].append(name)
    for names in node_layers.values():
        names.sort()

    # 2. genesim op 索引与 block 划分（QUANT 是块首算子，块长取前两块间距）。
    ir_ops = {op["op_id"]: op for op in ir["operators"]}
    # 逐头合法域由模型声明的头数推导（round09 问题1）：逐头切片必须是
    # 全张量末维的 num_heads 等分，任意体积整除不构成对应头的真实切片。
    num_heads = int(ir["num_heads"])
    head_dim = ir.get("head_dim")
    if not isinstance(head_dim, int):
        head_dim = next((int(shape[-1])
                         for op in ir["operators"]
                         if op["op_type"] == "GEMV_SCORE"
                         for shape in (op.get("input_shapes") or ())
                         if shape and isinstance(shape[-1], int)), 0)
    kv_ids = [int(op["kv_head_id"]) for op in ir["operators"]
              if isinstance(op.get("kv_head_id"), int)
              and op["kv_head_id"] >= 0]
    num_kv_heads = max(kv_ids) + 1 if kv_ids else num_heads
    quants = sorted(op_id for op_id, op in ir_ops.items()
                    if op["op_type"] == "QUANT")
    if len(quants) < 2:
        raise RuntimeError(
            "pimir.ir 里 QUANT 算子不足两个，无法按块划分做同构复制。")
    block_len = quants[1] - quants[0]
    absorbed_ops = {int(op_id) for op_id in (placement.get("absorbed_ops")
                                             or [])}
    b0_start = quants[0]
    b0_ops = {b0_start + i for i in range(block_len)} & set(ir_ops)

    # op_layers 的元素是 (层代价条目, 份额)；条目已按份额缩放，份额进引用结构。
    op_layers: Dict[int, List[Tuple[Dict[str, Any], float]]] = defaultdict(list)
    op_node: Dict[int, int] = {}
    op_label: Dict[int, str] = {}
    op_join: Dict[int, str] = {}
    direct_cycles: Dict[int, float] = defaultdict(float)
    claimed_nodes: set = set()
    gapped_ops: set = set()
    gaps: List[Dict[str, Any]] = []

    def _gap(op_id: Optional[int], op_type: str, reason: str) -> None:
        gaps.append({"op_id": op_id, "op_type": op_type, "reason": reason})
        if op_id is not None:
            gapped_ops.add(op_id)

    def _const_table_names(node_id: int, family: str,
                           identity: Any) -> set:
        # 常量表家族（rope/mask）的 buffer 图输入节点名集合：cos/sin/掩码
        # 表不是 IR 操作数，IR 侧入边计数与厂商侧主缓冲集合同款豁免。
        if family in _GML_CONST_EDGE_FAMILIES or (
                family == "head" and identity[0] == "MASK"):
            return {node_label[producer] for producer in by_dst.get(node_id, [])
                    if producer in buffer_nodes}
        return set()

    def _main_buffers(node_id: int, evidence) -> Optional[List[List[int]]]:
        # 主缓冲集合（round10 问题1，round14 问题1 起名字证据必需）：
        # sf/zp 类量化元数据（M1 旗标）、相位内部中间缓冲（名字以节点
        # label 开头）与常量表家族的表缓冲（名字命中 buffer 图输入节点）
        # 不参与一一匹配；同名缓冲跨相去重——多相层每相都消费同一主输入
        # 是合法形态。无名字（orig_buff_name 缺失→空串）且无元数据旗标
        # 的缓冲无法证明属于任何豁免类，也不能作为主缓冲参与去重——
        # 返回 None 表示该节点的角色证据缺失，统一验证器按 gaps 处理。
        family, identity = _classify(node_label[node_id])
        label = node_label[node_id]
        const_tables = _const_table_names(node_id, family, identity)
        seen: Dict[Tuple[str, Tuple[int, ...]], List[int]] = {}
        for name in node_layers[node_id]:
            for record in (evidence or {}).get(name, ()):
                if record.is_metadata:
                    continue
                if not record.name:
                    return None
                if record.name.startswith(label) \
                        or record.name in const_tables:
                    continue
                seen.setdefault((record.name, tuple(record.dims)),
                                record.dims)
        return list(seen.values())

    def _shape_failure(op_id: int, node_id: int,
                       head_factor: Optional[int] = None) -> Optional[str]:
        # 统一形状身份验证器（round08 问题1、round10 问题1 双射化）：直接
        # join、RoPE 份额归属与跨块复制锚定共用同一套证据。完整核对输入
        # 数量与全部输入输出形状域——「遍历现有输入」不等于「输入完整」，
        # 数量以厂商图入边数为准；形状比对是角色明确的一一匹配，两个 IR
        # 输入重复命中同一厂商缓冲、或另一主缓冲完全失配都不放行。sf/zp
        # 量化元数据按 M1 旗标豁免、掩码/cos-sin 常量表按家族豁免。不通过
        # 返回原因，通过返回 None。
        family, identity = _classify(node_label[node_id])
        op = ir_ops[op_id]
        expected_inputs = len(by_dst.get(node_id, [])) - len(
            _const_table_names(node_id, family, identity))
        if len(op.get("input_shapes") or []) != expected_inputs:
            return (f"算子输入数量 {len(op.get('input_shapes') or [])} 与厂商"
                    f"节点 {node_label[node_id]} 的图输入边数 {expected_inputs}"
                    "不一致（删除或多余输入都会错绑实测档位）")
        node_in = _main_buffers(node_id, layer_input_dims)
        node_out = _main_buffers(node_id, layer_output_dims)
        for role, mains in (("输入", node_in), ("输出", node_out)):
            if mains is None:
                return (f"厂商节点 {node_label[node_id]} 的 M1 {role}缓冲"
                        "缺少名字证据（orig_buff_name 缺失，采集层转空串）："
                        "角色不可判定，无法证明属于元数据/内部中间量/常量"
                        "表豁免，也不能作为主缓冲参与双射，实测档位不可"
                        "无证据发放")
        concretized = {
            "输入": [[_concretize_dim(dim, window)
                      for dim in shape]
                     for shape in (op.get("input_shapes") or [])],
            "输出": [[_concretize_dim(dim, window)
                      for dim in shape]
                     for shape in (op.get("output_shapes") or [])],
        }
        unresolved = [shape for shapes in concretized.values() for shape in shapes
                      if None in shape]
        if not _op_has_shapes(op) or not window or unresolved \
                or not node_in or not node_out:
            return (f"算子与厂商节点 {node_label[node_id]} 缺可比较的形状证据"
                    f"（IR 输入 {op.get('input_shapes')!r}、IR 输出 "
                    f"{op.get('output_shapes')!r}、窗口 "
                    f"{window or '无法从 DQ 提取'}、M1 输入形状 "
                    f"{node_in or '缺失'}、M1 输出形状 "
                    f"{node_out or '缺失'}），实测档位不可无证据消费")
        # head 与 rope 都是逐头切片算子（厂商层操作全张量），允许头切片
        # 关系（合法域由 num_heads 推导）；其余家族要求规范维全等。
        slice_ok = family in ("head", "rope")
        factor = head_factor if head_factor is not None else num_heads
        for role, main_dims, shapes in (
                ("输入", node_in, concretized["输入"]),
                ("输出", node_out, concretized["输出"])):
            if not _bijective_match(
                    shapes, main_dims, slice_ok, factor,
                    frames_batch=frames_batch,
                    kv_heads=num_kv_heads if slice_ok else 1):
                return (f"算子{role}形状（窗口具体化后 {shapes}）与厂商节点 "
                        f"{node_label[node_id]} 的主{role}缓冲 {main_dims} 不在"
                        f"同一形状域或无法一一对应（每个 IR {role}须认领不同"
                        "主缓冲且全部主缓冲被认领，重复认领与失配主缓冲都拒绝"
                        "发放实测档位）")
        return None

    def _direct_entries(node_id: int) -> List[Dict[str, Any]]:
        return [dict(vendor_phases[name]) for name in node_layers[node_id]]

    node_op_map: Dict[int, int] = {}

    def _emit_nodes(op_id: int, node_ids: List[int], join: str) -> bool:
        # 直接 join 的形状身份走统一验证器（round05 问题3 起多轮递进的
        # 完整形态，round08 问题1 与 RoPE 归属/复制锚定收敛到同一入口）。
        for node_id in node_ids:
            reason = _shape_failure(op_id, node_id)
            if reason is not None:
                _gap(op_id, ir_ops[op_id]["op_type"], reason)
                return False
        for node_id in node_ids:
            entries = _direct_entries(node_id)
            op_layers[op_id].extend((entry, 1.0) for entry in entries)
            direct_cycles[op_id] += sum(e["engine_cycles"] for e in entries)
            claimed_nodes.add(node_id)
            node_op_map[node_id] = op_id
        op_node[op_id] = node_ids[0]
        op_label[op_id] = node_label[node_ids[0]]
        op_join[op_id] = join
        return True

    def _emit(op_id: int, node_id: int, join: str) -> bool:
        return _emit_nodes(op_id, [node_id], join)

    pending = set(b0_ops)

    # 3a. 逐头四族：_head<N> ↔ q_head_id；合批解码的 G 份逐头层按头号合并
    head_groups: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    for node_id in sorted(node_layers):
        family, identity = _classify(node_label[node_id])
        if family != "head":
            continue
        op_type, head = identity
        key_head = head % num_heads if frames_batch > 1 else head
        head_groups[(op_type, key_head)].append(node_id)
    for (op_type, head), node_ids in sorted(head_groups.items()):
        op_id = next((o for o in sorted(pending)
                      if ir_ops[o]["op_type"] == op_type
                      and ir_ops[o].get("q_head_id") == head), None)
        if op_id is None:
            continue
        _emit_nodes(op_id, node_ids, "name_id")
        pending.discard(op_id)
    # 3b. GEMM 按 semantic_role 对位
    for node_id in sorted(node_layers):
        family, role = _classify(node_label[node_id])
        if family != "gemm" or node_id in op_node.values():
            continue
        op_id = next((o for o in sorted(pending)
                      if ir_ops[o]["op_type"] == "GEMM"
                      and ir_ops[o].get("semantic_role") == role), None)
        if op_id is None:
            continue
        _emit(op_id, node_id, "name_id")
        pending.discard(op_id)
    # 3c. RMSNORM 按缓冲宽度对位；同宽的前后归一化用下游投影角色区分
    def _gemm_roles_after(node_id: int) -> set:
        roles: set = set()
        stack = list(by_src.get(node_id, []))
        seen: set = set()
        while stack:
            nxt = stack.pop()
            if nxt in seen or nxt not in node_label:
                continue
            seen.add(nxt)
            family, identity = _classify(node_label[nxt])
            if family == "gemm":
                roles.add(identity)
            elif family == "dq":
                stack.extend(by_src.get(nxt, []))
        return roles

    def _ir_user_roles(op_id: int) -> set:
        roles: set = set()
        for dep in ir.get("dependencies") or []:
            if dep.get("src_op_id") != op_id:
                continue
            dst = ir_ops.get(dep.get("dst_op_id"))
            if dst and dst["op_type"] == "GEMM" and dst.get("semantic_role"):
                roles.add(dst["semantic_role"])
        return roles

    rms_nodes = sorted(n for n in node_layers
                       if _classify(node_label[n])[0] == "rmsnorm")
    rms_ops = sorted(o for o in pending if ir_ops[o]["op_type"] == "RMSNORM")
    rms_by_width: Dict[int, List[int]] = defaultdict(list)
    for node_id in rms_nodes:
        widths = {dims[-1] for dims in
                  (_main_buffers(node_id, layer_input_dims) or ()) if dims}
        if len(widths) == 1:
            rms_by_width[next(iter(widths))].append(node_id)
    assigned_rms: set = set()
    for op_id in rms_ops:
        shapes = ir_ops[op_id].get("input_shapes") or []
        width = shapes[0][-1] if shapes and isinstance(shapes[0][-1], int) else None
        candidates = [n for n in rms_by_width.get(width, [])
                      if n not in assigned_rms]
        if len(candidates) > 1:
            roles = _ir_user_roles(op_id)
            if roles:
                matched = [n for n in candidates
                           if _gemm_roles_after(n) & roles]
                if len(matched) == 1:
                    candidates = matched
        if not candidates:
            # 证据缺失时仍把算子送到统一形状验证器，报出缺证据原因。
            remaining = [n for n in rms_nodes if n not in assigned_rms]
            unknown = [n for n in remaining
                       if all(n not in nodes
                              for nodes in rms_by_width.values())]
            if len(unknown) == 1:
                candidates = unknown
            elif remaining:
                candidates = [remaining[0]]
        if len(candidates) != 1:
            continue
        node_id = candidates[0]
        _emit(op_id, node_id, "name_id")
        pending.discard(op_id)
        assigned_rms.add(node_id)
    # 3d. VECTOR_MUL 单对位；VECTOR_ADD 按边数据流对位（上游含 o_proj 优先）
    mul_nodes = sorted(n for n in node_layers
                       if _classify(node_label[n])[0] == "vector_mul")
    mul_ops = sorted(o for o in pending
                     if ir_ops[o]["op_type"] == "VECTOR_MUL")
    for node_id, op_id in zip(mul_nodes, mul_ops):
        _emit(op_id, node_id, "name_id")
        pending.discard(op_id)
    add_nodes = [n for n in node_layers
                 if _classify(node_label[n])[0] == "vector_add"]
    add_nodes.sort(key=lambda n: (0 if any(
        "_o_proj_" in node_label[u] for u in by_dst.get(n, [])) else 1, n))
    add_ops = sorted(o for o in pending
                     if ir_ops[o]["op_type"] == "VECTOR_ADD")
    for node_id, op_id in zip(add_nodes, add_ops):
        _emit(op_id, node_id, "name_id")
        pending.discard(op_id)
    # 3e. RoPE 组：厂商把逐头 rope 融进整张量的 mul/mul/add 层，按 block 内
    # ROPE 算子数均摊，总量守恒（摊法见偏差说明）。份额取 切片/总量，
    # 使逐算子 memory 恰等于 round(share×层值)，聚合可独立重算。归属前先过
    # 统一形状身份验证（round08 问题1）：RoPE 与厂商 rope 节点是逐头切片
    # 关系，输入输出错形或输入数量不符的算子进 gaps，不得直接发放实测档位；
    # 份额只在通过验证的算子间均摊，总量守恒口径不变。
    rope_nodes = sorted(n for n in node_layers
                        if _classify(node_label[n])[0] == "rope")
    rope_ops = sorted(o for o in pending if ir_ops[o]["op_type"] == "ROPE")
    ir_inputs: Dict[int, List[str]] = defaultdict(list)
    for dep in ir.get("dependencies") or []:
        tid = str(dep.get("tensor_id") or "")
        if tid and isinstance(dep.get("dst_op_id"), int):
            ir_inputs[dep["dst_op_id"]].append(tid)

    def _rope_op_role(op_id: int) -> Optional[str]:
        tids = ir_inputs.get(op_id, [])
        if any(".q." in tid for tid in tids):
            return "q"
        if any(".k_current" in tid or ".k." in tid for tid in tids):
            return "k"
        return None

    def _rope_node_role(node_id: int) -> Optional[str]:
        widths = {dims[-1] for dims in
                  (_main_buffers(node_id, layer_input_dims) or ()) if dims}
        q_width, kv_width = num_heads * head_dim, num_kv_heads * head_dim
        if q_width == kv_width:
            return None
        if q_width in widths and kv_width not in widths:
            return "q"
        if kv_width in widths and q_width not in widths:
            return "k"
        return None

    rope_roles = {node_id: _rope_node_role(node_id) for node_id in rope_nodes}
    op_roles = {op_id: _rope_op_role(op_id) for op_id in rope_ops}
    role_split = (rope_nodes and all(rope_roles.values())
                  and len(set(rope_roles.values())) == len(rope_nodes)
                  and all(op_roles.values()))
    if role_split:
        for node_id in rope_nodes:
            role = rope_roles[node_id]
            factor = num_heads if role == "q" else num_kv_heads
            ops_of_role = [op_id for op_id in rope_ops
                           if op_roles[op_id] == role]
            valid: List[int] = []
            for op_id in ops_of_role:
                failure = next((reason for reason in
                                (_shape_failure(op_id, other, head_factor=factor)
                                 for other in rope_nodes
                                 if rope_roles[other] == role) if reason), None)
                if failure is not None:
                    _gap(op_id, ir_ops[op_id]["op_type"], failure)
                else:
                    valid.append(op_id)
            if not valid:
                continue
            for name in node_layers[node_id]:
                layer = vendor_phases[name]
                total = int(layer["memory_bytes"])
                for op_id, memory in zip(valid, _split_int(total, len(valid))):
                    share = memory / total if total else 1.0 / len(valid)
                    op_layers[op_id].append(
                        (_share_entry(layer, share, memory), share))
                    op_node[op_id] = node_id
                    node_op_map[node_id] = op_id
                    op_label[op_id] = node_label[node_id]
                    op_join[op_id] = "signature"
                claimed_nodes.add(node_id)
            for op_id in valid:
                pending.discard(op_id)
    else:
        valid_rope_ops: List[int] = []
        for op_id in rope_ops:
            failure = next((reason for reason in
                            (_shape_failure(op_id, node_id)
                             for node_id in rope_nodes) if reason), None)
            if failure is not None:
                _gap(op_id, ir_ops[op_id]["op_type"], failure)
            else:
                valid_rope_ops.append(op_id)
        if rope_nodes and valid_rope_ops:
            for node_id in rope_nodes:
                for name in node_layers[node_id]:
                    layer = vendor_phases[name]
                    total = int(layer["memory_bytes"])
                    for op_id, memory in zip(valid_rope_ops,
                                             _split_int(total,
                                                        len(valid_rope_ops))):
                        share = memory / total if total else 1.0 / len(valid_rope_ops)
                        op_layers[op_id].append(
                            (_share_entry(layer, share, memory), share))
                        op_node[op_id] = node_id
                        node_op_map[node_id] = op_id
                        op_label[op_id] = node_label[node_id]
                        op_join[op_id] = "signature"
                    claimed_nodes.add(node_id)
            for op_id in valid_rope_ops:
                pending.discard(op_id)
    # 3f. DQ 组：块首量化整份归 QUANT；其余按 gml 边归属到消费算子，
    # 多消费者按消费层直接周期比例拆分
    node_op = node_op_map

    def _block_head_quant(dq_node: int) -> Optional[int]:
        # 块首量化：DQ 组的上游是已映射的块首 RMSNorm，且 IR 中该 RMSNORM
        # 算子的前一个算子是 QUANT。
        rms = next((u for u in by_dst.get(dq_node, [])
                    if u in node_op
                    and _classify(node_label[u])[0] == "rmsnorm"), None)
        if rms is None:
            return None
        op_id = node_op[rms] - 1
        if op_id in ir_ops and ir_ops[op_id]["op_type"] == "QUANT":
            return op_id
        return None

    for node_id in sorted(n for n in node_layers
                          if _classify(node_label[n])[0] == "dq"):
        consumers = [node_op[c] for c in by_src.get(node_id, [])
                     if c in node_op]
        quant_op = _block_head_quant(node_id)
        if quant_op is not None:
            # IR 的 QUANT 与厂商 DQ 是同一次物理量化，整份归 QUANT 不再拆分。
            consumers = [quant_op]
        if not consumers:
            _gap(None, vendor_phases[node_layers[node_id][0]]["op_type"],
                 f"DQ 组 {node_label[node_id]} 的下游没有可归属的已映射算子")
            continue
        # DQ 自身的必需证据（round11 问题1）：主张量的 gml original_shape
        # 与 M1 逐层主输出缓冲统一进共享验证器，任一缺失或不同域即 gaps
        # ——不允许保留「有形状才检查」的旁路，其余 DQ 推出的全局编译
        # 窗口不能替代本组的形状身份。
        dq_shape = node_shapes.get(node_id)
        if dq_shape is None:
            _gap(None, vendor_phases[node_layers[node_id][0]]["op_type"],
                 f"DQ 组 {node_label[node_id]} 缺少 gml original_shape："
                 "量化张量形状身份缺失，实测档位不可无证据分摊")
            continue
        dq_mains = _main_buffers(node_id, layer_output_dims)
        if dq_mains is None:
            _gap(None, vendor_phases[node_layers[node_id][0]]["op_type"],
                 f"DQ 组 {node_label[node_id]} 的 M1 输出缓冲缺少名字证据"
                 "（orig_buff_name 缺失，采集层转空串）：角色不可判定，"
                 "实测档位不可无证据分摊")
            continue
        if not dq_mains:
            _gap(None, vendor_phases[node_layers[node_id][0]]["op_type"],
                 f"DQ 组 {node_label[node_id]} 缺少 M1 主输出缓冲证据："
                 "量化张量的厂商侧形状无从核对，实测档位不可无证据分摊")
            continue
        if any(not _dims_domain_ok(dims, list(dq_shape), True, num_heads,
                                   frames_batch=frames_batch)
               for dims in dq_mains):
            _gap(None, vendor_phases[node_layers[node_id][0]]["op_type"],
                 f"DQ 组 {node_label[node_id]} 的 M1 主输出缓冲 {dq_mains} "
                 f"与 gml original_shape {list(dq_shape)} 不在同一形状域"
                 "（须全等或逐头切片）：形状主张自相矛盾，不可分摊")
            continue
        # 消费者切片校验（round05 问题3）：IR 与编译图不同形状域时，
        # 量化代价不可归属到该算子——违例进 gaps，不参与比例拆分。
        # 合法域与直接 join 共用头几何（round09 问题1）。
        incompatible = [
            op_id for op_id in consumers
            if not _consumes_dq_slice(ir_ops[op_id], dq_shape, window,
                                      num_heads, frames_batch=frames_batch)]
        for op_id in incompatible:
            _gap(op_id, ir_ops[op_id]["op_type"],
                 f"DQ 组 {node_label[node_id]} 的量化张量形状 "
                 f"{list(dq_shape)} 与算子输入形状 "
                 f"{ir_ops[op_id].get('input_shapes')} 不在同一个"
                 "形状域（切片体积语义不成立）")
        consumers = [op_id for op_id in consumers
                     if op_id not in set(incompatible)]
        if not consumers:
            continue
        weights = [direct_cycles.get(op_id, 0.0) for op_id in consumers]
        total_weight = sum(weights)
        for op_id, weight in zip(consumers, weights):
            factor = (weight / total_weight if total_weight
                      else 1.0 / len(consumers))
            for name in node_layers[node_id]:
                layer = vendor_phases[name]
                shared = _share_entry(layer, factor, int(round(
                    layer["memory_bytes"] * factor)))
                op_layers[op_id].append((shared, factor))
            claimed_nodes.add(node_id)
        if quant_op is not None:
            op_node[quant_op] = node_id
            node_op_map[node_id] = quant_op
            op_label[quant_op] = node_label[node_id]
            op_join[quant_op] = "signature"
            pending.discard(quant_op)
    for node_id in sorted(node_layers):
        if node_id not in claimed_nodes:
            _gap(None, vendor_phases[node_layers[node_id][0]]["op_type"],
                 f"phase 层所属 GML 节点 {node_label[node_id]} 没有对齐到任何 "
                 "genesim 算子")

    # 4. 汇总算子条目（stages 聚合在这里统一做）
    _operators: Dict[str, Dict[str, Any]] = {}
    for op_id in sorted(op_layers):
        op = ir_ops[op_id]
        refs = sorted(
            ({"phase": entry["layer_name"], "share": share}
             for entry, share in op_layers[op_id]),
            key=lambda ref: ref["phase"])
        entry = OperatorPhaseCost(
            op_id=op_id, op_type=op["op_type"],
            gml_node_id=op_node.get(op_id),
            gml_label=op_label.get(op_id, ""),
            vendor_layers=tuple(refs),
            join=op_join[op_id],
            stages=_stage_agg([entry for entry, _ in op_layers[op_id]],
                              aggregate))
        _operators[str(op_id)] = asdict(entry)

    def _rule_entry(op_id: int, op_type: str, join: str,
                    price: Dict[str, Any]) -> Dict[str, Any]:
        # 无厂商层的算子条目：无档位无引用，计价依据全在 price。
        return asdict(OperatorPhaseCost(
            op_id=op_id, op_type=op_type, gml_node_id=None, gml_label="",
            vendor_layers=(), join=join, stages={}, price=price))

    def _formula_rule(op: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        # 实测块外的算子以同类型同形状的已映射算子为参考：计算周期取参考层
        # 的计算周期，净字节取参考层输入、输出与权重的字节数。
        signature = _op_signature(op)
        reference = next(
            (entry for raw, entry in sorted(_operators.items(),
                                            key=lambda kv: int(kv[0]))
             if int(raw) != op["op_id"]
             and entry["op_type"] == op["op_type"]
             and _op_signature(ir_ops[int(raw)]) == signature
             and entry["vendor_layers"]),
            None)
        if reference is None:
            return None
        layers = reference["vendor_layers"]
        weights = sum((vendor_phases[ref["phase"]].get("weights_bytes") or 0)
                      * ref["share"] for ref in layers)
        return {
            "source": "formula",
            "basis": "实测图外的算子：计算周期取同型同形状厂商层的计算周期，"
                     "净字节取该层输入、输出与权重字节数",
            "stages": {
                stage: {"net_bytes": agg["memory_bytes"] + round(weights),
                        "compute_cycles": agg["compute_cycles"],
                        "reference": sorted(ref["phase"] for ref in layers)}
                for stage, agg in reference["stages"].items()}}

    # 5. 实测块内剩余算子与其余算子：absorbed / 视图类 / 公式 / 复制 / gap。
    # 已在统一验证中进 gaps 的算子（RoPE 归属失败等）不重复记 gap。
    for op_id in sorted(b0_ops):
        if op_id in op_layers or op_id in gapped_ops:
            continue
        op = ir_ops[op_id]
        if op_id in absorbed_ops:
            _operators[str(op_id)] = asdict(OperatorPhaseCost(
                op_id=op_id, op_type=op["op_type"], gml_node_id=None,
                gml_label="", vendor_layers=(), join="absorbed", stages={}))
        elif op["op_type"] in VIEW_OP_TYPES:
            _operators[str(op_id)] = _rule_entry(
                op_id, op["op_type"], "view", VIEW_PRICE[op["op_type"]])
        else:
            _gap(op_id, op["op_type"],
                 "实测 block 内未能对齐到任何厂商 phase 层")
    replicated = 0
    for op_id in sorted(ir_ops):
        if op_id in b0_ops or op_id in op_layers:
            continue
        op = ir_ops[op_id]
        if op_id in absorbed_ops:
            _operators[str(op_id)] = asdict(OperatorPhaseCost(
                op_id=op_id, op_type=op["op_type"], gml_node_id=None,
                gml_label="", vendor_layers=(), join="absorbed", stages={}))
            continue
        if op["op_type"] in VIEW_OP_TYPES:
            _operators[str(op_id)] = _rule_entry(
                op_id, op["op_type"], "view", VIEW_PRICE[op["op_type"]])
            continue
        position = next((op_id - start for start in quants
                         if start <= op_id < start + block_len), None)
        if position is None:
            rule = _formula_rule(op) if allow_formula else None
            if rule is None:
                _gap(op_id, op["op_type"],
                     "不在实测 decode block 图域内，且没有同型同形状的已映射"
                     "算子可作公式参考（或未开 --allow-formula）")
                continue
            _operators[str(op_id)] = _rule_entry(
                op_id, op["op_type"], "formula", rule)
            continue
        source_id = b0_start + position
        source = _operators.get(str(source_id))
        source_op = ir_ops.get(source_id)
        sig = _op_signature(op)
        source_sig = _op_signature(source_op) if source_op else None
        # 复制必须锚定已通过统一验证的源算子（round08 问题1）：源条目要
        # 带实测档位（vendor_layers 非空），只做签名互比会放过「源本身
        # 未过审、两侧恰好同错」的形态。
        if (source is None or not source.get("vendor_layers")
                or source_sig != sig):
            _gap(op_id, op["op_type"],
                 f"与实测 block 同位算子（op{source_id}）结构签名不一致"
                 "（类型/角色/头号或输入输出形状），或源算子未通过形状"
                 "身份验证，不复制实测档位")
            continue
        replica = dict(source)
        replica["op_id"] = op_id
        replica["op_type"] = op["op_type"]
        replica["join"] = "signature"
        _operators[str(op_id)] = replica
        replicated += 1

    for name in unreduced:
        _gap(None, vendor_phases[name]["op_type"],
             f"phase 层 {name} 无法还原到 GML 节点（最长前缀无命中）")

    coverage = {
        "vendor_layers": len(vendor_phases),
        # 实测块内拿到厂商层的算子数（复制算子单列 replicated_ops）
        "mapped_ops": sum(1 for raw_op_id, e in _operators.items()
                          if e["vendor_layers"]
                          and int(raw_op_id) in b0_ops),
        "absorbed_ops": sum(1 for e in _operators.values()
                            if e["join"] == "absorbed"),
        "replicated_ops": replicated,
        "view_ops": sum(1 for e in _operators.values()
                        if e["join"] == "view"),
        "formula_ops": sum(1 for e in _operators.values()
                           if e["join"] == "formula"),
        "gaps": gaps,
    }
    return {"operators": _operators, "coverage": coverage}
