"""从编译产物的 FX 图自产 GeneSim 骨架 IR（整图模式专用）。

整图模式不再 subprocess 调 genesim 的 model_parser：骨架的算子表、依赖、
层分组与模型身份全部由编译器仓从 ``compiled.prefill_gm`` 推导。判据是
``placement_export._pl_head`` 的全部校验（指纹自洽、subgraphs/num_layers、
模型身份与编译配置一致）；GEMM 与图上权重一一对应，分块的 lm_head 折叠回
一个逻辑输出头。
"""

from __future__ import annotations

import re
from typing import Any

from .ir_fingerprint import fingerprint_ir

# host 端点编号，与 genesim 的 HOST_OP_ID 一致。
_HOST_OP_ID = -1
_ELEMENT_BYTES = 2  # 执行 dtype 统一 float16。

# 权重名 → (层号或 None, 投影身份, 专家号)。专家模式在前，先于普通 FFN 命中。
_WEIGHT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\."
                r"(gate_proj|up_proj|down_proj)\.weight$"), "expert"),
    (re.compile(r"layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
                r"\.weight$"), "attn"),
    (re.compile(r"layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$"),
     "ffn"),
    (re.compile(r"layers\.(\d+)\.mlp\.gate\.weight$"), "router"),
    (re.compile(r"(?:^|\.)lm_head\.weight$"), "lm_head"),
)

# 归一化权重的 FX 名 → 骨架依赖的 tensor_id（genesim 命名惯例）。
_NORM_TENSOR_IDS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"layers\.(\d+)\.input_layernorm\.weight$"),
     "layer.{0}.attention_norm.weight"),
    (re.compile(r"layers\.(\d+)\.post_attention_layernorm\.weight$"),
     "layer.{0}.ffn_norm.weight"),
    (re.compile(r"layers\.(\d+)\.self_attn\.(q_norm|k_norm)\.weight$"),
     "layer.{0}.{1}.weight"),
)

_LAYER_RE = re.compile(r"layers\.(\d+)")

# 前向穿过的权重加工节点：分块 slice 与量化/转型拷贝。
_THROUGH_TARGETS = ("aten.slice.Tensor", "aten._to_copy.default",
                    "aten.to.dtype")

# MoE 路由链的生产者目标：消费这些节点的乘加是门控加权，不进骨架。
_ROUTE_TARGETS = frozenset((
    "aten.where.ScalarOther", "aten.scatter.value", "aten.scatter.src",
    "aten.zeros_like.default", "aten.topk.default", "aten.softmax.int",
    "aten.sum.dim_IntList", "aten.div.Tensor",
))


def _arg_nodes(node):
    """节点的实参节点列表：展开 torch 传参里的 list/tuple（如 cat 的 tensors）。"""
    found = []
    for arg in getattr(node, "args", ()):
        if hasattr(arg, "name"):
            found.append(arg)
        elif isinstance(arg, (list, tuple)):
            found.extend(a for a in arg if hasattr(a, "name"))
    return found


def _target_name(node) -> str:
    """FX 节点目标的可比较名；逐元素融合函数统一记一类。"""
    qual = getattr(node.target, "__qualname__", "")
    if qual.startswith("_fused_target"):
        return "fused.elementwise"
    return str(node.target)


def _weight_attr(node):
    """线性节点的权重实参前向穿 slice/量化拷贝，返回 get_attr 节点。"""
    weight = node.args[1] if len(node.args) > 1 else None
    while (weight is not None and hasattr(weight, "op")
           and weight.op == "call_function"
           and str(weight.target) in _THROUGH_TARGETS):
        weight = weight.args[0] if weight.args else None
    return (weight if weight is not None and hasattr(weight, "op")
            and weight.op == "get_attr" else None)


def _weight_role(attr_node):
    """权重 get_attr → (层号/None, 身份, 专家号)；不是投影权重返回 None。"""
    for pattern, kind in _WEIGHT_PATTERNS:
        match = pattern.search(attr_node.target)
        if match is None:
            continue
        if kind == "expert":
            return int(match.group(1)), match.group(3), int(match.group(2))
        if kind in ("attn", "ffn"):
            return int(match.group(1)), match.group(2), -1
        if kind == "router":
            return int(match.group(1)), "router", -1
        return None, "lm_head", -1
    return None


def _node_layer(node) -> int | None:
    """从 nn_module_stack 反查层号；模块级（无层）返回 None。"""
    stack = node.meta.get("nn_module_stack") or {}
    layers = [int(m.group(1)) for m in (
        _LAYER_RE.search(path) for path, _ in stack.values()) if m]
    return layers[-1] if layers else None


def _shape_of(node):
    """节点 val 的形状；取不到返回 None。"""
    val = (node.meta.get("val") if hasattr(node, "meta") else None)
    if val is None:
        return None
    try:
        return tuple(int(d) for d in val.shape)
    except (AttributeError, TypeError):
        return None


def _norm_shape(shape, batch: int, seq_len: int) -> list:
    """FX 具体形状 → 骨架符号形状：去 batch 前导维，序列维记 Tq。"""
    dims = list(shape)
    if dims and dims[0] == batch:
        dims = dims[1:]
    return ["Tq" if d == seq_len else d for d in dims]


def _bytes_coeffs(shapes: list[list]) -> dict:
    """激活字节系数：Tq 维进键名，常量部分按其余维乘积 × 2 字节。"""
    constant = 2
    symbolic = False
    for shape in shapes:
        for dim in shape:
            if isinstance(dim, str):
                symbolic = True  # Tq / Tp+Tq 都是随 token 线性的维。
            else:
                constant *= int(dim)
    return {"Tq": constant} if symbolic else {"constant": constant}


def _mk_op(op_id: int, op_type: str, in_shapes, out_shapes, **extra) -> dict:
    """按 genesim Operator.to_dict 的键集造一条算子记录。"""
    op = {
        "op_id": op_id, "op_type": op_type,
        "input_shapes": [list(s) for s in in_shapes],
        "output_shapes": [list(s) for s in out_shapes],
        "flops": 0.0, "data_bytes": 0.0,
        "flops_coeffs": {}, "data_bytes_coeffs": {},
        "arith_intensity": 0.0, "device_hint": "auto",
        "is_split": False, "parent_op_id": -1, "split_dim": None,
        "attached_pu_id": -1, "node_id": -1, "vpu_id": -1,
        "semantic_role": "", "q_head_id": -1, "kv_head_id": -1,
        "expert_id": -1, "moe_cost_role": "",
        "local_input_shapes": [], "local_output_shapes": [],
        "kernel_tile_size": 0, "source_name": "", "mram_traffic_bytes": 0.0,
    }
    op.update(extra)
    return op


def _mk_dep(src: int, dst: int, tensor_id: str, *,
            always: dict | None = None, resident: int | None = None) -> dict:
    """按 genesim Dependency.to_dict 的键集造一条依赖记录。"""
    return {
        "src_op_id": src, "dst_op_id": dst,
        "always_bytes_coeffs": always or {},
        "first_use_bytes_coeffs": {} if resident is None
        else {"constant": resident},
        "resident_bytes_coeffs": {} if resident is None
        else {"constant": resident},
        "first_use_scope": "request" if resident is None else "model",
        "tensor_id": tensor_id,
    }


def _has_rsqrt(node, depth: int = 0) -> bool:
    """实参生产链上是否出现 rsqrt（区分 norm 与其它一维乘）。"""
    if depth > 4 or not hasattr(node, "args"):
        return False
    if hasattr(node, "target") and str(node.target) == "aten.rsqrt.default":
        return True
    return any(_has_rsqrt(a, depth + 1) for a in node.args
               if hasattr(a, "name"))


def _rope_cat(node) -> bool:
    """cat 是否为 rotate_half 的拼接（实参链上有 neg）。"""
    for arg in _arg_nodes(node):
        if str(getattr(arg, "target", "")) == "aten.neg.default":
            return True
        if str(getattr(arg, "target", "")) == "aten.slice.Tensor" and any(
                str(getattr(a, "target", "")) == "aten.neg.default"
                for a in _arg_nodes(arg)):
            return True
    return False


def _classify(gm, compiled, num_heads: int, num_kv_heads: int):
    """一遍 FX 走查：锚点 → 算子素材，模式内节点 → internal 标记。

    模式内节点只可能是 mul/add：norm 的 eps 加与首乘、RoPE 的乘加、MoE
    的门控加权链。判定用触达式——实参的生产链一两跳内碰到 rsqrt/mean/pow、
    位置编码 getitem 或路由目标，就算模式内部；图序保证生产者先被标记。
    """
    batch = int(compiled.batch_size)
    seq_len = int(compiled.prefill_seq_len)
    nodes = list(gm.graph.nodes)

    cos_sin = {n.name for n in nodes if n.op == "call_function"
               and str(n.target) == "<built-in function getitem>"
               and _arg_nodes(n)
               and str(getattr(_arg_nodes(n)[0], "target", "")
                       ) == "wrap_with_set_grad_enabled"}
    touch = {n.name for n in nodes if n.op == "call_function"
             and _target_name(n) in (
                 "aten.rsqrt.default", "aten.mean.dim",
                 "aten.pow.Tensor_Scalar")} | cos_sin
    touch |= {n.name for n in nodes
              if n.op == "call_function"
              and _target_name(n) in _ROUTE_TARGETS}

    # RMSNORM 锚：与归一化权重相乘的 mul，整条 norm 链折进这一个算子。
    norm_anchors: dict[str, str] = {}
    for node in nodes:
        if node.op != "call_function" or _target_name(node) != "aten.mul.Tensor":
            continue
        weight_arg = next(
            (a for a in node.args if hasattr(a, "op") and a.op == "get_attr"
             and _shape_of(a) and len(_shape_of(a)) == 1), None)
        others = [a for a in node.args if a is not weight_arg]
        if weight_arg is not None and any(
                _has_rsqrt(a) for a in others if hasattr(a, "name")):
            norm_anchors[node.name] = weight_arg.target

    def producers_within_two(node) -> list:
        """实参与实参的生产者（两跳内的节点名）。"""
        names = []
        for arg in _arg_nodes(node):
            names.append(arg.name)
            names.extend(sub.name for sub in _arg_nodes(arg))
        return names

    internal: set[str] = set()
    for node in nodes:
        if (node.op != "call_function"
                or _target_name(node) not in ("aten.mul.Tensor",
                                              "aten.add.Tensor")
                or node.name in norm_anchors):
            continue
        if any(name in touch or name in internal
               for name in producers_within_two(node)):
            internal.add(node.name)

    anchors: list[tuple[Any, dict]] = []
    seen_gemms: set[tuple] = set()
    for node in nodes:
        if node.op != "call_function" or node.name in internal:
            continue
        target = _target_name(node)
        shape = _shape_of(node)
        spec: dict | None = None
        if target == "aten.linear.default":
            attr = _weight_attr(node)
            role = _weight_role(attr) if attr is not None else None
            if role is None:
                raise ValueError(
                    f"线性节点 {node.name} 的权重不是已知投影："
                    f"{attr.target if attr is not None else None}")
            layer, semantic, expert = role
            key = (layer, semantic, expert)
            if key in seen_gemms:
                continue  # 分块副本折叠：逻辑 GEMM 已在首个分块登记。
            seen_gemms.add(key)
            weight = _shape_of(attr)
            spec = {"op_type": "GEMM", "layer": layer,
                    "semantic_role": semantic, "expert_id": expert,
                    "weight_attr": attr.target,
                    "input_shapes": [["Tq", weight[1]]],
                    "output_shapes": [["Tq", weight[0]]]}
        elif target == "aten.embedding.default":
            attr = next((a for a in node.args
                         if hasattr(a, "op") and a.op == "get_attr"), None)
            weight = _shape_of(attr)
            spec = {"op_type": "GATHER", "layer": None,
                    "weight_attr": attr.target,
                    "input_shapes": [["Tq"]],
                    "output_shapes": [["Tq", weight[1]]]}
        elif target == "aten.scaled_dot_product_attention.default":
            # 注意力按 hf_config 头数展开：每头一条 PAGED_ATTN，GQA 的
            # kv 头号按组映射（与 genesim 模板同式）。
            head_dim = shape[-1]
            layer = _node_layer(node)
            group = num_heads // num_kv_heads
            for h in range(num_heads):
                anchors.append((node, {
                    "op_type": "PAGED_ATTN", "layer": layer,
                    "q_head_id": h, "kv_head_id": h // group,
                    "input_shapes": [["Tq", head_dim],
                                     ["Tp+Tq", head_dim]],
                    "output_shapes": [["Tq", head_dim]]}))
        elif target == "aten.mul.Tensor" and node.name in norm_anchors:
            # RMSNORM：宽度取归一化作用维（qwen3 的 q/k norm 在 head_dim 上）。
            spec = {"op_type": "RMSNORM", "layer": _node_layer(node),
                    "norm_weight": norm_anchors[node.name],
                    "input_shapes": [["Tq", shape[-1]]],
                    "output_shapes": [["Tq", shape[-1]]]}
        elif target == "aten.mul.Tensor":
            ins = [_norm_shape(_shape_of(a) or shape, batch, seq_len)
                   for a in _arg_nodes(node)]
            spec = {"op_type": "VECTOR_MUL", "layer": _node_layer(node),
                    "input_shapes": ins,
                    "output_shapes": [_norm_shape(shape, batch, seq_len)]}
        elif target == "aten.add.Tensor":
            ins = [_norm_shape(_shape_of(a) or shape, batch, seq_len)
                   for a in _arg_nodes(node)]
            spec = {"op_type": "VECTOR_ADD", "layer": _node_layer(node),
                    "input_shapes": ins,
                    "output_shapes": [_norm_shape(shape, batch, seq_len)]}
        elif target in ("aten.view.default", "aten.reshape.default"):
            spec = {"op_type": "RESHAPE", "layer": _node_layer(node),
                    "input_shapes": [_norm_shape(
                        _shape_of(node.args[0]), batch, seq_len)],
                    "output_shapes": [_norm_shape(shape, batch, seq_len)]}
        elif target == "aten.transpose.int":
            spec = {"op_type": "TRANSPOSE", "layer": _node_layer(node),
                    "input_shapes": [_norm_shape(
                        _shape_of(node.args[0]), batch, seq_len)],
                    "output_shapes": [_norm_shape(shape, batch, seq_len)]}
        elif target == "aten.silu.default":
            spec = {"op_type": "SILU", "layer": _node_layer(node),
                    "input_shapes": [_norm_shape(shape, batch, seq_len)],
                    "output_shapes": [_norm_shape(shape, batch, seq_len)]}
        elif target == "aten.topk.default":
            experts = shape[-1] if shape else 0
            spec = {"op_type": "MOE_ROUTE", "layer": _node_layer(node),
                    "device_hint": "cpu",
                    "input_shapes": [["Tq", experts]],
                    "output_shapes": [["Tq", experts]]}
        elif target == "aten.cat.default" and _rope_cat(node):
            spec = {"op_type": "ROPE", "layer": _node_layer(node),
                    "input_shapes": [_norm_shape(shape, batch, seq_len)],
                    "output_shapes": [_norm_shape(shape, batch, seq_len)]}
        if spec is not None:
            anchors.append((node, spec))
    return anchors


def _producer_ops(node, op_of, depth: int = 0) -> list[int]:
    """实参回溯到锚算子：穿过内部与跳过节点，返回生产者 op_id 列表。

    逐头展开后一个 FX 节点可对应多个锚算子（sdpa 逐头），返回全部。
    """
    if depth > 32 or node is None or not hasattr(node, "name"):
        return []
    if node.name in op_of:
        return list(op_of[node.name])
    if node.op != "call_function":
        return []
    found: list[int] = []
    for arg in _arg_nodes(node):
        found.extend(_producer_ops(arg, op_of, depth + 1))
    return found


def _weight_tensor_id(weight_name: str) -> str | None:
    """权重名 → genesim 依赖的权重 tensor_id；非权重返回 None。"""
    for pattern, kind in _WEIGHT_PATTERNS:
        match = pattern.search(weight_name)
        if match is None:
            continue
        if kind == "expert":
            return (f"layer.{match.group(1)}.mlp.experts."
                    f"{match.group(2)}.{match.group(3)}.weight")
        if kind in ("attn", "ffn"):
            return f"layer.{match.group(1)}.{match.group(2)}.weight"
        if kind == "router":
            return f"layer.{match.group(1)}.mlp.gate.weight"
        return "lm_head.weight"
    for pattern, template in _NORM_TENSOR_IDS:
        match = pattern.search(weight_name)
        if match is not None:
            return template.format(*match.groups())
    if weight_name.endswith("embed_tokens.weight"):
        return "model.embed_tokens.weight"
    if weight_name.endswith("norm.weight"):
        return "model.norm.weight"
    return None


def _attr_numel(gm, target: str) -> int:
    """按 dotted 路径取属性张量的元素数。"""
    value = gm
    for part in target.split("."):
        value = getattr(value, part)
    return value.numel()


def _parameter_count(gm) -> int:
    """图上引用的去重 Parameter 元素总量（tied 权重只算一次）。"""
    import torch

    seen: set[int] = set()
    total = 0
    for node in gm.graph.nodes:
        if node.op != "get_attr":
            continue
        value = gm
        for part in node.target.split("."):
            value = getattr(value, part)
        if isinstance(value, torch.nn.Parameter) and id(value) not in seen:
            seen.add(id(value))
            total += value.numel()
    return total


def emit_skeleton_ir(compiled, hf_config):
    """编译产物 → genesim 骨架 schema 的 IR 字典。

    operators 按 FX 节点序编号（分块的 lm_head 折叠为一个逻辑 GEMM），
    注意力按 hf_config 头数逐头展开，每层另合成 QUANT 与 K/V 两个
    MEM_COPY（系数按 genesim 模板公式）；依赖按 FX 数据流回溯加权重
    常驻边，模型身份与编译配置同源。
    """
    gm = compiled.prefill_gm
    hidden = int(hf_config.hidden_size)
    num_layers = int(hf_config.num_hidden_layers)
    num_heads = int(hf_config.num_attention_heads)
    num_kv_heads = int(getattr(
        hf_config, "num_key_value_heads", None) or num_heads)
    anchors = _classify(gm, compiled, num_heads, num_kv_heads)

    operators: list[dict] = []
    dependencies: list[dict] = []
    seen_edges: set[tuple[int, int]] = set()
    op_of: dict[str, list[int]] = {}

    # 模型入口：占位边界算子，按模板惯例并入首层组。
    operators.append(_mk_op(0, "MODEL_INPUT",
                            [["Tq", hidden]], [["Tq", hidden]]))
    dependencies.append(_mk_dep(
        _HOST_OP_ID, 0, "model.input", always={"Tq": hidden * _ELEMENT_BYTES}))

    groups: list[list[int]] = [[] for _ in range(num_layers)]
    groups[0].append(0)
    running_layer = 0
    head_dim = int(getattr(hf_config, "head_dim", None)
                   or hidden // num_heads)
    kv_size = num_kv_heads * head_dim
    quant_done: set[int] = set()
    kv_writes: dict[str, tuple[int, int]] = {}
    for node, spec in anchors:
        # 激活依赖的候选生产者：回溯实参到最近的锚算子。
        arg_ids = [src_id for arg in _arg_nodes(node)
                   for src_id in _producer_ops(arg, op_of)]
        # 无层算子（嵌入、最终归一、输出头）按 FX 序并入当前层。
        layer = spec.get("layer")
        if layer is None:
            layer = running_layer
        # QUANT 合成锚：插在每层 input_layernorm（注意力归一）之前，即模板
        # 的量化位置（层输入 → QUANT → RMSNORM）；非 GEMM 锚取不到显式层号，
        # 层号从归一权重身份解析。
        quant_layer = None
        if spec["op_type"] == "RMSNORM":
            norm_tid = _weight_tensor_id(spec["norm_weight"])
            if (norm_tid is not None
                    and norm_tid.endswith(".attention_norm.weight")):
                quant_layer = int(norm_tid.split(".")[1])
        if quant_layer is not None and quant_layer not in quant_done:
            quant_done.add(quant_layer)
            quant_id = len(operators)
            operators.append(_mk_op(
                quant_id, "QUANT", [["Tq", hidden]], [["Tq", hidden]],
                flops_coeffs={"Tq": 4 * hidden},
                data_bytes_coeffs={"Tq": 2 * hidden * _ELEMENT_BYTES}))
            groups[quant_layer].append(quant_id)
            layer_input = ("layer.0.embedding.output" if quant_layer == 0
                           else f"layer.{quant_layer - 1}.output")
            for src_id in arg_ids:
                if (src_id, quant_id) in seen_edges:
                    continue
                seen_edges.add((src_id, quant_id))
                dependencies.append(_mk_dep(
                    src_id, quant_id, layer_input,
                    always={"Tq": hidden * _ELEMENT_BYTES}))
            arg_ids = [quant_id]  # 层首锚改接量化输出
            # 层首锚（注意力归一）的层号用权重身份修正：running_layer 此刻
            # 还停在上层，会把本层开头的算子错并进上一层组。
            layer = quant_layer
        # MEM_COPY 合成锚：切分生产者之后、层内首个逐头注意力之前。
        if spec["op_type"] == "PAGED_ATTN" and node.name not in kv_writes:
            writes = []
            for name, arg in (("k", node.args[1]), ("v", node.args[2])):
                copy_id = len(operators)
                operators.append(_mk_op(
                    copy_id, "MEM_COPY", [["Tq", kv_size]],
                    [["Tq", kv_size]],
                    data_bytes_coeffs={"Tq": 2 * kv_size * _ELEMENT_BYTES}))
                groups[layer].append(copy_id)
                for src_id in _producer_ops(arg, op_of):
                    if (src_id, copy_id) in seen_edges:
                        continue
                    seen_edges.add((src_id, copy_id))
                    dependencies.append(_mk_dep(
                        src_id, copy_id, f"layer.{layer}.{name}_split",
                        always={"Tq": kv_size * _ELEMENT_BYTES}))
                writes.append(copy_id)
            kv_writes[node.name] = (writes[0], writes[1])
        running_layer = layer
        op_id = len(operators)
        extra = {k: spec[k] for k in
                 ("device_hint", "semantic_role", "q_head_id", "kv_head_id")
                 if k in spec}
        if spec.get("expert_id", -1) >= 0:
            extra["expert_id"] = spec["expert_id"]
            extra["moe_cost_role"] = "expert_work"
        op = _mk_op(op_id, spec["op_type"], spec["input_shapes"],
                    spec["output_shapes"], **extra)
        operators.append(op)
        op_of.setdefault(node.name, []).append(op_id)
        groups[layer].append(op_id)
        for src_id in arg_ids:
            if src_id == op_id or (src_id, op_id) in seen_edges:
                continue
            seen_edges.add((src_id, op_id))
            dependencies.append(_mk_dep(
                src_id, op_id, node.name,
                always=_bytes_coeffs(op["input_shapes"])))
        # 顺序边：KV 缓存写完才能读，字节已记在 MEM_COPY 上。
        if spec["op_type"] == "PAGED_ATTN":
            kv_head = spec["kv_head_id"]
            for src_id, name in zip(kv_writes[node.name], ("k", "v")):
                dependencies.append(_mk_dep(
                    src_id, op_id, f"layer.{layer}.{name}_cache.{kv_head}"))
        # 权重常驻边：GEMM 与 RMSNORM 都按图上权重的真实字节登记。
        weight_name = spec.get("weight_attr") or spec.get("norm_weight")
        if weight_name is not None:
            tensor_id = _weight_tensor_id(weight_name)
            dependencies.append(_mk_dep(
                _HOST_OP_ID, op_id, tensor_id,
                resident=_attr_numel(gm, weight_name) * _ELEMENT_BYTES))

    # 模型出口：词表维输出，并入末层组。
    vocab = int(hf_config.vocab_size)
    operators.append(_mk_op(
        len(operators), "MODEL_OUTPUT", [["Tq", vocab]], [["Tq", vocab]]))
    groups[-1].append(operators[-1]["op_id"])

    moe_experts = int(getattr(hf_config, "num_experts", 0) or 0)
    ir = {
        "model_id": "",
        "num_layers": num_layers,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "hidden_size": hidden,
        "operators": operators,
        "dependencies": dependencies,
        "subgraphs": groups,
        "parameter_bytes": _parameter_count(gm) * _ELEMENT_BYTES,
        "num_parameters": _parameter_count(gm),
        "hf_repo_url": "",
        "model_type": str(hf_config.model_type),
        "vocab_size": vocab,
        "num_kv_heads": num_kv_heads,
        "execution_dtype": "float16",
        "tie_word_embeddings": bool(
            getattr(hf_config, "tie_word_embeddings", False)),
        "model_fingerprint": "",
        "moe_num_experts": moe_experts,
        "moe_top_k": int(getattr(hf_config, "num_experts_per_tok", 0) or 0),
        "moe_intermediate_size": int(
            getattr(hf_config, "moe_intermediate_size", 0) or 0),
        "moe_execution": str(compiled.moe_execution or ""),
    }
    ir["model_fingerprint"] = fingerprint_ir(ir)
    ir["model_id"] = f"{ir['model_type']}:{ir['model_fingerprint'][:16]}"
    return ir
