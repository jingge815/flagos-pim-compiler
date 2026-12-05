"""整图 PIM MLIR 发射：把放置导出的算子素材装配成自包含的单文件图。

文件三段式：版本注释、图段（节点/边/通信条目）、模板段（算子编译缓存
module 文本逐字节嵌入）。图段是自定义 op，FlagTree 不消费这份文件，
kernel 体与缓存产物保持逐字节一致。
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class WholeGraphNode:
    """图段的一个算子节点，名字固定为 op<op_id>。"""

    op_id: int
    template: str        # 引用的模板名（pimir_sha256 前 8 个十六进制字符）。
    layer: int           # 层号；模型级输出头记 -1。
    dpu: int
    op_type: str
    shapes: str          # 阶段形状属性，如 "1x2048,512x2048 -> 1x512"。


@dataclass(frozen=True)
class WholeGraphComm:
    """图段的一条通信条目，after 锚到生产节点（@op<N>）或层（layer<N>）。"""

    type: str            # all_reduce / all_gather / all_to_all / scatter。
    nbytes: int
    dpus: tuple[int, ...]
    after: str


def _attrs_line(phase: str, kv_slot_tokens: int, group_width_max: int,
                dpu_to_cluster) -> str:
    attrs = [
        f'pim.phase = "{phase}"',
        f"pim.kv-slot-tokens = {kv_slot_tokens}",
        f"pim.group-width-max = {group_width_max}",
    ]
    if dpu_to_cluster:
        mapping = ",".join(f"{dpu}:{cluster}" for dpu, cluster in dpu_to_cluster)
        attrs.append(f'pim.dpu-to-cluster = "{mapping}"')
    return "pim.graph attributes {" + ", ".join(attrs) + "} {"


def graph_section(phase: str, kv_slot_tokens: int, group_width_max: int,
                  dpu_to_cluster, nodes, edges, comms) -> str:
    """拼图段文本：属性、节点、边、通信条目，各按传入顺序。"""
    lines = [_attrs_line(phase, kv_slot_tokens, group_width_max, dpu_to_cluster)]
    for node in nodes:
        lines.append(
            f"  pim.node @op{node.op_id} = @{node.template} "
            f'{{layer = {node.layer}, dpu = {node.dpu}, '
            f'op_type = "{node.op_type}", shapes = "{node.shapes}"}}')
    for src, dst in edges:
        lines.append(f"  pim.edge @op{src}:0 -> @op{dst}:0")
    for index, comm in enumerate(comms):
        dpus = ", ".join(str(d) for d in comm.dpus)
        lines.append(
            f"  pim.collective @c{index} {{type = \"{comm.type}\", "
            f"nbytes = {comm.nbytes}, dpus = [{dpus}], after = {comm.after}}}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def assemble_whole_file(graph_text: str, templates) -> str:
    """版本注释 + 图段 + 模板段；模板体逐字节嵌入，缺换行时补一个分隔符。"""
    parts = ["// pim.whole-graph version 1\n", graph_text]
    for name, text in templates:
        body = text if text.endswith("\n") else text + "\n"
        parts.append(f"// @@template @{name}\n{body}")
    return "".join(parts)


def whole_phase_report(node_templates) -> dict:
    """逐模板跑 ir_cost.analyze_ir 产报告段，instances 数引用它的节点数。

    node_templates 每节点一条 (模板名, op_type, 文本, 是否 A 路)；A 路按
    pimir 口径计费，B 路相位链按 oplevel 口径，与 cost_extractor 的用法一致。
    """
    from genesim_bridge.ir_cost import analyze_ir

    report: dict = {}
    counts: dict = {}
    for name, op_type, text, a_path in node_templates:
        counts[name] = counts.get(name, 0) + 1
        if name in report:
            continue
        cost = analyze_ir(
            text, op_type.lower(), grid=(1,), arg_values={},
            ir_level="pimir" if a_path else "oplevel")
        report[name] = {
            "op_type": op_type,
            "flops": float(cost.flops),
            "bytes": float(cost.mram_traffic_bytes),
        }
    for name, entry in report.items():
        entry["instances"] = counts[name]
    return report


# B 路里的线性算子：prefill 的行维（Tq）要乘 batch_size，其余算子不乘。
_BPATH_LINEAR_OPS = frozenset({"GEMV_SCORE", "GEMV_CONTEXT"})


def _shapes_attr(input_shapes, output_shapes) -> str:
    """把阶段解析后的输入输出形状拼成 shapes 属性文本。"""
    def render(shapes):
        return ",".join("x".join(str(d) for d in shape) for shape in shapes)

    return f"{render(input_shapes)} -> {render(output_shapes)}"

_LAYER_RE = re.compile(r"layers\.(\d+)")


def _phase_dim(dim, *, phase: str, batch_size: int, prefill_seq_len: int,
               linear: bool) -> int:
    """把 IR 的符号维按阶段解析成整图静态值。

    Tq 是查询行维：decode 单行、prefill 取包络长（线性算子再乘 batch）；
    Tp+Tq 是 KV 历史维，取 prefill_seq_len 当历史上界。别的符号维直接抛。
    """
    if isinstance(dim, int):
        return int(dim)
    if dim == "Tq":
        value = 1 if phase == "decode" else prefill_seq_len
        if linear and phase == "prefill":
            value *= batch_size
        return value
    if dim == "Tp+Tq":
        return prefill_seq_len
    raise ValueError(f"整图发射遇到未知符号维 {dim!r}：IR 只认 Tq / Tp+Tq")


def _apath_text(m: int, local_in: int, local_out: int, activation,
                dtype: str, hardware) -> str:
    """A 路：按整图行数 M 重编 linear，读回算子编译缓存里的 pim mlir 文本。"""
    from contracts.op_contract import OpCompileRequest
    from opcompiler_bridge.driver import compile_op

    request = OpCompileRequest(
        op="linear",
        arg_shapes=[(m, local_in), (local_out, local_in)],
        hardware=hardware,
        dtype=dtype,
        num_tasklets=hardware.num_tasklets,
        activation=activation,
    )
    result = compile_op(request)
    if result.pimir is not None:
        return result.pimir
    return Path(result.pimir_path).read_text()


def _bpath_text(mnemonic: str, input_shapes, output_shapes, op_type: str,
                hardware) -> str:
    """B 路：按阶段解析后的形状重发相位链，读回落盘文本。"""
    from genesim_bridge.placement_export import _bpath_pimir

    path = _bpath_pimir(mnemonic, input_shapes, output_shapes, op_type,
                        hardware=hardware)
    return Path(path).read_text()


def _comm_anchor_map(gm, placement) -> dict:
    """FX 生产节点名 → GEMM op_id：权重 get_attr 的消费节点即 GEMM 计算节点。"""
    from graph.spec_prop import _consumers_through_slices

    weight_users: dict = {}
    for node in gm.graph.nodes:
        if node.op != "get_attr":
            continue
        for user in _consumers_through_slices(node):
            weight_users[user.name] = node.target
    anchors: dict = {}
    for raw_op_id, entry in (placement.get("operators") or {}).items():
        weight = entry.get("weight")
        if entry.get("op_type") == "GEMM" and weight is not None:
            anchors[weight] = int(raw_op_id)
    return {name: anchors[weight] for name, weight in weight_users.items()
            if weight in anchors}


def _node_layer(gm, name: str) -> int:
    """从节点 meta 的模块栈路径反查层号；模型级（无层）记 -1。"""
    for node in gm.graph.nodes:
        if node.name != name:
            continue
        stack = node.meta.get("nn_module_stack") or {}
        layers = [int(m.group(1)) for m in (
            _LAYER_RE.search(path) for path, _ in stack.values()) if m]
        return layers[-1] if layers else -1
    return -1


def _collect_comms(gm, placement, anchor_of: dict):
    """扫图的 RedistributeEdge 全集（local_slice 除外），after 锚生产者。"""
    from contracts.graph_meta import REDISTRIBUTE_META_KEY

    comms = []
    notes = []
    seen = set()
    for node in gm.graph.nodes:
        for edge in node.meta.get(REDISTRIBUTE_META_KEY, []):
            if edge.edge_id in seen or edge.type == "local_slice":
                continue
            seen.add(edge.edge_id)
            dpus = sorted(set(edge.src_loc.get("dpus", ()))
                          | set(edge.dst_loc.get("dpus", ())))
            op_id = anchor_of.get(edge.src)
            if op_id is not None:
                after = f"@op{op_id}"
            else:
                layer = _node_layer(gm, edge.src)
                after = f"layer{layer}"
                notes.append(
                    f"collective src={edge.src} type={edge.type} "
                    f"锚不到 GEMM，after 记 layer{layer}")
            comms.append(WholeGraphComm(edge.type, int(edge.nbytes),
                                        tuple(int(d) for d in dpus), after))
    return comms, notes


def emit_whole_graph(gm, compiled, placement, ir_dict, *, phase: str,
                     hardware, dtype: str = "float16") -> tuple:
    """装配一个阶段的整图文件文本与报告段。

    节点来自 IR operators 里带放置条目的算子（host/cpu 算子不进 PIM 整图），
    模板按阶段重新取材：GEMM 走 A 路以 M=batch*seq（prefill）或 1（decode）
    重编，其余走 B 路按阶段形状重发；边来自 IR 内部依赖，通信来自图的
    RedistributeEdge。返回 (文件文本, {"templates": 报告段, "notes": 标注})。
    """
    import json

    from genesim_bridge.placement_export import (
        _BPATH_MNEMONIC, _mlp_elementwise_local_width, _with_last_dim,
    )

    if hardware is None:
        from contracts.op_contract import default_hardware_config
        hardware = default_hardware_config()
    batch_size = int(compiled.batch_size)
    prefill_seq_len = int(compiled.prefill_seq_len)
    layer_of = {op_id: layer
                for layer, group in enumerate(ir_dict.get("subgraphs", []))
                for op_id in group}
    operators_by_id = {op["op_id"]: op for op in ir_dict["operators"]}
    fused = {(int(e["layer"]), e["role"]): e["activation"]
             for e in placement.get("fused_activations") or []}

    nodes = []
    node_templates = []
    templates: dict = {}
    apath_cache: dict = {}
    bpath_cache: dict = {}
    entries = placement.get("operators") or {}
    for op in ir_dict["operators"]:
        op_id = op["op_id"]
        entry = entries.get(str(op_id))
        if entry is None:
            continue
        if op["op_type"] == "GEMM":
            shard = entry["shards"][0]
            local_in = int(shard["local_in_features"])
            local_out = int(shard["local_out_features"])
            m = 1 if phase == "decode" else batch_size * prefill_seq_len
            activation = fused.get(
                (layer_of.get(op_id, -1), op.get("semantic_role") or ""))
            key = (m, local_in, local_out, activation)
            if key not in apath_cache:
                apath_cache[key] = _apath_text(
                    m, local_in, local_out, activation, dtype, hardware)
            text = apath_cache[key]
            dpu = int(shard["dpu_id"])
            a_path = True
            shapes = _shapes_attr(
                [(m, local_in), (local_out, local_in)], [(m, local_out)])
        else:
            mnemonic = _BPATH_MNEMONIC.get(op["op_type"])
            if mnemonic is None:
                raise ValueError(
                    f"op{op_id} 的算子类型 {op['op_type']!r} 没有 B 路 mnemonic，"
                    "整图发射不出它的模板")
            local_width = _mlp_elementwise_local_width(
                operators_by_id, placement, ir_dict, op_id)
            input_shapes = op["input_shapes"]
            output_shapes = op["output_shapes"]
            if local_width is not None:
                input_shapes = _with_last_dim(input_shapes, local_width)
                output_shapes = _with_last_dim(output_shapes, local_width)
            linear = op["op_type"] in _BPATH_LINEAR_OPS

            def resolve(shapes):
                return [
                    tuple(_phase_dim(
                        d, phase=phase, batch_size=batch_size,
                        prefill_seq_len=prefill_seq_len, linear=linear)
                        for d in shape)
                    for shape in shapes]

            ins, outs = resolve(input_shapes), resolve(output_shapes)
            key = (op["op_type"], mnemonic, json.dumps(ins), json.dumps(outs))
            if key not in bpath_cache:
                bpath_cache[key] = _bpath_text(
                    mnemonic, ins, outs, op["op_type"], hardware)
            text = bpath_cache[key]
            dpu = int(entry["dpu_id"])
            a_path = False
            shapes = _shapes_attr(ins, outs)
        name = hashlib.sha256(text.encode()).hexdigest()[:8]
        nodes.append(WholeGraphNode(op_id, name, layer_of.get(op_id, -1), dpu,
                                    op["op_type"], shapes))
        node_templates.append((name, op["op_type"], text, a_path))
        templates.setdefault(name, text)

    node_ids = {node.op_id for node in nodes}
    edges = []
    seen_edges = set()
    for dep in ir_dict.get("dependencies") or []:
        src, dst = int(dep["src_op_id"]), int(dep["dst_op_id"])
        if src == -1 or src not in node_ids or dst not in node_ids:
            continue
        if (src, dst) in seen_edges:
            continue
        seen_edges.add((src, dst))
        edges.append((src, dst))

    comms, notes = _collect_comms(gm, placement,
                                  _comm_anchor_map(gm, placement))
    graph = graph_section(phase, int(compiled.kv_slot_tokens), batch_size,
                          placement.get("dpu_to_cluster"), nodes, edges, comms)
    text = assemble_whole_file(graph, list(templates.items()))
    report = {"templates": whole_phase_report(node_templates), "notes": notes}
    return text, report
