"""整图 PIM MLIR 发射：图段文本、模板段拼装、成本报告与装配走查。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from opcompiler_bridge.whole_graph_emitter import (
    WholeGraphComm,
    WholeGraphNode,
    assemble_whole_file,
    graph_section,
    whole_phase_report,
)


def test_graph_section_text() -> None:
    """图段按固定行格式拼装：属性行、节点行、边行、通信行与闭括号。"""
    nodes = [
        WholeGraphNode(op_id=17, template="a1b2c3d4", layer=0, dpu=0,
                       op_type="GEMM", shapes="1x2048,512x2048 -> 1x512"),
        WholeGraphNode(op_id=18, template="e5f6a7b8", layer=0, dpu=1,
                       op_type="QUANT", shapes="1x2048 -> 1x2048"),
    ]
    edges = [(17, 18)]
    comms = [
        WholeGraphComm(type="all_reduce", nbytes=1024, dpus=(0, 1),
                       after="@op17"),
    ]
    text = graph_section(
        "decode", kv_slot_tokens=16, group_width_max=8,
        dpu_to_cluster=[(0, 0), (1, 0)], nodes=nodes, edges=edges,
        comms=comms)
    assert text.splitlines() == [
        'pim.graph attributes {pim.phase = "decode", pim.kv-slot-tokens = 16, '
        'pim.group-width-max = 8, pim.dpu-to-cluster = "0:0,1:0"} {',
        '  pim.node @op17 = @a1b2c3d4 {layer = 0, dpu = 0, op_type = "GEMM", '
        'shapes = "1x2048,512x2048 -> 1x512"}',
        '  pim.node @op18 = @e5f6a7b8 {layer = 0, dpu = 1, op_type = "QUANT", '
        'shapes = "1x2048 -> 1x2048"}',
        "  pim.edge @op17:0 -> @op18:0",
        '  pim.collective @c0 {type = "all_reduce", nbytes = 1024, '
        'dpus = [0, 1], after = @op17}',
        "}",
    ]


def test_graph_section_without_dpu_to_cluster() -> None:
    """没有 dpu_to_cluster 时省去该属性，不能留下尾逗号。"""
    text = graph_section(
        "prefill", kv_slot_tokens=4, group_width_max=1, dpu_to_cluster=None,
        nodes=[WholeGraphNode(op_id=3, template="deadbeef", layer=-1, dpu=2,
                              op_type="GEMM", shapes="32x64,64x64 -> 32x64")],
        edges=[], comms=[])
    assert text.splitlines()[0] == (
        'pim.graph attributes {pim.phase = "prefill", pim.kv-slot-tokens = 4, '
        'pim.group-width-max = 1} {')
    # 通信编号按出现顺序递增。
    comms = [
        WholeGraphComm(type="scatter", nbytes=128, dpus=(0,), after="layer0"),
        WholeGraphComm(type="all_gather", nbytes=256, dpus=(0, 1),
                       after="layer0"),
    ]
    text = graph_section(
        "decode", 16, 8, None,
        nodes=[], edges=[], comms=comms)
    assert '  pim.collective @c0 {type = "scatter", nbytes = 128, ' \
           'dpus = [0], after = layer0}' in text
    assert '  pim.collective @c1 {type = "all_gather", nbytes = 256, ' \
           'dpus = [0, 1], after = layer0}' in text


def test_graph_section_expert_and_to_attrs() -> None:
    """MoE 格式冻结：节点可选 expert_id，通信可选 to 与 expert_id。"""
    nodes = [
        WholeGraphNode(op_id=31, template="a1b2c3d4", layer=0, dpu=0,
                       op_type="GEMM", shapes="1x64,64x32 -> 1x32",
                       expert_id=2),
        # 非专家算子不发 expert_id。
        WholeGraphNode(op_id=32, template="e5f6a7b8", layer=0, dpu=1,
                       op_type="QUANT", shapes="1x32 -> 1x32"),
    ]
    comms = [
        WholeGraphComm(type="all_to_all", nbytes=64, dpus=(0, 1),
                       after="@op30", to="@op31", expert_id=2),
        WholeGraphComm(type="all_reduce", nbytes=128, dpus=(0, 1),
                       after="layer0"),
    ]
    text = graph_section(
        "decode", 16, 8, None, nodes=nodes, edges=[], comms=comms)
    assert ('  pim.node @op31 = @a1b2c3d4 {layer = 0, dpu = 0, '
            'op_type = "GEMM", shapes = "1x64,64x32 -> 1x32", '
            'expert_id = 2}') in text
    assert "expert_id" not in text.split("pim.node @op32")[1].splitlines()[0]
    assert ('  pim.collective @c0 {type = "all_to_all", nbytes = 64, '
            'dpus = [0, 1], after = @op30, to = @op31, expert_id = 2}') in text
    # 未带新属性的通信行保持一期格式。
    assert ('  pim.collective @c1 {type = "all_reduce", nbytes = 128, '
            'dpus = [0, 1], after = layer0}') in text


def test_graph_section_moe_dispatch_node() -> None:
    """MOE_DISPATCH 是 host 静态节点：template 记 '-'，不进模板段。"""
    nodes = [
        WholeGraphNode(op_id=40, template="-", layer=0, dpu=-1,
                       op_type="MOE_DISPATCH", shapes="1 -> 1"),
    ]
    graph = graph_section(
        "decode", 16, 8, None, nodes=nodes, edges=[], comms=[])
    text = assemble_whole_file(graph, [])
    assert ('  pim.node @op40 = @- {layer = 0, dpu = -1, '
            'op_type = "MOE_DISPATCH", shapes = "1 -> 1"}') in text
    assert "// @@template @-" not in text


def test_whole_report_fixed_bytes() -> None:
    """报告条目带 fixed_bytes（权值侧固定搬运字节）：A 路取传入值，B 路恒 0。"""
    report = whole_phase_report([
        ("aa112233", "GEMM", _APATH_TEXT, True, 4096),
        ("bb445566", "SOFTMAX", _BPATH_TEXT, False, 0),
    ])
    assert report["aa112233"]["fixed_bytes"] == 4096
    assert report["bb445566"]["fixed_bytes"] == 0


def test_module_assembly() -> None:
    """整文件：版本注释 + 图段在前、模板段在后，模板体逐字节原样嵌入。"""
    graph = graph_section(
        "decode", 16, 8, None,
        nodes=[WholeGraphNode(op_id=17, template="a1b2c3d4", layer=0, dpu=0,
                              op_type="GEMM", shapes="1x8,8x8 -> 1x8")],
        edges=[], comms=[])
    tmpl_a = 'module attributes {"pim.tile-m" = 1} {\n  tt.func @a() {\n    tt.return\n  }\n}\n'
    tmpl_b = "module {\n  tt.func @b() {\n    tt.return\n  }\n}\n"
    text = assemble_whole_file(graph, [("a1b2c3d4", tmpl_a),
                                       ("e5f6a7b8", tmpl_b)])
    lines = text.splitlines()
    assert lines[0] == "// pim.whole-graph version 1"
    # 节顺序：图段在前、模板段在后。
    assert text.index("pim.graph attributes") < text.index("// @@template @a1b2c3d4")
    assert text.index("// @@template @a1b2c3d4") < text.index("// @@template @e5f6a7b8")
    # 模板体逐字节嵌入：注释行后紧跟原文。
    assert f"// @@template @a1b2c3d4\n{tmpl_a}// @@template @e5f6a7b8\n{tmpl_b}" in text


_APATH_TEXT = """\
module {
  tt.func @k(%a: !tt.ptr<f16>) {
    %c0 = arith.constant 0 : i32
    %c4 = arith.constant 4 : i32
    %c2 = arith.constant 2 : i32
    scf.for %i = %c0 to %c4 step %c2 : i32 {
      %x = pim.dma_load %a, %a : !pim.memdesc<32x64xf16, #pim.mram>
      %d = tt.dot %x, %x : tensor<8x32xf16> * tensor<32x512xf16> -> tensor<8x512xf32>
    }
  }
}
"""

_BPATH_TEXT = """\
module {
  tt.func @softmax(%x: tensor<128x64xf16>) {
    %0 = pim.eltwise %x {phases = [#pim.phase_spec<index = 0, bytes = 2048, unit = vpu>]} : tensor<128x64xf16> -> tensor<128x64xf16>
    %1 = pim.eltwise %0 {phases = [#pim.phase_spec<index = 1, bytes = 1024, unit = cstl, reads = [0]>]} : tensor<128x64xf16> -> tensor<128x64xf16>
    tt.return
  }
}
"""


def test_whole_report_sums() -> None:
    """报告段对每个模板跑 analyze_ir：flops/bytes 按文本算，instances 数节点。"""
    # 两个节点引用同一 A 路模板、一个节点引用 B 路模板。
    report = whole_phase_report([
        ("aa112233", "GEMM", _APATH_TEXT, True, 0),
        ("aa112233", "GEMM", _APATH_TEXT, True, 0),
        ("bb445566", "SOFTMAX", _BPATH_TEXT, False, 0),
    ])
    a = report["aa112233"]
    assert a["op_type"] == "GEMM"
    # 两趟循环 × 每趟 2*8*32*512。
    assert a["flops"] == 2 * 2 * 8 * 32 * 512, a["flops"]
    # 两趟循环 × 每趟 32x64 个 f16。
    assert a["bytes"] == 2 * 32 * 64 * 2, a["bytes"]
    assert a["instances"] == 2
    b = report["bb445566"]
    assert b["op_type"] == "SOFTMAX"
    # 每行 128x64 个元素 × 每元素 1 次运算。
    assert b["flops"] == 2 * 128 * 64, b["flops"]
    assert b["bytes"] == 2048 + 1024, b["bytes"]
    assert b["instances"] == 1


def test_assembly_walk(monkeypatch) -> None:
    """装配走查：节点/边/模板按 IR 与放置条目装配，形状按阶段解析。"""
    import re
    from types import SimpleNamespace

    import opcompiler_bridge.whole_graph_emitter as wge

    ir_dict = {
        "operators": [
            {"op_id": 1, "op_type": "GEMM", "semantic_role": "q_proj",
             "input_shapes": [["Tq", 8]], "output_shapes": [["Tq", 8]]},
            {"op_id": 2, "op_type": "GEMM", "semantic_role": "k_proj",
             "input_shapes": [["Tq", 8]], "output_shapes": [["Tq", 4]]},
            {"op_id": 3, "op_type": "SOFTMAX", "device_hint": "pim",
             "input_shapes": [["Tq", "Tp+Tq"]],
             "output_shapes": [["Tq", "Tp+Tq"]]},
            {"op_id": 5, "op_type": "GEMV_SCORE", "device_hint": "pim",
             "input_shapes": [["Tq", 8], ["Tp+Tq", 8]],
             "output_shapes": [["Tq", 8]]},
            # GELU 没有 B 路 mnemonic 也没有放置条目：不进图。
            {"op_id": 4, "op_type": "GELU", "device_hint": "cpu",
             "input_shapes": [], "output_shapes": []},
        ],
        "dependencies": [
            {"src_op_id": -1, "dst_op_id": 1, "tensor_id": "host"},
            {"src_op_id": 1, "dst_op_id": 2, "tensor_id": "a"},
            {"src_op_id": 2, "dst_op_id": 3, "tensor_id": "b"},
            {"src_op_id": 2, "dst_op_id": 3, "tensor_id": "b-dup"},
            {"src_op_id": 3, "dst_op_id": 5, "tensor_id": "c"},
            {"src_op_id": 3, "dst_op_id": 4, "tensor_id": "dangling"},
        ],
        "subgraphs": [[1, 2, 3, 5, 4]],
    }
    placement = {"operators": {
        "1": {"op_type": "GEMM", "shards": [
            {"dpu_id": 0, "local_in_features": 8, "local_out_features": 8}]},
        "2": {"op_type": "GEMM", "shards": [
            {"dpu_id": 2, "local_in_features": 8, "local_out_features": 4}]},
        "3": {"op_type": "SOFTMAX", "device_hint": "pim", "shards": [],
              "dpu_id": 1},
        "5": {"op_type": "GEMV_SCORE", "device_hint": "pim", "shards": [],
              "dpu_id": 3},
    }, "fused_activations": [
        {"layer": 0, "role": "k_proj", "activation": "silu"}]}
    compiled = SimpleNamespace(kv_slot_tokens=4, batch_size=2,
                               prefill_seq_len=8)
    gm = SimpleNamespace(graph=SimpleNamespace(nodes=[]))

    calls = {"apath": [], "bpath": []}

    def fake_apath(m, local_in, local_out, activation, dtype, hardware):
        calls["apath"].append((m, local_in, local_out, activation))
        return (f"module {{\n  tt.func @a_{m}_{local_in}_{local_out}"
                f"_{activation}() {{\n    tt.return\n  }}\n}}\n")

    def fake_bpath(mnemonic, ins, outs, op_type, hardware):
        calls["bpath"].append((mnemonic, ins, outs, op_type))
        return f"module {{\n  tt.func @b_{ins}() {{\n    tt.return\n  }}\n}}\n"

    monkeypatch.setattr(wge, "_apath_text", fake_apath)
    monkeypatch.setattr(wge, "_bpath_text", fake_bpath)

    text, section = wge.emit_whole_graph(
        gm, compiled, placement, ir_dict, phase="decode", hardware=None)

    # decode：A 路 M=1；softmax 与 GEMV 的 Tq→1、Tp+Tq→8。
    assert (1, 8, 8, None) in calls["apath"]
    assert (1, 8, 4, "silu") in calls["apath"]
    assert ("softmax", [(1, 8)], [(1, 8)], "SOFTMAX") in calls["bpath"]
    assert ("matmul", [(1, 8), (8, 8)], [(1, 8)], "GEMV_SCORE") in calls["bpath"]
    # GELU 不进图、HOST 与悬垂边剔除、重复边去重。
    assert text.count("pim.node ") == 4
    assert text.count("pim.edge ") == 3
    assert text.count("// @@template") == 4
    assert len(section["templates"]) == 4
    assert section["notes"] == []
    # B 路节点 dpu 取条目 dpu_id，layer 由 subgraphs 反查；shapes 为代入后的形状。
    match = re.search(
        r'pim\.node @op3 = @(\w+) \{layer = 0, dpu = 1, op_type = "SOFTMAX", '
        r'shapes = "([^"]+)"\}', text)
    assert match, text
    assert match.group(2) == "1x8 -> 1x8"
    assert section["templates"][match.group(1)]["instances"] == 1
    # A 路（GEMM）与线性 B 路（GEMV）decode 的行维都是 1，权重随形状带出。
    assert re.search(
        r'pim\.node @op1 = @\w+ \{layer = 0, dpu = 0, op_type = "GEMM", '
        r'shapes = "1x8,8x8 -> 1x8"\}', text)
    assert re.search(
        r'pim\.node @op5 = @\w+ \{layer = 0, dpu = 3, op_type = "GEMV_SCORE", '
        r'shapes = "1x8,8x8 -> 1x8"\}', text)
    # 无通信条目（gm 无 RedistributeEdge）。
    assert "pim.collective" not in text

    calls["apath"].clear()
    calls["bpath"].clear()
    text_prefill, _ = wge.emit_whole_graph(
        gm, compiled, placement, ir_dict, phase="prefill", hardware=None)
    # prefill：A 路 M=batch*seq=16；线性 GEMV 行维乘 batch，softmax 不乘。
    assert (16, 8, 8, None) in calls["apath"]
    assert ("matmul", [(16, 8), (8, 8)], [(16, 8)], "GEMV_SCORE") in calls["bpath"]
    assert ("softmax", [(8, 8)], [(8, 8)], "SOFTMAX") in calls["bpath"]
    assert text_prefill != text
    assert re.search(
        r'pim\.node @op1 = @\w+ \{layer = 0, dpu = 0, op_type = "GEMM", '
        r'shapes = "16x8,8x8 -> 16x8"\}', text_prefill)
    assert re.search(
        r'pim\.node @op3 = @\w+ \{layer = 0, dpu = 1, op_type = "SOFTMAX", '
        r'shapes = "8x8 -> 8x8"\}', text_prefill)


# ── MoE 拓扑展开（两层四专家夹具，模板取材打桩） ─────────────────────────

import pytest


def _moe_ir_and_placement() -> tuple:
    """手造两层 MoE 的 IR 与放置条目；op_id 布局：每层 router、MOE_ROUTE
    各一个，随后每专家 gate/up/down 三个 GEMM（层步长 14）。"""
    operators = []
    entries = {}
    deps = []
    subgraphs = []
    op_id = 100
    for layer in (0, 1):
        group = []
        router_id, route_id = op_id, op_id + 1
        op_id += 2
        operators += [
            {"op_id": router_id, "op_type": "GEMM", "semantic_role": "router",
             "input_shapes": [["Tq", 64]], "output_shapes": [["Tq", 4]]},
            {"op_id": route_id, "op_type": "MOE_ROUTE",
             "input_shapes": [["Tq", 4]], "output_shapes": [["Tq", 4]],
             "device_hint": "cpu"},
        ]
        entries[str(router_id)] = {
            "op_type": "GEMM",
            "weight": f"model.model.layers.{layer}.mlp.gate.weight",
            "shards": [{"dpu_id": 0, "local_in_features": 64,
                        "local_out_features": 4}],
            "placed_mram_bytes": 123,
        }
        deps.append({"src_op_id": router_id, "dst_op_id": route_id,
                     "tensor_id": "logits"})
        group += [router_id, route_id]
        for expert in range(4):
            for role, (fan_in, fan_out) in (
                    ("gate_proj", (64, 16)), ("up_proj", (64, 16)),
                    ("down_proj", (16, 64))):
                operators.append({
                    "op_id": op_id, "op_type": "GEMM", "semantic_role": role,
                    "expert_id": expert,
                    "input_shapes": [["Tq", fan_in]],
                    "output_shapes": [["Tq", fan_out]]})
                entries[str(op_id)] = {
                    "op_type": "GEMM", "expert_id": expert,
                    "weight": (f"model.model.layers.{layer}.mlp.experts."
                               f"{expert}.{role}.weight"),
                    "shards": [{"dpu_id": 0, "local_in_features": fan_in,
                                "local_out_features": fan_out}]}
                group.append(op_id)
                op_id += 1
        subgraphs.append(group)
    ir_dict = {"operators": operators, "dependencies": deps,
               "subgraphs": subgraphs, "moe_num_experts": 4, "moe_top_k": 2}
    # 只给 0 层 1 号专家的 gate 折激活：证明融合键按 (layer, role, expert)
    # 三元组区分，专家 0 的 gate 不误领。
    placement = {"operators": entries, "fused_activations": [
        {"layer": 0, "role": "gate_proj", "expert": 1, "activation": "silu"}]}
    return ir_dict, placement


@pytest.fixture(scope="module")
def moe_compiled():
    """两层四专家 tiny Qwen3MoE 的编译产物（复用 exact 派发的夹具）。"""
    from tests.test_moe_exact_dispatch import _compile, _moe_model

    return _compile(_moe_model())


def test_moe_topology_expansion(moe_compiled, monkeypatch) -> None:
    """MoE 整图展开：dispatch 静态节点、逐专家通信条目、专家 GEMM expert_id。"""
    import re

    import opcompiler_bridge.whole_graph_emitter as wge

    ir_dict, placement = _moe_ir_and_placement()
    calls = {"apath": []}

    def fake_apath(m, local_in, local_out, activation, dtype, hardware):
        calls["apath"].append((m, local_in, local_out, activation))
        return (f"module {{\n  tt.func @a_{local_in}_{local_out}"
                f"_{activation}() {{\n    tt.return\n  }}\n}}\n")

    monkeypatch.setattr(wge, "_apath_text", fake_apath)

    text, section = wge.emit_whole_graph(
        moe_compiled.decode_gm, moe_compiled, placement, ir_dict,
        phase="decode", hardware=None)

    # dispatch 静态节点：每层一个（复用 MOE_ROUTE 的 op_id），host 记 dpu=-1，
    # shapes 记 token 数；decode 包络一行。
    dispatch = re.findall(
        r'pim\.node @op(\d+) = @- \{layer = (\d+), dpu = -1, '
        r'op_type = "MOE_DISPATCH", shapes = "1x64 -> 1x64"\}', text)
    assert [(int(op), int(layer)) for op, layer in dispatch] == \
        [(101, 0), (115, 1)]
    assert "// @@template @-" not in text
    # dispatch 进了图，router→route 的数据流边随之保留。
    assert "pim.edge @op100:0 -> @op101:0" in text
    assert "pim.edge @op114:0 -> @op115:0" in text

    # 逐专家通信：每层每专家一条 all_to_all（取行）+ 一条 scatter（散写累加）。
    # 行宽 1x64 行 × float16 × 行占比 min(2/4, 1) = 64 字节。
    def comm_lines(kind, body):
        return re.findall(
            rf'pim\.collective @c\d+ \{{type = "{kind}", '
            rf'nbytes = (\d+), dpus = \[([-\d, ]+)\], after = (@op\d+|layer-?\d+)'
            rf'(?:, to = (@op\d+|layer-?\d+))?(?:, expert_id = (\d+))?\}}', body)

    gathers = comm_lines("all_to_all", text)
    assert len(gathers) == 8
    layer0 = [g for g in gathers if g[2] == "@op101"]
    assert sorted((g[3], int(g[4])) for g in layer0) == [
        ("@op102", 0), ("@op105", 1), ("@op108", 2), ("@op111", 3)]
    assert {g[1] for g in gathers} == {"0, 1"}
    assert {int(g[0]) for g in gathers} == {64}
    # 散写累加：after 锚本专家 down_proj 输出，to 锚出口投影（视图类，层形态）。
    scatters = [g for g in comm_lines("scatter", text)
                if g[4] != ""]
    assert len(scatters) == 8
    layer0 = [g for g in scatters if g[2] in ("@op104", "@op107", "@op110",
                                              "@op113")]
    assert sorted((g[2], int(g[4])) for g in layer0) == [
        ("@op104", 0), ("@op107", 1), ("@op110", 2), ("@op113", 3)]
    assert {g[3] for g in layer0} == {"layer0"}
    assert {int(g[0]) for g in scatters} == {64}
    # 累加归约：整份 acc 行（无行占比），锚到出口投影。
    reduces = [g for g in comm_lines("all_reduce", text)
               if g[3] == "layer0" and g[2] == "layer0"]
    assert len(reduces) == 1
    assert int(reduces[0][0]) == 128

    # 专家 GEMM 行带 expert_id；router（非专家）不带。
    assert re.search(
        r'pim\.node @op102 = @\w+ \{layer = 0, dpu = 0, op_type = "GEMM", '
        r'shapes = "1x64,16x64 -> 1x16", expert_id = 0\}', text)
    assert re.search(
        r'pim\.node @op113 = @\w+ \{layer = 0, dpu = 0, op_type = "GEMM", '
        r'shapes = "1x16,64x16 -> 1x64", expert_id = 3\}', text)
    assert re.search(
        r'pim\.node @op100 = @\w+ \{layer = 0, dpu = 0, op_type = "GEMM", '
        r'shapes = "1x64,4x64 -> 1x4"\}', text)
    # 融合键三元组：专家 1 的 gate 领到 silu，专家 0 的 gate 没有。
    assert (1, 64, 16, "silu") in calls["apath"]
    assert (1, 64, 16, None) in calls["apath"]
    # 报告 fixed_bytes：专家分片按权值张量字节，router 用 placed_mram_bytes。
    names = dict(__import__("re").findall(r"pim\.node @op(\d+) = @(\w+)", text))
    assert section["templates"][names["102"]]["fixed_bytes"] == 64 * 16 * 2
    assert section["templates"][names["100"]]["fixed_bytes"] == 123
    assert "-" not in section["templates"]

    calls["apath"].clear()
    text_prefill, _ = wge.emit_whole_graph(
        moe_compiled.prefill_gm, moe_compiled, placement, ir_dict,
        phase="prefill", hardware=None)
    # prefill 四行：token 数与通信字节都按 4 行走；shapes 携带 (t, h)。
    assert re.findall(
        r'op_type = "MOE_DISPATCH", shapes = "(\d+)x(\d+) -> \1x\2"',
        text_prefill) == [("4", "64"), ("4", "64")]
    assert {int(g[0]) for g in comm_lines("all_to_all", text_prefill)} == {256}
    assert (4, 64, 16, "silu") in calls["apath"]


def test_collective_to_anchors_consumer(moe_compiled) -> None:
    """通信条目带 to：RedistributeEdge 挂在消费节点 meta 上，直接锚消费端。"""
    from opcompiler_bridge.whole_graph_emitter import _collect_comms
    from contracts.graph_meta import REDISTRIBUTE_META_KEY

    gm = moe_compiled.decode_gm
    consumer = None
    for node in gm.graph.nodes:
        if [e for e in node.meta.get(REDISTRIBUTE_META_KEY, [])
                if e.type != "local_slice"]:
            consumer = node
            break
    edge = [e for e in consumer.meta[REDISTRIBUTE_META_KEY]
            if e.type != "local_slice"][0]
    # 手造锚表：生产者锚 op5、消费者锚 op9，其余节点走层形态。
    anchor_of = {edge.src: 5, consumer.name: 9}
    comms, _ = _collect_comms(gm, None, anchor_of)
    assert comms[0].after == "@op5"
    assert comms[0].to == "@op9"
    # 锚不到 GEMM 的消费端退层形态（三形态同 after）。
    assert all(c.to is not None for c in comms)
    assert all(c.to.startswith(("layer", "@op")) for c in comms)


# ── U4/U5：导出挂点的集成测试（需要算子编译工具链，纯 CPU） ──────────────

import json

import pytest
import torch
from contracts.graph_meta import REDISTRIBUTE_META_KEY
from contracts.op_contract import PIMHardwareConfig
from genesim_bridge.placement_export import export_placement_to_genesim
from graph.strategy import llama_strategy
from memory.mem_planner import HwBudget
from runtime.compile import compile_llama2
from tests.test_placement_export import _write_fixture_ir

BASENAME = "tiny_tp4"


def _template_body(text: str, name: str) -> str:
    """取整图文件里一个模板的原文：注释行之后到下一个模板注释之前。"""
    start = text.index(f"// @@template @{name}\n") + len(f"// @@template @{name}\n")
    rest = text[start:]
    end = rest.index("// @@template @") if "// @@template @" in rest else len(rest)
    return rest[:end]


def _node_templates(text: str) -> dict:
    return {op_id: name for op_id, name in
            __import__("re").findall(r"pim\.node @op(\d+) = @(\w+)", text)}


@pytest.fixture(scope="module")
def whole_export(tmp_path_factory):
    """编译一个 1 层微型 Llama（batch 包络 2），开整图开关跑一次放置导出。"""
    torch.manual_seed(0)
    from transformers import LlamaConfig, LlamaForCausalLM

    model = LlamaForCausalLM(LlamaConfig(
        # intermediate_size 取 2 的幂：非 2 幂（如 176）会被图分块 pass 切成
        # 不均匀块，与 TP 传播组合出无法整除的分片（旁路问题，这里绕开）。
        vocab_size=32000, hidden_size=64, intermediate_size=128,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=16, bos_token_id=1, eos_token_id=2,
        pad_token_id=0,
    )).eval().half()
    # 对齐取 8：本夹具的 K 只有 16（fp16 一行 32 字节），装不下 64 字节对齐
    # 的分块（test_placement_export.py 的小对齐先例同款）。
    hw = HwBudget(mram_bytes=1 << 28, align=8, sys_reserve_bytes=1 << 20)
    hardware = PIMHardwareConfig(
        num_dpus=4, num_tasklets=4, mram_bytes_per_dpu=hw.mram_bytes,
        wram_bytes_per_dpu=65536, dma_align=8)
    strategy = llama_strategy(
        4, num_stages=1, num_heads=4, num_kv_heads=4,
        intermediate_size=128, vocab_size=32000, num_layers=1)
    compiled = compile_llama2(
        model, strategy, prefill_seq_len=16, max_seq=16, hw=hw,
        hardware=hardware, batch_size=2, num_request_slots=2,
        kv_slot_tokens=4, kv_pool_slots=8)

    tmp = tmp_path_factory.mktemp("whole_graph")
    ir_path = tmp / "base.ir"
    _write_fixture_ir(ir_path)
    sidecar = export_placement_to_genesim(
        compiled.prefill_gm, ir_path, tmp / "placed.ir",
        tmp / f"{BASENAME}_placement.json",
        dtype="float16", hardware=hardware, measure_kernel_tiles=True,
        strategy=strategy, kv_specs=compiled.kv_specs, compiled=compiled,
        emit_whole_graph=True)
    return compiled, sidecar, tmp


def test_two_files_emitted(whole_export) -> None:
    """开关打开：两份整图与报告落盘，模块属性段正确，sidecar 登记路径。"""
    compiled, sidecar, tmp = whole_export
    pre = (tmp / f"{BASENAME}_whole_prefill.mlir").read_text()
    dec = (tmp / f"{BASENAME}_whole_decode.mlir").read_text()
    report = json.loads((tmp / f"{BASENAME}_whole_report.json").read_text())

    assert pre.startswith("// pim.whole-graph version 1\n")
    assert dec.startswith("// pim.whole-graph version 1\n")
    assert 'pim.phase = "prefill"' in pre
    assert 'pim.phase = "decode"' in dec
    assert f"pim.kv-slot-tokens = {compiled.kv_slot_tokens}" in pre
    assert f"pim.group-width-max = {compiled.batch_size}" in dec
    assert report["version"] == 1
    assert set(report["prefill"]) and set(report["decode"])
    for name, entry in report["decode"].items():
        assert set(entry) == {"op_type", "flops", "bytes", "instances",
                              "fixed_bytes"}
        assert entry["instances"] >= 1

    registered = sidecar["whole_graph"]
    # 登记是相对 sidecar 的文件名：产物束改名后按束内目录解析仍有效。
    assert registered["prefill_path"] == f"{BASENAME}_whole_prefill.mlir"
    assert (tmp / registered["decode_path"]).is_file()
    assert (tmp / registered["report_path"]).is_file()


def test_kernel_bodies_match_cache(whole_export) -> None:
    """模板段与算子编译缓存逐字节一致（decode 的取材形状与测量路径相同）。"""
    _, sidecar, tmp = whole_export
    dec = (tmp / f"{BASENAME}_whole_decode.mlir").read_text()
    templates = _node_templates(dec)
    for op_id in ("10", "2"):  # q_proj 走 A 路、SOFTMAX 走 B 路
        entry = sidecar["operators"][op_id]
        body = _template_body(dec, templates[op_id])
        assert body == Path(entry["pimir_path"]).read_text(), op_id


def test_prefill_envelope_shape(whole_export) -> None:
    """prefill 线性模板按包络取形状：M = batch_size * prefill_seq_len。"""
    compiled, sidecar, tmp = whole_export
    m = compiled.batch_size * compiled.prefill_seq_len
    pre = (tmp / f"{BASENAME}_whole_prefill.mlir").read_text()
    dec = (tmp / f"{BASENAME}_whole_decode.mlir").read_text()
    report = json.loads((tmp / f"{BASENAME}_whole_report.json").read_text())
    templates = _node_templates(pre)
    name = templates["10"]  # q_proj 的 GEMM
    body = _template_body(pre, name)
    # A 路 pimir 的形参是指针，行数 M 落在外层循环界常量上。
    assert f"arith.constant {m} : i32" in body, name
    # 同一 GEMM 两阶段的 flops 之比就是行数之比（分块覆盖恰为整数）。
    decode_name = _node_templates(dec)["10"]
    assert report["prefill"][name]["flops"] == \
        report["decode"][decode_name]["flops"] * m


def test_node_shapes_attr(whole_export) -> None:
    """节点行带阶段形状：decode 线性行维 1、prefill 为 batch*seq，B 路为代入值。"""
    compiled, sidecar, tmp = whole_export
    m = compiled.batch_size * compiled.prefill_seq_len
    shapes_of = {}
    for phase in ("prefill", "decode"):
        text = (tmp / f"{BASENAME}_whole_{phase}.mlir").read_text()
        shapes_of[phase] = {
            op_id: shapes for op_id, shapes in __import__("re").findall(
                r'pim\.node @op(\d+) = @\w+ \{[^}]*shapes = "([^"]+)"\}', text)}
    # q_proj（A 路）：输入是 (M, K) 激活加 (N, K) 权重，输出 (M, N)。
    shard = sidecar["operators"]["10"]["shards"][0]
    k = shard["local_in_features"]
    n = shard["local_out_features"]
    assert shapes_of["decode"]["10"] == f"1x{k},{n}x{k} -> 1x{n}"
    assert shapes_of["prefill"]["10"] == f"{m}x{k},{n}x{k} -> {m}x{n}"
    # GEMV_SCORE（B 路线性）：行维同样按阶段与 batch 走。
    assert shapes_of["decode"]["1"].startswith("1x")
    assert shapes_of["prefill"]["1"].startswith(f"{m}x")
    # SOFTMAX（B 路非线性）：符号维代入后的具体形状，首维不带 batch。
    assert shapes_of["decode"]["2"] == "1x64 -> 1x64"
    assert shapes_of["prefill"]["2"] == "16x64 -> 16x64"


def test_collective_entries_include_all_reduce(whole_export) -> None:
    """通信条目类型集合与 RedistributeEdge 全集一致（local_slice 除外）。"""
    compiled, _, tmp = whole_export
    for phase, gm in (("prefill", compiled.prefill_gm),
                      ("decode", compiled.decode_gm)):
        text = (tmp / f"{BASENAME}_whole_{phase}.mlir").read_text()
        expected = {
            edge.type for node in gm.graph.nodes
            for edge in node.meta.get(REDISTRIBUTE_META_KEY, [])
            if edge.type != "local_slice"}
        got = set(__import__("re").findall(
            r'pim\.collective @c\d+ \{type = "(\w+)"', text))
        assert got == expected, phase
        assert "all_reduce" in got, phase
        expected_ids = len({
            edge.edge_id for node in gm.graph.nodes
            for edge in node.meta.get(REDISTRIBUTE_META_KEY, [])
            if edge.type != "local_slice"})
        assert text.count("pim.collective ") == expected_ids, phase


def test_emit_off_keeps_output_unchanged(whole_export, tmp_path) -> None:
    """缺省关闭：sidecar 无 whole_graph 键，目录里不出现整图产物。"""
    compiled, _, _ = whole_export
    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)
    strategy = llama_strategy(
        4, num_stages=1, num_heads=4, num_kv_heads=4,
        intermediate_size=128, vocab_size=32000, num_layers=1)
    hardware = PIMHardwareConfig(
        num_dpus=4, num_tasklets=4, mram_bytes_per_dpu=1 << 28,
        wram_bytes_per_dpu=65536, dma_align=8)
    sidecar = export_placement_to_genesim(
        compiled.prefill_gm, ir_path, tmp_path / "placed.ir",
        tmp_path / f"{BASENAME}_placement.json",
        dtype="float16", hardware=hardware, measure_kernel_tiles=True,
        strategy=strategy, kv_specs=compiled.kv_specs, compiled=compiled)
    assert "whole_graph" not in sidecar
    assert list(tmp_path.glob("*whole*")) == []


def test_graph_section_moe_attrs() -> None:
    """MoE 图头发 moe 元数据属性；非 MoE（缺省 0）不发。"""
    text = graph_section(
        "decode", kv_slot_tokens=16, group_width_max=8, dpu_to_cluster=None,
        nodes=[], edges=[], comms=[],
        moe_num_experts=4, moe_top_k=2)
    assert text.splitlines()[0] == (
        'pim.graph attributes {pim.phase = "decode", pim.kv-slot-tokens = 16, '
        'pim.group-width-max = 8, pim.moe-num-experts = 4, '
        'pim.moe-top-k = 2} {')
    plain = graph_section(
        "decode", kv_slot_tokens=16, group_width_max=8, dpu_to_cluster=None,
        nodes=[], edges=[], comms=[])
    assert "pim.moe-" not in plain
