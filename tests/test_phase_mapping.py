"""原始算子↔phase 算子映射器的单测（设计 4.2）。

用例在测试内构造一个与真实命名规则同构的最小世界：mini gml 文本
（含边）、mini profile 层身份（original_parameters）、mini genesim IR 与
placement。覆盖：同名直配、多相层前缀还原（含 RoPE 厂商子算子段与嵌套
DQ 段）、缓冲名规则交叉核对、签名复制、absorbed、non_gml、gaps，以及
DQ 组按消费者归属 / RoPE 组按 ROPE 算子分摊 / 逐算子代价守恒。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from genesim_bridge import phase_mapping as pm
from genesim_bridge import vendor_phase_costs as vpc

# ---------------------------------------------------------------------------
# 最小世界：mini gml + mini 层身份 + mini IR/placement
# ---------------------------------------------------------------------------

_MINI_GML = """
graph [
  directed 1
  node [
    id 1
    node_id 1
    label "nprm_0_i0"
    is_buffer 1
  ]
  node [
    id 9
    node_id 9
    label "add_2_Add_qidx406_params_9"
  ]
  node [
    id 10
    node_id 10
    label "add_1_Add_qidx393_params_10"
  ]
  node [
    id 11
    node_id 11
    label "self_attn_o_proj_MatMul_qidx391_params_11"
  ]
  node [
    id 12
    node_id 12
    label "dynamic_quantization_params_12"
    original_shape "[1, 1, 1024, 2048]"
  ]
  node [
    id 16
    node_id 16
    label "mha_batch_matmul2_head0_qidx44_params_16"
  ]
  node [
    id 17
    node_id 17
    label "dynamic_quantization_params_17"
    original_shape "[1, 1, 1024, 2048]"
  ]
  node [
    id 18
    node_id 18
    label "mha_batch_matmul1_head0_qidx9_params_18"
  ]
  node [
    id 19
    node_id 19
    label "mha_masking_head0_qidx7_params_19"
  ]
  node [
    id 20
    node_id 20
    label "RMSNorm_params_20"
  ]
  node [
    id 21
    node_id 21
    label "mha_softmax_head0_qidx3_params_21"
  ]
  node [
    id 22
    node_id 22
    label "self_attn_Reshape_qidx4_params_22"
  ]
  node [
    id 23
    node_id 23
    label "self_attn_q_proj_MatMul_qidx2_params_23"
  ]
  node [
    id 24
    node_id 24
    label "dynamic_quantization_params_24"
    original_shape "[1, 1, 1024, 2048]"
  ]
  node [
    id 31
    node_id 31
    label "self_attn_k_proj_MatMul_qidx16_params_31"
  ]
  node [
    id 36
    node_id 36
    label "self_attn_v_proj_MatMul_qidx37_params_36"
  ]
  node [
    id 40
    node_id 40
    label "mlp_gate_proj_MatMul_qidx396_params_40"
  ]
  node [
    id 41
    node_id 41
    label "mlp_mul_Mul_qidx399_params_41"
  ]
  node [
    id 42
    node_id 42
    label "mlp_up_proj_MatMul_qidx401_params_42"
  ]
  node [
    id 43
    node_id 43
    label "self_attn_Transpose_qidx3_params_43"
  ]
  node [
    id 44
    node_id 44
    label "mlp_down_proj_MatMul_qidx407_params_44"
  ]
  node [
    id 50
    node_id 50
    label "nprm_0_i5"
    is_buffer 1
  ]
  node [
    id 51
    node_id 51
    label "Split_params_51"
  ]
  node [
    id 52
    node_id 52
    label "Split_params_52"
  ]
  edge [
    source 20
    target 24
  ]
  edge [
    source 24
    target 23
  ]
  edge [
    source 24
    target 31
  ]
  edge [
    source 24
    target 36
  ]
  edge [
    source 24
    target 40
  ]
  edge [
    source 17
    target 16
  ]
  edge [
    source 52
    target 16
  ]
  edge [
    source 12
    target 11
  ]
  edge [
    source 1
    target 20
  ]
  edge [
    source 1
    target 10
  ]
  edge [
    source 11
    target 10
  ]
  edge [
    source 10
    target 9
  ]
  edge [
    source 44
    target 9
  ]
  edge [
    source 51
    target 18
  ]
  edge [
    source 52
    target 18
  ]
  edge [
    source 50
    target 19
  ]
  edge [
    source 18
    target 19
  ]
  edge [
    source 19
    target 21
  ]
  edge [
    source 40
    target 41
  ]
  edge [
    source 42
    target 41
  ]
  edge [
    source 43
    target 22
  ]
]
"""

# 层名 -> (gml node_id, op_type, engine_cycles)。多相层名与真实产物同构：
# 末相层号沿用原图 node_id，前相从 201 起扩展；RoPE 子算子段与嵌套 DQ 段
# 都经最长前缀还原回基名。
_LAYERS = [
    ("RMSNorm_params_20", 20, "RMSNorm_vpu", 50.0),
    ("self_attn_q_proj_MatMul_qidx2_params_23", 23, "MatMul", 100.0),
    ("self_attn_k_proj_MatMul_qidx16_params_31", 31, "MatMul", 200.0),
    ("self_attn_v_proj_MatMul_qidx37_params_36", 36, "MatMul", 200.0),
    ("self_attn_o_proj_MatMul_qidx391_params_11", 11, "MatMul", 80.0),
    ("dynamic_quantization_params_24_gp_dq_phase1_params_213", 213,
     "GlobalMaxPool", 10.0),
    ("dynamic_quantization_params_24_act_dq_phase2_params_214", 214,
     "Fake_Activation", 10.0),
    ("dynamic_quantization_params_24_act_dq_phase3_params_215", 215,
     "Lut", 10.0),
    ("dynamic_quantization_params_24_act_dq_phase4_params_24", 24,
     "Fake_Activation", 10.0),
    ("dynamic_quantization_params_12_gp_dq_phase1_params_216", 216,
     "GlobalMaxPool", 5.0),
    ("dynamic_quantization_params_12_act_dq_phase2_params_217", 217,
     "Fake_Activation", 5.0),
    ("dynamic_quantization_params_12_act_dq_phase3_params_218", 218,
     "Lut", 5.0),
    ("dynamic_quantization_params_12_act_dq_phase4_params_12", 12,
     "Fake_Activation", 5.0),
    ("dynamic_quantization_params_17_gp_dq_phase1_params_210", 210,
     "GlobalMaxPool", 10.0),
    ("dynamic_quantization_params_17_act_dq_phase2_params_211", 211,
     "Fake_Activation", 10.0),
    ("dynamic_quantization_params_17_act_dq_phase3_params_212", 212,
     "Lut", 10.0),
    ("dynamic_quantization_params_17_act_dq_phase4_params_17", 17,
     "Fake_Activation", 10.0),
    ("mha_batch_matmul1_head0_qidx9_params_18", 18, "MatMul", 300.0),
    ("mha_batch_matmul2_head0_qidx44_params_16", 16, "MatMul", 400.0),
    ("mha_masking_head0_qidx7_params_19", 19, "Mask", 60.0),
    ("mha_softmax_head0_qidx3_params_21_gp_sm_phase1_params_246", 246,
     "Lut", 10.0),
    ("mha_softmax_head0_qidx3_params_21_gp_sm_phase2_params_247", 247,
     "GlobalMaxPool", 10.0),
    ("mha_softmax_head0_qidx3_params_21_act_sm_phase3_params_248", 248,
     "Fake_Activation", 10.0),
    ("mha_softmax_head0_qidx3_params_21_act_sm_phase4_params_249", 249,
     "Lut", 10.0),
    ("mha_softmax_head0_qidx3_params_21", 21, "Fake_Activation", 10.0),
    ("self_attn_Reshape_qidx4_params_22_mul_cos_params_201", 201, "Mul", 30.0),
    ("self_attn_Reshape_qidx4_params_22_mul_sin_params_202", 202, "Mul", 30.0),
    ("self_attn_Reshape_qidx4_params_22_add_params_203", 203, "Add", 30.0),
    ("self_attn_Reshape_qidx4_params_22_dynamic_quantization_gp_dq_phase1"
     "_params_315", 315, "GlobalMaxPool", 10.0),
    ("self_attn_Reshape_qidx4_params_22_dynamic_quantization_act_dq_phase2"
     "_params_316", 316, "Fake_Activation", 10.0),
    ("self_attn_Reshape_qidx4_params_22_dynamic_quantization_act_dq_phase4"
     "_params_22", 22, "Fake_Activation", 10.0),
    ("add_1_Add_qidx393_params_10", 10, "Add", 70.0),
    ("add_2_Add_qidx406_params_9", 9, "Add", 90.0),
    ("mlp_mul_Mul_qidx399_params_41", 41, "Mul", 65.0),
    ("mlp_gate_proj_MatMul_qidx396_params_40", 40, "Gemm", 150.0),
]

# 原始算子身份：op_id -> (op_type, semantic_role, q_head_id, 输入形状,
# 输出形状)。形状与真实 pimir.ir 同构（符号维 'Tq'；输入数量与真实产物
# 同构——VECTOR_ADD/MUL 双输入、GEMV 双输入、GEMM/MASK/SOFTMAX/ROPE 单
# 激活输入；block 1 同位算子与 block 0 逐维一致——同构复制的前提，
# round05 问题3/round08 问题1）。
_IR_OPS = [
    (0, "MODEL_INPUT", "", -1, [[1, 64]], [[1, 64]]),
    (1, "GATHER", "", -1, [[1, 64]], [[1, 64]]),
    (2, "QUANT", "", -1, [["Tq", 64]], [["Tq", 64]]),
    (3, "RMSNORM", "", -1, [["Tq", 64]], [["Tq", 64]]),
    (4, "GEMM", "q_proj", -1, [["Tq", 64]], [["Tq", 64]]),
    (5, "GEMM", "k_proj", -1, [["Tq", 64]], [["Tq", 64]]),
    (6, "GEMM", "v_proj", -1, [["Tq", 64]], [["Tq", 64]]),
    (7, "GEMM", "o_proj", -1, [["Tq", 64]], [["Tq", 64]]),
    (8, "ROPE", "", 0, [["Tq", 64]], [["Tq", 64]]),
    (9, "ROPE", "", 0, [["Tq", 64]], [["Tq", 64]]),
    (10, "GEMV_SCORE", "", 0, [["Tq", 64], ["Tp+Tq", 64]], [["Tq", "Tp+Tq"]]),
    (11, "GEMV_CONTEXT", "", 0, [["Tq", 64], ["Tp+Tq", 64]], [["Tq", 64]]),
    (12, "MASK", "", 0, [["Tq", 64]], [["Tq", 64]]),
    (13, "SOFTMAX", "", 0, [["Tq", 64]], [["Tq", 64]]),
    (14, "VECTOR_ADD", "", -1, [["Tq", 64], ["Tq", 64]], [["Tq", 64]]),
    (15, "SILU", "", -1, [["Tq", 64]], [["Tq", 64]]),
    (16, "VECTOR_MUL", "", -1, [["Tq", 64], ["Tq", 64]], [["Tq", 64]]),
    (17, "GEMM", "gate_proj", -1, [["Tq", 64]], [["Tq", 64]]),
    (18, "VECTOR_ADD", "", -1, [["Tq", 64], ["Tq", 64]], [["Tq", 64]]),
    # block 1（复制测试）：QUANT 起始、局部位置与 block 0 对应
    (20, "QUANT", "", -1, [["Tq", 64]], [["Tq", 64]]),
    (21, "RMSNORM", "", -1, [["Tq", 64]], [["Tq", 64]]),
    (22, "GEMM", "q_proj", -1, [["Tq", 64]], [["Tq", 64]]),
    (26, "ROPE", "", 0, [["Tq", 64]], [["Tq", 64]]),
    (28, "GEMV_SCORE", "", 0, [["Tq", 64], ["Tp+Tq", 64]], [["Tq", "Tp+Tq"]]),
    # 不在任何实测 block 域内的 final norm：单列 out_of_domain_ops
    (38, "RMSNORM", "", -1, [["Tq", 64]], [["Tq", 64]]),
]


def _layer_parameters():
    """层名 -> original_parameters（采集器随代价表一并返回的身份字段）。"""
    params = {}
    for name, node_id, op_type, _ in _LAYERS:
        params[name] = {
            "node_id": node_id,
            "name": name,
            "op_type": op_type,
            "input_buffer": f"input_buffer_{node_id}.bin",
            "weight_buffer": f"weight_buffer_{node_id}.bin",
        }
    return params


def _ir():
    # num_heads 是逐头合法域的推导真源（round09 问题1）：本 mini 世界
    # 的全张量末维 2048 = 32 头 × 每头 64，与真实 4096=32×128 同构。
    return {"num_heads": 32, "operators": [
        {"op_id": op_id, "op_type": op_type, "semantic_role": role,
         "q_head_id": head, "input_shapes": in_shapes,
         "output_shapes": out_shapes}
        for op_id, op_type, role, head, in_shapes, out_shapes in _IR_OPS
    ]}


def _layer_input_dims():
    """mini 世界的 M1 输入缓冲证据（round10 问题1 起带名字与角色）。

    名字按真实 M1 的 orig_buff_name 规则构造：跨块边界激活与生产者输出
    用 bufferN 外部名（nprm_0_iN 是图输入节点名），多相层内部中间量与
    rope 子段用节点 label 前缀自名，量化元数据（sf/zp 类）带 is_metadata
    旗标。映射器按这些角色建主输入集合做一一匹配：非 head 家族规范维全等；
    matmul1/2（逐头算子）给「32 头全张量 + K 缓冲」双缓冲（与真实 decode
    图同构：Q 逐头切片全张量、K 全等命中 K 缓冲），演示合法头切片关系。
    """
    rope = "self_attn_Reshape_qidx4_params_22"
    sm = "mha_softmax_head0_qidx3_params_21"
    by_name = {
        "RMSNorm_params_20": [("nprm_0_i0", [1, 1, 1024, 64], False)],
        # GEMM 单激活输入：生产者（DQ/上游算子）侧输出缓冲外部名
        "self_attn_q_proj_MatMul_qidx2_params_23":
            [("buffer24", [1, 1, 1024, 64], False)],
        "self_attn_k_proj_MatMul_qidx16_params_31":
            [("buffer24", [1, 1, 1024, 64], False)],
        "self_attn_v_proj_MatMul_qidx37_params_36":
            [("buffer24", [1, 1, 1024, 64], False)],
        "self_attn_o_proj_MatMul_qidx391_params_11":
            [("buffer12", [1, 1, 1024, 64], False)],
        "mlp_gate_proj_MatMul_qidx396_params_40":
            [("buffer24", [1, 1, 1024, 64], False)],
        # DQ 四相：主激活外部名（块首 DQ 的上游是块首 RMSNorm 的输出）+ sf/zp 类量化元数据（豁免面）
        "dynamic_quantization_params_24_gp_dq_phase1_params_213":
            [("buffer20", [1, 1, 1024, 64], False),
             ("dynamic_quantization_params_24_dequant_buff", [1, 1, 1, 32],
              True)],
        "dynamic_quantization_params_24_act_dq_phase2_params_214":
            [("dynamic_quantization_params_24_gp_dq_phase1_buff",
              [1, 1, 1024, 64], False)],
        "dynamic_quantization_params_24_act_dq_phase3_params_215":
            [("dynamic_quantization_params_24_act_dq_phase2_buff",
              [1, 1, 1024, 64], False)],
        "dynamic_quantization_params_24_act_dq_phase4_params_24":
            [("dynamic_quantization_params_24_act_dq_phase3_buff",
              [1, 1, 1024, 64], False)],
        "dynamic_quantization_params_12_gp_dq_phase1_params_216":
            [("buffer6", [1, 1, 1024, 64], False),
             ("dynamic_quantization_params_12_dequant_buff", [1, 1, 1, 32],
              True)],
        "dynamic_quantization_params_12_act_dq_phase2_params_217":
            [("dynamic_quantization_params_12_gp_dq_phase1_buff",
              [1, 1, 1024, 64], False)],
        "dynamic_quantization_params_12_act_dq_phase3_params_218":
            [("dynamic_quantization_params_12_act_dq_phase2_buff",
              [1, 1, 1024, 64], False)],
        "dynamic_quantization_params_12_act_dq_phase4_params_12":
            [("dynamic_quantization_params_12_act_dq_phase3_buff",
              [1, 1, 1024, 64], False)],
        "dynamic_quantization_params_17_gp_dq_phase1_params_210":
            [("buffer17", [1, 1, 1024, 64], False),
             ("dynamic_quantization_params_17_dequant_buff", [1, 1, 1, 32],
              True)],
        "dynamic_quantization_params_17_act_dq_phase2_params_211":
            [("dynamic_quantization_params_17_gp_dq_phase1_buff",
              [1, 1, 1024, 64], False)],
        "dynamic_quantization_params_17_act_dq_phase3_params_212":
            [("dynamic_quantization_params_17_act_dq_phase2_buff",
              [1, 1, 1024, 64], False)],
        "dynamic_quantization_params_17_act_dq_phase4_params_17":
            [("dynamic_quantization_params_17_act_dq_phase3_buff",
              [1, 1, 1024, 64], False)],
        # 逐头算子：Q 全张量（头切片目标）+ K 缓冲，双主输入
        "mha_batch_matmul1_head0_qidx9_params_18":
            [("buffer51", [1, 1, 1024, 2048], False),
             ("buffer52", [1, 1, 2048, 64], False)],
        "mha_batch_matmul2_head0_qidx44_params_16":
            [("buffer17", [1, 1, 1024, 2048], False),
             ("buffer52", [1, 1, 2048, 64], False)],
        # 常量表家族：掩码表名字命中 buffer 图输入节点（nprm_0_i5）→豁免
        "mha_masking_head0_qidx7_params_19":
            [("buffer18", [1, 1, 1024, 64], False),
             ("nprm_0_i5", [1, 1, 1024, 64], False)],
        # softmax 五相：首相消费外部主输入，后续相位消费自名中间量
        f"{sm}_gp_sm_phase1_params_246":
            [("buffer19", [1, 1, 1024, 64], False)],
        f"{sm}_gp_sm_phase2_params_247":
            [(f"{sm}_gp_sm_phase1_buff", [1, 1, 1024, 64], False)],
        f"{sm}_act_sm_phase3_params_248":
            [(f"{sm}_act_sm_phase2_buff", [1, 1, 1024, 64], False)],
        f"{sm}_act_sm_phase4_params_249":
            [(f"{sm}_act_sm_phase3_buff", [1, 1, 1024, 64], False)],
        sm: [(f"{sm}_act_sm_phase4_buff", [1, 1, 1024, 64], False)],
        # rope 子段：外部主输入来自 Transpose，cos/sin 表与中间量自名
        f"{rope}_mul_cos_params_201":
            [("buffer43", [1, 1, 1024, 64], False),
             (f"{rope}_cos_value_buffer", [1, 1, 1, 64], False)],
        f"{rope}_mul_sin_params_202":
            [(f"{rope}_sin_value_buffer", [1, 1, 1, 64], False),
             (f"{rope}_mul_cos_buffer", [1, 1, 1024, 64], False)],
        f"{rope}_add_params_203":
            [(f"{rope}_mul_sin_buffer", [1, 1, 1024, 64], False),
             (f"{rope}_mid_buf", [1, 1, 1024, 64], False)],
        f"{rope}_dynamic_quantization_gp_dq_phase1_params_315":
            [(f"{rope}_mid_buf", [1, 1, 1024, 64], False),
             (f"{rope}_dq_split_buff", [1, 1, 1, 32], True)],
        f"{rope}_dynamic_quantization_act_dq_phase2_params_316":
            [(f"{rope}_gp_dq_phase1_buff", [1, 1, 1024, 64], False)],
        f"{rope}_dynamic_quantization_act_dq_phase4_params_22":
            [(f"{rope}_act_dq_phase3_buff", [1, 1, 1024, 64], False)],
        # VECTOR_ADD/MUL 双主输入：块边界激活 + 生产者输出
        "add_1_Add_qidx393_params_10":
            [("nprm_0_i0", [1, 1, 1024, 64], False),
             ("buffer11", [1, 1, 1024, 64], False)],
        "add_2_Add_qidx406_params_9":
            [("buffer10", [1, 1, 1024, 64], False),
             ("buffer44", [1, 1, 1024, 64], False)],
        "mlp_mul_Mul_qidx399_params_41":
            [("buffer40", [1, 1, 1024, 64], False),
             ("buffer42", [1, 1, 1024, 64], False)],
    }
    return {name: [vpc.BufferDim(*record) for record in by_name[name]]
            for name, _, _, _ in _LAYERS}


def _layer_output_dims():
    """mini 世界的 M1 输出缓冲证据（round07 问题1，round10 起＝带角色）。

    多相层（softmax/DQ 各相）的中间输出用节点 label 前缀自名（相位内部
    中间量），末相主输出用外部名——主输出集合按名字去重后恰为 1。
    matmul1/2 的输出给 32 头全张量，演示输出侧的合法头切片（真实
    context 每头输出 ⊂ 全隐层）。
    """
    rope = "self_attn_Reshape_qidx4_params_22"
    sm = "mha_softmax_head0_qidx3_params_21"
    by_name = {
        "RMSNorm_params_20": [("buffer20", [1, 1, 1024, 64], False)],
        "self_attn_q_proj_MatMul_qidx2_params_23":
            [("buffer23", [1, 1, 1024, 64], False)],
        "self_attn_k_proj_MatMul_qidx16_params_31":
            [("buffer31", [1, 1, 1024, 64], False)],
        "self_attn_v_proj_MatMul_qidx37_params_36":
            [("buffer36", [1, 1, 1024, 64], False)],
        "self_attn_o_proj_MatMul_qidx391_params_11":
            [("buffer11", [1, 1, 1024, 64], False)],
        "mlp_gate_proj_MatMul_qidx396_params_40":
            [("buffer40", [1, 1, 1024, 64], False)],
        "dynamic_quantization_params_24_gp_dq_phase1_params_213":
            [("dynamic_quantization_params_24_gp_dq_phase1_buff",
              [1, 1, 1024, 64], False)],
        "dynamic_quantization_params_24_act_dq_phase2_params_214":
            [("dynamic_quantization_params_24_act_dq_phase2_buff",
              [1, 1, 1024, 64], False)],
        "dynamic_quantization_params_24_act_dq_phase3_params_215":
            [("dynamic_quantization_params_24_act_dq_phase3_buff",
              [1, 1, 1024, 64], False)],
        "dynamic_quantization_params_24_act_dq_phase4_params_24":
            [("buffer24", [1, 1, 1024, 64], False)],
        "dynamic_quantization_params_12_gp_dq_phase1_params_216":
            [("dynamic_quantization_params_12_gp_dq_phase1_buff",
              [1, 1, 1024, 64], False)],
        "dynamic_quantization_params_12_act_dq_phase2_params_217":
            [("dynamic_quantization_params_12_act_dq_phase2_buff",
              [1, 1, 1024, 64], False)],
        "dynamic_quantization_params_12_act_dq_phase3_params_218":
            [("dynamic_quantization_params_12_act_dq_phase3_buff",
              [1, 1, 1024, 64], False)],
        "dynamic_quantization_params_12_act_dq_phase4_params_12":
            [("buffer12", [1, 1, 1024, 64], False)],
        "dynamic_quantization_params_17_gp_dq_phase1_params_210":
            [("dynamic_quantization_params_17_gp_dq_phase1_buff",
              [1, 1, 1024, 64], False)],
        "dynamic_quantization_params_17_act_dq_phase2_params_211":
            [("dynamic_quantization_params_17_act_dq_phase2_buff",
              [1, 1, 1024, 64], False)],
        "dynamic_quantization_params_17_act_dq_phase3_params_212":
            [("dynamic_quantization_params_17_act_dq_phase3_buff",
              [1, 1, 1024, 64], False)],
        "dynamic_quantization_params_17_act_dq_phase4_params_17":
            [("buffer17", [1, 1, 1024, 64], False)],
        "mha_batch_matmul1_head0_qidx9_params_18":
            [("buffer18", [1, 1, 1024, 2048], False)],
        "mha_batch_matmul2_head0_qidx44_params_16":
            [("buffer16", [1, 1, 1024, 2048], False)],
        "mha_masking_head0_qidx7_params_19":
            [("buffer19", [1, 1, 1024, 64], False)],
        f"{sm}_gp_sm_phase1_params_246":
            [(f"{sm}_gp_sm_phase1_buff", [1, 1, 1, 1], False)],
        f"{sm}_gp_sm_phase2_params_247":
            [(f"{sm}_act_sm_phase2_buff", [1, 1, 1024, 64], False)],
        f"{sm}_act_sm_phase3_params_248":
            [(f"{sm}_act_sm_phase3_buff", [1, 1, 1, 1], False)],
        f"{sm}_act_sm_phase4_params_249":
            [(f"{sm}_act_sm_phase4_buff", [1, 1, 1024, 64], False)],
        sm: [("buffer21", [1, 1, 1024, 64], False)],
        f"{rope}_mul_cos_params_201":
            [(f"{rope}_mul_cos_buffer", [1, 1, 1024, 64], False)],
        f"{rope}_mul_sin_params_202":
            [(f"{rope}_mul_sin_buffer", [1, 1, 1024, 64], False)],
        f"{rope}_add_params_203":
            [(f"{rope}_mid_buf", [1, 1, 1024, 64], False)],
        f"{rope}_dynamic_quantization_gp_dq_phase1_params_315":
            [(f"{rope}_gp_dq_phase1_buff", [1, 1, 1024, 64], False)],
        f"{rope}_dynamic_quantization_act_dq_phase2_params_316":
            [(f"{rope}_act_dq_phase2_buff", [1, 1, 1024, 64], False)],
        f"{rope}_dynamic_quantization_act_dq_phase4_params_22":
            [("buffer22", [1, 1, 1024, 64], False)],
        "add_1_Add_qidx393_params_10":
            [("buffer10", [1, 1, 1024, 64], False)],
        "add_2_Add_qidx406_params_9":
            [("buffer9", [1, 1, 1024, 64], False)],
        "mlp_mul_Mul_qidx399_params_41":
            [("buffer41", [1, 1, 1024, 64], False)],
    }
    return {name: [vpc.BufferDim(*record) for record in by_name[name]]
            for name, _, _, _ in _LAYERS}


def _vendor_phases():
    """mini 世界的 vendor_phases（与采集器输出同构的 entry dict）。"""
    phases = {}
    for name, node_id, op_type, cycles in _LAYERS:
        phases[name] = {
            "layer_name": name,
            "task_index": 0,
            "node_id": node_id,
            "op_type": op_type,
            "stage": "decode",
            "engine_cycles": cycles,
            "compute_cycles": cycles / 2,
            "dma_cycles": cycles / 2,
            "memory_bytes": 1024,
            "input_bytes": 1024,
            "output_bytes": None,
            "weights_bytes": None,
            "missing_fields": (),
        }
    return phases


def _placement():
    # operators 带算子编译产物身份（pimir_sha256），vendor sidecar 的
    # provenance.opcompiler 由此绑定（评审 round03 问题 3）。
    return {"operators": {
        str(op_id): {"pimir_sha256": f"{'a' * 60}{op_id:04d}"}
        for op_id in (1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18)},
        "absorbed_ops": [15]}


@pytest.fixture
def world(tmp_path):
    gml = tmp_path / "mini_block0.gml"
    gml.write_text(_MINI_GML)
    return {
        "vendor_phases": _vendor_phases(),
        "layer_parameters": _layer_parameters(),
        "layer_input_dims": _layer_input_dims(),
        "layer_output_dims": _layer_output_dims(),
        "gml_path": gml,
        "ir": _ir(),
        "placement": _placement(),
    }


def _mapped(world, **kwargs):
    return pm.map_operators(
        world["vendor_phases"], world["layer_parameters"],
        world["gml_path"], world["ir"], world["placement"],
        layer_input_dims=world.get("layer_input_dims"),
        layer_output_dims=world.get("layer_output_dims"), **kwargs)


# ---------------------------------------------------------------------------
# 用例
# ---------------------------------------------------------------------------

class TestStageOneJoin:
    """阶段一：厂商 phase 层 → GML 节点。"""

    def test_name_and_node_id_join(self, world):
        result = _mapped(world)
        rms = result["operators"]["3"]
        assert rms["join"] == "name_id"
        assert rms["gml_node_id"] == 20
        assert rms["gml_label"] == "RMSNorm_params_20"
        assert rms["vendor_layers"] == (
            {"phase": "RMSNorm_params_20", "share": 1.0},)
        assert rms["stages"]["decode"]["engine_cycles"] == 50.0
        # 单相 MatMul 直配到对应 role 的 GEMM
        assert result["operators"]["4"]["gml_label"] == \
            "self_attn_q_proj_MatMul_qidx2_params_23"

    def test_multi_phase_layer_reduces_to_base_label(self, world):
        result = _mapped(world)
        # DQ 四相层组（末相层号=原图 node_id 24、前相 201+）整份归块首 QUANT，
        # 这里验证组内每层都还原到 node 24。
        quant_phases = {ref["phase"]
                        for ref in result["operators"]["2"]["vendor_layers"]}
        assert "dynamic_quantization_params_24_gp_dq_phase1_params_213" \
            in quant_phases
        assert "dynamic_quantization_params_24_act_dq_phase4_params_24" \
            in quant_phases
        # RoPE 厂商子算子段与嵌套 DQ 段同经最长前缀还原到 node 22
        rope_phases = {ref["phase"]
                       for ref in result["operators"]["8"]["vendor_layers"]}
        assert "self_attn_Reshape_qidx4_params_22_mul_cos_params_201" \
            in rope_phases
        assert "self_attn_Reshape_qidx4_params_22_dynamic_quantization_" \
            "act_dq_phase4_params_22" in rope_phases
        # softmax 五相层还原到 node 21
        assert len(result["operators"]["13"]["vendor_layers"]) == 5

    def test_buffer_names_follow_gml_names_rule(self, world):
        # 输入缓冲名必须能由 contracts/gml_names.py 规则生成，或为生产者侧
        # output_buffer 变体；两者之外的命名是悬空引用。
        from contracts import gml_names
        for name, params in world["layer_parameters"].items():
            buffer = params["input_buffer"]
            if buffer is None:
                continue
            assert (buffer == gml_names.data_buffer(params["node_id"])
                    or buffer.startswith("output_buffer_")), \
                f"{name} 的 input_buffer {buffer!r} 不符合命名规则"

    def test_unreducible_layer_falls_in_gaps(self, tmp_path, world):
        # 前缀还原失败的层不静默丢弃，显式进 gaps。
        world["vendor_phases"]["totally_unknown_layer_params_999"] = {
            "layer_name": "totally_unknown_layer_params_999",
            "task_index": 0, "node_id": 999, "op_type": "Lut",
            "stage": "decode", "engine_cycles": 5.0, "compute_cycles": 2.5,
            "dma_cycles": 2.5, "memory_bytes": 8, "input_bytes": 8,
            "output_bytes": None, "weights_bytes": None,
            "missing_fields": ()}
        world["layer_parameters"]["totally_unknown_layer_params_999"] = {
            "node_id": 999, "name": "totally_unknown_layer_params_999",
            "op_type": "Lut", "input_buffer": None}
        result = _mapped(world)
        gap_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        gap_reasons = [gap for gap in result["coverage"]["gaps"]
                       if gap["op_id"] is None]
        assert gap_reasons and "totally_unknown_layer" in \
            gap_reasons[0]["reason"]


class TestStageTwoAlignment:
    """阶段二：GML 节点 → genesim op_id。"""

    def test_per_head_identity_join(self, world):
        result = _mapped(world)
        # 逐头身份：q_head_id=0 命中 _head0 层
        assert result["operators"]["10"]["vendor_layers"] == (
            {"phase": "mha_batch_matmul1_head0_qidx9_params_18",
             "share": 1.0},)
        assert result["operators"]["12"]["vendor_layers"] == (
            {"phase": "mha_masking_head0_qidx7_params_19", "share": 1.0},)

    def test_semantic_role_join(self, world):
        result = _mapped(world)
        assert result["operators"]["17"]["gml_label"] == \
            "mlp_gate_proj_MatMul_qidx396_params_40"
        # 块首 DQ 组整份归 QUANT 后 gate 只剩自身周期
        assert result["operators"]["17"]["stages"]["decode"][
            "engine_cycles"] == pytest.approx(150.0)

    def test_block_head_dq_group_goes_to_quant(self, world):
        result = _mapped(world)
        # 单消费者 DQ 组整体归 GEMV_CONTEXT(head0)：400 + 4×10
        ctx = result["operators"]["11"]["stages"]["decode"]
        assert ctx["engine_cycles"] == 440.0
        assert ctx["n_phases"] == 5
        # 块首 DQ 组（上游是块首 RMSNorm）整份归 RMSNORM 前面的 QUANT：4×10
        quant = result["operators"]["2"]
        assert quant["join"] == "signature"
        assert quant["stages"]["decode"]["engine_cycles"] == 40.0
        assert len(quant["vendor_layers"]) == 4
        # 三个投影不再带该组份额，回到各自投影层的周期
        for op_id, cycles in (("4", 100.0), ("5", 200.0), ("6", 200.0)):
            gemm = result["operators"][op_id]
            assert gemm["stages"]["decode"]["engine_cycles"] == cycles
            assert all("dynamic_quantization_params_24" not in ref["phase"]
                       for ref in gemm["vendor_layers"])
        # 单消费者 DQ 组（node 12 → o_proj）整体归 o_proj：80 + 4×5
        assert result["operators"]["7"]["stages"]["decode"][
            "engine_cycles"] == pytest.approx(100.0)

    def test_quant_without_block_head_edge_is_gap(self, world):
        # 块首 DQ 组的上游不是块首 RMSNorm 时不能给 QUANT：该组仍按消费算子
        # 拆分，QUANT 没有厂商层可对，显式进 gaps。
        world["gml_path"].write_text(_MINI_GML.replace(
            "  edge [\n    source 20\n    target 24\n  ]\n", ""))
        result = _mapped(world)
        gap_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 2 in gap_ops and 20 in gap_ops
        assert result["operators"]["4"]["stages"]["decode"][
            "engine_cycles"] == pytest.approx(100.0 + 40.0 * 100.0 / 650.0)

    def test_rope_group_shared_across_rope_ops(self, world):
        result = _mapped(world)
        # RoPE 组 6 层共 120 cycles，由 block 内 2 个 ROPE 算子均摊
        assert result["operators"]["8"]["stages"]["decode"][
            "engine_cycles"] == pytest.approx(60.0)
        assert result["operators"]["9"]["stages"]["decode"][
            "engine_cycles"] == pytest.approx(60.0)

    def test_add_nodes_matched_by_dataflow(self, world):
        result = _mapped(world)
        # 上游含 o_proj 的 add 归 block 内第一个 VECTOR_ADD
        assert result["operators"]["14"]["stages"]["decode"][
            "engine_cycles"] == 70.0
        assert result["operators"]["18"]["stages"]["decode"][
            "engine_cycles"] == 90.0

    def test_cost_conservation(self, world):
        """实测 block 域内每个 vendor 层的代价恰好归属到一个算子，总量守恒。

        复制算子的 stages 是 block 0 实测值的副本，不计入守恒口径。
        """
        result = _mapped(world)
        total = sum(entry["stages"][stage]["engine_cycles"]
                    for op_id, entry in result["operators"].items()
                    if int(op_id) < 20
                    for stage in entry["stages"])
        raw_total = sum(entry["engine_cycles"]
                        for entry in world["vendor_phases"].values())
        assert total == pytest.approx(raw_total)

    def test_structural_replication_counted(self, world):
        result = _mapped(world)
        # block 1 的同位算子按结构签名复制 block 0 的实测档位
        assert result["operators"]["28"]["join"] == "signature"
        assert result["operators"]["28"]["stages"]["decode"][
            "engine_cycles"] == 300.0
        assert result["operators"]["21"]["stages"]["decode"][
            "engine_cycles"] == 50.0
        assert result["operators"]["26"]["stages"]["decode"][
            "engine_cycles"] == pytest.approx(60.0)
        # 块 1 的 QUANT 同样按同构复制拿到块首 DQ 组的实测档位
        assert result["operators"]["20"]["stages"]["decode"][
            "engine_cycles"] == 40.0
        assert result["coverage"]["replicated_ops"] == 5

    def test_view_ops_carry_view_entries(self, world):
        result = _mapped(world)
        # MODEL_INPUT/GATHER 是视图类：带 view 条目（零代价依据），不进 gaps；
        # QUANT 对到块首量化层，同样不进 gaps。
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 0 not in gaps_ops and 1 not in gaps_ops
        assert 2 not in gaps_ops and 20 not in gaps_ops
        for op_id in ("0", "1"):
            entry = result["operators"][op_id]
            assert entry["join"] == "view"
            assert entry["stages"] == {} and entry["vendor_layers"] == ()
            assert entry["price"]["source"] == "view"
            assert entry["price"]["net_bytes"] == 0
            assert entry["price"]["evidence"]
        assert result["coverage"]["view_ops"] == 2

    def test_absorbed_ops_marked(self, world):
        result = _mapped(world)
        silu = result["operators"]["15"]
        assert silu["join"] == "absorbed"
        assert silu["vendor_layers"] == ()
        assert result["coverage"]["absorbed_ops"] == 1
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 15 not in gaps_ops

    def test_out_of_block_rmsnorm_gets_formula_entry(self, world):
        # final norm 不在实测 decode block 图域内：以同型同形状的 op 3 为参考
        # 写 formula 条目，计算周期取参考层计算周期，净字节取其输入输出与
        # 权重字节数；开关打开时合法世界零 gaps。
        result = _mapped(world, allow_formula=True)
        entry = result["operators"]["38"]
        assert entry["join"] == "formula"
        assert entry["stages"] == {} and entry["vendor_layers"] == ()
        term = entry["price"]["stages"]["decode"]
        assert term["compute_cycles"] == 25.0
        assert term["net_bytes"] == 1024
        assert term["reference"] == ["RMSNorm_params_20"]
        assert entry["price"]["basis"]
        assert result["coverage"]["formula_ops"] == 1
        assert {g["op_id"] for g in result["coverage"]["gaps"]} == set()

    def test_formula_requires_allow_flag(self, world):
        # 开关关闭：块外 RMSNORM 没有公式条目，显式进 gaps 并点名开关。
        result = _mapped(world)
        assert "38" not in result["operators"]
        gaps = [gap for gap in result["coverage"]["gaps"]
                if gap["op_id"] == 38]
        assert gaps and "--allow-formula" in gaps[0]["reason"]
        assert result["coverage"]["formula_ops"] == 0

    def test_formula_needs_same_signature_reference(self, world):
        # 块外 RMSNORM 改了输入形状，没有同型同形状的已映射算子可作参考：
        # 即使开关打开也进 gaps，不得硬套参考。
        world["ir"]["operators"][-1]["input_shapes"] = [["Tq", 128]]
        result = _mapped(world, allow_formula=True)
        assert "38" not in result["operators"]
        assert 38 in {gap["op_id"] for gap in result["coverage"]["gaps"]}

    def test_view_types_outside_block_carry_view_entries(self, world):
        # 五种视图类型无论在块内块外都带 view 条目。
        extra = [{"op_id": 39 + i, "op_type": op_type, "semantic_role": "",
                  "q_head_id": -1, "input_shapes": [["Tq", 64]],
                  "output_shapes": [["Tq", 64]]}
                 for i, op_type in enumerate(
                     ("SPLIT", "RESHAPE", "TRANSPOSE", "CONCAT", "MEM_COPY"))]
        world["ir"]["operators"].extend(extra)
        result = _mapped(world)
        for op in extra:
            entry = result["operators"][str(op["op_id"])]
            assert entry["join"] == "view"
            assert entry["stages"] == {}
            assert entry["price"]["evidence"]
        assert result["coverage"]["view_ops"] == 7
        assert 39 not in {gap["op_id"] for gap in result["coverage"]["gaps"]}

    def test_signature_mismatch_is_gap_not_guess(self, world, tmp_path):
        # 复制要求 op_type/role/head 签名一致；不一致的算子进 gaps 而非错配
        ir = world["ir"]
        for op in ir["operators"]:
            if op["op_id"] == 22:
                op["op_type"] = "GEMV_CONTEXT"  # 与 block0 同位 GEMM 不一致
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 22 in gaps_ops
        assert "22" not in result["operators"]

    def test_replica_shape_mismatch_is_gap(self, world):
        # round05 问题3：待复制算子的输入形状与源算子不同（[7,8192] vs
        # [Tq,64]）时不得复制实测档位——签名含全局输入输出形状。
        ir = world["ir"]
        for op in ir["operators"]:
            if op["op_id"] == 22:
                op["input_shapes"] = [[7, 8192]]
                op["output_shapes"] = [[7, 8192]]
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 22 in gaps_ops
        assert "22" not in result["operators"]
        reasons = [gap["reason"] for gap in result["coverage"]["gaps"]
                   if gap["op_id"] == 22]
        assert any("形状" in reason for reason in reasons)

    def test_direct_join_missing_shapes_is_gap(self, world):
        # round05 问题3：直接映射的算子缺少形状身份即 gap——无形状的
        # 实测档位不可消费（CEVA 装载端对非空 gaps 拒绝正式评估）。
        ir = world["ir"]
        for op in ir["operators"]:
            if op["op_id"] == 3:
                op["input_shapes"] = []
                op["output_shapes"] = []
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 3 in gaps_ops
        assert "3" not in result["operators"]

    def test_dq_shape_domain_mismatch_is_gap(self, world):
        # round05 问题3：DQ 量化张量与算子输入不在同一形状域（体积超出
        # 且不整除）时，量化代价不可归属到该算子——gml original_shape 与
        # IR 形状逐边核对。
        ir = world["ir"]
        for op in ir["operators"]:
            if op["op_id"] == 4:  # q_proj，DQ 24 的下游
                op["input_shapes"] = [[7, 8192]]
                op["output_shapes"] = [[7, 8192]]
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 4 in gaps_ops
        reasons = [gap["reason"] for gap in result["coverage"]["gaps"]
                   if gap["op_id"] == 4]
        assert any("形状域" in reason for reason in reasons)

    def test_uniform_block_shape_corruption_is_gap(self, world):
        # round06 问题2：全部 VECTOR_ADD（含实测块与复制块）一致改成与
        # GML 不同形——块内签名互相一致骗过复制比对，直接 join 的厂商侧
        # 形状证据必须拦下（合法对照 gaps=0）。
        ir = world["ir"]
        for op in ir["operators"]:
            if op["op_type"] == "VECTOR_ADD":
                op["input_shapes"] = [[7, 8192], [7, 8192]]
                op["output_shapes"] = [[7, 8192]]
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 14 in gaps_ops and 18 in gaps_ops
        assert "14" not in result["operators"]
        reasons = [gap["reason"] for gap in result["coverage"]["gaps"]
                   if gap["op_id"] == 14]
        assert any("形状域" in reason for reason in reasons)

    def test_same_volume_reshape_is_gap(self, world):
        # round06 问题2：同体积异形（[2048,32] 与 [1024,64] 体积相等）在
        # 非 head 家族按规范维全等拒绝——体积整除不能替代逐维比较。
        ir = world["ir"]
        for op in ir["operators"]:
            if op["op_id"] == 14:
                op["input_shapes"] = [[2048, 32], [2048, 32]]
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 14 in gaps_ops
        assert "14" not in result["operators"]

    def test_head_slice_relation_still_maps(self, world):
        # head 家族允许头切片关系：GEMV_SCORE 的 [Tq,64] 是 matmul1 全张量
        # [1,1,1024,2048] 沿末维的 32 头切片——合法同形对照不误拒。
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 10 not in gaps_ops
        assert result["operators"]["10"]["join"] == "name_id"

    def test_missing_dims_evidence_is_gap(self, world):
        # round06 问题2：M1 没给该层的输入形状证据（空表）时，直接映射
        # 按「证据缺失」进 gaps，不能用「字段非空」代替比较。
        world["layer_input_dims"]["RMSNorm_params_20"] = []
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 3 in gaps_ops
        reasons = [gap["reason"] for gap in result["coverage"]["gaps"]
                   if gap["op_id"] == 3]
        assert any("形状证据" in reason for reason in reasons)

    def test_no_dims_input_rejects_direct_joins(self, world):
        # 调用方没提供任何形状证据（旧调用形态）：全部直接 join 进 gaps，
        # 不允许退回「只查非空」的旧行为。RoPE 份额归属同样要过统一
        # 验证器（round08 问题1），无证据不再发放实测档位。
        result = pm.map_operators(
            world["vendor_phases"], world["layer_parameters"],
            world["gml_path"], world["ir"], world["placement"])
        evidence_gaps = [gap for gap in result["coverage"]["gaps"]
                         if "缺可比较的形状证据" in gap["reason"]]
        assert {gap["op_id"] for gap in evidence_gaps} >= {
            3, 4, 8, 10, 14, 16}
        assert result["coverage"]["mapped_ops"] == 0

    def test_second_input_mismatch_is_gap(self, world):
        # round07 问题1：只改 VECTOR_ADD 的第二个输入、首输入保持原形，
        # 首输入比对拦不下——全部输入都必须有厂商输入缓冲证据。
        ir = world["ir"]
        for op in ir["operators"]:
            if op["op_id"] == 14:
                op["input_shapes"] = [["Tq", 64], [7, 8192]]
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 14 in gaps_ops
        assert "14" not in result["operators"]
        reasons = [gap["reason"] for gap in result["coverage"]["gaps"]
                   if gap["op_id"] == 14]
        assert any("输入形状" in reason for reason in reasons)

    def test_uniform_output_corruption_is_gap(self, world):
        # round07 问题1：全部 VECTOR_ADD 的输出一致改错形——块内签名互比
        # 仍然一致，必须由厂商输出缓冲形状证据拦下，不允许输出无证据放行。
        ir = world["ir"]
        for op in ir["operators"]:
            if op["op_type"] == "VECTOR_ADD":
                op["output_shapes"] = [[7, 8192]]
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 14 in gaps_ops and 18 in gaps_ops
        assert "14" not in result["operators"]
        reasons = [gap["reason"] for gap in result["coverage"]["gaps"]
                   if gap["op_id"] == 14]
        assert any("输出形状" in reason for reason in reasons)

    def test_missing_output_dims_evidence_is_gap(self, world):
        # round07 问题1：M1 没给该层输出缓冲形状（空表）时按「证据缺失」
        # 进 gaps，输出证据与输入证据同权，缺一不可。
        world["layer_output_dims"]["RMSNorm_params_20"] = []
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 3 in gaps_ops
        reasons = [gap["reason"] for gap in result["coverage"]["gaps"]
                   if gap["op_id"] == 3]
        assert any("缺可比较的形状证据" in reason for reason in reasons)

    def test_legal_multi_input_and_output_still_maps(self, world):
        # 合法多输入对照（round07 问题1）：VECTOR_ADD 双输入 + 单输出与
        # 厂商证据逐一同域时不误拒——全量比对不能错杀合法直接映射。
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 14 not in gaps_ops and 16 not in gaps_ops
        assert result["operators"]["14"]["join"] == "name_id"
        assert result["operators"]["16"]["join"] == "name_id"

    def test_duplicate_buffer_claim_is_gap(self, world):
        # round10 问题1 评审探针：add_1 的第二个主输入缓冲改 [7,8192]
        # 后，IR 两个输入仍能各自命中第一个合法缓冲（单向 any 匹配可
        # 重复认领）——形状对应不是双射，错绑的厂商代价被照常发放。
        # 一一匹配要求每个 IR 输入认领不同主缓冲，第二个主缓冲失配
        # 必须使 op14 进 gaps 且不再发放 70 周期档位。
        world["layer_input_dims"]["add_1_Add_qidx393_params_10"] = [
            vpc.BufferDim("nprm_0_i0", [1, 1, 1024, 64], False),
            vpc.BufferDim("buffer11", [7, 8192], False)]
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 14 in gaps_ops and "14" not in result["operators"]
        reasons = [gap["reason"] for gap in result["coverage"]["gaps"]
                   if gap["op_id"] == 14]
        assert any("输入形状" in reason and "形状域" in reason
                   for reason in reasons)

    def test_unclaimed_main_buffer_is_gap(self, world):
        # round10 问题1 反向覆盖：厂商主缓冲（无 IR 输入认领）完全失配
        # 也不得放行——单向匹配只看 IR 侧命中，反向缺口同样进 gaps。
        world["layer_input_dims"]["mlp_mul_Mul_qidx399_params_41"] = [
            vpc.BufferDim("buffer40", [1, 1, 1024, 64], False),
            vpc.BufferDim("buffer42", [7, 8192], False)]
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 16 in gaps_ops and "16" not in result["operators"]

    def test_metadata_buffers_exempt_from_bijection(self, world):
        # round10 问题1 豁免规则：sf/zp 类量化元数据（is_dequant 等 M1
        # 旗标）只在厂商侧出现、不是 IR 操作数——不要求被认领，也不得
        # 因反向覆盖未闭合而误伤合法多相层（DQ 四相 + softmax 五相的
        # 合法映射是对照面；夹具本身带元数据缓冲，见 _layer_input_dims）。
        assert any(rec.is_metadata
                   for records in world["layer_input_dims"].values()
                   for rec in records)
        result = _mapped(world, allow_formula=True)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert gaps_ops == set()

    def test_const_table_named_buffer_exempt_for_const_family(self, world):
        # round10 问题1 常量表豁免：masking 家族的掩码表缓冲名字命中
        # buffer 图输入节点（nprm_0_i5）时不要求被认领（IR 侧同款豁免）；
        # 把主输入改错形仍必须拦（豁免不反向放行）。
        result = _mapped(world)
        assert 12 not in {gap["op_id"]
                          for gap in result["coverage"]["gaps"]}
        world["layer_input_dims"]["mha_masking_head0_qidx7_params_19"] = [
            vpc.BufferDim("buffer18", [7, 8192], False),
            vpc.BufferDim("nprm_0_i5", [1, 1, 1024, 64], False)]
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 12 in gaps_ops and "12" not in result["operators"]

    def test_unnamed_main_buffer_is_gap(self, world):
        # round14 问题1：主缓冲缺失 orig_buff_name（采集层转为空串）时
        # 形状仍在、角色身份缺失——空串不能作为合法名字参与主缓冲集合
        # 与去重，也无法证明属于元数据/内部中间量/常量表豁免。单输入
        # 节点（RMSNorm，评审真实 GT 反例的同类对象）与多输入节点
        # （add_1 只抹第二个输入名）同样拒绝；复制锚定共用同一判定，
        # block1 同位算子随源一起进 gaps。
        world["layer_input_dims"]["RMSNorm_params_20"] = [
            vpc.BufferDim("", [1, 1, 1024, 64], False)]
        world["layer_input_dims"]["add_1_Add_qidx393_params_10"] = [
            vpc.BufferDim("nprm_0_i0", [1, 1, 1024, 64], False),
            vpc.BufferDim("", [1, 1, 1024, 64], False)]
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert {3, 14, 21} <= gaps_ops
        assert "3" not in result["operators"]
        reasons = [gap["reason"] for gap in result["coverage"]["gaps"]]
        assert any("名字证据" in reason for reason in reasons)

    def test_unnamed_rope_buffer_is_gap(self, world):
        # round14 问题1 RoPE 归属路径：份额归属前的统一形状验证同样
        # 要求名字证据——厂商 rope 子段的主输入无名时该组不发放实测档位。
        name = "self_attn_Reshape_qidx4_params_22_mul_sin_params_202"
        records = world["layer_input_dims"][name]
        world["layer_input_dims"][name] = [
            vpc.BufferDim("", records[0].dims, False), records[1]]
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 8 in gaps_ops and 9 in gaps_ops

    def test_unnamed_dq_main_output_is_group_gap(self, world):
        # round14 问题1 DQ 归属路径：DQ 主输出缓冲无名时组级 gaps，
        # 全图（含复制块）不发放该组相位。
        world["layer_output_dims"][
            "dynamic_quantization_params_24_act_dq_phase4_params_24"] = [
            vpc.BufferDim("", [1, 1, 1024, 64], False)]
        result = _mapped(world)
        assert any(gap["op_id"] is None
                   and "dynamic_quantization_params_24" in gap["reason"]
                   and "名字证据" in gap["reason"]
                   for gap in result["coverage"]["gaps"])
        for entry in result["operators"].values():
            for ref in entry.get("vendor_layers") or ():
                assert "dynamic_quantization_params_24_" not in ref["phase"]

    def test_unnamed_metadata_buffer_still_exempt(self, world):
        # 合法豁免对照：sf/zp 类量化元数据按 M1 旗标豁免，豁免资格来自
        # 旗标而非名字——名字缺失不误伤合法多相层（合法基线零 gaps）。
        name = "dynamic_quantization_params_24_gp_dq_phase1_params_213"
        records = world["layer_input_dims"][name]
        world["layer_input_dims"][name] = [
            records[0], vpc.BufferDim("", records[1].dims, True)]
        result = _mapped(world, allow_formula=True)
        assert {gap["op_id"] for gap in result["coverage"]["gaps"]} == set()

    def test_head_slice_output_relation_still_maps(self, world):
        # head 家族的输出侧允许头切片：GEMV_SCORE 的输出 [Tq,64] 是
        # matmul1 全张量输出 [1,1,1024,2048] 沿末维的 32 头切片。
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 10 not in gaps_ops
        assert result["operators"]["10"]["join"] == "name_id"

    def test_rope_output_corruption_is_gap(self, world):
        # round08 问题1：全部 ROPE 输出一致改错形——RoPE 份额归属此前
        # 完全不经形状校验，块内签名互比也一致；必须由统一验证器按厂商
        # rope 节点的输出缓冲形状拦下，不得发放实测档位。
        ir = world["ir"]
        for op in ir["operators"]:
            if op["op_type"] == "ROPE":
                op["output_shapes"] = [[7, 8192]]
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 8 in gaps_ops and 9 in gaps_ops
        assert "8" not in result["operators"] and "9" not in result["operators"]
        # 复制锚定：block 1 的同位 ROPE 也不得复制未过审源的档位
        assert 26 in gaps_ops and "26" not in result["operators"]
        reasons = [gap["reason"] for gap in result["coverage"]["gaps"]
                   if gap["op_id"] == 8]
        assert any("形状域" in reason for reason in reasons)

    def test_rope_input_corruption_is_gap(self, world):
        # round08 问题1：ROPE 输入错形同样拦（输入侧证据与输出同权）。
        ir = world["ir"]
        for op in ir["operators"]:
            if op["op_type"] == "ROPE":
                op["input_shapes"] = [[7, 8192]]
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 8 in gaps_ops and 9 in gaps_ops
        assert "8" not in result["operators"]

    def test_missing_input_count_is_gap(self, world):
        # round08 问题1：全部 VECTOR_ADD 删除第二输入——剩余输入形状仍
        # 与厂商缓冲同域、块内签名互比一致，「遍历现有输入」拦不下；输入
        # 数量必须与厂商图入边数核对。
        ir = world["ir"]
        for op in ir["operators"]:
            if op["op_type"] == "VECTOR_ADD":
                op["input_shapes"] = op["input_shapes"][:1]
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 14 in gaps_ops and 18 in gaps_ops
        assert "14" not in result["operators"] and "18" not in result["operators"]
        reasons = [gap["reason"] for gap in result["coverage"]["gaps"]
                   if gap["op_id"] == 14]
        assert any("输入数量" in reason for reason in reasons)

    def test_mask_const_edge_exemption_not_overcounted(self, world):
        # 豁免不扩大：mha_masking 有 2 条图入边（常量表 + matmul1）而 IR
        # MASK 算子 1 个输入，数量核对按「入边数 − 常量表豁免」成立；把
        # MASK 的输入加到 2 个（模拟误把常量表当算子输入）必须进 gaps，
        # 豁免不能反向放行多余输入。
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 12 not in gaps_ops
        ir = world["ir"]
        for op in ir["operators"]:
            if op["op_id"] == 12:
                op["input_shapes"] = [["Tq", 64], ["Tq", 64]]
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 12 in gaps_ops and "12" not in result["operators"]

    def test_extra_input_count_is_gap(self, world):
        # round08 问题1：多余输入与缺失输入同向拦截（GEMM 单激活输入，
        # 图入边 1；加一个输入后数量不符不得发放档位）。
        ir = world["ir"]
        for op in ir["operators"]:
            if op["op_id"] == 4:
                op["input_shapes"] = [["Tq", 64], ["Tq", 64]]
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert 4 in gaps_ops and "4" not in result["operators"]

    def test_head_subslice_below_head_dim_is_gap(self, world):
        # round09 问题1：全部逐头算子的特征维 64→32（体积与末维仍整除）
        # 不是对应头的真实切片——32 头模型每头只允许 2048/32=64 宽的切片，
        # 任意整除子切片必须进 gaps，不得错绑 phase 代价（真实 decode GT
        # 的 128→64 探针同款反例）。
        ir = world["ir"]
        for op in ir["operators"]:
            if op["op_type"] in ("GEMV_SCORE", "GEMV_CONTEXT", "MASK",
                                 "SOFTMAX", "ROPE"):
                op["input_shapes"] = [
                    [32 if dim == 64 else dim for dim in shape]
                    for shape in op["input_shapes"]]
                op["output_shapes"] = [
                    [32 if dim == 64 else dim for dim in shape]
                    for shape in op["output_shapes"]]
        result = _mapped(world)
        gaps_ops = {gap["op_id"] for gap in result["coverage"]["gaps"]}
        assert {8, 9, 10, 11, 12, 13} <= gaps_ops
        for op_id in (8, 10, 11):
            assert str(op_id) not in result["operators"]
        reasons = [gap["reason"] for gap in result["coverage"]["gaps"]
                   if gap["op_id"] == 10]
        assert any("形状域" in reason for reason in reasons)

    def test_dq_subslice_below_head_dim_is_gap(self, world):
        # round09 问题1：DQ 归属与直接 join 共用同一合法域——把 DQ 24 的
        # 量化张量改成 16 份体积整除（[1024,1024]）后，o_proj 消费 DQ 12
        # 不受影响，而 q/k/v/gate 的 [1024,64] 输入对 DQ 24 既非全量也非
        # 逐头切片，量化代价不得归属（体积整除不再替代头几何）。round11
        # 问题1 起 DQ 自身证据先行： corrupted 形状与 M1 主输出缓冲矛盾，
        # 在消费者切片检查前即以组级 gap 拦截，结果仍是全图不发放该组相位。
        gml = world["gml_path"]
        text = gml.read_text()
        block = ('label "dynamic_quantization_params_24"\n'
                 '    original_shape "[1, 1, 1024, 2048]"')
        assert block in text, "mini gml 的 DQ 24 形状锚点缺失"
        gml.write_text(text.replace(
            block, 'label "dynamic_quantization_params_24"\n'
                   '    original_shape "[1, 1, 1024, 1024]"'))
        result = _mapped(world)
        gaps = result["coverage"]["gaps"]
        assert any(gap["op_id"] is None
                   and "dynamic_quantization_params_24" in gap["reason"]
                   for gap in gaps), "DQ 24 的量化代价必须被头几何拒绝"
        for entry in result["operators"].values():
            for ref in entry.get("vendor_layers") or ():
                assert "dynamic_quantization_params_24_" not in ref["phase"]
        # o_proj 消费的 DQ 12 形状证据完好，归属不受牵连。
        assert any("dynamic_quantization_params_12" in ref["phase"]
                   for ref in result["operators"]["7"]["vendor_layers"])

    def test_dq_missing_shape_evidence_is_gap(self, world):
        # round11 问题1：仅 DQ 24 缺 gml original_shape（其余 DQ 保留全局
        # 编译窗口）时，量化代价不得按周期比例分摊——DQ 自身证据与直接
        # join 同权，缺失即 gaps，不允许「有形状才检查」的旁路。
        gml = world["gml_path"]
        text = gml.read_text()
        block = ('label "dynamic_quantization_params_24"\n'
                 '    original_shape "[1, 1, 1024, 2048]"')
        assert block in text, "mini gml 的 DQ 24 形状锚点缺失"
        gml.write_text(text.replace(
            block, 'label "dynamic_quantization_params_24"'))
        result = _mapped(world)
        gaps = result["coverage"]["gaps"]
        assert gaps, "缺形状证据的 DQ 组必须进 gaps"
        assert any(gap["op_id"] is None
                   and "dynamic_quantization_params_24" in gap["reason"]
                   and "original_shape" in gap["reason"]
                   for gap in gaps)
        # 全部算子（含同构复制块）都不再携带该 DQ 组的任何相位。
        for entry in result["operators"].values():
            for ref in entry.get("vendor_layers") or ():
                assert "dynamic_quantization_params_24_" not in ref["phase"]

    def test_dq_missing_m1_output_evidence_is_gap(self, world):
        # round11 问题1：DQ 组缺 M1 主输出缓冲证据（量化张量的厂商侧
        # 形状无从核对）同样进 gaps，证据链与 gml 形状同权。
        for name in list(world["layer_output_dims"]):
            if name.startswith("dynamic_quantization_params_24"):
                world["layer_output_dims"][name] = []
        result = _mapped(world)
        gaps = result["coverage"]["gaps"]
        assert any(gap["op_id"] is None
                   and "dynamic_quantization_params_24" in gap["reason"]
                   for gap in gaps)
        for entry in result["operators"].values():
            for ref in entry.get("vendor_layers") or ():
                assert "dynamic_quantization_params_24_" not in ref["phase"]

    def test_dq_m1_output_domain_mismatch_is_gap(self, world):
        # round11 问题1：DQ 主输出缓冲与 gml original_shape 不同域（既非
        # 全等也非逐头切片）时，形状主张自相矛盾，量化代价不可分摊。
        for name, records in world["layer_output_dims"].items():
            if name == "dynamic_quantization_params_24_act_dq_phase4_params_24":
                records[0] = vpc.BufferDim(records[0].name, [7, 8192],
                                           records[0].is_metadata)
        result = _mapped(world)
        gaps = result["coverage"]["gaps"]
        assert any(gap["op_id"] is None
                   and "dynamic_quantization_params_24" in gap["reason"]
                   and "形状域" in gap["reason"] for gap in gaps)

    def test_dq_slice_requires_head_geometry(self):
        # round09 问题1 单元面：全量消费=规范维全等，逐头消费=厂商末维
        # 恰为输入末维 × num_heads；体积整除的任意子切片不再是合法切片。
        window = {"Tq": 1024, "KV": 2048}
        assert pm._consumes_dq_slice(
            {"input_shapes": [["Tq", 64]]}, (1, 1, 1024, 2048), window, 32)
        assert pm._consumes_dq_slice(
            {"input_shapes": [[1, 4096]]}, (1, 1, 1, 4096),
            {"Tq": 1, "KV": 1024}, 32)
        assert not pm._consumes_dq_slice(
            {"input_shapes": [["Tq", 32]]}, (1, 1, 1024, 2048), window, 32)
        assert not pm._consumes_dq_slice(
            {"input_shapes": [[512, 64]]}, (1, 1, 1024, 2048), window, 32)

    def test_coverage_counts(self, world):
        result = _mapped(world)
        cov = result["coverage"]
        assert cov["vendor_layers"] == len(_LAYERS)
        # 有 vendor 层的算子：QUANT + RMSNORM + 5 GEMM(q/k/v/o/gate) + 2 ROPE +
        # 4 个逐头算子 + 2 VECTOR_ADD + VECTOR_MUL；复制算子单列
        assert cov["mapped_ops"] == 16
        assert cov["absorbed_ops"] == 1
        assert cov["replicated_ops"] == 5
        assert cov["view_ops"] == 2
        assert cov["formula_ops"] == 0
        assert "non_gml_ops" not in cov and "out_of_domain_ops" not in cov

def test_frames_batch_dims_domain_accepts_frames_axis_shapes() -> None:
    """合批解码帧轴：厂商缓冲首维是 G，逐头 IR 泛化形状可少帧维。"""
    assert pm._dims_domain_ok(
        [2, 4096], [2, 1, 1, 4096], False, 32, frames_batch=2)
    assert pm._dims_domain_ok(
        [2, 128], [2, 1, 1, 4096], True, 32, frames_batch=2)
    assert pm._dims_domain_ok(
        [1024, 128], [2, 1, 1024, 128], True, 32, frames_batch=2)
    assert pm._dims_domain_ok(
        [2, 1024], [2, 1, 1, 1024], True, 32, frames_batch=2)
    assert not pm._dims_domain_ok(
        [4, 4096], [2, 1, 1, 4096], False, 32, frames_batch=2)
    assert pm._stage_window({
        1: (2, 1, 1, 4096), 2: (2, 1, 1, 11008),
        3: (2, 1, 1, 1024), 4: (2, 1, 1, 1024), 5: (2, 1, 1, 1024),
    }) == {"Tq": 2, "KV": 1024}


def test_gqa_kv_dims_domain_accepts_decode_cache_and_prefill_flattened() -> None:
    """Qwen3 GQA：K/V 缓冲支持解码 kv 头维与预填充末维展开两种切片。"""
    # 解码 KV 缓存 [1, kv_heads, KV, head_dim]：去掉 kv 头维后与逐头 IR 同形
    assert pm._dims_domain_ok(
        [1024, 128], [1, 8, 1024, 128], True, 64, kv_heads=8)
    # 预填充 K/V [1, 1, KV, kv_heads*head_dim]：末维按 kv_heads 展开
    assert pm._dims_domain_ok(
        [256, 128], [1, 1, 256, 1024], True, 64, kv_heads=8)
    assert not pm._dims_domain_ok(
        [256, 128], [1, 1, 256, 1024], False, 64, kv_heads=8)
    assert not pm._dims_domain_ok(
        [1024, 128], [1, 9, 1024, 128], True, 64, kv_heads=8)


def test_prefill_mask_layer_name_aliases_gml_masking_node() -> None:
    """qwen3 预填充 profile 的 mha_mask_* 层名回到 mha_masking_* GML 节点。"""
    labels = {"mha_masking_head0_qidx61_params_335": 14}
    assert pm.reduce_to_node("mha_mask_head0_qidx61_params_335", labels) == 14
