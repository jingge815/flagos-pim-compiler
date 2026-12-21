"""vendor phase sidecar 的 schema 契约（两仓共同真源）。

厂商 GS 编译器把逐 phase 层实测代价落在 raw_profilers 的 profile JSON；
采集器解析成 vendor_phases 代价表，映射器对齐成 operators 映射表，合成
一份自描述 sidecar 落盘给 genesim 消费。命名一律 vendor_phase 前缀，与
genesim 既有的 `#pim.phase_spec` 相位链（推算）区分——同名不同义。
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# bundle 子图的三个 stage（与 gml_bridge/ceva.py 的 bundle_subdir 同域）；
# vpu 档位回退只用 prefill/decode，lm_head 仅记录不参与评估档位选择。
STAGES: Tuple[str, ...] = ("prefill", "decode", "lm_head")
# 映射 join 方式：name_id=单相层同名直配/多相层前缀还原；signature=结构签名
# 兜底或同构块复制；absorbed=被融合吸收、无独立 vendor 层；view=视图类算子，
# 厂商图没有对应层、代价为零；formula=按同型参考折算的算子。
JOINS: Tuple[str, ...] = ("name_id", "signature", "absorbed",
                          "view", "formula")
# 算子计价来源的四类计数（结果包台账 price_source 的键）：四数之和等于模型算子数。
PRICE_SOURCES: Tuple[str, ...] = ("vendor", "view", "formula", "absorbed")
# 硬件规格参数位：当前过渡配置 8k；32k 量产版仅预留枚举，数值不填不验证（U6）。
ENGINE_SPECS: Tuple[str, ...] = ("8k", "32k")
# v2（round04）：vendor_layers 升级为含分摊份额的结构化引用，聚合值由引用
# 唯一推导；staged_profiles 逐档携带编译形状身份（query_tokens/kv_slots/
# dtype）、main.log 摘要与完整硬件上下文；opcompiler 绑定逐算子 pimir 摘要。
# v3：join 增 view 与 formula，算子条目增 price（无厂商层算子的计价依据）。
SCHEMA_VERSION = "vendor-phase-v3"

# VendorPhaseEntry 数值字段的合法域：有限非负，dma 不得超过总量。
_ENTRY_NUMERIC_FIELDS = ("engine_cycles", "compute_cycles", "dma_cycles")
_ENTRY_BYTE_FIELDS = ("memory_bytes",)
# 注：四类 dma 分项互相重叠，dma_cycles 允许超过 engine_cycles，不设上限约束。
_AGG_NUMERIC_FIELDS = ("engine_cycles", "compute_cycles", "dma_cycles",
                       "memory_bytes", "n_phases")


@dataclass(frozen=True)
class VendorPhaseEntry:
    """一个厂商 phase 层（=txt 参数卡 =net.ini layer 行）的实测代价。"""
    layer_name: str            # Layers_view 键；与 net.ini [layers] 同名
    task_index: int            # 所属 L2_Task_N 的 N
    node_id: int               # original_parameters.node_id = 厂商层号
    op_type: str               # 厂商 op_type（RMSNorm_vpu/MatMul/Lut/...）
    stage: str                 # bundle 子图所属阶段（STAGES 之一）
    engine_cycles: float       # layer_total_processing_and_dma_cycles（黑盒总量）
    compute_cycles: float      # layer_total_processing_cycles
    # input/output/data/weights 四类 dma 分项之和。四类分项都是必需字段，
    # 任一缺失在采集侧点名报错（round10 问题4：禁止按 0 求和使「真实为
    # 零」与「字段缺失」不可区分）。厂商的四类分项互相重叠（实测 68/422
    # 层四类和 > 总量），这是重叠上界而非划分，允许超过 engine_cycles；
    # 消费侧按 min(1.0, dma/engine) 钳制。
    dma_cycles: float
    # input+output byte_count（访存量下界）。派生自下面两个 input/output
    # 字节字段：任一缺失在采集侧即显式报错（缺失即报错，与周期字段同款），
    # 保证本字段恒为非负整数、无需 None 语义。
    memory_bytes: int
    input_bytes: Optional[int]     # layer_input_byte_count；缺失在采集侧直接抛
    output_bytes: Optional[int]
    weights_bytes: Optional[int]   # layer_weights_byte_count；缺→None 并记 missing_fields
    missing_fields: Tuple[str, ...] = ()   # 显式缺失（当前只可能是权重字段），禁止编造填充


@dataclass
class OperatorPhaseCost:
    """一个 genesim 算子按 stage 聚合的 phase 代价与映射出处。"""
    op_id: int
    op_type: str
    gml_node_id: Optional[int]      # 映射到的 GML 节点号；复制算子记同位实测图节点
    gml_label: str
    # 结构化引用：[{"phase": "<stage>/<层名>", "share": 分摊比例}]。聚合值由
    # 引用与份额唯一推导（engine/compute/dma=Σ share×层值，memory=Σ取整），
    # RoPE 均摊、DQ 按比例、复制块因此都可独立重算（round04 问题4）。
    vendor_layers: Tuple[Dict[str, Any], ...]
    join: str                       # JOINS 之一
    # stages[stage] = {engine_cycles, compute_cycles, dma_cycles, memory_bytes,
    #                  n_phases, aggregation}
    stages: Dict[str, Dict[str, float]] = field(default_factory=dict)
    # view/formula 条目的计价依据；厂商周期与 absorbed 条目为 None。
    price: Optional[Dict[str, Any]] = None


def write_sidecar_atomic(path: Any, data: Dict[str, Any]) -> None:
    """同目录临时文件写盘后原子替换，避免并行读方看到半截 JSON。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(data, indent=1, sort_keys=True) + "\n")
        os.replace(temp_path, target)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def _fail(message: str) -> ValueError:
    return ValueError(f"vendor phase sidecar {message}")


def phase_key(stage: str, layer_name: str) -> str:
    """多档 sidecar 的规范引用键 "<stage>/<层名>"，生产与校验共用本函数。"""
    return f"{stage}/{layer_name}"


def split_phase_key(key: str) -> tuple[str, str]:
    """把规范引用键拆回 (stage, 层名)；无 stage 前缀时 stage 为空串。"""
    stage, sep, layer = key.partition("/")
    return (stage, layer) if sep else ("", key)


def entry_from_dict(data: Dict[str, Any]) -> VendorPhaseEntry:
    """从 sidecar JSON 构造条目：JSON 没有元组类型，missing_fields 归一成 tuple。"""
    entry = dict(data)
    entry["missing_fields"] = tuple(entry.get("missing_fields", ()))
    return VendorPhaseEntry(**entry)


def _check_nonneg_number(value: Any, where: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _fail(f"{where} 必须是有限非负数，收到 {value!r}")
    if not math.isfinite(value) or value < 0:
        raise _fail(f"{where} 必须是有限非负数，收到 {value!r}")


def _check_entry(name: str, entry: Any) -> None:
    if not isinstance(entry, dict):
        raise _fail(f"vendor_phases.{name} 条目必须是对象")
    for key in ("layer_name", "task_index", "node_id", "op_type", "stage"):
        if key not in entry:
            raise _fail(f"vendor_phases.{name} 缺少字段 {key}")
    if entry["stage"] not in STAGES:
        raise _fail(f"vendor_phases.{name}.stage {entry['stage']!r} "
                    f"不在 {STAGES} 里")
    for key in _ENTRY_NUMERIC_FIELDS:
        _check_nonneg_number(entry.get(key), f"vendor_phases.{name}.{key}")
    for key in _ENTRY_BYTE_FIELDS:
        value = entry.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise _fail(f"vendor_phases.{name}.{key} 必须是非负整数，"
                        f"收到 {value!r}")


def _check_operator(op_id: str, entry: Any) -> None:
    if not isinstance(entry, dict):
        raise _fail(f"operators.{op_id} 条目必须是对象")
    if entry.get("join") not in JOINS:
        raise _fail(f"operators.{op_id}.join {entry.get('join')!r} "
                    f"不在 {JOINS} 里")
    stages = entry.get("stages")
    if not isinstance(stages, dict):
        raise _fail(f"operators.{op_id}.stages 必须是对象")
    for stage, agg in stages.items():
        if stage not in STAGES:
            raise _fail(f"operators.{op_id}.stages 键 {stage!r} 不在 {STAGES} 里")
        for key in _AGG_NUMERIC_FIELDS:
            _check_nonneg_number(agg.get(key),
                                 f"operators.{op_id}.stages.{stage}.{key}")


def _check_price(op_id: str, entry: Dict[str, Any],
                 vendor_phases: Dict[str, Any],
                 staged_stages: set) -> None:
    """view/formula 条目的计价依据：无档位无引用，依据自带来源。"""
    where = f"operators.{op_id}"
    join = entry["join"]
    price = entry.get("price")
    if join not in ("view", "formula"):
        if price is not None:
            raise _fail(f"{where} 的 join={join!r} 条目不得带 price")
        return
    if entry.get("stages") or entry.get("vendor_layers"):
        raise _fail(f"{where} 是 {join} 条目，不得携带档位或 vendor_layers")
    if not isinstance(price, dict) or price.get("source") != join:
        raise _fail(f"{where}.price 缺失或 source 不是 {join!r}，"
                    f"收到 {price!r}")
    if join == "view":
        evidence = price.get("evidence")
        if price.get("net_bytes") != 0 or not isinstance(evidence, str) \
                or not evidence.strip():
            raise _fail(f"{where}.price 须 net_bytes 为 0 且 evidence "
                        "为非空字符串")
        return
    basis = price.get("basis")
    if not isinstance(basis, str) or not basis.strip():
        raise _fail(f"{where}.price.basis 必须是非空字符串")
    terms = price.get("stages")
    if not isinstance(terms, dict) or set(terms) != staged_stages:
        raise _fail(f"{where}.price.stages 的键 {sorted(terms or {})} 必须"
                    f"等于登记档位 {sorted(staged_stages)}")
    for stage, term in terms.items():
        at = f"{where}.price.stages.{stage}"
        if not isinstance(term, dict):
            raise _fail(f"{at} 必须是对象")
        bytes_ = term.get("net_bytes")
        if isinstance(bytes_, bool) or not isinstance(bytes_, int) \
                or bytes_ < 0:
            raise _fail(f"{at}.net_bytes 必须是非负整数，收到 {bytes_!r}")
        _check_nonneg_number(term.get("compute_cycles"),
                             f"{at}.compute_cycles")
        reference = term.get("reference")
        if not isinstance(reference, list) or not reference:
            raise _fail(f"{at}.reference 必须是非空数组")
        for key in reference:
            if not (isinstance(key, str) and key in vendor_phases
                    and split_phase_key(key)[0] == stage):
                raise _fail(f"{at}.reference 的 {key!r} 不是 {stage} 档的 "
                            "vendor_phases 键")


def _ref_share(raw: Any, where: str) -> float:
    """引用份额的数值契约：有限、(0, 1]。"""
    if not isinstance(raw, dict) or "phase" not in raw or "share" not in raw:
        raise _fail(f"{where} 必须是含 phase 与 share 的对象，收到 {raw!r}")
    share = raw["share"]
    if isinstance(share, bool) or not isinstance(share, (int, float)) \
            or not math.isfinite(float(share)) or not 0 < float(share) <= 1:
        raise _fail(f"{where}.share 必须是 (0, 1] 内的数，收到 {share!r}")
    return float(share)


def _check_aggregation_recomputable(op_id: str, entry: Dict[str, Any],
                                    vendor_phases: Dict[str, Any]) -> None:
    """逐档核对：聚合值必须能由引用与份额按 aggregation 口径重算。

    sum（round04 问题4）是份额加权求和；max（round05 问题9）是逐引用
    峰值——与采集器 aggregate_stage_costs 的同模式分派，未知口径直接
    拒绝。浮点容 1e-9 相对误差；memory_bytes 逐引用四舍五入后按口径
    求和/取峰值，生产端的取整口径与这里同一表达式，可要求精确相等。
    """
    refs = entry.get("vendor_layers") or ()
    for stage, agg in (entry.get("stages") or {}).items():
        mode = agg.get("aggregation")
        if mode not in ("sum", "max"):
            raise _fail(
                f"operators.{op_id}.stages.{stage}.aggregation 必须是 "
                f"'sum' 或 'max'，收到 {mode!r}：未知聚合口径不可重算，"
                "拒绝进入消费链")
        engine = compute = dma = 0.0
        memory = 0
        count = 0
        for ref in refs:
            phase_stage, _layer = split_phase_key(ref["phase"])
            if phase_stage != stage:
                continue
            share = _ref_share(ref, f"operators.{op_id}.vendor_layers")
            layer = vendor_phases[ref["phase"]]
            ref_memory = int(round(share * float(layer["memory_bytes"])))
            if mode == "sum":
                engine += share * float(layer["engine_cycles"])
                compute += share * float(layer["compute_cycles"])
                dma += share * float(layer["dma_cycles"])
                memory += ref_memory
            else:
                engine = max(engine, share * float(layer["engine_cycles"]))
                compute = max(compute,
                              share * float(layer["compute_cycles"]))
                dma = max(dma, share * float(layer["dma_cycles"]))
                memory = max(memory, ref_memory)
            count += 1
        where = f"operators.{op_id}.stages.{stage}"
        for key, value in (("engine_cycles", engine),
                           ("compute_cycles", compute),
                           ("dma_cycles", dma)):
            if not math.isclose(agg.get(key, float("nan")), value,
                                rel_tol=1e-9, abs_tol=1e-6):
                raise _fail(
                    f"{where}.{key}={agg.get(key)!r} 无法由引用份额重算"
                    f"（{mode} 口径期望 {value!r}）：聚合值必须可追溯到"
                    "phase 条目，拒绝不可重算的数值")
        if agg.get("memory_bytes") != memory:
            raise _fail(
                f"{where}.memory_bytes={agg.get('memory_bytes')!r} 无法由"
                f"引用份额重算（{mode} 口径期望 {memory!r}）")
        if agg.get("n_phases") != count:
            raise _fail(
                f"{where}.n_phases={agg.get('n_phases')!r} 与该档引用数"
                f"{count} 不一致")


def validate_sidecar_schema(data: Any) -> None:
    """导出落盘前的结构自检：schema/枚举/数值域/引用闭合逐项核对，不合法即抛。

    引用契约（v2）：operators[*].vendor_layers 是含 phase 与 share 的结构化
    引用，phase 必须是 vendor_phases 的 "<stage>/<层名>" 规范键；gaps 为空时
    反向闭合必须成立；聚合值必须能由引用与份额重算；staged_profiles 逐档
    携带形状身份、main.log 摘要与完整硬件上下文，且与全局一致（异频/异规格
    拒绝）；opcompiler 必须绑定逐算子 pimir 摘要。
    """
    if not isinstance(data, dict):
        raise _fail("顶层必须是 JSON 对象")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise _fail(f"schema_version 必须是 {SCHEMA_VERSION!r}，"
                    f"收到 {data.get('schema_version')!r}")
    provenance = data.get("provenance")
    if not isinstance(provenance, dict):
        raise _fail("provenance 必须是对象")
    configuration = provenance.get("configuration")
    if not isinstance(configuration, dict):
        raise _fail("provenance.configuration 必须是对象")
    for key in ("frequency_mhz", "cycle_period_ns"):
        value = configuration.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value) or value <= 0:
            raise _fail(f"provenance.configuration.{key} 必须是正数，"
                        f"收到 {value!r}")
    hardware = provenance.get("hardware_context")
    if not isinstance(hardware, dict) \
            or hardware.get("engine_spec") not in ENGINE_SPECS:
        raise _fail(f"provenance.hardware_context.engine_spec 必须在 "
                    f"{ENGINE_SPECS} 里")
    staged_stages = _check_staged_configurations(
        provenance, configuration, hardware)
    _check_opcompiler_identity(provenance)
    vendor_phases = data.get("vendor_phases")
    if not isinstance(vendor_phases, dict):
        raise _fail("vendor_phases 必须是对象")
    for name, entry in vendor_phases.items():
        _check_entry(name, entry)
    for name, entry in vendor_phases.items():
        stage, _layer = split_phase_key(name)
        if not stage or stage != entry["stage"]:
            raise _fail(
                f"vendor_phases 键 {name!r} 必须是 "
                f"{phase_key(entry['stage'], '<层名>')!r} 形式的规范键")
    operators = data.get("operators")
    if not isinstance(operators, dict):
        raise _fail("operators 必须是对象")
    for op_id, entry in operators.items():
        _check_operator(op_id, entry)
        _check_price(op_id, entry, vendor_phases, staged_stages)
        if entry.get("join") in ("absorbed", "view", "formula"):
            continue
        uncovered = sorted(set(entry.get("stages") or {}) - staged_stages)
        if uncovered:
            raise _fail(
                f"operators.{op_id} 携带档位 {uncovered} 但 staged_profiles "
                f"只登记了 {sorted(staged_stages)}：缺档的代价没有形状身份"
                "与证据链，不可消费（须为该档补一次编译导出）")
        # 覆盖完整性按「算子 × 档位」判定（round09 问题3）：可映射算子必须
        # 覆盖 staged_profiles 登记的全部评估档位——缺档会把失败推迟到
        # 运行时选档，启动即拒绝；单档 sidecar（只登记单档）继续合法。
        missing_tiers = sorted(staged_stages - set(entry.get("stages") or {}))
        if missing_tiers:
            raise _fail(
                f"operators.{op_id} 只覆盖 "
                f"{sorted(entry.get('stages') or {})} 档，缺 {missing_tiers}："
                "已登记档位的每个可映射算子都必须有该档编译数据（须为缺档"
                "补一次采集导出），不得产出缺档 sidecar")
    if not isinstance(data.get("coverage"), dict):
        raise _fail("coverage 必须是对象")
    referenced = _check_reference_closure(operators, vendor_phases)
    for op_id, entry in operators.items():
        if entry.get("join") != "absorbed" and (entry.get("stages") or {}):
            _check_aggregation_recomputable(op_id, entry, vendor_phases)
    gaps = (data.get("coverage") or {}).get("gaps") or []
    if not gaps:
        missing = sorted(set(vendor_phases) - referenced)
        if missing:
            raise _fail(
                f"coverage.gaps 为空但 {len(missing)} 个 vendor_phases 键"
                f"未被任何算子引用（如 {missing[0]!r}）：引用闭合必须双向成立")


def _check_stage_shape(stage: str, raw: Any) -> None:
    """逐档编译形状身份：查询长度、KV 槽容量与精度缺一即拒绝（round04 问题1）。"""
    if not isinstance(raw, dict):
        raise _fail(f"staged_profiles.{stage} 缺少 shape（query_tokens/"
                    "kv_slots/dtype）：无形状身份的代价不可按形状消费")
    query = raw.get("query_tokens")
    kv = raw.get("kv_slots")
    for key, value in (("query_tokens", query), ("kv_slots", kv)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise _fail(f"staged_profiles.{stage}.shape.{key} 必须是正整数，"
                        f"收到 {value!r}")
    # 合批预填充的查询行数是组大小乘每槽长度，KV 窗口仍按每槽长度计，
    # 所以 prefill 档允许 query_tokens 大于 kv_slots；其余档不允许。
    if kv < query and stage != "prefill":
        raise _fail(
            f"staged_profiles.{stage}.shape.kv_slots={kv} 小于 query_tokens="
            f"{query}：注意力窗口装不下自身查询长度，形状身份自相矛盾")
    if not isinstance(raw.get("dtype"), str) or not raw["dtype"].strip():
        raise _fail(f"staged_profiles.{stage}.shape.dtype 必须是非空字符串")


def _check_staged_configurations(provenance: Dict[str, Any],
                                 configuration: Dict[str, Any],
                                 hardware: Dict[str, Any]) -> set:
    """staged_profiles 逐档核对：配置/硬件上下文/形状/证据摘要齐全一致。

    返回登记过的档位集合，供算子档位覆盖核对（缺档拒绝）复用。
    """
    staged = provenance.get("staged_profiles")
    if not isinstance(staged, list) or not staged:
        raise _fail(
            "provenance.staged_profiles 必须是非空数组：形状身份、main.log "
            "证据与逐档硬件上下文都挂在它上面，缺失即不可核验")
    seen_stages: set = set()
    for item in staged:
        if not isinstance(item, dict) or not item.get("stage"):
            raise _fail(f"staged_profiles 条目缺少 stage：{item!r}")
        stage = item["stage"]
        if stage in seen_stages:
            raise _fail(
                f"staged_profiles 里 {stage!r} 档重复登记：同一档两份形状"
                "身份/证据链会产生歧义，须合并为一条")
        seen_stages.add(stage)
        stage_configuration = item.get("configuration")
        if not isinstance(stage_configuration, dict):
            raise _fail(f"staged_profiles.{stage} 缺少 configuration")
        for key in ("frequency_mhz", "cycle_period_ns"):
            if stage_configuration.get(key) != configuration.get(key):
                raise _fail(
                    f"staged_profiles.{stage}.{key}="
                    f"{stage_configuration.get(key)!r} 与全局 "
                    f"{configuration.get(key)!r} 不一致：异频双档不能共用"
                    "一个 cycle_period_ns 换算时延，须分档导出")
        stage_hardware = item.get("hardware_context")
        if stage_hardware != hardware:
            raise _fail(
                f"staged_profiles.{stage}.hardware_context 与全局不一致："
                "异 Engine 规格/L1/L2/DDR 的双档不能共用一份代价表，"
                "须分档导出")
        _check_stage_shape(stage, item.get("shape"))
        for evidence_key in ("profile_json", "main_log"):
            evidence = item.get(evidence_key)
            if not isinstance(evidence, dict) \
                    or not isinstance(evidence.get("path"), str) \
                    or not evidence.get("sha256"):
                raise _fail(
                    f"staged_profiles.{stage} 缺少 {evidence_key} 的 "
                    "path/sha256：三件套证据链（gml/M1/M3）不能独立复核")
    return seen_stages


def _check_opcompiler_identity(provenance: Dict[str, Any]) -> None:
    """逐算子编译身份绑定：op_id→pimir 摘要，装载端按此逐键严格比较。"""
    identity = provenance.get("opcompiler")
    if not isinstance(identity, dict):
        raise _fail("provenance.opcompiler 必须是对象")
    by_op = identity.get("pimir_sha256_by_op")
    if not isinstance(by_op, dict) or not by_op:
        raise _fail(
            "provenance.opcompiler.pimir_sha256_by_op 必须是非空对象"
            "（op_id→pimir 摘要）：集合比较无法识别交换与归属变化")


def _check_reference_closure(operators: Dict[str, Any],
                             vendor_phases: Dict[str, Any]) -> set:
    """算子→phase 引用逐条核对：命中键、档位归属、每档至少一层。"""
    referenced: set = set()
    for op_id, entry in operators.items():
        stages = entry.get("stages") or {}
        refs = entry.get("vendor_layers") or ()
        if entry.get("join") == "absorbed":
            continue
        if stages and not refs:
            raise _fail(
                f"operators.{op_id} 有 {sorted(stages)} 档却没有 "
                "vendor_layers：代价无法追溯到具体 phase 条目")
        by_stage: Dict[str, int] = {}
        for ref in refs:
            _ref_share(ref, f"operators.{op_id}.vendor_layers")
            key = ref["phase"]
            if key not in vendor_phases:
                raise _fail(
                    f"operators.{op_id}.vendor_layers 的 {key!r} 不是 "
                    "vendor_phases 键（悬空引用）：引用必须用 "
                    f"{phase_key('<stage>', '<层名>')!r} 规范键")
            referenced.add(key)
            stage, _layer = split_phase_key(key)
            if stage not in stages:
                raise _fail(
                    f"operators.{op_id}.vendor_layers 的 {key!r} 档位"
                    f"不在该算子的 stages {sorted(stages)} 里")
            by_stage[stage] = by_stage.get(stage, 0) + 1
        for stage in stages:
            if not by_stage.get(stage):
                raise _fail(
                    f"operators.{op_id} 的 {stage} 档聚合没有任何 "
                    "vendor_layers 引用：聚合值不可追溯")
    return referenced


# 结果包摘要的合法形态：64 位十六进制（与消费台账/输入登记共用）。
_RESULTS_SHA256 = re.compile(r"[0-9a-f]{64}\Z")

# 共有负载三键（round20 问题1）：新旧结果共同消费的 workload 输入，
# 与聚合互证契约（aggregate_ceva_bench.REQUIRED_MANIFEST_INPUTS）同名同义；
# 「非空 path + 合法 sha256」的身份判据由下方函数单点定义，聚合/roofline
# 与公开对照复用同一判据，不各自维护一份宽严漂移的副本。
WORKLOAD_INPUT_KEYS = ("request_trace", "model_ir", "placement_sidecar")


def sha256_digest_problems(value: Any) -> Optional[str]:
    """sha256 摘要形态判据（64 位十六进制）；合法返回 None。"""
    if isinstance(value, str) and _RESULTS_SHA256.fullmatch(value):
        return None
    return (f"sha256 摘要形态非法（须 64 位十六进制，实际 "
            f"{str(value)[:16]!r}）")


def workload_input_identity_errors(inputs: Any) -> list:
    """共有负载输入的登记形态校验（round20 问题1；缺失不在本判据）。

    登记了摘要的条目形态必须合法、以字符串登记的 path 必须非空——非法
    身份不得经字符串转换变成已登记身份。键缺失或摘要缺省属历史缺身份，
    由对照端按数据缺口处理（缺失与非法不同权；inputs 整体缺失同理，
    由各自契约的必需键检查点名）。内存 IR/轨迹按 origin=in_memory 登记
    （path=None、内容摘要有效）。
    """
    if not isinstance(inputs, dict):
        return []
    errors: list = []
    for key in WORKLOAD_INPUT_KEYS:
        if key not in inputs:
            continue
        entry = inputs[key]
        if not isinstance(entry, dict):
            errors.append(f"inputs.{key} 须为 JSON 对象（path+sha256）")
            continue
        path = entry.get("path")
        if path is not None and not (isinstance(path, str) and path):
            errors.append(f"inputs.{key} 的 path 须为非空字符串")
        digest = entry.get("sha256")
        if digest:
            problem = sha256_digest_problems(digest)
            if problem:
                errors.append(f"inputs.{key} 的 {problem}")
    return errors


# 有效运行身份（effective_run_identity）schema 的必需字段树（round19
# 问题2）：genesim 生产端投影与两仓消费端共同执行的唯一同构定义（genesim
# 侧镜像由跨仓语料测试锁死）。叶子标注类型名，标量/容器的类型、有限性
# 与内容在核验时逐叶执行（round20 问题2：双侧同一非法值不再构成「已经
# 核对且相等」）。schema_version 单独核验为 RUN_IDENTITY_SCHEMA_VERSION
# 的整数——世代不符的身份块整体不可核验，不再逐字段展开。世代升级时
# 契约叙述须与常量同步改写（round21 问题4）。
RUN_IDENTITY_SCHEMA_VERSION = 3
RUN_IDENTITY_REQUIRED_TREE: Dict[str, Any] = {
    "schema_version": "int",
    "request_boundary": {
        "request_count": "int",
        "input_lengths": "list",
        "query_lengths": "list",
        "initial_kv_lengths": "list",
        "output_lengths": "list",
        "decode_steps": "list",
        "prefill_flags": "list",
        "max_query_length": "int",
    },
    "topology": {
        "num_pim_devices": "int",
        "clusters_per_device": "int",
        "tensors_per_cluster": "int",
        "engines_per_core": "int",
        "num_gpus": "int",
    },
    "timing_boundary": {
        "execution_scope": "str",
        "prefill_decode_overlap": "bool",
        "execution_microbatch_size": "int",
        "effective_max_inflight_requests": "int",
    },
    "communication": {
        "inter_cluster_communication": "str",
        "host_relay_overhead_ns": "float",
        "links": "list",
    },
    "cost_model_timing": {
        "clock_period_ns": "float",
        "bytes_per_element": "int",
        "cost_model": {
            "mac_width": "int",
            "tile_size": "int",
            "chunk_size": "int",
            "max_bulk_transfer_bytes": "int",
            "loop_encoding": {
                "use_long_loop_counts": "bool",
                "dynamic_loop_primitives": "list",
                "fixed_loop_primitives": "list",
            },
            "multipliers": "float",
            "cycle_costs": "dict",
            "zone_cycle_factors": "dict",
            "cpu_model": {
                "base_latency_us": "float",
                "peak_bandwidth_gbs": "float",
                "peak_flops": "float",
                "num_cpus": "int",
            },
        },
    },
    # v3 新增：vendor 黑盒参数化换算档（影响 Engine 内计时）。未设置的
    # 键由生产端登记 -1.0 哨兵（非合法档位，仅表示「按编译点固定黑盒」）。
    "vendor_phase_timing": {
        "frequency_mhz": "float",
        "ddr_bandwidth_gbs": "float",
    },
}

# 周期表与区域系数的正式必需键（round20 问题2）：conf/画像登记的
# pim_trace_cycle_costs 键全集与 ZONE_FACTORS 三区间。身份的周期表至少
# 覆盖正式键集（超集合法）——空表或缺键的身份无从钉住生效单价，双侧
# 同缺不再是「已经核对且相等」。
RUN_IDENTITY_CYCLE_COST_KEYS = frozenset((
    "LOAD", "STORE", "MAC", "MUL", "REDUCE", "LUT", "QUANT", "GELU",
    "SILU", "RSQRT", "CONTEXT_MAC", "SCORE_MAC", "SCORE_TILE",
    "CONTEXT_TILE", "CONTEXT_SETUP", "SOFTMAX_SETUP", "GELU_SETUP",
    "SILU_SETUP", "RMSNORM_SETUP", "ROPE", "GATHER", "TRANSPOSE",
    "RESHAPE", "CONCAT", "SPLIT", "MASK", "LOADN", "STOREN",
    "LOADN_PER_BYTE", "STOREN_PER_BYTE", "LOOP_BEGIN",
    "LOOP_BEGIN_INDIRECT", "LOOP_BEGIN_INDIRECT_LONG", "LOOP_END",
    "SYNC"))
RUN_IDENTITY_ZONE_KEYS = frozenset(("weight", "kv", "activation"))
_RUN_IDENTITY_REQUIRED_DICT_KEYS = {
    ("cost_model_timing", "cost_model", "cycle_costs"):
        RUN_IDENTITY_CYCLE_COST_KEYS,
    ("cost_model_timing", "cost_model", "zone_cycle_factors"):
        RUN_IDENTITY_ZONE_KEYS,
}

# 逐请求数组（round20 问题2）：长度须与 request_count 一致、元素类型须
# 正确——数组与实际请求数脱钩的身份不可核验。
_RUN_IDENTITY_REQUEST_ARRAYS = {
    "input_lengths": "int",
    "query_lengths": "int",
    "initial_kv_lengths": "int",
    "output_lengths": "int",
    "decode_steps": "int",
    "prefill_flags": "bool",
}

# 生产端允许登记为 None 的不可解析项（round17 语义：请求边界在轨迹无法
# 唯一确定形状时为 None、并发上限随之缺失）。登记边界容忍这些缺省，
# 对照端仍按不可核验拒比——双侧同 None 不构成「已经核对且相等」。
RUN_IDENTITY_NONE_ALLOWED = frozenset({
    ("request_boundary",),
    ("timing_boundary", "effective_max_inflight_requests"),
})


def _identity_leaf_error(value: Any, spec: str, dotted: str) -> Optional[str]:
    """必需字段树的叶子语义：类型正确（布尔与整数严格区分）、数值有限、
    字符串与列表/字典内容非空。"""
    if spec == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            return f"{dotted} 须为整数（实际 {value!r}）"
    elif spec == "float":
        if (isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)):
            return f"{dotted} 须为有限数值（实际 {value!r}）"
    elif spec == "bool":
        if not isinstance(value, bool):
            return f"{dotted} 须为布尔（实际 {value!r}）"
    elif spec == "str":
        if not isinstance(value, str) or not value:
            return f"{dotted} 须为非空字符串（实际 {value!r}）"
    elif spec == "list":
        if not isinstance(value, list):
            return f"{dotted} 须为列表（实际 {value!r}）"
        if not value:
            return f"{dotted} 须为非空列表"
    elif spec == "dict":
        if not isinstance(value, dict):
            return f"{dotted} 须为 JSON 对象（实际 {value!r}）"
        if not value:
            return f"{dotted} 须为非空对象"
    return None


def run_identity_schema_errors(block: Any,
                               *, strict_none: bool = False) -> list:
    """核验有效运行身份块是否满足当前世代 schema 必需字段树（round20 起
    为语义 schema：类型、有限性、容器内容与逐请求数组长度共同执行）。

    返回不合格路径的字符串列表（空列表即通过）：缺失、非文档化缺省的
    None、叶类型/内容非法、必需容器缺正式键、逐请求数组与请求数不一致，
    或 schema_version 不是整数常量 RUN_IDENTITY_SCHEMA_VERSION（此时
    整体世代不可核验，只返回一条）。strict_none=True 时文档化缺省的
    None 也判不可核验，供对照端消费；False 供登记端（生产端允许登记
    不可解析项）。
    """
    if not isinstance(block, dict):
        return ["effective_run_identity 须为 JSON 对象"]
    version = block.get("schema_version")
    if (isinstance(version, bool) or not isinstance(version, int)
            or version != RUN_IDENTITY_SCHEMA_VERSION):
        return [f"schema_version 须为 {RUN_IDENTITY_SCHEMA_VERSION} 的整数"
                f"（实际 {version!r}），身份块世代不可核验"]
    errors: list = []

    def walk(prefix: tuple, node: Any, tree: Dict[str, Any]) -> None:
        for key, spec in tree.items():
            if key == "schema_version":
                continue
            path = prefix + (key,)
            dotted = ".".join(path)
            if key not in node:
                errors.append(f"{dotted} 缺失")
                continue
            value = node[key]
            if value is None:
                if strict_none or path not in RUN_IDENTITY_NONE_ALLOWED:
                    errors.append(f"{dotted} 为不可核验空值")
                continue
            if isinstance(spec, dict):
                if not isinstance(value, dict):
                    errors.append(f"{dotted} 须为 JSON 对象（实际 {value!r}）")
                else:
                    walk(path, value, spec)
                continue
            error = _identity_leaf_error(value, spec, dotted)
            if error:
                errors.append(error)
                continue
            required = _RUN_IDENTITY_REQUIRED_DICT_KEYS.get(path)
            if required is None:
                continue
            missing = required - set(value)
            if missing:
                errors.append(f"{dotted} 缺正式必需键 {sorted(missing)}")
            for name, item in value.items():
                item_error = _identity_leaf_error(
                    item, "float", f"{dotted}.{name}")
                if item_error:
                    errors.append(item_error)

    walk((), block, RUN_IDENTITY_REQUIRED_TREE)
    boundary = block.get("request_boundary")
    if isinstance(boundary, dict):
        count = boundary.get("request_count")
        if not (isinstance(count, bool) or not isinstance(count, int)):
            for field, spec in _RUN_IDENTITY_REQUEST_ARRAYS.items():
                values = boundary.get(field)
                if not isinstance(values, list):
                    continue  # 缺失/形态已由树核验报告
                if len(values) != count:
                    errors.append(
                        f"request_boundary.{field} 长度 {len(values)} 与 "
                        f"request_count {count} 不一致")
                if any(_identity_leaf_error(item, spec, field)
                       for item in values):
                    kind = "布尔" if spec == "bool" else "整数"
                    errors.append(
                        f"request_boundary.{field} 的元素须为{kind}")
    return errors


def _results_fail(message: str) -> ValueError:
    return ValueError(f"phase 结果包{message}")


def verify_phase_results_contract(summary: Dict[str, Any],
                                  manifest: Dict[str, Any],
                                  expected_vendor_sha256: Optional[str] = None,
                                  ) -> None:
    """phase 结果包的共享验收契约：主流程仿真后与对照报告生成前共用。

    summary 自报 cost_source 不能替代实际消费台账（round13 问题4）；
    configured 须严格为真，台账与输入登记须携带一致的非空 path 与 64 位
    摘要，执行图落值须为正整数，两处 gaps 须存在且为空（round15 问题2/4：
    对照入口曾只看 summary 标签，台账 path 缺失/改指他源与布尔假值计数
    均可绕过末端验收）。expected_vendor_sha256 是调用方手里那份 sidecar
    的内容摘要（round17 问题1）：给出时必须与结果包实际消费的摘要同源
    ——结果包迁移后路径可变而内容不变时按摘要接受，摘要不同源即说明
    报告/主流程拿到的不是本次结果消费的那一份。round19 问题2：携带
    当前世代有效运行身份的结果包必须通过必需字段树核验——部分身份
    在主流程验收与公开对照两端同样拒绝；无身份或旧世代身份的历史结果
    不在此拦截，由对照端判不可核验。round20 问题1：已登记的共有负载输入
    （request_trace/model_ir/placement_sidecar）身份形态由同一判据核验
    （缺失仍按数据缺口，由对照端处理）。不满足即抛 ValueError，调用方
    转为各自的失败出口。
    """
    if summary.get("cost_source") != "vendor_phase":
        raise _results_fail(
            f"未声明 cost_source=vendor_phase（实际 "
            f"{summary.get('cost_source')!r}）——vendor phase 通道没有生效。")
    if not isinstance(manifest, dict):
        raise _results_fail("的 run_manifest 顶层必须是 JSON 对象。")
    identity = manifest.get("effective_run_identity")
    if (isinstance(identity, dict)
            and identity.get("schema_version") == RUN_IDENTITY_SCHEMA_VERSION):
        identity_errors = run_identity_schema_errors(identity)
        if identity_errors:
            raise _results_fail(
                "的有效运行身份不满足 schema 第 "
                f"{RUN_IDENTITY_SCHEMA_VERSION} 世代必需字段树："
                + "；".join(identity_errors) + "。")
    workload_errors = workload_input_identity_errors(
        manifest.get("inputs"))
    if workload_errors:
        raise _results_fail(
            "的" + "；".join(workload_errors) + "——负载身份不可核验。")
    consumption = manifest.get("vendor_phase_consumption") or {}
    if consumption.get("configured") is not True:
        raise _results_fail(
            "没有 configured 的 vendor phase 消费台账"
            "（vendor_phase_consumption.configured 缺失或不为真）。")
    ledger_path = consumption.get("path")
    if not (isinstance(ledger_path, str) and ledger_path):
        raise _results_fail(
            "vendor phase 消费台账缺 path（或不是非空字符串）：台账来源"
            "不可追溯。")
    entry = (manifest.get("inputs") or {}).get("vendor_phase")
    if not (isinstance(entry, dict) and isinstance(entry.get("path"), str)
            and entry.get("path")):
        raise _results_fail(
            "run_manifest.inputs 缺 vendor_phase 输入登记（非空 path+"
            "sha256），台账来源不可追溯。")
    if entry.get("path") != ledger_path:
        raise _results_fail(
            f"消费台账与输入登记的 vendor_phase path 不一致（台账 "
            f"{ledger_path!r} vs 输入 {entry.get('path')!r}）：两侧必须"
            "指向同一来源。")
    entry_sha = entry.get("sha256")
    if not (isinstance(entry_sha, str)
            and _RESULTS_SHA256.fullmatch(entry_sha)):
        raise _results_fail(
            "run_manifest.inputs.vendor_phase 的 sha256 摘要形态非法（须 "
            f"64 位十六进制，实际 {str(entry_sha)[:16]!r}）：来源身份"
            "不可核验。")
    ledger_sha = consumption.get("sha256")
    if not (isinstance(ledger_sha, str)
            and _RESULTS_SHA256.fullmatch(ledger_sha)):
        raise _results_fail(
            "vendor phase 消费台账缺 sha256 或摘要形态非法（须 64 位十六"
            f"进制，实际 {str(ledger_sha)[:16]!r}）：台账与输入登记的"
            "同源性不可核验，缺失不等同于已核对一致。")
    if ledger_sha != entry_sha:
        raise _results_fail(
            "run_manifest.inputs.vendor_phase 与消费台账的 sha256 不同源"
            f"（输入 {entry_sha[:12]}… vs 台账 {ledger_sha[:12]}…）。")
    if expected_vendor_sha256 is not None:
        if not (isinstance(expected_vendor_sha256, str)
                and _RESULTS_SHA256.fullmatch(expected_vendor_sha256)):
            raise _results_fail(
                "调用方预期 sidecar 摘要形态非法（须 64 位十六进制，实际 "
                f"{str(expected_vendor_sha256)[:16]!r}）：预期身份本身不可"
                "核验。")
        if expected_vendor_sha256 != entry_sha:
            raise _results_fail(
                "消费的 vendor phase sidecar 与调用方预期不同源（结果包 "
                f"{entry_sha[:12]}… vs 预期 "
                f"{expected_vendor_sha256[:12]}…）：拿到的这份不是本次"
                "结果实际消费的内容。")
    execution = consumption.get("execution_graph") or {}
    vendor_fields = execution.get("vendor_fields")
    if vendor_fields is None:
        vendor_fields = (consumption.get("applied_fields") or {}).get(
            "vendor_phase_cycles")
    if (isinstance(vendor_fields, bool)
            or not isinstance(vendor_fields, int) or vendor_fields <= 0):
        raise _results_fail(
            "vendor phase 执行图台账落值非法（execution_graph."
            f"vendor_fields 须为正整数，实际 {vendor_fields!r}）——vendor "
            "通道没有真正生效。")
    gaps = consumption.get("gaps")
    if not isinstance(gaps, list):
        raise _results_fail(
            "vendor phase 消费台账缺 gaps 列表（或不是列表）：缺失不等同"
            "于「已核对且为空」，映射覆盖不可验收。")
    coverage = consumption.get("coverage")
    coverage_gaps = coverage.get("gaps") if isinstance(coverage, dict) \
        else None
    if (isinstance(coverage_gaps, bool)
            or not isinstance(coverage, dict)
            or not isinstance(coverage_gaps, int)):
        raise _results_fail(
            "vendor phase 消费台账缺 coverage.gaps 计数（或不是非布尔"
            "整数）：分区缺口的核对结果缺失，映射覆盖不可验收。")
    if gaps or coverage_gaps:
        raise _results_fail(
            f"vendor phase 台账 coverage.gaps 非空（gaps {len(gaps)} 条、"
            f"coverage.gaps={coverage_gaps}）：映射没有对全部可映射算子"
            "生效。")
    price_source = consumption.get("price_source")
    counts = price_source.values() if isinstance(price_source, dict) else ()
    model_operators = coverage.get("model_operators")
    if (not isinstance(price_source, dict)
            or set(price_source) != set(PRICE_SOURCES)
            or any(isinstance(c, bool) or not isinstance(c, int) or c < 0
                   for c in counts)
            or isinstance(model_operators, bool)
            or not isinstance(model_operators, int)
            or sum(counts) != model_operators):
        raise _results_fail(
            "vendor phase 消费台账的 price_source 不闭合（四类来源计数须为"
            f"非负整数且之和等于 coverage.model_operators={model_operators!r}，"
            f"实际 {price_source!r}）：存在没有计价来源的算子。")


def _validate_contract() -> None:
    """导入期自检：枚举与 dataclass 序列化往返必须自洽——契约错了就不该能 import 成功。"""
    for name, values in (("STAGES", STAGES), ("JOINS", JOINS),
                         ("ENGINE_SPECS", ENGINE_SPECS)):
        if not values or len(set(values)) != len(values):
            raise ValueError(f"vendor_phase 契约的 {name} 枚举为空或含重复项")
    entry = VendorPhaseEntry(
        layer_name="s", task_index=0, node_id=0, op_type="t",
        stage=STAGES[0], engine_cycles=2.0, compute_cycles=1.0,
        dma_cycles=1.0, memory_bytes=1, input_bytes=1, output_bytes=0,
        weights_bytes=None, missing_fields=("weights_bytes",),
    )
    if VendorPhaseEntry(**asdict(entry)) != entry:
        raise ValueError("VendorPhaseEntry 字段与序列化往返不一致")


_validate_contract()
