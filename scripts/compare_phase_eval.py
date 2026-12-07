#!/usr/bin/env python3
"""三方对照评估报告（设计 4.6，需求 R6）。

同一 workload 下对比 pimmlir 估算（旧链路）/ phase 级 genesim 评估（新链路）
/ CEVA 实测，产出逐项误差分布（P50/P90）、top-N 清单与厂商咨询清单。

对照口径在本任务内固定（需求 §五.4），报告逐项标注：
- 端到端块延时：旧/新链路 total_time_s 与 PIM 聚合服务时间；CEVA 实测基准
  取 CycleEstimation.csv 的 makespan（max End Cycle）与 M1 块级总量换算
  （×32 张同构 decode 块 ÷ frequency）。
- 逐原始算子：新链路 vendor 黑盒值 vs pimmlir 搬运字节 roofline 下界
  （算子级 measurements 的 mram_traffic_bytes ÷ M1 configuration 的
  "bytes per cycle from DDR"）。旧链路不持久化逐算子 trace 估算，该对照
  在数据缺口一节显式声明，不编造数字。
- 档位：双档 sidecar 的守恒与逐算子对照按 --stage 档分别算，--m1 必须
  与该档 provenance 登记的 profile 同源（sha256 核对）；vendor 列给
  原始 GS 值与设备校正值（×vendor_device_factors）两组。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts.vendor_phase import (
    WORKLOAD_INPUT_KEYS,
    run_identity_schema_errors,
    verify_phase_results_contract,
    workload_input_identity_errors,
)


def _load_results(results_dir: Path) -> Dict[str, Any]:
    """读一个 results 目录的 summary / pu_metrics / run_manifest。"""
    summary = json.loads((results_dir / "summary.json").read_text())
    pu_metrics = {}
    pu_path = results_dir / "pu_metrics.json"
    if pu_path.is_file():
        pu_metrics = json.loads(pu_path.read_text())
    manifest = {}
    manifest_path = results_dir / "run_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
    return {"summary": summary, "pu_metrics": pu_metrics,
            "manifest": manifest}


def _pim_aggregate(pu_metrics: Dict[str, Any]) -> Tuple[float, float]:
    """PIM 聚合服务时间：所有 PIM_TENSOR PU 的 busy/idle 口径求和。

    pu_metrics 只按 PU 聚合 busy/idle（不拆 compute/memory），因此这里
    返回 (busy_time_s 聚合, active_window_time_s 聚合)。
    """
    busy = 0.0
    window = 0.0
    for label, metrics in pu_metrics.items():
        if not str(label).startswith("PIM_TENSOR:"):
            continue
        busy += float(metrics.get("busy_time_s", 0.0))
        window += float(metrics.get("active_window_time_s", 0.0))
    return busy, window


def _ceva_makespan_cycles(csv_path: Path) -> Optional[int]:
    """CycleEstimation.csv 的设备级 makespan：max(End Cycle)。"""
    if csv_path is None or not csv_path.is_file():
        return None
    header = None
    end_index = None
    makespan = 0
    with open(csv_path) as handle:
        for line in handle:
            parts = line.strip().split(",")
            if header is None:
                header = parts
                end_index = header.index("End Cycle")
                continue
            if len(parts) > end_index and parts[end_index].isdigit():
                makespan = max(makespan, int(parts[end_index]))
    return makespan or None


def _percentile(values: List[float], q: float) -> float:
    """线性插值分位数；空序列返回 0。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    fraction = position - low
    return ordered[low] * (1 - fraction) + ordered[high] * fraction


def _roofline_per_op(sidecar: Dict[str, Any], oplevel: Dict[str, Any],
                     ddr_bytes_per_cycle: float, stage: str,
                     device_factor: Optional[float],
                     ) -> tuple[List[Dict[str, Any]], int]:
    """逐原始算子对照行：vendor 黑盒值 vs pimmlir 搬运字节 roofline 下界。

    所有数据源由同一个 stage 上下文驱动（round05 问题6）：roofline 读
    measurements[stage] 的 mram_traffic_bytes（分片口径）÷ M1 的 DDR 每
    周期字节，缺该档测量的算子计入缺口数、不进对照行——禁止退回 decode
    档取数。与 vendor 整层黑盒值存在并行几何口径差，报告按指示性对照
    标注，不作为精确误差承诺。vendor 同时给原始 GS 值与设备校正值
    （端到端生效值 = 原始 × device_factor）。
    """
    rows: List[Dict[str, Any]] = []
    missing = 0
    for raw_op_id, entry in sidecar.get("operators", {}).items():
        stages = entry.get("stages") or {}
        agg = stages.get(stage)
        if agg is None:
            continue
        measurement = ((oplevel.get("operators") or {}).get(raw_op_id)
                       or {}).get("measurements", {}).get(stage)
        if not measurement or not measurement.get("mram_traffic_bytes"):
            missing += 1
            continue
        roofline_cycles = (float(measurement["mram_traffic_bytes"])
                           / ddr_bytes_per_cycle)
        vendor_cycles = float(agg["engine_cycles"])
        relative = ((vendor_cycles - roofline_cycles) / roofline_cycles
                    if roofline_cycles else 0.0)
        rows.append({
            "op_id": raw_op_id,
            "op_type": entry.get("op_type"),
            "gml_label": entry.get("gml_label"),
            "vendor_cycles": vendor_cycles,
            "vendor_effective_cycles": (
                vendor_cycles * device_factor
                if device_factor is not None else None),
            "roofline_cycles": roofline_cycles,
            "relative_error": relative,
        })
    rows.sort(key=lambda row: -abs(row["relative_error"]))
    return rows, missing


def _stage_m1_binding(sidecar: Dict[str, Any], stage: str) -> dict:
    """档位证据的严格解析入口（round13 问题1）。

    当前格式（staged_profiles 非空）必须唯一解析出目标档的
    profile_json.path/sha256：缺档、重复档、缺摘要在报告生成前非零
    退出——缺该档 M1 证据的输入不是可对照实验；仅无逐档表的历史单档
    走顶层 provenance 回退（同样必须绑定 path+sha256）。
    """
    provenance = sidecar.get("provenance") or {}
    staged = provenance.get("staged_profiles") or []
    if staged:
        matched = [item for item in staged
                   if isinstance(item, dict) and item.get("stage") == stage]
        if not matched:
            registered = [item.get("stage") for item in staged]
            raise RuntimeError(
                f"sidecar 的 staged_profiles 只登记 {registered}，没有 "
                f"{stage} 档——缺该档 M1 证据，不可对照；请补该档同源"
                "编译或改 --stage。")
        if len(matched) > 1:
            raise RuntimeError(
                f"sidecar 的 staged_profiles 重复登记 {stage} 档，档位"
                "证据不唯一，不可对照。")
        binding = matched[0].get("profile_json") or {}
    else:
        binding = provenance.get("profile_json") or {}
    if not (binding.get("path") and binding.get("sha256")):
        raise RuntimeError(
            f"sidecar 的 {stage} 档 profile_json 缺 path/sha256，M1 同源"
            "性不可核验，不可对照。")
    return binding


def _verify_m1_matches_stage(sidecar: Dict[str, Any], m1_path: Path,
                             m1_sha256: str, stage: str) -> None:
    """--m1 必须就是 sidecar 该档 provenance 登记的那份 profile。

    双档 sidecar 的守恒/对照按档分别算：拿另一档的 M1 对照会把量级差
    10× 的两份东西混在一起（评审 round03 问题 8）。绑定解析（含缺档/
    重复档/缺摘要拒绝）与摘要比对都在报告生成前完成。
    """
    binding = _stage_m1_binding(sidecar, stage)
    if binding["sha256"] != m1_sha256:
        raise RuntimeError(
            f"--m1 与 sidecar 的 {stage} 档不同源：sidecar 登记 "
            f"{binding.get('path')}（sha256 {binding['sha256'][:12]}…），"
            f"实际给的 {m1_path}（sha256 {m1_sha256[:12]}…）。请换该档"
            "对应的 M1 或改 --stage。")


def _verify_old_chain_role(old: Dict[str, Any]) -> None:
    """旧侧角色门禁（round17 问题1，round18 问题1 补清单证据）。

    只允许无 cost_source 或 pimmlir 的 summary；且清单必须证明本次结果
    未配置、未消费 vendor phase——复制 vendor 结果再删 summary 标签不能
    冒充旧链路（inputs.vendor_phase 登记或 configured 台账都是 vendor
    参与的痕迹）。round01 修复前历史快照的空 configured:false 键不算消费。
    """
    role = old.get("summary", {}).get("cost_source")
    if role not in (None, "pimmlir"):
        raise RuntimeError(
            f"旧链路结果的 cost_source={role!r}（只允许缺省或 pimmlir）："
            "vendor phase 结果不能充当 pimmlir 估算列，请换成旧链路"
            "结果目录。")
    manifest = old.get("manifest") or {}
    if "vendor_phase" in (manifest.get("inputs") or {}):
        raise RuntimeError(
            "旧链路结果的清单登记了 inputs.vendor_phase：该结果消费过 "
            "vendor phase sidecar，是 vendor 结果冒充的旧侧，请换成真正"
            "的 pimmlir 旧链路结果目录。")
    consumption = manifest.get("vendor_phase_consumption")
    if isinstance(consumption, dict) and consumption.get("configured") is True:
        raise RuntimeError(
            "旧链路结果的清单携带 configured 的 vendor phase 消费台账："
            "vendor 结果删掉 summary 标签不能冒充 pimmlir 估算列。")


def _upstream_ir_digest(results: Dict[str, Any]) -> Optional[str]:
    """结果清单登记的上游基座 IR 内容摘要（round18 问题1）。

    oplevel 扩展产生于精化前的基座 IR，两侧清单的 model_ir 是精化后
    pimir，其源模型身份由生产端从精化身份清单登记为
    upstream_ir_sha256。未登记（历史格式）返回 None；登记了但形态非法
    直接抛——生产端身份本身不可信时不能当作可核验。
    """
    entry = ((results.get("manifest") or {}).get("inputs")
             or {}).get("model_ir")
    if not isinstance(entry, dict) or "upstream_ir_sha256" not in entry:
        return None
    digest = entry.get("upstream_ir_sha256")
    if not (isinstance(digest, str) and len(digest) == 64
            and all(ch in "0123456789abcdefABCDEF" for ch in digest)):
        raise RuntimeError(
            f"清单 model_ir.upstream_ir_sha256 形态非法（须 64 位十六进制，"
            f"实际 {str(digest)[:16]!r}）：上游内容身份不可核验。")
    return digest


def _verify_oplevel_source(old: Dict[str, Any], new: Dict[str, Any],
                           oplevel: Dict[str, Any]) -> bool:
    """oplevel 源模型与对照包的对端内容绑定（round18 问题1，round19 收紧）。

    oplevel 自报一个合法形态的摘要不构成同源：必须与两侧清单登记的上游
    基座 IR 摘要一致（路径迁移、内容不变按摘要接受；同类型异源拒绝）。
    两侧登记互相矛盾或与 oplevel 摘要失配直接抛；只有两侧都登记且与
    oplevel 一致才返回 True（round19 问题1：单侧可核验不证明另一侧的
    源模型身份，缺登记的一侧把逐算子数值暴露给异源测量）。任一侧缺失
    返回 False——调用方只列数据缺口，不放行逐算子数值对照。
    """
    old_upstream = _upstream_ir_digest(old)
    new_upstream = _upstream_ir_digest(new)
    if old_upstream is not None and new_upstream is not None \
            and old_upstream != new_upstream:
        raise RuntimeError(
            "两侧结果清单登记的上游基座 IR 摘要不一致"
            f"（旧 {old_upstream[:12]}… vs 新 {new_upstream[:12]}…）："
            "对照包自身不同源。")
    digest = oplevel.get("source_ir_sha256")
    if digest is None:
        return False
    for side, upstream in (("旧", old_upstream), ("新", new_upstream)):
        if upstream is not None and digest != upstream:
            raise RuntimeError(
                f"--oplevel 与{side}侧结果不同源（oplevel 源模型 "
                f"{digest[:12]}… vs 清单上游 {upstream[:12]}…）：同类型"
                "不同来源的测量不能进入本对照的逐算子数字，请换同源 "
                "oplevel 或重导。")
    return old_upstream is not None and new_upstream is not None


def _verify_oplevel_binding(oplevel: Dict[str, Any],
                            sidecar: Dict[str, Any]) -> None:
    """oplevel 与对照包的跨产物绑定（round17 问题1）。

    --oplevel 必须是 oplevel 层级的测量（IR 层级角色）；与 sidecar 共有
    的 op_id 逐个核对 op_type——类型失配说明两侧不是同一算子，按编号
    盲取会把别的算子的搬运字节配给 vendor 黑盒值。源模型身份按内容摘要
    （source_ir_sha256）核形态：路径字符串不是身份，结果包迁移后路径
    可变而内容不变应被接受。
    """
    if oplevel.get("ir_level") != "oplevel":
        raise RuntimeError(
            f"--oplevel 的 ir_level={oplevel.get('ir_level')!r}（须为 "
            "'oplevel'）：ttir/pimir 层级的扩展不是本对照的旧链路算子级"
            "测量。")
    digest = oplevel.get("source_ir_sha256")
    if digest is not None and not (isinstance(digest, str)
                                   and len(digest) == 64
                                   and all(ch in "0123456789abcdefABCDEF"
                                           for ch in digest)):
        raise RuntimeError(
            f"--oplevel 的 source_ir_sha256 形态非法（须 64 位十六进制，"
            f"实际 {str(digest)[:16]!r}）：源模型内容身份不可核验。")
    sidecar_operators = sidecar.get("operators") or {}
    oplevel_operators = oplevel.get("operators") or {}
    for op_id, entry in sidecar_operators.items():
        other = oplevel_operators.get(op_id)
        if other is None:
            continue
        if other.get("op_type") != entry.get("op_type"):
            raise RuntimeError(
                f"op{op_id} 在 sidecar（{entry.get('op_type')!r}）与 "
                f"oplevel（{other.get('op_type')!r}）的类型不一致：两侧"
                "不是同一算子的测量，禁止按编号盲取对照。")


def _stage_phase_total(sidecar: Dict[str, Any], stage: str) -> float:
    """该档 vendor_phases 的 engine_cycles 总量（按条目 stage 归属）。"""
    return sum(
        float(entry["engine_cycles"])
        for entry in sidecar.get("vendor_phases", {}).values()
        if entry.get("stage") == stage)


def _stage_phase_count(sidecar: Dict[str, Any], stage: str) -> int:
    return sum(1 for entry in sidecar.get("vendor_phases", {}).values()
               if entry.get("stage") == stage)


def _trace_identity(results: Dict[str, Any]) -> Optional[str]:
    """结果目录消费的请求轨迹身份（run_manifest.inputs.request_trace）。"""
    entry = ((results.get("manifest") or {}).get("inputs") or {}).get(
        "request_trace")
    if isinstance(entry, dict) and entry.get("sha256"):
        return str(entry["sha256"])
    return None


# 可比身份的负载三键（round14 问题2）：请求轨迹判定工作负载，模型 IR 与
# 放置侧车决定同一数字的计算与切分口径。键集与登记形态判据复用主仓契约
# （round20 问题1：两侧同写非法同值不能再冒充同源）；新侧多登记的
# vendor_phase 输入是新链路固有差异，显式排除在身份之外。
_IDENTITY_INPUT_KEYS = WORKLOAD_INPUT_KEYS

# 负载三键之外的可比语义全部来自结果生产端写入的有效运行身份块
# （round17 问题2）：截取后的请求边界、完整设备×簇形状、生效计时调度
# 边界、跨簇路由与时钟/周期表/主机/链路——genesim 侧由
# _ceva_request_boundary/_effective_max_inflight_requests/既有 CEVA 计时
# 边界派生（已应用截断与默认归一），对照器只消费这一份规范化身份，
# 不再维护第二份手工字段白名单（round14→15→16 三轮漏检的根因）。
_IDENTITY_BLOCK_KEY = "effective_run_identity"
_BLOCK_LABEL = "有效运行身份（effective_run_identity）"


def _normalized_identity_block(block: Any) -> Optional[Dict[str, Any]]:
    """身份块的消费侧归一：链路数组排序（序列化顺序不是硬件语义）。

    生产端已写入规范化字段；这里只把 communication.links 这类数组按值
    排序，使合法的链路重排不误拒，其余字段原样参与逐项核对。
    """
    if not isinstance(block, dict):
        return None
    normalized = json.loads(json.dumps(block))
    links = ((normalized.get("communication") or {}).get("links")
             if isinstance(normalized.get("communication"), dict) else None)
    if isinstance(links, list):
        normalized["communication"]["links"] = sorted(
            links, key=lambda row: json.dumps(row, sort_keys=True,
                                              ensure_ascii=False))
    return normalized


def _result_identity(results: Dict[str, Any]) -> Dict[str, Any]:
    """一个结果目录的可比身份（round14 问题2 起，round17 问题2 重构）。

    身份 = 负载三键 sha256 + 结果生产端写入的有效运行身份块。任一项缺失
    记 None——缺身份与身份不一致同权，由 _comparability 统一判不可比。
    round20 问题1：已登记的负载摘要形态先过共享判据，非法身份（如两侧
    同写一个非法同值冒充同源）在报告生成前失败，不进入等值比较。
    """
    manifest = results.get("manifest") or {}
    inputs = manifest.get("inputs") or {}
    workload_errors = workload_input_identity_errors(inputs)
    if workload_errors:
        raise RuntimeError(
            "结果清单的负载身份登记非法：" + "；".join(workload_errors)
            + "——非法身份不得当作已核验的同源凭据，报告生成前失败。")
    identity: Dict[str, Any] = {}
    for key in _IDENTITY_INPUT_KEYS:
        entry = inputs.get(key)
        identity[key] = (str(entry.get("sha256"))
                         if isinstance(entry, dict) and entry.get("sha256")
                         else None)
    identity[_IDENTITY_BLOCK_KEY] = _normalized_identity_block(
        manifest.get(_IDENTITY_BLOCK_KEY))
    return identity


_IDENTITY_LABELS = {
    "request_trace": "请求轨迹（request_trace）",
    "model_ir": "模型 IR（model_ir）",
    "placement_sidecar": "放置侧车（placement_sidecar）",
    _IDENTITY_BLOCK_KEY: _BLOCK_LABEL,
}


def _identity_text(value: Any) -> str:
    """身份项的展示文本：摘要点前 12 位，身份块给截断的规范化 JSON。"""
    if value is None:
        return "（清单未登记）"
    if isinstance(value, str):
        return f"{value[:12]}…"
    rendered = json.dumps(value, sort_keys=True, ensure_ascii=False)
    return f"{rendered[:160]}…" if len(rendered) > 160 else rendered


_IDENTITY_DIFF_SENTINEL = object()


def _identity_block_diffs(path: str, old_value: Any,
                          new_value: Any) -> List[Tuple[str, Any, Any]]:
    """递归展开身份块的逐字段差异：(字段路径, 旧值, 新值)。"""
    if isinstance(old_value, dict) and isinstance(new_value, dict):
        diffs: List[Tuple[str, Any, Any]] = []
        for key in sorted(set(old_value) | set(new_value)):
            diffs += _identity_block_diffs(
                f"{path}.{key}",
                old_value.get(key, _IDENTITY_DIFF_SENTINEL),
                new_value.get(key, _IDENTITY_DIFF_SENTINEL))
        return diffs
    if old_value != new_value:
        return [(path, old_value, new_value)]
    return []


def _field_text(value: Any) -> str:
    if value is _IDENTITY_DIFF_SENTINEL:
        return "（未登记）"
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _comparability(old: Dict[str, Any],
                   new: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """统一可比判定（round14 问题2起，round17 问题2 收口）：身份逐项核对。

    只核轨迹会把换模型/换放置/换硬件条件的数字误写成同一实验的新旧链路
    差异；只核部分计时字段会漏掉请求截取、机器形状、调度边界与路由的
    失配（round16/17 反例）。round19 问题2：身份块先过当前世代 schema
    必需字段树核验——任一必需路径在任一侧缺失、为空或世代不符都判不可核验
    （双侧同缺不构成「已经核对且相等」），再做递归差异比较。缺口显式
    列出，不静默跳过。
    """
    old_id = _result_identity(old)
    new_id = _result_identity(new)
    issues: List[str] = []
    for key in (*_IDENTITY_INPUT_KEYS, _IDENTITY_BLOCK_KEY):
        old_value, new_value = old_id[key], new_id[key]
        if old_value is None or new_value is None:
            missing = "两侧" if (old_value is None
                                 and new_value is None) else (
                "旧链路" if old_value is None else "新链路")
            issues.append(f"- {_IDENTITY_LABELS[key]}身份缺失：{missing}"
                          f"清单未登记（旧 {_identity_text(old_value)}、"
                          f"新 {_identity_text(new_value)}），不可核验。")
        elif key == _IDENTITY_BLOCK_KEY:
            # 必需字段树先于差异比较（round19 问题2）。
            old_errors = run_identity_schema_errors(old_value,
                                                    strict_none=True)
            new_errors = run_identity_schema_errors(new_value,
                                                    strict_none=True)
            for error in dict.fromkeys(old_errors + new_errors):
                issues.append(f"- {_IDENTITY_BLOCK_KEY} 身份不可核验："
                              f"{error}。")
            for path, old_field, new_field in _identity_block_diffs(
                    _IDENTITY_BLOCK_KEY, old_value, new_value):
                issues.append(f"- {path} 不一致：旧 {_field_text(old_field)}"
                              f" vs 新 {_field_text(new_field)}。")
        elif old_value != new_value:
            issues.append(f"- {_IDENTITY_LABELS[key]}不一致：旧 "
                          f"{_identity_text(old_value)} vs 新 "
                          f"{_identity_text(new_value)}。")
    return (not issues, issues)


def _build_report(old: Dict[str, Any], new: Dict[str, Any],
                  sidecar: Dict[str, Any], oplevel: Dict[str, Any],
                  m1: Dict[str, Any], cycle_csv: Optional[Path],
                  top_n: int, stage: str,
                  oplevel_source_verified: bool) -> str:
    """组装 markdown 报告；所有口径逐项标注（守恒与逐算子按 stage 档）。"""
    lines: List[str] = ["# 三方对照评估报告（pimmlir 估算 / phase 级 genesim / CEVA 实测）", ""]
    frequency_mhz = float(m1["configuration"]["frequency"])
    ddr_bytes_per_cycle = float(
        m1["configuration"]["L2"]["bytes per cycle from DDR"])
    consumption = (new.get("manifest") or {}).get(
        "vendor_phase_consumption") or {}
    device_factors = consumption.get("device_factors") or {}
    device_factor = device_factors.get(stage)

    old_summary = old["summary"]
    new_summary = new["summary"]
    old_total = float(old_summary["total_time_s"])
    new_total = float(new_summary["total_time_s"])
    old_compute, old_memory = _pim_aggregate(old["pu_metrics"])
    new_compute, new_memory = _pim_aggregate(new["pu_metrics"])

    lines += ["## 一、端到端对照", ""]
    # 统一可比身份（round04 问题7 起，round14 问题2 三键，round17 问题2
    # 收口为结果生产端的有效运行身份块）：端到端相对差只在两侧的请求
    # 轨迹、模型 IR、放置侧车 sha256 与有效运行身份（截取后的请求边界、
    # 完整设备×簇形状、计时调度边界、跨簇路由与时钟/周期表/主机/链路）
    # 逐项一致时成立；任一缺口或不一致都把 delta 变成两个实验的混算，
    # 报告禁止给出相对差列，并逐项列出缺口。
    comparable, issues = _comparability(old, new)
    old_trace = _trace_identity(old)
    new_trace = _trace_identity(new)
    if comparable:
        lines += [f"负载与运行域身份：两侧 request_trace/model_ir/"
                  f"placement_sidecar sha256 与有效运行身份（请求边界/"
                  f"机器形状/计时调度边界/路由/计时生效配置）一致"
                  f"（request_trace {old_trace[:12]}…）。", ""]
        lines += ["| 指标 | pimmlir 估算（旧链路） | phase 级 genesim（新链路） | 相对差 |",
                  "| --- | --- | --- | --- |"]
        lines += [
            f"| total_time_s | {old_total:.3f} | {new_total:.3f} | "
            f"{(new_total - old_total) / old_total:+.2%} |",
            f"| tokens/s | {old_summary.get('throughput_tokens_per_s', 0):.3f} | "
            f"{new_summary.get('throughput_tokens_per_s', 0):.3f} | - |",
            f"| PIM busy_time_s 聚合 | {old_compute:.3f} | {new_compute:.3f} | "
            f"{((new_compute - old_compute) / old_compute if old_compute else 0):+.2%} |",
            f"| PIM active_window_time_s 聚合 | {old_memory:.3f} | {new_memory:.3f} | "
            f"{((new_memory - old_memory) / old_memory if old_memory else 0):+.2%} |",
            "",
        ]
    else:
        lines += [
            "结果可比身份不一致或缺失，端到端相对差不可比（round04 问题7、"
            "round14 问题2、round17 问题2：跨负载/跨模型/跨放置/跨机器"
            "形状/跨调度边界/跨路由/跨计时条件的 delta 是两个实验的混算，"
            "本报告不给出）：",
            "",
            *issues,
            "",
            f"- 旧链路结果：request_trace sha256 "
            f"{old_trace[:12] if old_trace else '（清单未登记）'}…，"
            f"total_time_s = {old_total:.3f}、tokens/s = "
            f"{old_summary.get('throughput_tokens_per_s', 0):.3f}"
            f"（processed_tokens = "
            f"{old_summary.get('processed_tokens', '?')}）。",
            f"- 新链路结果：request_trace sha256 "
            f"{new_trace[:12] if new_trace else '（清单未登记）'}…，"
            f"total_time_s = {new_total:.3f}、tokens/s = "
            f"{new_summary.get('throughput_tokens_per_s', 0):.3f}"
            f"（processed_tokens = "
            f"{new_summary.get('processed_tokens', '?')}）。",
            "",
            "可比的两链路对照须用同一轨迹、同一 IR、同一放置与同一运行域"
            "各跑一次后再生成本报告；历史数字只作各域自身的过程记录。",
            "",
        ]
    lines += [f"端到端生效口径：vendor 落值乘设备对齐系数 {device_factors}"
              + (f"（本报告 {stage} 档 ×{device_factor}）" if device_factor
                 else "") + "；逐算子对照给原始 GS 值与设备校正值两组，"
              "与端到端口径可对齐。", ""]
    makespan = _ceva_makespan_cycles(cycle_csv) if cycle_csv else None
    lines += ["CEVA 实测基准（口径：设备仿真周期域，换算时钟 "
              f"{frequency_mhz:.0f} MHz，须与 genesim 的 750 MHz 产品口径区分）："]
    if makespan is not None:
        seconds = makespan / (frequency_mhz * 1e6)
        lines.append(f"- CycleEstimation.csv makespan = {makespan} cycles"
                     f"（≈ {seconds * 1e3:.3f} ms，一次完整设备仿真总时长，"
                     "覆盖的 workload 与 genesim 不一定一致，仅作量级参照）。")
    model_total = float(m1["model_total_processing_and_dma_cycles"])
    block_ms = model_total / (frequency_mhz * 1e6) * 1e3
    lines.append(f"- M1（{stage} 档）block_0 实测 PIM 总量 = "
                 f"{model_total:.0f} cycles"
                 f"（≈ {block_ms:.3f} ms/块；decode 段 32 块 ≈ "
                 f"{block_ms * 32:.3f} ms，含厂商内部并行，不与 "
                 "genesim 逐 DPU 调度直接相减）。")
    lines.append("")

    lines += ["## 二、逐原始算子对照", ""]
    if not oplevel_source_verified:
        # round18 问题1（round19 问题1 收紧为双侧登记）：oplevel 的源
        # 模型内容身份未与两侧结果清单同时绑定（缺 source_ir_sha256，
        # 或任一侧清单未登记 model_ir.upstream_ir_sha256 的历史格式）
        # ——同源性不可核验，逐算子数值对照按数据缺口处理，不默认放行。
        lines += [
            "数据缺口：oplevel 的源模型内容身份未与两侧结果清单绑定"
            "（source_ir_sha256 缺失，或任一侧清单未登记 model_ir."
            "upstream_ir_sha256），逐算子 roofline 数值对照与 P50/P90/top"
            " 误差统计停止——须用与本次结果同源的基座 IR 重导 oplevel"
            "（生产端随精化身份清单登记上游摘要），禁止按编号盲取异源"
            "测量的搬运字节。",
            "",
        ]
    else:
        rows, missing = _roofline_per_op(sidecar, oplevel,
                                         ddr_bytes_per_cycle,
                                         stage, device_factor)
        if not rows:
            # 全部算子都缺该档测量：列为数据缺口并停止误差统计（round05
            # 问题6），不退回 decode 档硬算。
            lines += [
                f"数据缺口：oplevel 算子级测量没有 {stage} 档的 "
                "mram_traffic_bytes（该档无一可对照算子），逐算子 roofline "
                "对照与 P50/P90/top 误差统计停止——须补该档同负载的旧链路"
                " oplevel 导出后再对照，禁止退回 decode 档字节硬算。",
                "",
            ]
        else:
            lines += [f"Top-{top_n} 误差清单与全量分布如下（按绝对相对误差降序，"
                      f"仅 {stage} 档）；",
                      "口径：vendor 黑盒值（sidecar，整层实测，原始 GS 值）vs "
                      "pimmlir 搬运字节 roofline 下界（算子级 measurements 的 "
                      f"{stage} 档 mram 字节 ÷ DDR {ddr_bytes_per_cycle:.0f} "
                      "B/cycle，分片口径）。两者并行几何不同（整层 vs 单 DPU "
                      "分片），本对照为指示性分布，不是误差承诺。", ""]
            errors = [abs(row["relative_error"]) for row in rows]
            lines += [f"- 可对照算子 {len(rows)} 个；绝对相对误差 P50 = "
                      f"{_percentile(errors, 0.5):.1%}，P90 = "
                      f"{_percentile(errors, 0.9):.1%}。", ""]
            if missing:
                lines += [f"- {missing} 个算子的 oplevel 测量缺 {stage} 档，"
                          "已从本节对照剔除（不退回 decode 档字节）。", ""]
            lines += [f"| 排名 | op_id | op_type | gml_label | vendor GS cycles | "
                       "vendor 设备校正 | roofline 下界 | 相对误差 |",
                       "| --- | --- | --- | --- | --- | --- | --- | --- |"]
            for rank, row in enumerate(rows[:top_n], start=1):
                effective = row["vendor_effective_cycles"]
                effective_text = (f"{effective:.0f}" if effective is not None
                                  else "-")
                lines.append(
                    f"| {rank} | op{row['op_id']} | {row['op_type']} | "
                    f"{row['gml_label']} | {row['vendor_cycles']:.0f} | "
                    f"{effective_text} | "
                    f"{row['roofline_cycles']:.0f} | {row['relative_error']:+.1%} |")
            lines.append("")

    lines += [f"## 三、sidecar 对厂商实测的守恒核对（{stage} 档）", ""]
    vendor_total_sidecar = _stage_phase_total(sidecar, stage)
    lines += [
        f"- Σ vendor_phases（{stage} 档 "
        f"{_stage_phase_count(sidecar, stage)} 层）engine_cycles = "
        f"{vendor_total_sidecar:.0f}；M1 model_total = {model_total:.0f}；"
        f"数据保真偏差 = "
        f"{(vendor_total_sidecar - model_total) / model_total:+.4%}。",
        "- 逐原始算子级守恒（Σ block_0 算子 = Σ 层，含 RoPE 分摊与 DQ 归属）"
        "由映射器保证并有单测钉住（tests/test_phase_mapping.py::"
        "TestStageTwoAlignment::test_cost_conservation 与真实三件套规模验证）。",
        "- 台账 coverage.gaps = "
        f"{len(sidecar.get('coverage', {}).get('gaps', []))} 条。",
        "",
    ]

    lines += ["## 四、数据缺口", ""]
    lines += [
        "- 旧链路（pimmlir 推算）不持久化逐算子 trace 估算，因此本报告没有"
        "「旧链路 vs 新链路」的逐算子对照；恢复该对照需要为旧链路增加评估"
        "专用的逐算子代价导出（不能改动旧链路既有产物），属后续立项。",
        "- 本报告的逐算子对照用 pimmlir 搬运字节 roofline 下界替代，口径为"
        "指示性（分片 vs 整层），不是旧链路 trace 估算。",
        "",
    ]

    lines += ["## 五、厂商咨询清单（按优先级）", ""]
    lines += [
        "1. 频率口径：M1 configuration.frequency=1250 与甲方产品口径 "
        "750 MHz（pim.clock_period_ns=1.3333）分别是什么时钟域？vendor "
        "phase 时延换算当前取 GS 输出 1250 MHz。",
        "2. DDR 访存服务口径：M1 的 bytes per cycle from DDR=162 是否为"
        "访存服务上界？是否随访问模式变化？",
        "3. 四类 dma 分项口径：layer_total_input/output/data/weights_dma_*"
        "分项互相重叠（实测 68/422 层四类和 > 总量），请提供互斥的分项定义。",
        "4. 顶层算子到 phase 层的映射关系文档（当前用 Layers_view 的命名"
        "规则重建，实测 422 层零歧义，但厂商正式文档可消除规则漂移风险）。",
        "5. 逐 phase 访存大小明细（当前从 layer_*_byte_count 取 input/output"
        "字节数，缺 aux/bias 与权重外部搬运的完整口径）。",
        "6. License 服务器地址两处并存：需求记录 27000@172.16.10.198，"
        "脚本实测 LM_LICENSE_FILE=27000@172.16.18.198，请确认。",
        "",
    ]
    return "\n".join(lines) + "\n"


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-results", required=True,
                        help="旧链路 results 目录（含 summary.json）")
    parser.add_argument("--new-results", required=True,
                        help="新链路 results 目录（含 summary.json）")
    parser.add_argument("--sidecar", required=True,
                        help="新链路 vendor phase sidecar")
    parser.add_argument("--oplevel", required=True,
                        help="旧链路算子级 extensions（mram 字节测量）")
    parser.add_argument("--m1", required=True,
                        help="厂商 profile JSON（M1，configuration/模型总量；"
                             "必须是 --stage 档同源的那一份）")
    parser.add_argument("--cycle-csv", default=None,
                        help="CycleEstimation.csv（可选，设备级 makespan）")
    parser.add_argument("--out", required=True, help="报告输出路径")
    parser.add_argument("--top-n", type=int, default=10,
                        help="top-N 误差清单条数（默认 10）")
    parser.add_argument("--stage", choices=("decode", "prefill"),
                        default="decode",
                        help="对照档位：守恒与逐算子对照只算该档（默认 decode）")
    args = parser.parse_args(argv)
    try:
        old = _load_results(Path(args.old_results))
        new = _load_results(Path(args.new_results))
        sidecar_path = Path(args.sidecar)
        sidecar_bytes = sidecar_path.read_bytes()
        sidecar = json.loads(sidecar_bytes)
        oplevel = json.loads(Path(args.oplevel).read_text())
        m1_path = Path(args.m1)
        m1 = json.loads(m1_path.read_text())
        for label, data in (("old-results", old), ("new-results", new)):
            if "summary" not in data:
                raise RuntimeError(f"{label} 缺少 summary.json")
        # 对照包跨产物验收（round17 问题1，round18 问题1 收口为五成员
        # 包级契约）：旧侧角色（summary+清单 vendor 痕迹）、新侧结果包、
        # 命令行 sidecar、oplevel（层级/类型/源内容对端绑定）与 M1 必须
        # 互相绑定，孤立自洽或局部自报的清单不能出报告。
        _verify_old_chain_role(old)
        # 新侧先过共享结果包验收（与主流程仿真后同一判据），并把命令行
        # sidecar 的内容摘要传入——台账登记的必须是实际拿到的这一份。
        verify_phase_results_contract(
            new["summary"], new["manifest"],
            expected_vendor_sha256=hashlib.sha256(
                sidecar_bytes).hexdigest())
        _verify_oplevel_binding(oplevel, sidecar)
        oplevel_source_verified = _verify_oplevel_source(old, new, oplevel)
        _verify_m1_matches_stage(
            sidecar, m1_path,
            hashlib.sha256(m1_path.read_bytes()).hexdigest(), args.stage)
        report = _build_report(old, new, sidecar, oplevel, m1,
                               Path(args.cycle_csv) if args.cycle_csv
                               else None, args.top_n, args.stage,
                               oplevel_source_verified)
    except (OSError, ValueError, KeyError, RuntimeError,
            json.JSONDecodeError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1
    Path(args.out).write_text(report)
    print(f"对照报告已写出：{args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
