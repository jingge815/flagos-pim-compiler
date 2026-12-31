#!/usr/bin/env python3
"""收割 phase 域矩阵结果：从所选模型根目录的 baseline/sweep-* 与各泳道产物提取指标并生成对比表。

每个泳道按 best.json/sweep.jsonl 记录声明的身份选中 attempt（复用聚合器
_selected_attempt，多 attempt 未声明即报不可判定），取其 results/summary.json，
与基线逐指标求差，输出 Markdown 表（stdout 或 -o 文件）。供 techdoc
报告的数据节直接引用。策略泳道按根目录里实际有的目录发现，不维护名单。

用法：
    python scripts/harvest_phase_results.py [-o 文件] [--root 结果根目录]

缺省根目录是 Llama2 的 test-results/ceva-phase-bench；Qwen3-32B 传
--root test-results/ceva-phase-bench-qwen3-32b。
"""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.aggregate_ceva_bench import (
    _find_result_file, _find_summary, _selected_attempt,
    is_capacity_rejection, lane_report, lane_summary_record,
    selected_lane_attempt)

ROOT = Path("test-results/ceva-phase-bench")

# 策略泳道目录（PP 深度对比 + 单请求参照）：目录名 -> 表内展示名。
# pp2 与 pp1 各档按部署常驻位宽（线性层 4 位、lm_head 与词嵌入 8 位）过容量门禁，
# KV 按 INT8 核算后 B=32 档放得下；32c 三档固定 32 颗 SMPU，只变流水级数。
STRATEGY_DIRS = [
    ("single", "single（单请求）"),
    ("strategy-pp16", "pp16"),
    ("strategy-pp8", "pp8"),
    ("strategy-pp4", "pp4"),
    ("strategy-pp2", "pp2"),
    ("strategy-32c-tp16_pp2", "32c tp16_pp2（32 颗固定，流水 2 级）"),
    ("strategy-32c-tp8_pp4", "32c tp8_pp4（32 颗固定，流水 4 级）"),
    ("strategy-32c-tp4_pp8", "32c tp4_pp8（32 颗固定，流水 8 级）"),
    ("strategy-pp1-b16", "pp1（B=16）"),
    ("strategy-pp1-b32", "pp1（B=32）"),
    ("strategy-pp1-b1", "pp1（B=1）"),
    ("single-smpu-out128", "pp1（B=1，O=128）"),
    ("strategy-tp2-contrast", "tp2c（对照）"),
]

# 展示名按目录名查表；strategy-ppN 直接按段数命名，未知目录回落目录名。
STRATEGY_LABELS = dict(STRATEGY_DIRS)
# 非 ppN 泳道的固定行序，沿用 STRATEGY_DIRS 的先后。
STRATEGY_TAIL = tuple(
    name for name, _ in STRATEGY_DIRS
    if name != "single" and re.fullmatch(r"strategy-pp\d+", name) is None)

# 批量扫描泳道：基线 pp32 配置只换并发请求数（B=1 与 B=64 见 single 与 baseline）。
BATCH_DIRS = [(f"batch-{b}", f"B={b}") for b in (2, 4, 8, 16, 32, 128)]

# 单颗 SMPU 厂商链真多 batch 泳道：目录名 -> 展示名（基准系数 0.576 与 _f747 敏感性）。
VCLOSEDBATCH_DIRS = [
    (f"smpu-vclosedbatch-{g}", f"G={g}") for g in (2, 4, 8, 16)
] + [
    (f"smpu-vclosedbatch-{g}-f747", f"G={g}（系数 0.747）")
    for g in (2, 4, 8, 16)
]

# 摘要键 -> (表头, 数值变换)
METRICS = [
    ("total_time_s", "总时延(s)", lambda v: f"{v:.2f}"),
    ("average_mean_tpot_s", "TPOT(ms)", lambda v: f"{v * 1e3:.1f}"),
    ("average_ttft_s", "TTFT(s)", lambda v: f"{v:.2f}"),
    ("throughput_tokens_per_s", "全词元(tok/s)", lambda v: f"{v:.1f}"),
    ("throughput_output_tokens_per_s", "输出词元(tok/s)", lambda v: f"{v:.1f}"),
    ("decode_aggregate_tokens_per_s", "解码聚合(tok/s)",
     lambda v: f"{v:.1f}"),
    ("capacity_bytes", "容量占用", lambda v: f"{v / 1e9:.2f} GB"),
    ("pipeline_utilization", "流水利用率", lambda v: f"{v * 100:.1f}%"),
    ("communication_time_s", "通信服务(s)", lambda v: f"{v:.1f}"),
    ("memory_service_time_s", "访存服务(s)", lambda v: f"{v:.1f}"),
]
# 求相对差%的指标（越小越好）
DELTA_KEYS = ("total_time_s", "average_mean_tpot_s")


def _lane_attempt(lane_dir: Path):
    """选中的 attempt 目录：判据复用聚合器的声明身份规则。"""
    return selected_lane_attempt(lane_dir)


def lane_summary(lane_dir: Path):
    """公共单泳道摘要：源字段校验、解码聚合与容量派生只在聚合器一处定义。"""
    return lane_summary_record(lane_dir)


def _lane_communication(lane_dir: Path):
    """取一条泳道的 summary 与 communication_metrics 台账。"""
    selected = _lane_attempt(lane_dir)
    if selected is None:
        return None, None
    summary = _find_summary(selected)
    path = _find_result_file(selected, "communication_metrics.json")
    comm = json.loads(path.read_text()) if path is not None else None
    return summary, comm


def closure_report(root: Path) -> list[str]:
    """基线对通信免费的闭合检查：字节相等、忙时上界、差值上下界与端口贴近度。"""
    base_summary, base_comm = _lane_communication(root / "baseline")
    free_summary, free_comm = _lane_communication(root / "sweep-commfree")
    missing = [name for name, item in (("基线", base_comm), ("通信免费", free_comm))
               if item is None]
    lines = ["", "## 闭合检查（基线 vs 通信免费）", ""]
    if missing or base_summary is None or free_summary is None:
        lines.append(f"缺产物（{'、'.join(missing) or '摘要'}），闭合检查未执行")
        return lines
    problems = []
    for label, comm in (("基线", base_comm), ("通信免费", free_comm)):
        for key in ("total_bytes", "links", "ports"):
            if key not in comm:
                problems.append(f"{label}缺 {key}")
                continue
            value = comm[key]
            if key == "total_bytes":
                if isinstance(value, bool) or not isinstance(value, int) \
                        or value < 0:
                    problems.append(f"{label}.{key} 非法：{value!r}")
            elif not isinstance(value, dict) or not value:
                problems.append(f"{label}.{key} 为空或不是映射")
    if problems:
        lines.append(
            f"缺必需字段或取值非法（{'；'.join(problems)}），闭合检查未通过")
        return lines
    for label, comm in (("基线", base_comm), ("通信免费", free_comm)):
        for table in ("links", "ports"):
            for key, entry in comm[table].items():
                if not isinstance(entry, dict):
                    problems.append(f"{label}.{table}[{key}] 必须是映射")
                    continue
                if "busy_time_s" not in entry:
                    problems.append(
                        f"{label}.{table}[{key}] 缺 busy_time_s")
                    continue
                value = entry["busy_time_s"]
                if (isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(float(value))
                        or value < 0):
                    problems.append(
                        f"{label}.{table}[{key}].busy_time_s 非法："
                        f"{value!r}")
    if problems:
        lines.append(
            f"台账条目字段缺失或非法（{'；'.join(problems)}），"
            "闭合检查未通过")
        return lines
    base_total = float(base_summary["total_time_s"])
    free_total = float(free_summary["total_time_s"])
    base_links = base_comm["links"]
    free_links = free_comm["links"]
    base_ports = base_comm["ports"]
    free_ports = free_comm["ports"]

    def busy_ok(entries, total):
        return all(float(v["busy_time_s"]) <= total + 1e-9
                   for v in entries.values())

    bytes_ok = base_comm["total_bytes"] == free_comm["total_bytes"]
    links_ok = busy_ok(base_links, base_total) and busy_ok(
        free_links, free_total)
    ports_ok = busy_ok(base_ports, base_total) and busy_ok(
        free_ports, free_total)
    busy_ok_all = links_ok and ports_ok
    delta = base_total - free_total
    sum_busy = sum(float(v["busy_time_s"]) for v in base_links.values())
    delta_ok = -1e-9 <= delta <= sum_busy + 1e-9
    busiest = max((float(v["busy_time_s"])
                   for v in base_ports.values()), default=0.0)
    lines.append("| 检查 | 结果 | 数值 |")
    lines.append("|---|---|---|")
    lines.append("| 通信总字节相等 | "
                 f"{'通过' if bytes_ok else '未通过'} | "
                 f"基线 {base_comm['total_bytes']} / 免费 "
                 f"{free_comm['total_bytes']} 字节 |")
    lines.append("| 每条链路忙碌时间不超过总时延 | "
                 f"{'通过' if busy_ok_all else '未通过'} | "
                 f"基线链路和 {sum_busy:.3f} s / 最忙端口 {busiest:.3f} s "
                 f"/ 总时延 {base_total:.3f} s |")
    lines.append("| 差值在零与全部链路忙碌时间之和之间 | "
                 f"{'通过' if delta_ok else '未通过'} | "
                 f"Δ={delta:.3f} s，0 ≤ Δ ≤ {sum_busy:.3f} s |")
    if busiest > 0:
        rel = abs(delta - busiest) / busiest
        lines.append(f"| 差值与最忙端口忙碌时间 {busiest:.3f} s 的偏差 | "
                     f"{rel * 100:.1f}% | 阈值 15% |")
        if rel > 0.15:
            lines.append("")
            lines.append(
                f"提示：差值 {delta:.3f} s 与最忙端口忙碌时间 {busiest:.3f} s "
                f"相差 {rel * 100:.1f}%，超过 15%；通信与计算的重叠方式见模块文档。")
    return lines


def fmt_delta(base, cur, key):
    if key not in DELTA_KEYS or base.get(key) in (None, 0):
        return ""
    rel = (cur[key] / base[key] - 1.0) * 100.0
    return f"{rel:+.1f}%"


_AUDIT_STAGE_NAMES = ("all", "pp2closedbatch", "strategypp1")
_STRATEGY_LANE_NAMES = {
    "32": "baseline", "32single": "single", "tp2c": "strategy-tp2-contrast",
    "1b32": "strategy-pp1-b32", "1b16": "strategy-pp1-b16",
    "1b1": "strategy-pp1-b1", "1out128": "single-smpu-out128",
    "prompt64": "prompt-in64-out256", "prompt256": "prompt-in256-out64",
    "prompt512": "prompt-in512-out32", "prompt2048": "prompt-in2048-out64",
    "32c2": "strategy-32c-tp16_pp2", "32c4": "strategy-32c-tp8_pp4",
    "32c8": "strategy-32c-tp4_pp8",
    **{f"vc{g}": f"smpu-vclosedbatch-{g}" for g in (2, 4, 8, 16)},
    **{f"vcf{g}": f"smpu-vclosedbatch-{g}-f747" for g in (2, 4, 8, 16)},
}


def _parse_task_table(script_path: Path) -> dict[str, list[str]]:
    """解析 run_phase_bench.sh 的 STAGE_TASKS 映射，得到每个阶段的任务清单。"""
    text = Path(script_path).read_text()
    match = re.search(r"declare -A STAGE_TASKS=\((.*?)\n\)", text, re.S)
    if match is None:
        raise RuntimeError(f"找不到 STAGE_TASKS 任务表：{script_path}")
    entries = dict(re.findall(
        r"^\s*\[([A-Za-z0-9_]+)\]=\"([^\"]*)\"", match.group(1), re.M))
    return {name: value.split() for name, value in entries.items()}


def _config_output_dir(config_path: Path, root: Path) -> str:
    """从泳道配置的 output.dir 解析相对 root 的目录名。"""
    rel = None
    in_output = False
    for line in Path(config_path).read_text().splitlines():
        if not line[:1].isspace() and line.strip().startswith("output:"):
            in_output = True
            continue
        if in_output:
            if line.strip() and not line[:1].isspace():
                break
            match = re.match(r"\s+dir:\s*[\"\']?([^\"\'\s]+)", line)
            if match is not None:
                rel = match.group(1)
                break
    if not rel:
        raise RuntimeError(f"配置缺少 output.dir：{config_path}")
    resolved = (Path(config_path).parent / rel).resolve()
    try:
        return str(resolved.relative_to(root.resolve()))
    except ValueError:
        return str(resolved)


def _task_lane_dir(task: str, root: Path, config_dir: Path) -> str:
    """任务表条目 → 泳道目录名。"""
    kind, _sep, value = task.partition(":")
    if kind == "strategy":
        if value in _STRATEGY_LANE_NAMES:
            return _STRATEGY_LANE_NAMES[value]
        if value.isdigit():
            return f"strategy-pp{value}"
        raise RuntimeError(f"未知策略任务名：{task}")
    if kind in ("tune", "sweep"):
        return _config_output_dir(config_dir / value, root)
    if kind == "smallgraph":
        return "smallgraph"
    raise RuntimeError(f"未知任务类型：{task}")


def _lane_state(lane_dir: Path) -> tuple[str, str]:
    """区分成功、容量拒绝、其他失败与缺失，返回 (状态, 原因)。"""
    if not lane_dir.is_dir():
        return "missing", "目录不存在"
    if (lane_dir / "sweep.jsonl").is_file():
        try:
            selected = selected_lane_attempt(lane_dir)
        except RuntimeError as exc:
            return "other_failed", str(exc)
        if selected is not None and _find_summary(selected) is not None:
            return "success", ""
        return "other_failed", "扫描泳道缺选中 summary.json"
    best = lane_dir / "best.json"
    if best.is_file():
        try:
            payload = json.loads(best.read_text())
        except json.JSONDecodeError as exc:
            return "other_failed", f"best.json 无法解析：{exc}"
        if payload.get("status") == "success":
            try:
                selected = selected_lane_attempt(lane_dir)
            except RuntimeError as exc:
                return "other_failed", str(exc)
            if selected is not None and _find_summary(selected) is not None:
                return "success", ""
            return "other_failed", "best.json 标为成功但缺选中 summary.json"
        return "other_failed", str(payload.get("failure") or
                                   payload.get("status") or "失败")
    for name in ("rounds.jsonl", "responses.jsonl"):
        path = lane_dir / name
        if not path.is_file():
            continue
        last = None
        for line in path.read_text().splitlines():
            if line.strip():
                try:
                    last = json.loads(line)
                except json.JSONDecodeError:
                    continue
        if isinstance(last, dict):
            failure = str(last.get("failure") or last.get("error") or "")
            if is_capacity_rejection(failure):
                return "capacity_rejected", failure
            return "other_failed", failure
    return "missing", "缺 best.json、rounds.jsonl 与 responses.jsonl"


def _audit_set(root: Path, tasks: list[str], config_dir: Path) -> dict:
    dirs = sorted({_task_lane_dir(task, root, config_dir) for task in tasks})
    counts = {"success": 0, "capacity_rejected": 0, "other_failed": 0}
    missing: list[str] = []
    failures: dict[str, str] = {}
    for name in dirs:
        state, reason = _lane_state(root / name)
        if state in counts:
            counts[state] += 1
        if state == "missing":
            missing.append(name)
        if state != "success":
            failures[name] = reason
    return {
        "tasks": len(tasks),
        "directories": len(dirs),
        "hash": hashlib.sha256("\n".join(dirs).encode()).hexdigest(),
        "success": counts["success"],
        "capacity_rejected": counts["capacity_rejected"],
        "other_failed": counts["other_failed"],
        "missing": missing,
        "failures": failures,
    }


def _ratio_record(root: Path, name: str, numerator_lane: str,
                  numerator_field: str, denominator_lane: str,
                  denominator_field: str) -> dict:
    def value(lane_name: str, field: str) -> float:
        summary = lane_summary(root / lane_name)
        if summary is None:
            raise RuntimeError(f"{lane_name} 缺选中的摘要，比值不可判定")
        if field == "decode_rate_tokens_per_s":
            return 1.0 / float(summary["average_mean_tpot_s"])
        return float(summary[field])

    numerator = value(numerator_lane, numerator_field)
    denominator = value(denominator_lane, denominator_field)
    return {
        "name": name,
        "numerator_lane": numerator_lane,
        "numerator_field": numerator_field,
        "numerator_raw": numerator,
        "denominator_lane": denominator_lane,
        "denominator_field": denominator_field,
        "denominator_raw": denominator,
        "ratio": numerator / denominator,
    }


def _config_scalar(config_path: Path, pattern: str) -> str | None:
    match = re.search(pattern, Path(config_path).read_text(), re.M)
    return match.group(1).strip().strip('"\'') if match else None


def tp2c_hand_calc(root: Path | None = None) -> dict | None:
    """只读 tp2c 手推算式：行次、端口上下行分项与静态类别汇总。"""
    root = Path(root) if root is not None else ROOT
    lane = root / "strategy-tp2-contrast"
    if not lane.is_dir():
        return None
    best_path = lane / "best.json"
    if not best_path.is_file():
        return None
    best = json.loads(best_path.read_text())
    paths = best.get("paths") or {}
    selected = None
    try:
        selected = selected_lane_attempt(lane)
    except RuntimeError:
        selected = None
    if selected is None:
        return None
    report = lane_report(selected, lane)
    comm = None
    comm_path = _find_result_file(selected, "communication_metrics.json")
    if comm_path is not None:
        comm = json.loads(comm_path.read_text())
    trace_path = lane / "inputs" / "trace.json"
    if not trace_path.is_file():
        return None
    requests = json.loads(trace_path.read_text()).get("requests") or []
    if not requests:
        return None
    prefill_rows = sum(int(r.get("padded_query_length") or r.get("seq_len") or 0)
                       for r in requests)
    decode_rows = sum(max(int(r.get("output_length") or 0) - 1, 0)
                      for r in requests)
    total_rows = prefill_rows + decode_rows
    compile_dir = Path(paths.get("compile_dir") or "")
    refined_path = compile_dir / "refined.ir"
    placement_path = compile_dir / "placement.json"
    hidden_row_bytes = None
    if refined_path.is_file():
        refined = json.loads(refined_path.read_text())
        hidden_row_bytes = int(refined.get("hidden_size") or 0) * 2 or None
    if hidden_row_bytes is None:
        hidden_row_bytes = 8192
    collectives_summary: dict[str, dict] = {}
    if placement_path.is_file():
        placement = json.loads(placement_path.read_text())
        for entry in placement.get("collectives") or []:
            key = (f"{entry.get('type')}:{entry.get('from_placement')}"
                   f"->{entry.get('to_placement')}")
            item = collectives_summary.setdefault(key, {
                "edges": 0, "row_units": 0.0,
                "host_sourced": 0, "total_src_bytes": 0,
                "total_dst_bytes": 0})
            item["edges"] += 1
            if not entry.get("src_dpu_ids"):
                item["host_sourced"] += 1
            seq_len = entry.get("seq_len") or 1
            item["row_units"] += (
                sum(entry.get("src_bytes") or [])
                + sum(entry.get("dst_bytes") or [])
            ) / float(seq_len) / float(hidden_row_bytes)
            item["total_src_bytes"] += sum(entry.get("src_bytes") or [])
            item["total_dst_bytes"] += sum(entry.get("dst_bytes") or [])
    sim_config = None
    if paths.get("sim_dir"):
        candidate = Path(paths["sim_dir"]) / "config.yaml"
        if candidate.is_file():
            sim_config = candidate
    num_devices = 8
    if sim_config is not None:
        match = re.search(r"^\s*num_pim_devices:\s*(\d+)", sim_config.read_text(),
                          re.M)
        if match:
            num_devices = int(match.group(1))
    row_hidden_total = total_rows * hidden_row_bytes
    token_bytes = total_rows * 4
    result = {
        "lane": "strategy-tp2-contrast",
        "sim_key": best.get("sim_key"),
        "sim_dir": str(selected),
        "requests": len(requests),
        "prefill_rows": prefill_rows,
        "decode_rows": decode_rows,
        "total_rows": total_rows,
        "hidden_row_bytes": hidden_row_bytes,
        "token_row_bytes": 4,
        "collectives": collectives_summary,
        "num_pim_devices": num_devices,
    }
    if comm is not None:
        total_bytes = int(comm.get("total_bytes") or 0)
        ports = {}
        for key, entry in sorted((comm.get("ports") or {}).items()):
            upload = int(entry.get("upload_bytes") or 0)
            download = int(entry.get("download_bytes") or 0)
            ports[key] = {
                "upload_bytes": upload,
                "download_bytes": download,
                "upload_rows": upload / float(row_hidden_total),
                "download_rows": download / float(row_hidden_total),
                "busy_time_s": entry.get("busy_time_s"),
            }
        hidden_units = (total_bytes - token_bytes) / float(row_hidden_total)
        rounded_units = round(hidden_units)
        formula_total = rounded_units * row_hidden_total + token_bytes
        result.update({
            "ledger_total_bytes": total_bytes,
            "hidden_transfer_units": hidden_units,
            "hidden_transfer_units_rounded": rounded_units,
            "formula_total_bytes": formula_total,
            "formula_residual_bytes": total_bytes - formula_total,
            "device_ports": ports,
            "port_upload_bytes": sum(
                item["upload_bytes"] for item in ports.values()),
            "port_download_bytes": sum(
                item["download_bytes"] for item in ports.values()),
        })
        result["decode_aggregate_tokens_per_s"] = (
            report["decode_aggregate_tokens_per_s"])
    return result


def audit_phase_results(root: Path | None = None,
                        script_path: Path | None = None) -> dict:
    """只读审计输出：任务集合状态汇总、关键比值与 tp2c 手推分项。"""
    root = Path(root) if root is not None else ROOT
    default_script = (Path(__file__).resolve().parent / "run_phase_bench.sh")
    script = Path(script_path) if script_path is not None else default_script
    config_dir = Path(__file__).resolve().parent.parent / "examples" / "tune"
    stages = _parse_task_table(script)
    sets: dict[str, dict] = {}
    for stage in _AUDIT_STAGE_NAMES:
        tasks = stages.get(stage)
        if tasks is None:
            raise RuntimeError(f"任务表缺阶段 {stage}")
        sets[stage] = _audit_set(root, tasks, config_dir)
    required_tasks = [
        task for stage in _AUDIT_STAGE_NAMES for task in stages[stage]]
    required = _audit_set(root, required_tasks, config_dir)
    # _audit_set 按去重目录计数；集合哈希与任务目录完全一致。
    sets["required"] = required
    ratios = []
    specs = (
        ("smpu_fitted_b1_tpot_over_single_smpu_tpot",
         "smpu-fitted-b1", "average_mean_tpot_s",
         "single-smpu-out128", "average_mean_tpot_s"),
        ("smpu_closedbatch_32_tpot_over_single_smpu_tpot",
         "smpu-closedbatch-32", "average_mean_tpot_s",
         "single-smpu-out128", "average_mean_tpot_s"),
        ("vclosedbatch16_base_decode_over_single_decode_rate",
         "smpu-vclosedbatch-16", "decode_aggregate_tokens_per_s",
         "single-smpu-out128", "decode_rate_tokens_per_s"),
        ("vclosedbatch16_f747_decode_over_single_decode_rate",
         "smpu-vclosedbatch-16-f747", "decode_aggregate_tokens_per_s",
         "single-smpu-out128", "decode_rate_tokens_per_s"),
        ("commfree_throughput_over_baseline",
         "sweep-commfree", "throughput_tokens_per_s",
         "baseline", "throughput_tokens_per_s"),
    )
    for spec in specs:
        try:
            ratios.append(_ratio_record(root, *spec))
        except (RuntimeError, KeyError, OSError, ValueError) as exc:
            ratios.append({
                "name": spec[0], "numerator_lane": spec[1],
                "numerator_field": spec[2], "denominator_lane": spec[3],
                "denominator_field": spec[4], "error": str(exc),
            })
    return {
        "root": str(root),
        "sets": sets,
        "ratios": ratios,
        "tp2c": tp2c_hand_calc(root),
    }


def strategy_lanes(root: Path) -> list[tuple[str, str]]:
    """按内容发现策略泳道：根目录下实际存在的 single* 与 strategy-* 目录，返回（目录名, 展示名）。

    哪些切分合法随模型不同（Llama2 有 pp1 到 pp16，Qwen3-32B 只有 pp16、pp32、
    pp64），所以不维护第二份名单，只认目录。行序：单请求在前，strategy-ppN 按
    段数从大到小，其余固定泳道（32c、pp1 并发档与 tp2 对照）按 STRATEGY_TAIL。
    """
    lanes = []
    for path in sorted(root.iterdir()) if root.is_dir() else []:
        if not path.is_dir() or not path.name.startswith(("strategy-", "single")):
            continue
        depth = re.fullmatch(r"strategy-pp(\d+)", path.name)
        label = f"pp{depth.group(1)}" if depth else STRATEGY_LABELS.get(path.name, path.name)
        lanes.append((path.name, label))

    def order(lane):
        name = lane[0]
        depth = re.fullmatch(r"strategy-pp(\d+)", name)
        if name == "single":
            return (0, 0, "")
        if depth:
            return (1, -int(depth.group(1)), "")
        if name in STRATEGY_TAIL:
            return (2, STRATEGY_TAIL.index(name), "")
        return (3, 0, name)

    return sorted(lanes, key=order)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-o", "--output", default=None, help="输出 md 文件（缺省 stdout）")
    ap.add_argument("--root", default=None,
                    help="phase 域扫描的结果根目录（Qwen3-32B 用 "
                         "test-results/ceva-phase-bench-qwen3-32b）")
    ap.add_argument("--audit", action="store_true",
                    help="只读输出任务集合审计、比值与 tp2c 手推 JSON")
    args = ap.parse_args(argv)
    root = Path(args.root) if args.root else ROOT
    if args.audit:
        print(json.dumps(audit_phase_results(root), ensure_ascii=False, indent=2))
        return 0

    lanes = []
    for d in sorted(root.iterdir() if root.exists() else []):
        if d.is_dir() and (d.name == "baseline" or d.name.startswith("sweep-")):
            s = lane_summary(d)
            lanes.append((d.name, s))

    base = next((s for name, s in lanes if name == "baseline" and s), None)
    lines = ["# phase 域矩阵收割（out64 口径）", ""]
    header = ["泳道"] + [h for _, h, _ in METRICS] + ["Δ时延", "ΔTPOT"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))

    missing = []
    for name, s in lanes:
        if s is None:
            missing.append(name)
            continue
        cells = [name if name != "baseline" else "**baseline**"]
        cells += [fn(s.get(k)) if s.get(k) is not None else "—"
                  for k, _, fn in METRICS]
        if base is not None and name != "baseline":
            cells += [fmt_delta(base, s, "total_time_s"),
                      fmt_delta(base, s, "average_mean_tpot_s")]
        else:
            cells += ["—", "—"]
        lines.append("| " + " | ".join(cells) + " |")

    if missing:
        lines += ["", f"**缺产物泳道**: {', '.join(missing)}"]

    # 策略维度表：基线（pp32）作参照行，single 为单请求口径。
    strategy_missing = []
    strategy_rows = []
    for dname, label in strategy_lanes(root):
        s = lane_summary(root / dname)
        if s is None:
            strategy_missing.append(dname)
            continue
        cells = [label]
        cells += [fn(s.get(k)) if s.get(k) is not None else "—"
                  for k, _, fn in METRICS]
        if base is not None:
            cells += [fmt_delta(base, s, "total_time_s"),
                      fmt_delta(base, s, "average_mean_tpot_s")]
        else:
            cells += ["—", "—"]
        strategy_rows.append("| " + " | ".join(cells) + " |")
    if strategy_rows:
        lines += ["", "## 策略维度（基线 = pp32，tp=1 生产架构）", ""]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))
        lines.extend(strategy_rows)
    if strategy_missing:
        lines += ["", f"**缺产物策略泳道**: {', '.join(strategy_missing)}"]

    # 批量维度表：基线 pp32 配置，B=1（single）与 B=64（baseline）作两端参照。
    batch_rows, batch_missing = [], []
    for dname, label in [("single", "B=1")] + BATCH_DIRS + [("baseline", "B=64")]:
        s = base if dname == "baseline" else lane_summary(root / dname)
        if s is None:
            batch_missing.append(dname)
            continue
        cells = [label] + [fn(s.get(k)) if s.get(k) is not None else "—"
                           for k, _, fn in METRICS]
        if base is not None and dname != "baseline":
            cells += [fmt_delta(base, s, "total_time_s"),
                      fmt_delta(base, s, "average_mean_tpot_s")]
        else:
            cells += ["—", "—"]
        batch_rows.append("| " + " | ".join(cells) + " |")
    if batch_rows:
        lines += ["", "## 批量维度（基线 pp32 配置，只换并发请求数）", ""]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))
        lines.extend(batch_rows)
    if batch_missing:
        lines += ["", f"**缺产物批量泳道**: {', '.join(batch_missing)}"]

    # 厂商链真多 batch 泳道（单颗 SMPU）
    vc_rows, vc_missing = [], []
    for dname, label in VCLOSEDBATCH_DIRS:
        s = lane_summary(root / dname)
        if s is None:
            vc_missing.append(dname)
            continue
        cells = [label] + [fn(s.get(k)) if s.get(k) is not None else "—"
                           for k, _, fn in METRICS]
        if base is not None:
            cells += [fmt_delta(base, s, "total_time_s"),
                      fmt_delta(base, s, "average_mean_tpot_s")]
        else:
            cells += ["—", "—"]
        vc_rows.append("| " + " | ".join(cells) + " |")
    if vc_rows:
        lines += ["", "## 厂商链真多 batch（单颗 SMPU）", ""]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))
        lines.extend(vc_rows)
    if vc_missing:
        lines += ["", f"**缺产物厂商链合批泳道**: {', '.join(vc_missing)}"]
    lines += closure_report(root)
    out = "\n".join(lines) + "\n"
    if args.output:
        Path(args.output).write_text(out)
        print(f"写入 {args.output}")
    else:
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
