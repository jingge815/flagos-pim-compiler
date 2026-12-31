#!/usr/bin/env python3
"""汇总 CEVA 基准与扫描落盘数据，输出报告用的 JSON 表与 markdown。

读取 test-results/ceva-bench/ 下各目录的 sweep.jsonl / best.json /
summary 数据，按维度整理：吞吐、TPOT、通信/访存/主机分项占比、
sim_key 与 run_manifest 可追溯性。只读落盘数据，不重算。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts.vendor_phase import sha256_digest_problems

# 互证行的必要负载身份（round13 问题2）：请求轨迹判定工作负载，模型 IR
# 与放置侧车决定同一数字的计算与切分口径——三者须在 run_manifest inputs
# 逐项登记 path+sha256，缺任一即来源断链。
REQUIRED_MANIFEST_INPUTS = ("request_trace", "model_ir",
                            "placement_sidecar")
# 每个报告点的必需产物集合（round14 问题3）：报告引用的性能数字都要能
# 追溯到 summary、run_manifest 及通信/访存/容量分项，聚合时逐点核对。
REQUIRED_RESULT_FILES = (
    "summary.json", "run_manifest.json", "communication_metrics.json",
    "memory_metrics.json", "pim_capacity_metrics.json")
# 容量拒绝短语的唯一来源：聚合、收割与一键预检共用同一判定。
CAPACITY_REJECTION_PHRASES = ("超过单个 TensorPU 容量", "超过单颗")


def is_capacity_rejection(failure: Any) -> bool:
    text = str(failure or "")
    return any(phrase in text for phrase in CAPACITY_REJECTION_PHRASES)
# 报告输出列的唯一字段契约：源字段必须齐全合法，派生列由同一函数计算。
REPORT_METRIC_KEYS = (
    "total_time_s", "average_mean_tpot_s", "average_ttft_s",
    "throughput_tokens_per_s", "throughput_output_tokens_per_s",
    "decode_aggregate_tokens_per_s", "capacity_bytes",
    "pipeline_utilization", "communication_time_s", "memory_service_time_s",
)
_REPORT_NUMBER_FIELDS = (
    ("total_time_s", "positive"),
    ("average_mean_tpot_s", "positive"),
    ("average_ttft_s", "positive"),
    ("throughput_tokens_per_s", "nonnegative"),
    ("throughput_output_tokens_per_s", "nonnegative"),
    ("pipeline_utilization", "nonnegative"),
    ("communication_time_s", "nonnegative"),
    ("memory_service_time_s", "nonnegative"),
)
CAPACITY_FIELD = "pim_capacity_max_resident_bytes"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _digest_shape_ok(value: Any) -> bool:
    """sha256 摘要形态判据复用主仓契约（round20 问题1：聚合/roofline 与
    公开对照共用同一判据，不维护第二份宽严漂移的副本）。"""
    return sha256_digest_problems(value) is None


def _selected_attempt(sim_dir: Path, sim_key: str,
                      declared: str | None) -> Path | None:
    """sim_key 目录下选中的结果目录；None 表示该 sim 目录不存在。

    声明身份（round13 问题3）：记录携带的 sim_dir 末段 attempt-* 是本
    次选中的结果身份，须确实挂在该 sim_key 目录下；未声明的历史记录仅
    在 attempt 目录唯一时兼容，多目录显式报不可判定——目录排序不是
    结果身份，sim_key 只标识输入内容。
    """
    attempts = sorted(path for path in sim_dir.glob("attempt-*")
                      if path.is_dir())
    if not declared:
        if not attempts:
            direct = sim_dir / "results"
            return direct if direct.is_dir() else None
        if len(attempts) > 1:
            raise RuntimeError(
                f"{sim_dir} 下有 {len(attempts)} 个 attempt 目录且记录未"
                "声明选中的 sim_dir，结果不可判定——不能按目录名猜测")
        return attempts[0]
    declared_path = Path(declared)
    if declared_path.parent.name != sim_key:
        raise RuntimeError(
            f"记录声明的 sim_dir {declared} 不属于 sim_key {sim_key}")
    if not declared_path.name.startswith("attempt-"):
        raise RuntimeError(
            f"记录声明的 sim_dir {declared} 末段不是 attempt-* 目录")
    selected = sim_dir / declared_path.name
    if not selected.is_dir():
        raise RuntimeError(
            f"记录声明的 attempt {declared_path.name} 不在 {sim_dir} 下，"
            "身份与 sim_key 不符")
    return selected


def _find_result_file(selected: Path | None, name: str) -> Path | None:
    """选中目录下的结果文件；兼容无 attempt 层的旧布局。"""
    if selected is None:
        return None
    direct = selected / "results" / name
    return direct if direct.is_file() else None


def _find_summary(selected: Path | None) -> dict | None:
    path = _find_result_file(selected, "summary.json")
    return _load_json(path) if path is not None else None


def _report_number(summary: Mapping[str, Any], key: str, where: str,
                   rule: str) -> float:
    """校验报告源字段：有限数、按规则为正或非负，缺失直接报不可判定。"""
    if key not in summary:
        raise RuntimeError(f"{where} 缺少报告源字段 {key}，结果不可判定")
    value = summary[key]
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(float(value))):
        raise RuntimeError(
            f"{where} 的报告源字段 {key} 必须是有限数，收到 {value!r}，"
            "结果不可判定")
    if rule == "positive" and float(value) <= 0:
        raise RuntimeError(
            f"{where} 的报告源字段 {key} 必须是正数，收到 {value!r}，"
            "结果不可判定")
    if rule == "nonnegative" and float(value) < 0:
        raise RuntimeError(
            f"{where} 的报告源字段 {key} 必须是非负数，收到 {value!r}，"
            "结果不可判定")
    return float(value)


def lane_report(selected: Path, lane_dir: Path | None = None) -> dict:
    """唯一的单泳道报告记录：校验源字段并统一派生解码聚合与容量列。

    解码阶段聚合吞吐 = 各组 decode_tokens 之和 / (total_time_s - average_ttft_s)，
    不再假设一条泳道只有一个合批组；缺字段、非有限数与非法容量直接抛错。
    """
    where = str(lane_dir) if lane_dir is not None else str(selected)
    summary = _find_summary(selected)
    if summary is None:
        raise RuntimeError(f"{where} 缺 summary.json，结果不可判定")
    values = {
        key: _report_number(summary, key, where, rule)
        for key, rule in _REPORT_NUMBER_FIELDS
    }
    if not float(values["total_time_s"]) > float(values["average_ttft_s"]):
        raise RuntimeError(
            f"{where} 的 total_time_s={summary['total_time_s']!r} 不大于 "
            f"average_ttft_s={summary['average_ttft_s']!r}：解码窗口不可判定")
    capacity = _report_number(summary, CAPACITY_FIELD, where, "nonnegative")
    batch_path = _find_result_file(selected, "batch_metrics.json")
    if batch_path is None:
        raise RuntimeError(
            f"{where} 的选中结果缺 batch_metrics.json：组大小不可判定")
    batch = _load_json(batch_path)
    if not isinstance(batch, dict):
        raise RuntimeError(f"{where} 的 batch_metrics.json 必须是对象")
    group_size = batch.get("group_size")
    if (isinstance(group_size, bool) or not isinstance(group_size, int)
            or group_size <= 0):
        raise RuntimeError(
            f"{where} 的 batch_metrics.json group_size 必须是正整数，"
            f"收到 {group_size!r}：组大小不可判定。")
    groups = batch.get("groups")
    if not isinstance(groups, list) or not groups:
        raise RuntimeError(
            f"{where} 的 batch_metrics.json 缺少非空 groups，结果不可判定")
    if "group_count" in batch:
        group_count = batch.get("group_count")
        if (isinstance(group_count, bool) or not isinstance(group_count, int)
                or group_count != len(groups)):
            raise RuntimeError(
                f"{where} 的 batch_metrics.json group_count={group_count!r} "
                f"与 groups 长度 {len(groups)} 不一致，结果不可判定")
    decode_tokens = 0.0
    for index, group in enumerate(groups):
        if not isinstance(group, dict) or "decode_tokens" not in group:
            raise RuntimeError(
                f"{where} 的 batch_metrics.groups[{index}] 缺 decode_tokens，"
                "结果不可判定")
        tokens = group["decode_tokens"]
        if (isinstance(tokens, bool) or not isinstance(tokens, (int, float))
                or not math.isfinite(float(tokens)) or float(tokens) < 0):
            raise RuntimeError(
                f"{where} 的 batch_metrics.groups[{index}].decode_tokens "
                f"必须是非负有限数，收到 {tokens!r}，结果不可判定")
        decode_tokens += float(tokens)
    decode_seconds = values["total_time_s"] - values["average_ttft_s"]
    record = dict(values)
    record["decode_aggregate_tokens_per_s"] = decode_tokens / decode_seconds
    record["capacity_bytes"] = capacity
    record[CAPACITY_FIELD] = capacity
    record["group_size"] = group_size
    record["group_count"] = len(groups)
    record["decode_tokens_total"] = decode_tokens
    record["decode_seconds"] = decode_seconds
    if "result_maturity" in summary:
        record["result_maturity"] = summary["result_maturity"]
    return record


def selected_lane_attempt(lane_dir: Path) -> Path | None:
    """按 best.json / sweep.jsonl 声明的身份选中一条泳道的结果 attempt。"""
    best_path = lane_dir / "best.json"
    if best_path.is_file():
        best = json.loads(best_path.read_text())
        sim_key = best.get("sim_key")
        if not sim_key:
            return None
        declared = (best.get("paths") or {}).get("sim_dir") or None
        return _selected_attempt(
            lane_dir / "sim" / str(sim_key), str(sim_key), declared)
    sweep_path = lane_dir / "sweep.jsonl"
    if not sweep_path.is_file():
        return None
    row = None
    for line in sweep_path.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            if record.get("sim_key"):
                row = record
    if row is None:
        return None
    return _selected_attempt(
        lane_dir / "sim" / str(row["sim_key"]), str(row["sim_key"]),
        row.get("sim_dir") or None)


def lane_summary_record(lane_dir: Path) -> dict | None:
    """公共单泳道读取入口：选中 attempt 后返回报告记录，无结果返回 None。"""
    selected = selected_lane_attempt(lane_dir)
    if selected is None:
        return None
    return lane_report(selected, lane_dir)


def _missing_result_files(selected: Path | None) -> list[str]:
    """选中结果目录的必需产物缺口（round14 问题3）；目录不可定位时
    全部记缺。"""
    if selected is None:
        return list(REQUIRED_RESULT_FILES)
    return [name for name in REQUIRED_RESULT_FILES
            if _find_result_file(selected, name) is None]


def _point_row(point: Mapping[str, Any], sweep_dir: Path) -> dict | None:
    """一条扫描点 → 报告行；成功点补充选中的 results/summary 分项。"""
    row = {
        "values": dict(point.get("values") or {}),
        "status": point.get("status"),
        "sim_key": point.get("sim_key"),
        "sim_dir": point.get("sim_dir") or "",
        "metrics": dict(point.get("metrics") or {}),
    }
    sim_key = point.get("sim_key")
    if not sim_key:
        return row
    try:
        selected = _selected_attempt(
            sweep_dir / "sim" / str(sim_key), str(sim_key),
            point.get("sim_dir") or None)
    except RuntimeError as exc:
        row["result_problem"] = str(exc)
        return row
    missing = _missing_result_files(selected)
    if missing:
        row["missing_result_files"] = missing
    summary = _find_summary(selected)
    if summary is None:
        return row
    for key in (
            "total_time_s", "throughput_tokens_per_s", "average_mean_tpot_s",
            "average_ttft_s", "communication_time_s", "communication_ratio",
            "memory_service_time_s", "memory_service_ratio",
            "host_orchestration_service_time_s", "result_maturity"):
        if key in summary:
            row.setdefault("metrics", {})[key] = summary[key]
    try:
        report = lane_report(selected, sweep_dir)
    except RuntimeError as exc:
        row["report_problem"] = str(exc)
    else:
        row["lane"] = report
        for key in REPORT_METRIC_KEYS:
            if key in report:
                row.setdefault("metrics", {})[key] = report[key]
    comm_path = _find_result_file(selected, "communication_metrics.json")
    if comm_path is not None:
        comm = _load_json(comm_path)
        if "total_queue_wait_time_s" in comm:
            row["metrics"]["link_queue_wait_time_s"] = comm[
                "total_queue_wait_time_s"]
    return row


def collect_sweep(sweep_dir: Path) -> list[dict]:
    path = sweep_dir / "sweep.jsonl"
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(_point_row(json.loads(line), sweep_dir))
    return rows


def _manifest_inputs(selected: Path | None) -> dict | None:
    """sim 结果的 run_manifest inputs 摘要（负载身份），缺文件返回 None。"""
    path = _find_result_file(selected, "run_manifest.json")
    if path is None:
        return None
    manifest = _load_json(path)
    return {name: {"path": entry.get("path"),
                   "sha256": entry.get("sha256")}
            for name, entry in sorted(
                (manifest.get("inputs") or {}).items())
            if isinstance(entry, dict)}


def _tune_failure_summary(out_dir: Path) -> dict:
    """没有 best.json 的泳道：从 rounds/responses 读出状态与失败原因。"""
    failure = ""
    status = "missing"
    for name in ("rounds.jsonl", "responses.jsonl"):
        path = out_dir / name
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
            status = str(last.get("status") or status)
            failure = str(last.get("failure") or last.get("error") or "")
            break
    if is_capacity_rejection(failure):
        status = "capacity_rejected"
    return {"status": status, "reason": failure, "failure": failure}


def collect_tune(out_dir: Path) -> dict | None:
    """基线/策略 tune 目录：best.json 报告列、逐轮候选与失败/容量拒绝状态。

    逐点校验：sim_key、sim 结果 summary.json、batch_metrics 与
    run_manifest.json 缺失都记进 validation（不静默省略数字来源），
    合法泳道在 lane 字段写出全部报告列；没有 best.json 的目录也保留
    失败或容量拒绝状态与原因，不再从聚合 JSON 丢掉。
    """
    best_path = out_dir / "best.json"
    if not best_path.is_file():
        if not any((out_dir / name).is_file()
                   for name in ("responses.jsonl", "rounds.jsonl",
                                "effective_config.yaml")):
            return None
        return _tune_failure_summary(out_dir)
    best = _load_json(best_path)
    problems: list[str] = []
    sim_key = best.get("sim_key")
    if not sim_key:
        problems.append("best.json 缺少 sim_key，逐点结果不可追溯")
    result = {
        "best": {
            "status": best.get("status"),
            "score": best.get("score"),
            "metrics": dict(best.get("metrics") or {}),
            "candidate_id": best.get("candidate_id"),
            "validation": problems,
        },
        "rounds": [],
    }
    if sim_key:
        declared = (best.get("paths") or {}).get("sim_dir") or None
        try:
            selected = _selected_attempt(
                out_dir / "sim" / str(sim_key), str(sim_key), declared)
        except RuntimeError as exc:
            problems.append(str(exc))
            selected = None
        try:
            report = (lane_report(selected, out_dir)
                      if selected is not None else None)
        except RuntimeError as exc:
            problems.append(str(exc))
            report = None
            result["lane"] = {"status": "indeterminate", "reason": str(exc)}
        if report is not None:
            result["lane"] = report
            result["best"]["summary"] = report
        elif selected is not None and _find_summary(selected) is None:
            problems.append(
                f"sim_key {sim_key} 下找不到 summary.json，"
                "报告数字缺少逐点来源")
        manifest = _manifest_inputs(selected)
        if manifest is None:
            if selected is not None or not any(
                    "找不到 summary.json" in problem for problem in problems):
                problems.append(
                    f"sim_key {sim_key} 下找不到 run_manifest.json，"
                    "负载身份不可追溯")
        else:
            result["best"]["manifest_inputs"] = manifest
        for name in _missing_result_files(selected):
            problems.append(
                f"sim_key {sim_key} 的结果缺必需产物 {name}（通信/访存/"
                "容量分项与 summary/run_manifest 同为报告点的最小证据）")
    rounds_path = out_dir / "rounds.jsonl"
    if rounds_path.is_file():
        for line in rounds_path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                result["rounds"].append({
                    "candidate_id": record.get("candidate_id"),
                    "status": record.get("status"),
                    "score": record.get("score"),
                    "metrics": dict(record.get("metrics") or {}),
                })
    return result


def sweep_row_evidence_problems(row: Mapping[str, Any]) -> list[str]:
    """互证行的证据契约（round12 问题3、round13 问题2），聚合出口与
    roofline 入口共用。

    success、非空 sim_key、summary 来源指标（吞吐与总时延，须有限）与
    manifest 负载身份缺一不可；负载身份按名称声明必要输入——
    request_trace 判定工作负载，model_ir 与 placement_sidecar 决定同一
    数字对应的模型与切分口径，三者缺任一（或摘要形态非法）都不可互证。
    """
    problems: list[str] = []
    if row.get("status") != "success":
        problems.append(f"status={row.get('status')!r} 不是 success")
    if not row.get("sim_key"):
        problems.append("缺少非空 sim_key，结果不可追溯")
    if row.get("result_problem"):
        problems.append(str(row["result_problem"]))
    if row.get("report_problem"):
        problems.append(str(row["report_problem"]))
    metrics = row.get("metrics") or {}
    for key in ("throughput_tokens_per_s", "total_time_s"):
        value = metrics.get(key)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(float(value))):
            problems.append(f"metrics 缺少 summary 来源的有限 {key}")
    manifest = row.get("manifest_inputs")
    if not isinstance(manifest, dict) or not manifest:
        problems.append("缺少 manifest 负载身份（run_manifest inputs 摘要）")
    else:
        for name in REQUIRED_MANIFEST_INPUTS:
            if name not in manifest:
                problems.append(
                    f"manifest_inputs 缺少必要输入 {name}，负载身份断链")
        for name, entry in manifest.items():
            if (not isinstance(entry, dict) or not entry.get("path")
                    or not entry.get("sha256")):
                problems.append(f"manifest_inputs.{name} 缺 path/sha256")
            elif not _digest_shape_ok(entry.get("sha256")):
                problems.append(
                    f"manifest_inputs.{name} 摘要形态非法（须 64 位十六"
                    "进制 sha256）")
    return problems


def write_roofline_input(root: Path, out: Path | None = None) -> Path:
    """从带宽扫描泳道生成 roofline 反推的最小互证输入（round11 问题4）。

    旧报告入口读仓外手工合并的 bandwidth_merged.jsonl——该文件没有生成
    脚本，换一台机器就无法复现；互证输入必须由本聚合入口从
    sweep-bandwidth* 泳道的落盘数据派生（逐点带 sim_key 与
    summary/manifest 摘要、只收成功点），报告命令只引用这份可再生产物。
    round12 问题3起成功点还须证据齐全：summary 与 manifest 须可定位，
    缺证据点不写入互证输入（仍保留在 aggregate.json 的逐点校验里）。
    round13 问题3起结果定位消费行声明的 sim_dir（选中的 attempt 身份），
    多 attempt 未声明即判不可判定、不写入互证输入。
    """
    target = out if out is not None else root / "roofline_sweep_input.jsonl"
    rows: list[dict] = []
    dropped = 0
    # 带宽泳道两种命名：旧域 sweep-bandwidth* 与 phase 域单点泳道 sweep-bw*
    # （ddr 档位泳道 sweep-ddr* 同属带宽维度，一并纳入互证覆盖区间）。
    bandwidth_dirs = sorted(set(root.glob("sweep-bandwidth*"))
                            | set(root.glob("sweep-bw*"))
                            | set(root.glob("sweep-ddr*")))
    for sweep_dir in bandwidth_dirs:
        for row in collect_sweep(sweep_dir):
            if row.get("status") != "success":
                continue
            problems: list[str] = []
            sim_key = row.get("sim_key")
            if not sim_key:
                problems.append("缺少非空 sim_key")
            else:
                try:
                    selected = _selected_attempt(
                        sweep_dir / "sim" / str(sim_key), str(sim_key),
                        row.get("sim_dir") or None)
                except RuntimeError as exc:
                    selected = None
                    problems.append(str(exc))
                if selected is not None:
                    if _find_summary(selected) is None:
                        problems.append("sim 结果缺 summary.json")
                    manifest = _manifest_inputs(selected)
                    if manifest is None:
                        problems.append("sim 结果缺 run_manifest.json")
                    else:
                        row["manifest_inputs"] = manifest
            problems.extend(sweep_row_evidence_problems(row))
            if problems:
                dropped += 1
            else:
                rows.append(row)
    if dropped:
        print(f"警告: {dropped} 个成功扫描点缺互证证据，未写入 {target}")
    target.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="test-results/ceva-bench")
    parser.add_argument("--out", default=None,
                        help="汇总 JSON 输出（缺省 <root>/aggregate.json）")
    parser.add_argument("--roofline-out", default=None,
                        help="互证输入输出路径，缺省 <root>/roofline_sweep_input.jsonl")
    args = parser.parse_args(argv)
    root = Path(args.root)
    aggregate: dict[str, Any] = {}
    # 目录集合由产物身份驱动（round06 问题6）：凡是带 best.json 的目录
    # 就是 tune 点——strategy-pp2/8/16/32 等拆分目录与后续新增策略一律
    # 覆盖，不再维护第二份硬编码名单。
    tune_dirs = sorted(
        path for path in root.iterdir()
        if path.is_dir() and (
            (path / "best.json").is_file()
            or (path / "responses.jsonl").is_file()
            or (path / "rounds.jsonl").is_file()
            or (path / "effective_config.yaml").is_file()))
    for tune_dir in tune_dirs:
        tuned = collect_tune(tune_dir)
        if tuned is not None:
            aggregate[tune_dir.name] = tuned
    for sweep_dir in sorted(root.glob("sweep-*")):
        rows = collect_sweep(sweep_dir)
        if rows:
            aggregate[sweep_dir.name] = rows
    out = Path(args.out) if args.out else root / "aggregate.json"
    out.write_text(json.dumps(aggregate, indent=2, ensure_ascii=False))
    roofline_out = Path(args.roofline_out) if args.roofline_out else None
    sweep_input = write_roofline_input(root, roofline_out)
    print(f"汇总: {out}")
    print(f"roofline 互证输入: {sweep_input}")
    for name, payload in aggregate.items():
        if isinstance(payload, dict):
            if "best" in payload:
                best = payload.get("best", {})
                print(f"  {name}: status={best.get('status')} "
                      f"score={best.get('score')} "
                      f"rounds={len(payload.get('rounds', []))}")
            else:
                print(f"  {name}: status={payload.get('status')} "
                      f"reason={str(payload.get('reason') or '')[:80]}")
        else:
            ok = sum(1 for r in payload if r["status"] == "success")
            print(f"  {name}: {ok}/{len(payload)} 点成功")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
