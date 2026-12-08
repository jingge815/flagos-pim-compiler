#!/usr/bin/env python3
"""整图链路对账：billing 清单对整图文件与成本报告逐项核对。

输入 run_dir 与可选的 placement.json（主链产物束内、带 whole_graph 登记的
sidecar；不传则按 run_dir/artifacts 找），以及 run_dir/results_whole/ 下的
whole_graph_billing.json 与 summary.json，输出
whole_graph_compare.json。四组条目：prefill 包络、decode 块阶梯、组宽、
成本守恒；通信对账基准是整图文件里的 pim.collective 全集（placement 的
collectives 清单缺 all_reduce，不能当基准）。任何失配或静默零成本都让
脚本以非零码退出。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_NODE_RE = re.compile(r"pim\.node @op(\d+) = @([\w-]+) \{([^}]*)\}")
_COLLECTIVE_RE = re.compile(r"pim\.collective @c\d+ \{([^}]*)\}")
_KV_SLOT_RE = re.compile(r"pim\.kv-slot-tokens = (\d+)")
_MOE_EXPERTS_RE = re.compile(r"pim\.moe-num-experts = (\d+)")
_MOE_TOPK_RE = re.compile(r"pim\.moe-top-k = (\d+)")
_WIDTH_MAX_RE = re.compile(r"pim\.group-width-max = (\d+)")


def _comm_fields(attrs: str) -> dict:
    """通信条目属性面：type/nbytes/dpus/after/expert_id（MoE 对账用）。"""
    expert = re.search(r"expert_id = (\d+)", attrs)
    return {
        "type": re.search(r'type = "(\w+)"', attrs).group(1),
        "nbytes": int(re.search(r"nbytes = (\d+)", attrs).group(1)),
        "dpus": [int(d) for d in re.search(
            r"dpus = \[([\d, ]*)\]", attrs).group(1).split(",") if d.strip()],
        "after": re.search(r"after = ([^,}]+)", attrs).group(1).strip(),
        "expert_id": int(expert.group(1)) if expert else -1,
    }


def _node_table(text: str) -> dict:
    """节点属性面：op_id -> (模板, layer, m, h, expert_id)。"""
    table = {}
    for op, tmpl, attrs in _NODE_RE.findall(text):
        layer = int(re.search(r"layer = (-?\d+)", attrs).group(1))
        shapes = re.search(r'shapes = "(\d+)x(\d+)', attrs)
        expert = re.search(r"expert_id = (\d+)", attrs)
        table[int(op)] = (
            tmpl, layer,
            int(shapes.group(1)) if shapes else 0,
            int(shapes.group(2)) if shapes else 0,
            int(expert.group(1)) if expert else -1)
    return table


def _group(ok: bool, **extra) -> dict:
    return {"ok": bool(ok), "mismatches": [], **extra}


def _isclose(a: float, b: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)


def _load_inputs(run_dir: Path, placement: Path | None = None) -> dict:
    """从 run_dir 找齐对账输入：整图两件、报告、billing 与 summary。

    placement 是主链产物束内的 placement.json（束改名后 run_dir/artifacts
    不再落产物）；不传时按 run_dir/artifacts 找，供独立调用与旧布局。"""
    if placement is not None:
        sidecar_file = Path(placement)
    else:
        artifacts = sorted((run_dir / "artifacts").glob("*_placement.json"))
        if len(artifacts) != 1:
            raise SystemExit(
                f"run_dir/artifacts 下应恰有一份 placement.json，实际 "
                f"{[p.name for p in artifacts]}")
        sidecar_file = artifacts[0]
    sidecar = json.loads(sidecar_file.read_text())
    registered = sidecar.get("whole_graph")
    if not registered:
        raise SystemExit(
            f"{sidecar_file.name} 没有 whole_graph 登记：导出时没开 "
            "--emit-whole-graph")
    texts = {}
    for phase in ("prefill", "decode"):
        path = sidecar_file.parent / registered[f"{phase}_path"]
        if not path.is_file():
            raise SystemExit(f"整图文件不存在：{path}")
        texts[phase] = path.read_text()
    report_path = sidecar_file.parent / registered["report_path"]
    if not report_path.is_file():
        raise SystemExit(f"整图成本报告不存在：{report_path}")
    billing_path = run_dir / "results_whole" / "whole_graph_billing.json"
    summary_path = run_dir / "results_whole" / "summary.json"
    for path in (billing_path, summary_path):
        if not path.is_file():
            raise SystemExit(f"整图仿真产物不存在：{path}")
    return {
        "texts": texts,
        "report": json.loads(report_path.read_text()),
        "billing": json.loads(billing_path.read_text()),
        "summary": json.loads(summary_path.read_text()),
    }


def _check_prefill_envelope(inputs: dict) -> dict:
    """prefill 包络全额：billing 静态值对报告模板成本，逐算子核对。

    MOE_DISPATCH（模板 "-"）没有报告条目，静态成本按 dispatch 写入量
    公式在 moe_billing 组复核，这里跳过。
    """
    group = _group(True, checked=0)
    node_of = {int(op): tmpl
               for op, tmpl, _attrs in _NODE_RE.findall(
                   inputs["texts"]["prefill"])}
    table = inputs["report"]["prefill"]
    entries = [e for e in inputs["billing"]["entries"]
               if e.get("phase") == "prefill" and "comm" not in e]
    if not entries:
        group["mismatches"].append(
            {"detail": "billing 没有任何 prefill 条目"})
    by_op = {}
    for entry in entries:
        by_op.setdefault(int(entry["op_id"]), []).append(entry)
    for op_id, op_entries in sorted(by_op.items()):
        tmpl = node_of.get(op_id)
        if tmpl == "-" or tmpl is None or tmpl not in table:
            if tmpl == "-":
                continue
            group["mismatches"].append(
                {"op_id": op_id, "detail": "prefill 图里没有这个节点"})
            continue
        want_bytes = table[tmpl]["bytes"]
        want_flops = table[tmpl]["flops"]
        for entry in op_entries:
            group["checked"] += 1
            if not _isclose(entry["static_bytes"], want_bytes):
                group["mismatches"].append({
                    "op_id": op_id, "detail": (
                        f"static_bytes {entry['static_bytes']} != 报告 "
                        f"{want_bytes}")})
            if not _isclose(entry.get("static_flops", float("nan")),
                            want_flops):
                group["mismatches"].append({
                    "op_id": op_id, "detail": (
                        f"static_flops {entry.get('static_flops')} != 报告 "
                        f"{want_flops}")})
    counts = {
        op_id: sum(int(v.get("member_count", 1)) for v in op_entries)
        for op_id, op_entries in by_op.items()}
    if len(set(counts.values())) > 1:
        group["mismatches"].append({
            "detail": "各算子的 prefill 前向数不一致（组条目按 "
                      f"member_count 求和）：{sorted(set(counts.values()))}"})
    missing = sorted(
        op for op, tmpl in node_of.items() if tmpl != "-" and op not in by_op)
    if missing:
        group["mismatches"].append({
            "op_ids": missing, "detail": "prefill 图的节点没有计费条目"})
    group["ok"] = not group["mismatches"]
    return group


def _check_decode_block_ladder(inputs: dict) -> dict:
    """decode 块阶梯：blocks 必须等于 ceil(hist_tokens / kv-slot-tokens)。"""
    match = _KV_SLOT_RE.search(inputs["texts"]["decode"])
    if match is None:
        raise SystemExit("decode 整图缺 pim.kv-slot-tokens 属性")
    unit = int(match.group(1))
    group = _group(True, kv_slot_tokens=unit, checked=0)
    for entry in inputs["billing"]["entries"]:
        if "blocks" not in entry:
            continue
        group["checked"] += 1
        hist = entry.get("hist_tokens")
        if hist is None:
            group["mismatches"].append({
                "op_id": entry.get("op_id"),
                "detail": "带 blocks 的条目没有 hist_tokens，无法复核阶梯"})
            continue
        want = max(1, math.ceil(int(hist) / unit))
        if int(entry["blocks"]) != want:
            group["mismatches"].append({
                "op_id": entry.get("op_id"), "detail": (
                    f"blocks {entry['blocks']} != ceil({hist}/{unit})={want}")})
    group["ok"] = not group["mismatches"]
    return group


def _check_group_width(inputs: dict) -> dict:
    """组宽：每个 decode 算子的行数合计等于各请求 decode 步数之和。"""
    steps = inputs["summary"].get("decode_steps_per_request") or {}
    expected_rows = sum(int(v) for v in steps.values())
    group = _group(True, expected_rows=expected_rows, checked=0)
    width_max_match = re.search(
        r"pim\.group-width-max = (\d+)", inputs["texts"]["decode"])
    width_max = int(width_max_match.group(1)) if width_max_match else None
    by_op = Counter()
    for entry in inputs["billing"]["entries"]:
        if entry.get("phase") != "decode" or "comm" in entry:
            continue
        width = int(entry.get("group_width", 0))
        group["checked"] += 1
        if width < 1 or (width_max is not None and width > width_max):
            group["mismatches"].append({
                "op_id": entry.get("op_id"), "detail": (
                    f"group_width {width} 越界 [1, {width_max}]")})
        by_op[int(entry["op_id"])] += width
    for op_id, rows in sorted(by_op.items()):
        if rows != expected_rows:
            group["mismatches"].append({
                "op_id": op_id, "detail": (
                    f"行数合计 {rows} != 请求行数 {expected_rows}")})
    if not by_op:
        group["mismatches"].append({"detail": "billing 没有任何 decode 条目"})
    group["ok"] = not group["mismatches"]
    return group


def _check_conservation(inputs: dict) -> dict:
    """守恒：报告逐模板 flops/bytes × instances 对 billing 静态合计。

    MOE_DISPATCH（模板 "-"）没有报告条目（静态成本走 moe_billing 组的
    写入量公式），两端都跳过。
    """
    group = _group(True, silent_zero_cost=[])
    billing_of = {}
    for entry in inputs["billing"]["entries"]:
        if "comm" in entry:
            continue
        billing_of.setdefault((entry["phase"], int(entry["op_id"])), entry)
    node_of = {
        phase: {int(op): tmpl
                for op, tmpl, _attrs in _NODE_RE.findall(text)}
        for phase, text in inputs["texts"].items()}
    for phase in ("prefill", "decode"):
        table = inputs["report"][phase]
        for tmpl, entry in sorted(table.items()):
            if (entry["flops"] == 0 and entry["bytes"] == 0
                    and entry["instances"] > 0):
                group["silent_zero_cost"].append({
                    "phase": phase, "template": tmpl,
                    "instances": entry["instances"]})
        for op_id, tmpl in sorted(node_of[phase].items()):
            billed = billing_of.get((phase, op_id))
            if billed is None or tmpl not in table or tmpl == "-":
                continue
            want = table[tmpl]
            if not _isclose(billed["static_bytes"], want["bytes"]) or \
                    not _isclose(billed.get("static_flops", float("nan")),
                                 want["flops"]):
                group["mismatches"].append({
                    "phase": phase, "op_id": op_id, "detail": (
                        f"billing 静态成本与报告模板 @{tmpl} 不一致")})
        report_flops = sum(e["flops"] * e["instances"]
                           for e in table.values())
        report_bytes = sum(e["bytes"] * e["instances"]
                           for e in table.values())
        billed_ops = {op for (ph, op) in billing_of if ph == phase
                      and node_of[phase].get(op) != "-"}
        billing_flops = sum(billing_of[(phase, op)]["static_flops"]
                            for op in billed_ops)
        billing_bytes = sum(billing_of[(phase, op)]["static_bytes"]
                            for op in billed_ops)
        group[f"{phase}_report_flops"] = report_flops
        group[f"{phase}_billing_flops"] = billing_flops
        group[f"{phase}_report_bytes"] = report_bytes
        group[f"{phase}_billing_bytes"] = billing_bytes
        if not _isclose(report_flops, billing_flops) or \
                not _isclose(report_bytes, billing_bytes):
            group["mismatches"].append({
                "phase": phase, "detail": (
                    f"报告合计 flops={report_flops} bytes={report_bytes} 与 "
                    f"billing 合计 flops={billing_flops} "
                    f"bytes={billing_bytes} 不一致")})
    group["ok"] = not group["mismatches"] and not group["silent_zero_cost"]
    return group


def _check_communication(inputs: dict) -> dict:
    """通信全集：整图文件的 pim.collective 与 billing 通信条目互相覆盖。

    MoE 两层扩展：逐专家通信条目按 (type, nbytes, expert_id) 三元组覆盖
    核对；合并组激活后通信每合并组计一条（原每行一条），decode 的条目数
    按文件同款条数 f 界于 [f*ceil(行数/B), f*行数]。
    """
    group = _group(True, checked=0)
    steps = inputs["summary"].get("decode_steps_per_request") or {}
    rows = sum(int(v) for v in steps.values())
    width_match = _WIDTH_MAX_RE.search(inputs["texts"]["decode"])
    width_max = int(width_match.group(1)) if width_match else None
    for phase in ("prefill", "decode"):
        file_comms = [_comm_fields(attrs) for attrs in _COLLECTIVE_RE.findall(
            inputs["texts"][phase])]
        billed = [e["comm"] for e in inputs["billing"]["entries"]
                  if e.get("phase") == phase and "comm" in e]
        file_set = {(c["type"], c["nbytes"]) for c in file_comms}
        billed_set = {(c["type"], int(c["nbytes"])) for c in billed}
        group["checked"] += len(billed)
        for item in sorted(file_set - billed_set):
            group["mismatches"].append({
                "phase": phase, "type": item[0], "nbytes": item[1],
                "detail": "整图里的通信条目没有进 billing"})
        for item in sorted(billed_set - file_set):
            group["mismatches"].append({
                "phase": phase, "type": item[0], "nbytes": item[1],
                "detail": "billing 里的通信条目不在整图全集里"})
        # 逐专家覆盖：文件侧带 expert_id 的条目与 billing 的专家条目对上。
        file_expert = {(c["type"], c["nbytes"], c["expert_id"])
                       for c in file_comms if c["expert_id"] >= 0}
        billed_expert = {
            (c["type"], int(c["nbytes"]), int(c.get("expert_id", -1)))
            for c in billed if c.get("expert_id", -1) >= 0}
        for item in sorted(file_expert - billed_expert):
            group["mismatches"].append({
                "phase": phase, "type": item[0], "nbytes": item[1],
                "expert_id": item[2],
                "detail": "整图里的逐专家通信条目没有进 billing"})
        for item in sorted(billed_expert - file_expert):
            group["mismatches"].append({
                "phase": phase, "type": item[0], "nbytes": item[1],
                "expert_id": item[2],
                "detail": "billing 里的专家通信条目不在整图全集里"})
        if phase != "decode" or width_max is None or rows <= 0:
            continue
        # 合并组数界：同款条目数 f，billing 条数应在 f*ceil(rows/B) 与
        # f*rows 之间（全合并最少、逐行最多）。
        from collections import Counter as _Counter
        file_count = _Counter((c["type"], c["nbytes"]) for c in file_comms)
        billed_count = _Counter(
            (c["type"], int(c["nbytes"])) for c in billed)
        for item, f in sorted(file_count.items()):
            low, high = f * max(1, -(-rows // width_max)), f * rows
            c = billed_count.get(item, 0)
            if not low <= c <= high:
                group["mismatches"].append({
                    "phase": phase, "type": item[0], "nbytes": item[1],
                    "detail": f"decode 通信条目数 {c} 不在合并组数界 "
                    f"[{low}, {high}]（文件同款 {f} 条、行数 {rows}、"
                    f"B={width_max}）"})
    group["ok"] = not group["mismatches"]
    return group


def _check_moe_billing(inputs: dict) -> dict:
    """MoE 计费：专家行数恒等、逐条公式与 dispatch 静态成本复核。"""
    group = _group(True, checked=0)
    experts_match = _MOE_EXPERTS_RE.search(inputs["texts"]["decode"])
    nodes = {phase: _node_table(text)
             for phase, text in inputs["texts"].items()}
    expert_entries = [e for e in inputs["billing"]["entries"]
                      if "k_e" in e]
    dispatch_entries = [
        e for e in inputs["billing"]["entries"]
        if "comm" not in e and nodes[e["phase"]].get(
            int(e["op_id"]), ("",))[0] == "-"]
    if experts_match is None:
        if expert_entries or dispatch_entries:
            group["mismatches"].append({
                "detail": "整图没有 pim.moe-num-experts，billing 却有 "
                "专家/dispatch 条目"})
        group["ok"] = not group["mismatches"]
        return group
    experts = int(experts_match.group(1))
    top_k = int(_MOE_TOPK_RE.search(inputs["texts"]["decode"]).group(1))
    share = min(1.0, top_k / experts)

    def reduces_of(text: str) -> dict:
        """layer -> [归约条目]（after=layer<N>、非专家 all_reduce）。"""
        table: dict = {}
        for attrs in _COLLECTIVE_RE.findall(text):
            fields = _comm_fields(attrs)
            anchor = re.fullmatch(r"layer(-?\d+)", fields["after"])
            if (fields["type"] != "all_reduce"
                    or fields["expert_id"] >= 0 or anchor is None):
                continue
            table.setdefault(int(anchor.group(1)), []).append(fields)
        return table

    reduces = {phase: reduces_of(text)
               for phase, text in inputs["texts"].items()}
    total_k_e = 0.0
    for entry in expert_entries:
        group["checked"] += 1
        phase = entry["phase"]
        _tmpl, _layer, m, _h, node_expert = nodes[phase][int(entry["op_id"])]
        members = max(1, int(entry.get("member_count", 1)))
        want_hit = 1.0 - (1.0 - share) ** members
        want_k = share * (
            m if phase == "prefill" else int(entry["group_width"]))
        if node_expert != int(entry.get("expert_id", -1)):
            group["mismatches"].append({
                "phase": phase, "op_id": entry["op_id"], "detail":
                f"billing expert_id={entry.get('expert_id')} != 节点的 "
                f"{node_expert}"})
        if not _isclose(entry["k_e"], want_k) or not _isclose(
                entry["hit"], want_hit):
            group["mismatches"].append({
                "phase": phase, "op_id": entry["op_id"], "detail":
                f"k_e/hit {entry['k_e']}/{entry['hit']} != 公式值 "
                f"{want_k}/{want_hit}（share={share}）"})
        if phase == "decode":
            total_k_e += float(entry["k_e"])
    steps = inputs["summary"].get("decode_steps_per_request") or {}
    rows = sum(int(v) for v in steps.values())
    expert_nodes = sum(
        1 for _t, _l, _m, _h, e in nodes["decode"].values() if e >= 0)
    if expert_nodes and not _isclose(
            total_k_e, expert_nodes * share * rows):
        group["mismatches"].append({
            "detail": f"decode Σk_e={total_k_e} != 专家节点数×行占比×总行数 "
            f"（{expert_nodes}×{share}×{rows}，top-{top_k} 路由恒等式）"})
    for entry in dispatch_entries:
        group["checked"] += 1
        phase = entry["phase"]
        _tmpl, layer, t, h, _e = nodes[phase][int(entry["op_id"])]
        matched = [c for c in reduces[phase].get(layer, [])
                   if c["nbytes"] == t * h * 2]
        if len(matched) != 1:
            group["mismatches"].append({
                "phase": phase, "op_id": entry["op_id"], "detail":
                f"层 {layer} 的 MoE 归约条目定位到 {len(matched)} 条"
                f"（应恰 1 条），dispatch 静态成本无法复核"})
            continue
        want = len(matched[0]["dpus"]) * (
            10 * experts * t + matched[0]["nbytes"])
        if not _isclose(entry["static_bytes"], want):
            group["mismatches"].append({
                "phase": phase, "op_id": entry["op_id"], "detail":
                f"dispatch 静态字节 {entry['static_bytes']} != "
                f"D*(10*E*t+acc)={want}"})
    group["ok"] = not group["mismatches"]
    return group


def compare_whole_graph(run_dir: Path, placement: Path | None = None) -> dict:
    """跑四组对账并汇总，返回报告字典（不抛错，ok 字段给结论）。"""
    run_dir = Path(run_dir)
    inputs = _load_inputs(run_dir, placement)
    report = {
        "run_dir": str(run_dir),
        "prefill_envelope": _check_prefill_envelope(inputs),
        "decode_block_ladder": _check_decode_block_ladder(inputs),
        "group_width": _check_group_width(inputs),
        "conservation": _check_conservation(inputs),
        "communication": _check_communication(inputs),
        "moe_billing": _check_moe_billing(inputs),
    }
    report["ok"] = all(report[name]["ok"] for name in (
        "prefill_envelope", "decode_block_ladder", "group_width",
        "conservation", "communication", "moe_billing"))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="run_full_pipeline 的运行目录")
    parser.add_argument(
        "placement", nargs="?", default=None,
        help="产物束内的 placement.json；缺省按 run_dir/artifacts 找")
    args = parser.parse_args()
    report = compare_whole_graph(
        Path(args.run_dir),
        Path(args.placement) if args.placement else None)
    out = Path(args.run_dir) / "whole_graph_compare.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    for name in ("prefill_envelope", "decode_block_ladder", "group_width",
                 "conservation", "communication", "moe_billing"):
        status = "PASS" if report[name]["ok"] else "FAIL"
        print(f"[{status}] {name}")
        for mismatch in report[name]["mismatches"][:5]:
            print(f"    {mismatch}")
        for silent in report[name].get("silent_zero_cost", [])[:5]:
            print(f"    静默零成本: {silent}")
    print(f"对账报告: {out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
