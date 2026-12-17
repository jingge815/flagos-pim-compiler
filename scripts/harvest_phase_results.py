#!/usr/bin/env python3
"""收割 phase 域矩阵结果：从 baseline/sweep-* 产物提取指标并生成对比表。

每个泳道按 best.json/sweep.jsonl 记录声明的身份选中 attempt（复用聚合器
_selected_attempt，多 attempt 未声明即报不可判定），取其 results/summary.json，
与基线逐指标求差，输出 Markdown 表（stdout 或 -o 文件）。供 techdoc
报告的数据节直接引用。
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.aggregate_ceva_bench import _find_summary, _selected_attempt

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

# 批量扫描泳道：基线 pp32 配置只换并发请求数（B=1 与 B=64 见 single 与 baseline）。
BATCH_DIRS = [(f"batch-{b}", f"B={b}") for b in (2, 4, 8, 16, 32, 128)]

# 摘要键 -> (表头, 数值变换)
METRICS = [
    ("total_time_s", "总时延(s)", lambda v: f"{v:.2f}"),
    ("average_mean_tpot_s", "TPOT(ms)", lambda v: f"{v * 1e3:.1f}"),
    ("average_ttft_s", "TTFT(s)", lambda v: f"{v:.2f}"),
    ("throughput_tokens_per_s", "全词元(tok/s)", lambda v: f"{v:.1f}"),
    ("throughput_output_tokens_per_s", "输出词元(tok/s)", lambda v: f"{v:.1f}"),
    ("pipeline_utilization", "流水利用率", lambda v: f"{v * 100:.1f}%"),
    ("communication_time_s", "通信服务(s)", lambda v: f"{v:.1f}"),
    ("memory_service_time_s", "访存服务(s)", lambda v: f"{v:.1f}"),
]
# 求相对差%的指标（越小越好）
DELTA_KEYS = ("total_time_s", "average_mean_tpot_s")


def lane_summary(lane_dir: Path):
    """取一条泳道的结果 summary：选中判据复用聚合器（round21 问题5）。

    tune 泳道消费 best.json 声明的 paths.sim_dir；扫描泳道消费
    sweep.jsonl 最后一行（最新扫描点）声明的 sim_dir。多 attempt 未声明
    身份时与聚合器同口径报不可判定——目录排序不是结果身份，
    attempt-10 会排在 attempt-9 之前，字典序取最新会选错行。
    """
    best_path = lane_dir / "best.json"
    if best_path.is_file():
        best = json.loads(best_path.read_text())
        sim_key = best.get("sim_key")
        if not sim_key:
            return None
        declared = (best.get("paths") or {}).get("sim_dir") or None
        return _find_summary(_selected_attempt(
            lane_dir / "sim" / str(sim_key), str(sim_key), declared))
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
    return _find_summary(_selected_attempt(
        lane_dir / "sim" / str(row["sim_key"]), str(row["sim_key"]),
        row.get("sim_dir") or None))


def fmt_delta(base, cur, key):
    if key not in DELTA_KEYS or base.get(key) in (None, 0):
        return ""
    rel = (cur[key] / base[key] - 1.0) * 100.0
    return f"{rel:+.1f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-o", "--output", default=None, help="输出 md 文件（缺省 stdout）")
    args = ap.parse_args()

    lanes = []
    for d in sorted(ROOT.iterdir() if ROOT.exists() else []):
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
    for dname, label in STRATEGY_DIRS:
        s = lane_summary(ROOT / dname)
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
        s = base if dname == "baseline" else lane_summary(ROOT / dname)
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
    out = "\n".join(lines) + "\n"
    if args.output:
        Path(args.output).write_text(out)
        print(f"写入 {args.output}")
    else:
        print(out)


if __name__ == "__main__":
    main()
