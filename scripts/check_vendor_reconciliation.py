#!/usr/bin/env python3
"""vendor phase 计价对账：核对泳道结果与厂商设备仿真器的周期计数。

用法：
    python scripts/check_vendor_reconciliation.py --lane <泳道根目录>

读取泳道的结果目录（调优与策略泳道取 best.json 的 paths.sim_dir，
扫描泳道取 sweep.jsonl 的单点记录）、results/run_manifest.json、
results/summary.json 与清单登记的 vendor phase 代价表，做三项核对，
任一项超差退出码为 1：
  1. 代价来源闭合：清单台账 price_source 四类计数之和等于模型算子数；
  2. 厂商周期对账：代价表全部算子 decode 档周期之和乘设备对齐系数，
     与厂商设备仿真器的每 token 周期计数相差不超过 2%；
  3. 每 token 时间：单请求且无张量并行分片的泳道，实测每 token 时间与
     逐算子时延之和相差不超过 5%；其余泳道跳过该项。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contracts.vendor_phase import PRICE_SOURCES  # noqa: E402

CYCLE_TOLERANCE = 0.02
TPOT_TOLERANCE = 0.05


def _load(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text())


def decode_seconds(sidecar: Dict[str, Any], factor: float,
                   scaling: Dict[str, Any]) -> float:
    """逐算子 decode 档时延之和（秒），换算规则同 genesim：厂商周期的
    计算分量随时钟缩放、搬运分量随带宽缩放；公式算子取计算周期加净字节。"""
    hardware = next(item["hardware_context"]
                    for item in sidecar["provenance"]["staged_profiles"]
                    if item["stage"] == "decode")
    period_ns = float(
        sidecar["provenance"]["configuration"]["cycle_period_ns"])
    compile_mhz = float(hardware["frequency_mhz"])
    frequency = float(scaling.get("frequency_mhz", compile_mhz))
    compile_bw = float(hardware["ddr_bytes_per_cycle"]) * compile_mhz / 1000.0
    bandwidth = float(scaling.get("ddr_bandwidth_gbs", compile_bw))
    total = 0.0
    for entry in sidecar["operators"].values():
        agg = (entry.get("stages") or {}).get("decode")
        if agg:
            engine = agg["engine_cycles"] * factor
            w_dma = (min(1.0, agg["dma_cycles"] * factor / engine)
                     if engine > 0 else 0.0)
            total += engine * period_ns * 1e-9 * (
                (1.0 - w_dma) * compile_mhz / frequency
                + w_dma * compile_bw / bandwidth)
        term = ((entry.get("price") or {}).get("stages") or {}).get("decode")
        if term:
            total += (term["compute_cycles"] * factor * period_ns * 1e-9
                      * compile_mhz / frequency
                      + term["net_bytes"] / (bandwidth * 1e9))
    return total


def _sim_dir(lane: Path) -> Path:
    """结果目录：调优与策略泳道取 best.json，扫描泳道取单点记录。"""
    best = lane / "best.json"
    if best.is_file():
        return Path(_load(best)["paths"]["sim_dir"])
    points = [json.loads(line)
              for line in (lane / "sweep.jsonl").read_text().splitlines()
              if line.strip()]
    done = [point for point in points
            if point.get("status") == "success" and point.get("sim_dir")]
    if len(done) != 1:
        raise ValueError(f"{lane.name}: 扫描泳道有 {len(done)} 个成功点，"
                         "对账要求恰好一个")
    return Path(done[0]["sim_dir"])


def _report(name: str, value: str, expected: str, deviation: float,
            tolerance: float) -> bool:
    ok = deviation <= tolerance
    print(f"{name}：实测 {value}，期望 {expected}，偏差 {deviation:.2%}，"
          f"容差 {tolerance:.0%}，{'通过' if ok else '未通过'}")
    return ok


def reconcile(lane: Path) -> List[str]:
    """对一个泳道根目录做三项核对并打印结果，返回未通过的说明。"""
    sim = _sim_dir(lane)
    manifest = _load(sim / "results" / "run_manifest.json")
    summary = _load(sim / "results" / "summary.json")
    ledger = manifest["vendor_phase_consumption"]
    raw = Path(ledger["path"]).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != ledger.get("sha256"):
        print(f"代价表摘要 {digest[:12]}… 与清单登记的 "
              f"{str(ledger.get('sha256'))[:12]}… 不一致：对账对象不是仿真"
              "消费的那一份")
        return [f"{lane.name}: 代价表摘要与清单登记不一致"]
    sidecar = json.loads(raw)
    scheduler = manifest["resolved_config"]["scheduler"]
    failures: List[str] = []

    source = ledger.get("price_source") or {}
    counts = [source.get(key) for key in PRICE_SOURCES]
    model_operators = (ledger.get("coverage") or {}).get("model_operators")
    closed = (all(isinstance(c, int) and not isinstance(c, bool) and c >= 0
                  for c in counts)
              and isinstance(model_operators, int)
              and sum(counts) == model_operators)
    print(f"代价来源闭合：四类计数 {counts}，模型算子数 {model_operators}，"
          f"{'通过' if closed else '未通过'}")
    if not closed:
        failures.append(f"{lane.name}: 代价来源计数不闭合")

    record = scheduler["vendor_device_factors"]["decode"]
    factor = float(record["factor"])
    cycles = sum(
        (entry.get("stages") or {}).get("decode", {}).get("engine_cycles", 0.0)
        for entry in sidecar["operators"].values()) * factor
    device_cycles = float(record["device_cycles"])
    cycle_deviation = abs(cycles - device_cycles) / device_cycles
    if not _report("厂商周期对账", f"{cycles:.1f} 周期",
                   f"设备仿真器 {device_cycles:.1f} 周期", cycle_deviation,
                   CYCLE_TOLERANCE):
        failures.append(f"{lane.name}: 厂商周期与设备仿真器计数相差 "
                        f"{cycle_deviation:.2%}")

    shards = (ledger.get("execution_graph") or {}).get("expanded_shards")
    # 0 号 VPU 是主机入口/出口，其余是计算 DPU；只有一个计算 DPU 时
    # 每 token 时间才等于逐算子之和，流水线泳道另含跨级搬运。
    placement = _load(Path(scheduler["effective_placement_file"]))
    compute_dpus = len({int(target["vpu_id"])
                        for target in placement["targets"]}) - 1
    if (shards or summary.get("completed_requests") != 1
            or compute_dpus > 1):
        print(f"每 token 时间：张量并行分片 {shards} 个、完成请求 "
              f"{summary.get('completed_requests')} 个、计算 DPU "
              f"{compute_dpus} 个，不等于逐算子之和，跳过")
    else:
        expected = decode_seconds(
            sidecar, factor, scheduler.get("vendor_phase_scaling") or {})
        measured = float(summary["average_mean_tpot_s"])
        tpot_deviation = abs(measured - expected) / expected
        if not _report("每 token 时间", f"{measured * 1e3:.3f} 毫秒",
                       f"逐算子之和 {expected * 1e3:.3f} 毫秒",
                       tpot_deviation, TPOT_TOLERANCE):
            failures.append(f"{lane.name}: 每 token 时间与逐算子之和相差 "
                            f"{tpot_deviation:.2%}")
    return failures


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", required=True,
                        help="泳道根目录（含 best.json）")
    args = parser.parse_args(argv)
    failures = reconcile(Path(args.lane))
    for failure in failures:
        print(f"未通过：{failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
