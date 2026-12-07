#!/usr/bin/env python3
"""把 prefill@256 设备对齐系数记录写进 phase 域全部矩阵配置。

输入：derive_prefill256_factor.py 产出的记录 JSON。逐份 YAML 的
simulation.vendor_device_factors 增加 prefill 键（decode 记录保持不变）；
已带 prefill 记录的配置拒绝重复应用（幂等保护）。冒烟配置
（phase_smoke_*）不参与。

用法（先 source paths.json 的 pytorch_env_script）：
    python scripts/apply_prefill256_factor.py --record prefill256_factor.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parent.parent
_MATRIX = ("phase_bench_baseline.yaml", "phase_bench_single.yaml",
           "phase_bench_strategy_pp2.yaml", "phase_bench_strategy_pp8.yaml",
           "phase_bench_strategy_pp16.yaml", "phase_bench_strategy_pp32.yaml")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", required=True, help="prefill@256 系数记录 JSON")
    args = parser.parse_args(argv)

    record = json.loads(Path(args.record).read_text())
    missing = [key for key in ("factor", "shape", "device_cycles",
                               "analyzer_cycles", "m1_sha256",
                               "device_counters")
               if key not in record]
    if missing:
        print(f"错误：系数记录缺字段 {missing}", file=sys.stderr)
        return 1
    if abs(record["analyzer_cycles"] - 2620437.0) > 0.5:
        print(f"错误：analyzer_cycles={record['analyzer_cycles']} 与 in256 "
              "sidecar 的 prefill 档总量（2620437）不一致，记录不是本档的",
              file=sys.stderr)
        return 1

    tune_dir = _REPO / "examples" / "tune"
    names = list(_MATRIX) + sorted(
        p.name for p in tune_dir.glob("phase_sweep_*.yaml"))
    patched = 0
    for name in names:
        path = tune_dir / name
        cfg = yaml.safe_load(path.read_text())
        factors = cfg["simulation"]["vendor_device_factors"]
        if "prefill" in factors:
            print(f"跳过 {name}：已带 prefill 记录", file=sys.stderr)
            continue
        factors["prefill"] = record
        header = ""
        text = path.read_text()
        if text.startswith("#"):
            header = text[:text.index("version:")] if "version:" in text \
                else text
        path.write_text(header + yaml.safe_dump(
            cfg, sort_keys=False, allow_unicode=True))
        patched += 1
    print(f"已把 prefill@256 系数写进 {patched}/{len(names)} 份配置")
    return 0


if __name__ == "__main__":
    sys.exit(main())
