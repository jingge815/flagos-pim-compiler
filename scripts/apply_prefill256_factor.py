#!/usr/bin/env python3
"""把一档的设备对齐系数记录写进 phase 域全部泳道配置。

输入：derive_prefill256_factor.py 产出的记录 JSON。逐份 YAML 的
simulation.vendor_device_factors 把该档记录整体替换成新记录（另一档不动），
换 M1 或换设备运行后重新回填就走这里。冒烟配置（phase_smoke_*）不参与。

用法（先 source paths.json 的 pytorch_env_script）：
    python scripts/apply_prefill256_factor.py --stage prefill --record prefill256_factor.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parent.parent
# in256 双档代价表各档的相位总量：逐层实测与放置无关，各策略的表相同。
_STAGE_TOTALS = {"prefill": 2620437.0, "decode": 1043458.0}
_RECORD_KEYS = ("factor", "shape", "device_cycles", "analyzer_cycles",
                "m1_sha256", "device_counters")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", required=True, help="系数记录 JSON")
    parser.add_argument("--stage", choices=tuple(_STAGE_TOTALS), default="prefill",
                        help="要回填的档位（默认 prefill）")
    parser.add_argument("--tune-dir", type=Path, default=_REPO / "examples" / "tune",
                        help="调优配置目录")
    parser.add_argument("--config", type=Path, action="append",
                        help="只回填指定配置，可重复；用于各自标定的prompt窗口")
    args = parser.parse_args(argv)

    record = json.loads(Path(args.record).read_text())
    missing = [key for key in _RECORD_KEYS if key not in record]
    if missing:
        print(f"错误：系数记录缺字段 {missing}", file=sys.stderr)
        return 1
    paths = (args.config if args.config else [
        path for pattern in ("phase_bench_*.yaml", "phase_sweep_*.yaml")
        for path in sorted(args.tune_dir.glob(pattern))])
    prepared = []
    for path in paths:
        text = path.read_text()
        cfg = yaml.safe_load(text)
        # 拟合链泳道不挂厂商相位代价表，没有设备系数记录，不在回填范围内。
        if "vendor_device_factors" not in cfg["simulation"]:
            continue
        if args.config:
            sidecar_ref = cfg["simulation"].get("vendor_phase_file")
            if not sidecar_ref:
                print(f"错误：{path} 没有 vendor_phase_file，不能核对形状", file=sys.stderr)
                return 1
            sidecar_path = Path(sidecar_ref)
            if not sidecar_path.is_absolute():
                sidecar_path = path.parent / sidecar_path
            sidecar = json.loads(sidecar_path.read_text())
            profile = next(item for item in sidecar["provenance"]["staged_profiles"]
                           if item["stage"] == args.stage)
            expected = sum(phase["engine_cycles"]
                           for phase in sidecar["vendor_phases"].values()
                           if phase["stage"] == args.stage)
            if profile["shape"] != record["shape"]:
                print(f"错误：{path} 的 {args.stage} 形状与系数记录不一致",
                      file=sys.stderr)
                return 1
        else:
            expected = _STAGE_TOTALS[args.stage]
        if abs(record["analyzer_cycles"] - expected) > 0.5:
            print(f"错误：analyzer_cycles={record['analyzer_cycles']} 与 {path} "
                  f"引用的 {args.stage} 档总量（{expected:.0f}）不一致",
                  file=sys.stderr)
            return 1
        prepared.append((path, text, cfg))

    # 全部输入先验完再写，任何形状不符都不会留下部分更新的配置集合。
    written = []
    for path, text, cfg in prepared:
        cfg["simulation"]["vendor_device_factors"][args.stage] = record
        header = ""
        if text.startswith("#"):
            header = text[:text.index("version:")] if "version:" in text else text
        path.write_text(header + yaml.safe_dump(
            cfg, sort_keys=False, allow_unicode=True))
        written.append(path.name)
    scope = "指定prompt配置" if args.config else "in256全档"
    print(f"已把 {args.stage} 设备对齐系数写进 {len(written)} 份配置（{scope}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
