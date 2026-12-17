#!/usr/bin/env python3
"""从设备级 performance_counters 推导一档的设备对齐系数记录。

输入：设备仿真的 performance_counters.txt、in256 双档 sidecar 里该档的相位总量
与 M1 摘要。decode 档取全部 decode_N 行的均值，prefill 档取 prompt 行。
输出：可直接写进 tune YAML simulation.vendor_device_factors.<档位> 的记录 JSON
（schema 与 conf 的记录同构，loader 按
device_cycles ÷ analyzer_replicas×analyzer_cycles 重算校验）。

用法（先 source paths.json 的 pytorch_env_script）：
    python scripts/derive_prefill256_factor.py --stage decode \
        --counters <设备运行>/run/performance_counters.txt \
        --sidecar <genesim>/models/llama2_7b_vendor_phase_in256_pp32.json \
        [--out decode_factor.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

# 档位 → (设备计数文件里的行, 负载口径里的厂商图族)
_WORKLOAD = {"decode": (r"^decode_\d+:\s+(\d+) cycles", "decode"),
             "prefill": (r"^prompt:\s+(\d+) cycles", "prompt")}


def device_cycles_of(text: str, stage: str) -> tuple[float, int]:
    """设备计数文本 → (该档设备周期, 步数)；decode 档是多步均值。"""
    values = [int(value) for value in
              re.findall(_WORKLOAD[stage][0], text, re.M)]
    if not values:
        raise ValueError(f"设备计数里没有 {stage} 档的行（设备仿真未完成或格式变化）")
    return sum(values) / len(values), len(values)


def build_record(counters: Path, sidecar_path: Path, stage: str) -> dict:
    """按一份设备计数与同档 sidecar 组出完整的系数记录。"""
    text = counters.read_text()
    device_cycles, steps = device_cycles_of(text, stage)
    sidecar = json.loads(Path(sidecar_path).read_text())
    staged = {item["stage"]: item for item in
              sidecar["provenance"]["staged_profiles"]}
    profile = staged.get(stage) or {}
    m1_path = Path(profile["profile_json"]["path"])
    m1_sha = hashlib.sha256(m1_path.read_bytes()).hexdigest()
    if m1_sha != profile["profile_json"]["sha256"]:
        raise ValueError(f"M1 文件内容与 sidecar 登记摘要不一致：{m1_path}")
    analyzer_cycles = sum(
        phase["engine_cycles"] for phase in sidecar["vendor_phases"].values()
        if phase["stage"] == stage)
    hw = profile.get("hardware_context") or {}
    return {
        "factor": device_cycles / (32 * analyzer_cycles),
        "shape": profile["shape"],
        "engines_per_dpu": hw.get("engines_per_dpu", 4),
        "engine_spec": hw.get("engine_spec", "8k"),
        "workload": {"stage": stage, "graph": _WORKLOAD[stage][1],
                     "steps": steps},
        "device_cycles": device_cycles,
        "analyzer_cycles": analyzer_cycles,
        "analyzer_replicas": 32,
        "m1_sha256": m1_sha,
        "device_counters": {
            "path": str(counters.resolve()),
            "sha256": hashlib.sha256(counters.read_bytes()).hexdigest(),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=tuple(_WORKLOAD), default="prefill",
                        help="要推导的档位（默认 prefill）")
    parser.add_argument("--counters", required=True,
                        help="设备级 run 的 performance_counters.txt")
    parser.add_argument("--sidecar", required=True,
                        help="in256 双档 sidecar（取该档相位总量与 M1 摘要）")
    parser.add_argument("--out", default=None, help="记录 JSON 输出路径")
    args = parser.parse_args(argv)

    try:
        record = build_record(Path(args.counters), Path(args.sidecar),
                              args.stage)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    print(json.dumps(record, indent=1, ensure_ascii=False))
    print(f"{args.stage}: factor = {record['device_cycles']:.1f} ÷ "
          f"{record['analyzer_replicas']}×{record['analyzer_cycles']:.0f}"
          f" = {record['factor']:.5f}", file=sys.stderr)
    if args.out:
        Path(args.out).write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
        print(f"已写出：{args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
