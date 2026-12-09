#!/usr/bin/env python3
"""从设备级 performance_counters 推导 prefill@256 档的设备对齐系数记录。

输入：ours_in256_dev 设备仿真的 performance_counters.txt（prompt 行）、
in256 sidecar 的 prefill 档 phase 总量与 M1 摘要。输出：可直接写进
tune YAML simulation.vendor_device_factors.prefill 的记录 JSON
（schema 与 conf 的 decode/prefill 记录同构，loader 按
device_cycles ÷ analyzer_replicas×analyzer_cycles 重算校验）。

用法（先 source paths.json 的 pytorch_env_script）：
    python scripts/derive_prefill256_factor.py \
        --counters /data/fjg/ceva/runs/ours_in256_dev/run/performance_counters.txt \
        --sidecar <genesim>/models/llama2_7b_vendor_phase_in256.json \
        [--out prefill256_factor.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counters", required=True,
                        help="设备级 run 的 performance_counters.txt")
    parser.add_argument("--sidecar", required=True,
                        help="in256 双档 sidecar（取 prefill 档总量与 M1 摘要）")
    parser.add_argument("--out", default=None, help="记录 JSON 输出路径")
    args = parser.parse_args(argv)

    counters = Path(args.counters)
    text = counters.read_text()
    match = re.search(r"^prompt:\s+(\d+) cycles", text, re.M)
    if match is None:
        print(f"错误：{counters} 里没有 prompt 行（设备仿真未完成或格式变化）",
              file=sys.stderr)
        return 1
    device_cycles = float(match.group(1))

    sidecar = json.loads(Path(args.sidecar).read_text())
    staged = {item["stage"]: item for item in
              sidecar["provenance"]["staged_profiles"]}
    prefill = staged.get("prefill") or {}
    shape = prefill.get("shape") or {}
    analyzer_cycles = sum(
        phase["engine_cycles"] for phase in
        sidecar["vendor_phases"].values()
        if phase["stage"] == "prefill")
    replicas = 32
    m1_path = Path(prefill["profile_json"]["path"])
    m1_sha = hashlib.sha256(m1_path.read_bytes()).hexdigest()
    if m1_sha != prefill["profile_json"]["sha256"]:
        print(f"错误：M1 文件内容与 sidecar 登记摘要不一致：{m1_path}",
              file=sys.stderr)
        return 1
    hw = (staged.get("prefill") or {}).get("hardware_context") or {}

    record = {
        "factor": device_cycles / (replicas * analyzer_cycles),
        "shape": shape,
        "engines_per_dpu": hw.get("engines_per_dpu", 4),
        "engine_spec": hw.get("engine_spec", "8k"),
        "workload": {"stage": "prefill", "graph": "prompt", "steps": 1},
        "device_cycles": device_cycles,
        "analyzer_cycles": analyzer_cycles,
        "analyzer_replicas": replicas,
        "m1_sha256": m1_sha,
        "device_counters": {
            "path": str(counters.resolve()),
            "sha256": hashlib.sha256(counters.read_bytes()).hexdigest(),
        },
    }
    payload = json.dumps(record, indent=1, ensure_ascii=False)
    print(payload)
    print(f"factor = {device_cycles:.0f} ÷ {replicas}×{analyzer_cycles:.0f}"
          f" = {record['factor']:.5f}", file=sys.stderr)
    if args.out:
        Path(args.out).write_text(payload + "\n")
        print(f"已写出：{args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
