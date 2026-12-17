#!/usr/bin/env bash
# vendor phase 双档（decode+prefill，schema v3）冻结基准一键重放。
# 用法：bash replay.sh [--simulate [输出目录]]
#   默认：重跑采集+映射并与快照逐字节比对（分钟内）。
#   --simulate：另以包内 conf 模板 + v4 轨迹重跑 genesim 仿真（分钟级），
#     输出目录缺省为仓库根 test-results/replay/<包名>/（不进版本库），可用第二个参数指定。
# 在仓库根目录执行，需先 source 主仓 pytorch 环境。
# 包内 M1 是 1250 MHz 的编译（期望频率显式给出）；末尾 RMSNORM 在实测块外，按同型参考折算。
set -euo pipefail
GT="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$(dirname "$(dirname "$GT")")")"
cd "$REPO"
GENESIM="$(python3 -c 'import json; print(json.load(open("paths.json"))["genesim_root"])')"

DECODE_M1="$GT/raw_profilers/profile_relay2gml_graph_26-11-072249_4115628_129527279253312.json"
DECODE_M3="$GT/logs/cdnn_net_logger_26_07_22_43_130915/main.log"
PREFILL_M1="$GT/raw_profilers/profile_relay2gml_graph_28-11-091904_4022773_133633322034496.json"
PREFILL_M3="$GT/logs/cdnn_net_logger_28_09_18_00_458925/main.log"

python scripts/export_phase_costs.py \
  --bundle "$GT/bundle" \
  --profile-json "$DECODE_M1" --main-log "$DECODE_M3" \
  --profile-json "$PREFILL_M1" --main-log "$PREFILL_M3" \
  --ir "$GT/inputs/llama2_7b_pimir.ir" \
  --placement "$GT/inputs/llama2_7b_tp16_pp4_placement.json" \
  --out "$GT/snapshot/llama2_7b_vendor_phase.json" \
  --expected-frequency-mhz 1250 --allow-formula \
  --self-check
( cd "$GT" && sha256sum -c SHA256SUMS --ignore-missing )
echo "重放完成：双档 sidecar 与快照逐字节一致，checksum 全部通过"

if [[ "${1:-}" == "--simulate" ]]; then
  PKG="$(basename "$GT")"
  OUT="${2:-$REPO/test-results/replay/$PKG}"
  mkdir -p "$OUT"
  GENESIM="$GENESIM" python3 - "$GT" "$OUT" <<'PYSIM'
import json, os, sys
from pathlib import Path
gt, out = Path(sys.argv[1]), Path(sys.argv[2])
conf = json.loads((gt / "conf/vendor_phase_v4_template.yaml").read_text())
def fix(node):
    if isinstance(node, str):
        return node.replace("@GT@", str(gt)).replace("@OUT@", str(out))
    if isinstance(node, list):
        return [fix(v) for v in node]
    if isinstance(node, dict):
        return {k: fix(v) for k, v in node.items()}
    return node
conf = fix(conf)
final = out / "vendor_phase_v4.yaml"
final.write_text(json.dumps(conf, indent=1, ensure_ascii=False) + "\n")
print(f"生效 conf：{final}")
PYSIM
  ( cd "$GENESIM" && .venv/bin/python src/main.py --config "$OUT/vendor_phase_v4.yaml" )
  python3 - "$OUT" <<'PYSUM'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
summary = json.loads((out / "summary.json").read_text())
print(f"重放仿真：total_time_s={summary['total_time_s']:.3f}，"
      f"cost_source={summary.get('cost_source')}")
PYSUM
  echo "重放仿真完成（当前半双工基线 total_time_s=12.938 / 全词元 159.689 tokens/s；"
  echo "  旧 16.290/126.830 为全双工历史口径——round05 模板复制了 v4 的"
  echo "  resolved_config，链路缺 is_full_duplex 键被 from_dict 补全双工）"
fi
