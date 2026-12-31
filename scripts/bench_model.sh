# 扫描脚本共用的模型参数：顺序、并行与接力脚本先设 MODEL，再 source 本文件。
#
# 结果根目录、厂商数据、泳道目录名与并发批大小只在这里按模型登记一次，
# 所以 Qwen3-32B 的扫描不读、不删缺省模型（Llama2）的目录。
# 缺省模型不加任何覆盖参数，各入口的命令行与接入模型参数之前逐项相同。

# 名单外的模型名退出码 2，与未知阶段同一口径。
bench_check_model() {
    if [[ "$MODEL" != "llama2-7b" && "$MODEL" != "qwen3-32b" ]]; then
        echo "未知模型 '$MODEL'（可选：llama2-7b、qwen3-32b）" >&2
        exit 2
    fi
}

# 结果根目录（相对仓库根）：$1 是 ceva 或 phase，Qwen3-32B 的根目录带模型名。
bench_root() {
    if [[ "$1" == "phase" && -n "${CEVA_PHASE_ROOT:-}" ]]; then
        echo "$CEVA_PHASE_ROOT"
        return 0
    fi
    local name="ceva-bench"
    [[ "$1" == "phase" ]] && name="ceva-phase-bench"
    local root="test-results/$name"
    [[ "$MODEL" == "qwen3-32b" ]] && root="${root}-qwen3-32b"
    echo "$root"
}

# 泳道目录名：配置文件 output.dir 的最后一段。泳道名只在配置里登记一次，
# 汇总器枚举的 sweep-* 与 roofline 互证输入认的 sweep-bandwidth 等都是它。
bench_lane() {
    local lane
    lane=$(python3 - "$1" <<'EOF'
import re
import sys

text = open(sys.argv[1]).read()
match = re.search(r"(?ms)^output:\s*\n(?:[ \t].*?\n)*?[ \t]+dir:\s*(\S+)", text)
if not match:
    sys.exit(f"配置 {sys.argv[1]} 没有 output.dir")
print(match.group(1).rsplit("/", 1)[-1])
EOF
    ) || exit 1
    echo "$lane"
}

# paths.json 同名环境变量优先（GENESIM_ROOT），纯 JSON 读取避免 import 链拉起 torch。
bench_genesim_root() {
    echo "${GENESIM_ROOT:-$(python3 -c 'import json; print(json.load(open("paths.json"))["genesim_root"])')}"
}

# 缺 Qwen3 的 vendor sidecar 时在调优之前失败，不回退到别的模型的 phase 数据。
require_qwen_sidecar() {
    local sidecar
    sidecar="$(bench_genesim_root)/models/${MODEL//-/_}_vendor_phase_in256_pp$1.json"
    [[ -f "$sidecar" ]] || {
        echo "错误：$MODEL 的 vendor sidecar 不存在：$sidecar；先用 phase 全流程导出。" >&2
        exit 1
    }
    echo "$sidecar"
}

# 扫描类调用（tune_sweep 与批量 tune）的模型覆盖参数，结果放进数组 BENCH_ARGS。
#   $1 是 ceva 或 phase，$2 是配置文件；缺省模型得到空数组。
#   CEVA 域：切分固定在基线策略 pp8。phase 域：沿用 pp32 基线的 sidecar，
#   设备系数没有 Qwen 的校正依据，按未校正（{}）。输出目录都是模型根目录加配置里的泳道名。
bench_scan_args() {
    BENCH_ARGS=()
    [[ "$MODEL" == "qwen3-32b" ]] || return 0
    local lane
    lane=$(bench_lane "$2")
    BENCH_ARGS=(--model "$MODEL")
    if [[ "$1" == "ceva" ]]; then
        BENCH_ARGS+=(--num-stages 8)
    else
        BENCH_ARGS+=(--vendor-phase-file "$(require_qwen_sidecar 32)" --vendor-device-factors '{}')
    fi
    BENCH_ARGS+=(--output-dir "$(bench_root "$1")/$lane")
}

# 是否需要在调优/扫描命令里补 --output-dir：覆盖根目录已设置且模型分支未自带。
bench_needs_output_dir() {
    local dir="$1" arg
    [[ -n "${CEVA_PHASE_ROOT:-}" && -n "$dir" ]] || return 1
    for arg in ${BENCH_ARGS[@]+"${BENCH_ARGS[@]}"}; do
        [[ "$arg" == "--output-dir" ]] && return 1
    done
    return 0
}

# 并行发射的批大小：$1 是缺省模型的批大小。Qwen3-32B 每个进程要装载约 62 GB 权重，
# 并发多了整机内存不够，先按 3 条一批；这个数是按权重规模估的，首跑时看内存占用再调。
bench_batch_size() {
    if [[ "$MODEL" == "qwen3-32b" ]]; then echo 3; else echo "$1"; fi
}
