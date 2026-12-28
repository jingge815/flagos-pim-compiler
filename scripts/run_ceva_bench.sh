#!/bin/bash
# CEVA 性能瓶颈扫描一键执行：基线 → best.json → 六类扫描（顺序执行）。
# 用法：scripts/run_ceva_bench.sh [起点阶段] [模型]
#   阶段：baseline | single | strategy | bandwidth | clock | ddr | comm | commrelay | int8sens | all（缺省 all）
#   模型：llama2-7b（缺省）| qwen3-32b
#   clock 展开五个时钟档（500/600/750/900/1000 MHz，合并分析读五个目录）。
#   Qwen3-32B 在 64 台 DPU 上只有 pp8/pp16/pp32/pp64 合法：基线与单请求取推荐的
#   pp8，策略泳道用 pp8/pp16/pp32 三份配置依次跑 pp16/pp32/pp64（配置只是模板，
#   切分由 --num-stages 决定），输出目录按实际段数命名，全部落在各自的模型目录下。
#   扫描的输出目录是模型根目录加配置里的泳道名（sweep-*），汇总器按它枚举。
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE="${1:-all}"
MODEL="${2:-llama2-7b}"
source "$(dirname "${BASH_SOURCE[0]}")/bench_model.sh"
bench_check_model
BENCH_ROOT=$(bench_root ceva)

run_tune() {
    local extra=()
    if [[ "$MODEL" == "qwen3-32b" ]]; then
        local stages output
        case "$1" in
            ceva_bench_baseline.yaml|ceva_bench_single.yaml) stages=8;;
            ceva_bench_strategy_pp8.yaml) stages=16;;
            ceva_bench_strategy_pp16.yaml) stages=32;;
            ceva_bench_strategy_pp32.yaml) stages=64;;
            *) echo "错误：$1 没有登记 qwen3-32b 的合法段数" >&2; exit 1;;
        esac
        output="strategy-pp${stages}"
        [[ "$1" == ceva_bench_baseline.yaml ]] && output="baseline"
        [[ "$1" == ceva_bench_single.yaml ]] && output="single"
        extra=(--model "$MODEL" --num-stages "$stages" --output-dir "${BENCH_ROOT}/${output}")
    fi
    echo "=== [$(date +%H:%M:%S)] tune: $1 ($MODEL) ==="
    python scripts/tune_pipeline.py --config "examples/tune/$1" ${extra[@]+"${extra[@]}"}
}

run_sweep() {
    local extra=(--best "${BENCH_ROOT}/baseline/best.json")
    bench_scan_args ceva "examples/tune/$1"
    extra+=("${BENCH_ARGS[@]}")
    echo "=== [$(date +%H:%M:%S)] sweep: $1 ($MODEL) ==="
    python scripts/tune_sweep.py --config "examples/tune/$1" "${extra[@]}"
}

# 阶段 → 任务清单的唯一映射（round08 问题5）：公开阶段名与实际配置文件
# 集中在这里各登记一次，新增/改名阶段不会再出现「帮助里有、分派里没有」
# 的静默空跑。tune 前置产出 best.json 供扫描核对身份。策略阶段按泳道
# 清单统一驱动（round17 问题3）：pp2/pp8/pp16/pp32 四个独立输出目录，
# tp16_pp4 复用 baseline 目录的同候选结果——不再保留聚合配置这份易漂移
# 的第二名单。
declare -A STAGE_TASKS=(
    [baseline]="tune:ceva_bench_baseline.yaml"
    [single]="tune:ceva_bench_single.yaml"
    [strategy]="tune:ceva_bench_strategy_pp2.yaml tune:ceva_bench_strategy_pp8.yaml tune:ceva_bench_strategy_pp16.yaml tune:ceva_bench_strategy_pp32.yaml"
    [bandwidth]="sweep:ceva_sweep_bandwidth.yaml"
    [clock]="sweep:ceva_sweep_clock_500.yaml sweep:ceva_sweep_clock_600.yaml sweep:ceva_sweep_clock_750.yaml sweep:ceva_sweep_clock_900.yaml sweep:ceva_sweep_clock_1000.yaml"
    [ddr]="sweep:ceva_sweep_ddr.yaml"
    [comm]="sweep:ceva_sweep_comm.yaml"
    [commrelay]="sweep:ceva_sweep_comm_relay.yaml"
    [int8sens]="sweep:ceva_sweep_int8sens.yaml"
    [all]="tune:ceva_bench_baseline.yaml tune:ceva_bench_single.yaml tune:ceva_bench_strategy_pp2.yaml tune:ceva_bench_strategy_pp8.yaml tune:ceva_bench_strategy_pp16.yaml tune:ceva_bench_strategy_pp32.yaml sweep:ceva_sweep_bandwidth.yaml sweep:ceva_sweep_clock_500.yaml sweep:ceva_sweep_clock_600.yaml sweep:ceva_sweep_clock_750.yaml sweep:ceva_sweep_clock_900.yaml sweep:ceva_sweep_clock_1000.yaml sweep:ceva_sweep_ddr.yaml sweep:ceva_sweep_comm.yaml sweep:ceva_sweep_comm_relay.yaml sweep:ceva_sweep_int8sens.yaml"
)

if [[ "$MODEL" == "qwen3-32b" ]]; then
    # Llama 的 pp2 泳道（tp32_pp2）对 Qwen 没有合法对应，不进任务清单。
    STAGE_TASKS[strategy]="tune:ceva_bench_strategy_pp8.yaml tune:ceva_bench_strategy_pp16.yaml tune:ceva_bench_strategy_pp32.yaml"
    STAGE_TASKS[all]="${STAGE_TASKS[all]/tune:ceva_bench_strategy_pp2.yaml /}"
fi

if [[ -z "${STAGE_TASKS[$STAGE]+present}" ]]; then
    echo "未知阶段 '$STAGE'（可选：${!STAGE_TASKS[*]} 中除 all 外的任一阶段）" >&2
    exit 2
fi

TASKS=(${STAGE_TASKS[$STAGE]})
if [[ ${#TASKS[@]} -eq 0 ]]; then
    echo "阶段 '$STAGE' 解析后没有任何任务，拒绝空跑" >&2
    exit 2
fi

for task in "${TASKS[@]}"; do
    kind="${task%%:*}"
    config="${task#*:}"
    if [[ "$kind" == "tune" ]]; then
        run_tune "$config"
    else
        run_sweep "$config"
    fi
done
echo "=== [$(date +%H:%M:%S)] done: $STAGE (${#TASKS[@]} 个任务) ==="
