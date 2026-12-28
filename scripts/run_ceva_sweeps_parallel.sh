#!/bin/bash
# 六类扫描并行执行：每个 tune_sweep 一个进程（各占约 1 核，机器 112 核），
# 输出目录与日志互不共享。扫描点内部按 tune_sweep 顺序执行。
# 前置：所选模型的 baseline/best.json 已由基线 tune 产出。
# 用法：scripts/run_ceva_sweeps_parallel.sh [模型]（缺省 llama2-7b；Qwen3-32B 传 qwen3-32b，
#   读自己的基线、写自己的根目录，每个进程装载约 62 GB 权重，所以 3 条一批错峰发射）
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${1:-llama2-7b}"
source "$(dirname "${BASH_SOURCE[0]}")/bench_model.sh"
bench_check_model
BENCH_ROOT=$(bench_root ceva)
BEST="${BENCH_ROOT}/baseline/best.json"
[[ -f "$BEST" ]] || { echo "缺少 $BEST，先跑 ceva_bench_baseline"; exit 1; }

mkdir -p "${BENCH_ROOT}/logs"
SWEEPS=(
    ceva_sweep_bandwidth_a.yaml
    ceva_sweep_bandwidth_b.yaml
    ceva_sweep_clock_500.yaml
    ceva_sweep_clock_600.yaml
    ceva_sweep_clock_750.yaml
    ceva_sweep_clock_900.yaml
    ceva_sweep_clock_1000.yaml
    ceva_sweep_ddr_a_a1.yaml
    ceva_sweep_ddr_a_a2.yaml
    ceva_sweep_ddr_b_b1.yaml
    ceva_sweep_ddr_b_b2.yaml
    ceva_sweep_comm_a.yaml
    ceva_sweep_comm_b_b1.yaml
    ceva_sweep_comm_b_b2.yaml
    ceva_sweep_comm_relay.yaml
    ceva_sweep_int8sens.yaml
)

pids=()
names=()
# 缺省模型 16 条同时发射（批大小不小于泳道数）；Qwen3-32B 分批错峰。
BATCH=$(bench_batch_size 16)
BATCH_GAP_S=90
for i in "${!SWEEPS[@]}"; do
    if (( i > 0 && i % BATCH == 0 )); then
        echo "[$(date +%H:%M:%S)] 批间等待 ${BATCH_GAP_S}s（错峰）"
        sleep "$BATCH_GAP_S"
    fi
    name="${SWEEPS[$i]}"
    bench_scan_args ceva "examples/tune/$name"
    echo "[$(date +%H:%M:%S)] launch: $name"
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
        python scripts/tune_sweep.py --config "examples/tune/$name" \
        --best "$BEST" ${BENCH_ARGS[@]+"${BENCH_ARGS[@]}"} \
        > "${BENCH_ROOT}/logs/${name%.yaml}.log" 2>&1 &
    pids+=($!)
    names+=("$name")
done
status=0
for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
        echo "[$(date +%H:%M:%S)] ok: ${names[$i]}"
    else
        echo "[$(date +%H:%M:%S)] FAILED: ${names[$i]}（见 ${BENCH_ROOT}/logs/${names[$i]%.yaml}.log）"
        status=1
    fi
done
echo "[$(date +%H:%M:%S)] sweeps finished (status=$status)"
exit "$status"
