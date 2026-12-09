#!/bin/bash
# 六类扫描并行执行：每个 tune_sweep 一个进程（各占约 1 核，机器 112 核），
# 输出目录与日志互不共享。扫描点内部按 tune_sweep 顺序执行。
# 前置：test-results/ceva-bench/baseline/best.json 已由基线 tune 产出。
# 用法：scripts/run_ceva_sweeps_parallel.sh
set -euo pipefail
cd "$(dirname "$0")/.."
BEST=test-results/ceva-bench/baseline/best.json
[[ -f "$BEST" ]] || { echo "缺少 $BEST，先跑 ceva_bench_baseline"; exit 1; }

mkdir -p test-results/ceva-bench/logs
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
for name in "${SWEEPS[@]}"; do
    echo "[$(date +%H:%M:%S)] launch: $name"
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
        python scripts/tune_sweep.py --config "examples/tune/$name" \
        --best "$BEST" \
        > "test-results/ceva-bench/logs/${name%.yaml}.log" 2>&1 &
    pids+=($!)
    names+=("$name")
done
status=0
for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
        echo "[$(date +%H:%M:%S)] ok: ${names[$i]}"
    else
        echo "[$(date +%H:%M:%S)] FAILED: ${names[$i]}（见 logs/${names[$i]%.yaml}.log）"
        status=1
    fi
done
echo "[$(date +%H:%M:%S)] sweeps finished (status=$status)"
exit "$status"
