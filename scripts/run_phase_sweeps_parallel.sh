#!/bin/bash
# phase 域六类扫描并行执行：每个扫描点一个进程（out64 口径单点约 3 小时
# 墙钟，必须点级并行；机器 112 核，22 点同时跑）。输出目录与日志互不共享。
# 前置：test-results/ceva-phase-bench/baseline/best.json 已由基线 tune 产出。
# 用法：scripts/run_phase_sweeps_parallel.sh
set -euo pipefail
cd "$(dirname "$0")/.."
BEST=test-results/ceva-phase-bench/baseline/best.json
[[ -f "$BEST" ]] || { echo "缺少 $BEST，先跑 phase_bench_baseline"; exit 1; }

mkdir -p test-results/ceva-phase-bench/logs
SWEEPS=(
    phase_sweep_bw24.yaml
    phase_sweep_bw50.yaml
    phase_sweep_bw100.yaml
    phase_sweep_ddr4-2666.yaml
    phase_sweep_ddr4-3200.yaml
    phase_sweep_ddr5-4800.yaml
    phase_sweep_ddr5-5600.yaml
    phase_sweep_ddr5-6400.yaml
    phase_sweep_clks500.yaml
    phase_sweep_clkc500.yaml
    phase_sweep_clks750.yaml
    phase_sweep_clkc750.yaml
    phase_sweep_clks1000.yaml
    phase_sweep_clkc1000.yaml
    phase_sweep_commh05.yaml
    phase_sweep_commh2.yaml
    phase_sweep_commfree.yaml
    phase_sweep_hostbw64.yaml
    phase_sweep_hostbw128.yaml
    phase_sweep_hostbw512.yaml
    phase_sweep_hostbw1024.yaml
    phase_sweep_relaydirect.yaml
)

pids=()
names=()
# 分批错峰发射：每泳道编译期峰值 ~16GB（7B 权重+torch），22 条同时进
# 入加载期曾两次把 503GB 整机打崩（03:25 崩溃窗口=发射后 2 分钟）；
# 每 6 条一批、批间等 90 秒，配合编译后释放权重（tune/steps.py）把
# 峰值压到 ~100GB 内。
BATCH=6
BATCH_GAP_S=90
for i in "${!SWEEPS[@]}"; do
    if (( i > 0 && i % BATCH == 0 )); then
        echo "[$(date +%H:%M:%S)] 批间等待 ${BATCH_GAP_S}s（错峰）"
        sleep "$BATCH_GAP_S"
    fi
    name="${SWEEPS[$i]}"
    echo "[$(date +%H:%M:%S)] launch: $name"
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
        python scripts/tune_sweep.py --config "examples/tune/$name" \
        --best "$BEST" \
        > "test-results/ceva-phase-bench/logs/${name%.yaml}.log" 2>&1 &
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
exit $status
