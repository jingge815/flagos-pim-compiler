#!/bin/bash
# 查表带宽模型（2026-12-01）重跑链：先清陈旧产物，再基线 tune 产出新
# best.json，成功后自动接力 22 条并行扫描泳道。整链 setsid 脱离会话
# 运行，会话重启不杀进程；日志落在 test-results/ceva-phase-bench/logs/。
# 用法：setsid nohup scripts/run_phase_bench_chain.sh > /tmp/phase_chain.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
LOG=test-results/ceva-phase-bench/logs
mkdir -p "$LOG"

echo "[$(date '+%F %T')] 阶段0：清理被杀泳道与过期基线的陈旧产物"
rm -rf test-results/ceva-phase-bench/sweep-* \
       test-results/ceva-phase-bench/baseline

echo "[$(date '+%F %T')] 阶段1：基线 tune（64r，产出 best.json）"
OMP_NUM_THREADS=4 python scripts/tune_pipeline.py \
    --config examples/tune/phase_bench_baseline.yaml \
    --output-dir test-results/ceva-phase-bench/baseline \
    > "$LOG/chain-baseline.log" 2>&1
echo "[$(date '+%F %T')] 基线完成，阶段2：22 条泳道并行"

# 基线 best.json 刚刷新，泳道直接消费
exec scripts/run_phase_sweeps_parallel.sh
