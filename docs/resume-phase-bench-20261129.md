# 断点续跑指引：phase 域瓶颈矩阵（2026-11-29）

## 当前状态（13:55 时点）
- 设备级校准：nohup 后台运行中（厂商工作区 `runs/ours_in256_dev`，step 5/7 仿真），
  完成标志 `/data/fjg/ceva/runs/ours_in256_dev/run/performance_counters.txt`（预计 ~19:30）。
- 64r 无系数基线：可能随会话终止；仅为对照点，可弃。正式基线随矩阵重跑。
- 全部代码/配置/测试已就绪（主仓快速回归 2582 passed；genesim 全绿）。

## 恢复步骤（会话重连后按序执行）
1. 若 performance_counters.txt 已存在：
   ```bash
   cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"
   python scripts/derive_prefill256_factor.py \
       --counters /data/fjg/ceva/runs/ours_in256_dev/run/performance_counters.txt \
       --sidecar /data2/jgfeng_data2/ywci/genesim/models/llama2_7b_vendor_phase_in256.json \
       --out test-results/ceva-phase-bench/prefill256_factor.json
   python scripts/apply_prefill256_factor.py --record test-results/ceva-phase-bench/prefill256_factor.json
   ```
2. 重跑基线（带系数）产出 best.json：
   ```bash
   bash scripts/run_phase_bench.sh baseline
   ```
3. 全矩阵并行（22 扫描点 + 4 策略泳道，约 6 小时）：
   ```bash
   bash scripts/run_phase_sweeps_parallel.sh &
   bash scripts/run_phase_bench.sh strategy &
   bash scripts/run_phase_bench.sh single
   ```
4. 汇总与报告：
   ```bash
   python scripts/aggregate_ceva_bench.py --root test-results/ceva-phase-bench
   python scripts/tokens_target_roofline.py \
       --model-config /data2/jgfeng_data2/ywci/flagOS-installed/model-inference/models/Llama-2-7b-hf/config.json \
       --profile contracts/profiles/ceva_64core_4e.json \
       --per-core-bandwidth-gbs 202.5 \
       --sweep-jsonl test-results/ceva-phase-bench/roofline_sweep_input.jsonl \
       --out test-results/ceva-phase-bench/roofline.md
   ```
   然后用 /home/jgfeng/.claude/skills/techdoc 技能写新报告（参照
   docs/techdoc-ceva-perf-bottleneck-20261123.md 结构）。
