#!/bin/bash
# phase 域（厂商实测黑盒）性能瓶颈扫描一键执行：基线 → best.json → 扫描。
# 与 run_ceva_bench.sh（旧 pimmlir 域，历史实验输入）并列；本脚本消费
# in256 双档 sidecar 与形状匹配负载（输入 128 padding 到 256）。
# 用法：scripts/run_phase_bench.sh [起点阶段]
#   阶段：baseline | single | strategy | bandwidth | ddr | clockscaled |
#         clockconst | comm | hostbw | commrelay | strategyppN | tp2contrast |
#         strategypp1b32 | strategypp1b16 | strategypp1b1 | singlesmpu | batch | batchN | all（缺省 all）
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE="${1:-all}"

run_tune() {
    echo "=== [$(date +%H:%M:%S)] tune: $1 ==="
    python scripts/tune_pipeline.py --config "examples/tune/$1"
}

run_sweep() {
    echo "=== [$(date +%H:%M:%S)] sweep: $1 ==="
    python scripts/tune_sweep.py --config "examples/tune/$1" \
        --best test-results/ceva-phase-bench/baseline/best.json
}

# 策略泳道两段式（Q10 数据契约：vendor sidecar 的算子编译身份绑定导出时的
# 放置，异策略放置的 pimir 摘要不同，须逐策略重导）：
#   第一遍 tune 产出并缓存该策略的编译产物（放置 sidecar 在
#   cache/compile/<key>/attempt-*/；vendor 通道因 sidecar 尚未导出而失败，
#   属预期）；随后从缓放置导出该策略 sidecar；第二遍 tune 复用编译缓存
#   完成 vendor 仿真。
run_strategy() {
    local task="$1"
    local pp config root
    case "$task" in
        32single) pp="32"; config="phase_bench_single.yaml"
                  root="test-results/ceva-phase-bench/single";;
        tp2c)     pp="tp2c"; config="phase_bench_tp2_contrast.yaml"
                  root="test-results/ceva-phase-bench/strategy-tp2-contrast";;
        # 单颗 SMPU 的 B=32 饱和档与 B=1、输出 128 的终端部署档：放置同 pp1，
        # 共用 pp1 的 sidecar。
        1b32)     pp="1"; config="phase_bench_strategy_pp1_b32.yaml"
                  root="test-results/ceva-phase-bench/strategy-pp1-b32";;
        1b16)     pp="1"; config="phase_bench_strategy_pp1_b16.yaml"
                  root="test-results/ceva-phase-bench/strategy-pp1-b16";;
        1b1)      pp="1"; config="phase_bench_strategy_pp1_b1.yaml"
                  root="test-results/ceva-phase-bench/strategy-pp1-b1";;
        1out128)  pp="1"; config="phase_bench_single_smpu_out128.yaml"
                  root="test-results/ceva-phase-bench/single-smpu-out128";;
        *)        pp="$1"; config="phase_bench_strategy_pp${pp}.yaml"
                  [[ "$pp" == "32" ]] && config="phase_bench_baseline.yaml"
                  root="test-results/ceva-phase-bench/strategy-pp${pp}"
                  [[ "$pp" == "32" ]] && root="test-results/ceva-phase-bench/baseline";;
    esac
    local ws sidecar
    # paths.json 同名环境变量优先（CEVA_WORKSPACE/GENESIM_ROOT），纯 JSON 读取
    # 避免 import 链拉起 torch（paths.json 是站点路径唯一真源）。
    ws=${CEVA_WORKSPACE:-$(python3 -c 'import json; print(json.load(open("paths.json"))["ceva_workspace"])')}
    gs=${GENESIM_ROOT:-$(python3 -c 'import json; print(json.load(open("paths.json"))["genesim_root"])')}
    # sidecar 命名：pp 前缀族（pp32/pp16/pp8）；tp2c 对照无 pp 前缀。
    if [[ "$pp" == "tp2c" ]]; then
        sidecar="${gs}/models/llama2_7b_vendor_phase_in256_${pp}.json"
    else
        sidecar="${gs}/models/llama2_7b_vendor_phase_in256_pp${pp}.json"
    fi
    if [[ ! -f "$sidecar" ]]; then
        echo "=== [$(date +%H:%M:%S)] strategy pp${pp}: 第一遍 tune（编译并缓存放置） ==="
        python scripts/tune_pipeline.py --config "examples/tune/${config}" \
            || echo "（预期失败：${pp} 的 vendor sidecar 尚未导出，编译产物已缓存）"
        local attempt
        attempt=$(ls -dt "${root}"/cache/compile/*/attempt-* 2>/dev/null | head -1)
        [[ -n "$attempt" && -f "$attempt/placement.json" ]] || {
            echo "错误：找不到 pp${pp} 的缓存放置（${root}/cache/compile/*/attempt-*/placement.json）" >&2; exit 1; }
        echo "=== [$(date +%H:%M:%S)] strategy pp${pp}: 导出策略专属 sidecar（放置：$attempt） ==="
        python scripts/export_phase_costs.py \
            --bundle "${ws}/bundles/ours_20261126" \
            --profile-json "${ws}/env/gc_w13/python/raw_profilers/profile_relay2gml_graph_26-11-072249_4115628_129527279253312.json" \
            --main-log "${ws}/env/gc_w13/python/logs/cdnn_net_logger_26_07_22_43_130915/main.log" \
            --bundle "${ws}/bundles/ours_in256_20261129" \
            --profile-json "${ws}/env/gc_w13/python/raw_profilers/profile_relay2gml_graph_29-11-114030_1738381_129275311752512.json" \
            --main-log "${ws}/env/gc_w13/python/logs/cdnn_net_logger_29_11_39_46_694966/main.log" \
            --ir "$attempt/refined.ir" --placement "$attempt/placement.json" \
            --out "$sidecar"
    fi
    echo "=== [$(date +%H:%M:%S)] strategy ${pp}: vendor 仿真 ==="
    rm -f "${root}/responses.jsonl"
    python scripts/tune_pipeline.py --config "examples/tune/${config}"
}

# 阶段 → 任务清单的唯一映射（同 run_ceva_bench.sh 的 round08 纪律）。
declare -A STAGE_TASKS=(
    [baseline]="strategy:32"
    [single]="strategy:32single"
    [strategy]="strategy:16 strategy:8"
    [tp2contrast]="strategy:tp2c"
    [bandwidth]="sweep:phase_sweep_bw24.yaml sweep:phase_sweep_bw50.yaml sweep:phase_sweep_bw100.yaml"
    [ddr]="sweep:phase_sweep_ddr4-2666.yaml sweep:phase_sweep_ddr4-3200.yaml sweep:phase_sweep_ddr5-4800.yaml sweep:phase_sweep_ddr5-5600.yaml sweep:phase_sweep_ddr5-6400.yaml"
    [clockscaled]="sweep:phase_sweep_clks500.yaml sweep:phase_sweep_clks750.yaml sweep:phase_sweep_clks1000.yaml"
    [clockconst]="sweep:phase_sweep_clkc500.yaml sweep:phase_sweep_clkc750.yaml sweep:phase_sweep_clkc1000.yaml"
    [comm]="sweep:phase_sweep_commh05.yaml sweep:phase_sweep_commh2.yaml sweep:phase_sweep_commfree.yaml"
    [hostbw]="sweep:phase_sweep_hostbw64.yaml sweep:phase_sweep_hostbw128.yaml sweep:phase_sweep_hostbw512.yaml sweep:phase_sweep_hostbw1024.yaml"
    [commrelay]="sweep:phase_sweep_relaydirect.yaml"
    [strategypp32]="strategy:32"
    [strategypp16]="strategy:16"
    [strategypp8]="strategy:8"
    [strategypp4]="strategy:4"
    [strategypp2]="strategy:2"
    [strategypp1]="strategy:1"
    # pp1 的 B=64 与 B=32 档按容量门禁预期被拒（编译期与仿真器运行时），只作单独阶段，不进 all。
    [strategypp1b32]="strategy:1b32"
    [strategypp1b16]="strategy:1b16"
    [strategypp1b1]="strategy:1b1"
    [singlesmpu]="strategy:1out128"
    # 批量扫描：基线 pp32 配置只换并发请求数，共用 pp32 的 sidecar；
    # batch 顺序跑六档，batchN 单档（并行发射用）。
    [batch]="tune:phase_bench_batch2.yaml tune:phase_bench_batch4.yaml tune:phase_bench_batch8.yaml tune:phase_bench_batch16.yaml tune:phase_bench_batch32.yaml tune:phase_bench_batch128.yaml"
    [batch2]="tune:phase_bench_batch2.yaml"
    [batch4]="tune:phase_bench_batch4.yaml"
    [batch8]="tune:phase_bench_batch8.yaml"
    [batch16]="tune:phase_bench_batch16.yaml"
    [batch32]="tune:phase_bench_batch32.yaml"
    [batch128]="tune:phase_bench_batch128.yaml"
    [all]="strategy:32 strategy:32single strategy:16 strategy:8 strategy:tp2c strategy:2 strategy:1b16 strategy:1b1 strategy:1out128 tune:phase_bench_batch2.yaml tune:phase_bench_batch4.yaml tune:phase_bench_batch8.yaml tune:phase_bench_batch16.yaml tune:phase_bench_batch32.yaml tune:phase_bench_batch128.yaml sweep:phase_sweep_bw24.yaml sweep:phase_sweep_bw50.yaml sweep:phase_sweep_bw100.yaml sweep:phase_sweep_ddr4-2666.yaml sweep:phase_sweep_ddr4-3200.yaml sweep:phase_sweep_ddr5-4800.yaml sweep:phase_sweep_ddr5-5600.yaml sweep:phase_sweep_ddr5-6400.yaml sweep:phase_sweep_clks500.yaml sweep:phase_sweep_clkc500.yaml sweep:phase_sweep_clks750.yaml sweep:phase_sweep_clkc750.yaml sweep:phase_sweep_clks1000.yaml sweep:phase_sweep_clkc1000.yaml sweep:phase_sweep_commh05.yaml sweep:phase_sweep_commh2.yaml sweep:phase_sweep_commfree.yaml sweep:phase_sweep_hostbw64.yaml sweep:phase_sweep_hostbw128.yaml sweep:phase_sweep_hostbw512.yaml sweep:phase_sweep_hostbw1024.yaml sweep:phase_sweep_relaydirect.yaml"
)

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
    elif [[ "$kind" == "strategy" ]]; then
        run_strategy "$config"
    else
        run_sweep "$config"
    fi
done
echo "=== [$(date +%H:%M:%S)] done: $STAGE (${#TASKS[@]} 个任务) ==="
