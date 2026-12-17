#!/bin/bash
# phase 域（厂商实测黑盒）性能瓶颈扫描一键执行：基线 → best.json → 扫描。
# 与 run_ceva_bench.sh（旧 pimmlir 域，历史实验输入）并列；本脚本消费
# in256 双档 sidecar 与形状匹配负载（输入 128 padding 到 256）。
# 用法：scripts/run_phase_bench.sh [起点阶段]
#   阶段：baseline | single | strategy | bandwidth | ddr | clockscaled |
#         clockconst | comm | hostbw | commrelay | strategyppN | tp2contrast |
#         closedbatch（真多 batch 组） | pp2closedbatch（最优 pp2 上的真多 batch） | promptshapes（五种输入/输出形状） |
#         strategypp1b32 | strategypp1b16 | strategypp1b1 | singlesmpu | batch | batchN | all（缺省 all）
#   环境变量 JOBS=N：最多 N 条任务并行（缺省 1，串行；串行时首个失败即停）；
#         发射间隔 DISPATCH_GAP 秒（缺省 15），可用内存不足 30 GB 时暂缓发射。
#   环境变量 EXPORT_ONLY=1：策略泳道缺代价表时只导出代价表，不跑仿真。
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE="${1:-all}"

# 泳道输出目录取自配置的 output.dir（相对 examples/tune）；读不到时输出为空。
lane_dir() {
    local rel
    rel=$(awk '/^output:/{f=1; next} f && /^[^ ]/{exit} f && /dir:/{sub(/^[ ]*dir:[ ]*/, ""); gsub(/["\047]/, ""); print}' "examples/tune/$1" 2>/dev/null || true)
    [ -n "$rel" ] && realpath -m "examples/tune/$rel" || true
}

run_tune() {
    local dir
    dir=$(lane_dir "$1")
    [ -n "$dir" ] && rm -f "${dir}/responses.jsonl"   # 重跑前清掉上一轮的调优日志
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
    local pp config root sidecar_name="" prompt_shape=0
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
        prompt64) pp="1"; config="phase_bench_prompt_in64_out256.yaml"
                  root="test-results/ceva-phase-bench/prompt-in64-out256"
                  sidecar_name="in256_pp1"; prompt_shape=1;;
        prompt256) pp="1"; config="phase_bench_prompt_in256_out64.yaml"
                   root="test-results/ceva-phase-bench/prompt-in256-out64"
                   sidecar_name="in256_pp1"; prompt_shape=1;;
        prompt512) pp="1"; config="phase_bench_prompt_in512_out32.yaml"
                   root="test-results/ceva-phase-bench/prompt-in512-out32"
                   sidecar_name="in512_pp1"; prompt_shape=1;;
        prompt2048) pp="1"; config="phase_bench_prompt_in2048_out64.yaml"
                    root="test-results/ceva-phase-bench/prompt-in2048-out64"
                    sidecar_name="in2048_kv2112_pp1"; prompt_shape=1;;
        32c2)     pp="32c2"; config="phase_bench_32c_tp16_pp2.yaml"
                  root="test-results/ceva-phase-bench/strategy-32c-tp16_pp2"
                  sidecar_name="tp16_pp2";;
        32c4)     pp="32c4"; config="phase_bench_32c_tp8_pp4.yaml"
                  root="test-results/ceva-phase-bench/strategy-32c-tp8_pp4"
                  sidecar_name="tp8_pp4";;
        32c8)     pp="32c8"; config="phase_bench_32c_tp4_pp8.yaml"
                  root="test-results/ceva-phase-bench/strategy-32c-tp4_pp8"
                  sidecar_name="tp4_pp8";;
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
    # sidecar 命名：prompt 的 sidecar_name 含完整窗口；32c 用策略名；其余 pp 族。
    if [[ "$sidecar_name" == in* ]]; then
        sidecar="${gs}/models/llama2_7b_vendor_phase_${sidecar_name}.json"
    elif [[ -n "$sidecar_name" ]]; then
        sidecar="${gs}/models/llama2_7b_vendor_phase_in256_${sidecar_name}.json"
    elif [[ "$pp" == "tp2c" ]]; then
        sidecar="${gs}/models/llama2_7b_vendor_phase_in256_${pp}.json"
    else
        sidecar="${gs}/models/llama2_7b_vendor_phase_in256_pp${pp}.json"
    fi
    if [[ "$prompt_shape" == 1 && ! -f "$sidecar" ]]; then
        echo "错误：$task 缺形状匹配的代价表 $sidecar；先按该prompt窗口重编M1并重标设备系数，禁止套用in256。" >&2
        exit 1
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
        # M1 与同次 main.log 取 750 MHz、W4A8 的编译：decode 档配 ours_20261126，prefill 档配 ours_in256_20261129。
        python scripts/export_phase_costs.py \
            --bundle "${ws}/bundles/ours_20261126" \
            --profile-json "${ws}/env/gc_w20/python/raw_profilers/profile_relay2gml_graph_08-12-184748_2454545_135096147842368.json" \
            --main-log "${ws}/env/gc_w20/python/logs/cdnn_net_logger_08_18_47_43_425329/main.log" \
            --bundle "${ws}/bundles/ours_in256_20261129" \
            --profile-json "${ws}/env/gc_w21/python/raw_profilers/profile_relay2gml_graph_08-12-184855_2455154_124788695881024.json" \
            --main-log "${ws}/env/gc_w21/python/logs/cdnn_net_logger_08_18_48_07_253644/main.log" \
            --ir "$attempt/refined.ir" --placement "$attempt/placement.json" \
            --out "$sidecar" --allow-formula
    fi
    if [[ -n "${EXPORT_ONLY:-}" ]]; then
        # 只导出代价表不仿真：换了 M1 先把各策略的代价表全部重导，再并行跑泳道。
        echo "=== [$(date +%H:%M:%S)] strategy ${pp}: EXPORT_ONLY，代价表 ${sidecar}"
        return 0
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
    [bandwidth]="sweep:phase_sweep_bw24.yaml sweep:phase_sweep_bw50.yaml sweep:phase_sweep_bw100.yaml sweep:phase_sweep_bw200.yaml sweep:phase_sweep_bw400.yaml sweep:phase_sweep_bw800.yaml sweep:phase_sweep_bw1000.yaml"
    [ddr]="sweep:phase_sweep_ddr4-2666.yaml sweep:phase_sweep_ddr4-3200.yaml sweep:phase_sweep_ddr5-4800.yaml sweep:phase_sweep_ddr5-5600.yaml sweep:phase_sweep_ddr5-6400.yaml"
    [clockscaled]="sweep:phase_sweep_clks500.yaml sweep:phase_sweep_clks1250.yaml sweep:phase_sweep_clks1000.yaml"
    [clockconst]="sweep:phase_sweep_clkc500.yaml sweep:phase_sweep_clkc1250.yaml sweep:phase_sweep_clkc1000.yaml"
    [comm]="sweep:phase_sweep_commh05.yaml sweep:phase_sweep_commh2.yaml sweep:phase_sweep_commfree.yaml"
    [hostbw]="sweep:phase_sweep_hostbw64.yaml sweep:phase_sweep_hostbw128.yaml sweep:phase_sweep_hostbw512.yaml sweep:phase_sweep_hostbw1024.yaml"
    [commrelay]="sweep:phase_sweep_relaydirect.yaml"
    [strategypp32]="strategy:32"
    [strategypp16]="strategy:16"
    [strategypp8]="strategy:8"
    [strategypp4]="strategy:4"
    [strategypp2]="strategy:2"
    [strategypp1]="strategy:1"
    # pp1 的 B=64 档按容量门禁预期被拒（KV INT8 后 B=32 可跑，已进 all）。
    [strategypp1b32]="strategy:1b32"
    [strategypp1b16]="strategy:1b16"
    [strategypp1b1]="strategy:1b1"
    [singlesmpu]="strategy:1out128"
    [strategy32c]="strategy:32c2 strategy:32c4 strategy:32c8"
    [closedbatch]="tune:phase_bench_fitted64.yaml tune:phase_bench_closedbatch2.yaml tune:phase_bench_closedbatch4.yaml tune:phase_bench_closedbatch8.yaml tune:phase_bench_closedbatch16.yaml tune:phase_bench_closedbatch32.yaml tune:phase_bench_smpu_fitted_b1.yaml tune:phase_bench_smpu_closedbatch2.yaml tune:phase_bench_smpu_closedbatch4.yaml tune:phase_bench_smpu_closedbatch8.yaml tune:phase_bench_smpu_closedbatch16.yaml tune:phase_bench_smpu_closedbatch32.yaml"
    [pp2closedbatch]="tune:phase_bench_pp2_fitted64.yaml tune:phase_bench_pp2_closedbatch2.yaml tune:phase_bench_pp2_closedbatch4.yaml tune:phase_bench_pp2_closedbatch8.yaml tune:phase_bench_pp2_fitted64_out256.yaml tune:phase_bench_pp2_closedbatch4_out256.yaml tune:phase_bench_smpu_fitted_1r.yaml tune:phase_bench_smpu_fitted_b1_out256.yaml tune:phase_bench_smpu_closedbatch8_out256.yaml"
    [promptshapes]="strategy:prompt64 strategy:1out128 strategy:prompt256 strategy:prompt512 strategy:prompt2048"
    # 批量扫描：基线 pp32 配置只换并发请求数，共用 pp32 的 sidecar；
    # batch 顺序跑六档，batchN 单档（并行发射用）。
    [batch]="tune:phase_bench_batch2.yaml tune:phase_bench_batch4.yaml tune:phase_bench_batch8.yaml tune:phase_bench_batch16.yaml tune:phase_bench_batch32.yaml tune:phase_bench_batch128.yaml"
    [batch2]="tune:phase_bench_batch2.yaml"
    [batch4]="tune:phase_bench_batch4.yaml"
    [batch8]="tune:phase_bench_batch8.yaml"
    [batch16]="tune:phase_bench_batch16.yaml"
    [batch32]="tune:phase_bench_batch32.yaml"
    [batch128]="tune:phase_bench_batch128.yaml"
    [all]="strategy:32 strategy:32single strategy:16 strategy:8 strategy:4 strategy:tp2c strategy:2 strategy:1b32 strategy:1b16 strategy:1b1 strategy:1out128 strategy:prompt64 strategy:prompt256 strategy:prompt512 strategy:prompt2048 strategy:32c2 strategy:32c4 strategy:32c8 tune:phase_bench_batch2.yaml tune:phase_bench_batch4.yaml tune:phase_bench_batch8.yaml tune:phase_bench_batch16.yaml tune:phase_bench_batch32.yaml tune:phase_bench_batch128.yaml tune:phase_bench_fitted64.yaml tune:phase_bench_closedbatch2.yaml tune:phase_bench_closedbatch4.yaml tune:phase_bench_closedbatch8.yaml tune:phase_bench_closedbatch16.yaml tune:phase_bench_closedbatch32.yaml tune:phase_bench_smpu_fitted_b1.yaml tune:phase_bench_smpu_closedbatch2.yaml tune:phase_bench_smpu_closedbatch4.yaml tune:phase_bench_smpu_closedbatch8.yaml tune:phase_bench_smpu_closedbatch16.yaml tune:phase_bench_smpu_closedbatch32.yaml sweep:phase_sweep_bw24.yaml sweep:phase_sweep_bw50.yaml sweep:phase_sweep_bw100.yaml sweep:phase_sweep_bw200.yaml sweep:phase_sweep_bw400.yaml sweep:phase_sweep_bw800.yaml sweep:phase_sweep_bw1000.yaml sweep:phase_sweep_ddr4-2666.yaml sweep:phase_sweep_ddr4-3200.yaml sweep:phase_sweep_ddr5-4800.yaml sweep:phase_sweep_ddr5-5600.yaml sweep:phase_sweep_ddr5-6400.yaml sweep:phase_sweep_clks500.yaml sweep:phase_sweep_clkc500.yaml sweep:phase_sweep_clks1250.yaml sweep:phase_sweep_clkc1250.yaml sweep:phase_sweep_clks1000.yaml sweep:phase_sweep_clkc1000.yaml sweep:phase_sweep_commh05.yaml sweep:phase_sweep_commh2.yaml sweep:phase_sweep_commfree.yaml sweep:phase_sweep_hostbw64.yaml sweep:phase_sweep_hostbw128.yaml sweep:phase_sweep_hostbw512.yaml sweep:phase_sweep_hostbw1024.yaml sweep:phase_sweep_relaydirect.yaml"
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

run_task() {
    local kind="${1%%:*}" config="${1#*:}"
    case "$kind" in
        tune)     run_tune "$config" ;;
        strategy) run_strategy "$config" ;;
        *)        run_sweep "$config" ;;
    esac
}

JOBS=${JOBS:-1}
if [[ "$JOBS" -le 1 || ${#TASKS[@]} -eq 1 ]]; then
    for task in "${TASKS[@]}"; do
        run_task "$task"
    done
else
    # 并行发射：每条仿真单核、约 20 GB 内存，发射前看可用内存；发射之间留间隔，
    # 错开各泳道编译期同时加载 7B 权重的内存峰值（22 条同时进入加载期曾两次
    # 把整机打崩）。仿真单核，BLAS 线程数限到 2。
    # 扫描泳道以基线 best.json 为对照锚：清单里有基线时，sweep 任务等基线跑完再发射。
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
    LOG_DIR=test-results/ceva-phase-bench/_logs/$STAGE
    mkdir -p "$LOG_DIR"
    declare -A RUNNING=()      # pid → "任务 日志 起始秒"
    declare -A RESULT=()       # 任务 → "退出码 耗时秒"
    BASELINE_PID=""
    BASELINE_FAILED=0
    queue=("${TASKS[@]}")
    while (( ${#queue[@]} || ${#RUNNING[@]} )); do
        for i in "${!queue[@]}"; do
            task="${queue[$i]}"
            if [[ "${task%%:*}" == "sweep" ]]; then
                # 基线还在跑先不发射；基线失败则没有对照锚，直接记为跳过。
                if [[ -n "$BASELINE_PID" && -n "${RUNNING[$BASELINE_PID]:-}" ]]; then
                    continue
                fi
                if [[ "$BASELINE_FAILED" == 1 ]]; then
                    RESULT[$task]="skipped(基线失败) 0"
                    echo "=== [$(date +%H:%M:%S)] 跳过 $task：基线失败，没有对照锚"
                    unset "queue[$i]"
                    continue
                fi
            fi
            (( ${#RUNNING[@]} >= JOBS )) && break
            # 可用内存不足 30 GB 时先不发射，等在跑的任务收尾。
            (( $(awk '/^MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo) < 30 )) && break
            log="$LOG_DIR/${task//:/_}.log"
            ( run_task "$task" ) > "$log" 2>&1 &
            pid=$!
            RUNNING[$pid]="$task $log $(date +%s)"
            [[ "$task" == "strategy:32" ]] && BASELINE_PID=$pid
            echo "=== [$(date +%H:%M:%S)] 发射 $task（pid $pid，日志 $log）"
            unset "queue[$i]"
            sleep "${DISPATCH_GAP:-15}"
        done
        queue=("${queue[@]}")
        sleep 1
        for pid in "${!RUNNING[@]}"; do
            kill -0 "$pid" 2>/dev/null && continue
            rc=0
            wait "$pid" || rc=$?
            read -r task log start <<< "${RUNNING[$pid]}"
            secs=$(( $(date +%s) - start ))
            RESULT[$task]="$rc $secs"
            echo "=== [$(date +%H:%M:%S)] 结束 $task rc=$rc 耗时 ${secs}s"
            [[ "$pid" != "$BASELINE_PID" || $rc -eq 0 ]] || BASELINE_FAILED=1
            unset "RUNNING[$pid]"
        done
    done
    echo "任务退出码（$STAGE，JOBS=$JOBS）："
    failed=0
    for task in "${TASKS[@]}"; do
        [[ "${RESULT[$task]%% *}" == 0 ]] || failed=1
        printf '  %-40s rc=%s\n' "$task" "${RESULT[$task]%% *}"
    done
    (( failed == 0 )) || exit 1
fi
echo "=== [$(date +%H:%M:%S)] done: $STAGE (${#TASKS[@]} 个任务) ==="
