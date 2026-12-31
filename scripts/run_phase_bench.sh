#!/bin/bash
# phase 域（厂商实测黑盒）性能瓶颈扫描一键执行：基线 → best.json → 扫描。
# 与 run_ceva_bench.sh（旧 pimmlir 域，历史实验输入）并列；本脚本消费
# in256 双档 sidecar 与形状匹配负载（输入 128 padding 到 256）。
# 用法：scripts/run_phase_bench.sh [起点阶段] [模型]
#   阶段：baseline | single | strategy | bandwidth | ddr | clockscaled |
#         clockconst | comm | commfree | hostbw | smallgraph | strategyppN | tp2contrast |
#         closedbatch（真多 batch 组） | pp2closedbatch（最优 pp2 上的真多 batch） | promptshapes（五种输入/输出形状） |
#         smpuvclosedbatch（单颗厂商链真多 batch） |
#         strategypp1b32 | strategypp1b16 | strategypp1b1 | singlesmpu | batch | batchN | all（缺省 all）
#   模型：llama2-7b（缺省）| qwen3-32b
#   Qwen3 的厂商 sidecar 先由 phase 全流程按策略导出（run_full_pipeline.py --model
#   qwen3-32b --num-dpus N --num-stages N --cost-source phase --ceva-max-seq 256），
#   再放到 genesim 的 models/ 下；设备系数没有 Qwen 的校正依据，按未校正（{}）运行。
#   Qwen3-32B 合法的切分泳道是 pp32（基线）、pp16、pp64，输出都在自己的根目录下。
#   环境变量 JOBS=N：最多 N 条任务并行（缺省 1，串行；串行时首个失败即停）；
#         发射间隔 DISPATCH_GAP 秒（缺省 15），可用内存不足 30 GB 时暂缓发射。
#   环境变量 EXPORT_ONLY=1：强制重导策略泳道代价表，不跑仿真。
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE="${1:-all}"
MODEL="${2:-llama2-7b}"
source "$(dirname "${BASH_SOURCE[0]}")/bench_model.sh"
bench_check_model
PHASE_ROOT=$(bench_root phase)

# 泳道输出目录取自配置的 output.dir（相对 examples/tune）；读不到时输出为空。
lane_dir() {
    local rel
    rel=$(awk '/^output:/{f=1; next} f && /^[^ ]/{exit} f && /dir:/{sub(/^[ ]*dir:[ ]*/, ""); gsub(/["\047]/, ""); print}' "examples/tune/$1" 2>/dev/null || true)
    [ -n "$rel" ] && printf '%s\n' "${PHASE_ROOT}/$(basename "$rel")" || true
}

run_tune() {
    local dir
    dir=$(lane_dir "$1")
    [ -n "$dir" ] && rm -f "${dir}/responses.jsonl"   # 重跑前清掉上一轮的调优日志
    bench_scan_args phase "examples/tune/$1"
    local out_args=()
    if bench_needs_output_dir "$dir"; then
        out_args=(--output-dir "$dir")
    fi
    echo "=== [$(date +%H:%M:%S)] tune: $1 ($MODEL) ==="
    python scripts/tune_pipeline.py --config "examples/tune/$1" \
        ${out_args[@]+"${out_args[@]}"} \
        ${BENCH_ARGS[@]+"${BENCH_ARGS[@]}"}
}

run_sweep() {
    local dir
    dir=$(lane_dir "$1")
    bench_scan_args phase "examples/tune/$1"
    local out_args=()
    if bench_needs_output_dir "$dir"; then
        out_args=(--output-dir "$dir")
    fi
    echo "=== [$(date +%H:%M:%S)] sweep: $1 ($MODEL) ==="
    python scripts/tune_sweep.py --config "examples/tune/$1" \
        --best "${PHASE_ROOT}/baseline/best.json" \
        ${out_args[@]+"${out_args[@]}"} \
        ${BENCH_ARGS[@]+"${BENCH_ARGS[@]}"}
}

# 策略泳道两段式（Q10 数据契约：vendor sidecar 的算子编译身份绑定导出时的
# 放置，异策略放置的 pimir 摘要不同，须逐策略重导）：
#   第一遍 tune 产出并缓存该策略的编译产物（放置 sidecar 在
#   cache/compile/<key>/attempt-*/；vendor 通道因 sidecar 尚未导出而失败，
#   属预期）；随后从缓放置导出该策略 sidecar；第二遍 tune 复用编译缓存
#   完成 vendor 仿真。
# 解析策略任务名并设置 SP_* 变量；sidecar 路径按 pp 与窗口规则唯一计算。
strategy_params() {
    local task="$1"
    SP_PP=""; SP_CONFIG=""; SP_ROOT=""; SP_SIDECAR_NAME=""
    SP_PROMPT_SHAPE=0; SP_DERIVE_GROUP=""; SP_WINDOW=""
    case "$task" in
        32single) SP_PP="32"; SP_CONFIG="phase_bench_single.yaml"
                  SP_ROOT="${PHASE_ROOT}/single";;
        tp2c)     SP_PP="tp2c"; SP_CONFIG="phase_bench_tp2_contrast.yaml"
                  SP_ROOT="${PHASE_ROOT}/strategy-tp2-contrast";;
        1b32)     SP_PP="1"; SP_CONFIG="phase_bench_strategy_pp1_b32.yaml"
                  SP_ROOT="${PHASE_ROOT}/strategy-pp1-b32";;
        1b16)     SP_PP="1"; SP_CONFIG="phase_bench_strategy_pp1_b16.yaml"
                  SP_ROOT="${PHASE_ROOT}/strategy-pp1-b16";;
        1b1)      SP_PP="1"; SP_CONFIG="phase_bench_strategy_pp1_b1.yaml"
                  SP_ROOT="${PHASE_ROOT}/strategy-pp1-b1";;
        1out128)  SP_PP="1"; SP_CONFIG="phase_bench_single_smpu_out128.yaml"
                  SP_ROOT="${PHASE_ROOT}/single-smpu-out128";;
        prompt64) SP_PP="1"; SP_CONFIG="phase_bench_prompt_in64_out256.yaml"
                  SP_ROOT="${PHASE_ROOT}/prompt-in64-out256"
                  SP_SIDECAR_NAME="in256_pp1"; SP_PROMPT_SHAPE=1;;
        prompt256) SP_PP="1"; SP_CONFIG="phase_bench_prompt_in256_out64.yaml"
                   SP_ROOT="${PHASE_ROOT}/prompt-in256-out64"
                   SP_SIDECAR_NAME="in256_pp1"; SP_PROMPT_SHAPE=1;;
        prompt512) SP_PP="1"; SP_CONFIG="phase_bench_prompt_in512_out32.yaml"
                   SP_ROOT="${PHASE_ROOT}/prompt-in512-out32"
                   SP_SIDECAR_NAME="in512_pp1"; SP_PROMPT_SHAPE=1
                   SP_WINDOW="in512";;
        prompt2048) SP_PP="1"; SP_CONFIG="phase_bench_prompt_in2048_out64.yaml"
                    SP_ROOT="${PHASE_ROOT}/prompt-in2048-out64"
                    SP_SIDECAR_NAME="in2048_kv2112_pp1"; SP_PROMPT_SHAPE=1
                    SP_WINDOW="in2048";;
        32c2)     SP_PP="32c2"; SP_CONFIG="phase_bench_32c_tp16_pp2.yaml"
                  SP_ROOT="${PHASE_ROOT}/strategy-32c-tp16_pp2"
                  SP_SIDECAR_NAME="tp16_pp2";;
        32c4)     SP_PP="32c4"; SP_CONFIG="phase_bench_32c_tp8_pp4.yaml"
                  SP_ROOT="${PHASE_ROOT}/strategy-32c-tp8_pp4"
                  SP_SIDECAR_NAME="tp8_pp4";;
        32c8)     SP_PP="32c8"; SP_CONFIG="phase_bench_32c_tp4_pp8.yaml"
                  SP_ROOT="${PHASE_ROOT}/strategy-32c-tp4_pp8"
                  SP_SIDECAR_NAME="tp4_pp8";;
        vc2)      SP_PP="b2";  SP_DERIVE_GROUP=2
                  SP_CONFIG="phase_bench_smpu_vclosedbatch2.yaml"
                  SP_ROOT="${PHASE_ROOT}/smpu-vclosedbatch-2"
                  SP_SIDECAR_NAME="pp1_b2";;
        vc4)      SP_PP="b4";  SP_DERIVE_GROUP=4
                  SP_CONFIG="phase_bench_smpu_vclosedbatch4.yaml"
                  SP_ROOT="${PHASE_ROOT}/smpu-vclosedbatch-4"
                  SP_SIDECAR_NAME="pp1_b4";;
        vc8)      SP_PP="b8";  SP_DERIVE_GROUP=8
                  SP_CONFIG="phase_bench_smpu_vclosedbatch8.yaml"
                  SP_ROOT="${PHASE_ROOT}/smpu-vclosedbatch-8"
                  SP_SIDECAR_NAME="pp1_b8";;
        vc16)     SP_PP="b16"; SP_DERIVE_GROUP=16
                  SP_CONFIG="phase_bench_smpu_vclosedbatch16.yaml"
                  SP_ROOT="${PHASE_ROOT}/smpu-vclosedbatch-16"
                  SP_SIDECAR_NAME="pp1_b16";;
        vcf2)     SP_PP="b2";  SP_DERIVE_GROUP=2
                  SP_CONFIG="phase_bench_smpu_vclosedbatch2_f747.yaml"
                  SP_ROOT="${PHASE_ROOT}/smpu-vclosedbatch-2-f747"
                  SP_SIDECAR_NAME="pp1_b2";;
        vcf4)     SP_PP="b4";  SP_DERIVE_GROUP=4
                  SP_CONFIG="phase_bench_smpu_vclosedbatch4_f747.yaml"
                  SP_ROOT="${PHASE_ROOT}/smpu-vclosedbatch-4-f747"
                  SP_SIDECAR_NAME="pp1_b4";;
        vcf8)     SP_PP="b8";  SP_DERIVE_GROUP=8
                  SP_CONFIG="phase_bench_smpu_vclosedbatch8_f747.yaml"
                  SP_ROOT="${PHASE_ROOT}/smpu-vclosedbatch-8-f747"
                  SP_SIDECAR_NAME="pp1_b8";;
        vcf16)    SP_PP="b16"; SP_DERIVE_GROUP=16
                  SP_CONFIG="phase_bench_smpu_vclosedbatch16_f747.yaml"
                  SP_ROOT="${PHASE_ROOT}/smpu-vclosedbatch-16-f747"
                  SP_SIDECAR_NAME="pp1_b16";;
        *)        SP_PP="$1"; SP_CONFIG="phase_bench_strategy_pp${SP_PP}.yaml"
                  [[ "$SP_PP" == "32" ]] && SP_CONFIG="phase_bench_baseline.yaml"
                  SP_ROOT="${PHASE_ROOT}/strategy-pp${SP_PP}"
                  [[ "$SP_PP" == "32" ]] && SP_ROOT="${PHASE_ROOT}/baseline";;
    esac
    # 切分泳道随模型定：Qwen3-32B 每层约 0.98 GB，pp8 及以下装不下 8 GB，
    # 单颗 SMPU 与 tp2 对照也不适用，只剩 pp32、pp16、pp64；缺省模型 32 层切不出 64 段。
    if [[ "$MODEL" == "qwen3-32b" ]]; then
        case "$SP_PP" in
            32|16|64) ;;
            *) echo "错误：策略 ${SP_PP} 对 qwen3-32b 不合法，切分泳道只有 pp32、pp16 与 pp64" >&2
               exit 1;;
        esac
    elif [[ "$SP_PP" == "64" ]]; then
        echo "错误：策略 64 对 llama2-7b 不合法，32 层最多切 32 段" >&2
        exit 1
    fi
    # Qwen3 的代价表来自全流程的专属产物，不读工作区里的 Llama 图包。
    SP_WS=""
    if [[ "$MODEL" != "qwen3-32b" ]]; then
        SP_WS=${CEVA_WORKSPACE:-$(python3 -c 'import json; print(json.load(open("paths.json"))["ceva_workspace"])')}
    fi
    SP_GS=$(bench_genesim_root)
    local stem="${MODEL//-/_}"
    # 每条泳道显式声明代价表来源：图包、解码与预填充分析输出；
    # 新鲜度核对与重导分支只消费这组声明，不在调用处写死窗口。
    SP_BASE_TABLE="${SP_GS}/models/${stem}_vendor_phase_in256_pp1.json"
    SP_DECODE_TABLE="${SP_GS}/models/${stem}_vendor_phase_decode_b${SP_DERIVE_GROUP}.json"
    SP_DECODE_BUNDLE="${SP_WS}/bundles/ours_20261126"
    SP_PREFILL_BUNDLE="${SP_WS}/bundles/ours_in256_20261129"
    SP_DECODE_PROFILE="${SP_WS}/env/gc_w20/python/raw_profilers/profile_relay2gml_graph_08-12-184748_2454545_135096147842368.json"
    SP_DECODE_LOG="${SP_WS}/env/gc_w20/python/logs/cdnn_net_logger_08_18_47_43_425329/main.log"
    SP_PREFILL_PROFILE="${SP_WS}/env/gc_w21/python/raw_profilers/profile_relay2gml_graph_08-12-184855_2455154_124788695881024.json"
    SP_PREFILL_LOG="${SP_WS}/env/gc_w21/python/logs/cdnn_net_logger_08_18_48_07_253644/main.log"
    if [[ -n "$SP_DERIVE_GROUP" ]]; then
        SP_DECODE_BUNDLE="${SP_WS}/bundles/vcb${SP_DERIVE_GROUP}"
    fi
    case "$SP_WINDOW" in
        in512)
            SP_PREFILL_BUNDLE="${SP_WS}/bundles/ours_in512_prompt_20261210"
            SP_PREFILL_PROFILE="${SP_WS}/env/gc_w10/python/raw_profilers/profile_relay2gml_graph_10-12-205948_2841259_131067270542656.json"
            SP_PREFILL_LOG="${SP_WS}/env/gc_w10/python/logs/cdnn_net_logger_10_20_58_54_734282/main.log";;
        in2048)
            SP_DECODE_BUNDLE="${SP_WS}/bundles/ours_kv2112_decode_probe_20261210"
            SP_PREFILL_BUNDLE="${SP_WS}/bundles/ours_in2048_prompt_20261210"
            SP_DECODE_PROFILE="${SP_WS}/env/gc_w10/python/raw_profilers/profile_relay2gml_graph_10-12-220123_2919907_133135759742784.json"
            SP_DECODE_LOG="${SP_WS}/env/gc_w10/python/logs/cdnn_net_logger_10_22_01_18_319938/main.log"
            SP_PREFILL_PROFILE="${SP_WS}/env/gc_w32/python/raw_profilers/profile_relay2gml_graph_12-12-020032_861716_137148775233344.json"
            SP_PREFILL_LOG="${SP_WS}/env/gc_w32/python/logs/cdnn_net_logger_12_01_57_29_738856/main.log";;
    esac
    if [[ "$SP_SIDECAR_NAME" == in* ]]; then
        SP_SIDECAR="${SP_GS}/models/${stem}_vendor_phase_${SP_SIDECAR_NAME}.json"
    elif [[ -n "$SP_SIDECAR_NAME" ]]; then
        SP_SIDECAR="${SP_GS}/models/${stem}_vendor_phase_in256_${SP_SIDECAR_NAME}.json"
    elif [[ "$SP_PP" == "tp2c" ]]; then
        SP_SIDECAR="${SP_GS}/models/${stem}_vendor_phase_in256_${SP_PP}.json"
    else
        SP_SIDECAR="${SP_GS}/models/${stem}_vendor_phase_in256_pp${SP_PP}.json"
    fi
}

strategy_sidecar_path() {
    strategy_params "$1"
    printf '%s\n' "$SP_SIDECAR"
}

# 按配置声明的编译身份选中缓存放置：依次读 rounds/best/responses 的 compile_key，
# 只接受 placement.json 存在且产物清单 compile_key 一致的 attempt 目录。
declared_attempt() {
    python3 - "$1" <<'PY_HELPER'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
def read_jsonl(path):
    if not path.is_file():
        return []
    records = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return records
def artifacts_key(path):
    art = path / "artifacts.json"
    if not art.is_file():
        return None
    try:
        return json.loads(art.read_text()).get("compile_key")
    except (OSError, json.JSONDecodeError):
        return None
def valid_dir(path, key=""):
    if not (path.is_dir() and (path / "placement.json").is_file()):
        return False
    recorded = artifacts_key(path)
    return not (recorded and key and recorded != key)
def attempts_for_key(key):
    if not key:
        return []
    cache = root / "cache" / "compile" / key
    return sorted(path for path in cache.glob("attempt-*")
                  if valid_dir(path, key))
def emit(path):
    print(path)
    raise SystemExit(0)
for record in reversed(read_jsonl(root / "rounds.jsonl")):
    key = str(record.get("compile_key") or "")
    declared = (record.get("paths") or {}).get("compile_dir")
    if declared and valid_dir(Path(declared), key):
        emit(Path(declared))
    matches = attempts_for_key(key)
    if len(matches) == 1:
        emit(matches[0])
best = root / "best.json"
if best.is_file():
    try:
        data = json.loads(best.read_text())
    except (OSError, json.JSONDecodeError):
        data = {}
    key = str(data.get("compile_key") or "")
    declared = (data.get("paths") or {}).get("compile_dir")
    if declared and valid_dir(Path(declared), key):
        emit(Path(declared))
    matches = attempts_for_key(key)
    if len(matches) == 1:
        emit(matches[0])
for record in reversed(read_jsonl(root / "responses.jsonl")):
    key = str(record.get("compile_key") or "")
    matches = attempts_for_key(key)
    if len(matches) == 1:
        emit(matches[0])
print(f"找不到配置声明的编译缓存放置：{root}", file=sys.stderr)
raise SystemExit(1)
PY_HELPER
}

# 核对已有代价表与当前输入一致：派生表查底表/解码原始表/G 行包摘要，
# 普通表查 bundle、M1/M3 证据与放置的算子编译身份。
sidecar_fresh() {
    python3 - "$@" <<'PY_FRESH'
import hashlib, json, sys
from pathlib import Path
(sidecar_path, placement_path, bundle_path, base_path, decode_path,
 group, profile1, log1, profile2, log2) = sys.argv[1:11]
sidecar = Path(sidecar_path)
placement = Path(placement_path)
bundle = Path(bundle_path)
base = Path(base_path)
decode = Path(decode_path)
def fail(message):
    print(message, file=sys.stderr)
    raise SystemExit(1)
def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        fail(f"无法读取 {path}：{exc}")
def sha(path):
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError as exc:
        fail(f"无法读取 {path}：{exc}")
if not sidecar.is_file():
    fail(f"缺代价表 {sidecar}")
data = load(sidecar)
prov = data.get("provenance")
if data.get("schema_version") != "vendor-phase-v3" or not isinstance(prov, dict):
    fail("代价表结构非法或缺少 provenance")
if not placement.is_file():
    fail(f"缺放置产物 {placement}")
operators = (load(placement).get("operators") or {})
by_op = {
    str(op_id): str(entry.get("pimir_sha256"))
    for op_id, entry in sorted(
        operators.items(),
        key=lambda item: int(item[0]) if str(item[0]).isdigit() else 0)
    if isinstance(entry, dict) and entry.get("pimir_sha256")
}
if not by_op:
    fail("放置产物没有 pimir_sha256，无法核对算子编译身份")
identity = (prov.get("opcompiler") or {}).get("pimir_sha256_by_op")
if identity != by_op:
    fail("算子编译身份与当前放置不一致")
def check_bundle(info):
    if not isinstance(info, dict):
        fail("缺少 gml_bundle 来源")
    if Path(str(info.get("path"))).resolve() != bundle.resolve():
        fail("gml_bundle 路径与当前输入不一致")
    manifest = bundle / "bundle.json"
    if not manifest.is_file():
        fail(f"缺 bundle 清单 {manifest}")
    if info.get("generation_digest") != load(manifest).get("generation_digest"):
        fail("gml_bundle 生成摘要与当前清单不一致")
def check_evidence(item, name, profile, log):
    for key, expected in (("profile_json", profile), ("main_log", log)):
        evidence = item.get(key) or {}
        path = evidence.get("path")
        digest = evidence.get("sha256")
        if not path or not digest:
            fail(f"staged_profiles.{name} 缺少 {key}")
        if Path(str(path)).resolve() != Path(expected).resolve():
            fail(f"staged_profiles.{name}.{key} 路径与当前输入不一致")
        if sha(path) != digest:
            fail(f"staged_profiles.{name}.{key} 摘要与当前输入不一致")
derivation = prov.get("derivation")
if isinstance(derivation, dict):
    if str(derivation.get("group")) != str(group):
        fail("派生组大小与当前输入不一致")
    for key, expected in (("source_base_table", base),
                          ("source_decode_table", decode)):
        item = derivation.get(key)
        if not isinstance(item, dict) or not item.get("path"):
            fail(f"缺少 {key}")
        if Path(str(item["path"])).resolve() != expected.resolve():
            fail(f"{key} 路径与当前输入不一致")
        if item.get("sha256") != sha(expected):
            fail(f"{key} 摘要与当前输入不一致")
    raw = load(decode)
    raw_prov = raw.get("provenance") or {}
    raw_dec = next((item for item in raw_prov.get("staged_profiles") or []
                    if item.get("stage") == "decode"), None)
    if raw_dec is None or str((raw_dec.get("shape") or {}).get(
            "query_tokens")) != str(group):
        fail("解码原始表形状与组大小不一致")
    if prov.get("gml_bundle") != raw_prov.get("gml_bundle"):
        fail("派生表顶层包来源与解码原始表不一致")
    check_bundle(prov.get("gml_bundle"))
    check_bundle(raw_prov.get("gml_bundle"))
    check_evidence(raw_dec, "decode", (raw_prov.get("profile_json") or {}).get(
        "path"), (raw_prov.get("main_log") or {}).get("path"))
else:
    check_bundle(prov.get("gml_bundle"))
    staged = prov.get("staged_profiles")
    if not isinstance(staged, list) or not staged:
        fail("缺 staged_profiles")
    by_stage = {item.get("stage"): item for item in staged
                if isinstance(item, dict)}
    for stage, profile, log in (("decode", profile1, log1),
                                ("prefill", profile2, log2)):
        item = by_stage.get(stage)
        if item is None:
            fail(f"staged_profiles 缺 {stage} 档")
        check_evidence(item, stage, profile, log)
PY_FRESH
}

# 生成一条策略泳道唯一代价表；同一路径只允许一个生成节点，按声明身份复用时
# 先核对摘要，EXPORT_ONLY=1 显式强制重导。
prepare_strategy_lane() {
    local task="$1"
    strategy_params "$task"
    local sidecar="$SP_SIDECAR" root="$SP_ROOT"
    if [[ "$SP_PROMPT_SHAPE" == 1 && ! -f "$sidecar" ]]; then
        echo "错误：$task 缺形状匹配的代价表 $sidecar；先按该prompt窗口重编M1并重标设备系数，禁止套用in256。" >&2
        PREPARED_SIDECAR[$sidecar]=1
        PREP_RC[$sidecar]=1
        return 1
    fi
    if [[ "$SP_PROMPT_SHAPE" == 1 && ( -z "$SP_DECODE_BUNDLE" ||
          -z "$SP_DECODE_PROFILE" || -z "$SP_DECODE_LOG" ||
          -z "$SP_PREFILL_BUNDLE" || -z "$SP_PREFILL_PROFILE" ||
          -z "$SP_PREFILL_LOG" ) ]]; then
        echo "错误：$task 未登记窗口来源，拒绝重导并保留现有代价表 $sidecar。" >&2
        PREPARED_SIDECAR[$sidecar]=1
        PREP_RC[$sidecar]=1
        return 1
    fi
    if [[ -n "${PREPARED_SIDECAR[$sidecar]+present}" ]]; then
        return "${PREP_RC[$sidecar]:-0}"
    fi
    PREPARED_SIDECAR[$sidecar]=1
    PREP_RC[$sidecar]=0
    if [[ "${CEVA_STATIC_STRICT:-0}" == "1" ]]; then
        if [[ ! -f "$sidecar" ]] || ! python3 - "$sidecar" <<'PY_STATIC'
import json, sys
path = sys.argv[1]
try:
    data = json.loads(open(path, encoding="utf-8").read())
except (OSError, ValueError):
    raise SystemExit(1)
if data.get("schema_version") != "vendor-phase-v3":
    raise SystemExit(1)
if not isinstance(data.get("provenance"), dict):
    raise SystemExit(1)
PY_STATIC
        then
            echo "错误：缺可读的冻结代价表 $sidecar（CEVA_STATIC_STRICT=1 复用模式要求已就绪）" >&2
            PREP_RC[$sidecar]=1
            return 1
        fi
        return 0
    fi
    mkdir -p "$(dirname "$sidecar")"
    local attempt="" need_prepare=0
    if attempt=$(declared_attempt "$root" 2>/dev/null); then :; else attempt=""; fi
    if [[ -n "${EXPORT_ONLY:-}" || ! -f "$sidecar" ]]; then
        need_prepare=1
    elif [[ -z "$attempt" ]]; then
        need_prepare=1
    elif ! sidecar_fresh "$sidecar" "$attempt/placement.json" \
            "$SP_DECODE_BUNDLE" "$SP_BASE_TABLE" "$SP_DECODE_TABLE" \
            "$SP_DERIVE_GROUP" "$SP_DECODE_PROFILE" "$SP_DECODE_LOG" \
            "$SP_PREFILL_PROFILE" "$SP_PREFILL_LOG" 2>/dev/null; then
        need_prepare=1
    fi
    if [[ "$need_prepare" == 1 ]]; then
        if [[ ! -f "$sidecar" || -z "$attempt" ||
              ! -f "$attempt/refined.ir" || ! -f "$attempt/placement.json" ]]; then
            echo "=== [$(date +%H:%M:%S)] strategy pp${SP_PP}: 第一遍 tune（编译并缓存放置） ==="
            local first_out=()
            if [[ -n "${CEVA_PHASE_ROOT:-}" ]]; then
                first_out=(--output-dir "$root")
            fi
            python scripts/tune_pipeline.py --config "examples/tune/${SP_CONFIG}" \
                ${first_out[@]+"${first_out[@]}"} \
                || echo "（预期失败：${SP_PP} 的 vendor sidecar 尚未导出，编译产物已缓存）"
            if ! attempt=$(declared_attempt "$root"); then
                echo "错误：找不到 pp${SP_PP} 的缓存放置（按声明编译身份定位 ${root}/cache/compile）" >&2
                PREP_RC[$sidecar]=1
                return 1
            fi
        fi
        if [[ -n "$SP_DERIVE_GROUP" ]]; then
            echo "=== [$(date +%H:%M:%S)] strategy pp${SP_PP}: 派生组大小 ${SP_DERIVE_GROUP} 的代价表（放置：$attempt） ==="
            if ! python scripts/derive_closed_batch_vendor_table.py \
                --base "$SP_BASE_TABLE" \
                --decode "$SP_DECODE_TABLE" \
                --ir "$attempt/refined.ir" --placement "$attempt/placement.json" \
                --bundle "$SP_DECODE_BUNDLE" \
                --group "${SP_DERIVE_GROUP}" --out "$sidecar"; then
                PREP_RC[$sidecar]=1
                return 1
            fi
        else
            echo "=== [$(date +%H:%M:%S)] strategy pp${SP_PP}: 导出策略专属 sidecar（放置：$attempt） ==="
            if ! python scripts/export_phase_costs.py \
                --bundle "$SP_DECODE_BUNDLE" \
                --profile-json "$SP_DECODE_PROFILE" \
                --main-log "$SP_DECODE_LOG" \
                --bundle "$SP_PREFILL_BUNDLE" \
                --profile-json "$SP_PREFILL_PROFILE" \
                --main-log "$SP_PREFILL_LOG" \
                --ir "$attempt/refined.ir" --placement "$attempt/placement.json" \
                --out "$sidecar" --allow-formula; then
                PREP_RC[$sidecar]=1
                return 1
            fi
        fi
    fi
    return 0
}

run_strategy() {
    local task="$1"
    strategy_params "$task"
    local sidecar="$SP_SIDECAR" root="$SP_ROOT" config="$SP_CONFIG"
    local extra=()
    if [[ "$MODEL" == "qwen3-32b" ]]; then
        # Qwen3 的代价表来自 phase 全流程的厂商编译，不复用 Llama 的图包派生。
        require_qwen_sidecar "$SP_PP" >/dev/null
        extra=(--model "$MODEL" --vendor-phase-file "$sidecar"
               --vendor-device-factors '{}' --output-dir "$root")
    else
        if [[ "${PARALLEL_PREPARED:-0}" == 1 ]]; then
            local rc="${PREP_RC[$sidecar]:-0}"
            [[ "$rc" == 0 ]] || return "$rc"
        else
            prepare_strategy_lane "$task" || return $?
        fi
        if [[ -n "${EXPORT_ONLY:-}" ]]; then
            echo "=== [$(date +%H:%M:%S)] strategy ${SP_PP}: EXPORT_ONLY，代价表 ${sidecar}"
            return 0
        fi
        if [[ -n "${CEVA_PHASE_ROOT:-}" ]]; then
            extra=(--output-dir "$root")
        fi
    fi
    echo "=== [$(date +%H:%M:%S)] strategy ${SP_PP}: vendor 仿真 ==="
    rm -f "${root}/responses.jsonl"
    python scripts/tune_pipeline.py --config "examples/tune/${config}" \
        ${extra[@]+"${extra[@]}"}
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
    [commfree]="sweep:phase_sweep_commfree.yaml"
    [smallgraph]="smallgraph"
    [strategypp32]="strategy:32"
    [strategypp64]="strategy:64"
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
    [smpuvclosedbatch]="strategy:vc2 strategy:vc4 strategy:vc8 strategy:vc16 strategy:vcf2 strategy:vcf4 strategy:vcf8 strategy:vcf16"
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
    [all]="strategy:32 strategy:32single strategy:16 strategy:8 strategy:4 strategy:tp2c strategy:2 strategy:1b32 strategy:1b16 strategy:1b1 strategy:1out128 strategy:prompt64 strategy:prompt256 strategy:prompt512 strategy:prompt2048 strategy:32c2 strategy:32c4 strategy:32c8 strategy:vc2 strategy:vc4 strategy:vc8 strategy:vc16 strategy:vcf2 strategy:vcf4 strategy:vcf8 strategy:vcf16 tune:phase_bench_batch2.yaml tune:phase_bench_batch4.yaml tune:phase_bench_batch8.yaml tune:phase_bench_batch16.yaml tune:phase_bench_batch32.yaml tune:phase_bench_batch128.yaml tune:phase_bench_fitted64.yaml tune:phase_bench_closedbatch2.yaml tune:phase_bench_closedbatch4.yaml tune:phase_bench_closedbatch8.yaml tune:phase_bench_closedbatch16.yaml tune:phase_bench_closedbatch32.yaml tune:phase_bench_smpu_fitted_b1.yaml tune:phase_bench_smpu_closedbatch2.yaml tune:phase_bench_smpu_closedbatch4.yaml tune:phase_bench_smpu_closedbatch8.yaml tune:phase_bench_smpu_closedbatch16.yaml tune:phase_bench_smpu_closedbatch32.yaml sweep:phase_sweep_bw24.yaml sweep:phase_sweep_bw50.yaml sweep:phase_sweep_bw100.yaml sweep:phase_sweep_bw200.yaml sweep:phase_sweep_bw400.yaml sweep:phase_sweep_bw800.yaml sweep:phase_sweep_bw1000.yaml sweep:phase_sweep_ddr4-2666.yaml sweep:phase_sweep_ddr4-3200.yaml sweep:phase_sweep_ddr5-4800.yaml sweep:phase_sweep_ddr5-5600.yaml sweep:phase_sweep_ddr5-6400.yaml sweep:phase_sweep_clks500.yaml sweep:phase_sweep_clkc500.yaml sweep:phase_sweep_clks1250.yaml sweep:phase_sweep_clkc1250.yaml sweep:phase_sweep_clks1000.yaml sweep:phase_sweep_clkc1000.yaml sweep:phase_sweep_commh05.yaml sweep:phase_sweep_commh2.yaml sweep:phase_sweep_commfree.yaml sweep:phase_sweep_hostbw64.yaml sweep:phase_sweep_hostbw128.yaml sweep:phase_sweep_hostbw512.yaml sweep:phase_sweep_hostbw1024.yaml"
)


if [[ "$MODEL" == "qwen3-32b" ]]; then
    # Qwen3-32B 合法的切分泳道是 pp32（基线）、pp16、pp64；单颗 SMPU、pp8 及以下、
    # tp2 对照、固定 32 核三档、prompt 五档与厂商链合批都不适用，不进任务清单。
    STAGE_TASKS[strategy]="strategy:64 strategy:16"
    STAGE_TASKS[all]="strategy:32 strategy:32single strategy:64 strategy:16 tune:phase_bench_batch2.yaml tune:phase_bench_batch4.yaml tune:phase_bench_batch8.yaml tune:phase_bench_batch16.yaml tune:phase_bench_batch32.yaml tune:phase_bench_batch128.yaml sweep:phase_sweep_bw24.yaml sweep:phase_sweep_bw50.yaml sweep:phase_sweep_bw100.yaml sweep:phase_sweep_bw200.yaml sweep:phase_sweep_bw400.yaml sweep:phase_sweep_bw800.yaml sweep:phase_sweep_bw1000.yaml sweep:phase_sweep_ddr4-2666.yaml sweep:phase_sweep_ddr4-3200.yaml sweep:phase_sweep_ddr5-4800.yaml sweep:phase_sweep_ddr5-5600.yaml sweep:phase_sweep_ddr5-6400.yaml sweep:phase_sweep_clks500.yaml sweep:phase_sweep_clkc500.yaml sweep:phase_sweep_clks1250.yaml sweep:phase_sweep_clkc1250.yaml sweep:phase_sweep_clks1000.yaml sweep:phase_sweep_clkc1000.yaml sweep:phase_sweep_commh05.yaml sweep:phase_sweep_commh2.yaml sweep:phase_sweep_commfree.yaml sweep:phase_sweep_hostbw64.yaml sweep:phase_sweep_hostbw128.yaml sweep:phase_sweep_hostbw512.yaml sweep:phase_sweep_hostbw1024.yaml"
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

# 只读规划模式：按真实命名规则列出阶段产物与策略输入后退出，不跑编译或仿真。
if [[ "${CEVA_LIST_SIDECARS:-0}" == "1" ]]; then
    for task in "${TASKS[@]}"; do
        [[ "${task%%:*}" == "strategy" ]] || continue
        strategy_sidecar_path "${task#strategy:}"
    done
    exit 0
fi
if [[ "${CEVA_LIST_INPUTS:-0}" == "1" ]]; then
    for task in "${TASKS[@]}"; do
        [[ "${task%%:*}" == "strategy" ]] || continue
        strategy_params "${task#strategy:}"
        printf 'profile_json\t%s\n' "$SP_DECODE_PROFILE"
        printf 'profile_json\t%s\n' "$SP_PREFILL_PROFILE"
        printf 'main_log\t%s\n' "$SP_DECODE_LOG"
        printf 'main_log\t%s\n' "$SP_PREFILL_LOG"
        printf 'base_table\t%s\n' "$SP_BASE_TABLE"
        if [[ -n "$SP_DERIVE_GROUP" ]]; then
            printf 'decode_table\t%s\n' "$SP_DECODE_TABLE"
        fi
    done
    exit 0
fi
if [[ "${CEVA_LIST_CONFIGS:-0}" == "1" ]]; then
    for task in "${TASKS[@]}"; do
        kind="${task%%:*}"
        config="${task#*:}"
        case "$kind" in
            strategy)
                strategy_params "$config"
                printf 'strategy_config\t%s\n' "examples/tune/${SP_CONFIG}"
                printf 'strategy_sidecar\t%s\n' "$SP_SIDECAR"
                ;;
            tune|sweep)
                printf '%s_config\t%s\n' "$kind" "examples/tune/${config}"
                ;;
        esac
    done
    exit 0
fi

run_task() {
    local kind="${1%%:*}" config="${1#*:}"
    case "$kind" in
        tune)       run_tune "$config" ;;
        strategy)   run_strategy "$config" ;;
        smallgraph) python scripts/check_comm_small_graph.py ;;
        *)          run_sweep "$config" ;;
    esac
}

# 每个唯一代价表路径只登记一个生成节点：同一 stage 内最先出现的消费任务。
# 所有消费者等待该生成节点并继承失败，不再按任务名前缀特判。
declare -A SIDECAR_PRODUCER=()
declare -A SIDECAR_PRODUCER_BY_TASK=()
for task in "${TASKS[@]}"; do
    if [[ "${task%%:*}" == "strategy" ]]; then
        sc="$(strategy_sidecar_path "${task#strategy:}")"
        if [[ "$MODEL" == "qwen3-32b" && ! -f "$sc" ]]; then
            echo "错误：qwen3-32b 的 vendor sidecar 不存在：${sc}；先用 phase 全流程导出。" >&2
            exit 1
        fi
        SIDECAR_PRODUCER_BY_TASK[$task]="${SIDECAR_PRODUCER[$sc]:-}"
        if [[ -z "${SIDECAR_PRODUCER[$sc]:-}" ]]; then
            SIDECAR_PRODUCER[$sc]="$task"
            SIDECAR_PRODUCER_BY_TASK[$task]="$task"
        fi
    fi
done

task_dependency() {
    local task="$1"
    if [[ "${task%%:*}" == "strategy" ]]; then
        local producer="${SIDECAR_PRODUCER_BY_TASK[$task]:-}"
        if [[ -n "$producer" && "$producer" != "$task" ]]; then
            printf '%s\n' "$producer"
        fi
    fi
}

JOBS=${JOBS:-1}
declare -A PREPARED_SIDECAR=()
declare -A PREP_RC=()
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
    LOG_DIR="${PHASE_ROOT}/_logs/$STAGE"
    mkdir -p "$LOG_DIR"
    declare -A RUNNING=()      # pid → "任务 日志 起始秒"
    declare -A RESULT=()       # 任务 → "退出码 耗时秒"
    declare -A IN_STAGE=()     # 本阶段任务集合，供前置依赖判定
    for task in "${TASKS[@]}"; do
        IN_STAGE[$task]=1
    done
    # 并行发射前按唯一输出路径串行完成代价表生成：共享表只导出一次、
    # 不产生重叠写；生成失败的路径由全部消费者继承失败。
    PARALLEL_PREPARED=1
    declare -A PREPARED_PATHS=()
    prep_failed=0
    for task in "${TASKS[@]}"; do
        [[ "${task%%:*}" == "strategy" ]] || continue
        [[ "$MODEL" == "qwen3-32b" ]] && continue
        sc="$(strategy_sidecar_path "${task#strategy:}")"
        if [[ "${SIDECAR_PRODUCER[$sc]:-}" != "$task" ]]; then
            continue
        fi
        if [[ -n "${PREPARED_PATHS[$sc]:-}" ]]; then
            continue
        fi
        PREPARED_PATHS[$sc]=1
        if ! prepare_strategy_lane "${task#strategy:}"; then
            PREP_RC[$sc]=1
            prep_failed=1
            echo "=== [$(date +%H:%M:%S)] 代价表准备失败：$task（${sc}）"
        fi
    done
    if [[ -n "${EXPORT_ONLY:-}" ]]; then
        if [[ "$prep_failed" != 0 ]]; then exit 1; fi
        echo "=== [$(date +%H:%M:%S)] EXPORT_ONLY 完成：$STAGE"
        exit 0
    fi
    BASELINE_PID=""
    BASELINE_FAILED=0
    queue=("${TASKS[@]}")
    while (( ${#queue[@]} || ${#RUNNING[@]} )); do
        for i in "${!queue[@]}"; do
            task="${queue[$i]}"
            if [[ "${task%%:*}" == "strategy" ]]; then
                sc="$(strategy_sidecar_path "${task#strategy:}")"
                if [[ "${PREP_RC[$sc]:-0}" != 0 ]]; then
                    RESULT[$task]="failed(prepare) ${PREP_RC[$sc]}"
                    echo "=== [$(date +%H:%M:%S)] 跳过 $task：代价表准备失败"
                    unset "queue[$i]"
                    continue
                fi
            fi
            dep="$(task_dependency "$task")"
            if [[ -n "$dep" && -n "${IN_STAGE[$dep]:-}" ]]; then
                # 前置任务尚未完成时先等待；失败则跳过并记为失败。
                if [[ -z "${RESULT[$dep]+present}" ]]; then
                    continue
                fi
                dep_rc="${RESULT[$dep]%% *}"
                if [[ "$dep_rc" != "0" ]]; then
                    RESULT[$task]="skipped(前置失败) 0"
                    echo "=== [$(date +%H:%M:%S)] 跳过 $task：前置 $dep 失败（rc=$dep_rc）"
                    unset "queue[$i]"
                    continue
                fi
            fi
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
