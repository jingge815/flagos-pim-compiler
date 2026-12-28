#!/usr/bin/env bash
# CEVA 全流程一键入口（单核与多核级联共用）：
#   图编译（按策略导出 bundle）→ 清单校验 → 算子编译（厂商 GC）→ GML+bin
#   → 按核 DDR 布局 → 级联蓝图 → 仿真 → token 判定 → 性能评估
#
# 用法：
#   bash scripts/run_ceva_pipeline.sh --run-name NAME [--decode-steps 10]
#        [--num-ceva 2] [--strategy pp2|tp2] [--token-check warn|strict]
#        [--dry-run] [--fresh]
#
# 不带 --num-ceva 时保持现有单核行为不变（需求 R6）：
# 默认等价旧版命令 `run_ceva_pipeline.sh --run-name NAME --decode-steps 10`。
# 多核必须显式传 --num-ceva 2 --strategy pp2|tp2。
# 若确需用受保护基线名（如 ours_e2e）跑多核，先备份基线，再设
# ALLOW_PROTECTED_RUN=1 显式放行。
# 产物：<workspace>/runs/NAME/results/{verdict.txt, cascade_eval.json, cascade_eval.txt}
#
# 说明：单核基线 runs/single_ours 存在时，级联评估自动用它作同口径参照
# （厂商 app 与段式 app 每层开销差 2.29 倍，跨口径比较会把偏差放大到 55%）。

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTORCH_ENV=${PYTORCH_ENV_SCRIPT:-$(python3 -c \
    'import json, sys; print(json.load(open(sys.argv[1]))["pytorch_env_script"])' \
    "$REPO_ROOT/paths.json")}

if [[ ! -f "$PYTORCH_ENV" ]]; then
    echo "错误：找不到 PyTorch 环境脚本 $PYTORCH_ENV" >&2
    exit 1
fi

# 参数是否合法只由主流程自己判：外壳用主流程的参数解析取到运行名、核数与策略，再用主流程的
# 参数检查（run_full_pipeline.ceva_argument_problem）决定放不放行。外壳不按选项名写任何预检，
# 缩写、--opt=value 这些写法与主流程一致，不合法的命令在进入主流程之前按同一个说法拒绝；
# 参数都合法时再按核数与运行名决定要不要保护在用的基线（缺运行名由主流程的检查报，不会写到
# bundles/None）。
source "$PYTORCH_ENV"
verdict=$(python - "$REPO_ROOT" "$@" <<'PY'
import sys

repo, argv = sys.argv[1], sys.argv[2:]
sys.path[:0] = [f"{repo}/scripts", repo]
import run_full_pipeline as pipeline

sys.argv = ["run_full_pipeline.py", "--backend", "ceva", *argv]
args = pipeline.parse_args()
problem = pipeline.ceva_argument_problem(args)
if problem:
    print(f"错误: {problem}", file=sys.stderr)
    sys.exit(2)
print("cascade" if args.num_ceva > 1 else "single", args.run_name)
PY
)
read -r branch run_name <<<"$verdict"
if [[ "$branch" == "cascade" ]]; then
    # 保护在用基线：多核覆盖会毁掉 token 对拍与评估的参照物
    # （单核重跑基线是需求引用的合法命令，不拦）。
    # ALLOW_PROTECTED_RUN=1 是显式逃生口：调用方须先备份基线并自行承担参照物切换。
    if [[ "${ALLOW_PROTECTED_RUN:-0}" != "1" ]]; then
        for protected in ours_e2e pp2_e2e pp2_v3 single_ours; do
            if [[ "$run_name" == "$protected" ]]; then
                echo "错误：$protected 是在用基线，不能作为多核运行的 --run-name" >&2
                exit 2
            fi
        done
    else
        echo "警告：ALLOW_PROTECTED_RUN=1，允许用受保护基线名启动多核运行" >&2
    fi
fi

exec python "$REPO_ROOT/scripts/run_full_pipeline.py" --backend ceva "$@"
