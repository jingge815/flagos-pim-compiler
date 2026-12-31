#!/bin/bash
# CEVA 性能评测一键入口：激活环境、设置 PATH 并转发到编排器。
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["pytorch_env_script"])' "$REPO_ROOT/paths.json")"
export PATH="$HOME/.local/bin:$PATH"
exec python "$REPO_ROOT/scripts/ceva_perf_eval.py" "$@"
