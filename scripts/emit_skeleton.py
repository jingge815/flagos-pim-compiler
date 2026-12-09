#!/usr/bin/env python3
"""从 HF 模型目录自产 GeneSim 图骨架 IR，不产任何放置产物。

独立入口：进程内编译一次并从 FX 图发射，与主链 run_full_pipeline 的 [A]
步同一个 _emit_self_skeleton（同一份编译与发射逻辑，不是第二条实现）。
采集器（genesim src/predictor/collect.py 场景模式）与离线工具用它拿
骨架，不再依赖 genesim 的 scripts/model_parser.py。

用法（先 source paths.json 里的 pytorch_env_script）：

    python scripts/emit_skeleton.py --model-dir <模型目录> \
        --output <路径>.ir --num-stages 2 --num-dpus 8

骨架 IR 描述模型图结构，切分只影响编译入参、不改变骨架内容；批/池旋钮
与主链同语义（编译并发契约，缺省自动定容）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.architectures import architecture_of
from genesim_bridge.paths import llama2_7b_model_dir
from scripts.run_full_pipeline import _emit_self_skeleton


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir", default=None,
        help="模型目录（读 config.json 定架构），默认取 paths 里的 llama2_7b")
    parser.add_argument(
        "--output", default=None,
        help="骨架 IR 输出路径；缺省写 <模型目录>/<artifact>.ir")
    parser.add_argument("--num-stages", type=int, default=4,
                        help="编译策略的流水段数（只进编译，不改变骨架）")
    parser.add_argument("--num-dpus", type=int, default=8)
    parser.add_argument("--num-request-slots", type=int, default=1,
                        help="编译期请求槽数，与主链 --max-requests 同语义")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="编译静态 B（合并组宽），与主链 --batch-size 同语义")
    parser.add_argument("--act-pool-slots", type=int, default=None,
                        help="激活窗口池深；缺省按 MRAM 预算自动定容")
    parser.add_argument("--num-parallel-slots", type=int, default=None,
                        help="并行窗口数上限；缺省自动定容")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_dir = Path(args.model_dir) if args.model_dir else llama2_7b_model_dir()
    _model_type, arch = architecture_of(model_dir)
    out_ir = Path(args.output) if args.output else model_dir / f"{arch.artifact}.ir"
    _emit_self_skeleton(
        model_dir, arch, out_ir,
        num_stages=args.num_stages, num_dpus=args.num_dpus,
        num_request_slots=args.num_request_slots,
        batch_size=args.batch_size,
        act_pool_slots=args.act_pool_slots,
        num_parallel_slots=args.num_parallel_slots)
    print(f"图骨架已生成: {out_ir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
