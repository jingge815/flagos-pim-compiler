"""G7 全链路集成：tiny 模型 → 编译并发槽位 → sidecar v4 → GeneSim 子进程仿真。

审计 S-P2-3：4 个并发请求经 `--max-requests` 映射进编译侧 `num_request_slots`，
穿 编译器 → oplevel 精化 → placement sidecar（v4 并发块）→ genesim 全链路，
断言 `completed_requests == 4` 且 summary.json 带三个并发语义读数。张量
batch 维的执行侧对拍在 `test_group_execution`；GeneSim 侧 M2 已按物理组
执行（可合并算子一次 profile 服务整批、逐行算子按行服务），本链 B=1 产物
不触发跨请求分组，M2 语义由 `test_pipeline_execution` 常驻用例覆盖。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).parent.parent))

from genesim_bridge.paths import genesim_root

GENESIM = genesim_root(required=False)

pytestmark = pytest.mark.skipif(
    GENESIM is None or not (GENESIM / ".venv" / "bin" / "python").is_file(),
    reason="genesim 仓库或其 .venv 不在本机，跳过全链路集成")


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory) -> Path:
    """4 层 tiny Llama 存盘：编译器要用真实权重，model_parser 读 config。"""
    torch.manual_seed(0)
    # hidden 取 128：算子编译器 dynamic_quant 按 groupSize=128 分组，hidden
    # 小于它整除不了会直接编不出 pim mlir（真实 7B 是 4096，天然整除）。
    model = LlamaForCausalLM(LlamaConfig(
        hidden_size=128, intermediate_size=256, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=4, vocab_size=128,
        max_position_embeddings=64,
    )).eval().half()
    model_dir = tmp_path_factory.mktemp("tiny_llama") / "model"
    model.save_pretrained(model_dir)
    return model_dir


@pytest.fixture(scope="module")
def pipeline_run(tiny_model_dir, tmp_path_factory) -> dict:
    """跑一次全流程子进程，产物与日志都落在本次 tmp 目录里。"""
    repo_root = Path(__file__).parent.parent
    log_dir = tmp_path_factory.mktemp("mbpipe")
    cmd = [
        sys.executable, "scripts/run_full_pipeline.py",
        "--model-dir", str(tiny_model_dir),
        "--run-name", f"mbpipe_{log_dir.name}",
        "--max-requests", "4",
        "--legacy",
        "--log-dir", str(log_dir),
    ]
    proc = subprocess.run(
        cmd, cwd=repo_root, capture_output=True, text=True, timeout=900)
    return {"proc": proc, "log_dir": log_dir}


def test_pipeline_completes_four_requests(pipeline_run) -> None:
    """全流程退出码 0，仿真完成 4 个请求。"""
    proc = pipeline_run["proc"]
    assert proc.returncode == 0, (
        f"全流程失败（exit={proc.returncode}）\nstdout 尾部:\n{proc.stdout[-3000:]}"
        f"\nstderr 尾部:\n{proc.stderr[-2000:]}")


def test_summary_reports_concurrency_semantics(pipeline_run) -> None:
    """summary.json：completed_requests == 4，三个并发语义读数落盘。"""
    proc = pipeline_run["proc"]
    assert proc.returncode == 0, proc.stdout[-2000:]
    log_dir = pipeline_run["log_dir"]
    summaries = sorted(log_dir.glob("*/results_pimir/summary.json"))
    assert summaries, f"运行目录下没有 summary.json：{sorted(log_dir.iterdir())}"
    summary = json.loads(summaries[0].read_text())
    assert summary["completed_requests"] == 4, summary["completed_requests"]
    for key in ("configured_max_inflight_requests",
                "effective_max_inflight_requests",
                "max_observed_inflight_requests"):
        assert key in summary, f"summary 缺并发读数 {key}：{sorted(summary)}"

    # sidecar v4 并发块跟着链路一起落盘，槽位与 --max-requests 一致。
    sidecars = sorted(log_dir.glob("*/artifacts/*_placement.json"))
    assert sidecars, "artifacts 下没有 placement sidecar"
    sidecar = json.loads(sidecars[0].read_text())
    assert sidecar["version"] == 4, sidecar.get("version")
    assert sidecar["concurrency"]["num_request_slots"] == 4
