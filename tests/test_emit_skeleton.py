"""scripts/emit_skeleton.py：自产骨架的独立 CLI 入口（采集器消费）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory) -> Path:
    """1 层微型 llama：emit_skeleton 只读 config 与权重形状，越小越快。"""
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=128, hidden_size=128, intermediate_size=256,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=64,
    )).eval().half()
    model_dir = tmp_path_factory.mktemp("emit_skeleton") / "model"
    model.save_pretrained(model_dir)
    return model_dir


def test_emit_skeleton_writes_a_genesim_schema_ir(
        tiny_model_dir, tmp_path, monkeypatch) -> None:
    """CLI 落一份 genesim schema 的骨架 IR：GEMM 带投影身份、零子进程。"""
    import scripts.emit_skeleton as emit_skeleton

    out = tmp_path / "skeleton.ir"
    monkeypatch.setattr(
        sys, "argv", ["emit_skeleton.py", "--model-dir", str(tiny_model_dir),
                      "--output", str(out), "--num-stages", "1",
                      "--num-dpus", "4"])
    assert emit_skeleton.main() == 0

    assert out.is_file(), f"没有产出 {out}"
    ir = json.loads(out.read_text())
    assert ir["model_type"] == "llama"
    assert ir["num_layers"] == 1
    gemm_roles = {op.get("semantic_role") for op in ir["operators"]
                  if op["op_type"] == "GEMM"}
    assert {"q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj", "lm_head"} <= gemm_roles
    # 与主链同一次编译源：指纹字段齐，加载方（genesim ModelIR.load）可读回。
    assert ir["model_fingerprint"]
    assert ir["parameter_bytes"] == ir["num_parameters"] * 2


def test_emit_skeleton_runs_no_subprocess(
        tiny_model_dir, tmp_path, monkeypatch) -> None:
    """骨架自产不调任何子进程（model_parser/放置导出都不该出现）。"""
    import scripts.emit_skeleton as emit_skeleton

    runs: list[str] = []
    monkeypatch.setattr(
        "scripts.run_full_pipeline._run",
        lambda cmd, **k: runs.append(str(cmd)))
    out = tmp_path / "skeleton.ir"
    monkeypatch.setattr(
        sys, "argv", ["emit_skeleton.py", "--model-dir", str(tiny_model_dir),
                      "--output", str(out), "--num-stages", "1",
                      "--num-dpus", "4"])
    assert emit_skeleton.main() == 0
    assert runs == [], runs
