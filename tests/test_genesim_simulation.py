"""genesim 端到端仿真的慢速冒烟。

仿真本身要十几分钟，不进快速回归（`-m "not slow"` 排除）。这里真的调用
流水线的仿真步骤，而不是只读上一次的产物——只读产物的话，仿真彻底坏掉时
只要六小时内有人手工跑过一次，测试照样是绿的。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from genesim_bridge.paths import genesim_root
from scripts import run_full_pipeline as rfp
from scripts.run_full_pipeline import limited_config, step_e_simulate

# 与流水线默认配置一致：tp2_pp4，按算子编译器实测的分块算成本。
_CONFIG = "sim_llama2_7b_pp_tp2pp4_globalcost.yaml"


@pytest.mark.slow
def test_simulation_produces_a_summary(tmp_path: Path) -> None:
    """跑一次仿真，核对产物里的请求数与输出 token。

    `step_e_simulate` 会清掉 pim_traces 重编，所以这次运行的每个算子都
    重新走过 trace 生成；它内部还会核对 pim mlir 的来源（见流水线的
    `verify_trace_provenance`），模板产物不会蒙混过关。
    """
    genesim = genesim_root()
    summary = step_e_simulate(
        genesim, _CONFIG, tmp_path, label="pytest",
        results_dir=tmp_path / "results",
    )

    summary_path = genesim / "results" / "summary.json"
    assert summary_path.is_file(), f"仿真没产出 {summary_path}"
    assert json.loads(summary_path.read_text()) == summary

    assert summary["completed_requests"] > 0, summary["completed_requests"]
    assert summary["processed_tokens"] > 0, summary["processed_tokens"]
    assert summary["total_time_s"] > 0
    assert summary["throughput_tokens_per_s"] > 0
    # processed_tokens 是 prompt + generated，只处理了 prompt 也会 > 0。
    # 需求 P1 要的是输出 token，钉输出侧的吞吐。
    assert summary["throughput_output_tokens_per_s"] > 0, summary


def test_default_request_count_follows_the_config() -> None:
    """不带参数跑时，仿真请求数跟随配置，不另设默认上限。

    评审 r2 问题 2：`--max-requests` 默认 1 把端到端仿真的默认覆盖从配置里的
    10 个请求降到 1 个，而文档记录的数字是 10 个请求。默认应跟随配置，
    需要收短时显式传参。
    """
    import sys

    from scripts.run_full_pipeline import parse_args

    saved = sys.argv
    sys.argv = ["run_full_pipeline.py"]
    try:
        args = parse_args()
    finally:
        sys.argv = saved
    assert args.max_requests is None, args.max_requests


def test_limited_config_caps_the_request_count(tmp_path: Path) -> None:
    """默认只仿 1 个请求，覆盖 prefill 与 decode 即可。

    10 个请求共 8084 个 token，仿真要二十多分钟。第 1 个请求是 726 个输入
    token、69 个输出 token，两种阶段都有。原配置不能改，genesim 仓的 yaml
    还要能复现完整数字。
    """
    genesim = genesim_root()
    source = genesim / "conf" / _CONFIG
    out = limited_config(source, tmp_path / "conf", max_requests=1)
    import yaml
    loaded = yaml.safe_load(out.read_text())
    assert loaded["trace"]["num_requests"] == 1
    assert yaml.safe_load(source.read_text())["trace"]["num_requests"] == 10


def _write_fake_sim_setup(tmp_path: Path, *, with_pimir: bool) -> tuple[Path, Path]:
    """搭一个最小的「仿真 IR + sidecar + 配置」三件套，返回 (假 genesim 根, 配置路径)。"""
    genesim = tmp_path / "genesim"
    (genesim / "models").mkdir(parents=True)
    ir = {
        "operators": [
            {"op_id": 0, "op_type": "MODEL_INPUT"},
            {"op_id": 1, "op_type": "GEMM"},
            {"op_id": 2, "op_type": "ROPE"},
            {"op_id": 3, "op_type": "MODEL_OUTPUT"},
        ]
    }
    (genesim / "models" / "sim.ir").write_text(json.dumps(ir))
    sidecar = {"operators": {"1": {"pimir_path": "/x/1.pimir.mlir"}}}
    if with_pimir:
        sidecar["operators"]["2"] = {"pimir_path": "/x/2.pimir.mlir"}
    (genesim / "models" / "placement.json").write_text(json.dumps(sidecar))
    config = tmp_path / "sim.yaml"
    config.write_text(
        'model:\n  ir_path: "models/sim.ir"\n'
        'scheduler:\n  compiler_placement_file: "models/placement.json"\n'
    )
    return genesim, config


def test_verify_sim_ir_matches_sidecar_accepts_matching_pair(tmp_path: Path) -> None:
    """IR 与 sidecar 同套编号时放行（入口/出口算子本就不在 sidecar 里）。"""
    from scripts.run_full_pipeline import verify_sim_ir_matches_sidecar

    genesim, config = _write_fake_sim_setup(tmp_path, with_pimir=True)
    verify_sim_ir_matches_sidecar(genesim, config)


def test_verify_sim_ir_matches_sidecar_rejects_stale_ir(tmp_path: Path) -> None:
    """注意力算子查不到 pimir_path 时必须在仿真启动前报出来。"""
    from scripts.run_full_pipeline import StepFailed, verify_sim_ir_matches_sidecar

    genesim, config = _write_fake_sim_setup(tmp_path, with_pimir=False)
    with pytest.raises(StepFailed, match="ROPE"):
        verify_sim_ir_matches_sidecar(genesim, config)


def test_verify_sim_ir_matches_sidecar_skips_without_sidecar(tmp_path: Path) -> None:
    """配置里没有 compiler_placement_file 时没有可对拍对象，直接返回。"""
    from scripts.run_full_pipeline import verify_sim_ir_matches_sidecar

    config = tmp_path / "sim.yaml"
    config.write_text('model:\n  ir_path: "models/sim.ir"\n')
    verify_sim_ir_matches_sidecar(tmp_path, config)


def test_ir_op_ids_reads_the_sequence_in_order(tmp_path: Path) -> None:
    """编号序列是精化 IR 与图骨架「同套」的判据，顺序不同就算不同。"""
    from scripts.run_full_pipeline import _ir_op_ids

    a = tmp_path / "a.ir"
    b = tmp_path / "b.ir"
    a.write_text(json.dumps({"operators": [{"op_id": 0}, {"op_id": 1}, {"op_id": 2}]}))
    b.write_text(json.dumps({"operators": [{"op_id": 0}, {"op_id": 2}, {"op_id": 1}]}))
    assert _ir_op_ids(a) == [0, 1, 2]
    assert _ir_op_ids(a) != _ir_op_ids(b)


# ---------------------------------------------------------------------------
# Qwen3-32B 的仿真冒烟：产物与输出目录全部落在临时目录，不碰 genesim 的共享目录。
# ---------------------------------------------------------------------------


def _scenario_conf(genesim: Path, out_dir: Path, **inputs: Path) -> Path:
    """在 genesim 目录下起子进程调它的 `write_scenario_conf`，做法同 `resolve_scenario`。

    画像取流水线的缺省画像；放置、精化 IR、轨迹与两个输出目录由 `inputs` 给出。
    配置落到 `out_dir`，不写 genesim 的 `results/scenario/`。
    """
    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from config_loader import write_scenario_conf\n"
        "inputs = {k: Path(v) for k, v in json.loads(sys.argv[3]).items()}\n"
        "print(write_scenario_conf(Path(sys.argv[1]), model='qwen3-32b', "
        "out_dir=Path(sys.argv[2]), **inputs))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(rfp.DEFAULT_PROFILE), str(out_dir),
         json.dumps({name: str(path) for name, path in inputs.items()})],
        cwd=genesim, capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": "src"})
    if result.returncode != 0:
        raise RuntimeError(f"派生场景配置失败：{result.stderr.strip()}")
    return Path(result.stdout.strip().splitlines()[-1])


def _shared_output_state(genesim: Path) -> dict[str, tuple[int, int]]:
    """共享产物目录里每个条目的修改时间与大小，仿真前后各取一次作对比。"""
    state = {}
    for name in ("results", "pim_traces", "models", "traces"):
        root = genesim / name
        if root.is_dir():
            for path in (root, *sorted(root.rglob("*"))):
                info = path.stat()
                state[str(path.relative_to(genesim))] = (info.st_mtime_ns, info.st_size)
    return state


def _save_head_dim_128_qwen3(model_dir: Path) -> None:
    """落盘一份注意力几何同 Qwen3-32B 的零权重小配置，16 层、tp4_pp16 下有合法切分。

    head_dim 必须是 128：genesim 的严格模式按符号维代表值 128 核对注意力
    矩阵乘产物的末维。仿真只读形状，权重清零后结果不随随机数变化。
    """
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(
        hidden_size=384, num_hidden_layers=16, num_attention_heads=64,
        num_key_value_heads=8, head_dim=128, intermediate_size=576, vocab_size=512)
    model = Qwen3ForCausalLM(config).to(torch.float16)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    model.save_pretrained(model_dir)


@pytest.mark.slow
def test_qwen3_simulation_produces_a_summary(tmp_path: Path) -> None:
    """Qwen3-32B 真模型的仿真冒烟：读收尾流程留在共享目录的产物，只跑 1 个请求。"""
    genesim = genesim_root()
    inputs = {
        "placement": genesim / "models" / "qwen3_32b_tp8_pp8_placement.json",
        "trace": genesim / "traces" / "qwen3_32b.trace",
        "ir_path": genesim / "models" / "qwen3_32b_pimir.ir",
    }
    missing = [str(path) for path in inputs.values() if not path.is_file()]
    if missing:
        pytest.skip(f"缺 Qwen3-32B 的仿真产物，先跑 run_all.sh --model qwen3-32b：{missing}")
    before = _shared_output_state(genesim)
    sim_results, sim_traces = tmp_path / "results", tmp_path / "pim_traces"
    config = _scenario_conf(genesim, tmp_path / "scenario", **inputs,
                            results_dir=sim_results, pim_traces_dir=sim_traces)

    summary = step_e_simulate(
        genesim, config, tmp_path / "logs", label="qwen3",
        results_dir=tmp_path / "results_copy", max_requests=1,
        sim_results=sim_results, trace_dir=sim_traces)

    assert summary["completed_requests"] == 1, summary
    assert _shared_output_state(genesim) == before, "仿真改写了 genesim 的共享产物目录"


@pytest.mark.slow
def test_qwen3_head_dim_128_small_config_simulates_in_genesim(
    tmp_path: Path, monkeypatch,
) -> None:
    """head_dim 128 的小配置按 main 的顺序走完图骨架到仿真，只跑 1 个请求。

    放置导出是子进程，模型目录经环境变量传给它；产物、日志与仿真输出都指
    临时目录。轨迹用冻结的 llama2 轨迹，token 编号只是占位。
    """
    genesim = genesim_root()
    model_dir = tmp_path / "model"
    _save_head_dim_128_qwen3(model_dir)
    monkeypatch.setenv("QWEN3_32B_MODEL_DIR", str(model_dir))
    monkeypatch.setattr(rfp, "_ACTIVE_STEM", "qwen3_32b")
    num_stages, num_dpus = 16, 64
    log_dir = tmp_path / "logs"
    work_dir = log_dir / "work"
    models_dir = work_dir / "models"
    models_dir.mkdir(parents=True)
    before = _shared_output_state(genesim)

    ir_path = rfp.step_a_model_ir(
        genesim, model_dir, log_dir, out_path=models_dir / "qwen3_32b.ir")
    plan_path = rfp.step_zero_pu_mapping(
        genesim, ir_path, num_stages, num_dpus, log_dir,
        sim_config=rfp.resolve_scenario(genesim, rfp.DEFAULT_PROFILE),
        out_dir=models_dir)
    placement = rfp.step_bcd_export(
        num_stages, num_dpus, log_dir, plan_path=plan_path,
        profile=rfp.DEFAULT_PROFILE, models_dir=models_dir, ir_path=ir_path)
    pimir_ir = rfp.step_a2_refine_pimir_ir(
        genesim, ir_path, log_dir, placement=placement, models_dir=models_dir)
    sim_results, sim_traces = work_dir / "results", work_dir / "pim_traces"
    config = _scenario_conf(
        genesim, log_dir / "scenario", placement=placement,
        trace=genesim / "traces" / "llama2_7b.trace", ir_path=pimir_ir,
        results_dir=sim_results, pim_traces_dir=sim_traces)

    summary = rfp.step_e_simulate(
        genesim, config, log_dir, label="qwen3_small",
        results_dir=work_dir / "results_copy", max_requests=1,
        sim_results=sim_results, trace_dir=sim_traces)

    assert summary["completed_requests"] == 1, summary
    sim_logs = list(log_dir.glob("e_sim_*.log"))
    assert len(sim_logs) == 1, sim_logs
    # 逐头归一化夹在 q、k 投影与下游视图算子之间，张量并行下必须被当作整层算子展开。
    expanded = re.findall(
        r"Expanded (\d+) tensor-parallel operators", sim_logs[0].read_text())
    assert expanded and sum(map(int, expanded)) > 0, sim_logs[0].read_text()[-2000:]
    rfp.verify_trace_provenance(genesim, trace_dir=sim_traces)
    assert _shared_output_state(genesim) == before, "仿真改写了 genesim 的共享产物目录"
