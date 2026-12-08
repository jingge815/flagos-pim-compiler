"""genesim 端到端仿真的慢速冒烟。

仿真本身要十几分钟，不进快速回归（`-m "not slow"` 排除）。这里真的调用
流水线的仿真步骤，而不是只读上一次的产物——只读产物的话，仿真彻底坏掉时
只要六小时内有人手工跑过一次，测试照样是绿的。
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from genesim_bridge.paths import genesim_root
from scripts.run_full_pipeline import prepare_simulation_config, step_e_simulate

# 与流水线默认配置一致：tp2_pp4，按算子编译器实测的分块算成本。
_CONFIG = "sim_llama2_7b_pp_tp2pp4_globalcost.yaml"


@pytest.mark.slow
def test_simulation_produces_a_summary(tmp_path: Path) -> None:
    """跑一次仿真，核对产物里的请求数与输出 token。

    `step_e_simulate` 每次使用本次运行号下的独立空 trace 目录，所以这次
    运行的每个算子都重新走过 trace 生成；它内部还会核对 pim mlir 的来源
    （见流水线的 `verify_trace_provenance`），模板产物不会蒙混过关。
    """
    genesim = genesim_root()
    summary = step_e_simulate(
        genesim, _CONFIG, tmp_path, label="pytest",
        results_dir=tmp_path / "results",
    )

    summary_path = tmp_path / "results" / "summary.json"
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


def test_simulation_config_can_cap_the_request_count(tmp_path: Path) -> None:
    """收短仿真的入口是 prepare_simulation_config 的 max_requests 参数。

    10 个请求共 8084 个 token，仿真要二十多分钟。第 1 个请求是 726 个输入
    token、69 个输出 token，两种阶段都有。原配置不能改，genesim 仓的 yaml
    还要能复现完整数字。
    """
    genesim = genesim_root()
    source = genesim / "conf" / _CONFIG
    out = prepare_simulation_config(source, tmp_path / "conf", max_requests=1)
    import yaml
    loaded = yaml.safe_load(out.read_text())
    assert loaded["trace"]["num_requests"] == 1
    assert yaml.safe_load(source.read_text())["trace"]["num_requests"] == 10


def _bundle_of_models(models: Path, root: Path) -> Path:
    """把假 genesim 的 models/sim.ir + placement.json 收进束，返回束目录。

    编译器侧复核只走清单身份等式，条目里的 pimir_path 可以是幻影路径。
    """
    _bundle_of_models.seq += 1
    return _finalize_bundle(
        root, json.loads((models / "sim.ir").read_text()),
        json.loads((models / "placement.json").read_text()),
        run_tag=f"vt{_bundle_of_models.seq:04d}")


_bundle_of_models.seq = 0


def test_simulation_config_binds_whole_graph_keys(tmp_path: Path) -> None:
    """--whole-graph 双跑的整图侧配置带 model.whole_graph_* 两键。"""
    genesim = genesim_root()
    source = genesim / "conf" / _CONFIG
    prefill = tmp_path / "whole_prefill.mlir"
    prefill.write_text("// pim.whole-graph version 1\n")
    decode = tmp_path / "whole_decode.mlir"
    decode.write_text("// pim.whole-graph version 1\n")
    out = prepare_simulation_config(
        source, tmp_path / "conf", whole_graph=(prefill, decode))
    import yaml
    loaded = yaml.safe_load(out.read_text())
    assert loaded["model"]["whole_graph_prefill"] == str(prefill.resolve())
    assert loaded["model"]["whole_graph_decode"] == str(decode.resolve())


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
    bundle = _bundle_of_models(genesim / "models", tmp_path / "prod")
    config = tmp_path / "sim.yaml"
    config.write_text(
        'model:\n  ir_path: ""\n'
        f'scheduler:\n  product_bundle: "{bundle}"\n'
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


def _write_trace(
    traces: Path, op_id: int, op_type: str,
    source: str | None, *, parent: int = -1,
    pimir_sha256: str | None = None, num_instructions: int = 0,
    expert_id: int | None = None,
    pimir: dict | None = None,
    input_shapes: list | None = None,
    output_shapes: list | None = None,
) -> None:
    """按 GeneSim `save_trace_file` 的布局写一条最小 trace。"""
    import struct

    traces.mkdir(parents=True, exist_ok=True)
    signature = {} if source is None else {"trace_source": source}
    if pimir_sha256 is not None:
        signature["pimir_sha256"] = pimir_sha256
    meta = {
        "op_id": op_id,
        "op_type": op_type,
        "num_instructions": num_instructions,
        "compile_signature": signature,
    }
    if expert_id is not None:
        meta["expert_id"] = expert_id
    if parent >= 0:
        meta["parent_op_id"] = parent
    if pimir is not None:
        meta["pimir"] = pimir
    if input_shapes is not None:
        meta["input_shapes"] = input_shapes
    if output_shapes is not None:
        meta["output_shapes"] = output_shapes
    body = json.dumps(meta).encode()
    header = b"PIMT" + struct.pack("<I", 1) + struct.pack("<Q", 0) \
        + struct.pack("<I", len(body))
    (traces / f"op_{op_id}_{op_type}.pim_trace").write_bytes(header + body)


def test_trace_without_a_source_field_is_rejected(tmp_path: Path) -> None:
    """无 trace_source 的 trace 以 unknown 计数，必须拒绝而不是放行。"""
    from scripts.run_full_pipeline import StepFailed, verify_trace_provenance

    genesim, config = _trace_provenance_setup(tmp_path)
    _write_trace(genesim / "pim_traces", 7, "ROPE", None)
    with pytest.raises(StepFailed, match="unknown"):
        verify_trace_provenance(genesim, config)


def _trace_provenance_setup(tmp_path: Path) -> tuple[Path, Path]:
    """搭一份「仿真 IR + sidecar + 配置」，返回 (genesim 根, 配置路径)。"""
    genesim = tmp_path / "genesim"
    models = genesim / "models"
    models.mkdir(parents=True)
    (models / "sim.ir").write_text(json.dumps({
        "operators": [
            {"op_id": 1, "op_type": "GEMM"},
            {"op_id": 2, "op_type": "ROPE"},
        ],
        "dependencies": [],
        "subgraphs": [[1, 2]],
    }))
    (models / "placement.json").write_text(json.dumps({
        "operators": {
            "1": {"pimir_path": "/x/1.pimir.mlir"},
            "2": {"pimir_path": "/x/2.pimir.mlir"},
        },
    }))
    bundle = _bundle_of_models(models, tmp_path / "prod")
    config = tmp_path / "sim.yaml"
    config.write_text(
        'model:\n  ir_path: ""\n'
        f'scheduler:\n  product_bundle: "{bundle}"\n'
    )
    return genesim, config


def test_trace_provenance_rejects_a_missing_required_op(tmp_path: Path) -> None:
    """源 IR 要求的算子没有 pimir trace 时必须失败，不能只看来源计数。"""
    from scripts.run_full_pipeline import StepFailed, verify_trace_provenance

    genesim, config = _trace_provenance_setup(tmp_path)
    _write_trace(genesim / "pim_traces", 1, "GEMM", "pimir")
    with pytest.raises(StepFailed, match="没有 pimir 来源"):
        verify_trace_provenance(genesim, config)


def test_trace_provenance_accepts_expanded_shards_as_parent_coverage(
    tmp_path: Path,
) -> None:
    """TP 展开出的分片用 parent_op_id 回指源算子，不能误报缺算子。"""
    from scripts.run_full_pipeline import verify_trace_provenance

    genesim, config = _trace_provenance_setup(tmp_path)
    _write_trace(genesim / "pim_traces", 100, "GEMM", "pimir", parent=1)
    _write_trace(genesim / "pim_traces", 101, "ROPE", "pimir", parent=2)
    verify_trace_provenance(genesim, config)


def test_trace_provenance_accepts_whole_graph_traces(tmp_path: Path) -> None:
    """整图模式的 trace 来源是 whole_graph：模板来自整图文件，同样算覆盖。

    整图 trace 的身份链是「整图文件内容哈希」而不是 sidecar 的逐算子
    pimir_sha256，逐条签名核对不适用，但算子要在源 IR 里、类型要一致。
    """
    from scripts.run_full_pipeline import verify_trace_provenance

    genesim, config = _trace_provenance_setup(tmp_path)
    _write_trace(genesim / "pim_traces", 1, "GEMM", "whole_graph")
    _write_trace(genesim / "pim_traces", 2, "ROPE", "whole_graph")
    verify_trace_provenance(genesim, config)


def test_audit_sidecar_coverage_rejects_missing_device_op(tmp_path: Path) -> None:
    """覆盖集合由源 IR 定义：缺条目的设备算子不能因落点不同而消失。"""
    from scripts.run_full_pipeline import StepFailed, audit_sidecar_coverage

    ir = {
        "operators": [
            {"op_id": 0, "op_type": "MODEL_INPUT"},
            {"op_id": 1, "op_type": "GEMM", "semantic_role": "q_proj",
             "expert_id": -1},
            {"op_id": 2, "op_type": "ROPE", "device_hint": "pim"},
            {"op_id": 3, "op_type": "MODEL_OUTPUT"},
        ],
        "dependencies": [], "subgraphs": [[1, 2]],
    }
    sidecar = {"operators": {
        "1": {"op_type": "GEMM", "semantic_role": "q_proj",
              "pimir_path": "/x/1.pimir.mlir"},
    }}
    with pytest.raises(StepFailed, match="ROPE"):
        audit_sidecar_coverage(ir, sidecar)


def test_audit_sidecar_coverage_rejects_an_unknown_exemption() -> None:
    """未知算子不能借 pimir_exempt_ops 绕过覆盖校验。"""
    from scripts.run_full_pipeline import StepFailed, audit_sidecar_coverage

    ir = {
        "operators": [
            {"op_id": 0, "op_type": "GEMM", "expert_id": -1},
            {"op_id": 1, "op_type": "BRAND_NEW_OP", "device_hint": "pim"},
        ],
        "dependencies": [], "subgraphs": [[0, 1]],
    }
    sidecar = {
        "operators": {
            "0": {"op_type": "GEMM", "pimir_path": "/x/0.pimir.mlir"},
        },
        "pimir_exempt_ops": {
            "1": {"op_type": "BRAND_NEW_OP", "reason": "未知算子"},
        },
    }
    with pytest.raises(StepFailed, match="豁免"):
        audit_sidecar_coverage(ir, sidecar)


def test_audit_sidecar_coverage_accepts_legitimate_exemptions() -> None:
    """模型边界、host 执行与非 DPU 稠密 GEMM 是合法豁免。"""
    from scripts.run_full_pipeline import audit_sidecar_coverage

    ir = {
        "operators": [
            {"op_id": 0, "op_type": "MODEL_INPUT"},
            {"op_id": 1, "op_type": "MOE_ROUTE", "device_hint": "cpu"},
            {"op_id": 2, "op_type": "GEMM", "semantic_role": "gate_proj",
             "expert_id": -1, "device_hint": "cpu"},
            {"op_id": 3, "op_type": "ROPE", "device_hint": "pim"},
            {"op_id": 4, "op_type": "MODEL_OUTPUT"},
        ],
        "dependencies": [], "subgraphs": [[1, 2, 3]],
    }
    sidecar = {
        "operators": {
            "3": {"op_type": "ROPE", "pimir_path": "/x/3.pimir.mlir"},
        },
        # host GEMM 的落点证据单独存 `host_gemms`，不混进设备条目。
        "host_gemms": {
            "2": {"op_type": "GEMM", "device_hint": "cpu",
                  "semantic_role": "gate_proj",
                  "weight": "model.layers.0.mlp.gate_proj.weight"},
        },
        "pimir_exempt_ops": {
            "1": {"op_type": "MOE_ROUTE", "device_hint": "cpu",
                  "reason": "host"},
            "2": {"op_type": "GEMM", "device_hint": "cpu",
                  "semantic_role": "gate_proj", "expert_id": -1,
                  "reason": "非 DPU GEMM"},
        },
    }
    audit_sidecar_coverage(ir, sidecar)


def _expert_gemm_ir(placements):
    """构造每层两个专家 GEMM 的源 IR；placements 给 (层, 角色, 专家)。"""
    operators, subgraphs = [], {}
    for op_id, (layer, role, expert) in enumerate(placements):
        operators.append({
            "op_id": op_id, "op_type": "GEMM", "semantic_role": role,
            "expert_id": expert,
        })
        subgraphs.setdefault(layer, []).append(op_id)
    return {
        "operators": operators, "dependencies": [],
        "subgraphs": [subgraphs[layer] for layer in sorted(subgraphs)],
        "moe_num_experts": 2,
    }


def _expert_entries(placements, weights):
    """按 op_id 生成 sidecar 条目；weights 给每条的权重路径。"""
    return {
        str(op_id): {
            "op_type": "GEMM", "semantic_role": role, "expert_id": expert,
            "weight": weight, "pimir_path": f"/x/{op_id}.pimir.mlir",
        }
        for op_id, ((_, role, expert), weight) in enumerate(
            zip(placements, weights))
    }


def test_audit_sidecar_coverage_rejects_swapped_expert_identity() -> None:
    """同层两个专家的专家号互换：集合相同，逐 op_id 身份必须抓出来。"""
    from scripts.run_full_pipeline import StepFailed, audit_sidecar_coverage

    ir = _expert_gemm_ir([(0, "gate_proj", 0), (0, "gate_proj", 1)])
    entries = _expert_entries(
        [(0, "gate_proj", 0), (0, "gate_proj", 1)],
        ["model.layers.0.mlp.experts.1.gate_proj.weight",
         "model.layers.0.mlp.experts.0.gate_proj.weight"])
    with pytest.raises(StepFailed, match="身份"):
        audit_sidecar_coverage(ir, {"operators": entries})


def test_audit_sidecar_coverage_rejects_a_cross_layer_expert_swap() -> None:
    """跨层互换专家权重：专家号集合不变，权重路径的层号必须逐条核对。"""
    from scripts.run_full_pipeline import StepFailed, audit_sidecar_coverage

    ir = _expert_gemm_ir([(0, "gate_proj", 0), (1, "gate_proj", 0)])
    entries = _expert_entries(
        [(0, "gate_proj", 0), (1, "gate_proj", 0)],
        ["model.layers.1.mlp.experts.0.gate_proj.weight",
         "model.layers.0.mlp.experts.0.gate_proj.weight"])
    with pytest.raises(StepFailed, match="身份"):
        audit_sidecar_coverage(ir, {"operators": entries})


def test_audit_sidecar_coverage_accepts_matching_expert_weights() -> None:
    """合法产物逐条身份一致时放行，不能把真实专家路径误判成异常。"""
    from scripts.run_full_pipeline import audit_sidecar_coverage

    placements = [(0, "gate_proj", 0), (0, "gate_proj", 1)]
    ir = _expert_gemm_ir(placements)
    entries = _expert_entries(placements, [
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.1.gate_proj.weight"])
    audit_sidecar_coverage(ir, {"operators": entries})


def _router_exempt_ir(device_hint: str):
    return {
        "operators": [{
            "op_id": 0, "op_type": "GEMM", "semantic_role": "router",
            "expert_id": -1, "device_hint": device_hint,
        }],
        "dependencies": [], "subgraphs": [[0]],
    }


def _router_exempt_entry(device_hint: str):
    return {"0": {
        "op_type": "GEMM", "device_hint": device_hint,
        "semantic_role": "router", "expert_id": -1,
        "weight": "model.layers.0.mlp.gate.weight",
    }}


@pytest.mark.parametrize("role", ["router", "q_proj", "lm_head"])
def test_audit_rejects_exempting_any_device_dense_gemm(role) -> None:
    """router/q_proj/lm_head 都落在 DPU 上，删 pimir 后不能自动豁免。"""
    from scripts.run_full_pipeline import StepFailed, audit_sidecar_coverage

    ir = {
        "operators": [{
            "op_id": 0, "op_type": "GEMM", "semantic_role": role,
            "expert_id": -1, "device_hint": "pim",
        }],
        "dependencies": [], "subgraphs": [[0]],
    }
    sidecar = {
        "operators": {},
        "pimir_exempt_ops": {"0": {
            "op_type": "GEMM", "device_hint": "cpu",
            "semantic_role": role, "expert_id": -1,
            "weight": f"model.layers.0.{role}.weight",
            "reason": "GEMM 权重不在 DPU 上",
        }},
    }
    with pytest.raises(StepFailed, match="豁免"):
        audit_sidecar_coverage(ir, sidecar)


def test_audit_sidecar_coverage_rejects_an_exempted_router_gemm() -> None:
    """设备 router 缺 pimir 不能按「非 DPU GEMM」豁免：落点证据是 pim。"""
    from scripts.run_full_pipeline import StepFailed, audit_sidecar_coverage

    with pytest.raises(StepFailed, match="豁免"):
        audit_sidecar_coverage(
            _router_exempt_ir("pim"),
            {"operators": {}, "pimir_exempt_ops": _router_exempt_entry("cpu")})


def test_audit_sidecar_coverage_rejects_a_forged_host_evidence() -> None:
    """豁免条目自报 host，但源 IR 的落点是 pim 时必须失败。"""
    from scripts.run_full_pipeline import StepFailed, audit_sidecar_coverage

    with pytest.raises(StepFailed, match="豁免"):
        audit_sidecar_coverage(
            _router_exempt_ir("pim"),
            {"operators": {}, "pimir_exempt_ops": _router_exempt_entry("pim")})


def test_audit_sidecar_coverage_accepts_a_host_dense_gemm_exemption() -> None:
    """真正落在 host 的稠密 GEMM 有落点证据，仍属合法豁免。"""
    from scripts.run_full_pipeline import audit_sidecar_coverage

    ir = {
        "operators": [{
            "op_id": 0, "op_type": "GEMM", "semantic_role": "gate_proj",
            "expert_id": -1, "device_hint": "cpu",
        }],
        "dependencies": [], "subgraphs": [[0]],
    }
    sidecar = {
        "operators": {},
        "host_gemms": {"0": {
            "op_type": "GEMM", "device_hint": "cpu",
            "semantic_role": "gate_proj",
            "weight": "model.layers.0.mlp.gate_proj.weight",
        }},
        "pimir_exempt_ops": {"0": {
            "op_type": "GEMM", "device_hint": "cpu",
            "semantic_role": "gate_proj", "expert_id": -1,
            "reason": "GEMM 权重不在 DPU 上，不产生 pimir",
        }},
    }
    audit_sidecar_coverage(ir, sidecar)


def test_audit_rejects_an_exempt_op_with_a_pim_placement_entry() -> None:
    """豁免条目说 host、sidecar 放置条目却说 PIM：两处矛盾必须失败。"""
    from scripts.run_full_pipeline import StepFailed, audit_sidecar_coverage

    ir = {
        "operators": [{
            "op_id": 0, "op_type": "MOE_ROUTE", "device_hint": "cpu",
        }],
        "dependencies": [], "subgraphs": [[0]],
    }
    sidecar = {
        "operators": {"0": {
            "op_type": "MOE_ROUTE", "device_hint": "pim",
            "shards": [{"dpu_id": 0, "local_in_features": 8,
                        "local_out_features": 8}],
            "pimir_path": "/x/0.pimir.mlir",
        }},
        "pimir_exempt_ops": {"0": {
            "op_type": "MOE_ROUTE", "device_hint": "cpu",
            "semantic_role": "", "reason": "host 执行",
        }},
    }
    with pytest.raises(StepFailed, match="豁免"):
        audit_sidecar_coverage(ir, sidecar)


def test_audit_rejects_a_boundary_with_a_pim_placement_entry() -> None:
    """模型边界同样不能一边豁免、一边被钉到设备上执行。"""
    from scripts.run_full_pipeline import StepFailed, audit_sidecar_coverage

    ir = {
        "operators": [{"op_id": 0, "op_type": "MODEL_INPUT"}],
        "dependencies": [], "subgraphs": [],
    }
    sidecar = {
        "operators": {"0": {
            "op_type": "MODEL_INPUT", "device_hint": "pim",
            "pimir_path": "/x/0.pimir.mlir",
        }},
        "pimir_exempt_ops": {"0": {
            "op_type": "MODEL_INPUT", "device_hint": "auto",
            "reason": "模型入口/出口，没有设备算子",
        }},
    }
    with pytest.raises(StepFailed, match="豁免"):
        audit_sidecar_coverage(ir, sidecar)


def _host_gemm_case(host_gemms=None):
    ir = {
        "operators": [{
            "op_id": 0, "op_type": "GEMM", "semantic_role": "gate_proj",
            "expert_id": -1, "device_hint": "cpu",
        }],
        "dependencies": [], "subgraphs": [[0]],
    }
    sidecar = {
        "operators": {},
        "pimir_exempt_ops": {"0": {
            "op_type": "GEMM", "device_hint": "cpu",
            "semantic_role": "gate_proj", "expert_id": -1,
            "weight": "model.layers.0.mlp.gate_proj.weight",
            "reason": "GEMM 权重不在 DPU 上",
        }},
    }
    if host_gemms is not None:
        sidecar["host_gemms"] = host_gemms
    return ir, sidecar


def test_audit_rejects_a_host_gemm_exemption_without_evidence() -> None:
    """host GEMM 豁免必须带 `host_gemms` 落点证据，不能手写一条豁免。"""
    from scripts.run_full_pipeline import StepFailed, audit_sidecar_coverage

    ir, sidecar = _host_gemm_case()
    with pytest.raises(StepFailed, match="豁免|host_gemms"):
        audit_sidecar_coverage(ir, sidecar)


def test_audit_rejects_a_host_gemm_exemption_with_a_mismatched_role() -> None:
    """`host_gemms` 的角色或权重身份与源 IR 不符时，豁免同样不成立。"""
    from scripts.run_full_pipeline import StepFailed, audit_sidecar_coverage

    for evidence in (
        {"op_type": "GEMM", "device_hint": "cpu",
         "semantic_role": "up_proj",
         "weight": "model.layers.0.mlp.gate_proj.weight"},
        {"op_type": "GEMM", "device_hint": "cpu",
         "semantic_role": "gate_proj"},
    ):
        ir, sidecar = _host_gemm_case({"0": evidence})
        with pytest.raises(StepFailed, match="豁免|host_gemms"):
            audit_sidecar_coverage(ir, sidecar)


def test_audit_rejects_a_host_gemm_exemption_with_a_forged_weight() -> None:
    """豁免条目里的权重必须与 `host_gemms` 的落点证据一致。"""
    from scripts.run_full_pipeline import StepFailed, audit_sidecar_coverage

    ir, sidecar = _host_gemm_case({
        "0": {"op_type": "GEMM", "device_hint": "cpu",
              "semantic_role": "gate_proj",
              "weight": "model.layers.0.mlp.gate_proj.weight"},
    })
    sidecar["pimir_exempt_ops"]["0"]["weight"] = "model.layers.0.mlp.up_proj.weight"
    with pytest.raises(StepFailed, match="豁免|host_gemms"):
        audit_sidecar_coverage(ir, sidecar)


def test_trace_provenance_rejects_an_exempted_router_gemm(tmp_path: Path) -> None:
    """trace 验收同样要核对豁免：设备 router 不能靠豁免从应覆盖集合消失。"""
    from scripts.run_full_pipeline import StepFailed, verify_trace_provenance

    genesim = tmp_path / "genesim"
    models = genesim / "models"
    models.mkdir(parents=True)
    (models / "sim.ir").write_text(json.dumps({
        "operators": [
            {"op_id": 1, "op_type": "GEMM", "semantic_role": "router",
             "expert_id": -1, "device_hint": "pim"},
        ],
        "dependencies": [], "subgraphs": [[1]],
    }))
    (models / "placement.json").write_text(json.dumps({
        "operators": {},
        "pimir_exempt_ops": {"1": {
            "op_type": "GEMM", "device_hint": "cpu",
            "semantic_role": "router", "expert_id": -1,
            "reason": "GEMM 权重不在 DPU 上",
        }},
    }))
    bundle = _bundle_of_models(models, tmp_path / "prod")
    config = tmp_path / "sim.yaml"
    config.write_text(
        'model:\n  ir_path: ""\n'
        f'scheduler:\n  product_bundle: "{bundle}"\n'
    )
    # 先给一条合法 trace 走到豁免校验；旧实现会把它从应覆盖集合里排除后放行。
    _write_trace(genesim / "pim_traces", 1, "GEMM", "pimir")
    with pytest.raises(StepFailed, match="豁免"):
        verify_trace_provenance(genesim, config)


def test_sidecar_freshness_rejects_swapped_expert_identity(
    tmp_path: Path,
) -> None:
    """哈希只证明文件没变；仿真前复核也要逐 op_id 查专家身份。"""
    import hashlib

    from scripts.run_full_pipeline import StepFailed, verify_sidecar_freshness

    genesim = tmp_path / "genesim"
    models = genesim / "models"
    models.mkdir(parents=True)
    pimir = tmp_path / "kernel.pimir.mlir"
    pimir.write_text("// same kernel\n")
    digest = hashlib.sha256(pimir.read_text().encode()).hexdigest()
    (models / "sim.ir").write_text(json.dumps({
        "operators": [
            {"op_id": 1, "op_type": "GEMM", "semantic_role": "gate_proj",
             "expert_id": 0},
            {"op_id": 2, "op_type": "GEMM", "semantic_role": "gate_proj",
             "expert_id": 1},
        ],
        "dependencies": [], "subgraphs": [[1, 2]],
        "moe_num_experts": 2, "moe_top_k": 1, "moe_intermediate_size": 16,
        "moe_execution": "exact_dispatch",
    }))
    (models / "placement.json").write_text(json.dumps({
        "moe_config": {"num_experts": 2, "top_k": 1,
                       "intermediate_size": 16,
                       "execution": "exact_dispatch"},
        "operators": {
            "1": {"op_type": "GEMM", "semantic_role": "gate_proj",
                  "expert_id": 1,
                  "weight": "model.layers.0.mlp.experts.1.gate_proj.weight",
                  "pimir_path": str(pimir), "pimir_sha256": digest},
            "2": {"op_type": "GEMM", "semantic_role": "gate_proj",
                  "expert_id": 0,
                  "weight": "model.layers.0.mlp.experts.0.gate_proj.weight",
                  "pimir_path": str(pimir), "pimir_sha256": digest},
        },
    }))
    bundle = _bundle_of_models(models, tmp_path / "prod")
    config = tmp_path / "sim.yaml"
    config.write_text(
        'model:\n  ir_path: ""\n'
        f'scheduler:\n  product_bundle: "{bundle}"\n'
    )
    with pytest.raises(StepFailed, match="身份"):
        verify_sidecar_freshness(genesim, config)


def test_trace_provenance_rejects_swapped_expert_identity(
    tmp_path: Path,
) -> None:
    """trace 验收也要逐 op_id 查专家身份，不能只看来源与应覆盖集合。"""
    from scripts.run_full_pipeline import StepFailed, verify_trace_provenance

    genesim = tmp_path / "genesim"
    models = genesim / "models"
    models.mkdir(parents=True)
    (models / "sim.ir").write_text(json.dumps({
        "operators": [
            {"op_id": 1, "op_type": "GEMM", "semantic_role": "gate_proj",
             "expert_id": 0},
            {"op_id": 2, "op_type": "GEMM", "semantic_role": "gate_proj",
             "expert_id": 1},
        ],
        "dependencies": [], "subgraphs": [[1, 2]],
        "moe_num_experts": 2, "moe_top_k": 1, "moe_intermediate_size": 16,
        "moe_execution": "exact_dispatch",
    }))
    (models / "placement.json").write_text(json.dumps({
        "moe_config": {"num_experts": 2, "top_k": 1,
                       "intermediate_size": 16,
                       "execution": "exact_dispatch"},
        "operators": {
            "1": {"op_type": "GEMM", "semantic_role": "gate_proj",
                  "expert_id": 1,
                  "weight": "model.layers.0.mlp.experts.1.gate_proj.weight",
                  "pimir_path": "/x/1.pimir.mlir"},
            "2": {"op_type": "GEMM", "semantic_role": "gate_proj",
                  "expert_id": 0,
                  "weight": "model.layers.0.mlp.experts.0.gate_proj.weight",
                  "pimir_path": "/x/2.pimir.mlir"},
        },
    }))
    bundle = _bundle_of_models(models, tmp_path / "prod")
    config = tmp_path / "sim.yaml"
    config.write_text(
        'model:\n  ir_path: ""\n'
        f'scheduler:\n  product_bundle: "{bundle}"\n'
    )
    _write_trace(genesim / "pim_traces", 1, "GEMM", "pimir")
    _write_trace(genesim / "pim_traces", 2, "GEMM", "pimir")
    with pytest.raises(StepFailed, match="身份"):
        verify_trace_provenance(genesim, config)


def test_audit_sidecar_coverage_requires_every_moe_expert_role() -> None:
    """MoE 必须按 (层, 角色, 专家号) 全覆盖，不能只取专家号并集。"""
    from scripts.run_full_pipeline import StepFailed, audit_sidecar_coverage

    operators = []
    entries = {}
    for expert in range(2):
        for role in ("gate_proj", "up_proj", "down_proj"):
            op_id = len(operators)
            operators.append({
                "op_id": op_id, "op_type": "GEMM",
                "semantic_role": role, "expert_id": expert,
            })
            if (expert, role) != (1, "up_proj"):
                entries[str(op_id)] = {
                    "op_type": "GEMM", "semantic_role": role,
                    "expert_id": expert,
                    "weight": (
                        f"model.layers.0.mlp.experts.{expert}.{role}.weight"),
                    "pimir_path": f"/x/{op_id}.pimir.mlir",
                }
    ir = {
        "operators": operators,
        "dependencies": [],
        "subgraphs": [[op["op_id"] for op in operators]],
        "moe_num_experts": 2,
    }
    with pytest.raises(StepFailed, match="身份"):
        audit_sidecar_coverage(ir, {"operators": entries})


def test_skip_simulation_runs_the_coverage_audit(tmp_path, monkeypatch) -> None:
    """--skip-simulation 也必须做覆盖校验：跳过仿真后没有 trace 可查。"""
    from types import SimpleNamespace

    import scripts.run_full_pipeline as pipeline

    genesim = tmp_path / "genesim"
    models = genesim / "models"
    models.mkdir(parents=True)
    refined = models / "m_pimir.ir"
    refined.write_text(json.dumps({
        "operators": [{"op_id": 0, "op_type": "ROPE"}],
        "dependencies": [], "subgraphs": [[0]],
    }))
    sidecar = models / "m_placement.json"
    sidecar.write_text(json.dumps({"operators": {}}))
    # 主链现在产束：束根隔离进 tmp_path，pimir 收编与本用例无关，按空实现跳过。
    monkeypatch.setenv("PRODUCT_BUNDLE_ROOT", str(tmp_path / "products"))
    monkeypatch.setattr(pipeline, "_collect_pimir_members", lambda *a, **k: None)
    (models / f"m_{pipeline._refine_ir_level()}_extensions.json").write_text("{}")

    args = SimpleNamespace(
        backend="genesim", run_name=None, token_check="warn",
        decode_steps=1, num_stages=2, num_dpus=4,
        model_dir=str(tmp_path / "model"),
        max_requests=1, skip_simulation=True, ab_compare=False,
        whole_graph=False, legacy=True,
        log_dir=str(tmp_path / "logs"), no_pu_mapping=True,
        batch_size=1, act_pool_slots=None, num_parallel_slots=None,
        arrival_interval_ns=None,
    )
    monkeypatch.setattr(pipeline, "parse_args", lambda: args)
    monkeypatch.setattr(pipeline, "genesim_root", lambda: genesim)
    monkeypatch.setattr(
        pipeline, "llama2_7b_model_dir", lambda: tmp_path / "model")
    monkeypatch.setattr(
        pipeline, "architecture_of",
        lambda path: ("llama", SimpleNamespace(
            artifact="m", required_roles={"q_proj"}, sim_config=None)))
    monkeypatch.setattr(pipeline, "_resolve_moe_execution", lambda *a: "")
    monkeypatch.setattr(
        pipeline, "step_a_model_ir", lambda *a, **k: models / "m.ir")
    monkeypatch.setattr(
        pipeline, "step_bcd_export", lambda *a, **k: sidecar)
    monkeypatch.setattr(
        pipeline, "step_a2_refine_pimir_ir", lambda *a, **k: refined)

    assert pipeline.main() == 1


def test_ir_op_ids_reads_the_sequence_in_order(tmp_path: Path) -> None:
    """编号序列是精化 IR 与图骨架「同套」的判据，顺序不同就算不同。"""
    from scripts.run_full_pipeline import _ir_op_ids

    a = tmp_path / "a.ir"
    b = tmp_path / "b.ir"
    a.write_text(json.dumps({"operators": [{"op_id": 0}, {"op_id": 1}, {"op_id": 2}]}))
    b.write_text(json.dumps({"operators": [{"op_id": 0}, {"op_id": 2}, {"op_id": 1}]}))
    assert _ir_op_ids(a) == [0, 1, 2]
    assert _ir_op_ids(a) != _ir_op_ids(b)


def test_extensions_filename_single_derivation() -> None:
    """成本扩展文件名只有一处派生真源：step_a2 落盘与 main 登记共用。"""
    from scripts.run_full_pipeline import _extensions_filename

    assert _extensions_filename("m", "oplevel") == "m_oplevel_extensions.json"
    assert _extensions_filename("llama2_7b", "pimir") == "llama2_7b_pimir_extensions.json"


def _fused_activation_case(*, absorbed=(2,), manifest=True,
                           roles=("gate_proj",), extra_consumer=False):
    """一份「gate GEMM → SILU → down GEMM」的最小 IR 与 sidecar。

    `extra_consumer` 给主 GEMM 再连一个读者，模拟「融合会把主算子结果改成
    激活后的值、另一个读者却要激活前的值」的非法折叠。
    """
    ir = {
        "operators": [
            {"op_id": 0, "op_type": "MODEL_INPUT"},
            {"op_id": 1, "op_type": "GEMM", "semantic_role": "gate_proj",
             "expert_id": 0},
            {"op_id": 2, "op_type": "SILU"},
            {"op_id": 3, "op_type": "GEMM", "semantic_role": "down_proj",
             "expert_id": 0},
            {"op_id": 4, "op_type": "MODEL_OUTPUT"},
        ],
        "dependencies": [
            {"src_op_id": 1, "dst_op_id": 2},
            {"src_op_id": 2, "dst_op_id": 3},
        ],
        "subgraphs": [[1, 2, 3]],
    }
    if extra_consumer:
        ir["dependencies"].append({"src_op_id": 1, "dst_op_id": 3})
    sidecar = {
        "operators": {
            "1": {"op_type": "GEMM", "semantic_role": "gate_proj",
                  "expert_id": 0,
                  "weight": "model.layers.0.mlp.experts.0.gate_proj.weight",
                  "pimir_path": "/x/1.pimir.mlir"},
            # B+C+D 阶段给被折的激活也编了产物；它只是不生成 trace。
            "2": {"op_type": "SILU", "pimir_path": "/x/2.pimir.mlir"},
            "3": {"op_type": "GEMM", "semantic_role": "down_proj",
                  "expert_id": 0,
                  "weight": "model.layers.0.mlp.experts.0.down_proj.weight",
                  "pimir_path": "/x/3.pimir.mlir"},
        },
        "absorbed_ops": list(absorbed),
    }
    if manifest:
        sidecar["fused_activations"] = [
            {"layer": 0, "role": role, "expert": 0, "activation": "silu"}
            for role in roles
        ]
    return ir, sidecar


def test_audit_accepts_a_manifest_backed_fused_activation() -> None:
    """融合清单能唯一证明的吸收是合法的：主算子有 pimir，激活是它的唯一消费者。"""
    from scripts.run_full_pipeline import audit_sidecar_coverage

    ir, sidecar = _fused_activation_case()
    audit_sidecar_coverage(ir, sidecar)


def test_audit_rejects_absorbed_ops_without_a_fusion_manifest() -> None:
    """absorbed_ops 不能自报：没有融合清单就无法证明这个算子真的被折过。"""
    from scripts.run_full_pipeline import StepFailed, audit_sidecar_coverage

    ir, sidecar = _fused_activation_case(manifest=False)
    with pytest.raises(StepFailed, match="fused_activations"):
        audit_sidecar_coverage(ir, sidecar)


def test_audit_rejects_absorbing_a_non_activation_op() -> None:
    """只允许激活被吸收：GEMM/其它设备算子伪标 absorbed 必须失败。"""
    from scripts.run_full_pipeline import StepFailed, audit_sidecar_coverage

    ir, sidecar = _fused_activation_case(absorbed=(3,))
    with pytest.raises(StepFailed, match="SILU|吸收|激活"):
        audit_sidecar_coverage(ir, sidecar)


def test_audit_rejects_absorption_into_a_role_that_was_not_fused() -> None:
    """吸收必须与融合清单的 (层, 角色, 专家) 对上，不能挂到别的投影上。"""
    from scripts.run_full_pipeline import StepFailed, audit_sidecar_coverage

    ir, sidecar = _fused_activation_case(roles=("up_proj",))
    with pytest.raises(StepFailed, match="融合清单|吸收"):
        audit_sidecar_coverage(ir, sidecar)


def test_audit_rejects_absorbing_an_activation_with_another_consumer() -> None:
    """主算子还有别的读者时不能折激活：那个读者要的是激活前的值。"""
    from scripts.run_full_pipeline import StepFailed, audit_sidecar_coverage

    ir, sidecar = _fused_activation_case(extra_consumer=True)
    with pytest.raises(StepFailed, match="消费者|唯一"):
        audit_sidecar_coverage(ir, sidecar)


def test_audit_accepts_a_manifest_without_absorbed_ids_during_export() -> None:
    """B+C+D 阶段只产融合清单，吸收编号由 A2 回写，此时允许清单单独存在。"""
    from scripts.run_full_pipeline import audit_sidecar_coverage

    ir, sidecar = _fused_activation_case(absorbed=())
    audit_sidecar_coverage(ir, sidecar, require_absorbed_closure=False)


def test_audit_rejects_a_refined_sidecar_without_absorbed_ids() -> None:
    """A2 之后清单与吸收编号必须双向闭合：删掉吸收编号不能照样放行。"""
    from scripts.run_full_pipeline import StepFailed, validate_sidecar_contract

    ir, sidecar = _fused_activation_case(absorbed=())
    with pytest.raises(StepFailed, match="吸收|清单|闭合"):
        validate_sidecar_contract(ir, sidecar)


def _capacity_sidecar(**overrides):
    """一份自报带产物的 sidecar 骨架，容量契约取当前默认值。"""
    from memory.mem_planner import default_hw_budget

    hw = default_hw_budget()
    budget = {
        "mram_bytes_per_dpu": hw.mram_bytes,
        "sys_reserve_bytes": hw.sys_reserve_bytes,
        "align": hw.align,
    }
    budget.update(overrides.pop("budget", {}))
    body = {
        "operators": {
            "1": {"op_type": "GEMM", "semantic_role": "q_proj",
                  "expert_id": -1,
                  "shards": [{"dpu_id": 0, "local_in_features": 64,
                              "local_out_features": 64}],
                  "kernel_tile_n": 64,
                  "pimir_path": "/x/1.pimir.mlir"},
        },
        "requires_pimir": True,
        "hw_budget": budget,
    }
    body.update(overrides)
    return body


def _capacity_ir():
    return {
        "operators": [
            {"op_id": 0, "op_type": "MODEL_INPUT"},
            {"op_id": 1, "op_type": "GEMM", "semantic_role": "q_proj",
             "expert_id": -1},
            {"op_id": 2, "op_type": "MODEL_OUTPUT"},
        ],
        "dependencies": [],
        "subgraphs": [[1]],
    }


def test_audit_accepts_the_contract_hw_budget(tmp_path: Path) -> None:
    import hashlib

    from scripts.run_full_pipeline import audit_sidecar_coverage

    pimir = tmp_path / "op.pimir.mlir"
    _write_gemm_pimir(pimir, 64, 64, tile_n=64)
    sidecar = _capacity_sidecar()
    sidecar["operators"]["1"]["pimir_path"] = str(pimir)
    sidecar["operators"]["1"]["pimir_sha256"] = hashlib.sha256(
        pimir.read_bytes()).hexdigest()
    audit_sidecar_coverage(_capacity_ir(), sidecar)


@pytest.mark.parametrize("field", [
    "mram_bytes_per_dpu", "sys_reserve_bytes", "align"])
def test_audit_rejects_a_strict_sidecar_with_a_missing_budget_field(field) -> None:
    """总容量、系统预留、对齐三者缺一不可：任一缺失都让两侧预算口径分裂。"""
    from scripts.run_full_pipeline import StepFailed, audit_sidecar_coverage

    sidecar = _capacity_sidecar()
    sidecar["hw_budget"].pop(field)
    with pytest.raises(StepFailed, match=field):
        audit_sidecar_coverage(_capacity_ir(), sidecar)


def test_audit_rejects_a_strict_sidecar_without_hw_budget() -> None:
    from scripts.run_full_pipeline import StepFailed, audit_sidecar_coverage

    sidecar = _capacity_sidecar()
    sidecar.pop("hw_budget")
    with pytest.raises(StepFailed, match="hw_budget"):
        audit_sidecar_coverage(_capacity_ir(), sidecar)


def test_audit_rejects_zero_reserve_and_unit_align() -> None:
    """把系统预留写成 0、对齐写成 1 会让可用预算虚高，必须拒绝。"""
    from scripts.run_full_pipeline import StepFailed, audit_sidecar_coverage

    for overrides in ({"sys_reserve_bytes": 0}, {"align": 1}):
        with pytest.raises(StepFailed):
            audit_sidecar_coverage(
                _capacity_ir(),
                _capacity_sidecar(budget=dict(overrides)))


def test_audit_accepts_a_legacy_sidecar_without_a_budget() -> None:
    """明确标识的旧式非严格产物走兼容分支；严格产物不允许。"""
    from scripts.run_full_pipeline import audit_sidecar_coverage

    sidecar = _capacity_sidecar()
    sidecar.pop("requires_pimir")
    sidecar.pop("hw_budget")
    audit_sidecar_coverage(_capacity_ir(), sidecar)


def test_audit_rejects_an_absorbed_id_outside_the_source_ir() -> None:
    """被吸收编号必须存在于源 IR：越界/多余编号不能借吸收逃避覆盖。"""
    from scripts.run_full_pipeline import StepFailed, audit_sidecar_coverage

    ir, sidecar = _fused_activation_case(absorbed=(2, 99))
    with pytest.raises(StepFailed, match="op99"):
        audit_sidecar_coverage(ir, sidecar)


# ── round08 问题1：仿真必须消费本次运行的放置产物 ──────────────────────


def _placement_case(tmp_path: Path, *, tp_width: int, num_stages: int,
                    num_dpus: int = 4, num_layers: int = 4,
                    width: int = 768, local_out: int | None = None):
    """构造「IR + 与该策略匹配的 sidecar + PartitionPlan」三件套。"""
    import hashlib

    from contracts.partition_plan import PartitionPlan

    ops = [{"op_id": 0, "op_type": "MODEL_INPUT"}]
    subgraphs = []
    for _layer in range(num_layers):
        op_id = len(ops)
        ops.append({
            "op_id": op_id, "op_type": "GEMM", "semantic_role": "gate_proj",
            "input_shapes": [[1, width]], "output_shapes": [[1, width]],
        })
        subgraphs.append([op_id])
    ops.append({"op_id": len(ops), "op_type": "MODEL_OUTPUT"})
    ir = {"operators": ops, "dependencies": [], "subgraphs": subgraphs,
          "num_layers": num_layers}
    pimir = tmp_path / "cache.pimir.mlir"
    pimir.write_text("module {}\n")
    digest = hashlib.sha256(pimir.read_bytes()).hexdigest()
    stage_width = num_dpus // num_stages
    per_stage = num_layers // num_stages
    entries = {}
    for layer, op in enumerate(ops[1:-1]):
        stage = layer // per_stage
        stage_dpus = list(range(stage * stage_width, (stage + 1) * stage_width))
        entries[str(op["op_id"])] = {
            "op_type": "GEMM", "semantic_role": "gate_proj", "expert_id": -1,
            "shards": [{
                "dpu_id": dpu, "local_in_features": width,
                "local_out_features": (width // tp_width
                                       if local_out is None else local_out),
            } for dpu in stage_dpus[:tp_width]],
            "pimir_path": str(pimir), "pimir_sha256": digest,
        }
    sidecar = {
        "operators": entries, "requires_pimir": False,
        "dpu_to_cluster": [[0, dpu] for dpu in range(num_dpus)],
    }
    plan = PartitionPlan(
        num_dpus=num_dpus, num_stages=num_stages,
        dpu_to_cluster=tuple((0, dpu) for dpu in range(num_dpus)),
        source=f"fixed_tp{tp_width}_pp{num_stages}",
    )
    return ir, sidecar, plan, pimir


def test_placement_check_accepts_the_matching_strategy(tmp_path: Path) -> None:
    from scripts.run_full_pipeline import _assert_placement_matches_run

    ir, sidecar, plan, _ = _placement_case(tmp_path, tp_width=1, num_stages=4)
    _assert_placement_matches_run(sidecar, ir, plan=plan)


def test_placement_check_rejects_a_sidecar_from_another_strategy(
        tmp_path: Path) -> None:
    """tp4_pp2 的 sidecar 不能当成 tp1_pp4 的产物：分片数与 DPU 归属都不对。"""
    from scripts.run_full_pipeline import (
        StepFailed, _assert_placement_matches_run)

    ir, _sidecar, plan, _ = _placement_case(tmp_path, tp_width=1, num_stages=4)
    _, stale, _stale_plan, _ = _placement_case(
        tmp_path, tp_width=4, num_stages=1)
    with pytest.raises(StepFailed, match="分片数|tp"):
        _assert_placement_matches_run(stale, ir, plan=plan)


def test_placement_check_rejects_local_shapes_from_another_tp_width(
        tmp_path: Path) -> None:
    """每片本地宽度必须等于全局宽度/tp：op152 的 192 不能冒充 768。"""
    from scripts.run_full_pipeline import (
        StepFailed, _assert_placement_matches_run)

    ir, sidecar, plan, _ = _placement_case(
        tmp_path, tp_width=1, num_stages=4, local_out=192)
    with pytest.raises(StepFailed, match="本地|local"):
        _assert_placement_matches_run(sidecar, ir, plan=plan)


def test_placement_check_rejects_a_wrong_stage_mapping(tmp_path: Path) -> None:
    """分片数对、但层落在别的流水段时同样不能放行。"""
    from scripts.run_full_pipeline import (
        StepFailed, _assert_placement_matches_run)

    ir, sidecar, plan, _ = _placement_case(tmp_path, tp_width=2, num_stages=2)
    # 把第 0 层的两个分片挪到 stage1 的 DPU 上。
    first = sidecar["operators"]["1"]["shards"]
    sidecar["operators"]["1"]["shards"] = [
        {**shard, "dpu_id": dpu}
        for shard, dpu in zip(first, (2, 3))]
    with pytest.raises(StepFailed, match="stage|流水段|DPU"):
        _assert_placement_matches_run(sidecar, ir, plan=plan)


def test_prepare_simulation_config_binds_the_run_placement(tmp_path: Path) -> None:
    """临时配置显式改写并复核放置、IR、trace 与 results 路径。"""
    import yaml

    from scripts.run_full_pipeline import prepare_simulation_config

    source = tmp_path / "conf" / "sim.yaml"
    source.parent.mkdir()
    source.write_text(
        'model:\n  ir_path: "models/sim.ir"\n'
        'trace:\n  num_requests: 10\n'
        'scheduler:\n  compiler_placement_file: "models/old.json"\n')
    fresh = tmp_path / "models" / "fresh.json"
    fresh.parent.mkdir()
    fresh.write_text("{}")
    refined = tmp_path / "models" / "run_pimir.ir"
    refined.write_text("{}")
    traces = tmp_path / "run" / "pim_traces_pimir"
    results = tmp_path / "run" / "results_pimir"

    out = prepare_simulation_config(
        source, tmp_path / "logs", max_requests=1,
        ir_path=refined, traces_dir=traces, results_dir=results,
        output_name="sim_pimir.yaml")
    loaded = yaml.safe_load(out.read_text())
    assert out.name == "sim_pimir.yaml"
    assert loaded["trace"]["num_requests"] == 1
    assert Path(loaded["model"]["ir_path"]).resolve() == refined.resolve()
    assert Path(loaded["output"]["pim_traces_dir"]).resolve() == traces.resolve()
    assert Path(loaded["output"]["results_dir"]).resolve() == results.resolve()

    kept = prepare_simulation_config(source, tmp_path / "logs2")
    # 散文件键属旧模板残留，任何模式都摘除（genesim 侧已拒载）。
    assert "compiler_placement_file" not in yaml.safe_load(
        kept.read_text())["scheduler"]



def test_run_directory_is_derived_from_artifact_and_strategy(tmp_path: Path) -> None:
    """不同架构/策略/语义/运行号的目录不能同名，否则会互删产物。"""
    from scripts.run_full_pipeline import run_directory

    a = run_directory(tmp_path, "qwen3_moe", 8, 2)
    b = run_directory(tmp_path, "qwen3_moe", 4, 4)
    assert a != b
    assert a.parent == b.parent == tmp_path
    assert "tp4_pp2" in a.name and "tp1_pp4" in b.name
    # MoE 目录带执行语义标签；显式 run_id 也进名字。
    exact = run_directory(
        tmp_path, "qwen3_moe", 8, 2,
        moe_execution="exact_dispatch", run_id="run-a")
    assert "exact_dispatch" in exact.name and "run-a" in exact.name
    assert exact != a


def test_simulation_step_never_deletes_shared_outputs(
        tmp_path: Path, monkeypatch) -> None:
    """E 阶段只写本次运行目录，另一任务的共享 trace/summary 必须保留。"""
    import yaml

    import scripts.run_full_pipeline as pipeline

    genesim, plan_path = _step_e_case(tmp_path)
    shared_traces = genesim / "pim_traces"
    shared_traces.mkdir()
    sentinel = shared_traces / "op_999_SENTINEL.pim_trace"
    sentinel.write_bytes(b"another-task")
    shared_results = genesim / "results"
    shared_results.mkdir()
    shared_summary = shared_results / "summary.json"
    shared_summary.write_text('{"total_time_s": 999.0}')

    monkeypatch.setattr(
        pipeline, "_genesim_sim_command",
        lambda _g, c: ["true", str(c)])
    monkeypatch.setattr(
        pipeline, "_run",
        lambda cmd, **k: _fake_sim_run(genesim, Path(cmd[1])))
    monkeypatch.setattr(
        pipeline, "_generate_synthetic_trace", _fake_trace_gen)
    log_dir = tmp_path / "logs"
    ir_case, sidecar_case = _contract_case(tmp_path)
    bundle = _finalize_bundle(tmp_path / "nb", ir_case, sidecar_case,
                              placement_name="m_tp1_pp1_placement.json")
    summary = pipeline.step_e_simulate(
        genesim, "sim.yaml", log_dir, label="pimir",
        placement=bundle / "m_tp1_pp1_placement.json",
        ir_path=bundle / "m_pimir.ir", bundle_dir=bundle,
        plan_path=None, num_dpus=1, num_stages=1, max_requests=1)

    assert summary["total_time_s"] == 1.0
    assert sentinel.read_bytes() == b"another-task"
    assert json.loads(shared_summary.read_text())["total_time_s"] == 999.0
    prepared = yaml.safe_load((log_dir / "sim_pimir.yaml").read_text())
    traces = Path(prepared["output"]["pim_traces_dir"])
    results = Path(prepared["output"]["results_dir"])
    assert traces.resolve() == (log_dir / "pim_traces_pimir").resolve()
    assert traces.resolve() != shared_traces.resolve()
    assert results.resolve() == (log_dir / "results_pimir").resolve()
    assert (results / "summary.json").is_file()
    assert any(traces.glob("op_*.pim_trace"))


def test_interleaved_runs_keep_their_own_traces_and_summaries(
        tmp_path: Path, monkeypatch) -> None:
    """同一 GeneSim 根下两次语义交错执行，各自产物与临时配置都不互相覆盖。"""
    import yaml

    import scripts.run_full_pipeline as pipeline

    genesim, plan_path = _step_e_case(tmp_path)
    shared_traces = genesim / "pim_traces"
    shared_traces.mkdir()
    sentinel = shared_traces / "op_999_SENTINEL.pim_trace"
    sentinel.write_bytes(b"another-task")

    monkeypatch.setattr(
        pipeline, "_genesim_sim_command",
        lambda _g, c: ["true", str(c)])
    monkeypatch.setattr(
        pipeline, "_run",
        lambda cmd, **k: _fake_sim_run(genesim, Path(cmd[1])))
    monkeypatch.setattr(
        pipeline, "_generate_synthetic_trace", _fake_trace_gen)
    log_dir = tmp_path / "logs"
    ir_case, sidecar_case = _contract_case(tmp_path)
    bundle = _finalize_bundle(tmp_path, ir_case, sidecar_case,
                              placement_name="m_tp1_pp1_placement.json")
    first = pipeline.step_e_simulate(
        genesim, "sim.yaml", log_dir, label="pimir",
        placement=bundle / "m_tp1_pp1_placement.json", plan_path=None,
        num_dpus=1, num_stages=1, max_requests=1,
        ir_path=bundle / "m_pimir.ir", bundle_dir=bundle)
    second = pipeline.step_e_simulate(
        genesim, "sim.yaml", log_dir, label="global",
        placement=bundle / "m_tp1_pp1_placement.json", plan_path=None,
        num_dpus=1, num_stages=1, max_requests=1,
        ir_path=bundle / "m_pimir.ir", bundle_dir=bundle)

    assert first["total_time_s"] == 1.0
    assert second["total_time_s"] == 2.0
    assert sentinel.read_bytes() == b"another-task"
    for label, expected in (("pimir", 1.0), ("global", 2.0)):
        prepared = yaml.safe_load(
            (log_dir / f"sim_{label}.yaml").read_text())
        traces = Path(prepared["output"]["pim_traces_dir"])
        results = Path(prepared["output"]["results_dir"])
        assert traces.resolve() == (
            log_dir / f"pim_traces_{label}").resolve()
        assert any(traces.glob("op_*.pim_trace"))
        assert json.loads(
            (results / "summary.json").read_text())["total_time_s"] == expected
        # 束模式 ir_path 为显式空串：入口 IR 在束内由回退取。
        assert prepared["model"]["ir_path"] == ""


def test_trace_provenance_reads_the_configured_trace_dir(tmp_path: Path) -> None:
    """trace 验收只看本次配置的输出目录，共享目录里的旧 trace 不参与。"""
    from scripts.run_full_pipeline import verify_trace_provenance

    genesim, config = _trace_provenance_setup(tmp_path)
    shared = genesim / "pim_traces"
    _write_trace(shared, 1, "GEMM", None)  # 共享目录里的 unknown 旧 trace
    run_traces = genesim / "run" / "pim_traces_pimir"
    _write_trace(run_traces, 1, "GEMM", "pimir")
    _write_trace(run_traces, 2, "ROPE", "pimir")
    import yaml

    loaded = yaml.safe_load(config.read_text())
    loaded["output"] = {"pim_traces_dir": str(run_traces)}
    config.write_text(yaml.safe_dump(loaded))
    verify_trace_provenance(genesim, config)


def _fake_sim_run(genesim: Path, config_path: Path):
    """模拟一次仿真：按临时配置里的输出目录写 trace 与 summary。"""
    import struct

    import yaml

    loaded = yaml.safe_load(Path(config_path).read_text())
    traces = Path(loaded["output"]["pim_traces_dir"])
    results = Path(loaded["output"]["results_dir"])
    bundle_dir = Path(loaded["scheduler"]["product_bundle"])
    manifest = json.loads((bundle_dir / "bundle.json").read_text())
    # 束模式 ir_path 为显式空串：入口 IR 从束成员取。
    configured_ir = str(loaded["model"].get("ir_path") or "")
    ir_path = (Path(configured_ir) if configured_ir
               else bundle_dir / manifest["entry_ir"])
    if not configured_ir and not ir_path.is_absolute():
        pass
    manifest = json.loads((bundle_dir / "bundle.json").read_text())
    sidecar = json.loads((bundle_dir / manifest["placement"]).read_text())
    absorbed = {int(op_id) for op_id in sidecar.get("absorbed_ops") or []}
    traces.mkdir(parents=True, exist_ok=True)
    for op in json.loads(ir_path.read_text())["operators"]:
        if op["op_type"] in ("MODEL_INPUT", "MODEL_OUTPUT"):
            continue
        entry = sidecar.get("operators", {}).get(str(op["op_id"]), {})
        source = "absorbed" if op["op_id"] in absorbed else "pimir"
        signature = {"trace_source": source}
        if entry.get("pimir_sha256"):
            signature["pimir_sha256"] = entry["pimir_sha256"]
        meta = {"op_id": op["op_id"], "op_type": op["op_type"],
                "num_instructions": 0 if source == "absorbed" else 1,
                "trace_source": source,
                "compile_signature": signature}
        # 严格条目的编译单位（tokens 与本地形状）随 trace 落盘，来源核对才过：
        # tokens 在 pimir 子块，形状镜像条目声明。
        if entry.get("trace_tokens") is not None:
            meta["pimir"] = {"tokens": int(entry["trace_tokens"])}
            meta["input_shapes"] = list(entry.get("local_input_shapes") or [])
            meta["output_shapes"] = list(entry.get("local_output_shapes") or [])
        body = json.dumps(meta).encode()
        header = b"PIMT" + struct.pack("<I", 1) + struct.pack("<Q", 0) \
            + struct.pack("<I", len(body))
        (traces / f"op_{op['op_id']}_{op['op_type']}.pim_trace").write_bytes(
            header + body)
    results.mkdir(parents=True, exist_ok=True)
    # 不同 label 的运行写出可区分的 summary，交错执行时不会互相覆盖。
    label = results.name
    (results / "summary.json").write_text(json.dumps({
        "total_time_s": 1.0 if label.endswith("pimir") else 2.0,
        "throughput_tokens_per_s": 1.0,
    }))


def _fake_trace_gen(genesim, config, out_path, *, interval_ns=None):
    """替身：不跑 trace_generator 子进程，直接落一份占位 trace。

    E 阶段配置改绑后每次运行都会生成包络内的合成 trace（S-P0-1），单测里
    用替身免掉对 genesim scripts/ 的依赖。
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(b"GSTR-fake-trace")
    return out_path


def _step_e_case(tmp_path: Path) -> tuple[Path, Path]:
    """仿真配置模板指向一份不存在的旧 sidecar，证明 E 不再依赖它。"""
    genesim = tmp_path / "genesim"
    (genesim / "conf").mkdir(parents=True)
    (genesim / "models").mkdir()
    ir, sidecar, plan, _ = _placement_case(
        tmp_path, tp_width=1, num_stages=4)
    (genesim / "models" / "sim.ir").write_text(json.dumps(ir))
    (genesim / "models" / "qwen3_moe_tp1_pp4_placement.json").write_text(json.dumps(sidecar))
    (genesim / "conf" / "sim.yaml").write_text(
        'model:\n  ir_path: "models/sim.ir"\n'
        'trace:\n  num_requests: 10\n'
        'scheduler:\n  compiler_placement_file: "models/old_tp4_pp2.json"\n')
    plan_path = tmp_path / "plan.json"
    plan.write(plan_path)
    return genesim, plan_path


def test_simulation_step_consumes_the_current_placement(
        tmp_path: Path, monkeypatch) -> None:
    """E 阶段必须读取 BCD 返回的 sidecar，即使模板里写的是另一份。"""
    import yaml

    import scripts.run_full_pipeline as pipeline

    genesim, plan_path = _step_e_case(tmp_path)
    monkeypatch.setattr(
        pipeline, "_genesim_sim_command",
        lambda _g, c: ["true", str(c)])
    monkeypatch.setattr(
        pipeline, "_run",
        lambda cmd, **k: _fake_sim_run(genesim, Path(cmd[1])))
    monkeypatch.setattr(
        pipeline, "_generate_synthetic_trace", _fake_trace_gen)
    log_dir = tmp_path / "logs"
    results = log_dir / "results_pimir"

    ir_case, sidecar_case = _contract_case(tmp_path)
    bundle = _finalize_bundle(tmp_path, ir_case, sidecar_case,
                              placement_name="m_tp1_pp1_placement.json")
    summary = pipeline.step_e_simulate(
        genesim, "sim.yaml", log_dir, label="pimir",
        placement=bundle / "m_tp1_pp1_placement.json",
        ir_path=bundle / "m_pimir.ir",
        bundle_dir=bundle,
        plan_path=None,
        num_dpus=1, num_stages=1, results_dir=results, max_requests=1)

    assert summary["total_time_s"] == 1.0
    prepared = yaml.safe_load((log_dir / "sim_pimir.yaml").read_text())
    assert Path(prepared["scheduler"]["product_bundle"]).resolve() == (
        bundle.resolve())
    assert prepared["trace"]["num_requests"] == 1
    assert (results / "summary.json").is_file()
    assert Path(prepared["output"]["pim_traces_dir"]).resolve() == (
        log_dir / "pim_traces_pimir").resolve()
    assert Path(prepared["output"]["results_dir"]).resolve() == results.resolve()


def test_simulation_step_rejects_a_sidecar_from_another_strategy(
        tmp_path: Path, monkeypatch) -> None:
    """传错 sidecar 时在仿真启动前失败，不能跑出一份别的切分的数字。"""
    import scripts.run_full_pipeline as pipeline

    genesim, plan_path = _step_e_case(tmp_path)
    _, stale, _, _ = _placement_case(tmp_path, tp_width=4, num_stages=1)
    stale_path = genesim / "models" / "stale_tp4_pp2.json"
    stale_path.write_text(json.dumps(stale))
    monkeypatch.setattr(
        pipeline, "_genesim_sim_command", lambda *a, **k: ["true"])
    monkeypatch.setattr(
        pipeline, "_run",
        lambda *a, **k: pytest.fail("sidecar 不匹配时不该启动仿真"))

    with pytest.raises(pipeline.StepFailed, match="分片数|tp"):
        pipeline.step_e_simulate(
            genesim, "sim.yaml", tmp_path / "logs", label="pimir",
            placement=stale_path, plan_path=plan_path,
            num_dpus=4, num_stages=4)


# ── round08 问题4：导出、skip-simulation、freshness、仿真 IR 与 trace
#    共用同一份完整产物契约 ───────────────────────────────────────────


def _write_gemm_pimir(path: Path, local_in: int, local_out: int, *,
                      tile_n: int, tile_k: int = 16,
                      activation: str | None = None) -> str:
    """写一份与真实 A 路产物同形的分块 GEMM pimir，返回文本。

    模块属性与 `tt.dot` 的三维、K/N 循环嵌套都与 `_measure_kernel_tile_n`
    编出来的 linear kernel 一致；融合激活写在 `tt.dot` 的 `activation` 属性上。
    """
    act = (f' {{activation = #pim.act_spec<kind = {activation}>}}'
           if activation else "")
    dot = (f"      %0 = tt.dot %a, %b, %c{act} : "
           f"tensor<1x{tile_k}xf16> * tensor<{tile_k}x{tile_n}xf16> -> "
           f"tensor<1x{tile_n}xf32>\n")
    body = dot
    if local_in > tile_k:
        body = (
            f"      scf.for %arg4 = %c0_i32 to %c{local_in}_i32 "
            f"step %c{tile_k}_i32 : i32 {{\n"
            + "".join("  " + line + "\n"
                      for line in body.rstrip("\n").splitlines())
            + "      }\n")
    if local_out > tile_n:
        body = (
            f"      scf.for %arg3 = %c0_i32 to %c{local_out}_i32 "
            f"step %c{tile_n}_i32 : i32 {{\n"
            + "".join("  " + line + "\n"
                      for line in body.rstrip("\n").splitlines())
            + "      }\n")
    text = (
        "module attributes {\n"
        f'  "pim.tile-k" = {tile_k} : i64,\n'
        f'  "pim.tile-n" = {tile_n} : i64\n'
        "} {\n"
        "  tt.func public @linear_kernel(%a: !tt.ptr<f16>, %b: !tt.ptr<f16>, "
        "%c: !tt.ptr<f16>) {\n"
        "    %c0_i32 = arith.constant 0 : i32\n"
        f"    %c{local_in}_i32 = arith.constant {local_in} : i32\n"
        f"    %c{local_out}_i32 = arith.constant {local_out} : i32\n"
        f"    %c{tile_k}_i32 = arith.constant {tile_k} : i32\n"
        f"    %c{tile_n}_i32 = arith.constant {tile_n} : i32\n"
        f"{body}"
        "    tt.return\n"
        "  }\n"
        "}\n")
    path.write_text(text)
    return text


def _contract_case(tmp_path: Path, *, with_fingerprint: bool = False):
    """一份完整的 MoE 产物契约夹具：IR + sidecar + 真实 pimir 文件。

    A 路 GEMM 与 B 路算子各自引用同形的产物：GEMM 是 `tt.dot` 分块 kernel，
    B 路是带 `pim.traceTokens` 的单相算 kernel。两类产物不能用同一份——
    那正是 round19 指出的 A 路语义缺口。
    """
    import hashlib

    from genesim_bridge.ir_fingerprint import fingerprint_ir
    from memory.mem_planner import default_hw_budget

    pimir = tmp_path / "op.pimir.mlir"
    pimir.write_text(
        "module {\n"
        "  tt.func @op(%arg0: tensor<1x16xf16>) "
        "attributes {pim.traceTokens = 1 : i64} {\n"
        "    %0 = pim.lut %arg0 {kind = #pim.activation<silu>} : "
        "tensor<1x16xf16> -> tensor<1x16xf16>\n"
        "    tt.return\n"
        "  }\n"
        "}\n")
    digest = hashlib.sha256(pimir.read_bytes()).hexdigest()
    gemm_pimirs: dict[tuple[int, int], tuple[Path, str]] = {}

    def gemm_pimir(local_in: int, local_out: int) -> tuple[Path, str]:
        key = (local_in, local_out)
        if key not in gemm_pimirs:
            path = tmp_path / f"gemm_{local_in}_{local_out}.pimir.mlir"
            _write_gemm_pimir(
                path, local_in, local_out, tile_n=min(16, local_out))
            gemm_pimirs[key] = (
                path, hashlib.sha256(path.read_bytes()).hexdigest())
        return gemm_pimirs[key]

    ops = [
        {"op_id": 0, "op_type": "MODEL_INPUT"},
        {"op_id": 1, "op_type": "GEMM", "semantic_role": "router",
         "expert_id": -1, "device_hint": "pim",
         "input_shapes": [[1, 64]], "output_shapes": [[1, 2]]},
        {"op_id": 2, "op_type": "GEMM", "semantic_role": "gate_proj",
         "expert_id": 0, "device_hint": "pim",
         "input_shapes": [[1, 64]], "output_shapes": [[1, 16]]},
        {"op_id": 3, "op_type": "SILU", "expert_id": 0, "device_hint": "pim",
         "input_shapes": [[1, 16]], "output_shapes": [[1, 16]]},
        {"op_id": 4, "op_type": "GEMM", "semantic_role": "down_proj",
         "expert_id": 0, "device_hint": "pim",
         "input_shapes": [[1, 16]], "output_shapes": [[1, 64]]},
        {"op_id": 5, "op_type": "MODEL_OUTPUT"},
    ]
    ir = {
        "operators": ops,
        "dependencies": [
            {"src_op_id": 1, "dst_op_id": 2},
            {"src_op_id": 2, "dst_op_id": 3},
            {"src_op_id": 3, "dst_op_id": 4},
        ],
        "subgraphs": [[1, 2, 3, 4]],
        "num_layers": 1,
        "moe_num_experts": 1,
        "moe_top_k": 1,
        "moe_intermediate_size": 16,
        "moe_execution": "exact_dispatch",
    }
    if with_fingerprint:
        ir["model_fingerprint"] = fingerprint_ir(ir)

    def entry(**extra):
        body = {"device_hint": "pim", "pimir_path": str(pimir),
                "pimir_sha256": digest}
        body.update(extra)
        return body

    def gemm_entry(local_in: int, local_out: int, **extra):
        """单分片 GEMM：仍带 `shards`，与真实导出一样与 B 路条目区分开。"""
        path, path_digest = gemm_pimir(local_in, local_out)
        body = {
            "device_hint": "pim", "op_type": "GEMM",
            "shards": [{
                "dpu_id": 0,
                "local_in_features": local_in,
                "local_out_features": local_out,
            }],
            "kernel_tile_n": min(16, local_out),
            "pimir_path": str(path), "pimir_sha256": path_digest,
        }
        body.update(extra)
        return body

    hw = default_hw_budget()
    sidecar = {
        "requires_pimir": True,
        "hw_budget": {
            "mram_bytes_per_dpu": hw.mram_bytes,
            "sys_reserve_bytes": hw.sys_reserve_bytes,
            "align": hw.align,
        },
        "moe_config": {
            "num_experts": 1, "top_k": 1, "intermediate_size": 16,
            "execution": "exact_dispatch",
        },
        "operators": {
            "1": gemm_entry(64, 2, semantic_role="router", expert_id=-1),
            "2": gemm_entry(64, 16, semantic_role="gate_proj", expert_id=0,
                            weight="model.layers.0.mlp.experts.0.gate_proj.weight"),
            "3": entry(op_type="SILU", expert_id=0, trace_tokens=1,
                       local_input_shapes=[[1, 16]],
                       local_output_shapes=[[1, 16]]),
            "4": gemm_entry(16, 64, semantic_role="down_proj", expert_id=0,
                            weight="model.layers.0.mlp.experts.0.down_proj.weight"),
        },
    }
    if with_fingerprint:
        sidecar["ir_fingerprint"] = ir["model_fingerprint"]
    return ir, sidecar


def test_full_contract_accepts_a_complete_sidecar(tmp_path: Path) -> None:
    from scripts.run_full_pipeline import validate_sidecar_contract

    ir, sidecar = _contract_case(tmp_path)
    validate_sidecar_contract(ir, sidecar)


@pytest.mark.parametrize("case", [
    "missing_moe_config", "wrong_execution", "missing_budget",
    "forged_host_exemption", "illegal_absorption", "expert_mismatch",
    "wrong_fingerprint", "missing_fingerprint",
])
def test_full_contract_rejects_each_incomplete_field(
        tmp_path: Path, case: str) -> None:
    """MoE 元数据、容量、豁免、吸收、专家身份与指纹缺一项都不放行。"""
    from scripts.run_full_pipeline import (
        StepFailed, validate_sidecar_contract)

    ir, sidecar = _contract_case(
        tmp_path, with_fingerprint=case in (
            "wrong_fingerprint", "missing_fingerprint"))
    if case == "missing_moe_config":
        sidecar.pop("moe_config")
        match = "moe_config"
    elif case == "wrong_execution":
        sidecar["moe_config"]["execution"] = "dense_sim"
        match = "moe_config|execution"
    elif case == "missing_budget":
        sidecar.pop("hw_budget")
        match = "hw_budget"
    elif case == "forged_host_exemption":
        sidecar["operators"].pop("1")
        sidecar["pimir_exempt_ops"] = {
            "1": {"op_type": "GEMM", "semantic_role": "router",
                  "device_hint": "cpu"}}
        match = "豁免"
    elif case == "illegal_absorption":
        sidecar["absorbed_ops"] = [1]
        match = "吸收|absorbed"
    elif case == "expert_mismatch":
        sidecar["operators"]["2"]["expert_id"] = 1
        match = "身份"
    elif case == "wrong_fingerprint":
        sidecar["ir_fingerprint"] = "0" * 64
        match = "指纹|fingerprint"
    else:
        sidecar.pop("ir_fingerprint")
        match = "指纹|fingerprint"
    with pytest.raises(StepFailed, match=match):
        validate_sidecar_contract(ir, sidecar)


def _contract_genesim(tmp_path: Path, *, with_fingerprint: bool = False):
    """把契约夹具落成 genesim 目录 + 配置，供三个独立入口核对。"""
    genesim = tmp_path / "genesim"
    (genesim / "models").mkdir(parents=True)
    (genesim / "conf").mkdir()
    ir, sidecar = _contract_case(
        tmp_path, with_fingerprint=with_fingerprint)
    (genesim / "models" / "sim.ir").write_text(json.dumps(ir))
    (genesim / "models" / "sc.json").write_text(json.dumps(sidecar))
    return genesim, ir, sidecar


def _contract_verify_config(tmp_root: Path, ir: dict, sidecar: dict,
                            *, require: bool | None = None) -> Path:
    """把（可能已变异的）契约内容收进束并写复核配置，返回配置路径。"""
    _contract_verify_config.seq += 1
    # 身份原料不含放置内容，变异重建会撞同名束：每次用独立根。
    bundle = _finalize_bundle(
        tmp_root / f"prod{_contract_verify_config.seq:04d}", ir, sidecar,
        run_tag="cv")
    genesim_conf = tmp_root / "genesim" / "conf"
    genesim_conf.mkdir(parents=True, exist_ok=True)
    # 散文件仅作测试夹具参考（trace 代写器读它），生产代码不再消费。
    models_dir = tmp_root / "genesim" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "sc.json").write_text(json.dumps(sidecar))
    text = 'model:\n  ir_path: ""\n' \
        f'scheduler:\n  product_bundle: "{bundle}"\n'
    if require is not None:
        text += f'  require_compiler_pimir: {str(require).lower()}\n'
    config = genesim_conf / "sim.yaml"
    config.write_text(text)
    return config


_contract_verify_config.seq = 0


@pytest.mark.parametrize("case,match", [
    ("missing_moe_config", "moe_config"),
    ("missing_budget", "hw_budget"),
    ("forged_host_exemption", "豁免"),
    ("illegal_absorption", "吸收|absorbed"),
])
def test_freshness_uses_the_full_contract(
        tmp_path: Path, case: str, match: str) -> None:
    """仿真前复核过去只核哈希与专家身份，缺 MoE/容量/豁免/吸收仍会放行。"""
    from scripts.run_full_pipeline import StepFailed, verify_sidecar_freshness

    genesim, _ir, sidecar = _contract_genesim(tmp_path)
    if case == "missing_moe_config":
        sidecar.pop("moe_config")
    elif case == "missing_budget":
        sidecar.pop("hw_budget")
    elif case == "forged_host_exemption":
        sidecar["operators"].pop("1")
        sidecar["pimir_exempt_ops"] = {
            "1": {"op_type": "GEMM", "semantic_role": "router",
                  "device_hint": "cpu"}}
    else:
        sidecar["absorbed_ops"] = [1]
    config = _contract_verify_config(tmp_path, _ir, sidecar)
    with pytest.raises(StepFailed, match=match):
        verify_sidecar_freshness(genesim, config)


def test_freshness_accepts_the_complete_contract(tmp_path: Path) -> None:
    from scripts.run_full_pipeline import verify_sidecar_freshness

    genesim, _ir, _sidecar = _contract_genesim(tmp_path)
    config = _contract_verify_config(tmp_path, _ir, _sidecar)
    verify_sidecar_freshness(genesim, config)


def test_sim_ir_check_uses_the_full_contract(tmp_path: Path) -> None:
    from scripts.run_full_pipeline import StepFailed, verify_sim_ir_matches_sidecar

    genesim, _ir, sidecar = _contract_genesim(tmp_path)
    sidecar.pop("moe_config")
    config = _contract_verify_config(tmp_path, _ir, sidecar)
    with pytest.raises(StepFailed, match="moe_config"):
        verify_sim_ir_matches_sidecar(genesim, config)


def test_trace_provenance_uses_the_full_contract(tmp_path: Path) -> None:
    """trace 验收也要核对 MoE 元数据等字段，不能只看来源与集合覆盖。"""
    import struct

    from scripts.run_full_pipeline import StepFailed, verify_trace_provenance

    genesim, _ir, sidecar = _contract_genesim(tmp_path)
    sidecar.pop("moe_config")
    config = _contract_verify_config(tmp_path, _ir, sidecar)
    traces = genesim / "pim_traces"
    traces.mkdir()
    for op_id, op_type in ((1, "GEMM"), (2, "GEMM"), (3, "SILU"),
                           (4, "GEMM")):
        meta = {"op_id": op_id, "op_type": op_type, "trace_source": "pimir"}
        body = json.dumps(meta).encode()
        header = b"PIMT" + struct.pack("<I", 1) + struct.pack("<Q", 0) \
            + struct.pack("<I", len(body))
        (traces / f"op_{op_id}_{op_type}.pim_trace").write_bytes(header + body)
    with pytest.raises(StepFailed, match="moe_config"):
        verify_trace_provenance(genesim, config)


# ── round12 问题1：严格性上下文必须贯穿编译器复核入口 ────────────────


def _strict_contract_genesim(tmp_path: Path, *, require: bool = True):
    """契约夹具 + 显式严格/非严格仿真配置。"""
    genesim, ir, sidecar = _contract_genesim(tmp_path)
    config = _contract_verify_config(tmp_path, ir, sidecar, require=require)
    _write_pimir_traces(genesim)
    return genesim, ir, sidecar, config


def _run_post_refine_entry(entry: str, genesim: Path, config: Path) -> None:
    from scripts.run_full_pipeline import (
        verify_sidecar_freshness, verify_sim_ir_matches_sidecar,
        verify_trace_provenance)
    {
        "freshness": lambda: verify_sidecar_freshness(genesim, config),
        "sim_ir": lambda: verify_sim_ir_matches_sidecar(genesim, config),
        "trace": lambda: verify_trace_provenance(genesim, config),
    }[entry]()


@pytest.mark.parametrize("entry", ["freshness", "sim_ir", "trace"])
def test_strict_config_requires_the_capacity_contract(
        tmp_path: Path, entry: str) -> None:
    """配置显式严格时，删掉 sidecar 自报与容量字段不能让入口放行。"""
    from scripts.run_full_pipeline import StepFailed

    genesim, _ir, sidecar, config = _strict_contract_genesim(tmp_path)
    sidecar.pop("requires_pimir")
    sidecar.pop("hw_budget")
    config = _contract_verify_config(tmp_path, _ir, sidecar, require=True)
    with pytest.raises(StepFailed, match="hw_budget"):
        _run_post_refine_entry(entry, genesim, config)


@pytest.mark.parametrize("capacity", [4 * 1024 ** 3, 16 * 1024 ** 3])
@pytest.mark.parametrize("entry", ["freshness", "sim_ir", "trace"])
def test_strict_config_rejects_a_sidecar_with_a_wrong_capacity(
        tmp_path: Path, entry: str, capacity: int) -> None:
    """删掉自报再写 4/16 GiB 仍是同一个绕过路径，三个入口都必须拒绝。"""
    from scripts.run_full_pipeline import StepFailed

    genesim, _ir, sidecar, config = _strict_contract_genesim(tmp_path)
    sidecar.pop("requires_pimir")
    sidecar["hw_budget"]["mram_bytes_per_dpu"] = capacity
    config = _contract_verify_config(tmp_path, _ir, sidecar, require=True)
    with pytest.raises(StepFailed, match="mram_bytes_per_dpu|容量|不一致"):
        _run_post_refine_entry(entry, genesim, config)


def test_non_strict_config_keeps_the_legacy_compatibility_branch(
        tmp_path: Path) -> None:
    """调用方明确按非严格（配置 false、产物不自报）时才允许旧式 sidecar。"""
    from scripts.run_full_pipeline import verify_sidecar_freshness

    genesim, _ir, sidecar, config = _strict_contract_genesim(
        tmp_path, require=False)
    sidecar.pop("requires_pimir")
    sidecar.pop("hw_budget")
    config = _contract_verify_config(tmp_path, _ir, sidecar, require=False)
    verify_sidecar_freshness(genesim, config)


def test_audit_honours_an_explicit_strict_context() -> None:
    """共享验证器要接受调用方的严格上下文，而不是只看 sidecar 自报。"""
    from scripts.run_full_pipeline import StepFailed, audit_sidecar_coverage

    sidecar = _capacity_sidecar()
    sidecar.pop("requires_pimir")
    sidecar.pop("hw_budget")
    with pytest.raises(StepFailed, match="hw_budget"):
        audit_sidecar_coverage(
            _capacity_ir(), sidecar, strict_pimir=True)
    audit_sidecar_coverage(
        _capacity_ir(), sidecar, strict_pimir=False)


def test_audit_keeps_self_reported_strictness_when_the_caller_is_not_strict(
) -> None:
    """显式非严格不能关掉产物自己的声明：自报带产物时容量契约仍是硬约束。"""
    from scripts.run_full_pipeline import StepFailed, audit_sidecar_coverage

    sidecar = _capacity_sidecar()
    sidecar.pop("hw_budget")
    with pytest.raises(StepFailed, match="hw_budget"):
        audit_sidecar_coverage(
            _capacity_ir(), sidecar, strict_pimir=False)


def _manifest_only_case(tmp_path: Path, *, with_fingerprint: bool = False):
    """精化后删掉吸收编号的产物：融合清单还在，吸收集合为空。"""
    ir, sidecar = _contract_case(tmp_path, with_fingerprint=with_fingerprint)
    sidecar["fused_activations"] = [{
        "layer": 0, "role": "gate_proj", "expert": 0, "activation": "silu",
    }]
    return ir, sidecar


def _write_pimir_traces(genesim: Path, sidecar_path: Path | None = None) -> None:
    """给契约夹具的每个设备算子写一条带真实编译签名哈希的 pimir trace。

    带编译单位（B 路）的条目同时写入 pimir 相位元数据与运行期形状；没有单位
    的分片 GEMM 只写签名与指令数。sidecar_path 缺省读 models/sc.json。
    """
    if sidecar_path is None:
        sidecar_path = genesim / "models" / "sc.json"
    sidecar = json.loads(sidecar_path.read_text())
    traces = genesim / "pim_traces"
    traces.mkdir(exist_ok=True)
    for raw_op_id, entry in sidecar["operators"].items():
        kwargs: dict = {}
        unit_keys = ("trace_tokens", "local_input_shapes",
                     "local_output_shapes")
        if all(entry.get(key) is not None for key in unit_keys):
            tokens = int(entry["trace_tokens"])

            def resolved(shape):
                dims = []
                for dim in shape:
                    if dim == "Tq":
                        dims.append(tokens)
                    elif dim in ("Tp", "Tp+Tq"):
                        # 与编译器 _pimir_unit_shapes 的历史维占位同源。
                        dims.append(128)
                    else:
                        dims.append(int(dim))
                return dims

            def total_elems(shapes) -> int:
                total = 0
                for shape in shapes:
                    count = 1
                    for dim in resolved(shape):
                        count *= dim
                    total += count
                return total

            def runtime_shape(shape):
                dims = list(shape)
                if dims and dims[0] == 1:
                    dims[0] = "Tq"
                return dims

            kwargs = {
                "pimir": {
                    "tokens": tokens,
                    "phase_count": 1,
                    "total_in_bytes": tokens * total_elems(
                        entry["local_input_shapes"]) * 2,
                    "total_out_bytes": tokens * total_elems(
                        entry["local_output_shapes"]) * 2,
                },
                "input_shapes": [
                    runtime_shape(shape)
                    for shape in entry["local_input_shapes"]
                ],
                "output_shapes": [
                    runtime_shape(shape)
                    for shape in entry["local_output_shapes"]
                ],
            }
        _write_trace(
            traces, int(raw_op_id), str(entry.get("op_type", "GEMM")),
            "pimir", pimir_sha256=entry.get("pimir_sha256"),
            num_instructions=1, **kwargs)


# ── 产物束迁移第一步：仿真配置与复核入口的束分支 ─────────────────────


def _finalize_bundle(tmp_path: Path, ir: dict, sidecar: dict,
                     placement_name: str = "m_placement.json",
                     run_tag: str = "run1") -> Path:
    """把 ir/sidecar 收进一份完整束（entry/extensions 同束），返回束目录。"""
    from genesim_bridge.product_bundle import (
        ProductBundle, compute_lineage_id)

    bundle = ProductBundle(tmp_path / "products", run_tag)
    (bundle.dir / "m_pimir.ir").write_text(json.dumps(ir))
    (bundle.dir / placement_name).write_text(json.dumps(sidecar))
    (bundle.dir / "m_oplevel_extensions.json").write_text("{}")
    for name in ("m_pimir.ir", placement_name, "m_oplevel_extensions.json"):
        bundle.register_member(name)
    inputs = {
        "model_id": "tiny", "ir_fingerprint": "a" * 64,
        "compile_params": {"num_stages": 2, "num_dpus": 4,
                           "partition": "stages2", "ir_level": "oplevel"},
        "opcompiler_fingerprint": "b" * 16,
    }
    return bundle.finalize(
        lineage_id=compute_lineage_id(**inputs), lineage_inputs=inputs,
        entry_ir="m_pimir.ir", placement=placement_name,
        extensions="m_oplevel_extensions.json")


def _bundle_contract_genesim(tmp_path: Path) -> tuple[Path, Path]:
    """契约夹具收进产物束，配置只写 product_bundle 键（显式严格）。"""
    ir, sidecar = _contract_case(tmp_path, with_fingerprint=True)
    final = _finalize_bundle(tmp_path, ir, sidecar)
    genesim = tmp_path / "genesim"
    (genesim / "conf").mkdir(parents=True)
    config = genesim / "conf" / "sim_bundle.yaml"
    config.write_text(
        f'scheduler:\n  product_bundle: "{final}"\n'
        "  require_compiler_pimir: true\n")
    return genesim, final, config


@pytest.mark.parametrize("entry", ["freshness", "sim_ir", "trace"])
def test_verify_entries_read_bundle_members(tmp_path: Path, entry: str) -> None:
    """配置绑束时三个复核入口从束成员取 sidecar 与 IR，散文件键全部缺席。"""
    genesim, final, config = _bundle_contract_genesim(tmp_path)
    _write_pimir_traces(genesim, final / "m_placement.json")
    _run_post_refine_entry(entry, genesim, config)


@pytest.mark.parametrize("entry", ["freshness", "sim_ir", "trace"])
def test_verify_entries_reject_a_tampered_bundle(
        tmp_path: Path, entry: str) -> None:
    """束成员被改后身份等式不再成立，复核入口必须在读成员前拒绝。"""
    from scripts.run_full_pipeline import StepFailed

    genesim, final, config = _bundle_contract_genesim(tmp_path)
    _write_pimir_traces(genesim, final / "m_placement.json")
    entry_ir = final / "m_pimir.ir"
    entry_ir.write_text(
        entry_ir.read_text().replace('"num_layers": 1', '"num_layers": 2'))
    with pytest.raises(StepFailed, match="产物束"):
        _run_post_refine_entry(entry, genesim, config)


def test_prepare_simulation_config_binds_product_bundle(tmp_path: Path) -> None:
    """束模式绑定 product_bundle 键：散文件键摘除，并发上限按束内声明收。"""
    import yaml

    from scripts.run_full_pipeline import prepare_simulation_config

    ir, sidecar = _contract_case(tmp_path)
    sidecar["concurrency"] = {"num_request_slots": 4}
    final = _finalize_bundle(tmp_path, ir, sidecar)
    source = tmp_path / "conf" / "sim.yaml"
    source.parent.mkdir()
    source.write_text(
        'model:\n  ir_path: "models/sim.ir"\n'
        'scheduler:\n  compiler_placement_file: "models/old.json"\n'
        '  cost_sidecar_file: "models/old_cost.json"\n'
        '  max_inflight_requests: 128\n')
    traces = tmp_path / "run" / "pim_traces_pimir"
    results = tmp_path / "run" / "results_pimir"

    out = prepare_simulation_config(
        source, tmp_path / "logs", max_requests=8, bundle_dir=final,
        placement=final / "m_placement.json", ir_path=final / "m_pimir.ir",
        traces_dir=traces, results_dir=results,
        output_name="sim_bundle.yaml")
    loaded = yaml.safe_load(out.read_text())
    assert Path(loaded["scheduler"]["product_bundle"]).resolve() == (
        final.resolve())
    # 散文件键从配置里摘除：束键与散键并存会被 genesim 加载器按互斥拒载。
    assert "compiler_placement_file" not in loaded["scheduler"]
    assert "cost_sidecar_file" not in loaded["scheduler"]
    # ir_path 必须显式置空而不是摘键：genesim 的默认表会把缺席的键回填成
    # "models/model.ir"，resolve_entry_ir 见到非空值就不再走束回退。
    assert loaded["model"]["ir_path"] == ""
    # 并发上限取束内 placement 声明槽位与 --max-requests 的较小值。
    assert loaded["scheduler"]["max_inflight_requests"] == 4
    assert Path(loaded["output"]["results_dir"]).resolve() == results.resolve()


def test_step_e_passes_bundle_dir_to_prepare(tmp_path, monkeypatch) -> None:
    """E 阶段把束目录传给配置绑定，复核入口才能按束取产物。"""
    import scripts.run_full_pipeline as pipeline

    genesim = tmp_path / "genesim"
    (genesim / "conf").mkdir(parents=True)
    source = genesim / "conf" / "sim.yaml"
    source.write_text("trace:\n  num_requests: 1\n")
    bundle_dir = tmp_path / "products" / "0123abcd0123abcd"
    seen = {}

    def fake_prepare(_source, _conf_dir, **kwargs):
        seen.update(kwargs)
        raise pipeline.StepFailed("stop-here")

    monkeypatch.setattr(pipeline, "prepare_simulation_config", fake_prepare)
    with pytest.raises(pipeline.StepFailed, match="stop-here"):
        pipeline.step_e_simulate(
            genesim, source, tmp_path, label="bundle", bundle_dir=bundle_dir)
    assert seen.get("bundle_dir") == bundle_dir


@pytest.mark.parametrize("entry", ["freshness", "sim_ir", "trace"])
def test_post_refine_entries_require_absorbed_closure(
        tmp_path: Path, entry: str) -> None:
    """A2 之后所有复核入口都要求融合清单与吸收编号双向闭合。"""
    from scripts.run_full_pipeline import (
        StepFailed, verify_sidecar_freshness, verify_sim_ir_matches_sidecar,
        verify_trace_provenance)

    genesim = tmp_path / "genesim"
    (genesim / "models").mkdir(parents=True)
    (genesim / "conf").mkdir()
    ir, sidecar = _manifest_only_case(tmp_path)
    config = _contract_verify_config(tmp_path, ir, sidecar)
    _write_pimir_traces(genesim)
    call = {
        "freshness": lambda: verify_sidecar_freshness(genesim, config),
        "sim_ir": lambda: verify_sim_ir_matches_sidecar(genesim, config),
        "trace": lambda: verify_trace_provenance(genesim, config),
    }[entry]
    with pytest.raises(StepFailed, match="吸收|清单|闭合"):
        call()


def _exemption_contradiction_case(tmp_path: Path):
    """把真实 host 算子写成「豁免 + PIM 放置条目」的矛盾产物。"""
    ir, sidecar = _contract_case(tmp_path)
    sidecar["operators"]["1"]["device_hint"] = "pim"
    sidecar["operators"]["1"]["shards"] = [{
        "dpu_id": 0, "local_in_features": 64, "local_out_features": 2}]
    sidecar["pimir_exempt_ops"] = {"1": {
        "op_type": "GEMM", "device_hint": "cpu", "semantic_role": "router",
        "expert_id": -1,
        "weight": "model.layers.0.self_attn.router.weight",
        "reason": "host 执行",
    }}
    return ir, sidecar


@pytest.mark.parametrize("entry", ["freshness", "sim_ir", "trace"])
def test_post_refine_entries_reject_exemption_placement_contradictions(
        tmp_path: Path, entry: str) -> None:
    """五个入口共用的规则：豁免与 sidecar 放置矛盾时每个复核入口都失败。"""
    from scripts.run_full_pipeline import (
        StepFailed, verify_sidecar_freshness, verify_sim_ir_matches_sidecar,
        verify_trace_provenance)

    genesim = tmp_path / "genesim"
    (genesim / "models").mkdir(parents=True)
    (genesim / "conf").mkdir()
    ir, sidecar = _exemption_contradiction_case(tmp_path)
    config = _contract_verify_config(tmp_path, ir, sidecar)
    _write_pimir_traces(genesim)
    call = {
        "freshness": lambda: verify_sidecar_freshness(genesim, config),
        "sim_ir": lambda: verify_sim_ir_matches_sidecar(genesim, config),
        "trace": lambda: verify_trace_provenance(genesim, config),
    }[entry]
    with pytest.raises(StepFailed, match="豁免"):
        call()


def _skip_simulation_sidecar(tmp_path, ir, sidecar, monkeypatch):
    """把主链跑到 --skip-simulation，返回退出码。"""
    from types import SimpleNamespace

    import scripts.run_full_pipeline as pipeline

    genesim = tmp_path / "genesim"
    models = genesim / "models"
    models.mkdir(parents=True)
    (models / "m_pimir.ir").write_text(json.dumps(ir))
    (models / "m_placement.json").write_text(json.dumps(sidecar))
    # 主链现在产束：束根隔离进 tmp_path，pimir 收编与本组用例无关，按空实现跳过。
    monkeypatch.setenv("PRODUCT_BUNDLE_ROOT", str(tmp_path / "products"))
    monkeypatch.setattr(pipeline, "_collect_pimir_members", lambda *a, **k: None)
    (models / f"m_{pipeline._refine_ir_level()}_extensions.json").write_text("{}")

    args = SimpleNamespace(
        backend="genesim", run_name=None, token_check="warn",
        decode_steps=1, num_stages=2, num_dpus=4,
        model_dir=str(tmp_path / "model"),
        max_requests=1, skip_simulation=True, ab_compare=False,
        whole_graph=False, legacy=True,
        log_dir=str(tmp_path / "logs"), no_pu_mapping=True,
        batch_size=1, act_pool_slots=None, num_parallel_slots=None,
        arrival_interval_ns=None,
    )
    monkeypatch.setattr(pipeline, "parse_args", lambda: args)
    monkeypatch.setattr(pipeline, "genesim_root", lambda: genesim)
    monkeypatch.setattr(
        pipeline, "llama2_7b_model_dir", lambda: tmp_path / "model")
    monkeypatch.setattr(
        pipeline, "architecture_of",
        lambda path: ("llama", SimpleNamespace(
            artifact="m", required_roles=frozenset(), sim_config=None)))
    monkeypatch.setattr(pipeline, "_resolve_moe_execution", lambda *a: "")
    monkeypatch.setattr(
        pipeline, "step_a_model_ir", lambda *a, **k: models / "m.ir")
    monkeypatch.setattr(
        pipeline, "step_bcd_export",
        lambda *a, **k: models / "m_placement.json")
    monkeypatch.setattr(
        pipeline, "step_a2_refine_pimir_ir", lambda *a, **k: models / "m_pimir.ir")
    return pipeline.main()


def test_skip_simulation_rejects_exemption_placement_contradictions(
        tmp_path, monkeypatch) -> None:
    """--skip-simulation 也走同一份豁免规则，矛盾放置不能签发通过。"""
    ir, sidecar = _exemption_contradiction_case(tmp_path)
    assert _skip_simulation_sidecar(tmp_path, ir, sidecar, monkeypatch) == 1


def test_skip_simulation_requires_the_absorbed_ids(tmp_path, monkeypatch) -> None:
    """--skip-simulation 跑到 A2 之后，同样要求清单与吸收编号闭合。"""
    ir, sidecar = _manifest_only_case(tmp_path)
    assert _skip_simulation_sidecar(tmp_path, ir, sidecar, monkeypatch) == 1


def _bundle_pipeline_env(tmp_path, monkeypatch, ir, sidecar, **arg_overrides):
    """把主链 mock 到一份现成的 IR + placement.json 上，束根指进 tmp_path。

    step 函数全部替换为返回预置产物：编排层的束接线与束落盘是本组用例的
    对象，step 内部逻辑由各自的测试覆盖。arg_overrides 覆盖 args 字段。
    """
    import scripts.run_full_pipeline as pipeline

    genesim = tmp_path / "genesim"
    models = genesim / "models"
    models.mkdir(parents=True)
    (models / "m.ir").write_text(json.dumps(ir))
    pimir_ir = models / "m_pimir.ir"
    pimir_ir.write_text(json.dumps(ir))
    placement = models / "m_placement.json"
    placement.write_text(json.dumps(sidecar))
    ir_level = pipeline._refine_ir_level()
    (models / f"m_{ir_level}_extensions.json").write_text(json.dumps({"ir_level": ir_level}))
    monkeypatch.setenv("PRODUCT_BUNDLE_ROOT", str(tmp_path / "products"))
    arg_fields = dict(
        backend="genesim", run_name=None, token_check="warn",
        decode_steps=1, num_stages=2, num_dpus=4,
        model_dir=str(tmp_path / "model"),
        max_requests=1, skip_simulation=True, ab_compare=False,
        # 本组用例钉旧链束语义（a2 精化、entry_ir/extensions 成员）。
        whole_graph=False, legacy=True, arrival_interval_ns=None,
        log_dir=str(tmp_path / "logs"), no_pu_mapping=True,
        batch_size=1, act_pool_slots=None, num_parallel_slots=None,
    )
    arg_fields.update(arg_overrides)
    args = SimpleNamespace(**arg_fields)
    monkeypatch.setattr(pipeline, "parse_args", lambda: args)
    monkeypatch.setattr(pipeline, "genesim_root", lambda: genesim)
    monkeypatch.setattr(
        pipeline, "llama2_7b_model_dir", lambda: tmp_path / "model")
    monkeypatch.setattr(
        pipeline, "architecture_of",
        lambda path: ("llama", SimpleNamespace(
            artifact="m", required_roles=frozenset(), sim_config=None)))
    monkeypatch.setattr(pipeline, "_resolve_moe_execution", lambda *a: "")

    def fake_model_ir(genesim_root, model_dir, run_dir, model_type, arch,
                      moe_execution, out_dir=None, **kwargs):
        # 与真实现同契约：图骨架写进 out_dir（束临时目录）并返回其中的路径。
        out = Path(out_dir) / "m.ir"
        out.write_text(json.dumps(ir))
        return out

    monkeypatch.setattr(pipeline, "step_a_model_ir", fake_model_ir)

    def fake_bcd(num_stages, num_dpus, run_dir, model_dir, arch,
                 plan_path=None, moe_execution=None, ir_path=None,
                 out_dir=None, num_request_slots=None, batch_size=1,
                 act_pool_slots=None, num_parallel_slots=None, **kwargs):
        # 与真实现同契约：放置产物与放置后 IR 写进 out_dir，返回放置产物路径。
        out = Path(out_dir) / "m_placement.json"
        out.write_text(json.dumps(sidecar))
        (Path(out_dir) / "m_placed.ir").write_text(json.dumps(ir))
        return out

    monkeypatch.setattr(pipeline, "step_bcd_export", fake_bcd)

    def fake_refine(genesim_root, ir_path, run_dir, artifact,
                    placement=None, out_dir=None, **kwargs):
        # 精化产物（入口 IR 与成本扩展）同样写进 out_dir。
        ir_level = pipeline._refine_ir_level()
        (Path(out_dir) / "m_pimir.ir").write_text(json.dumps(ir))
        (Path(out_dir) / f"m_{ir_level}_extensions.json").write_text(
            json.dumps({"ir_level": ir_level}))
        return Path(out_dir) / "m_pimir.ir"

    monkeypatch.setattr(pipeline, "step_a2_refine_pimir_ir", fake_refine)
    return tmp_path / "products"


def test_pipeline_produces_loadable_bundle(tmp_path, monkeypatch) -> None:
    """主链以束完成为终点：products/ 出现以束身份命名、清单完整的目录。"""
    import hashlib as hashlib_mod

    ir, sidecar = _contract_case(tmp_path, with_fingerprint=True)
    sidecar["model_id"] = "tiny"
    # Q4 裁决：并发槽位入身份，取放置产物声明的值（args.max_requests=1
    # 与声明 4 不同，身份必须跟随实际落盘的声明）；批大小与池旋钮同款
    # （第二步设计缺口：仅差 batch_size 的两档不能共用同一身份）。
    sidecar["concurrency"] = {"num_request_slots": 4, "batch_size": 8,
                              "act_pool_slots": 64, "num_parallel_slots": 8}
    products = _bundle_pipeline_env(tmp_path, monkeypatch, ir, sidecar)

    import scripts.run_full_pipeline as pipeline
    assert pipeline.main() == 0

    bundles = [p for p in products.iterdir() if p.is_dir()]
    assert len(bundles) == 1
    bundle_dir = bundles[0]
    manifest = json.loads((bundle_dir / "bundle.json").read_text())
    assert manifest["complete"] is True
    assert bundle_dir.name == manifest["lineage_id"]
    assert len(manifest["lineage_id"]) == 16
    int(manifest["lineage_id"], 16)
    assert manifest["lineage_inputs"]["model_id"] == "tiny"
    assert manifest["lineage_inputs"]["ir_fingerprint"] == sidecar["ir_fingerprint"]
    assert manifest["lineage_inputs"]["compile_params"]["num_stages"] == 2
    assert manifest["lineage_inputs"]["compile_params"]["num_request_slots"] == 4
    assert manifest["lineage_inputs"]["compile_params"]["batch_size"] == 8
    assert manifest["lineage_inputs"]["compile_params"]["act_pool_slots"] == 64
    assert manifest["lineage_inputs"]["compile_params"]["num_parallel_slots"] == 8
    # 需求 R1：硬件参数头是身份原料之一，缺了换硬件重编会撞同一身份。
    from genesim_bridge.paths import pim_options
    assert (manifest["lineage_inputs"]["compile_params"]["pim_options"]
            == pim_options())
    # 束身份的算子编译器指纹用内容摘要形态，与掺时间戳的缓存键指纹分开
    # （评审 round02 问题2）：跨机重装工具链不能让身份漂移。
    from opcompiler_bridge.driver import _bundle_identity_fingerprint
    assert manifest["lineage_inputs"]["opcompiler_fingerprint"] == (
        _bundle_identity_fingerprint())
    assert manifest["entry_ir"] == "m_pimir.ir"
    assert manifest["placement"] == "m_placement.json"
    # 需求 R2 五类成员：图骨架与放置后 IR 必须在清单里受哈希防线保护。
    assert manifest["members"]["m.ir"] == hashlib_mod.sha256(
        (bundle_dir / "m.ir").read_bytes()).hexdigest()
    assert manifest["members"]["m_placed.ir"] == hashlib_mod.sha256(
        (bundle_dir / "m_placed.ir").read_bytes()).hexdigest()
    # 算子编译产物收进 pimir/ 成员，哈希与条目一致。
    member = "pimir/op.pimir.mlir"
    assert manifest["members"][member] == hashlib_mod.sha256(
        (bundle_dir / member).read_bytes()).hexdigest()
    # 失败不出束的另一半：临时目录不残留。
    assert list(products.glob(".tmp-*")) == []
    # 加载方原样接收：身份等式（含关键产物登记为成员、逐成员哈希）全过。
    from genesim_bridge.product_bundle import load_product_manifest
    manifest_loaded = load_product_manifest(bundle_dir)
    assert manifest_loaded["lineage_id"] == bundle_dir.name


def test_pipeline_registers_plan_json_and_zero_slots_without_concurrency(
        tmp_path, monkeypatch) -> None:
    """Q5 裁决：方案 json 登记为束成员受哈希保护；Q4：未声明并发块槽位记 0。"""
    ir, sidecar = _contract_case(tmp_path, with_fingerprint=True)
    products = _bundle_pipeline_env(
        tmp_path, monkeypatch, ir, sidecar, no_pu_mapping=False)

    import scripts.run_full_pipeline as pipeline

    def fake_pu_mapping(genesim, ir_path, num_stages, num_dpus, run_dir,
                        artifact, out_dir=None):
        # 与真实现同契约：方案 json 写进 out_dir 并返回其中的路径。
        out = Path(out_dir) / (
            f"{artifact}_tp{num_dpus // num_stages}_pp{num_stages}_plan.json")
        out.write_text(json.dumps(
            {"num_stages": num_stages, "num_dpus": num_dpus}))
        return out

    monkeypatch.setattr(pipeline, "step_zero_pu_mapping", fake_pu_mapping)
    assert pipeline.main() == 0

    bundles = [p for p in products.iterdir() if p.is_dir()]
    assert len(bundles) == 1
    manifest = json.loads((bundles[0] / "bundle.json").read_text())
    plan_name = "m_tp2_pp2_plan.json"
    assert manifest["members"][plan_name] == hashlib.sha256(
        (bundles[0] / plan_name).read_bytes()).hexdigest()
    assert manifest["lineage_inputs"]["compile_params"]["partition"] == plan_name
    assert manifest["lineage_inputs"]["compile_params"]["num_request_slots"] == 0
    from genesim_bridge.product_bundle import load_product_manifest
    assert load_product_manifest(bundles[0])["lineage_id"] == (
        bundles[0].name)


def test_pipeline_failure_leaves_no_bundle(tmp_path, monkeypatch) -> None:
    """任一步骤失败时不出束：束句柄必须走 abort 清理，束根不留任何目录。"""
    ir, sidecar = _contract_case(tmp_path)
    products = _bundle_pipeline_env(tmp_path, monkeypatch, ir, sidecar)

    import scripts.run_full_pipeline as pipeline
    seen = {"abort_called": False}
    real_abort = pipeline.ProductBundle.abort

    def spy_abort(self):
        seen["abort_called"] = True
        real_abort(self)

    monkeypatch.setattr(pipeline.ProductBundle, "abort", spy_abort)
    monkeypatch.setattr(
        pipeline, "step_a2_refine_pimir_ir",
        lambda *a, **k: (_ for _ in ()).throw(
            pipeline.StepFailed("精化步骤故意失败")))
    assert pipeline.main() == 1
    assert seen["abort_called"] is True
    # 失败不出束：束根下既没有生效目录也没有临时目录。
    assert list(products.glob("*")) == []


def test_skip_simulation_contract_failure_leaves_no_bundle(
        tmp_path, monkeypatch) -> None:
    """跳过仿真的覆盖校验必须在改名前：校验失败不得留下已生效的束。"""
    ir, sidecar = _contract_case(tmp_path, with_fingerprint=True)
    products = _bundle_pipeline_env(tmp_path, monkeypatch, ir, sidecar)

    import scripts.run_full_pipeline as pipeline
    monkeypatch.setattr(
        pipeline, "validate_sidecar_contract",
        lambda *a, **k: (_ for _ in ()).throw(
            pipeline.StepFailed("覆盖校验故意失败")))
    assert pipeline.main() == 1
    assert list(products.glob("*")) == []


def test_non_step_failure_leaves_no_bundle_and_reports_unified(
        tmp_path, monkeypatch, capsys) -> None:
    """非 StepFailed 异常（含 Ctrl-C 之外的任意 RuntimeError）同样：
    不留临时目录、返回非零、走统一的「失败:」输出而不是裸 traceback。"""
    ir, sidecar = _contract_case(tmp_path, with_fingerprint=True)
    products = _bundle_pipeline_env(tmp_path, monkeypatch, ir, sidecar)

    import scripts.run_full_pipeline as pipeline
    monkeypatch.setattr(
        pipeline, "step_a2_refine_pimir_ir",
        lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("模拟深层代码抛出的运行时错误")))
    assert pipeline.main() == 1
    # 失败清理覆盖全部退出路径：束根下既没有生效目录也没有临时目录。
    assert list(products.glob("*")) == []
    assert "失败" in capsys.readouterr().err


def test_duplicate_finalize_reports_unified_failure(
        tmp_path, monkeypatch, capsys) -> None:
    """同身份束已存在时 finalize 拒绝重编：走统一「失败:」输出，
    不留临时目录，既有束原样保留。"""
    ir, sidecar = _contract_case(tmp_path, with_fingerprint=True)
    products = _bundle_pipeline_env(tmp_path, monkeypatch, ir, sidecar)

    import scripts.run_full_pipeline as pipeline
    assert pipeline.main() == 0
    assert pipeline.main() == 1
    assert "失败" in capsys.readouterr().err
    # 只保留第一份束，重试没有留下临时目录或第二份束。
    assert len([p for p in products.iterdir() if p.is_dir()]) == 1
    assert list(products.glob(".tmp-*")) == []


def test_export_step_validates_the_bcd_phase(tmp_path, monkeypatch) -> None:
    """BCD 只产融合清单、吸收编号由 A2 回写，导出步骤必须按宽松阶段校验。"""
    import scripts.run_full_pipeline as pipeline

    genesim = tmp_path / "genesim"
    models = genesim / "models"
    models.mkdir(parents=True)
    ir, sidecar = _contract_case(tmp_path)
    (models / "m.ir").write_text(json.dumps(ir))
    (models / "m_tp2_pp2_placement.json").write_text(json.dumps(sidecar))
    monkeypatch.setattr(pipeline, "_run", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "genesim_models_dir", lambda: models)
    seen: dict = {}

    def stop(loaded_ir, loaded_sidecar, **kwargs):
        seen.update(kwargs)
        raise pipeline.StepFailed("验证阶段已记录")

    monkeypatch.setattr(pipeline, "validate_sidecar_contract", stop)
    arch = SimpleNamespace(
        artifact="m", required_roles=frozenset(), sim_config=None)
    with pytest.raises(pipeline.StepFailed, match="验证阶段已记录"):
        pipeline.step_bcd_export(
            2, 4, tmp_path / "logs", tmp_path / "model", arch)
    assert seen.get("require_absorbed_closure") is False


def test_skip_simulation_requires_the_capacity_contract(
        tmp_path, monkeypatch) -> None:
    """--skip-simulation 自己刚编完算子，缺自报或容量字段同样不能签发通过。"""
    ir, sidecar = _contract_case(tmp_path)
    sidecar.pop("requires_pimir")
    sidecar.pop("hw_budget")
    assert _skip_simulation_sidecar(tmp_path, ir, sidecar, monkeypatch) == 1


def test_export_step_requires_the_capacity_contract(
        tmp_path, monkeypatch) -> None:
    """BCD 导出步骤必须按严格上下文核对容量，不能只看是否自报。"""
    import scripts.run_full_pipeline as pipeline

    genesim = tmp_path / "genesim"
    models = genesim / "models"
    models.mkdir(parents=True)
    ir, sidecar = _contract_case(tmp_path)
    sidecar.pop("requires_pimir")
    sidecar.pop("hw_budget")
    (models / "m.ir").write_text(json.dumps(ir))
    (models / "m_tp2_pp2_placement.json").write_text(json.dumps(sidecar))
    monkeypatch.setattr(pipeline, "_run", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "genesim_models_dir", lambda: models)
    arch = SimpleNamespace(
        artifact="m", required_roles=frozenset(), sim_config=None)

    with pytest.raises(pipeline.StepFailed, match="hw_budget"):
        pipeline.step_bcd_export(
            2, 4, tmp_path / "logs", tmp_path / "model", arch)


def test_export_step_uses_the_full_contract(tmp_path, monkeypatch) -> None:
    """BCD 导出步骤同样走完整契约，缺 moe_config 时不能写出就放行。"""
    import scripts.run_full_pipeline as pipeline

    genesim = tmp_path / "genesim"
    models = genesim / "models"
    models.mkdir(parents=True)
    ir, sidecar = _contract_case(tmp_path)
    sidecar.pop("moe_config")
    (models / "m.ir").write_text(json.dumps(ir))
    (models / "m_tp2_pp2_placement.json").write_text(json.dumps(sidecar))
    monkeypatch.setattr(pipeline, "_run", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "genesim_models_dir", lambda: models)
    arch = SimpleNamespace(
        artifact="m", required_roles=frozenset(), sim_config=None)

    with pytest.raises(pipeline.StepFailed, match="moe_config"):
        pipeline.step_bcd_export(
            2, 4, tmp_path / "logs", tmp_path / "model", arch)


# ── round13/14 问题3：严格入口的配置与 IR/sidecar 是必需输入 ──────────


def _write_sim_config(
    path: Path, *, bundle: bool = True, bundle_dir: Path | None = None,
    require: bool = True,
) -> None:
    """按需省略束键或指向坏目录，覆盖「缺配置输入但显式严格」的绕过组合。"""
    text = 'model:\n  ir_path: ""\nscheduler:\n'
    if bundle:
        text += f'  product_bundle: "{bundle_dir}"\n'
    text += f'  require_compiler_pimir: {str(require).lower()}\n'
    path.write_text(text)


@pytest.mark.parametrize("entry", ["freshness", "sim_ir", "trace"])
@pytest.mark.parametrize("case", ["no_bundle_key", "broken_bundle_dir"])
def test_strict_entry_requires_config_and_artifacts(
        tmp_path: Path, entry: str, case: str) -> None:
    """严格模式下删配置键或删产物文件，三个复核入口都必须失败。"""
    from scripts.run_full_pipeline import StepFailed

    genesim, _ir, _sidecar, config = _strict_contract_genesim(tmp_path)
    if case == "no_bundle_key":
        _write_sim_config(config, bundle=False)
    else:
        _write_sim_config(
            config, bundle_dir=tmp_path / "not_a_bundle")
    with pytest.raises(StepFailed, match="产物束配置键|产物束没有清单"):
        _run_post_refine_entry(entry, genesim, config)


@pytest.mark.parametrize("entry", ["freshness", "sim_ir", "trace"])
def test_strict_entry_rejects_a_missing_config_file(
        tmp_path: Path, entry: str) -> None:
    """调用方明确给了配置、文件却不存在时不能按「无对象」放行。"""
    from scripts.run_full_pipeline import StepFailed

    genesim, _ir, _sidecar, config = _strict_contract_genesim(tmp_path)
    config.unlink()
    with pytest.raises(StepFailed, match="仿真配置不存在"):
        _run_post_refine_entry(entry, genesim, config)




def test_non_strict_entry_keeps_the_no_sidecar_legacy_path(
        tmp_path: Path) -> None:
    """配置与产物都明确非严格时，无 sidecar 的旧式用法继续放行。"""
    from scripts.run_full_pipeline import (
        verify_sidecar_freshness, verify_sim_ir_matches_sidecar,
        verify_trace_provenance)

    genesim, _ir, sidecar, config = _strict_contract_genesim(
        tmp_path, require=False)
    _write_sim_config(config, bundle=False, require=False)
    verify_sidecar_freshness(genesim, config)
    verify_sim_ir_matches_sidecar(genesim, config)
    verify_trace_provenance(genesim, config)


# ── round13/14 问题4：trace 必须绑定源 IR 与 sidecar 的编译签名 ──────


def test_trace_entry_accepts_hash_bound_shards(tmp_path: Path) -> None:
    """TP 分片回指同一源条目且签名哈希一致时放行。"""
    from scripts.run_full_pipeline import verify_trace_provenance

    genesim, _ir, sidecar, config = _strict_contract_genesim(tmp_path)
    digest = sidecar["operators"]["1"]["pimir_sha256"]
    _write_trace(
        genesim / "pim_traces", 101, "GEMM", "pimir", parent=1,
        pimir_sha256=digest, num_instructions=3)
    verify_trace_provenance(genesim, config)


def _replace_trace(
    genesim: Path, op_id: int, op_type: str, **kwargs) -> None:
    traces = genesim / "pim_traces"
    for path in traces.glob(f"op_{op_id}_*.pim_trace"):
        path.unlink()
    _write_trace(traces, op_id, op_type, "pimir", **kwargs)


@pytest.mark.parametrize("case,match", [
    ("wrong_hash", "编译签名哈希"),
    ("missing_hash", "缺 compile_signature.pimir_sha256"),
    ("wrong_type", "类型"),
    ("wrong_parent", "不在源 IR"),
    ("wrong_expert", "expert_id"),
])
def test_trace_entry_rejects_unbound_pimir_traces(
        tmp_path: Path, case: str, match: str) -> None:
    """错哈希、缺哈希、错类型与错父编号都不能凭来源标签放行。"""
    from scripts.run_full_pipeline import StepFailed, verify_trace_provenance

    genesim, _ir, sidecar, config = _strict_contract_genesim(tmp_path)
    digest = sidecar["operators"]["1"]["pimir_sha256"]
    if case == "wrong_hash":
        _replace_trace(
            genesim, 1, "GEMM", pimir_sha256="0" * 64, num_instructions=1)
    elif case == "missing_hash":
        _replace_trace(genesim, 1, "GEMM", num_instructions=1)
    elif case == "wrong_type":
        _replace_trace(
            genesim, 1, "SILU", pimir_sha256=digest, num_instructions=1)
    elif case == "wrong_expert":
        digest3 = sidecar["operators"]["3"]["pimir_sha256"]
        _replace_trace(
            genesim, 3, "SILU", pimir_sha256=digest3, num_instructions=1,
            expert_id=1)
    else:
        _replace_trace(
            genesim, 101, "GEMM", parent=99, pimir_sha256=digest,
            num_instructions=1)
    with pytest.raises(StepFailed, match=match):
        verify_trace_provenance(genesim, config)


def _absorbed_genesim(tmp_path: Path):
    """在契约夹具上把 SILU 节点标成合法吸收，返回 (genesim, config)。

    融合清单声明 gate_proj 折了 silu，主算子的 pimir 必须真的带
    `act_spec<silu>`；否则审计会按「融合状态没有实产证明」拒绝。
    """
    import hashlib

    genesim, ir, sidecar = _contract_genesim(tmp_path)
    sidecar["fused_activations"] = [{
        "layer": 0, "role": "gate_proj", "expert": 0, "activation": "silu",
    }]
    sidecar["absorbed_ops"] = [3]
    fused = genesim / "models" / "gate_fused.pimir.mlir"
    _write_gemm_pimir(fused, 64, 16, tile_n=16, activation="silu")
    sidecar["operators"]["2"]["pimir_path"] = str(fused)
    sidecar["operators"]["2"]["pimir_sha256"] = hashlib.sha256(
        fused.read_bytes()).hexdigest()
    (genesim / "models" / "sc.json").write_text(json.dumps(sidecar))
    traces = genesim / "pim_traces"
    traces.mkdir(exist_ok=True)
    for op_id, op_type in ((1, "GEMM"), (2, "GEMM"), (4, "GEMM")):
        entry = sidecar["operators"][str(op_id)]
        _write_trace(
            traces, op_id, op_type, "pimir",
            pimir_sha256=entry["pimir_sha256"], num_instructions=2)
    config = _contract_verify_config(tmp_path, ir, sidecar)
    text = config.read_text() + f'output:\n  pim_traces_dir: "{traces}"\n'
    config.write_text(text)
    return genesim, config


def test_trace_entry_accepts_a_proven_empty_absorbed_trace(
        tmp_path: Path) -> None:
    from scripts.run_full_pipeline import verify_trace_provenance

    genesim, config = _absorbed_genesim(tmp_path)
    _write_trace(
        genesim / "pim_traces", 3, "SILU", "absorbed", num_instructions=0)
    verify_trace_provenance(genesim, config)


def test_trace_entry_rejects_a_non_empty_absorbed_trace(
        tmp_path: Path) -> None:
    """absorbed 只接受零指令 trace；有指令就不是被折进主算子的空占位。"""
    from scripts.run_full_pipeline import StepFailed, verify_trace_provenance

    genesim, config = _absorbed_genesim(tmp_path)
    _write_trace(
        genesim / "pim_traces", 3, "SILU", "absorbed", num_instructions=1)
    with pytest.raises(StepFailed, match="不是空 trace"):
        verify_trace_provenance(genesim, config)


def test_trace_entry_rejects_an_absorbed_id_outside_the_sidecar(
        tmp_path: Path) -> None:
    """标成 absorbed 但 sidecar 没有吸收编号，同样不能免掉 pimir 覆盖。"""
    from scripts.run_full_pipeline import StepFailed, verify_trace_provenance

    genesim, config = _absorbed_genesim(tmp_path)
    sidecar = json.loads((genesim / "models" / "sc.json").read_text())
    sidecar["absorbed_ops"] = []
    sidecar["fused_activations"] = []
    # 清单撤掉后主算子也不能再带融合激活：pimir 与清单必须双向一致，
    # 否则先被 A 路激活核对拒绝，测不到本条要查的吸收编号。
    import hashlib

    plain = genesim / "models" / "gate.pimir.mlir"
    _write_gemm_pimir(plain, 64, 16, tile_n=16)
    sidecar["operators"]["2"]["pimir_path"] = str(plain)
    sidecar["operators"]["2"]["pimir_sha256"] = hashlib.sha256(
        plain.read_bytes()).hexdigest()
    (genesim / "models" / "sc.json").write_text(json.dumps(sidecar))
    # trace 的编译签名也要换成新 pimir 的哈希，先让覆盖与 lineage 都成立。
    _write_trace(
        genesim / "pim_traces", 2, "GEMM", "pimir",
        pimir_sha256=sidecar["operators"]["2"]["pimir_sha256"],
        num_instructions=2)
    _write_trace(
        genesim / "pim_traces", 3, "SILU", "absorbed", num_instructions=0)
    # 变异后的 sidecar 重建束配置，复核读到的才是本次产物。
    ir = json.loads((genesim / "models" / "sim.ir").read_text())
    config = _contract_verify_config(tmp_path, ir, sidecar)
    text = config.read_text() + (
        f'output:\n  pim_traces_dir: "{genesim / "pim_traces"}"\n')
    config.write_text(text)
    with pytest.raises(StepFailed, match="没有吸收编号|没有 pimir 来源"):
        verify_trace_provenance(genesim, config)


# ── round15 问题1：严格入口必须核对 pimir 产物的可读性与哈希 ──────────


def _break_pimir_artifact(genesim: Path, sidecar: dict, case: str) -> None:
    """按 case 破坏一个非豁免算子的 pimir 产物身份并写回 sidecar。"""
    entry = sidecar["operators"]["1"]
    pimir = Path(entry["pimir_path"])
    if case == "missing_key":
        entry.pop("pimir_path")
    elif case == "missing_file":
        entry["pimir_path"] = str(pimir.parent / "gone.pimir.mlir")
    elif case == "unreadable_file":
        broken = pimir.parent / "broken.pimir.mlir"
        broken.mkdir()
        entry["pimir_path"] = str(broken)
    elif case == "missing_hash":
        entry.pop("pimir_sha256")
    else:
        pimir.write_text("module { /* 内容被换过 */ }\n")
    (genesim / "models" / "sc.json").write_text(json.dumps(sidecar))


@pytest.mark.parametrize("entry", ["freshness", "sim_ir", "trace"])
@pytest.mark.parametrize("case", [
    "missing_key", "missing_file", "unreadable_file", "missing_hash",
    "stale_hash"])
def test_strict_entry_requires_a_valid_pimir_artifact(
        tmp_path: Path, entry: str, case: str) -> None:
    """产物校验不是可选参数：缺项/不可读/缺哈希/错哈希都不能放行。"""
    from scripts.run_full_pipeline import StepFailed

    genesim, _ir, sidecar, config = _strict_contract_genesim(tmp_path)
    _break_pimir_artifact(genesim, sidecar, case)
    config = _contract_verify_config(tmp_path, _ir, sidecar, require=True)
    with pytest.raises(
            StepFailed, match="pimir_path|pimir_sha256|读不到|哈希"):
        _run_post_refine_entry(entry, genesim, config)


@pytest.mark.parametrize("entry", ["freshness", "sim_ir", "trace"])
def test_sidecar_self_report_requires_a_valid_pimir_artifact(
        tmp_path: Path, entry: str) -> None:
    """配置非严格但 sidecar 自报严格时，pimir 产物同样是必需输入。"""
    from scripts.run_full_pipeline import StepFailed

    genesim, _ir, sidecar, config = _strict_contract_genesim(
        tmp_path, require=False)
    _break_pimir_artifact(genesim, sidecar, "missing_file")
    config = _contract_verify_config(tmp_path, _ir, sidecar, require=False)
    with pytest.raises(StepFailed, match="读不到|pimir_path"):
        _run_post_refine_entry(entry, genesim, config)


# ── round15 问题2：trace 验收的配置是必需输入 ───────────────────────


def test_trace_entry_requires_a_configuration(tmp_path: Path) -> None:
    """无配置只能做来源白名单，不能签发覆盖与 lineage 验收。"""
    from scripts.run_full_pipeline import StepFailed, verify_trace_provenance

    genesim, config = _trace_provenance_setup(tmp_path)
    _write_trace(genesim / "pim_traces", 1, "GEMM", "pimir",
                 pimir_sha256="0" * 64)
    _write_trace(genesim / "pim_traces", 2, "ROPE", "pimir",
                 pimir_sha256="0" * 64)
    with pytest.raises(StepFailed, match="配置"):
        verify_trace_provenance(genesim)
    verify_trace_provenance(genesim, config)


# ── round15 问题3：E 阶段的请求分布输入由主链生成 ───────────────────


def test_prepare_simulation_config_generates_a_missing_trace(
        tmp_path: Path) -> None:
    """干净检出没有 traces/ 时，E 阶段在本次运行目录生成请求分布输入。"""
    import yaml

    from scripts.run_full_pipeline import prepare_simulation_config

    source = tmp_path / "sim.yaml"
    source.write_text(
        'trace:\n  path: "traces/round15-missing.trace"\n'
        '  num_requests: 2\n')
    out = prepare_simulation_config(
        source, tmp_path / "logs", genesim=genesim_root())
    loaded = yaml.safe_load(out.read_text())
    generated = Path(loaded["trace"]["path"])
    assert generated.is_absolute() and generated.is_file()
    assert generated.read_bytes()[:4] == b"GSTR"


def test_prepare_simulation_config_keeps_an_existing_trace(
        tmp_path: Path) -> None:
    """配置指向的 trace 已存在时原样使用，不重新生成。"""
    import yaml

    from scripts.run_full_pipeline import prepare_simulation_config

    genesim = tmp_path / "genesim"
    (genesim / "traces").mkdir(parents=True)
    trace = genesim / "traces" / "req.trace"
    trace.write_bytes(b"sentinel")
    source = tmp_path / "sim.yaml"
    source.write_text('trace:\n  path: "traces/req.trace"\n')
    out = prepare_simulation_config(
        source, tmp_path / "logs", genesim=genesim)
    loaded = yaml.safe_load(out.read_text())
    assert loaded["trace"]["path"] == "traces/req.trace"
    assert trace.read_bytes() == b"sentinel"


def _qwen3_moe_hf_config() -> dict:
    """4 层真实权重切片的 MoE 身份字段（其余字段与本用例无关）。"""
    return {
        "model_type": "qwen3_moe",
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 768,
    }


def test_moe_identity_rejects_a_top_k_that_disagrees_with_the_config() -> None:
    """top-k 不进入权重字节，A 段必须拿 config 派生值逐字段核对。

    只比较 IR 与 sidecar 自洽时，把 top_k 写成 7 的 IR 能一路通过 A/BCD/E，
    exact 行占比与 MOE_ROUTE 成本随之失真。
    """
    from scripts.run_full_pipeline import StepFailed, _validate_moe_identity

    declared = {"num_experts": 128, "top_k": 7, "intermediate_size": 768}
    with pytest.raises(StepFailed, match="top_k.*7.*8"):
        _validate_moe_identity(
            declared, _qwen3_moe_hf_config(), stage="图骨架")

    # 真实 30B 的四元组正例：128 专家 top-8、专家宽 768。
    _validate_moe_identity(
        {"num_experts": 128, "top_k": 8, "intermediate_size": 768},
        _qwen3_moe_hf_config(), stage="图骨架")


def test_moe_identity_rejects_a_wrong_expert_width() -> None:
    """专家宽度同属身份字段；写错时也要在 A 段失败，不能只看参数总量。"""
    from scripts.run_full_pipeline import StepFailed, _validate_moe_identity

    with pytest.raises(StepFailed, match="intermediate_size"):
        _validate_moe_identity(
            {"num_experts": 128, "top_k": 8, "intermediate_size": 1024},
            _qwen3_moe_hf_config(), stage="图骨架")


def test_dense_config_rejects_moe_scalars_and_accepts_an_empty_identity() -> None:
    """非 MoE 配置不得携带 MoE 标量；全零身份按稠密模型放行。"""
    from scripts.run_full_pipeline import StepFailed, _validate_moe_identity

    dense = {"model_type": "qwen3", "hidden_size": 64}
    _validate_moe_identity(
        {"num_experts": 0, "top_k": 0, "intermediate_size": 0},
        dense, stage="图骨架")
    with pytest.raises(StepFailed, match="不是 MoE"):
        _validate_moe_identity(
            {"num_experts": 0, "top_k": 8, "intermediate_size": 0},
            dense, stage="图骨架")


def _bpath_unit_record(**overrides) -> dict:
    """一条 B 路 pimir trace 的元数据记录（1 token × 本地宽 192）。"""
    record = {
        "op_id": 100,
        "op_type": "VECTOR_MUL",
        "parent_op_id": 2,
        "trace_source": "pimir",
        "compile_signature": {"pimir_sha256": "abc123"},
        "pimir": {"tokens": 1, "phase_count": 1,
                  "total_in_bytes": 768, "total_out_bytes": 384},
        "input_shapes": [["Tq", 192], ["Tq", 192]],
        "output_shapes": [["Tq", 192]],
    }
    record.update(overrides)
    return record


def _bpath_unit_sidecar(**overrides) -> dict:
    """与 `_bpath_unit_record` 对应的源 IR 与 sidecar 条目。"""
    entry = {
        "op_type": "VECTOR_MUL",
        "device_hint": "pim",
        "shards": [],
        "pimir_path": "/x/op.pimir.mlir",
        "pimir_sha256": "abc123",
        "trace_tokens": 1,
        "local_input_shapes": [["Tq", 192], ["Tq", 192]],
        "local_output_shapes": [["Tq", 192]],
    }
    entry.update(overrides)
    return {
        "operators": {"2": entry},
        "absorbed_ops": [],
    }


def _bpath_unit_ir() -> dict:
    return {"operators": [{
        "op_id": 2, "op_type": "VECTOR_MUL", "expert_id": -1,
        "input_shapes": [["Tq", 768], ["Tq", 768]],
        "output_shapes": [["Tq", 768]],
    }]}


def test_trace_lineage_accepts_a_matching_bpath_unit() -> None:
    """trace 的 token 数、本地形状与字节都与 sidecar 单位一致时放行。"""
    from scripts.run_full_pipeline import _trace_source_lineage

    problems = _trace_source_lineage(
        [_bpath_unit_record()], _bpath_unit_ir(), _bpath_unit_sidecar(),
        strict=True)
    assert problems == [], problems


def test_trace_lineage_rejects_a_wide_token_bpath_trace() -> None:
    """trace 里 baked 了 128 个 token 时 token 会被重复计算，必须拒绝。"""
    from scripts.run_full_pipeline import _trace_source_lineage

    record = _bpath_unit_record(
        pimir={"tokens": 128, "phase_count": 1,
               "total_in_bytes": 98304, "total_out_bytes": 49152})
    problems = _trace_source_lineage(
        [record], _bpath_unit_ir(), _bpath_unit_sidecar(), strict=True)
    assert any("tokens" in problem for problem in problems), problems


def test_trace_lineage_rejects_a_global_width_bpath_trace() -> None:
    """trace 按全局 768 宽编、sidecar 单位是本地 192 宽时必须拒绝。"""
    from scripts.run_full_pipeline import _trace_source_lineage

    record = _bpath_unit_record(
        input_shapes=[["Tq", 768], ["Tq", 768]],
        output_shapes=[["Tq", 768]])
    problems = _trace_source_lineage(
        [record], _bpath_unit_ir(), _bpath_unit_sidecar(), strict=True)
    assert any("末维" in problem for problem in problems), problems


def test_trace_lineage_rejects_bpath_bytes_that_ignore_the_token_unit() -> None:
    """单相逐元素 trace 的输出字节必须等于声明形状 × token 数。"""
    from scripts.run_full_pipeline import _trace_source_lineage

    record = _bpath_unit_record(
        pimir={"tokens": 1, "phase_count": 1,
               "total_in_bytes": 768, "total_out_bytes": 196608})
    problems = _trace_source_lineage(
        [record], _bpath_unit_ir(), _bpath_unit_sidecar(), strict=True)
    assert any("字节" in problem for problem in problems), problems


def test_trace_lineage_requires_the_unit_fields_in_strict_mode() -> None:
    """严格产物必须回传 trace_tokens 与本地形状，缺了就没有可核对的不变式。"""
    from scripts.run_full_pipeline import _trace_source_lineage

    sidecar = _bpath_unit_sidecar()
    for key in ("trace_tokens", "local_input_shapes", "local_output_shapes"):
        sidecar["operators"]["2"].pop(key)
    problems = _trace_source_lineage(
        [_bpath_unit_record()], _bpath_unit_ir(), sidecar, strict=True)
    assert any("trace_tokens" in problem or "local_" in problem
               for problem in problems), problems
    # 非严格旧产物没有这些字段时不另报错，保持旧式兼容。
    assert _trace_source_lineage(
        [_bpath_unit_record()], _bpath_unit_ir(), sidecar, strict=False) == []


def test_trace_lineage_checks_split_as_a_pure_view() -> None:
    """SPLIT 的 IR 输出形状是代表切片；字节按读写相等核对，不能少算头数。"""
    from scripts.run_full_pipeline import _trace_source_lineage

    ir = {"operators": [{
        "op_id": 2, "op_type": "SPLIT", "expert_id": -1,
        "input_shapes": [[32, "Tq", 128]], "output_shapes": [["Tq", 128]],
    }]}
    entry = {
        "op_type": "SPLIT", "device_hint": "pim", "shards": [],
        "pimir_path": "/x/op.pimir.mlir", "pimir_sha256": "abc123",
        "trace_tokens": 1,
        "local_input_shapes": [[32, "Tq", 128]],
        "local_output_shapes": [["Tq", 128]],
    }
    sidecar = {"operators": {"2": entry}, "absorbed_ops": []}
    record = {
        "op_id": 100, "op_type": "SPLIT", "parent_op_id": 2,
        "trace_source": "pimir",
        "compile_signature": {"pimir_sha256": "abc123"},
        "pimir": {"tokens": 1, "phase_count": 1,
                  "total_in_bytes": 8192, "total_out_bytes": 8192},
        "input_shapes": [[32, "Tq", 128]],
        "output_shapes": [["Tq", 128]],
    }
    assert _trace_source_lineage(
        [record], ir, sidecar, strict=True) == []
    broken = dict(record, pimir={
        "tokens": 1, "phase_count": 1,
        "total_in_bytes": 8192, "total_out_bytes": 256,
    })
    problems = _trace_source_lineage([broken], ir, sidecar, strict=True)
    assert any("SPLIT" in problem for problem in problems), problems


_FOUR_NODE_UNIT_CASES = {
    # 算子类型: (IR 输入形状, IR 输出形状, 单位输入, 单位输出, 单相字节)
    "MASK": (
        [["Tq", "Tp+Tq"]], [["Tq", "Tp+Tq"]],
        [["Tq", "Tp+Tq"]], [["Tq", "Tp+Tq"]], 256),
    "SOFTMAX": (
        [["Tq", "Tp+Tq"]], [["Tq", "Tp+Tq"]],
        [["Tq", "Tp+Tq"]], [["Tq", "Tp+Tq"]], 256),
    "GEMV_SCORE": (
        [["Tq", 128], ["Tp+Tq", 128]], [["Tq", "Tp+Tq"]],
        [["Tq", 128], ["Tp+Tq", 128]], [["Tq", "Tp+Tq"]], None),
    "GEMV_CONTEXT": (
        [["Tq", "Tp+Tq"], ["Tp+Tq", 128]], [["Tq", 128]],
        [["Tq", "Tp+Tq"], ["Tp+Tq", 128]], [["Tq", 128]], None),
}


def _four_node_case(op_type: str):
    inputs, outputs, unit_in, unit_out, total_bytes = (
        _FOUR_NODE_UNIT_CASES[op_type])
    ir = {"operators": [{
        "op_id": 2, "op_type": op_type, "expert_id": -1,
        "input_shapes": inputs, "output_shapes": outputs,
    }]}
    entry = {
        "op_type": op_type, "device_hint": "pim", "shards": [],
        "pimir_path": "/x/op.pimir.mlir", "pimir_sha256": "abc123",
        "trace_tokens": 1,
        "local_input_shapes": unit_in,
        "local_output_shapes": unit_out,
    }
    pimir = {"tokens": 1, "phase_count": 1,
             "has_block_loop": True, "loop_unit_tokens": 128}
    if total_bytes is not None:
        pimir.update(total_in_bytes=total_bytes, total_out_bytes=total_bytes)
    record = {
        "op_id": 100, "op_type": op_type, "parent_op_id": 2,
        "trace_source": "pimir",
        "compile_signature": {"pimir_sha256": "abc123"},
        "pimir": pimir, "input_shapes": inputs, "output_shapes": outputs,
    }
    return ir, {"operators": {"2": entry}, "absorbed_ops": []}, record


@pytest.mark.parametrize("op_type", sorted(_FOUR_NODE_UNIT_CASES))
def test_trace_lineage_accepts_four_node_attention_units(op_type: str) -> None:
    """四节点注意力的历史维保留符号后，prefill/decode 的合法 trace 都放行。"""
    from scripts.run_full_pipeline import _trace_source_lineage

    ir, sidecar, record = _four_node_case(op_type)
    assert _trace_source_lineage(
        [record], ir, sidecar, strict=True) == []


def test_trace_lineage_rejects_a_history_dim_folded_into_a_placeholder() -> None:
    """把 Tp+Tq 固化成 128 会丢掉历史维角色，严格产物必须拒绝。"""
    from scripts.run_full_pipeline import _trace_source_lineage

    ir, sidecar, record = _four_node_case("MASK")
    sidecar["operators"]["2"]["local_input_shapes"] = [[1, 128]]
    problems = _trace_source_lineage(
        [record], ir, sidecar, strict=True)
    assert any("符号维" in problem for problem in problems), problems


def test_trace_lineage_rejects_a_wrong_feature_width_in_four_node_units(
) -> None:
    """历史维跳过比较，但 GEMV_CONTEXT 的 head_dim 仍必须与单位一致。"""
    from scripts.run_full_pipeline import _trace_source_lineage

    ir, sidecar, record = _four_node_case("GEMV_CONTEXT")
    sidecar["operators"]["2"]["local_input_shapes"][1] = ["Tp+Tq", 64]
    problems = _trace_source_lineage(
        [record], ir, sidecar, strict=True)
    assert any("末维" in problem for problem in problems), problems


# ── round17 问题3：B 路单位必须进共享严格验证器 ─────────────────────


@pytest.mark.parametrize("entry", ["freshness", "sim_ir", "trace"])
@pytest.mark.parametrize("case", ["missing", "half"])
def test_strict_entries_require_a_complete_bpath_unit(
        tmp_path: Path, entry: str, case: str) -> None:
    """缺单位/半缺单位在 freshness、仿真 IR 与 trace 入口都必须失败。

    单位是 trace 与运行期形状同源的唯一证据；只挂在 trace 入口会让前两者
    签发一份 GeneSim 严格入口必然拒绝的产物。
    """
    from scripts.run_full_pipeline import StepFailed

    genesim, _ir, sidecar, config = _strict_contract_genesim(tmp_path)
    unit = sidecar["operators"]["3"]
    keys = (("trace_tokens", "local_input_shapes", "local_output_shapes")
            if case == "missing" else ("local_output_shapes",))
    for key in keys:
        unit.pop(key)
    config = _contract_verify_config(tmp_path, _ir, sidecar, require=True)
    with pytest.raises(StepFailed, match="编译单位|trace_tokens"):
        _run_post_refine_entry(entry, genesim, config)


@pytest.mark.parametrize("entry", ["freshness", "sim_ir"])
def test_strict_entries_reject_units_that_drop_symbolic_dims(
        tmp_path: Path, entry: str) -> None:
    """sidecar 单位把 IR 的 Tq 固化成 1 时同样不能签发。"""
    from scripts.run_full_pipeline import StepFailed

    genesim, ir, sidecar, config = _strict_contract_genesim(tmp_path)
    ir["operators"][3]["input_shapes"] = [["Tq", 16]]
    ir["operators"][3]["output_shapes"] = [["Tq", 16]]
    (genesim / "models" / "sim.ir").write_text(json.dumps(ir))
    sidecar["operators"]["3"]["local_input_shapes"] = [[1, 16]]
    sidecar["operators"]["3"]["local_output_shapes"] = [[1, 16]]
    config = _contract_verify_config(tmp_path, ir, sidecar, require=True)
    with pytest.raises(StepFailed, match="符号维|编译单位"):
        _run_post_refine_entry(entry, genesim, config)


def test_skip_simulation_requires_a_complete_bpath_unit(
        tmp_path, monkeypatch) -> None:
    """--skip-simulation 自己刚产出的 sidecar 缺单位时不能签发通过。"""
    ir, sidecar = _contract_case(tmp_path)
    for key in ("trace_tokens", "local_input_shapes", "local_output_shapes"):
        sidecar["operators"]["3"].pop(key)
    assert _skip_simulation_sidecar(tmp_path, ir, sidecar, monkeypatch) == 1


# ── round18 问题1：A/B 路分类必须取自源 IR ──────────────────────────


@pytest.mark.parametrize("entry", ["freshness", "sim_ir", "trace"])
def test_bpath_entry_with_a_fake_shard_is_rejected(
        tmp_path: Path, entry: str) -> None:
    """给 B 路条目塞一个假 shard 不能跳过编译单位核对。"""
    from scripts.run_full_pipeline import StepFailed

    genesim, _ir, sidecar, config = _strict_contract_genesim(tmp_path)
    unit = sidecar["operators"]["3"]
    unit["shards"] = [{"dpu_id": 0, "local_in_features": 16,
                       "local_out_features": 16}]
    for key in ("trace_tokens", "local_input_shapes", "local_output_shapes"):
        unit.pop(key)
    config = _contract_verify_config(tmp_path, _ir, sidecar, require=True)
    with pytest.raises(StepFailed, match="非 GEMM 却带分片|编译单位"):
        _run_post_refine_entry(entry, genesim, config)


@pytest.mark.parametrize("entry", ["freshness", "sim_ir", "trace"])
def test_device_gemm_without_shards_is_rejected(
        tmp_path: Path, entry: str) -> None:
    """设备 GEMM 的分片被置空时不能按算子级条目放行。"""
    from scripts.run_full_pipeline import StepFailed

    genesim, _ir, sidecar, config = _strict_contract_genesim(tmp_path)
    sidecar["operators"]["2"].pop("shards")
    config = _contract_verify_config(tmp_path, _ir, sidecar, require=True)
    with pytest.raises(StepFailed, match="GEMM 却没有分片"):
        _run_post_refine_entry(entry, genesim, config)


def test_skip_simulation_rejects_a_fake_shard_on_a_bpath_entry(
        tmp_path, monkeypatch) -> None:
    """--skip-simulation 同样按源 IR 分类，假分片不能绕过单位核对。"""
    ir, sidecar = _contract_case(tmp_path)
    unit = sidecar["operators"]["3"]
    unit["shards"] = [{"dpu_id": 0, "local_in_features": 16,
                       "local_out_features": 16}]
    for key in ("trace_tokens", "local_input_shapes", "local_output_shapes"):
        unit.pop(key)
    assert _skip_simulation_sidecar(tmp_path, ir, sidecar, monkeypatch) == 1


# ── round18 问题2：sidecar 单位必须与 pimir 实产绑定 ────────────────


@pytest.mark.parametrize("entry", ["freshness", "sim_ir"])
def test_unit_tokens_must_match_the_pimir(
        tmp_path: Path, entry: str) -> None:
    """op3 的 trace_tokens 改成 128、pimir 仍为 1 时必须拒绝。"""
    from scripts.run_full_pipeline import StepFailed

    genesim, _ir, sidecar, config = _strict_contract_genesim(tmp_path)
    sidecar["operators"]["3"]["trace_tokens"] = 128
    config = _contract_verify_config(tmp_path, _ir, sidecar, require=True)
    with pytest.raises(StepFailed, match="traceTokens|编译单位"):
        _run_post_refine_entry(entry, genesim, config)


@pytest.mark.parametrize("entry", ["freshness", "sim_ir"])
def test_unit_feature_width_must_match_the_pimir(
        tmp_path: Path, entry: str) -> None:
    """B 路本地宽改成 32、pimir 仍为 16 时必须拒绝。"""
    from scripts.run_full_pipeline import StepFailed

    genesim, _ir, sidecar, config = _strict_contract_genesim(tmp_path)
    sidecar["operators"]["3"]["local_input_shapes"] = [["Tq", 32]]
    sidecar["operators"]["3"]["local_output_shapes"] = [["Tq", 32]]
    config = _contract_verify_config(tmp_path, _ir, sidecar, require=True)
    with pytest.raises(StepFailed, match="末维|编译单位"):
        _run_post_refine_entry(entry, genesim, config)


@pytest.mark.parametrize("entry", ["freshness", "sim_ir"])
def test_unit_must_match_the_pimir_actually_referenced(
        tmp_path: Path, entry: str) -> None:
    """把 pimir_path 指向一份旧的 128-token 产物同样不能放行。"""
    import hashlib

    from scripts.run_full_pipeline import StepFailed

    genesim, _ir, sidecar, config = _strict_contract_genesim(tmp_path)
    old = tmp_path / "old-128.pimir.mlir"
    old.write_text(
        "module {\n"
        "  tt.func @op(%arg0: tensor<128x16xf16>) "
        "attributes {pim.traceTokens = 128 : i64} {\n"
        "    %0 = pim.lut %arg0 : tensor<128x16xf16> -> tensor<128x16xf16>\n"
        "    tt.return\n"
        "  }\n"
        "}\n")
    sidecar["operators"]["3"]["pimir_path"] = str(old)
    sidecar["operators"]["3"]["pimir_sha256"] = hashlib.sha256(
        old.read_bytes()).hexdigest()
    config = _contract_verify_config(tmp_path, _ir, sidecar, require=True)
    with pytest.raises(StepFailed, match="traceTokens|编译单位"):
        _run_post_refine_entry(entry, genesim, config)


@pytest.mark.parametrize("entry", ["freshness", "sim_ir"])
def test_pimir_without_trace_tokens_is_rejected(
        tmp_path: Path, entry: str) -> None:
    """严格产物的 pimir 没写 traceTokens 时不能靠形状自证。"""
    import hashlib

    from scripts.run_full_pipeline import StepFailed

    genesim, _ir, sidecar, config = _strict_contract_genesim(tmp_path)
    old = tmp_path / "no-tokens.pimir.mlir"
    old.write_text(
        "module {\n"
        "  tt.func @op(%arg0: tensor<1x16xf16>) {\n"
        "    %0 = pim.lut %arg0 : tensor<1x16xf16> -> tensor<1x16xf16>\n"
        "    tt.return\n"
        "  }\n"
        "}\n")
    sidecar["operators"]["3"]["pimir_path"] = str(old)
    sidecar["operators"]["3"]["pimir_sha256"] = hashlib.sha256(
        old.read_bytes()).hexdigest()
    config = _contract_verify_config(tmp_path, _ir, sidecar, require=True)
    with pytest.raises(StepFailed, match="traceTokens|编译单位"):
        _run_post_refine_entry(entry, genesim, config)


# ── round17 问题4：独立仿真入口的共享产物必须与编译默认一致 ─────────



def _point_gemms_at(sidecar: dict, pimir: Path) -> None:
    """把全部 GEMM 条目改指到同一份 pimir，并同步哈希（代价伪造探针）。"""
    import hashlib

    digest = hashlib.sha256(pimir.read_bytes()).hexdigest()
    for entry in sidecar["operators"].values():
        if entry.get("op_type") == "GEMM":
            entry["pimir_path"] = str(pimir)
            entry["pimir_sha256"] = digest


def test_audit_rejects_gemms_pointing_at_a_bpath_pimir(tmp_path: Path) -> None:
    """A 路 GEMM 指向 B 路逐元素产物时必须失败：否则 trace 代价可任意改写。"""
    from scripts.run_full_pipeline import StepFailed, validate_sidecar_contract

    ir, sidecar = _contract_case(tmp_path)
    bpath = Path(sidecar["operators"]["3"]["pimir_path"])
    _point_gemms_at(sidecar, bpath)
    with pytest.raises(StepFailed, match="分块 GEMM|A 路"):
        validate_sidecar_contract(ir, sidecar)


def test_audit_rejects_a_gemm_pimir_from_another_shard_width(
        tmp_path: Path) -> None:
    """GEMM 的 pimir 必须按该分片的本地宽度编：换一份别的宽度就失败。"""
    from scripts.run_full_pipeline import StepFailed, validate_sidecar_contract

    import hashlib

    ir, sidecar = _contract_case(tmp_path)
    other = tmp_path / "gate_other_width.pimir.mlir"
    _write_gemm_pimir(other, 64, 8, tile_n=8)
    sidecar["operators"]["2"]["pimir_path"] = str(other)
    sidecar["operators"]["2"]["pimir_sha256"] = hashlib.sha256(
        other.read_bytes()).hexdigest()
    with pytest.raises(StepFailed, match="tile-n|分块 GEMM|循环|N="):
        validate_sidecar_contract(ir, sidecar)


def test_audit_rejects_a_device_gemm_without_kernel_tile_n(
        tmp_path: Path) -> None:
    """删掉 kernel_tile_n 会让 GeneSim 退回 conf 的常量分块，必须拒绝。"""
    from scripts.run_full_pipeline import StepFailed, validate_sidecar_contract

    ir, sidecar = _contract_case(tmp_path)
    for entry in sidecar["operators"].values():
        if entry.get("op_type") == "GEMM":
            entry.pop("kernel_tile_n")
    with pytest.raises(StepFailed, match="kernel_tile_n"):
        validate_sidecar_contract(ir, sidecar)


def test_audit_rejects_a_fused_gemm_without_act_spec(tmp_path: Path) -> None:
    """融合清单声明折了激活，pimir 实产必须带同名 act_spec。"""
    from scripts.run_full_pipeline import StepFailed, validate_sidecar_contract

    ir, sidecar = _contract_case(tmp_path)
    sidecar["fused_activations"] = [{
        "layer": 0, "role": "gate_proj", "expert": 0, "activation": "silu",
    }]
    with pytest.raises(StepFailed, match="激活|act_spec"):
        validate_sidecar_contract(ir, sidecar, require_absorbed_closure=False)


def test_audit_rejects_a_host_gemm_claim_without_source_ir_evidence(
        tmp_path: Path) -> None:
    """条目自称 host 不能免掉 A 路检查：源 IR/豁免/host_gemms 缺一即失败。"""
    from scripts.run_full_pipeline import StepFailed, validate_sidecar_contract

    ir, sidecar = _contract_case(tmp_path)
    # 用非专家 GEMM（router）：专家 GEMM 先被身份核对拒绝，测不到 host 规则。
    entry = sidecar["operators"]["1"]
    entry["device_hint"] = "cpu"
    entry.pop("shards")
    entry.pop("kernel_tile_n")
    entry.pop("semantic_role")
    with pytest.raises(StepFailed, match="host|设备 GEMM 却没有分片"):
        validate_sidecar_contract(ir, sidecar)


@pytest.mark.parametrize("entry", ["freshness", "sim_ir", "trace"])
def test_strict_entries_reject_a_host_gemm_claim(
        tmp_path: Path, entry: str) -> None:
    """五入口共享同一判定：lm_head 式的 host 自报在三个后置入口都失败。"""
    from scripts.run_full_pipeline import StepFailed

    genesim, _ir, sidecar, config = _strict_contract_genesim(tmp_path)
    unit = sidecar["operators"]["1"]
    unit["device_hint"] = "cpu"
    unit.pop("shards")
    unit.pop("kernel_tile_n")
    unit.pop("semantic_role")
    config = _contract_verify_config(tmp_path, _ir, sidecar, require=True)
    with pytest.raises(StepFailed, match="host|设备 GEMM 却没有分片"):
        _run_post_refine_entry(entry, genesim, config)


def test_skip_simulation_rejects_a_host_gemm_claim(
        tmp_path, monkeypatch) -> None:
    """--skip-simulation 共用同一份 A 路与 host 证据规则。"""
    ir, sidecar = _contract_case(tmp_path)
    entry = sidecar["operators"]["1"]
    entry["device_hint"] = "cpu"
    entry.pop("shards")
    entry.pop("kernel_tile_n")
    entry.pop("semantic_role")
    assert _skip_simulation_sidecar(tmp_path, ir, sidecar, monkeypatch) == 1


@pytest.mark.parametrize("declared", ["VECTOR_ADD", "GELU"])
def test_audit_rejects_a_bpath_op_type_that_disagrees_with_the_source_ir(
        declared: str) -> None:
    """条目 op_type 必须等于源 IR 类型：SILU 改成别的类型不能签发。"""
    from scripts.run_full_pipeline import StepFailed, validate_sidecar_contract

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        ir, sidecar = _contract_case(Path(tmp))
        sidecar["operators"]["3"]["op_type"] = declared
        with pytest.raises(StepFailed, match="op_type|op3"):
            validate_sidecar_contract(ir, sidecar)


def test_audit_rejects_a_device_gemm_without_semantic_role(
        tmp_path: Path) -> None:
    """设备 GEMM 的投影身份必须回传并与源 IR 一致。"""
    from scripts.run_full_pipeline import StepFailed, validate_sidecar_contract

    ir, sidecar = _contract_case(tmp_path)
    sidecar["operators"]["1"].pop("semantic_role")
    with pytest.raises(StepFailed, match="semantic_role"):
        validate_sidecar_contract(ir, sidecar)


def test_audit_rejects_a_bpath_eltwise_kind_that_disagrees_with_the_ir(
        tmp_path: Path) -> None:
    """同形同字节的 add/mul 互换：pimir 实产的逐元素语义必须与 IR 类型对应。"""
    import hashlib

    from scripts.run_full_pipeline import StepFailed, validate_sidecar_contract

    pimir = tmp_path / "add.pimir.mlir"
    pimir.write_text(
        "module {\n"
        "  tt.func @op(%arg0: tensor<1x16xf16>, %arg1: tensor<1x16xf16>) "
        "attributes {pim.traceTokens = 1 : i64} {\n"
        "    %0 = pim.eltwise %arg0, %arg1 {kind = #pim.eltwise<add>} : "
        "tensor<1x16xf16>, tensor<1x16xf16> -> tensor<1x16xf16>\n"
        "    tt.return\n  }\n}\n")
    digest = hashlib.sha256(pimir.read_bytes()).hexdigest()
    ir = {"operators": [
        {"op_id": 0, "op_type": "MODEL_INPUT"},
        {"op_id": 1, "op_type": "VECTOR_MUL", "expert_id": -1,
         "input_shapes": [[1, 16], [1, 16]], "output_shapes": [[1, 16]]},
        {"op_id": 2, "op_type": "MODEL_OUTPUT"},
    ], "dependencies": [], "subgraphs": [[1]]}
    sidecar = {
        "requires_pimir": True,
        "operators": {"1": {
            "op_type": "VECTOR_MUL", "device_hint": "pim", "shards": [],
            "pimir_path": str(pimir), "pimir_sha256": digest,
            "trace_tokens": 1, "local_input_shapes": [[1, 16], [1, 16]],
            "local_output_shapes": [[1, 16]],
        }},
        "hw_budget": _capacity_sidecar()["hw_budget"],
    }
    with pytest.raises(StepFailed, match="eltwise|逐元素语义|mul"):
        validate_sidecar_contract(ir, sidecar)


def test_trace_lineage_checks_bytes_by_the_source_ir_op_type() -> None:
    """trace 字节判据由源 IR 类型选择，不用条目自报的 op_type。"""
    from scripts.run_full_pipeline import _trace_source_lineage

    ir = {"operators": [{
        "op_id": 2, "op_type": "VECTOR_MUL", "expert_id": -1,
        "input_shapes": [["Tq", 768], ["Tq", 768]],
        "output_shapes": [["Tq", 768]],
    }]}
    entry = {
        # 条目自称 SPLIT：若按它选判据，只查读写相等（768==768）就会放过。
        "op_type": "SPLIT", "device_hint": "pim", "shards": [],
        "pimir_path": "/x/op.pimir.mlir", "pimir_sha256": "abc123",
        "trace_tokens": 1,
        "local_input_shapes": [["Tq", 768], ["Tq", 768]],
        "local_output_shapes": [["Tq", 768]],
    }
    sidecar = {"operators": {"2": entry}, "absorbed_ops": []}
    record = {
        "op_id": 100, "op_type": "VECTOR_MUL", "parent_op_id": 2,
        "trace_source": "pimir",
        "compile_signature": {"pimir_sha256": "abc123"},
        "pimir": {"tokens": 1, "phase_count": 1,
                  "total_in_bytes": 768, "total_out_bytes": 768},
        "input_shapes": [["Tq", 768], ["Tq", 768]],
        "output_shapes": [["Tq", 768]],
    }
    problems = _trace_source_lineage([record], ir, sidecar, strict=True)
    assert any("字节" in problem for problem in problems), problems


@pytest.mark.parametrize("entry", ["freshness", "sim_ir", "trace"])
@pytest.mark.parametrize("case", ["bpath", "notile"])
def test_strict_entries_reject_an_invalid_apath_pimir(
        tmp_path: Path, entry: str, case: str) -> None:
    """A 路语义在 freshness、仿真 IR 与 trace 三个共享入口同判。

    A 路核对只有挂在共享验证器上，才能让导出、skip-simulation 与三个
    后置入口对同一份 sidecar 给出同一结论。
    """
    from scripts.run_full_pipeline import StepFailed

    genesim, _ir, sidecar, config = _strict_contract_genesim(tmp_path)
    if case == "bpath":
        _point_gemms_at(sidecar, Path(sidecar["operators"]["3"]["pimir_path"]))
    else:
        for op_entry in sidecar["operators"].values():
            if op_entry.get("op_type") == "GEMM":
                op_entry.pop("kernel_tile_n")
    config = _contract_verify_config(tmp_path, _ir, sidecar, require=True)
    with pytest.raises(StepFailed, match="A 路|分块 GEMM|kernel_tile_n"):
        _run_post_refine_entry(entry, genesim, config)


@pytest.mark.parametrize("case", ["bpath", "notile"])
def test_skip_simulation_rejects_an_invalid_apath_pimir(
        tmp_path, monkeypatch, case: str) -> None:
    """--skip-simulation 也走同一份 A 路规则。"""
    ir, sidecar = _contract_case(tmp_path)
    if case == "bpath":
        _point_gemms_at(sidecar, Path(sidecar["operators"]["3"]["pimir_path"]))
    else:
        for op_entry in sidecar["operators"].values():
            if op_entry.get("op_type") == "GEMM":
                op_entry.pop("kernel_tile_n")
    assert _skip_simulation_sidecar(tmp_path, ir, sidecar, monkeypatch) == 1


# ── round20 问题1：B 路 pimir 的顶层语义必须与算子类型对应 ──────────

# 每个设备算子按**真实编译实产**取一份语义样本：顶层原语与关键属性都和
# 其他类型不同，宽度统一用 16，确保判据落在语义而不是形状上。
_BPATH_SEMANTIC_PIMIRS = {
    "RMSNORM": """module {
  tt.func @op(%a: tensor<1x16xf16>, %w: tensor<16xf16>) attributes {pim.traceTokens = 1 : i64} {
    %0 = pim.normalize %a, %w {axis = 1 : i64, rmsNorm} : tensor<1x16xf16>, tensor<16xf16> -> tensor<1x16xf16>
    tt.return
  }
}
""",
    "SILU": """module {
  tt.func @op(%a: tensor<1x16xf16>) attributes {pim.traceTokens = 1 : i64} {
    %0 = pim.lut %a {kind = #pim.activation<silu>} : tensor<1x16xf16> -> tensor<1x16xf16>
    tt.return
  }
}
""",
    "GELU": """module {
  tt.func @op(%a: tensor<1x16xf16>) attributes {pim.traceTokens = 1 : i64} {
    %0 = pim.lut %a {kind = #pim.activation<gelu>} : tensor<1x16xf16> -> tensor<1x16xf16>
    tt.return
  }
}
""",
    "VECTOR_ADD": """module {
  tt.func @op(%a: tensor<1x16xf16>, %b: tensor<1x16xf16>) attributes {pim.traceTokens = 1 : i64} {
    %0 = pim.eltwise %a, %b {kind = #pim.eltwise<add>} : tensor<1x16xf16>, tensor<1x16xf16> -> tensor<1x16xf16>
    tt.return
  }
}
""",
    "VECTOR_MUL": """module {
  tt.func @op(%a: tensor<1x16xf16>, %b: tensor<1x16xf16>) attributes {pim.traceTokens = 1 : i64} {
    %0 = pim.eltwise %a, %b {kind = #pim.eltwise<mul>} : tensor<1x16xf16>, tensor<1x16xf16> -> tensor<1x16xf16>
    tt.return
  }
}
""",
    "PAGED_ATTN": """module {
  tt.func @op(%a: tensor<1x16xf16>, %c: !pim.memdesc<4096xf16, #pim.mram>) attributes {pim.traceTokens = 1 : i64} {
    %0 = pim.paged_attn %a, %c {scale = 0.1 : f64, slotElems = 2048 : i64, slotTokens = 16 : i64} : tensor<1x16xf16>, !pim.memdesc<4096xf16, #pim.mram> -> tensor<1x16xf16>
    tt.return
  }
}
""",
    "ROPE": """module {
  tt.func @op(%a: tensor<1x1x1x16xf16>, %b: tensor<1x1x1x16xf16>, %c: tensor<1x1x1x16xf16>) attributes {pim.traceTokens = 1 : i64} {
    %0 = pim.eltwise %a, %b {kind = #pim.eltwise<mul>} : tensor<1x1x1x16xf16>, tensor<1x1x1x16xf16> -> tensor<1x1x1x16xf16>
    %1 = pim.eltwise %a, %c {kind = #pim.eltwise<mul>, rotateHalf} : tensor<1x1x1x16xf16>, tensor<1x1x1x16xf16> -> tensor<1x1x1x16xf16>
    %2 = pim.eltwise %0, %1 {kind = #pim.eltwise<add>, sourceSubBlocks = ["Llama2Activation_Add_Cos", "Llama2Activation_Add_Sin"]} : tensor<1x1x1x16xf16>, tensor<1x1x1x16xf16> -> tensor<1x1x1x16xf16>
    tt.return
  }
}
""",
    "TRANSPOSE": """module {
  tt.func @op(%a: tensor<1x16xf16>) attributes {pim.traceTokens = 1 : i64} {
    %0 = pim.transpose %a {axes = array<i64: 1, 0>} : tensor<1x16xf16> -> tensor<16x1xf16>
    tt.return
  }
}
""",
    "SPLIT": """module {
  tt.func @op(%a: tensor<1x16xf16>) attributes {pim.traceTokens = 1 : i64} {
    %0 = pim.split_heads %a {axis = 1 : i64, numHeads = 1 : i64} : tensor<1x16xf16> -> tensor<1x16xf16>
    tt.return
  }
}
""",
    "CONCAT": """module {
  tt.func @op(%a: tensor<1x16xf16>, %b: tensor<1x16xf16>) attributes {pim.traceTokens = 1 : i64} {
    %0 = pim.concat %a, %b {axis = 1 : i64} : tensor<1x16xf16>, tensor<1x16xf16> -> tensor<1x32xf16>
    tt.return
  }
}
""",
    "RESHAPE": """module {
  tt.func @op(%a: tensor<1x16xf16>) attributes {pim.traceTokens = 1 : i64} {
    %0 = pim.reshape %a : tensor<1x16xf16> -> tensor<1x4x4xf16>
    tt.return
  }
}
""",
    "GATHER": """module {
  tt.func @op(%a: tensor<1x16xf16>, %i: tensor<1x1xi32>) attributes {pim.traceTokens = 1 : i64} {
    %0 = pim.gather %a, %i : tensor<1x16xf16>, tensor<1x1xi32> -> tensor<1x1x16xf16>
    tt.return
  }
}
""",
    "MEM_COPY": """module {
  tt.func @op(%a: tensor<1x16xi8>, %c: !pim.memdesc<16xi8, #pim.mram>, %f: i32) attributes {pim.traceTokens = 1 : i64} {
    pim.kv_cache %a, %c, %f {isKey} : tensor<1x16xi8>, !pim.memdesc<16xi8, #pim.mram>, i32
    tt.return
  }
}
""",
    "QUANT": """module {
  tt.func @op(%a: tensor<1x16xf16>) attributes {pim.traceTokens = 1 : i64} {
    %0 = pim.global_pool %a {groupSize = 128 : i64, kind = #pim.pool_kind<absmax>} : tensor<1x16xf16> -> tensor<1x1xf16>
    %1 = pim.lut %0 {kind = #pim.activation<identity>} : tensor<1x1xf16> -> tensor<1x1xf16>
    %2 = pim.kantor %a scale %1 {spec = #pim.kantor_spec<mode = fp2int_converter, cardValue = 3>} : tensor<1x16xf16> scale tensor<1x1xf16> -> tensor<1x16xi8>
    tt.return
  }
}
""",
    "MASK": """module {
  tt.func @op(%a: tensor<128x16xf16>, %b: tensor<128x16xf16>) attributes {pim.kvBlockTokens = 128 : i64, pim.traceTokens = 1 : i64} {
    %0 = pim.mask %a, %b {layout = #pim.mask_layout<causal_tril>} : tensor<128x16xf16>, tensor<128x16xf16> -> tensor<128x16xf16>
    tt.return
  }
}
""",
    "SOFTMAX": """module {
  tt.func @op(%a: tensor<128x16xf16>) attributes {pim.kvBlockTokens = 128 : i64, pim.traceTokens = 1 : i64} {
    %0 = pim.reduce_axis %a {axis = 1 : i64, kind = #pim.eltwise<max>} : tensor<128x16xf16> -> tensor<128x1xf16>
    %1 = pim.eltwise %a, %0 {kind = #pim.eltwise<sub>} : tensor<128x16xf16>, tensor<128x1xf16> -> tensor<128x16xf16>
    %2 = pim.lut %1 {kind = #pim.activation<exp>} : tensor<128x16xf16> -> tensor<128x16xf16>
    %3 = pim.reduce_axis %2 {axis = 1 : i64, kind = #pim.eltwise<add>} : tensor<128x16xf16> -> tensor<128x1xf32>
    %4 = pim.lut %3 {kind = #pim.activation<reciprocal>} : tensor<128x1xf32> -> tensor<128x1xf16>
    %5 = pim.eltwise %2, %4 {kind = #pim.eltwise<mul>} : tensor<128x16xf16>, tensor<128x1xf16> -> tensor<128x16xf16>
    tt.return
  }
}
""",
    "GEMV_SCORE": """module {
  tt.func @op(%a: tensor<128x16xi8>, %b: tensor<16x16xi8>) attributes {pim.kvBlockTokens = 128 : i64, pim.kvFixedIn = 16384 : i64, pim.kvFixedOut = 0 : i64, pim.traceTokens = 1 : i64} {
    %0 = pim.matmul %a, %b {stationarity = #pim.stationarity<kv>} : tensor<128x16xi8>, tensor<16x16xi8> -> tensor<128x16xi8>
    tt.return
  }
}
""",
    "GEMV_CONTEXT": """module {
  tt.func @op(%a: tensor<128x16xi8>, %b: tensor<16x16xi8>) attributes {pim.kvBlockTokens = 128 : i64, pim.kvFixedIn = 0 : i64, pim.kvFixedOut = 16384 : i64, pim.traceTokens = 1 : i64} {
    %0 = pim.matmul %a, %b {stationarity = #pim.stationarity<kv>} : tensor<128x16xi8>, tensor<16x16xi8> -> tensor<128x16xi8>
    tt.return
  }
}
""",
}


def _bpath_semantic_case(
    tmp_path: Path, op_type: str, pimir_text: str,
) -> tuple[dict, dict]:
    """单算子 B 路产物：源 IR 类型与所引 pimir 的语义可以故意不一致。"""
    import hashlib

    from memory.mem_planner import default_hw_budget

    pimir = tmp_path / "cited.pimir.mlir"
    pimir.write_text(pimir_text)
    digest = hashlib.sha256(pimir.read_bytes()).hexdigest()
    shapes = [[1, 16]]
    ir = {
        "operators": [
            {"op_id": 0, "op_type": "MODEL_INPUT"},
            {"op_id": 1, "op_type": op_type, "expert_id": -1,
             "input_shapes": shapes, "output_shapes": shapes},
            {"op_id": 2, "op_type": "MODEL_OUTPUT"},
        ],
        "dependencies": [],
        "subgraphs": [[1]],
    }
    hw = default_hw_budget()
    sidecar = {
        "requires_pimir": True,
        "hw_budget": {
            "mram_bytes_per_dpu": hw.mram_bytes,
            "sys_reserve_bytes": hw.sys_reserve_bytes,
            "align": hw.align,
        },
        "operators": {"1": {
            "op_type": op_type, "device_hint": "pim", "shards": [],
            "pimir_path": str(pimir), "pimir_sha256": digest,
            "trace_tokens": 1,
            "local_input_shapes": shapes,
            "local_output_shapes": shapes,
        }},
    }
    return ir, sidecar


@pytest.mark.parametrize("op_type, cited", [
    ("ROPE", "RMSNORM"),
    ("PAGED_ATTN", "RMSNORM"),
    ("RMSNORM", "ROPE"),
    ("SILU", "GELU"),
    ("SILU", "VECTOR_MUL"),
    # 两次注意力矩阵乘形状相同，靠固定读写端区分：得分乘 q 只读一次，
    # 上下文乘的累加结果只写一次，互换会让块循环的固定开销记错算子。
    ("GEMV_SCORE", "GEMV_CONTEXT"),
    ("GEMV_CONTEXT", "GEMV_SCORE"),
])
def test_audit_rejects_a_bpath_pimir_with_another_operators_semantics(
        tmp_path: Path, op_type: str, cited: str) -> None:
    """同宽不同算子的 pimir 互换后，token 数与末维仍然一致，必须靠语义指纹拒绝。

    这是 round19 只绑定 add/mul 的同类根因：ROPE/PAGED_ATTN/RMSNORM 等
    互换了编译实产后，路径、哈希、token 数、特征维全部成立。
    """
    from scripts.run_full_pipeline import StepFailed, validate_sidecar_contract

    ir, sidecar = _bpath_semantic_case(
        tmp_path, op_type, _BPATH_SEMANTIC_PIMIRS[cited])
    with pytest.raises(StepFailed, match="顶层原语|语义|pimir"):
        validate_sidecar_contract(ir, sidecar)


def test_audit_rejects_a_bpath_operator_type_without_a_calibrated_fingerprint(
        tmp_path: Path) -> None:
    """没有按实产校准过的 B 路类型直接拒绝，不能只靠 op_type 自报。"""
    from scripts.run_full_pipeline import StepFailed, validate_sidecar_contract

    ir, sidecar = _bpath_semantic_case(
        tmp_path, "BRAND_NEW_OP", _BPATH_SEMANTIC_PIMIRS["SILU"])
    with pytest.raises(StepFailed, match="语义指纹|登记"):
        validate_sidecar_contract(ir, sidecar)


@pytest.mark.parametrize("op_type", sorted(_BPATH_SEMANTIC_PIMIRS))
def test_bpath_semantic_table_accepts_each_calibrated_product(
        op_type: str) -> None:
    """每个真实产物的形态都必须能通过它自己那一行指纹，避免表过严误杀。"""
    from scripts.run_full_pipeline import (
        _BPATH_PIMIR_SEMANTICS,
        _bpath_pimir_semantic_problems,
        _pimir_unit_facts,
    )

    assert op_type in _BPATH_PIMIR_SEMANTICS
    facts = _pimir_unit_facts(_BPATH_SEMANTIC_PIMIRS[op_type])
    problems = _bpath_pimir_semantic_problems(op_type, facts, f"op-{op_type}")
    assert problems == [], problems


def test_bpath_semantic_table_is_pinned_across_repos() -> None:
    """两个仓各自持有同一张指纹表，跨仓测试钉住逐值相等。"""
    from scripts.run_full_pipeline import _BPATH_PIMIR_SEMANTICS

    genesim_src = genesim_root() / "src"
    if str(genesim_src) not in sys.path:
        sys.path.insert(0, str(genesim_src))
    from pim.pimir_trace import BPATH_PIMIR_SEMANTICS

    assert _BPATH_PIMIR_SEMANTICS == BPATH_PIMIR_SEMANTICS


@pytest.mark.parametrize("entry", ["freshness", "sim_ir", "trace"])
@pytest.mark.parametrize("cited", ["GELU", "VECTOR_MUL"])
def test_strict_entries_reject_a_bpath_semantic_swap(
        tmp_path: Path, entry: str, cited: str) -> None:
    """三个后置入口与导出共用同一张 B 路语义指纹表。

    op3 是 SILU；把它的 pimir 换成同宽的 GELU 或 VECTOR_MUL 产物后，
    token 数与末维仍然一致，只有共享验证器的语义指纹能拦住。
    """
    import hashlib

    from scripts.run_full_pipeline import StepFailed

    genesim, _ir, sidecar, config = _strict_contract_genesim(tmp_path)
    pimir = tmp_path / f"{cited}.pimir.mlir"
    pimir.write_text(_BPATH_SEMANTIC_PIMIRS[cited])
    sidecar["operators"]["3"]["pimir_path"] = str(pimir)
    sidecar["operators"]["3"]["pimir_sha256"] = hashlib.sha256(
        pimir.read_bytes()).hexdigest()
    config = _contract_verify_config(tmp_path, _ir, sidecar, require=True)
    with pytest.raises(StepFailed, match="顶层原语|语义|pimir"):
        _run_post_refine_entry(entry, genesim, config)


def test_skip_simulation_rejects_a_bpath_semantic_swap(
        tmp_path: Path, monkeypatch) -> None:
    """--skip-simulation 与导出、后置入口同判。"""
    import hashlib

    ir, sidecar = _contract_case(tmp_path)
    pimir = tmp_path / "gelu.pimir.mlir"
    pimir.write_text(_BPATH_SEMANTIC_PIMIRS["GELU"])
    sidecar["operators"]["3"]["pimir_path"] = str(pimir)
    sidecar["operators"]["3"]["pimir_sha256"] = hashlib.sha256(
        pimir.read_bytes()).hexdigest()
    assert _skip_simulation_sidecar(tmp_path, ir, sidecar, monkeypatch) == 1


_SEMANTIC_FACT_KEYS = (
    "top_level_ops", "activation_kind", "eltwise_kind", "has_rms_norm",
    "has_rotate_half", "has_source_sub_blocks", "has_kv_block_tokens",
    "has_stationarity_kv", "kv_fixed_in_positive", "kv_fixed_out_positive",
    "has_slot_tokens", "has_slot_elems", "has_reciprocal_lut",
)


def test_genesim_pimir_facts_agree_on_each_calibrated_product() -> None:
    """两仓各自实现的 pimir 解析对同一份实产必须给出同一组语义事实。

    只钉住表相等不够：一侧把 `rotateHalf` 解析丢、另一侧保留，表仍然相等，
    判定却分叉。这里用 18 类样本逐键比较。
    """
    from scripts.run_full_pipeline import _pimir_unit_facts

    genesim_src = genesim_root() / "src"
    if str(genesim_src) not in sys.path:
        sys.path.insert(0, str(genesim_src))
    from pim.pimir_trace import (
        bpath_pimir_semantic_problems, pimir_unit_facts)

    for op_type, text in _BPATH_SEMANTIC_PIMIRS.items():
        ours = _pimir_unit_facts(text)
        theirs = pimir_unit_facts(text)
        for key in _SEMANTIC_FACT_KEYS:
            assert ours[key] == theirs[key], (op_type, key)
        assert bpath_pimir_semantic_problems(op_type, theirs, "op") == []


def _whole_graph_main(tmp_path, monkeypatch, *, whole_graph=False,
                      legacy=False, ab_compare=True) -> tuple[int, dict]:
    """把主链按给定模式开关跑通（全步骤替身），返回 (退出码, 调用记录)。

    缺省（whole_graph=False、legacy=False）就是翻转后的缺省行为：整图单链。
    主链现在产束：步骤替身把产物直接写进束临时目录（run_name 固定，目录
    可预知），整图三件按相对名登记进 sidecar，与真实导出同一形态。
    """
    from types import SimpleNamespace

    import scripts.run_full_pipeline as pipeline

    genesim = tmp_path / "genesim"
    models = genesim / "models"
    models.mkdir(parents=True)
    (genesim / "conf").mkdir()
    (genesim / "conf" / "sim.yaml").write_text("model: {}\n")
    products = tmp_path / "products"
    monkeypatch.setenv("PRODUCT_BUNDLE_ROOT", str(products))
    monkeypatch.setattr(pipeline, "_collect_pimir_members", lambda *a, **k: None)
    bundle_tmp = products / ".tmp-wgmain"

    def fill_bundle_tmp() -> Path:
        """把全部束成员写进临时目录（幂等），供 main 的登记与改名消费。"""
        bundle_tmp.mkdir(parents=True, exist_ok=True)
        (bundle_tmp / "m_tp1_pp1_placement.json").write_text(json.dumps({
            "operators": {},
            "whole_graph": {
                "prefill_path": "m_prefill.mlir",
                "decode_path": "m_decode.mlir",
                "report_path": "m_report.json",
            }}))
        empty_ir = json.dumps({
            "operators": [], "dependencies": [], "subgraphs": []})
        (bundle_tmp / "m.ir").write_text(empty_ir)
        (bundle_tmp / "m_tp1_pp1_placed.ir").write_text(empty_ir)
        (bundle_tmp / "m_pimir.ir").write_text(empty_ir)
        (bundle_tmp / f"m_{pipeline._refine_ir_level()}_extensions.json"
         ).write_text("{}")
        for name in ("m_prefill.mlir", "m_decode.mlir", "m_report.json"):
            (bundle_tmp / name).write_text("// pim.whole-graph version 1\n")
        return bundle_tmp

    calls: dict = {"steps": [], "runs": []}

    args = SimpleNamespace(
        backend="genesim", run_name="wgmain", token_check="warn",
        decode_steps=1, num_stages=1, num_dpus=4,
        model_dir=str(tmp_path / "model"),
        max_requests=1, skip_simulation=False, ab_compare=ab_compare,
        whole_graph=whole_graph, legacy=legacy,
        log_dir=str(tmp_path / "logs"), no_pu_mapping=True,
        batch_size=1, act_pool_slots=None, num_parallel_slots=None,
        arrival_interval_ns=None,
    )
    monkeypatch.setattr(pipeline, "parse_args", lambda: args)
    monkeypatch.setattr(pipeline, "genesim_root", lambda: genesim)
    monkeypatch.setattr(
        pipeline, "llama2_7b_model_dir", lambda: tmp_path / "model")
    monkeypatch.setattr(
        pipeline, "architecture_of",
        lambda path: ("llama", SimpleNamespace(
            artifact="m", required_roles=frozenset(), sim_config="sim.yaml")))
    monkeypatch.setattr(pipeline, "_resolve_moe_execution", lambda *a: "")
    monkeypatch.setattr(pipeline, "step_a_model_ir", lambda *a, **k: (
        calls["steps"].append("a"), fill_bundle_tmp() / "m.ir")[1])
    monkeypatch.setattr(pipeline, "step_bcd_export", lambda *a, **k: (
        calls["steps"].append("bcd"),
        fill_bundle_tmp() / "m_tp1_pp1_placement.json")[1])
    monkeypatch.setattr(pipeline, "step_a2_refine_pimir_ir", lambda *a, **k: (
        calls["steps"].append("a2"), fill_bundle_tmp() / "m_pimir.ir")[1])

    def fake_sim(*a, **k):
        label = k.get("label") or a[3] if len(a) > 3 else k.get("label")
        calls["steps"].append(f"e:{label}")
        return {"total_time_s": 1.0, "throughput_tokens_per_s": 1.0}

    monkeypatch.setattr(pipeline, "step_e_simulate", fake_sim)
    monkeypatch.setattr(pipeline, "_run", lambda cmd, **k: (
        calls["runs"].append(str(cmd)), None)[1])
    return pipeline.main(), calls


def _self_skeleton_model_dir(tmp_path: Path) -> Path:
    """造一个 1 层微型 llama 模型目录（只有 config.json，不加载权重）。"""
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({
        "model_type": "llama", "num_hidden_layers": 1,
        "num_attention_heads": 4, "num_key_value_heads": 4,
        "head_dim": 16, "hidden_size": 64, "intermediate_size": 128,
        "vocab_size": 128, "torch_dtype": "float16",
    }))
    return model_dir


def _hand_skeleton_ir(model_dir: Path) -> dict:
    """手造一份能过 step_a 校验的最小骨架（等价于 model_parser 的产物面）。"""
    from scripts.run_full_pipeline import fingerprint_ir as _fp

    roles = [("q_proj", 64, 64), ("k_proj", 64, 64), ("v_proj", 64, 64),
             ("o_proj", 64, 64), ("gate_proj", 64, 128), ("up_proj", 64, 128),
             ("down_proj", 128, 64)]
    operators = [{"op_id": i, "op_type": "GEMM", "semantic_role": role,
                  "input_shapes": [["Tq", fin]], "output_shapes": [["Tq", fout]]}
                 for i, (role, fin, fout) in enumerate(roles)]
    operators.append({
        "op_id": len(operators), "op_type": "GEMM", "semantic_role": "lm_head",
        "input_shapes": [["Tq", 64]], "output_shapes": [["Tq", 128]]})
    num_parameters = 32000 * 64 + 1 * (4 * 64 * 64 + 2 * 64 * 128
                                       + 64 * 128 + 2 * 64) + 128 * 64
    ir = {
        "model_id": "llama:hand", "model_type": "llama", "num_layers": 1,
        "num_heads": 4, "num_kv_heads": 4, "head_dim": 16, "hidden_size": 64,
        "vocab_size": 128, "operators": operators, "dependencies": [],
        "subgraphs": [[op["op_id"] for op in operators]],
        "parameter_bytes": num_parameters * 2, "num_parameters": num_parameters,
        "hf_repo_url": "", "execution_dtype": "float16",
        "tie_word_embeddings": False, "model_fingerprint": "",
        "moe_num_experts": 0, "moe_top_k": 0,
        "moe_intermediate_size": 0, "moe_execution": "",
    }
    ir["model_fingerprint"] = _fp(ir)
    return ir


def test_step_a_whole_graph_uses_self_skeleton(
    tmp_path, monkeypatch,
) -> None:
    """U2：整图模式 step_a 自产骨架，不再 subprocess 调 genesim model_parser。"""
    from types import SimpleNamespace

    import scripts.run_full_pipeline as pipeline

    model_dir = _self_skeleton_model_dir(tmp_path)
    genesim = tmp_path / "genesim"
    (genesim / "models").mkdir(parents=True)
    artifacts = tmp_path / "artifacts"
    calls: dict = {"runs": [], "emit": []}

    def fake_run(cmd, **kwargs):
        calls["runs"].append(str(cmd))

    def fake_emit(*args, **kwargs):
        calls["emit"].append((args, kwargs))
        ir_path = kwargs.get("out_ir") or args[2]
        ir_path.parent.mkdir(parents=True, exist_ok=True)
        ir_path.write_text(json.dumps(_hand_skeleton_ir(model_dir)))
        return ir_path

    monkeypatch.setattr(pipeline, "_run", fake_run)
    monkeypatch.setattr(pipeline, "_emit_self_skeleton", fake_emit)
    arch = SimpleNamespace(artifact="m", required_roles=frozenset({
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj", "lm_head"}))

    ir_path = pipeline.step_a_model_ir(
        genesim, model_dir, tmp_path, "llama", arch,
        out_dir=artifacts, whole_graph=True,
        num_request_slots=1, batch_size=1, num_stages=1, num_dpus=4)

    # 不调 genesim 脚本；骨架落在 artifacts 目录供 bcd 消费。
    assert calls["runs"] == [], calls["runs"]
    assert len(calls["emit"]) == 1
    assert ir_path == artifacts / "m.ir"
    assert ir_path.is_file()
    assert calls["emit"][0][1]["num_dpus"] == 4


def test_step_a_legacy_mode_still_calls_model_parser(
    tmp_path, monkeypatch,
) -> None:
    """旧链模式保持原样：仍是 genesim model_parser 产骨架。"""
    from types import SimpleNamespace

    import scripts.run_full_pipeline as pipeline

    model_dir = _self_skeleton_model_dir(tmp_path)
    genesim = tmp_path / "genesim"
    (genesim / "models").mkdir(parents=True)
    artifacts = tmp_path / "artifacts"
    calls: dict = {"runs": [], "emit": []}

    def fake_run(cmd, **kwargs):
        calls["runs"].append(str(cmd))
        if "model_parser.py" in str(cmd):
            out = Path(cmd[cmd.index("--output") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(_hand_skeleton_ir(model_dir)))

    monkeypatch.setattr(pipeline, "_run", fake_run)
    monkeypatch.setattr(
        pipeline, "_emit_self_skeleton",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError(
            "旧链模式不应调自产骨架")))
    arch = SimpleNamespace(artifact="m", required_roles=frozenset({
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj", "lm_head"}))

    pipeline.step_a_model_ir(
        genesim, model_dir, tmp_path, "llama", arch,
        out_dir=artifacts, whole_graph=False)

    assert any("model_parser.py" in run for run in calls["runs"])
    assert (artifacts / "m.ir").is_file()


def test_whole_graph_mode_is_single_chain(tmp_path, monkeypatch) -> None:
    """缺省即单链：不传模式开关也走整图腿，跳过 a2 与旧链仿真并对账。"""
    code, calls = _whole_graph_main(tmp_path, monkeypatch)
    assert code == 0
    assert "a2" not in calls["steps"], calls["steps"]
    sim_labels = [s for s in calls["steps"] if s.startswith("e:")]
    assert sim_labels == ["e:whole"], calls["steps"]
    assert any("compare_whole_graph" in run for run in calls["runs"])


def test_whole_graph_flag_is_a_harmless_alias(tmp_path, monkeypatch) -> None:
    """--whole-graph 保留为无害别名：显式传等价缺省，同样单链。"""
    code, calls = _whole_graph_main(tmp_path, monkeypatch, whole_graph=True)
    assert code == 0
    assert "a2" not in calls["steps"], calls["steps"]
    assert [s for s in calls["steps"] if s.startswith("e:")] == ["e:whole"]


def test_legacy_flag_runs_the_old_chain(tmp_path, monkeypatch) -> None:
    """--legacy 开旧链：a2 精化 + pimir 仿真腿，不起整图对账。"""
    code, calls = _whole_graph_main(
        tmp_path, monkeypatch, legacy=True, ab_compare=False)
    assert code == 0
    assert "a2" in calls["steps"], calls["steps"]
    assert [s for s in calls["steps"] if s.startswith("e:")] == ["e:pimir"]
    assert not any("compare_whole_graph" in run for run in calls["runs"])


def test_whole_graph_and_legacy_are_mutually_exclusive(
        tmp_path, monkeypatch) -> None:
    """--whole-graph 与 --legacy 同传直接报参数错。"""
    import sys as _sys

    import scripts.run_full_pipeline as pipeline

    monkeypatch.setattr(
        _sys, "argv", ["run_full_pipeline.py", "--whole-graph", "--legacy"])
    with pytest.raises(SystemExit):
        pipeline.parse_args()


@pytest.fixture(scope="module")
def _compile_once_model_dir(tmp_path_factory) -> Path:
    """1 层微型 llama（带权重）：L6 编译计数用例要真跑一次编译。"""
    import torch

    torch.manual_seed(0)
    from transformers import LlamaConfig, LlamaForCausalLM

    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=32000, hidden_size=64, intermediate_size=128,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=64, bos_token_id=1, eos_token_id=2,
        pad_token_id=0,
    )).eval().half()
    model_dir = tmp_path_factory.mktemp("compile_once") / "model"
    model.save_pretrained(model_dir)
    return model_dir


def test_whole_graph_compiles_once_and_reuses_the_build(
        _compile_once_model_dir, tmp_path, monkeypatch) -> None:
    """L6：整图单链只编译一次——bcd 进程内复用 [A] 的编译产物导出。"""
    import runtime.compile as rt
    import scripts.export_pp_placement as epp
    import scripts.run_full_pipeline as pipeline
    from backend.architectures import ARCHITECTURES

    calls = {"compile": 0, "runs": []}
    real_compile = rt.compile_llama2

    def counting_compile(*args, **kwargs):
        calls["compile"] += 1
        return real_compile(*args, **kwargs)

    monkeypatch.setattr(rt, "compile_llama2", counting_compile)

    arch = ARCHITECTURES["llama"]
    build: dict = {}
    genesim = tmp_path / "genesim"
    genesim.mkdir()
    artifacts = tmp_path / "artifacts"
    ir_path = pipeline.step_a_model_ir(
        genesim, _compile_once_model_dir, tmp_path, "llama", arch, "",
        out_dir=artifacts, whole_graph=True, build=build,
        num_request_slots=1, batch_size=1, num_stages=1, num_dpus=4)
    assert calls["compile"] == 1
    assert ir_path.is_file()
    assert {"compiled", "strategy", "hw", "hardware"} <= set(build)

    seen: dict = {}

    def fake_export_compiled(*args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs
        sidecar = Path(kwargs["out_dir"]) / "llama2_7b_tp4_pp1_placement.json"
        sidecar.write_text(json.dumps({"operators": {}}))

    monkeypatch.setattr(epp, "export_compiled", fake_export_compiled)
    monkeypatch.setattr(
        pipeline, "_run", lambda cmd, **k: calls["runs"].append(str(cmd)))

    # 空算子 sidecar 让 step_bcd_export 在盘后校验前 deterministic 失败，
    # 证明导出确实走了进程内分支（子进程路径会先报「没找到 sidecar」）。
    with pytest.raises(pipeline.StepFailed, match="没有任何放置结果"):
        pipeline.step_bcd_export(
            1, 4, tmp_path, _compile_once_model_dir, arch,
            moe_execution="", ir_path=ir_path, out_dir=artifacts,
            num_request_slots=1, batch_size=1,
            whole_graph=True, build=build)

    assert calls["compile"] == 1  # bcd 没有第二次编译
    assert seen["args"][0] is build["compiled"]  # 同一份编译产物
    assert seen["kwargs"]["emit_whole_graph"] is True
    assert calls["runs"] == []  # 没有起 export_pp_placement 子进程
