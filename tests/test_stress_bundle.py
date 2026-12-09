"""第二步切束：压测驱动的夹具表、束解析与配置绑定。

夹具档位从散文件常量与配对表改为 FixtureSpec 身份原料描述，束目录由
resolve_bundle 按 lineage_inputs 唯一命中解析；write_config 只绑束键。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import stress_genesim_multi_batch as stress  # noqa: E402


def _lineage_inputs(spec: "stress.FixtureSpec") -> dict:
    """按夹具旋钮拼一份与主链同构的 lineage_inputs。"""
    return {
        "model_id": spec.model_id,
        "ir_fingerprint": "a" * 64,
        "opcompiler_fingerprint": "b" * 16,
        "compile_params": {
            "num_stages": spec.num_stages,
            "num_dpus": spec.num_dpus,
            "partition": f"stages{spec.num_stages}",
            "ir_level": "oplevel",
            "num_request_slots": spec.num_request_slots,
            "batch_size": spec.batch_size,
            "act_pool_slots": spec.act_pool_slots,
            "num_parallel_slots": spec.num_parallel_slots,
        },
    }


def _fake_products(root: Path, inputs_list: list[dict]) -> Path:
    """在 tmp 根下摆几份只含 lineage_inputs 的假束，供解析命中。"""
    root.mkdir(parents=True, exist_ok=True)
    for idx, inputs in enumerate(inputs_list):
        bundle = root / f"{idx:016x}"
        bundle.mkdir()
        (bundle / "bundle.json").write_text(json.dumps(
            {"schema_version": 1, "complete": True,
             "lineage_id": bundle.name, "lineage_inputs": inputs}))
    return root


def test_fixture_spec_matches_lineage_inputs() -> None:
    """夹具原料与主链身份原料逐键命中；仅差 batch_size 即不命中。"""
    b8s64 = stress.FIXTURES["b8s64"]
    assert b8s64.matches(_lineage_inputs(b8s64))
    # b1s64 与 b8s64 其余原料相同、batch_size 与池旋钮不同，必须区分。
    assert not stress.FIXTURES["b1s64"].matches(_lineage_inputs(b8s64))
    assert not b8s64.matches(
        _lineage_inputs(stress.FIXTURES["qwen3_30b"]))


def test_resolve_bundle_unique_hit(tmp_path: Path) -> None:
    """多束并存时按身份原料唯一命中对应束目录。"""
    b8s16, b8s64 = stress.FIXTURES["b8s16"], stress.FIXTURES["b8s64"]
    root = _fake_products(
        tmp_path / "products", [_lineage_inputs(b8s16), _lineage_inputs(b8s64)])
    hit = stress.resolve_bundle(b8s64, root)
    assert hit.name == "0000000000000001"


def test_resolve_bundle_rejects_zero_and_multi_hits(tmp_path: Path) -> None:
    """零命中（未备料）与多命中（身份撞车）都必须报错，不静默挑一个。"""
    root = tmp_path / "products"
    root.mkdir()
    with pytest.raises(stress.StepFailed, match="命中 0"):
        stress.resolve_bundle(stress.FIXTURES["b8s16"], root)
    spec = stress.FIXTURES["b8s64"]
    _fake_products(root, [_lineage_inputs(spec), _lineage_inputs(spec)])
    with pytest.raises(stress.StepFailed, match="命中 2"):
        stress.resolve_bundle(spec, root)


def test_placement_of_bundle_reads_concurrency(tmp_path: Path) -> None:
    """判据取数改道束内：并发块从清单 placement 成员读。"""
    bundle = tmp_path / "products" / ("a" * 16)
    bundle.mkdir(parents=True)
    (bundle / "m_placement.json").write_text(json.dumps(
        {"concurrency": {"batch_size": 8}}))
    (bundle / "bundle.json").write_text(json.dumps(
        {"placement": "m_placement.json"}))
    placement = stress.placement_of_bundle(bundle)
    assert placement["concurrency"]["batch_size"] == 8


def _finalize_real_bundle(root: Path, inputs: dict) -> Path:
    """用真实写盘句柄落一份过身份等式的最小束（备料复用测试用）。"""
    from genesim_bridge.product_bundle import (
        ProductBundle, compute_lineage_id)

    bundle = ProductBundle(root, "prep_test")
    for name in ("m_pimir.ir", "m_placement.json",
                 "m_oplevel_extensions.json"):
        (bundle.dir / name).write_text("{}")
        bundle.register_member(name)
    return bundle.finalize(
        lineage_id=compute_lineage_id(**inputs), lineage_inputs=inputs,
        entry_ir="m_pimir.ir", placement="m_placement.json",
        extensions="m_oplevel_extensions.json")


def _job_of(spec: "stress.FixtureSpec") -> "stress.Job":
    return stress.Job("t_" + spec.name, "t", spec, stress.TraceSpec())


def test_write_config_binds_bundle(tmp_path: Path) -> None:
    """配置绑束键 + 整图两键：ir_path 显式空串压默认表回填，散键摘除。"""
    import yaml

    b8s64 = stress.FIXTURES["b8s64"]
    job = _job_of(b8s64)
    job.bundle = tmp_path / "products" / ("b" * 16)
    job.bundle.mkdir(parents=True)
    (job.bundle / "m_placement.json").write_text(json.dumps(
        {"whole_graph": {"prefill_path": "m_prefill.mlir",
                         "decode_path": "m_decode.mlir",
                         "report_path": "m_report.json"}}))
    (job.bundle / "bundle.json").write_text(json.dumps(
        {"placement": "m_placement.json"}))
    (job.bundle / "m_prefill.mlir").write_text("// pim.whole-graph\n")
    (job.bundle / "m_decode.mlir").write_text("// pim.whole-graph\n")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    conf = stress.write_config(job, tmp_path / "t.trace", run_dir)
    cfg = yaml.safe_load(conf.read_text())
    assert cfg["model"]["ir_path"] == ""
    assert cfg["model"]["whole_graph_prefill"] == str(
        job.bundle / "m_prefill.mlir")
    assert cfg["model"]["whole_graph_decode"] == str(
        job.bundle / "m_decode.mlir")
    assert cfg["scheduler"]["product_bundle"] == str(job.bundle)
    assert "compiler_placement_file" not in cfg["scheduler"]
    assert cfg["scheduler"]["require_compiler_pimir"] is True


def test_prepare_is_idempotent_and_passes_knobs(
        tmp_path: Path, monkeypatch) -> None:
    """已有合法束直接复用不跑主链；缺失才按档旋钮产束。"""
    from types import SimpleNamespace

    spec = stress.FIXTURES["b8s16"]
    root = tmp_path / "products"
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        _finalize_real_bundle(root, _lineage_inputs(spec))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(stress.subprocess, "run", fake_run)
    bundle = stress.prepare_fixture(spec, root)
    assert bundle.is_dir()
    assert len(calls) == 1
    cmd = " ".join(calls[0])
    for knob in ("--num-stages 4", "--num-dpus 8", "--max-requests 16",
                 "--batch-size 8", "--act-pool-slots 8",
                 "--num-parallel-slots 8", "--skip-simulation"):
        assert knob in cmd, knob
    # 已有：复用，不再跑主链。
    again = stress.prepare_fixture(spec, root)
    assert again == bundle
    assert len(calls) == 1


def test_old_scattered_constants_are_gone() -> None:
    """配对表与散文件常量删除，档位表全部改挂 FixtureSpec。"""
    assert not hasattr(stress, "IR_OF_SIDECAR")
    assert not hasattr(stress, "SIDECAR_A")
    jobs = stress.build_jobs(quick=True)
    assert jobs
    assert all(isinstance(j.fixture, stress.FixtureSpec) for j in jobs)
    assert all(j.fixture.name in stress.FIXTURES for j in jobs)


def _summary_run_dir(tmp_path: Path, summary: dict) -> Path:
    results = tmp_path / "results"
    results.mkdir(parents=True)
    (results / "summary.json").write_text(json.dumps(summary))
    return tmp_path


def _b8_job_with_bundle(tmp_path: Path) -> "stress.Job":
    job = _job_of(stress.FIXTURES["b8s16"])
    bundle = tmp_path / "products" / ("c" * 16)
    bundle.mkdir(parents=True)
    (bundle / "m_placement.json").write_text(json.dumps(
        {"concurrency": {"batch_size": 8}}))
    (bundle / "bundle.json").write_text(json.dumps(
        {"placement": "m_placement.json"}))
    job.bundle = bundle
    return job


def test_assert_summary_treats_zeroed_moe_as_dense(tmp_path: Path) -> None:
    """稠密模型（束内 placement 无 moe 声明）判据必须走 dense 分支。"""
    job = _b8_job_with_bundle(tmp_path)
    summary = {
        "completed_requests": 10,
        "configured_max_inflight_requests": 8,
        "effective_max_inflight_requests": 8,
        "max_observed_inflight_requests": 8,
        "merged_op_events": 26,
        "cross_request_tensor_batching": False,
        "model": {"moe": {"num_experts": 0, "top_k": 0,
                          "intermediate_size": 0, "execution": ""}},
    }
    run_dir = _summary_run_dir(tmp_path, summary)
    got = stress.assert_summary(job, run_dir)
    assert got["completed_requests"] == 10


def test_assert_summary_requires_exact_dispatch_for_moe(
        tmp_path: Path) -> None:
    """真 MoE（placement 声明专家数）仍必须 exact_dispatch，缺执行语义即拒。

    整图腿 summary 不带 model.moe 段：判据改读束内 placement 的 moe_config
    与 decode 整图里的 MOE_DISPATCH 节点（同一编译的两个出口）。"""
    job = _b8_job_with_bundle(tmp_path)
    (job.bundle / "m_placement.json").write_text(json.dumps(
        {"concurrency": {"batch_size": 8},
         "moe_config": {"num_experts": 64, "execution": "dense_sim"}}))
    (job.bundle / "m_whole_decode.mlir").write_text(
        "pim.node @op7 = @MOE_DISPATCH {}")
    summary = {
        "completed_requests": 10,
        "configured_max_inflight_requests": 8,
        "effective_max_inflight_requests": 8,
        "max_observed_inflight_requests": 8,
    }
    run_dir = _summary_run_dir(tmp_path, summary)
    with pytest.raises(stress.StepFailed, match="moe.execution"):
        stress.assert_summary(job, run_dir)
