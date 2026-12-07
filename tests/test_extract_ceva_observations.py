"""真机观测提取器：analyzer 逐任务数据到校准样本的形态转换。"""

import json
from pathlib import Path

import pytest

from contracts.hardware_profile import load_profile
from scripts.extract_ceva_observations import (
    TASK_PRIMITIVE_MAPPING,
    extract_observations,
    rank_of_features,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PROFILE = REPO_ROOT / "contracts" / "profiles" / "ceva_64core_4e.json"


def _task(
    name: str,
    op_type: int,
    mac_count: int,
    processing_cycles: int,
    weights_bytes: int,
    weights_cycles: int,
    output_bytes: int,
    output_cycles: int,
    tiles: list[int],
    l2_buffers: int,
) -> dict:
    """构造一个最小 analyzer 任务；缺省字段按真实数据的常见取值补齐。"""
    return {
        "task_id": 0,
        "task_op_type": op_type,
        "Task_Name": name,
        "task_engine_mac_count": mac_count,
        "task_total_processing_cycles": processing_cycles,
        "task_weights_byte_count": weights_bytes,
        "task_bias_byte_count": 0,
        "task_aux_byte_count": 0,
        "task_input_byte_count": output_bytes,
        "task_output_byte_count": output_bytes,
        "task_total_weights_dma_L1_L2_external_cycles": weights_cycles,
        "task_total_output_dma_L1_L2_cycles": output_cycles,
        "Number_of_tiles_per_dimension": tiles,
        "requested_l2_weights_buffers_per_engine": l2_buffers,
    }


def _graph(tasks: list[dict]) -> dict:
    return {
        "analyzer_sequences": [
            {
                "seq_index": 0,
                "number_of_sub_sequence": 1,
                "Sub_Sequence_0": {
                    "sub_sequence_index": 0,
                    "number_of_task": len(tasks),
                    **{f"Task_{i}": task for i, task in enumerate(tasks)},
                },
            }
        ]
    }


def _write_tree(root: Path, graphs: dict[str, dict]) -> None:
    """按 phase/model_layers_N_phase_v2/l2a_output/.../analyzer_tiles*.json 落盘。"""
    for name, payload in graphs.items():
        phase = "prompt" if "prompt" in name else "decode"
        out_dir = (
            root / phase / name / "l2a_output" / "tvmgen_default_nprm_main_0"
            / "json_outputs"
        )
        out_dir.mkdir(parents=True)
        (out_dir / "analyzer_tiles 03 11_39_22_485689 03.json").write_text(
            json.dumps(payload))


def _tasks_for_layer(layer: int) -> list[dict]:
    """一层图的代表性任务；周期数取真机实测（见脚本映射表注释）。"""
    is_prefill = layer % 2 == 0
    # prefill 的 FFN GEMM 半利用率（2048 工作单元/周期），decode 饱和 4096。
    ffn_cycles = 352_256 if is_prefill else 22_016
    # 注意力 batch matmul：prefill 饱和 4096，decode 四分之一 1024。
    bmm_mac = 134_217_728 if is_prefill else 4_194_304
    bmm_cycles = 4_096 if is_prefill else 512
    return [
        _task(f"mlp_gate_proj_MatMul_qidx{layer}_params_1", 7,
              721_420_288, ffn_cycles, 22_544_384, 151_304,
              22_016, 141, [1, 8, 1], 4),
        _task(f"mha_batch_matmul1_head{layer}_qidx1", 8,
              bmm_mac, bmm_cycles, 138_240, 2_383, 2_048, 70, [1, 1, 1], 4),
        # l2_buffers=1：单搬运读对照（count=1 是公式的退化特例，
        # 与 gate 的 32 搬运、matmul1 的 4 搬运拉开独立变化）。
        _task(f"mha_batch_matmul2_head{layer}_qidx2", 8,
              bmm_mac, bmm_cycles, 131_968, 2_221, 256, 8, [1, 1, 1], 1),
        _task(f"dynamic_quantization_qidx{layer}", 5,
              0, 128, 0, 0, 8_192, 70, [1, 1, 1], 1),
    ]


@pytest.fixture()
def analyzer_tree(tmp_path: Path) -> Path:
    root = tmp_path / "GMLs"
    _write_tree(root, {
        "model_layers_0_prompt_v2": _graph(_tasks_for_layer(0)),
        "model_layers_1_decode_v2": _graph(_tasks_for_layer(1)),
    })
    return root


def _load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_extract_produces_dma_and_compute_samples(analyzer_tree, tmp_path):
    out = tmp_path / "observations.jsonl"
    summary = extract_observations(
        analyzer_root=analyzer_tree, profile=load_profile(PROFILE),
        out=out)
    samples = _load(out)
    kinds = {(s["kind"], s["features"].get("operator")) for s in samples}
    assert ("dma", "MRAM_READ") in kinds
    assert ("dma", "MRAM_WRITE") in kinds
    assert ("compute", None) in kinds or any(
        s["kind"] == "compute" for s in samples)
    # 序列聚合层样本也在：每图各一条 MRAM_READ 聚合。
    aggregates = [
        s for s in samples
        if s["sample_id"].endswith("seq0:agg")
        and s["features"]["operator"] == "MRAM_READ"]
    assert len(aggregates) == 2


def test_dma_samples_follow_the_sample_contract(analyzer_tree, tmp_path):
    out = tmp_path / "observations.jsonl"
    extract_observations(
        analyzer_root=analyzer_tree, profile=load_profile(PROFILE), out=out)
    profile = load_profile(PROFILE)
    dma = [s for s in _load(out) if s["kind"] == "dma"]
    assert dma
    for sample in dma:
        assert sample["unit"] == "cycle"
        features = sample["features"]
        assert features["transfer_count"] > 0
        assert features["total_bytes"] > 0
        assert sample["observed"] > 0
        assert sample["dataset_id"] in ("calib", "heldout")
        assert sample["source"] == "ceva_simulator"
        assert sample["dtype"] == "int8"
    # 读方向的预测值等于设计 4.3 与拟合器同一公式：
    # transfer_count × LOADN + 字节 × LOADN_PER_BYTE（round04 问题8：
    # 基值必须乘搬运数，单搬运公式只是 count=1 的特例）。
    read = next(
        s for s in dma
        if s["features"]["operator"] == "MRAM_READ"
        and "gate_proj" in s["sample_id"])
    costs = profile.cycle_costs
    assert read["predicted"] == pytest.approx(
        read["features"]["transfer_count"] * costs["LOADN"]
        + read["features"]["total_bytes"] * costs["LOADN_PER_BYTE"])
    # 序列聚合样本（scope=sequence_agg）同款公式，聚合搬运数独立变化。
    agg = next(
        s for s in dma
        if s["features"].get("scope") == "sequence_agg")
    assert agg["predicted"] == pytest.approx(
        agg["features"]["transfer_count"] * costs["LOADN"]
        + agg["features"]["total_bytes"] * costs["LOADN_PER_BYTE"])
    # 夹具里必须真的存在多搬运读样本，否则公式对错无从区分。
    multi = [s for s in dma
             if s["features"]["operator"] == "MRAM_READ"
             and s["features"]["transfer_count"] > 1]
    assert multi, "夹具缺多搬运读样本，基值×搬运数无对错可分"
    # 单搬运样本是 count=1 特例，公式退化为 base + bytes×slope。
    single = next(
        s for s in dma
        if s["features"]["operator"] == "MRAM_READ"
        and s["features"]["transfer_count"] == 1)
    assert single["predicted"] == pytest.approx(
        costs["LOADN"]
        + single["features"]["total_bytes"] * costs["LOADN_PER_BYTE"])
    # 写方向以 L1_L2 口径近似且只取 tile=1 串行簇，features 要显式标注。
    write = next(
        s for s in dma
        if s["features"]["operator"] == "MRAM_WRITE"
        and "batch_matmul1" in s["sample_id"])
    assert write["features"]["scope"] == "L1_L2_approx"
    assert write["features"]["transfer_count"] == 1
    assert write["predicted"] == pytest.approx(
        costs["STOREN"]
        + write["features"]["total_bytes"] * costs["STOREN_PER_BYTE"])
    # gate_proj 写是 tile 并行（tile 积 8），不产生写样本。
    assert not any(
        s["features"]["operator"] == "MRAM_WRITE"
        and "gate_proj" in s["sample_id"] for s in dma)


def test_compute_samples_use_mapped_primitives(analyzer_tree, tmp_path):
    out = tmp_path / "observations.jsonl"
    extract_observations(
        analyzer_root=analyzer_tree, profile=load_profile(PROFILE), out=out)
    profile = load_profile(PROFILE)
    compute = [s for s in _load(out) if s["kind"] == "compute"]
    by_phase = {s["artifact_phase"]: s for s in compute}
    assert set(by_phase) == {"MAC", "SCORE_MAC", "CONTEXT_MAC"}
    mac_width = profile.mac_width
    for sample in compute:
        assert sample["operator"] in {"MatMul", "batch_matmul1", "batch_matmul2"}
        assert sample["unit"] == "cycle"
        work = sample["shape"][0] / mac_width
        assert sample["predicted"] == pytest.approx(
            profile.cycle_costs[sample["artifact_phase"]] * work)
    # 无法映射的任务族与访存受限的 FFN 计算样本被跳过并计数。
    summary = extract_observations(
        analyzer_root=analyzer_tree, profile=load_profile(PROFILE),
        out=tmp_path / "again.jsonl")
    assert summary["skipped_unmapped_tasks"] >= 2
    assert summary["skipped_memory_bound_compute"] >= 1


def test_layer_parity_splits_datasets_and_phases_covered(analyzer_tree, tmp_path):
    out = tmp_path / "observations.jsonl"
    extract_observations(
        analyzer_root=analyzer_tree, profile=load_profile(PROFILE), out=out)
    samples = _load(out)
    by_dataset_phase = {
        (s["dataset_id"], s["phase"]) for s in samples}
    assert ("calib", "prefill") in by_dataset_phase
    assert ("heldout", "decode") in by_dataset_phase
    # 每条样本的 target 带图名，跨数据集同形状任务是不同测点。
    assert all(s["target"]["graph"] for s in samples)


def test_features_vary_independently_and_rank_is_two(analyzer_tree, tmp_path):
    out = tmp_path / "observations.jsonl"
    summary = extract_observations(
        analyzer_root=analyzer_tree, profile=load_profile(PROFILE), out=out)
    for operator in ("MRAM_READ", "MRAM_WRITE"):
        points = [
            (s["features"]["transfer_count"], s["features"]["total_bytes"])
            for s in _load(out)
            if s["kind"] == "dma" and s["features"]["operator"] == operator
        ]
        assert rank_of_features(points) == 2
        assert summary["feature_rank"][operator] == 2


def test_collinear_fixture_is_flagged_in_summary(tmp_path):
    """共线特征必须被标记：后续拟合会因 rank 不足失败，提取侧要提前可见。"""
    # 搬运次数与字节数严格成比例（N=i+1，B=2048×(i+1)）才是过原点共线。
    tasks = [
        _task(f"mlp_gate_proj_MatMul_qidx{i}_params_1", 7,
              1000 * (i + 1), 500, 2048 * (i + 1), 100 * (i + 1),
              64, 8, [1, 1, 1], i + 1)
        for i in range(4)
    ]
    root = tmp_path / "GMLs"
    _write_tree(root, {
        "model_layers_0_prompt_v2": _graph(tasks[:2]),
        "model_layers_1_decode_v2": _graph(tasks[2:]),
    })
    out = tmp_path / "observations.jsonl"
    summary = extract_observations(
        analyzer_root=root, profile=load_profile(PROFILE), out=out)
    assert summary["feature_rank"]["MRAM_READ"] < 2


def test_missing_files_and_empty_roots_are_reported(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    summary = extract_observations(
        analyzer_root=empty, profile=load_profile(PROFILE),
        out=tmp_path / "out.jsonl")
    assert summary["graphs"] == 0
    assert summary["samples"] == 0
    assert (tmp_path / "out.jsonl").exists()
