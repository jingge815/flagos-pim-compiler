"""派生合批厂商代价表脚本的用例（设计 4.9 表 8）。"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.derive_closed_batch_vendor_table import derive_table

_OP_TYPES = ("GEMM", "RMSNORM", "VECTOR_ADD")
_CONFIG = {"frequency_mhz": 750.0, "cycle_period_ns": 1.3333333333}
_HARDWARE = {"engine_spec": "8k", "engines_per_dpu": 4, "frequency_mhz": 750.0}


def _phase(stage: str, op_index: int, engine: float) -> dict:
    return {
        "layer_name": f"p{op_index}",
        "task_index": 0,
        "node_id": op_index,
        "op_type": "Gemm",
        "stage": stage,
        "engine_cycles": engine,
        "compute_cycles": engine * 0.6,
        "dma_cycles": engine * 0.4,
        "memory_bytes": 1000 + op_index,
        "input_bytes": 500,
        "output_bytes": 500,
        "weights_bytes": None,
        "missing_fields": ("weights_bytes",),
    }


def _agg(stage: str, op_index: int, engine: float) -> dict:
    return {
        "aggregation": "sum",
        "engine_cycles": engine,
        "compute_cycles": engine * 0.6,
        "dma_cycles": engine * 0.4,
        "memory_bytes": 1000 + op_index,
        "n_phases": 1,
    }


def _staged(stage: str, shape: dict) -> dict:
    return {
        "stage": stage,
        "profile_json": {"path": f"/m1-{stage}", "sha256": "a" * 64},
        "main_log": {"path": f"/m3-{stage}", "sha256": "b" * 64},
        "configuration": dict(_CONFIG),
        "hardware_context": dict(_HARDWARE),
        "shape": dict(shape),
    }


def _fake_ir() -> dict:
    """两层各三个算子的假 IR，无 QUANT 边界时按等长子图对齐。"""
    operators = []
    for op_id in range(6):
        operators.append({
            "op_id": op_id,
            "op_type": _OP_TYPES[op_id % 3],
            "semantic_role": "q_proj" if op_id % 3 == 0 else "",
            "input_shapes": [["Tq", 64]],
            "output_shapes": [["Tq", 64]],
        })
    return {"operators": operators, "subgraphs": [[0, 1, 2], [3, 4, 5]]}


def _fake_base_table() -> dict:
    """两层各三个算子的 in256 pp1 底表，周期按算子与层编号取值。"""
    vendor_phases = {}
    operators = {}
    for layer in range(2):
        for index in range(3):
            op_id = layer * 3 + index
            decode_engine = 100.0 * (index + 1)
            prefill_engine = 200.0 * (index + 1)
            operator = {
                "op_id": op_id,
                "op_type": _OP_TYPES[index],
                "gml_label": f"l{layer}_{index}",
                "gml_node_id": layer * 3 + index,
                "join": "name_id",
                "price": None,
                "stages": {
                    "decode": _agg("decode", index, decode_engine),
                    "prefill": _agg("prefill", index, prefill_engine),
                },
                "vendor_layers": [
                    {"phase": f"decode/d{index}", "share": 1.0},
                    {"phase": f"prefill/pf{index}", "share": 1.0},
                ],
            }
            operators[str(op_id)] = operator
    for index in range(3):
        vendor_phases[f"decode/d{index}"] = _phase(
            "decode", index, 100.0 * (index + 1))
        vendor_phases[f"prefill/pf{index}"] = _phase(
            "prefill", index, 200.0 * (index + 1))
    return {
        "schema_version": "vendor-phase-v3",
        "provenance": {
            "configuration": dict(_CONFIG),
            "hardware_context": dict(_HARDWARE),
            "staged_profiles": [
                _staged("decode", {"query_tokens": 1, "kv_slots": 1024,
                                   "dtype": "int8"}),
                _staged("prefill", {"query_tokens": 256, "kv_slots": 256,
                                    "dtype": "int8"}),
            ],
            "opcompiler": {
                "pimir_sha256_by_op": {"0": "0" * 64},
                "bundle_opcompiler_revision": "base-rev",
            },
            "shape": {"query_tokens": 1, "kv_slots": 1024, "dtype": "int8"},
        },
        "vendor_phases": vendor_phases,
        "operators": operators,
        "coverage": {
            "gaps": [],
            "mapped_ops": 6,
            "replicated_ops": 0,
            "absorbed_ops": 0,
            "view_ops": 0,
            "formula_ops": 0,
            "stages_present": ["decode", "prefill"],
            "vendor_layers": len(vendor_phases),
        },
    }


def _fake_decode_raw(group: int) -> dict:
    """G 行解码原始表：第 0 层是实测值，其余层的条目故意写成旧占位。"""
    vendor_phases = {}
    operators = {}
    for index in range(3):
        vendor_phases[f"decode/r{index}"] = _phase(
            "decode", index, 300.0 * (index + 1))
    for op_id in range(6):
        index = op_id % 3
        engine = 300.0 * (index + 1)
        if op_id >= 3:
            engine = 999.0
        operators[str(op_id)] = {
            "op_id": op_id,
            "op_type": _OP_TYPES[index],
            "gml_label": f"l0_{index}",
            "gml_node_id": index,
            "join": "name_id",
            "price": None,
            "stages": {"decode": _agg("decode", index, engine)},
            "vendor_layers": [
                {"phase": f"decode/r{index}", "share": 1.0}],
        }
    return {
        "schema_version": "vendor-phase-v3",
        "provenance": {
            "configuration": dict(_CONFIG),
            "hardware_context": dict(_HARDWARE),
            "staged_profiles": [
                _staged("decode", {"query_tokens": group,
                                   "kv_slots": 1024, "dtype": "int8"}),
            ],
            "opcompiler": {
                "pimir_sha256_by_op": {"0": "1" * 64},
                "bundle_opcompiler_revision": "decode-rev",
            },
            "shape": {"query_tokens": group, "kv_slots": 1024,
                      "dtype": "int8"},
        },
        "vendor_phases": vendor_phases,
        "operators": operators,
        "coverage": {"gaps": [], "stages_present": ["decode"]},
    }


def _fake_placement() -> dict:
    return {
        "operators": {
            str(op_id): {"pimir_sha256": f"{op_id:064x}"}
            for op_id in range(6)
        },
    }


def _fake_bundle(tmp_path: Path) -> Path:
    bundle = tmp_path / "bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "bundle.json").write_text(json.dumps({
        "opcompiler_revision": "derive-rev", "generation_digest": "d" * 64,
    }))
    return bundle


def test_decode_follows_layer_zero(tmp_path) -> None:
    """解码档按层内序号复制：第二层解码周期等于第一层对应位置的周期。"""
    group = 2
    table = derive_table(
        _fake_base_table(), _fake_decode_raw(group), _fake_ir(),
        _fake_placement(), _fake_bundle(tmp_path), group)
    operators = table["operators"]
    for index in range(3):
        layer0 = operators[str(index)]["stages"]["decode"]
        layer1 = operators[str(3 + index)]["stages"]["decode"]
        assert layer1 == layer0
        assert layer0["engine_cycles"] == 300.0 * (index + 1)
        refs = [ref["phase"] for ref in operators[str(3 + index)]["vendor_layers"]]
        assert f"decode/r{index}" in refs
        assert "decode/d0" not in table["vendor_phases"]
    assert table["vendor_phases"]["decode/r1"]["engine_cycles"] == 600.0
    assert table["provenance"]["staged_profiles"][0]["shape"][
        "query_tokens"] == group


def test_prefill_scales_linearly(tmp_path) -> None:
    """预填充周期是底表的 G 倍，形状是 (kv_slots=256, query_tokens=G*256)。"""
    group = 4
    base = _fake_base_table()
    table = derive_table(
        base, _fake_decode_raw(group), _fake_ir(), _fake_placement(),
        _fake_bundle(tmp_path), group)
    for op_id, entry in table["operators"].items():
        base_prefill = base["operators"][op_id]["stages"]["prefill"]
        prefill = entry["stages"]["prefill"]
        for key in ("engine_cycles", "compute_cycles", "dma_cycles"):
            assert prefill[key] == base_prefill[key] * group
    for index in range(3):
        base_phase = base["vendor_phases"][f"prefill/pf{index}"]
        phase = table["vendor_phases"][f"prefill/pf{index}"]
        for key in ("engine_cycles", "compute_cycles", "dma_cycles"):
            assert phase[key] == base_phase[key] * group
    staged = {item["stage"]: item for item in
              table["provenance"]["staged_profiles"]}
    assert staged["prefill"]["shape"] == {
        "query_tokens": 256 * group, "kv_slots": 256, "dtype": "int8"}
    assert staged["decode"]["shape"]["query_tokens"] == group
    assert table["provenance"]["derivation"]["group"] == group
    assert table["provenance"]["opcompiler"]["bundle_opcompiler_revision"] == (
        "derive-rev")
    assert table["provenance"]["opcompiler"]["pimir_sha256_by_op"][
        "3"] == f"{3:064x}"


def test_derived_table_matches_schema_and_cli(tmp_path) -> None:
    """派生产物通过 vendor-phase-v3 契约校验，命令行入口可写出文件。"""
    import subprocess

    from contracts.vendor_phase import validate_sidecar_schema

    group = 2
    base_path = tmp_path / "base.json"
    decode_path = tmp_path / "decode.json"
    ir_path = tmp_path / "model.ir"
    placement_path = tmp_path / "placement.json"
    base_path.write_text(json.dumps(_fake_base_table()))
    decode_path.write_text(json.dumps(_fake_decode_raw(group)))
    ir_path.write_text(json.dumps(_fake_ir()))
    placement_path.write_text(json.dumps(_fake_placement()))
    bundle = _fake_bundle(tmp_path)
    out_path = tmp_path / "llama2_7b_vendor_phase_in256_pp1_b2.json"
    proc = subprocess.run([
        sys.executable, "scripts/derive_closed_batch_vendor_table.py",
        "--base", str(base_path), "--decode", str(decode_path),
        "--ir", str(ir_path), "--placement", str(placement_path),
        "--bundle", str(bundle), "--group", str(group),
        "--out", str(out_path),
    ], cwd=str(Path(__file__).resolve().parent.parent),
        capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    table = json.loads(out_path.read_text())
    validate_sidecar_schema(copy.deepcopy(table))
    assert table["provenance"]["derivation"]["source_decode_table"][
        "sha256"]


_QUANT_OP_TYPES = (
    "MODEL_INPUT", "GATHER", "QUANT", "RMSNORM", "GEMM",
    "QUANT", "GEMM", "VECTOR_ADD", "RMSNORM", "MODEL_OUTPUT",
)


def _fake_quant_ir() -> dict:
    """含 QUANT 层边界与首末层额外算子的 IR：主体是每层三个算子。"""
    operators = [{
        "op_id": op_id,
        "op_type": op_type,
        "semantic_role": "",
        "input_shapes": [["Tq", 64]],
        "output_shapes": [["Tq", 64]],
    } for op_id, op_type in enumerate(_QUANT_OP_TYPES)]
    return {
        "operators": operators,
        "subgraphs": [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]],
    }


def _quant_base_table() -> dict:
    """十算子底表：主体算子两档齐全，层外算子为 view 条目。"""
    vendor_phases = {}
    operators = {}
    for op_id, op_type in enumerate(_QUANT_OP_TYPES):
        if op_id in (2, 3, 4, 5, 6, 7):
            decode_engine = 100.0 * (op_id + 1)
            prefill_engine = 200.0 * (op_id + 1)
            vendor_phases[f"decode/d{op_id}"] = _phase(
                "decode", op_id, decode_engine)
            vendor_phases[f"prefill/pf{op_id}"] = _phase(
                "prefill", op_id, prefill_engine)
            operators[str(op_id)] = {
                "op_id": op_id,
                "op_type": op_type,
                "gml_label": f"l{op_id}",
                "gml_node_id": op_id,
                "join": "name_id",
                "price": None,
                "stages": {
                    "decode": _agg("decode", op_id, decode_engine),
                    "prefill": _agg("prefill", op_id, prefill_engine),
                },
                "vendor_layers": [
                    {"phase": f"decode/d{op_id}", "share": 1.0},
                    {"phase": f"prefill/pf{op_id}", "share": 1.0},
                ],
            }
        else:
            operators[str(op_id)] = {
                "op_id": op_id,
                "op_type": op_type,
                "gml_label": f"view_{op_id}",
                "gml_node_id": None,
                "join": "view",
                "price": {"source": "view", "net_bytes": 0,
                          "evidence": "视图算子无独立厂商层"},
                "stages": {},
                "vendor_layers": [],
            }
    base = _fake_base_table()
    base["operators"] = operators
    base["vendor_phases"] = vendor_phases
    base["coverage"]["mapped_ops"] = 6
    base["coverage"]["vendor_layers"] = len(vendor_phases)
    return base


def _quant_decode_raw(group: int) -> dict:
    """只含首层主体的 G 行解码原始表，三层主体各带不同周期。"""
    raw = _fake_decode_raw(group)
    vendor_phases = {}
    operators = {}
    for index, op_id in enumerate((2, 3, 4)):
        op_type = _QUANT_OP_TYPES[op_id]
        engine = 300.0 * (index + 1)
        vendor_phases[f"decode/r{index}"] = _phase("decode", index, engine)
        operators[str(op_id)] = {
            "op_id": op_id,
            "op_type": op_type,
            "gml_label": f"l0_{index}",
            "gml_node_id": index,
            "join": "name_id",
            "price": None,
            "stages": {"decode": _agg("decode", index, engine)},
            "vendor_layers": [
                {"phase": f"decode/r{index}", "share": 1.0}],
        }
    raw["vendor_phases"] = vendor_phases
    raw["operators"] = operators
    return raw


def test_layer_blocks_cuts_quant_bodies_and_skips_boundary_ops() -> None:
    """QUANT 分支按层主体切块：首层模型输入与末层输出算子不进主体。"""
    from scripts.derive_closed_batch_vendor_table import _layer_blocks

    assert _layer_blocks(_fake_quant_ir()) == [[2, 3, 4], [5, 6, 7]]


def test_quant_branch_copies_layer_body_and_leaves_output_ops(
        tmp_path) -> None:
    """生产 QUANT 分支：非首层主体按层内序号复制，层外算子不被改写。"""
    group = 2
    base = _quant_base_table()
    table = derive_table(
        base, _quant_decode_raw(group), _fake_quant_ir(), _fake_placement(),
        _fake_bundle(tmp_path), group)
    operators = table["operators"]
    for index, op_id in enumerate((2, 3, 4)):
        decode = operators[str(op_id)]["stages"]["decode"]
        assert decode["engine_cycles"] == 300.0 * (index + 1)
    for index, op_id in enumerate((5, 6, 7)):
        decode = operators[str(op_id)]["stages"]["decode"]
        assert decode == operators[str((2, 3, 4)[index])]["stages"]["decode"]
        refs = [ref["phase"] for ref in
                operators[str(op_id)]["vendor_layers"]]
        assert f"decode/r{index}" in refs
    for op_id in (0, 1, 8, 9):
        assert operators[str(op_id)] == base["operators"][str(op_id)]
        assert not operators[str(op_id)]["stages"]
    assert "decode/d2" not in table["vendor_phases"]
    assert "decode/r2" in table["vendor_phases"]
    staged = {item["stage"]: item for item in
              table["provenance"]["staged_profiles"]}
    assert staged["prefill"]["shape"] == {
        "query_tokens": 256 * group, "kv_slots": 256, "dtype": "int8"}


def test_layer_blocks_rejects_uneven_quant_body_length() -> None:
    """QUANT 边界后层主体长度不足且整组不等长时直接抛错。"""
    from scripts.derive_closed_batch_vendor_table import _layer_blocks

    ir = _fake_quant_ir()
    ir["subgraphs"] = [[0, 1, 2, 3, 4], [5, 6]]
    with pytest.raises(RuntimeError, match="找不到长度"):
        _layer_blocks(ir)


def test_layer_blocks_cover_the_real_llama2_ir() -> None:
    """真实 Llama2 IR 也走 QUANT 分支：32 层各切出 214 个主体算子。"""
    import pytest

    from genesim_bridge.paths import genesim_root
    from scripts.derive_closed_batch_vendor_table import _layer_blocks

    path = genesim_root() / "models" / "llama2_7b.ir"
    if not path.is_file():
        pytest.skip(f"缺少真实 IR：{path}")
    ir = json.loads(path.read_text())
    blocks = _layer_blocks(ir)
    assert len(blocks) == 32
    assert all(len(block) == 214 for block in blocks)
    assert blocks[0][0] == 2 and blocks[-1][-1] == 6849
    assert 6850 not in blocks[-1] and 6851 not in blocks[-1]


def test_derived_provenance_copies_decode_source_and_keeps_base_prefill(
        tmp_path) -> None:
    """派生表顶层来源取自 G 行解码原始表，底表预填充来源落入 derivation。"""
    group = 4
    base = _fake_base_table()
    base["provenance"]["gml_bundle"] = {
        "path": "/data/base-bundle", "generation_digest": "1" * 64}
    base["provenance"]["profile_json"] = {
        "path": "/base-m1.json", "sha256": "2" * 64}
    base["provenance"]["main_log"] = {
        "path": "/base-main.log", "sha256": "3" * 64}
    base["provenance"]["configuration"] = {
        **_CONFIG, "model_path": "/tmp/base-model.gml"}
    decode = _fake_decode_raw(group)
    decode["provenance"]["gml_bundle"] = {
        "path": "/data/vcb4", "generation_digest": "4" * 64}
    decode["provenance"]["profile_json"] = {
        "path": "/decode-m1.json", "sha256": "5" * 64}
    decode["provenance"]["main_log"] = {
        "path": "/decode-main.log", "sha256": "6" * 64}
    decode["provenance"]["configuration"] = {
        **_CONFIG, "model_path": "/tmp/vcb4-model.gml"}
    table = derive_table(
        base, decode, _fake_ir(), _fake_placement(),
        _fake_bundle(tmp_path), group)
    provenance = table["provenance"]
    assert provenance["gml_bundle"] == decode["provenance"]["gml_bundle"]
    assert provenance["profile_json"] == decode["provenance"]["profile_json"]
    assert provenance["main_log"] == decode["provenance"]["main_log"]
    assert provenance["configuration"]["model_path"] == "/tmp/vcb4-model.gml"
    prefill = provenance["derivation"]["prefill_base_provenance"]
    assert prefill["gml_bundle"] == base["provenance"]["gml_bundle"]
    assert prefill["profile_json"] == base["provenance"]["profile_json"]
    assert prefill["main_log"] == base["provenance"]["main_log"]
    assert prefill["configuration"]["model_path"] == "/tmp/base-model.gml"


def test_write_sidecar_atomic_replaces_same_directory_temp(tmp_path,
                                                           monkeypatch) -> None:
    """两个导出脚本共用的原子写：先写同目录临时文件再 os.replace。"""
    from contracts import vendor_phase

    target = tmp_path / "sidecar.json"
    target.write_text('{"old": true}')
    calls = {}
    original = vendor_phase.os.replace

    def record(src, dst):
        calls["src"] = Path(src)
        calls["dst"] = Path(dst)
        return original(src, dst)

    monkeypatch.setattr(vendor_phase.os, "replace", record)
    vendor_phase.write_sidecar_atomic(target, {"new": 1})
    assert calls["dst"] == target
    assert calls["src"].parent == tmp_path
    assert calls["src"] != target
    assert json.loads(target.read_text()) == {"new": 1}
    assert list(tmp_path.glob("*.tmp")) == []


def test_real_closed_batch_bundles_have_distinct_identity(monkeypatch) -> None:
    """真实四档包清单各有独立生成摘要且记录 decode_rows，派生表指向对应包。"""
    from genesim_bridge.paths import ceva_workspace, genesim_root

    workspace = Path(ceva_workspace())
    bundles = [workspace / "bundles" / f"vcb{g}" / "bundle.json"
               for g in (2, 4, 8, 16)]
    if not all(path.is_file() for path in bundles):
        pytest.skip("当前工作区缺少 vcb 厂商包清单")
    manifests = [json.loads(path.read_text()) for path in bundles]
    assert [item.get("decode_rows") for item in manifests] == [2, 4, 8, 16]
    digests = [item.get("generation_digest") for item in manifests]
    assert len(set(digests)) == 4 and all(digests)
    assert all(item.get("graphs") for item in manifests)
    genesim_models = genesim_root() / "models"
    for g, digest in zip((2, 4, 8, 16), digests):
        table_path = (genesim_models /
                      f"llama2_7b_vendor_phase_in256_pp1_b{g}.json")
        if not table_path.is_file():
            pytest.skip("当前工作区缺少派生代价表")
        table = json.loads(table_path.read_text())
        bundle = table["provenance"]["gml_bundle"]
        assert Path(bundle["path"]).resolve() == (
            workspace / "bundles" / f"vcb{g}").resolve()
        assert bundle["generation_digest"] == digest
