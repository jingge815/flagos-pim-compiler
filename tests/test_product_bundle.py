# tests/test_product_bundle.py
#
# 产物束写盘模块的单元测试：束根目录、束身份、束写盘句柄。
# 对应设计文档 docs/design-product-bundle-step1-20261204.md 第 4.1 节。

import hashlib
import json
from pathlib import Path

import pytest

from genesim_bridge import paths
from genesim_bridge.product_bundle import (
    BUNDLE_SCHEMA_VERSION,
    MANIFEST_NAME,
    ProductBundle,
    compute_lineage_id,
)


def test_product_bundle_root_defaults_to_models_products():
    models = paths.genesim_models_dir()
    assert models is not None
    assert paths.product_bundle_root() == models / "products"


def test_product_bundle_root_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("PRODUCT_BUNDLE_ROOT", str(tmp_path / "bundles"))
    assert paths.product_bundle_root() == tmp_path / "bundles"


def _lineage_inputs() -> dict:
    return dict(
        model_id="Llama-2-7b-hf",
        ir_fingerprint="a" * 64,
        compile_params={"num_stages": 4, "num_dpus": 18, "partition": "stages4",
                        "ir_level": "oplevel"},
        opcompiler_fingerprint="b" * 16,
    )


def test_lineage_id_is_deterministic_and_input_sensitive():
    base = _lineage_inputs()
    assert compute_lineage_id(**base) == compute_lineage_id(**base)
    for key, value in (("model_id", "Qwen3-30B"), ("ir_fingerprint", "c" * 64),
                       ("opcompiler_fingerprint", "d" * 16)):
        changed = dict(base, **{key: value})
        assert compute_lineage_id(**changed) != compute_lineage_id(**base)
    changed = dict(base, compile_params=dict(base["compile_params"], num_stages=8))
    assert compute_lineage_id(**changed) != compute_lineage_id(**base)
    # R1 判据：硬件参数头（pim_options 快照）任一取值变动，身份必变。
    changed = dict(base, compile_params=dict(
        base["compile_params"], pim_options={"pim_target": "pim:v2"}))
    assert compute_lineage_id(**changed) != compute_lineage_id(**base)


def test_lineage_id_is_16_hex_and_params_order_insensitive():
    lineage = compute_lineage_id(**_lineage_inputs())
    assert len(lineage) == 16
    int(lineage, 16)
    inputs = _lineage_inputs()
    reordered = dict(reversed(list(inputs["compile_params"].items())))
    flipped = dict(inputs, compile_params=reordered)
    assert compute_lineage_id(**flipped) == lineage


def test_bundle_identity_fingerprint_ignores_toolchain_metadata(
        tmp_path, monkeypatch):
    """束身份的算子编译器指纹只按内容：时间戳与路径变了不能漂移。

    需求第四章要求同一份源码与工具链在任何机器上重复编译得到同一身份；
    缓存键指纹（_compiler_fingerprint）掺 st_mtime_ns，重装工具链即变，
    不能再当束身份原料（评审 round02 问题2）。
    """
    import os

    from opcompiler_bridge import driver

    def fake_toolchain(path: str):
        tool = tmp_path / path / "triton-opt"
        tool.parent.mkdir(parents=True)
        tool.write_bytes(b"toolchain-bytes")
        return tool

    tool_a = fake_toolchain("host-a")
    tool_b = fake_toolchain("host-b")
    monkeypatch.setattr(driver, "triton_opt_path", lambda: tool_a)
    monkeypatch.setattr(driver, "_loaded_libtriton", lambda: None)
    first = driver._bundle_identity_fingerprint()
    # 跨机形态：同内容、不同路径、不同时间戳。
    monkeypatch.setattr(driver, "triton_opt_path", lambda: tool_b)
    os.utime(tool_b, ns=(0, 0))
    assert driver._bundle_identity_fingerprint() == first
    os.utime(tool_a, ns=(1, 1))
    assert driver._bundle_identity_fingerprint() == first
    # 内容变一个字节，身份原料必须变。
    tool_b.write_bytes(b"toolchain-byteS")
    assert driver._bundle_identity_fingerprint() != first


def _make_bundle(root: Path, run_tag: str = "run1") -> ProductBundle:
    return ProductBundle(root, run_tag)


def test_abort_removes_tmp_dir(tmp_path):
    bundle = _make_bundle(tmp_path)
    (bundle.dir / "a.txt").write_text("x")
    bundle.abort()
    assert not bundle.tmp_dir.exists()


def test_constructor_refuses_stale_tmp_dir(tmp_path):
    """同名临时目录已存在（上次异常中断的残留）必须显式处置，不得静默复用。"""
    stale = tmp_path / ".tmp-run1"
    stale.mkdir()
    (stale / "old.ir").write_text("上次运行的残留")
    with pytest.raises(RuntimeError, match="临时目录已存在"):
        ProductBundle(tmp_path, "run1")
    assert (stale / "old.ir").read_text() == "上次运行的残留"


def test_register_member_records_sha256(tmp_path):
    bundle = _make_bundle(tmp_path)
    (bundle.dir / "a.txt").write_text("x")
    digest = bundle.register_member("a.txt")
    assert digest == hashlib.sha256(b"x").hexdigest()


def test_link_member_links_file_into_bundle(tmp_path):
    bundle = _make_bundle(tmp_path)
    src = tmp_path / "cache" / "k.pimir"
    src.parent.mkdir()
    src.write_text("kernel")
    digest = bundle.link_member(src, Path("pimir") / "k.pimir")
    member = bundle.dir / "pimir" / "k.pimir"
    assert member.read_text() == "kernel"
    assert digest == hashlib.sha256(b"kernel").hexdigest()


def test_finalize_writes_manifest_and_renames(tmp_path):
    bundle = _make_bundle(tmp_path)
    (bundle.dir / "placement.json").write_text("{}")
    bundle.register_member("placement.json")
    final = bundle.finalize(lineage_id="deadbeefdeadbeef",
                            lineage_inputs={"model_id": "m"},
                            entry_ir="entry.ir", placement="placement.json",
                            extensions="ext.json")
    assert final == tmp_path / "deadbeefdeadbeef"
    manifest = json.loads((final / MANIFEST_NAME).read_text())
    assert manifest["complete"] is True
    assert manifest["schema_version"] == BUNDLE_SCHEMA_VERSION
    assert manifest["lineage_id"] == "deadbeefdeadbeef"
    assert manifest["lineage_inputs"] == {"model_id": "m"}
    assert manifest["placement"] == "placement.json"
    assert manifest["entry_ir"] == "entry.ir"
    assert manifest["extensions"] == "ext.json"
    assert manifest["members"]["placement.json"] == hashlib.sha256(b"{}").hexdigest()
    assert not bundle.tmp_dir.exists()


def test_finalize_refuses_existing_final_dir(tmp_path):
    bundle = _make_bundle(tmp_path)
    (bundle.dir / "a.txt").write_text("x")
    bundle.finalize(lineage_id="deadbeefdeadbeef", lineage_inputs={},
                    entry_ir="a.txt", placement="a.txt", extensions="a.txt")
    other = ProductBundle(tmp_path, "run2")
    (other.dir / "a.txt").write_text("x")
    with pytest.raises(RuntimeError, match="deadbeefdeadbeef"):
        other.finalize(lineage_id="deadbeefdeadbeef", lineage_inputs={},
                       entry_ir="a.txt", placement="a.txt", extensions="a.txt")
    assert not other.tmp_dir.exists()


def _collect_case(tmp_path: Path) -> Path:
    """一份带真实 pimir 文件与 sha256 的 placement.json。"""
    cache = tmp_path / "cache"
    cache.mkdir(exist_ok=True)
    (cache / "1.pimir.mlir").write_text("K1")
    (cache / "3.pimir.mlir").write_text("K3")
    placement = tmp_path / "placement.json"
    placement.write_text(json.dumps({"operators": {
        "1": {"pimir_path": str(cache / "1.pimir.mlir"),
              "pimir_sha256": hashlib.sha256(b"K1").hexdigest()},
        "3": {"pimir_path": str(cache / "3.pimir.mlir"),
              "pimir_sha256": hashlib.sha256(b"K3").hexdigest()},
        "2": {"op_type": "SILU"},
    }}))
    return placement


def test_collect_pimir_members_links_and_verifies(tmp_path):
    from scripts.run_full_pipeline import _collect_pimir_members

    bundle = ProductBundle(tmp_path / "products", "run1")
    _collect_pimir_members(bundle, _collect_case(tmp_path))
    assert (bundle.dir / "pimir" / "1.pimir.mlir").read_text() == "K1"
    assert (bundle.dir / "pimir" / "3.pimir.mlir").read_text() == "K3"
    assert bundle._members["pimir/1.pimir.mlir"] == hashlib.sha256(b"K1").hexdigest()
    assert "pimir/3.pimir.mlir" in bundle._members


def test_collect_pimir_members_rejects_hash_mismatch(tmp_path):
    from scripts.run_full_pipeline import StepFailed, _collect_pimir_members

    bundle = ProductBundle(tmp_path / "products", "run1")
    placement = _collect_case(tmp_path)
    data = json.loads(placement.read_text())
    data["operators"]["3"]["pimir_sha256"] = "0" * 64
    placement.write_text(json.dumps(data))
    with pytest.raises(StepFailed, match="sha256"):
        _collect_pimir_members(bundle, placement)


def test_collect_pimir_members_rejects_missing_source(tmp_path):
    from scripts.run_full_pipeline import StepFailed, _collect_pimir_members

    bundle = ProductBundle(tmp_path / "products", "run1")
    placement = _collect_case(tmp_path)
    (tmp_path / "cache" / "3.pimir.mlir").unlink()
    with pytest.raises(StepFailed, match="3.pimir.mlir"):
        _collect_pimir_members(bundle, placement)


def _finalize_case_bundle(tmp_path: Path) -> Path:
    """走真实 finalize 产出一份三成员束，供读取方核对身份等式。"""
    bundle = ProductBundle(tmp_path / "products", "run1")
    (bundle.dir / "m.ir").write_text('{"operators": []}')
    (bundle.dir / "m_placement.json").write_text("{}")
    (bundle.dir / "m_ext.json").write_text("{}")
    for name in ("m.ir", "m_placement.json", "m_ext.json"):
        bundle.register_member(name)
    inputs = _lineage_inputs()
    return bundle.finalize(
        lineage_id=compute_lineage_id(**inputs), lineage_inputs=inputs,
        entry_ir="m.ir", placement="m_placement.json", extensions="m_ext.json")


def _rewrite_manifest(bundle_dir: Path, change) -> None:
    manifest = json.loads((bundle_dir / MANIFEST_NAME).read_text())
    change(manifest)
    (bundle_dir / MANIFEST_NAME).write_text(json.dumps(manifest))


def test_load_product_manifest_accepts_intact_bundle(tmp_path):
    from genesim_bridge.product_bundle import load_product_manifest

    final = _finalize_case_bundle(tmp_path)
    assert load_product_manifest(final)["lineage_id"] == final.name


def test_load_product_manifest_rejects_missing_manifest(tmp_path):
    from genesim_bridge.product_bundle import load_product_manifest

    with pytest.raises(RuntimeError, match="清单"):
        load_product_manifest(tmp_path / "products" / "nowhere")


def test_load_product_manifest_rejects_renamed_dir(tmp_path):
    from genesim_bridge.product_bundle import load_product_manifest

    final = _finalize_case_bundle(tmp_path)
    moved = final.parent / f"renamed-{final.name}"
    final.rename(moved)
    with pytest.raises(RuntimeError, match="lineage_id"):
        load_product_manifest(moved)


def test_load_product_manifest_rejects_incomplete_manifest(tmp_path):
    from genesim_bridge.product_bundle import load_product_manifest

    final = _finalize_case_bundle(tmp_path)
    _rewrite_manifest(final, lambda m: m.__setitem__("complete", False))
    with pytest.raises(RuntimeError, match="complete"):
        load_product_manifest(final)


def test_load_product_manifest_rejects_recomputed_lineage(tmp_path):
    """身份原料被改而 lineage_id 没跟着变时，重算等式必须拦下。"""
    from genesim_bridge.product_bundle import load_product_manifest

    final = _finalize_case_bundle(tmp_path)
    _rewrite_manifest(final, lambda m:
                      m["lineage_inputs"]["compile_params"].__setitem__(
                          "num_stages", 8))
    with pytest.raises(RuntimeError, match="重算"):
        load_product_manifest(final)


def test_load_product_manifest_rejects_tampered_member(tmp_path):
    from genesim_bridge.product_bundle import load_product_manifest

    final = _finalize_case_bundle(tmp_path)
    (final / "m.ir").write_text('{"operators": [1]}')
    with pytest.raises(RuntimeError, match="哈希"):
        load_product_manifest(final)


def test_load_product_manifest_rejects_missing_member_file(tmp_path):
    from genesim_bridge.product_bundle import load_product_manifest

    final = _finalize_case_bundle(tmp_path)
    (final / "m_ext.json").unlink()
    with pytest.raises(RuntimeError, match="缺失"):
        load_product_manifest(final)


def test_load_product_manifest_rejects_unregistered_entry(tmp_path):
    """finalize 不核存在性：清单点名的关键产物没登记为成员时读取方拒绝。"""
    from genesim_bridge.product_bundle import load_product_manifest

    bundle = ProductBundle(tmp_path / "products", "run2")
    (bundle.dir / "m.ir").write_text("{}")
    bundle.register_member("m.ir")
    inputs = _lineage_inputs()
    final = bundle.finalize(
        lineage_id=compute_lineage_id(**inputs), lineage_inputs=inputs,
        entry_ir="ghost.ir", placement="m.ir", extensions="m.ir")
    with pytest.raises(RuntimeError, match="成员"):
        load_product_manifest(final)
