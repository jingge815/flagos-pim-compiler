"""编译产物束：束身份计算与束写盘。

一次编译的全部产物收进一个以内容哈希（lineage_id）命名的目录，
完成后原子改名生效；加载方按束清单核对身份等式后整体读取。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

# 清单格式版本：身份原料或字段结构变化时递增，旧束读取即拒。
BUNDLE_SCHEMA_VERSION = 1

MANIFEST_NAME = "bundle.json"


def compute_lineage_id(model_id: str, ir_fingerprint: str, compile_params: dict,
                       opcompiler_fingerprint: str) -> str:
    """按五类身份原料计算束身份，返回 16 位十六进制串。

    身份原料经 sort_keys 规范化序列化后取 sha256，任何一项变化都会
    产生不同的束身份；compile_params 的键序不影响结果。
    """
    payload = json.dumps({
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "model_id": model_id,
        "ir_fingerprint": ir_fingerprint,
        "compile_params": compile_params,
        "opcompiler_fingerprint": opcompiler_fingerprint,
    }, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_product_manifest(bundle_dir: Path) -> dict:
    """核对束身份等式后返回清单，任何一项不符抛 RuntimeError。

    等式：目录名 == 清单 lineage_id == 按 lineage_inputs 重算的身份；
    同时 schema 版本匹配、complete 为真、清单点名的关键产物已登记为成员、
    每个成员文件存在且 sha256 一致。
    """
    manifest_path = Path(bundle_dir) / MANIFEST_NAME
    if not manifest_path.is_file():
        raise RuntimeError(f"产物束没有清单：{manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != BUNDLE_SCHEMA_VERSION:
        raise RuntimeError(
            f"束清单 schema_version={manifest.get('schema_version')} "
            f"不是本工具支持的 {BUNDLE_SCHEMA_VERSION}：{manifest_path}")
    if manifest.get("complete") is not True:
        raise RuntimeError(f"产物束不完整（complete != true）：{manifest_path}")
    lineage_id = manifest.get("lineage_id")
    if not lineage_id or Path(bundle_dir).name != lineage_id:
        raise RuntimeError(
            f"束目录名 {Path(bundle_dir).name!r} 与清单 lineage_id "
            f"{lineage_id!r} 不一致：{manifest_path}")
    inputs = manifest.get("lineage_inputs") or {}
    try:
        recomputed = compute_lineage_id(
            model_id=inputs["model_id"],
            ir_fingerprint=inputs["ir_fingerprint"],
            compile_params=inputs["compile_params"],
            opcompiler_fingerprint=inputs["opcompiler_fingerprint"])
    except KeyError as exc:
        raise RuntimeError(
            f"束清单 lineage_inputs 缺字段 {exc}：{manifest_path}") from exc
    if recomputed != lineage_id:
        raise RuntimeError(
            f"束身份重算不符：清单 {lineage_id}，按 lineage_inputs 重算得 "
            f"{recomputed}：{manifest_path}")
    members = manifest.get("members") or {}
    for name in (manifest.get("placement"), manifest.get("entry_ir"),
                 manifest.get("extensions")):
        if not name or name not in members:
            raise RuntimeError(
                f"束清单关键产物 {name!r} 未登记为成员：{manifest_path}")
    for rel, digest in members.items():
        path = Path(bundle_dir) / rel
        if not path.is_file():
            raise RuntimeError(f"束成员文件缺失：{path}")
        actual = _file_sha256(path)
        if actual != digest:
            raise RuntimeError(
                f"束成员 {rel} 哈希不符：清单 {digest}，实际 {actual}："
                f"{manifest_path}")
    return manifest


class ProductBundle:
    """束写盘句柄：产物先落临时目录，finalize 原子改名生效，abort 清理。"""

    def __init__(self, root: Path, run_tag: str) -> None:
        self.root = root
        self.tmp_dir = root / f".tmp-{run_tag}"
        # 同名临时目录意味着上次同运行号的异常中断残留：静默复用会把旧文件
        # 混进新束，必须显式处置后重跑。
        if self.tmp_dir.exists():
            raise RuntimeError(
                f"束临时目录已存在：{self.tmp_dir}。上次运行可能异常中断，"
                "请确认内容后删除再重跑。")
        self.tmp_dir.mkdir(parents=True)
        self._members: dict[str, str] = {}

    @property
    def dir(self) -> Path:
        """产物步骤的输出目录，即改名前的临时目录。"""
        return self.tmp_dir

    def register_member(self, rel: str) -> str:
        """登记一个已落盘的束内成员，返回其 sha256。"""
        digest = _file_sha256(self.tmp_dir / rel)
        self._members[rel] = digest
        return digest

    def link_member(self, src: Path, rel: str | Path) -> str:
        """把束外文件收进束内（硬链接优先，跨文件系统回退复制），返回 sha256。"""
        rel = Path(rel).as_posix()
        target = self.tmp_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, target)
        except OSError:
            shutil.copy2(src, target)
            print(f"产物束：{src} 与束根跨文件系统，已回退为复制")
        return self.register_member(rel)

    def finalize(self, *, lineage_id: str, lineage_inputs: dict, entry_ir: str,
                 placement: str, extensions: str) -> Path:
        """写束清单并原子改名生效，返回束目录；目标已存在时报错并清理。"""
        final_dir = self.root / lineage_id
        if final_dir.exists():
            shutil.rmtree(self.tmp_dir)
            raise RuntimeError(
                f"产物束 {final_dir} 已存在：同一身份的束只会编译一次，"
                "请人工确认后处置旧束目录")
        manifest = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "complete": True,
            "lineage_id": lineage_id,
            "lineage_inputs": lineage_inputs,
            "placement": placement,
            "extensions": extensions,
            "entry_ir": entry_ir,
            "members": dict(self._members),
        }
        (self.tmp_dir / MANIFEST_NAME).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        os.replace(self.tmp_dir, final_dir)
        return final_dir

    def abort(self) -> None:
        """清理临时目录，失败不出束。"""
        shutil.rmtree(self.tmp_dir, ignore_errors=True)


def _file_sha256(path: Path) -> str:
    """流式计算文件 sha256，与 placement_export 的同名辅助语义一致。"""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
