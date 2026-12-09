"""精化产物（refine_ir_with_flagtree 的输出 IR）的内容寻址身份。

round07 问题4 的根因修复：精化复用判据曾是「算子编号序列一致」，把
「编号相同」误当成「成本场景相同」——同编号异内容 IR、换画像、换放置
都会静默复用陈旧成本。这里把决定精化产物内容的全部输入按字节摘要成
一份身份清单，随产物落盘（<out-ir>.refine_identity.json）；复用必须
清单逐项一致，否则重精化。主全流程（run_full_pipeline）与 run_all
共用这一套身份生成与校验逻辑。

round08 问题3 补全工具链面：真正决定成本的调用链经 cost_extractor 进
opcompiler_bridge.driver.compile_op，FlagTree 的 triton-opt/mlir-translate
与 gcc 都在链上——「输入文件相同」不等于「成本生成器相同」，工具选择
（FLAGTREE_PREFIX）与工具内容一并进身份。round09 问题2 再补两面：成本
契约源码（contracts/，经 op_classify 与 driver 直接决定算子展开）复用
驱动的编译器内容摘要一并入身份；清单除输入身份外还落产物内容摘要与
sidecar 绑定路径，复用判据核对产物本体——被篡改或换绑的输出 IR 与
sidecar 不再被判可复用。
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from genesim_bridge.paths import flagtree_prefix, genesim_root

# 精化入口脚本在 genesim 仓。
_REFINE_SCRIPT = "scripts/refine_ir_with_flagtree.py"


def _file_sha256(path: Path | None) -> str | None:
    """文件内容摘要；None 表示该输入本次未提供。"""
    if path is None:
        return None
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def _tool_sha256() -> str:
    """精化工具链内容身份：入口脚本 + 编译器源码摘要 + FlagTree 工具。

    覆盖实际成本生成调用图的全部源码（round08 问题3/round09 问题2）：
    refine 脚本、驱动 `_graph_source_digest` 已覆盖的 contracts/graph/
    comm/memory/runtime/opcompiler_bridge/genesim_bridge 全部源码与
    paths.json（按目录枚举曾漏掉 contracts/op_semantics.py 这类直接
    决定算子展开的成本契约）、FlagTree 工具选择（prefix 路径）与
    triton-opt/mlir-translate/gcc 的文件内容。工具解析复用
    opcompiler_bridge.driver 的选择逻辑但只读文件——--check-fresh 只读
    身份，不为计算摘要初始化另一套运行环境（不 import triton、不动
    CPATH）。进程内加载的 libtriton 随运行环境漂移（K6 共享缓存状态
    面），不作为落盘身份。工具内容在一个进程内只读一次（与驱动的
    _tool_identity 同语义：工具变化必须新起进程）。
    """
    digest = hashlib.sha256()
    script = Path(genesim_root()) / _REFINE_SCRIPT
    digest.update(script.read_bytes() if script.is_file() else b"missing")
    from opcompiler_bridge.driver import _graph_source_digest
    digest.update(_graph_source_digest().encode())
    try:
        digest.update(str(flagtree_prefix()).encode())
    except Exception:
        digest.update(b"flagtree-prefix-missing")
    # 只取工具的文件选择与内容；_gcc 可能解析失败（None 也进身份）。
    from opcompiler_bridge.driver import (
        _gcc, _mlir_translate, triton_opt_path as _triton_opt)
    for tool in (_triton_opt(), _mlir_translate(), _gcc()):
        digest.update(str(tool).encode() if tool is not None else b"none")
        digest.update(tool.read_bytes()
                      if tool is not None and tool.is_file() else b"missing")
    return digest.hexdigest()


def refine_identity(ir_path: Path, *, seq_len: int, ir_level: str,
                     profile: Path | None = None,
                     placement: Path | None = None,
                     fusion_from: Path | None = None) -> dict:
    """精化产物的完整输入身份：源 IR、画像、放置、融合清单、口径与工具。"""
    return {
        "schema_version": 1,
        "ir_sha256": _file_sha256(Path(ir_path)),
        "profile_sha256": _file_sha256(Path(profile) if profile else None),
        "placement_sha256": _file_sha256(Path(placement) if placement else None),
        "fusion_from_sha256": _file_sha256(
            Path(fusion_from) if fusion_from else None),
        "seq_len": int(seq_len),
        "ir_level": str(ir_level),
        "tool_sha256": _tool_sha256(),
    }


def _manifest_path(out_ir_path: Path) -> Path:
    return Path(out_ir_path).with_name(
        Path(out_ir_path).name + ".refine_identity.json")


def write_refine_identity(out_ir_path: Path, sidecar_path: Path,
                          identity: dict) -> None:
    """精化成功后把输入身份与产物摘要随产物落盘（含 sidecar 绑定路径）。"""
    payload = dict(identity)
    payload["sidecar"] = str(Path(sidecar_path))
    # 产物内容摘要（round09 问题2）：复用判据据此核对产物本体，被篡改
    # 或换绑的输出 IR/sidecar 不再被判可复用。
    payload["out_ir_sha256"] = _file_sha256(Path(out_ir_path))
    payload["sidecar_sha256"] = _file_sha256(Path(sidecar_path))
    target = _manifest_path(out_ir_path)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def refine_identity_matches(out_ir_path: Path, sidecar_path: Path,
                             identity: dict) -> bool:
    """产物是否可按给定身份复用：清单在、逐项一致、产物与 sidecar 都在。

    任何一项不满足都返回 False（调用方重精化）。除输入清单逐项一致外，
    还核对产物绑定（round09 问题2）：清单记录的 sidecar 路径与本次要比
    对的路径一致，且输出 IR 与 sidecar 的当前内容摘要都与清单一致——
    「输入相同」不等于「产物没被换过」。
    """
    out_ir_path = Path(out_ir_path)
    sidecar_path = Path(sidecar_path)
    manifest = _manifest_path(out_ir_path)
    if not (out_ir_path.is_file() and sidecar_path.is_file()
            and manifest.is_file()):
        return False
    try:
        recorded = json.loads(manifest.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    if not all(recorded.get(key) == value for key, value in identity.items()):
        return False
    return (recorded.get("sidecar") == str(sidecar_path)
            and recorded.get("out_ir_sha256") == _file_sha256(out_ir_path)
            and recorded.get("sidecar_sha256") == _file_sha256(sidecar_path))
