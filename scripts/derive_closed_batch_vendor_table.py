#!/usr/bin/env python3
"""派生合批组大小 G 的厂商代价表（设计 4.9）。

以 in256 pp1 代价表为底：解码档逐算子周期取自 G 行解码原始表并按层内
序号复制到其余各层；预填充档周期逐算子乘以 G，形状改为 (kv_slots=256,
query_tokens=G*256)；provenance 挂上解码原始表与派生记录，opcompiler
身份从本泳道放置产物重新取。输出仍是 vendor-phase-v3。

用法：
    python scripts/derive_closed_batch_vendor_table.py \\
        --base <in256 pp1 表> --decode <G 行解码原始表> \\
        --ir <model.ir> --placement <放置 sidecar> --bundle <解码 bundle> \\
        --group G --out <输出文件>
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts.vendor_phase import (
    SCHEMA_VERSION, split_phase_key, validate_sidecar_schema,
    write_sidecar_atomic)

_CYCLE_FIELDS = ("engine_cycles", "compute_cycles", "dma_cycles")


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _layer_blocks(ir: dict) -> list[list[int]]:
    """每层主体算子的 op_id 列表（按层内序号）。

    有 QUANT 边界时按 QUANT 之间的长度切出主体：层 0 的模型出入口、末层
    的最终归一化与出口不算主体；假表没有 QUANT 且各层等长时整组即主体。
    """
    operators = {op["op_id"]: op for op in ir["operators"]}
    subgraphs = ir.get("subgraphs") or []
    if not subgraphs:
        raise RuntimeError("IR 缺少 subgraphs，无法按层内序号定位算子")
    quants = sorted(op_id for op_id, op in operators.items()
                    if op["op_type"] == "QUANT")
    if len(quants) >= 2:
        body_len = quants[1] - quants[0]
        quant_set = set(quants)
        blocks = []
        for group in subgraphs:
            start = next((index for index, op_id in enumerate(group)
                          if op_id in quant_set), None)
            if start is not None and start + body_len <= len(group):
                blocks.append(list(group[start:start + body_len]))
            elif len(group) == body_len:
                blocks.append(list(group))
            else:
                raise RuntimeError(
                    f"层子图 {group[:4]}... 找不到长度 {body_len} 的主体")
        return blocks
    lengths = {len(group) for group in subgraphs}
    if len(lengths) != 1:
        raise RuntimeError(
            f"IR 没有 QUANT 边界且各层长度不一 {sorted(lengths)}，"
            "无法按层内序号对齐")
    return [list(group) for group in subgraphs]


def _apply_decode_source(dst: dict, src: dict) -> None:
    """把源条目的解码档周期与引用写到目的条目，保留目的条目的预填充档。"""
    stages = dst.setdefault("stages", {})
    src_stages = src.get("stages") or {}
    if "decode" in src_stages:
        stages["decode"] = copy.deepcopy(src_stages["decode"])
    else:
        stages.pop("decode", None)
    old_refs = dst.get("vendor_layers") or []
    kept = [ref for ref in old_refs
            if split_phase_key(ref["phase"])[0] != "decode"]
    src_refs = src.get("vendor_layers") or []
    added = [copy.deepcopy(ref) for ref in src_refs
             if split_phase_key(ref["phase"])[0] == "decode"]
    refs = sorted(kept + added, key=lambda ref: ref["phase"])
    if refs or "vendor_layers" in dst:
        dst["vendor_layers"] = refs
    src_price = src.get("price") or {}
    src_terms = src_price.get("stages") if isinstance(src_price, dict) else None
    if isinstance(src_terms, dict) and "decode" in src_terms:
        price = dst.setdefault("price", {})
        price.setdefault("stages", {})["decode"] = copy.deepcopy(
            src_terms["decode"])


def _scale_prefill(table: dict, group: int) -> None:
    """预填充档周期按组大小线性合成：逐算子与逐 vendor_phases 条目同乘 G。"""
    for entry in table["vendor_phases"].values():
        if entry.get("stage") != "prefill":
            continue
        for key in _CYCLE_FIELDS:
            entry[key] = float(entry[key]) * group
    for op in table["operators"].values():
        prefill = (op.get("stages") or {}).get("prefill")
        if prefill is not None:
            for key in _CYCLE_FIELDS:
                prefill[key] = float(prefill[key]) * group
        price = op.get("price")
        terms = price.get("stages") if isinstance(price, dict) else None
        term = terms.get("prefill") if isinstance(terms, dict) else None
        if isinstance(term, dict) and "compute_cycles" in term:
            term["compute_cycles"] = float(term["compute_cycles"]) * group


def derive_table(
    base: dict, decode_raw: dict, ir: dict, placement: dict,
    bundle: Path, group: int, *,
    base_path: Path | None = None, decode_path: Path | None = None,
) -> dict:
    """派生一份组大小为 group 的厂商代价表并返回。"""
    if isinstance(group, bool) or not isinstance(group, int) or group < 1:
        raise ValueError(f"组大小必须是正整数，收到 {group!r}")
    for name, table in (("底表", base), ("解码原始表", decode_raw)):
        if table.get("schema_version") != SCHEMA_VERSION:
            raise RuntimeError(
                f"{name} 的 schema_version 不是 {SCHEMA_VERSION}："
                f"{table.get('schema_version')!r}")
    raw_gaps = (decode_raw.get("coverage") or {}).get("gaps") or []
    if raw_gaps:
        raise RuntimeError(
            f"解码原始表仍有 {len(raw_gaps)} 条 coverage.gaps，"
            "不能作为派生来源")

    out = copy.deepcopy(base)
    blocks = _layer_blocks(ir)
    raw_ops = decode_raw["operators"]
    source_ids: dict[int, int] = {}
    first_block = blocks[0]
    for op_id in first_block:
        if str(op_id) not in raw_ops:
            raise RuntimeError(f"解码原始表缺少第 0 层算子 {op_id}")
    for block in blocks:
        for index, op_id in enumerate(block):
            source_ids[op_id] = first_block[index]
    in_blocks = set(source_ids)
    for raw_op_id in raw_ops:
        op_id = int(raw_op_id)
        if op_id not in in_blocks:
            source_ids[op_id] = op_id

    for op_id, raw_op_id in source_ids.items():
        dst = out["operators"].get(str(op_id))
        if dst is None:
            continue
        src = raw_ops.get(str(raw_op_id))
        if src is None:
            if (dst.get("stages") or {}).get("decode"):
                raise RuntimeError(
                    f"算子 {op_id} 缺解码档来源（原始表无 {raw_op_id}）")
            continue
        _apply_decode_source(dst, src)

    decode_phases = {
        key: copy.deepcopy(value)
        for key, value in decode_raw["vendor_phases"].items()
        if split_phase_key(key)[0] == "decode"
    }
    out["vendor_phases"] = {
        key: copy.deepcopy(value)
        for key, value in base["vendor_phases"].items()
        if split_phase_key(key)[0] != "decode"
    }
    out["vendor_phases"].update(decode_phases)
    _scale_prefill(out, group)

    # provenance：顶层单值来源（包、M1、M3、配置与硬件）统一取自
    # G 行解码原始表；底表预填充来源完整放进 derivation 的预填充来源项。
    raw_provenance = decode_raw.get("provenance")
    if not isinstance(raw_provenance, dict):
        raise RuntimeError("解码原始表缺少 provenance 对象")
    raw_staged = raw_provenance.get("staged_profiles")
    if not isinstance(raw_staged, list):
        raise RuntimeError("解码原始表的 provenance.staged_profiles 必须是数组")
    raw_decode = next(
        (item for item in raw_staged if item.get("stage") == "decode"), None)
    if raw_decode is None:
        raise RuntimeError("解码原始表的 staged_profiles 缺少 decode 档")
    decode_shape = dict(raw_decode["shape"])
    if decode_shape.get("query_tokens") != group:
        raise RuntimeError(
            f"解码原始表的形状 query_tokens={decode_shape.get('query_tokens')}"
            f" 与组大小 {group} 不一致")
    base_provenance = base.get("provenance") or {}
    base_prefill = next(
        item for item in base_provenance["staged_profiles"]
        if item.get("stage") == "prefill")
    prefill_item = copy.deepcopy(base_prefill)
    prefill_item["shape"] = {
        **base_prefill["shape"],
        "query_tokens": int(base_prefill["shape"]["query_tokens"]) * group,
    }
    out["provenance"] = copy.deepcopy(raw_provenance)
    out["provenance"]["staged_profiles"] = [
        copy.deepcopy(raw_decode), prefill_item]
    out["provenance"]["shape"] = dict(decode_shape)

    from scripts.export_phase_costs import _opcompiler_identity

    out["provenance"]["opcompiler"] = _opcompiler_identity(
        Path(bundle), placement)
    prefill_provenance = {
        key: copy.deepcopy(base_provenance[key])
        for key in ("gml_bundle", "profile_json", "main_log",
                    "configuration", "hardware_context", "evidence_chain",
                    "shape")
        if key in base_provenance
    }
    out["provenance"]["derivation"] = {
        "source_base_table": (
            {"path": str(Path(base_path).resolve()),
             "sha256": _sha256(Path(base_path))}
            if base_path is not None else None),
        "source_decode_table": (
            {"path": str(Path(decode_path).resolve()),
             "sha256": _sha256(Path(decode_path))}
            if decode_path is not None else None),
        "group": group,
        "prefill_scale": group,
        "decode_source": "G 行解码原始表按层内序号复制到其余各层",
        "prefill_source": "底表逐算子周期乘以组大小 G",
        "prefill_base_provenance": prefill_provenance,
    }
    coverage = out.setdefault("coverage", {})
    coverage["gaps"] = []
    coverage["stages_present"] = ["decode", "prefill"]
    coverage["vendor_layers"] = len(out["vendor_phases"])
    validate_sidecar_schema(out)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="in256 pp1 底表")
    parser.add_argument("--decode", required=True, help="G 行解码原始表")
    parser.add_argument("--ir", required=True, help="模型 IR（含 subgraphs）")
    parser.add_argument("--placement", required=True, help="本泳道放置 sidecar")
    parser.add_argument("--bundle", required=True, help="G 行解码图 bundle 目录")
    parser.add_argument("--group", required=True, type=int, help="组大小 G")
    parser.add_argument("--out", default=None, help="输出文件路径")
    args = parser.parse_args(argv)
    try:
        base_path = Path(args.base)
        decode_path = Path(args.decode)
        base = json.loads(base_path.read_text())
        decode_raw = json.loads(decode_path.read_text())
        ir = json.loads(Path(args.ir).read_text())
        placement = json.loads(Path(args.placement).read_text())
        table = derive_table(
            base, decode_raw, ir, placement, Path(args.bundle), args.group,
            base_path=base_path, decode_path=decode_path)
    except (ValueError, RuntimeError, OSError, json.JSONDecodeError,
            KeyError, StopIteration) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1
    out_path = Path(args.out) if args.out else (
        Path(__file__).resolve().parent.parent.parent / "genesim" / "models"
        / f"llama2_7b_vendor_phase_in256_pp1_b{args.group}.json")
    write_sidecar_atomic(out_path, table)
    print(f"已派生组大小 {args.group} 的厂商代价表：{out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
