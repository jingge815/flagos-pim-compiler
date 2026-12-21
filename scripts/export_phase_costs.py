#!/usr/bin/env python3
"""采集厂商 phase 代价并建立原始算子映射，组装 vendor phase sidecar（设计 4.1/4.2）。

输入：同源 gml bundle、GS 编译器 profile JSON（M1）、同次运行 main.log（M3）、
genesim 的 pimir.ir 与放置 sidecar。输出：一份自描述 sidecar JSON
（schema 见 contracts/vendor_phase.py），落 genesim 可读路径。

用法（先 source paths.json 里的 pytorch_env_script）：

    python scripts/export_phase_costs.py \
        --bundle <bundle_dir> --profile-json <M1> --main-log <M3> \
        --ir <genesim>/models/llama2_7b_pimir.ir \
        --placement <genesim>/models/llama2_7b_tp16_pp4_placement.json \
        --out <genesim>/models/llama2_7b_vendor_phase.json

    # 冻结基准重放：同一组输入再跑一次加 --self-check，与快照逐字节比对
    python scripts/export_phase_costs.py ... --out <快照> --self-check
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts.vendor_phase import (SCHEMA_VERSION, phase_key,
                                    validate_sidecar_schema,
                                    write_sidecar_atomic)
from genesim_bridge import phase_mapping, vendor_phase_costs


def _measured_gml(bundle: Path, model_path: str) -> Path:
    """按 profile 的 model path 图名段在 bundle 里定位实测子图的 gml 文本。"""
    manifest = json.loads((bundle / "bundle.json").read_text())
    segment = None
    for candidate in re.findall(r"model_layers_[^/]+|llama_lm_head",
                                model_path):
        segment = candidate
    for graph in manifest.get("graphs", []):
        directory = str(graph.get("directory", ""))
        if segment and segment in directory:
            gml_path = bundle / directory / "relay2gml_graph.gml"
            if not gml_path.is_file():
                raise RuntimeError(f"bundle 子图缺 gml 文本：{gml_path}")
            return gml_path
    raise RuntimeError(
        f"bundle {bundle} 里找不到含 {segment} 的子图，无法定位实测 gml。")


def _collect_one_pass(bundle: Path, profile_json: Path, main_log: Path,
                      ir: Dict[str, Any], placement: Dict[str, Any],
                      *, aggregate: str,
                      expected_frequency_mhz: float | None = None,
                      allow_formula: bool = False
                      ) -> Dict[str, Any]:
    """采集+映射一个 stage 的 profile，返回 collected 与 mapped。"""
    for path in (profile_json, main_log):
        if not Path(path).is_file():
            raise RuntimeError(f"输入不存在：{path}")
    collected = vendor_phase_costs.collect_phase_costs(
        bundle, profile_json, main_log, aggregate=aggregate,
        expected_frequency_mhz=expected_frequency_mhz)
    gml_path = _measured_gml(bundle, json.loads(
        profile_json.read_text())["configuration"]["model path"])
    mapped = phase_mapping.map_operators(
        collected["vendor_phases"], collected["layer_parameters"],
        gml_path, ir, placement, aggregate=aggregate,
        allow_formula=allow_formula,
        layer_input_dims=collected["layer_input_dims"],
        layer_output_dims=collected["layer_output_dims"])
    return {"collected": collected, "mapped": mapped}


def _merge_passes(passes: list[Dict[str, Any]]) -> Dict[str, Any]:
    """把各档（decode/prefill）采集映射结果合并成一份 sidecar。

    vendor_phases 与 operators[*].vendor_layers 的 phase 字段同用
    "<stage>/<层名>" 规范键（contracts.vendor_phase.phase_key，引用闭合由
    schema 校验把关）；单档与多档走同一路径（v2 起单档也是规范键，形状
    身份与逐档 provenance 结构一致）。operators 按 op_id 合并 stages，
    coverage 以首档（decode）为基准、gaps 取并集、vendor_layers 计全档；
    staged_profiles 逐档记录配置、硬件上下文、形状与 M1/M3 摘要，异频/
    异规格在 schema 校验被拒。
    """
    operators: Dict[str, Any] = {}
    for single in passes:
        stage = next(iter(single["collected"]["vendor_phases"]
                          .values()))["stage"]
        for op_id, entry in single["mapped"]["operators"].items():
            current = operators.setdefault(op_id, dict(entry))
            # 本档引用是裸层名 → 本档规范键；current 里保留此前档的
            # 规范键引用，两者合并即该算子跨档的全部引用。
            staged_refs = [dict(ref, phase=phase_key(stage, ref["phase"]))
                           for ref in entry["vendor_layers"]]
            merged = {ref["phase"]: ref
                      for ref in current["vendor_layers"]
                      if "/" in ref["phase"]}
            for ref in staged_refs:
                merged.setdefault(ref["phase"], ref)
            current["vendor_layers"] = sorted(merged.values(),
                                              key=lambda ref: ref["phase"])
            for agg_stage, agg in entry["stages"].items():
                current["stages"][agg_stage] = agg
            if entry.get("join") == "formula":
                # 公式条目逐档合并，参考层名换成本档的规范键
                price = current.setdefault(
                    "price", {**entry["price"], "stages": {}})
                price["stages"].update({
                    agg_stage: {**term, "reference": [
                        phase_key(agg_stage, name)
                        for name in term["reference"]]}
                    for agg_stage, term in entry["price"]["stages"].items()})
    vendor_phases: Dict[str, Any] = {}
    for single in passes:
        for name, phase in single["collected"]["vendor_phases"].items():
            vendor_phases[phase_key(phase["stage"], name)] = phase
    primary_cov = passes[0]["mapped"]["coverage"]
    # gaps 按 (op_id, reason) 去重合并：跨档重放的同一缺口只记一次，
    # 但同档内多条 op_id=None 的组级缺口（如不同 DQ 组各自缺证据）互不
    # 覆盖（round11 问题1：按 op_id 单键去重会把它们折叠成最后一条）。
    gaps_by_key = {}
    for single in passes:
        for gap in single["mapped"]["coverage"].get("gaps") or []:
            gaps_by_key[(gap.get("op_id"), gap.get("reason"))] = gap
    stages_present = sorted({
        stage
        for single in passes
        for stage in (
            e["stage"] for e in single["collected"]["vendor_phases"]
            .values())})
    # 覆盖完整性按「算子 × 档位」判定（round09 问题3）：某档映射缺一个
    # 算子（该档进 gaps）时不得产出「算子只覆盖单档」的 sidecar——缺档
    # 会把失败推迟到运行时选档，导出即报错。
    for op_id, entry in operators.items():
        if entry.get("join") in ("absorbed", "view"):
            continue
        covered = (entry["price"]["stages"]
                   if entry.get("join") == "formula"
                   else entry.get("stages") or {})
        missing = sorted(set(stages_present) - set(covered))
        if missing:
            raise RuntimeError(
                f"算子 {op_id} 只在 {sorted(entry.get('stages') or {})} 档"
                f"取得实测映射，缺 {missing} 档：多档导出要求每个可映射"
                "算子在全部登记档位都有编译数据，请核对缺档 pass 的 "
                "coverage.gaps 并补齐该档采集")
    coverage = {
        **primary_cov,
        "vendor_layers": len(vendor_phases),
        "task_residual_cycles": passes[0]["collected"]
        ["task_residual_cycles"],
        "aggregate_residual": passes[0]["collected"]["aggregate_residual"],
        "gaps": list(gaps_by_key.values()),
        "stages_present": stages_present,
    }
    provenance = dict(passes[0]["collected"]["provenance"])
    provenance["staged_profiles"] = [
        {"stage": next(iter(single["collected"]["vendor_phases"]
                            .values()))["stage"],
         "profile_json": single["collected"]["provenance"]
         .get("profile_json"),
         "main_log": single["collected"]["provenance"].get("main_log"),
         "configuration": single["collected"]["provenance"]
         .get("configuration"),
         "hardware_context": single["collected"]["provenance"]
         .get("hardware_context"),
         "shape": single["collected"]["provenance"].get("shape")}
        for single in passes]
    return {
        "schema_version": SCHEMA_VERSION,
        "provenance": provenance,
        "vendor_phases": vendor_phases,
        "operators": operators,
        "coverage": coverage,
    }


def build_sidecar(bundles: list[Path], profile_jsons: list[Path],
                  main_logs: list[Path],
                  ir_path: Path, placement_path: Path, *,
                  aggregate: str = "sum",
                  expected_frequency_mhz: float | None = None,
                  allow_formula: bool = False
                  ) -> Dict[str, Any]:
    """跑完整采集+映射流水，返回通过 schema 校验的 sidecar dict。

    profile_jsons/main_logs/bundles 一一对应；多组时每组是一个 stage 的
    同源编译产物（如 decode + prefill 各一份），按 stage 合并。bundles 只
    给一个时全部 pass 共用（既有单 bundle 行为）；补编异窗口档位时每个
    pass 用产出该 M1 的 bundle（一个包内只允许一种编译窗口）。provenance
    绑定算子编译身份（放置 sidecar 的逐算子 pimir_sha256 集合 + bundle
    的 opcompiler_revision），genesim 装载时与实际执行的放置交叉校验。
    """
    if not profile_jsons or len(profile_jsons) != len(main_logs):
        raise RuntimeError(
            "--profile-json 与 --main-log 必须成对给出（至少一组）")
    if len(bundles) == 1:
        bundles = bundles * len(profile_jsons)
    if len(bundles) != len(profile_jsons):
        raise RuntimeError(
            f"--bundle 给了 {len(bundles)} 个但 --profile-json 给了 "
            f"{len(profile_jsons)} 组：多个 bundle 时须逐对给出（单 bundle "
            "则全部 pass 共用）")
    for bundle in bundles:
        if not (bundle / "bundle.json").is_file():
            raise RuntimeError(f"输入不存在：{bundle}/bundle.json")
    if not Path(ir_path).is_file():
        raise RuntimeError(f"输入不存在：{ir_path}")
    if not Path(placement_path).is_file():
        raise RuntimeError(f"输入不存在：{placement_path}")
    ir = json.loads(Path(ir_path).read_text())
    placement = json.loads(Path(placement_path).read_text())
    passes = [
        _collect_one_pass(bundle, Path(profile_json), Path(main_log),
                          ir, placement, aggregate=aggregate,
                          expected_frequency_mhz=expected_frequency_mhz,
                          allow_formula=allow_formula)
        for bundle, profile_json, main_log in zip(
                bundles, profile_jsons, main_logs)
    ]
    sidecar = _merge_passes(passes)
    sidecar["provenance"]["opcompiler"] = _opcompiler_identity(
        bundles[0], placement)
    validate_sidecar_schema(sidecar)
    return sidecar


def _opcompiler_identity(bundle: Path, placement: Dict[str, Any]
                         ) -> Dict[str, Any]:
    """算子编译身份真值：放置 sidecar 的逐算子 pimir 摘要 + bundle 版本。

    op_id→pimir_sha256 保留归属关系（FlagTree 产物含 phase_spec 相位的
    内容摘要）；genesim 装载时与本次实际消费的放置逐键严格比较，摘要
    交换、缺算子或实际身份为空都报错——集合比较识别不了交换（round04
    问题5）。
    """
    by_op = {
        str(op_id): str(entry.get("pimir_sha256"))
        for op_id, entry in sorted(
            (placement.get("operators") or {}).items(), key=lambda kv:
            int(kv[0]))
        if entry.get("pimir_sha256")}
    if not by_op:
        raise RuntimeError(
            "放置 sidecar 没有任何 pimir_sha256：vendor phase sidecar 无法"
            "绑定算子编译身份，拒绝导出（须用带算子编译产物的放置重导）。")
    manifest = json.loads((Path(bundle) / "bundle.json").read_text())
    return {
        "pimir_sha256_by_op": by_op,
        "bundle_opcompiler_revision": manifest.get("opcompiler_revision"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, action="append",
                        help="同源 gml bundle 目录；补编异窗口档位时可重复"
                             "给出、与 --profile-json 逐对成组（单 bundle 时"
                             "全部 pass 共用）")
    parser.add_argument("--profile-json", required=True, action="append",
                        help="厂商 raw_profilers profile JSON（M1）；"
                             "可重复给出多个 stage（如 decode+prefill）")
    parser.add_argument("--main-log", required=True, action="append",
                        help="与 --profile-json 逐对成次的 main.log（M3）")
    parser.add_argument("--ir", required=True, help="genesim pimir.ir 路径")
    parser.add_argument("--placement", required=True,
                        help="genesim 放置 sidecar 路径")
    parser.add_argument("--out", required=True, help="sidecar 输出路径")
    parser.add_argument("--aggregate", choices=("sum", "max"), default="sum",
                        help="多相层聚合到原始算子的口径（默认 sum）")
    parser.add_argument("--expected-frequency-mhz", type=float, default=750.0,
                        help="M1 编译点期望频率（默认 750，产品主频）")
    parser.add_argument("--allow-formula", action="store_true",
                        help="实测块外的非视图算子按同型参考折算"
                             "（join=formula）；缺省这类算子进 gaps")
    parser.add_argument("--self-check", action="store_true",
                        help="重放模式：与 --out 现有快照逐字节比对，不一致退出 1")
    args = parser.parse_args(argv)
    try:
        sidecar = build_sidecar(
            [Path(p) for p in args.bundle],
            [Path(p) for p in args.profile_json],
            [Path(p) for p in args.main_log],
            Path(args.ir), Path(args.placement), aggregate=args.aggregate,
            expected_frequency_mhz=args.expected_frequency_mhz,
            allow_formula=args.allow_formula)
    except (ValueError, RuntimeError, OSError, json.JSONDecodeError,
            KeyError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(sidecar, indent=1, sort_keys=True) + "\n"
    coverage = sidecar["coverage"]
    gaps = coverage.get("gaps") or []
    if args.self_check:
        snapshot = Path(args.out)
        if not snapshot.is_file():
            print(f"错误: --self-check 需要已有快照 {snapshot}",
                  file=sys.stderr)
            return 1
        if snapshot.read_text() != text:
            print(f"错误: 重放结果与快照 {snapshot} 不一致，"
                  "输入或实现已漂移", file=sys.stderr)
            return 1
        # round12 问题1：验收门禁是所有出口的共用前置——「结构合法且
        # gaps 为空」不允许被任何模式绕过后再宣称成功，重放对含缺口的
        # 快照逐字节一致同样非零退出（无效快照不因可复现而变合法）。
        if gaps:
            print(f"错误: 快照 {snapshot} 的 coverage.gaps 非空"
                  f"（{len(gaps)} 条，如 {gaps[0]}）：重放虽逐字节一致，"
                  "但映射未覆盖全部可映射算子，本次重放未通过验证",
                  file=sys.stderr)
            return 1
        print(f"self-check 通过：与 {snapshot} 逐字节一致且 gaps 为空")
        return 0
    write_sidecar_atomic(Path(args.out), sidecar)
    print(f"vendor phase sidecar 已写出：{args.out}")
    print(f"  vendor 层 {coverage['vendor_layers']}，映射算子 "
          f"{coverage['mapped_ops']}，复制 {coverage['replicated_ops']}，"
          f"absorbed {coverage['absorbed_ops']}，视图 "
          f"{coverage['view_ops']}，公式 {coverage['formula_ops']}，"
          f"gaps {len(gaps)}")
    if gaps:
        # round11 问题1：非空 gaps 的导出不得宣称验证通过——独立导出、
        # 冻结重放与 --skip-simulation 主流程都经此退出码拦截，CEVA 正式
        # 评估本就拒绝非空 gaps，导出端与消费端同口径。文件仍写出供诊断。
        print(f"错误: coverage.gaps 非空（{len(gaps)} 条，如 {gaps[0]}）："
              "映射未覆盖全部可映射算子，本次导出未通过验证"
              "（sidecar 已写出供诊断，须补齐证据后重导）",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
