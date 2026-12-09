#!/usr/bin/env python3
"""从 CEVA L2A 分析器逐任务数据提取校准观测样本。

输入是参考树（paths.json 的 ceva_reference_dir）各图
``l2a_output/tvmgen_default_nprm_main_0/json_outputs/analyzer_tiles*.json``
（文件名含空格，按通配遍历），层级为
``analyzer_sequences → Sub_Sequence_N → Task_N``。本脚本只做数据形态转换，
不做任何拟合：拟合由 scripts/calibrate_profile.py 按既有门禁执行。

三类样本：
- DMA 读：``task_total_weights_dma_L1_L2_external_cycles`` 对权重字节
  （外部口径，含 L2 命中，语义是有效供给带宽）；
- DMA 写：外部非 overhead 周期缺失，以 ``task_total_output_dma_L1_L2_cycles``
  对输出字节近似，features 标 ``scope=L1_L2_approx``；
- 计算：``task_total_processing_cycles`` 对 MAC 数（按画像 mac_width 折成
  抽象单元），原语映射见 TASK_PRIMITIVE_MAPPING（与 gml_hw_constants 的
  NMU 单元族及 CycleEstimation 单元名交叉锚定，待技术负责人评审）。

训练/留出按图（层）奇偶划分：偶数层 calib、奇数层 heldout；lm_head 无层号，
按 decode 阶段并入 calib。所有样本单位为 cycle（analyzer 平台周期，不受
频率影响）。用法：

    python scripts/extract_ceva_observations.py \
        --analyzer-root <GMLs 参考树> \
        --profile contracts/profiles/ceva_64core_4e.json \
        --out test-results/ceva-calib/observations.jsonl \
        --summary-out test-results/ceva-calib/extraction_summary.json
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts.hardware_profile import HardwareProfile, load_profile

# 图目录名 → (层号, 阶段)。lm_head 无层号，按 decode 步执行归入 decode。
_GRAPH_PATTERN = re.compile(
    r"^model_layers_(\d+)_(prompt|decode)_v\d+$")

# Task_Name 语义名（优先）到 (算子名, cycle_costs 原语键) 的映射表；
# task_op_type 数值码做交叉校验。映射目标必须是画像 cycle_costs 既有键。
# 矩阵族有干净的 mac_count 口径；RMSNorm/quant/softmax 等族缺少可辩护的
# 抽象工作量口径，暂不映射（计数入 summary，映射表待评审后扩展）。
TASK_PRIMITIVE_MAPPING: dict[str, tuple[str, str, int]] = {
    "mlp_gate_proj_MatMul": ("MatMul", "MAC", 7),
    "mlp_up_proj_MatMul": ("MatMul", "MAC", 7),
    "mlp_down_proj_MatMul": ("MatMul", "MAC", 7),
    "self_attn_q_proj_MatMul": ("MatMul", "MAC", 7),
    "self_attn_k_proj_MatMul": ("MatMul", "MAC", 7),
    "self_attn_v_proj_MatMul": ("MatMul", "MAC", 7),
    "self_attn_o_proj_MatMul": ("MatMul", "MAC", 7),
}
# 注意力两段 batch matmul 按阶段分派：prefill 达到整网格利用率（实测
# 4096 工作单元/周期，与 MatMul 同价），映射 MAC；decode 只有四分之一
# （1024/周期），是 SCORE_MAC/CONTEXT_MAC 要携带的真实单价。
_TASK_PREFIX_MAPPING: dict[str, tuple[str, str, int]] = {
    "mha_batch_matmul1": ("batch_matmul1", "SCORE_MAC", 8),
    "mha_batch_matmul2": ("batch_matmul2", "CONTEXT_MAC", 8),
}
# MAC 单价只在计算饱和样本上拟合：实测低于该阈值的是访存受限样本
#（prefill FFN GEMM 实测 2048/周期），其周期混入访存停顿，不能当计算单价。
_SATURATED_WORK_UNITS_PER_CYCLE = 3500.0


def _match_task(name: str, phase: str) -> tuple[str, str, int] | None:
    """按语义名与阶段映射任务；名字先去 _qidx/_params 尾巴再查表。"""
    stem = re.split(r"_qidx|_params", name)[0].rstrip("_")
    if stem in TASK_PRIMITIVE_MAPPING:
        return TASK_PRIMITIVE_MAPPING[stem]
    for prefix, entry in _TASK_PREFIX_MAPPING.items():
        if stem.startswith(prefix):
            if phase == "prefill":
                return (entry[0], "MAC", entry[2])
            return entry
    return None


def rank_of_features(points: list[tuple[float, float]]) -> int:
    """两列特征的秩；过原点成比例（秩 1）会让 DMA 拟合直接失败。

    拟合设计矩阵是 [transfer_count, total_bytes] 两列且无常数项，秩 1 的
    条件是两列严格成比例（b = c·n）；仿射共线（带截距）仍是满秩。
    """
    unique = sorted(set(points))
    if not unique:
        return 0
    if len(unique) == 1:
        return 1
    ratios: set[float] = set()
    for count, total in unique:
        if count == 0:
            if total != 0:
                return 2
            continue
        ratios.add(round(total / count, 9))
    return 1 if len(ratios) == 1 else 2


def _tile_product(task: dict) -> int:
    tiles = task.get("Number_of_tiles_per_dimension") or [1]
    product = 1
    for dim in tiles:
        product *= max(1, int(dim))
    return product


def _transfer_count(task: dict) -> int:
    """权重搬运次数 = tile 数 × 每引擎 L2 权重缓冲数（缺字段按 1）。"""
    buffers = task.get("requested_l2_weights_buffers_per_engine")
    if not isinstance(buffers, int) or isinstance(buffers, bool) or buffers < 1:
        buffers = 1
    return _tile_product(task) * buffers


def _iter_graphs(analyzer_root: Path):
    """遍历 (图目录名, 层号或 None, 阶段, analyzer 文件路径)。

    参考树的两种布局都覆盖：prompt/decode 阶段目录下的 model_layers_*，
    以及根层级的 llama_lm_head。
    """
    candidates: list[Path] = []
    for child in sorted(analyzer_root.iterdir()):
        if not child.is_dir():
            continue
        candidates.append(child)
        for grandchild in sorted(child.iterdir()):
            if grandchild.is_dir():
                candidates.append(grandchild)
    for graph_dir in candidates:
        name = graph_dir.name
        match = _GRAPH_PATTERN.match(name)
        if match is not None:
            layer, phase_name = int(match.group(1)), match.group(2)
            phase = "prefill" if phase_name == "prompt" else "decode"
        elif name == "llama_lm_head":
            # lm_head 每个 decode 步执行一次，按 decode 阶段统计。
            layer, phase = None, "decode"
        else:
            continue
        out_dir = (
            graph_dir / "l2a_output" / "tvmgen_default_nprm_main_0"
            / "json_outputs")
        if not out_dir.is_dir():
            continue
        for file in sorted(out_dir.iterdir()):
            if fnmatch.fnmatch(file.name, "analyzer_tiles*"):
                yield name, layer, phase, file


def _sample(sample_id: str, dataset: str, phase: str, kind: str,
            shape: list[int], dtype: str, predicted: float, observed: float,
            target: dict, features: dict, operator: str = "",
            artifact_phase: str = "") -> dict:
    return {
        "sample_id": sample_id,
        "dataset_id": dataset,
        "source": "ceva_simulator",
        "phase": phase,
        "kind": kind,
        "shape": shape,
        "dtype": dtype,
        "predicted": predicted,
        "observed": observed,
        "target": target,
        "unit": "cycle",
        "features": features,
        "operator": operator,
        "artifact_phase": artifact_phase,
    }


def extract_observations(analyzer_root: Path, profile: HardwareProfile,
                         out: Path) -> dict:
    """提取观测样本到 JSONL，返回提取摘要（含秩检查与跳过计数）。"""
    costs = profile.cycle_costs
    mac_width = profile.mac_width
    target_base = {
        "target_name": profile.ceva.target_name,
        "engines_per_core": profile.ceva.engines_per_core,
    }
    samples: list[dict] = []
    skipped_unmapped = 0
    skipped_zero = 0
    skipped_parallel_writes = 0
    skipped_memory_bound = 0
    graphs = 0
    tasks_total = 0
    for graph_name, layer, phase, file in _iter_graphs(Path(analyzer_root)):
        dataset = "calib" if layer is None or layer % 2 == 0 else "heldout"
        target = {**target_base, "graph": graph_name}
        data = json.loads(file.read_text())
        graphs += 1
        for sequence in data.get("analyzer_sequences", []):
            seq_index = sequence.get("seq_index", 0)
            agg = {"read_n": 0, "read_bytes": 0, "read_cycles": 0}
            sub_index = 0
            for key, sub in sorted(sequence.items()):
                if not key.startswith("Sub_Sequence_"):
                    continue
                for task_key, task in sorted(sub.items()):
                    if not task_key.startswith("Task_"):
                        continue
                    tasks_total += 1
                    name = str(task.get("Task_Name", ""))
                    base_id = (
                        f"{graph_name}:seq{seq_index}:sub{sub_index}:"
                        f"{name}:{task_key}")
                    weights_bytes = sum(int(task.get(field, 0) or 0) for field in (
                        "task_weights_byte_count", "task_bias_byte_count",
                        "task_aux_byte_count"))
                    read_cycles = int(
                        task.get("task_total_weights_dma_L1_L2_external_cycles", 0) or 0)
                    output_bytes = int(task.get("task_output_byte_count", 0) or 0)
                    output_cycles = int(
                        task.get("task_total_output_dma_L1_L2_cycles", 0) or 0)
                    # DMA 读：权重外部口径。
                    if weights_bytes > 0 and read_cycles > 0:
                        count = _transfer_count(task)
                        # 设计 4.3 与拟合器同一周期公式：搬运数 × 基值 +
                        # 字节 × 斜率（round04 问题8：基值漏乘搬运数会让
                        # 多搬运样本的基线系统性偏低）。
                        samples.append(_sample(
                            base_id, dataset, phase, "dma",
                            [weights_bytes], "int8",
                            count * costs["LOADN"]
                            + weights_bytes * costs["LOADN_PER_BYTE"],
                            read_cycles, target,
                            {"operator": "MRAM_READ", "transfer_count": count,
                             "total_bytes": weights_bytes}))
                        agg["read_n"] += count
                        agg["read_bytes"] += weights_bytes
                        agg["read_cycles"] += read_cycles
                    # DMA 写：外部口径缺失，按 L1_L2 输出口径近似。tile>1 的
                    # 并行写在真机上由多引擎分担（同字节下 16 次搬运反而快于
                    # 1 次），与 base×N+slope×B 的串行模型结构性不符，只取
                    # tile=1 的串行簇；并行写计数入摘要、口径差写进报告。
                    if output_bytes > 0 and output_cycles > 0:
                        count = _tile_product(task)
                        if count == 1:
                            samples.append(_sample(
                                base_id, dataset, phase, "dma",
                                [output_bytes], "int8",
                                costs["STOREN"]
                                + output_bytes * costs["STOREN_PER_BYTE"],
                                output_cycles, target,
                                {"operator": "MRAM_WRITE",
                                 "transfer_count": count,
                                 "total_bytes": output_bytes,
                                 "scope": "L1_L2_approx"}))
                        else:
                            skipped_parallel_writes += 1
                    # 计算：矩阵族按 MAC 数折抽象单元；MAC 只收计算饱和样本。
                    mapped = _match_task(name, phase)
                    op_type = task.get("task_op_type")
                    mac_count = int(task.get("task_engine_mac_count", 0) or 0)
                    processing = int(
                        task.get("task_total_processing_cycles", 0) or 0)
                    if mapped is None:
                        skipped_unmapped += 1
                    elif (not isinstance(op_type, int)
                          or op_type != mapped[2]
                          or mac_count <= 0 or processing <= 0):
                        skipped_zero += 1
                    else:
                        operator, primitive, _ = mapped
                        work = mac_count / mac_width
                        if (primitive == "MAC"
                                and work / processing
                                < _SATURATED_WORK_UNITS_PER_CYCLE):
                            skipped_memory_bound += 1
                        else:
                            samples.append(_sample(
                                base_id, dataset, phase, "compute",
                                [mac_count], "int8",
                                costs[primitive] * work, processing, target,
                                {}, operator=operator,
                                artifact_phase=primitive))
                sub_index += 1
            # 序列聚合层样本：制造 transfer_count 与 total_bytes 的独立变化。
            # 写方向混合串行/并行语义，不聚合。
            agg_id = f"{graph_name}:seq{seq_index}:agg"
            if agg["read_bytes"] > 0 and agg["read_cycles"] > 0:
                samples.append(_sample(
                    agg_id, dataset, phase, "dma", [agg["read_bytes"]], "int8",
                    agg["read_n"] * costs["LOADN"]
                    + agg["read_bytes"] * costs["LOADN_PER_BYTE"],
                    agg["read_cycles"], target,
                    {"operator": "MRAM_READ", "transfer_count": agg["read_n"],
                     "total_bytes": agg["read_bytes"], "scope": "sequence_agg"}))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
    feature_rank = {}
    for operator in ("MRAM_READ", "MRAM_WRITE"):
        points = [
            (float(s["features"]["transfer_count"]),
             float(s["features"]["total_bytes"]))
            for s in samples
            if s["kind"] == "dma" and s["features"].get("operator") == operator
        ]
        feature_rank[operator] = rank_of_features(points)
    return {
        "graphs": graphs,
        "tasks": tasks_total,
        "samples": len(samples),
        "by_kind": {
            kind: sum(1 for s in samples if s["kind"] == kind)
            for kind in sorted({s["kind"] for s in samples})
        },
        "by_dataset": {
            key: sum(1 for s in samples if s["dataset_id"] == key)
            for key in ("calib", "heldout")
        },
        "skipped_unmapped_tasks": skipped_unmapped,
        "skipped_invalid_measurements": skipped_zero,
        "skipped_parallel_tile_writes": skipped_parallel_writes,
        "skipped_memory_bound_compute": skipped_memory_bound,
        "feature_rank": feature_rank,
        "analyzer_root": str(analyzer_root),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analyzer-root", required=True,
                        help="GMLs 参考树根目录（含 prompt/decode/llama_lm_head）")
    parser.add_argument("--profile",
                        default=str(Path(__file__).resolve().parent.parent
                                    / "contracts" / "profiles"
                                    / "ceva_64core_4e.json"),
                        help="硬件画像 JSON（predicted 按其公式计算）")
    parser.add_argument("--out", required=True, help="观测样本 JSONL 输出")
    parser.add_argument("--summary-out", default=None,
                        help="提取摘要 JSON 输出（缺省写到 <out>.summary.json）")
    args = parser.parse_args()
    profile = load_profile(args.profile)
    summary = extract_observations(
        analyzer_root=Path(args.analyzer_root), profile=profile,
        out=Path(args.out))
    summary_path = Path(args.summary_out) if args.summary_out else (
        Path(args.out).parent / (Path(args.out).name + ".summary.json"))
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"样本: {summary['samples']}（图 {summary['graphs']}，"
          f"任务 {summary['tasks']}）→ {args.out}")
    print(f"摘要: {summary_path}")
    for operator, rank in summary["feature_rank"].items():
        if rank < 2:
            print(f"警告：{operator} 特征秩为 {rank}，共线样本会让拟合失败",
                  file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
