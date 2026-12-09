#!/usr/bin/env python3
"""跨三个仓库跑通模型（默认 Llama2-7B，支持 Qwen3-MoE）的完整链路。

模型类型、加载器、切分宽度、必需投影身份、产物前缀与仿真配置都从
`backend/architectures.py` 的注册表派生（`--model-dir` 指定模型目录）；
脚本里不再硬编模型名。MoE 的 router/专家身份、专家号与门控语义随 IR、
sidecar 与仿真配置逐段核对。

链路与每段的载体：

    HuggingFace 权重 + config
      │
      ├─(A)─> compile_llama2 + skeleton_emit → 图骨架 IR（进程内编译一次，
      │                                         semantic_role 标好投影身份）
      │
      ├─(0)─> GeneSim PU 映射             → PartitionPlan（可选）
      │
      ├─(B)─> 图编译器 compile_llama2      → PIMTensorSpec（每个权重的切分与归属）
      │         策略由 --num-stages 决定，复用 [A] 的同一次编译
      │
      ├─(C)─> 算子编译器 FlagTree          → .so + pim mlir（真实分块由 WRAM 预算定）
      │         每种本地分片形状编一次
      │
      ├─(D)─> placement sidecar + 整图三件 → dpu_id / kernel_tile_n / pimir_path
      │                                      + prefill/decode 整图 mlir 与成本报告
      │
      └─(E)─> GeneSim 整图仿真             → 照整图产物计费，compare_whole_graph
                                              六组对账

用法（先 source paths.json 里的 pytorch_env_script）：

    python scripts/run_full_pipeline.py --num-stages 4

    # Qwen3-MoE：模型目录决定架构、产物名与仿真配置
    python scripts/run_full_pipeline.py --model-dir <模型目录> --num-stages 2

    # 整图单链：[A] 自产骨架（进程内编译一次，bcd 复用同一次编译产物导出
    # 整图三件）→ 整图仿真 → compare_whole_graph 六组对账。

    # 只想快速验证接线、不跑完整仿真：
    python scripts/run_full_pipeline.py --num-stages 4 --skip-simulation

CEVA 后端（我方 GML/bin 走厂商 GC 与 CEVA 仿真）：

    bash scripts/run_ceva_pipeline.sh --run-name ours_e2e --decode-steps 10

    启动脚本自动加载 paths.json 中的编译环境。主流程导出 65 张子图并强制走
    FlagTree → 来源清单校验 → 工作区 run_all.sh --gml-bundle（GC、DDR、仿真、判定）。
    我方 bin 默认用 --token-check warn；需要逐 token 一致时显式传 strict。
    整轮约 10 小时，建议 nohup 后台运行。

每一步跑完都会核对产物，不满足就直接失败——这个脚本的用途是回答「链路通没通」，
所以任何一段静默退化都必须变成非零退出码。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.architectures import Architecture, architecture_of
from genesim_bridge.cost_extractor import SIDECAR_VERSION
from genesim_bridge.ir_fingerprint import (
    assert_ir_fingerprint, fingerprint_ir, fusion_signature)
from genesim_bridge.paths import (ceva_reference_dir, ceva_workspace,
                                  genesim_root, llama2_7b_model_dir, pim_options,
                                  product_bundle_root)
from genesim_bridge.placement_export import file_sha256
from genesim_bridge.product_bundle import (
    ProductBundle, compute_lineage_id, load_product_manifest)
from opcompiler_bridge.driver import _bundle_identity_fingerprint

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _refine_ir_level() -> str:
    """没有 GPU 时精化走 B 路。

    pimir 级要真实执行 FlagGems 算子来测量成本，纯 CPU 机器上做不到，会在
    捕获 kernel 时直接报错。oplevel 是整算子 IR，只编译不执行，纯 CPU 可跑。
    """
    import torch

    if torch.cuda.is_available():
        return "pimir"
    print("    未检测到 GPU，精化改用 oplevel（只编译不执行）")
    return "oplevel"


class StepFailed(RuntimeError):
    """某一段没达到判据。"""


def parse_batch_list(text: str) -> tuple[int, ...]:
    """把逗号分隔的 batch/groups 档位解析成正整数元组（去重升序）。"""
    values: list[int] = []
    for part in str(text).split(","):
        part = part.strip()
        if not part.isdigit() or int(part) <= 0:
            raise ValueError(f"档位必须是正整数，收到 {text!r}")
        value = int(part)
        if value not in values:
            values.append(value)
    if not values:
        raise ValueError(f"档位列表不能为空：{text!r}")
    return tuple(sorted(values))


def write_closed_batch_trace(source: dict, *, num_requests: int,
                             out_path: Path) -> Path:
    """把基准 trace 的首请求复制成等长 closed batch trace（JSON）。

    closed batch 要求全部请求等长：取首请求的形状复制 `num_requests` 份、
    到达时刻对齐。各 batch 档共用同一条，保证档间同指纹可比。
    """
    if num_requests <= 0:
        raise ValueError(f"closed batch 请求数必须为正：{num_requests}")
    template = source["requests"][0]
    requests = [dict(template, request_id=f"syn_closed_{i:06d}")
                for i in range(num_requests)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "description": (f"closed batch: 首请求 {template['request_id']} "
                        f"复制 {num_requests} 份"),
        "requests": requests,
    }, ensure_ascii=False))
    return out_path


def closed_trace_max_seq(source: dict) -> int:
    """closed trace 的容量口径序列长度：首请求 seq_len + output_length。

    KV 布局与容量表的 max_seq 必须与仿真 trace 同源，否则容量墙位对不上
    真实序列长度（round05 问题 5 的根因）。
    """
    template = source["requests"][0]
    seq_len = int(template["seq_len"])
    output_length = int(template.get("output_length", 1))
    if seq_len <= 0 or output_length <= 0:
        raise StepFailed(
            f"closed trace 首请求长度不合法：seq_len={seq_len}、"
            f"output_length={output_length}，无法推导容量口径 max_seq。")
    return seq_len + output_length


def decode_tile_m_by_batch(placement: Path) -> dict[int, int]:
    """逐 B 档取 decode 相位产物的 tile_m（同档多算子取最大）；旧格式返回空。"""
    if not Path(placement).is_file():
        return {}
    ops = json.loads(Path(placement).read_text()).get("operators", {})
    by_batch: dict[int, int] = {}
    for entry in ops.values():
        for key, phase in (entry.get("pimir_by_phase") or {}).items():
            if not (key.startswith("decode_b") and phase.get("tile_m")):
                continue
            batch = int(key[len("decode_b"):])
            by_batch[batch] = max(by_batch.get(batch, 0), int(phase["tile_m"]))
    return by_batch


@dataclass
class SweepRun:
    """一个 (batch, groups) 档的仿真产物。"""

    batch_size: int
    groups: int
    summary: Dict[str, Any]                    # summary.json
    batch_metrics: Optional[Dict[str, Any]]    # batch_metrics.json；B=1 老口径可为 None
    capacity_note: str = ""                    # 容量表摘录（可读文本，可选）
    pipeline_overlap: bool = False             # 该档是否开启 R8 流水重叠调度
    replicas: int = 1                          # 该档的 DP 副本数（真实副本产物 >1）
    fingerprint: str = ""                      # 产物内容指纹（batch_metrics+summary 摘要前 8 位）
    link_wait_total_s: float | None = None     # 全局链路等待（communication_metrics 的 total_queue_wait_time_s）
    kv_head_pin: bool = False                  # 该档是否开启执行侧 KV head 钉扎
    cores: int = 0                             # 该档物理核数（num_dpus × replicas）
    weight_reuse: bool = True                  # 该档是否保持 M 合并（R21-04 对照开关；False=逐槽产物）
    forward_steps: int = 0                     # 首请求 forward 步数（口径门禁：合批应 == output_length）
    output_length: int = 0                     # 首请求输出长度（与 forward_steps 同源）


def tier_capacity_status(results_dir: Path) -> tuple[bool, int, int]:
    """读单档 pim_capacity_metrics.json 的 fits 与溢出计数（R17-08）。

    用 `.get(…, 0)` 链读不存在的字段会把「数据缺失」折叠成「零溢出」，
    验证 silently 通过——字段缺失直接抛。返回
    (fits, overflow_tensor_pu_count, overflow_cluster_count)。
    """
    path = Path(results_dir) / "pim_capacity_metrics.json"
    if not path.is_file():
        raise StepFailed(f"容量核验缺档：{path}")
    data = json.loads(path.read_text())
    missing = [key for key in (
        "fits", "overflow_tensor_pu_count", "overflow_cluster_count")
        if key not in data]
    if missing:
        raise StepFailed(
            f"{path} 缺容量字段 {missing}：零溢出结论无效，拒绝默认成功")
    return (bool(data["fits"]), int(data["overflow_tensor_pu_count"]),
            int(data["overflow_cluster_count"]))


def assert_tier_capacity_no_overflow(results_dir: Path) -> None:
    """容量零溢出核验：非零溢出或 fits=false 即报警（硬失败）。"""
    fits, tensor_pu, cluster = tier_capacity_status(results_dir)
    if not fits or tensor_pu or cluster:
        raise StepFailed(
            f"{Path(results_dir).name} 容量溢出：fits={fits}、"
            f"tensor_pu 溢出 {tensor_pu} 台、cluster 溢出 {cluster} 个")


def _artifact_fingerprint(results_dir: Path) -> str:
    """档级产物的内容指纹：batch_metrics 与 summary 两个文件字节的 sha256 前 8 位。

    报告行据此自证消费的是哪一代盘上产物；产物目录被后续运行覆盖后指纹
    随之变化，「报告引用已消亡世代」才能被过期核验发现。缺文件返回空。
    """
    digest = hashlib.sha256()
    for name in ("batch_metrics.json", "summary.json"):
        path = Path(results_dir) / name
        if not path.is_file():
            return ""
        digest.update(path.read_bytes())
    return digest.hexdigest()[:8]


def _sweep_thr(run: SweepRun) -> float:
    return float(run.summary.get("throughput_output_tokens_per_s", 0.0))


def _sweep_wbpt(metrics: dict) -> float:
    """逐组权重字节按生成 token 加总折算成档级 weight_bytes/token。"""
    weight = sum(float(g.get("weight_bytes", 0.0)) for g in metrics.get("groups", []))
    tokens = sum(int(g.get("generated_tokens", 0)) for g in metrics.get("groups", []))
    return weight / tokens if tokens else 0.0


def _sweep_decode_wbpt(metrics: dict) -> float | None:
    """档级 decode 相位 weight_bytes/token；老口径产物无相位桶时为 None。"""
    weight = sum(float(g.get("weight_bytes_decode", 0.0))
                 for g in metrics.get("groups", []))
    tokens = sum(int(g.get("decode_tokens", 0))
                 for g in metrics.get("groups", []))
    return weight / tokens if tokens else None


BATCH_METRICS_RESULT_SCHEMA = 3


def _caliber_findings(runs: list[SweepRun]) -> list[str]:
    """口径门禁（R21-03）：按产物内容判执行语义，不符即降级标注旧口径。

    三类判据（用户裁决）：`result_schema`（batch_metrics 的口径版本）、
    `forward_steps` 的 prefill 步数语义（合批一步 → B>1 时
    forward_steps == output_length；B=1 两口径同值，不构成判据）、归因
    字段集合（链路争用三字段）。判据不符不拒绝生成、显式降级：报告头
    警示 + 推荐未定（重扫前推荐身份无效）。
    """
    findings: list[str] = []
    for run in runs:
        metrics = run.batch_metrics
        if metrics is None:
            findings.append(
                f"B={run.batch_size},G={run.groups}: 无 batch_metrics（老口径产物）")
            continue
        schema = metrics.get("result_schema")
        if schema is not None and int(schema) != BATCH_METRICS_RESULT_SCHEMA:
            findings.append(
                f"B={run.batch_size},G={run.groups}: result_schema={schema}"
                f"（当前为 {BATCH_METRICS_RESULT_SCHEMA}）")
        groups = metrics.get("groups") or []
        if groups and not all(
                all(key in group for key in (
                    "link_wait_s", "intra_link_contention_s",
                    "inter_link_contention_s"))
                for group in groups):
            findings.append(
                f"B={run.batch_size},G={run.groups}: 归因字段集合缺链路争用列")
        # 逐槽执行策略（流水开/复用关）是当期合法语义：forward_steps 本就
        # 是 slots+output-1，不构成旧口径证据（round25 修正：否则 wr/ov 档
        # 被误降级）。
        deliberate_per_slot = (
            run.pipeline_overlap or not run.weight_reuse)
        if (run.batch_size > 1 and not deliberate_per_slot
                and run.forward_steps and run.output_length
                and run.forward_steps != run.output_length):
            findings.append(
                f"B={run.batch_size},G={run.groups}: forward_steps="
                f"{run.forward_steps}≠output_length={run.output_length}"
                "（prefill 逐槽旧口径）")
    return findings


def aggregate_batch_report(
    runs: list[SweepRun],
    *,
    tile_m_by_batch: dict[int, int] | None = None,
    capacity_wall_at: int | None = None,
    capacity_wall_source: str = "",
    capacity_wall_hits: list[tuple[int, int]] | None = None,
    coverage: str = "",
    sweep_root: str = "",
) -> str:
    """把逐档仿真产物聚成扫参报告：逐档表、时间构成守恒、瓶颈与推荐。

    产出由调用方落盘：专项扫参写 `report-<scope>.md`，canonical 的
    `report.md` 固定为全量扫参索引（round09 问题 4）。瓶颈与推荐是报告侧的
    解读：吞吐最优档取实测值，容量墙的触墙组合由扫参循环直接传入
    （`capacity_wall_hits`），B 墙位（`capacity_wall_at`）只收编译期折算或
    全 G 档触墙的运行时归纳，DP 估算只按 B 墙；界列与 wbpt 比值同口径
    （相对基准档），tile_m 逐档取 decode_b{B} 产物。`coverage`/`sweep_root`
    是机器可读的扫参范围与产物根（round09 问题 2），报告头嵌出供索引与
    过期核验消费。
    """
    tile_m_by_batch = tile_m_by_batch or {}

    # 基准档：B=1 优先；不含 B=1 的扫参（如 G 曲线）取最小 B 并注明。
    base_run = next((r for r in runs if r.batch_size == 1), None)
    base_note = ""
    if base_run is None:
        with_metrics = [r for r in runs if r.batch_metrics is not None]
        base_run = min(with_metrics, key=lambda r: r.batch_size) \
            if with_metrics else None
        if base_run is not None:
            base_note = f"（基准档取最小 B={base_run.batch_size}，扫参未含 B=1）"
    base_wbpt = None
    base_decode_wbpt = None
    if base_run is not None and base_run.batch_metrics is not None:
        base_wbpt = _sweep_wbpt(base_run.batch_metrics) or None
        base_decode_wbpt = _sweep_decode_wbpt(base_run.batch_metrics)

    lines = ["# batch 扫参汇总报告", ""]
    lines.append("同指纹口径：同 trace 种子、同编译产物、同硬件画像，档间差异只来自 batch/组数。")
    # 口径门禁（R21-03）：判据不符的产物显式降级——索引的「口径」列读
    # 头部「旧口径警示」行，旧口径产物不再被标成新口径；推荐段同步未定。
    caliber_findings = _caliber_findings(runs)
    if caliber_findings:
        lines.append(
            "> ⚠ 旧口径警示：下列档产物为旧执行语义（合批 prefill/链路归因/"
            "result_schema 之前），推荐未定（待重扫，登记条目见实施文档"
            "第八节 R9/R10）。")
        for finding in caliber_findings[:8]:
            lines.append(f">   - {finding}")
        if len(caliber_findings) > 8:
            lines.append(f">   - ……共 {len(caliber_findings)} 项")
    if coverage:
        lines.append(f"> 扫参范围：{coverage}")
    if sweep_root:
        lines.append(f"> 产物根：{sweep_root}")
    lines.append("")

    # 逐档主表：绝对字节列与相对比值列并列；界 1/min(B,tile_m(B)) 是比值，
    # 只与「相对基准」列同口径对照，不与绝对字节数直比。气泡占比直读
    # summary 的 pipeline 指标；DMA 占比与 zone 构成来自 batch_metrics。
    # TTFT 给两列：P95 含排队（全部请求的分布）与首组不含排队（首组无
    # 排队，跨 B 可比）；时间拆分按相位分桶（与权重字节分桶同构）。
    # 「复用」列（R21-04）：关 = 逐槽产物对照档（wr 后缀产物目录）。
    lines.append("## 逐档结果")
    lines.append("| B | G | 重叠 | 复用 | total_time_s | 输出 tokens/s | TTFT P95 含排队 | TTFT 首组 | TPOT P50/P95 | prefill 时间 s | decode 时间 s | decode 占比 | weight_bytes/token | decode wbpt | 相对基准 | 界 1/min(B,tile_m) | 组间重叠 | 气泡占比 | DMA 占比 | zone 搬运 W/A/K | 容量占用 | 产物指纹 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for run in runs:
        s = run.summary
        wbpt = "缺失"
        decode_wbpt = "—"
        ratio = "—"
        overlap = "—"
        bubble = "—"
        dma_ratio = "—"
        zone_cell = "—"
        prefill_time = "—"
        decode_time = "—"
        decode_share = "—"
        first_ttft = "—"
        if run.batch_metrics is not None:
            value = _sweep_wbpt(run.batch_metrics)
            wbpt = f"{value:.0f}"
            decode_value = _sweep_decode_wbpt(run.batch_metrics)
            if decode_value is not None:
                decode_wbpt = f"{decode_value:.0f}"
            # 比值口径优先 decode 相位（验收判据的口径），老产物退回混合。
            ratio_base = (base_decode_wbpt if decode_value is not None
                          and base_decode_wbpt else base_wbpt)
            ratio_value = decode_value if decode_value is not None else value
            if ratio_base and ratio_value:
                ratio = f"{ratio_value / ratio_base:.3f}"
            groups = run.batch_metrics.get("groups", [])
            overlaps = [float(g.get("inter_group_overlap_s", 0.0))
                        for g in groups]
            if overlaps:
                overlap = f"{sum(overlaps) / len(overlaps):.2f}"
            # 计算/DMA 时间拆分与 zone 字节构成（R7 归因），缺字段标「—」。
            # DMA 占比分母是「计算+搬运」服务预算（逐算子累加，与逐组
            # 守恒断言同口径）；busy 并集是时间轴测度，多 PU 并行时远小于
            # 服务预算，作分母会出 200%+ 的占比。
            memory_time = sum(float(g.get("memory_time_s", 0.0))
                              for g in groups)
            service_time = sum(
                float(g.get("memory_time_s", 0.0))
                + float(g.get("compute_time_s", 0.0))
                for g in groups)
            if service_time > 0.0:
                dma_ratio = f"{100.0 * memory_time / service_time:.1f}%"
            # 相位时间拆分：prefill/decode 服务时延分桶 + decode 占比；
            # TTFT 不含排队取首组（首组无排队延迟）。
            prefill_sum = sum(float(g.get("prefill_time_s", 0.0))
                              for g in groups)
            decode_sum = sum(float(g.get("decode_time_s", 0.0))
                             for g in groups)
            if prefill_sum or decode_sum:
                prefill_time = f"{prefill_sum:.2f}"
                decode_time = f"{decode_sum:.2f}"
                if prefill_sum + decode_sum > 0.0:
                    decode_share = (
                        f"{100.0 * decode_sum / (prefill_sum + decode_sum):.1f}%")
            first_group = groups[0] if groups else {}
            if first_group.get("ttft_s") is not None:
                first_ttft = f"{float(first_group['ttft_s']):.3f}"
            zone_totals: dict[str, float] = {}
            has_zone = False
            for group in groups:
                zones = group.get("zone_bytes")
                if isinstance(zones, dict) and zones:
                    has_zone = True
                    for zone, size in zones.items():
                        zone_totals[zone] = (
                            zone_totals.get(zone, 0.0) + float(size))
            if has_zone:
                zone_sum = sum(zone_totals.values())
                zone_cell = "/".join(
                    (f"{100.0 * zone_totals.get(z, 0.0) / zone_sum:.1f}%"
                     if zone_sum > 0 else "—")
                    for z in ("weight", "activation", "kv"))
        bubble_value = s.get("pipeline_bubble_ratio")
        if bubble_value is not None:
            bubble = f"{100.0 * float(bubble_value):.1f}%"
        tile_m = tile_m_by_batch.get(run.batch_size)
        bound = "—" if tile_m is None else f"{1.0 / min(run.batch_size, tile_m):.3f}"
        lines.append(
            f"| {run.batch_size} | {run.groups} | {'开' if run.pipeline_overlap else '关'} "
            f"| {'开' if run.weight_reuse else '关'} "
            f"| {float(s.get('total_time_s', 0.0)):.2f} "
            f"| {_sweep_thr(run):.2f} "
            f"| {float(s.get('p95_ttft_s', 0.0)):.3f} "
            f"| {first_ttft} "
            f"| {float(s.get('p50_mean_tpot_s', 0.0)):.3f}/{float(s.get('p95_mean_tpot_s', 0.0)):.3f} "
            f"| {prefill_time} | {decode_time} | {decode_share} "
            f"| {wbpt} | {decode_wbpt} | {ratio} | {bound} | {overlap} "
            f"| {bubble} | {dma_ratio} | {zone_cell} "
            f"| {run.capacity_note or '—'} "
            f"| {run.fingerprint or '—'} |")
    if not runs:
        lines.append("（无成功档）")
    if base_note:
        lines.append(f"{base_note}；decode wbpt 为 decode 相位权重字节/decode token"
                     "（混合口径含逐槽 prefill 权重）")
    lines.append("")

    # 时间构成与守恒：wall = 纯忙时 + 组内争用 + 组间争用 + sync 余项。
    # 组内/组间争用按目标资源维度累计（PU 与链路同口径；等待期间目标
    # 资源被同组占用即组内、被其它组占用即组间——R21-01 目标资源口径）；
    # 四项在时间轴上互斥。链路份额单列（R17-02）：链路等待不再沉入
    # sync，组内/组间链路争用分列呈现，PU 份额 = 总额减链路份额。
    lines.append("## 时间构成归因（逐组，秒）")
    lines.append(
        "| B | 组 | wall | PU busy | 纯忙时 | 组内争用(PU) | 组内链路争用 | "
        "组间争用(PU) | 组间链路争用 | 同步间隔 | 组间重叠 | 守恒 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for run in runs:
        if run.batch_metrics is None:
            lines.append(
                f"| {run.batch_size} | — | 缺失 batch_metrics（老口径档） "
                "| | | | | | | | | — |")
            continue
        for group in run.batch_metrics.get("groups", []):
            wall = float(group.get("wall_time_s", 0.0))
            if not any(k in group for k in (
                    "busy_pure_s", "intra_group_contention_s")):
                lines.append(
                    f"| {run.batch_size} | {group.get('request_index')} "
                    f"| {wall:.3f} | 旧口径产物（无四项守恒字段） "
                    "| | | | | | | | | — |")
                continue
            parts = [float(group.get(k, 0.0)) for k in
                     ("busy_pure_s", "intra_group_contention_s",
                      "inter_group_contention_s", "sync_gap_s")]
            residual = wall - sum(parts)
            ok = abs(residual) <= max(1e-6, 1e-3 * wall)
            group_overlap = group.get("inter_group_overlap_s")
            overlap_cell = (f"{float(group_overlap):.3f}"
                            if group_overlap is not None else "—")
            if "link_wait_s" in group:
                intra_link = f"{float(group.get('intra_link_contention_s', 0.0)):.3f}"
                inter_link = f"{float(group.get('inter_link_contention_s', 0.0)):.3f}"
                intra_pu = f"{max(0.0, parts[1] - float(group.get('intra_link_contention_s', 0.0))):.3f}"
                inter_pu = f"{max(0.0, parts[2] - float(group.get('inter_link_contention_s', 0.0))):.3f}"
            else:
                intra_pu, intra_link = f"{parts[1]:.3f}", "—"
                inter_pu, inter_link = f"{parts[2]:.3f}", "—"
            lines.append(
                f"| {run.batch_size} | {group.get('request_index')} | {wall:.3f} "
                f"| {float(group.get('pu_busy_union_s', 0.0)):.3f} "
                f"| {parts[0]:.3f} | {intra_pu} | {intra_link} | {inter_pu} "
                f"| {inter_link} | {parts[3]:.3f} "
                f"| {overlap_cell} "
                f"| {'通过' if ok else f'不守恒（残差 {residual:.3f}）'} |")
    lines.append("")

    # 机制性饱和判定（R17-07）：tile_m 达产物封顶值且不再随 B 增长，即
    # 「由内核上限证明的机制饱和」。末档没有更高档可对照：tile_m==封顶
    # 且 <B 即封顶证明（封顶值由更低档达到同一值给出）；压线档
    # （tile_m==B==封顶）需更高档同值确认摊薄界已停在本档。
    ordered = sorted({b for b in tile_m_by_batch if b in
                      {r.batch_size for r in runs}})
    valid_tiles = {
        b: t for b, t in tile_m_by_batch.items()
        if 0 < t <= b and b in {r.batch_size for r in runs}}
    tile_cap = max(valid_tiles.values(), default=0)
    saturated: list[int] = []
    for index, batch in enumerate(ordered):
        tile_m = tile_m_by_batch.get(batch) or 0
        if tile_m != tile_cap:
            continue
        next_tiles = [
            tile_m_by_batch.get(later) or 0
            for later in ordered[index + 1:]]
        if tile_m < batch or (next_tiles and max(next_tiles) <= tile_m):
            saturated.append(batch)

    # 瓶颈标注：触墙组合直接列出（扫参循环捕获的失败档），B 墙位只收
    # 编译期折算或全 G 档触墙的归纳——成功档不再被反推成命中档。
    lines.append("## 瓶颈归因")
    tile_m_max = max(tile_m_by_batch.values(), default=0)
    if tile_m_max > 0:
        lines.append(
            f"- 权重摊薄上限：逐档产物 tile_m 最大 {tile_m_max}"
            f"（内核 BLOCK_M 与 WRAM 预算共同决定），1/tile_m_max = "
            f"{1.0 / tile_m_max:.4f}；B 超过 {tile_m_max} 后每多一份 "
            f"ceil(B/{tile_m_max}) 重放，decode wbpt 不再下降")
    if capacity_wall_hits:
        combos = "、".join(f"(B={b}, G={g})" for b, g in capacity_wall_hits)
        lines.append(f"- 容量墙（运行时捕获）：触墙组合 {combos}；"
                     "KV 容量按组内槽数与并发组数计")
    if capacity_wall_at is not None:
        source = f"（{capacity_wall_source}）" if capacity_wall_source else ""
        lines.append(f"- 容量墙：B≥{capacity_wall_at} 触发{source}；"
                     "DP 估算只按 B 墙口径")
    # 链路争用（R17-02）：全局链路等待与逐组链路争用进瓶颈归因——修复前
    # 该等待被记成 sync 余项，瓶颈段对链路维度不可见。
    link_runs = [r for r in runs
                 if (r.link_wait_total_s or 0.0) > 0.0
                 or any((g.get("link_wait_s") or 0.0) > 0.0
                        for g in ((r.batch_metrics or {}).get("groups") or []))]
    if link_runs:
        total_link_wait = sum(r.link_wait_total_s or 0.0 for r in link_runs)
        max_inter = max(
            (float(g.get("inter_link_contention_s") or 0.0)
             for r in link_runs
             for g in ((r.batch_metrics or {}).get("groups") or [])),
            default=0.0)
        max_intra = max(
            (float(g.get("intra_link_contention_s") or 0.0)
             for r in link_runs
             for g in ((r.batch_metrics or {}).get("groups") or [])),
            default=0.0)
        lines.append(
            f"- 链路争用：全局链路等待合计 {total_link_wait:.1f}s"
            f"（逐组台账 Σlink_wait_s 同口径）；组间链路争用最大 "
            f"{max_inter:.1f}s、组内最大 {max_intra:.1f}s"
            "（传输就绪→派发的排队等待，与 PU 争用分开归因）")
    if saturated:
        tiles = {b: tile_m_by_batch.get(b) for b in saturated}
        lines.append(
            f"- 权重字节机制饱和（内核上限证明）：B∈{saturated} 的 tile_m "
            f"已达产物封顶 {tile_cap} 且不再随 B 增长（逐档 tile_m={tiles}），"
            "继续加 B 只线性放大重放份数，不再摊薄")
    # 观察窗内吞吐持平 ≠ 机制饱和：没有内核上限证明时如实区分措辞。
    if runs and not saturated:
        by_batch = {}
        for run in runs:
            by_batch.setdefault(run.batch_size, []).append(run)
        flat: list[int] = []
        ordered_thr = sorted(
            (b, max(_sweep_thr(r) for r in rs)) for b, rs in by_batch.items())
        for index, (batch, thr) in enumerate(ordered_thr):
            later = ordered_thr[index + 1:]
            if later and all(
                    abs(later_thr / thr - 1.0) <= 0.01
                    for _, later_thr in later):
                flat.append(batch)
        if flat:
            lines.append(
                f"- 观察窗内吞吐持平（观察口径）：B∈{flat} 更高档未扫或 "
                "tile_m 仍在增长，没有内核上限证明，持平只是观察窗内现象、"
                "不构成摊薄封顶结论")
    if capacity_wall_at is None and not saturated:
        lines.append("- 未见明确瓶颈（无容量墙输入、权重字节未机制饱和）")
    lines.append("")

    # 推荐：吞吐最优档与时延最优档（无外部 SLO，按 Pareto 口径给出）。
    # 时延最优按「首组 TTFT（不含排队）」比较：closed trace 全部请求同刻
    # 到达时，P95 含排队混入的是后续组的串行排队时间，跨 B 不可比。
    # 全墙终态（runs 为空）是合法输入：没有成功档可比，只保留墙位行。
    lines.append("## 推荐")
    if not runs:
        lines.append("- 无成功档：跳过吞吐/时延推荐")
    elif caliber_findings:
        # 口径门禁（R21-03）：旧执行语义产物的推荐身份无效——吞吐/时延
        # 最优值产生于旧口径计价，重扫前不构成验收依据，只保留墙位事实。
        lines.append("- 推荐未定（旧口径）：逐档产物未过口径门禁"
                     "（见报告头旧口径警示），重扫前最优配置不作为验收依据；"
                     "容量墙位置行不受影响")
    else:
        best = max(runs, key=_sweep_thr)

        def _first_ttft(run: SweepRun) -> float | None:
            if run.batch_metrics is None:
                return None
            groups = run.batch_metrics.get("groups") or []
            if not groups or groups[0].get("ttft_s") is None:
                return None
            return float(groups[0]["ttft_s"])

        with_first = [(r, _first_ttft(r)) for r in runs]
        comparable = [(r, t) for r, t in with_first if t is not None]
        if comparable:
            fastest_latency, latency_value = min(
                comparable, key=lambda item: item[1])
            latency_note = f"首组 TTFT（不含排队）{latency_value:.3f}s"
        else:
            fastest_latency = min(
                runs, key=lambda r: float(r.summary.get("p95_ttft_s", 0.0)))
            latency_note = (f"P95 TTFT {float(fastest_latency.summary.get('p95_ttft_s', 0.0)):.3f}s"
                            "（含排队，老口径产物无首组 TTFT）")
        lines.append(f"- 吞吐最优档：B={best.batch_size}, G={best.groups}"
                     f"（{_sweep_thr(best):.2f} 输出 tokens/s，"
                     f"重叠={'开' if best.pipeline_overlap else '关'}，"
                     f"复用={'开' if best.weight_reuse else '关'}，"
                     f"副本={best.replicas}，"
                     f"KV head 钉扎={'开' if best.kv_head_pin else '关'}，"
                     f"核数={best.cores if best.cores else '—'}，"
                     f"产物指纹={best.fingerprint or '未核验'}，"
                     "配置与产物见报告头「产物根」的同名目录，可直接执行）")
        lines.append(f"- 时延最优档：B={fastest_latency.batch_size}, G={fastest_latency.groups}"
                     f"（{latency_note}，"
                     f"重叠={'开' if fastest_latency.pipeline_overlap else '关'}，"
                     f"复用={'开' if fastest_latency.weight_reuse else '关'}，"
                     f"副本={fastest_latency.replicas}，"
                     f"产物指纹={fastest_latency.fingerprint or '未核验'}）；"
                     "甲方 SLO 未定，按吞吐-时延 Pareto 取点")
    if capacity_wall_at is not None:
        source = f"（{capacity_wall_source}）" if capacity_wall_source else ""
        lines.append(f"- 容量墙位置：B={capacity_wall_at}{source}；"
                     "超出扫参档位时为编译期容量折算的外推值")
    # G 驱动的墙只约束并发推荐：B 还没到 B 墙就触墙的组合是并发组数压满
    # 容量，不升格成 B 墙、不进 DP 折算。
    g_walls = [
        (b, g) for b, g in (capacity_wall_hits or [])
        if capacity_wall_at is None or b < capacity_wall_at]
    if g_walls:
        combos = "、".join(f"B={b} 在 G={g}" for b, g in g_walls)
        lines.append(f"- 并发组数受容量约束：{combos} 触墙；"
                     "G 档上限以触墙组合为界，不折算 B 墙")

    # DP 空间并行两态呈现：真实副本产物（--replicas 开启，逐档带 dp_replicas）
    # 按实测归因；仅解析产物时维持估算口径并如实标注开关未开启。
    dp_runs = [run for run in runs if run.replicas > 1]
    lines.append("")
    if dp_runs:
        lines.append("## DP 空间并行（实测：真实副本放置 + 按副本路由）")
        for run in sorted(dp_runs, key=lambda r: (r.batch_size, r.groups)):
            total_time = float(run.summary.get("total_time_s", 0.0))
            groups = (run.batch_metrics or {}).get("groups", [])
            by_replica: dict[int, dict[str, float]] = {}
            for group in groups:
                slot = by_replica.setdefault(int(group.get("replica", 0)), {
                    "tokens": 0.0, "weight": 0.0, "kv": 0.0})
                slot["tokens"] += float(group.get("generated_tokens", 0.0))
                slot["weight"] += float(group.get("weight_bytes", 0.0))
                slot["kv"] += float(
                    (group.get("zone_bytes") or {}).get("kv", 0.0))
            per_replica = " / ".join(
                f"{(stats['tokens'] / total_time if total_time else 0.0):.2f}"
                for _, stats in sorted(by_replica.items()))
            kv_note = " / ".join(
                f"{stats['kv']:.3e}B" for _, stats in sorted(by_replica.items()))
            # 静态副本量与动态搬运分开（R17-04）：静态 = sidecar 声明的每副
            # 本纯权重/内核 tile（两份物理 DPU 各持一份权重）；动态 =
            # group.weight_bytes 的逐相位累计搬运，两者相差数量级、不得混写。
            static = (run.batch_metrics or {}).get("dp_replicas_static") or {}
            static_note = "；".join(
                f"静态{label} {float(value):.3e}B"
                for label, value in (
                    ("每副本纯权重复制", static.get("weight_bytes_per_replica")),
                    ("每副本内核 tile", static.get("kernel_tile_bytes_per_replica")))
                if value is not None)
            if static_note:
                static_note += f"（{run.replicas} 份物理 DPU 各持一份）"
            else:
                static_note = "静态副本字节：产物缺 dp_replicas_static"
            dynamic = sum(stats["weight"] for stats in by_replica.values())
            lines.append(
                f"- B={run.batch_size}, G={run.groups}, 副本数 "
                f"{run.replicas}：逐副本吞吐 {per_replica} tokens/s，"
                f"{static_note}；动态权重搬运（全生命周期逐相位累计，"
                f"非权重复制量）合计 {dynamic:.3e}B，"
                f"KV 按副本划分（逐副本 KV 搬运 {kv_note}）")
    else:
        lines.append("## DP 空间并行（解析估算，未校准；--replicas 未开启）")
        if not runs:
            lines.append("- 无成功档，无吞吐锚点，DP 估算略")
        elif capacity_wall_at is not None:
            for g in (2, 4):
                feasible = g * best.batch_size <= capacity_wall_at
                estimate = f"{g * _sweep_thr(best):.2f} tokens/s" if feasible \
                    else f"触容量墙（需 B≤{capacity_wall_at // g}）"
                lines.append(f"- {g} 副本：权重复制 ×{g}，吞吐上限 {estimate}")
        else:
            lines.append("- 缺容量墙输入，DP 估算略")

    # 抢占解析项：来自 batch_metrics 的 analytical 估算（带宽未配置时值为空）。
    # 分子是一次换出的整组 KV（槽数 × 单槽峰值），不随并发组数放大。
    lines.append("")
    lines.append("## 抢占代价（解析估算，不进事件引擎）")
    preempts = [r for r in runs
                if r.batch_metrics and r.batch_metrics.get("preemption_estimate")]
    if preempts:
        # 按 (B, 副本) 去重：换出分子是一次换出的整组 KV，与 G 档和重叠态
        # 都无关（解析估算不进事件引擎），去重键必须与行文案渲染的维度集
        # 一致——键含重叠态而成对报告文案不含时，两态渲染出逐字相同的两行
        # （round09 问题 4 的成对残留，round11 问题 1）。
        seen_preempt: set[tuple[int, int]] = set()
        for run in preempts:
            key = (run.batch_size, run.replicas)
            if key in seen_preempt:
                continue
            seen_preempt.add(key)
            est = run.batch_metrics["preemption_estimate"]
            # 一次抢占 = 换出 + 换入 + 切换常数，分项与总值分别给出
            # （R17-05：换入按 HOST→PIM 带独立带宽，缺失项不并入总值）。
            parts = []
            for name, key in (("换出", "swap_out_s"), ("换入", "swap_in_s"),
                              ("切换", "switch_cost_s")):
                item = est.get(key)
                parts.append(
                    f"{name} {float(item):.3f}s" if item is not None
                    else f"{name} 缺带宽")
            estimate = est.get("estimate_s")
            value = (f"总 {float(estimate):.3f}s（{' + '.join(parts)}）"
                     if estimate is not None
                     else f"{' + '.join(parts)}，总代价缺方向带宽未给出")
            slots = est.get("swap_slots")
            swap_note = (f"一次换出/换入各 {slots} 槽 KV "
                         f"{float(est.get('kv_migration_bytes_per_swap', 0.0)):.3e}B"
                         if slots else "口径：一次换出+换入整组 KV")
            replica_note = (f"（副本 ×{run.replicas}）" if run.replicas > 1 else "")
            lines.append(f"- B={run.batch_size}{replica_note}: {value}"
                         f"（{swap_note}，mode={est.get('mode', 'analytical')}，"
                         "calibrated=false）")
    else:
        lines.append("- 本轮产物未含抢占解析项")

    # R8 流水重叠两态对比：--pipeline-overlap 的成对扫参产出同一 (B,G) 的
    # 开/关两行（开=逐槽 micro-batch 流水策略，关=合批 prefill 策略），这里
    # 并列吞吐与气泡占比；收益只表述为吞吐改善/步间重叠生效（表述纪律）。
    lines.append("")
    lines.append("## 流水重叠对比（开/关）")
    pairs: dict[tuple[int, int], dict[bool, SweepRun]] = {}
    for run in runs:
        pairs.setdefault((run.batch_size, run.groups), {})[run.pipeline_overlap] = run
    paired = {key: both for key, both in pairs.items() if len(both) == 2}
    if paired:
        lines.append("| B | G | 吞吐（关 → 开） | 吞吐提升 | 气泡占比（关 → 开） |")
        lines.append("|---|---|---|---|---|")
        for (batch, groups), both in sorted(paired.items()):
            off_run, on_run = both[False], both[True]
            off_bubble = off_run.summary.get("pipeline_bubble_ratio")
            on_bubble = on_run.summary.get("pipeline_bubble_ratio")
            bubble_cell = (
                f"{100.0 * float(off_bubble):.1f}% → {100.0 * float(on_bubble):.1f}%"
                if off_bubble is not None and on_bubble is not None else "—")
            gain = _sweep_thr(on_run) / _sweep_thr(off_run) if _sweep_thr(off_run) else float("inf")
            lines.append(
                f"| {batch} | {groups} "
                f"| {_sweep_thr(off_run):.2f} → {_sweep_thr(on_run):.2f} "
                f"| {100.0 * (gain - 1.0):+.1f}% "
                f"| {bubble_cell} |")
    else:
        lines.append("- 仅单态（未开启 --pipeline-overlap 成对扫参），无开/关对比")

    # R21-04 权重复用固定 B 对照：--weight-reuse 的成对扫参产出同一
    # (B,G) 的复用开（合批产物）/关（逐槽产物）两行，这里并列 decode 相位
    # 权重字节/token——同一 B/trace/资源下差值即权重复用收益本身，与
    # batch 维度的组大小收益严格分离。
    lines.append("")
    lines.append("## 权重复用对比（开/关，固定 B）")
    reuse_pairs: dict[tuple[int, int], dict[bool, SweepRun]] = {}
    for run in runs:
        if run.pipeline_overlap:
            continue  # 流水开档不是复用对照对象，两开关各自成对。
        reuse_pairs.setdefault(
            (run.batch_size, run.groups), {})[run.weight_reuse] = run
    reuse_paired = {key: both for key, both in reuse_pairs.items()
                    if len(both) == 2}
    if reuse_paired:
        lines.append("| B | G | weight_bytes/token（关 → 开） | decode wbpt（关 → 开） | 吞吐（关 → 开） |")
        lines.append("|---|---|---|---|---|")
        for (batch, groups), both in sorted(reuse_paired.items()):
            off_run, on_run = both[False], both[True]

            def _wbpt_cell(run: SweepRun) -> str:
                value = _sweep_wbpt(run.batch_metrics or {})
                return f"{value:.0f}" if value else "缺失"

            def _decode_wbpt_cell(run: SweepRun) -> str:
                value = _sweep_decode_wbpt(run.batch_metrics or {})
                return f"{value:.0f}" if value else "—"

            lines.append(
                f"| {batch} | {groups} "
                f"| {_wbpt_cell(off_run)} → {_wbpt_cell(on_run)} "
                f"| {_decode_wbpt_cell(off_run)} → {_decode_wbpt_cell(on_run)} "
                f"| {_sweep_thr(off_run):.2f} → {_sweep_thr(on_run):.2f} |")
    else:
        lines.append("- 仅单态（未开启 --weight-reuse 成对对照），无开/关对比")
    return "\n".join(lines)


def _run(cmd: list[str], *, cwd: Path, log_path: Path, env: Optional[dict] = None) -> None:
    """跑一条命令，输出落到 log_path；失败时把尾部贴出来再抛。"""
    print(f"    $ {' '.join(str(c) for c in cmd)}")
    print(f"      日志: {log_path}")
    with log_path.open("w") as handle:
        proc = subprocess.run(
            cmd, cwd=str(cwd), stdout=handle, stderr=subprocess.STDOUT,
            env={**os.environ, **(env or {})},
        )
    if proc.returncode != 0:
        tail = "\n".join(log_path.read_text().splitlines()[-30:])
        raise StepFailed(
            f"命令失败（exit {proc.returncode}）：{' '.join(str(c) for c in cmd)}\n"
            f"日志尾部：\n{tail}"
        )


def _resolve_moe_execution(model_dir: Path) -> str:
    """与编译入口同一份规则：非 MoE 为空串，MoE 为 exact_dispatch。"""
    import types

    from runtime.exec_plan_gen import resolve_moe_execution

    hf_config = json.loads((Path(model_dir) / "config.json").read_text())
    # 传完整配置：MoE 身份由 model_type 与有效字段共同判定，只给专家数
    # 会让 model_type 丢失，单专家/非 qwen3_moe 的判定随之失真。
    model_cfg = types.SimpleNamespace(**hf_config)
    return resolve_moe_execution(model_cfg)


def _configured_moe_identity(config: Dict[str, Any]) -> Optional[Dict[str, int]]:
    """从 HF config 派生 MoE 身份；非 MoE 模型返回 None。

    执行语义由 `_resolve_moe_execution` 单独解析，这里只取进入 IR/sidecar
    的三项身份字段。用 `is_moe_config` 判定而不是专家数阈值，1 专家/top-1
    同样是 MoE。
    """
    import types

    from runtime.exec_plan_gen import is_moe_config

    if not is_moe_config(types.SimpleNamespace(**config)):
        return None
    return {
        "num_experts": int(config.get("num_experts", 0) or 0),
        "top_k": int(config.get("num_experts_per_tok", 0) or 0),
        "intermediate_size": int(config.get("moe_intermediate_size", 0) or 0),
    }


def _validate_moe_identity(
    declared: Dict[str, Any], config: Dict[str, Any], *, stage: str,
) -> None:
    """IR/sidecar 的 MoE 身份必须与 HF config 逐字段一致。

    只比较 IR 与 sidecar 自身的一致性不够：top-k 不进入权重字节，写错的 IR
    可以一路通过 A/BCD/E，只表现为 exact 行占比与 MOE_ROUTE 成本失真。期望值
    必须从源模型配置派生，新增 MoE 标量字段也走同一份期望元组。
    """
    expected = _configured_moe_identity(config)
    actual = {
        "num_experts": int(declared.get("num_experts", 0) or 0),
        "top_k": int(declared.get("top_k", 0) or 0),
        "intermediate_size": int(declared.get("intermediate_size", 0) or 0),
    }
    if expected is None:
        if any(actual.values()):
            raise StepFailed(
                f"{stage} 的 MoE 身份 {actual} 非零，但 HF config 不是 MoE 模型")
        return
    mismatch = {
        key: (actual[key], want)
        for key, want in expected.items()
        if actual[key] != want
    }
    if mismatch:
        raise StepFailed(
            f"{stage} 的 MoE 身份与 HF config 不一致（实际, 期望）：{mismatch}。"
            "top-k 与专家宽度不进入权重字节总量，只靠参数量校验发现不了。")


def _emit_self_skeleton(
    model_dir: Path, arch: Architecture, out_ir: Path, *,
    num_stages: int, num_dpus: int,
    num_request_slots: Optional[int] = None,
    batch_size: Optional[int] = None,
    act_pool_slots: Optional[int] = None,
    num_parallel_slots: Optional[int] = None,
    build: Optional[dict] = None,
) -> Path:
    """编译器仓自产骨架：进程内编译一次，从 FX 图发射 genesim schema 的 IR。

    (A) 步骤用这条路径自产骨架，不调 genesim 的 model_parser，去掉对仿真器
    仓前端的调用依赖；编译参数与 export_pp_placement 同源（seq 包络与并发
    旋钮），骨架产物落 out_ir 供 [0]/[B+C+D] 消费。给了 build 就把编译产物
    装进去，[B+C+D] 进程内复用这份产物导出，不再重编一遍（L6）。
    """
    import argparse

    import torch

    from scripts.export_pp_placement import (
        MAX_SEQ, NUM_TASKLETS, PREFILL_SEQ_LEN, concurrency_kwargs,
        resolve_strategy,
    )
    from genesim_bridge.skeleton_emit import emit_skeleton_ir
    from memory.mem_planner import default_site_capacity
    from runtime.compile import compile_llama2

    torch.set_grad_enabled(False)
    model = arch.load(str(model_dir))
    args = argparse.Namespace(
        num_stages=num_stages, num_dpus=num_dpus, partition_plan=None,
        num_request_slots=num_request_slots if num_request_slots else 1,
        act_pool_slots=act_pool_slots, num_parallel_slots=num_parallel_slots,
        batch_size=batch_size if batch_size else 1)
    strategy, num_dpus, _plan = resolve_strategy(
        args, arch, model.config, out_ir, model_dir)
    hw, hardware = default_site_capacity(
        num_dpus=num_dpus, num_tasklets=NUM_TASKLETS)
    compiled = compile_llama2(
        model, strategy, prefill_seq_len=PREFILL_SEQ_LEN, max_seq=MAX_SEQ,
        hw=hw, hardware=hardware, **concurrency_kwargs(args))
    if build is not None:
        build.update(compiled=compiled, strategy=strategy, hw=hw,
                     hardware=hardware)
    ir = emit_skeleton_ir(compiled, model.config)
    out_ir.parent.mkdir(parents=True, exist_ok=True)
    out_ir.write_text(json.dumps(ir, indent=2))
    return out_ir


def step_a_model_ir(
    genesim: Path, model_dir: Path, log_dir: Path,
    model_type: str, arch: Architecture, moe_execution: str = "",
    out_dir: Path | None = None,
    num_request_slots: Optional[int] = None,
    batch_size: Optional[int] = None,
    act_pool_slots: Optional[int] = None,
    num_parallel_slots: Optional[int] = None,
    num_stages: int = 1,
    num_dpus: int = 8,
    build: Optional[dict] = None,
) -> Path:
    """(A) 从编译产物自产 GeneSim 图骨架，核对模型身份与投影身份。

    编译器仓从 FX 图发射骨架（进程内编译一次），不调 genesim 的
    model_parser。给了 build 就把编译产物装进去供 [B+C+D] 进程内复用。
    批/池旋钮是编译语义（进束身份），进程内编译同样要吃全。
    """
    models_dir = Path(out_dir) if out_dir is not None else genesim / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    ir_path = models_dir / f"{arch.artifact}.ir"
    print(f"\n[A] 编译产物 FX 图 → 自产图骨架 IR（model_type={model_type}）")
    if num_request_slots is not None:
        print(f"    编译并发槽位 num_request_slots={num_request_slots}"
              "（来自 --max-requests 映射；超出 MRAM 容量时编译器封顶并告警）")
    _emit_self_skeleton(
        model_dir, arch, ir_path,
        num_stages=num_stages, num_dpus=num_dpus,
        num_request_slots=num_request_slots, batch_size=batch_size,
        act_pool_slots=act_pool_slots,
        num_parallel_slots=num_parallel_slots,
        build=build)

    ir = json.loads(ir_path.read_text())
    # 图骨架的执行语义必须就是主链选定的那一份：两种语义的专家计费差 16 倍，
    # 靠 sidecar 自报或事后比对都会让链路分叉。
    if str(ir.get("moe_execution", "")) != moe_execution:
        raise StepFailed(
            f"图骨架的 moe_execution={ir.get('moe_execution')!r} 与主链选定的 "
            f"{moe_execution!r} 不一致，自产骨架没有按编译配置生成 IR。")
    gemms = [op for op in ir["operators"] if op["op_type"] == "GEMM"]
    roles = {op.get("semantic_role", "") for op in gemms}
    # MoE 身份必须与源模型一致：128 专家不能被写成 dense 的七个投影。
    hf_config = json.loads((Path(model_dir) / "config.json").read_text())
    tied = bool(hf_config.get("tie_word_embeddings", False))
    required_roles = set(arch.required_roles)
    if tied:
        # tied 模型的输出头与词嵌入共享权重，图里仍有一个 GEMM，但权重名
        # 不独立；这里只放宽角色集合，其余完整性检查照旧。
        required_roles.discard("lm_head")
    missing = required_roles - roles
    if missing:
        raise StepFailed(
            f"图骨架里缺这些投影的 semantic_role: {sorted(missing)}。"
            "放置导出按语义标签匹配，缺了就无法确定 GEMM 身份。"
        )
    unlabeled = [op["op_id"] for op in gemms if not op.get("semantic_role")]
    if unlabeled:
        raise StepFailed(f"{len(unlabeled)} 个 GEMM 没有 semantic_role，如 {unlabeled[:5]}")
    # 输出头必须真的通向词表维：形状写错时 role 齐了也照样漏算词表投影。
    vocab_size = int(hf_config.get("vocab_size", 0))
    lm_heads = [op for op in gemms if op.get("semantic_role") == "lm_head"]
    if len(lm_heads) != 1:
        raise StepFailed(
            f"图骨架里 lm_head GEMM 有 {len(lm_heads)} 个，应恰好 1 个（整图一份）")
    if int(lm_heads[0]["output_shapes"][0][-1]) != vocab_size:
        raise StepFailed(
            f"lm_head 输出宽度 {lm_heads[0]['output_shapes'][0][-1]} 与 config "
            f"的 vocab_size {vocab_size} 不一致")
    # 图内权重必须覆盖完整执行图：缺 lm_head 或 q/k norm 时，parameter_bytes
    # 会比完整 HF 参数少一截，这条判据与 parser 的生成期检查互为闭环。
    dtype_bytes = {"float16": 2, "bfloat16": 2, "float32": 4}.get(
        str(ir.get("execution_dtype", "")))
    if dtype_bytes is None:
        raise StepFailed(
            f"图骨架的 execution_dtype={ir.get('execution_dtype')!r} 无法换算"
            "权重字节，只认 float16/bfloat16/float32")
    expected_bytes = int(ir.get("num_parameters", 0)) * dtype_bytes
    if int(ir.get("parameter_bytes", 0)) != expected_bytes:
        raise StepFailed(
            f"图骨架 parameter_bytes={ir.get('parameter_bytes')} 与 "
            f"num_parameters={ir.get('num_parameters')}×{dtype_bytes}B="
            f"{expected_bytes} 不一致：图里缺算子或权重。")
    # 完整身份从 config 派生后逐项比较：top_k 与专家宽都不进权重字节，
    # 不能只靠参数量与专家 GEMM 数间接覆盖。非 MoE 配置必须全零，否则
    # parser 把稠密模型写成 MoE 标量也会在这里失败。
    _validate_moe_identity({
        "num_experts": ir.get("moe_num_experts", 0),
        "top_k": ir.get("moe_top_k", 0),
        "intermediate_size": ir.get("moe_intermediate_size", 0),
    }, hf_config, stage="图骨架")
    if int(ir.get("moe_num_experts", 0)) > 0:
        expected_experts = int(hf_config.get("num_experts", 0))
        if int(ir["moe_num_experts"]) != expected_experts:
            raise StepFailed(
                f"IR 的 moe_num_experts={ir['moe_num_experts']} 与 config 的 "
                f"{expected_experts} 不一致")
        expert_gemms = [op for op in gemms if int(op.get("expert_id", -1)) >= 0]
        if len(expert_gemms) != (
                int(ir["num_layers"]) * expected_experts * 3):
            raise StepFailed(
                f"专家 GEMM 数 {len(expert_gemms)} != 层数×专家数×3 "
                f"({int(ir['num_layers'])}×{expected_experts}×3)")
        print(f"    MoE 几何: {ir['moe_num_experts']} 专家 top-{ir['moe_top_k']}，"
              f"专家宽 {ir['moe_intermediate_size']}，"
              f"专家 GEMM {len(expert_gemms)} 个")
    print(f"    算子 {len(ir['operators'])} 个，GEMM {len(gemms)} 个，"
          f"投影身份 {sorted(roles)}")
    return ir_path


def _placed_ir_of(sidecar_path: Path | str) -> Path | None:
    """按 sidecar 命名规则找同一轮导出的放置 IR；命名不匹配时返回 None。"""
    name = Path(sidecar_path).name
    if not name.endswith("_placement.json"):
        return None
    return Path(sidecar_path).with_name(
        name.replace("_placement.json", "_placed.ir"))


def sim_config_for_cores(physical_dpus: int, base_config: Path) -> Path:
    """按物理核数选 CEVA 场景配置；没有对应配置时直接抛。

    单副本（64 核）用画像同档 conf；DP 副本 ×2（128 核，R8 多 batch 并行）
    取同目录同档位的 128 核兄弟 conf（ceva_64core_4e → ceva_128core_4e）。
    """
    if physical_dpus == 64:
        return base_config
    config = base_config.with_name(
        base_config.name.replace("64core", "128core"))
    if physical_dpus != 128 or config.name == base_config.name:
        raise StepFailed(
            f"物理 DPU 数 {physical_dpus} 没有对应的 CEVA 场景配置"
            f"（画像同档 conf {base_config.name}）；DP 副本形态当前只覆盖"
            " 64/128 核。")
    return config


def step_zero_pu_mapping(
    genesim: Path, ir_path: Path, num_stages: int, num_dpus: int, log_dir: Path,
    artifact: str, out_dir: Path | None = None,
) -> Path:
    """(0) GeneSim 给出固定 PU 映射，核对逐段的 Cluster 归属合理。

    这一段方向与其余三段相反：不是"编译器算完告诉 GeneSim"，而是"GeneSim 定下
    PU 映射、约束编译器"。产物是 PartitionPlan，由编译器侧转成 ShardStrategy。
    `num_dpus` 是每副本 DPU 数；DP 副本 >1 时方案的 dpu_to_cluster 覆盖全部
    物理 DPU（num_dpus × replicas）。
    """
    print("\n[0] GeneSim 固定 PU 映射 → PartitionPlan")
    tp_width = num_dpus // num_stages
    models_dir = Path(out_dir) if out_dir is not None else genesim / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    plan_path = models_dir / f"{artifact}_tp{tp_width}_pp{num_stages}_plan.json"
    _run(
        ["python", "scripts/export_fixed_pu_mapping.py",
         "--num-stages", str(num_stages), "--num-dpus", str(num_dpus),
         "--config", str(sim_config),
         "--ir", str(ir_path), "--out", str(plan_path), *mapping_args],
        cwd=genesim, log_path=log_dir / "0_pu_mapping.log",
    )

    plan = json.loads(plan_path.read_text())
    mapping = plan.get("dpu_to_cluster")
    if not mapping or len(mapping) != physical:
        raise StepFailed(
            f"方案里的 dpu_to_cluster 应有 {physical} 项（{num_dpus} DPU × "
            f"{replicas} 副本），实际 {len(mapping) if mapping else 0} 项"
        )
    if plan.get("num_stages") != num_stages or plan.get("num_dpus") != num_dpus:
        raise StepFailed(
            f"方案的段数/DPU 数与请求不一致：{plan.get('num_stages')}/{plan.get('num_dpus')}"
        )
    # 报告段内是否走快链路——同 Cluster 是 512 GB/s，跨 Cluster 是 128 GB/s。
    for stage in range(num_stages):
        members = [tuple(e) for e in mapping[stage * tp_width : (stage + 1) * tp_width]]
        shared = len(set(members)) == 1
        print(f"    stage{stage}: {members} "
              f"({'同 Cluster 快链路' if shared else '跨 Cluster'})")
    if replicas > 1:
        print(f"    DP 副本 ×{replicas}：副本 g 的物理 DPU = "
              f"[{num_dpus}*g, {num_dpus}*(g+1))")
    print(f"    方案: {plan_path.name}（source={plan.get('source', '未标注')}）")
    return plan_path


def _entry_is_host(
    op_id: int, ir_op: Dict[str, Any], entry: Dict[str, Any],
    sidecar: Optional[Dict[str, Any]],
) -> bool:
    """条目按 host 跳过 A 路检查的唯一证据链。

    `device_hint` 是被验条目自报的开关，不能单独证明落点：源 IR 的
    `device_hint=cpu`、`pimir_exempt_ops` 的豁免登记、以及 GEMM 的
    `host_gemms` 角色/权重证据三者同时成立才算 host。缺任何一项时条目按
    设备算子处理，必须给出分片、投影身份与算子编译分块。
    """
    if sidecar is None:
        return False
    if str(ir_op.get("device_hint", "")).lower() != "cpu":
        return False
    if str(entry.get("device_hint", "")).lower() != "cpu":
        return False
    exemption = (sidecar.get("pimir_exempt_ops") or {}).get(str(op_id))
    if not isinstance(exemption, dict):
        return False
    if str(exemption.get("device_hint", "")).lower() != "cpu":
        return False
    if ir_op.get("op_type") != "GEMM":
        return True
    host_evidence = (sidecar.get("host_gemms") or {}).get(str(op_id))
    return _host_gemm_evidence_matches(ir_op, exemption, host_evidence)


def _entry_class_problems(
    ir_ops: Dict[int, Dict[str, Any]],
    ops: Dict[str, Dict[str, Any]],
    *,
    strict: bool = True,
    sidecar: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """条目类别与字段必须与源 IR 一致：GEMM 走 A 路，其余算子都走 B 路。

    `shards` 与 `device_hint` 都是被验产物自报的字段，不能反过来决定类别或
    免掉 A 路检查：host 由源 IR 落点、豁免登记与 `host_gemms` 证据共同证明。
    与源 IR 矛盾时直接失败——B 路不得带分片；严格产物里的设备 GEMM 必须有
    分片；条目的 `op_type` 必须等于源 IR 的算子类型，设备 GEMM 的
    `semantic_role` 必须是源 IR 的投影身份。
    非严格旧式 sidecar 允许只写 `dpu_id` 的单 DPU GEMM 条目，这是旧格式的
    放置表达，不改变 A/B 路分类。
    """
    problems: List[str] = []
    for raw_op_id, entry in ops.items():
        op_id = int(raw_op_id)
        ir_op = ir_ops.get(op_id)
        if ir_op is None:
            continue  # 越界编号由覆盖审计的 extra 检查负责。
        source_type = str(ir_op.get("op_type", ""))
        declared_type = str(entry.get("op_type") or "")
        if declared_type and declared_type != source_type:
            problems.append(
                f"op{op_id} 的 op_type={declared_type!r} 与源 IR "
                f"{source_type!r} 不一致")
        elif strict and not declared_type:
            problems.append(f"op{op_id} 缺 op_type：条目类型必须与源 IR 一致")
        claims_host = str(entry.get("device_hint", "")).lower() == "cpu"
        host = claims_host and _entry_is_host(op_id, ir_op, entry, sidecar)
        if claims_host and not host:
            problems.append(
                f"op{op_id}（{source_type}）自称 host，但缺源 IR 的 "
                "device_hint=cpu、pimir_exempt_ops 登记或 host_gemms 证据")
        shards = entry.get("shards") or []
        if source_type == "GEMM":
            role = str(entry.get("semantic_role") or "")
            source_role = str(ir_op.get("semantic_role") or "")
            if strict and source_role and not role:
                problems.append(
                    f"op{op_id} 是设备 GEMM 却缺 semantic_role 投影身份")
            elif role != source_role:
                problems.append(
                    f"op{op_id} 的 semantic_role={role!r} 与源 IR "
                    f"{source_role!r} 不一致")
            if strict and not shards and not host:
                problems.append(f"op{op_id} 是设备 GEMM 却没有分片")
        elif shards:
            problems.append(
                f"op{op_id}（{source_type}）是非 GEMM 却带分片")
    return problems


def check_sidecar_entries(
    ir_ops: Dict[int, Dict[str, Any]],
    ops: Dict[str, Dict[str, Any]],
    required_roles: set[str] | frozenset[str],
    *,
    sidecar: Optional[Dict[str, Any]] = None,
) -> tuple[int, int]:
    """按条目类别分流核对 sidecar，返回 (GEMM 条数, 算子级条数)。

    sidecar 里两类条目的契约不同，用一套谓词查会把好的判成坏的：

      GEMM（A 路）   按图切分归属到各台 DPU，所以有 `shards` / `semantic_role`
                     / `kernel_tile_n`，pim mlir 是分块 GEMM
      算子级（B 路）  不做张量并行切分，`shards` 是空列表、没有投影身份，
                     pim mlir 是整算子级的相位链或单相 op

    类别只由**源 IR**决定，`shards` 是被验产物自报的字段，不能反过来定义类别；
    与 IR 矛盾的条目直接失败。两类共有的判据只有一条：`pimir_path` 必须在。
    缺了就说明这个算子的原语没进 GeneSim，仿真会静默退回手写模板——正是本脚本
    要防的退化。
    """
    from genesim_bridge.op_classify import MNEMONIC_OF

    class_problems = _entry_class_problems(ir_ops, ops, sidecar=sidecar)
    if class_problems:
        raise StepFailed(
            f"{len(class_problems)} 条 sidecar 条目的类别或字段与源 IR 矛盾"
            f"（如 {class_problems[0]}）：GEMM 走 A 路，其余算子都是 B 路，"
            "不能用 shards/device_hint 自报改写类别或跳过 host 证据")
    # GEMM 条目：图切分那一段的四项证据，逐项都要在。host GEMM 没有设备
    # 分片，由源 IR 落点、豁免登记与 `host_gemms` 证据共同核对。
    gemm_checks = {
        "shards（图切分归属，每台参与 DPU 各一项）": lambda e: bool(e.get("shards")),
        "shards[*].local_in/out_features（本地分片形状）": lambda e: all(
            s.get("local_in_features") and s.get("local_out_features")
            for s in e.get("shards", [])
        ),
        "semantic_role（投影身份）": lambda e: e.get("semantic_role") in required_roles,
        "kernel_tile_n（算子编译器实测分块）": lambda e: (e.get("kernel_tile_n") or 0) > 0,
    }
    # 算子级条目：op_type 要与源 IR 的类型一致（类别检查已钉住），并且是
    # mnemonic 单表认得的名字，否则它在 GeneSim 侧没有原语落点。
    bpath_checks = {
        "op_type（与源 IR 一致且在 mnemonic 单表里）":
            lambda e: e.get("op_type") in MNEMONIC_OF,
    }
    common_checks = {
        "pimir_path（pim mlir 落盘路径）": lambda e: bool(e.get("pimir_path")),
    }

    gemm_ops: Dict[str, Dict[str, Any]] = {}
    bpath_ops: Dict[str, Dict[str, Any]] = {}
    for raw_op_id, entry in ops.items():
        ir_op = ir_ops.get(int(raw_op_id))
        if ir_op is None:
            raise StepFailed(
                f"sidecar 里的 op{raw_op_id} 不在源 IR 中：编号已经错位，"
                "请用当前 IR 重新导出")
        target = gemm_ops if ir_op.get("op_type") == "GEMM" else bpath_ops
        target[raw_op_id] = entry

    for label, entries in (("GEMM", gemm_ops), ("算子级", bpath_ops)):
        checks = dict(common_checks)
        checks.update(gemm_checks if label == "GEMM" else bpath_checks)
        for field_label, predicate in checks.items():
            bad = [op_id for op_id, entry in entries.items()
                   if not (label == "GEMM" and _entry_is_host(
                       int(op_id), ir_ops[int(op_id)], entry, sidecar))
                   and not predicate(entry)]
            if bad:
                raise StepFailed(
                    f"{len(bad)} 个{label}算子缺 {field_label}，如 op{bad[:5]}"
                )
    return len(gemm_ops), len(bpath_ops)


def _placement_contradicts_exemption(placement: Any) -> bool:
    """豁免说 host，sidecar 的放置条目却给出设备执行证据。

    有分片、写了 `pimir_path` 或自称 `device_hint=pim` 都说明这个算子实际
    落在 DPU 上；两处证据矛盾时不能按 host 免掉 pimir。
    """
    if not isinstance(placement, dict) or not placement:
        return False
    if placement.get("shards") or placement.get("pimir_path"):
        return True
    return str(placement.get("device_hint", "")).lower() != "cpu"


def _host_gemm_evidence_matches(
    op: Dict[str, Any], entry: Dict[str, Any], host_evidence: Any,
) -> bool:
    """host GEMM 豁免必须与导出写下的 `host_gemms` 落点证据逐项一致。"""
    if int(op.get("expert_id", -1)) >= 0:
        return False
    if not isinstance(host_evidence, dict):
        return False
    if str(host_evidence.get("device_hint", "")).lower() != "cpu":
        return False
    role = str(op.get("semantic_role", ""))
    if str(host_evidence.get("semantic_role", "")) != role:
        return False
    weight = str(host_evidence.get("weight", ""))
    if not weight:
        return False
    declared = str(entry.get("weight", ""))
    return not declared or declared == weight


def _exemption_is_legitimate(
    op: Dict[str, Any], entry: Dict[str, Any], *,
    placement: Any = None, host_evidence: Any = None,
) -> bool:
    """豁免必须与源 IR 的真实落点一致；未知算子默认不放行。

    合法豁免只有模型入口/出口与 host 执行两类。host 证据由放置导出在
    `export_gemm` 里按 `spec.device` 写进 IR（`device_hint=cpu`）和 sidecar
    条目，不能用 `expert_id<0` 之类的身份推断——router、注意力投影与输出头
    同样满足那个条件，却明确落在 DPU 上。豁免还必须与 sidecar 的实际放置
    不矛盾：有 PIM 分片或 pimir 的算子不能同时按 host 免掉；host GEMM 的
    角色与权重身份要和 `host_gemms` 的导出证据对上。
    """
    declared = str(entry.get("op_type", ""))
    if declared and declared != str(op.get("op_type", "")):
        return False
    if _placement_contradicts_exemption(placement):
        return False
    if op.get("op_type") in ("MODEL_INPUT", "MODEL_OUTPUT"):
        return True
    if str(op.get("device_hint", "")).lower() != "cpu":
        return False
    if str(entry.get("device_hint", "")).lower() != "cpu":
        return False
    if op.get("op_type") == "GEMM":
        role = str(op.get("semantic_role", ""))
        if str(entry.get("semantic_role", "")) != role:
            return False
        return _host_gemm_evidence_matches(op, entry, host_evidence)
    return True


# 可被折进主算子的激活类型。与 `contracts/fusion_contract.py` 的两张融合表
# 一致：执行路径只折 linear 尾部激活（silu/relu/sigmoid）与门控激活（gelu）。
_ABSORBABLE_ACTIVATIONS = frozenset({"SILU", "GELU", "RELU", "SIGMOID"})


def _validate_sidecar_identity(
    ir: Dict[str, Any], sidecar: Dict[str, Any],
) -> None:
    """MoE 元数据与结构指纹必须与源 IR 一致。

    MoE 的 `moe_config` 不能缺席：128 专家与同形状的 dense sidecar 都可能有
    gate/up/down 投影，缺了身份就无法区分。结构指纹由内容重算，不看自报值。
    """
    experts = int(ir.get("moe_num_experts", 0) or 0)
    declared = sidecar.get("moe_config")
    if experts > 0:
        if not isinstance(declared, dict):
            raise StepFailed(
                f"源 IR 是 MoE 模型（{experts} 个专家），但 sidecar 没有 "
                "moe_config：无法核对专家几何与执行语义，请用当前 IR 重新导出。")
        expected = {
            "num_experts": experts,
            "top_k": int(ir.get("moe_top_k", 0) or 0),
            "intermediate_size": int(ir.get("moe_intermediate_size", 0) or 0),
            "execution": str(ir.get("moe_execution", "") or ""),
        }
        mismatch = {
            key: (declared.get(key), want)
            for key, want in expected.items()
            if declared.get(key) != want
        }
        if mismatch:
            raise StepFailed(
                "sidecar 的 moe_config 与源 IR 不一致："
                f"{mismatch}。sidecar 与 IR 不是同一个模型/同一套 MoE 语义。")
    elif isinstance(declared, dict):
        raise StepFailed(
            "sidecar 带 moe_config，但源 IR 不是 MoE 模型：两份产物不是同一次"
            "导出的同一模型。")

    try:
        actual = assert_ir_fingerprint(ir, "源 IR")
    except ValueError as exc:
        raise StepFailed(str(exc)) from exc
    declared_fingerprint = sidecar.get("ir_fingerprint")
    if declared_fingerprint:
        if str(declared_fingerprint) != actual:
            raise StepFailed(
                f"sidecar 的 ir_fingerprint={str(declared_fingerprint)[:16]} 与"
                f"源 IR 重算的 {actual[:16]} 不一致：两份产物不是同一个模型/"
                "同一套结构，放置结果会钉到别的算子上。")
    elif str(ir.get("model_fingerprint", "")):
        raise StepFailed(
            f"sidecar 没有 ir_fingerprint，而源 IR 带结构指纹 "
            f"{str(ir.get('model_fingerprint'))[:16]}：无法证明两份产物同源。")


def validate_sidecar_contract(
    ir: Dict[str, Any], sidecar: Dict[str, Any], *,
    strict_pimir: Optional[bool] = None,
) -> None:
    """编译器侧唯一的严格产物验证器。

    导出、skip-simulation、仿真前复核、仿真 IR 对照与 trace 验收共用这一份
    规则：模型/MoE 元数据、结构指纹、容量三件套、逐条豁免、吸收结构、逐
    op_id 专家身份与 pimir 产物的可读性/哈希缺一项都不放行。单链没有精化
    步，吸收编号不再回写，融合清单按导出阶段口径单独成立。

    `strict_pimir` 是调用方的严格性上下文，与 sidecar 自报取并集：配置显式
    要求严格时，删掉自报也不能退回兼容分支。None 表示调用方没有声明，只看
    产物自报（单元测试与覆盖审计组件用）。直接 GeneSim 仍保留独立复核。
    """
    _validate_sidecar_identity(ir, sidecar)
    audit_sidecar_coverage(ir, sidecar, strict_pimir=strict_pimir)


def _config_requires_pimir(loaded: Dict[str, Any]) -> bool:
    """仿真配置是否显式要求严格 pimir 契约。"""
    scheduler = loaded.get("scheduler") or {}
    return bool(scheduler.get("require_compiler_pimir", False))


def _validate_sidecar_hw_budget(sidecar: Dict[str, Any]) -> None:
    """严格产物必须回传完整容量契约：总容量、系统预留与对齐缺一不可。

    三者共同决定「三区 + 内核 tile」的可用预算；缺一个或任一偏离都会让编译器
    与 GeneSim 各算一套容量。严格性来自调用方配置与 sidecar 自报的并集，
    只有双方都明确非严格的旧式 sidecar 才允许没有这个字段。
    """
    from memory.mem_planner import default_hw_budget

    declared = sidecar.get("hw_budget")
    if not isinstance(declared, dict):
        raise StepFailed(
            "严格产物（配置显式要求或 sidecar 自报 requires_pimir）没有 "
            "hw_budget：容量契约不能缺席。请用当前主链重新导出。")
    expected = default_hw_budget()
    problems = []
    for field, want in (
            ("mram_bytes_per_dpu", expected.mram_bytes),
            ("sys_reserve_bytes", expected.sys_reserve_bytes),
            ("align", expected.align)):
        value = declared.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            problems.append(f"{field}={value!r} 不是正整数")
            continue
        if value != want:
            problems.append(f"{field}={value} 与容量契约 {want} 不一致")
    if problems:
        raise StepFailed(
            "sidecar 的 hw_budget 与容量契约不一致："
            + "；".join(problems)
            + "。需求 §2.1 P0-3 的 8 DPU × 8 GiB、64 MiB 系统预留与 64 字节"
            "对齐是硬约束，不能用更宽松的预算进仿真。")


def _validate_absorbed_ops(
    ir: Dict[str, Any], sidecar: Dict[str, Any],
) -> None:
    """被吸收节点必须由融合清单与 IR 依赖边唯一证明。

    `absorbed_ops` 是 sidecar 自报的，不能当作无需证明的事实：伪造一个设备
    算子编号就能让它从覆盖校验里消失。合法吸收只有一种结构——主算子在融合
    清单里按 (层, 角色, 专家) 声明了同名激活，被吸收节点是该主算子在 IR 里的
    唯一消费者，且主算子自己有 pimir。

    单链没有精化步，`absorbed_ops` 不再回写；清单里的融合声明按导出阶段
    口径单独成立，其真实性由 `fused_kernels_missing_act_spec` 核对。
    """
    absorbed = {int(op_id) for op_id in (sidecar.get("absorbed_ops") or [])}
    manifest = {
        (int(entry["layer"]), str(entry["role"]),
         int(entry.get("expert", -1)), str(entry["activation"]).lower())
        for entry in (sidecar.get("fused_activations") or [])
    }
    if not absorbed and not manifest:
        return
    if absorbed and not manifest:
        raise StepFailed(
            f"sidecar 声明了 {len(absorbed)} 个被吸收算子，但没有 "
            "fused_activations：无法证明它们真的被折进了主算子。")

    by_id = {int(op["op_id"]): op for op in ir.get("operators", [])}
    layer_of = {
        int(op_id): layer
        for layer, group in enumerate(ir.get("subgraphs") or [])
        for op_id in group
    }
    inputs: Dict[int, list] = {}
    consumers: Dict[int, set] = {}
    for edge in ir.get("dependencies") or []:
        src, dst = int(edge["src_op_id"]), int(edge["dst_op_id"])
        inputs.setdefault(dst, []).append(src)
        consumers.setdefault(src, set()).add(dst)
    entries = sidecar.get("operators") or {}

    problems: list[str] = []
    absorbed_signatures: set = set()
    for op_id in sorted(absorbed):
        op = by_id.get(op_id)
        if op is None:
            problems.append(f"op{op_id} 不在源 IR 里")
            continue
        if op.get("op_type") not in _ABSORBABLE_ACTIVATIONS:
            problems.append(
                f"op{op_id} 是 {op.get('op_type')}，只有激活可以被吸收")
            continue
        producers = inputs.get(op_id) or []
        if len(producers) != 1:
            problems.append(
                f"op{op_id} 有 {len(producers)} 个生产者，无法唯一确定被折进"
                "哪个主算子")
            continue
        main = by_id.get(producers[0])
        if main is None or main.get("op_type") != "GEMM":
            problems.append(f"op{op_id} 的生产者不是主算子 GEMM")
            continue
        main_id = int(main["op_id"])
        readers = consumers.get(main_id) or set()
        if readers != {op_id}:
            others = sorted(readers - {op_id})
            problems.append(
                f"op{op_id} 的主算子 op{main_id} 还有其它消费者 "
                f"op{others[:5]}：折叠会改写另一个读者要的激活前值")
            continue
        if layer_of.get(main_id) != layer_of.get(op_id):
            problems.append(f"op{op_id} 与主算子不在同一层")
            continue
        triple = (
            layer_of.get(main_id, -1),
            str(main.get("semantic_role", "")),
            int(main.get("expert_id", -1)),
            str(op["op_type"]).lower(),
        )
        if triple not in manifest:
            problems.append(
                f"op{op_id} 的生产主算子 {triple[:3]} 不在融合清单里")
            continue
        main_entry = entries.get(str(main_id)) or {}
        if not main_entry.get("pimir_path"):
            problems.append(
                f"op{op_id} 的主算子 op{main_id} 没有 pimir_path："
                "激活折进了一个没有真实产物的算子")
            continue
        absorbed_signatures.add(triple)

    if problems:
        raise StepFailed(
            f"absorbed_ops 与融合清单不自洽：{'；'.join(problems)}。"
            "被吸收编号只能由 (层, 角色, 专家) + 主算子 pimir + IR 依赖边"
            "唯一证明，不能自报。")
    # 反向（清单 → 被吸收编号）不要求：单链没有精化步回写吸收编号。
    # 清单本身的真实性由 `fused_kernels_missing_act_spec` 核对——折过
    # 激活的 kernel 必须带 act_spec。


def _invalid_exemptions(
    ir: Dict[str, Any], sidecar: Dict[str, Any],
) -> list[int]:
    """逐条核对 `pimir_exempt_ops` 与源 IR 的真实落点，返回不合法编号。

    覆盖审计、skip-simulation、仿真前复核与 trace 验收共用这一份规则：
    豁免必须落在 host（`device_hint=cpu`）或是模型边界，且 sidecar 条目
    带有导出时写下的落点证据。仅凭 `expert_id<0` 之类的身份推断不算证据。
    同一算子的实际放置条目与 `host_gemms` 证据也在这里交叉核对：一边按
    host 免掉 pimir、另一边却写着 PIM 分片或 pimir，两处证据矛盾即失败。
    """
    ir_ops = {int(op["op_id"]): op for op in ir.get("operators", [])}
    placements = sidecar.get("operators") or {}
    host_gemms = sidecar.get("host_gemms") or {}
    invalid: list[int] = []
    for raw_op_id, entry in (sidecar.get("pimir_exempt_ops") or {}).items():
        op_id = int(raw_op_id)
        op = ir_ops.get(op_id)
        if op is None or not _exemption_is_legitimate(
                op, entry or {}, placement=placements.get(raw_op_id),
                host_evidence=host_gemms.get(raw_op_id)):
            invalid.append(op_id)
    return sorted(invalid)


def _moe_expert_triples(
    ir: Dict[str, Any],
) -> Dict[int, tuple[int, str, int]]:
    """源 IR 里专家 GEMM 的 (层号, 投影身份, 专家号)，按 op_id 索引。"""
    layer_of = {
        int(op_id): layer
        for layer, group in enumerate(ir.get("subgraphs") or [])
        for op_id in group
    }
    triples: Dict[int, tuple[int, str, int]] = {}
    for op in ir.get("operators", []):
        expert = int(op.get("expert_id", -1))
        if expert < 0 or op.get("op_type") != "GEMM":
            continue
        op_id = int(op["op_id"])
        triples[op_id] = (
            layer_of.get(op_id, -1),
            str(op.get("semantic_role", "")),
            expert,
        )
    return triples


def _moe_identity_problems(
    ir: Dict[str, Any], sidecar: Dict[str, Any],
) -> list[str]:
    """逐 op_id 核对专家 GEMM 的 (层, 角色, 专家, 权重) 身份。

    编译器导出审计与 trace 验收共用这一份规则：集合相等不能证明产物同源，
    同层两个专家互换后三元组集合仍然相同。
    """
    expected = _moe_expert_triples(ir)
    if not expected:
        return []
    ops = sidecar.get("operators") or {}
    problems: list[str] = []
    for op_id, (layer, role, expert) in sorted(expected.items()):
        entry = ops.get(str(op_id)) or {}
        declared = (
            str(entry.get("semantic_role", "")),
            int(entry.get("expert_id", -1)),
        )
        if declared != (role, expert):
            problems.append(
                f"op{op_id}(IR {role}/{expert} vs sidecar "
                f"{declared[0]}/{declared[1]})")
            continue
        weight = str(entry.get("weight", ""))
        if (f"layers.{layer}." not in weight
                or f"experts.{expert}.{role}.weight" not in weight):
            problems.append(
                f"op{op_id}(期望 layers.{layer}…experts.{expert}."
                f"{role}.weight，实际 {weight or '缺 weight'})")
    return problems


_PIMIR_TRACE_TOKENS_RE = re.compile(r"pim\.traceTokens\s*=\s*(\d+)")
_PIMIR_FUNC_ARGS_RE = re.compile(
    r"tt\.func\s+@\w+\s*\((.*?)\)\s*attributes", re.S)
_PIMIR_ARROW_RE = re.compile(r"->\s*([^\n]+)")
_PIMIR_TENSOR_RE = re.compile(r"tensor<([0-9]+(?:x[0-9]+)*)x[a-z0-9]+>")
_PIMIR_GEMM_OP_RE = re.compile(r"\b(tt\.dot|pim\.matmul)\b")
_PIMIR_TILE_N_RE = re.compile(r'"?pim\.tile-n"?\s*=\s*(\d+)')
_PIMIR_TILE_K_RE = re.compile(r'"?pim\.tile-k"?\s*=\s*(\d+)')
_PIMIR_ACT_SPEC_RE = re.compile(r"#pim\.act_spec<kind\s*=\s*(\w+)>")
_PIMIR_ELTWISE_RE = re.compile(r"#pim\.eltwise<(\w+)>")
_PIMIR_ACTIVATION_RE = re.compile(r"#pim\.activation<(\w+)>")
# 顶层算子行：`%0 = pim.lut %a ...` 或 `pim.kv_cache %a ...`。`#pim.unit<>`
# 这类属性引用前面紧跟 `#`，不是算子；`pim.target = ...` 后面不是操作数。
_PIMIR_TOP_LEVEL_OP_RE = re.compile(r"(?<![\w#])pim\.(\w+)\s+%")
_PIMIR_KV_FIXED_IN_RE = re.compile(r"pim\.kvFixedIn\s*=\s*(\d+)")
_PIMIR_KV_FIXED_OUT_RE = re.compile(r"pim\.kvFixedOut\s*=\s*(\d+)")
_PIMIR_SCF_FOR_RE = re.compile(
    r"scf\.for\s+%\S+\s*=\s*%(\w+?)\s+to\s+%(\w+?)\s+step\s+%(\w+?)\s")
_PIMIR_CONST_RE = re.compile(
    r"%(\S+)\s*=\s*arith\.constant\s+(-?\d+)\s*:\s*i\d+")


def _split_top_level(text: str) -> List[str]:
    """按顶层逗号切分 MLIR 片段：尖括号/方括号/花括号内的逗号不切。"""
    parts: List[str] = []
    depth = 0
    start = 0
    for index, char in enumerate(text):
        if char in "<([{":
            depth += 1
        elif char in ">)]}":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:index])
            start = index + 1
    parts.append(text[start:])
    return parts


def _positive_attr(pattern: "re.Pattern[str]", text: str) -> bool:
    """pimir 的整数属性是否出现且为正：0 表示这部分不随 KV 历史重复。"""
    match = pattern.search(text)
    return match is not None and int(match.group(1)) > 0


def _pimir_unit_facts(text: str) -> Dict[str, Any]:
    """解析 pimir 的编译单位：trace token 数与参数/结果张量形状。

    B 路 pimir 的函数参数按位置对应操作数（memdesc/scalar 记 None），最后
    一条带 `->` 的 op 的结果是函数输出。`pim.traceTokens` 缺失时 `tokens`
    为 None，由严格产物校验拒绝。同时解析 A 路需要的分块 GEMM 事实（原语、
    tile 属性、`tt.dot` 的三维与循环嵌套、融合激活种类）与 B 路语义指纹
    事实（顶层原语、激活/逐元素种类、块循环与 KV 固定开销标注）：两种产物
    共用同一份文本解析，避免一个入口解析、另一个入口只信 sidecar 自报。
    """
    tokens_match = _PIMIR_TRACE_TOKENS_RE.search(text)
    tokens = int(tokens_match.group(1)) if tokens_match else None

    def dims(match) -> List[int]:
        return [int(dim) for dim in match.group(1).split("x")]

    input_shapes: List[Optional[List[int]]] = []
    args_text = _PIMIR_FUNC_ARGS_RE.search(text)
    if args_text:
        for arg in _split_top_level(args_text.group(1)):
            match = _PIMIR_TENSOR_RE.search(arg)
            input_shapes.append(dims(match) if match else None)
    output_shapes: List[List[int]] = []
    arrows = _PIMIR_ARROW_RE.findall(text)
    if arrows:
        for part in _split_top_level(arrows[-1]):
            output_shapes.extend(dims(match)
                                 for match in _PIMIR_TENSOR_RE.finditer(part))

    gemm_lines = [
        line for line in text.splitlines() if _PIMIR_GEMM_OP_RE.search(line)
    ]
    primitive = (
        _PIMIR_GEMM_OP_RE.search(gemm_lines[0]).group(1)
        if gemm_lines else None
    )
    m = k = n = None
    if gemm_lines:
        shapes = [tuple(int(dim) for dim in match.groups())
                  for match in re.finditer(
                      r"tensor<(\d+)x(\d+)x[a-z0-9]+", gemm_lines[0])]
        if len(shapes) >= 3:
            m, k, n = shapes[0][0], shapes[0][1], shapes[2][1]
    tile_n = _PIMIR_TILE_N_RE.search(text)
    tile_k = _PIMIR_TILE_K_RE.search(text)
    activation = _PIMIR_ACT_SPEC_RE.search(gemm_lines[0]) if gemm_lines else None
    eltwise = _PIMIR_ELTWISE_RE.search(text)
    constants = {
        match.group(1): int(match.group(2))
        for match in _PIMIR_CONST_RE.finditer(text)
    }
    loops: List[tuple[int, int]] = []
    for match in _PIMIR_SCF_FOR_RE.finditer(text):
        bound = constants.get(match.group(2))
        step = constants.get(match.group(3))
        if bound is not None and step is not None:
            loops.append((bound, step))
    return {
        "tokens": tokens,
        "input_shapes": input_shapes,
        "output_shapes": output_shapes,
        "primitive": primitive,
        "gemm_ops": len(gemm_lines),
        "m": m,
        "k": k,
        "n": n,
        "tile_n": int(tile_n.group(1)) if tile_n else None,
        "tile_k": int(tile_k.group(1)) if tile_k else None,
        "activation": activation.group(1) if activation else None,
        "eltwise_kind": eltwise.group(1) if eltwise else None,
        "loops": loops,
        "has_phase": "#pim.phase_spec" in text,
        # B 路语义指纹：顶层原语与关键属性必须与源 IR 的算子类型对应。
        "top_level_ops": [
            match.group(1) for match in _PIMIR_TOP_LEVEL_OP_RE.finditer(text)
        ],
        "activation_kind": (
            match.group(1) if (match := _PIMIR_ACTIVATION_RE.search(text))
            else None),
        "has_rms_norm": "rmsNorm" in text,
        "has_rotate_half": "rotateHalf" in text,
        "has_source_sub_blocks": "sourceSubBlocks" in text,
        "has_kv_block_tokens": "pim.kvBlockTokens" in text,
        "has_stationarity_kv": "#pim.stationarity<kv>" in text,
        "kv_fixed_in_positive": _positive_attr(_PIMIR_KV_FIXED_IN_RE, text),
        "kv_fixed_out_positive": _positive_attr(_PIMIR_KV_FIXED_OUT_RE, text),
        "has_slot_tokens": bool(re.search(r"slotTokens\s*=\s*\d+", text)),
        "has_slot_elems": "slotElems" in text,
        "has_reciprocal_lut": "#pim.activation<reciprocal>" in text,
    }


def _pimir_unit_problems(
    op_type: str, entry: Dict[str, Any], facts: Dict[str, Any], label: str,
) -> List[str]:
    """sidecar 的编译单位必须与它引用的 pimir 实产一致。

    `trace_tokens` 要与 pimir 的 `pim.traceTokens` 相等；`local_*_shapes`
    的末维（具体特征/本地宽）要与 pimir 对应参数或结果的末维相等。pimir
    是单位的唯一真源，sidecar 自报字段只允许作为它的同源副本。
    SPLIT 的 pimir 是纯视图，输出类型记的是完整输入形状，而 IR 只记一个
    代表切片，所以输出末维对 SPLIT 不适用。
    """
    problems: List[str] = []
    declared_tokens = int(entry["trace_tokens"])
    pimir_tokens = facts.get("tokens")
    if pimir_tokens is None:
        problems.append(
            f"{label} 的 pimir 没有 pim.traceTokens：编译单位无法与实产绑定")
    elif int(pimir_tokens) != declared_tokens:
        problems.append(
            f"{label} 的 pimir traceTokens={pimir_tokens} 与 sidecar 的 "
            f"trace_tokens={declared_tokens} 不一致")
    comparisons = [("输入", "local_input_shapes", facts.get("input_shapes") or [])]
    if op_type != "SPLIT":
        comparisons.append(
            ("输出", "local_output_shapes", facts.get("output_shapes") or []))
    for kind, key, actual_shapes in comparisons:
        for index, shape in enumerate(entry.get(key) or []):
            if index >= len(actual_shapes):
                continue
            actual = actual_shapes[index]
            if not actual:
                continue
            feature = shape[-1] if shape else None
            if not isinstance(feature, int) or isinstance(feature, bool):
                continue
            if actual[-1] != feature:
                problems.append(
                    f"{label} 的{kind}[{index}] 特征维 {feature} 与 pimir "
                    f"末维 {actual[-1]} 不一致")
    return problems


# B 路算子类型 -> (必需顶层原语的多重集, 允许的顶层原语集合, 必需事实)。
# 只登记按真实编译实产校准过的类型；表是闭合的，未登记类型在严格产物里
# 直接拒绝。事实名对应 `_pimir_unit_facts` 的键，布尔事实的期望值为 True。
# GeneSim 的 `pim.pimir_trace.BPATH_PIMIR_SEMANTICS` 持有同一份表，跨仓
# 测试逐值钉住；只改一侧会失败。
_BPATH_PIMIR_SEMANTICS: Dict[
    str, Tuple[Tuple[str, ...], frozenset, Tuple[Tuple[str, Any], ...]]
] = {
    "RMSNORM": (("normalize",), frozenset({"normalize"}),
                (("has_rms_norm", True),)),
    "SILU": (("lut",), frozenset({"lut"}),
             (("activation_kind", "silu"),)),
    "GELU": (("lut",), frozenset({"lut"}),
             (("activation_kind", "gelu"),)),
    "VECTOR_ADD": (("eltwise",), frozenset({"eltwise"}),
                   (("eltwise_kind", "add"),)),
    "VECTOR_MUL": (("eltwise",), frozenset({"eltwise"}),
                   (("eltwise_kind", "mul"),)),
    "PAGED_ATTN": (("paged_attn",), frozenset({"paged_attn"}),
                   (("has_slot_tokens", True), ("has_slot_elems", True))),
    # ROPE 的实产是三相 pim.eltwise 链，`pim.rope` 只出现在发射端 IR 里。
    "ROPE": (("eltwise", "eltwise", "eltwise"), frozenset({"eltwise"}),
             (("has_rotate_half", True), ("has_source_sub_blocks", True))),
    "TRANSPOSE": (("transpose",), frozenset({"transpose"}), ()),
    "SPLIT": (("split_heads",), frozenset({"split_heads"}), ()),
    "CONCAT": (("concat",), frozenset({"concat"}), ()),
    "RESHAPE": (("reshape",), frozenset({"reshape"}), ()),
    "GATHER": (("gather",), frozenset({"gather"}), ()),
    "MEM_COPY": (("kv_cache",), frozenset({"kv_cache"}), ()),
    "QUANT": (("global_pool", "lut"),
              frozenset({"global_pool", "lut", "kantor"}), ()),
    # 四节点注意力的真实产物：MASK 单原语；SOFTMAX 展开成
    # reduce/exp/reciprocal 链；两次矩阵乘靠固定读写端区分得分与上下文。
    "MASK": (("mask",), frozenset({"mask"}),
             (("has_kv_block_tokens", True),)),
    "SOFTMAX": (("reduce_axis", "eltwise", "lut"),
                frozenset({"reduce_axis", "eltwise", "lut"}),
                (("activation_kind", "exp"),
                 ("has_reciprocal_lut", True),
                 ("has_kv_block_tokens", True))),
    "GEMV_SCORE": (("matmul",), frozenset({"matmul"}),
                   (("has_kv_block_tokens", True),
                    ("has_stationarity_kv", True),
                    ("kv_fixed_in_positive", True))),
    "GEMV_CONTEXT": (("matmul",), frozenset({"matmul"}),
                     (("has_kv_block_tokens", True),
                      ("has_stationarity_kv", True),
                      ("kv_fixed_out_positive", True))),
}


def _bpath_pimir_semantic_problems(
    op_type: str, facts: Dict[str, Any], label: str,
) -> List[str]:
    """核对 B 路 pimir 的顶层原语与关键属性是否真是该算子的编译实产。

    只比 token 数与特征末维发现不了同宽不同类型的产物互换：ROPE 的全部
    条目指向一份 RMSNORM pimir 后，路径、哈希、形状与字节都成立，代价却
    按另一种原语计算。这里按闭合表核对顶层原语多重集、允许集合与必需事实；
    未登记的类型直接拒绝，宁可要求重新校准也不放行未知语义。
    """
    spec = _BPATH_PIMIR_SEMANTICS.get(op_type)
    if spec is None:
        return [
            f"{label}（{op_type}）没有登记 B 路 pimir 语义指纹：严格契约"
            "只接受按真实实产校准过的算子类型"
        ]
    required_ops, allowed_ops, markers = spec
    ops = [str(op) for op in (facts.get("top_level_ops") or [])]
    problems: List[str] = []
    unexpected = sorted({op for op in ops if op not in allowed_ops})
    if unexpected:
        problems.append(
            f"{label}（{op_type}）的 pimir 顶层原语 {unexpected} 不在 "
            f"{sorted(allowed_ops)} 里：引用的不是该算子的编译实产")
    remaining = list(ops)
    missing: List[str] = []
    for required in required_ops:
        if required in remaining:
            remaining.remove(required)
        else:
            missing.append(required)
    if missing:
        problems.append(
            f"{label}（{op_type}）的 pimir 缺少顶层原语 {sorted(missing)}："
            f"该类型必须由 {list(required_ops)} 这些原语实现")
    for key, expected in markers:
        actual = facts.get(key)
        matched = (
            actual is expected if isinstance(expected, bool)
            else actual == expected)
        if not matched:
            problems.append(
                f"{label}（{op_type}）的 pimir 语义事实 {key}={actual!r}，"
                f"应为 {expected!r}：该属性缺失或属于另一个算子")
    return problems


def _bpath_unit_contract_problems(
    ir: Dict[str, Any], sidecar: Dict[str, Any], *, strict: bool,
    pimir_facts: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[str]:
    """严格产物里每条 B 路 pimir 都必须带完整的编译单位。

    单位是 trace 与运行期形状同源的唯一证据：`trace_tokens` 决定重复次数，
    `local_*_shapes` 用 Tq/Tp+Tq 标注 token 维与历史维、其余维是本地宽。
    条目类别只由源 IR 决定（GEMM 走 A 路，其余都是 B 路），B 路自报的非空
    `shards` 不能跳过这份检查。单位数值还必须与所引用 pimir 的
    `pim.traceTokens` 和特征末维一致，否则 sidecar 只是自证。
    导出、skip-simulation、仿真前复核与仿真 IR 对照共用这一份检查；只挂在
    trace 入口会让前三者签发一份 GeneSim 严格入口必然拒绝的产物。
    """
    if not strict:
        return []
    ops = sidecar.get("operators") or {}
    absorbed = {int(op_id) for op_id in (sidecar.get("absorbed_ops") or [])}
    exempt = {int(op_id) for op_id in
              (sidecar.get("pimir_exempt_ops") or {})}
    unit_keys = ("trace_tokens", "local_input_shapes", "local_output_shapes")
    facts_by_path = pimir_facts or {}
    problems: List[str] = []
    for op in ir.get("operators", []):
        op_id = int(op["op_id"])
        if op.get("op_type") in ("MODEL_INPUT", "MODEL_OUTPUT"):
            continue
        if op_id in absorbed or op_id in exempt:
            continue
        entry = ops.get(str(op_id)) or {}
        if op.get("op_type") == "GEMM":
            # GEMM 的 pimir 按本地分片形状编译；缺 pimir 由覆盖审计报。
            continue
        if entry.get("shards"):
            problems.append(
                f"op{op_id}（{op.get('op_type')}）是非 GEMM 却带分片：B 路"
                "不能借分片跳过编译单位")
            continue
        if not entry.get("pimir_path"):
            continue
        missing = [key for key in unit_keys if entry.get(key) is None]
        if missing:
            problems.append(
                f"op{op_id}（{op.get('op_type')}）缺编译单位 {missing}")
            continue
        tokens = entry["trace_tokens"]
        if (not isinstance(tokens, int) or isinstance(tokens, bool)
                or tokens <= 0):
            problems.append(f"op{op_id} 的 trace_tokens={tokens!r} 不是正整数")
            continue
        problems.extend(_unit_shape_role_problems(
            op, entry, f"op{op_id}"))
        facts = facts_by_path.get(entry["pimir_path"])
        if facts is None:
            problems.append(
                f"op{op_id} 的 pimir 产物不可读：无法核对编译单位")
            continue
        problems.extend(_pimir_unit_problems(
            op.get("op_type", ""), entry, facts, f"op{op_id}"))
        # 顶层原语与关键属性必须与算子类型对应（与 GeneSim 的
        # `_assert_pimir_operator_semantics` 同一张表）：同宽不同类型的
        # 产物互换只靠 op_type 自报和形状核对发现不了。
        problems.extend(_bpath_pimir_semantic_problems(
            str(op.get("op_type", "")), facts, f"op{op_id}"))
    return problems


def _apath_facts_problems(
    entry: Dict[str, Any], facts: Dict[str, Any], tile_n: int, label: str,
) -> List[str]:
    """把一条设备 GEMM 的 pimir 事实与 sidecar 分片逐项对齐。"""
    problems: List[str] = []
    if facts.get("primitive") is None:
        return [
            f"{label} 的 pimir 不是分块 GEMM 原语（没有 tt.dot/pim.matmul）："
            "A 路条目指向了 B 路产物"
        ]
    if facts.get("gemm_ops") != 1:
        problems.append(
            f"{label} 的 pimir 含 {facts.get('gemm_ops')} 个 GEMM 原语："
            "编译单位必须是单个 tt.dot")
    if facts.get("tokens") is not None:
        problems.append(
            f"{label} 的 pimir 带 pim.traceTokens：这是 B 路的 1-token 编译"
            "单位，不是该分片的实测分块 GEMM")
    if facts.get("has_phase"):
        problems.append(f"{label} 的 pimir 带相位链：这是 B 路产物")
    if facts.get("tile_n") != tile_n:
        problems.append(
            f"{label} 的 pimir tile-n={facts.get('tile_n')!r} 与 sidecar 的 "
            f"kernel_tile_n={tile_n} 不一致")
    tile_k = facts.get("tile_k")
    if not isinstance(tile_k, int) or isinstance(tile_k, bool) or tile_k <= 0:
        problems.append(f"{label} 的 pimir 没有正整数 pim.tile-k")
        return problems
    if facts.get("m") != 1:
        problems.append(
            f"{label} 的 tt.dot M={facts.get('m')!r} 不是 1：编译单位不是"
            "单 token 的分块 GEMM")
    if facts.get("k") != tile_k:
        problems.append(
            f"{label} 的 tt.dot K={facts.get('k')!r} 与 pimir tile-k={tile_k}"
            " 不一致")
    if facts.get("n") != tile_n:
        problems.append(
            f"{label} 的 tt.dot N={facts.get('n')!r} 与 kernel_tile_n="
            f"{tile_n} 不一致")
    loops = set(facts.get("loops") or [])
    for shard in entry.get("shards") or []:
        local_in = shard.get("local_in_features")
        local_out = shard.get("local_out_features")
        if (not isinstance(local_in, int) or isinstance(local_in, bool)
                or local_in <= 0 or not isinstance(local_out, int)
                or isinstance(local_out, bool) or local_out <= 0):
            problems.append(
                f"{label} 的分片本地形状 {local_in!r}×{local_out!r} 不是"
                "正整数")
            continue
        if facts.get("n") is not None and facts["n"] > local_out:
            problems.append(
                f"{label} 的 tt.dot N={facts['n']} 大于本地输出宽 "
                f"{local_out}：pimir 不是这个分片的产物")
        expected = set()
        if local_in > tile_k:
            expected.add((local_in, tile_k))
        if local_out > tile_n:
            expected.add((local_out, tile_n))
        if facts.get("primitive") == "tt.dot":
            missing = sorted(expected - loops)
            if missing:
                problems.append(
                    f"{label} 的 tt.dot 循环缺少 {missing}：pimir 的 K/N "
                    f"分块与本地形状 {local_in}×{local_out} 不符")
            extra = sorted(loops - expected)
            if extra:
                problems.append(
                    f"{label} 的 tt.dot 循环多出 {extra}：pimir 不是该分片"
                    "的单层 K/N 分块 GEMM")
    return problems


def _apath_unit_problems(
    ir: Dict[str, Any], sidecar: Dict[str, Any], *,
    pimir_facts: Dict[str, Dict[str, Any]],
) -> List[str]:
    """严格产物里每条设备 GEMM 的 pimir 必须是该分片的实测分块 GEMM。

    A 路与 round18 的 B 路对称：sidecar 只回传路径与哈希时，把全部 GEMM
    指向一份 B 路逐元素产物、或换成另一分片宽度的 GEMM，五个编译器入口
    都会签发，仿真代价可以任意伪造。这里按源 IR 逐条核对：

      (a) 产物是分块 GEMM 原语（`tt.dot`/`pim.matmul`），不带
          `pim.traceTokens` 与相位链；
      (b) `tt.dot` 的 M/K/N 与分片 `local_in/out_features`、
          `kernel_tile_n` 和 pimir 的 tile 属性一致，K/N 循环嵌套与之对应；
      (c) 融合清单声明了激活的投影，产物必须带同名 `act_spec`，反向也不能
          多带——融合状态会改写发射语义与代价。

    host GEMM（源 IR `device_hint=cpu`、豁免登记与 `host_gemms` 证据齐全）
    没有 pimir，不参与本项；豁免与路径缺失由覆盖审计另行报告。
    """
    ops = sidecar.get("operators") or {}
    exempt = {int(op_id) for op_id in
              (sidecar.get("pimir_exempt_ops") or {})}
    manifest = {
        (int(entry["layer"]), str(entry["role"]),
         int(entry.get("expert", -1))): str(entry["activation"]).lower()
        for entry in (sidecar.get("fused_activations") or [])
    }
    layer_of = {
        int(op_id): layer
        for layer, group in enumerate(ir.get("subgraphs") or [])
        for op_id in group
    }
    problems: List[str] = []
    for op in ir.get("operators", []):
        if op.get("op_type") != "GEMM":
            continue
        op_id = int(op["op_id"])
        if op_id in exempt:
            continue
        entry = ops.get(str(op_id)) or {}
        if not entry.get("pimir_path"):
            continue  # 缺路径由覆盖审计报告。
        if str(entry.get("device_hint", "")).lower() == "cpu":
            # 合法 host GEMM 不写 pimir；自称 host 却缺证据的条目已由类别
            # 检查拒绝，能走到这里的只剩合法 host。
            continue
        if not entry.get("shards"):
            continue  # 空分片由类别检查报告。
        tile_n = entry.get("kernel_tile_n")
        if (not isinstance(tile_n, int) or isinstance(tile_n, bool)
                or tile_n <= 0):
            problems.append(
                f"op{op_id} 的 kernel_tile_n={tile_n!r} 不是正整数："
                "A 路条目必须回传算子编译器实测分块")
            continue
        facts = pimir_facts.get(entry["pimir_path"])
        if facts is None:
            problems.append(
                f"op{op_id} 的 pimir 产物不可读：无法核对 A 路编译单位")
            continue
        label = f"op{op_id}"
        problems.extend(_apath_facts_problems(entry, facts, tile_n, label))
        triple = (
            layer_of.get(op_id),
            str(op.get("semantic_role", "")),
            int(op.get("expert_id", -1)),
        )
        expected_act = str(manifest.get(triple) or "")
        actual_act = str(facts.get("activation") or "")
        if expected_act != actual_act:
            problems.append(
                f"{label} 的 pimir 激活 {actual_act or '无'} 与融合清单的 "
                f"{expected_act or '无'} 不一致（{triple[:2]}，expert="
                f"{triple[2]}）：融合状态必须由 pimir 实产证明")
    return problems


def audit_sidecar_coverage(
    ir: Dict[str, Any], sidecar: Dict[str, Any], *,
    strict_pimir: Optional[bool] = None,
) -> None:
    """以源 IR 为准核对 sidecar 覆盖，与算子最终落到哪种设备无关。

    覆盖集合由源 IR 定义：除模型边界、被吸收节点与显式豁免外，每个算子都
    必须有 pimir_path；严格上下文（sidecar 自报或调用方显式严格）还必须核对
    文件可读、哈希正确，产物校验不允许由入口关闭。豁免只允许模型边界/host/
    非 DPU 稠密 GEMM，未知设备算子直接失败。MoE 再按 (层号, 投影身份, 专家号)
    核对 gate/up/down 完整集合，不能只取专家号并集。主链导出、skip-simulation
    与仿真前核对共用这一份契约。

    `strict_pimir` 与 sidecar 自报取并集，任一成立都要求完整容量契约与可读
    且哈希匹配的 pimir 产物。
    """
    strict = bool(sidecar.get("requires_pimir")) or bool(strict_pimir)
    if strict:
        _validate_sidecar_hw_budget(sidecar)
    _validate_absorbed_ops(ir, sidecar)
    ops = sidecar.get("operators") or {}
    exempt = {
        int(op_id): (entry or {})
        for op_id, entry in (sidecar.get("pimir_exempt_ops") or {}).items()
    }
    absorbed = {int(op_id) for op_id in (sidecar.get("absorbed_ops") or [])}
    ir_ops = {int(op["op_id"]): op for op in ir.get("operators", [])}

    missing: list[int] = []
    unreadable: list[int] = []
    unhashed: list[int] = []
    stale: list[int] = []
    illegitimate = _invalid_exemptions(ir, sidecar)
    # 多个算子共用同一份 pim mlir，按路径缓存哈希与解析后的编译单位。
    pimir_cache: dict[str, tuple[str, Dict[str, Any]]] = {}
    for op_id, op in sorted(ir_ops.items()):
        if op.get("op_type") in ("MODEL_INPUT", "MODEL_OUTPUT"):
            continue
        if op_id in absorbed:
            continue
        if op_id in exempt:
            # 合法性已由 `_invalid_exemptions` 逐条核对，这里只跳过产物检查。
            continue
        entry = ops.get(str(op_id)) or {}
        path_text = entry.get("pimir_path")
        if not path_text:
            missing.append(op_id)
            continue
        if not strict:
            continue
        path = Path(path_text)
        if not path.is_file():
            unreadable.append(op_id)
            continue
        digest = entry.get("pimir_sha256")
        if not digest:
            unhashed.append(op_id)
            continue
        cached = pimir_cache.get(path_text)
        if cached is None:
            try:
                data = path.read_bytes()
            except OSError:
                unreadable.append(op_id)
                continue
            cached = (
                # data 还要喂 _pimir_unit_facts，就地在内存哈希避免双读；
                # 只算哈希的位点统一走 file_sha256。
                hashlib.sha256(data).hexdigest(),
                _pimir_unit_facts(data.decode("utf-8", "ignore")),
            )
            pimir_cache[path_text] = cached
        if cached[0] != digest:
            stale.append(op_id)

    problems = []
    if missing:
        kinds = sorted({
            str(ir_ops[op_id].get("op_type", "unknown"))
            for op_id in missing
        })
        problems.append(
            f"{len(missing)} 个算子（{', '.join(kinds)}）没有 pimir_path"
            f"（如 op{missing[:8]}）")
    if unreadable:
        problems.append(
            f"{len(unreadable)} 个 pimir_path 读不到（如 op{unreadable[:5]}）")
    if unhashed:
        problems.append(
            f"{len(unhashed)} 个缺 pimir_sha256（如 op{unhashed[:5]}）")
    if stale:
        problems.append(f"{len(stale)} 个哈希不符（如 op{stale[:5]}）")
    if illegitimate:
        problems.append(
            f"{len(illegitimate)} 个豁免与源 IR 的落点不符（如 "
            f"op{illegitimate[:5]}）：只有模型边界与 host 执行（带导出时"
            "写下的 device_hint=cpu 证据）可以没有 pimir")

    mismatched = _moe_identity_problems(ir, sidecar)
    if mismatched:
        problems.append(
            f"{len(mismatched)} 个专家 GEMM 的 (层, 角色, 专家, 权重) "
            f"身份不一致（如 {', '.join(mismatched[:3])}）")
    class_problems = _entry_class_problems(ir_ops, ops, strict=strict,
                                           sidecar=sidecar)
    if class_problems:
        problems.append(
            f"{len(class_problems)} 条条目的类别或字段与源 IR 矛盾（如 "
            f"{class_problems[0]}）：GEMM 走 A 路，其余算子都是 B 路，"
            "不能用 shards/device_hint 自报改写类别或跳过 host 证据")
    unit_problems = _bpath_unit_contract_problems(
        ir, sidecar, strict=strict,
        pimir_facts={path: facts for path, (_digest, facts)
                     in pimir_cache.items()})
    if unit_problems:
        problems.append(
            f"{len(unit_problems)} 条 B 路条目的编译单位不完整或口径不符"
            f"（如 {unit_problems[0]}）：严格产物必须回传 trace_tokens 与"
            "保留 Tq/Tp+Tq 符号的形状模板，请用当前主链重新导出 sidecar")
    if strict:
        apath_problems = _apath_unit_problems(
            ir, sidecar,
            pimir_facts={path: facts for path, (_digest, facts)
                         in pimir_cache.items()})
        if apath_problems:
            problems.append(
                f"{len(apath_problems)} 条 A 路 GEMM 的 pimir 语义/形状不符"
                f"（如 {apath_problems[0]}）：pimir 必须是该分片的实测分块"
                "GEMM，分块与分片宽度、融合激活都要与实产一致")

    if problems:
        raise StepFailed(
            "sidecar 对源 IR 的覆盖不完整：" + "；".join(problems)
            + "。覆盖与算子最终落到 GPU/CPU/PIM 无关；合法没有原语的节点"
            "必须写入 sidecar 的 pimir_exempt_ops，且未知设备算子不得豁免。")

    if strict:
        extra = sorted(
            op_id for op_id in (int(raw) for raw in ops)
            if op_id not in ir_ops)
        if extra:
            raise StepFailed(
                f"sidecar 引用了源 IR 里不存在的算子 op{extra[:8]}："
                "op_id 编号已经错位，请用当前 IR 重新导出。")


def fused_kernels_missing_act_spec(sidecar: Dict[str, Any]) -> list[str]:
    """融合清单非空时，折激活的投影 kernel 必须带 act_spec。

    旧产物把同形状的 gate 与 up 编成同一份不带激活的 kernel，仿真时延取自
    那份 trace，激活一分不付。
    """
    from genesim_bridge.ir_cost import has_fused_act_spec

    fused_roles = {entry["role"] for entry in sidecar.get("fused_activations") or []}
    if not fused_roles:
        return []
    missing = []
    seen = set()
    for entry in sidecar.get("operators", {}).values():
        if entry.get("semantic_role") not in fused_roles:
            continue
        path = entry.get("pimir_path")
        if not path or path in seen or not Path(path).is_file():
            continue
        seen.add(path)
        if not has_fused_act_spec(Path(path).read_text()):
            missing.append(path)
    return missing


def step_bcd_export(
    model_dir: Path, arch: Architecture, *, ir_path: Path, out_dir: Path,
    plan_path: Optional[Path] = None, build: Optional[dict] = None,
) -> Path:
    """(B)(C)(D) 进程内导出 sidecar，核对各类字段都写了。

    复用 [A] 自产骨架时的编译产物导出（单次编译）；策略就是编译时用的
    那份（放置钉层与编译同源自洽），Cluster 映射按 [0] 的方案带。
    `ir_path`/`out_dir` 是本次运行的图骨架与束临时目录。
    """
    print("\n[B+C+D] 图编译 → 算子编译（真实分块）→ placement sidecar")
    from contracts.partition_plan import PartitionPlan
    from scripts.export_pp_placement import export_compiled

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    plan = (PartitionPlan.read(Path(plan_path))
            if plan_path is not None else None)
    export_compiled(
        build["compiled"], build["strategy"], artifact=arch.artifact,
        ir_path=Path(ir_path), out_dir=Path(out_dir), hw=build["hw"],
        hardware=build["hardware"], plan=plan,
        measure_kernel_tiles=True, emit_whole_graph=True)

    models_dir = Path(out_dir)
    sidecar_path = models_dir / (
        f"{arch.artifact}_{build['strategy'].name}_placement.json")
    if not sidecar_path.is_file():
        raise StepFailed(f"没找到 sidecar：{sidecar_path}")

    sidecar = json.loads(sidecar_path.read_text())
    ops = sidecar["operators"]
    if not ops:
        raise StepFailed("sidecar 里没有任何放置结果")

    # 覆盖校验以源 IR 为准，与算子最终落到哪种设备无关：条目缺失的算子
    # 改放到 GPU 后不会从校验对象里消失。skip-simulation 也依赖这一条。
    source_ir_path = Path(ir_path)
    if not source_ir_path.is_file():
        raise StepFailed(
            f"源 IR 不存在：{source_ir_path}。覆盖校验必须对着生成 sidecar "
            "的那份图骨架做，请先跑 (A) 步骤。")
    # 用放置后的 IR 做审计：它带着 export_gemm 按 spec.device 写下的真实
    # 落点（device_hint=pim/cpu），host GEMM 的豁免才有证据。结构指纹必须
    # 与图骨架一致——放置只允许改设备/成本字段。
    source_ir = json.loads(source_ir_path.read_text())
    placed_ir_path = _placed_ir_of(sidecar_path)
    if placed_ir_path is not None and placed_ir_path.is_file():
        placed_ir = json.loads(placed_ir_path.read_text())
        if fingerprint_ir(placed_ir) != fingerprint_ir(source_ir):
            raise StepFailed(
                f"放置 IR（{placed_ir_path.name}）与图骨架的结构指纹不一致："
                "放置只允许改设备/成本字段，结构变了说明两份产物不同源。")
        source_ir = placed_ir
    # B+C+D 只产出融合清单；单链没有精化步，`absorbed_ops` 不再回写，
    # 清单与吸收编号的双向闭合在本链上永不可满足，按导出阶段口径校验。
    validate_sidecar_contract(source_ir, sidecar, strict_pimir=True)

    # sidecar 与源 IR 自洽还不够：top-k/专家宽来自 IR，写错的 IR 会让两者
    # 一起错。这里再拿 HF config 派生的身份逐字段核对，守住 A 段之后的
    # 第二条入口。
    _validate_moe_identity(
        sidecar.get("moe_config") or {},
        json.loads((Path(model_dir) / "config.json").read_text()),
        stage="放置 sidecar")

    # 本步骤用 --measure-kernel-tiles 编了算子，所以 sidecar 必须自报带产物。
    # GeneSim 靠这个字段自动进严格模式；缺了就退回"看配置文件写没写对"，也就是
    # 本脚本要防的那种静默退化。
    if not sidecar.get("requires_pimir"):
        raise StepFailed(
            "sidecar 没有 requires_pimir=true。带算子编译产物的导出必须自报，"
            "否则 GeneSim 不会自动进严格模式，pim mlir 读不到会静默退回手写模板。"
        )

    # 后续步骤从这份登记找整图三件：登记缺失或文件不在都说明整图发射
    # 没有真正生效，不能等到对账阶段才发现。登记是相对 sidecar 的文件名，
    # 产物束改名后仍按束内目录解析。
    registered = sidecar.get("whole_graph")
    if not registered:
        raise StepFailed("sidecar 没有 whole_graph 登记：整图发射没有生效。")
    for key in ("prefill_path", "decode_path", "report_path"):
        whole_file = sidecar_path.parent / registered[key]
        if not whole_file.is_file():
            raise StepFailed(
                f"whole_graph.{key} 指向的文件不存在：{whole_file}")
    print(f"    整图产物: {Path(registered['prefill_path']).name} / "
          f"{Path(registered['decode_path']).name} / "
          f"{Path(registered['report_path']).name}")

    ir_ops = {int(op["op_id"]): op for op in source_ir.get("operators", [])}
    gemm_count, bpath_count = check_sidecar_entries(
        ir_ops, ops, arch.required_roles, sidecar=sidecar)
    print(f"    条目分两类核对：GEMM {gemm_count} 条、算子级 {bpath_count} 条")

    # MoE：执行语义在 step_a 已与骨架核对过（编译与骨架同源），这里核专家
    # 身份；sidecar 的 moe_config.execution 同样来自那份编译配置。
    if int(sidecar.get("moe_config", {}).get("num_experts", 0)) > 0:
        expert_entries = [e for e in ops.values() if e.get("expert_id") is not None]
        experts = {int(e["expert_id"]) for e in expert_entries}
        declared = int(sidecar["moe_config"]["num_experts"])
        if experts != set(range(declared)):
            raise StepFailed(
                f"sidecar 的专家号 {sorted(experts)[:8]} 未覆盖 0..{declared - 1}")
        print(f"    MoE: {declared} 专家 top-{sidecar['moe_config']['top_k']}，"
              f"专家 GEMM {len(expert_entries)} 条")

    pimir_files = {entry["pimir_path"] for entry in ops.values()}
    absent = [p for p in pimir_files if not Path(p).is_file()]
    if absent:
        raise StepFailed(f"pimir_path 指向的文件不存在：{absent[:3]}")

    # 内容哈希要和磁盘上的文件对得上：sidecar 记的是绝对路径，如果缓存被重建过、
    # 而 sidecar 还是旧的，路径可能存在但内容已经变了。哈希不符说明这份 sidecar
    # 与当前的算子编译产物不是一套。
    #
    # 本步骤自己刚产出 sidecar（带 --measure-kernel-tiles），缺哈希说明导出实现
    # 有缺陷或产物被替换过，不能沿用"旧产物"豁免放行——那会让严格模式在
    # --skip-simulation 这条路上形同虚设。旧 sidecar 应重新导出，而不是在这里
    # 被接受。
    without_hash = [op_id for op_id, e in ops.items() if not e.get("pimir_sha256")]
    if without_hash:
        raise StepFailed(
            f"{len(without_hash)}/{len(ops)} 个算子的 sidecar 没有 pimir_sha256"
            f"（如 op{without_hash[:5]}）：本次导出没有写全内容身份，"
            "无法确认 sidecar 与 pim mlir 是同一套。请检查放置导出实现后重跑。"
        )
    stale = stale_pimir_entries(ops)
    if stale:
        raise StepFailed(_stale_sidecar_message(stale))

    # 分块是 GEMM 才有的字段（B 路算子级节点不做分块搜索），所以只在 GEMM
    # 条目上取；对全部条目取会在第一条 B 路条目上抛 KeyError。
    tiles = sorted({int(e["kernel_tile_n"]) for e in ops.values()
                    if e.get("kernel_tile_n")})
    print(f"    放置 {gemm_count} 个 GEMM 与 {bpath_count} 个算子级节点，"
          f"本地形状 {len(pimir_files)} 种 pim mlir")
    print(f"    算子编译器选出的分块: {tiles}（GeneSim 默认常量是 32）")

    # 编译期容量表回显到主流程日志（产物本体在 sidecar 的 capacity 键里）。
    capacity = sidecar.get("capacity") or {}
    if capacity.get("table"):
        print(f"\n{capacity['table']}")

    # 走方案路径时，Cluster 映射必须随 sidecar 回传，否则 GeneSim 会退回取模换算。
    if plan_path is not None:
        carried = sidecar.get("dpu_to_cluster")
        if not carried:
            raise StepFailed(
                "按 GeneSim 方案编译，但 sidecar 里没有 dpu_to_cluster——"
                "映射没有回传，GeneSim 会退回取模换算。"
            )
        declared = json.loads(Path(plan_path).read_text())["dpu_to_cluster"]
        if carried != declared:
            raise StepFailed(
                f"sidecar 带回的 dpu_to_cluster 与方案声明的不一致：\n"
                f"  方案: {declared}\n  sidecar: {carried}"
            )
        print(f"    Cluster 映射已随 sidecar 回传，与方案一致（{len(carried)} 项）")
    stale_fused = fused_kernels_missing_act_spec(sidecar)
    if stale_fused:
        raise StepFailed(
            "融合清单非空，但折激活的投影 kernel 没有 act_spec："
            f"{stale_fused[:3]}。按当前代码重跑放置导出。"
        )
    return sidecar_path


def _config_text(genesim: Path, config: str | Path) -> str:
    """读仿真配置的文本；调用方明确给了配置却不存在时直接失败。

    传文件名时从 genesim 的 conf 目录找；传路径时直接读，
    临时收过请求数的配置不在那个目录里。配置本身是严格性的唯一来源，
    缺失时不能按「没有可核对对象」放行，否则三个复核入口都能空跑。
    """
    path = config if isinstance(config, Path) else genesim / "conf" / config
    if not path.is_file():
        raise StepFailed(
            f"仿真配置不存在：{path}。复核入口必须先拿到本次配置，"
            "才能判定严格性与待核对产物。")
    return path.read_text()


def _bundle_ctx_of(genesim: Path, config_text: str) -> Optional[tuple[Path, dict]]:
    """配置绑定产物束时核对束身份，返回 (束目录, 清单)；没绑束返回 None。

    身份等式（目录名、清单重算、成员哈希）由 load_product_manifest 判定，
    配置绑定与三个仿真复核入口共用这一个入口，束不合格时报 StepFailed。
    """
    import yaml

    loaded = yaml.safe_load(config_text) or {}
    configured = (loaded.get("scheduler") or {}).get("product_bundle")
    if not configured:
        return None
    path = Path(str(configured))
    bundle_dir = path if path.is_absolute() else Path(genesim) / path
    try:
        manifest = load_product_manifest(bundle_dir)
    except RuntimeError as exc:
        raise StepFailed(f"仿真配置绑定的产物束不合格：{exc}") from exc
    return bundle_dir, manifest


# 供 bench_*.py / profile_execution.py / stress 复用的样板：微型模型构造、
# vLLM 引擎参数、trace 生成命令。只收真正同款的三组。
def tiny_llama_dir(root: Path, *, vocab: int = 256, max_seq: int = 64,
                   hidden: int = 64, layers: int = 4) -> Path:
    """存一个随机初始化的微型 Llama 到 root/tiny-llama，返回目录。

    固定种子 0、half 精度；heads=max(4, hidden//16)，中间层取 hidden*2。
    """
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    heads = max(4, hidden // 16)
    model = LlamaForCausalLM(LlamaConfig(
        hidden_size=hidden, intermediate_size=hidden * 2,
        num_hidden_layers=layers, num_attention_heads=heads,
        num_key_value_heads=heads, vocab_size=vocab,
        max_position_embeddings=max_seq,
    )).eval().half()
    path = root / "tiny-llama"
    model.save_pretrained(path)
    return path


def vllm_llm_kwargs(model_dir: Path | str, max_model_len: int,
                    backend: type, **extra) -> dict:
    """vLLM LLM 构造的公共参数；extra 里的键覆盖同名字段。

    预算默认等于模型上下文（分块 prefill 预算不得超过 prefill 编译包络），
    前缀缓存默认关。
    """
    kwargs = {
        "model": str(model_dir), "skip_tokenizer_init": True,
        "dtype": "float16", "max_model_len": max_model_len,
        "max_num_batched_tokens": max_model_len,
        "enable_prefix_caching": False,
        "gpu_memory_utilization": 0.2,
        "distributed_executor_backend": backend,
    }
    kwargs.update(extra)
    return kwargs


def synthetic_trace_command(
    num_requests: int, output: Path, *, seed: int = 0,
    avg_input_len: int = 8, avg_output_len: int = 4, dist: str = "uniform",
    interval_ns: int = 10_000_000, decode_ratio: float = 0.0,
) -> list[str]:
    """拼 GeneSim trace_generator.py 的 synthetic 生成命令，需在 genesim 目录执行。"""
    return [sys.executable, "scripts/trace_generator.py", "--synthetic",
            "--num_requests", str(num_requests), "--seed", str(seed),
            "--avg_input_len", str(avg_input_len),
            "--avg_output_len", str(avg_output_len),
            "--input_dist", dist, "--output_dist", dist,
            "--synthetic_arrival_interval_ns", str(interval_ns),
            "--decode_ratio", str(decode_ratio),
            "--output", str(output), "--log_level", "WARNING"]


def _generate_synthetic_trace(
    genesim: Path, config: Dict[str, Any], out_path: Path,
    *, interval_ns: Optional[int] = None,
) -> Path:
    """配置引用的请求分布缺失时，在本次运行目录生成一份合成 trace。

    trace 只描述请求数与 token 长度，与模型结构无关。用 GeneSim 的官方
    生成脚本与确定性种子，保证格式、版本与仿真加载器一致。长度取均匀分布
    的小值（in ≤16、out ≤8，总长 ≤24）：编译包络 max_seq=64，sidecar v4 起
    genesim 会在加载时核对 trace 最长请求不超 max_seq（S-P0-1），缺省的
    512/128 指数长度必然越界报错。
    """
    trace_cfg = config.get("trace") or {}
    requests = int(trace_cfg.get("num_requests", 10) or 10)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _run(synthetic_trace_command(
             requests, out_path,
             interval_ns=interval_ns if interval_ns is not None
             else 10_000_000),
         cwd=genesim, log_path=out_path.with_name(
             out_path.name + ".generate.log"))
    if not out_path.is_file() or out_path.stat().st_size == 0:
        raise StepFailed(
            f"合成的请求分布 trace 没有生成：{out_path}。E 阶段不能在缺少 "
            "trace 输入时启动仿真。")
    return out_path


def prepare_simulation_config(
    source: Path, conf_dir: Path, *, max_requests: int | None = None,
    arrival_interval_ns: int | None = None,
    placement: Path | None = None, ir_path: Path | None = None,
    traces_dir: Path | None = None, results_dir: Path | None = None,
    output_name: str | None = None, genesim: Path | None = None,
    bundle_dir: Path | None = None,
    whole_graph: tuple[Path, Path] | None = None,
) -> Path:
    """复制一份配置到本次运行的日志目录，绑定本次放置与专属输出目录。

    模板里的 `model.ir_path` 与 `output.*` 都是
    静态默认值；主链必须改成本次运行的产物与独立目录，并回读复核。否则
    `tp1_pp4` 会消费模板里写死的 `tp4_pp2` 产物，两次运行还会互删共享
    `pim_traces`/`results`。trace 目录必须是本次的空目录，仿真才会全量重编。
    `genesim` 给定时，配置引用的请求分布 trace 若不存在（干净检出里
    `traces/` 被 gitignore），就在本次运行目录生成并绑定绝对路径。
    `bundle_dir` 给定时走束模式：只绑定 `scheduler.product_bundle`，散文件
    键一律摘除（genesim 对束键与散键互斥），并发槽位从束内放置产物读取。
    `whole_graph` 给定时是整图腿：`model.whole_graph_prefill/decode` 指向
    束内整图产物（与 `scheduler.product_bundle` 正交，只切 genesim 前端）。
    """
    import yaml

    loaded = yaml.safe_load(Path(source).read_text()) or {}
    # 旧模板可能还带散文件键：genesim 侧已对它们直接拒载，绑定束前摘干净。
    scheduler_cfg = loaded.setdefault("scheduler", {})
    scheduler_cfg.pop("compiler_placement_file", None)
    scheduler_cfg.pop("cost_sidecar_file", None)
    if max_requests is not None:
        loaded.setdefault("trace", {})["num_requests"] = max_requests
    # 并发上限与编译侧槽位对齐（S-P0-1）：sidecar v4 声明了编译并发宽度，
    # 配置里的 max_inflight_requests 超出它会被 genesim 在加载时拒绝。全流程
    # 脚本自己选的槽位自己收口，手动配错才交给 genesim 报错。
    inflight_cap: int | None = max_requests
    if bundle_dir is not None:
        manifest = load_product_manifest(Path(bundle_dir))
        scheduler_cfg["product_bundle"] = str(Path(bundle_dir).resolve())
        # ir_path 显式置空而非摘键：genesim 默认表会把缺席键回填成
        # "models/model.ir"，非空值会挡住 resolve_entry_ir 的束回退。
        loaded.setdefault("model", {})["ir_path"] = ""
        declared = ((json.loads((Path(bundle_dir) / manifest["placement"])
                                .read_text()).get("concurrency")
                     or {}).get("num_request_slots"))
        if declared is not None:
            declared = int(declared)
            inflight_cap = (declared if inflight_cap is None
                            else min(inflight_cap, declared))

    if inflight_cap is not None:
        current = int(scheduler_cfg.get("max_inflight_requests", inflight_cap))
        scheduler_cfg["max_inflight_requests"] = min(current, inflight_cap)
    trace_input: Path | None = None
    if genesim is not None:
        # 编译器驱动的运行每次都生成一份包络内的合成 trace（确定性种子）：
        # sidecar v4 起 genesim 会在加载时核对最长请求不超编译包络 max_seq
        # （S-P0-1），模板里共享的 7B 真实 trace（in~512）对 max_seq=64 的
        # 部署必然越界——那正是这条核对要拦的错配。自带数据集 trace 的
        # 用户应按自己的包络编译，不走这条缺省链路。
        configured = (loaded.get("trace") or {}).get("path")
        trace_path = Path(str(configured)) if configured else None
        if trace_path is not None and not trace_path.is_absolute():
            trace_path = Path(genesim) / trace_path
        # 强制重生成的两种情形：编译器驱动的运行（placement 给定，包络必须
        # 对齐本次编译）；配置指了 trace 文件但文件不在（原有缺省行为）。
        # 配置里根本没写 trace 的普通运行不动，交回 genesim 自己的缺省链路。
        if (placement is not None
                or (trace_path is not None and not trace_path.is_file())):
            trace_input = _generate_synthetic_trace(
                Path(genesim), loaded,
                Path(conf_dir) / "traces"
                / f"{Path(source).stem}.trace",
                interval_ns=arrival_interval_ns)
            loaded.setdefault("trace", {})["path"] = str(
                trace_input.resolve())
    if ir_path is not None and bundle_dir is None:
        loaded.setdefault("model", {})["ir_path"] = str(
            Path(ir_path).resolve())
    if whole_graph is not None:
        # 整图双跑的第二条腿：其余键同源，只多这两键把 genesim 切到整图前端。
        loaded.setdefault("model", {})["whole_graph_prefill"] = str(
            Path(whole_graph[0]).resolve())
        loaded.setdefault("model", {})["whole_graph_decode"] = str(
            Path(whole_graph[1]).resolve())
    if traces_dir is not None:
        traces_path = Path(traces_dir)
        if traces_path.exists() and any(traces_path.glob("op_*.pim_trace")):
            raise StepFailed(
                f"本次运行的 trace 目录已有 trace：{traces_path}。"
                "每个运行号必须使用独立空目录，不能复用别的任务的产物。")
        traces_path.mkdir(parents=True, exist_ok=True)
        loaded.setdefault("output", {})["pim_traces_dir"] = str(
            traces_path.resolve())
    if results_dir is not None:
        results_path = Path(results_dir)
        results_path.mkdir(parents=True, exist_ok=True)
        loaded.setdefault("output", {})["results_dir"] = str(
            results_path.resolve())
        # 日志也写进本次运行目录：共享 results/genesim.log 会被并发任务交错写。
        loaded["output"]["log_file"] = str(
            (results_path / "genesim.log").resolve())
    conf_dir.mkdir(parents=True, exist_ok=True)
    out = conf_dir / (output_name or Path(source).name)
    out.write_text(yaml.safe_dump(loaded, sort_keys=False))
    written = yaml.safe_load(out.read_text()) or {}
    if bundle_dir is not None:
        declared = (written.get("scheduler") or {}).get("product_bundle")
        if not declared or Path(declared).resolve() != Path(bundle_dir).resolve():
            raise StepFailed(
                f"临时仿真配置没有绑定本次产物束：期望 {bundle_dir}，"
                f"实际 {declared!r}。")
    for section, key, wanted in (
            ("model", "ir_path", None if bundle_dir is not None else ir_path),
            ("model", "whole_graph_prefill",
             None if whole_graph is None else Path(whole_graph[0])),
            ("model", "whole_graph_decode",
             None if whole_graph is None else Path(whole_graph[1])),
            ("trace", "path", trace_input),
            ("output", "pim_traces_dir", traces_dir),
            ("output", "results_dir", results_dir),
            ("output", "log_file",
             None if results_dir is None else Path(results_dir) / "genesim.log")):
        if wanted is None:
            continue
        declared = (written.get(section) or {}).get(key)
        if not declared or Path(declared).resolve() != Path(wanted).resolve():
            raise StepFailed(
                f"临时仿真配置没有绑定本次运行的 {section}.{key}："
                f"期望 {wanted}，实际 {declared!r}。")
    return out


def run_directory(
    log_dir: Path, artifact: str, num_dpus: int, num_stages: int,
    *, moe_execution: str = "", run_id: str = "",
) -> Path:
    """本次运行的专属目录，按架构/策略/语义/运行号派生，跨任务互不覆盖。

    只有架构与策略时旧调用仍得到原来的名字；主链会传入执行语义与唯一
    运行号，同策略的并发运行也不会共用产物。
    """
    tp_width = num_dpus // num_stages
    parts = [artifact, f"tp{tp_width}_pp{num_stages}"]
    if moe_execution:
        parts.append(moe_execution)
    if run_id:
        parts.append(run_id)
    return Path(log_dir) / "_".join(parts)


def _new_run_id() -> str:
    """返回进程级唯一运行号，避免同策略的并发运行互相覆盖。"""
    return time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"


def _configured_dir(
    genesim: Path, loaded: Dict[str, Any], key: str, default: str,
) -> Path:
    """从仿真配置解析输出目录；相对路径按 GeneSim 根解析。"""
    value = (loaded.get("output") or {}).get(key, default)
    path = Path(value)
    return path if path.is_absolute() else genesim / path


def _ir_layer_of(ir: Dict[str, Any]) -> Dict[int, int]:
    """算子编号 → 层号；不在任何层子图里的模型级算子不出现。"""
    return {
        int(op_id): layer
        for layer, group in enumerate(ir.get("subgraphs") or [])
        for op_id in group
    }


def _assert_placement_matches_run(
    sidecar: Dict[str, Any], ir: Dict[str, Any], *,
    plan: Any = None, num_dpus: int | None = None,
    num_stages: int | None = None,
) -> None:
    """核对 sidecar 的切分身份就是本次运行的策略。

    结构指纹刻意不含放置字段，所以另一份合法 sidecar 同样能通过指纹。
    这里按 PartitionPlan/命令行的 DPU 数、段数、Cluster 映射、逐 GEMM
    分片数与本地形状、逐层所属流水段逐项核对，错配在仿真启动前失败。
    """
    if plan is not None:
        if num_dpus is None:
            num_dpus = int(plan.num_dpus)
        if num_stages is None:
            num_stages = int(plan.num_stages)
        if (int(plan.num_dpus), int(plan.num_stages)) != (
                int(num_dpus), int(num_stages)):
            raise StepFailed(
                f"切分方案 ({plan.num_dpus}, {plan.num_stages}) 与本次请求 "
                f"({num_dpus}, {num_stages}) 不一致。")
    if num_dpus is None or num_stages is None:
        raise StepFailed("核对放置产物需要 DPU 数与流水段数。")
    if num_dpus % num_stages:
        raise StepFailed(
            f"num_stages={num_stages} 不能整除 num_dpus={num_dpus}")
    tp_width = num_dpus // num_stages
    dpu_ids = tuple(plan.dpu_ids) if plan is not None and plan.dpu_ids else tuple(
        range(num_dpus))
    if len(dpu_ids) != num_dpus:
        raise StepFailed(f"方案的 DPU 编号有 {len(dpu_ids)} 个，应为 {num_dpus}")
    if plan is not None and plan.dpu_to_cluster is not None:
        declared = sidecar.get("dpu_to_cluster")
        expected = [list(entry) for entry in plan.dpu_to_cluster]
        if declared != expected:
            raise StepFailed(
                f"sidecar 的 Cluster 映射与本次方案不一致：期望 {expected}，"
                f"实际 {declared!r}。")
    if int(ir.get("num_layers", len(ir.get("subgraphs") or []))) != len(
            ir.get("subgraphs") or []):
        raise StepFailed("源 IR 的 num_layers 与层子图数量不一致。")
    num_layers = len(ir.get("subgraphs") or [])
    if num_layers % num_stages:
        raise StepFailed(
            f"num_layers={num_layers} 不能被 num_stages={num_stages} 整除")
    per_stage = num_layers // num_stages
    stage_width = num_dpus // num_stages
    ops = {int(op["op_id"]): op for op in ir.get("operators", [])}
    layer_of = _ir_layer_of(ir)
    problems: list[str] = []
    for raw_op_id, entry in (sidecar.get("operators") or {}).items():
        op_id = int(raw_op_id)
        op = ops.get(op_id)
        if op is None:
            continue
        shards = entry.get("shards") or []
        if op.get("op_type") != "GEMM":
            if shards:
                problems.append(f"op{op_id} 是非 GEMM 却带分片")
            continue
        if not shards:
            if not _entry_is_host(op_id, op, entry, sidecar):
                problems.append(f"op{op_id} 是设备 GEMM 却没有分片")
            continue
        if len(shards) != tp_width:
            problems.append(
                f"op{op_id} 的分片数 {len(shards)} != tp_width={tp_width}")
            continue
        layer = layer_of.get(op_id)
        if layer is None:
            stage = num_stages - 1
        else:
            stage = layer // per_stage
        expected_dpus = set(
            dpu_ids[stage * stage_width:(stage + 1) * stage_width])
        got_dpus = {int(shard["dpu_id"]) for shard in shards}
        if got_dpus != expected_dpus:
            problems.append(
                f"op{op_id} 的分片落在 {sorted(got_dpus)}，"
                f"期望 stage{stage} 的 {sorted(expected_dpus)}")
            continue
        in_width = int(op.get("input_shapes", [[0]])[0][-1])
        out_width = int(op.get("output_shapes", [[0]])[0][-1])
        for shard in shards:
            local_in = int(shard.get("local_in_features", 0))
            local_out = int(shard.get("local_out_features", 0))
            col_ok = (
                local_in == in_width and out_width % tp_width == 0
                and local_out == out_width // tp_width)
            row_ok = (
                local_out == out_width and in_width % tp_width == 0
                and local_in == in_width // tp_width)
            if not (col_ok or row_ok):
                problems.append(
                    f"op{op_id} 的本地形状 {local_in}×{local_out} 与全局 "
                    f"{in_width}×{out_width}、tp_width={tp_width} 不符")
                break
    if problems:
        raise StepFailed(
            f"放置产物与本次切分不一致（{len(problems)} 项，如 "
            f"{'；'.join(problems[:3])}）：仿真不能消费另一份策略的 sidecar。")


def _genesim_sim_command(genesim: Path, config_path: Path) -> list[str]:
    """返回跑 GeneSim 仿真的命令。

    首选 `./run.sh`——那是 GeneSim 上游设计的入口。但它每个子命令都先 `check_uv` +
    `check_venv`，机器上没装 uv、或者没跑过 `install.sh` 建 `.venv` 时会直接退出。

    这种情况下退回"用当前 python 直接跑 src/main.py"：仿真读的是已经生成好的 pim
    mlir，不自己编译算子，所以不需要 GeneSim 那套独立 venv。实测两条路径的
    `total_time_s` 小数位完全一致（1418.1092459087413），uv 只是包管理工具。

    这条退路的用途是让纯 CPU 容器里的验证能跑完；交付给用户仍应走 `install.sh` +
    `run.sh`，因为 `run.sh` 的其余子命令（predictor、upmem_checker）没有这条退路。
    """
    uv_available = shutil.which("uv") is not None
    venv_ready = (genesim / ".venv" / "bin" / "python").is_file()
    if uv_available and venv_ready:
        return ["./run.sh", "--config", str(config_path)]

    missing = "uv" if not uv_available else ".venv"
    print(f"    （缺 {missing}，改用当前 python 直接跑 src/main.py；"
          "结果与 run.sh 一致，见 _genesim_sim_command 的说明）")
    return [sys.executable, "src/main.py", "--config", str(config_path)]


def _sha256_file(path: Path) -> str:
    """文件的 sha256（冻结落位的复验口径，与 genesim 侧一致）。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relocate_manifest_to_tier(results_dir: Path) -> None:
    """把冻结清单的路径重定位到本档目录并复验哈希（R21-06）。

    genesim 在自己的 `results/` 下冻结输入，copytree 到逐档目录后 manifest
    仍指向共享路径、`pim_mlir` 只记 `.opcompiler_cache` 原路径——搬移结果
    目录或清理共享 `results/` 后不可独立复现。重定位：inputs 改指本档
    `inputs/` 副本（copytree 已带）；pim_mlir 逐份冻结成本档 `pim_mlir/`
    内容寻址副本；全部复验哈希，缺档或失配直接失败。
    """
    manifest_path = results_dir / "run_manifest.json"
    if not manifest_path.is_file():
        return  # 无清单的产物（桩仿真）无从重定位。
    manifest = json.loads(manifest_path.read_text())
    for label, entry in sorted((manifest.get("inputs") or {}).items()):
        frozen = results_dir / "inputs" / Path(str(entry["path"])).name
        if not frozen.is_file():
            raise StepFailed(
                f"冻结落位失败：inputs.{label} 的本档副本缺失"
                f"（{frozen}），copytree 与冻结清单不同步")
        if _sha256_file(frozen) != entry.get("sha256"):
            raise StepFailed(
                f"冻结落位失败：inputs.{label} 的本档副本哈希与清单失配"
                f"（{frozen}）")
        entry["path"] = str(frozen)
    config_entry = manifest.get("config_file")
    if isinstance(config_entry, dict) and config_entry.get("path"):
        frozen = results_dir / "inputs" / Path(
            str(config_entry["path"])).name
        if not frozen.is_file() or _sha256_file(frozen) != config_entry.get(
                "sha256"):
            raise StepFailed(
                f"冻结落位失败：config_file 的本档副本缺失或哈希失配"
                f"（{frozen}）")
        config_entry["path"] = str(frozen)
    mlir_entries = manifest.get("pim_mlir") or []
    if mlir_entries:
        mlir_dir = results_dir / "pim_mlir"
        mlir_dir.mkdir(parents=True, exist_ok=True)
        for entry in mlir_entries:
            source = Path(str(entry["path"]))
            digest = str(entry.get("sha256"))
            if not source.is_file():
                raise StepFailed(
                    f"冻结落位失败：pim_mlir 的 {source} 已不在盘上，"
                    "无法冻结进本档")
            frozen = mlir_dir / f"{source.stem}-{digest[:16]}{source.suffix}"
            if not frozen.is_file():
                shutil.copy2(source, frozen)
            if _sha256_file(frozen) != digest:
                raise StepFailed(
                    f"冻结落位失败：pim_mlir 副本哈希与清单失配（{frozen}）")
            entry["path"] = str(frozen)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False,
                                        indent=2))


def step_e_simulate(
    genesim: Path, config_name: str | Path, log_dir: Path, *, label: str,
    results_dir: Optional[Path] = None, max_requests: Optional[int] = None,
    moe_execution: str = "", placement: Optional[Path] = None,
    plan_path: Optional[Path] = None, num_dpus: Optional[int] = None,
    num_stages: Optional[int] = None, ir_path: Optional[Path] = None,
    bundle_dir: Optional[Path] = None,
    whole_graph: Optional[tuple[Path, Path]] = None,
    arrival_interval_ns: Optional[int] = None,
) -> Dict[str, Any]:
    """(E) 跑整图仿真，核对 trace 真的来自整图产物。

    `placement` 是本次 BCD 返回的 sidecar；`ir_path` 是审计 IR（放置后 IR）。
    `bundle_dir` 绑定产物束，sidecar 与 IR 由复核入口从束成员取；
    `whole_graph` 两键把 genesim 切到整图前端。trace 与 results 使用本次
    运行号下的独立目录，不清空也不覆盖 GeneSim 的共享目录。
    """
    print(f"\n[E] GeneSim 仿真（{label}）")
    source = config_name if isinstance(config_name, Path) else (
        genesim / "conf" / config_name)
    if not source.is_file():
        raise StepFailed(f"仿真配置不存在：{source}")
    if placement is not None:
        # 放置核对放在临时配置与 trace 生成之前：sidecar 不是本次切分的产物
        # 时直接拒绝，连仿真都不该启动（错误配置不该消耗任何子进程）。
        sidecar = json.loads(Path(placement).read_text())
        sim_ir = Path(ir_path) if ir_path is not None else None
        if sim_ir is None:
            import yaml
            configured = ((yaml.safe_load(source.read_text()) or {})
                          .get("model") or {}).get("ir_path")
            sim_ir = genesim / str(configured) if configured else None
        if sim_ir is None or not sim_ir.is_file():
            raise StepFailed(
                f"仿真 IR 不存在：{sim_ir}，无法核对放置产物。")
        plan = None
        if plan_path is not None:
            from contracts.partition_plan import PartitionPlan

            plan = PartitionPlan.read(Path(plan_path))
        expected_dpus = int(plan.num_dpus) if plan is not None else num_dpus
        expected_stages = int(plan.num_stages) if plan is not None else num_stages
        if expected_dpus and expected_stages:
            tag = f"tp{expected_dpus // expected_stages}_pp{expected_stages}"
            if tag not in Path(placement).name:
                raise StepFailed(
                    f"放置产物 {Path(placement).name} 不是本次 {tag} 的产物："
                    "仿真不能消费另一份策略的 sidecar。")
        _assert_placement_matches_run(
            sidecar, json.loads(sim_ir.read_text()), plan=plan,
            num_dpus=num_dpus, num_stages=num_stages)
        print(f"    放置产物与本次切分一致：{Path(placement).name}")
    if results_dir is None:
        results_dir = log_dir / f"results_{label}"
    traces_dir = log_dir / f"pim_traces_{label}"
    config_path = prepare_simulation_config(
        source, log_dir, max_requests=max_requests, placement=placement,
        ir_path=ir_path, traces_dir=traces_dir, results_dir=results_dir,
        output_name=f"{source.stem}_{label}{source.suffix}", genesim=genesim,
        bundle_dir=bundle_dir,
        whole_graph=whole_graph, arrival_interval_ns=arrival_interval_ns)
    if max_requests is not None:
        # 临时配置放日志目录，不写进 genesim 仓，免得留下一份请求数被改过的副本。
        print(f"    请求数收成 {max_requests}：{config_path.name}")
    # sidecar 与磁盘产物不是一套时，仿真跑出来的数字没有意义，先拦下来，
    # 省掉十几分钟的无效仿真。
    verify_sidecar_freshness(genesim, config_path)
    # 仿真 IR 与 sidecar 不是同一套算子编号时，注意力算子会整批退回手写
    # 模板，同样在启动前拦下。
    verify_sim_ir_matches_sidecar(genesim, config_path)
    # trace 目录是本次运行号下的独立空目录（prepare_simulation_config 已
    # 校验），不需要删除共享目录，也不会误清别的任务的 trace。
    _run(_genesim_sim_command(genesim, config_path),
         cwd=genesim, log_path=log_dir / f"e_sim_{label}.log")

    # 来源校验挂在仿真入口上，而不是只挂在主流程里。慢速仿真测试也走这里，
    # 整批 trace 退回手写模板时必须在这里失败，不能只在主流程里才看得见。
    verify_trace_provenance(genesim, config_path)

    summary_path = Path(results_dir) / "summary.json"
    if not summary_path.is_file():
        raise StepFailed(f"仿真没产出 {summary_path}")
    summary = json.loads(summary_path.read_text())

    print(f"    total_time_s = {summary['total_time_s']:.3f}")
    print(f"    tokens/s     = {summary['throughput_tokens_per_s']:.3f}")
    return summary


def _trace_metadata(path: Path) -> Dict[str, Any]:
    """读一条 pim trace 的元数据。

    头部是 `PIMT` + version(4) + 指令条数(8) + 元数据长度(4)，与
    genesim `pim_isa.save_trace_file` 同一布局。头部是 `PIMT` 时按长度字段
    切 JSON，长度超出文件就是头部损坏，直接报错。头部不是 `PIMT` 的
    （测试里的简化头）退回按字节扫描。
    """
    raw = path.read_bytes()
    if len(raw) >= 20 and raw[:4] == b"PIMT":
        meta_len = struct.unpack_from("<I", raw, 16)[0]
        # 头部是 PIMT 就按长度字段切。长度超出文件说明头部损坏，
        # 不能退回扫描——文件里碰巧有 `{` 会让损坏被静默放过。
        if 20 + meta_len > len(raw):
            raise StepFailed(
                f"trace 头部损坏：{path.name} 声明元数据 {meta_len} 字节，"
                f"文件只有 {len(raw)} 字节")
        try:
            return json.loads(raw[20:20 + meta_len].decode("utf-8"))
        except json.JSONDecodeError:
            raise StepFailed(f"trace 文件损坏，读不出元数据：{path.name}")
    # 头部不是 PIMT（测试里的简化头）时退回扫描。
    start = raw.find(b"{")
    if start < 0:
        raise StepFailed(f"trace 文件损坏，读不出元数据：{path.name}")
    try:
        meta, _ = json.JSONDecoder().raw_decode(
            raw[start:].decode("utf-8", "ignore"))
    except json.JSONDecodeError:
        raise StepFailed(f"trace 文件损坏，读不出元数据：{path.name}")
    return meta


def stale_pimir_entries(ops: Dict[str, Dict[str, Any]]) -> list[str]:
    """返回 `pimir_sha256` 与磁盘文件对不上的算子 id。

    sidecar 记的是绝对路径：缓存重建后路径还在、内容已经变了，哈希是唯一
    能发现"这份 sidecar 与当前算子编译产物不是一套"的办法。缺路径或读不到
    文件同样说明产物身份不成立，统一转成 `StepFailed` 并给出 op 与路径。
    """
    stale = []
    for op_id, entry in ops.items():
        path_text = entry.get("pimir_path")
        if not path_text:
            raise StepFailed(
                f"op{op_id} 的 sidecar 条目没有 pimir_path：无法确认它与当前"
                "算子编译产物是一套，请重新导出。")
        try:
            digest_now = file_sha256(Path(path_text))
        except OSError as exc:
            raise StepFailed(
                f"op{op_id} 的 pimir_path 读不到：{path_text}"
                f"（{exc.strerror or exc}）：sidecar 与算子编译产物不是一套，"
                "请重新导出。") from exc
        if digest_now != entry.get("pimir_sha256"):
            stale.append(op_id)
    return stale


def _stale_sidecar_message(stale: list[str]) -> str:
    return (
        f"{len(stale)} 个算子的 pimir_sha256 与磁盘上的 pim mlir 不一致"
        f"（如 op{stale[:5]}）：sidecar 与当前算子编译产物不是一套，"
        "请重新导出（scripts/run_full_pipeline.py 不带 --skip-simulation，"
        "或单独跑 scripts/export_pp_placement.py）。"
    )


def _strict_sidecar_context(loaded: Dict[str, Any],
                            sidecar: Dict[str, Any] | None) -> bool:
    """严格性 = 仿真配置显式要求 ∪ sidecar 自报；缺一不能降级。"""
    return bool(_config_requires_pimir(loaded)) or bool(
        (sidecar or {}).get("requires_pimir"))


def _require_simulation_input(what: str, strict: bool) -> None:
    """严格模式下 IR/sidecar 是必需输入；缺失时不能按旧式兼容跳过。"""
    if strict:
        raise StepFailed(
            f"严格模式下配置缺少 {what}：无法完成同源核对。"
            "请补齐本次运行的仿真配置，或显式关闭 require_compiler_pimir。")


def verify_sidecar_freshness(
    genesim: Path, config: str | Path,
) -> None:
    """仿真用的 sidecar 必须与磁盘上的 pim mlir 是一套。

    主流程的哈希核对只在导出步骤里，仿真入口绕得开它：缓存被重建过、
    sidecar 还是旧的时，仿真照样跑完，代价链吃的却不是当前的产物。
    严格性（配置显式要求或 sidecar 自报）一旦成立，配置键与文件都必须存在；
    只有配置与产物都明确非严格时才允许无 sidecar 的旧式用法。
    配置绑定产物束时，sidecar 与 IR 取自束成员，束身份等式核对取代
    对算子编译缓存的陈旧检查。
    """
    import yaml

    config_text = _config_text(genesim, config)
    loaded = yaml.safe_load(config_text) or {}
    config_strict = _config_requires_pimir(loaded)
    bundle_ctx = _bundle_ctx_of(genesim, config_text)
    ir_path: Optional[Path] = None
    if bundle_ctx is None:
        _require_simulation_input("产物束配置键", config_strict)
        return
    bundle_dir, manifest = bundle_ctx
    sidecar_path = bundle_dir / manifest["placement"]
    ir_path = bundle_dir / manifest["entry_ir"]
    if not sidecar_path.is_file():
        raise StepFailed(f"配置指向的 sidecar 不存在：{sidecar_path}")
    sidecar_data = json.loads(sidecar_path.read_text())
    strict = _strict_sidecar_context(loaded, sidecar_data)
    ops = sidecar_data["operators"]
    without_hash = [op_id for op_id, e in ops.items() if not e.get("pimir_sha256")]
    if without_hash:
        raise StepFailed(
            f"{len(without_hash)}/{len(ops)} 个算子的 sidecar 没有 pimir_sha256，"
            "无法确认它与当前算子编译产物是一套，请重新导出。"
        )
    if bundle_ctx is None:
        stale = stale_pimir_entries(ops)
        if stale:
            raise StepFailed(_stale_sidecar_message(stale))
    # 哈希只证明文件没变，不能证明 MoE 元数据、豁免、吸收与专家身份没被
    # 换过：仿真前复核用与主编译相同的完整产物契约。
    if ir_path is None:
        ir_rel = (loaded.get("model") or {}).get("ir_path")
        if not ir_rel:
            _require_simulation_input("仿真 IR 配置键", strict)
            return
        ir_path = genesim / ir_rel
    if not ir_path.is_file():
        raise StepFailed(
            f"配置指向的仿真 IR 不存在：{ir_path}。先跑 (A2) 精化步骤生成"
            "（scripts/run_full_pipeline.py 主流程已包含这一步）。")
    validate_sidecar_contract(
        json.loads(ir_path.read_text()), sidecar_data,
        strict_pimir=config_strict)


def verify_sim_ir_matches_sidecar(
    genesim: Path, config: str | Path,
) -> None:
    """仿真加载的 IR 与 sidecar 必须是同一套算子编号。

    调度器按 op_id 查 sidecar 里的 pimir_path：精化 IR 是旧结构、sidecar 是
    新导出时，查不到的算子静默退回手写模板，仿真照样跑完（2026-10-07 的
    6144 个模板 trace 就是这么来的）。模型入口/出口没有设备算子，本来就不
    在 sidecar 里，其余算子缺一个都拦在仿真启动前，省十几分钟无效仿真。
    严格性成立时 IR 与 sidecar 的配置键和文件都是必需输入；只有配置与产物
    都明确非严格时，才允许没有可对拍对象的旧式用法。配置绑定产物束时，
    sidecar 与 IR 取自束成员，束身份等式先核对再对拍。
    """
    import yaml

    config_text = _config_text(genesim, config)
    loaded = yaml.safe_load(config_text) or {}
    config_strict = _config_requires_pimir(loaded)
    bundle_ctx = _bundle_ctx_of(genesim, config_text)
    sidecar_path: Optional[Path]
    ir_path: Optional[Path]
    if bundle_ctx is None:
        _require_simulation_input("产物束配置键", config_strict)
        return
    bundle_dir, manifest = bundle_ctx
    sidecar_path = bundle_dir / manifest["placement"]
    ir_path = bundle_dir / manifest["entry_ir"]
    if not sidecar_path.is_file():
        raise StepFailed(f"配置指向的 sidecar 不存在：{sidecar_path}")
    sidecar_data = json.loads(sidecar_path.read_text())
    strict = _strict_sidecar_context(loaded, sidecar_data)
    if ir_path is None:
        _require_simulation_input("仿真 IR 配置键", strict)
        return
    if not ir_path.is_file():
        raise StepFailed(
            f"配置指向的仿真 IR 不存在：{ir_path}。先跑 (A2) 精化步骤生成"
            "（scripts/run_full_pipeline.py 主流程已包含这一步）。")
    ir = json.loads(ir_path.read_text())
    # 仿真 IR 与 sidecar 不仅要编号对得上，还要共用完整的产物契约：
    # MoE 元数据、结构指纹、容量、豁免、吸收与专家身份缺一项都不行。
    try:
        validate_sidecar_contract(
            ir, sidecar_data, strict_pimir=config_strict)
    except StepFailed as exc:
        raise StepFailed(
            f"{exc}（仿真 IR {ir_path.name} 与 sidecar {sidecar_path.name}"
            " 不是同一套产物；精化 IR 多半是图骨架改结构之前生成的旧产物，"
            "重跑 scripts/run_full_pipeline.py 让 (A2) 重新精化）") from exc


# B 路 pimir 的 trace 以「1 token × 本地宽」为单位，运行期按实际 Tq 重复。
# 这两个集合里的单相算子，trace 字节与声明形状一一对应，可以精确核对；
# 多相算子（ROPE/QUANT/PAGED_ATTN）的中间相会额外写工作区，只核 token 数
# 与形状。集合与 GeneSim `_validate_pimir_unit` 保持同一口径。
_UNIT_BALANCED_BYTES_OPS = frozenset(
    {"SILU", "GELU", "VECTOR_ADD", "VECTOR_MUL"})
_UNIT_OUTPUT_BYTES_OPS = frozenset({
    "RMSNORM", "TRANSPOSE", "RESHAPE", "CONCAT", "MASK", "GATHER",
})


def _unit_shape_conflict(actual_shapes, declared_shapes, kind: str) -> str | None:
    """比较 trace/IR 形状与 sidecar 编译单位形状。

    符号维（Tq / Tp+Tq）表示 token 维与历史维，由重复次数和 KV 块循环
    分别绑定，不在这里比较；只有两侧都是具体整数的特征维/本地宽必须逐一
    相等。GeneSim 的 `_unit_shape_conflict` 使用同一语义，两个消费方不能
    一个按符号、一个按绑定形状各判一套。
    """
    if len(actual_shapes) != len(declared_shapes):
        return (f"{kind}形状数量 {len(actual_shapes)} != "
                f"编译单位的 {len(declared_shapes)}")
    for index, (actual, declared) in enumerate(
            zip(actual_shapes, declared_shapes)):
        if len(actual) != len(declared):
            return f"{kind}[{index}] 秩 {len(actual)} != {len(declared)}"
        for position, (left, right) in enumerate(zip(actual, declared)):
            if (isinstance(left, int) and not isinstance(left, bool)
                    and isinstance(right, int)
                    and not isinstance(right, bool)
                    and left != right):
                suffix = "末维" if position == len(actual) - 1 else (
                    f"第 {position} 维")
                return f"{kind}[{index}] {suffix} {left} != {right}"
    return None


def _unit_shape_role_problems(ir_op, entry, label: str) -> List[str]:
    """声明单位必须保留源 IR 的符号维；特征维只要求是正整数本地宽。"""
    problems: List[str] = []
    for kind, key in (("输入", "input_shapes"), ("输出", "output_shapes")):
        ir_shapes = ir_op.get(key) or []
        declared_shapes = entry.get(f"local_{key}") or []
        if len(declared_shapes) != len(ir_shapes):
            problems.append(
                f"{label} 的{kind}形状数量 {len(declared_shapes)} != 源 IR 的 "
                f"{len(ir_shapes)}")
            continue
        for index, (declared, source) in enumerate(
                zip(declared_shapes, ir_shapes)):
            if len(declared) != len(source):
                problems.append(
                    f"{label} 的{kind}[{index}] 秩 {len(declared)} != 源 IR 的 "
                    f"{len(source)}")
                continue
            for position, (want, got) in enumerate(zip(source, declared)):
                if isinstance(want, str):
                    if got != want:
                        problems.append(
                            f"{label} 的{kind}[{index}][{position}] 符号维 "
                            f"{want!r} 被写成 {got!r}（丢失维角色）")
                    continue
                if (not isinstance(got, int) or isinstance(got, bool)
                        or got <= 0):
                    problems.append(
                        f"{label} 的{kind}[{index}][{position}] 特征维 "
                        f"{got!r} 不是正整数本地宽")
    return problems


def _resolved_unit_shape(shape, tokens: int, history: int | None,
                         label: str) -> List[int]:
    """把声明单位的符号维换成编译占位，供字节核对使用。"""
    dims: List[int] = []
    for dim in shape:
        if isinstance(dim, int) and not isinstance(dim, bool):
            dims.append(dim)
        elif dim == "Tq":
            dims.append(tokens)
        elif dim in ("Tp", "Tp+Tq"):
            if history is None:
                raise StepFailed(
                    f"{label} 含历史维 {dim!r}，但 pimir 没有 KV 块循环"
                    "元数据：无法核对编译单位的字节口径。")
            dims.append(history)
        else:
            raise StepFailed(
                f"{label} 含未知符号维 {dim!r}：编译单位只能保留 Tq / "
                "Tp+Tq 两个符号。")
    return dims


def _bpath_unit_problems(
    label: str, entry: Dict[str, Any], meta: Dict[str, Any], *,
    strict: bool, ir_op: Dict[str, Any],
) -> List[str]:
    """核对 B 路 trace 的 token 数、形状与字节是否等于 sidecar 编译单位。

    严格产物必须回传 `trace_tokens` 与 `local_*_shapes`；缺了就没有任何不变式
    能阻止「按全局形状/128 token 编、按本地形状执行」的代价失真。形状模板
    里的 Tq/Tp+Tq 是 token 维与历史维的角色标注，trace 侧只比较特征维。
    条目类别由源 IR 决定：GEMM 的 pimir 按本地分片形状编译，其余算子都必须
    有「1 token × 本地宽」单位；B 路自报的 shards 不能把它变成 GEMM。
    """
    if ir_op.get("op_type") == "GEMM":
        return []
    if entry.get("shards"):
        return [f"{label}（{ir_op.get('op_type')}）是非 GEMM 却带分片："
                "不能用分片 GEMM 的 pimir 跳过编译单位"]
    unit_keys = ("trace_tokens", "local_input_shapes", "local_output_shapes")
    present = [key for key in unit_keys if entry.get(key) is not None]
    if not present:
        if strict:
            return [
                f"{label} 的 sidecar 条目缺 trace_tokens/local_*_shapes："
                "严格产物无法证明 trace 与运行时形状同源"]
        return []
    missing = [key for key in unit_keys if entry.get(key) is None]
    if missing:
        return [f"{label} 的 sidecar 编译单位不完整，缺 {missing}"]

    problems: List[str] = []
    problems.extend(_unit_shape_role_problems(ir_op, entry, label))
    pimir = meta.get("pimir") or {}
    tokens = pimir.get("tokens")
    declared_tokens = int(entry["trace_tokens"])
    if tokens is None or int(tokens) != declared_tokens:
        problems.append(
            f"{label} 的 trace tokens={tokens!r} 与 sidecar 编译单位 "
            f"{declared_tokens} 不一致：运行期会重复计算 token")
    for kind, key in (("输入", "input_shapes"), ("输出", "output_shapes")):
        conflict = _unit_shape_conflict(
            meta.get(key) or [], entry.get(f"local_{key}") or [], kind)
        if conflict:
            problems.append(
                f"{label} 的 trace {conflict}：pimir 不是按该 DPU 的本地"
                "宽度编的")

    op_type = ir_op.get("op_type")
    if pimir.get("phase_count") != 1:
        return problems
    if op_type == "SPLIT":
        # SPLIT 是纯视图：IR 只记一个代表输出形状，pimir 一次搬完整份输入。
        if (int(pimir.get("total_in_bytes", -1))
                != int(pimir.get("total_out_bytes", -2))):
            problems.append(
                f"{label} 的 SPLIT trace 读写字节 "
                f"{pimir.get('total_in_bytes')}/{pimir.get('total_out_bytes')}"
                " 不相等：视图算子的搬入与搬出元素总数必须相同")
        return problems
    if op_type in (_UNIT_BALANCED_BYTES_OPS | _UNIT_OUTPUT_BYTES_OPS):
        history = pimir.get("loop_unit_tokens")

        def total_elems(shapes, kind: str) -> int:
            total = 0
            for shape in shapes:
                dims = _resolved_unit_shape(
                    shape, declared_tokens, history, f"{label} 的{kind}")
                count = 1
                for dim in dims:
                    count *= int(dim)
                total += count
            return total

        expected_out = declared_tokens * total_elems(
            entry["local_output_shapes"], "输出") * 2
        if int(pimir.get("total_out_bytes", -1)) != expected_out:
            problems.append(
                f"{label} 的 trace 输出字节 {pimir.get('total_out_bytes')} != "
                f"编译单位 {expected_out}（{declared_tokens} token × 本地形状"
                " × f16）")
        if op_type in _UNIT_BALANCED_BYTES_OPS:
            expected_in = declared_tokens * total_elems(
                entry["local_input_shapes"], "输入") * 2
            if int(pimir.get("total_in_bytes", -1)) != expected_in:
                problems.append(
                    f"{label} 的 trace 输入字节 {pimir.get('total_in_bytes')} "
                    f"!= 编译单位 {expected_in}")
    return problems


def _trace_source_lineage(
    records: list[Dict[str, Any]], ir: Dict[str, Any],
    sidecar: Dict[str, Any], *, strict: bool,
) -> List[str]:
    """逐条核对 trace 的父算子、类型、编译签名哈希与吸收状态。

    pimir trace 必须回指源 IR 里存在的算子，且 `compile_signature.pimir_sha256`
    与 sidecar 指向的那份 MLIR 相同；absorbed trace 必须是零指令、且编号在
    sidecar 的吸收集合里。只凭 `trace_source` 和父编号不能证明 trace 真是
    由 sidecar 那套产物生成的。
    """
    operators = {int(op["op_id"]): op for op in ir["operators"]}
    absorbed = {int(op_id) for op_id in (sidecar.get("absorbed_ops") or [])}
    entries = sidecar.get("operators") or {}
    problems: List[str] = []

    for meta in records:
        source = meta.get("trace_source") or (
            meta.get("compile_signature") or {}).get("trace_source", "unknown")
        parent = int(meta.get("parent_op_id", -1))
        source_id = parent if parent >= 0 else int(meta.get("op_id", -1))
        label = f"op{source_id}"
        if source not in ("pimir", "absorbed", "whole_graph"):
            continue
        if source_id not in operators:
            problems.append(f"{label} 不在源 IR 里")
            continue
        expected_type = operators[source_id].get("op_type")
        if meta.get("op_type") != expected_type:
            problems.append(
                f"{label} 的 trace 类型 {meta.get('op_type')!r} 与源 IR "
                f"{expected_type!r} 不一致")
        expected_expert = operators[source_id].get("expert_id")
        if (expected_expert is not None and "expert_id" in meta
                and int(meta["expert_id"]) != int(expected_expert)):
            problems.append(
                f"{label} 的 trace expert_id={meta['expert_id']!r} 与源 IR "
                f"{expected_expert!r} 不一致")
        if source == "whole_graph":
            # 整图 trace 的身份链是整图文件的内容哈希模板，不与 sidecar 的
            # 逐算子 pimir_sha256 对拍；算子存在与类型一致仍要核。
            continue
        if source == "absorbed":
            if source_id not in absorbed:
                problems.append(f"{label} 的 trace 标为 absorbed，但 sidecar 没有吸收编号")
            if int(meta.get("num_instructions", -1)) != 0:
                problems.append(
                    f"{label} 的 absorbed trace 不是空 trace"
                    f"（num_instructions={meta.get('num_instructions')}）")
            continue

        entry = entries.get(str(source_id))
        if entry is None:
            problems.append(f"{label} 有 pimir trace，但 sidecar 没有对应条目")
            continue
        declared = entry.get("pimir_sha256")
        actual = (meta.get("compile_signature") or {}).get("pimir_sha256")
        if not declared:
            if strict:
                problems.append(f"{label} 的 sidecar 条目缺 pimir_sha256")
            continue
        if not actual:
            problems.append(
                f"{label} 的 pimir trace 缺 compile_signature.pimir_sha256")
        elif actual != declared:
            problems.append(
                f"{label} 的 trace 编译签名哈希与 sidecar 不一致")
        problems.extend(
            _bpath_unit_problems(
                label, entry, meta, strict=strict,
                ir_op=operators[source_id]))
    return problems


def verify_trace_provenance(
    genesim: Path, config: str | Path | None = None,
) -> None:
    """核对 trace 来源与覆盖，避免"跑通了但其实走的是手写模板"。

    来源只接受 `pimir`（真实算子编译产物）与 `absorbed`（被折进主算子的空
    trace）；`unknown`（无来源字段的旧 trace）与 `template` 一律失败。配置是
    验收的必需输入：没有配置就没有源 IR 与 sidecar 可对拍，只能做来源白名单，
    不能签发"覆盖完整、编译签名一致"。配置能定位到仿真 IR 与 sidecar 时，
    逐条核对父算子、类型与编译签名哈希，并把源 IR 要求的算子集合与实际拿到
    pimir trace 的集合对拍：缺算子同样失败，不能只看"有些 trace 是 pimir"。
    严格性成立时 IR 与 sidecar 的配置键和文件都是必需输入，缺失不能按旧式
    兼容放行。

    TP 展开出的分片按 trace 元数据的 `parent_op_id` 回指源算子。
    """
    if config is None:
        raise StepFailed(
            "trace 验收缺少仿真配置：无配置只能核对来源标签，无法核对源 IR "
            "覆盖与逐条编译签名。请传入本次运行的仿真配置。")
    sources: Dict[str, int] = {}
    by_op: Dict[str, Dict[str, int]] = {}
    tiles: Dict[Any, int] = {}
    covered: set = set()
    records: list[Dict[str, Any]] = []
    config_text = _config_text(genesim, config)
    import yaml

    loaded = yaml.safe_load(config_text) or {}
    # 只验收本次配置指定的目录；共享 pim_traces 里可能还有别的任务
    # 的旧 trace，不能拿它们的来源充数。
    trace_dir = _configured_dir(
        genesim, loaded, "pim_traces_dir", "pim_traces")
    for path in sorted(trace_dir.glob("op_*.pim_trace")):
        meta = _trace_metadata(path)
        records.append(meta)
        # 顶层 trace_source 记录这条 trace 实际怎么来的（pimir/absorbed/
        # template）；compile_signature 里的是编译输入口径（有没有 pimir），
        # 旧 trace 没有顶层字段时才退回它。
        source = meta.get("trace_source") or (
            meta.get("compile_signature") or {}).get("trace_source", "unknown")
        op_type = str(meta.get("op_type", "unknown"))
        sources[source] = sources.get(source, 0) + 1
        counts = by_op.setdefault(op_type, {})
        counts[source] = counts.get(source, 0) + 1
        pimir_meta = meta.get("pimir") or {}
        if pimir_meta:
            key = (pimir_meta.get("tile_n"), pimir_meta.get("k_iterations"))
            tiles[key] = tiles.get(key, 0) + 1
        if source in ("pimir", "whole_graph"):
            parent = int(meta.get("parent_op_id", -1))
            covered.add(parent if parent >= 0
                        else int(meta.get("op_id", -1)))

    if not sources:
        raise StepFailed("没有找到任何 trace，无法判断来源")
    print(f"    trace 来源: {sources}")
    if tiles:
        print(f"    (tile_n, k_iterations) 分布: {tiles}")
    unexpected = sorted(
        source for source in sources
        if source not in ("pimir", "absorbed", "whole_graph"))
    if unexpected:
        kinds = sorted(
            op_type for op_type, counts in by_op.items()
            if any(counts.get(source) for source in unexpected))
        raise StepFailed(
            f"trace 来源里出现 {unexpected}（{', '.join(kinds)}）：只接受 "
            "pimir、absorbed 或 whole_graph；退回手写模板/来源不明的 trace "
            "不能进入代价链。")

    # 配置已由入口强制：按源 IR 的应覆盖集合与 lineage 对拍，没有配置就不
    # 存在"只签来源白名单"的旁路。配置绑定产物束时，sidecar 与 IR 取自束
    # 成员，束身份等式先核对再对拍。
    config_strict = _config_requires_pimir(loaded)
    bundle_ctx = _bundle_ctx_of(genesim, config_text)
    sidecar_path: Optional[Path]
    ir_path: Optional[Path]
    if bundle_ctx is None:
        _require_simulation_input("产物束配置键", config_strict)
        return
    bundle_dir, manifest = bundle_ctx
    sidecar_path = bundle_dir / manifest["placement"]
    ir_path = bundle_dir / manifest["entry_ir"]
    if not sidecar_path.is_file():
        raise StepFailed(f"配置指向的 sidecar 不存在：{sidecar_path}")
    sidecar = json.loads(sidecar_path.read_text())
    strict = _strict_sidecar_context(loaded, sidecar)
    if ir_path is None:
        _require_simulation_input("仿真 IR 配置键", strict)
        return
    if not ir_path.is_file():
        raise StepFailed(f"配置指向的仿真 IR 不存在：{ir_path}")
    ir = json.loads(ir_path.read_text())
    # trace 验收与主编译共用同一份完整产物契约：MoE 元数据、容量、豁免、
    # 吸收与专家身份缺一项都可能在 trace 里表现为"覆盖了但其实不是这套"。
    # 单链没有精化步回写 absorbed_ops，按导出阶段的口径校验。
    validate_sidecar_contract(ir, sidecar, strict_pimir=config_strict)
    lineage = _trace_source_lineage(records, ir, sidecar, strict=strict)
    if lineage:
        raise StepFailed(
            f"{len(lineage)} 条 trace 无法证明来自本次 sidecar 的产物"
            f"（{'; '.join(lineage[:8])}）：父算子、类型或编译签名哈希不符。")
    absorbed = {int(op_id) for op_id in (sidecar.get("absorbed_ops") or [])}
    exempt = {int(op_id) for op_id in (sidecar.get("pimir_exempt_ops") or {})}
    required = {
        int(op["op_id"])
        for op in ir["operators"]
        if op.get("op_type") not in ("MODEL_INPUT", "MODEL_OUTPUT")
        and int(op["op_id"]) not in absorbed
        and int(op["op_id"]) not in exempt
    }
    missing = sorted(required - covered)
    if missing:
        raise StepFailed(
            f"{len(missing)} 个源 IR 要求的算子在 trace 里没有 pimir 来源"
            f"（如 op{missing[:8]}）：仿真没有为每个设备算子真实消费算子编译"
            "产物，缺的算子多半落到了 GPU/CPU 或退回了手写模板。")



def ceva_verdict(verdict_path: Path) -> list[str]:
    """读 run_all 的判定报告，返回 token 行；结论不是 PASS 就失败。"""
    if not verdict_path.is_file():
        raise StepFailed(f"没有判定报告 {verdict_path}")
    text = verdict_path.read_text()
    if "结论: PASS" not in text or "[FAIL]" in text or "[SKIP]" in text:
        raise StepFailed(f"CEVA 判定未通过：{verdict_path}")
    return [line for line in text.splitlines() if "token 与 baseline" in line]


def run_ceva(args: argparse.Namespace, log_dir: Path) -> Path:
    """CEVA 后端：我方导出 65 图，交给工作区 run_all.sh 编译、仿真并判定。

    MoE 模型走不到这里：export_gml 自己解析执行语义，exact_dispatch 在导出
    边界被防线指名拒绝（M0-①），不会静默落成另一种语义。
    """
    workspace = ceva_workspace()
    if getattr(args, "skip_simulation", False):
        # 该开关只在 genesim 分支生效；CEVA 分支曾静默忽略，容易让人误以为没有仿真。
        raise StepFailed("CEVA 后端不支持 --skip-simulation；要只到蓝图请用 --dry-run")
    bundle = workspace / "bundles" / args.run_name
    verdict_path = workspace / "runs" / args.run_name / "results" / "verdict.txt"
    num_ceva = getattr(args, "num_ceva", 1)
    strategy = getattr(args, "strategy", "single")
    dry_run = getattr(args, "dry_run", False)
    if num_ceva >= 2:
        print(f"\n[级联 1/3] 图编译器按策略导出 {strategy} bundle（{num_ceva} 核）")
        _run([sys.executable, "scripts/export_gml.py",
              "--ceva-reference", str(ceva_reference_dir()), "--use-opcompiler",
              "--out-dir", str(bundle), "--num-ceva", str(num_ceva),
              "--strategy", strategy],
             cwd=_REPO_ROOT, log_path=log_dir / "ceva_cascade_export.log")
        print("\n[级联 2/3] 清单校验")
        manifest = bundle / "core0" / "bundle.json" if strategy == "tp2" \
            else bundle / "bundle.json"
        _run([sys.executable, "scripts/verify_gml_artifact.py", str(manifest.parent),
              "--ceva-manifest", str(manifest)],
             cwd=_REPO_ROOT, log_path=log_dir / "ceva_cascade_manifest.log")
        print(f"\n[级联 3/3] {num_ceva} CEVA、策略 {strategy}：run_cascade.sh 编排全流程")
        cmd = ["bash", "run_cascade.sh", "-n", args.run_name,
               "--cores", str(num_ceva), "--strategy", strategy,
               "--steps", str(args.decode_steps),
               "--token-check", args.token_check]
        if dry_run:
            cmd.append("--dry-run")
        if getattr(args, "fresh", False):
            cmd.append("--fresh")
        _run(cmd, cwd=workspace, log_path=log_dir / "ceva_cascade.log")
        if not dry_run:                      # 干跑到蓝图为止，没有判定报告
            for line in ceva_verdict(verdict_path):
                print(f"    {line.strip()}")
        return verdict_path
    print("\n[1] 图编译器导出 65 张 CEVA 子图（厂商反量化权重作 checkpoint，bin 全部我方生成）")
    export_cmd = [sys.executable, "scripts/export_gml.py",
                  "--ceva-reference", str(ceva_reference_dir()),
                  "--use-opcompiler", "--out-dir", str(bundle)]
    _run(export_cmd, cwd=_REPO_ROOT, log_path=log_dir / "ceva_export.log")
    print("\n[2] 清单校验（全部文件由我方生成，尺寸与摘要一致）")
    _run([sys.executable, "scripts/verify_gml_artifact.py", str(bundle),
          "--ceva-manifest", str(bundle / "bundle.json")],
         cwd=_REPO_ROOT, log_path=log_dir / "ceva_manifest.log")
    print("\n[3] 厂商 GC → DDR 布局 → CEVA 仿真 → token 判定")
    _run(["bash", "run_all.sh", "-n", args.run_name, "--gml-bundle", str(bundle),
          "-s", str(args.decode_steps), "--token-check", args.token_check],
         cwd=workspace, log_path=log_dir / "ceva_run_all.log")
    for line in ceva_verdict(verdict_path):
        print(f"    {line.strip()}")
    return verdict_path


def sweep_capacity_note(capacity: dict | None, batch_size: int) -> str:
    """从编译期容量折算出该档占用摘要：最紧 DPU 的可用预算占比。

    图按最大档编译一次（capacity.slots 记编译档）：非编译档是
    `fixed + var × B/slots` 的线性折算，不是该档真实的 plan_dpu 结果，
    显式标「折算」防止被读成逐档实测。
    """
    if not capacity:
        return "—"
    budget = float(capacity["budget_bytes"])
    compiled_slots = int(capacity.get("slots") or 1)
    folded = compiled_slots != batch_size
    note, worst = "—", -1.0
    for dpu_id, stats in capacity.get("dpus", {}).items():
        scaled = (stats["fixed_bytes"]
                  + stats["var_bytes_at_slots"] * batch_size / stats["slots"])
        ratio = scaled / budget
        if ratio > worst:
            note, worst = f"dpu{dpu_id} {ratio:.0%}", ratio
    tag = "编译期折算" if folded else "编译期"
    return f"{note}（{tag}）"


def synthesize_closed_trace(
    genesim: Path, log_dir: Path, batches: tuple[int, ...],
    max_requests: int | None,
    groups_list: tuple[int, ...] = (1,),
    *, source_trace: Path | None = None,
) -> tuple[str | None, int | None, int]:
    """合成扫参共用的 closed trace，返回 (trace 路径, 容量口径 max_seq, 请求数)。

    放在导出之前跑：容量表的序列长度必须与 trace 同源（round05 问题 5），
    导出子进程要拿同一个 max_seq 建 KV 布局。全部档 B=1 时不合成 trace；
    但 B=1 且扫多组（R21-05）时容量口径仍从仿真实际消费的原始 trace 首请求
    推导（seq_len+output_length），不让导出侧回落 MAX_SEQ=64——经典
    B=1、G=1 单档路径不进扫参分支，维持不推导。
    """
    from math import lcm

    span = lcm(*batches)
    num_requests = (max(span, (max_requests // span) * span)
                    if max_requests else 4 * span)
    trace_file = (Path(source_trace) if source_trace is not None
                  else genesim / "traces" / "llama2_7b.trace")
    if max(batches) <= 1:
        if max(groups_list) <= 1:
            return None, None, num_requests
        from tune._genesim import trace_api

        trace_cls, _ = trace_api()
        source = trace_cls.load_binary(trace_file)
        derived = closed_trace_max_seq(source.to_dict())
        print(f"\n[E] B=1 多组扫参：容量口径 max_seq={derived}"
              "（原始 trace 首请求 seq_len+output_length，不合成 closed trace）")
        return None, derived, num_requests
    from tune._genesim import trace_api

    trace_cls, _ = trace_api()
    source = trace_cls.load_binary(trace_file)
    source_dict = source.to_dict()
    closed = write_closed_batch_trace(
        source_dict, num_requests=num_requests,
        out_path=log_dir / "llama2_7b_closed.trace.json")
    print(f"\n[E] closed batch trace：首请求复制 {num_requests} 份（{closed.name}）")
    return str(closed), closed_trace_max_seq(source_dict), num_requests


def sweep_scope_dimensions(batches: tuple[int, ...],
                           groups_list: tuple[int, ...], *, overlap: bool,
                           replicas: int, requests: int,
                           kv_head_pin: bool = False,
                           max_seq: int | None = None,
                           weight_reuse_off: bool = False) -> dict:
    """一次扫参的口径身份（单一真源）：全部影响 sidecar/放置/容量口径的输入。

    coverage 行与专项报告自动名都从这份维度集生成（round10 问题 3）：新的
    放置类开关上线时只改这里，报告身份自动认识它。max_seq 只在显式覆盖时
    进身份（缺省从 trace 推导，口径由 sidecar capacity.max_seq 承载）；
    weight_reuse 只在关闭（逐槽产物对照，R21-04）时进身份——缺省开与
    现行 sweep 的 coverage 行逐字节一致。
    """
    dims: dict = {
        "batches": tuple(batches),
        "groups": tuple(groups_list),
        "overlap": bool(overlap),
        "replicas": int(replicas),
        "kv_head_pin": bool(kv_head_pin),
        "requests": int(requests),
    }
    if max_seq is not None:
        dims["max_seq"] = int(max_seq)
    if weight_reuse_off:
        dims["weight_reuse"] = False
    return dims


def coverage_line(dims: dict) -> str:
    """口径维度集的机器可读行（报告头「扫参范围」，索引与核验据此消费）。"""
    parts = [
        f"batches={','.join(str(b) for b in dims['batches'])}",
        f"groups={','.join(str(g) for g in dims['groups'])}",
        f"overlap={'on' if dims['overlap'] else 'off'}",
        f"replicas={dims['replicas']}",
        f"kv_head_pin={'on' if dims['kv_head_pin'] else 'off'}",
        f"requests={dims['requests']}",
    ]
    if "max_seq" in dims:
        parts.append(f"max_seq={dims['max_seq']}")
    if dims.get("weight_reuse") is False:
        parts.append("weight_reuse=off")
    return " ".join(parts)


def sweep_scope_name(dims: dict) -> str:
    """专项报告自动名：与口径行同一维度集——档位拼名，非缺省开关带后缀。"""
    name = (f"b{'-'.join(str(b) for b in dims['batches'])}"
            f"g{'-'.join(str(g) for g in dims['groups'])}")
    if dims["overlap"]:
        name += "ov"
    if dims["replicas"] > 1:
        name += f"dp{dims['replicas']}"
    if dims["kv_head_pin"]:
        name += "khp"
    if "max_seq" in dims:
        name += f"ms{dims['max_seq']}"
    if dims.get("weight_reuse") is False:
        name += "wr"
    return name


def _report_metadata(text: str) -> tuple[str, str]:
    """读报告头嵌的（扫参范围，产物根）；缺行返回空串。"""
    def label_value(label: str) -> str:
        return next((line.split("：", 1)[1].strip() for line in text.splitlines()
                     if line.startswith(f"> {label}：")), "")
    return label_value("扫参范围"), label_value("产物根")


def _covers_full_grid(coverage: str) -> bool:
    """扫参范围是否覆盖 --sweep 默认档（B 1..32 × G 1,2,4）。"""
    def tiers(key: str) -> set[int]:
        found = re.search(rf"\b{key}=([\d,]*)", coverage)
        return ({int(x) for x in found.group(1).split(",") if x}
                if found else set())
    return (tiers("batches") >= set(DEFAULT_SWEEP_BATCHES)
            and tiers("groups") >= set(DEFAULT_SWEEP_GROUPS))


def _write_report_index(out_dir: Path) -> Path:
    """report.md 固定为全量扫参语义：指向全量报告或列出各专项指针。

    专项聚合只写专项文件名，canonical 名不再被末次专项覆盖成「专项对」
    （round09 问题 4）；无全量产物时如实写明未产出。口径世代从各报告头部
    自带的「旧口径警示」行读取（round16 问题 2）：手工加在索引头部的警示
    会随重建静默丢弃，改由生成器逐行标注，重建后 R2/R3 重出即自然退役。
    """
    entries = []
    for path in sorted(out_dir.glob("report-*.md")):
        text = path.read_text()
        coverage, root = _report_metadata(text)
        entries.append((path.name, coverage, root, "旧口径警示" in text))
    lines = ["# batch 扫参报告索引", ""]
    full = [name for name, coverage, _, _ in entries if _covers_full_grid(coverage)]
    if full:
        labeled = [f"{n}（旧口径/推荐未定，待重扫）" if any(
            e[0] == n and e[3] for e in entries) else n for n in full]
        lines.append(f"全量扫参（--sweep 默认档 B {','.join(str(b) for b in DEFAULT_SWEEP_BATCHES)}"
                     f" × G {','.join(str(g) for g in DEFAULT_SWEEP_GROUPS)}）报告："
                     f"{'、'.join(labeled)}")
    else:
        lines.append("全量扫参（--sweep 默认档）报告：未产出；以下为专项报告及其覆盖范围。")
    if any(stale for _, _, _, stale in entries):
        lines += ["", "> ⚠ 口径混合：标「旧口径」的报告数字产生于旧执行语义"
                  "（集合通信旧口径/逐槽 prefill/无链路归因，重扫前推荐视为"
                  "未定），重跑登记见实施文档第八节 R9/R10。"]
    lines += ["", "| 报告 | 扫参范围 | 产物根 | 口径 |", "|---|---|---|---|"]
    for name, coverage, root, stale in entries:
        caliber = ("旧口径/推荐未定（待重扫 R9/R10）" if stale
                   else "新口径")
        lines.append(f"| {name} | {coverage or '—'} | {root or '—'} | {caliber} |")
    index = out_dir / "report.md"
    index.write_text("\n".join(lines) + "\n")
    return index


def mark_stale_report_rows(out_dir: Path) -> None:
    """核对各专项报告逐档行的产物指纹与盘上目录，不一致的行标注过期。

    产物目录被后续运行覆盖后旧报告既不失效也不标注，是报告引用已消亡
    世代的根因（round09 问题 2）；每轮扫参落盘后让盘上全部报告自检一遍。
    """
    for report_path in sorted(out_dir.glob("report-*.md")):
        lines = report_path.read_text().splitlines()
        _, root_text = _report_metadata("\n".join(lines))
        if not root_text:
            continue
        root_path = Path(root_text)
        sweep_root = root_path if root_path.is_absolute() else _REPO_ROOT / root_path
        changed = False
        in_table = False
        for i, line in enumerate(lines):
            if line.startswith("## "):
                in_table = line.startswith("## 逐档结果")
                continue
            if not in_table or not line.startswith("|"):
                continue
            if "本行过期" in line or "未核验" in line:
                continue
            cells = line.split("|")
            if len(cells) < 6:
                continue
            batch, groups, overlap, reuse = (
                cells[1].strip(), cells[2].strip(), cells[3].strip(),
                cells[4].strip() if len(cells) > 4 else "开")
            # 只认数据行（B/G 为数字），表头与分隔线天然跳过。
            if not (batch.isdigit() and groups.isdigit()):
                continue
            fingerprint = cells[-2].strip()
            if not re.fullmatch(r"[0-9a-f]{8}", fingerprint):
                lines[i] = line[:-1] + " ⚠ 无产物指纹，未核验 |"
                changed = True
                continue
            # 复用列是后加的：旧报告（无该列）按重叠列后即时间列识别，
            # reuse 缺省「开」不影响 stem——wr 后缀只属于显式关档。
            suffix = ("ov" if overlap == "开" else "") + (
                "wr" if reuse == "关" else "")
            stem = f"b{batch}g{groups}{suffix}"
            # 候选目录按 stem 前缀匹配（dp/khp/ms 口径后缀都在其后），
            # 指纹相等最终判别——报告身份与产物目录后缀同维度集。
            candidates = [d for d in sweep_root.glob(stem + "*") if d.is_dir()]
            if not any(_artifact_fingerprint(d) == fingerprint
                       for d in candidates):
                lines[i] = line[:-1] + "（产物已被覆盖，本行过期） |"
                changed = True
        if changed:
            report_path.write_text("\n".join(lines) + "\n")


def run_batch_sweep(
    genesim: Path, log_dir: Path, placement: Path,
    batches: tuple[int, ...], groups_list: tuple[int, ...],
    args: argparse.Namespace,
    *, trace_path: str | None, num_requests: int, max_seq: int | None,
    sim_config: Path,
    report_name: str | None = None,
    ir_path: Path | None = None,
    sim_results: Path | None = None,
    trace_dir: Path | None = None,
) -> Path:
    """按 (B, G) 笛卡尔积逐档仿真，聚合报告写 test-results/batch-sweep/。

    closed trace 与容量口径 max_seq 在导出前已由 `synthesize_closed_trace`
    备好（同一份 trace 喂导出与仿真，容量墙与序列长度同源）；组数 G 映射
    `max_inflight_requests` 的组数口径。触容量墙的档记墙位后继续其余档，
    其余失败直接抛。容量墙位由运行时捕获与编译期容量折算互为印证。
    专项聚合写 `report-<name>.md`（`--report-name` 或按档位自动命名），
    `report.md` 固定为索引；落盘后自检盘上报告的产物指纹。返回专项报告路径。
    `sim_config` 是 `resolve_scenario` 给出的绝对场景 conf，各档配置从它派生。
    """
    base_config = sim_config
    if not base_config.is_file():
        raise StepFailed(f"没有 CEVA 场景配置 {sim_config}")
    # DP 副本开关写进每档仿真配置：genesim 按副本放置把不同组路由到不同
    # DPU 组（sidecar 的 dp_replicas 载荷与它互检）。
    dp_replicas_arg = (args.replicas if args.replicas > 1 else None)

    # 编译期容量表：sidecar 产物带逐 DPU 折算与墙位（问题 2 的接线落点）。
    placement_data = (json.loads(Path(placement).read_text())
                      if Path(placement).is_file() else {})
    capacity = placement_data.get("capacity") or None
    # 容量口径核对：sidecar 记录的 max_seq 必须与本轮 trace 推导值一致，
    # 不一致说明容量表对着另一条序列长度折算，墙位不可信，直接抛。
    if capacity is not None and max_seq is not None:
        recorded = capacity.get("max_seq")
        if recorded is None:
            raise StepFailed(
                "sidecar capacity 载荷没有记录 max_seq，容量墙位无法与"
                "仿真 trace 的序列长度核对；请用当前导出脚本重新导出。")
        if int(recorded) != int(max_seq):
            raise StepFailed(
                f"容量表 max_seq={recorded} 与仿真 trace 推导值 {max_seq} "
                "不一致：KV 布局与 trace 不是同一序列长度口径，墙位不可信。"
                "重跑本轮扫参让导出与 trace 同源。")

    runs: list[SweepRun] = []
    capacity_walls: list[tuple[int, int]] = []
    # --pipeline-overlap 成对扫参：同一 (B,G) 档关/开各跑一次（标签带 ov 后缀），
    # 报告的「流水重叠对比」段消费两态产物（R8 曲线对比交付面）。
    overlap_states = ((False, ""), (True, "ov")) if args.pipeline_overlap \
        else ((False, ""),)
    # --weight-reuse 成对对照（R21-04）：同一 B/trace/资源下复用开（缺省，
    # 合批产物）与关（逐槽产物）各跑一次（标签带 wr 后缀），报告的
    # 「权重复用对比」段消费两态产物。
    reuse_states = ((True, ""), (False, "wr")) if getattr(
        args, "weight_reuse", False) else ((True, ""),)
    # 放置/容量口径后缀（dp/khp/ms）与报告身份同一维度集：同 (B,G) 档不同
    # 口径的产物目录互不覆盖（round09 问题 2 的 dp 同类路径，round10 问题 3）。
    tier_suffix = (f"dp{dp_replicas_arg}" if dp_replicas_arg is not None else "")
    if getattr(args, "kv_head_pin", False):
        tier_suffix += "khp"
    if getattr(args, "max_seq", None) is not None:
        tier_suffix += f"ms{args.max_seq}"
    for batch_size in batches:
        for groups in groups_list:
            for overlap_on, suffix in overlap_states:
                for reuse_on, reuse_suffix in reuse_states:
                    label = (f"b{batch_size}g{groups}{suffix}"
                             f"{reuse_suffix}{tier_suffix}")
                    config = ceva_sim_config(
                        base_config, log_dir / "ceva-config", placement,
                        batch_size=batch_size, groups=groups,
                        num_requests=num_requests, trace_path=trace_path,
                        pipeline_overlap=(True if overlap_on else None),
                        dp_replicas=dp_replicas_arg,
                        weight_reuse=(False if not reuse_on else None),
                        ir_path=ir_path, results_dir=sim_results,
                        pim_traces_dir=trace_dir)
                    try:
                        results_dir = log_dir / "sweep" / label
                        summary = step_e_simulate(
                            genesim, config, log_dir, label=label,
                            results_dir=results_dir,
                            sim_results=sim_results, trace_dir=trace_dir)
                    except StepFailed as exc:
                        # 按 genesim 容量溢出的稳定标记判类，不做消息语言嗅探：
                        # 真实报错是英文，中文「容量」字样反而来自产物契约失败。
                        if "PIM_CAPACITY_EXCEEDED" in str(exc):
                            print(f"    B={batch_size}, G={groups} 触容量墙：{exc}")
                            capacity_walls.append((batch_size, groups))
                            continue
                        raise
                    metrics_path = results_dir / "batch_metrics.json"
                    metrics = (json.loads(metrics_path.read_text())
                               if metrics_path.is_file() else None)
                    # 副本身份以产物为准（genesim 只在路由开启时写 dp_replicas），
                    # 产物缺键（如桩仿真）时回落本轮 --replicas。
                    tier_replicas = (
                        int(metrics["dp_replicas"])
                        if metrics and metrics.get("dp_replicas")
                        else int(getattr(args, "replicas", 1)))
                    comm_path = results_dir / "communication_metrics.json"
                    link_wait_total = None
                    if comm_path.is_file():
                        link_wait_total = float(json.loads(
                            comm_path.read_text()).get(
                                "total_queue_wait_time_s", 0.0) or 0.0)
                    # 口径门禁输入（R21-03）：首请求的 forward 步数与输出长度
                    # ——合批语义下 forward_steps == output_length，逐槽旧口径
                    # 会多出 B-1 步，门禁据此降级标注。
                    forward_steps = output_length = 0
                    requests_path = results_dir / "request_metrics.json"
                    if requests_path.is_file():
                        first = json.loads(requests_path.read_text())[0]
                        forward_steps = int(first.get("forward_steps", 0))
                        output_length = int(first.get("output_length", 0))
                    runs.append(SweepRun(
                        batch_size, groups, summary, metrics,
                        sweep_capacity_note(capacity, batch_size),
                        pipeline_overlap=overlap_on,
                        replicas=tier_replicas,
                        fingerprint=_artifact_fingerprint(results_dir),
                        link_wait_total_s=link_wait_total,
                        kv_head_pin=bool(getattr(args, "kv_head_pin", False)),
                        cores=args.num_dpus * tier_replicas,
                        weight_reuse=reuse_on,
                        forward_steps=forward_steps,
                        output_length=output_length))

    # 运行时 B 墙归纳：只有该 B 的全部 G 档都触墙（组并发不再区分）才升格
    # 为 B 墙；部分 G 触墙是并发组数压满容量，保留 (B,G) 组合不进 B 墙。
    # 编译期折算只看 B，两者取小、以运行时实测优先标注。
    b_only_walls = sorted({
        batch for batch, _ in capacity_walls
        if all((batch, g) in capacity_walls for g in groups_list)
    })
    wall_at, wall_source = None, ""
    if b_only_walls:
        wall_at, wall_source = min(b_only_walls), "运行时捕获"
    compile_wall = capacity.get("wall_batch") if capacity else None
    if compile_wall is not None and (wall_at is None or compile_wall < wall_at):
        wall_at, wall_source = compile_wall, "编译期容量表判定"

    # 报告头嵌机器可读的扫参范围与产物根：索引据此归档、过期核验据此定位
    # 产物目录（round09 问题 2/4）。口径维度集是单一真源（round10 问题 3），
    # coverage 行与自动命名都从它生成。
    dims = sweep_scope_dimensions(
        batches, groups_list, overlap=args.pipeline_overlap,
        replicas=int(getattr(args, "replicas", 1)), requests=num_requests,
        kv_head_pin=bool(getattr(args, "kv_head_pin", False)),
        max_seq=getattr(args, "max_seq", None),
        weight_reuse_off=bool(getattr(args, "weight_reuse", False)))
    coverage = coverage_line(dims)
    sweep_root_dir = log_dir / "sweep"
    root_ref = (str(sweep_root_dir.relative_to(_REPO_ROOT))
                if sweep_root_dir.is_relative_to(_REPO_ROOT)
                else str(sweep_root_dir))
    report = aggregate_batch_report(
        runs, tile_m_by_batch=decode_tile_m_by_batch(placement),
        capacity_wall_at=wall_at, capacity_wall_source=wall_source,
        capacity_wall_hits=sorted(set(capacity_walls)),
        coverage=coverage, sweep_root=root_ref)
    out_dir = _REPO_ROOT / "test-results" / "batch-sweep"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = report_name or sweep_scope_name(dims)
    scope_path = out_dir / f"report-{name}.md"
    scope_path.write_text(report + "\n")
    _write_report_index(out_dir)
    mark_stale_report_rows(out_dir)
    print(f"\n扫参报告: {scope_path}")
    print(f"报告索引: {out_dir / 'report.md'}")
    return scope_path


DEFAULT_SWEEP_BATCHES = (1, 2, 4, 8, 16, 32)
DEFAULT_SWEEP_GROUPS = (1, 2, 4)


def expand_sweep_defaults(batches: tuple[int, ...],
                          groups_list: tuple[int, ...]) -> tuple[
        tuple[int, ...], tuple[int, ...]]:
    """--sweep 的默认档位：B 档延伸到 tile_m 上限（内核 BLOCK_M=16）与
    容量墙以上（1,2,4,8,16,32），G 档 1,2,4——饱和点与墙位都落在扫过的
    档位内（round05 问题 6）。与显式 --batch/--groups 取并集。"""
    return (tuple(sorted(set(batches) | set(DEFAULT_SWEEP_BATCHES))),
            tuple(sorted(set(groups_list) | set(DEFAULT_SWEEP_GROUPS))))


def resolve_sim_batches(sim_batches_text: str | None,
                        batches: tuple[int, ...]) -> tuple[int, ...]:
    """--sim-batches 子集解析：缺省全集；给出时必须 ⊆ --batch 档。

    全档命令按 G 拆分仍超长时（B=1 单档在 128 请求下达小时级），用子集把
    命令拆短；导出仍按全 --batch 档，sidecar 世代不变，只有仿真范围收窄。
    """
    if sim_batches_text is None:
        return batches
    sim_batches = parse_batch_list(sim_batches_text)
    unknown = sorted(set(sim_batches) - set(batches))
    if unknown:
        raise ValueError(f"--sim-batches {unknown} 不在 --batch 档内")
    return sim_batches


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=("genesim", "ceva"), default="genesim",
                        help="genesim=多 DPU 代价仿真；ceva=我方 GML 走厂商 GC 与 CEVA 仿真")
    parser.add_argument("--run-name", default=None,
                        help="运行号：CEVA 的包/运行目录名；genesim 用作运行"
                             "目录后缀，缺省按时间与进程号自动生成")
    parser.add_argument("--token-check", choices=("strict", "warn"), default="warn",
                        help="CEVA：strict 要求 token 与厂商基线一致；warn 不一致只告警（默认）")
    parser.add_argument("--decode-steps", type=int, default=10,
                        help="CEVA 后端的 decode 步数，至少 1（厂商基线为 10）")
    parser.add_argument("--num-ceva", type=int, default=1,
                        help="CEVA 级联核数，默认 1（单核路径不变）")
    parser.add_argument("--strategy", choices=("single", "pp2", "tp2"),
                        default="single", help="CEVA 级联切分策略")
    parser.add_argument("--fresh", action="store_true",
                        help="级联仿真忽略断点状态重跑（保留已编译 GML）")
    parser.add_argument("--dry-run", action="store_true",
                        help="CEVA 级联干跑：到蓝图与布局为止，不启动仿真")
    parser.add_argument("--num-stages", type=int, default=4,
                        help="流水段数：1=纯张量并行，num_dpus=纯流水")
    parser.add_argument("--num-dpus", type=int, default=8)
    parser.add_argument("--model-dir", default=None,
                        help="模型目录；架构、产物名与仿真配置从注册表派生。"
                             "默认取 paths 里的 llama2_7b_model_dir")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="编译静态 B（合并组宽）：编译期 batch 维字面值，"
                             ">1 时整图 group-width-max 与 sidecar 并发块同步"
                             "激活合并组；缺省 1 不动编译默认")
    parser.add_argument("--act-pool-slots", type=int, default=None,
                        help="激活窗口池深；缺省按 MRAM 预算自动定容")
    parser.add_argument("--num-parallel-slots", type=int, default=None,
                        help="并行窗口数上限；缺省自动定容")
    parser.add_argument("--max-requests", type=int, default=None,
                        help="仿真的请求数上限。默认跟随配置；"
                             "慢速测试传 1，只要 prefill 与 decode 各一次")
    parser.add_argument("--arrival-interval-ns", type=int, default=None,
                        help="合成 trace 的请求到达间隔；缺省 10ms。要触发"
                             "合并组（配合 --batch-size）传小值如 1")
    parser.add_argument("--skip-simulation", action="store_true",
                        help="只验证到 sidecar，不跑仿真（几分钟 vs 十几分钟）")
    parser.add_argument("--log-dir", default=None,
                        help="日志目录，默认 <repo>/test-results/full-pipeline")
    parser.add_argument(
        "--no-pu-mapping", action="store_true",
        help=(
            "跳过第 [0] 步，不让 GeneSim 给 PU 映射，改由 --num-stages 直接指定切分。"
            "用于对照：验证走方案与直接给段数产出的 sidecar 语义相同。"
        ),
    )
    parser.add_argument(
        "--jobs", type=int, default=32,
        help=(
            "算子编译子任务的并行线程数（默认 32）。只并行子进程型编译，"
            "各任务写各自的内容寻址缓存文件，互不影响；经 OPCOMPILER_JOBS "
            "传给导出与精化子进程。"
        ),
    )
    parser.add_argument("--cost-source", choices=("pimmlir", "phase"),
                        default="pimmlir",
                        help="genesim 后端的代价来源：pimmlir=算子级推算（原链路）；"
                             "phase=厂商 GS 编译 phase 级实测（需 vendor phase sidecar）")
    parser.add_argument("--phase-run-name", default=None,
                        help="phase 链路的厂商编译运行名（bundle 与运行目录按它命名）")
    parser.add_argument("--vendor-compile", action="store_true",
                        help="phase 链路在厂商工作区跑 GC+L2A 采集（不进设备仿真；"
                             "默认编 decode+prompt 双档）")
    parser.add_argument("--profile-json", default=None, action="append",
                        help="直接给定厂商 raw_profilers profile JSON（跳过厂商"
                             "编译）；可重复给出多个 stage（如 decode+prefill），"
                             "main.log 按文件名线程 ID 自动配对")
    parser.add_argument("--phase-bundle", default=None,
                        help="与 --profile-json 成对的同源 gml bundle 目录（冻结基准重放，"
                             "跳过 P1：M1 只与产出它的那份 gml 互核）")
    return parser.parse_args()


def _collect_pimir_members(bundle: "ProductBundle", placement: Path) -> None:
    """把 placement.json 条目指向的算子编译产物收进束内 pimir/ 子目录。

    逐条核对文件 sha256 与条目 pimir_sha256 一致后才收编；同基名共享一份
    产物，后到条目按已收编文件的哈希核对。束是加载方唯一入口，缺文件或
    哈希不符都在这里失败，不让残缺清单生效。
    """
    placement_data = json.loads(Path(placement).read_text())
    linked: dict[str, str] = {}
    for op_id, entry in sorted((placement_data.get("operators") or {}).items(),
                               key=lambda item: int(item[0])):
        pimir_path = entry.get("pimir_path")
        if not pimir_path:
            continue
        source = Path(pimir_path)
        name = source.name
        if name not in linked:
            if not source.is_file():
                raise StepFailed(
                    f"算子 {op_id} 的编译产物 {source} 不存在，"
                    "不能收进产物束")
            linked[name] = bundle.link_member(source, Path("pimir") / name)
        expected = entry.get("pimir_sha256")
        if expected and linked[name] != expected:
            raise StepFailed(
                f"算子 {op_id} 的编译产物 {name} sha256 与 placement.json "
                f"条目不一致：{linked[name]} != {expected}")


def main() -> int:
    global _ACTIVE_PROFILE
    args = parse_args()
    _normalize_input_paths(args)
    profile_path = Path(args.profile)
    if not profile_path.is_file():
        print(f"错误: 画像不存在：{profile_path}", file=sys.stderr)
        return 2
    _ACTIVE_PROFILE = profile_path
    if args.num_dpus is None:
        from contracts.hardware_profile import load_profile
        args.num_dpus = load_profile(profile_path).total_clusters
    if args.jobs < 1:
        print("错误: --jobs 至少为 1", file=sys.stderr)
        return 2
    # 并行度经环境变量下发给导出/精化子进程（opcompiler_bridge.parallel 读它）。
    os.environ["OPCOMPILER_JOBS"] = str(args.jobs)
    # 模式组合集中校验（round07 问题3）：phase 态的 A/B 对照两侧代价源
    # 不一致（ab conf 不叠 vendor sidecar），比值不能再解释为本地/全局
    # 形状对照——不支持就显式拒绝，不给不可解释的数字。
    if (getattr(args, "cost_source", "pimmlir") == "phase"
            and getattr(args, "ab_compare", False)):
        print("错误: --cost-source phase 暂不支持 --ab-compare：ab conf 不叠加"
              " vendor phase sidecar，两侧代价源不一致的比值不可解释。",
              file=sys.stderr)
        return 2
    if args.backend == "ceva":
        if not args.run_name:
            print("错误: --backend ceva 需要 --run-name", file=sys.stderr)
            return 2
        if getattr(args, "cost_source", "pimmlir") == "phase":
            print("错误: --cost-source phase 只在 genesim 后端生效；"
                  "CEVA 后端走厂商 GC 与仿真，没有 genesim 代价通道。",
                  file=sys.stderr)
            return 2
        if args.decode_steps < 1:
            print("错误: CEVA 全流程至少需要 1 步 decode", file=sys.stderr)
            return 2
        log_dir = Path(args.log_dir) if args.log_dir else _REPO_ROOT / "test-results" / f"ceva-{args.run_name}"
        # 入口处归一为绝对路径：下游 ceva_sim_config/trace 写入按各自基准拼
        # 相对路径（genesim 仓根、genesim/conf），相对 log_dir 会让配置与
        # trace 双双找不到。
        log_dir = log_dir.resolve()
        log_dir.mkdir(parents=True, exist_ok=True)
        try:
            verdict_path = run_ceva(args, log_dir)
            token_lines = ceva_verdict(verdict_path)
        except StepFailed as exc:
            print(f"\n失败: {exc}", file=sys.stderr)
            return 1
        print("\nCEVA 全流程通过：图编译 → 算子编译 → GML/bin 生成 → 厂商 GC → CEVA 仿真")
        # 告警档的 PASS 只说明仿真正常，token 是否与基线一致要单独报。
        matched = bool(token_lines) and all(line.lstrip().startswith("[PASS]")
                                            for line in token_lines)
        print("token 对拍：通过（与厂商基线逐个一致）" if matched
              else "token 对拍：告警（与厂商基线不一致，见判定报告）")
        print(f"判定报告: {verdict_path}")
        return 0
    if args.num_dpus % args.num_stages:
        print(f"错误: num_stages={args.num_stages} 不能整除 num_dpus={args.num_dpus}",
              file=sys.stderr)
        return 2
    if args.replicas <= 0:
        print("错误: --replicas 必须为正", file=sys.stderr)
        return 2
    try:
        batches = parse_batch_list(args.batch)
        groups_list = parse_batch_list(args.groups)
    except ValueError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    if args.sweep:
        batches, groups_list = expand_sweep_defaults(batches, groups_list)
    try:
        # 仿真子集在默认档扩展之后解析：子集针对最终的导出档列表。
        sim_batches = resolve_sim_batches(
            getattr(args, "sim_batches", None), batches)
    except ValueError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    sweep_mode = batches != (1,) or groups_list != (1,)
    if args.max_seq is not None and args.max_seq <= 0:
        print("错误: --max-seq 必须为正", file=sys.stderr)
        return 2
    # phase 态的扫参同 ab 对照（round07 问题3）：逐档 conf 不叠 vendor
    # sidecar，两侧代价源不一致，显式拒绝而不是给出不可解释的数字。
    if sweep_mode and getattr(args, "cost_source", "pimmlir") == "phase":
        print("错误: --cost-source phase 暂不支持 batch 扫参（--batch/--groups/"
              "--sweep）：逐档 conf 不叠加 vendor phase sidecar，两侧代价源"
              "不一致的数字不可解释。",
              file=sys.stderr)
        return 2
    # 场景一次解析：画像 → 同档仿真 conf，无名 conf 的画像在这里失败。
    # DP 副本按物理核数换场景 conf：G=2 × 64 DPU 走画像同档的 128 核 conf。
    genesim_root_dir = genesim_root()
    try:
        base_config = resolve_scenario(genesim_root_dir, profile_path)
        sim_config = sim_config_for_cores(
            args.num_dpus * args.replicas, base_config)
    except StepFailed as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    if sim_config != base_config:
        print(f"DP 副本 ×{args.replicas}：CEVA 场景切换为 {sim_config.name}")

    log_dir = Path(args.log_dir) if args.log_dir else _REPO_ROOT / "test-results" / "full-pipeline"
    genesim = genesim_root()
    model_dir = Path(args.model_dir) if args.model_dir else llama2_7b_model_dir()
    model_type, arch = architecture_of(model_dir)
    moe_execution = _resolve_moe_execution(model_dir)
    tp_width = args.num_dpus // args.num_stages
    # 本次运行的日志与产物按架构/策略/语义/唯一运行号隔离：另一份切分或
    # 另一语义的任务不能删掉这里的产物，本任务也不写任何共享固定目录。
    run_id = args.run_name or _new_run_id()
    run_dir = run_directory(
        log_dir, arch.artifact, args.num_dpus, args.num_stages,
        moe_execution=moe_execution, run_id=run_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print(f"{arch.artifact} 全流程（model_type={model_type}）："
          f"tp{tp_width}_pp{args.num_stages}（{args.num_dpus} 台 DPU）")
    print(f"  模型:   {model_dir}")
    print(f"  图编译: {_REPO_ROOT}")
    print(f"  GeneSim: {genesim}")
    print(f"  运行目录: {run_dir}（运行号 {run_id}）")
    if moe_execution:
        print(f"  MoE 执行语义: {moe_execution}")
    print("=" * 78)

    # [A] 进程内编译的产物装进 self_build，bcd 复用它导出（单次编译）。
    self_build: dict = {}
    bundle = None
    try:
        # 产物束：全部编译产物收进临时目录，束完成后原子改名生效，失败不出束。
        # 整图三件（两份整图 mlir 与逐内核成本报告）随 bcd 落进束临时目录，
        # 与 sidecar 同批登记成束成员。
        bundle = ProductBundle(product_bundle_root(), run_id)
        ir_path = step_a_model_ir(
            genesim, model_dir, run_dir, model_type, arch, moe_execution,
            out_dir=bundle.dir,
            num_request_slots=args.max_requests, batch_size=args.batch_size,
            act_pool_slots=args.act_pool_slots,
            num_parallel_slots=args.num_parallel_slots,
            num_stages=args.num_stages, num_dpus=args.num_dpus,
            build=self_build)
        plan_path = None
        if not args.no_pu_mapping:
            plan_path = step_zero_pu_mapping(
                genesim, ir_path, args.num_stages, args.num_dpus, run_dir,
                arch.artifact, out_dir=bundle.dir,
            )
        # closed trace 与容量口径 max_seq 在导出之前备好：容量表必须按仿真
        # 同一条 trace 的序列长度建 KV 布局，容量墙才与真实序列同源。
        # 轨迹先复制进工作目录：./run_all.sh 可能重生成共享 traces/。
        staged_trace = (None if args.skip_simulation else
                        stage_trace_input(genesim, sim_config, work_dir / "traces"))
        trace_path: str | None = None
        max_seq: int | None = args.max_seq
        num_requests = 0
        if sweep_mode:
            trace_path, derived_max_seq, num_requests = (
                synthesize_closed_trace(
                    genesim, log_dir, batches, args.max_requests,
                    groups_list=groups_list, source_trace=staged_trace))
            if derived_max_seq is not None and max_seq is None:
                max_seq = derived_max_seq
            if max_seq is not None:
                print(f"    容量口径 max_seq={max_seq}（trace seq_len+output_length）")
        # 执行策略作为统一编译输入（R25-03）：本轮流水的执行策略含逐槽态
        # （--pipeline-overlap 的开态 / --weight-reuse 的关态）时，导出
        # 带逐槽编译，与各档仿真配置选择同一策略。
        placement = step_bcd_export(
            model_dir, arch,
            plan_path=plan_path,
            ir_path=ir_path, out_dir=bundle.dir,
            build=self_build,
        )
        # 整图三件已随 bcd 落进束临时目录，登记与仿真都吃束内产物。
        registered = json.loads(placement.read_text())["whole_graph"]
        sidecar_dir = Path(placement).parent
        whole_paths = (sidecar_dir / registered["prefill_path"],
                       sidecar_dir / registered["decode_path"])
        whole_report = sidecar_dir / registered["report_path"]

        # 束身份取自放置导出顶部的身份字段：加载方核对的正是这组值；分区
        # 方案在 PU 映射之后定案，按实际产物登记。
        placement_data = json.loads(Path(placement).read_text())
        ir_level = _refine_ir_level()
        # 并发槽位与批/池旋钮入身份（Q4 裁决及第二步设计缺口）：旋钮随放置
        # 产物落盘，取值变动必须得到新身份；身份取实际落盘的声明值（自动
        # 定容后的真实值），旧版 sidecar 未声明并发块时记 0。
        declared_concurrency = placement_data.get("concurrency") or {}

        def declared_knob(key: str) -> int:
            value = declared_concurrency.get(key)
            return int(value) if value is not None else 0
        lineage_inputs = {
            "model_id": str(placement_data.get("model_id", "")),
            "ir_fingerprint": str(placement_data.get("ir_fingerprint", "")),
            "compile_params": {
                "num_stages": args.num_stages,
                "num_dpus": args.num_dpus,
                "partition": (Path(plan_path).name if plan_path
                              else f"stages{args.num_stages}"),
                "ir_level": ir_level,
                # 硬件参数头是身份原料（需求 R1 五项之一）：pim_options 决定
                # 算子编译与成本口径，换硬件配置重编必须得到新身份。
                "pim_options": pim_options(),
                "num_request_slots": declared_knob("num_request_slots"),
                "batch_size": declared_knob("batch_size"),
                "act_pool_slots": declared_knob("act_pool_slots"),
                "num_parallel_slots": declared_knob("num_parallel_slots"),
                # 链模式入身份：整图束与历史旧链束的成员集不同（整图三件
                # vs 精化 IR + extensions），同一身份对应同一份束内容。
                "chain": "whole_graph",
            },
            "opcompiler_fingerprint": _bundle_identity_fingerprint(),
        }
        if args.skip_simulation:
            # 只跑到 sidecar 也必须做覆盖校验：跳过仿真后没有 trace 可查，
            # 缺条目的设备算子会随流水线"成功"退出而完全不可见。校验放在
            # 改名前，失败不出束；用骨架审计（与放置后 IR 同结构指纹）。
            validate_sidecar_contract(
                json.loads(Path(ir_path).read_text()),
                json.loads(Path(placement).read_text()),
                strict_pimir=True)
        # 根产物已由各步骤写进束临时目录，登记成清单成员后加载方的身份等式
        # 才齐：图骨架、放置后 IR、方案 json（Q5 裁决）、placement 与整图
        # 三件逐个核对哈希，束内文件不落在哈希防线外。
        placed_ir = _placed_ir_of(Path(placement))
        if placed_ir is None or not placed_ir.is_file():
            raise StepFailed(
                f"放置后 IR 缺失：{placement} 应伴随同名的 _placed.ir，"
                "束成员不齐不能生效。")
        root_members = [Path(ir_path).name, placed_ir.name,
                        Path(placement).name,
                        whole_paths[0].name, whole_paths[1].name,
                        whole_report.name]
        if plan_path is not None:
            root_members.append(Path(plan_path).name)
        for root_member in root_members:
            bundle.register_member(root_member)
        _collect_pimir_members(bundle, Path(placement))
        bundle_dir = bundle.finalize(
            lineage_id=compute_lineage_id(**lineage_inputs),
            lineage_inputs=lineage_inputs,
            entry_ir=placed_ir.name, placement=Path(placement).name,
            extensions=whole_report.name)
        print(f"\n产物束已生成: {bundle_dir}")
        # 改名后临时目录路径全部失效：仿真用的根产物按束内文件名重推。
        placement = bundle_dir / Path(placement).name
        whole_paths = (bundle_dir / whole_paths[0].name,
                       bundle_dir / whole_paths[1].name)
        if plan_path is not None:
            plan_path = bundle_dir / Path(plan_path).name

        if args.skip_simulation:
            if phase_steps is not None:
                print(f"\n跳过仿真（--skip-simulation）。phase 链路已验证到 "
                      f"sidecar：{phase_steps[0]}")
            else:
                print("\n跳过仿真（--skip-simulation）。到放置/精化为止的链路已验证。")
            print("\n全流程验证通过（未含仿真）。")
            return 0

        if arch.sim_config is None:
            raise StepFailed(
                f"{arch.artifact} 还没有 GeneSim 仿真配置模板；"
                "请在架构注册表补 sim_config。")
        sim_config_name = arch.sim_config.format(
            tp_width=tp_width, num_stages=args.num_stages)
        if not (genesim / "conf" / sim_config_name).is_file():
            raise StepFailed(
                f"没有对应的 GeneSim 配置 conf/{sim_config_name}。"
                f"当前只为部分策略准备了配置，可参照已有文件新建一份。"
            )
        # 单一产链：整图仿真后直接对账；校验 IR 用 bcd 的放置 IR（与骨架
        # 同结构指纹）。
        placed_ir = _placed_ir_of(placement) or ir_path
        print("\n[整图] 单一产链：整图仿真 + 对账")
        whole_summary = step_e_simulate(
            genesim, sim_config_name, run_dir, label="whole",
            results_dir=run_dir / "results_whole",
            max_requests=args.max_requests,
            arrival_interval_ns=args.arrival_interval_ns,
            placement=placement, plan_path=plan_path,
            num_dpus=args.num_dpus, num_stages=args.num_stages,
            ir_path=placed_ir, whole_graph=whole_paths,
            bundle_dir=bundle_dir,
        )
        print(f"    results_whole total_time_s = "
              f"{whole_summary['total_time_s']:.3f}")
        _run(["python", str(_REPO_ROOT / "scripts" / "compare_whole_graph.py"),
              str(run_dir), str(placement)],
             cwd=_REPO_ROOT, log_path=run_dir / "compare_whole_graph.log")
        print(f"    对账报告: {run_dir / 'whole_graph_compare.json'}")
    except RuntimeError as exc:
        # StepFailed 是 RuntimeError 子类；finalize 撞重名、构造器拒残留等
        # 预期内的运行失败同走统一输出，不带裸 traceback 退出。
        print(f"\n失败: {exc}", file=sys.stderr)
        return 1
    finally:
        # 失败清理挂在全部退出路径上（含 Ctrl-C 与非 StepFailed 异常）；
        # 成功路径临时目录已改名，abort 对不存在的目录无操作。
        if bundle is not None:
            bundle.abort()

    print("\n" + "=" * 78)
    print("全流程验证通过：模型加载 → 图编译切分 → 算子编译 → GeneSim 代价")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
