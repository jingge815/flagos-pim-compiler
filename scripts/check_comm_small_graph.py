#!/usr/bin/env python3
"""通信小图对账（设计 4.6）：导出并仿真三种小图，手推台账逐项核对。

用法：
    python scripts/check_comm_small_graph.py [--work-dir DIR]

三种配置（表 5）：
  甲：2 颗 SMPU 同设备、两级流水——一次层间交接、RoPE 表、主机常量边；
  乙：4 颗 SMPU 两台设备、四级流水——两次设备内交接、一次跨设备交接；
  丙：2 颗 SMPU 张量并行、一层——一组多源多目的的分片聚合边。

期望字节按模型尺寸与轨迹手推，期望时延按画像里的 12 档锚点独立套
查表邮政模型 T = α + s/B(s) 重算，全程不调用模拟器的计价函数。
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

PROFILE_64 = REPO_ROOT / "contracts" / "profiles" / "ceva_64core_4e.json"

# 小图统一尺寸：hidden 与中间维取 128 的倍数，满足算子编译器的量化分组约束。
MODEL_FIELDS = dict(
    vocab_size=256, hidden_size=256, intermediate_size=512,
    num_attention_heads=2, num_key_value_heads=2,
    max_position_embeddings=64, bos_token_id=1, eos_token_id=2,
    pad_token_id=0,
)
PREFILL_TOKENS = 8
OUTPUT_TOKENS = 2


@dataclass(frozen=True)
class SmallCase:
    key: str
    label: str
    layers: int
    num_dpus: int
    num_stages: int
    num_devices: int
    clusters_per_device: int


CASES = (
    SmallCase("jia", "甲", layers=2, num_dpus=2, num_stages=2,
              num_devices=1, clusters_per_device=2),
    SmallCase("yi", "乙", layers=4, num_dpus=4, num_stages=4,
              num_devices=2, clusters_per_device=2),
    SmallCase("bing", "丙", layers=1, num_dpus=2, num_stages=1,
              num_devices=1, clusters_per_device=2),
)


@dataclass
class Transfer:
    """一条手推传输：字节按 Tq 系数给，端口与链路归属按路由类别记账。"""

    src_domain: str
    dst_domain: str
    bytes_per_tq: int
    # route: ("host",) / ("pim_dev", device, "upload"|"download")
    #        / ("pim_same", device) / ("pim_cross", src_device, dst_device)
    route: tuple[Any, ...]


class AnchorModel:
    """只读画像的查表邮政模型：用于独立重算时延，不调用模拟器计价函数。"""

    def __init__(self, profile) -> None:
        self.links = {(link.src_domain, link.dst_domain): link
                      for link in profile.links}
        self.overhead_s = profile.host_relay_overhead_ns * 1e-9

    @staticmethod
    def _bandwidth(link, nbytes: int) -> float:
        table = link.bandwidth_table
        if table is None:
            return link.bandwidth_gbps
        if nbytes <= table[0][0]:
            return table[0][1]
        if nbytes >= table[-1][0]:
            return table[-1][1]
        for (s0, b0), (s1, b1) in zip(table, table[1:]):
            if nbytes <= s1:
                t = ((math.log(nbytes) - math.log(s0))
                     / (math.log(s1) - math.log(s0)))
                return math.exp(
                    math.log(b0) + t * (math.log(b1) - math.log(b0)))
        return table[-1][1]

    def link_latency(self, link, nbytes: int) -> float:
        bandwidth = self._bandwidth(link, nbytes)
        return (link.latency_base_ns * 1e-9
                + nbytes / (bandwidth * 1e9 / 8.0))

    def latency(self, src_domain: str, dst_domain: str, nbytes: int) -> float:
        if src_domain == "PIM" and dst_domain == "PIM":
            return (self.link_latency(self.links[("PIM", "HOST")], nbytes)
                    + self.link_latency(self.links[("HOST", "PIM")], nbytes)
                    + self.overhead_s)
        direct = self.links.get((src_domain, dst_domain))
        if direct is not None:
            return self.link_latency(direct, nbytes)
        return (self.link_latency(self.links[(src_domain, "HOST")], nbytes)
                + self.link_latency(self.links[("HOST", dst_domain)], nbytes)
                + self.overhead_s)


def _write_model(model_dir: Path, layers: int) -> None:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    model = LlamaForCausalLM(
        LlamaConfig(num_hidden_layers=layers, **MODEL_FIELDS)).eval()
    model.save_pretrained(model_dir, safe_serialization=True)


def _write_profile(path: Path, case: SmallCase) -> None:
    from contracts.hardware_profile import load_profile

    base = load_profile(PROFILE_64)
    small = base.with_fields(
        name=f"ceva_smallgraph_{case.key}",
        num_pim_devices=case.num_devices,
        clusters_per_device=case.clusters_per_device,
        test_machine_shapes=True,
    )
    raw = small.to_json()
    # 小模型目录没有分词器，KV 按 16 位编译，避免触发整模型 KV 标定。
    raw["ceva"]["kv_bits"] = 16
    path.write_text(json.dumps(raw, ensure_ascii=False, indent=1))


def _write_trace(path: Path) -> None:
    path.write_text(json.dumps({
        "description": "communication small graph",
        "requests": [{
            "request_id": "r0",
            "input_tokens": list(range(1, PREFILL_TOKENS + 1)),
            "output_length": OUTPUT_TOKENS,
            "arrival_time_ns": 0,
            "is_prefill": True,
            "seq_len": PREFILL_TOKENS,
            "prompt": None,
            "padded_query_length": None,
            "initial_kv_length": 0,
        }],
    }))


def _write_tune_config(path: Path, case: SmallCase, root: Path) -> None:
    import yaml

    config = {
        "version": 1,
        "run_name": f"smallgraph-{case.key}",
        "model": {
            "model_dir": str(root / "model"),
            "ir": None,
            "prefill_seq_len": PREFILL_TOKENS,
            "max_seq": None,
            "weight_residency": None,
            "trace": {
                "path": str(root / "trace.json"),
                "num_requests": 1,
                "synthetic": None,
            },
            "batch_size": None,
        },
        "profile": {"path": str(root / "profile.json")},
        "optimization": {
            "constant_fold": True, "cse": True, "dce": True,
            "loop_tiling": True,
        },
        "space": {
            "strategy": {
                "enabled": True,
                "num_dpus": [case.num_dpus],
                "num_stages": [case.num_stages],
            },
            "op": {"enabled": True, "num_tasklets": [4]},
            "optimization": {
                "enabled": False, "field": "cse", "values": [True],
            },
            "hardware": {"enabled": False, "fields": {}},
        },
        "placement": {
            "enabled": False,
            "algorithm": "simulated_annealing",
            "evaluation_backend": "pipeline",
            "validation_backend": "pipeline",
            "objective_metric": "total_time_s",
            "objective_weights": {
                "compute": 0.5, "communication": 0.25, "memory": 0.25,
            },
            "max_evaluations": 1,
            "max_time_s": 0,
            "max_proposals": None,
            "seed": 0,
            "moves": {
                "max_segment_ops": 8, "max_layer_block_layers": 4,
                "weights": {},
            },
            "algorithm_params": {},
        },
        "search": {
            "algorithm": "enumerate",
            "seed": 0,
            "max_evaluations": 1,
            "max_time_s": 0,
            "max_proposals": None,
            "layer_weights": {"strategy": 1, "op": 0, "hardware": 0},
            "algorithm_params": {},
        },
        "cache": {"mode": "fast"},
        "simulation": {"use_cost_sidecar": False},
        "calibration": {"validation_report": None},
        "sweep": {
            "fields": {},
            "core_policy": "fixed_dpus",
            "knee_improvement_threshold": 0.05,
            "pareto": {
                "resource": "total_physical_memory_bytes",
                "direction": "minimize",
            },
        },
        "output": {"dir": str(root / "out")},
    }
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))


def _run_tune(case: SmallCase, root: Path) -> None:
    config = root / "tune.yaml"
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "tune_pipeline.py"),
         "--config", str(config)],
        cwd=str(REPO_ROOT), capture_output=True, text=True,
    )
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-25:])
        raise RuntimeError(
            f"小图 {case.label} 的 tune 流水线失败（exit {proc.returncode}）：\n"
            f"{tail}")


def _load_artifacts(case: SmallCase, root: Path) -> dict[str, Any]:
    import yaml

    out = root / "out"
    best = json.loads((out / "best.json").read_text())
    sim_dir = Path(best["paths"]["sim_dir"])
    results = sim_dir / "results"
    ledger = json.loads((results / "communication_metrics.json").read_text())
    config = yaml.safe_load((sim_dir / "config.yaml").read_text())
    ir = json.loads(Path(config["model"]["ir_path"]).read_text())
    placement_path = Path(config["scheduler"]["compiler_placement_file"])
    sidecar = json.loads(placement_path.read_text())
    profile = json.loads((root / "profile.json").read_text())
    return {
        "ledger": ledger,
        "ir": ir,
        "sidecar": sidecar,
        "profile": profile,
        "sim_dir": sim_dir,
    }


def _boundary_bytes(ir: dict[str, Any]) -> tuple[int, int]:
    """从 IR 读模型输入隐藏态与 token id 的每行字节系数。"""
    ops = {op["op_id"]: op for op in ir["operators"]}
    input_op = next(op["op_id"] for op in ops.values()
                    if op["op_type"] == "MODEL_INPUT")
    hidden = None
    token = None
    for dep in ir["dependencies"]:
        if dep["dst_op_id"] == input_op and dep["src_op_id"] == -1:
            hidden = int(dep["always_bytes_coeffs"]["Tq"])
        if (dep["src_op_id"] == input_op
                and ops[dep["dst_op_id"]]["op_type"] == "GATHER"):
            token = int(dep["always_bytes_coeffs"]["Tq"])
    if hidden is None or token is None:
        raise RuntimeError("refined.ir 缺模型输入或 token id 的字节系数")
    return hidden, token


def _transfer_identity(entry: dict[str, Any]) -> tuple[Any, ...]:
    """集合边身份的规范元组，与导出侧 skipped_rope_edges 记录同口径。"""
    return (
        entry.get("type"),
        entry.get("nbytes"),
        entry.get("seq_len"),
        tuple(entry.get("src_dpu_ids") or ()),
        tuple(entry.get("dst_dpu_ids") or ()),
        entry.get("from_placement"),
        entry.get("to_placement"),
    )


def _rope_checks(case: SmallCase, sidecar: dict[str, Any]) -> list[dict[str, Any]]:
    """RoPE 表边的结构核对：登记数、身份泄漏与主机来源 scatter 常量性。"""
    skipped = sidecar.get("skipped_rope_edges")
    checks: list[dict[str, Any]] = []
    if isinstance(skipped, list):
        checks.append({
            "item": "RoPE 表边身份已登记", "expected": 2 * case.layers,
            "actual": len(skipped),
        })
        identities = {
            _transfer_identity(entry) for entry in skipped
            if isinstance(entry, dict)
        }
    else:
        checks.append({
            "item": "RoPE 表边身份已登记", "expected": 2 * case.layers,
            "actual": None,
        })
        identities = set()
    collectives = sidecar.get("collectives") or []
    leaked = [
        entry for entry in collectives
        if isinstance(entry, dict)
        and _transfer_identity(entry) in identities
    ]
    checks.append({
        "item": "RoPE 表不在导出产物里", "expected": 0,
        "actual": len(leaked),
    })
    # 本小图的主机来源 scatter 都是 token/mask 常量边，常量边不带序列维；
    # 带序列维的主机 scatter 只可能是被漏导出的 RoPE 表。
    host_sequence_scatter = [
        entry for entry in collectives
        if entry.get("type") == "scatter"
        and not entry.get("src_dpu_ids")
        and entry.get("seq_len") is not None
    ]
    checks.append({
        "item": "主机来源 scatter 均为常量边", "expected": 0,
        "actual": len(host_sequence_scatter),
    })
    return checks


def _expected_transfers(
    case: SmallCase, artifacts: dict[str, Any],
) -> tuple[list[Transfer], list[dict[str, Any]]]:
    """按图结构手推每条传输的字节与路由，同时给出结构检查项。"""
    sidecar = artifacts["sidecar"]
    collectives = sidecar["collectives"]
    hidden_per_tq, token_per_tq = _boundary_bytes(artifacts["ir"])
    checks: list[dict[str, Any]] = _rope_checks(case, sidecar)

    handoffs = [
        entry for entry in collectives
        if entry["from_placement"] == "Replicate"
        and entry["to_placement"] == "Replicate"
        and entry["src_dpu_ids"] and entry["dst_dpu_ids"]
        and entry["src_op_id"] is not None
    ]
    if case.key in ("jia", "yi"):
        expected_layers = case.layers
        expected_handoffs = case.num_stages - 1
        checks.append({
            "item": "层间交接边数", "expected": expected_handoffs,
            "actual": len(handoffs),
        })
        transfers: list[Transfer] = [
            Transfer("HOST", "CPU", hidden_per_tq, ("host",)),
            Transfer("CPU", "PIM", token_per_tq,
                     ("pim_dev", 0, "download")),
        ]
        device_of = lambda dpu: dpu // case.clusters_per_device
        ordered = sorted(handoffs, key=lambda entry: entry["src_dpu_ids"][0])
        for index, entry in enumerate(ordered):
            src_dpu = entry["src_dpu_ids"][0]
            dst_dpu = entry["dst_dpu_ids"][0]
            checks.append({
                "item": f"交接 {index} 的源/目的 DPU",
                "expected": [index, index + 1],
                "actual": [src_dpu, dst_dpu],
            })
            checks.append({
                "item": f"交接 {index} 的字节",
                "expected": hidden_per_tq * PREFILL_TOKENS,
                "actual": entry["nbytes"],
            })
            src_device, dst_device = device_of(src_dpu), device_of(dst_dpu)
            if src_device == dst_device:
                route = ("pim_same", src_device)
            else:
                route = ("pim_cross", src_device, dst_device)
            transfers.append(Transfer(
                "PIM", "PIM", entry["nbytes"] // entry["seq_len"], route))
        last_device = device_of(case.num_dpus - 1)
        transfers.extend([
            Transfer("PIM", "CPU", hidden_per_tq,
                     ("pim_dev", last_device, "upload")),
            Transfer("CPU", "HOST", hidden_per_tq, ("host",)),
        ])
        return transfers, checks

    # 丙：张量并行一层的分片聚合。
    gathers = [
        entry for entry in collectives
        if entry["from_placement"] == "Shard" and entry["src_op_id"] is not None
        and len(entry["dpu_ids"]) > 1
    ]
    checks.append({
        "item": "分片聚合边数", "expected": 3, "actual": len(gathers),
    })
    transfers = [
        Transfer("HOST", "CPU", hidden_per_tq, ("host",)),
        Transfer("CPU", "PIM", token_per_tq, ("pim_dev", 0, "download")),
        Transfer("PIM", "PIM", hidden_per_tq, ("pim_same", 0)),
        Transfer("PIM", "PIM", hidden_per_tq // 2, ("pim_same", 0)),
    ]
    for index, entry in enumerate(gathers):
        full = hidden_per_tq * PREFILL_TOKENS
        checks.append({
            "item": f"聚合边 {index} 的字节与布局",
            "expected": [full, PREFILL_TOKENS, [0, 1], [0, 1], [0, 1]],
            "actual": [entry["nbytes"], entry["seq_len"],
                       entry["dpu_ids"], entry["src_dpu_ids"],
                       entry["dst_dpu_ids"]],
        })
        checks.append({
            "item": f"聚合边 {index} 的上传/下载分摊",
            "expected": [[full // 2, full // 2], [full, full]],
            "actual": [entry["src_bytes"], entry["dst_bytes"]],
        })
        per_tq_upload = [size // entry["seq_len"]
                         for size in entry["src_bytes"]]
        per_tq_download = [size // entry["seq_len"]
                           for size in entry["dst_bytes"]]
        for bytes_per_tq in per_tq_upload:
            transfers.append(Transfer(
                "PIM", "CPU", bytes_per_tq, ("pim_dev", 0, "upload")))
        for bytes_per_tq in per_tq_download:
            transfers.append(Transfer(
                "CPU", "PIM", bytes_per_tq, ("pim_dev", 0, "download")))
    # 展开出的跨 DPU 依赖：归一化广播、拼接下行、两次全归约与出入口。
    transfers.extend([
        Transfer("PIM", "CPU", hidden_per_tq, ("pim_dev", 0, "upload")),
        Transfer("PIM", "CPU", hidden_per_tq, ("pim_dev", 0, "upload")),
        Transfer("CPU", "PIM", hidden_per_tq, ("pim_dev", 0, "download")),
        Transfer("PIM", "PIM", hidden_per_tq, ("pim_same", 0)),
        Transfer("PIM", "CPU", hidden_per_tq, ("pim_dev", 0, "upload")),
        Transfer("PIM", "CPU", hidden_per_tq, ("pim_dev", 0, "upload")),
        Transfer("CPU", "PIM", hidden_per_tq, ("pim_dev", 0, "download")),
        Transfer("PIM", "CPU", hidden_per_tq, ("pim_dev", 0, "upload")),
        Transfer("CPU", "HOST", hidden_per_tq, ("host",)),
    ])
    return transfers, checks


def _expected_ledger(
    case: SmallCase, artifacts: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    transfers, checks = _expected_transfers(case, artifacts)
    anchor = AnchorModel(_RawProfile(artifacts["profile"]))
    forward_tqs = [PREFILL_TOKENS] + [1] * (OUTPUT_TOKENS - 1)
    total_bytes = 0
    link_bytes: dict[str, int] = {}
    link_busy: dict[str, float] = {}
    port_up: dict[str, int] = {}
    port_down: dict[str, int] = {}
    port_busy: dict[str, float] = {}

    def link_label(route: tuple[Any, ...]) -> str:
        if route[0] == "host":
            return "LINK:('HOST',):(0, 0)"
        if route[0] == "pim_dev":
            return f"PIM_EXTERNAL:0:{route[1]}"
        if route[0] == "pim_same":
            return f"PIM_EXTERNAL:0:{route[1]}"
        low, high = sorted((route[1], route[2]))
        return f"PIM_EXTERNAL_PAIR:0:{low}:0:{high}"

    for tq in forward_tqs:
        for transfer in transfers:
            nbytes = transfer.bytes_per_tq * tq
            if nbytes <= 0:
                continue
            latency = anchor.latency(
                transfer.src_domain, transfer.dst_domain, nbytes)
            total_bytes += nbytes
            label = link_label(transfer.route)
            link_bytes[label] = link_bytes.get(label, 0) + nbytes
            link_busy[label] = link_busy.get(label, 0.0) + latency
            route = transfer.route
            if route[0] == "host":
                continue
            if route[0] == "pim_dev":
                device, direction = route[1], route[2]
                port = f"PIM_EXTERNAL:0:{device}"
                if direction == "upload":
                    port_up[port] = port_up.get(port, 0) + nbytes
                else:
                    port_down[port] = port_down.get(port, 0) + nbytes
                port_busy[port] = port_busy.get(port, 0.0) + latency
            elif route[0] == "pim_same":
                port = f"PIM_EXTERNAL:0:{route[1]}"
                port_up[port] = port_up.get(port, 0) + nbytes
                port_down[port] = port_down.get(port, 0) + nbytes
                port_busy[port] = port_busy.get(port, 0.0) + latency
            else:
                src_port = f"PIM_EXTERNAL:0:{route[1]}"
                dst_port = f"PIM_EXTERNAL:0:{route[2]}"
                port_up[src_port] = port_up.get(src_port, 0) + nbytes
                port_down[dst_port] = port_down.get(dst_port, 0) + nbytes
                port_busy[src_port] = port_busy.get(src_port, 0.0) + latency
                port_busy[dst_port] = port_busy.get(dst_port, 0.0) + latency

    expected = {
        "total_bytes": total_bytes,
        "links": {
            label: {"bytes": link_bytes[label],
                    "busy_time_s": link_busy[label]}
            for label in link_bytes
        },
        "ports": {
            port: {
                "upload_bytes": port_up.get(port, 0),
                "download_bytes": port_down.get(port, 0),
                "busy_time_s": port_busy[port],
            }
            for port in port_busy
        },
        "skipped_downloads": 0,
    }
    return expected, checks


class _RawProfile:
    """画像的轻量只读视图：只取链路定义与中转开销，不触发整表校验。"""

    def __init__(self, raw: dict[str, Any]) -> None:
        from contracts.hardware_profile import LinkSpec

        self.links = tuple(
            LinkSpec(
                name=link["name"],
                src_domain=link["src_domain"],
                dst_domain=link["dst_domain"],
                bandwidth_gbps=float(link["bandwidth_gbps"]),
                latency_base_ns=float(link["latency_base_ns"]),
                is_full_duplex=bool(link.get("is_full_duplex", True)),
                intra_cluster_only=bool(link.get("intra_cluster_only", False)),
                inter_cluster_only=bool(link.get("inter_cluster_only", False)),
                bandwidth_table=(
                    tuple((float(item["size_bytes"]),
                           float(item["bandwidth_gbps"]))
                          for item in link["bandwidth_table"])
                    if link.get("bandwidth_table") else None
                ),
            )
            for link in raw["links"]
        )
        self.host_relay_overhead_ns = float(raw["host_relay_overhead_ns"])


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-12)


def _reconcile(case: SmallCase, artifacts: dict[str, Any]) -> list[dict[str, Any]]:
    expected, checks = _expected_ledger(case, artifacts)
    ledger = artifacts["ledger"]
    rows: list[dict[str, Any]] = []

    def add(item: str, want: Any, got: Any) -> None:
        if isinstance(want, float):
            ok = (isinstance(got, (int, float))
                  and not isinstance(got, bool) and _close(want, got))
        else:
            ok = want == got
        rows.append({
            "case": case.label, "item": item, "expected": want,
            "actual": got, "ok": ok,
        })

    for check in checks:
        add(check["item"], check["expected"], check["actual"])
    add("总字节", expected["total_bytes"], ledger["total_bytes"])
    add("skipped_downloads", expected["skipped_downloads"],
        ledger.get("skipped_downloads"))

    actual_links = ledger.get("links", {})
    add("链路键集合", sorted(expected["links"]), sorted(actual_links))
    for label, want in expected["links"].items():
        got = actual_links.get(label)
        if got is None:
            add(f"链路 {label} 字节", want["bytes"], None)
            add(f"链路 {label} 忙碌(s)", want["busy_time_s"], None)
            continue
        add(f"链路 {label} 字节", want["bytes"], got["bytes"])
        add(f"链路 {label} 忙碌(s)", want["busy_time_s"],
            got["busy_time_s"])

    actual_ports = ledger.get("ports", {})
    add("端口键集合", sorted(expected["ports"]), sorted(actual_ports))
    for port, want in expected["ports"].items():
        got = actual_ports.get(port)
        if got is None:
            add(f"端口 {port} 上传字节", want["upload_bytes"], None)
            add(f"端口 {port} 下载字节", want["download_bytes"], None)
            add(f"端口 {port} 忙碌(s)", want["busy_time_s"], None)
            continue
        add(f"端口 {port} 上传字节", want["upload_bytes"],
            got["upload_bytes"])
        add(f"端口 {port} 下载字节", want["download_bytes"],
            got["download_bytes"])
        add(f"端口 {port} 忙碌(s)", want["busy_time_s"], got["busy_time_s"])
    return rows


def run_small_graph(work_dir: Path | None = None) -> list[dict[str, Any]]:
    """跑三种小图并逐项对账，返回对账表；任何一项不符直接抛错。"""
    import tempfile

    if work_dir is None:
        work_dir = Path(tempfile.mkdtemp(prefix="comm-small-graph-"))
    work_dir = Path(work_dir)
    rows: list[dict[str, Any]] = []
    for case in CASES:
        root = work_dir / f"smallgraph-{case.key}"
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True)
        _write_model(root / "model", case.layers)
        _write_profile(root / "profile.json", case)
        _write_trace(root / "trace.json")
        _write_tune_config(root / "tune.yaml", case, root)
        _run_tune(case, root)
        artifacts = _load_artifacts(case, root)
        rows.extend(_reconcile(case, artifacts))
    _raise_failures(rows)
    return rows


def _raise_failures(rows: list[dict[str, Any]]) -> None:
    """任何对账项不符立即抛错并逐条列出。"""
    failures = [row for row in rows if not row["ok"]]
    if failures:
        lines = [
            f"  [{row['case']}] {row['item']}: 手推 {row['expected']!r} "
            f"!= 台账 {row['actual']!r}"
            for row in failures
        ]
        raise RuntimeError(
            "小图通信对账失败（{} 项不符）：\n{}".format(
                len(failures), "\n".join(lines)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=None)
    args = parser.parse_args()
    rows = run_small_graph(args.work_dir)
    print("| 配置 | 对账项 | 手推值 | 台账值 | 结果 |")
    print("|---|---|---|---|---|")
    for row in rows:
        print(f"| {row['case']} | {row['item']} | {row['expected']} | "
              f"{row['actual']} | {'通过' if row['ok'] else '不符'} |")
    print(f"\n三种小图共 {len(rows)} 项对账全部通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
