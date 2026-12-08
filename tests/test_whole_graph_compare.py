"""compare_whole_graph 的四组对账条目、通信全集与静默零成本判据。

整图与报告用 /tmp/wg_inspect 的现成产物（T5 保留件）；billing 与 summary
按约定格式手造，正例由报告与节点行推出，反例逐组破坏一处。
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.compare_whole_graph import compare_whole_graph

INSPECT_DIR = Path("/tmp/wg_inspect")
ARTIFACTS = (
    "tiny_tp4_placement.json",
    "tiny_tp4_whole_prefill.mlir",
    "tiny_tp4_whole_decode.mlir",
    "tiny_tp4_whole_report.json",
)


def _node_lines(text: str) -> dict:
    return {int(op): tmpl for op, tmpl in re.findall(
        r"pim\.node @op(\d+) = @(\w+)", text)}


def _collectives(text: str) -> list:
    return [(t, int(n)) for t, n in re.findall(
        r'pim\.collective @c\d+ \{type = "(\w+)", nbytes = (\d+)', text)]


def _phase_files(run_dir: Path) -> dict:
    sidecar = json.loads(
        (run_dir / "artifacts" / "tiny_tp4_placement.json").read_text())
    return {phase: Path(sidecar["whole_graph"][f"{phase}_path"]).read_text()
            for phase in ("prefill", "decode")}


@pytest.fixture()
def run_dir(tmp_path) -> Path:
    """搭 run_dir：拷现成整图产物，手造一致的 billing 与 summary。"""
    if not all((INSPECT_DIR / name).is_file() for name in ARTIFACTS):
        pytest.skip(f"/tmp/wg_inspect 产物不齐（{ARTIFACTS}），先跑整图导出")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir(parents=True)
    for name in ARTIFACTS:
        shutil.copy(INSPECT_DIR / name, artifacts / name)
    sidecar = json.loads((artifacts / "tiny_tp4_placement.json").read_text())
    for key in ("prefill_path", "decode_path", "report_path"):
        sidecar["whole_graph"][key] = str(artifacts / Path(
            sidecar["whole_graph"][key]).name)
    (artifacts / "tiny_tp4_placement.json").write_text(
        json.dumps(sidecar, indent=2))
    report = json.loads((artifacts / "tiny_tp4_whole_report.json").read_text())
    texts = {phase: Path(sidecar["whole_graph"][f"{phase}_path"]).read_text()
             for phase in ("prefill", "decode")}
    entries = []
    # prefill：每个节点一条，static 值取报告模板成本（包络全额的正例）。
    for op, tmpl in _node_lines(texts["prefill"]).items():
        entry = report["prefill"][tmpl]
        entries.append({"phase": "prefill", "op_id": op, "group_width": 32,
                        "static_bytes": entry["bytes"],
                        "static_flops": entry["flops"]})
    # decode：两请求各 3 步，每步合并成宽 2 的组 → 每算子行数合计 6。
    for op, tmpl in _node_lines(texts["decode"]).items():
        entry = report["decode"][tmpl]
        for step in range(3):
            item = {"phase": "decode", "op_id": op, "group_width": 2,
                    "static_bytes": entry["bytes"],
                    "static_flops": entry["flops"]}
            if op == 3 and step == 2:
                # 块阶梯：kv-slot-tokens=4，17 token 历史 → ceil = 5 块。
                item.update(hist_tokens=17, blocks=5)
            entries.append(item)
    # 通信：按整图文件里的 collective 全集记账；decode 每合并组一条
    # （两请求各 3 步、B=2 → 3 组），prefill 每前向一条。
    for phase in ("prefill", "decode"):
        for comm_type, nbytes in _collectives(texts[phase]):
            for _ in range(1 if phase == "prefill" else 3):
                entries.append({"phase": phase, "comm": {
                    "type": comm_type, "nbytes": nbytes}})
    results = tmp_path / "results_whole"
    results.mkdir()
    (results / "whole_graph_billing.json").write_text(json.dumps(
        {"version": 1, "entries": entries}, indent=2))
    (results / "summary.json").write_text(json.dumps({
        "decode_steps_per_request": {"r0": 3, "r1": 3},
        "total_time_s": 1.0,
    }))
    return tmp_path


def _rewrite_billing(run_dir: Path, mutate) -> None:
    path = run_dir / "results_whole" / "whole_graph_billing.json"
    billing = json.loads(path.read_text())
    mutate(billing)
    path.write_text(json.dumps(billing, indent=2))


def test_all_groups_pass(run_dir) -> None:
    """四组条目与通信全集全部一致：报告 ok，无失配条目。"""
    report = compare_whole_graph(run_dir)
    assert report["ok"] is True, report
    for group in ("prefill_envelope", "decode_block_ladder", "group_width",
                  "conservation", "communication"):
        assert report[group]["ok"] is True, report[group]


def test_prefill_envelope_mismatch(run_dir) -> None:
    def mutate(billing):
        first = next(e for e in billing["entries"] if e["phase"] == "prefill")
        first["static_bytes"] += 1.0
    _rewrite_billing(run_dir, mutate)
    report = compare_whole_graph(run_dir)
    assert report["ok"] is False
    assert report["prefill_envelope"]["ok"] is False
    assert report["prefill_envelope"]["mismatches"]


def test_decode_block_ladder_mismatch(run_dir) -> None:
    def mutate(billing):
        entry = next(e for e in billing["entries"] if "blocks" in e)
        entry["blocks"] = 3  # ceil(17/4) 应为 5
    _rewrite_billing(run_dir, mutate)
    report = compare_whole_graph(run_dir)
    assert report["decode_block_ladder"]["ok"] is False


def test_group_width_mismatch(run_dir) -> None:
    def mutate(billing):
        entry = next(e for e in billing["entries"]
                     if e["phase"] == "decode" and "comm" not in e)
        entry["group_width"] = 1  # 合计变成 5，与请求行数 6 对不上
    _rewrite_billing(run_dir, mutate)
    report = compare_whole_graph(run_dir)
    assert report["group_width"]["ok"] is False


def test_conservation_mismatch(run_dir) -> None:
    def mutate(billing):
        entry = next(e for e in billing["entries"] if e["phase"] == "decode"
                     and "comm" not in e and "blocks" not in e)
        entry["static_flops"] += 1.0
    _rewrite_billing(run_dir, mutate)
    report = compare_whole_graph(run_dir)
    assert report["conservation"]["ok"] is False


def test_silent_zero_cost_flagged(run_dir) -> None:
    def mutate(billing):
        del billing["entries"][:]  # 没有任何计费条目也算静默
    _rewrite_billing(run_dir, mutate)
    report = compare_whole_graph(run_dir)
    assert report["ok"] is False
    # 报告里直接改出一个 0/0 模板同样要被点名。
    report_path = run_dir / "artifacts" / "tiny_tp4_whole_report.json"
    whole_report = json.loads(report_path.read_text())
    name = next(iter(whole_report["decode"]))
    whole_report["decode"][name].update(flops=0.0, bytes=0.0)
    report_path.write_text(json.dumps(whole_report, indent=2))
    report2 = compare_whole_graph(run_dir)
    silent = report2["conservation"]["silent_zero_cost"]
    assert any(item["template"] == name for item in silent), silent


def test_communication_missing_all_reduce(run_dir) -> None:
    def mutate(billing):
        billing["entries"] = [
            e for e in billing["entries"]
            if "comm" not in e or e["comm"]["type"] != "all_reduce"]
    _rewrite_billing(run_dir, mutate)
    report = compare_whole_graph(run_dir)
    assert report["communication"]["ok"] is False
    missing = {item["type"] for item in report["communication"]["mismatches"]}
    assert "all_reduce" in missing


# ---------- T6：MoE 对账（自包含合成夹具，不依赖 /tmp 保留件） ----------

_MOE_DECODE = """// pim.whole-graph version 1
pim.graph attributes {pim.phase = "decode", pim.kv-slot-tokens = 4, \
pim.group-width-max = 2, pim.moe-num-experts = 2, pim.moe-top-k = 1} {
  pim.node @op1 = @aaaaaaaa {layer = 0, dpu = 0, op_type = "GEMM", \
expert_id = 0, shapes = "1x8,8x8 -> 1x8"}
  pim.node @op3 = @aaaaaaaa {layer = 0, dpu = 1, op_type = "GEMM", \
expert_id = 1, shapes = "1x8,8x8 -> 1x8"}
  pim.node @op2 = @- {layer = 0, dpu = -1, op_type = "MOE_DISPATCH", \
shapes = "1x8 -> 1x8"}
  pim.edge @op1:0 -> @op2:0
  pim.collective @c0 {type = "all_to_all", nbytes = 8, dpus = [0, 1], \
after = @op2, expert_id = 0}
  pim.collective @c1 {type = "all_to_all", nbytes = 8, dpus = [0, 1], \
after = @op2, expert_id = 1}
  pim.collective @c2 {type = "all_reduce", nbytes = 16, dpus = [0, 1], \
after = layer0}
}
"""

_MOE_PREFILL = """// pim.whole-graph version 1
pim.graph attributes {pim.phase = "prefill", pim.kv-slot-tokens = 4, \
pim.group-width-max = 2, pim.moe-num-experts = 2, pim.moe-top-k = 1} {
  pim.node @op1 = @aaaaaaaa {layer = 0, dpu = 0, op_type = "GEMM", \
expert_id = 0, shapes = "4x8,8x8 -> 4x8"}
  pim.node @op3 = @aaaaaaaa {layer = 0, dpu = 1, op_type = "GEMM", \
expert_id = 1, shapes = "4x8,8x8 -> 4x8"}
  pim.node @op2 = @- {layer = 0, dpu = -1, op_type = "MOE_DISPATCH", \
shapes = "4x8 -> 4x8"}
  pim.edge @op1:0 -> @op2:0
  pim.collective @c0 {type = "all_to_all", nbytes = 32, dpus = [0, 1], \
after = @op2, expert_id = 0}
  pim.collective @c1 {type = "all_to_all", nbytes = 32, dpus = [0, 1], \
after = @op2, expert_id = 1}
  pim.collective @c2 {type = "all_reduce", nbytes = 64, dpus = [0, 1], \
after = layer0}
}
"""

_MOE_REPORT = {
    "version": 1,
    "prefill": {"aaaaaaaa": {"op_type": "GEMM", "flops": 4.0,
                             "bytes": 40.0, "fixed_bytes": 8.0,
                             "instances": 2}},
    "decode": {"aaaaaaaa": {"op_type": "GEMM", "flops": 2.0,
                            "bytes": 20.0, "fixed_bytes": 4.0,
                            "instances": 2}},
}


@pytest.fixture()
def moe_run_dir(tmp_path) -> Path:
    """合成 MoE run_dir：2 专家 top-1、B=2、两请求各 2 步 decode。

    行宽 t*h*2：decode 1x8（归约 16B）、prefill 4x8（归约 64B）；逐专家
    通信字节 = 行宽×share(0.5)。dispatch 静态成本 = D*(10*E*t + 归约字节)。
    """
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "moe_tp2_placement.json").write_text(json.dumps({
        "whole_graph": {
            "prefill_path": str(artifacts / "moe_prefill.mlir"),
            "decode_path": str(artifacts / "moe_decode.mlir"),
            "report_path": str(artifacts / "moe_report.json"),
        }}))
    (artifacts / "moe_prefill.mlir").write_text(_MOE_PREFILL)
    (artifacts / "moe_decode.mlir").write_text(_MOE_DECODE)
    (artifacts / "moe_report.json").write_text(json.dumps(_MOE_REPORT))

    entries = []
    # prefill：一组（1 请求 T=2）：k_e=share*m=2、hit=share=0.5；dispatch
    # 静态 2*(10*2*4+64)=288。
    for op_id, expert in ((1, 0), (3, 1)):
        entries.append({"phase": "prefill", "op_id": op_id,
                        "group_width": 2, "member_count": 1,
                        "static_bytes": 40.0, "static_flops": 4.0,
                        "expert_id": expert, "k_e": 2.0, "hit": 0.5})
    entries.append({"phase": "prefill", "op_id": 2, "group_width": 2,
                    "member_count": 1, "static_bytes": 288.0,
                    "static_flops": 0.0})
    # decode：两步各合并成宽 2 的组：k_e=0.5*2=1、hit=1-0.5^2=0.75；
    # dispatch 静态 2*(10*2*1+16)=72。
    for _step in range(2):
        for op_id, expert in ((1, 0), (3, 1)):
            entries.append({"phase": "decode", "op_id": op_id,
                            "group_width": 2, "member_count": 2,
                            "static_bytes": 20.0, "static_flops": 2.0,
                            "expert_id": expert, "k_e": 1.0, "hit": 0.75})
        entries.append({"phase": "decode", "op_id": 2, "group_width": 2,
                        "member_count": 2, "static_bytes": 72.0,
                        "static_flops": 0.0})
    # 通信：decode 每组一条（两组合计 2 条/collective）、prefill 一组一条。
    for phase, a2a, reduce_bytes in (("prefill", 32, 64), ("decode", 8, 16)):
        groups = 1 if phase == "prefill" else 2
        for _ in range(groups):
            for expert in (0, 1):
                entries.append({"phase": phase, "comm": {
                    "type": "all_to_all", "nbytes": a2a,
                    "expert_id": expert}})
            entries.append({"phase": phase, "comm": {
                "type": "all_reduce", "nbytes": reduce_bytes}})
    results = tmp_path / "results_whole"
    results.mkdir()
    (results / "whole_graph_billing.json").write_text(json.dumps(
        {"version": 1, "entries": entries}, indent=2))
    (results / "summary.json").write_text(json.dumps({
        "decode_steps_per_request": {"r0": 2, "r1": 2},
        "total_time_s": 1.0,
    }))
    return tmp_path


def test_moe_billing_all_groups_pass(moe_run_dir) -> None:
    """正例：MoE 对账六组全过（含 moe_billing 的新条目）。"""
    report = compare_whole_graph(moe_run_dir)
    assert report["ok"] is True, report
    assert report["moe_billing"]["ok"] is True, report["moe_billing"]
    assert report["moe_billing"]["checked"] == 9   # 4 prefill + 5 decode


def test_moe_billing_k_e_mismatch(moe_run_dir) -> None:
    """反例：decode 专家 k_e 改错 → 逐条公式与 Σ 恒等都失配。"""
    def mutate(billing):
        entry = next(e for e in billing["entries"]
                     if e.get("phase") == "decode" and "k_e" in e)
        entry["k_e"] = 2.0    # 应为 share*组宽 = 1.0
    _rewrite_billing(moe_run_dir, mutate)
    report = compare_whole_graph(moe_run_dir)
    assert report["moe_billing"]["ok"] is False
    assert report["moe_billing"]["mismatches"]


def test_moe_expert_comm_coverage(moe_run_dir) -> None:
    """反例：billing 丢专家通信的 expert_id → 专家覆盖核对失配。"""
    def mutate(billing):
        entry = next(e for e in billing["entries"]
                     if "comm" in e and "expert_id" in e["comm"])
        del entry["comm"]["expert_id"]
    _rewrite_billing(moe_run_dir, mutate)
    report = compare_whole_graph(moe_run_dir)
    assert report["communication"]["ok"] is False


def test_prefill_grouped_entries_judged_by_member_sum(moe_run_dir) -> None:
    """合并组激活后 prefill 可合并算子按组记账：判据看 Σmember_count。

    同长请求合并成组时，组条目数少于请求数（块循环算子仍逐请求），
    逐条计数一致性会误报；组条目按 member_count 求和后各算子仍应相等。
    """
    def merge_op1_prefill(billing):
        # 第 2 个 prefill 前向：op1 两条合并成组（member_count=2），op3 与
        # dispatch 仍逐条两条——两类算子条数不同、Σmember_count 相同。
        prefill_kernel = [e for e in billing["entries"]
                          if e.get("phase") == "prefill" and "comm" not in e]
        billing["entries"] = [e for e in billing["entries"]
                              if e not in prefill_kernel]
        grouped = []
        for entry in prefill_kernel:
            if entry["op_id"] == 1:
                grouped.append({**entry, "member_count": 2, "hit": 0.75})
            else:
                grouped.extend([{**entry}, {**entry}])
        billing["entries"] = grouped + billing["entries"]
    _rewrite_billing(moe_run_dir, merge_op1_prefill)
    report = compare_whole_graph(moe_run_dir)
    assert report["prefill_envelope"]["ok"] is True, report["prefill_envelope"]
    assert report["ok"] is True, report
