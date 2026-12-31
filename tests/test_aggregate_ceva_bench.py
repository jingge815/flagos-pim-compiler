"""aggregate_ceva_bench 的聚合契约（round06 问题6）。

聚合目录集合必须由落盘产物身份（best.json 存在）驱动，不得维护第二份
硬编码名单——strategy-pp2/8/16/32 等拆分目录曾整体漏出汇总；聚合时逐点
校验 sim_key/summary/manifest 并把负载身份（run_manifest inputs 摘要）
内嵌进汇总，报告数字可独立审计。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from scripts.aggregate_ceva_bench import main as aggregate_main
from scripts.aggregate_ceva_bench import sweep_row_evidence_problems
from scripts.aggregate_ceva_bench import write_roofline_input


def _tune_dir(root: Path, name: str, *, sim_key="k1", with_summary=True,
              with_manifest=True):
    out = root / name
    sim = out / "sim" / sim_key / "attempt-a1" / "results"
    sim.mkdir(parents=True)
    out.joinpath("best.json").write_text(json.dumps({
        "status": "success", "score": 1.0, "candidate_id": "c1",
        "sim_key": sim_key,
        "metrics": {"total_time_s": 10.0,
                    "throughput_tokens_per_s": 30.0}}))
    if with_summary:
        sim.joinpath("summary.json").write_text(json.dumps({
            "total_time_s": 10.0, "throughput_tokens_per_s": 30.0,
            "average_mean_tpot_s": 0.5, "average_ttft_s": 1.0,
            "throughput_output_tokens_per_s": 5.0,
            "pipeline_utilization": 0.5, "communication_time_s": 1.0,
            "memory_service_time_s": 1.0,
            "pim_capacity_max_resident_bytes": 1_000_000_000,
            "result_maturity": "model_prediction"}))
        sim.joinpath("batch_metrics.json").write_text(
            json.dumps({"group_size": 1, "group_count": 1,
                        "groups": [{"decode_tokens": 9}]}))
    if with_manifest:
        sim.joinpath("run_manifest.json").write_text(json.dumps({
            "schema_version": "2",
            "inputs": {"request_trace": {"path": "t.json",
                                         "sha256": "ab" * 32}}}))
    for extra in ("communication_metrics.json", "memory_metrics.json",
                  "pim_capacity_metrics.json"):
        sim.joinpath(extra).write_text("{}")


def test_strategy_split_dirs_aggregated_with_identity(tmp_path, capsys):
    root = tmp_path / "ceva-bench"
    for name in ("baseline", "strategy-pp2", "strategy-pp8"):
        _tune_dir(root, name, sim_key=f"key-{name}")
    out = root / "aggregate.json"
    code = aggregate_main(["--root", str(root), "--out", str(out)])
    assert code == 0
    aggregate = json.loads(out.read_text())
    # 目录集合由 best.json 存在性派生：拆分策略目录不再漏出汇总。
    assert {"baseline", "strategy-pp2", "strategy-pp8"} <= set(aggregate)
    pp8 = aggregate["strategy-pp8"]["best"]
    assert pp8["metrics"]["throughput_tokens_per_s"] == 30.0
    # 逐点负载身份内嵌：报告数字可对到 manifest 的 trace 摘要。
    assert pp8["manifest_inputs"]["request_trace"]["sha256"] == "ab" * 32


def test_missing_evidence_flagged_not_silent(tmp_path):
    root = tmp_path / "ceva-bench"
    _tune_dir(root, "strategy-pp32", with_summary=False)
    out = root / "aggregate.json"
    aggregate_main(["--root", str(root), "--out", str(out)])
    aggregate = json.loads(out.read_text())
    problems = aggregate["strategy-pp32"]["best"]["validation"]
    assert any("summary" in problem for problem in problems)


def test_best_without_sim_key_flagged(tmp_path):
    root = tmp_path / "ceva-bench"
    _tune_dir(root, "single", sim_key="")
    out = root / "aggregate.json"
    aggregate_main(["--root", str(root), "--out", str(out)])
    aggregate = json.loads(out.read_text())
    assert any("sim_key" in problem
               for problem in aggregate["single"]["best"]["validation"])


def _sweep_dir(root: Path, name: str, rows: list[dict], *, manifest=True):
    """摆一条扫描泳道：sweep.jsonl 逐点，每个成功点各带独立 sim 结果
    （summary/manifest），与真实 tune_sweep 落盘布局同构。"""
    out = root / name
    out.mkdir(parents=True)
    out.joinpath("sweep.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows))
    for row in rows:
        sim_key = row.get("sim_key")
        if not sim_key or row.get("status") != "success":
            continue
        sim = out / "sim" / sim_key / "attempt-a1" / "results"
        sim.mkdir(parents=True, exist_ok=True)
        sim.joinpath("summary.json").write_text(json.dumps({
            "throughput_tokens_per_s":
                row["metrics"]["throughput_tokens_per_s"],
            "total_time_s": 10.0,
            "average_mean_tpot_s": 0.5, "average_ttft_s": 1.0,
            "throughput_output_tokens_per_s": 5.0,
            "pipeline_utilization": 0.5, "communication_time_s": 1.0,
            "memory_service_time_s": 1.0,
            "pim_capacity_max_resident_bytes": 1_000_000_000,
            "result_maturity": "model_prediction"}))
        sim.joinpath("batch_metrics.json").write_text(
            json.dumps({"group_size": 1, "group_count": 1,
                        "groups": [{"decode_tokens": 9}]}))
        if manifest:
            sim.joinpath("run_manifest.json").write_text(json.dumps({
                "schema_version": "2",
                "inputs": {
                    "model_ir": {"path": "m.ir", "sha256": "ee" * 32},
                    "placement_sidecar": {"path": "p.json",
                                          "sha256": "dd" * 32},
                    "request_trace": {"path": "t.json",
                                      "sha256": "cd" * 32}}}))
        for extra in ("communication_metrics.json", "memory_metrics.json",
                      "pim_capacity_metrics.json"):
            sim.joinpath(extra).write_text("{}")


def test_roofline_input_generated_from_bandwidth_lanes(tmp_path, capsys):
    """round11 问题4：反推互证输入由聚合入口从拆分泳道派生。

    旧流程的 bandwidth_merged.jsonl 是仓外手工合并且被 .gitignore 排除，
    新鲜检出无法按报告命令复现互证；聚合器现在从 sweep-bandwidth* 泳道
    生成带 sim_key 与 summary/manifest 摘要的 jsonl，非带宽泳道不混入。
    """
    root = tmp_path / "ceva-bench"
    _sweep_dir(root, "sweep-bandwidth-a", [
        {"values": {"cycle_costs": {"LOADN_PER_BYTE": 0.03125}},
         "status": "success", "sim_key": "sk-a1",
         "metrics": {"throughput_tokens_per_s": 17.5}},
        {"values": {"cycle_costs": {"LOADN_PER_BYTE": 0.01307}},
         "status": "success", "sim_key": "sk-a2",
         "metrics": {"throughput_tokens_per_s": 24.3}},
    ])
    _sweep_dir(root, "sweep-bandwidth-b", [
        {"values": {"cycle_costs": {"LOADN_PER_BYTE": 0.0026}},
         "status": "success", "sim_key": "sk-b1",
         "metrics": {"throughput_tokens_per_s": 32.0}},
        {"values": {"cycle_costs": {}}, "status": "failed"},
    ])
    # 非带宽泳道（时钟/DDR）不进入互证输入。
    _sweep_dir(root, "sweep-clock-750", [
        {"values": {}, "status": "success", "sim_key": "ck",
         "metrics": {"throughput_tokens_per_s": 99.0}}])
    out = root / "aggregate.json"
    assert aggregate_main(["--root", str(root), "--out", str(out)]) == 0
    sweep_input = root / "roofline_sweep_input.jsonl"
    rows = [json.loads(line) for line in
            sweep_input.read_text().splitlines() if line.strip()]
    assert [r["metrics"]["throughput_tokens_per_s"] for r in rows] == \
        [17.5, 24.3, 32.0]
    # 逐点可审计：sim_key + manifest 摘要随行携带，失败点不进互证输入。
    assert all(row.get("sim_key") for row in rows)
    assert rows[0]["manifest_inputs"]["request_trace"]["sha256"] == "cd" * 32
    assert all(row["status"] == "success" for row in rows)


def test_roofline_input_drops_evidence_less_success_points(tmp_path, capsys):
    """round12 问题3：success 但缺证据的点不得被包装成互证输入。

    无 sim_key、sim 结果目录缺失（summary/manifest 均不可定位）、缺
    run_manifest 三类成功点都被聚合出口剔除并告警；证据齐全点的身份与
    实际落盘文件逐项一致（manifest 摘要等于落盘 run_manifest 记录的
    trace 摘要，后者又等于真实 trace 文件的内容摘要）。
    """
    import hashlib
    root = tmp_path / "ceva-bench"
    lane = root / "sweep-bandwidth"
    lane.mkdir(parents=True)
    trace = tmp_path / "trace.json"
    trace.write_text('{"requests": []}')
    trace_sha = hashlib.sha256(trace.read_bytes()).hexdigest()
    ok_sim = lane / "sim" / "ok1" / "attempt-a1" / "results"
    ok_sim.mkdir(parents=True)
    ok_sim.joinpath("summary.json").write_text(json.dumps({
        "throughput_tokens_per_s": 17.5, "total_time_s": 10.0,
        "average_mean_tpot_s": 0.5, "average_ttft_s": 1.0,
        "throughput_output_tokens_per_s": 5.0,
        "pipeline_utilization": 0.5, "communication_time_s": 1.0,
        "memory_service_time_s": 1.0,
        "pim_capacity_max_resident_bytes": 1_000_000_000,
        "result_maturity": "model_prediction"}))
    ok_sim.joinpath("batch_metrics.json").write_text(
        json.dumps({"group_size": 1, "group_count": 1,
                    "groups": [{"decode_tokens": 9}]}))
    ok_sim.joinpath("run_manifest.json").write_text(json.dumps({
        "schema_version": "2",
        "inputs": {
            "model_ir": {"path": "m.ir", "sha256": "ee" * 32},
            "placement_sidecar": {"path": "p.json", "sha256": "dd" * 32},
            "request_trace": {"path": str(trace), "sha256": trace_sha}}}))
    no_manifest_sim = lane / "sim" / "nm1" / "attempt-a1" / "results"
    no_manifest_sim.mkdir(parents=True)
    no_manifest_sim.joinpath("summary.json").write_text(json.dumps({
        "throughput_tokens_per_s": 42.0, "total_time_s": 9.0,
        "average_mean_tpot_s": 0.5, "average_ttft_s": 1.0,
        "throughput_output_tokens_per_s": 5.0,
        "pipeline_utilization": 0.5, "communication_time_s": 1.0,
        "memory_service_time_s": 1.0,
        "pim_capacity_max_resident_bytes": 1_000_000_000}))
    no_manifest_sim.joinpath("batch_metrics.json").write_text(
        json.dumps({"group_size": 1, "group_count": 1,
                    "groups": [{"decode_tokens": 9}]}))
    lane.joinpath("sweep.jsonl").write_text("".join(
        json.dumps(row) + "\n" for row in (
            {"values": {}, "status": "success", "sim_key": "ok1",
             "metrics": {}},
            {"values": {}, "status": "success", "sim_key": None,
             "metrics": {"throughput_tokens_per_s": 42.0}},
            {"values": {}, "status": "success", "sim_key": "gone",
             "metrics": {"throughput_tokens_per_s": 42.0,
                         "total_time_s": 9.0}},
            {"values": {}, "status": "success", "sim_key": "nm1",
             "metrics": {}},
        )))
    out = write_roofline_input(root)
    rows = [json.loads(line) for line in
            out.read_text().splitlines() if line.strip()]
    assert [row["sim_key"] for row in rows] == ["ok1"]
    assert rows[0]["manifest_inputs"]["request_trace"]["sha256"] == trace_sha
    assert "缺互证证据" in capsys.readouterr().out


def _full_identity_row(**over):
    """负载身份齐全的互证行（round13 问题2 判别基准）。

    request_trace/model_ir/placement_sidecar 是必要命名字段：请求轨迹
    判定工作负载，模型 IR 与放置侧车决定同一数字的计算与切分口径。
    """
    row = {"values": {}, "status": "success", "sim_key": "sk-id",
           "metrics": {"throughput_tokens_per_s": 24.0,
                       "total_time_s": 10.0},
           "manifest_inputs": {
               "model_ir": {"path": "m.ir", "sha256": "ab" * 32},
               "placement_sidecar": {"path": "p.json", "sha256": "cd" * 32},
               "request_trace": {"path": "t.json", "sha256": "ef" * 32}}}
    row.update(over)
    return row


def test_row_missing_only_request_trace_flagged():
    """round13 问题2：其他输入都在、唯独缺 request_trace 的部分清单。

    请求轨迹是判定工作负载的必要身份——只查「manifest_inputs 非空且
    现有键合法」会把无负载身份的吞吐数字包装成可互证点。
    """
    row = _full_identity_row()
    del row["manifest_inputs"]["request_trace"]
    problems = sweep_row_evidence_problems(row)
    assert any("request_trace" in problem for problem in problems)


def test_row_bad_digest_shape_or_nonfinite_metric_flagged():
    # 摘要形态非法（非 64 位十六进制）与非有限吞吐同样不可互证。
    row = _full_identity_row()
    row["manifest_inputs"]["request_trace"]["sha256"] = "zz"
    assert any("摘要" in p for p in sweep_row_evidence_problems(row))
    row = _full_identity_row()
    row["metrics"]["throughput_tokens_per_s"] = float("inf")
    assert any("有限" in p for p in sweep_row_evidence_problems(row))


def test_roofline_input_drops_partial_manifest_row(tmp_path, capsys):
    """聚合端：缺 request_trace 的成功点剔除并告警，齐全点保留。"""
    root = tmp_path / "ceva-bench"
    lane = root / "sweep-bandwidth"
    lane.mkdir(parents=True)
    for key in ("pt", "ok"):
        sim = lane / "sim" / key / "attempt-a1" / "results"
        sim.mkdir(parents=True)
        sim.joinpath("summary.json").write_text(json.dumps({
            "throughput_tokens_per_s": 20.0, "total_time_s": 10.0,
            "average_mean_tpot_s": 0.5, "average_ttft_s": 1.0,
            "throughput_output_tokens_per_s": 5.0,
            "pipeline_utilization": 0.5, "communication_time_s": 1.0,
            "memory_service_time_s": 1.0,
            "pim_capacity_max_resident_bytes": 1_000_000_000}))
        sim.joinpath("batch_metrics.json").write_text(
            json.dumps({"group_size": 1, "group_count": 1,
                        "groups": [{"decode_tokens": 9}]}))
        manifest = {"schema_version": "2", "inputs": {
            "model_ir": {"path": "m.ir", "sha256": "ab" * 32},
            "placement_sidecar": {"path": "p.json", "sha256": "cd" * 32}}}
        if key == "ok":
            manifest["inputs"]["request_trace"] = {
                "path": "t.json", "sha256": "ef" * 32}
        sim.joinpath("run_manifest.json").write_text(json.dumps(manifest))
    partial = _full_identity_row()
    del partial["manifest_inputs"]["request_trace"]
    lane.joinpath("sweep.jsonl").write_text("".join(
        json.dumps(row) + "\n" for row in (
            partial, _full_identity_row(sim_key="ok"),
            _full_identity_row(sim_key="pt"))))
    rows = [json.loads(line) for line in
            write_roofline_input(root).read_text().splitlines() if line.strip()]
    assert [row["sim_key"] for row in rows] == ["ok"]
    assert "缺互证证据" in capsys.readouterr().out


def _multi_attempt_lane(root: Path, *, declared: bool):
    """同一 sim_key 两个 attempt：名称序 attempt-a 在前，发布序在后。

    attempt-a 是较早的另一次结果（10 tok/s、100 s），attempt-z 是本次
    成功记录实际选中的结果（30 tok/s、40 s）——按名称排序取首个就会
    错绑（round13 问题3 探针几何）。
    """
    lane = root / "sweep-bandwidth"
    lane.mkdir(parents=True)
    for name, throughput, total in (("attempt-a", 10.0, 100.0),
                                    ("attempt-z", 30.0, 40.0)):
        sim = lane / "sim" / "mk" / name / "results"
        sim.mkdir(parents=True)
        sim.joinpath("summary.json").write_text(json.dumps({
            "throughput_tokens_per_s": throughput, "total_time_s": total,
            "average_mean_tpot_s": 0.5, "average_ttft_s": 1.0,
            "throughput_output_tokens_per_s": 5.0,
            "pipeline_utilization": 0.5, "communication_time_s": 1.0,
            "memory_service_time_s": 1.0,
            "pim_capacity_max_resident_bytes": 1_000_000_000,
            "result_maturity": "model_prediction"}))
        sim.joinpath("batch_metrics.json").write_text(
            json.dumps({"group_size": 1, "group_count": 1,
                        "groups": [{"decode_tokens": 9}]}))
        sim.joinpath("run_manifest.json").write_text(json.dumps({
            "schema_version": "2",
            "inputs": {
                "model_ir": {"path": "m.ir", "sha256": "ee" * 32},
                "placement_sidecar": {"path": "p.json",
                                      "sha256": "dd" * 32},
                "request_trace": {"path": "t.json",
                                  "sha256": "ef" * 32}}}))
    row = {"values": {}, "status": "success", "sim_key": "mk",
           "metrics": {"throughput_tokens_per_s": 30.0,
                       "total_time_s": 40.0}}
    if declared:
        row["sim_dir"] = str(lane / "sim" / "mk" / "attempt-z")
    lane.joinpath("sweep.jsonl").write_text(json.dumps(row) + "\n")
    return lane


def test_multi_attempt_uses_declared_result_identity(tmp_path):
    """声明 attempt-z（后发布）时聚合/互证取 30 tok/s、40 s。

    修复前 `_find_result_file` 按名称排序无条件返回首个 attempt-a，
    写成 10 tok/s、100 s 并错绑其轨迹摘要。
    """
    root = tmp_path / "ceva-bench"
    _multi_attempt_lane(root, declared=True)
    out = root / "aggregate.json"
    assert aggregate_main(["--root", str(root), "--out", str(out)]) == 0
    row = json.loads(out.read_text())["sweep-bandwidth"][0]
    assert row["metrics"]["throughput_tokens_per_s"] == 30.0
    assert row["metrics"]["total_time_s"] == 40.0
    assert row["sim_dir"].endswith("attempt-z")
    sweep_row = [json.loads(line) for line in
                 (root / "roofline_sweep_input.jsonl").read_text()
                 .splitlines() if line.strip()][0]
    assert sweep_row["metrics"]["throughput_tokens_per_s"] == 30.0
    assert sweep_row["metrics"]["total_time_s"] == 40.0


def test_multi_attempt_without_declaration_indeterminate(tmp_path, capsys):
    """历史记录未声明身份且多 attempt 目录：显式报不可判定。

    目录排序不是结果身份——聚合行带 result_problem（记录值保留供审计
    但不可核对）、互证输入剔除该点，不允许静默取首个 attempt 的数字。
    """
    root = tmp_path / "ceva-bench"
    _multi_attempt_lane(root, declared=False)
    out = root / "aggregate.json"
    assert aggregate_main(["--root", str(root), "--out", str(out)]) == 0
    row = json.loads(out.read_text())["sweep-bandwidth"][0]
    assert "不可判定" in row["result_problem"]
    rows = [json.loads(line) for line in
            (root / "roofline_sweep_input.jsonl").read_text()
            .splitlines() if line.strip()]
    assert rows == []
    assert "缺互证证据" in capsys.readouterr().out


def test_tune_best_multi_attempt_uses_declared_identity(tmp_path):
    """tune 聚合同款：best.json 已带 paths.sim_dir，聚合直接消费该身份。"""
    root = tmp_path / "ceva-bench"
    _multi_attempt_lane(root, declared=False)
    out_dir = root / "baseline"
    out_dir.mkdir()
    (out_dir / "best.json").write_text(json.dumps({
        "status": "success", "score": 40.0, "candidate_id": "c1",
        "sim_key": "mk",
        "metrics": {"total_time_s": 40.0,
                    "throughput_tokens_per_s": 30.0},
        "paths": {"sim_dir": str(out_dir / "sim" / "mk" / "attempt-z")}}))
    # 该 sim_key 下两个 attempt 都在，best.json 声明选中的是 attempt-z；
    # 按名称排序取首个会错取 attempt-a（10 tok/s、100 s）。
    for name in ("attempt-a", "attempt-z"):
        src = root / "sweep-bandwidth" / "sim" / "mk" / name
        dst = out_dir / "sim" / "mk" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(src.resolve())
    out = root / "aggregate.json"
    assert aggregate_main(["--root", str(root), "--out", str(out)]) == 0
    best = json.loads(out.read_text())["baseline"]["best"]
    assert best["summary"]["throughput_tokens_per_s"] == 30.0
    assert best["summary"]["total_time_s"] == 40.0
    assert best["manifest_inputs"]["request_trace"]["sha256"] == "ef" * 32


def test_tune_best_multi_attempt_without_declaration_indeterminate(tmp_path):
    root = tmp_path / "ceva-bench"
    _multi_attempt_lane(root, declared=False)
    out_dir = root / "baseline"
    out_dir.mkdir()
    (out_dir / "best.json").write_text(json.dumps({
        "status": "success", "score": 40.0, "candidate_id": "c1",
        "sim_key": "mk",
        "metrics": {"total_time_s": 40.0,
                    "throughput_tokens_per_s": 30.0}}))
    src_a = root / "sweep-bandwidth" / "sim" / "mk" / "attempt-a"
    src_z = root / "sweep-bandwidth" / "sim" / "mk" / "attempt-z"
    for src in (src_a, src_z):
        dst = out_dir / "sim" / "mk" / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(src.resolve())
    out = root / "aggregate.json"
    assert aggregate_main(["--root", str(root), "--out", str(out)]) == 0
    best = json.loads(out.read_text())["baseline"]["best"]
    assert any("不可判定" in problem
               for problem in best["validation"])
    assert "summary" not in best


def test_declared_attempt_foreign_key_rejected(tmp_path):
    """声明身份不属于该 sim_key：显式拒绝，不得落到目录内别的 attempt。"""
    root = tmp_path / "ceva-bench"
    lane = _multi_attempt_lane(root, declared=False)
    row = json.loads((lane / "sweep.jsonl").read_text())
    # 声明挂在另一个 sim_key 名下（末段 attempt 名相同）。
    row["sim_dir"] = str(lane / "sim" / "other-key" / "attempt-z")
    (lane / "sweep.jsonl").write_text(json.dumps(row) + "\n")
    out = root / "aggregate.json"
    assert aggregate_main(["--root", str(root), "--out", str(out)]) == 0
    payload = json.loads(out.read_text())["sweep-bandwidth"][0]
    assert "不属于 sim_key" in payload["result_problem"]


def test_rows_record_missing_result_files(tmp_path):
    # 聚合时逐点核对必需产物：tune 点缺分项进 validation、
    # 扫描点缺分项记进行内 missing_result_files。
    from scripts.aggregate_ceva_bench import collect_sweep, collect_tune
    root = tmp_path / "ceva-bench"
    _tune_dir(root, "baseline")
    _sweep_dir(root, "sweep-bandwidth-a", [{
        "values": {"bandwidth": 1}, "status": "success",
        "sim_key": "k1", "sim_dir": str(
            root / "sweep-bandwidth-a" / "sim" / "k1" / "attempt-a1"),
        "metrics": {"total_time_s": 10.0,
                    "throughput_tokens_per_s": 30.0}}])
    for point in (root / "baseline", root / "sweep-bandwidth-a"):
        (point / "sim" / "k1" / "attempt-a1" / "results"
         / "communication_metrics.json").unlink()
    tuned = collect_tune(root / "baseline")
    assert any("communication_metrics" in problem
               for problem in tuned["best"]["validation"])
    rows = collect_sweep(root / "sweep-bandwidth-a")
    assert rows[0]["missing_result_files"] == [
        "communication_metrics.json"]


def test_harvest_lane_summary_uses_declared_identity(tmp_path):
    """round21 问题5：收割与聚合共用同一选中判据。

    attempt-9/attempt-10 的字典序陷阱：`sorted(glob)[-1]` 会取 attempt-9
    （旧结果）。收割必须复用聚合器的身份声明式选中——best.json 声明哪个
    attempt 就读哪个，两个取数口互相锁定。
    """
    from scripts import harvest_phase_results

    root = tmp_path / "ceva-bench"
    lane = root / "strategy-tp2-contrast"
    sim_root = lane / "sim" / "mk"
    for name, marker in (("attempt-9", 9.0), ("attempt-10", 10.0)):
        sim = sim_root / name / "results"
        sim.mkdir(parents=True)
        sim.joinpath("summary.json").write_text(json.dumps({
            "throughput_tokens_per_s": marker,
            "total_time_s": marker * 10.0,
            "average_mean_tpot_s": 0.5, "average_ttft_s": 1.0,
            "throughput_output_tokens_per_s": 5.0,
            "pipeline_utilization": 0.5,
            "communication_time_s": 1.0, "memory_service_time_s": 1.0,
            "pim_capacity_max_resident_bytes": 1_000_000_000,
        }))
        sim.joinpath("batch_metrics.json").write_text(
            json.dumps({"group_size": 1, "group_count": 1,
                        "groups": [{"decode_tokens": 9}]}))
    lane.joinpath("best.json").write_text(json.dumps({
        "status": "success", "score": 1.0, "candidate_id": "c1",
        "sim_key": "mk",
        "metrics": {"total_time_s": 100.0},
        "paths": {"sim_dir": str(sim_root / "attempt-10")}}))

    # 声明选中 attempt-10；字典序会错取 attempt-9。
    summary = harvest_phase_results.lane_summary(lane)
    assert summary["throughput_tokens_per_s"] == 10.0

    # 互相锁定：与聚合器使用同一公共单泳道记录。
    from scripts.aggregate_ceva_bench import (
        _find_summary, _selected_attempt, lane_report)
    selected = _selected_attempt(sim_root, "mk",
                                 str(sim_root / "attempt-10"))
    assert summary == lane_report(selected, lane)
    raw = _find_summary(selected)
    for key, value in raw.items():
        assert summary[key] == value
    assert summary["decode_aggregate_tokens_per_s"] == pytest.approx(
        9 / (100.0 - 1.0))
    assert summary["capacity_bytes"] == 1_000_000_000


def test_harvest_lane_summary_indeterminate_without_declaration(tmp_path):
    """round21 问题5：多 attempt 未声明身份时报错，不按目录序猜测。"""
    from scripts import harvest_phase_results

    root = tmp_path / "ceva-bench"
    sim_root = root / "baseline" / "sim" / "mk"
    for name in ("attempt-9", "attempt-10"):
        sim = sim_root / name / "results"
        sim.mkdir(parents=True)
        sim.joinpath("summary.json").write_text("{}")
    root.joinpath("baseline", "best.json").write_text(json.dumps({
        "status": "success", "score": 1.0, "candidate_id": "c1",
        "sim_key": "mk", "metrics": {}}))

    with pytest.raises(RuntimeError, match="不可判定"):
        harvest_phase_results.lane_summary(root / "baseline")


def test_default_roofline_location(tmp_path):
    """不传 --roofline-out 时互证输入仍写回扫描根目录。"""
    root = tmp_path / "ceva-bench"
    root.mkdir()
    out = root / "aggregate.json"
    assert aggregate_main(["--root", str(root), "--out", str(out)]) == 0
    assert (root / "roofline_sweep_input.jsonl").is_file()


def test_roofline_out_override(tmp_path):
    """传入 --roofline-out 时互证输入写到外部路径，扫描根目录不新增文件。"""
    root = tmp_path / "ceva-bench"
    root.mkdir()
    out = root / "aggregate.json"
    external = tmp_path / "out" / "roofline_sweep_input.jsonl"
    external.parent.mkdir()
    assert aggregate_main([
        "--root", str(root), "--out", str(out),
        "--roofline-out", str(external)]) == 0
    assert external.is_file()
    assert not (root / "roofline_sweep_input.jsonl").exists()
