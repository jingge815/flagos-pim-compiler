#!/usr/bin/env python3
"""多 batch 压测驱动：组装档位配置、跑 GeneSim 仿真、断言并发契约与 M2 读数。

接线纪律复用主链（run_full_pipeline）的约定，不另造一套：sidecar/IR/trace
全绝对路径、每档独立 results 与 pim_traces 目录、max_inflight 不超 sidecar
驻留宽（负例档故意超，验 C3-C5 报错路径）。指标只采可信维度——墙钟、峰值
RSS、请求/合并计数、契约判据；仿真绝对延迟与吞吐不进报告。

用法（先 source paths.json 里的 pytorch_env_script）：

    python scripts/stress_genesim_multi_batch.py --list
    python scripts/stress_genesim_multi_batch.py --jobs p0
    python scripts/stress_genesim_multi_batch.py --jobs p1,p2 --quick
    python scripts/stress_genesim_multi_batch.py --report
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

COMPILER_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(COMPILER_ROOT))
sys.path.insert(0, str(COMPILER_ROOT / "scripts"))

from run_full_pipeline import (  # noqa: E402
    StepFailed,
    verify_sim_ir_matches_sidecar,
    verify_sidecar_freshness,
    verify_trace_provenance,
)
from genesim_bridge.paths import (  # noqa: E402
    llama2_7b_model_dir, product_bundle_root, qwen3_30b_model_dir)
from genesim_bridge.product_bundle import load_product_manifest  # noqa: E402

GENESIM = COMPILER_ROOT.parent / "genesim"
MODELS = GENESIM / "models"
BASE_CONF = GENESIM / "conf" / "sim.yaml"


@dataclass(frozen=True)
class FixtureSpec:
    """夹具档位的备料原料：主链按此产束，束身份原料与之逐键对应。"""

    name: str
    model_id: str
    num_stages: int
    num_dpus: int
    num_request_slots: int
    batch_size: int
    act_pool_slots: int
    num_parallel_slots: int
    model_dir_key: str = "llama2_7b"

    def matches(self, lineage_inputs: dict) -> bool:
        """与束清单身份原料逐键比对；驱动不知道的键不比，错配由命中数兜底。"""
        params = lineage_inputs.get("compile_params") or {}
        return (lineage_inputs.get("model_id") == self.model_id
                and params.get("num_stages") == self.num_stages
                and params.get("num_dpus") == self.num_dpus
                and params.get("num_request_slots") == self.num_request_slots
                and params.get("batch_size") == self.batch_size
                and params.get("act_pool_slots") == self.act_pool_slots
                and params.get("num_parallel_slots") == self.num_parallel_slots)


# 夹具档位表：llama2 三档 tp2_pp4 + qwen3 MoE tp4_pp2，旋钮取自原散夹具
# 的并发块声明（docs/stress-multi-batch-genesim-20261129.md 第一节）。
FIXTURES = {
    "b8s16": FixtureSpec("b8s16", "meta-llama/Llama-2-7b-hf",
                         4, 8, 16, 8, 8, 8),
    "b1s64": FixtureSpec("b1s64", "meta-llama/Llama-2-7b-hf",
                         4, 8, 64, 1, 64, 4),
    "b8s64": FixtureSpec("b8s64", "meta-llama/Llama-2-7b-hf",
                         4, 8, 64, 8, 64, 8),
    "qwen3_30b": FixtureSpec("qwen3_30b", "qwen3_moe:2408799e31bd66f7",
                             2, 8, 16, 8, 8, 8,
                             model_dir_key="qwen3_30b"),
}


def resolve_bundle(spec: FixtureSpec, root: Path) -> Path:
    """按身份原料扫 products/ 唯一命中束目录；零或多命中都报错。"""
    hits = []
    for manifest_path in sorted(root.glob("*/bundle.json")):
        manifest = json.loads(manifest_path.read_text())
        if spec.matches(manifest.get("lineage_inputs") or {}):
            hits.append(manifest_path.parent)
    if len(hits) != 1:
        raise StepFailed(
            f"夹具 {spec.name} 的束解析命中 {len(hits)} 份（根 {root}），"
            "请先跑 --prepare 或清理身份撞车的旧束")
    return hits[0]


def placement_of_bundle(bundle_dir: Path) -> dict:
    """读束内清单指向的 placement 产物（判据与备料共用的取数口）。"""
    manifest = json.loads((bundle_dir / "bundle.json").read_text())
    return json.loads((bundle_dir / manifest["placement"]).read_text())
RUNS_ROOT = GENESIM / "runs_stress_mb"
TIMEOUT_S_DEFAULT = 45 * 60


@dataclass
class TraceSpec:
    """请求分布：synthetic 混流或 fixed 定长，参数决定缓存文件名。"""

    kind: str = "synthetic"          # synthetic | fixed
    num_requests: int = 10
    avg_input_len: int = 8           # uniform [1, 2*avg]，in<=16 贴 prefill 包络
    avg_output_len: int = 4          # uniform [1, 2*avg]
    dist: str = "uniform"
    interval_ns: int = 10_000_000    # 到达间隔均值（指数）
    decode_ratio: float = 0.0
    seed: int = 0
    input_len: int = 0               # fixed 模式专用
    output_len: int = 0

    def cache_name(self) -> str:
        raw = json.dumps(self.__dict__, sort_keys=True)
        tag = hashlib.sha1(raw.encode()).hexdigest()[:8]
        return f"{self.kind}_{self.num_requests}_{tag}.trace"


@dataclass
class Job:
    run_id: str
    group: str
    fixture: FixtureSpec
    trace: TraceSpec
    microbatch: int = 1
    inflight: int = 8
    expect: str = "pass"             # pass | fail
    fail_pattern: str = ""           # expect=fail 时必须在日志里命中的报错片段
    timeout_s: int = TIMEOUT_S_DEFAULT
    note: str = ""
    bundle: Path | None = None       # 跑前由 resolve_bundle 解析填上


def std_trace(n: int) -> TraceSpec:
    """主链同款形状（in~8/out~4 均匀），做可比性锚点。"""
    return TraceSpec(num_requests=n)


def ragged_trace(n: int) -> TraceSpec:
    """长短混流拉满包络：总长最长相遇 max_seq=64。"""
    return TraceSpec(num_requests=n, avg_input_len=8, avg_output_len=24)


def build_jobs(quick: bool) -> list[Job]:
    """档位表：p0 基线计时，p1 规模线性，p2 微批+负例，p3 重载长跑。"""
    n_p1 = (10, 40, 160) if quick else (40, 160, 640)
    n_p2 = 10 if quick else 160
    n_p3 = 40 if quick else 640
    jobs = [
        Job("p0_base_n10", "p0", FIXTURES["b8s16"], std_trace(10),
            note="基线计时锚点"),
    ]
    jobs += [
        Job(f"p1_scale_n{n}", "p1", FIXTURES["b1s64"], std_trace(n), inflight=64,
            note="B=1 宽并发，规模线性度") for n in n_p1
    ]
    jobs += [
        Job(f"p2_m{m}", "p2", FIXTURES["b8s16"], std_trace(n_p2), microbatch=m,
            note=f"m 扫描（exec_limit=8）") for m in (1, 2, 4, 8)
    ] + [
        Job("p2_m8_ragged", "p2", FIXTURES["b8s16"], ragged_trace(n_p2), microbatch=8,
            note="长短混流下的合并计费"),
        Job("p2_ragged_n80", "p2", FIXTURES["b8s16"], ragged_trace(80), microbatch=8,
            note="ragged 中点（定标曲线形状）"),
        Job("p2_m4_decmix", "p2", FIXTURES["b8s16"],
            TraceSpec(num_requests=n_p2, decode_ratio=0.3), microbatch=4,
            note="30% decode-only 混流"),
        Job("neg_c5_m16", "p2", FIXTURES["b8s16"], std_trace(10), microbatch=16,
            expect="fail", fail_pattern="microbatch 合并宽度超出编译期并发蓝图",
            note="C5：m 超编译合并宽"),
        Job("neg_c3_if32", "p2", FIXTURES["b8s16"], std_trace(40), inflight=32,
            expect="fail", fail_pattern="仿真并发超出编译期并发蓝图",
            note="C3：inflight 超驻留宽"),
        Job("neg_c4_oversize", "p2", FIXTURES["b8s16"],
            TraceSpec(kind="fixed", num_requests=8, input_len=48,
                      output_len=32),
            expect="fail", fail_pattern="max_seq",
            note="C4：单请求 80 token 超包络"),
    ]
    jobs += [
        Job("p3_heavy_m8", "p3", FIXTURES["b8s64"], ragged_trace(n_p3),
            microbatch=8, inflight=64, timeout_s=90 * 60,
            note="重载长跑：B=8/64 槽/m=8/ragged"),
        # MoE exact dispatch：30B 真权重，算子量是 llama 的 11 倍，档位缩小。
        Job("p4_probe_n10", "p4", FIXTURES["qwen3_30b"], std_trace(10), microbatch=8,
            timeout_s=20 * 60, note="MoE exact 探针定锚"),
        Job("p4_m8_n40", "p4", FIXTURES["qwen3_30b"], std_trace(40), microbatch=8,
            timeout_s=60 * 60, note="MoE exact 规模档"),
        Job("p4_ragged_n10", "p4", FIXTURES["qwen3_30b"], ragged_trace(10), microbatch=8,
            timeout_s=60 * 60, note="MoE exact ragged 混流（3h 仍超，边界档）"),
        Job("p4_ragged_lite", "p4", FIXTURES["qwen3_30b"],
            TraceSpec(num_requests=10, avg_input_len=8, avg_output_len=12),
            microbatch=8, timeout_s=150 * 60,
            note="MoE exact 轻量 ragged（out~12 控 token 量）"),
    ]
    return jobs


def generate_trace(spec: TraceSpec, cache_dir: Path) -> Path:
    """按参数生成（或复用缓存）请求分布 trace，包络内确定性种子。"""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / spec.cache_name()
    if out.is_file() and out.stat().st_size > 0:
        return out
    cmd = [sys.executable, "scripts/trace_generator.py", "--synthetic",
           "--num_requests", str(spec.num_requests), "--seed", str(spec.seed),
           "--avg_input_len", str(spec.avg_input_len),
           "--avg_output_len", str(spec.avg_output_len),
           "--input_dist", spec.dist, "--output_dist", spec.dist,
           "--synthetic_arrival_interval_ns", str(spec.interval_ns),
           "--decode_ratio", str(spec.decode_ratio),
           "--output", str(out), "--log_level", "WARNING"]
    if spec.kind == "fixed":
        cmd = [sys.executable, "scripts/trace_generator.py", "--fixed",
               "--num_requests", str(spec.num_requests),
               "--input_len", str(spec.input_len),
               "--output_len", str(spec.output_len),
               "--output", str(out), "--log_level", "WARNING"]
    proc = subprocess.run(cmd, cwd=GENESIM, capture_output=True, text=True)
    if proc.returncode != 0 or not out.is_file():
        raise StepFailed(f"trace 生成失败：{proc.stderr[-2000:]}")
    return out


def write_config(job: Job, trace_path: Path, run_dir: Path) -> Path:
    """从 conf/sim.yaml 模板拼本次档位配置，全部绝对路径、独立输出目录。"""
    cfg = yaml.safe_load(BASE_CONF.read_text())
    results_dir = run_dir / "results"
    traces_dir = run_dir / "pim_traces"
    results_dir.mkdir(parents=True, exist_ok=True)
    traces_dir.mkdir(parents=True, exist_ok=True)
    # 束模式：ir_path 显式空串压住默认表回填，入口 IR 由束回退取。
    cfg["model"]["ir_path"] = ""
    cfg["trace"]["path"] = str(trace_path)
    cfg["trace"]["num_requests"] = job.trace.num_requests
    sched = cfg["scheduler"]
    sched.pop("compiler_placement_file", None)
    sched["product_bundle"] = str(job.bundle)
    sched["require_compiler_pimir"] = True
    sched["execution_microbatch_size"] = job.microbatch
    sched["max_inflight_requests"] = job.inflight
    cfg["output"]["results_dir"] = str(results_dir)
    cfg["output"]["log_file"] = str(results_dir / "genesim.log")
    cfg["output"]["pim_traces_dir"] = str(traces_dir)
    out = run_dir / "conf.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def parse_time_output(text: str) -> tuple[float, float]:
    """从 GNU time -v 报告里取墙钟（秒）与峰值 RSS（MB）。"""
    wall = re.search(
        r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*(.*)", text)
    rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", text)
    h, m, s = 0.0, 0.0, 0.0
    if wall:
        parts = wall.group(1).strip().split(":")
        try:
            nums = [float(p.replace(",", ".")) for p in parts]
            while len(nums) < 3:
                nums.insert(0, 0.0)
            h, m, s = nums[-3:]
        except ValueError:
            pass
    return h * 3600 + m * 60 + s, (int(rss.group(1)) / 1024 if rss else 0.0)


def assert_summary(job: Job, run_dir: Path) -> dict:
    """可信判据全落在这里：三读数自洽、合并计数语义、请求数守恒。"""
    summary_path = run_dir / "results" / "summary.json"
    if not summary_path.is_file():
        raise StepFailed(f"仿真没产出 {summary_path}")
    s = json.loads(summary_path.read_text())
    n = job.trace.num_requests
    checks = {
        "configured==档位": s.get("configured_max_inflight_requests") == job.inflight,
        "effective==min(档位,N)": s.get(
            "effective_max_inflight_requests") == min(job.inflight, n),
        "observed<=effective": s.get(
            "max_observed_inflight_requests", 0) <= s.get(
            "effective_max_inflight_requests", 0),
        "completed==N": s.get("completed_requests") == n,
    }
    # 合并判据按束内 placement 声明的 batch_size 分支：B>1 时 v4 物理组（补
    # 到 B 行、影子行计费）无条件生效，m 只是张量合并的语义开关；B=1 时
    # 两者都不得发生。
    sidecar_bs = int(placement_of_bundle(job.bundle)
                     .get("concurrency", {}).get("batch_size", 1))
    # MoE exact 走「物理组整批服务」分支，不进张量合并计数（merged 恒 0，
    # 计费守恒由 exact 分支的内联断言保证）；合并计数判据只对 dense 有意义。
    # 稠密模型的 summary 恒带全零 moe 块（save_all_results 无条件落盘），
    # 按 num_experts 判 MoE 而不是按键存在性。
    moe = (s.get("model") or {}).get("moe")
    if moe and moe.get("num_experts"):
        checks["moe.execution==exact_dispatch"] = (
            moe.get("execution") == "exact_dispatch")
    elif sidecar_bs > 1:
        checks["B>1 有物理组合并"] = s.get("merged_op_events", 0) > 0
        checks["张量合并开关==m>1"] = s.get(
            "cross_request_tensor_batching") == (job.microbatch > 1)
    else:
        checks["B=1 零合并事件"] = s.get("merged_op_events", 0) == 0
        checks["B=1 张量合并关"] = s.get("cross_request_tensor_batching") is False
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise StepFailed(f"summary 判据未过：{failed}；summary={s}")
    return s


def _pipeline_prepare_cmd(spec: FixtureSpec) -> list[str]:
    """按档拼主链备料命令：--skip-simulation 只产束，旋钮全带。"""
    model_dir = (qwen3_30b_model_dir() if spec.model_dir_key == "qwen3_30b"
                 else llama2_7b_model_dir())
    return [sys.executable, "scripts/run_full_pipeline.py",
            "--model-dir", str(model_dir),
            "--num-stages", str(spec.num_stages),
            "--num-dpus", str(spec.num_dpus),
            "--max-requests", str(spec.num_request_slots),
            "--batch-size", str(spec.batch_size),
            "--act-pool-slots", str(spec.act_pool_slots),
            "--num-parallel-slots", str(spec.num_parallel_slots),
            "--no-pu-mapping", "--skip-simulation",
            "--run-name", f"stress_prep_{spec.name}"]


def prepare_fixture(spec: FixtureSpec, root: Path) -> Path:
    """幂等备料：已有可解析束即复用，缺失才跑主链产束。"""
    try:
        bundle = resolve_bundle(spec, root)
        load_product_manifest(bundle)
        print(f"[prepare] {spec.name}: 复用 {bundle}")
        return bundle
    except StepFailed:
        pass
    cmd = _pipeline_prepare_cmd(spec)
    print(f"[prepare] {spec.name}: 产束（主链 --skip-simulation）")
    proc = subprocess.run(cmd, cwd=COMPILER_ROOT)
    if proc.returncode != 0:
        raise StepFailed(f"备料失败：{spec.name}（主链退出码 {proc.returncode}）")
    return resolve_bundle(spec, root)


def run_job(job: Job, runs_root: Path) -> dict:
    """跑一个档位：trace → 配置 → 前置 verify → 仿真 → 后置断言。"""
    job.bundle = resolve_bundle(job.fixture, product_bundle_root())
    run_dir = runs_root / job.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    trace_path = generate_trace(job.trace, runs_root / "traces")
    conf = write_config(job, trace_path, run_dir)
    verify_sidecar_freshness(GENESIM, conf)
    verify_sim_ir_matches_sidecar(GENESIM, conf)
    log_path = run_dir / "sim.log"
    cmd = ["/usr/bin/time", "-v", "./run.sh", "--config", str(conf)]
    t0 = time.monotonic()
    # 独立进程组启动：超时必须杀整组，否则 run.sh→uv→python 的孙子进程
    # 会变孤儿继续跑，污染下一档的计时还偷偷写结果。
    proc = subprocess.Popen(cmd, cwd=GENESIM, start_new_session=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True)
    try:
        out_text, _ = proc.communicate(timeout=job.timeout_s)
        exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        out_text, _ = proc.communicate()
        log_path.write_text(out_text or "TIMEOUT")
        return row_of(job, verdict="FAIL(timeout)", wall_s=job.timeout_s)
    log_path.write_text(out_text)
    wall_s, rss_mb = parse_time_output(out_text)
    if job.expect == "fail":
        hit = job.fail_pattern in out_text
        verdict = "PASS(expected-fail)" if (exit_code != 0 and hit) else "FAIL"
        return row_of(job, verdict=verdict, wall_s=wall_s, rss_mb=rss_mb,
                      exit_code=exit_code, pattern_hit=hit)
    if exit_code != 0:
        return row_of(job, verdict="FAIL(exit)", wall_s=wall_s, rss_mb=rss_mb,
                      exit_code=exit_code)
    try:
        verify_trace_provenance(GENESIM, conf)
        s = assert_summary(job, run_dir)
    except StepFailed as exc:
        return row_of(job, verdict=f"FAIL({str(exc)[:60]})", wall_s=wall_s,
                      rss_mb=rss_mb, exit_code=exit_code)
    return row_of(job, verdict="PASS", wall_s=wall_s, rss_mb=rss_mb,
                  exit_code=exit_code,
                  merged_op_events=s.get("merged_op_events"),
                  merged_req_execs=s.get("merged_request_op_executions"),
                  observed_inflight=s.get("max_observed_inflight_requests"))


def row_of(job: Job, **extra) -> dict:
    """结果行：只带可信维度字段，仿真绝对数字不进列。"""
    row = {
        "run_id": job.run_id, "group": job.group,
        "fixture": job.fixture.name,
        "bundle": (job.bundle.name if job.bundle is not None else ""),
        "N": job.trace.num_requests, "m": job.microbatch,
        "inflight": job.inflight, "note": job.note,
    }
    row.update(extra)
    return row


def write_report(runs_root: Path) -> Path:
    """把 results.jsonl 汇成 markdown 表（只含可信列）。"""
    rows = [json.loads(line) for line in
            (runs_root / "results.jsonl").read_text().splitlines()]
    # 同 run_id 重跑取末次（超时复测后覆盖旧行）。
    rows = list({r["run_id"]: r for r in rows}.values())
    lines = ["# 多 batch 压测结果（GeneSim 载体）", "",
             "可信维度：墙钟/峰值 RSS/计数/契约判据。仿真绝对延迟不在此表。", ""]
    header = ("| 运行 | 夹具 | 束 | N | m | inflight | 判定 | 墙钟s | RSSMB | "
              "合并事件 | 省掉执行 | 峰值inflight | 备注 |")
    lines.append(header)
    lines.append("|" + "---|" * 13)
    for r in rows:
        lines.append(
            f"| {r['run_id']} | {r.get('fixture', '')} | {r.get('bundle', '')} "
            f"| {r['N']} | {r['m']} | "
            f"{r['inflight']} | {r['verdict']} | {r.get('wall_s', '')} | "
            f"{r.get('rss_mb', '')} | {r.get('merged_op_events', '')} | "
            f"{r.get('merged_req_execs', '')} | "
            f"{r.get('observed_inflight', '')} | {r['note']} |")
    out = runs_root / "REPORT.md"
    out.write_text("\n".join(lines) + "\n")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", default="",
                        help="逗号分隔的组名（p0/p1/p2/p3）")
    parser.add_argument("--quick", action="store_true", help="缩小规模快速验证")
    parser.add_argument("--list", action="store_true", help="只列档位不跑")
    parser.add_argument("--report", action="store_true", help="只重出报告")
    parser.add_argument("--only", default="",
                        help="逗号分隔的 run_id，只跑这些档")
    parser.add_argument("--timeout-override", type=int, default=None,
                        help="覆盖这些档的超时（秒）")
    parser.add_argument("--prepare", action="store_true",
                        help="只备料：缺失的夹具束按档跑主链产束（幂等，已有即复用）")
    args = parser.parse_args()

    if args.prepare:
        for spec in FIXTURES.values():
            prepare_fixture(spec, product_bundle_root())
        return

    if args.report:
        print(write_report(RUNS_ROOT))
        return
    jobs = build_jobs(args.quick)
    if args.list:
        for j in jobs:
            print(f"{j.group:3s} {j.run_id:18s} m={j.microbatch} "
                  f"if={j.inflight} N={j.trace.num_requests} "
                  f"{j.expect:4s} {j.note}")
        return
    wanted = {g for g in args.jobs.split(",") if g}
    only = {r for r in args.only.split(",") if r}
    if args.timeout_override is not None:
        for j in jobs:
            j.timeout_s = args.timeout_override
    todo = [j for j in jobs
            if (not wanted or j.group in wanted)
            and (not only or j.run_id in only)]
    results_path = RUNS_ROOT / "results.jsonl"
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    with results_path.open("a") as sink:
        for job in todo:
            print(f"[stress] {job.run_id} ...", flush=True)
            row = run_job(job, RUNS_ROOT)
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            print(f"[stress] {job.run_id} -> {row['verdict']} "
                  f"wall={row.get('wall_s', '?')}s rss={row.get('rss_mb', '?')}MB",
                  flush=True)
    print(f"[stress] 报告：{write_report(RUNS_ROOT)}")


if __name__ == "__main__":
    main()
