#!/usr/bin/env python3
"""CEVA 性能评测一键编排器：预检、阶段执行、日志归集与 manifest。"""

from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.aggregate_ceva_bench import (  # noqa: E402
    is_capacity_rejection,
)
from scripts.ceva_perf_eval_matrix import (  # noqa: E402
    EVIDENCE_RULES,
    REPORT_DOCX,
    REPORT_LANES,
    check_report_matrix,
)

CAPACITY_FILES = (
    "capacity_w4_b64.md", "capacity_w4_b32.md", "capacity_w4_b16.md",
    "capacity_w4_b1.md", "capacity_w4_b128.md", "capacity_fp16_b64.md",
    "capacity_32c_kv8.md",
)
PROFILE_4E = "contracts/profiles/ceva_64core_4e.json"
PROFILE_1E = "contracts/profiles/ceva_64core_1e.json"
PROFILE_32C = "contracts/profiles/ceva_32core_4e.json"
REQUIRED_PROFILES = (PROFILE_4E, PROFILE_1E, PROFILE_32C)
REQUIRED_RESULT_FILES = (
    "summary.json", "batch_metrics.json", "communication_metrics.json",
    "memory_metrics.json", "pim_capacity_metrics.json", "run_manifest.json",
)
# 全部模式会调用的脚本共用一份清单，预检入口统一按它检查。
REQUIRED_SCRIPTS = (
    "scripts/check_comm_small_graph.py",
    "scripts/harvest_phase_results.py",
    "scripts/aggregate_ceva_bench.py",
    "scripts/dimm_roofline_sweep.py",
    "scripts/tokens_target_roofline.py",
    "scripts/run_phase_bench.sh", "scripts/tune_pipeline.py",
    "scripts/tune_sweep.py", "scripts/phase_capacity_table.py",
    "scripts/export_phase_costs.py",
    "scripts/derive_closed_batch_vendor_table.py",
    "scripts/export_gml.py", "scripts/derive_prefill256_factor.py",
    "scripts/apply_prefill256_factor.py",
)
GENESIM_REQUIRED_SCRIPTS = ("scripts/trace_generator.py",)
MISSING_OPTIONAL_LANES = ("pp2-fitted-64-out256",)
PROMPT_TRACE_SPECS = (
    (64, 256, 256), (256, 256, 64), (512, 512, 32), (2048, 2048, 64),
)
EXPORT_STAGES = (
    "baseline", "strategy", "tp2contrast", "strategypp4",
    "strategypp2", "strategypp1b16", "strategypp1", "strategy32c",
)
DEFAULT_FULL_LANE_STAGES = (
    "all", "strategypp1", "pp2closedbatch", "smpuvclosedbatch",
)
# 退出码非零但属于预期容量拒绝的泳道阶段。
CAPACITY_REJECTION_STAGES = ("strategypp1", "pp2closedbatch")
DIRECT_FULL_TUNE_CONFIGS = (
    "examples/tune/phase_bench_closedbatch4_out256.yaml",
)
# 厂商运行目录：按规则表复制报告引用产物到 static/<run>/，其余文件登记 external_outputs。
VENDOR_RUN_COPY_RULES = (
    ("run/performance_counters.txt", "device_counters"),
    ("run/run.log", "run_log"),
    ("run/run_info.txt", "run_config"),
    ("logs/run_all.log", "run_log"),
    ("logs/*_step.log", "run_log"),
    ("logs/gc_*.json", "compile_profile"),
    ("logs/gc_*.log", "compile_profile"),
    ("elf/SensPro*_profiler_results.*", "device_profile"),
    ("gml_bundle.txt", "run_config"),
    ("ddr_ok.json", "run_config"),
    ("gmls/compile_manifest.json", "run_config"),
    ("ddr_output/*.ini", "run_config"),
    ("results/verdict.txt", "run_result"),
    ("results/output.txt", "run_result"),
)
VENDOR_COMMAND_SPECS = (
    {
        "name": "vendor_in256",
        "run_name": "t7_750_dev",
        "report_table": "附录B 步骤 1",
        "command": (
            "bash run_all.sh -n t7_750_dev --gml-bundle "
            "bundles/ours_in256_20261129 -s 10 --token-check warn"),
        "bundles": ("ours_in256_20261129",),
    },
    {
        "name": "vendor_kv1024",
        "run_name": "t7_750_dev_kv1024",
        "report_table": "附录B 步骤 1",
        "command": (
            "bash runs/t7_750/run_all_cache.sh -n t7_750_dev_kv1024 "
            "--gml-bundle bundles/ours_kv1024dec_in256pre_20261208 "
            "--cache-from runs/t7_750_dev -s 10 --token-check warn"),
        "bundles": ("ours_kv1024dec_in256pre_20261208",),
    },
)
_STRATEGY_BUNDLES = (
    "ours_20261126", "ours_in256_20261129",
    "ours_in512_prompt_20261210", "ours_in2048_prompt_20261210",
    "ours_kv2112_decode_probe_20261210",
    "vcb2", "vcb4", "vcb8", "vcb16",
)
REGENERATE_BUNDLES = tuple(dict.fromkeys(
    [bundle for spec in VENDOR_COMMAND_SPECS for bundle in spec["bundles"]]
    + list(_STRATEGY_BUNDLES)))
VENDOR_REQUIRED_SCRIPTS = (
    "run_all.sh", "env_750.sh", "runs/t7_750/run_all_cache.sh",
)

_NON_REPRODUCIBLE_FIELDS = [
    {"field": "attempt-* 目录名", "name": "attempt_dir_name",
     "comparison": "比较时忽略 attempt-<随机串> 段，按 sim_key 与结果字段对齐"},
    {"field": "时间戳", "name": "timestamp",
     "comparison": "比较时忽略 manifest 与日志中的开始/结束时间戳"},
    {"field": "绝对路径", "name": "absolute_path",
     "comparison": "比较时对路径做相对化或仅比较文件名"},
    {"field": "run_id", "name": "run_id",
     "comparison": "比较时忽略 run_id 随机标识"},
    {"field": "elapsed_s", "name": "elapsed_s",
     "comparison": "比较时忽略耗时与 elapsed_s 字段"},
]


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _mapping_section(container: Mapping[str, Any], key: str, label: str,
                     problems: List[str]) -> Optional[Mapping[str, Any]]:
    """取映射段：缺省返回空映射，类型非法记问题并返回 None。"""
    value = container.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        problems.append(f"{label}.{key} 必须是映射")
        return None
    return value


def _optional_string(section: Mapping[str, Any], key: str, label: str,
                     problems: List[str]) -> Optional[str]:
    value = section.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        problems.append(f"{label}.{key} 必须是非空字符串路径")
        return None
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _read_paths() -> Dict[str, Any]:
    path = REPO_ROOT / "paths.json"
    if not path.is_file():
        raise ValueError(f"缺少 paths.json：{path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("paths.json 顶层必须是对象")
    return data


def _resolve_geneism_path(raw: str, config_path: Path,
                          genesim_root: Optional[Path]) -> Path:
    text = str(raw)
    path = Path(text)
    if path.is_absolute():
        return path
    if genesim_root is not None and "genesim/" in text:
        tail = text.split("genesim/", 1)[1]
        return (genesim_root / tail).resolve()
    return (config_path.parent / path).resolve()


def _scan_configured_lanes() -> Dict[str, Path]:
    """扫描 examples/tune 的 phase_*.yaml，登记 output.dir 泳道名到配置路径。"""
    lanes: Dict[str, Path] = {}
    tune_dir = REPO_ROOT / "examples" / "tune"
    if not tune_dir.is_dir():
        return lanes
    for path in sorted(tune_dir.glob("phase_*.yaml")):
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        match = None
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("dir:") and line.startswith("  "):
                match = stripped.split("dir:", 1)[1].strip().strip("'\"")
                break
        if not match:
            found = re.search(
                r"(?ms)^output:\s*\n(?:[ \t].*?\n)*?[ \t]+dir:\s*(\S+)", text)
            if found:
                match = found.group(1).strip("'\"")
        if match:
            lanes[match.rstrip("/").split("/")[-1]] = path
    return lanes


def _parse_device_counters(text: str) -> Tuple[Dict[str, float], Optional[str]]:
    """设备计数文本 → decode 均值与 prompt 周期，镜像 genesim 的装载口径。"""
    decode: List[float] = []
    prompt: Optional[float] = None
    for line in text.splitlines():
        name, _, value = line.partition(":")
        name = name.strip()
        if name != "prompt" and not name.startswith("decode_"):
            continue
        fields = value.split()
        if not fields:
            return {}, f"{name} 行没有数值"
        try:
            cycles = float(fields[0])
        except ValueError:
            return {}, f"{name} 行不是数值（{value.strip()!r}）"
        if name == "prompt":
            prompt = cycles
        else:
            decode.append(cycles)
    totals: Dict[str, float] = {}
    if prompt is not None:
        totals["prefill"] = prompt
    if decode:
        totals["decode"] = sum(decode) / len(decode)
    if not totals:
        return {}, "既无 prompt 行也无 decode_* 行"
    return totals, None


def _config_lane_name(path: Path, data: Mapping[str, Any]) -> str:
    """取泳道配置 output.dir 末段作标签；读不到时退回配置文件名。"""
    output = data.get("output")
    if isinstance(output, dict):
        raw = output.get("dir")
        if isinstance(raw, str) and raw.strip():
            return raw.rstrip("/").split("/")[-1]
    return path.stem


def _device_counter_entries(record: Any) -> List[Dict[str, Any]]:
    """收集设备系数记录及其标定来源里声明的 device_counters。"""
    entries: List[Dict[str, Any]] = []
    if not isinstance(record, dict):
        return entries
    counters = record.get("device_counters")
    if isinstance(counters, dict):
        entries.append(counters)
    source = record.get("calibration_source")
    if isinstance(source, dict):
        entries.extend(_device_counter_entries(source))
    return entries


def _stage_task_map(script_path: Path) -> Dict[str, List[str]]:
    """从 run_phase_bench.sh 的 STAGE_TASKS 声明派生阶段到任务清单。"""
    try:
        text = script_path.read_text(encoding="utf-8")
    except OSError:
        return {}
    block = re.search(r"declare -A STAGE_TASKS=\((.*?)\n\)", text, re.S)
    if not block:
        return {}
    mapping: Dict[str, List[str]] = {}
    for match in re.finditer(
            r"^\s*\[([A-Za-z0-9_]+)\]=(?:\"([^\"]*)\"|'([^']*)')",
            block.group(1), re.M):
        tasks = match.group(2) if match.group(2) is not None else match.group(3)
        mapping[match.group(1)] = tasks.split()
    return mapping


def _stage_lane_names(stage: str) -> List[str]:
    """列出阶段各泳道的输出目录名；只支持单泳道策略阶段与全 tune 阶段。"""
    if stage == "strategypp1":
        return ["strategy-pp1"]
    task_map = _stage_task_map(REPO_ROOT / "scripts" / "run_phase_bench.sh")
    names: List[str] = []
    for task in task_map.get(stage, []):
        if not task.startswith("tune:"):
            return []
        config = REPO_ROOT / "examples" / "tune" / task.split(":", 1)[1]
        try:
            data = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            return []
        names.append(_config_lane_name(config, data))
    return names


def _sweep_dependent_stages(task_map: Mapping[str, List[str]]) -> Set[str]:
    """抽取依赖 baseline/best.json 的扫描阶段（含 sweep 且自身不含基线）。"""
    stages: Set[str] = set()
    for stage, tasks in task_map.items():
        has_sweep = any(task.startswith("sweep:") for task in tasks)
        has_baseline = "strategy:32" in tasks
        if has_sweep and not has_baseline:
            stages.add(stage)
    return stages


def _vendor_copy_role(relative: str) -> Optional[str]:
    for pattern, role in VENDOR_RUN_COPY_RULES:
        if fnmatch.fnmatchcase(relative, pattern):
            return role
    return None


def _selected_attempt(sim_dir: Path, sim_key: str,
                      declared: Optional[str]) -> Optional[Path]:
    attempts = sorted(path for path in sim_dir.glob("attempt-*")
                      if path.is_dir())
    if not declared:
        if not attempts:
            direct = sim_dir / "results"
            return sim_dir if direct.is_dir() else None
        if len(attempts) > 1:
            return None
        return attempts[0]
    declared_path = Path(declared)
    if declared_path.parent.name != sim_key:
        return None
    if not declared_path.name.startswith("attempt-"):
        return None
    selected = sim_dir / declared_path.name
    return selected if selected.is_dir() else None


def _last_record(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    last = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                last = json.loads(line)
            except ValueError:
                continue
    return last


def _classify_lane(lane_dir: Path) -> Dict[str, Any]:
    """检查一条复用泳道：成功、容量拒绝或非法并列出原因。"""
    if not lane_dir.is_dir():
        return {"status": "missing", "problems": [f"目录不存在：{lane_dir}"]}
    best_path = lane_dir / "best.json"
    sweep_path = lane_dir / "sweep.jsonl"
    selected = None
    selected_source = None
    if best_path.is_file():
        try:
            best = _load_json(best_path)
        except (OSError, ValueError) as exc:
            return {"status": "invalid",
                    "problems": [f"best.json 无法解析：{exc}"]}
        if not isinstance(best, dict):
            return {"status": "invalid",
                    "problems": ["best.json 必须是对象"]}
        sim_key = str(best.get("sim_key") or "")
        if sim_key:
            declared = ((best.get("paths") or {}).get("sim_dir")
                        if isinstance(best.get("paths"), dict) else None)
            selected = _selected_attempt(
                lane_dir / "sim" / sim_key, sim_key, declared)
            selected_source = best_path
    elif sweep_path.is_file():
        row = None
        try:
            for line in sweep_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    record = json.loads(line)
                    if record.get("sim_key"):
                        row = record
        except ValueError as exc:
            return {"status": "invalid",
                    "problems": [f"sweep.jsonl 无法解析：{exc}"]}
        if row is not None:
            sim_key = str(row["sim_key"])
            selected = _selected_attempt(
                lane_dir / "sim" / sim_key, sim_key,
                row.get("sim_dir") or None)
            selected_source = sweep_path
    if selected is not None:
        problems = []
        result_dir = selected / "results"
        for name in REQUIRED_RESULT_FILES:
            path = result_dir / name
            if not path.is_file():
                problems.append(f"缺少 {name}")
                continue
            try:
                _load_json(path)
            except (OSError, ValueError) as exc:
                problems.append(f"{name} 无法解析：{exc}")
        if problems:
            return {"status": "invalid", "problems": problems,
                    "selected": selected}
        return {
            "status": "success",
            "selected": selected,
            "index_file": selected_source,
            "problems": [],
        }

    for name in ("rounds.jsonl", "responses.jsonl"):
        record = _last_record(lane_dir / name)
        if record is None:
            continue
        failure = str(record.get("failure") or record.get("error") or "")
        if record.get("status") != "success" and is_capacity_rejection(failure):
            return {
                "status": "capacity_rejected",
                "source_file": lane_dir / name,
                "failure": failure,
                "problems": [],
            }
    return {
        "status": "invalid",
        "problems": [
            "泳道既没有成功结果的 best.json/sweep.jsonl，"
            "也没有容量拒绝记录（失败原因需含“超过单个 TensorPU 容量”"
            "或“超过单颗”）"],
    }


def _lane_files(lane_dir: Path, classification: Mapping[str, Any]
                ) -> List[Path]:
    files: List[Path] = []
    for name in ("best.json", "sweep.jsonl", "rounds.jsonl",
                 "responses.jsonl", "effective_config.yaml"):
        path = lane_dir / name
        if path.is_file():
            files.append(path)
    selected = classification.get("selected")
    if isinstance(selected, Path):
        result_dir = selected / "results"
        for name in (REQUIRED_RESULT_FILES + (
                "power_metrics.json", "power_report.md")):
            path = result_dir / name
            if path.is_file():
                files.append(path)
    return files


def _command_run(argv: List[str], cwd: Path, env: Mapping[str, str]
                 ) -> Tuple[int, str, str]:
    completed = subprocess.run(
        argv, cwd=str(cwd), env=dict(env),
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    return completed.returncode, completed.stdout, completed.stderr


class Evaluator:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        caller_cwd = Path.cwd()
        self.output_dir = (caller_cwd / args.output_dir).resolve() \
            if not Path(args.output_dir).is_absolute() \
            else Path(args.output_dir).resolve()
        self.reuse_dir = None
        if args.reuse_results:
            self.reuse_dir = (
                (caller_cwd / args.reuse_results).resolve()
                if not Path(args.reuse_results).is_absolute()
                else Path(args.reuse_results).resolve())
        self.phase_root = self.output_dir / "ceva-phase-bench"
        self.logs_dir = self.output_dir / "logs"
        self.stages: List[Dict[str, Any]] = []
        self.external_inputs: List[Dict[str, Any]] = []
        self.external_outputs: List[Dict[str, Any]] = []
        self.start_time = dt.datetime.now(dt.timezone.utc)
        self.paths: Dict[str, Any] = {}
        self.model_config = REPO_ROOT / "models" / "missing-config.json"
        self.profile_path = REPO_ROOT / PROFILE_4E
        self.genesim_root: Optional[Path] = None
        self.base_env = dict(os.environ)
        self.baseline_git: Dict[str, Optional[List[str]]] = {}
        self.baseline_git_errors: Dict[str, Optional[str]] = {}
        self.containment_result: Optional[Dict[str, Any]] = None
        self.initial_files: set = set()
        self.declared_external_paths: set = set()
        self.static_mode = "reuse"
        self.lane_stages: Optional[List[str]] = None
        self.regenerated_sidecars: List[Path] = []
        self.regenerate_export_stages: List[str] = list(EXPORT_STAGES)
        self.regenerated_tune_configs: List[Path] = []
        self._lane_table_cache: Optional[Tuple[
            Dict[str, Tuple[Path, Dict[str, Any]]], List[str]]] = None
        self._stage_config_cache: Optional[Tuple[
            Dict[str, Tuple[str, Path, Dict[str, Any]]], List[str]]] = None
        self._frozen_files: List[Path] = []

    # --- manifest / files ---
    def _relative(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.output_dir).as_posix()
        except ValueError:
            return str(path)

    def _repo_status(self, repo: Path
                     ) -> Tuple[Optional[List[str]], Optional[str]]:
        """采集仓库脏状态；git 不可用时返回 None 与失败原因。"""
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo), "status", "--porcelain"],
                capture_output=True, text=True, encoding="utf-8",
                errors="replace")
        except OSError as exc:
            return None, f"git 命令不可用：{exc}"
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            return None, f"git status 退出码 {proc.returncode}：{detail}"
        lines = []
        for line in proc.stdout.splitlines():
            if not line.strip():
                continue
            path_text = line[3:].strip()
            candidate = Path(path_text)
            if not candidate.is_absolute():
                candidate = (repo / candidate).resolve()
            if self._is_within(candidate, self.output_dir):
                continue
            lines.append(line)
        return lines, None

    @staticmethod
    def _is_within(path: Path, parent: Path) -> bool:
        try:
            path.resolve().relative_to(parent.resolve())
            return True
        except ValueError:
            return False

    def _containment_repos(self) -> List[Tuple[str, Path]]:
        repos = [("flagos-pim-compiler", REPO_ROOT)]
        if self.genesim_root:
            repos.append(("genesim", self.genesim_root))
        flagtree = REPO_ROOT.parent / "flagOS-installers" / "FlagTree"
        if flagtree.is_dir():
            repos.append(("flagOS-installers/FlagTree", flagtree))
        return repos

    def _snapshot_git(self) -> None:
        for name, path in self._containment_repos():
            lines, error = self._repo_status(path)
            self.baseline_git[name] = lines
            self.baseline_git_errors[name] = error

    def _snapshot_initial_files(self) -> None:
        if self.output_dir.is_dir():
            for path in self.output_dir.rglob("*"):
                if path.is_file() and path.name != "manifest.json":
                    self.initial_files.add(self._relative(path))

    def _environment(self) -> Dict[str, Any]:
        env_script = self.paths.get("pytorch_env_script")
        env_entry = {"path": env_script, "sha256": None}
        if env_script and Path(env_script).is_file():
            env_entry["sha256"] = _sha256_file(Path(env_script))
        try:
            import importlib.metadata as metadata
            torch_version = metadata.version("torch")
        except Exception:
            torch_version = None
        def cmd_version(argv: List[str]) -> Optional[str]:
            try:
                proc = subprocess.run(
                    argv, capture_output=True, text=True,
                    encoding="utf-8", errors="replace")
            except OSError:
                return None
            return proc.stdout.strip() if proc.returncode == 0 else None
        filtered = {
            key: value for key, value in os.environ.items()
            if key.startswith(("CEVA_", "GENESIM_", "JOBS", "DISPATCH_GAP",
                               "PYTHON"))
            or key in ("PATH", "VIRTUAL_ENV", "HOME")
        }
        return {
            "python": platform.python_version(),
            "torch": torch_version,
            "git": cmd_version(["git", "--version"]),
            "uv": cmd_version(["uv", "--version"]),
            "flagtree": cmd_version([
                "git", "-C",
                str(REPO_ROOT.parent / "flagOS-installers" / "FlagTree"),
                "rev-parse", "--short", "HEAD"]),
            "pytorch_env_script": env_entry,
            "env_vars": filtered,
            "env_var_total_count": len(os.environ),
        }

    def _repositories(self) -> Dict[str, Any]:
        repos = {"flagos-pim-compiler": REPO_ROOT}
        if self.genesim_root:
            repos["genesim"] = self.genesim_root
        repos["flagOS-installers/FlagTree"] = (
            REPO_ROOT.parent / "flagOS-installers" / "FlagTree")
        result: Dict[str, Any] = {}
        for name, repo in repos.items():
            entry: Dict[str, Any] = {"path": str(repo)}
            if not (repo / ".git").exists():
                entry.update({
                    "branch": None, "commit": None,
                    "status_porcelain": None,
                    "status_available": False,
                    "status_reason": "非 git 目录或路径不存在",
                    "reason": "非 git 目录或路径不存在",
                })
                result[name] = entry
                continue
            def git(*args: str) -> Optional[str]:
                try:
                    proc = subprocess.run(
                        ["git", "-C", str(repo), *args],
                        capture_output=True, text=True,
                        encoding="utf-8", errors="replace")
                except OSError:
                    return None
                return (proc.stdout.strip()
                        if proc.returncode == 0 else None)
            status_lines, status_error = self._repo_status(repo)
            entry.update({
                "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "commit": git("rev-parse", "--short", "HEAD"),
                "status_porcelain": status_lines,
                "dirty": bool(status_lines) if status_lines is not None
                else None,
                "status_available": status_lines is not None,
                "status_reason": status_error,
            })
            result[name] = entry
        return result

    def _config_entry(self, path: Path) -> Dict[str, Any]:
        entry = {"path": str(path), "exists": path.is_file(), "sha256": None}
        if path.is_file():
            entry["sha256"] = _sha256_file(path)
        return entry

    def _configs(self) -> Dict[str, Any]:
        return {
            "hardware_profile": self._config_entry(self.profile_path),
            "config_yaml": self._config_entry(
                (self.genesim_root / "conf" / "ceva_64core_4e.yaml")
                if self.genesim_root else Path("missing")),
            "model_config": self._config_entry(self.model_config),
            "power_model_45nm_0p9v.yaml": self._config_entry(
                (self.genesim_root / "conf" / "power_model_45nm_0p9v.yaml")
                if self.genesim_root else Path("missing")),
            "report_docx": self._config_entry(REPO_ROOT / REPORT_DOCX),
        }

    def _evidence_index(self) -> List[Dict[str, Any]]:
        entries = []
        for evidence_id, rule in sorted(EVIDENCE_RULES.items()):
            kind = rule["kind"]
            original = rule["path"]
            artifact = original
            status = (
                "historical_external"
                if kind == "historical_external" else "missing")
            if kind == "generated":
                for base, label in (
                    (self.phase_root, "present"),
                    (self.reuse_dir, "reused_external"),
                ):
                    if base is None:
                        continue
                    glob_pattern = rule.get("glob")
                    if glob_pattern:
                        matches = sorted(base.glob(glob_pattern))
                        if matches:
                            artifact = str(matches[0])
                            status = label
                            break
                    else:
                        tail = rule["tail"]
                        candidate = base / tail if tail else base
                        if candidate.exists():
                            artifact = str(candidate)
                            status = label
                            break
            elif kind == "external_input":
                candidate = None
                if original.startswith("flagos-pim-compiler/"):
                    candidate = (REPO_ROOT
                                 / original[len("flagos-pim-compiler/"):])
                elif original.startswith("genesim/") and self.genesim_root:
                    candidate = self.genesim_root / original[len("genesim/"):]
                if candidate is not None and candidate.exists():
                    artifact = str(candidate)
                    status = "reused_external"
            entries.append({
                "id": evidence_id,
                "artifact": artifact,
                "path": original,
                "kind": kind,
                "field": rule["field"],
                "sections": rule["sections"],
                "evidence_class": rule["evidence_class"],
                "status": status,
            })
        return entries

    def _add_external_input(self, path: Path, role: str,
                            sha256: Optional[str] = None,
                            **extra: Any) -> None:
        entry: Dict[str, Any] = {
            "path": str(path), "role": role, "sha256": sha256,
        }
        if path.is_file() and sha256 is None:
            entry["sha256"] = _sha256_file(path)
        entry.update(extra)
        if not any(item["path"] == entry["path"]
                   and item["role"] == role
                   for item in self.external_inputs):
            self.external_inputs.append(entry)

    def _manifest(self, result_status: str, failed_stage: Optional[str] = None,
                  failed_exit_code: Optional[int] = None,
                  message: str = "") -> Dict[str, Any]:
        files = []
        if self.output_dir.is_dir():
            for path in sorted(self.output_dir.rglob("*")):
                if not path.is_file():
                    continue
                relative = self._relative(path)
                if relative == "manifest.json":
                    continue
                if path.name.startswith(".") and path.name.endswith(".tmp"):
                    continue
                files.append({
                    "path": relative,
                    "size": path.stat().st_size,
                    "sha256": _sha256_file(path),
                    "source": (
                        "preexisting" if relative in self.initial_files
                        else "generated"),
                })
        end_time = dt.datetime.now(dt.timezone.utc)
        for item in self.external_outputs:
            path = Path(item["path"])
            if path.is_file():
                item["sha256"] = _sha256_file(path)
        return {
            "schema_version": 1,
            "invocation": {
                "argv": list(sys.argv),
                "mode": self.args.mode,
                "output_dir": str(self.output_dir),
                "model": "llama2-7b",
                "requested_static_mode": self.args.static_mode,
                "static_mode": self.static_mode,
                "reuse_results": (
                    str(self.reuse_dir) if self.reuse_dir else None),
                "jobs": int(self.args.jobs),
                "seed": 0,
            },
            "environment": self._environment(),
            "repositories": self._repositories(),
            "configs": self._configs(),
            "timestamps": {
                "start_utc": self.start_time.isoformat(),
                "end_utc": end_time.isoformat(),
                "duration_s": (end_time - self.start_time).total_seconds(),
            },
            "stages": self.stages,
            "files": files,
            "external_inputs": self.external_inputs,
            "external_outputs": self.external_outputs,
            "evidence_index": self._evidence_index(),
            "output_containment": (
                self.containment_result or {
                    "status": "not_run",
                    "repos": [],
                    "unavailable": [],
                    "violations": [],
                    "reason": "运行未到达包含性检查阶段",
                }),
            "non_reproducible_fields": _NON_REPRODUCIBLE_FIELDS,
            "result": {
                "status": result_status,
                "failed_stage": failed_stage,
                "failed_exit_code": failed_exit_code,
                "message": message,
            },
        }

    def _write_manifest(self, manifest: Mapping[str, Any]) -> None:
        _atomic_write(
            self.output_dir / "manifest.json",
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    def _write_preflight_log(self, text: str) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write(self.logs_dir / "00_preflight.log", text)

    # --- preflight ---
    def _resolve_paths(self) -> List[str]:
        problems: List[str] = []
        try:
            self.paths = _read_paths()
        except (OSError, ValueError) as exc:
            return [str(exc)]
        genesim_raw = self.paths.get("genesim_root")
        if genesim_raw:
            self.genesim_root = Path(genesim_raw)
        model_dir = self.paths.get("llama2_7b_model_dir")
        if not model_dir:
            problems.append("paths.json 缺少 llama2_7b_model_dir")
        else:
            self.model_config = Path(model_dir) / "config.json"
            if not self.model_config.is_file():
                problems.append(f"缺少模型配置：{self.model_config}")
            else:
                try:
                    _load_json(self.model_config)
                except (OSError, ValueError) as exc:
                    problems.append(f"模型配置无法解析：{self.model_config}：{exc}")
                else:
                    self._add_external_input(self.model_config, "model_config")
        return problems

    def _preflight_common_scripts(self) -> List[str]:
        problems = []
        for script in REQUIRED_SCRIPTS:
            path = REPO_ROOT / script
            if not path.is_file():
                problems.append(f"缺少脚本：{path}")
        if self.genesim_root is None:
            problems.append("paths.json 缺少 genesim_root")
        else:
            for script in GENESIM_REQUIRED_SCRIPTS:
                path = self.genesim_root / script
                if not path.is_file():
                    problems.append(f"缺少脚本：{path}")
        return problems

    def _prompt_trace_paths(self) -> List[Path]:
        if self.genesim_root is None:
            return []
        traces = self.genesim_root / "traces"
        return [
            traces / f"phase_bench_1r_in{input_len}_pad{pad}_out{output_len}.json"
            for input_len, pad, output_len in PROMPT_TRACE_SPECS
        ]

    def _preflight_light(self, path_problems: List[str]) -> List[str]:
        problems = list(path_problems) + self._preflight_common_scripts()
        problems.extend(self._preflight_inputs())
        if not self.reuse_dir or not self.reuse_dir.is_dir():
            problems.append(f"复用结果目录不存在：{self.reuse_dir}")
            return problems
        for name in CAPACITY_FILES:
            source = self.reuse_dir / name
            if not source.is_file():
                problems.append(f"缺少容量表：{source}")
            else:
                self._add_external_input(source, "capacity_table")
        lane_table, _ = self._report_lane_table()
        expected_lanes = sorted(lane_table)
        lane_dirs = []
        for path in sorted(self.reuse_dir.iterdir()):
            if not path.is_dir():
                continue
            if path.name in ("_logs", "smallgraph", "inputs", "static"):
                continue
            if any((path / marker).is_file() for marker in (
                    "best.json", "sweep.jsonl", "rounds.jsonl",
                    "responses.jsonl", "effective_config.yaml")):
                lane_dirs.append(path)
        lane_by_name = {path.name: path for path in lane_dirs}
        for lane in expected_lanes:
            if lane not in lane_by_name:
                problems.append(
                    f"缺少报告泳道结果：{self.reuse_dir / lane}")
        for lane in MISSING_OPTIONAL_LANES:
            if lane not in lane_by_name:
                self._add_external_input(
                    self.reuse_dir / lane, "missing_external_input",
                    sha256=None,
                    message="报告正文与表格未引用，pp2closedbatch 阶段配置包含但目录缺失")
        for path in lane_dirs:
            classification = _classify_lane(path)
            status = classification["status"]
            if status in ("missing", "invalid"):
                problems.append(
                    f"泳道 {path.name} 不可复用：" +
                    "；".join(classification.get("problems", [])))
                continue
            if status == "capacity_rejected":
                self._add_external_input(
                    path, "capacity_rejected", sha256=None,
                    source_file=str(classification["source_file"]),
                    reason=classification.get("failure", ""))
                continue
            for file_path in _lane_files(path, classification):
                self._add_external_input(file_path, "lane_artifact")
        return problems

    def _report_lane_table(
            self) -> Tuple[Dict[str, Tuple[Path, Dict[str, Any]]], List[str]]:
        if self._lane_table_cache is not None:
            return self._lane_table_cache
        configured = _scan_configured_lanes()
        table: Dict[str, Tuple[Path, Dict[str, Any]]] = {}
        problems: List[str] = []
        for lane in sorted(REPORT_LANES):
            path = configured.get(lane)
            if path is None:
                problems.append(
                    f"缺少报告泳道配置：{lane}（examples/tune 下没有对应 output.dir）")
                continue
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError) as exc:
                problems.append(f"报告泳道配置无法解析：{path}：{exc}")
                continue
            if not isinstance(data, dict):
                problems.append(f"报告泳道配置必须是映射：{path}")
                continue
            table[lane] = (path, data)
        self._lane_table_cache = (table, problems)
        return self._lane_table_cache

    def _executed_full_stages(self) -> List[str]:
        if self.args.lanes:
            return list(self.lane_stages or [])
        return list(DEFAULT_FULL_LANE_STAGES)

    def _plan_stage_outputs(self, stage: str, env_key: str
                            ) -> Tuple[List[str], List[str]]:
        """按脚本只读规划模式读取阶段输出；非零退出并入预检问题。"""
        env = dict(self.base_env)
        env[env_key] = "1"
        code, stdout, stderr = _command_run(
            ["bash", "scripts/run_phase_bench.sh", stage], REPO_ROOT, env)
        if code != 0:
            tail = (stderr or stdout).strip()[-500:]
            return [], [f"阶段 {stage} 只读规划失败：{tail}"]
        return [line for line in stdout.splitlines() if line.strip()], []

    def _stage_config_entries(self) -> Tuple[
            Dict[str, Tuple[str, Path, Dict[str, Any]]], List[str]]:
        """从本次实际执行的阶段与可选泳道派生阶段配置并解析。"""
        if self._stage_config_cache is not None:
            return self._stage_config_cache
        entries: Dict[str, Tuple[str, Path, Dict[str, Any]]] = {}
        problems: List[str] = []
        planned: List[Tuple[str, Path]] = []
        if self.args.mode == "full":
            for stage in self._executed_full_stages():
                lines, stage_problems = self._plan_stage_outputs(
                    stage, "CEVA_LIST_CONFIGS")
                problems.extend(stage_problems)
                if stage_problems:
                    continue
                for line in lines:
                    if "\t" not in line:
                        problems.append(
                            f"阶段 {stage} 规划输出行缺少制表符：{line!r}")
                        continue
                    kind, raw = line.split("\t", 1)
                    kind = kind.strip()
                    if kind == "strategy_sidecar":
                        continue
                    if kind not in (
                            "tune_config", "sweep_config", "strategy_config"):
                        problems.append(
                            f"阶段 {stage} 规划输出行类型未知："
                            f"{kind!r}（{line!r}）")
                        continue
                    if not raw.strip():
                        problems.append(
                            f"阶段 {stage} 规划输出行缺少配置路径：{line!r}")
                        continue
                    path = Path(raw.strip())
                    if not path.is_absolute():
                        path = REPO_ROOT / path
                    planned.append((stage, path))
            if not self.args.lanes:
                for relative in DIRECT_FULL_TUNE_CONFIGS:
                    planned.append(("tune_pipeline", REPO_ROOT / relative))
        configured = _scan_configured_lanes()
        for lane in MISSING_OPTIONAL_LANES:
            path = configured.get(lane)
            if path is None:
                problems.append(f"缺少报告泳道配置：{lane}")
            else:
                planned.append((lane, path))
        for label, path in planned:
            key = str(path.resolve())
            if key in entries:
                continue
            if not path.is_file():
                problems.append(f"阶段 {label} 缺少泳道配置：{path}")
                continue
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError) as exc:
                problems.append(f"阶段 {label} 泳道配置无法解析：{path}：{exc}")
                continue
            if not isinstance(data, dict):
                problems.append(f"阶段 {label} 泳道配置必须是映射：{path}")
                continue
            entries[key] = (_config_lane_name(path, data), path, data)
        self._stage_config_cache = (entries, problems)
        return self._stage_config_cache

    def _all_lane_configs(self) -> Tuple[
            Dict[str, Tuple[str, Path, Dict[str, Any]]], List[str]]:
        lane_table, lane_problems = self._report_lane_table()
        entries: Dict[str, Tuple[str, Path, Dict[str, Any]]] = {}
        for lane, (path, data) in lane_table.items():
            entries[str(path.resolve())] = (lane, path, data)
        stage_entries, stage_problems = self._stage_config_entries()
        problems = list(lane_problems) + list(stage_problems)
        for key, value in stage_entries.items():
            entries.setdefault(key, value)
        return entries, problems

    def _preflight_inputs(self, exempt_traces: Optional[set] = None
                          ) -> List[str]:
        """统一核对基础配置、泳道配置、画像与配置内引用的只读输入。"""
        problems: List[str] = []
        if self.genesim_root is None:
            return problems
        exempt = exempt_traces or set()
        self._frozen_files = []
        base_config = self.genesim_root / "conf" / "ceva_64core_4e.yaml"
        base_data: Dict[str, Any] = {}
        if not base_config.is_file():
            problems.append(f"缺少基础配置：{base_config}")
        else:
            try:
                loaded = yaml.safe_load(
                    base_config.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError) as exc:
                problems.append(f"基础配置无法解析：{base_config}：{exc}")
            else:
                if not isinstance(loaded, dict):
                    problems.append(f"基础配置必须是映射：{base_config}")
                else:
                    base_data = loaded
                    self._add_external_input(base_config, "base_config")
        if base_data:
            base_label = f"基础配置 {base_config.name}"
            system_section = _mapping_section(
                base_data, "system", base_label, problems)
            scheduler_section = _mapping_section(
                base_data, "scheduler", base_label, problems)
            power = base_data.get("power")
            if power is not None and not isinstance(power, dict):
                problems.append(
                    f"基础配置 {base_config.name} 的 power 必须是映射")
            elif isinstance(power, dict):
                enabled = power.get("enabled", False)
                if "enabled" in power and not isinstance(enabled, bool):
                    problems.append(
                        f"基础配置 {base_config.name} 的 power.enabled "
                        "必须是布尔值")
                raw = power.get("coefficients_file")
                if enabled is True:
                    pim_type = (
                        str(system_section.get("pim_type", ""))
                        if system_section is not None else None)
                    if pim_type is not None and pim_type.upper() != "CEVA-NPM":
                        problems.append(
                            f"基础配置 {base_config.name} 的 power.enabled "
                            "仅支持 CEVA-NPM 场景")
                    if not isinstance(raw, str) or not raw.strip():
                        problems.append(
                            f"基础配置 {base_config.name} 的 "
                            "power.coefficients_file 必须是非空字符串路径")
                    else:
                        coefficients_path = Path(raw)
                        if not coefficients_path.is_absolute():
                            coefficients_path = (
                                self.genesim_root / coefficients_path)
                        if not coefficients_path.is_file():
                            problems.append(
                                f"缺少功耗系数文件：{coefficients_path}")
                        else:
                            try:
                                coefficients_data = yaml.safe_load(
                                    coefficients_path.read_text(
                                        encoding="utf-8")) or {}
                            except (OSError, yaml.YAMLError) as exc:
                                problems.append(
                                    f"功耗系数文件无法解析："
                                    f"{coefficients_path}：{exc}")
                            else:
                                if not isinstance(coefficients_data, dict):
                                    problems.append(
                                        f"功耗系数文件必须是映射："
                                        f"{coefficients_path}")
                                else:
                                    self._add_external_input(
                                        coefficients_path,
                                        "power_coefficients")
                elif raw is not None and (
                        not isinstance(raw, str) or not raw.strip()):
                    problems.append(
                        f"基础配置 {base_config.name} 的 "
                        "power.coefficients_file 必须是非空字符串路径")
        for relative in REQUIRED_PROFILES:
            path = REPO_ROOT / relative
            if not path.is_file():
                problems.append(f"缺少硬件画像：{path}")
                continue
            try:
                data = _load_json(path)
            except (OSError, ValueError) as exc:
                problems.append(f"硬件画像无法解析：{path}：{exc}")
                continue
            if not isinstance(data, dict):
                problems.append(f"硬件画像必须是对象：{path}")
                continue
            self._add_external_input(path, "hardware_profile")
        configs, config_problems = self._all_lane_configs()
        problems.extend(config_problems)
        checked_counters: Set[Path] = set()

        def check_device_counters(record: Any, stage: str, label: str) -> None:
            for counters in _device_counter_entries(record):
                raw_path = counters.get("path")
                declared = counters.get("sha256")
                if not isinstance(raw_path, str) or not raw_path.strip():
                    problems.append(
                        f"{label} 的 device_counters.path 必须是非空路径")
                    continue
                counter_path = Path(raw_path)
                if not counter_path.is_file():
                    problems.append(f"{label} 缺少设备计数文件：{counter_path}")
                    continue
                try:
                    content = counter_path.read_bytes()
                except OSError as exc:
                    problems.append(
                        f"{label} 设备计数文件不可读：{counter_path}：{exc}")
                    continue
                if not isinstance(declared, str) or not re.fullmatch(
                        r"[0-9a-fA-F]{64}", declared):
                    problems.append(
                        f"{label} 的 device_counters.sha256 非法：{declared!r}")
                    continue
                if hashlib.sha256(content).hexdigest() != declared.lower():
                    problems.append(
                        f"{label} 设备计数文件摘要不一致：{counter_path}")
                    continue
                parsed, error = _parse_device_counters(
                    content.decode("utf-8", errors="replace"))
                if error is not None:
                    problems.append(
                        f"{label} 设备计数文件无法解析：{counter_path}：{error}")
                    continue
                if stage not in parsed:
                    problems.append(
                        f"{label} 设备计数文件缺 {stage} 档计数：{counter_path}")
                    continue
                if counter_path not in checked_counters:
                    checked_counters.add(counter_path)
                    self._add_external_input(counter_path, "device_counters")

        base_vdf: Mapping[str, Any] = {}
        if base_data and scheduler_section is not None:
            loaded_vdf = _mapping_section(
                scheduler_section, "vendor_device_factors",
                f"基础配置 {base_config.name}.scheduler", problems)
            if loaded_vdf is not None:
                base_vdf = loaded_vdf
        for stage, record in base_vdf.items():
            record_label = (
                f"基础配置 {base_config.name}.scheduler."
                f"vendor_device_factors.{stage}")
            if not isinstance(record, dict):
                problems.append(f"{record_label} 必须是映射")
                continue
            check_device_counters(record, str(stage), record_label)
        frozen_seen: Set[str] = set()

        def add_frozen(path: Path) -> None:
            key = str(path)
            if key not in frozen_seen:
                frozen_seen.add(key)
                self._frozen_files.append(path)

        for key in sorted(configs):
            label, config_path, data = configs[key]
            lane_label = f"泳道 {label}（{config_path}）"
            self._add_external_input(config_path, "lane_config")
            model_section = _mapping_section(
                data, "model", lane_label, problems)
            simulation = _mapping_section(
                data, "simulation", lane_label, problems)
            profile_section = _mapping_section(
                data, "profile", lane_label, problems)
            if model_section is None or simulation is None \
                    or profile_section is None:
                continue
            vdf = _mapping_section(
                simulation, "vendor_device_factors",
                f"{lane_label}.simulation", problems)
            if vdf is not None:
                for stage, record in vdf.items():
                    record_label = (
                        f"{lane_label}.simulation."
                        f"vendor_device_factors.{stage}")
                    if not isinstance(record, dict):
                        problems.append(f"{record_label} 必须是映射")
                        continue
                    check_device_counters(record, str(stage), record_label)
            trace_section = _mapping_section(
                model_section, "trace", f"{lane_label}.model", problems)
            trace = (
                None if trace_section is None else _optional_string(
                    trace_section, "path", f"{lane_label}.model.trace",
                    problems))
            if trace:
                resolved = _resolve_geneism_path(
                    trace, config_path, self.genesim_root)
                if str(resolved.resolve()) not in exempt:
                    if not resolved.is_file():
                        problems.append(f"泳道 {label} 缺少轨迹：{resolved}")
                    else:
                        add_frozen(resolved)
            sidecar = _optional_string(
                simulation, "vendor_phase_file",
                f"{lane_label}.simulation", problems)
            if sidecar:
                resolved = _resolve_geneism_path(
                    sidecar, config_path, self.genesim_root)
                if not resolved.is_file():
                    problems.append(f"泳道 {label} 缺少 sidecar：{resolved}")
                else:
                    add_frozen(resolved)
            profile = _optional_string(
                profile_section, "path", f"{lane_label}.profile", problems)
            if profile:
                resolved = (config_path.parent / profile).resolve()
                if not resolved.is_file():
                    problems.append(f"泳道 {label} 缺少硬件画像：{resolved}")
                else:
                    self._add_external_input(resolved, "hardware_profile")
        return problems

    def _resolve_lanes(self) -> Tuple[Optional[List[str]], List[str]]:
        if not self.args.lanes:
            return None, []
        requested = [stage.strip() for stage in self.args.lanes.split(",")
                     if stage.strip()]
        task_map = _stage_task_map(
            REPO_ROOT / "scripts" / "run_phase_bench.sh")
        if not task_map:
            return requested, [
                "无法从 scripts/run_phase_bench.sh 解析阶段表 STAGE_TASKS"]
        unknown = [stage for stage in requested if stage not in task_map]
        if unknown:
            return requested, [
                "未知泳道阶段：" + ", ".join(unknown)
                + f"（可选：{', '.join(sorted(task_map))}）"]
        sweep_stages = _sweep_dependent_stages(task_map)
        resolved: List[str] = []
        problems: List[str] = []
        for stage in requested:
            if stage in sweep_stages:
                if "baseline" not in task_map:
                    problems.append(
                        f"阶段 {stage} 依赖 baseline 阶段，但脚本未登记该前置")
                    continue
                if "baseline" not in resolved:
                    resolved.append("baseline")
            if stage not in resolved:
                resolved.append(stage)
        return resolved, problems

    def _regenerate_input_stages(self) -> List[str]:
        stages: List[str] = []
        for stage in (*EXPORT_STAGES, *self._executed_full_stages()):
            if stage not in stages:
                stages.append(stage)
        return stages

    def _preflight_regenerate_inputs(self) -> List[str]:
        problems: List[str] = []
        roles = {
            "profile_json": "analyzer_profile",
            "main_log": "analyzer_log",
            "base_table": "derived_table",
            "decode_table": "derived_table",
        }
        found_any = False
        registered: Set[Tuple[str, Path]] = set()
        for stage in self._regenerate_input_stages():
            lines, stage_problems = self._plan_stage_outputs(
                stage, "CEVA_LIST_INPUTS")
            if stage_problems:
                problems.extend(
                    f"无法从 scripts/run_phase_bench.sh 列出策略只读输入：{p}"
                    for p in stage_problems)
                continue
            for line in lines:
                if "\t" not in line:
                    problems.append(
                        f"策略只读输入规划行缺少制表符：{line!r}")
                    continue
                kind, raw_path = line.split("\t", 1)
                kind = kind.strip()
                role = roles.get(kind)
                if role is None:
                    problems.append(
                        f"策略只读输入规划行类型未知：{kind!r}（{line!r}）")
                    continue
                if not raw_path.strip():
                    problems.append(
                        f"策略只读输入规划行缺少路径：{line!r}")
                    continue
                found_any = True
                path = Path(raw_path.strip())
                if not path.is_file():
                    problems.append(f"缺少策略只读输入（{kind}）：{path}")
                    continue
                if kind in ("profile_json", "base_table", "decode_table"):
                    try:
                        _load_json(path)
                    except (OSError, ValueError) as exc:
                        problems.append(
                            f"策略只读输入无法解析（{kind}）：{path}：{exc}")
                        continue
                else:
                    try:
                        path.read_text(encoding="utf-8")
                    except (OSError, UnicodeDecodeError) as exc:
                        problems.append(
                            f"策略只读输入不可读（{kind}）：{path}：{exc}")
                        continue
                if (role, path) not in registered:
                    registered.add((role, path))
                    self._add_external_input(path, role)
        if not found_any:
            problems.append(
                "scripts/run_phase_bench.sh 未列出任何策略只读输入")
        return problems

    def _preflight_full(self, path_problems: List[str]) -> List[str]:
        problems = list(path_problems) + self._preflight_common_scripts()
        self.lane_stages, lane_problems = self._resolve_lanes()
        problems.extend(lane_problems)
        requested_mode = self.args.static_mode
        exempt_traces = (
            {str(path.resolve()) for path in self._prompt_trace_paths()}
            if requested_mode == "regenerate" else None)
        config_problems = self._preflight_inputs(exempt_traces)
        problems.extend(config_problems)
        for path in self._frozen_files:
            self._add_external_input(path, "frozen_input")
        if requested_mode == "regenerate":
            workspace_raw = self.paths.get("ceva_workspace")
            if not workspace_raw:
                problems.append("paths.json 缺少 ceva_workspace")
            else:
                workspace = Path(workspace_raw)
                if not workspace.is_dir():
                    problems.append(f"厂商工作区不存在：{workspace}")
                else:
                    for relative in VENDOR_REQUIRED_SCRIPTS:
                        script = workspace / relative
                        if not script.is_file():
                            problems.append(f"缺少厂商脚本：{script}")
                    for bundle in REGENERATE_BUNDLES:
                        manifest = workspace / "bundles" / bundle / "bundle.json"
                        if not manifest.is_file():
                            problems.append(f"缺少图包清单：{manifest}")
                            continue
                        try:
                            payload = _load_json(manifest)
                        except (OSError, ValueError) as exc:
                            problems.append(f"图包清单无法解析：{manifest}：{exc}")
                            continue
                        if not payload.get("generation_digest"):
                            problems.append(
                                f"图包清单缺 generation_digest：{manifest}")
                    problems.extend(self._preflight_regenerate_inputs())
            self.static_mode = "regenerate"
        else:
            frozen_failure = any(
                "缺少轨迹" in p or "缺少 sidecar" in p
                or "缺少硬件画像" in p for p in config_problems)
            if requested_mode == "auto" and frozen_failure:
                problems.append(
                    "冻结静态输入校验失败：可显式使用 "
                    "--static-mode regenerate 重新生成")
                self.static_mode = "auto"
            else:
                self.static_mode = "reuse"
        return problems

    # --- stages ---
    def _run_stage(self, name: str, report_table: str, argv: List[str],
                   cwd: Path, env: Optional[Mapping[str, str]] = None,
                   expected_status: str = "success") -> bool:
        index = len(self.stages) + 1
        log_path = self.logs_dir / f"{index:02d}_{name}.log"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        start_iso = _utc_now()
        start_clock = time.time()
        header = (
            f"argv: {json.dumps(argv, ensure_ascii=False)}\n"
            f"cwd: {cwd}\n"
            f"start_utc: {start_iso}\n\n")
        run_env = dict(self.base_env)
        if env:
            run_env.update(env)
        try:
            code, stdout, stderr = _command_run(argv, cwd, run_env)
        except OSError as exc:
            code, stdout, stderr = 127, "", f"{exc}\n"
        duration = time.time() - start_clock
        end_iso = _utc_now()
        footer = (
            f"\n\nexit_code: {code}\n"
            f"duration_s: {duration:.6f}\n"
            f"end_utc: {end_iso}\n")
        _atomic_write(log_path, header + stdout + stderr + footer)
        status = "success" if code == 0 else "failed"
        if expected_status == "capacity_rejected" and code != 0:
            status = "capacity_rejected"
        self.stages.append({
            "name": name,
            "report_table": report_table,
            "argv": argv,
            "cwd": str(cwd),
            "start_utc": start_iso,
            "end_utc": end_iso,
            "duration_s": duration,
            "exit_code": code,
            "log": self._relative(log_path),
            "expected_status": expected_status,
            "status": status,
        })
        return code == 0 or (
            expected_status == "capacity_rejected"
            and self._capacity_rejection_recorded(name))

    def _capacity_rejection_recorded(self, name: str) -> bool:
        """核验阶段各泳道均为成功或容量拒绝，且至少有一条容量拒绝。"""
        stage = name
        for prefix in ("lanes_", "lane_"):
            if stage.startswith(prefix):
                stage = stage[len(prefix):]
                break
        lane_names = _stage_lane_names(stage)
        if not lane_names:
            return False
        rejected = False
        for lane_name in lane_names:
            status = _classify_lane(self.phase_root / lane_name)["status"]
            if status == "capacity_rejected":
                rejected = True
            elif status != "success":
                return False
        return rejected

    def _copy_capacity_tables(self) -> None:
        self.phase_root.mkdir(parents=True, exist_ok=True)
        for name in CAPACITY_FILES:
            source = self.reuse_dir / name
            shutil.copy2(source, self.phase_root / name)

    def _write_declared_external_outputs(self) -> None:
        if not self.external_outputs:
            return
        payload = {
            "external_outputs": [
                {"path": item["path"], "role": item.get("role", ""),
                 "reason": item.get("reason", "")}
                for item in self.external_outputs
            ],
        }
        _atomic_write(
            self.output_dir / "inputs" / "declared_external_outputs.json",
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    def _declare_external_output(self, path: Path, role: str, reason: str,
                                 *, static_copy: Optional[str] = None) -> None:
        if any(item["path"] == str(path)
               for item in self.external_outputs):
            return
        entry: Dict[str, Any] = {
            "path": str(path),
            "role": role,
            "reason": reason,
            "sha256": None,
        }
        if static_copy:
            entry["static_copy"] = static_copy
        self.external_outputs.append(entry)
        self.declared_external_paths.add(str(path.resolve()))

    def _regenerate_tune_configs(self) -> List[Path]:
        """按 apply_prefill256_factor.py 的筛选规则列出被回填的泳道配置。"""
        configs: List[Path] = []
        examples = REPO_ROOT / "examples" / "tune"
        for pattern in ("phase_bench_*.yaml", "phase_sweep_*.yaml"):
            for path in sorted(examples.glob(pattern)):
                try:
                    data = yaml.safe_load(
                        path.read_text(encoding="utf-8")) or {}
                except (OSError, yaml.YAMLError):
                    continue
                if not isinstance(data, dict):
                    continue
                simulation = data.get("simulation")
                if isinstance(simulation, dict) \
                        and "vendor_device_factors" in simulation:
                    configs.append(path)
        return configs

    def _plan_stage_sidecars(self, stage: str
                             ) -> Tuple[List[Path], str]:
        env = dict(self.base_env)
        env["CEVA_LIST_SIDECARS"] = "1"
        code, stdout, stderr = _command_run(
            ["bash", "scripts/run_phase_bench.sh", stage], REPO_ROOT, env)
        if code != 0:
            return [], (stderr or stdout).strip()[-300:]
        return [
            Path(line.strip()) for line in stdout.splitlines()
            if line.strip()
        ], ""

    def _derive_regenerate_sidecars(self) -> Tuple[List[Path], List[str]]:
        """从本次执行的阶段与步骤 2 导出阶段规划完整重导代价表集合。"""
        task_map = _stage_task_map(
            REPO_ROOT / "scripts" / "run_phase_bench.sh")
        stages: List[str] = []
        for stage in (*EXPORT_STAGES, *self._executed_full_stages()):
            if stage not in stages:
                stages.append(stage)
        cache: Dict[str, Tuple[List[Path], str]] = {}
        problems: List[str] = []

        def plan(stage: str) -> List[Path]:
            if stage not in cache:
                cache[stage] = self._plan_stage_sidecars(stage)
            return cache[stage][0]

        declared: List[Path] = []
        seen: Set[str] = set()
        for stage in stages:
            if stage not in cache:
                cache[stage] = self._plan_stage_sidecars(stage)
            paths, error = cache[stage]
            if error:
                problems.append(
                    f"无法从 run_phase_bench.sh 列出 {stage} 的代价表："
                    f"{error}")
                continue
            for path in paths:
                if str(path) not in seen:
                    seen.add(str(path))
                    declared.append(path)
        export_stages = list(EXPORT_STAGES)
        covered = {str(path) for stage in export_stages for path in plan(stage)}
        missing = [path for path in declared if str(path) not in covered]
        strategy_only = [
            stage for stage, tasks in task_map.items()
            if tasks and all(task.startswith("strategy:") for task in tasks)
            and stage not in export_stages
        ]
        for stage in sorted(strategy_only):
            if not missing:
                break
            if stage not in cache:
                cache[stage] = self._plan_stage_sidecars(stage)
            paths, error = cache[stage]
            if error:
                continue
            stage_paths = {str(path) for path in paths}
            if not any(str(path) in stage_paths for path in missing):
                continue
            export_stages.append(stage)
            covered = {str(path) for s in export_stages for path in plan(s)}
            missing = [path for path in declared if str(path) not in covered]
        if missing:
            problems.append(
                "无法为重导代价表找到生成阶段：" +
                ", ".join(str(path) for path in missing))
        if not declared and not problems:
            problems.append("run_phase_bench.sh 未声明任何重导代价表")
        self.regenerate_export_stages = export_stages
        return declared, problems

    def _declared_outputs_for_regenerate(self) -> List[str]:
        problems: List[str] = []
        self.regenerated_sidecars, sidecar_problems = (
            self._derive_regenerate_sidecars())
        problems.extend(sidecar_problems)
        for path in self.regenerated_sidecars:
            self._declare_external_output(
                path, "regenerated_sidecar",
                "regenerate 模式重导相位代价表 sidecar")
        self.regenerated_tune_configs = self._regenerate_tune_configs()
        for path in self.regenerated_tune_configs:
            self._declare_external_output(
                path, "tune_config",
                "apply_prefill256_factor.py 原地回填设备对齐系数")
        for path in self._prompt_trace_paths():
            self._declare_external_output(
                path, "prompt_trace", "附录 B 第 6 步生成 prompt 轨迹")
        self._write_declared_external_outputs()
        return problems

    def _lane_env(self, jobs: Optional[int] = None,
                  static_strict: bool = True,
                  export_only: bool = False) -> Dict[str, str]:
        env = {
            "CEVA_PHASE_ROOT": str(self.phase_root),
        }
        if static_strict:
            env["CEVA_STATIC_STRICT"] = "1"
        if export_only:
            env["EXPORT_ONLY"] = "1"
        if jobs is not None:
            env["JOBS"] = str(jobs)
        return env

    def _stage_light(self) -> Optional[Tuple[str, int, int]]:
        self._copy_capacity_tables()
        cfg = str(self.model_config)
        phase = str(self.phase_root)
        reuse = str(self.reuse_dir)
        commands = [
            ("smallgraph", "表 21/附录B 小型通信账本门禁", [
                "python", "scripts/check_comm_small_graph.py",
                "--work-dir", str(self.phase_root / "smallgraph")]),
            ("harvest", "表 19/表 21", [
                "python", "scripts/harvest_phase_results.py",
                "--root", reuse, "-o", f"{phase}/matrix.md"]),
            ("aggregate", "表 19/表 21", [
                "python", "scripts/aggregate_ceva_bench.py",
                "--root", reuse, "--out", f"{phase}/aggregate.json",
                "--roofline-out", f"{phase}/roofline_sweep_input.jsonl"]),
            ("dimm_roofline", "表 11", [
                "python", "scripts/dimm_roofline_sweep.py",
                "--model-config", cfg,
                "--out", f"{phase}/dimm_roofline.md"]),
        ]
        for name, table, argv in commands:
            ok = self._run_stage(name, table, argv, REPO_ROOT)
            if not ok:
                stage = self.stages[-1]
                return name, stage["exit_code"], self._stage_tail(stage)
        # aggregate 写出互证输入后再按统一判据决定是否传给 roofline。
        if not self._run_stage(
                "roofline", "表 21/附录B 步骤 10",
                self._roofline_argv(cfg, self.phase_root / "roofline.md"),
                REPO_ROOT):
            stage = self.stages[-1]
            return "roofline", stage["exit_code"], self._stage_tail(stage)
        return None

    def _roofline_argv(self, cfg: str, out_path: Path) -> List[str]:
        argv = [
            "python", "scripts/tokens_target_roofline.py",
            "--model-config", cfg,
            "--profile", PROFILE_4E,
            "--per-core-bandwidth-gbs", "121.5",
            "--linear-bits", "4", "--lm-head-bits", "8",
            "--activation-bits", "8", "--kv-bits", "8",
        ]
        if self._roofline_needs_sweep_jsonl():
            argv.extend([
                "--sweep-jsonl",
                str(self.phase_root / "roofline_sweep_input.jsonl")])
        argv.extend(["--out", str(out_path)])
        return argv

    def _stage_tail(self, stage: Mapping[str, Any]) -> str:
        log_path = self.output_dir / stage["log"]
        try:
            text = log_path.read_text(encoding="utf-8")
        except OSError:
            return f"阶段 {stage['name']} 失败"
        tail = "\n".join(text.strip().splitlines()[-8:])
        return f"阶段 {stage['name']} 失败：{tail}"

    def _vendor_run_files(self, run_dir: Path) -> List[Tuple[Path, str]]:
        """列出厂商运行目录中需要登记的文件，排除大批量编译与内存镜像。"""
        files: List[Tuple[Path, str]] = []
        for path in sorted(run_dir.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(run_dir).as_posix()
            if relative.startswith("gmls/") \
                    and relative != "gmls/compile_manifest.json":
                continue
            if relative.startswith("ddr_output/") and "_mem_files/" in relative:
                continue
            files.append((path, relative))
        return files

    def _collect_vendor_run_artifacts(self) -> List[str]:
        """复制厂商运行引用产物到 static/<run>/，并逐项登记 external_outputs。"""
        problems: List[str] = []
        workspace_raw = self.paths.get("ceva_workspace")
        if not workspace_raw:
            return problems
        workspace = Path(workspace_raw)
        for spec in VENDOR_COMMAND_SPECS:
            run_name = spec["run_name"]
            run_dir = workspace / "runs" / run_name
            if not run_dir.is_dir():
                problems.append(f"缺少厂商运行目录：{run_dir}")
                continue
            for path, relative in self._vendor_run_files(run_dir):
                role = _vendor_copy_role(relative)
                static_copy = None
                if role is not None:
                    target = self.output_dir / "static" / run_name / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, target)
                    static_copy = f"static/{run_name}/{relative}"
                self._declare_external_output(
                    path.resolve(), role or "vendor_run_artifact",
                    f"厂商运行 {run_name} 产物：{relative}",
                    static_copy=static_copy)
        return problems

    def _copy_regenerated_sidecars(self) -> None:
        target_dir = self.output_dir / "static" / "models"
        for path in self.regenerated_sidecars:
            if path.is_file():
                target_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target_dir / path.name)

    def _snapshot_regenerate_tune_configs(self) -> None:
        target_dir = self.output_dir / "static" / "tune"
        for path in self.regenerated_tune_configs:
            if path.is_file():
                target_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target_dir / path.name)

    def _stage_full(self) -> Optional[Tuple[str, int, int]]:
        phase = str(self.phase_root)
        cfg = str(self.model_config)
        lanes_env = self._lane_env(
            jobs=int(self.args.jobs), static_strict=True)
        if self.static_mode == "regenerate":
            workspace_raw = self.paths.get("ceva_workspace")
            workspace = Path(workspace_raw) if workspace_raw else Path("missing")
            for spec in VENDOR_COMMAND_SPECS:
                argv = [
                    "bash", "-lc",
                    f"cd {workspace} && source env_750.sh && "
                    f"{spec['command']}",
                ]
                if not self._run_stage(
                        spec["name"], spec["report_table"], argv, REPO_ROOT):
                    record = self.stages[-1]
                    return (spec["name"], record["exit_code"],
                            self._stage_tail(record))
            artifact_problems = self._collect_vendor_run_artifacts()
            if artifact_problems:
                return ("vendor_artifacts", 1,
                        "；".join(artifact_problems))
            self.phase_root.mkdir(parents=True, exist_ok=True)
            export_env = self._lane_env(
                static_strict=False, export_only=True)
            for stage in self.regenerate_export_stages:
                name = f"export_{stage}"
                ok = self._run_stage(
                    name, "附录B 步骤 2",
                    ["bash", "scripts/run_phase_bench.sh", stage],
                    REPO_ROOT, env=export_env)
                if not ok:
                    record = self.stages[-1]
                    return name, record["exit_code"], self._stage_tail(record)
            missing_sidecars = [
                str(path) for path in self.regenerated_sidecars
                if not path.is_file()]
            if missing_sidecars:
                return ("regenerate_sidecars", 1,
                        "重导代价表未生成：" + ", ".join(missing_sidecars))
            self._copy_regenerated_sidecars()
            for stage in ("decode", "prefill"):
                derive = [
                    "python", "scripts/derive_prefill256_factor.py",
                    "--stage", stage,
                    "--counters", f"{workspace}/runs/t7_750_dev_kv1024/"
                    "run/performance_counters.txt",
                    "--sidecar", str(self.genesim_root / "models" /
                                     "llama2_7b_vendor_phase_in256_pp32.json"),
                    "--out", f"{phase}/device_factor_{stage}.json",
                ]
                name = f"derive_factor_{stage}"
                if not self._run_stage(name, "附录B 步骤 3", derive, REPO_ROOT):
                    record = self.stages[-1]
                    return name, record["exit_code"], self._stage_tail(record)
                apply_cmd = [
                    "python", "scripts/apply_prefill256_factor.py",
                    "--stage", stage,
                    "--record", f"{phase}/device_factor_{stage}.json",
                ]
                name = f"apply_factor_{stage}"
                if not self._run_stage(name, "附录B 步骤 3", apply_cmd,
                                       REPO_ROOT):
                    record = self.stages[-1]
                    return name, record["exit_code"], self._stage_tail(record)
            self._snapshot_regenerate_tune_configs()
            # 附录 B 步骤 6 四条 prompt 轨迹提前到 all 之前。
            traces = self.genesim_root / "traces"
            self.output_dir.joinpath("traces").mkdir(parents=True, exist_ok=True)
            for input_len, pad, output_len in PROMPT_TRACE_SPECS:
                trace_path = traces / (
                    f"phase_bench_1r_in{input_len}_pad{pad}_out{output_len}.json")
                argv = [
                    "python", "scripts/trace_generator.py", "--fixed",
                    "--num_requests", "1", "--input_len", str(input_len),
                    "--output_len", str(output_len), "--is_prefill", "true",
                    "--padded_query_len", str(pad),
                    "--fixed_arrival_time_ns", "0",
                    "--output", str(trace_path),
                ]
                name = f"trace_{input_len}_{output_len}"
                if not self._run_stage(name, "附录B 步骤 6", argv,
                                       self.genesim_root):
                    record = self.stages[-1]
                    return name, record["exit_code"], self._stage_tail(record)
                if trace_path.is_file():
                    shutil.copy2(
                        trace_path,
                        self.output_dir / "traces" / trace_path.name)

        capacity_commands = []
        for batch in (64, 32, 16, 1, 128):
            capacity_commands.append((
                f"capacity_w4_b{batch}", "表 4/表 6", [
                    "python", "scripts/phase_capacity_table.py",
                    "--pp", "32", "16", "8", "4", "2", "1",
                    "--batch", str(batch), "--residency", "--pad", "256",
                    "--out", f"{phase}/capacity_w4_b{batch}.md"]))
        capacity_commands.append((
            "capacity_fp16_b64", "表 6", [
                "python", "scripts/phase_capacity_table.py",
                "--pp", "32", "16", "8", "4", "2", "1",
                "--batch", "64", "--pad", "256",
                "--profile", PROFILE_1E,
                "--out", f"{phase}/capacity_fp16_b64.md"]))
        capacity_commands.append((
            "capacity_32c_kv8", "表 6", [
                "python", "scripts/phase_capacity_table.py",
                "--num-dpus", "32", "--num-stages", "2", "4", "8",
                "--batch", "64", "--residency", "--pad", "256",
                "--profile", PROFILE_32C,
                "--out", f"{phase}/capacity_32c_kv8.md"]))
        for name, table, argv in capacity_commands:
            if not self._run_stage(name, table, argv, REPO_ROOT):
                record = self.stages[-1]
                return name, record["exit_code"], self._stage_tail(record)

        if not self._run_stage(
            "smallgraph", "表 21/附录B 步骤 5",
            ["python", "scripts/check_comm_small_graph.py",
             "--work-dir", f"{phase}/smallgraph"], REPO_ROOT):
            record = self.stages[-1]
            return "smallgraph", record["exit_code"], self._stage_tail(record)

        if self.args.lanes:
            for stage_name in self.lane_stages or []:
                name = f"lane_{stage_name}"
                expected = (
                    "capacity_rejected"
                    if stage_name in CAPACITY_REJECTION_STAGES else "success")
                ok = self._run_stage(
                    name, "表 7-18", [
                        "bash", "scripts/run_phase_bench.sh", stage_name],
                    REPO_ROOT, env=lanes_env, expected_status=expected)
                if not ok:
                    record = self.stages[-1]
                    return name, record["exit_code"], self._stage_tail(record)
        else:
            lane_commands = [
                ("lanes_all", "表 7-18", [
                    "bash", "scripts/run_phase_bench.sh", "all"], "success"),
                ("lanes_strategypp1", "表 12", [
                    "bash", "scripts/run_phase_bench.sh", "strategypp1"],
                 "capacity_rejected"),
                ("lanes_pp2closedbatch", "表 15c", [
                    "bash", "scripts/run_phase_bench.sh", "pp2closedbatch"],
                 "capacity_rejected"),
                ("lanes_smpuvclosedbatch", "表 15/表 16", [
                    "bash", "scripts/run_phase_bench.sh",
                    "smpuvclosedbatch"], "success"),
                ("lane_closedbatch4_out256", "表 15d", [
                    "python", "scripts/tune_pipeline.py",
                    "--config",
                    "examples/tune/phase_bench_closedbatch4_out256.yaml",
                    "--output-dir", f"{phase}/closedbatch-4-out256"],
                 "success"),
            ]
            for name, table, argv, expected in lane_commands:
                ok = self._run_stage(
                    name, table, argv, REPO_ROOT, env=lanes_env,
                    expected_status=expected)
                if not ok:
                    record = self.stages[-1]
                    return name, record["exit_code"], self._stage_tail(record)

        collect_commands = [
            ("dimm_roofline", "表 11", [
                "python", "scripts/dimm_roofline_sweep.py",
                "--model-config", cfg,
                "--out", f"{phase}/dimm_roofline.md"]),
            ("harvest", "表 19/表 21", [
                "python", "scripts/harvest_phase_results.py",
                "--root", phase, "-o", f"{phase}/matrix.md"]),
            ("aggregate", "表 19/表 21", [
                "python", "scripts/aggregate_ceva_bench.py",
                "--root", phase, "--out", f"{phase}/aggregate.json",
                "--roofline-out", f"{phase}/roofline_sweep_input.jsonl"]),
        ]
        for name, table, argv in collect_commands:
            if not self._run_stage(name, table, argv, REPO_ROOT):
                record = self.stages[-1]
                return name, record["exit_code"], self._stage_tail(record)
        if not self._run_stage(
                "roofline", "表 21/附录B 步骤 10",
                self._roofline_argv(cfg, self.phase_root / "roofline.md"),
                REPO_ROOT):
            record = self.stages[-1]
            return "roofline", record["exit_code"], self._stage_tail(record)
        return None

    def _selected_sweep_stage(self) -> bool:
        if not self.args.lanes:
            return True
        task_map = _stage_task_map(
            REPO_ROOT / "scripts" / "run_phase_bench.sh")
        for stage in self.lane_stages or []:
            if any(task.startswith("sweep:")
                   for task in task_map.get(stage, [])):
                return True
        return False

    def _roofline_needs_sweep_jsonl(self) -> bool:
        if self.args.mode == "full" and not self._selected_sweep_stage():
            return False
        input_path = self.phase_root / "roofline_sweep_input.jsonl"
        if not input_path.is_file():
            return False
        return any(
            line.strip()
            for line in input_path.read_text(encoding="utf-8").splitlines())

    def _artifacts_ok(self) -> List[str]:
        missing = []
        for name in CAPACITY_FILES:
            if not (self.phase_root / name).is_file():
                missing.append(str(self.phase_root / name))
        for name in (
            "matrix.md", "aggregate.json", "roofline_sweep_input.jsonl",
            "dimm_roofline.md", "roofline.md",
        ):
            if not (self.phase_root / name).is_file():
                missing.append(str(self.phase_root / name))
        if not (self.args.mode == "full" and self.args.lanes):
            for entry in self._evidence_index():
                if entry["kind"] == "generated" and entry["status"] == "missing":
                    missing.append(
                        f"证据 {entry['id']}：{entry['path']}")
        if self.static_mode == "regenerate":
            for item in self.external_outputs:
                path = Path(item["path"])
                if not path.is_file():
                    missing.append(f"声明的外部输出未生成：{path}")
        return missing

    def _containment_check(self) -> Dict[str, Any]:
        violations: List[str] = []
        unavailable: List[Dict[str, str]] = []
        repos: List[Dict[str, Any]] = []
        for name, path in self._containment_repos():
            repo = path.resolve()
            before = self.baseline_git.get(name)
            after, error = self._repo_status(path)
            if before is None or after is None:
                reason = (
                    error or self.baseline_git_errors.get(name)
                    or "运行前 git 状态不可用")
                unavailable.append({"repo": name, "reason": reason})
                repos.append({
                    "repo": name, "status": "unavailable",
                    "reason": reason})
                continue
            repos.append({"repo": name, "status": "available"})
            before_set = set(before)
            for line in after:
                if line in before_set:
                    continue
                path_text = line[3:].strip()
                candidate = Path(path_text)
                if not candidate.is_absolute():
                    candidate = (repo / candidate).resolve()
                if str(candidate) in self.declared_external_paths:
                    continue
                if any(
                    self._is_within(candidate, Path(item["path"]).resolve())
                    or self._is_within(
                        Path(item["path"]).resolve(), candidate)
                    for item in self.external_outputs
                ):
                    continue
                violations.append(f"{name}: {line}")
        if violations:
            status = "failed"
        elif unavailable:
            status = "not_run"
        else:
            status = "checked"
        return {
            "status": status,
            "repos": repos,
            "unavailable": unavailable,
            "violations": violations,
        }

    def run(self) -> int:
        if self.args.mode == "light" and not self.args.reuse_results:
            print("错误：--mode light 必须显式传入 --reuse-results",
                  file=sys.stderr)
            return 2
        if self.args.jobs <= 0:
            print("错误：--jobs 必须是正整数", file=sys.stderr)
            return 2
        if self.output_dir.exists() and any(self.output_dir.iterdir()):
            if not self.args.allow_overwrite:
                print(
                    f"错误：输出目录非空且未指定 --allow-overwrite："
                    f"{self.output_dir}", file=sys.stderr)
                return 2
            for child in list(self.output_dir.iterdir()):
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._snapshot_initial_files()
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        if self.args.mode == "light":
            path_problems = self._resolve_paths()
            problems = self._preflight_light(path_problems)
        else:
            path_problems = self._resolve_paths()
            problems = self._preflight_full(path_problems)
        docx_path = REPO_ROOT / REPORT_DOCX
        if docx_path.is_file():
            problems.extend(
                f"报告矩阵校验：{item}"
                for item in check_report_matrix(docx_path))
        if problems:
            self._write_preflight_log(
                "preflight failed:\n" + "\n".join(problems) + "\n")
            self._write_manifest(self._manifest(
                "failed", failed_stage="preflight", failed_exit_code=1,
                message="；".join(problems)))
            for problem in problems:
                print(f"错误：{problem}", file=sys.stderr)
            return 1
        self._write_preflight_log("preflight ok\n")
        self._snapshot_git()
        if self.static_mode == "regenerate":
            problems = self._declared_outputs_for_regenerate()
            if problems:
                message = "；".join(problems)
                self._write_manifest(self._manifest(
                    "failed", failed_stage="declared_outputs",
                    failed_exit_code=1, message=message))
                print(f"错误：{message}", file=sys.stderr)
                return 1
        self.phase_root.mkdir(parents=True, exist_ok=True)
        failure = (
            self._stage_light() if self.args.mode == "light"
            else self._stage_full())
        if failure is not None:
            stage_name, exit_code, message = failure
            self._write_manifest(self._manifest(
                "failed", failed_stage=stage_name,
                failed_exit_code=exit_code, message=message))
            print(f"错误：{message}", file=sys.stderr)
            return 1
        missing = self._artifacts_ok()
        if missing:
            message = "缺少预期产物：" + ", ".join(missing)
            self._write_manifest(self._manifest(
                "failed", failed_stage="artifacts_check",
                failed_exit_code=1, message=message))
            print(f"错误：{message}", file=sys.stderr)
            return 1
        self.containment_result = self._containment_check()
        if self.containment_result["violations"]:
            message = "输出目录外出现未声明改动：" + "; ".join(
                self.containment_result["violations"])
            self._write_manifest(self._manifest(
                "failed", failed_stage="output_containment",
                failed_exit_code=1, message=message))
            print(f"错误：{message}", file=sys.stderr)
            return 1
        self._write_manifest(self._manifest("success"))
        print(f"一键评测完成：{self.output_dir}")
        return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True,
                        help="输出文件夹（必填）")
    parser.add_argument("--mode", choices=("full", "light"), default="full")
    parser.add_argument("--static-mode", choices=("auto", "reuse", "regenerate"),
                        default="auto")
    parser.add_argument("--reuse-results", default=None)
    parser.add_argument("--allow-overwrite", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--lanes", default=None)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    evaluator = Evaluator(args)
    return evaluator.run()


if __name__ == "__main__":
    raise SystemExit(main())
