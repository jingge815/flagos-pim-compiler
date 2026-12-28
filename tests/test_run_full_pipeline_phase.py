"""run_full_pipeline 的 phase 链路两态开关单测（设计 4.4/4.5）。

覆盖：默认态完全不触碰插入步骤、phase 态步骤顺序与成对输入约束、
ceva 后端显式拒绝新开关、E' 临时 conf 写入 vendor 键、sidecar 与 bundle
的 generation_digest 新鲜度核对、仿真后 cost_source 与 gaps 校验。
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path

import pytest

from scripts import run_full_pipeline as rfp
from scripts.run_full_pipeline import ceva_sim_config

# 导入时就留下的真实仿真步骤：夹具会把 rfp.step_e_simulate 换成桩，要在用例里用真实
# 实现的从这里取。
REAL_STEP_E_SIMULATE = rfp.step_e_simulate


def _argv(*extra: str) -> list[str]:
    return ["run_full_pipeline.py", *extra]


def _make_args(*extra: str) -> "argparse.Namespace":
    """按仓库既有测试模式经 sys.argv 构造 args。"""
    old = sys.argv
    sys.argv = _argv(*extra)
    try:
        return rfp.parse_args()
    finally:
        sys.argv = old


def _phase_args(**overrides) -> "argparse.Namespace":
    """构造 phase 态 args：全部输入指向假产物路径。"""
    args = _make_args("--num-stages", "4", "--cost-source", "phase",
                      "--profile-json", "/tmp/fake/profile.json",
                      "--phase-bundle", "/tmp/fake/bundle")
    for key, value in overrides.items():
        # --profile-json 是可重复参数（list）；测试直接注入 str 时归一成单元素
        if key == "profile_json" and isinstance(value, str):
            value = [value]
        setattr(args, key, value)
    return args


def _leaves(mapping: dict, prefix: str = "") -> dict:
    """把嵌套字典摊平成 `a.b.c` 到值的映射，用来逐项比对两份配置。"""
    flat = {}
    for key, value in mapping.items():
        if isinstance(value, dict):
            flat.update(_leaves(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


class TestPhaseSwitch:
    """--cost-source 两态开关（默认 pimmlir，旧链路零变化）。"""

    def test_default_cost_source_is_pimmlir(self):
        args = _make_args("--num-stages", "4")
        assert args.cost_source == "pimmlir"
        assert args.vendor_compile is False
        assert args.profile_json is None
        assert args.phase_bundle is None
        assert args.phase_run_name is None

    def test_default_cost_source_skips_phase_steps(self, monkeypatch):
        # 默认态完全不经过插入步骤：入口函数直接返回 None。
        def _explode(*a, **k):
            raise AssertionError("pimmlir 态不应进入 phase 步骤")
        monkeypatch.setattr(rfp, "_run_phase_cost_steps", _explode)
        assert rfp._maybe_run_phase_steps(
            _make_args("--num-stages", "4"),
            Path("/tmp/logs"), Path("/tmp/genesim"), Path("/tmp/pl.json")
        ) is None

    def test_phase_mode_calls_phase_steps(self, monkeypatch, tmp_path):
        seen = {}

        def _fake(args, log_dir, genesim, placement, models_dir=None):
            seen["called"] = (log_dir, genesim, placement)
            return (tmp_path / "s.json", tmp_path / "b")

        monkeypatch.setattr(rfp, "_run_phase_cost_steps", _fake)
        args = _phase_args()
        result = rfp._maybe_run_phase_steps(
            args, tmp_path / "logs", tmp_path / "genesim",
            tmp_path / "pl.json")
        assert result == (tmp_path / "s.json", tmp_path / "b")
        assert seen["called"] == (tmp_path / "logs", tmp_path / "genesim",
                                  tmp_path / "pl.json")

    def test_ceva_backend_rejects_cost_source_phase(self, monkeypatch,
                                                    tmp_path, capsys):
        # 照「分支不支持某开关就显式报错」先例，防静默忽略。
        monkeypatch.setattr(
            rfp, "run_ceva",
            lambda *a: (_ for _ in ()).throw(AssertionError("不应运行")))
        monkeypatch.setattr(sys, "argv", _argv(
            "--backend", "ceva", "--run-name", "x",
            "--cost-source", "phase", "--log-dir", str(tmp_path)))
        assert rfp.main() == 2
        assert "cost-source phase" in capsys.readouterr().err

    def test_phase_requires_paired_inputs(self, tmp_path):
        args = _phase_args(profile_json=None, phase_bundle=None,
                           vendor_compile=False)
        with pytest.raises(rfp.StepFailed, match="--vendor-compile"):
            rfp._run_phase_cost_steps(args, tmp_path, tmp_path, tmp_path)

    def test_phase_profile_requires_bundle(self, tmp_path):
        # M1 只与产出它的那份 gml 同源：只给 --profile-json 不给 --phase-bundle
        # 必须拒绝，防止拿新导出的 bundle 配旧 profile。
        args = _phase_args(phase_bundle=None, vendor_compile=False)
        with pytest.raises(rfp.StepFailed, match="--phase-bundle"):
            rfp._run_phase_cost_steps(args, tmp_path, tmp_path, tmp_path)

    def test_phase_steps_order_with_vendor_compile(self, monkeypatch,
                                                   tmp_path):
        order = []
        monkeypatch.setattr(rfp, "_phase_export_bundle",
                            lambda a, log_dir, ws: order.append("P1")
                            or tmp_path / "bundle")
        monkeypatch.setattr(
            rfp, "_phase_vendor_compile",
            lambda a, bundle, log_dir, ws: order.append("P2")
            or [(tmp_path / "decode.json", tmp_path / "decode.log"),
                (tmp_path / "prompt.json", tmp_path / "prompt.log")])
        seen = {}

        def _p3(a, bundle, passes, log_dir, genesim, placement, models_dir=None):
            seen["passes"] = passes
            order.append("P3")
            return tmp_path / "sidecar.json"

        monkeypatch.setattr(rfp, "_phase_export_costs", _p3)
        args = _phase_args(vendor_compile=True, phase_run_name="phase_e2e",
                           profile_json=None, phase_bundle=None)
        sidecar, bundle = rfp._run_phase_cost_steps(
            args, tmp_path, tmp_path / "genesim", tmp_path / "pl.json")
        assert order == ["P1", "P2", "P3"]
        # P2 的双档产物逐对传给 P3（decode+prompt 各一份）
        assert seen["passes"] == [
            (tmp_path / "decode.json", tmp_path / "decode.log"),
            (tmp_path / "prompt.json", tmp_path / "prompt.log")]
        assert sidecar == tmp_path / "sidecar.json"
        assert bundle == tmp_path / "bundle"

    def test_phase_vendor_compile_docstring_matches_stage_contract(self):
        # round17 问题4：P2 公开说明不得残留已废止的跨档回退语义
        # （round04 起形状不匹配直接报错），与 select_vendor_stage 契约
        # 同语——用户据说明选择冻结重放档位，旧语义会误导补档决策。
        docstring = rfp._phase_vendor_compile.__doc__
        assert "回退 decode 档" not in docstring
        assert "不跨档回退" in docstring

    def test_phase_vendor_compile_compiles_both_stages(self, tmp_path):
        # 双档贯通（评审 round03 问题 4）：P2 必须同时编 decode 与 prompt
        # 两张图，不再只编 decode 单图。
        workspace = tmp_path / "ws"
        old_dir = workspace / "env" / "gc_w4" / "python" / "raw_profilers"
        old_dir.mkdir(parents=True)
        (old_dir / ("profile_relay2gml_graph_28-10-224941_3746148_1.json")
         ).write_text("{}")
        commands = []

        def _fake_run(cmd, cwd=None, log_path=None):
            commands.append(cmd)
            # 两图各落一份 profile 与可配对的 main.log
            for index, tid in enumerate(("125107557217600",
                                          "133633322034496")):
                slot = workspace / "env" / f"gc_w1{index + 1}" / "python"
                (slot / "raw_profilers").mkdir(parents=True)
                (slot / "raw_profilers" / (
                    f"profile_relay2gml_graph_28-11-091904_4022773_{tid}.json")
                 ).write_text("{}")
                log = slot / "logs" / f"cdnn_net_logger_28_09_19_04_{index}"
                log.mkdir(parents=True)
                (log / "main.log").write_text(f"thread {tid}\n")

        import scripts.run_full_pipeline as rfp_mod
        original = rfp_mod._run
        rfp_mod._run = _fake_run
        try:
            args = _phase_args(vendor_compile=True,
                               phase_run_name="phase_e2e",
                               profile_json=None, phase_bundle=None)
            passes = rfp_mod._phase_vendor_compile(
                args, tmp_path / "bundle", tmp_path, workspace)
        finally:
            rfp_mod._run = original
        assert len(passes) == 2
        graphs = " ".join(("decode/model_layers_0_decode_v2",
                           "prompt/model_layers_0_prompt_v2"))
        assert graphs in commands[0][2]
        assert all(main_log is not None for _, main_log in passes)

    def test_frozen_replay_skips_p1_p2(self, monkeypatch, tmp_path):
        order = []
        monkeypatch.setattr(rfp, "_phase_export_bundle",
                            lambda *a: order.append("P1") or tmp_path)
        monkeypatch.setattr(rfp, "_phase_vendor_compile",
                            lambda *a: order.append("P2") or (None, None))
        monkeypatch.setattr(rfp, "_find_main_log",
                            lambda profile: order.append("log")
                            or tmp_path / "main.log")
        monkeypatch.setattr(
            rfp, "_phase_export_costs",
            lambda a, bundle, passes, log_dir, genesim, placement,
            models_dir=None:
            order.append("P3") or tmp_path / "sidecar.json")
        bundle_dir = tmp_path / "bundle"
        bundle_dir.mkdir()
        profile = tmp_path / "p.json"
        profile.write_text("{}")
        args = _phase_args(vendor_compile=False,
                           profile_json=str(profile),
                           phase_bundle=str(bundle_dir))
        sidecar, _ = rfp._run_phase_cost_steps(
            args, tmp_path, tmp_path, tmp_path / "pl.json")
        assert order == ["log", "P3"]

    def test_frozen_replay_accepts_multiple_stage_profiles(
            self, monkeypatch, tmp_path):
        # 双档冻结重放：两份 --profile-json 逐对定位 main.log 并整批传 P3。
        seen = {}
        monkeypatch.setattr(rfp, "_find_main_log",
                            lambda profile: profile.with_suffix(".log"))
        monkeypatch.setattr(
            rfp, "_phase_export_costs",
            lambda a, bundle, passes, log_dir, genesim, placement,
            models_dir=None:
            seen.setdefault("passes", passes) or tmp_path / "sidecar.json")
        bundle_dir = tmp_path / "bundle"
        bundle_dir.mkdir()
        args = _make_args(
            "--num-stages", "4", "--cost-source", "phase",
            "--profile-json", str(tmp_path / "decode.json"),
            "--profile-json", str(tmp_path / "prompt.json"),
            "--phase-bundle", str(bundle_dir))
        for name in ("decode", "prompt"):
            (tmp_path / f"{name}.json").write_text("{}")
        rfp._run_phase_cost_steps(args, tmp_path, tmp_path,
                                  tmp_path / "pl.json")
        assert seen["passes"] == [
            (tmp_path / "decode.json", tmp_path / "decode.log"),
            (tmp_path / "prompt.json", tmp_path / "prompt.log")]


class TestPhaseHelpers:
    """P2 产物定位、E' 临时 conf、新鲜度与结果校验。"""

    def test_resolve_scenario_maps_profile_tier(self, tmp_path, monkeypatch):
        # 场景解析入口（round04 问题2）：画像 → 同档仿真 conf 经 genesim
        # conf_for_profile 校验；无名 conf 的画像（虚构 2e）直接失败，
        # 不再用两个模块常量自证一致。返回绝对 Path，调用方不得再补目录
        # 前缀（round05 问题1：conf/ 前缀重复拼出 conf/conf/）。
        from genesim_bridge.paths import genesim_root
        root = genesim_root()
        assert rfp.resolve_scenario(
            genesim_root(), rfp.DEFAULT_PROFILE) == root / "conf" / "ceva_64core_4e.yaml"
        assert rfp.resolve_scenario(
            genesim_root(),
            rfp._REPO_ROOT / "contracts/profiles/ceva_64core_1e.json"
        ) == root / "conf" / "ceva_64core_1e.yaml"
        with pytest.raises(rfp.StepFailed, match="解析仿真 conf 失败"):
            rfp.resolve_scenario(
                genesim_root(),
                Path("contracts/profiles/ceva_64core_2e.json"))

    @pytest.fixture()
    def _mocked_pipeline(self, monkeypatch, tmp_path):
        """把重型编译/仿真步骤换成记录桩，让 main() 真实走到配置定位。"""
        seen = {}

        def _record(name, value):
            seen.setdefault(name, []).append(value)
            return value

        monkeypatch.setattr(rfp, "step_a_model_ir",
                            lambda *a, **k: _record("ir", tmp_path / "model.ir"))
        monkeypatch.setattr(rfp, "step_zero_pu_mapping",
                            lambda *a, **k: _record(
                                "plan", tmp_path / "plan.json"))
        monkeypatch.setattr(rfp, "step_bcd_export",
                            lambda *a, **k: _record(
                                "placement", tmp_path / "pl.json"))
        monkeypatch.setattr(rfp, "step_a2_refine_pimir_ir",
                            lambda *a, **k: _record("refine", None))
        monkeypatch.setattr(rfp, "_maybe_run_phase_steps",
                            lambda a, log_dir, genesim, placement, **k:
                            (tmp_path / "sidecar.json", tmp_path / "bundle"))
        monkeypatch.setattr(rfp, "_verify_phase_eval_results",
                            lambda *a, **k: None)
        monkeypatch.setattr(rfp, "step_e_simulate",
                            lambda genesim, config, log_dir, **k: _record(
                                "sim_config", Path(config)) or {
                                "total_time_s": 1.0})
        return seen

    def test_main_default_branch_locates_existing_config(
            self, monkeypatch, tmp_path, _mocked_pipeline):
        # round05 问题1：resolve_scenario 返回含 conf/ 的相对串、主流程又拼
        # genesim/conf/，默认旧链路在仿真前必失败。分支必须真实定位到
        # genesim/conf/ceva_64core_4e.yaml。
        # --log-dir 隔离到 tmp_path：默认工作目录正被并行的流水线使用，
        # 测试写进去会改写它的仿真配置（2026-12-07 实发）。
        monkeypatch.setattr(sys, "argv", _argv(
            "--num-stages", "4", "--log-dir", str(tmp_path / "logs")))
        assert rfp.main() == 0
        sim_config = _mocked_pipeline["sim_config"][-1]
        from genesim_bridge.paths import genesim_root
        assert sim_config.is_file(), f"{sim_config} 不存在"
        assert sim_config.name == "ceva_64core_4e.yaml"

    def test_main_phase_branch_locates_existing_config(
            self, monkeypatch, tmp_path, _mocked_pipeline):
        # phase 新链路同一公共入口定位配置（E' 叠在场景 conf 之上）。
        monkeypatch.setattr(
            sys, "argv", _argv("--num-stages", "4", "--cost-source", "phase",
                               "--profile-json", "/tmp/fake/p.json",
                               "--phase-bundle", "/tmp/fake/bundle",
                               "--log-dir", str(tmp_path / "logs")))
        assert rfp.main() == 0
        sim_config = _mocked_pipeline["sim_config"][-1]
        assert sim_config.is_file(), f"{sim_config} 不存在"
        assert sim_config.name == "ceva_64core_4e.yaml"

    def test_main_1e_branch_locates_existing_config(
            self, monkeypatch, tmp_path, _mocked_pipeline):
        # 1e 画像分支：配置必须落在 genesim/conf/ceva_64core_1e.yaml。
        monkeypatch.setattr(
            sys, "argv", _argv("--num-stages", "4", "--profile",
                               str(rfp._REPO_ROOT
                                   / "contracts/profiles/ceva_64core_1e.json"),
                               "--log-dir", str(tmp_path / "logs")))
        assert rfp.main() == 0
        sim_config = _mocked_pipeline["sim_config"][-1]
        assert sim_config.is_file(), f"{sim_config} 不存在"
        assert sim_config.name == "ceva_64core_1e.yaml"

    def test_main_phase_skip_simulation_still_runs_phase_steps(
            self, monkeypatch, tmp_path, _mocked_pipeline, capsys):
        # round07 问题3：--skip-simulation 只跳过 E′ 仿真，phase 态的
        # P1–P3（sidecar 生成）必须在任何成功返回之前完成——成功输出必须
        # 报告 sidecar 路径，且不执行仿真。
        monkeypatch.setattr(
            sys, "argv", _argv("--num-stages", "4", "--cost-source", "phase",
                               "--skip-simulation",
                               "--profile-json", "/tmp/fake/p.json",
                               "--phase-bundle", "/tmp/fake/bundle",
                               "--log-dir", str(tmp_path / "logs")))
        assert rfp.main() == 0
        out = capsys.readouterr().out
        assert "phase 链路已验证到 sidecar" in out
        assert "sim_config" not in _mocked_pipeline, "skip 时不得执行仿真"

    def test_main_phase_skip_simulation_rejects_missing_phase_inputs(
            self, monkeypatch, tmp_path, capsys):
        # round07 问题3：phase 态缺输入（不存在的 --profile-json/--phase-bundle）
        # 时不得假成功——P1–P3 的输入校验先于任何「链路已验证」输出。
        # 只 mock 重编译步骤，保持 _maybe_run_phase_steps 真实。
        monkeypatch.setattr(rfp, "step_a_model_ir",
                            lambda *a, **k: tmp_path / "model.ir")
        monkeypatch.setattr(rfp, "step_zero_pu_mapping",
                            lambda *a, **k: tmp_path / "plan.json")
        monkeypatch.setattr(rfp, "step_bcd_export",
                            lambda *a, **k: tmp_path / "pl.json")
        monkeypatch.setattr(rfp, "step_a2_refine_pimir_ir",
                            lambda *a, **k: tmp_path / "pimir.ir")
        monkeypatch.setattr(
            sys, "argv", _argv("--num-stages", "4", "--cost-source", "phase",
                               "--skip-simulation",
                               "--profile-json", "/tmp/fake/missing.json",
                               "--phase-bundle", "/tmp/fake/missing-bundle",
                               "--log-dir", str(tmp_path / "logs")))
        assert rfp.main() == 1
        out = capsys.readouterr().err
        assert "冻结重放输入不完整" in out

    def test_main_rejects_phase_with_ab_compare(
            self, monkeypatch, tmp_path, _mocked_pipeline, capsys):
        # round07 问题3：phase 态与 --ab-compare 的对照两侧代价源不一致
        # （ab conf 不叠 vendor sidecar），显式拒绝而不是给出不可解释的比值。
        monkeypatch.setattr(
            sys, "argv", _argv("--num-stages", "4", "--cost-source", "phase",
                               "--ab-compare",
                               "--profile-json", "/tmp/fake/p.json",
                               "--phase-bundle", "/tmp/fake/bundle"))
        assert rfp.main() == 2
        assert "ab-compare" in capsys.readouterr().err

    def test_main_rejects_phase_with_batch_sweep(
            self, monkeypatch, tmp_path, _mocked_pipeline, capsys):
        # phase 态与 batch 扫参的两侧代价源同样不一致（逐档 conf 不叠
        # vendor sidecar），与 ab 对照同款显式拒绝，且不进入任何编译步骤。
        monkeypatch.setattr(
            sys, "argv", _argv("--num-stages", "4", "--cost-source", "phase",
                               "--batch", "2",
                               "--profile-json", "/tmp/fake/p.json",
                               "--phase-bundle", "/tmp/fake/bundle"))
        assert rfp.main() == 2
        assert "batch 扫参" in capsys.readouterr().err
        assert "ir" not in _mocked_pipeline, "拒绝时不得执行任何编译/仿真"

    def test_find_main_log_pairs_by_thread_id(self, tmp_path):
        slot = tmp_path / "env" / "gc_w4" / "python"
        profile_dir = slot / "raw_profilers"
        profile_dir.mkdir(parents=True)
        profile = profile_dir / (
            "profile_relay2gml_graph_29-10-070032_146132_137819537872192.json")
        profile.write_text("{}")
        hit = slot / "logs" / "cdnn_net_logger_29_06_59_35_266538"
        hit.mkdir(parents=True)
        (hit / "main.log").write_text(
            "INFO:{main_l2a.py}: thread 137819537872192\n")
        miss = slot / "logs" / "cdnn_net_logger_28_00_00_00_000000"
        miss.mkdir(parents=True)
        (miss / "main.log").write_text("thread 999\n")
        assert rfp._find_main_log(profile) == hit / "main.log"

    def test_find_main_log_missing_raises(self, tmp_path):
        profile_dir = tmp_path / "raw_profilers"
        profile_dir.mkdir(parents=True)
        profile = profile_dir / (
            "profile_relay2gml_graph_29-10-070032_146132_137819537872192.json")
        profile.write_text("{}")
        (tmp_path / "logs" / "cdnn_net_logger_a").mkdir(parents=True)
        with pytest.raises(rfp.StepFailed, match="main.log"):
            rfp._find_main_log(profile)

    def test_vendor_compile_diff_covers_slot_created_during_compile(
            self, monkeypatch, tmp_path):
        # 厂商脚本按需新建槽目录（compile_gml.py 槽号 10+序号、gc_worker.sh
        # mkdir -p）：after 快照必须重取全量槽，否则新槽里的产物定位失败。
        # 双档编译两张图，新槽各落一份 profile 与可配对的 main.log。
        workspace = tmp_path / "ws"
        old_dir = workspace / "env" / "gc_w4" / "python" / "raw_profilers"
        old_dir.mkdir(parents=True)
        (old_dir / ("profile_relay2gml_graph_28-10-224941_374614_111.json")
         ).write_text("{}")
        tids = ("125107557217600", "133633322034496")

        def _fake_vendor_compile(cmd, cwd=None, log_path=None):
            for index, tid in enumerate(tids):
                slot = workspace / "env" / f"gc_w1{index + 1}" / "python"
                (slot / "raw_profilers").mkdir(parents=True)
                (slot / "raw_profilers" / (
                    f"profile_relay2gml_graph_28-10-225941_3746148_{tid}.json")
                 ).write_text("{}")
                log = slot / "logs" / f"cdnn_net_logger_28_22_49_36_{index}"
                log.mkdir(parents=True)
                (log / "main.log").write_text(f"thread {tid}\n")

        monkeypatch.setattr(rfp, "_run", _fake_vendor_compile)
        args = _phase_args(vendor_compile=True, phase_run_name="phase_e2e",
                           profile_json=None, phase_bundle=None)
        passes = rfp._phase_vendor_compile(
            args, tmp_path / "bundle", tmp_path, workspace)
        assert [profile.name for profile, _ in passes] == [
            f"profile_relay2gml_graph_28-10-225941_3746148_{tid}.json"
            for tid in tids]
        for index, (_, main_log) in enumerate(passes):
            assert main_log.parent.parent == (
                workspace / "env" / f"gc_w1{index + 1}" / "python" / "logs")

    def test_phase_sim_config_sets_vendor_file(self, tmp_path):
        import yaml
        source = tmp_path / "ceva_64core_4e.yaml"
        source.write_text(yaml.safe_dump({"scheduler":
                                          {"compiler_placement_file": "x"}}))
        out = rfp._phase_sim_config(source, tmp_path / "conf",
                                    tmp_path / "vendor.json")
        loaded = yaml.safe_load(out.read_text())
        assert loaded["scheduler"]["vendor_phase_file"] == \
            str(tmp_path / "vendor.json")
        # 原文件不动（临时配置放日志目录的既有约定）
        assert "vendor_phase_file" not in yaml.safe_load(source.read_text())[
            "scheduler"]

    def _freshness_fixture(self, tmp_path, *, sidecar_digest="deadbeef",
                           manifest_digest="deadbeef"):
        genesim = tmp_path / "genesim"
        genesim.mkdir()
        import yaml
        conf_dir = tmp_path / "conf"
        conf_dir.mkdir()
        vendor = genesim / "models" / "vendor_phase.json"
        vendor.parent.mkdir(parents=True)
        vendor.write_text(json.dumps({"provenance": {"gml_bundle": {
            "path": str(tmp_path / "bundle"),
            "generation_digest": sidecar_digest}}}))
        conf = conf_dir / "ceva_64core_4e.yaml"
        conf.write_text(yaml.safe_dump({"scheduler": {
            "vendor_phase_file": str(vendor)}}))
        bundle = tmp_path / "bundle"
        bundle.mkdir()
        (bundle / "bundle.json").write_text(json.dumps(
            {"generation_digest": manifest_digest}))
        return genesim, conf

    def test_verify_vendor_phase_freshness_passes_on_match(self, tmp_path):
        genesim, conf = self._freshness_fixture(tmp_path)
        rfp.verify_vendor_phase_freshness(genesim, conf)

    def test_verify_vendor_phase_freshness_detects_drift(self, tmp_path):
        genesim, conf = self._freshness_fixture(
            tmp_path, manifest_digest="rewritten")
        with pytest.raises(rfp.StepFailed, match="不是同一套"):
            rfp.verify_vendor_phase_freshness(genesim, conf)

    def test_verify_vendor_phase_freshness_noop_without_key(self, tmp_path):
        genesim = tmp_path / "genesim"
        genesim.mkdir()
        conf = tmp_path / "conf.yaml"
        conf.write_text("scheduler:\n  cost_sidecar_file: \"\"\n")
        rfp.verify_vendor_phase_freshness(genesim, conf)

    def _derived_freshness_fixture(self, tmp_path, *,
                                   manifest_digest="c" * 64):
        import hashlib

        def sha(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()

        genesim = tmp_path / "genesim"
        (genesim / "models").mkdir(parents=True)
        bundle = tmp_path / "bundle-vcb2"
        bundle.mkdir()
        (bundle / "bundle.json").write_text(json.dumps(
            {"generation_digest": manifest_digest}))
        base = tmp_path / "base.json"
        base.write_text(json.dumps({"base": 1}))
        decode = tmp_path / "decode.json"
        decode.write_text(json.dumps({"provenance": {
            "gml_bundle": {"path": str(bundle),
                           "generation_digest": manifest_digest}}}))
        derived = {
            "provenance": {
                "gml_bundle": {"path": str(bundle),
                               "generation_digest": manifest_digest},
                "derivation": {
                    "group": 2,
                    "source_base_table": {
                        "path": str(base), "sha256": sha(base)},
                    "source_decode_table": {
                        "path": str(decode), "sha256": sha(decode)},
                },
            }}
        vendor = genesim / "models" / "vendor_phase.json"
        vendor.write_text(json.dumps(derived))
        conf = tmp_path / "conf.yaml"
        conf.write_text("scheduler:\n  vendor_phase_file: "
                        f"\"{vendor}\"\n")
        return genesim, conf, bundle, base, derived

    def test_verify_vendor_phase_freshness_checks_derived_sources(
            self, tmp_path):
        """派生表分别核对 G 行包清单、解码原始表与预填充底表摘要。"""
        genesim, conf, bundle, base, _ = self._derived_freshness_fixture(
            tmp_path)
        rfp.verify_vendor_phase_freshness(genesim, conf)

        manifest = bundle / "bundle.json"
        manifest.write_text(json.dumps({"generation_digest": "d" * 64}))
        with pytest.raises(rfp.StepFailed, match="不是同一套"):
            rfp.verify_vendor_phase_freshness(genesim, conf)

        # 刷新清单摘要后篡改预填充底表，必须由底表摘要检查拦住。
        manifest.write_text(json.dumps({"generation_digest": "c" * 64}))
        base.write_text(json.dumps({"base": 2}))
        with pytest.raises(rfp.StepFailed, match="预填充底表"):
            rfp.verify_vendor_phase_freshness(genesim, conf)

    def test_verify_vendor_phase_freshness_rejects_stale_top_bundle(
            self, tmp_path):
        """派生表顶层包来源与解码原始表记录不一致时直接拒绝。"""
        genesim, conf, bundle, _, derived = self._derived_freshness_fixture(
            tmp_path)
        other = tmp_path / "bundle-old"
        other.mkdir()
        (other / "bundle.json").write_text(json.dumps(
            {"generation_digest": "c" * 64}))
        derived["provenance"]["gml_bundle"] = {
            "path": str(other), "generation_digest": "c" * 64}
        vendor = genesim / "models" / "vendor_phase.json"
        vendor.write_text(json.dumps(derived))
        with pytest.raises(rfp.StepFailed, match="gml_bundle"):
            rfp.verify_vendor_phase_freshness(genesim, conf)

    def test_phase_export_costs_passes_allow_formula(self, tmp_path,
                                                      monkeypatch):
        """P3 导出命令带 --allow-formula：实测块外的末尾 RMSNORM 按同型
        参考折算；不带时该算子进 gaps，主流程的导出以非零退出。"""
        import argparse

        seen = {}
        monkeypatch.setattr(
            rfp, "_run",
            lambda argv, **kwargs: seen.setdefault("argv", argv))
        out = rfp._phase_export_costs(
            argparse.Namespace(), tmp_path,
            [(tmp_path / "m1.json", tmp_path / "main.log")],
            tmp_path, tmp_path, tmp_path / "placement.json")
        assert out.name == "llama2_7b_vendor_phase.json"
        assert "--allow-formula" in seen["argv"]
        assert seen["argv"][:2] == [
            sys.executable, "scripts/export_phase_costs.py"]

    def test_verify_phase_eval_results(self, tmp_path):
        # 完整合法结果包：configured 台账 + 同源输入登记 + 执行图落值 +
        # 空 gaps（round13 问题4 起清单是必需载体，不再是可选证据）。
        results = tmp_path / "results"
        results.mkdir()
        (results / "run_manifest.json").write_text(json.dumps(
            {"inputs": {"vendor_phase": {"path": "/v.json",
                                         "sha256": "a" * 64}},
             "vendor_phase_consumption": {
                 "configured": True, "path": "/v.json", "sha256": "a" * 64,
                 "applied_fields": {"vendor_phase_cycles": 6528},
                 "execution_graph": {"operators": 11236,
                                     "vendor_fields": 10368,
                                     "expanded_shards": 4608},
                 "coverage": {"gaps": 0, "model_operators": 11236},
                  "price_source": {"vendor": 10368, "view": 868,
                                    "formula": 0, "absorbed": 0},
                  "gaps": []}}))
        rfp._verify_phase_eval_results({"cost_source": "vendor_phase"},
                                       results)
        with pytest.raises(rfp.StepFailed, match="cost_source"):
            rfp._verify_phase_eval_results({"cost_source": "pimmlir"},
                                           results)
        (results / "run_manifest.json").write_text(json.dumps(
            {"inputs": {"vendor_phase": {"path": "/v.json",
                                         "sha256": "a" * 64}},
             "vendor_phase_consumption": {
                 "configured": True, "path": "/v.json", "sha256": "a" * 64,
                 "execution_graph": {"vendor_fields": 10368},
                 "coverage": {"gaps": 0},
                 "gaps": [{"op_id": 25}]}}))
        with pytest.raises(rfp.StepFailed, match="gaps"):
            rfp._verify_phase_eval_results({"cost_source": "vendor_phase"},
                                           results)

    def test_verify_phase_eval_results_required_field_contract(
            self, tmp_path):
        """round14 问题4 / round15 问题4：必需字段先于业务判断完整校验。

        评审探针：删除台账 sha256、删除 gaps 与整个 coverage 后校验仍
        通过——「缺失」被真值判断当成「已核对且为空」；round15 再证台账
        path 完全不被读取、coverage.gaps 的 isinstance(int) 接受布尔假值、
        configured 真值判断接受非布尔。参数化删除/置错每个必需字段，
        逐一非零拒绝；真实 replay-results 作合法对照。
        """
        legal = {
            "inputs": {"vendor_phase": {"path": "/v.json",
                                        "sha256": "a" * 64}},
            "vendor_phase_consumption": {
                "configured": True, "path": "/v.json", "sha256": "a" * 64,
                "execution_graph": {"operators": 11236,
                                    "vendor_fields": 10368},
                "coverage": {"gaps": 0, "model_operators": 11236},
                 "price_source": {"vendor": 10368, "view": 868,
                                   "formula": 0, "absorbed": 0},
                 "gaps": []}}

        def mutate(field, value=...):
            import copy
            data = copy.deepcopy(legal)
            ledger = data["vendor_phase_consumption"]
            if field == "ledger_sha256":
                if value is ...:
                    ledger.pop("sha256")
                else:
                    ledger["sha256"] = value
            elif field == "ledger_sha_shape":
                ledger["sha256"] = "short"
            elif field == "entry_sha_shape":
                data["inputs"]["vendor_phase"]["sha256"] = "xyz"
            elif field == "gaps_missing":
                ledger.pop("gaps")
            elif field == "gaps_not_list":
                ledger["gaps"] = 0
            elif field == "coverage_missing":
                ledger.pop("coverage")
            elif field == "coverage_gaps_missing":
                ledger["coverage"] = {}
            elif field == "coverage_gaps_nonzero":
                ledger["coverage"]["gaps"] = 3
            elif field == "vendor_fields_zero":
                ledger["execution_graph"]["vendor_fields"] = 0
            elif field == "vendor_fields_not_int":
                ledger["execution_graph"]["vendor_fields"] = "10368"
            elif field == "ledger_path_missing":
                ledger.pop("path")
            elif field == "ledger_path_mismatch":
                ledger["path"] = "/other.json"
            elif field == "ledger_path_not_string":
                ledger["path"] = 5
            elif field == "entry_path_not_string":
                data["inputs"]["vendor_phase"]["path"] = 5
            elif field == "coverage_gaps_bool":
                ledger["coverage"]["gaps"] = False
            elif field == "configured_truthy":
                ledger["configured"] = "yes"
            elif field == "price_source_missing":
                ledger.pop("price_source")
            elif field == "price_source_not_closed":
                ledger["price_source"]["view"] += 1
            elif field == "model_operators_missing":
                ledger["coverage"].pop("model_operators")
            else:
                raise AssertionError(field)
            return data

        expectations = {
            "ledger_sha256": "sha256",
            "ledger_sha_shape": "sha256",
            "entry_sha_shape": "sha256",
            "gaps_missing": "gaps",
            "gaps_not_list": "gaps",
            "coverage_missing": "coverage",
            "coverage_gaps_missing": "coverage",
            "coverage_gaps_nonzero": "coverage",
            "vendor_fields_zero": "执行图",
            "vendor_fields_not_int": "执行图",
            "ledger_path_missing": "path",
            "ledger_path_mismatch": "path",
            "ledger_path_not_string": "path",
            "entry_path_not_string": "path",
            "coverage_gaps_bool": "coverage",
            "configured_truthy": "configured",
            "price_source_missing": "price_source",
            "price_source_not_closed": "price_source",
            "model_operators_missing": "price_source",
        }
        for field, message in expectations.items():
            results = tmp_path / f"results-{field}"
            results.mkdir()
            (results / "run_manifest.json").write_text(
                json.dumps(mutate(field)))
            with pytest.raises(rfp.StepFailed, match=message):
                rfp._verify_phase_eval_results(
                    {"cost_source": "vendor_phase"}, results)

    def test_verify_phase_eval_results_rejects_pre_price_source_package(
            self):
        # 冻结重放包的 replay-results 是 2026-12-05 的历史产物，台账里没有
        # price_source；结果包契约不静默兼容旧世代，按来源缺失拒绝。真实
        # 合法对照由当前工具链产出的泳道结果承担（见实施文档的验证记录）。
        results = (Path(__file__).resolve().parent.parent
                   / "tests/data/vendor_phase_gt_v2/replay-results")
        summary = json.loads((results / "summary.json").read_text())
        with pytest.raises(rfp.StepFailed, match="price_source"):
            rfp._verify_phase_eval_results(summary, results)

    def test_verify_phase_eval_results_rejects_invalid_workload_digest(
            self, tmp_path):
        """round20 问题1：主流程验收与公开对照共用负载身份判据。

        清单登记的共有负载键摘要形态非法（如两侧同写一个非法同值冒充
        同源）在仿真后验收即失败，不留到对照期。
        """
        manifest = {
            "inputs": {
                "vendor_phase": {"path": "/v.json", "sha256": "a" * 64},
                "request_trace": {"path": "/t.json",
                                  "sha256": "same-invalid"}},
            "vendor_phase_consumption": {
                "configured": True, "path": "/v.json", "sha256": "a" * 64,
                "execution_graph": {"operators": 11236,
                                    "vendor_fields": 10368},
                "coverage": {"gaps": 0, "model_operators": 11236},
                 "price_source": {"vendor": 10368, "view": 868,
                                   "formula": 0, "absorbed": 0},
                 "gaps": []}}
        results = tmp_path / "results"
        results.mkdir()
        (results / "run_manifest.json").write_text(json.dumps(manifest))
        with pytest.raises(rfp.StepFailed, match="request_trace"):
            rfp._verify_phase_eval_results(
                {"cost_source": "vendor_phase"}, results)

    def test_verify_phase_eval_results_binds_expected_sidecar(
            self, tmp_path):
        """round17 问题1：主流程把 P3 产物 sidecar 的内容摘要传入验收。

        仿真结果消费的必须是本次 P3 刚导出的那一份——结果包迁移或换绑
        另一份合法 sidecar 时按摘要拒绝；不传预期（独立工具复用）时保持
        既有契约行为。
        """
        manifest = {
            "inputs": {"vendor_phase": {"path": "/v.json",
                                        "sha256": "a" * 64}},
            "vendor_phase_consumption": {
                "configured": True, "path": "/v.json", "sha256": "a" * 64,
                "execution_graph": {"operators": 11236,
                                    "vendor_fields": 10368},
                "coverage": {"gaps": 0, "model_operators": 11236},
                 "price_source": {"vendor": 10368, "view": 868,
                                   "formula": 0, "absorbed": 0},
                 "gaps": []}}
        results = tmp_path / "results"
        results.mkdir()
        (results / "run_manifest.json").write_text(json.dumps(manifest))
        expected = tmp_path / "vendor_phase.json"
        expected.write_text("another legal sidecar with digest b")
        import hashlib
        digest = hashlib.sha256(expected.read_bytes()).hexdigest()
        with pytest.raises(rfp.StepFailed, match="不同源"):
            rfp._verify_phase_eval_results(
                {"cost_source": "vendor_phase"}, results,
                sidecar_path=expected)
        # 台账登记的就是预期 sidecar 的内容时通过。
        manifest["vendor_phase_consumption"]["sha256"] = digest
        manifest["inputs"]["vendor_phase"]["sha256"] = digest
        (results / "run_manifest.json").write_text(json.dumps(manifest))
        rfp._verify_phase_eval_results(
            {"cost_source": "vendor_phase"}, results,
            sidecar_path=expected)

    def test_verify_phase_eval_results_requires_manifest(self, tmp_path):
        """round13 问题4：缺 run_manifest 的结果包不得判通过。

        评审探针：空结果目录 + summary 自报 cost_source=vendor_phase 被
        直接放行——summary 自报来源不能替代实际消费台账。
        """
        results = tmp_path / "results"
        results.mkdir()
        with pytest.raises(rfp.StepFailed, match="run_manifest"):
            rfp._verify_phase_eval_results(
                {"cost_source": "vendor_phase"}, results)

    def test_verify_phase_eval_results_corrupt_manifest_rejected(
            self, tmp_path):
        results = tmp_path / "results"
        results.mkdir()
        (results / "run_manifest.json").write_text("{ not json")
        with pytest.raises(rfp.StepFailed, match="损坏"):
            rfp._verify_phase_eval_results(
                {"cost_source": "vendor_phase"}, results)

    def test_verify_phase_eval_results_unconfigured_ledger_rejected(
            self, tmp_path):
        # 清单在但没有 configured 台账（或为假）：vendor 通道未进消费面。
        results = tmp_path / "results"
        results.mkdir()
        (results / "run_manifest.json").write_text(json.dumps(
            {"vendor_phase_consumption": {"coverage": {"gaps": []}}}))
        with pytest.raises(rfp.StepFailed, match="configured"):
            rfp._verify_phase_eval_results(
                {"cost_source": "vendor_phase"}, results)

    def test_verify_phase_eval_results_ledger_source_mismatch_rejected(
            self, tmp_path):
        # 台账来源断链：inputs.vendor_phase 缺登记，或摘要与台账不同源。
        results = tmp_path / "results"
        results.mkdir()
        (results / "run_manifest.json").write_text(json.dumps(
            {"vendor_phase_consumption": {
                "configured": True, "path": "/v.json", "sha256": "a" * 64,
                "execution_graph": {"vendor_fields": 10368},
                "coverage": {"gaps": 0, "model_operators": 11236},
                 "price_source": {"vendor": 10368, "view": 868,
                                   "formula": 0, "absorbed": 0},
                 "gaps": []}}))
        with pytest.raises(rfp.StepFailed, match="vendor_phase 输入登记"):
            rfp._verify_phase_eval_results(
                {"cost_source": "vendor_phase"}, results)
        (results / "run_manifest.json").write_text(json.dumps(
            {"inputs": {"vendor_phase": {"path": "/v.json",
                                         "sha256": "b" * 64}},
             "vendor_phase_consumption": {
                 "configured": True, "path": "/v.json", "sha256": "a" * 64,
                 "execution_graph": {"vendor_fields": 10368},
                 "coverage": {"gaps": 0, "model_operators": 11236},
                  "price_source": {"vendor": 10368, "view": 868,
                                    "formula": 0, "absorbed": 0},
                  "gaps": []}}))
        with pytest.raises(rfp.StepFailed, match="不同源"):
            rfp._verify_phase_eval_results(
                {"cost_source": "vendor_phase"}, results)

    def test_verify_phase_eval_results_dead_execution_graph_rejected(
            self, tmp_path):
        # 执行图无落值算子：vendor 通道没有真正生效。
        results = tmp_path / "results"
        results.mkdir()
        (results / "run_manifest.json").write_text(json.dumps(
            {"inputs": {"vendor_phase": {"path": "/v.json",
                                         "sha256": "a" * 64}},
             "vendor_phase_consumption": {
                 "configured": True, "path": "/v.json", "sha256": "a" * 64,
                 "execution_graph": {"operators": 11236,
                                     "vendor_fields": 0},
                 "coverage": {"gaps": 0, "model_operators": 11236},
                  "price_source": {"vendor": 10368, "view": 868,
                                    "formula": 0, "absorbed": 0},
                  "gaps": []}}))
        with pytest.raises(rfp.StepFailed, match="执行图"):
            rfp._verify_phase_eval_results(
                {"cost_source": "vendor_phase"}, results)


class TestReplayPackageFrozenConf:
    """冻结重放包 conf 模板的消费者级验收（round06 问题1/3）。

    模板曾直接复制 v4 全双工历史清单，重放复现的是旧口径而不是当前
    半双工基线。验收走真实消费者：模板链路经 CommLink.from_dict 实例化
    后必须与当前 4e 基础 conf 逐字段同语义；sidecar 快照的硬件/精度域
    必须与模板声明的运行场景一致。
    """

    @staticmethod
    def _comm_link_class():
        import importlib.util

        from genesim_bridge.paths import genesim_root
        genesim_src = str(genesim_root() / "src")
        if genesim_src not in sys.path:
            sys.path.insert(0, genesim_src)
        spec = importlib.util.spec_from_file_location(
            "_genesim_comm_lib_replay",
            genesim_root() / "src" / "backend" / "comm_lib.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.CommLink

    def _template(self):
        import yaml
        return yaml.safe_load(
            (rfp._REPO_ROOT / "tests/data/vendor_phase_gt_v2/conf"
             / "vendor_phase_v4_template.yaml").read_text())

    def test_template_links_match_current_base_conf_semantics(self):
        import yaml

        from genesim_bridge.paths import genesim_root
        CommLink = self._comm_link_class()
        base = yaml.safe_load(
            (genesim_root() / "conf" / "ceva_64core_4e.yaml").read_text())
        template = self._template()
        template_links = {
            link["name"]: CommLink.from_dict(link)
            for link in template["comm_config"]["links"]}
        base_links = {
            link["name"]: CommLink.from_dict(link)
            for link in base["comm_config"]["links"]}
        assert template_links == base_links
        assert all(not link.is_full_duplex
                   for link in template_links.values())

    def test_template_domain_matches_sidecar_snapshot(self):
        snapshot = json.loads(
            (rfp._REPO_ROOT / "tests/data/vendor_phase_gt_v2/snapshot"
             / "llama2_7b_vendor_phase.json").read_text())
        template = self._template()
        hardware = snapshot["provenance"]["hardware_context"]
        assert template["ceva"]["engines_per_core"] == \
            hardware["engines_per_dpu"]
        dtype_bytes = {"float16": 2, "bfloat16": 2, "float32": 4,
                       "int8": 1, "int32": 4}
        # 装载层按 ceva.activation_bits 核对激活位宽，并要求运行时钟等于
        # sidecar 的编译周期；设备系数记录的形状须与档位形状同精度。
        for staged in snapshot["provenance"]["staged_profiles"]:
            assert dtype_bytes[staged["shape"]["dtype"]] == \
                template["ceva"]["activation_bits"] // 8
            assert template["scheduler"]["vendor_device_factors"][
                staged["stage"]]["shape"] == staged["shape"]
        assert template["pim"]["clock_period_ns"] == pytest.approx(
            snapshot["provenance"]["configuration"]["cycle_period_ns"])


class TestMainRelativeInputs:
    """公共入口的相对路径按调用者原始 cwd 一次性规范化（round06 问题7）。

    画像/log 目录/phase 输入是合法的仓内相对路径，不得因子进程切换 cwd
    （genesim）而改变含义；此前相对画像在 resolve_scenario 按 genesim
    cwd 重查而误报不存在，相对 --log-dir 产出相对 conf 再被 step_e 按
    genesim/conf/ 拼接（K4）。
    """

    @pytest.fixture
    def _mocked_pipeline(self, monkeypatch, tmp_path):
        """与 TestScenarioResolution 同款的记录桩（类内 fixture 不跨类）。"""
        seen = {}

        def _record(name, value):
            seen.setdefault(name, []).append(value)
            return value

        monkeypatch.setattr(rfp, "step_a_model_ir",
                            lambda *a, **k: _record("ir", tmp_path / "model.ir"))
        monkeypatch.setattr(rfp, "step_zero_pu_mapping",
                            lambda *a, **k: _record(
                                "plan", tmp_path / "plan.json"))
        monkeypatch.setattr(rfp, "step_bcd_export",
                            lambda *a, **k: _record(
                                "placement", tmp_path / "pl.json"))
        monkeypatch.setattr(rfp, "step_a2_refine_pimir_ir",
                            lambda *a, **k: _record("refine", None))
        monkeypatch.setattr(rfp, "_maybe_run_phase_steps",
                            lambda a, log_dir, genesim, placement, **k:
                            (tmp_path / "sidecar.json", tmp_path / "bundle"))
        monkeypatch.setattr(rfp, "_verify_phase_eval_results",
                            lambda *a, **k: None)
        monkeypatch.setattr(rfp, "step_e_simulate",
                            lambda genesim, config, log_dir, **k: _record(
                                "sim_config", Path(config)) or {
                                "total_time_s": 1.0})
        return seen

    def test_relative_profile_and_log_dir_run_end_to_end(
            self, monkeypatch, tmp_path, _mocked_pipeline):
        monkeypatch.chdir(rfp._REPO_ROOT)
        monkeypatch.setattr(sys, "argv", _argv(
            "--num-stages", "4",
            "--profile", "contracts/profiles/ceva_64core_4e.json",
            "--log-dir", "test-results/tmp-rel-log-round06"))
        assert rfp.main() == 0
        sim_config = _mocked_pipeline["sim_config"][-1]
        assert sim_config.is_file(), f"{sim_config} 不存在"
        assert sim_config.name == "ceva_64core_4e.yaml"

    def test_phase_branch_relative_log_dir_yields_absolute_conf(
            self, monkeypatch, tmp_path, _mocked_pipeline):
        monkeypatch.chdir(rfp._REPO_ROOT)
        monkeypatch.setattr(sys, "argv", _argv(
            "--num-stages", "4", "--cost-source", "phase",
            "--profile-json", "/tmp/fake/p.json",
            "--phase-bundle", "/tmp/fake/bundle",
            "--log-dir", "test-results/tmp-rel-log-round06"))
        assert rfp.main() == 0
        sim_config = _mocked_pipeline["sim_config"][-1]
        # K4 收口：E' 临时 conf 必须是绝对路径，step_e 不再拼 genesim/conf/。
        assert Path(sim_config).is_absolute()
        assert Path(sim_config).is_file()

    def test_phase_inputs_normalized_before_subprocess(
            self, monkeypatch, tmp_path):
        monkeypatch.chdir(rfp._REPO_ROOT)
        seen = {}

        def _fake_steps(args, log_dir, genesim, placement):
            seen["profile_json"] = list(args.profile_json)
            seen["bundle"] = args.phase_bundle
            return tmp_path / "sidecar.json", tmp_path / "bundle"

        monkeypatch.setattr(rfp, "_run_phase_cost_steps", _fake_steps)
        old = sys.argv
        sys.argv = _argv("--num-stages", "4", "--cost-source", "phase",
                         "--profile-json", "tests/data/vendor_phase_gt_v2"
                         "/raw_profilers/profile_relay2gml_graph_26-11-0722"
                         "49_4115628_129527279253312.json")
        try:
            args = rfp.parse_args()
        finally:
            sys.argv = old
        # 直接走 main() 会触发重型步骤；这里只验证规范化发生在
        # _maybe_run_phase_steps 之前（main 内的规范化代码路径）。
        rfp._normalize_input_paths(args)
        assert args.profile_json[0].startswith("/")
        assert args.profile_json[0] == str(
            rfp._REPO_ROOT / "tests/data/vendor_phase_gt_v2/raw_profilers"
            / "profile_relay2gml_graph_26-11-072249_4115628_129527279253312.json")


# Qwen3-32B 的结构参数：只用来让入口按 config 判断切分是否合法，目录里没有权重。
_QWEN3_32B_CONFIG = {
    "model_type": "qwen3",
    "architectures": ["Qwen3ForCausalLM"],
    "hidden_size": 5120,
    "num_hidden_layers": 64,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "intermediate_size": 25600,
    "vocab_size": 151936,
}


class TestModelSwitch:
    """`--model` 选模型：产物文件名与目录由模型名派生，默认模型的每一项都不变。"""

    @pytest.fixture
    def _recording_pipeline(self, monkeypatch, tmp_path):
        """与 TestPhaseHelpers 同款的记录桩，另把各步骤收到的入参一并记下。"""
        seen = {}
        llama_dir, qwen_dir = tmp_path / "llama2-7b", tmp_path / "qwen3-32b"
        monkeypatch.setattr(rfp, "_REPO_ROOT", tmp_path / "repo")
        # 未经 main 直接读步骤函数时，_ACTIVE_STEM 是上一次留下的值：登记下来，
        # main 改写之后用例结束时恢复成默认模型。
        monkeypatch.setattr(rfp, "_ACTIVE_STEM", "llama2_7b")
        monkeypatch.setenv("LLAMA2_7B_MODEL_DIR", str(llama_dir))
        monkeypatch.setenv("QWEN3_32B_MODEL_DIR", str(qwen_dir))

        def _record(name, value):
            def step(*args, **kwargs):
                seen.setdefault(name, []).append((args, kwargs))
                return value
            return step

        monkeypatch.setattr(rfp, "step_a_model_ir",
                            _record("a", tmp_path / "model.ir"))
        monkeypatch.setattr(rfp, "step_zero_pu_mapping",
                            _record("zero", tmp_path / "plan.json"))
        monkeypatch.setattr(rfp, "step_bcd_export",
                            _record("bcd", tmp_path / "pl.json"))
        monkeypatch.setattr(rfp, "step_a2_refine_pimir_ir", _record("a2", None))
        monkeypatch.setattr(rfp, "step_e_simulate",
                            _record("e", {"total_time_s": 1.0}))
        return seen, llama_dir, qwen_dir

    def test_phase_bundle_command_carries_selected_model(
            self, monkeypatch, tmp_path):
        commands = []
        monkeypatch.setattr(
            rfp, "_run", lambda cmd, **kwargs: commands.append(list(cmd)))
        for model in ("qwen3-32b", "llama2-7b"):
            args = _phase_args(
                model=model, vendor_compile=True, phase_run_name=f"phase-{model}",
                profile_json=None, phase_bundle=None)
            rfp._phase_export_bundle(args, tmp_path, tmp_path / "workspace")
        assert "--model" in commands[0]
        assert commands[0][commands[0].index("--model") + 1] == "qwen3-32b"
        assert "--model" not in commands[1]

    def test_qwen_phase_window_matches_bench_sidecar_name(
            self, monkeypatch, tmp_path):
        commands = []
        monkeypatch.setattr(rfp, "_ACTIVE_STEM", "qwen3_32b")
        monkeypatch.setattr(
            rfp, "_run", lambda cmd, **kwargs: commands.append(list(cmd)))
        args = _phase_args(
            model="qwen3-32b", vendor_compile=True, phase_run_name="qwen-in256",
            ceva_max_seq=256, num_dpus=32, num_stages=32,
            profile_json=None, phase_bundle=None)

        rfp._phase_export_bundle(args, tmp_path, tmp_path / "workspace")
        sidecar = rfp._phase_export_costs(
            args, tmp_path / "bundle", [], tmp_path, tmp_path / "genesim",
            tmp_path / "placement.json", tmp_path / "models")

        export_command = commands[0]
        assert export_command[export_command.index("--ceva-max-seq") + 1] == "256"
        assert sidecar.name == "qwen3_32b_vendor_phase_in256_pp32.json"

    def test_phase_window_names_default_model_sidecar_after_lane(
            self, monkeypatch, tmp_path):
        """缺省模型换编译窗口时 sidecar 同样带上窗口与段数，不占用 1024 档的名字。"""
        monkeypatch.setattr(rfp, "_run", lambda cmd, **kwargs: None)
        for window, expected in ((1024, "llama2_7b_vendor_phase.json"),
                                 (256, "llama2_7b_vendor_phase_in256_pp32.json")):
            args = _phase_args(ceva_max_seq=window, num_dpus=32, num_stages=32)
            sidecar = rfp._phase_export_costs(
                args, tmp_path / "bundle", [], tmp_path, tmp_path / "genesim",
                tmp_path / "placement.json", tmp_path / "models")
            assert sidecar.name == expected

    def test_frozen_qwen_phase_costs_use_only_qwen_paths(
            self, monkeypatch, tmp_path):
        import scripts.run_full_pipeline as pipeline

        commands = []
        monkeypatch.setattr(pipeline, "_ACTIVE_STEM", "qwen3_32b")
        monkeypatch.setattr(
            pipeline, "_run", lambda cmd, **kwargs: commands.append(list(cmd)))
        monkeypatch.setattr(
            pipeline, "_find_main_log", lambda profile: profile.with_suffix(".log"))
        bundle = tmp_path / "bundle"
        bundle.mkdir()
        profile = tmp_path / "profile.json"
        profile.write_text("{}")
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        qwen_ir = models_dir / "qwen3_32b_pimir.ir"
        qwen_ir.write_text("{}")
        args = _phase_args(
            model="qwen3-32b", vendor_compile=False,
            profile_json=str(profile), phase_bundle=str(bundle))

        sidecar, _ = pipeline._run_phase_cost_steps(
            args, tmp_path, tmp_path / "genesim", tmp_path / "placement.json",
            models_dir)

        assert sidecar == models_dir / "qwen3_32b_vendor_phase.json"
        flattened = [str(part) for command in commands for part in command]
        assert str(qwen_ir) in flattened
        assert not any("llama2_7b" in part for part in flattened)

    def test_export_gml_loads_selected_qwen(self, monkeypatch, tmp_path):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from scripts import export_gml

        model_dir = tmp_path / "qwen3"
        config = Qwen3Config(
            hidden_size=64, intermediate_size=128, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            vocab_size=128, max_position_embeddings=128,
        )
        Qwen3ForCausalLM(config).save_pretrained(model_dir)
        monkeypatch.setenv("QWEN3_32B_MODEL_DIR", str(model_dir))

        loaded = export_gml._load_model(None, "qwen3-32b")

        assert type(loaded) is Qwen3ForCausalLM
        assert loaded.dtype == torch.float32
        assert loaded.model.layers[0].self_attn.q_norm is not None
        assert loaded.model.layers[0].self_attn.k_norm is not None

    @staticmethod
    def _ceva_tokens_bin(tokens, model="qwen3-32b") -> bytes:
        return struct.pack(f"<{len(tokens)}{rfp.CEVA_TOKEN_FORMAT[model]}", *tokens)

    @staticmethod
    def _ceva_fake_input(model, name="hidden_states.bin") -> bytes:
        """输入生成脚本为某个模型落下的输入文件内容；登记基线运行用的输入也是它。"""
        return f"input of {model}: {name}".encode()

    @staticmethod
    def _ceva_workspace(monkeypatch, tmp_path, model, *, empty=(), register=True,
                        tokens=(13, 29902, 626),
                        baseline=("hidden_states.bin", "index.bin")):
        """厂商工作区替身：某个模型登记的运行资产都是非空文件，token 基线里是 3 个 token，
        登记基线运行的 inputs 下放着 baseline 点名的输入文件。

        register 为真时把替身文件的内容摘要登记进 CEVA_ASSET_SHA256，相当于厂商侧交付、
        本仓核对之后登记；empty 点名的资产留成空文件。
        """
        import dataclasses

        workspace = tmp_path / f"workspace-{model}"
        assets = rfp.CEVA_RUN_ASSETS[model]
        digests = {}
        for field in dataclasses.fields(assets):
            if field.name == "require_token_match":
                continue
            path = workspace / getattr(assets, field.name)
            path.parent.mkdir(parents=True, exist_ok=True)
            content = b"" if field.name in empty else (
                TestModelSwitch._ceva_tokens_bin(tokens, model)
                if field.name == "baseline_tokens"
                else f"asset of {model}: {field.name}\n".encode())
            path.write_bytes(content)
            digests[field.name] = hashlib.sha256(content).hexdigest()
        baseline_inputs = workspace / Path(assets.baseline_tokens).parents[1] / "inputs"
        baseline_inputs.mkdir(parents=True, exist_ok=True)
        for name in baseline:
            (baseline_inputs / name).write_bytes(TestModelSwitch._ceva_fake_input(model, name))
        if register:
            monkeypatch.setattr(rfp, "CEVA_ASSET_SHA256",
                                {**rfp.CEVA_ASSET_SHA256, model: digests})
        return workspace

    @staticmethod
    def _fake_vendor_run(commands, workspace, model, *, tokens=None, verdict="fresh",
                         runner=None, input_file=None, swap_asset=None,
                         output="fresh", step_runner="ok", progress="ok", inputs="ok",
                         layout="ok"):
        """代替子进程：导出只记命令并落一份图包清单；输入生成脚本与厂商入口脚本像真实脚本那样
        往运行目录落产物。

        tokens 是仿真的输出 token（缺省与基线相同）；verdict 取 stale 时这次不写判定报告，
        由用例事先放一份旧的；runner 与 input_file 改写运行实际加载的 runner 和 DDR 布局
        引用的输入；swap_asset 点名的资产在运行期间被改写；output 取 stale 时输出 token
        文件的修改时间早于启动时刻；step_runner 只对级联分支有效，取 missing 时不留加载
        记录、取 wrong 时记录指向另一个内容的段式 runner；progress 取 other 时运行自己的
        进度记录与输出对不上（单核是运行记录里的 decode 步数，级联是 state.json 里的
        head 段数）。inputs 只对输入生成有效：取 stale 时输入文件的修改时间在一小时前
        （已有普通目录但输入陈旧），取 other_model 时输入被换成别的模型的内容，取
        other_generator 时生成脚本按另一个模型生成输入，取 symlink 时不生成输入、把运行
        目录的 inputs 软链到归档运行，取 nothing 时什么都不生成，取 no_hidden 时只生成
        index.bin，取 symlink_file 时 hidden_states.bin 是指向基线那份文件的软链，取 empty
        时生成的都是零字节文件，取 symlink_after 时单核入口在运行中把 hidden_states.bin
        换成指向基线那份文件的软链。layout 只对布局有效：取 foreign_index 时每份布局的
        index.bin 都指向运行目录之外、一小时前、
        别的模型留下的文件，取 foreign_derived_name 时多一条指向别处的 embedding_row.bin，
        取 stale_derived 与 symlink_derived 时 core0 的 embedding_row.bin 是陈旧的或软链，
        取 missing_layout 时没有 core1 的布局，取 cross_core_derived 时 core1 的清单多一条
        指向 core0 目录里 embedding_row.bin 的条目，取 derived_in_single_core 时单核的布局里
        多一条 embedding_row.bin，取 empty_derived 时两个派生文件都是零字节，取 alias_external
        与 alias_legit 时 core0 清单里的 index.bin 写成带 .. 的路径（前者落到 outputs 之外，
        后者绕一圈还是 outputs/index.bin），取 missing_core_dir 与 missing_first_core 时入口
        结束后整个 core1 或 core0 的目录不见了，取 extra_core 时多出一个 ddr_core2，取
        symlinked_core_dir 时 ddr_core1 是指向别处的软链。
        """
        import hashlib
        import shutil

        assets = rfp.CEVA_RUN_ASSETS[model]
        out = ((workspace / assets.baseline_tokens).read_bytes() if tokens is None
               else TestModelSwitch._ceva_tokens_bin(tokens, model))
        input_files = ("hidden_states.bin", "index.bin")

        def generate(outputs: Path, generator=model) -> None:
            """输入生成脚本落下的两个输入文件。"""
            outputs.mkdir(parents=True, exist_ok=True)
            for name in input_files:
                content = b"" if inputs == "empty" else TestModelSwitch._ceva_fake_input(generator, name)
                (outputs / name).write_bytes(content)

        def backdate(outputs: Path) -> None:
            old = time.time() - 3600
            for path in outputs.iterdir():
                os.utime(path, (old, old))

        def archive(cwd: Path) -> Path:
            """归档运行 runs/ours_e2e 的 inputs：真实的厂商工作区里它一直存在。"""
            archived = Path(cwd) / "runs" / "ours_e2e" / "inputs"
            generate(archived / "outputs")
            backdate(archived / "outputs")
            return archived

        def run(cmd, *, cwd, log_path, env=None):
            commands.append((list(cmd), {"cwd": cwd, "log_path": log_path, "env": env}))
            script = Path(cmd[1]).name
            if script == "export_gml.py":
                out_dir = Path(cmd[cmd.index("--out-dir") + 1])
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "bundle.json").write_text('{"complete": true}\n')
                return
            if script.startswith("03_generate_inputs"):
                # 登记的输入生成脚本：按 RUN_NAME 把输入生成到本次运行的目录。
                run_dir = Path(cwd) / "runs" / env["RUN_NAME"]
                if inputs == "symlink":
                    run_dir.mkdir(parents=True, exist_ok=True)
                    (run_dir / "inputs").symlink_to(archive(cwd))
                    return
                outputs = run_dir / "inputs" / "outputs"
                if inputs == "nothing":
                    return
                generate(outputs, "llama2-7b" if inputs == "other_generator" else model)
                if inputs == "no_hidden":
                    (outputs / "hidden_states.bin").unlink()
                elif inputs == "symlink_file":
                    # 内容与基线那份相同的软链：按摘要比看不出来。
                    (outputs / "hidden_states.bin").unlink()
                    (outputs / "hidden_states.bin").symlink_to(
                        Path(cwd) / Path(assets.baseline_tokens).parents[1] / "inputs" / "hidden_states.bin")
                if inputs == "stale":
                    backdate(outputs)
                return
            if not script.startswith(("run_all", "run_cascade")):
                return
            cascade = "cascade" in script
            run_dir = Path(cwd) / "runs" / cmd[cmd.index("-n") + 1]
            # decode 步数取自入口命令，运行记录照它写。
            steps = int(cmd[cmd.index("--steps" if cascade else "-s") + 1])
            outputs = run_dir / "inputs" / "outputs"
            if (inputs == "symlink" and not cascade) or (cascade and not outputs.is_dir()):
                # 真实的 run_cascade.sh：运行目录没有输入时，归档运行 runs/ours_e2e 有输入就把它的
                # inputs 软链进来，不调用输入生成器。单核入口的 -r 复用分支也是软链。
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "inputs").symlink_to(archive(cwd))
            elif not cascade:
                # 真实的 run_all.sh 每次运行都在第 3 步重新生成输入。
                generate(outputs)
                if inputs == "symlink_after":
                    (outputs / "hidden_states.bin").unlink()
                    (outputs / "hidden_states.bin").symlink_to(
                        Path(cwd) / Path(assets.baseline_tokens).parents[1] / "inputs" / "hidden_states.bin")
            if inputs == "other_model":
                (outputs / "hidden_states.bin").write_bytes(b"input tokens of another model")
            if inputs == "stale" and not cascade:
                backdate(outputs)
            # 布局照真实的样子写：单核一份 ddr_output/inputs_map.ini；级联每核一份，core0 的最后一条是
            # 布局从本次运行的词向量里切出的 embedding_row.bin，core1 的第一条是级联驱动段间交接的
            # handoff_hidden.bin。对抗开关在写清单之前改掉其中一条或派生文件本身。
            foreign = Path(cwd) / "runs" / "foreign" / "index.bin"
            foreign.parent.mkdir(parents=True, exist_ok=True)
            foreign.write_bytes(b"index of another model")
            old = time.time() - 3600
            os.utime(foreign, (old, old))
            layout_dirs = ([run_dir / f"ddr_core{core}" for core in range(2)] if cascade
                           else [run_dir / "ddr_output"])
            for core, layout_dir in enumerate(layout_dirs):
                derived = layout_dir / ("embedding_row.bin" if core == 0 else "handoff_hidden.bin")
                if cascade:
                    layout_dir.mkdir(parents=True, exist_ok=True)
                    derived.write_bytes(b"" if layout == "empty_derived" else b"derived")
                names = ["hidden_states.bin", "index.bin"] if (not cascade or core == 0) else ["index.bin"]
                entries = [outputs / name for name in names]
                if cascade:
                    entries.insert(len(entries) if core == 0 else 0, derived)
                if layout == "foreign_index":
                    entries = [foreign if entry.name == "index.bin" else entry for entry in entries]
                if layout == "alias_external" and core == 0:
                    entries = [outputs / ".." / "index.bin" if entry.name == "index.bin" else entry
                               for entry in entries]
                if layout == "alias_legit" and core == 0:
                    (outputs / "sub").mkdir(exist_ok=True)
                    entries = [outputs / "sub" / ".." / "index.bin" if entry.name == "index.bin" else entry
                               for entry in entries]
                if layout == "foreign_derived_name" and core == 0:
                    elsewhere = run_dir / "elsewhere" / "embedding_row.bin"
                    elsewhere.parent.mkdir(parents=True, exist_ok=True)
                    elsewhere.write_bytes(b"derived")
                    entries.append(elsewhere)
                if layout == "stale_derived" and core == 0:
                    os.utime(derived, (old, old))
                if layout == "cross_core_derived" and core == 1:
                    entries.append(run_dir / "ddr_core0" / "embedding_row.bin")
                if layout == "symlink_derived" and core == 0:
                    derived.unlink()
                    derived.symlink_to(workspace / "baseline_qwen3" / "inputs" / "index.bin")
                if layout == "derived_in_single_core":
                    layout_dir.mkdir(parents=True, exist_ok=True)
                    (layout_dir / "embedding_row.bin").write_bytes(b"derived")
                    entries.append(layout_dir / "embedding_row.bin")
                if layout == "missing_layout" and core == 1:
                    continue
                layout_dir.mkdir(parents=True, exist_ok=True)
                (layout_dir / "inputs_map.ini").write_text("".join(
                    f"input_file={input_file if entry.name == 'hidden_states.bin' and input_file else entry}\n"
                    for entry in entries))
            # 入口结束后核心目录的几种异常：评审的探针是厂商入口跑完、运行后核对开始之前删掉整个 core1。
            if layout in ("missing_core_dir", "missing_first_core"):
                shutil.rmtree(run_dir / ("ddr_core1" if layout == "missing_core_dir" else "ddr_core0"))
            if layout == "extra_core":
                shutil.copytree(run_dir / "ddr_core1", run_dir / "ddr_core2")
            if layout == "symlinked_core_dir":
                (run_dir / "ddr_core1").rename(run_dir / "moved_core1")
                (run_dir / "ddr_core1").symlink_to(run_dir / "moved_core1", target_is_directory=True)
            (run_dir / "run").mkdir(parents=True, exist_ok=True)
            output_file = run_dir / "run" / "argmax_results.bin"
            output_file.write_bytes(out)
            # 真实的 run_all.sh 会把登记的 runner 拷一份到运行目录再加载，运行记录写的是这份副本。
            elf = run_dir / "elf" / Path(assets.runner).name
            elf.parent.mkdir(parents=True, exist_ok=True)
            elf.write_bytes((workspace / assets.runner).read_bytes())
            (run_dir / "run" / "run_info.txt").write_text(
                f"ELF={runner or elf}  STEPS={steps + (progress == 'other')}\n")
            if cascade:
                results = run_dir / "results"
                results.mkdir(parents=True, exist_ok=True)
                # 级联驱动按 head 段记进度，段数与输出 token 数相同；另留一份实际加载的段式 runner。
                heads = len(out) // struct.calcsize(rfp.CEVA_TOKEN_FORMAT[model]) + (
                    progress == "other")
                (results / "state.json").write_text(json.dumps(
                    {"done": {f"head:{i}": {} for i in range(heads)}, "timing": []}))
                if step_runner != "missing":
                    loaded = workspace / assets.step_runner
                    if step_runner == "wrong":
                        loaded = workspace / "OtherStepRunner.elf"
                        loaded.write_bytes(b"step runner of another model")
                    (results / "step_runner.json").write_text(json.dumps({
                        "path": str(loaded),
                        "sha256": hashlib.sha256(loaded.read_bytes()).hexdigest()}))
            if swap_asset is not None:
                (workspace / getattr(assets, swap_asset)).write_text("swapped\n")
            if verdict != "stale":
                report = run_dir / "results" / "verdict.txt"
                report.parent.mkdir(parents=True, exist_ok=True)
                report.write_text("[PASS] token 与 baseline 一致  本次 [13, 29902, 626]\n"
                                  "  结论: PASS\n")
            if output == "stale":
                old = time.time() - 3600
                os.utime(output_file, (old, old))
        return run
    @pytest.mark.parametrize("extra", [
        (), ("--dry-run",),
        ("--num-ceva", "2", "--strategy", "pp2"),
        ("--num-ceva", "2", "--strategy", "pp2", "--dry-run")])
    def test_ceva_backend_qwen_fails_on_missing_vendor_assets(
            self, monkeypatch, tmp_path, extra):
        """厂商工作区只有 Llama2 的运行资产时，Qwen3 在导出之前失败，并点名缺哪些。

        单核与级联、干跑与否都一样：不启动任何子进程，不去读 Llama2 的资产。
        """
        commands = []
        monkeypatch.setattr(
            rfp, "_run", lambda cmd, **kwargs: commands.append(list(cmd)))
        workspace = self._ceva_workspace(monkeypatch, tmp_path, "llama2-7b", register=False)
        monkeypatch.setattr(rfp, "ceva_workspace", lambda: workspace)
        monkeypatch.setattr(rfp, "ceva_reference_dir", lambda: tmp_path / "reference")
        args = _make_args("--backend", "ceva", "--run-name", "run-qwen",
                          "--model", "qwen3-32b", *extra)

        with pytest.raises(rfp.StepFailed, match="qwen3-32b") as refused:
            rfp.run_ceva(args, tmp_path)

        message = str(refused.value)
        assert "缺它的运行资产" in message
        for asset in ("Qwen3Runner.elf", "Qwen3InputBinCreator", "baseline_qwen3",
                      "run_all_qwen3.sh", "run_cascade_qwen3.sh",
                      "03_generate_inputs_qwen3.sh"):
            assert asset in message, asset
        assert commands == []
        assert not (workspace / "bundles").exists()
        assert not (workspace / "runs").exists()

    @pytest.mark.parametrize("model, empty, registered, extra, problem", [
        ("llama2-7b", ("runner",), True, (), "空文件"),
        ("llama2-7b", ("step_runner",), True, ("--num-ceva", "2", "--strategy", "pp2"),
         "空文件"),
        ("llama2-7b", ("input_script",), True, ("--num-ceva", "2", "--strategy", "pp2"),
         "空文件"),
        ("qwen3-32b", (), False, (), "没有登记它的内容摘要"),
        ("qwen3-32b", (), "zeros", (), "不是核对过的 qwen3-32b 资产")])
    def test_ceva_run_assets_reject_unusable_files(
            self, monkeypatch, tmp_path, model, empty, registered, extra, problem):
        """名称对了也不够：空文件、没登记摘要的文件、摘要对不上的文件都在导出之前失败。"""
        import dataclasses

        commands = []
        monkeypatch.setattr(
            rfp, "_run", lambda cmd, **kwargs: commands.append(list(cmd)))
        if registered == "zeros":
            # 登记的是别的内容的摘要：名称对而内容不对，相当于放了别的模型的文件。
            workspace = self._ceva_workspace(monkeypatch, tmp_path, model, register=False)
            names = [field.name for field in dataclasses.fields(rfp.CEVA_RUN_ASSETS[model])
                     if field.name != "require_token_match"]
            monkeypatch.setattr(rfp, "CEVA_ASSET_SHA256", {
                **rfp.CEVA_ASSET_SHA256, model: {name: "0" * 64 for name in names}})
        else:
            workspace = self._ceva_workspace(
                monkeypatch, tmp_path, model, empty=empty, register=registered)
        monkeypatch.setattr(rfp, "ceva_workspace", lambda: workspace)
        args = _make_args("--backend", "ceva", "--run-name", "run-x", "--model", model, *extra)

        with pytest.raises(rfp.StepFailed, match=problem) as refused:
            rfp.run_ceva(args, tmp_path)

        assert model in str(refused.value)
        assert commands == []
        assert not (workspace / "bundles").exists() and not (workspace / "runs").exists()

    def test_ceva_run_assets_cover_the_cascade_step_runner(self):
        """级联实际加载的是段式 runner，它也是该模型的运行资产，要登记、要核对。"""
        assert rfp.CEVA_RUN_ASSETS["llama2-7b"].step_runner.endswith("Llama2StepRunner.elf")
        assert rfp.CEVA_RUN_ASSETS["qwen3-32b"].step_runner.endswith("Qwen3StepRunner.elf")
        assert "step_runner" in rfp.CEVA_ASSET_SHA256["llama2-7b"]

    def test_ceva_backend_qwen_runs_only_with_its_own_assets(
            self, monkeypatch, tmp_path):
        """厂商工作区备齐 Qwen3 的运行资产并登记后，两个分支都接上：导出带模型名，
        厂商入口是 Qwen3 自己的脚本，全程不出现 Llama2 的任何资产。"""
        model = "qwen3-32b"
        workspace = self._ceva_workspace(monkeypatch, tmp_path, model)
        commands = []
        monkeypatch.setattr(rfp, "_run", self._fake_vendor_run(commands, workspace, model))
        monkeypatch.setattr(rfp, "ceva_workspace", lambda: workspace)
        monkeypatch.setattr(rfp, "ceva_reference_dir", lambda: tmp_path / "reference")
        for extra in (("--num-ceva", "2", "--strategy", "pp2", "--dry-run"), ()):
            args = _make_args("--backend", "ceva", "--run-name", "run-qwen",
                              "--model", model, "--decode-steps", "2", *extra)
            rfp.run_ceva(args, tmp_path)

        exports = [cmd for cmd, _ in commands
                   if any(part.endswith("export_gml.py") for part in cmd)]
        assert len(exports) == 2
        assert all(cmd[cmd.index("--model") + 1] == "qwen3-32b" for cmd in exports)
        vendors = [(cmd, kwargs) for cmd, kwargs in commands
                   if cmd[0] == "bash" and Path(cmd[1]).name.startswith(("run_all", "run_cascade"))]
        assert [Path(cmd[1]).name for cmd, _ in vendors] == [
            "run_cascade_qwen3.sh", "run_all_qwen3.sh"]
        assert all(cmd[2:4] == ["-n", "run-qwen"] for cmd, _ in vendors)
        assert all(str(kwargs["cwd"]).endswith("workspace-qwen3-32b")
                   for _, kwargs in vendors)
        flattened = [str(part) for cmd, kwargs in commands for part in cmd]
        flattened += [str(kwargs[key]) for _, kwargs in commands
                      for key in ("cwd", "log_path")]
        assert not any("llama" in part.lower() for part in flattened), flattened

    def test_ceva_backend_default_model_keeps_vendor_handoff(
            self, monkeypatch, tmp_path):
        """反向对照：缺省模型照常导出并交给工作区，两处导出命令都不带 --model。"""
        commands = []
        workspace = self._ceva_workspace(monkeypatch, tmp_path, "llama2-7b")
        monkeypatch.setattr(
            rfp, "_run", self._fake_vendor_run(commands, workspace, "llama2-7b"))
        monkeypatch.setattr(rfp, "ceva_workspace", lambda: workspace)
        for extra in ((), ("--num-ceva", "2", "--strategy", "pp2", "--dry-run")):
            args = _make_args("--backend", "ceva", "--run-name", "run-llama2",
                              "--decode-steps", "2", *extra)
            rfp.run_ceva(args, tmp_path)

        exports = [command for command, _ in commands
                   if any(part.endswith("export_gml.py") for part in command)]
        assert len(exports) == 2
        assert all("--model" not in command for command in exports)
        assert any("run_all.sh" in part for command, _ in commands for part in command)
        assert any("run_cascade.sh" in part for command, _ in commands for part in command)

    def test_ceva_cascade_entry_is_bound_to_this_repo_and_the_registered_baseline(
            self, monkeypatch, tmp_path):
        """级联入口脚本有两个缺省指向别处：到另一份编译器仓里启动级联驱动（那份驱动不会
        留 runner 的加载记录），拿 runs/ours_e2e 的输出当判定基线（不是登记的那一份）。

        主流程用入口脚本自己的 PIM_COMPILER_ROOT 与 BASE_RUN 把两处都指过来：蓝图、
        级联驱动与评估用本仓这一份，判定与运行清单比的是同一份登记基线；单核入口不读
        这两个变量，不带它们。
        """
        model = "llama2-7b"
        workspace = self._ceva_workspace(monkeypatch, tmp_path, model)
        commands = []
        monkeypatch.setattr(rfp, "_run", self._fake_vendor_run(commands, workspace, model))
        monkeypatch.setattr(rfp, "ceva_workspace", lambda: workspace)
        for run_name, extra in (("run-pp2", ("--num-ceva", "2", "--strategy", "pp2")),
                                ("run-single", ())):
            rfp.run_ceva(_make_args(
                "--backend", "ceva", "--run-name", run_name,
                "--decode-steps", "2", *extra), tmp_path)

        vendors = [(cmd, kwargs) for cmd, kwargs in commands
                   if cmd[0] == "bash" and Path(cmd[1]).name.startswith(("run_all", "run_cascade"))]
        assert [Path(cmd[1]).name for cmd, _ in vendors] == ["run_cascade.sh", "run_all.sh"]
        # 输入生成脚本只需要知道运行名；两个环境变量只交给级联入口。
        generation = [kwargs["env"] for cmd, kwargs in commands
                      if Path(cmd[-1]).name.startswith("03_generate_inputs")]
        assert generation == [{"RUN_NAME": "run-pp2"}]
        assert vendors[0][1]["env"] == {
            "PIM_COMPILER_ROOT": str(rfp._REPO_ROOT),
            "BASE_RUN": str(workspace / "baseline")}
        assert vendors[1][1]["env"] is None

    @pytest.mark.parametrize("extra", ((), ("--num-ceva", "2", "--strategy", "pp2")))
    def test_ceva_dry_run_does_not_read_a_verdict(self, monkeypatch, tmp_path, extra):
        """干跑只到蓝图为止：没有判定报告是正常的，单核与级联都不去读它、不核对清单。"""
        model = "qwen3-32b"
        workspace = self._ceva_workspace(monkeypatch, tmp_path, model)
        commands = []
        monkeypatch.setattr(rfp, "_run", self._fake_vendor_run(
            commands, workspace, model, verdict="stale"))
        monkeypatch.setattr(rfp, "ceva_workspace", lambda: workspace)
        monkeypatch.setattr(rfp, "ceva_reference_dir", lambda: tmp_path / "reference")
        monkeypatch.setattr(rfp, "verify_ceva_run",
                            lambda *args: pytest.fail("干跑没有判定报告，不做运行后的核对"))

        verdict = rfp.run_ceva(_make_args(
            "--backend", "ceva", "--run-name", "run-qwen", "--model", model,
            "--dry-run", *extra), tmp_path)

        assert not verdict.exists()
        vendor = [cmd for cmd, _ in commands
                  if cmd[0] == "bash" and Path(cmd[1]).name.startswith(("run_all", "run_cascade"))]
        assert len(vendor) == 1 and "--dry-run" in vendor[0]

    def test_ceva_run_assets_are_not_shared_between_models(self):
        """每个模型一套运行资产：路径互不共用，Qwen3 的路径里不带 Llama2 的名字。"""
        import dataclasses

        paths = {model: {getattr(assets, field.name)
                         for field in dataclasses.fields(assets)
                         if field.name != "require_token_match"}
                 for model, assets in rfp.CEVA_RUN_ASSETS.items()}
        assert set(paths) == {"llama2-7b", "qwen3-32b"}
        assert not paths["llama2-7b"] & paths["qwen3-32b"]
        assert all("qwen3" in path.lower() for path in paths["qwen3-32b"])
        assert all("llama" not in path.lower() for path in paths["qwen3-32b"])
        assert rfp.CEVA_RUN_ASSETS["qwen3-32b"].require_token_match is True
        assert rfp.CEVA_RUN_ASSETS["llama2-7b"].require_token_match is False

    @pytest.mark.parametrize("extra, branch", [
        ((), "single_core"), (("--num-ceva", "2", "--strategy", "pp2"), "cascade")])
    def test_ceva_run_manifest_binds_assets_tokens_and_verdict(
            self, monkeypatch, tmp_path, extra, branch):
        """厂商资产交付并登记后，单核与级联按同一份运行清单核对，结果补记进清单。"""
        import hashlib

        model = "qwen3-32b"
        workspace = self._ceva_workspace(monkeypatch, tmp_path, model)
        commands = []
        monkeypatch.setattr(rfp, "_run", self._fake_vendor_run(commands, workspace, model))
        monkeypatch.setattr(rfp, "ceva_workspace", lambda: workspace)
        monkeypatch.setattr(rfp, "ceva_reference_dir", lambda: tmp_path / "reference")
        args = _make_args("--backend", "ceva", "--run-name", "run-qwen",
                          "--model", model, "--decode-steps", "2", *extra)

        verdict = rfp.run_ceva(args, tmp_path)

        def sha(path) -> str:
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()

        run_dir = workspace / "runs" / "run-qwen"
        manifest = json.loads((tmp_path / "ceva_run_manifest.json").read_text())
        assert (manifest["model"], manifest["run_name"], manifest["branch"]) == (
            model, "run-qwen", branch)
        registered = rfp.CEVA_ASSET_SHA256[model]
        assert set(manifest["assets"]) == set(registered)
        for name, entry in manifest["assets"].items():
            path = workspace / getattr(rfp.CEVA_RUN_ASSETS[model], name)
            assert entry == {"path": str(path), "bytes": path.stat().st_size,
                             "sha256": registered[name]}
        output = run_dir / "run" / "argmax_results.bin"
        assert manifest["output_tokens"] == {
            "path": str(output), "sha256": sha(output), "count": 3}
        hidden = run_dir / "inputs" / "outputs" / "hidden_states.bin"
        assert manifest["input_tokens"] == {"path": str(hidden), "sha256": sha(hidden)}
        assert manifest["verdict"]["sha256"] == sha(verdict)
        assert manifest["token_match"] is True
        assert manifest["expected_tokens"] == 3 and manifest["eos_tokens"] == [151645, 151643]
        # 单核实际加载的是运行目录里那份 runner 副本，内容摘要与登记的 runner 相同。
        if branch == "single_core":
            assert manifest["runner_used"] == {
                "path": str(run_dir / "elf" / Path(rfp.CEVA_RUN_ASSETS[model].runner).name),
                "sha256": registered["runner"]}
        else:
            # 级联实际加载的段式 runner 以级联驱动的加载记录为准。
            assert manifest["runner_used"] == {
                "path": str(workspace / rfp.CEVA_RUN_ASSETS[model].step_runner),
                "sha256": registered["step_runner"]}
        bundle_json = workspace / "bundles" / "run-qwen" / "bundle.json"
        assert manifest["bundle"] == {"path": str(bundle_json.parent),
                                      "manifest_sha256": sha(bundle_json)}
        vendor = [(cmd, kwargs) for cmd, kwargs in commands
                  if cmd[0] == "bash" and Path(cmd[1]).name.startswith(("run_all", "run_cascade"))]
        script = "cascade" if branch == "cascade" else "single_core"
        # 厂商入口按相对名字在工作区里启动，执行的正是清单里核对过的那一份。
        assert len(vendor) == 1
        assert (Path(vendor[0][1]["cwd"]) / vendor[0][0][1]
                == Path(manifest["assets"][script]["path"]))

    @pytest.mark.parametrize("cascade, case, problem", [
        (True, "symlink", "软链"),
        (True, "stale", "不是本次运行生成"),
        (True, "other_model", "与登记基线运行的输入"),
        (True, "other_generator", "与登记基线运行的输入不一致"),
        (False, "symlink", "软链"),
        (False, "stale", "不是本次运行生成"),
        (False, "other_model", "与登记基线运行的输入")])
    def test_ceva_run_manifest_rejects_inputs_not_bound_to_this_run(
            self, monkeypatch, tmp_path, cascade, case, problem):
        """仿真消费的输入必须是运行目录里本次运行写出的那一份，内容与登记基线运行的输入相同。

        指向归档运行 runs/ours_e2e 的软链（布局里写的路径与运行目录自己的路径一模一样）、启动前
        留下的陈旧输入、换成别的模型的内容，单核与级联都拒绝；级联的输入生成脚本按别的模型
        生成时，在启动入口之前就失败。
        """
        model = "qwen3-32b"
        workspace = self._ceva_workspace(monkeypatch, tmp_path, model)
        commands = []
        monkeypatch.setattr(rfp, "_run", self._fake_vendor_run(
            [], workspace, model, inputs=case))
        monkeypatch.setattr(rfp, "ceva_workspace", lambda: workspace)
        monkeypatch.setattr(rfp, "ceva_reference_dir", lambda: tmp_path / "reference")
        extra = ("--num-ceva", "2", "--strategy", "pp2") if cascade else ()

        with pytest.raises(rfp.StepFailed, match=problem):
            rfp.run_ceva(_make_args(
                "--backend", "ceva", "--run-name", "run-qwen", "--model", model,
                "--decode-steps", "2", *extra), tmp_path)

        if case == "other_generator":
            # 与登记基线对不上就不启动级联入口，清单也还没有写。
            assert not any(Path(cmd[1]).name.startswith("run_cascade") for cmd, _ in commands)
            assert not (tmp_path / "ceva_run_manifest.json").exists()
        else:
            assert "runner_used" not in (tmp_path / "ceva_run_manifest.json").read_text()

    @pytest.mark.parametrize("extra, branch", [
        ((), "single_core"),
        (("--num-ceva", "2", "--strategy", "pp2"), "cascade"),
        (("--num-ceva", "2", "--strategy", "pp2", "--dry-run"), "cascade")])
    def test_ceva_cascade_generates_inputs_before_the_entry(
            self, monkeypatch, tmp_path, extra, branch):
        """级联入口不得软链复用归档运行的输入：主流程在启动入口之前，用登记的输入生成脚本为本次
        运行生成输入，入口见到输入已存在就只认这一份，干跑同样先生成。单核的输入仍由入口脚本在
        运行中生成，主流程不另调生成脚本。清单登记登记基线运行用的输入文件摘要，运行后布局
        消费的输入要与它们逐个相同。
        """
        import hashlib

        model = "qwen3-32b"
        workspace = self._ceva_workspace(monkeypatch, tmp_path, model)
        commands = []
        monkeypatch.setattr(rfp, "_run", self._fake_vendor_run(commands, workspace, model))
        monkeypatch.setattr(rfp, "ceva_workspace", lambda: workspace)
        monkeypatch.setattr(rfp, "ceva_reference_dir", lambda: tmp_path / "reference")
        dry_run = "--dry-run" in extra

        rfp.run_ceva(_make_args(
            "--backend", "ceva", "--run-name", "run-qwen", "--model", model,
            "--decode-steps", "2", *extra), tmp_path)

        scripts = [Path(cmd[1]).name for cmd, _ in commands if cmd[0] == "bash"]
        run_dir = workspace / "runs" / "run-qwen"
        script = workspace / rfp.CEVA_RUN_ASSETS[model].input_script
        if branch == "cascade":
            assert scripts == [script.name, "run_cascade_qwen3.sh"]
            generation = next(kwargs for cmd, kwargs in commands if cmd[1] == str(script))
            assert generation["env"] == {"RUN_NAME": "run-qwen"}
            # 归档运行有输入，入口也没有软链它：运行目录的 inputs 是普通目录，里面是刚生成的输入。
            assert not (run_dir / "inputs").is_symlink()
            assert ((run_dir / "inputs" / "outputs" / "hidden_states.bin").read_bytes()
                    == self._ceva_fake_input(model))
        else:
            assert scripts == ["run_all_qwen3.sh"]
        baseline = workspace / "baseline_qwen3" / "inputs"
        manifest = json.loads((tmp_path / "ceva_run_manifest.json").read_text())
        assert manifest["baseline_inputs"] == {
            name: hashlib.sha256((baseline / name).read_bytes()).hexdigest()
            for name in ("hidden_states.bin", "index.bin")}
        assert manifest["input_generation"] == {
            "script": str(script), "env": {"RUN_NAME": "run-qwen"},
            "before_launch": branch == "cascade"}
        # 启动时就登记这次运行应当有哪些布局目录，运行后的核对按它走，不看现存目录。
        assert manifest["layouts"] == (["ddr_core0", "ddr_core1"] if branch == "cascade" else ["ddr_output"])
        if not dry_run:
            assert manifest["input_tokens"]["sha256"] == manifest["baseline_inputs"]["hidden_states.bin"]

    def test_ceva_cascade_refuses_to_generate_into_a_symlinked_inputs(
            self, monkeypatch, tmp_path):
        """运行目录的 inputs 已经是指向别的运行的软链：输入生成脚本会在它指向的目录里删掉旧的输出
        再写，所以不能调用它，在启动任何脚本之前就失败，那边的文件一个不动。"""
        model = "qwen3-32b"
        workspace = self._ceva_workspace(monkeypatch, tmp_path, model)
        archived = tmp_path / "ours_e2e" / "inputs"
        archived.mkdir(parents=True)
        run_inputs = workspace / "runs" / "run-qwen" / "inputs"
        run_inputs.parent.mkdir(parents=True)
        run_inputs.symlink_to(archived)
        commands = []
        monkeypatch.setattr(rfp, "_run", self._fake_vendor_run(commands, workspace, model))
        monkeypatch.setattr(rfp, "ceva_workspace", lambda: workspace)
        monkeypatch.setattr(rfp, "ceva_reference_dir", lambda: tmp_path / "reference")

        with pytest.raises(rfp.StepFailed, match="inputs 是软链"):
            rfp.run_ceva(_make_args(
                "--backend", "ceva", "--run-name", "run-qwen", "--model", model,
                "--decode-steps", "2", "--num-ceva", "2", "--strategy", "pp2"), tmp_path)

        assert [Path(cmd[1]).name for cmd, _ in commands] == [
            "export_gml.py", "verify_gml_artifact.py"]
        assert list(archived.iterdir()) == []
        assert run_inputs.is_symlink()

    def test_ceva_run_assets_cover_the_input_generation_script(self):
        """输入生成脚本也是登记的运行资产：主流程在级联分支直接调用它，两个厂商入口脚本也都调它。"""
        assert rfp.CEVA_RUN_ASSETS["llama2-7b"].input_script == "scripts/03_generate_inputs.sh"
        assert rfp.CEVA_RUN_ASSETS["qwen3-32b"].input_script == "scripts/03_generate_inputs_qwen3.sh"
        assert "input_script" in rfp.CEVA_ASSET_SHA256["llama2-7b"]

    @pytest.mark.parametrize("case, cascade, problem", [
        ("stale_verdict", False, "陈旧报告"), ("stale_verdict", True, "陈旧报告"),
        ("token_mismatch", False, "不一致"), ("token_mismatch", True, "不一致"),
        ("asset_swapped", False, "内容变了"), ("asset_swapped", True, "内容变了"),
        ("foreign_input", False, "不是本次运行生成"),
        ("foreign_input", True, "不是本次运行生成"),
        ("wrong_runner", False, "不是登记的那一个")])
    def test_ceva_run_manifest_rejects_unbound_runs(
            self, monkeypatch, tmp_path, case, cascade, problem):
        """判定报告、输出 token、资产、输入或 runner 任一对不上这次运行，都不能判为通过。"""
        model = "qwen3-32b"
        workspace = self._ceva_workspace(monkeypatch, tmp_path, model)
        run_dir = workspace / "runs" / "run-qwen"
        knobs = {}
        if case == "stale_verdict":
            # 同名旧运行留下的 PASS 报告：修改时间早于本次启动，这次厂商脚本没有重写它。
            report = run_dir / "results" / "verdict.txt"
            report.parent.mkdir(parents=True)
            report.write_text("[PASS] token 与 baseline 一致  本次 [13, 29902, 626]\n"
                              "  结论: PASS\n")
            old = time.time() - 3600
            os.utime(report, (old, old))
            knobs["verdict"] = "stale"
        elif case == "token_mismatch":
            knobs["tokens"] = (13, 30488, 29892)
        elif case == "asset_swapped":
            knobs["swap_asset"] = "baseline_tokens"
        elif case == "foreign_input":
            other = tmp_path / "other-run" / "hidden_states.bin"
            other.parent.mkdir()
            other.write_bytes(b"input tokens of another run")
            knobs["input_file"] = other
        else:
            # 运行记录指向另一个内容的 runner（相当于放了别的模型的 runner）。
            knobs["runner"] = workspace / "Llama2Runner.elf"
            knobs["runner"].write_bytes(b"runner of another model")
        monkeypatch.setattr(rfp, "_run", self._fake_vendor_run(
            [], workspace, model, **knobs))
        monkeypatch.setattr(rfp, "ceva_workspace", lambda: workspace)
        monkeypatch.setattr(rfp, "ceva_reference_dir", lambda: tmp_path / "reference")
        extra = ("--num-ceva", "2", "--strategy", "pp2") if cascade else ()

        with pytest.raises(rfp.StepFailed, match=problem):
            rfp.run_ceva(_make_args(
                "--backend", "ceva", "--run-name", "run-qwen", "--model", model,
                "--decode-steps", "2", *extra), tmp_path)

    @pytest.mark.parametrize("cascade", [False, True], ids=["single_core", "cascade"])
    @pytest.mark.parametrize("case, tokens, problem", [
        ("stale_output", None, "不是本次运行写出的"),
        ("empty_output", (), "输出 token 0 个，与预期的 3 个"),
        # 基线的真前缀：以前按“输出是基线的前缀”判为一致。
        ("prefix_output", (13, 29902), "输出 token 2 个，与预期的 3 个"),
        ("long_output", (13, 29902, 626, 5), "输出 token 4 个，与预期的 3 个"),
        ("eos_in_the_middle", (13, 151645, 626), "结束符"),
        ("two_eos", (13, 151645, 151645), "结束符")])
    def test_ceva_run_manifest_rejects_outputs_not_bound_to_this_run(
            self, monkeypatch, tmp_path, cascade, case, tokens, problem):
        """输出 token 文件必须是本次运行按请求的 decode 步数完整写出的那一份。

        同名旧运行留下的输出、空输出、基线的真前缀、多出来的 token、结束符夹在中间
        或出现两次，单核与级联都拒绝。
        """
        model = "qwen3-32b"
        workspace = self._ceva_workspace(monkeypatch, tmp_path, model)
        knobs = {"output": "stale"} if case == "stale_output" else {"tokens": tokens}
        monkeypatch.setattr(rfp, "_run", self._fake_vendor_run(
            [], workspace, model, **knobs))
        monkeypatch.setattr(rfp, "ceva_workspace", lambda: workspace)
        monkeypatch.setattr(rfp, "ceva_reference_dir", lambda: tmp_path / "reference")
        extra = ("--num-ceva", "2", "--strategy", "pp2") if cascade else ()

        with pytest.raises(rfp.StepFailed, match=problem):
            rfp.run_ceva(_make_args(
                "--backend", "ceva", "--run-name", "run-qwen", "--model", model,
                "--decode-steps", "2", *extra), tmp_path)

        assert "runner_used" not in (tmp_path / "ceva_run_manifest.json").read_text()

    @pytest.mark.parametrize("cascade, problem", [
        (False, "decode 步数"), (True, "head 段数")])
    def test_ceva_run_manifest_binds_output_to_the_run_progress(
            self, monkeypatch, tmp_path, cascade, problem):
        """输出还要对得上运行自己的进度记录：单核是运行记录里的 decode 步数，
        级联是 state.json 里 head 段的个数。"""
        model = "qwen3-32b"
        workspace = self._ceva_workspace(monkeypatch, tmp_path, model)
        monkeypatch.setattr(rfp, "_run", self._fake_vendor_run(
            [], workspace, model, progress="other"))
        monkeypatch.setattr(rfp, "ceva_workspace", lambda: workspace)
        monkeypatch.setattr(rfp, "ceva_reference_dir", lambda: tmp_path / "reference")
        extra = ("--num-ceva", "2", "--strategy", "pp2") if cascade else ()

        with pytest.raises(rfp.StepFailed, match=problem):
            rfp.run_ceva(_make_args(
                "--backend", "ceva", "--run-name", "run-qwen", "--model", model,
                "--decode-steps", "2", *extra), tmp_path)

    @pytest.mark.parametrize("cascade, case, problem", [
        (False, "foreign_index", "不是本次运行生成的 inputs/outputs 里的文件"),
        (True, "foreign_index", "不是本次运行生成的 inputs/outputs 里的文件"),
        (True, "foreign_derived_name", "不是本次运行生成的 inputs/outputs 里的文件"),
        (True, "stale_derived", "不是本次运行写出的"),
        (True, "symlink_derived", "不是本次运行写出的"),
        (True, "missing_layout", "没有布局输入清单"),
        (True, "cross_core_derived", "不是本次运行生成的 inputs/outputs 里的文件"),
        (False, "derived_in_single_core", "不是本次运行生成的 inputs/outputs 里的文件")])
    def test_ceva_run_manifest_checks_every_file_the_layout_consumes(
            self, monkeypatch, tmp_path, cascade, case, problem):
        """布局清单里的每一条都要归类核对，全部对上了才写 token_match。

        输入目录里的文件按登记基线核对；级联只在各核自己的布局目录里认两个派生文件（词向量行
        embedding_row.bin、段间交接的 handoff_hidden.bin），核对它们是本次运行写出的普通文件，
        别的核清单里引用它也不算；其余路径一律拒绝。以前 inputs/outputs 之外的条目都被跳过，指向外部、陈旧、别的模型留下的
        index.bin 也能通过并写下 token_match=True。
        """
        model = "qwen3-32b"
        workspace = self._ceva_workspace(monkeypatch, tmp_path, model)
        commands = []
        monkeypatch.setattr(rfp, "_run", self._fake_vendor_run(
            [], workspace, model, layout=case))
        monkeypatch.setattr(rfp, "ceva_workspace", lambda: workspace)
        monkeypatch.setattr(rfp, "ceva_reference_dir", lambda: tmp_path / "reference")
        extra = ("--num-ceva", "2", "--strategy", "pp2") if cascade else ()

        with pytest.raises(rfp.StepFailed, match=problem):
            rfp.run_ceva(_make_args(
                "--backend", "ceva", "--run-name", "run-qwen", "--model", model,
                "--decode-steps", "2", *extra), tmp_path)

        manifest = (tmp_path / "ceva_run_manifest.json").read_text()
        assert '"token_match": true' not in manifest and "runner_used" not in manifest

    @pytest.mark.parametrize("case, baseline, inputs, problem, generated", [
        ("empty_baseline", (), "nothing", "没有 hidden_states.bin", False),
        ("zero_generated", ("hidden_states.bin", "index.bin"), "nothing", "生成 outputs 目录", True),
        ("missing_required", ("index.bin",), "no_hidden", "没有 hidden_states.bin", False),
        ("generated_symlink", ("hidden_states.bin", "index.bin"), "symlink_file", "软链", True)])
    def test_ceva_cascade_refuses_an_incomplete_input_set_before_the_entry(
            self, monkeypatch, tmp_path, case, baseline, inputs, problem, generated):
        """启动级联入口之前，输入要成套：基线至少有 hidden_states.bin，生成的文件集合与基线完全相同，
        inputs、outputs 与其中每个文件都不能是软链。以前只比两份摘要字典，空基线配零生成文件、
        内容相同的软链都能通过。基线不成套时不调用生成脚本，生成结果不成套时不启动级联入口。"""
        model = "qwen3-32b"
        workspace = self._ceva_workspace(monkeypatch, tmp_path, model, baseline=baseline)
        commands = []
        monkeypatch.setattr(rfp, "_run", self._fake_vendor_run(
            commands, workspace, model, inputs=inputs))
        monkeypatch.setattr(rfp, "ceva_workspace", lambda: workspace)
        monkeypatch.setattr(rfp, "ceva_reference_dir", lambda: tmp_path / "reference")

        with pytest.raises(rfp.StepFailed, match=problem):
            rfp.run_ceva(_make_args(
                "--backend", "ceva", "--run-name", "run-qwen", "--model", model,
                "--decode-steps", "2", "--num-ceva", "2", "--strategy", "pp2"), tmp_path)

        assert [Path(cmd[1]).name for cmd, _ in commands] == [
            "export_gml.py", "verify_gml_artifact.py",
            *(["03_generate_inputs_qwen3.sh"] if generated else [])]
        assert not (tmp_path / "ceva_run_manifest.json").exists()

    def test_ceva_single_core_refuses_an_empty_baseline_before_the_entry(
            self, monkeypatch, tmp_path):
        """单核分支同样先看基线的输入成不成套：空的基线在启动入口之前就失败。"""
        model = "qwen3-32b"
        workspace = self._ceva_workspace(monkeypatch, tmp_path, model, baseline=())
        commands = []
        monkeypatch.setattr(rfp, "_run", self._fake_vendor_run(commands, workspace, model))
        monkeypatch.setattr(rfp, "ceva_workspace", lambda: workspace)
        monkeypatch.setattr(rfp, "ceva_reference_dir", lambda: tmp_path / "reference")

        with pytest.raises(rfp.StepFailed, match="没有 hidden_states.bin"):
            rfp.run_ceva(_make_args(
                "--backend", "ceva", "--run-name", "run-qwen", "--model", model,
                "--decode-steps", "2"), tmp_path)

        assert [Path(cmd[1]).name for cmd, _ in commands] == [
            "export_gml.py", "verify_gml_artifact.py"]

    @pytest.mark.parametrize("case, problem", [
        ("missing_core_dir", "预期的布局目录"), ("missing_first_core", "预期的布局目录"),
        ("missing_layout", "没有布局输入清单"), ("extra_core", "预期之外的核心目录"),
        ("symlinked_core_dir", "是软链")])
    def test_ceva_cascade_checks_the_expected_cores_not_the_existing_ones(
            self, monkeypatch, tmp_path, case, problem):
        """级联按启动时登记的预期核集合核对：每个预期的核心目录和它的布局清单都要在，多出来的核心目录
        也不行。以前从现存目录反推检查范围，整个 ddr_core1 被删掉就只核对 core0，照样通过并写下
        token_match。"""
        model = "qwen3-32b"
        workspace = self._ceva_workspace(monkeypatch, tmp_path, model)
        commands = []
        monkeypatch.setattr(rfp, "_run", self._fake_vendor_run(
            commands, workspace, model, layout=case))
        monkeypatch.setattr(rfp, "ceva_workspace", lambda: workspace)
        monkeypatch.setattr(rfp, "ceva_reference_dir", lambda: tmp_path / "reference")

        with pytest.raises(rfp.StepFailed, match=problem):
            rfp.run_ceva(_make_args(
                "--backend", "ceva", "--run-name", "run-qwen", "--model", model,
                "--decode-steps", "2", "--num-ceva", "2", "--strategy", "pp2"), tmp_path)

        manifest = (tmp_path / "ceva_run_manifest.json").read_text()
        assert '"token_match": true' not in manifest and "runner_used" not in manifest

    @pytest.mark.parametrize("case, cascade, inputs, layout, problem, launched", [
        ("empty_baseline", True, "empty", "ok", "空文件", False),
        ("empty_baseline", False, "empty", "ok", "空文件", False),
        ("baseline_symlink", False, "ok", "ok", "软链", False),
        ("empty_generated", True, "empty", "ok", "空文件", False),
        ("empty_run_input", False, "empty", "ok", "空文件", True),
        ("run_input_symlink", False, "symlink_after", "ok", "软链", True),
        ("empty_derived", True, "ok", "empty_derived", "空文件", True),
        ("alias_external", True, "ok", "alias_external", "不是本次运行要消费的输入", True),
        ("alias_legit", True, "ok", "alias_legit", "与登记基线运行的输入", True)])
    def test_ceva_run_requires_non_empty_regular_input_files(
            self, monkeypatch, tmp_path, case, cascade, inputs, layout, problem, launched):
        """四类入口共用一套结构要求：不是软链、是普通文件、字节数大于零。

        登记基线的输入、级联启动前生成的输入、运行后布局消费的输入、级联的派生文件，任何一类里出现
        空文件或软链都拒绝：启动前发现的不启动入口，运行后发现的不会在清单里留下 token_match。
        空基线配空生成以前摘要相等能一路通过；基线的 hidden_states.bin 换成指向同内容外部文件的软链
        以前也能通过。清单里的路径按原样比，带 .. 的别名路径即使是同一个文件也对不上基线里的名字。
        """
        model = "qwen3-32b"
        workspace = self._ceva_workspace(monkeypatch, tmp_path, model)
        baseline = workspace / "baseline_qwen3" / "inputs" / "hidden_states.bin"
        if case == "empty_baseline":
            # 基线与生成的文件都是零字节，摘要相等，按内容比看不出来；单核的输入由入口在运行中生成，
            # 所以单核也在启动入口之前就因为基线不合格而失败。
            for path in baseline.parent.iterdir():
                path.write_bytes(b"")
        elif case == "baseline_symlink":
            outside = tmp_path / "outside" / "hidden_states.bin"
            outside.parent.mkdir()
            baseline.rename(outside)
            baseline.symlink_to(outside)
        commands = []
        monkeypatch.setattr(rfp, "_run", self._fake_vendor_run(
            commands, workspace, model, inputs=inputs, layout=layout))
        monkeypatch.setattr(rfp, "ceva_workspace", lambda: workspace)
        monkeypatch.setattr(rfp, "ceva_reference_dir", lambda: tmp_path / "reference")
        extra = ("--num-ceva", "2", "--strategy", "pp2") if cascade else ()

        with pytest.raises(rfp.StepFailed, match=problem):
            rfp.run_ceva(_make_args(
                "--backend", "ceva", "--run-name", "run-qwen", "--model", model,
                "--decode-steps", "2", *extra), tmp_path)

        entered = any(Path(cmd[1]).name.startswith(("run_all", "run_cascade"))
                      for cmd, _ in commands)
        assert entered is launched
        manifest = tmp_path / "ceva_run_manifest.json"
        if launched:
            text = manifest.read_text()
            assert '"token_match": true' not in text and "runner_used" not in text
        else:
            assert not manifest.exists()

    @pytest.mark.parametrize("argv, problem", [
        (("--num-ceva", "0"), "正整数"),
        (("--num-ceva", "-2"), "正整数"),
        (("--num-ceva", "3"), "只支持"),
        (("--num-ceva", "1", "--strategy", "pp2"), "只支持策略"),
        (("--num-ceva", "2", "--strategy", "single"), "只支持策略"),
        (("--num-ceva", "1.5"), "num-ceva"),
        (("--num-ceva", "two"), "num-ceva")])
    def test_ceva_core_count_and_strategy_are_checked_first(
            self, monkeypatch, tmp_path, capsys, argv, problem):
        """CEVA 的核数与级联策略不合法时，在读运行资产、导出、生成输入之前就以参数错误退出。

        以前 --num-ceva 0、-2 与 --num-ceva 1 --strategy pp2 都静默走单核并成功，--num-ceva 3 要到导出、
        清单校验和输入生成都做完才交给厂商入口去拒。
        """
        monkeypatch.setattr(rfp, "check_ceva_run_assets",
                            lambda *args, **kwargs: pytest.fail("参数不合法时不应核对运行资产"))
        monkeypatch.setattr(rfp, "_run", lambda *args, **kwargs: pytest.fail("参数不合法时不应启动子进程"))
        monkeypatch.setattr(sys, "argv", _argv(
            "--backend", "ceva", "--run-name", "run-x", *argv, "--log-dir", str(tmp_path / "logs")))

        try:
            code = rfp.main()
        except SystemExit as exc:
            code = exc.code  # 非整数由 argparse 自己拒绝

        assert code == 2
        err = capsys.readouterr().err
        assert problem in err and "num-ceva" in err, err
        assert not (tmp_path / "logs").exists()

    @pytest.mark.parametrize("num_ceva, strategy", [
        (0, "single"), (-2, "single"), (3, "pp2"), (4, "tp2"), (1, "pp2"), (2, "single"),
        (2.0, "pp2"), ("2", "pp2"), (True, "single"), (2, "tensor")])
    def test_run_ceva_rejects_illegal_core_count_before_checking_assets(
            self, monkeypatch, tmp_path, num_ceva, strategy):
        """run_ceva 是函数入口：直接调用时同样先验核数与策略，合法的运行资产不是参数报错的前提。"""
        monkeypatch.setattr(rfp, "check_ceva_run_assets",
                            lambda *args, **kwargs: pytest.fail("参数不合法时不应核对运行资产"))
        monkeypatch.setattr(rfp, "_run", lambda *args, **kwargs: pytest.fail("参数不合法时不应启动子进程"))
        args = _make_args("--backend", "ceva", "--run-name", "run-x")
        args.num_ceva, args.strategy = num_ceva, strategy

        with pytest.raises(ValueError, match="num-ceva"):
            rfp.run_ceva(args, tmp_path)

    def test_run_ceva_checks_assets_once_the_core_count_is_legal(self, monkeypatch, tmp_path):
        """合法的三种组合照常进入后面的流程，顺序不变：先核对运行资产。"""

        class Checked(RuntimeError):
            """已经进入运行资产核对。"""

        monkeypatch.setattr(rfp, "check_ceva_run_assets",
                            lambda *args, **kwargs: (_ for _ in ()).throw(Checked()))
        for num_ceva, strategy in ((1, "single"), (2, "pp2"), (2, "tp2")):
            args = _make_args("--backend", "ceva", "--run-name", "run-x")
            args.num_ceva, args.strategy = num_ceva, strategy

            with pytest.raises(Checked):
                rfp.run_ceva(args, tmp_path)

    @pytest.mark.parametrize("overrides, problem", [
        ({"run_name": None}, "--run-name"),
        ({"run_name": "", "num_ceva": 0}, "--run-name"),
        ({"cost_source": "phase", "num_ceva": 3}, "代价通道"),
        ({"decode_steps": 0, "num_ceva": 3}, "decode"),
        ({"num_ceva": 3, "strategy": "pp2"}, "只支持"),
        ({"num_ceva": 1, "strategy": "pp2"}, "只支持策略"),
        ({}, None),
        ({"num_ceva": 2, "strategy": "tp2"}, None)])
    def test_ceva_argument_problem_reports_the_first_problem_in_one_place(
            self, overrides, problem):
        """CEVA 后端的参数检查只有一处：命令行入口与外壳脚本都引用它。

        顺序是运行名、代价来源、decode 步数、核数与策略，外壳脚本据此决定要不要启动主流程。
        """
        args = _make_args("--backend", "ceva", "--run-name", "x")
        for key, value in overrides.items():
            setattr(args, key, value)

        result = rfp.ceva_argument_problem(args)

        if problem is None:
            assert result is None
        else:
            assert problem in result, result

    @pytest.mark.parametrize("run_name_option", ["--run-name", "--run-n", "--run-name=x2", "--run-n=x2"])
    def test_main_ceva_accepts_run_names_like_argparse_does(
            self, monkeypatch, tmp_path, run_name_option):
        """主流程对运行名的完整写法、缩写与 --opt=value 写法一视同仁：都通过参数检查，走到运行资产核对。"""

        class Checked(RuntimeError):
            """已经进入运行资产核对。"""

        monkeypatch.setattr(rfp, "check_ceva_run_assets",
                            lambda *args, **kwargs: (_ for _ in ()).throw(Checked()))
        option, _, value = run_name_option.partition("=")
        argv = [option] + ([value] if value else ["x2"])
        monkeypatch.setattr(sys, "argv", _argv(
            "--backend", "ceva", *argv, "--log-dir", str(tmp_path / "logs")))

        with pytest.raises(Checked):
            rfp.main()

    @pytest.mark.parametrize("case, problem", [
        ("missing", "没有留下记录"), ("wrong", "不是登记的那一个")])
    def test_ceva_run_manifest_binds_the_cascade_step_runner(
            self, monkeypatch, tmp_path, case, problem):
        """级联实际加载的段式 runner 以级联驱动的加载记录为准，内容摘要要与登记的那一份相同。"""
        model = "qwen3-32b"
        workspace = self._ceva_workspace(monkeypatch, tmp_path, model)
        monkeypatch.setattr(rfp, "_run", self._fake_vendor_run(
            [], workspace, model, step_runner=case))
        monkeypatch.setattr(rfp, "ceva_workspace", lambda: workspace)
        monkeypatch.setattr(rfp, "ceva_reference_dir", lambda: tmp_path / "reference")

        with pytest.raises(rfp.StepFailed, match=f"级联实际加载的段式 runner {problem}"):
            rfp.run_ceva(_make_args(
                "--backend", "ceva", "--run-name", "run-qwen", "--model", model,
                "--decode-steps", "2", "--num-ceva", "2", "--strategy", "pp2"), tmp_path)

    @pytest.mark.parametrize("cascade", [False, True], ids=["single_core", "cascade"])
    def test_ceva_run_manifest_accepts_stopping_early_at_eos(
            self, monkeypatch, tmp_path, cascade):
        """厂商的约定：解码遇到结束符可以提前停止，结束符必须唯一且在末尾；这样的输出算完整。"""
        model = "llama2-7b"
        workspace = self._ceva_workspace(monkeypatch, tmp_path, model, tokens=(13, 2, 626))
        monkeypatch.setattr(rfp, "_run", self._fake_vendor_run(
            [], workspace, model, tokens=(13, 2)))
        monkeypatch.setattr(rfp, "ceva_workspace", lambda: workspace)
        monkeypatch.setattr(rfp, "ceva_reference_dir", lambda: tmp_path / "reference")
        extra = ("--num-ceva", "2", "--strategy", "pp2") if cascade else ()

        rfp.run_ceva(_make_args(
            "--backend", "ceva", "--run-name", "run-llama", "--model", model,
            "--decode-steps", "2", "--token-check", "warn", *extra), tmp_path)

        manifest = json.loads((tmp_path / "ceva_run_manifest.json").read_text())
        assert (manifest["output_tokens"]["count"], manifest["token_match"]) == (2, True)
        assert manifest["eos_tokens"] == [2]

    def test_ceva_run_assets_keep_their_own_eos_tokens(self):
        """结束符按模型登记：Llama2 是厂商判定里的 2，Qwen3 取模型 generation_config 里的两个。"""
        assert rfp.CEVA_EOS_TOKENS == {"llama2-7b": (2,), "qwen3-32b": (151645, 151643)}

    def test_ceva_token_files_follow_the_model_format(self, tmp_path):
        """token 文件的元素宽度按模型登记：Llama2 沿用厂商的小端 16 位；Qwen3 的词表有
        151936 个 token，16 位放不下，用小端 32 位。"""
        assert rfp.CEVA_TOKEN_FORMAT == {"llama2-7b": "H", "qwen3-32b": "I"}
        path = tmp_path / "tokens.bin"
        path.write_bytes(self._ceva_tokens_bin((13, 151645), "qwen3-32b"))
        assert path.read_bytes() == struct.pack("<2I", 13, 151645)
        assert rfp._ceva_tokens(path, "I") == [13, 151645]
        path.write_bytes(self._ceva_tokens_bin((13, 29902), "llama2-7b"))
        assert rfp._ceva_tokens(path, "H") == [13, 29902]
    def test_ceva_run_manifest_records_token_mismatch_of_warn_model(
            self, monkeypatch, tmp_path):
        """告警档的模型 token 与基线不一致时不失败，运行清单如实记下 token_match 为假。"""
        model = "llama2-7b"
        workspace = self._ceva_workspace(monkeypatch, tmp_path, model)
        commands = []
        monkeypatch.setattr(rfp, "_run", self._fake_vendor_run(
            commands, workspace, model, tokens=(13, 30488, 29892)))
        monkeypatch.setattr(rfp, "ceva_workspace", lambda: workspace)

        verdict = rfp.run_ceva(_make_args(
            "--backend", "ceva", "--run-name", "run-llama", "--model", model,
            "--decode-steps", "2", "--token-check", "warn"), tmp_path)

        manifest = json.loads((tmp_path / "ceva_run_manifest.json").read_text())
        assert manifest["model"] == model and manifest["token_match"] is False
        assert manifest["verdict"]["path"] == str(verdict)

    def test_main_ceva_qwen_token_mismatch_is_not_a_pass(
            self, monkeypatch, tmp_path, capsys, _recording_pipeline):
        """Qwen3 的 token 与基线不一致时非零退出，不打印全流程通过。

        工作区里留着的判定报告哪怕是 PASS 结论，只要 token 行是告警就不算数。
        """
        workspace = self._ceva_workspace(monkeypatch, tmp_path, "qwen3-32b")
        monkeypatch.setattr(rfp, "ceva_workspace", lambda: workspace)
        verdict = workspace / "runs" / "x" / "results" / "verdict.txt"
        verdict.parent.mkdir(parents=True)
        verdict.write_text("[WARN] token 与 baseline 不一致  本次 [13, 42]\n结论: PASS\n")
        monkeypatch.setattr(rfp, "run_ceva", lambda args, log_dir: verdict)
        monkeypatch.setattr(rfp, "_run",
                           lambda cmd, **kw: pytest.fail(f"不应启动子进程：{cmd}"))
        monkeypatch.setattr(sys, "argv", _argv(
            "--backend", "ceva", "--run-name", "x", "--model", "qwen3-32b",
            "--log-dir", str(tmp_path / "logs")))

        assert rfp.main() == 1

        captured = capsys.readouterr()
        assert "CEVA 全流程通过" not in captured.out
        assert "不能判为通过" in captured.err and "qwen3-32b" in captured.err
        verdict.write_text("[PASS] token 与 baseline 一致  本次 [13]\n  结论: PASS\n")
        assert rfp.main() == 0
        assert "token 对拍：通过" in capsys.readouterr().out

    def test_main_qwen3_derives_names_and_directories(
            self, monkeypatch, tmp_path, capsys, _recording_pipeline):
        seen, _, qwen_dir = _recording_pipeline
        monkeypatch.setattr(sys, "argv",
                            _argv("--model", "qwen3-32b", "--num-stages", "8"))
        assert rfp.main() == 0
        (_, model_dir, log_dir), kwargs = seen["a"][-1]
        assert kwargs["out_path"] == log_dir / "work" / "models" / "qwen3_32b.ir"
        assert model_dir == qwen_dir
        test_results = (tmp_path / "repo" / "test-results").resolve()
        assert log_dir == test_results / "full-pipeline-qwen3-32b"
        assert seen["e"][-1][1]["results_dir"] == Path(
            "/tmp/full_pipeline_pimir_qwen3_32b")
        assert "qwen3-32b 全流程：tp8_pp8（64 台 DPU）" in capsys.readouterr().out

    # 与 CEVA 场景同构的小配置：设备、拓扑、时钟、周期参数、部署与链路各留可核对的值。
    _CEVA_SCENE = (
        "system:\n  num_pim_devices: 8\n  pim_type: \"CEVA-NPM\"\n"
        "compute_config:\n  pim_compute: true\n"
        "scheduler:\n"
        "  compiler_placement_file: models/llama2_7b_tp16_pp4_placement.json\n"
        "  use_compiler_local_shapes: true\n"
        "  max_inflight_requests: 128\n"
        "pim:\n  clusters_per_device: 8\n  clock_period_ns: 1.3333333333\n"
        "  pim_trace_cycle_costs:\n    LOADN_PER_BYTE: 0.0130706638993008\n"
        "cpu_model:\n  base_latency_us: 10.0\n"
        "weight_deployment:\n  strategy: layer_type\n"
        "comm_config:\n  links:\n    - name: HOST_to_PIM\n      bandwidth_gbps: 2.16\n"
        "ceva:\n  engines_per_core: 4\n"
        "model:\n  ir_path: models/llama2_7b_pimir.ir\n"
        "trace:\n  path: traces/llama2_7b.trace\n  num_requests: 10\n")

    # 小配置的 Qwen3 结构参数：64 层、64 个查询头、8 个 KV 头，64 台 DPU 上合法的段数是 8、16、32、64。
    _QWEN3_CONFIG = {"num_attention_heads": 64, "num_key_value_heads": 8,
                     "intermediate_size": 25600, "vocab_size": 151936,
                     "num_hidden_layers": 64}

    def _ab_pipeline(self, monkeypatch, tmp_path, *, scene=None, extra_argv=(),
                     global_fits_from=1, export_error=None):
        """给 main() 备好方案、放置导出与仿真的桩，返回主流程的方案与 A/B 各处记录。

        scene 给出时它就是本地侧的 CEVA 场景配置，两侧配置的改写走真实实现；缺省用桩
        记下每次改写的入参。global_fits_from 是全局形状侧放得下的最小段数，段数比它小
        的全局导出像真实导出那样以内存超限失败；export_error 给出时全局导出一律以这条
        与容量无关的失败抛出。
        """
        genesim = tmp_path / "genesim"
        base_config = tmp_path / "base.yaml"
        base_config.write_text(scene if scene is not None else "scheduler: {}\n")
        from contracts import hardware_profile

        profile = hardware_profile.load_profile(rfp.DEFAULT_PROFILE)
        monkeypatch.setenv("GENESIM_ROOT", str(genesim))
        monkeypatch.setattr(hardware_profile, "load_profile", lambda path: profile)
        monkeypatch.setattr(rfp, "resolve_scenario", lambda *args: base_config)
        monkeypatch.setattr(
            rfp, "sim_config_for_cores", lambda cores, base: base)
        monkeypatch.setattr(
            rfp, "stage_trace_input", lambda *args: tmp_path / "trace.json")
        records = {name: [] for name in (
            "conf", "sims", "sim_configs", "checked", "exports", "origins", "zero")}
        qwen_dir = tmp_path / "qwen3-32b"
        qwen_dir.mkdir(exist_ok=True)
        (qwen_dir / "config.json").write_text(json.dumps(self._QWEN3_CONFIG))
        # 主流程的方案带 64 台 DPU 的核映射（第 k 台落在第 k 个核），全局侧的方案从它派生。
        plan_path = tmp_path / "plan.json"
        plan_path.write_text(json.dumps({
            "dpu_to_cluster": [[dpu // 8, dpu % 8] for dpu in range(64)]}))
        monkeypatch.setattr(
            rfp, "step_zero_pu_mapping",
            lambda *args, **kwargs: records["zero"].append((args, kwargs))
            or plan_path)
        monkeypatch.setattr(rfp, "verify_ab_same_origin",
                            lambda *args: records["origins"].append(args))

        def fake_export(num_stages, num_dpus, log_dir, **kwargs):
            # 每一次导出都必须把产物写进本流程的目录：不传 models_dir 会落到共享的
            # genesim/models/，改写别处留档仍在引用的产物。
            assert Path(kwargs["models_dir"]).is_relative_to(log_dir), kwargs.get(
                "models_dir")
            if kwargs.get("global_shapes") and (
                    export_error or num_stages < global_fits_from):
                raise rfp.StepFailed(export_error or (
                    "命令失败（exit 1）：python scripts/export_pp_placement.py …\n"
                    "日志尾部：\n"
                    "memory.mem_planner.DpuMemoryOverflow: dpu0 内存超限: "
                    "peak=10928304896（权重 9357398272 + …）> 可用预算=8000000000，"
                    "卡在: 权重"))
            records["exports"].append((num_stages, num_dpus, log_dir, kwargs))
            # 桩也落一份带策略名的放置文件：A/B 记录要从里面读策略名和摘要。
            path = tmp_path / f"placement-{len(records['exports'])}.json"
            path.write_text(json.dumps({"compiler": {"strategy": {
                "name": f"tp{num_dpus // num_stages}_pp{num_stages}"}}}))
            return path

        monkeypatch.setattr(rfp, "step_bcd_export", fake_export)
        # 两侧共用同一轮精化出的 IR；桩也落一个文件，供 A/B 记录取摘要。
        refined = tmp_path / "refined.ir"
        refined.write_text("{}")
        monkeypatch.setattr(rfp, "step_a2_refine_pimir_ir", lambda *args, **kwargs: refined)

        def fake_conf(source, conf_dir, placement, **kwargs):
            records["conf"].append((source, placement, kwargs))
            return base_config

        def fake_simulate(genesim_root, config, log_dir, *, label, results_dir,
                          **kwargs):
            records["sims"].append((label, results_dir, kwargs.get("sim_results"),
                                    kwargs.get("trace_dir")))
            records["sim_configs"].append(
                (label, Path(config), kwargs.get("max_requests")))
            # 与真实 genesim 一样在结果目录留一份运行清单，登记仿真实际读过的配置。
            results = Path(kwargs["sim_results"])
            results.mkdir(parents=True, exist_ok=True)
            (results / "run_manifest.json").write_text(json.dumps({"config_file": {
                "path": str(config),
                "sha256": hashlib.sha256(Path(config).read_bytes()).hexdigest()}}))
            # 与真实 summary.json 同名的时间分解：本地侧通信重，全局侧访存重。
            return ({"total_time_s": 2.0, "communication_time_s": 20.0,
                     "memory_service_time_s": 7.0, "host_orchestration_service_time_s": 0.5}
                    if label != "global" else
                    {"total_time_s": 1.0, "communication_time_s": 0.1,
                     "memory_service_time_s": 5.0, "host_orchestration_service_time_s": 0.0})

        if scene is None:
            monkeypatch.setattr(rfp, "ceva_sim_config", fake_conf)
        monkeypatch.setattr(rfp, "step_e_simulate", fake_simulate)
        monkeypatch.setattr(
            rfp, "verify_sim_config_accepted",
            lambda genesim_root, config, label: records["checked"].append(
                (label, Path(config))))
        monkeypatch.setattr(sys, "argv", _argv(
            "--model", "qwen3-32b", "--num-stages", "8", "--ab-compare",
            *extra_argv))
        return plan_path, records

    def test_main_qwen3_ab_compare_runs_both_shape_calibers(
            self, monkeypatch, tmp_path, capsys, _recording_pipeline):
        """A/B 两侧各有自己的一套编译产物，在同一轮流程里生成。

        全局形状侧先导出：它是同一段数下不切分的 tp1_pp8，方案取自本地侧的方案，
        算子按模型级全局形状编译；放得下时本地侧就是主流程的 tp8_pp8。两侧配置
        都在仿真之前交给 genesim 校验，比值与产物摘要写进 A/B 记录。
        """
        plan_path, records = self._ab_pipeline(monkeypatch, tmp_path)

        assert rfp.main() == 0

        assert [sim[0] for sim in records["sims"]] == ["ceva", "global"]
        log_dir = (tmp_path / "repo" / "test-results"
                   / "full-pipeline-qwen3-32b").resolve()
        global_, local = records["exports"]
        assert (global_[0], global_[1]) == (8, 8)
        assert global_[3]["global_shapes"] is True
        assert global_[3]["plan_path"] == log_dir / "ab_global_plan.json"
        assert global_[2] == log_dir / "ab-global"
        assert global_[3]["models_dir"] == log_dir / "ab-global" / "models"
        assert (local[0], local[1]) == (8, 64)
        assert not local[3].get("global_shapes", False)
        # 全局侧的方案：8 段的 tp=1 单实例，核映射取主流程方案里每段首台 DPU 的那一个。
        plan = json.loads((log_dir / "ab_global_plan.json").read_text())
        assert (plan["num_dpus"], plan["num_stages"]) == (8, 8)
        assert plan["dpu_to_cluster"] == [[stage, 0] for stage in range(8)]
        # 除切分与形状口径之外，全局侧的编译输入与本地侧逐项相同。
        for key in ("batch_sizes", "max_seq", "replicas", "kv_head_pin",
                    "per_slot_prefill", "profile", "ir_path"):
            assert global_[3][key] == local[3][key], key
        assert records["origins"] == [
            (tmp_path / "placement-2.json", tmp_path / "placement-1.json")]
        assert records["checked"] == [
            ("A/B 对照的本地侧", records["sim_configs"][0][1]),
            ("A/B 对照的全局侧", records["sim_configs"][1][1])]
        # 两侧的仿真配置都由本地侧生效的配置改写而来，只换放置与输出目录。
        assert records["conf"][1][0] == tmp_path / "base.yaml"
        assert records["conf"][1][1] == tmp_path / "placement-1.json"
        assert "ir_path" not in records["conf"][1][2]
        assert "use_compiler_local_shapes" not in records["conf"][1][2]
        # 两次仿真各写各的目录：全局侧不落共享的 results/，副本目录带模型名。
        work = (tmp_path / "repo" / "test-results" / "full-pipeline-qwen3-32b"
                / "work").resolve()
        local_sim, global_sim = records["sims"]
        assert local_sim[1:] == (Path("/tmp/full_pipeline_pimir_qwen3_32b"),
                                 work / "results", work / "pim_traces")
        assert global_sim[1:] == (Path("/tmp/full_pipeline_global_qwen3_32b"),
                                  work / "results_global",
                                  work / "pim_traces_global")
        record = json.loads((log_dir / "ab_compare.json").read_text())
        assert (record["local"]["strategy"], record["global"]["strategy"]) == (
            "tp8_pp8", "tp1_pp8")
        assert record["local"]["placement"] == str(tmp_path / "placement-2.json")
        assert record["global"]["placement"] == str(tmp_path / "placement-1.json")
        assert record["ab_strategy"] == {
            "stages": 8, "requested_stages": 8, "derived": False, "reason": None}
        assert record["ratio"] == 2.0
        # 记录里的配置取自两侧的运行清单；没有限请求时它就是生效配置本身。
        for side, results_dir in (("local", work / "results"),
                                  ("global", work / "results_global")):
            entry = record[side]
            manifest = json.loads(
                (results_dir / "run_manifest.json").read_text())["config_file"]
            assert (entry["config"], entry["config_sha256"]) == (
                manifest["path"], manifest["sha256"])
            assert (entry["source_config"], entry["source_config_sha256"]) == (
                entry["config"], entry["config_sha256"])
        # 记录带着两侧的时间分解，比值不靠“理论上 ≈ 1/宽度”来解释。
        breakdown = ("total_time_s", "communication_time_s", "memory_service_time_s",
                     "host_orchestration_service_time_s")
        assert [record["local"][key] for key in breakdown] == [2.0, 20.0, 7.0, 0.5]
        assert [record["global"][key] for key in breakdown] == [1.0, 0.1, 5.0, 0.0]
        out = capsys.readouterr().out
        assert "A/B 对照未执行" not in out
        assert "tp1_pp8（每段首台 DPU 算整个算子）" in out
        # 比值不再宣称“理论上 ≈ 1/宽度”：段内张量并行的通信可能盖过省下的计算，
        # 两侧的通信与访存时间要一并给出，读的人才能解释比值。
        assert "理论上" not in out
        assert "通信" in out and "访存" in out

    def test_main_ab_global_export_failure_stops_before_simulation(
            self, monkeypatch, tmp_path, capsys, _recording_pipeline):
        """全局形状侧的放置导出因与容量无关的原因失败时，不换段数重试，主流程的导出与两次仿真都不启动。"""
        _, records = self._ab_pipeline(
            monkeypatch, tmp_path,
            export_error="命令失败（exit 1）：python scripts/export_pp_placement.py …\n"
                         "日志尾部：\nValueError: dpu0 的常驻 9,400,000,000 B 超过预算")

        assert rfp.main() == 1

        assert records["sims"] == [] and records["exports"] == []
        err = capsys.readouterr().err
        assert "A/B 对照的全局形状侧（tp1_pp8）" in err
        assert "9,400,000,000" in err
        assert "与容量无关" in err and "改试" in err

    def test_main_ab_fails_when_no_legal_stage_count_fits(
            self, monkeypatch, tmp_path, capsys, _recording_pipeline):
        """合法段数挨个试过都放不下时失败，不启动任何仿真，失败信息点名最后试的段数。"""
        _, records = self._ab_pipeline(monkeypatch, tmp_path, global_fits_from=999)

        assert rfp.main() == 1

        assert records["sims"] == [] and records["exports"] == []
        captured = capsys.readouterr()
        assert "A/B 对照的全局形状侧（tp1_pp64）" in captured.err
        assert "做不了 A/B 对照" in captured.err
        out = captured.out
        assert [step for step in ("自动改试 pp16", "自动改试 pp32", "自动改试 pp64")
                if step in out] == ["自动改试 pp16", "自动改试 pp32", "自动改试 pp64"]

    def test_main_ab_derives_stage_count_when_global_side_does_not_fit(
            self, monkeypatch, tmp_path, capsys, _recording_pipeline):
        """全局形状在请求的段数放不下时，对照自动改在更大的合法段数上做，主流程不变。

        pp8 的全局侧以内存超限导出失败，改试 pp16 成功；对照两侧都按 pp16 另导出，
        三次仿真依次是主流程、对照的本地侧与全局侧，A/B 记录写明实际段数与改试原因。
        """
        _, records = self._ab_pipeline(monkeypatch, tmp_path, global_fits_from=16)

        assert rfp.main() == 0

        log_dir = (tmp_path / "repo" / "test-results" / "full-pipeline-qwen3-32b").resolve()
        exports = records["exports"]
        assert [(stages, dpus) for stages, dpus, _, _ in exports] == [
            (16, 16), (8, 64), (16, 64)]
        global_, main, ab_local = exports
        assert [export[3].get("global_shapes", False) for export in exports] == [
            True, False, False]
        assert global_[3]["plan_path"] == log_dir / "ab_global_plan.json"
        plan = json.loads((log_dir / "ab_global_plan.json").read_text())
        assert (plan["num_dpus"], plan["num_stages"]) == (16, 16)
        # 对照的本地侧按 pp16 另出方案、另导出，编译输入与全局侧逐项相同。
        # 主流程自己那一次方案在先，对照本地侧那一次在后。
        assert [(args[2], args[3], args[4]) for args, _ in records["zero"][-1:]] == [
            (16, 64, log_dir / "ab-local")]
        assert ab_local[2] == log_dir / "ab-local"
        assert ab_local[3]["plan_path"] == tmp_path / "plan.json"
        for key in ("batch_sizes", "max_seq", "replicas", "kv_head_pin",
                    "per_slot_prefill", "profile", "ir_path"):
            assert global_[3][key] == ab_local[3][key], key
        assert records["origins"] == [
            (tmp_path / "placement-3.json", tmp_path / "placement-1.json")]
        assert [sim[0] for sim in records["sims"]] == ["ceva", "ab_local", "global"]
        work = log_dir / "work"
        assert records["sims"][1][1:] == (
            Path("/tmp/full_pipeline_ab_local_qwen3_32b"),
            work / "results_ab_local", work / "pim_traces_ab_local")
        assert records["checked"] == [
            ("A/B 对照的本地侧", records["sim_configs"][1][1]),
            ("A/B 对照的全局侧", records["sim_configs"][2][1])]
        record = json.loads((log_dir / "ab_compare.json").read_text())
        assert (record["local"]["strategy"], record["global"]["strategy"]) == (
            "tp4_pp16", "tp1_pp16")
        assert record["main"]["strategy"] == "tp8_pp8"
        assert record["ab_strategy"]["derived"] is True
        assert (record["ab_strategy"]["stages"],
                record["ab_strategy"]["requested_stages"]) == (16, 8)
        assert "pp8" in record["ab_strategy"]["reason"]
        assert "内存超限" in record["ab_strategy"]["reason"]
        assert record["ratio"] == 2.0
        out = capsys.readouterr().out
        assert "改试 pp16" in out and "主流程仍是 tp8_pp8" in out
        assert "段内张量并行宽度 4" in out

    def test_main_ab_explicit_stage_count_is_never_derived(
            self, monkeypatch, tmp_path, capsys, _recording_pipeline):
        """显式点名的 A/B 段数放不下时不改试别的段数，在主流程导出之前就失败。"""
        _, records = self._ab_pipeline(
            monkeypatch, tmp_path, global_fits_from=16,
            extra_argv=("--ab-num-stages", "8"))

        assert rfp.main() == 1

        assert records["sims"] == [] and records["exports"] == []
        captured = capsys.readouterr()
        err, out = captured.err, captured.out
        assert "A/B 对照的全局形状侧（tp1_pp8）" in err
        assert "内存超限" in err and "不会改试别的段数" in err and "--ab-num-stages" in err
        assert "改试" not in out

    def test_ab_num_stages_needs_ab_compare(
            self, monkeypatch, tmp_path, capsys, _recording_pipeline):
        """--ab-num-stages 只与 --ab-compare 一起使用，单独给出或整除不了 DPU 数都拒绝。"""
        _, records = self._ab_pipeline(monkeypatch, tmp_path)

        for argv in (("--ab-num-stages", "16"),
                     ("--ab-compare", "--ab-num-stages", "12")):
            monkeypatch.setattr(sys, "argv", _argv(
                "--model", "qwen3-32b", "--num-stages", "8", *argv))
            assert rfp.main() == 2
            assert "--ab-num-stages" in capsys.readouterr().err

        assert records["sims"] == [] and records["exports"] == []

    @pytest.mark.parametrize("argv, option", [
        (("--ab-compare", "--ab-num-stages", "0"), "--ab-num-stages"),
        (("--ab-compare", "--ab-num-stages", "-16"), "--ab-num-stages"),
        (("--ab-num-stages", "0"), "--ab-num-stages"),
        (("--ab-compare", "--num-stages", "0"), "--num-stages"),
        (("--ab-compare", "--num-stages", "-8"), "--num-stages"),
        (("--num-stages", "0"), "--num-stages"),
        (("--ab-compare", "--num-stages", "8", "--ab-num-stages", "12"), "--ab-num-stages")])
    def test_ab_stage_counts_must_be_positive_integers(
            self, monkeypatch, tmp_path, capsys, _recording_pipeline, argv, option):
        """A/B 相关的段数不是能整除 DPU 数的正整数时，在参数校验处给出可读错误并以 2 退出。

        0 以前触发未捕获的除零错误，负数以前能越过去；它们都不能走到读模型、导出或仿真。
        """
        monkeypatch.setattr(rfp, "step_a_model_ir",
                            lambda *args, **kwargs: pytest.fail("不应读模型"))
        monkeypatch.setattr(sys, "argv", _argv(
            "--model", "qwen3-32b", *argv, "--log-dir", str(tmp_path / "logs")))

        assert rfp.main() == 2

        err = capsys.readouterr().err
        assert option in err and "正整数" in err, err
        assert not (tmp_path / "logs").exists()

    def test_positive_stage_counts_pass_the_argument_check(
            self, monkeypatch, tmp_path, _recording_pipeline):
        """合法的正整数段数照常进入后面的流程：不点名时自动派生，点名 16 时按 16 做对照。"""

        class Checked(RuntimeError):
            """参数校验已通过、开始读模型。"""

        def stop(*args, **kwargs):
            raise Checked

        monkeypatch.setattr(rfp, "step_a_model_ir", stop)
        for argv in (("--num-stages", "8", "--ab-compare"),
                     ("--num-stages", "8", "--ab-compare", "--ab-num-stages", "16")):
            monkeypatch.setattr(sys, "argv", _argv(
                "--model", "qwen3-32b", *argv, "--log-dir", str(tmp_path / "logs")))
            with pytest.raises(Checked):
                rfp.main()

    def test_ab_plan_entries_reject_non_positive_stage_counts(self, tmp_path):
        """A/B 段数的每个入口都先要求正整数：直接调用时不再除零，也不造出负宽度的方案。"""
        source = tmp_path / "plan.json"
        source.write_text(json.dumps({
            "dpu_to_cluster": [[dpu // 8, dpu % 8] for dpu in range(64)]}))
        for stages in (0, -16):
            with pytest.raises(ValueError, match="正整数"):
                rfp.ab_global_plan(source, tmp_path, stages, 64)
            args = _make_args("--model", "qwen3-32b", "--num-stages", "8",
                              "--ab-compare", "--ab-num-stages", str(stages))
            args.num_dpus = 64
            with pytest.raises(ValueError, match="正整数"):
                rfp.ab_stage_candidates(args, tmp_path)

    @pytest.mark.parametrize("explicit", [(), ("--ab-num-stages", "4")])
    @pytest.mark.parametrize("stages", [0, -8])
    def test_ab_stage_candidates_rejects_non_positive_main_stage_count(
            self, tmp_path, stages, explicit):
        """自动候选的起点是主流程的段数，显式点名对照段数时它也参与过滤：两种情况都先验它是正整数。

        以前只在显式点名对照段数时才检查，直接调用时传 0 或负数照样返回候选。
        """
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        model_dir.joinpath("config.json").write_text(json.dumps(self._QWEN3_CONFIG))
        args = _make_args("--model", "qwen3-32b", "--num-stages", str(stages),
                          "--ab-compare", *explicit)
        args.num_dpus = 64

        with pytest.raises(ValueError, match="--num-stages"):
            rfp.ab_stage_candidates(args, model_dir)

    def test_ab_stage_candidates_follow_explicit_or_legal_values(self, tmp_path):
        """A/B 可用的段数：显式点名时只有那一个，否则是主流程段数起这台机器上合法的段数。"""
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        model_dir.joinpath("config.json").write_text(json.dumps(self._QWEN3_CONFIG))

        # main() 在解析画像之后才把 --num-dpus 的缺省值补成画像的核数，这里直接给 64。
        args = _make_args("--model", "qwen3-32b", "--num-stages", "8", "--ab-compare")
        args.num_dpus = 64
        assert rfp.ab_stage_candidates(args, model_dir) == [8, 16, 32, 64]
        args = _make_args("--model", "qwen3-32b", "--num-stages", "8", "--ab-compare",
                          "--ab-num-stages", "4")
        assert rfp.ab_stage_candidates(args, model_dir) == [4]
        # 32 层的模型切不出 64 段，合法的段数到 32 为止。
        model_dir.joinpath("config.json").write_text(json.dumps({
            **self._QWEN3_CONFIG, "num_hidden_layers": 32}))
        args = _make_args("--model", "qwen3-32b", "--num-stages", "8", "--ab-compare")
        args.num_dpus = 64
        assert rfp.ab_stage_candidates(args, model_dir) == [8, 16, 32]

    def test_ab_global_config_differs_only_in_placement_and_outputs(
            self, monkeypatch, tmp_path, _recording_pipeline):
        """A/B 两侧只差放置文件与输出目录，硬件、轨迹与调度参数逐项相同。

        两侧都按编译器产物的本地分片执行（全局侧产物的本地分片就是全局形状），
        `use_compiler_local_shapes` 在两侧都是场景默认的 true。
        """
        import yaml

        _, records = self._ab_pipeline(
            monkeypatch, tmp_path, scene=self._CEVA_SCENE)

        assert rfp.main() == 0

        assert [label for label, _, _, _ in records["sims"]] == ["ceva", "global"]
        local = _leaves(yaml.safe_load(records["sim_configs"][0][1].read_text()))
        global_ = _leaves(yaml.safe_load(records["sim_configs"][1][1].read_text()))
        changed = {path for path in set(local) | set(global_)
                   if local.get(path) != global_.get(path)}
        assert changed == {
            "scheduler.compiler_placement_file",
            "output.results_dir", "output.pim_traces_dir"}
        genesim = tmp_path / "genesim"
        assert global_["scheduler.compiler_placement_file"] == str(
            tmp_path / "placement-1.json")
        assert local["scheduler.compiler_placement_file"] == str(
            tmp_path / "placement-2.json")
        assert (local["scheduler.use_compiler_local_shapes"],
                global_["scheduler.use_compiler_local_shapes"]) == (True, True)
        for path in ("system.pim_type", "system.num_pim_devices",
                     "pim.clusters_per_device", "pim.clock_period_ns",
                     "pim.pim_trace_cycle_costs.LOADN_PER_BYTE",
                     "cpu_model.base_latency_us", "weight_deployment.strategy",
                     "comm_config.links", "ceva.engines_per_core",
                     "scheduler.max_inflight_requests", "trace.path",
                     "trace.num_requests", "model.ir_path"):
            assert local[path] == global_[path], path
        # 反向对照：场景里的硬件值变了，两侧同时变，差异集合仍是那三项。
        for old, new, path in (
                ("clock_period_ns: 1.3333333333", "clock_period_ns: 0.63",
                 "pim.clock_period_ns"),
                ("num_pim_devices: 8", "num_pim_devices: 16",
                 "system.num_pim_devices"),
                ("bandwidth_gbps: 2.16", "bandwidth_gbps: 64.0",
                 "comm_config.links")):
            (tmp_path / "base.yaml").write_text(self._CEVA_SCENE.replace(old, new))
            assert rfp.main() == 0
            followed = _leaves(yaml.safe_load(
                Path(records["sim_configs"][-1][1]).read_text()))
            assert followed[path] != global_[path], path
            assert {p for p in set(local) | set(followed)
                    if local.get(p) != followed.get(p)} - changed == {path}, path

    def test_ab_compare_limits_requests_on_both_sides(
            self, monkeypatch, tmp_path, _recording_pipeline):
        """`--max-requests` 对两侧同样生效：请求数不同就不是单变量对照。"""
        _, records = self._ab_pipeline(
            monkeypatch, tmp_path, extra_argv=("--max-requests", "1"))

        assert rfp.main() == 0
        assert [requests for _, _, requests in records["sim_configs"]] == [1, 1]

    def test_ab_compare_record_carries_the_configs_actually_simulated(
            self, monkeypatch, tmp_path, _recording_pipeline):
        """带 `--max-requests` 时，A/B 记录登记的是两次仿真实际读过的限请求配置。

        配置复制、限请求、清单核对都走真实实现，只有 genesim 仿真换成按真实做法
        写 summary.json 与 run_manifest.json 的桩：记录里的路径、摘要要与两侧的
        运行清单、落盘的限请求配置逐项一致，限请求之前的配置另记在来源字段里。
        """
        import hashlib

        import yaml

        _, records = self._ab_pipeline(
            monkeypatch, tmp_path, scene=self._CEVA_SCENE,
            extra_argv=("--max-requests", "1"))
        for name in ("verify_sidecar_freshness", "verify_sim_ir_matches_sidecar",
                     "verify_vendor_phase_freshness", "verify_trace_provenance"):
            monkeypatch.setattr(rfp, name, lambda *args, **kwargs: None)

        def fake_genesim(cmd, *, cwd, log_path, env=None):
            # genesim 的做法：把配置冻结成内容寻址副本，清单的 path 指向副本、
            # origin_path 指向装载时的文件。
            config = Path(cmd[cmd.index("--config") + 1])
            digest = hashlib.sha256(config.read_bytes()).hexdigest()
            results = Path(yaml.safe_load(config.read_text())["output"]["results_dir"])
            frozen = results / "inputs" / f"{config.stem}-{digest[:16]}.yaml"
            frozen.parent.mkdir(parents=True, exist_ok=True)
            frozen.write_bytes(config.read_bytes())
            (results / "summary.json").write_text(json.dumps({
                "total_time_s": 1.0 if results.name == "results_global" else 2.0,
                "throughput_tokens_per_s": 1.0}))
            (results / "run_manifest.json").write_text(json.dumps({"config_file": {
                "path": str(frozen), "origin_path": str(config), "sha256": digest}}))

        # 结果副本目录也指到临时目录：/tmp 下真实的副本目录不能被测试桩改写。
        monkeypatch.setattr(rfp, "_results_copy_dir",
                            lambda kind: tmp_path / f"copy-{kind}")
        monkeypatch.setattr(rfp, "step_e_simulate", REAL_STEP_E_SIMULATE)
        monkeypatch.setattr(rfp, "_run", fake_genesim)

        assert rfp.main() == 0

        log_dir = (tmp_path / "repo" / "test-results" / "full-pipeline-qwen3-32b").resolve()
        work = log_dir / "work"
        record = json.loads((log_dir / "ab_compare.json").read_text())
        for side, results_dir, limited_dir, config_dir in (
                ("local", work / "results", "limited_ceva", "ceva-config"),
                ("global", work / "results_global", "limited_global", "ab-config")):
            entry = record[side]
            manifest = json.loads(
                (results_dir / "run_manifest.json").read_text())["config_file"]
            limited = log_dir / limited_dir / "base.yaml"
            # 记录的配置就是运行清单登记的那一份限请求配置，摘要与落盘文件一致。
            assert entry["config"] == manifest["origin_path"] == str(limited)
            assert entry["config_sha256"] == manifest["sha256"] == hashlib.sha256(
                limited.read_bytes()).hexdigest()
            assert yaml.safe_load(limited.read_text())["trace"]["num_requests"] == 1
            # 限请求之前的配置另记在来源字段里，没有被限请求配置顶掉。
            source = log_dir / config_dir / "base.yaml"
            assert entry["source_config"] == str(source)
            assert entry["source_config_sha256"] == hashlib.sha256(
                source.read_bytes()).hexdigest()
            assert entry["source_config_sha256"] != entry["config_sha256"]
            # 来源配置还是场景原来的请求数，没有被限请求改写。
            assert yaml.safe_load(source.read_text())["trace"]["num_requests"] == (
                yaml.safe_load(self._CEVA_SCENE)["trace"]["num_requests"]) != 1
        # 对照控制仍然成立：两份限请求配置只差放置文件与两个输出目录。
        leaves = [_leaves(yaml.safe_load(path.read_text())) for path in (
            log_dir / "limited_ceva" / "base.yaml",
            log_dir / "limited_global" / "base.yaml")]
        assert {key for key in set(leaves[0]) | set(leaves[1])
                if leaves[0].get(key) != leaves[1].get(key)} == {
            "scheduler.compiler_placement_file", "output.results_dir",
            "output.pim_traces_dir"}

    @pytest.mark.parametrize("side", ["本地侧", "全局侧"])
    def test_ab_config_rejected_by_genesim_fails_before_simulation(
            self, monkeypatch, tmp_path, capsys, _recording_pipeline, side):
        """任一侧的配置过不了 genesim 的仿真口径校验，两次仿真都不启动。"""
        import subprocess

        real_verify = rfp.verify_sim_config_accepted
        plans_path, records = self._ab_pipeline(monkeypatch, tmp_path)
        checked = []

        def fake_run(cmd, **kwargs):
            checked.append(cmd[-1])
            rejected_at = 1 if side == "本地侧" else 2
            reason = ("CEVA 正式运行要求 scheduler.use_compiler_local_shapes=true"
                      if side == "全局侧" else "CEVA 正式运行缺少输入产物")
            return subprocess.CompletedProcess(
                cmd, 1 if len(checked) == rejected_at else 0,
                "", f"2026-12-18 09:00:00 [ERROR] GeneSim: {reason}。\n"
                if len(checked) == rejected_at else "")

        monkeypatch.setattr(rfp, "verify_sim_config_accepted", real_verify)
        monkeypatch.setattr(rfp.subprocess, "run", fake_run)

        assert rfp.main() == 1

        assert records["sims"] == []
        # 本地侧先校验；它通过之后才轮到全局侧。
        assert len(checked) == (1 if side == "本地侧" else 2)
        err = capsys.readouterr().err
        assert f"A/B 对照的{side}" in err

    def test_ab_global_plan_keeps_local_stage_lead_cores(self, tmp_path):
        """全局形状侧的方案：tp=1 单实例，每段落在按本地侧排布规则该段的首台 DPU 所在的核。"""
        for dpus, local_stages, replicas in ((64, 8, 1), (32, 4, 2)):
            mapping = [[dpu // 8, dpu % 8] for dpu in range(dpus * replicas)]
            source = tmp_path / f"source_{dpus}_{local_stages}_{replicas}.json"
            source.write_text(json.dumps({"dpu_to_cluster": mapping}))
            for stages in (local_stages, local_stages * 2):
                lead = dpus // stages
                plan = json.loads(rfp.ab_global_plan(
                    source, tmp_path / f"plans_{stages}", stages, dpus,
                    replicas).read_text())
                assert (plan["num_dpus"], plan["num_stages"]) == (stages, stages)
                assert plan["dpu_to_cluster"] == [
                    mapping[replica * dpus + stage * lead]
                    for replica in range(replicas) for stage in range(stages)]
                assert plan["source"] == "ab_global_shapes"

    @staticmethod
    def _ab_sidecars():
        """一对同源的放置：本地侧 tp2_pp2（4 台 DPU），全局侧 tp1_pp2（每段首台）。"""
        import copy

        cores = [[0, 0], [0, 1], [0, 2], [0, 3]]
        shared = {
            "version": 6, "ir_num_operators": 4,
            "hardware": {"mram_bytes_per_dpu": 8, "sys_reserve_bytes": 0,
                         "usable_mram_bytes": 8},
            "compiler": {"compile_profile_sha256": "p", "toolchain": {"flagtree": "t"}},
            "fused_activations": [{"layer": 0, "role": "gate_proj",
                                   "activation": "silu"}],
        }
        local = {**copy.deepcopy(shared), "dpu_to_cluster": cores, "operators": {
            "1": {"op_type": "GEMM", "shard_axis": "output_channel", "shards": [
                {"dpu_id": 0, "local_in_features": 8, "local_out_features": 4},
                {"dpu_id": 1, "local_in_features": 8, "local_out_features": 4}]},
            "2": {"op_type": "GEMM", "shard_axis": "input_channel", "shards": [
                {"dpu_id": 2, "local_in_features": 4, "local_out_features": 8},
                {"dpu_id": 3, "local_in_features": 4, "local_out_features": 8}]},
            "3": {"op_type": "RMSNORM", "shards": [], "dpu_id": 3,
                  "pimir_path": "norm-a.pimir.mlir"},
        }, "compiler": {**shared["compiler"], "strategy": {
            "name": "tp2_pp2", "num_dpus": 4, "num_stages": 2, "tp_width": 2,
            "replicas": 1}}}
        global_ = {**copy.deepcopy(shared), "dpu_to_cluster": [cores[0], cores[2]], "operators": {
            "1": {"op_type": "GEMM", "shards": [
                {"dpu_id": 0, "local_in_features": 8, "local_out_features": 8}]},
            "2": {"op_type": "GEMM", "shards": [
                {"dpu_id": 1, "local_in_features": 8, "local_out_features": 8}]},
            "3": {"op_type": "RMSNORM", "shards": [], "dpu_id": 1,
                  "pimir_path": "norm-a.pimir.mlir"},
        }, "compiler": {**shared["compiler"], "shape_caliber": "global",
                        "strategy": {
                            "name": "tp1_pp2", "num_dpus": 2, "num_stages": 2,
                            "tp_width": 1, "replicas": 1}}}
        return local, global_

    def test_ab_same_origin_accepts_matching_placements(self, tmp_path):
        local, global_ = self._ab_sidecars()
        (tmp_path / "local.json").write_text(json.dumps(local))
        (tmp_path / "global.json").write_text(json.dumps(global_))

        rfp.verify_ab_same_origin(tmp_path / "local.json", tmp_path / "global.json")

    @pytest.mark.parametrize("mutation, problem", [
        ("missing_op", "算子编号集合"),
        ("narrow_shard", "宽度不是本地侧分片拼起来的整体"),
        ("foreign_core", "没有落在本地侧该段的首台 DPU"),
        ("split_shard", "不止 1 个分片"),
        ("other_stage", "不在同一个流水段"),
        ("other_hardware", "硬件预算"),
        ("other_fusion", "融合清单"),
        ("other_profile", "画像摘要"),
        ("other_toolchain", "工具链"),
    ])
    def test_ab_same_origin_rejects_mismatched_placements(
            self, tmp_path, mutation, problem):
        """不同内容的放置不能冒充同一轮的对应产物：每一类不一致都要失败。"""
        local, global_ = self._ab_sidecars()
        ops = global_["operators"]
        if mutation == "missing_op":
            del ops["2"]
        elif mutation == "narrow_shard":
            ops["1"]["shards"][0]["local_out_features"] = 4
        elif mutation == "foreign_core":
            global_["dpu_to_cluster"] = [[0, 1], [0, 2]]
        elif mutation == "split_shard":
            ops["1"]["shards"] = [
                {"dpu_id": 0, "local_in_features": 8, "local_out_features": 4},
                {"dpu_id": 1, "local_in_features": 8, "local_out_features": 4}]
        elif mutation == "other_stage":
            ops["3"]["dpu_id"] = 0
        elif mutation == "other_hardware":
            global_["hardware"]["usable_mram_bytes"] = 16
        elif mutation == "other_fusion":
            global_["fused_activations"] = []
        elif mutation == "other_profile":
            global_["compiler"]["compile_profile_sha256"] = "q"
        else:
            global_["compiler"]["toolchain"] = {"flagtree": "u"}
        (tmp_path / "local.json").write_text(json.dumps(local))
        (tmp_path / "global.json").write_text(json.dumps(global_))

        with pytest.raises(rfp.StepFailed, match=problem):
            rfp.verify_ab_same_origin(
                tmp_path / "local.json", tmp_path / "global.json")

    @staticmethod
    def _fake_simulation(results: Path, recorded: list, *, rewrite_to: Path | None = None):
        """代替仿真子进程：按真实 genesim 的做法登记启动时读到的配置，并写出结果与清单。

        rewrite_to 给出时模拟“限请求配置在仿真期间被改写”：清单登记它的摘要。
        """
        import hashlib

        def run(cmd, *, cwd, log_path, env=None):
            config = Path(cmd[cmd.index("--config") + 1])
            source = config if rewrite_to is None else rewrite_to
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            recorded.append((config, digest))
            results.mkdir(parents=True, exist_ok=True)
            (results / "summary.json").write_text(json.dumps(
                {"total_time_s": 1.0, "throughput_tokens_per_s": 1.0}))
            (results / "run_manifest.json").write_text(json.dumps(
                {"config_file": {"path": str(config), "sha256": digest}}))

        return run

    def test_ab_limited_configs_keep_separate_paths_and_match_manifests(
            self, monkeypatch, tmp_path):
        """`--max-requests` 的两份限请求配置各走各的路径，内容互不覆盖。

        仿真子进程换成桩，配置复制、文件读写与清单核对都是真实执行：两侧的源配置
        同名，此前都写到日志目录下的同一个文件，后跑的全局侧覆盖先跑的本地侧。
        """
        import hashlib

        import yaml

        for name in ("verify_sidecar_freshness", "verify_sim_ir_matches_sidecar",
                     "verify_vendor_phase_freshness", "verify_trace_provenance"):
            monkeypatch.setattr(rfp, name, lambda *args, **kwargs: None)
        scene = tmp_path / "ceva_64core_4e.yaml"
        scene.write_text(self._CEVA_SCENE)
        local = ceva_sim_config(
            scene, tmp_path / "ceva-config", tmp_path / "local_placement.json",
            pipeline_overlap=True, ir_path=tmp_path / "local.ir",
            results_dir=tmp_path / "results", pim_traces_dir=tmp_path / "pim_traces")
        global_ = ceva_sim_config(
            scene, tmp_path / "ab-config", tmp_path / "global_placement.json",
            ir_path=tmp_path / "global.ir",
            results_dir=tmp_path / "results_global",
            pim_traces_dir=tmp_path / "pim_traces_global")
        recorded = []
        for label, config, results in (("ceva", local, tmp_path / "results"),
                                       ("global", global_, tmp_path / "results_global")):
            monkeypatch.setattr(rfp, "_run", self._fake_simulation(results, recorded))
            rfp.step_e_simulate(tmp_path, config, tmp_path, label=label, max_requests=1,
                                sim_results=results, trace_dir=tmp_path / f"traces-{label}")

        (local_used, local_digest), (global_used, global_digest) = recorded
        assert local_used != global_used
        assert local_used.name == global_used.name == local.name
        assert local_used.parent == tmp_path / "limited_ceva"
        assert global_used.parent == tmp_path / "limited_global"
        # 先跑的本地侧没有被后跑的全局侧覆盖：请求数相同，其余各自保留。
        local_text, global_text = local_used.read_text(), global_used.read_text()
        assert hashlib.sha256(local_text.encode()).hexdigest() == local_digest
        assert hashlib.sha256(global_text.encode()).hexdigest() == global_digest
        local_loaded, global_loaded = yaml.safe_load(local_text), yaml.safe_load(global_text)
        assert (local_loaded["trace"]["num_requests"],
                global_loaded["trace"]["num_requests"]) == (1, 1)
        assert local_loaded["scheduler"]["compiler_placement_file"].endswith(
            "local_placement.json")
        assert global_loaded["scheduler"]["compiler_placement_file"].endswith(
            "global_placement.json")
        assert local_loaded["scheduler"]["pipeline_overlap"] is True
        assert "pipeline_overlap" not in global_loaded["scheduler"]
        assert local_loaded["model"]["ir_path"].endswith("local.ir")

    def test_sim_config_snapshot_rejects_rewritten_limited_config(
            self, monkeypatch, tmp_path):
        """仿真清单登记的配置摘要与限请求配置文件对不上时失败，不产出可追溯性受损的结果。"""
        for name in ("verify_sidecar_freshness", "verify_sim_ir_matches_sidecar",
                     "verify_vendor_phase_freshness", "verify_trace_provenance"):
            monkeypatch.setattr(rfp, name, lambda *args, **kwargs: None)
        source = tmp_path / "conf" / "ceva_64core_4e.yaml"
        source.parent.mkdir()
        source.write_text("scheduler: {}\n")
        other = tmp_path / "other.yaml"
        other.write_text("scheduler:\n  use_compiler_local_shapes: false\n")
        monkeypatch.setattr(rfp, "_run", self._fake_simulation(
            tmp_path / "results", [], rewrite_to=other))

        with pytest.raises(rfp.StepFailed, match="限请求配置"):
            rfp.step_e_simulate(
                tmp_path, source, tmp_path, label="ceva", max_requests=1,
                sim_results=tmp_path / "results", trace_dir=tmp_path / "traces")

    def test_limited_config_stays_in_the_log_dir(self, monkeypatch, tmp_path):
        """按名字给出的配置在 genesim 仓的 conf/ 里，它的限请求副本也不写进仓里。"""
        for name in ("verify_sidecar_freshness", "verify_sim_ir_matches_sidecar",
                     "verify_vendor_phase_freshness", "verify_trace_provenance"):
            monkeypatch.setattr(rfp, name, lambda *args, **kwargs: None)
        genesim = tmp_path / "genesim"
        source = genesim / "conf" / "sim_x.yaml"
        source.parent.mkdir(parents=True)
        source.write_text("scheduler: {}\n")
        recorded = []
        monkeypatch.setattr(rfp, "_run", self._fake_simulation(
            tmp_path / "results", recorded))

        rfp.step_e_simulate(genesim, "sim_x.yaml", tmp_path / "logs", label="ceva",
                            max_requests=1, sim_results=tmp_path / "results",
                            trace_dir=tmp_path / "traces")

        (used, _digest), = recorded
        assert used == tmp_path / "logs" / "limited_ceva" / "sim_x.yaml"
        assert source.read_text() == "scheduler: {}\n"
        assert [path.name for path in (genesim / "conf").iterdir()] == ["sim_x.yaml"]

    @pytest.mark.parametrize("returncode, stderr, problem", [
        (0, "[INFO] GeneSim: Configuration validation passed", None),
        (1, "[ERROR] GeneSim: CEVA 正式运行缺少输入产物 model.ir_path='x'。\n"
            "[ERROR] GeneSim: Configuration validation failed",
         "CEVA 正式运行缺少输入产物"),
        (1, "Traceback: ModuleNotFoundError: No module named 'config_loader'",
         "ModuleNotFoundError")])
    def test_verify_sim_config_accepted_reports_genesim_errors(
            self, monkeypatch, returncode, stderr, problem):
        """校验口径只有 genesim 一份：通过就放行，不通过把它报的错原样带回。"""
        import subprocess

        calls = []

        def fake_run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            return subprocess.CompletedProcess(cmd, returncode, "", stderr)

        monkeypatch.setattr(rfp.subprocess, "run", fake_run)
        config = Path("/tmp/logs/ab-config/base.yaml")

        if problem is None:
            rfp.verify_sim_config_accepted(
                Path("/tmp/genesim"), config, "A/B 对照的全局侧")
        else:
            with pytest.raises(rfp.StepFailed, match=problem) as refused:
                rfp.verify_sim_config_accepted(
                    Path("/tmp/genesim"), config, "A/B 对照的全局侧")
            assert "A/B 对照的全局侧" in str(refused.value)
        ((cmd, kwargs),) = calls
        assert cmd[0] == sys.executable and cmd[-1] == str(config)
        assert "validate(mode='simulation')" in cmd[2]
        assert kwargs["cwd"] == Path("/tmp/genesim")
        assert kwargs["env"]["PYTHONPATH"] == "src"

    def test_main_default_model_keeps_llama2_names(
            self, monkeypatch, tmp_path, capsys, _recording_pipeline):
        seen, llama_dir, _ = _recording_pipeline
        monkeypatch.setattr(sys, "argv", _argv())
        assert rfp.main() == 0
        (_, model_dir, log_dir), kwargs = seen["a"][-1]
        assert kwargs["out_path"] == log_dir / "work" / "models" / "llama2_7b.ir"
        assert model_dir == llama_dir
        test_results = (tmp_path / "repo" / "test-results").resolve()
        assert log_dir == test_results / "full-pipeline"
        assert seen["e"][-1][1]["results_dir"] == Path("/tmp/full_pipeline_pimir")
        assert "Llama2-7B 全流程：tp16_pp4（64 台 DPU）" in capsys.readouterr().out

    def test_bcd_export_passes_model_only_for_non_default_model(
            self, monkeypatch, tmp_path):
        """下发给导出脚本的命令行：非默认模型才带 --model，默认模型逐项不变。"""
        captured = []

        def fake_run(cmd, *, cwd, log_path, env=None):
            captured.append(list(cmd))

        monkeypatch.setattr(rfp, "_run", fake_run)
        monkeypatch.setattr(rfp, "check_sidecar_entries", lambda ops: (1, 0))
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        pimir = tmp_path / "op.pimir.mlir"
        pimir.write_text("")
        ir_path = tmp_path / "skeleton.ir"

        def export(stem):
            monkeypatch.setattr(rfp, "_ACTIVE_STEM", stem)
            (models_dir / f"{stem}_tp8_pp8_placement.json").write_text(json.dumps({
                "operators": {"op0": {"pimir_path": str(pimir)}},
                "requires_pimir": True,
            }))
            return rfp.step_bcd_export(8, 64, tmp_path / f"logs-{stem}",
                                       ir_path=ir_path, models_dir=models_dir)

        qwen3_sidecar = export("qwen3_32b")
        llama2_sidecar = export("llama2_7b")
        llama2_cmd = [
            "python", "scripts/export_pp_placement.py",
            "--num-stages", "8", "--num-dpus", "64", "--measure-kernel-tiles",
            "--profile", str(rfp.DEFAULT_PROFILE),
            "--ir", str(ir_path), "--out-dir", str(models_dir),
        ]
        assert captured == [
            llama2_cmd[:2] + ["--model", "qwen3-32b"] + llama2_cmd[2:],
            llama2_cmd,
        ]
        assert qwen3_sidecar == models_dir / "qwen3_32b_tp8_pp8_placement.json"
        assert llama2_sidecar == models_dir / "llama2_7b_tp8_pp8_placement.json"

    def test_plan_and_refined_ir_names_follow_the_active_model(
            self, monkeypatch, tmp_path):
        """0 步的方案文件与 A2 步的精化 IR、成本扩展文件按当前模型名命名。"""
        commands = []
        ir_path = tmp_path / "skeleton.ir"
        ir_path.write_text(json.dumps(
            {"operators": [{"op_id": 0}, {"op_id": 1}]}))
        sim_config = tmp_path / "ceva_64core_4e.yaml"
        sim_config.write_text("scheduler: {}\n")

        def fake_run(cmd, *, cwd, log_path, env=None):
            commands.append(list(cmd))
            if "--out" in cmd:
                Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps({
                    "dpu_to_cluster": [[0, i] for i in range(64)],
                    "num_stages": int(cmd[cmd.index("--num-stages") + 1]),
                    "num_dpus": 64}))
            else:
                Path(cmd[cmd.index("--out-ir") + 1]).write_text(ir_path.read_text())

        monkeypatch.setattr(rfp, "_run", fake_run)
        monkeypatch.setattr(rfp, "refine_identity_matches", lambda *args: False)
        level = rfp._refine_ir_level()
        names = []
        for stem, stages in (("qwen3_32b", 8), ("llama2_7b", 4)):
            monkeypatch.setattr(rfp, "_ACTIVE_STEM", stem)
            models_dir = tmp_path / stem
            models_dir.mkdir()
            names.append(rfp.step_zero_pu_mapping(
                tmp_path, ir_path, stages, 64, tmp_path / "logs",
                sim_config=sim_config, out_dir=models_dir).name)
            names.append(rfp.step_a2_refine_pimir_ir(
                tmp_path, ir_path, tmp_path / "logs", models_dir=models_dir).name)
            sidecar = commands[-1][commands[-1].index("--sidecar") + 1]
            names.append(Path(sidecar).name)
        assert names == [
            "qwen3_32b_tp8_pp8_plan.json", "qwen3_32b_pimir.ir",
            f"qwen3_32b_{level}_extensions.json",
            "llama2_7b_tp16_pp4_plan.json", "llama2_7b_pimir.ir",
            f"llama2_7b_{level}_extensions.json",
        ]

    def test_qwen3_with_default_num_stages_is_rejected_with_legal_values(
            self, monkeypatch, tmp_path, capsys):
        """`--num-stages` 缺省仍是 4，而 4 对 qwen3-32b 不合法。

        入口不另加策略校验：拒绝来自放置导出子进程，合法取值随日志尾部
        回到本流程，退出码非零。
        """
        model_dir = tmp_path / "qwen3-32b"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps(_QWEN3_32B_CONFIG))
        monkeypatch.setenv("QWEN3_32B_MODEL_DIR", str(model_dir))
        monkeypatch.setattr(rfp, "_ACTIVE_STEM", "llama2_7b")
        monkeypatch.setattr(rfp, "step_a_model_ir",
                            lambda *args, **kwargs: tmp_path / "qwen3_32b.ir")
        monkeypatch.setattr(sys, "argv", _argv(
            "--model", "qwen3-32b", "--no-pu-mapping", "--skip-simulation",
            "--log-dir", str(tmp_path / "logs")))
        assert rfp.main() == 1
        err = capsys.readouterr().err
        for name in ("tp8_pp8", "tp4_pp16", "tp2_pp32", "tp1_pp64"):
            assert name in err, f"提示里缺合法策略 {name}：\n{err}"
