"""run_full_pipeline 的 phase 链路两态开关单测（设计 4.4/4.5）。

覆盖：默认态完全不触碰插入步骤、phase 态步骤顺序与成对输入约束、
ceva 后端显式拒绝新开关、E' 临时 conf 写入 vendor 键、sidecar 与 bundle
的 generation_digest 新鲜度核对、仿真后 cost_source 与 gaps 校验。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from scripts import run_full_pipeline as rfp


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
