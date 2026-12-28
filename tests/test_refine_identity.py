"""精化产物内容寻址身份的单测（round07 问题4、round08 问题3）。

复现评审反例的基线：同编号异内容 IR、4e/1e 画像切换在旧判据（算子编号
序列一致即跳过）下都返回 flops=999999 的陈旧产物、精化命令数为 0（评审
探针与本轮修复前实测一致）。这里钉住新判据：身份清单逐项一致才复用。
round08 问题3 补工具链面：opcompiler_bridge 源码、FlagTree 工具选择与
工具内容变化都换身份，只有文件级读取、不初始化运行环境。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

from genesim_bridge import refine_identity as ri
from genesim_bridge.refine_identity import (refine_identity,
                                            refine_identity_matches,
                                            write_refine_identity)
from scripts import run_full_pipeline as rfp


@pytest.fixture(autouse=True)
def _clear_tool_identity_cache():
    """工具内容摘要有进程内缓存：打桩期间算出的摘要不能留给后面的用例。"""
    ri._tool_sha256.cache_clear()
    yield
    ri._tool_sha256.cache_clear()

_IR_OPS = [{"op_id": 0, "op_type": "GEMM", "semantic_role": "q_proj"},
           {"op_id": 1, "op_type": "RMSNORM", "semantic_role": ""}]
_STALE_OPS = [{"op_id": 0, "op_type": "GEMM", "semantic_role": "q_proj",
               "flops": 999999},
              {"op_id": 1, "op_type": "RMSNORM", "semantic_role": "",
               "flops": 999999}]


@pytest.fixture(autouse=True)
def _clean_tool_identity_cache():
    """工具链身份按进程缓存：用例前后各清一次，改过工具选择的身份不串到别的用例。"""
    ri._tool_sha256.cache_clear()
    yield
    ri._tool_sha256.cache_clear()


class TestRefineIdentityModule:
    """身份模块：逐输入变化都换身份，完全一致才允许复用。"""

    def test_identity_binds_every_input(self, tmp_path):
        ir = tmp_path / "model.ir"
        ir.write_text("ir-v1")
        profile = tmp_path / "profile.json"
        profile.write_text("profile-v1")
        placement = tmp_path / "placement.json"
        placement.write_text("placement-v1")
        base = refine_identity(ir, seq_len=128, ir_level="pimir",
                               profile=profile, placement=placement,
                               fusion_from=placement)
        same = refine_identity(ir, seq_len=128, ir_level="pimir",
                               profile=profile, placement=placement,
                               fusion_from=placement)
        assert base == same
        ir.write_text("ir-v2")
        assert refine_identity(
            ir, seq_len=128, ir_level="pimir", profile=profile,
            placement=placement, fusion_from=placement) != base, "源 IR 内容必须进身份"
        profile.write_text("profile-v2")
        assert refine_identity(
            ir, seq_len=128, ir_level="pimir", profile=profile,
            placement=placement, fusion_from=placement) != base, "画像内容必须进身份"
        assert refine_identity(
            ir, seq_len=128, ir_level="ttir", profile=profile,
            placement=placement, fusion_from=placement) != base, "ir_level 必须进身份"
        assert refine_identity(
            ir, seq_len=256, ir_level="pimir", profile=profile,
            placement=placement, fusion_from=placement) != base, "序列长度必须进身份"

    def test_matches_requires_manifest_products_and_equality(self, tmp_path):
        ir = tmp_path / "model.ir"
        ir.write_text("ir-v1")
        out = tmp_path / "refined.ir"
        side = tmp_path / "refined_extensions.json"
        identity = refine_identity(ir, seq_len=128, ir_level="pimir")
        assert not refine_identity_matches(out, side, identity), "产物缺失不得复用"
        out.write_text("refined")
        assert not refine_identity_matches(out, side, identity), "sidecar 缺失不得复用"
        side.write_text("{}")
        assert not refine_identity_matches(out, side, identity), "清单缺失不得复用"
        write_refine_identity(out, side, identity)
        assert refine_identity_matches(out, side, identity)
        ir.write_text("ir-v2")
        assert not refine_identity_matches(
            out, side, refine_identity(ir, seq_len=128, ir_level="pimir")), (
            "源 IR 变化后不得复用")


class TestToolchainIdentity:
    """round08 问题3：工具链身份覆盖算子编译链与 FlagTree 工具内容。"""

    def test_flagtree_selection_changes_identity(self, monkeypatch):
        # 评审探针：仅改变 FLAGTREE_PREFIX（换一份 FlagTree 安装）——工具
        # 选择是成本生成器身份的一部分，前后必须不同。
        ri._tool_sha256.cache_clear()
        before = ri._tool_sha256()
        monkeypatch.setenv("FLAGTREE_PREFIX", str(
            Path(__file__).parent / "nonexistent-flagtree"))
        ri._tool_sha256.cache_clear()
        after = ri._tool_sha256()
        assert before != after, "FlagTree 工具选择变化必须换身份"
        assert ri._tool_sha256() == after, "同进程同选择身份稳定"

    def test_tool_content_changes_identity(self, tmp_path, monkeypatch):
        # 工具内容变化（triton-opt 换二进制）必须换身份；OPCOMPILER_
        # TRITON_OPT 是驱动公开的选择覆盖入口。
        fake = tmp_path / "triton-opt"
        fake.write_bytes(b"tool-v1")
        monkeypatch.setenv("OPCOMPILER_TRITON_OPT", str(fake))
        ri._tool_sha256.cache_clear()
        before = ri._tool_sha256()
        fake.write_bytes(b"tool-v2")
        ri._tool_sha256.cache_clear()
        after = ri._tool_sha256()
        assert before != after, "工具内容变化必须换身份"

    def test_opcompiler_source_changes_identity(self, tmp_path, monkeypatch):
        # 算子编译实现源码（cost_extractor 真正调用的 opcompiler_bridge）
        # 变化必须换身份——「输入文件相同」不等于「成本生成器相同」。
        ri._tool_sha256.cache_clear()
        before = ri._tool_sha256()
        real_read = Path.read_bytes

        def _patched_read(self):
            if self.parent.name == "opcompiler_bridge":
                return b"changed-opcompiler-source"
            return real_read(self)

        with mock.patch.object(Path, "read_bytes", _patched_read):
            ri._tool_sha256.cache_clear()
            after = ri._tool_sha256()
        assert before != after, "opcompiler_bridge 源码变化必须换身份"

    def test_cost_contract_source_changes_identity(self):
        # round09 问题2：成本契约源码（contracts/op_semantics.py 经
        # op_classify 与 driver 直接决定算子展开与成本生成）变化必须换
        # 身份——按目录枚举曾漏掉 contracts，改该文件前后身份相同。
        ri._tool_sha256.cache_clear()
        before = ri._tool_sha256()
        real_read = Path.read_bytes

        def _patched_read(self):
            if self.name == "op_semantics.py":
                return real_read(self) + b"# tampered\n"
            return real_read(self)

        with mock.patch.object(Path, "read_bytes", _patched_read):
            ri._tool_sha256.cache_clear()
            after = ri._tool_sha256()
        assert before != after, "成本契约源码变化必须换身份"

    def test_tampered_products_rejected(self, tmp_path):
        # round09 问题2：复用判据必须核对产物本体——被篡改的输出 IR、
        # 被篡改的 sidecar、清单换绑到另一份 sidecar 路径都不得复用；
        # 完全一致才允许复用（合法对照）。
        src = tmp_path / "model.ir"
        src.write_text("ir-v1")
        out = tmp_path / "refined.ir"
        out.write_text("refined")
        side = tmp_path / "side.json"
        side.write_text("{}")
        identity = refine_identity(src, seq_len=128, ir_level="pimir")
        write_refine_identity(out, side, identity)
        assert refine_identity_matches(out, side, identity), "合法对照必须可复用"
        out.write_text("tampered-ir")
        assert not refine_identity_matches(out, side, identity), (
            "输出 IR 被篡改后不得复用")
        out.write_text("refined")
        side.write_text('{"tampered": true}')
        assert not refine_identity_matches(out, side, identity), (
            "sidecar 被篡改后不得复用")
        side.write_text("{}")
        other = tmp_path / "other.json"
        other.write_text("{}")
        write_refine_identity(out, other, identity)
        assert not refine_identity_matches(out, side, identity), (
            "清单换绑 sidecar 路径后不得按原 sidecar 复用")
        write_refine_identity(out, side, identity)
        assert refine_identity_matches(out, side, identity)

    def test_same_scenario_keeps_identity(self):
        # 合法复用对照：同进程内不换任何输入，身份稳定（含工具内容缓存）。
        ri._tool_sha256.cache_clear()
        first = ri._tool_sha256()
        second = ri._tool_sha256()
        assert first == second

    def test_check_fresh_does_not_init_runtime_env(self, tmp_path):
        # --check-fresh 只读身份：不初始化另一套运行环境（CPATH/
        # TRITON_PTXAS_PATH 不能被改写），子进程退出码语义不变。
        script = Path(ri.genesim_root()) / "scripts/refine_ir_with_flagtree.py"
        ir = tmp_path / "model.ir"
        ir.write_text("ir-v1")
        out = tmp_path / "refined.ir"
        out.write_text("refined")
        side = tmp_path / "side.json"
        side.write_text("{}")
        env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp",
               "PYTHONHASHSEED": "0"}
        result = subprocess.run(
            [sys.executable, str(script), "--ir", str(ir), "--out-ir",
             str(out), "--sidecar", str(side), "--seq-len", "128",
             "--ir-level", "pimir", "--check-fresh"],
            capture_output=True, text=True, env=env)
        assert result.returncode == 1, "清单缺失应判陈旧（无环境依赖）"


class TestStepA2ScenarioIdentity:
    """step_a2 的四组复现场景（评审问题4 的验收组）。"""

    def _world(self, tmp_path):
        genesim = tmp_path / "genesim"
        (genesim / "models").mkdir(parents=True)
        ir = genesim / "models" / "llama2_7b.ir"
        ir.write_text(json.dumps({"operators": _IR_OPS}))
        stale = genesim / "models" / rfp._PIMIR_IR_NAME
        stale.write_text(json.dumps({"operators": _STALE_OPS}))
        level = "oplevel"
        sidecar = genesim / "models" / f"llama2_7b_{level}_extensions.json"
        sidecar.write_text(json.dumps({"ir_level": level}))
        placement = tmp_path / "placement.json"
        placement.write_text('{"fused_activations": []}')
        return genesim, ir, stale, sidecar, placement

    def _run_step(self, genesim, ir, placement, profile, calls):
        rfp._ACTIVE_PROFILE = profile
        with mock.patch.object(
                rfp, "_run",
                lambda cmd, *, cwd, log_path, env=None: calls.append(cmd)):
            return rfp.step_a2_refine_pimir_ir(genesim, ir, genesim, placement)

    def test_same_numbered_different_content_ir_re_refines(self, tmp_path):
        # 同编号异内容：清单绑的是旧源 IR，当前 IR 内容不同必须重精化。
        genesim, ir, stale, sidecar, placement = self._world(tmp_path)
        profile = rfp._REPO_ROOT / "contracts/profiles/ceva_64core_4e.json"
        old_ir_content = json.dumps(
            {"operators": [_IR_OPS[0], _IR_OPS[1], {"op_id": 2, "extra": True}]})
        write_refine_identity(
            stale, sidecar,
            refine_identity(_write(tmp_path, "old.ir", old_ir_content),
                            seq_len=128, ir_level="oplevel", profile=profile,
                            fusion_from=placement))
        calls = []
        out = self._run_step(genesim, ir, placement, profile, calls)
        assert len(calls) == 1, "同编号异内容 IR 必须重新精化"
        assert out == stale

    def test_profile_change_re_refines(self, tmp_path):
        # 画像变化（4e→1e）：成本场景不同，必须重精化，不得返回陈旧产物。
        genesim, ir, stale, sidecar, placement = self._world(tmp_path)
        p4e = rfp._REPO_ROOT / "contracts/profiles/ceva_64core_4e.json"
        p1e = rfp._REPO_ROOT / "contracts/profiles/ceva_64core_1e.json"
        write_refine_identity(
            stale, sidecar,
            refine_identity(ir, seq_len=128, ir_level="oplevel", profile=p4e,
                            fusion_from=placement))
        for profile in (p4e, p1e):
            calls = []
            out = self._run_step(genesim, ir, placement, profile, calls)
            data = json.loads(out.read_text())
            if profile == p4e:
                assert calls == [] and data["operators"][0]["flops"] == 999999, (
                    "完全同场景允许复用（本用例先证 4e 复用成立）")
            else:
                assert len(calls) == 1, "换画像必须重新精化"

    def test_placement_change_re_refines(self, tmp_path):
        # 放置（融合清单来源）变化：必须重精化。
        genesim, ir, stale, sidecar, placement = self._world(tmp_path)
        profile = rfp._REPO_ROOT / "contracts/profiles/ceva_64core_4e.json"
        write_refine_identity(
            stale, sidecar,
            refine_identity(ir, seq_len=128, ir_level="oplevel", profile=profile,
                            fusion_from=placement))
        placement.write_text('{"fused_activations": ["op15"]}')
        calls = []
        self._run_step(genesim, ir, placement, profile, calls)
        assert len(calls) == 1, "放置内容变化必须重新精化"

    def test_fully_same_scenario_skips(self, tmp_path):
        # 合法完全同场景：身份逐项一致，跳过重精化（0 条命令）。
        genesim, ir, stale, sidecar, placement = self._world(tmp_path)
        profile = rfp._REPO_ROOT / "contracts/profiles/ceva_64core_4e.json"
        write_refine_identity(
            stale, sidecar,
            refine_identity(ir, seq_len=128, ir_level="oplevel", profile=profile,
                            fusion_from=placement))
        calls = []
        out = self._run_step(genesim, ir, placement, profile, calls)
        assert calls == [], "完全同场景应跳过重精化"
        data = json.loads(out.read_text())
        assert data["operators"][0]["flops"] == 999999, "复用时返回既有产物"


def _write(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content)
    return path


class TestRefineScriptCheckFresh:
    """refine 入口的 --check-fresh：不精化、按内容身份给退出码。"""

    def _script(self):
        genesim = Path(__file__).resolve().parents[1]
        script = None
        from genesim_bridge.paths import genesim_root
        script = Path(genesim_root()) / "scripts/refine_ir_with_flagtree.py"
        return script

    def test_check_fresh_exit_codes(self, tmp_path):
        script = self._script()
        ir = tmp_path / "model.ir"
        ir.write_text("ir-v1")
        out = tmp_path / "refined.ir"
        out.write_text("refined")
        side = tmp_path / "side.json"
        side.write_text("{}")
        profile = tmp_path / "profile.json"
        profile.write_text("profile-v1")
        base_cmd = [sys.executable, str(script), "--ir", str(ir),
                    "--out-ir", str(out), "--sidecar", str(side),
                    "--seq-len", "128", "--ir-level", "pimir",
                    "--profile", str(profile), "--check-fresh"]
        result = subprocess.run(base_cmd, capture_output=True, text=True)
        assert result.returncode == 1, "清单缺失应判陈旧"
        # 用与脚本同一套身份逻辑落清单，再检查即新鲜。
        identity = refine_identity(ir, seq_len=128, ir_level="pimir",
                                   profile=profile)
        write_refine_identity(out, side, identity)
        result = subprocess.run(base_cmd, capture_output=True, text=True)
        assert result.returncode == 0, "身份一致应判新鲜"
        assert "fresh" in result.stdout
        ir.write_text("ir-v2")
        result = subprocess.run(base_cmd, capture_output=True, text=True)
        assert result.returncode == 1, "源 IR 变化应判陈旧"
