"""站点路径配置单测。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import genesim_bridge.paths as paths


def _use_config(monkeypatch, tmp_path: Path, config: dict) -> Path:
    config_path = tmp_path / "paths.json"
    config_path.write_text(json.dumps(config))
    monkeypatch.setattr(paths, "_CONFIG_FILE", config_path)
    for env_var in paths._ENV_VARS.values():
        monkeypatch.delenv(env_var, raising=False)
    return config_path


def test_paths_are_read_from_paths_json(monkeypatch, tmp_path) -> None:
    _use_config(
        monkeypatch,
        tmp_path,
        {
            "pytorch_env_script": "/customer/pytorch/env-pytorch.sh",
            "llama2_7b_model_dir": "/customer/models/Llama-2-7b-hf",
            "flagtree_prefix": "/customer/flagTree",
            "genesim_root": "/customer/genesim",
        },
    )

    assert paths.pytorch_env_script() == Path("/customer/pytorch/env-pytorch.sh")
    assert paths.llama2_7b_model_dir() == Path("/customer/models/Llama-2-7b-hf")
    assert paths.flagtree_prefix() == Path("/customer/flagTree")
    assert paths.genesim_root() == Path("/customer/genesim")


def test_environment_variable_overrides_paths_json(monkeypatch, tmp_path) -> None:
    _use_config(monkeypatch, tmp_path, {"flagtree_prefix": "/customer/flagTree"})
    monkeypatch.setenv("FLAGTREE_PREFIX", "/override/flagTree")

    assert paths.flagtree_prefix() == Path("/override/flagTree")


def test_model_dir_of_resolves_by_name(monkeypatch, tmp_path) -> None:
    _use_config(
        monkeypatch,
        tmp_path,
        {
            "llama2_7b_model_dir": "/customer/models/Llama-2-7b-hf",
            "qwen3_32b_model_dir": "/customer/models/Qwen3-32B",
        },
    )

    assert paths.model_dir_of("llama2-7b") == paths.llama2_7b_model_dir()
    assert paths.model_dir_of("qwen3-32b") == paths.qwen3_32b_model_dir()
    assert paths.model_dir_of("qwen3-32b") == Path("/customer/models/Qwen3-32B")
    monkeypatch.setenv("QWEN3_32B_MODEL_DIR", "/override/Qwen3-32B")
    assert paths.model_dir_of("qwen3-32b") == Path("/override/Qwen3-32B")

    with pytest.raises(ValueError) as exc_info:
        paths.model_dir_of("qwen3-30b")
    assert "qwen3-30b" in str(exc_info.value)
    for name in paths.MODEL_NAMES:
        assert name in str(exc_info.value)


def test_missing_path_reports_configuration_instructions(monkeypatch, tmp_path) -> None:
    config_path = _use_config(monkeypatch, tmp_path, {})

    with pytest.raises(RuntimeError, match="FLAGTREE_PREFIX") as exc_info:
        paths.flagtree_prefix()

    assert "flagtree_prefix" in str(exc_info.value)
    assert str(config_path) in str(exc_info.value)
    assert paths.llama2_7b_model_dir(required=False) is None


def test_describe_marks_missing_paths_as_unconfigured(monkeypatch, tmp_path) -> None:
    _use_config(monkeypatch, tmp_path, {})

    assert "flagtree_prefix = <未配置>" in paths.describe()
    assert "pim_target = pim:v1  (内置默认值 _PIM_DEFAULTS)" in paths.describe()


def test_flagtree_nvidia_backend_finds_dynamic_python_version(monkeypatch, tmp_path) -> None:
    flagtree_prefix = tmp_path / "flagTree"
    nvidia_backend = flagtree_prefix / "python" / "lib" / "python3.11" / "site-packages" / "triton" / "backends" / "nvidia"
    nvidia_backend.mkdir(parents=True)
    _use_config(monkeypatch, tmp_path, {"flagtree_prefix": str(flagtree_prefix)})

    assert paths.flagtree_nvidia_backend() == nvidia_backend


def test_flagtree_nvidia_backend_rejects_missing_python_dir(monkeypatch, tmp_path) -> None:
    flagtree_prefix = tmp_path / "flagTree"
    (flagtree_prefix / "python" / "lib").mkdir(parents=True)
    _use_config(monkeypatch, tmp_path, {"flagtree_prefix": str(flagtree_prefix)})

    with pytest.raises(RuntimeError, match="python3.\\*"):
        paths.flagtree_nvidia_backend()


def test_flagtree_nvidia_backend_rejects_ambiguous_python_dirs(monkeypatch, tmp_path) -> None:
    flagtree_prefix = tmp_path / "flagTree"
    (flagtree_prefix / "python" / "lib" / "python3.10").mkdir(parents=True)
    (flagtree_prefix / "python" / "lib" / "python3.11").mkdir(parents=True)
    _use_config(monkeypatch, tmp_path, {"flagtree_prefix": str(flagtree_prefix)})

    with pytest.raises(RuntimeError, match="python3.\\*"):
        paths.flagtree_nvidia_backend()


def test_optional_gml_ours_graph_defaults_to_unconfigured(monkeypatch, tmp_path) -> None:
    _use_config(monkeypatch, tmp_path, {})
    assert paths.gml_ours_graph(required=False) is None


def test_gml_ours_graph_reads_paths_json(monkeypatch, tmp_path) -> None:
    _use_config(monkeypatch, tmp_path, {"gml_ours_graph": "/customer/ours.gml"})
    assert paths.gml_ours_graph() == Path("/customer/ours.gml")


def test_checked_in_code_has_no_machine_absolute_paths() -> None:
    """测试和脚本里不得再写本机绝对路径，只允许出现在 paths.json。"""
    root = Path(__file__).resolve().parent.parent
    hits = []
    for base in (
        "tests", "scripts", "genesim_bridge", "opcompiler_bridge",
        "gml_bridge", "backend", "graph", "comm", "memory", "runtime",
        "contracts", "quant", "examples",
    ):
        folder = root / base
        if not folder.is_dir():
            continue
        for path in folder.rglob("*"):
            if path == Path(__file__).resolve():
                continue
            if path.suffix not in {".py", ".sh"} or not path.is_file():
                continue
            if "/media/disk/fengjingge" in path.read_text(encoding="utf-8"):
                hits.append(str(path.relative_to(root)))
    assert not hits, f"站点绝对路径漏出了 paths.json: {hits}"


def test_ceva_paths_are_configurable(monkeypatch, tmp_path) -> None:
    _use_config(monkeypatch, tmp_path, {"ceva_workspace": "/customer/ceva"})
    monkeypatch.setenv("CEVA_REFERENCE_DIR", "/override/GMLs")

    assert paths.ceva_workspace() == Path("/customer/ceva")
    assert paths.ceva_reference_dir() == Path("/override/GMLs")


def test_ceva_embedding_is_configurable(monkeypatch, tmp_path) -> None:
    """厂商已旋转的 embedding（标定输入用），可用环境变量覆盖。"""
    _use_config(monkeypatch, tmp_path, {"ceva_embedding": "/c/embed_torch.pth"})
    assert paths.ceva_embedding() == Path("/c/embed_torch.pth")
    monkeypatch.setenv("CEVA_EMBEDDING", "/o/e.pth")
    assert paths.ceva_embedding() == Path("/o/e.pth")


def test_ceva_workspace_write_guard_fires() -> None:
    """conftest 工作区写守卫的生效性检查（round02 问题5）。

    探针路径取 runs/ 下两层（git 忽略区）：守卫生效时 mkdir 被拦截、
    目录不落盘；守卫失效时本用例失败并留下可见现场。"""
    probe = Path(paths.ceva_workspace()) / "runs" / "_guard_probe"
    with pytest.raises(AssertionError, match="测试不得写真实工作区"):
        probe.mkdir(parents=True)
    assert not probe.exists()


def test_repo_runs_write_guard_fires() -> None:
    """conftest 守卫同样覆盖本仓 runs/ 归档树（round03 问题1）。

    级联分支的 fake_run 曾以 cwd=仓库根把伪 PASS verdict 写进
    runs/multi/results；工作区前缀守卫管不到仓内侧，本用例锁定补齐后的范围。"""
    probe = Path(__file__).resolve().parent.parent / "runs" / "_guard_probe"
    with pytest.raises(AssertionError, match="测试不得写仓内真实归档树"):
        probe.mkdir(parents=True)
    assert not probe.exists()
