"""复用 GeneSim 的搜索算法，不复制一份。"""

from __future__ import annotations

import sys

from genesim_bridge.paths import genesim_root

# 记录上次解析的 GeneSim 源码目录：同一进程切换 GENESIM_ROOT 时必须重新解析。
_genesim_src: str | None = None


def _ensure_genesim_path() -> None:
    global _genesim_src
    src = genesim_root() / "src"
    src_text = str(src.resolve())
    if _genesim_src != src_text:
        if _genesim_src and _genesim_src in sys.path:
            sys.path.remove(_genesim_src)
        _genesim_src = None
        if not src.is_dir():
            raise RuntimeError(f"找不到 GeneSim 源码目录：{src}")
        _genesim_src = src_text
    if not src.is_dir():
        raise RuntimeError(f"找不到 GeneSim 源码目录：{src}")
    # 追加到末尾：GeneSim 的 `src/backend` 与本仓的 `backend` 同名，插到前面会
    # 让后面对 `backend.dpu_sdk` 的导入解析到另一个包。
    if src_text not in sys.path:
        sys.path.append(src_text)


def search_algorithms():
    """导入 GeneSim 的 `create_search_algorithm` 与预算类型。"""
    _ensure_genesim_path()
    from autotune.api import Budget, Evaluation, EvaluationStatus
    from autotune.search import create_search_algorithm

    return create_search_algorithm, Budget, Evaluation, EvaluationStatus


def build_algorithm(name: str, parameters: dict | None, seed: int):
    """按名字构造算法；非法参数在这里直接报错。"""
    create_search_algorithm, _, _, _ = search_algorithms()
    if name == "enumerate":
        if parameters:
            raise ValueError("enumerate 不接受算法参数")
        return None
    try:
        return create_search_algorithm(name, parameters or {}, seed=seed)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"算法 {name} 的参数非法：{exc}") from exc


def trace_api():
    """导入 GeneSim 的轨迹类型与合成发生器。"""
    _ensure_genesim_path()
    from ir.trace_ir import Trace, generate_synthetic_trace

    return Trace, generate_synthetic_trace


def genesim_config_class():
    """导入 GeneSim 的配置类，用它的 override/resolved_config 生成候选配置。"""
    _ensure_genesim_path()
    from config_loader import GeneSimConfig

    return GeneSimConfig


def apply_power_model_scope(config: dict, model_name: str | None) -> None:
    """复用 GeneSim 的模型适用范围规则，写入模型名并关闭不匹配场景的功耗。"""
    if "model" not in config and "power" not in config:
        return
    power = config.get("power")
    if isinstance(power, dict) and power.get("enabled"):
        _ensure_genesim_path()
        from config_loader import apply_power_model_scope as _apply_scope

        _apply_scope(config, model_name)
        return
    # 无功耗配置不解析 GeneSim 源码：按同一作用域规则写入或清除模型名。
    normalized = model_name.strip() if isinstance(model_name, str) else ""
    model_section = config.get("model")
    if not normalized:
        if isinstance(model_section, dict) and "name" in model_section:
            model_section["name"] = ""
        return
    config.setdefault("model", {})["name"] = normalized
