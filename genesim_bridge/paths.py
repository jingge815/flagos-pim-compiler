"""读取仓库路径和 PIM 硬件参数。"""

from __future__ import annotations

import json
import os
from pathlib import Path

from contracts.op_contract import DEFAULT_HARDWARE_CONFIG

# 本仓库根目录。
REPO_ROOT = Path(__file__).resolve().parent.parent

_CONFIG_FILE = REPO_ROOT / "paths.json"

# 配置键对应的环境变量。
_ENV_VARS = {
    "pytorch_env_script": "PYTORCH_ENV_SCRIPT",
    "llama2_7b_model_dir": "LLAMA2_7B_MODEL_DIR",
    "qwen3_32b_model_dir": "QWEN3_32B_MODEL_DIR",
    "flagtree_prefix": "FLAGTREE_PREFIX",
    "genesim_root": "GENESIM_ROOT",
    "gml_reference_dir": "GML_REFERENCE_DIR",
    "gml_llama2_reference_dir": "GML_LLAMA2_REFERENCE_DIR",
    "gml_ours_graph": "GML_OURS_GRAPH",
    "ceva_workspace": "CEVA_WORKSPACE",
    "ceva_reference_dir": "CEVA_REFERENCE_DIR",
    "ceva_embedding": "CEVA_EMBEDDING",
}

# PIM 编译 pass 使用的默认硬件参数。
_PIM_DEFAULTS = {
    "pim_target": "pim:v1",
    "pim_num_dpus": 1,
    "pim_num_tasklets": DEFAULT_HARDWARE_CONFIG.num_tasklets,
    "pim_wram_bytes": DEFAULT_HARDWARE_CONFIG.wram_bytes_per_dpu,
    "pim_mram_bytes": DEFAULT_HARDWARE_CONFIG.mram_bytes_per_dpu,
    "pim_dma_align": DEFAULT_HARDWARE_CONFIG.dma_align,
}

_PIM_ENV_VARS = {
    # 目标覆盖只服务不使用画像的旧进程内捕获入口；正式编译链路的
    # 目标由 PIMHardwareConfig.compiler_target 派生，不读这里。
    "pim_target": "FLAGTREE_PIM_TARGET",
    "pim_num_dpus": "FLAGTREE_PIM_NUM_DPUS",
    "pim_num_tasklets": "FLAGTREE_PIM_NUM_TASKLETS",
    "pim_wram_bytes": "FLAGTREE_PIM_WRAM_BYTES",
    "pim_mram_bytes": "FLAGTREE_PIM_MRAM_BYTES",
    "pim_dma_align": "FLAGTREE_PIM_DMA_ALIGN",
}


def _load_file_config() -> dict:
    if not _CONFIG_FILE.is_file():
        return {}
    try:
        data = json.loads(_CONFIG_FILE.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"{_CONFIG_FILE} 解析失败: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"{_CONFIG_FILE} 顶层必须是 JSON object")
    return data


def _configured_path(key: str) -> Path | None:
    """按环境变量优先读取一个可选的站点路径。"""
    env_value = os.environ.get(_ENV_VARS[key])
    if env_value:
        return Path(env_value)
    file_value = _load_file_config().get(key)
    if file_value is None:
        return None
    if not isinstance(file_value, str) or not file_value.strip():
        raise RuntimeError(f"{_CONFIG_FILE} 的 {key} 必须是非空字符串")
    return Path(file_value)


def _resolve(key: str) -> Path:
    """读取一个必填站点路径；未配置时给出明确的配置指引。"""
    path = _configured_path(key)
    if path is not None:
        return path
    raise RuntimeError(
        f"未配置站点路径 {key}。请在 {_CONFIG_FILE} 设置 {key}，"
        f"或设置环境变量 {_ENV_VARS[key]}。"
    )


def pytorch_env_script() -> Path:
    """PyTorch 环境初始化脚本。"""
    return _resolve("pytorch_env_script")


def llama2_7b_model_dir(*, required: bool = True) -> Path | None:
    """真实 Llama-2-7B 权重目录；外部依赖测试可传 ``required=False``。"""
    path = _configured_path("llama2_7b_model_dir")
    if path is not None or not required:
        return path
    return _resolve("llama2_7b_model_dir")


def qwen3_32b_model_dir(*, required: bool = True) -> Path | None:
    """真实 Qwen3-32B 权重目录；外部依赖测试可传 ``required=False``。"""
    path = _configured_path("qwen3_32b_model_dir")
    if path is not None or not required:
        return path
    return _resolve("qwen3_32b_model_dir")


# 显式入口可选的模型名到 paths.json 配置键的登记表。
MODEL_NAMES = {
    "llama2-7b": "llama2_7b_model_dir",
    "qwen3-32b": "qwen3_32b_model_dir",
}


def model_dir_of(name: str) -> Path:
    """按模型名取它的权重目录；未登记的名字直接报错。"""
    if name not in MODEL_NAMES:
        raise ValueError(
            f"未登记的模型名 {name!r}，可选值：{sorted(MODEL_NAMES)}")
    return _resolve(MODEL_NAMES[name])


# 未登记目录按 config.json 的模型结构元数据识别已登记模型。
_MODEL_TYPE_NAMES = {
    "llama": "llama2-7b",
    "qwen3": "qwen3-32b",
}
_MODEL_ARCH_NAMES = {
    "llamaforcausallm": "llama2-7b",
    "qwen3forcausallm": "qwen3-32b",
}
_MODEL_DIMENSION_KEYS = (
    "hidden_size", "num_hidden_layers", "num_attention_heads",
    "num_key_value_heads", "intermediate_size", "vocab_size",
)


def _read_json_file(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _registered_model_config(name: str) -> dict | None:
    try:
        return _read_json_file(model_dir_of(name) / "config.json")
    except (OSError, ValueError, RuntimeError):
        return None


def _model_name_of_config_json(model_dir: Path) -> str | None:
    data = _read_json_file(model_dir / "config.json")
    if not data:
        return None
    names: set[str] = set()
    model_type = data.get("model_type")
    if isinstance(model_type, str):
        mapped = _MODEL_TYPE_NAMES.get(model_type.strip().lower())
        if mapped:
            names.add(mapped)
    architectures = data.get("architectures")
    if isinstance(architectures, list):
        for arch in architectures:
            if isinstance(arch, str):
                mapped = _MODEL_ARCH_NAMES.get(arch.strip().lower())
                if mapped:
                    names.add(mapped)
    if len(names) != 1:
        return None
    name = names.pop()
    registered = _registered_model_config(name)
    if registered:
        for key in _MODEL_DIMENSION_KEYS:
            expected = registered.get(key)
            actual = data.get(key)
            if (isinstance(expected, (int, float))
                    and not isinstance(expected, bool)
                    and isinstance(actual, (int, float))
                    and not isinstance(actual, bool)
                    and expected != actual):
                return None
    return name


def model_name_of_dir(model_dir: Path | str | None) -> str | None:
    """解析模型目录归属：先查站点登记表，再读 config.json 结构元数据。"""
    if model_dir is None:
        return None
    path = Path(model_dir)
    target = path.resolve()
    for name in MODEL_NAMES:
        try:
            if model_dir_of(name).resolve() == target:
                return name
        except (OSError, KeyError, ValueError, RuntimeError):
            continue
    return _model_name_of_config_json(path)


def model_name_of_ir(ir_path: Path | str | None) -> str | None:
    """按 IR 的 model_id 识别已登记模型；未知标识返回 None。"""
    if ir_path is None:
        return None
    data = _read_json_file(Path(ir_path))
    model_id = data.get("model_id") if isinstance(data, dict) else None
    if not isinstance(model_id, str):
        return None
    lowered = model_id.lower()
    if "qwen3" in lowered:
        return "qwen3-32b"
    if "llama-2-7b" in lowered or "llama2-7b" in lowered:
        return "llama2-7b"
    return None


def model_name_for(model_dir: Path | str | None = None,
                   ir_paths: tuple[Path | str | None, ...] = ()) -> str | None:
    """共用模型身份入口：目录登记与结构元数据优先，其次按 IR model_id 识别。"""
    name = model_name_of_dir(model_dir)
    if name is not None:
        return name
    for ir_path in ir_paths:
        name = model_name_of_ir(ir_path)
        if name is not None:
            return name
    return None


def gml_reference_dir(*, required: bool = True) -> Path | None:
    """GML 格式参考产物目录；结构与字段覆盖率测试要用，缺失时可传 ``required=False``。"""
    path = _configured_path("gml_reference_dir")
    if path is not None or not required:
        return path
    return _resolve("gml_reference_dir")


def gml_llama2_reference_dir(*, required: bool = True) -> Path | None:
    """llama2 W4A8 的 GML 参考产物目录。

    比 ResNet50 那份更贴近目标模型：它是 decode block，带动态量化与 KV cache，
    所以结构规则要在两份上同时成立才算可靠。

    指向 **v2**（`model_layers_0_decode_v2`，图头 `relay2gml_version "19.2.0"`）。
    v1（`llama2_w4a8_decode_block_0`，`"26.2.1"`）留着作历史对照，把
    `paths.json` 指回去它仍然可用——`tests/test_gml_hw_table.py` 的例外集合就是
    为它准备的。

    **版本字符串不是判据**：切换参考后按字段集合对拍，不拿版本号当失败条件。
    但我方 `GML_VERSION` 已按 v2 改成 `"19.2.0"`（需求 P1-4：这个字段大概率被
    对方解析器用于版本分派），所以它跟参考走，只是仍不当失败条件用。
    """
    path = _configured_path("gml_llama2_reference_dir")
    if path is not None or not required:
        return path
    return _resolve("gml_llama2_reference_dir")


def flagtree_prefix() -> Path:
    """flagTree 安装根目录（唯一安装，带 PIM pass 支持）。"""
    return _resolve("flagtree_prefix")


def flagtree_source(required: bool = True) -> Path | None:
    """FlagTree **源码树**（不是安装目录）。

    从安装里的 `env-flagtree.sh` 读 `FLAGTREE_SOURCE`，而不是在 `paths.json` 里
    再写一条：那个脚本是安装时生成的，它指向的就是这次安装用的源码。两处各写
    一份的话，换个源码树重装之后 `paths.json` 那条会静默指向旧的。

    `contracts/fusion_contract.py` 与 FlagTree 的 `FuseActivation.cpp` 必须描述
    同一张融合表，而 C++ 读不了 Python。唯一能自动对起来的办法是读那份 C++ 源码
    的文本，所以这里要能找到它。
    """
    env_file = flagtree_prefix() / "env-flagtree.sh"
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            if line.startswith("FLAGTREE_SOURCE="):
                path = Path(line.split("=", 1)[1].strip().strip('"'))
                if path.is_dir():
                    return path
    if required:
        raise RuntimeError(
            f"没能从 {env_file} 读出可用的 FLAGTREE_SOURCE。"
            f"重装 FlagTree 会重新生成这个脚本。")
    return None


def _flagtree_site_packages() -> Path:
    """flagTree 安装里 Python 的 site-packages 目录（python3.X 版本号动态探测）。"""
    lib_dir = flagtree_prefix() / "python" / "lib"
    matches = sorted(lib_dir.glob("python3.*"))
    if len(matches) != 1:
        raise RuntimeError(
            f"{lib_dir} 下应有且只有一个 python3.* 目录，实际找到 {len(matches)} 个：{matches}\n"
            f"当前生效路径：\n{describe()}"
        )
    return matches[0] / "site-packages"


def flagtree_nvidia_backend() -> Path:
    """flagTree 里 triton 的 nvidia backend 目录（含 include/cuda.h 与 bin/ptxas）。"""
    return _flagtree_site_packages() / "triton" / "backends" / "nvidia"


def pim_options() -> dict:
    """PIM pass 的硬件参数，按环境变量 > paths.json > 内置默认值取值。"""
    file_config = _load_file_config()
    options = {}
    for key, default in _PIM_DEFAULTS.items():
        raw = os.environ.get(_PIM_ENV_VARS[key]) or file_config.get(key) or default
        options[key] = raw if isinstance(default, str) else int(raw)
    return options


def gml_ours_graph(*, required: bool = True) -> Path | None:
    """本机一次 decode-block 导出的 GML 图，供逐节点对拍；没有就跳过。"""
    path = _configured_path("gml_ours_graph")
    if path is not None or not required:
        return path
    return _resolve("gml_ours_graph")


def ceva_workspace() -> Path:
    """CEVA 工作区根目录（含 run_all.sh），厂商 GC 与仿真都在这里跑。"""
    return _resolve("ceva_workspace")


def ceva_reference_dir() -> Path:
    """厂商 65 图根目录（只读）：runner 契约与反量化浮点权重的来源。"""
    return _resolve("ceva_reference_dir")


def ceva_embedding() -> Path:
    """厂商已旋转的 embedding（`embed_torch.pth`），CEVA 标定的输入与 runner 同源。"""
    return _resolve("ceva_embedding")


def genesim_root(*, required: bool = True) -> Path | None:
    """GeneSim 仓库根目录；外部产物检查可传 ``required=False``。"""
    path = _configured_path("genesim_root")
    if path is not None or not required:
        return path
    return _resolve("genesim_root")


def genesim_models_dir(*, required: bool = True) -> Path | None:
    """GeneSim 的 models/ 目录（.ir 产物所在）。"""
    root = genesim_root(required=required)
    return root / "models" if root is not None else None


def describe() -> str:
    """返回当前生效的路径与 PIM 参数来源，供报错信息与调试使用。"""
    file_config = _load_file_config()

    def source_of(key: str, env_var: str, default_name: str | None = None) -> str:
        if os.environ.get(env_var):
            return f"环境变量 {env_var}"
        if file_config.get(key):
            return f"配置文件 {_CONFIG_FILE.name}"
        if default_name is not None:
            return f"内置默认值 {default_name}"
        return "未配置"

    lines = []
    for key, env_var in _ENV_VARS.items():
        path = _configured_path(key)
        value = path if path is not None else "<未配置>"
        lines.append(f"  {key} = {value}  ({source_of(key, env_var)})")
    options = pim_options()
    lines += [
        f"  {key} = {options[key]}  ({source_of(key, env_var, '_PIM_DEFAULTS')})"
        for key, env_var in _PIM_ENV_VARS.items()
    ]
    return "\n".join(lines)
