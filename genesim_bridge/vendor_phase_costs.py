"""GS 编译器 profile JSON 的 phase 代价采集器（设计 4.1）。

输入三件套：同源 gml bundle（bundle.json 定位子图）、raw_profilers 的
profile JSON（M1）、同次运行 main.log（M3）。先做证据链校验再提取：
文件名 pid/线程 ID ↔ main.log、命令行 -i gml ↔ configuration.model path、
bundle 图目录 ↔ model path 段、日志运行时刻早于 JSON 落盘时刻。任何一项
对不上都直接抛错——不可信的数据不值得继续算代价。
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Tuple

from contracts.vendor_phase import STAGES, VendorPhaseEntry


class BufferDim(NamedTuple):
    """M1 逐缓冲形状证据（round10 问题1）：名字与量化元数据角色随形状
    一并传递——映射器据此建立主输入/主输出集合做角色明确的一一匹配。"""
    name: str            # orig_buff_name；空串=无名字证据
    dims: List[int]
    is_metadata: bool    # sf/zp 类量化元数据（is_dequant/is_dq_split/is_bias）

# 落盘文件名规则（DDR.py send2processor 实测）：
# profile_<model>_<日-月-时分秒>_<pid>_<线程ID>.json
_FILENAME_RE = re.compile(
    r"^profile_(?P<model>.+)_(?P<day>\d{2})-(?P<month>\d{2})-(?P<hms>\d{6})"
    r"_(?P<pid>\d+)_(?P<tid>\d+)\.json$")
# 逐层代价字段；四类 dma 中 weights 的字段名带 external 后缀，单独列出。
# 必需/可选语义集中在此声明（round10 问题4）：四类 dma 分项与两项总周期
# 都是必需字段，缺失在采集现场点名报错——禁止在求和时过滤缺失项，使
# 「真实为零」与「字段缺失」不可区分；仅 weights_bytes 属可选（缺→None
# 并记 missing_fields，不派生下游字段）。
_DMA_FIELDS = (
    "layer_total_input_dma_L1_L2_cycles",
    "layer_total_output_dma_L1_L2_cycles",
    "layer_total_data_dma_L1_L2_cycles",
    "layer_total_weights_dma_L1_L2_external_cycles",
)
# input/output 字节缺失直接抛（memory_bytes 派生自两者，缺失即无访存量
# 下界可言）；weights 不派生下游字段，缺失容忍、记 missing_fields。
_IO_BYTE_FIELDS = (("input_bytes", "layer_input_byte_count"),
                   ("output_bytes", "layer_output_byte_count"))
_WEIGHTS_BYTE_FIELD = ("weights_bytes", "layer_weights_byte_count")
# engine_count 与硬件规格参数位的对应：临时过渡 4×8K，量产单 Engine 32K。
_ENGINE_SPECS = {4: "8k", 1: "32k"}


def parse_profile_filename(name: str) -> Tuple[str, int, int]:
    """按落盘规则解出 (model 段, pid, 线程 ID)；不合规则直接抛。"""
    match = _FILENAME_RE.match(name)
    if match is None:
        raise ValueError(
            f"profile 文件名 {name!r} 不符合 "
            "profile_<model>_<日-月-时分秒>_<pid>_<线程ID>.json 规则")
    return match.group("model"), int(match.group("pid")), int(match.group("tid"))


# gml 节点属性行：键 + 带空格的引号值（original_shape "[1, 1, 1024, 4096]"）。
_GML_ATTR_RE = re.compile(r'^\s*(\w+)\s+"([^"]*)"')


def extract_stage_shape(gml_text: str) -> Dict[str, Any]:
    """从实测子图 gml 提取该档的编译形状身份（round04 问题1）。

    锚点是 dynamic_quantization 节点：它们携带 original_shape 与输入精度。
    query_tokens 取各 DQ 形状查询轴的最大值：单行与预填充查询轴在第 3 维
    （dims[2]），合批解码的帧轴在第 1 维（dims[0]），逐头注意力 DQ 仍按
    单行 1 记；kv_slots 取出现次数最多的形状族末维（逐头注意力张量按窗口容量
    取形，32 头使它成为多数族）；dtype 取 DQ 的 output_buffer_dtype，即量化后
    的激活类型，W4A8 为 int8。提不出唯一身份直接抛——无形状的代价不允许进入消费链。
    """
    families: Dict[Tuple[int, ...], int] = {}
    query_values: set = set()
    dtype = None
    in_dq = False
    for raw_line in gml_text.splitlines():
        stripped = raw_line.strip()
        if stripped == "node [":
            in_dq = False
            continue
        match = _GML_ATTR_RE.match(raw_line)
        if match is None:
            continue
        key, value = match.group(1), match.group(2)
        if key == "label":
            in_dq = value.startswith("dynamic_quantization")
        elif in_dq and key == "original_shape":
            dims = tuple(int(x) for x in value.strip("[]").split(","))
            if len(dims) != 4:
                raise RuntimeError(
                    f"DQ 节点 original_shape {value!r} 不是 4 维，无法提取"
                    "形状身份")
            families[dims] = families.get(dims, 0) + 1
            query_values.add(max(dims[0], dims[2]))
        elif in_dq and key == "output_buffer_dtype" and dtype is None:
            dtype = value
    if not families or not query_values or dtype is None:
        raise RuntimeError(
            "gml 里找不到带 original_shape 的 dynamic_quantization 节点，"
            "无法提取编译形状身份（query_tokens/kv_slots/dtype）。")
    nontrivial = {value for value in query_values if value > 1}
    if len(nontrivial) > 1:
        raise RuntimeError(
            f"DQ 节点的查询长度不一致 {sorted(query_values)}：同一子图只能"
            "有一个编译 Tq，形状身份有歧义。")
    counts = sorted(families.values(), reverse=True)
    if len(counts) > 1 and counts[0] == counts[1]:
        raise RuntimeError(
            f"DQ 形状族出现次数并列 {families}：无法唯一定位逐头注意力族"
            "（kv_slots），形状身份有歧义。")
    kv_slots = max(families, key=lambda dims: families[dims])[3]
    return {"query_tokens": max(query_values), "kv_slots": kv_slots,
            "dtype": dtype}


def _evidence(check: str, detail: str) -> Dict[str, str]:
    return {"check": check, "detail": detail}


def _run_moment(name: str) -> Tuple[int, int, int]:
    """文件名里的运行时刻：返回 (月, 日, 当日秒数)。"""
    match = _FILENAME_RE.match(name)
    return (int(match.group("month")), int(match.group("day")),
            int(match.group("hms")[:2]) * 3600 + int(match.group("hms")[2:4]) * 60
            + int(match.group("hms")[4:]))


def _check_main_log(text: str, tid: int, gml_path: str, filename: str,
                    evidence: List[Dict[str, str]]) -> None:
    """main.log（M3）与 profile 文件名的证据链逐项核对，失败即抛。"""
    tid_str = str(tid)
    if tid_str not in text:
        raise RuntimeError(
            f"证据链断裂：main.log 未出现 profile 文件名里的线程 ID {tid_str}，"
            "两者不是同一次运行。")
    evidence.append(_evidence(
        "main_log_thread_id", f"main.log 含线程 ID {tid_str}"))
    if not re.search(r"PYTHONHASHSEED:\s*0\b", text):
        raise RuntimeError(
            "证据链断裂：main.log 没有 PYTHONHASHSEED: 0 行，"
            "确定性重放前提不成立。")
    evidence.append(_evidence(
        "main_log_pythonhashseed", "main.log 声明 PYTHONHASHSEED: 0"))
    command_lines = [line for line in text.splitlines() if "'-i'" in line]
    if not command_lines or gml_path not in command_lines[0]:
        raise RuntimeError(
            f"证据链断裂：main.log 的 L2A 命令行 -i 参数与 profile 的 "
            f"configuration.model path 不一致（期望含 {gml_path}）。")
    evidence.append(_evidence(
        "main_log_command_line", f"命令行 -i 与 model path 一致：{gml_path}"))
    # 日志起跑时刻必须早于 profile 落盘时刻：两者只差文件名分钟级时间戳。
    stamped = re.search(
        r"'Execution Date & Time': '(\d{2})/(\d{2})/(\d{4}), "
        r"(\d{2}):(\d{2}):(\d{2})'", text)
    if stamped is None:
        raise RuntimeError("证据链断裂：main.log 缺少 Execution Date & Time 行。")
    month, day = int(stamped.group(1)), int(stamped.group(2))
    second = (int(stamped.group(4)) * 3600 + int(stamped.group(5)) * 60
              + int(stamped.group(6)))
    run_month, run_day, run_second = _run_moment(filename)
    if (month, day, second) > (run_month, run_day, run_second):
        raise RuntimeError(
            "证据链断裂：main.log 运行时刻晚于 profile 落盘时刻，"
            "不可能是同一次运行的日志。")
    evidence.append(_evidence(
        "main_log_run_date",
        f"main.log {month:02d}-{day:02d} {second}s 早于落盘 {run_second}s"))


def _match_bundle_graph(bundle: Path, model_path: str,
                        evidence: List[Dict[str, str]]):
    """按 model path 里的图名段在 bundle.json 里定位子图，返回清单条目。"""
    manifest = json.loads((bundle / "bundle.json").read_text())
    segment = None
    for candidate in re.findall(r"model_layers_[^/]+|llama_lm_head",
                                model_path):
        segment = candidate
    if segment is None:
        raise RuntimeError(
            f"证据链断裂：configuration.model path {model_path} 里没有 "
            "model_layers_*/llama_lm_head 图名段。")
    for graph in manifest.get("graphs", []):
        if segment in str(graph.get("directory", "")):
            evidence.append(_evidence(
                "bundle_graph_match",
                f"model path 段 {segment} 命中 bundle 子图 "
                f"{graph.get('directory')}"))
            return graph
    raise RuntimeError(
        f"证据链断裂：bundle {bundle} 的 bundle.json 里找不到含 {segment} 的"
        "子图——profile 与 bundle 不是同一 gml 源。")


def _layer_input_dims(layer: Dict[str, Any]) -> List[BufferDim]:
    """M1 逐层输入缓冲的形状证据（round06 问题2，round10 问题1 起带角色）。"""
    return _layer_buffer_dims(layer, "original_input_buffers_data")


def _layer_output_dims(layer: Dict[str, Any]) -> List[BufferDim]:
    """M1 逐层输出缓冲的形状证据（round07 问题1：输出证据与输入同权）。"""
    return _layer_buffer_dims(layer, "original_output_buffer_data")


# sf/zp 类量化元数据缓冲的 M1 旗标：只在厂商侧出现、不是 IR 操作数，
# 映射器按显式规则豁免（round10 问题1），不参与一一匹配。
_METADATA_BUFFER_FLAGS = ("is_dequant", "is_dq_split", "is_bias")


def _layer_buffer_dims(layer: Dict[str, Any], field: str) -> List[BufferDim]:
    """逐层缓冲的形状证据：输入与输出缓冲共用同一套提取规则。

    每个缓冲读 layer_dimensions（maps/depth/height/width，字符串数字
    与整数都接受），缺 layer_dimensions 时退回 label 维列表；缓冲名字
    （orig_buff_name）与量化元数据旗标随形状一并返回——主缓冲/内部中间
    缓冲/常量表的角色判定在映射器按 gml 图边做。这是映射器做 GML↔IR
    形状域比对的唯一逐层证据；提不出维度的缓冲记空表，由映射器按
    「证据缺失进 gaps」处理，不在采集侧静默编造。
    """
    records: List[BufferDim] = []
    for buffer in layer.get(field) or []:
        if not isinstance(buffer, dict):
            continue
        raw = buffer.get("layer_dimensions") or {}
        values = [raw.get(key) for key in ("maps", "depth", "height", "width")]
        if not all(_is_int_like(v) for v in values):
            label = buffer.get("label")
            values = label if isinstance(label, list) and label else []
        if not values or not all(_is_int_like(v) for v in values):
            return []
        records.append(BufferDim(
            name=str(buffer.get("orig_buff_name") or ""),
            dims=[int(v) for v in values],
            is_metadata=any(buffer.get(flag) for flag
                            in _METADATA_BUFFER_FLAGS)))
    return records


def _is_int_like(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, str) and value.strip().isdigit()


def _hardware_context(configuration: Dict[str, Any],
                      *, expected_frequency_mhz: float | None = None
                      ) -> Dict[str, Any]:
    """从 M1 configuration 取硬件上下文；engine_spec 按引擎数定参数位。"""
    engine_count = configuration.get("engine_count")
    if engine_count not in _ENGINE_SPECS:
        raise RuntimeError(
            f"configuration.engine_count={engine_count!r} 不在已知硬件形态 "
            f"{sorted(_ENGINE_SPECS)} 里（临时 4×8K / 量产 1×32K）。")
    frequency_mhz = float(configuration["frequency"])
    if expected_frequency_mhz is not None \
            and abs(frequency_mhz - expected_frequency_mhz) > 1e-6:
        raise RuntimeError(
            f"M1 编译频率 {frequency_mhz} MHz 与期望 "
            f"{expected_frequency_mhz} MHz 不一致：请按产品主频重新编译。")
    return {
        "engine_spec": _ENGINE_SPECS[engine_count],
        "engines_per_dpu": engine_count,
        "frequency_mhz": frequency_mhz,
        "cycle_period_ns": 1e3 / frequency_mhz,
        "l1_mb": configuration["L1"]["size in MB"],
        "l2_mb": configuration["L2"]["size in MB"],
        "ddr_bytes_per_cycle": configuration["L2"]["bytes per cycle from DDR"],
    }


def _extract_entry(task_index: int, stage: str, layer_name: str,
                   layer: Dict[str, Any]) -> VendorPhaseEntry:
    """一层 36 个字段里取代价相关的子集；关键字节/周期缺失直接抛。"""
    missing: List[str] = []
    for key, field_name in _IO_BYTE_FIELDS + (_WEIGHTS_BYTE_FIELD,):
        if layer.get(field_name) is None:
            missing.append(field_name)
    io_missing = [field_name for field_name in missing
                  if field_name != _WEIGHTS_BYTE_FIELD[1]]
    if io_missing:
        raise RuntimeError(
            f"phase 层 {layer_name} 缺少字节字段（{', '.join(io_missing)}）："
            "memory_bytes 派生自 input+output，缺失即无访存量下界，"
            "拒绝以默认值填充。")
    if layer.get("layer_total_processing_and_dma_cycles") is None \
            or layer.get("layer_total_processing_cycles") is None:
        raise RuntimeError(
            f"phase 层 {layer_name} 缺少周期字段（"
            "layer_total_processing_and_dma_cycles / layer_total_processing_"
            "cycles），代价无从取值，拒绝以默认值填充。")
    dma_missing = [name for name in _DMA_FIELDS
                   if layer.get(name) is None]
    if dma_missing:
        raise RuntimeError(
            f"phase 层 {layer_name} 缺少 DMA 分项字段（"
            f"{', '.join(dma_missing)}）：dma_cycles 是四类分项之和，任一"
            "缺失都不允许按 0 求和（真实为零与字段缺失不可区分），拒绝以"
            "默认值填充。")
    dma_cycles = float(sum(layer[name] for name in _DMA_FIELDS))
    weights_bytes = layer.get(_WEIGHTS_BYTE_FIELD[1])
    parameters = layer["original_parameters"]
    return VendorPhaseEntry(
        layer_name=layer_name,
        task_index=task_index,
        node_id=int(parameters["node_id"]),
        op_type=str(parameters["op_type"]),
        stage=stage,
        engine_cycles=float(layer["layer_total_processing_and_dma_cycles"]),
        compute_cycles=float(layer["layer_total_processing_cycles"]),
        dma_cycles=dma_cycles,
        memory_bytes=int(layer["layer_input_byte_count"])
        + int(layer["layer_output_byte_count"]),
        input_bytes=int(layer["layer_input_byte_count"]),
        output_bytes=int(layer["layer_output_byte_count"]),
        weights_bytes=weights_bytes,
        missing_fields=tuple(missing),
    )


def aggregate_stage_costs(entries: List[VendorPhaseEntry],
                          mode: str) -> Dict[str, Any]:
    """把一个原始算子的多相层聚合成单档代价（设计 4.1 的参数化聚合）。

    sum：各相串行求和，与 DDR.py 的模型级汇总同构（实测复现 model_total）；
    max：DMA 与计算完全重叠时的峰值口径，作为对照候选保留。
    """
    if mode == "sum":
        engine = sum(e.engine_cycles for e in entries)
        compute = sum(e.compute_cycles for e in entries)
        dma = sum(e.dma_cycles for e in entries)
        memory = sum(e.memory_bytes for e in entries)
    elif mode == "max":
        engine = max(e.engine_cycles for e in entries)
        compute = max(e.compute_cycles for e in entries)
        dma = max(e.dma_cycles for e in entries)
        memory = max(e.memory_bytes for e in entries)
    else:
        raise ValueError(f"未知聚合方式 {mode!r}，可选 'sum' 或 'max'")
    return {
        "engine_cycles": engine,
        "compute_cycles": compute,
        "dma_cycles": dma,
        "memory_bytes": memory,
        "n_phases": len(entries),
        "aggregation": mode,
    }


def collect_phase_costs(bundle: Path, profile_json: Path, main_log: Path,
                        *, aggregate: str = "sum",
                        expected_frequency_mhz: float | None = None
                        ) -> Dict[str, Any]:
    """采集 M1 的逐 phase 代价表，返回 sidecar 的采集侧成分。

    返回 dict 含 provenance（证据链与配置快照）、vendor_phases（逐层代价）、
    task_residual_cycles（任务级残差）与 aggregate_residual（模型级聚合残差
    及解释）。bundle 只用于定位子图与 stage，本函数对它零写入。
    """
    bundle = Path(bundle)
    profile_json = Path(profile_json)
    if aggregate not in ("sum", "max"):
        raise ValueError(f"未知聚合方式 {aggregate!r}，可选 'sum' 或 'max'")
    raw = profile_json.read_bytes()
    profile = json.loads(raw)
    model, pid, tid = parse_profile_filename(profile_json.name)
    configuration = profile["configuration"]
    model_path = configuration["model path"]
    evidence: List[Dict[str, str]] = [_evidence(
        "profile_filename_rule",
        f"{profile_json.name} 解出 pid={pid} tid={tid}")]
    main_log = Path(main_log)
    main_log_raw = main_log.read_bytes()
    _check_main_log(main_log_raw.decode(), tid, model_path,
                    profile_json.name, evidence)
    graph = _match_bundle_graph(bundle, model_path, evidence)
    stage = graph.get("stage")
    if stage not in STAGES:
        raise RuntimeError(
            f"bundle.json 子图 stage {stage!r} 不在 {STAGES} 里。")
    gml_path = bundle / str(graph.get("directory", "")) / "relay2gml_graph.gml"
    if not gml_path.is_file():
        raise RuntimeError(f"bundle 子图缺 gml 文本：{gml_path}")
    shape = extract_stage_shape(gml_path.read_text())

    sequence = profile["L2_Sequence_0"]
    hardware = _hardware_context(
        configuration, expected_frequency_mhz=expected_frequency_mhz)
    vendor_phases: Dict[str, Dict[str, Any]] = {}
    layer_parameters: Dict[str, Dict[str, Any]] = {}
    layer_input_dims: Dict[str, List[BufferDim]] = {}
    layer_output_dims: Dict[str, List[BufferDim]] = {}
    task_residual_cycles: Dict[str, float] = {}
    sum_task_cycles = 0.0
    task_keys = sorted((key for key in sequence if key.startswith("L2_Task")),
                       key=lambda name: int(name.rsplit("_", 1)[1]))
    for task_key in task_keys:
        task = sequence[task_key]
        task_index = int(task["L2_task_index"])
        layers = task["Layers_view_of_L2_Task"]
        task_total = float(task["L2_task_total_processing_and_dma_cycles"])
        sum_task_cycles += task_total
        layer_total = 0.0
        for layer_name, layer in layers.items():
            if layer_name in vendor_phases:
                raise RuntimeError(
                    f"同名 phase 层 {layer_name} 跨任务重复出现"
                    f"（{task_key} 与已有条目），映射会一对多歧义，拒绝采集。")
            entry = _extract_entry(task_index, stage, layer_name, layer)
            vendor_phases[layer_name] = asdict(entry)
            layer_parameters[layer_name] = layer["original_parameters"]
            layer_input_dims[layer_name] = _layer_input_dims(layer)
            layer_output_dims[layer_name] = _layer_output_dims(layer)
            layer_total += entry.engine_cycles
        task_residual_cycles[task_key] = task_total - layer_total
    model_total = float(profile["model_total_processing_and_dma_cycles"])
    deviation = ((sum_task_cycles - model_total) / model_total
                 if model_total else 0.0)
    aggregate_residual = {
        "mode": aggregate,
        "sum_task_cycles": sum_task_cycles,
        "model_total_cycles": model_total,
        "relative_deviation": deviation,
        "note": "sum 口径与 DDR.py 的模型级汇总同构：model_total 即对 "
                "L2_Sequence 逐任务求和，残差非零说明 profile 汇总键被改动"
                "或任务子集被裁剪，须解释后才能用于对照。",
    }
    return {
        "provenance": {
            "profile_json": {
                "path": str(profile_json.resolve()),
                "sha256": hashlib.sha256(raw).hexdigest(),
            },
            "main_log": {
                "path": str(main_log.resolve()),
                "sha256": hashlib.sha256(main_log_raw).hexdigest(),
            },
            "gml_bundle": {
                "path": str(bundle.resolve()),
                "generation_digest": manifest_digest(bundle),
            },
            "evidence_chain": evidence,
            "configuration": {
                "frequency_mhz": hardware["frequency_mhz"],
                "cycle_period_ns": hardware["cycle_period_ns"],
                "model_path": model_path,
            },
            "hardware_context": hardware,
            "shape": shape,
        },
        "vendor_phases": vendor_phases,
        "layer_parameters": layer_parameters,
        "layer_input_dims": layer_input_dims,
        "layer_output_dims": layer_output_dims,
        "task_residual_cycles": task_residual_cycles,
        "aggregate_residual": aggregate_residual,
    }


def manifest_digest(bundle: Path):
    """bundle.json 的 generation_digest；旧清单没有该字段时记 None。"""
    manifest = json.loads((Path(bundle) / "bundle.json").read_text())
    return manifest.get("generation_digest")
