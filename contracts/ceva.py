"""CEVA 链路的子图契约：I/O 绑定、导入文件绑定与整图规格；直接 CEVA 支持的核数与级联策略。

只描述契约，不读文件；解析厂商子图在 `gml_bridge/ceva.py`。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from contracts.compile_slots import CompileSlots

# 直接 CEVA 现在支持的核数，以及每种核数支持的级联切分策略：单核只有 1（single），级联只有 2（pp2、tp2）。
# 厂商的级联入口、按核 DDR 布局与级联驱动都按两核写死；以后支持更多核数时只改这张表。
CEVA_CORES = {1: ("single",), 2: ("pp2", "tp2")}


def ceva_core_problem(num_ceva: Any, strategy: str) -> str | None:
    """核数与级联切分策略不是支持的组合时返回说明，合法时返回 None。

    主流程的命令行与 run_ceva()、直接导出入口、外壳脚本都引用它：核数必须是正整数且在
    CEVA_CORES 里，策略必须是该核数支持的一个。
    """
    if isinstance(num_ceva, bool) or not isinstance(num_ceva, int) or num_ceva < 1:
        return f"--num-ceva 必须是正整数，收到 {num_ceva!r}"
    if num_ceva not in CEVA_CORES:
        return (f"--num-ceva 现在只支持 {'、'.join(map(str, CEVA_CORES))} 核：厂商的级联入口、"
                f"按核布局与级联驱动都按两核写死，收到 {num_ceva}")
    if strategy not in CEVA_CORES[num_ceva]:
        return (f"--num-ceva {num_ceva} 核只支持策略 {'、'.join(CEVA_CORES[num_ceva])}，"
                f"收到 {strategy!r}")
    return None


@dataclass(frozen=True)
class CevaIoBinding:
    """runner 按名字绑定地址的一个图级 I/O。"""

    direction: Literal["input", "output"]
    index: int                      # IO_info 中的槽号
    name: str                       # 如 nprm_0_i3、tvmgen_default_nprm_main_0_output_1
    label: str | None               # runner 用的别名，如 key_cache_out；无则 None
    shape: tuple[int, ...]
    dtype: str
    sf: float


@dataclass(frozen=True)
class CevaGraphSpec:
    """一张子图的厂商契约。"""

    stage: Literal["prefill", "decode", "lm_head"]
    layer_id: int | None            # lm_head 为 None
    query_tokens: int               # prefill=1024，decode/head=1
    slots: CompileSlots
    version: str                    # 26.8.0 或 19.2.0，取自厂商同名 GML
    io: tuple[CevaIoBinding, ...]
    runtime_dir: Path               # 厂商同名子图目录，只用于核对结构与 runner 契约
    # TP 分片类型（attn/mlp/head）；None 表示单核/PP2 的整层图。
    shard_kind: str | None = None

    def io_for(self, name: str) -> CevaIoBinding:
        for binding in self.io:
            if binding.name == name or binding.label == name:
                return binding
        raise KeyError(f"{self.stage} 第 {self.layer_id} 层没有 I/O {name!r}")
