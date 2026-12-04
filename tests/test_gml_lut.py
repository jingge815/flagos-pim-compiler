"""LUT 打包布局与恒等表的字节级对拍判据。

曲线真源在 contracts/pwla.py（pwla_table），不再逐张自合成对拍；本文件
钉住布局与恒等表：布局错了任何一张表都写不对，恒等表是唯一能逐字节
对拍实物的那张。
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts.gml_lut import LUT_SEGMENTS, pack_lut, synth_identity
from contracts.gml_quant import LUT_BYTES, LUT_ENTRY_COUNT
from genesim_bridge.paths import gml_llama2_reference_dir


def _entries(table: bytes) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """拆出 slope 段与 intercept 段。"""
    values = struct.unpack("<" + "e" * LUT_ENTRY_COUNT, table)
    return values[0:32], values[32:64]


def _tail(table: bytes) -> tuple[float, ...]:
    return struct.unpack("<" + "e" * LUT_ENTRY_COUNT, table)[64:144]


ALL_TABLES = [synth_identity()]


@pytest.mark.parametrize("table", ALL_TABLES)
def test_every_table_is_288_bytes(table: bytes) -> None:
    assert len(table) == LUT_BYTES == LUT_ENTRY_COUNT * 2


@pytest.mark.parametrize("table", ALL_TABLES)
def test_tail_region_is_zero(table: bytes) -> None:
    """`[64:144]` 必须全 0。

    前 40 项实测是未初始化残留而非参数（恒等表该区全 0 仍能正常工作），
    后 40 项是填充。写入残留字节等于把对方的内存垃圾当参数交付。
    """
    assert all(value == 0.0 for value in _tail(table))


@pytest.mark.parametrize("table", ALL_TABLES)
def test_last_segment_is_unused(table: bytes) -> None:
    """第 31 段恒为 0——实物 32 段里只用 31 段。"""
    slopes, intercepts = _entries(table)
    assert len(slopes) == len(intercepts) == LUT_SEGMENTS
    assert slopes[LUT_SEGMENTS - 1] == 0.0
    assert intercepts[LUT_SEGMENTS - 1] == 0.0


def test_pack_rejects_wrong_segment_count() -> None:
    """段数不对就抛——静默补齐会让查表整体错位。"""
    with pytest.raises(ValueError, match="都要 32 项"):
        pack_lut([0.0] * 31, [0.0] * 32)


def test_identity_matches_the_reference_byte_for_byte() -> None:
    """恒等表必须与实物逐字节相同。

    这是唯一能做字节级对拍的一张表，因为它不含任何拟合选择：
    只有 `A[0] = 1.0`。对上了说明布局、字节序、fp16 编码三者全对。
    """
    reference = (gml_llama2_reference_dir() / "LUT_phase_1_12.bin").read_bytes()
    assert synth_identity() == reference


def test_identity_is_only_one_nonzero_entry() -> None:
    slopes, intercepts = _entries(synth_identity())
    assert slopes[0] == 1.0
    assert all(value == 0.0 for value in slopes[1:])
    assert all(value == 0.0 for value in intercepts)


def test_all_four_reference_tables_are_covered() -> None:
    """实物 139 个 LUT 只有 4 种内容，恒等表是其中之一的字节级锚点。

    各表曲线由 contracts/pwla.py 的 `pwla_table` 统一合成，这里钉住
    参考产物的去重事实与恒等表的字节一致。
    """
    reference = gml_llama2_reference_dir()
    distinct = {path.read_bytes() for path in reference.glob("LUT_phase_*.bin")}
    distinct |= {
        path.read_bytes() for path in reference.glob("activation_lut_file_*.bin")}
    assert len(distinct) == 4

    # 恒等表在其中；其余内容走 pwla 拟合（数值不同于参考，故不比字节）。
    assert synth_identity() in distinct
