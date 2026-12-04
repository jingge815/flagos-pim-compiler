"""合成 GML 的分段线性查找表（LUT）。

硬件依据：Ceva-NeuPro-M 规范 §4.3.3 —— Activation 单元用 **32 段分段线性**
逼近非线性函数，每段由一个 slope 与一个 intercept 定义，求值 `y = A[i]*x + B[i]`。

288 字节 = 144 个 fp16，实测布局与规范精确吻合：

    [0:32]     slope     A[i]     （第 32 项恒 0，实际用 31 段）
    [32:64]    intercept B[i]     （第 32 项恒 0）
    [64:104]   未初始化残留，**非参数** -> 写 0
    [104:144]  填充 -> 写 0

`[64:104]` 是残留而非参数的判据：恒等表该区 40 项全为 0，而它是一张能正常工作的
表（DQ phase1 走它）；若该区承载必需参数，全零的表不可能工作。

全图 139 个 LUT 只有 **4 种内容**：倒数 69、恒等 37、exp 32、SiLU 1。
各表的曲线拟合统一走 contracts/pwla.py 的 `pwla_table`；本模块保留
布局打包 `pack_lut` 与恒等表的字节级对拍锚点 `synth_identity`。
"""

from __future__ import annotations

import struct

from contracts.gml_quant import LUT_ENTRY_COUNT

# 段数。第 31 段（下标 31）在实物里恒为 0，实际只用 0..30。
LUT_SEGMENTS = 32


def pack_lut(slopes: list[float], intercepts: list[float]) -> bytes:
    """按硬件布局打包一张表：slope 段 + intercept 段 + 80 个 0。

    `[64:144]` 那 80 项全写 0：前 40 项是未初始化残留（非参数），后 40 项是填充。
    """
    if len(slopes) != LUT_SEGMENTS or len(intercepts) != LUT_SEGMENTS:
        raise ValueError(f"slope 与 intercept 都要 {LUT_SEGMENTS} 项")
    values = list(slopes) + list(intercepts) + [0.0] * 80
    assert len(values) == LUT_ENTRY_COUNT
    return struct.pack("<" + "e" * LUT_ENTRY_COUNT, *values)


def synth_identity() -> bytes:
    """恒等表：只有 `A[0] = 1.0`，其余全 0，配 `activation_mode = 1`。

    DQ 的 phase1 走 LUT 通路但不做非线性变换——真正的 `/256` 由
    `Scaling_buffer_phase_1` 完成。

    实测：按此合成的 288 字节与参考产物 `LUT_phase_1_12.bin` **字节完全相同**。
    """
    slopes = [0.0] * LUT_SEGMENTS
    slopes[0] = 1.0
    return pack_lut(slopes, [0.0] * LUT_SEGMENTS)
