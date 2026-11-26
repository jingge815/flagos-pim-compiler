"""ir_cost 的搬运列要算进展开后相位链里 `phase_spec` 的 bytes。"""
from __future__ import annotations

from genesim_bridge.ir_cost import analyze_ir


def test_phase_spec_bytes_count_toward_mram_traffic() -> None:
    """计算类算子（softmax/lut/...）展开后每一相的 `bytes` 字段是真实搬运量，
    不能因为 mnemonic 不属于访存类就整列记 0。

    以前 `_PHASES_ATTR_RE` 只用来判断"这一行是不是已经展开过"，从不解析
    `#pim.phase_spec<...>` 里的 `bytes` 字段，结果 softmax/lut/pool/eltwise/
    normalize/rope/mask/dq 的 `mram_traffic_bytes` 全是 0。
    """
    text = """\
module {
  tt.func @softmax(%x: tensor<128x64xf16>) {
    %0 = pim.eltwise %x {phases = [#pim.phase_spec<index = 0, bytes = 2048, unit = vpu>]} : tensor<128x64xf16> -> tensor<128x64xf16>
    %1 = pim.eltwise %0 {phases = [#pim.phase_spec<index = 1, bytes = 1024, unit = cstl, reads = [0]>]} : tensor<128x64xf16> -> tensor<128x64xf16>
    tt.return
  }
}
"""
    cost = analyze_ir(text, "softmax", grid=(1,), arg_values={}, ir_level="pimir")
    assert cost.mram_traffic_bytes == 2048 + 1024, cost.mram_traffic_bytes


def test_inner_loop_bounds_defined_in_outer_body_are_folded() -> None:
    """分块后内层循环的边界常量定义在外层循环体里，也要折出循环次数。

    `-pim-tile-to-budget` 重建循环时把 `%c4096_i32_8` 这类常量放进外层循环体，
    以前只在最外层收常量，内层次数按 1 次计，GEMM 成本低估约千倍。
    """
    text = """\
module {
  tt.func @k() {
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %c8_i32 = arith.constant 8 : i32
    scf.for %i = %c0_i32 to %c128_i32 step %c8_i32  : i32 {
      %c0_i32_1 = arith.constant 0 : i32
      %c4096_i32_2 = arith.constant 4096 : i32
      %c32_i32_3 = arith.constant 32 : i32
      scf.for %k = %c0_i32_1 to %c4096_i32_2 step %c32_i32_3  : i32 {
        %d = tt.dot %a, %b, %acc : tensor<8x32xf16> * tensor<32x512xf16> -> tensor<8x512xf32>
      }
    }
  }
}
"""
    cost = analyze_ir(text, "k", grid=(1,), arg_values={}, ir_level="ttir")
    # 16 趟外层 × 128 趟内层 × 每趟 2*8*32*512。
    assert cost.flops == 16 * 128 * 2 * 8 * 32 * 512, cost.flops
    assert not any("循环次数" in n for n in cost.notes), cost.notes


def test_per_block_phases_multiply_by_the_block_count() -> None:
    """`pim.paged_attn` 的相 0-4 每个 KV 块跑一遍，块数取块表首维。

    以前相位字节只按 `bytes` 求一次和，KV 槽池那 2×4×4096 B 一点没进账，
    整算子只剩工作区的 840 B。
    """
    text = """\
module {
  tt.func @kernel(%q: tensor<1x128xf16>, %cache: !pim.memdesc<8192xf16, #pim.mram>, %bt: tensor<4xi32>) {
    %0 = pim.paged_attn %q, %cache, %bt {phases = [#pim.phase_spec<index = 0, bytes = 32, unit = nmu, perBlock = true, poolBytes = 4096>, #pim.phase_spec<index = 1, bytes = 4, unit = vpu, reads = [0], perBlock = true>, #pim.phase_spec<index = 2, bytes = 32, unit = activation, reads = [0, 1], perBlock = true>, #pim.phase_spec<index = 3, bytes = 4, unit = vpu, reads = [2], perBlock = true>, #pim.phase_spec<index = 4, bytes = 512, unit = nmu, reads = [2], perBlock = true, poolBytes = 4096>, #pim.phase_spec<index = 5, bytes = 256, unit = combiner, reads = [3, 4]>], slotElems = 2048 : i64, slotTokens = 16 : i64} : tensor<1x128xf16>, !pim.memdesc<8192xf16, #pim.mram>, tensor<4xi32> -> tensor<1x128xf16>
    tt.return
  }
}
"""
    cost = analyze_ir(text, "kernel", grid=(1,), arg_values={}, ir_level="oplevel")
    # 工作区相 0-4 = 32+4+32+4+512 每块一次，相 5 = 256 只一次；
    # KV 流 = (4096 K + 4096 V) × 4 块。
    assert cost.mram_traffic_bytes == (32 + 4 + 32 + 4 + 512) * 4 + 256 + 2 * 4096 * 4


def test_batched_matmul_prefix_dims_flatten_into_m() -> None:
    """静态 B 图的 `pim.matmul` 是 [B,T,K] x [K,N]：前缀维折进 M，权值只记一次。

    成本判别刀（S-P0-2 的成本口径）：合并执行与 B 次循环调用的 flops 相同，
    搬运字节相差 (B-1) 份权值——合并少搬 (B-1) 遍权值，是批量合并在成本
    模型里的可观测证据。
    """
    merged = (
        'module { tt.func @k(%a: tensor<4x16x64xf16>, %b: tensor<64x128xf16>) {\n'
        ' %0 = pim.matmul %a, %b {stationarity = #pim.stationarity<weight>}'
        ' : tensor<4x16x64xf16>, tensor<64x128xf16>'
        ' -> tensor<4x16x128xf16>\n } }')
    looped = (
        'module { tt.func @k(%a: tensor<16x64xf16>, %b: tensor<64x128xf16>) {\n'
        + ''.join(
            f' %{i} = pim.matmul %a, %b '
            f'{{stationarity = #pim.stationarity<weight>}}'
            ' : tensor<16x64xf16>, tensor<64x128xf16>'
            ' -> tensor<16x128xf16>\n'
            for i in range(4)) + ' } }')

    merged_cost = analyze_ir(merged, "k", (1,), {}, ir_level="oplevel")
    looped_cost = analyze_ir(looped, "k", (1,), {}, ir_level="oplevel")
    assert merged_cost.flops == 2 * (4 * 16) * 64 * 128
    assert looped_cost.flops == merged_cost.flops
    weight_bytes = 64 * 128 * 2
    assert merged_cost.mram_traffic_bytes == weight_bytes
    assert looped_cost.mram_traffic_bytes == 4 * weight_bytes
    assert (looped_cost.mram_traffic_bytes - merged_cost.mram_traffic_bytes
            == 3 * weight_bytes)
