/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */
#include <pto/pto-inst.hpp>
#include <wse/group.h>
#include "tensor.h"
#include "../../../../common/mx_tile.h"
#include "../../../../common/direct_sram.h"
#include "../../../../common/linx_core_context.h"

namespace {
using namespace pto;
// Eight live rows in a 32-row M32 tile. Padded rows stay zero.
template <class T, int Cols, int ValidCols>
using M32 = Tile<Location::Vec, T, 32, Cols, BLayout::CubeM32, 8, ValidCols, SLayout::NoneBox, 512, PadValue::Zero>;
// A one-column M32 cell. Elementwise ops require Cols to match that cell.
template <class T>
using Col32 = Tile<Location::Vec, T, 32, 1, BLayout::CubeM32, 8, 1, SLayout::NoneBox, 512, PadValue::Zero>;
using Rounded = M32<__bf16, 32, 32>;
using Clipped = M32<float, 32, 32>;

// OCP MX32 quantization, one group per live row. RowMax needs a 32-column
// carrier, which one TCVT narrows to the single-column cell that the exponent
// arithmetic and the reciprocal broadcast both require. The clipped values and
// the scale field 2^(scale-127) stay in tiles for the K128 gather.
__attribute__((always_inline)) static inline void
quantize_tile(Rounded &rounded, Clipped &clipped, Col32<float> &code) {
    M32<float, 32, 32> activation, scaled, low;
    M32<__bf16, 32, 32> absolute;
    M32<__bf16, 32, 1> peak_wide;
    Col32<float> peak;
    auto magnitude = reinterpret_tile<uint32_t>(peak);
    Col32<uint32_t> exponent, scale, reciprocal, special;
    PredicateTile<Col32<uint32_t>> mask;
    TABS(absolute, rounded);
    TROWMAX(peak_wide, absolute);
    TCVT(peak, peak_wide);
    // scale = max(exponent - 8, 0), carried in place as an FP32 exponent field.
    TANDS(exponent, magnitude, 0x7f800000u);
    TMAXS(scale, exponent, 0x04000000u);
    TSUBS(scale, scale, 0x04000000u);
    // reciprocal = 2^(127 - scale). A scale that underflows to zero clears the
    // whole group, and a non-finite peak keeps the reserved 255 encoding.
    TEXPANDS(special, 0x7f000000u);
    TSUB(reciprocal, special, scale);
    TCMPS<CmpMode::EQ>(mask, scale, 0u);
    TEXPANDS(special, 0u);
    TSEL(reciprocal, mask, special, reciprocal);
    // 2^-127 is the FP32 spelling of E8M0 byte 0; the field itself is zero.
    TEXPANDS(special, 0x00400000u);
    TSEL(scale, mask, special, scale);
    // NaN, unlike +inf, encodes as 255 whether or not the conversion saturates.
    TCMPS<CmpMode::EQ>(mask, exponent, 0x7f800000u);
    TEXPANDS(special, 0x7fc00000u);
    TSEL(reciprocal, mask, special, reciprocal);
    TSEL(scale, mask, special, scale);
    TCVT(activation, rounded);
    auto factor = reinterpret_tile<float>(reciprocal);
    TROWEXPANDMUL(scaled, activation, factor);
    TMAXS(low, scaled, -448.f);
    TMINS(clipped, low, 448.f);
    auto scale_field = reinterpret_tile<float>(scale);
    TCVT(code, scale_field);
}

using WoBLeft = CubeTileM32<dsv41::F8, 8, 128>;
using WoBLeftScale = CubeTileM32<dsv41::E8, 8, 4>;
using ScaleFields = M32<uint32_t, 4, 4>;

// GMOV is a Core4 rendezvous: every PE pulls group k from PE k, so the K128
// left operand never passes through SRAM. Slots fill in ordinal order, and the
// code assembly produces the K128 operand used by WO-B.
__attribute__((always_inline)) static inline WoBLeft gather_codes(Clipped &clipped) {
    Clipped g0, g1, g2, g3;
    GMOV(g0, 0, clipped);
    GMOV(g1, 1, clipped);
    GMOV(g2, 2, clipped);
    GMOV(g3, 3, clipped);
    using Part = CubeTileM32<dsv41::F8, 8, 32>;
    constexpr unsigned cells = Part::LogicalTileBytes / 128;
    TileWriter<WoBLeft> codes;
    TCVT(codes.first<Part>(0), g0);
    TCVT(codes.middle<Part>(cells), g1);
    TCVT(codes.middle<Part>(2 * cells), g2);
    TCVT(codes.last<Part>(3 * cells), g3);
    return codes.finish();
}

// PE p owns scale column p. Merge the disjoint FP32 bit fields in registers.
// With divergent upstream PE histories a second B.ASSEMBLE can alias the
// codes parent on the pinned Core4 simulator. GMOV and TOR preserve every bit.
__attribute__((always_inline)) static inline ScaleFields gather_scales(Col32<float> &code, unsigned pe) {
    CubeTileM32<uint32_t, 32, 4, 8, 4> columns;
    TCI(columns, 0u);
    PredicateTile<decltype(columns)> mask;
    ScaleFields expanded, local;
    TCMPS<CmpMode::EQ>(mask, columns, pe);
    auto scale = reinterpret_tile<uint32_t>(code);
    Col32<uint32_t> bits;
    TCVT(bits, scale);
    TROWEXPAND(expanded, bits);
    TEXPANDS(local, 0u);
    TSEL(local, mask, expanded, local);

    ScaleFields g0, g1, g2, g3, low, high, result;
    GMOV(g0, 0, local);
    GMOV(g1, 1, local);
    GMOV(g2, 2, local);
    GMOV(g3, 3, local);
    TOR(low, g0, g1);
    TOR(high, g2, g3);
    TOR(result, low, high);
    return result;
}

// 32 WO-B output channels from col, over this core's whole K128.
__attribute__((always_inline)) static inline void wo_b_block(
    dsv41::F8 *wb, unsigned wb_pitch, dsv41::E8 *sb, unsigned sb_pitch, float *partial, unsigned col, WoBLeft &x,
    WoBLeftScale &xs
) {
    CubeTileN8<dsv41::F8, 128, 32> w;
    CubeTileM32<dsv41::E8, 32, 4> ws;
    dsv41::Acc acc;
    global_tensor<dsv41::F8, RowMajor<DYNAMIC, DYNAMIC>> mw(wb + col, 128, 5120, wb_pitch);
    global_tensor<dsv41::E8, RowMajor<DYNAMIC, DYNAMIC>> mws(sb + sb_pitch * col, 32, 4, sb_pitch);
    TLOAD(w, mw);
    TLOAD(ws, mws);
    TMATMUL_MX(acc, x, xs, w, ws);
    global_tensor<float, RowMajor<8, 5120>> out(partial + col);
    TSTORE(out, acc);
}

// Physical M32 is 32 rows. ValidRow 8 matches the eight tokens and keeps the
// descriptor on a full cell, so the BF16 round can stay in the accumulator.
using WideAcc = Tile<Location::Acc, float, 32, 32, BLayout::CubeM32, 8, 32>;

template <unsigned K, unsigned Panel = 0>
__attribute__((always_inline)) static inline void wo_a_panel(
    dsv41::F8 *codes, unsigned codes_pitch, dsv41::E8 *scales, unsigned scales_pitch, dsv41::F8 *wa, unsigned wa_pitch,
    dsv41::E8 *sa, unsigned sa_pitch, unsigned col, WideAcc &previous, Rounded &rounded
) {
    using F8 = dsv41::F8;
    using E8 = dsv41::E8;
    CubeTileM32<F8, 8, 128> x;
    CubeTileM32<E8, 8, 4> xs;
    CubeTileN8<F8, 128, 32> w;
    CubeTileM32<E8, 32, 4> ws;
    WideAcc result;
    global_tensor<F8, RowMajor<DYNAMIC, DYNAMIC>> mx(codes + Panel * 128, 8, K, codes_pitch);
    global_tensor<E8, RowMajor<DYNAMIC, DYNAMIC>> ms(scales + Panel * 4, 8, K / 32, scales_pitch);
    global_tensor<F8, RowMajor<DYNAMIC, DYNAMIC>> mw(wa + Panel * 128 * wa_pitch + col, 128, 128, wa_pitch);
    global_tensor<E8, RowMajor<DYNAMIC, DYNAMIC>> mws(sa + col * sa_pitch + Panel * 4, 32, K / 32, sa_pitch);
    TLOAD(x, mx);
    TLOAD(xs, ms);
    TLOAD(w, mw);
    TLOAD(ws, mws);
    if constexpr (Panel == 0) TMATMUL_MX(result, x, xs, w, ws);
    else TMATMUL_MX_ACC(result, previous, x, xs, w, ws, fixp::Options<FixpAttr::keep_acc()>{});
    if constexpr ((Panel + 1) * 128 < K)
        wo_a_panel<K, Panel + 1>(
            codes, codes_pitch, scales, scales_pitch, wa, wa_pitch, sa, sa_pitch, col, result, rounded
        );
    else TCVT<LINX_RNE>(rounded, result);
}

static void project(
    dsv41::F8 *codes, unsigned codes_pitch, dsv41::E8 *scales, unsigned scales_pitch, dsv41::F8 *wa, unsigned wa_pitch,
    dsv41::E8 *sa, unsigned sa_pitch, dsv41::F8 *wb, unsigned wb_pitch, dsv41::E8 *sb, unsigned sb_pitch,
    float *partial, unsigned pe
) {
    WideAcc unused;
    Rounded rounded;
    wo_a_panel<4096>(codes, codes_pitch, scales, scales_pitch, wa, wa_pitch, sa, sa_pitch, 32 * pe, unused, rounded);
    Clipped clipped;
    Col32<float> code;
    quantize_tile(rounded, clipped, code);
    WoBLeft x = gather_codes(clipped);
    ScaleFields fields = gather_scales(code, pe);
    auto field = reinterpret_tile<float>(fields);
    // PE p owns the 32-column blocks b with b % 4 == p, so the PE that reduces
    // a block on its owner wrote it on every producer.
    // Tile operands are addressed among the 16 most recent results. Each block
    // adds three, so the left operands, renewed once per pass, reach five blocks.
    for (unsigned col = 32 * pe; col < 5120; col += 5 * 128) {
        // Each field holds 2^(scale-127), which E8M0 encodes as the byte itself.
        // The compiler cannot carry an E8M0 Left tile across iterations, so the
        // conversion is redone here.
        WoBLeftScale xs;
        TCVT(xs, field);
        wo_b_block(wb, wb_pitch, sb, sb_pitch, partial, col, x, xs);
        wo_b_block(wb, wb_pitch, sb, sb_pitch, partial, col + 128, x, xs);
        wo_b_block(wb, wb_pitch, sb, sb_pitch, partial, col + 256, x, xs);
        wo_b_block(wb, wb_pitch, sb, sb_pitch, partial, col + 384, x, xs);
        wo_b_block(wb, wb_pitch, sb, sb_pitch, partial, col + 512, x, xs);
    }
}

using Sum = VecTileM32<float, 32, 32, 8, 32>;

template <unsigned Rank>
__attribute__((always_inline)) static inline void
accumulate(const direct_sram::Group &lane, uint64_t block, Sum &previous, __bf16 *out) {
    Sum input, sum;
    global_tensor<float, RowMajor<8, 5120>> source(
        reinterpret_cast<float *>(lane.peer_address(Rank, block, 8, 128, 5120 * 4))
    );
    TLOAD(input, source);
    lane.observe(Rank, block, 8, 128, 5120 * 4);
    TADD(sum, previous, input);
    if constexpr (Rank + 1 < 64) accumulate<Rank + 1>(lane, block, sum, out);
    else {
        VecTileM32<__bf16, 32, 32, 8, 32> rounded;
        TCVT(rounded, sum);
        global_tensor<__bf16, RowMajor<8, 64>> target(out);
        TSTORE(target, rounded);
    }
}

// Owner o holds hidden channels [64o, 64o + 64), the blocks 2o and 2o + 1.
static void reduce(unsigned rank, unsigned pe, float *partial, __bf16 *out, const direct_sram::Group &lane) {
    if ((pe >> 1) != (rank & 1)) return;
    const unsigned half = pe & 1;
    const auto block = reinterpret_cast<uint64_t>(partial + 32 * (2 * rank + half));
    Sum first;
    global_tensor<float, RowMajor<8, 5120>> source(
        reinterpret_cast<float *>(lane.peer_address(0, block, 8, 128, 5120 * 4))
    );
    TLOAD(first, source);
    lane.observe(0, block, 8, 128, 5120 * 4);
    accumulate<1>(lane, block, first, out + 32 * half);
}
}  // namespace
// Logical owners 0..63 produce their K128 partials; all 80 owners reduce [8,64].
// Local lanes publish within each Device. The orchestration ready fence joins
// all four Devices before reduction; its consumed fence protects buffer reuse.
extern "C" void project_wo(int64_t *args) {
    auto tensor = [&](unsigned index) -> const Tensor & {
        return *reinterpret_cast<const Tensor *>(args[index]);
    };
    auto bytes = [&](unsigned index) {
        const auto &t = tensor(index);
        return reinterpret_cast<uint8_t *>(t.buffer.addr) + t.start_offset * get_element_size(t.dtype);
    };
    const unsigned rank = args[10], phase = args[11], device = args[12], pe = get_pe_id();
    auto *partial = reinterpret_cast<float *>(bytes(6));
    auto *out = reinterpret_cast<__bf16 *>(bytes(7));
    auto *observations = reinterpret_cast<direct_sram::Observation *>(bytes(9) + 1024);
    auto *binding = reinterpret_cast<uint64_t *>(bytes(9)) + 32 * pe;
    binding[0] = rank;
    binding[1] = device;
    binding[2] = get_core_id();
    binding[3] = pe;
    binding[4] = phase;
    for (unsigned index = 0; index < 6; ++index) {
        binding[5 + index] = reinterpret_cast<uint64_t>(bytes(index));
        binding[11 + index] = tensor(index).strides[index < 2 || index >= 4 ? 0 : 1];
    }
    if (!phase) {
        operator_linx::invoke(args, [&] {
            if (rank < 64)
                project(
                    reinterpret_cast<dsv41::F8 *>(bytes(0)), tensor(0).strides[0],
                    reinterpret_cast<dsv41::E8 *>(bytes(1)), tensor(1).strides[0],
                    reinterpret_cast<dsv41::F8 *>(bytes(2)), tensor(2).strides[1],
                    reinterpret_cast<dsv41::E8 *>(bytes(3)), tensor(3).strides[1],
                    reinterpret_cast<dsv41::F8 *>(bytes(4)), tensor(4).strides[0],
                    reinterpret_cast<dsv41::E8 *>(bytes(5)), tensor(5).strides[0], partial, pe
                );
            wse::init_group(args, pe).sync();
        });
    } else {
        const direct_sram::Group lane{bytes(6),
                                      8 * 5120 * 4,
                                      64,
                                      reinterpret_cast<const direct_sram::Source *>(bytes(8)),
                                      observations,
                                      pe,
                                      device,
                                      4,
                                      30};
        reduce(rank, pe, partial, out, lane);
    }
}
extern "C" void kernel_entry(int64_t *args) { project_wo(args); }
