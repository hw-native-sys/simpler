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
#include "tensor.h"
#include "../../../common/mx_tile.h"
#include "../../../common/linx_core_context.h"
#include "../../../common/allreduce/wo_projection.h"
#include "../orchestration/layout.h"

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
__attribute__((always_inline)) static void quantize_tile(Rounded &rounded, Clipped &clipped, Col32<float> &code) {
    M32<float, 32, 32> activation, scaled, low;
    M32<__bf16, 32, 32> absolute;
    M32<__bf16, 32, 1> peak_wide;
    Col32<float> peak;
    Col32<uint32_t> exponent, scale, reciprocal, special;
    PredicateTile<Col32<uint32_t>> mask;
    TABS(absolute, rounded);
    TROWMAX(peak_wide, absolute);
    TCVT(peak, peak_wide);
    auto magnitude = reinterpret_tile<uint32_t>(peak);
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
    auto factor = reinterpret_tile<float>(reciprocal);
    TMOV(code, reinterpret_tile<float>(scale));
    TCVT(activation, rounded);
    TROWEXPANDMUL(scaled, activation, factor);
    TMAXS(low, scaled, -448.f);
    TMINS(clipped, low, 448.f);
}

using WoBLeft = CubeTileM32<dsv41::F8, 8, 128>;
using WoBLeftScale = CubeTileM32<dsv41::E8, 8, 4>;
using ScaleFields = M32<uint32_t, 4, 4>;

// GMOV is a Core4 rendezvous: every PE pulls group k from PE k, so the K128
// left operand never passes through SRAM. Slots fill in ordinal order, and the
// code assembly produces the K128 operand used by WO-B.
__attribute__((always_inline)) static WoBLeft gather_codes(Clipped &clipped) {
    Clipped g0, g1, g2, g3;
    GMOV(g0, 0, clipped);
    GMOV(g1, 1, clipped);
    GMOV(g2, 2, clipped);
    GMOV(g3, 3, clipped);
    using Part = CubeTileM32<dsv41::F8, 8, 32>;
    constexpr unsigned Cells = Part::LogicalTileBytes / 128;
    TileWriter<WoBLeft> codes;
    TCVT(codes.first<Part>(0), g0);
    TCVT(codes.middle<Part>(Cells), g1);
    TCVT(codes.middle<Part>(2 * Cells), g2);
    TCVT(codes.last<Part>(3 * Cells), g3);
    return codes.finish();
}

// PE p owns scale column p. Merge the disjoint FP32 bit fields in registers.
// With divergent upstream PE histories a second B.ASSEMBLE can alias the
// codes parent on the pinned Core4 simulator. GMOV and TOR preserve every bit.
__attribute__((always_inline)) static ScaleFields gather_scales(Col32<float> &code, unsigned pe) {
    CubeTileM32<uint32_t, 32, 4, 8, 4> columns;
    TCI(columns, 0u);
    PredicateTile<ScaleFields> mask;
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
__attribute__((always_inline)) static void
wo_b_block(dsv41::F8 *wb, dsv41::E8 *sb, float *partial, unsigned col, WoBLeft &x, WoBLeftScale &xs) {
    CubeTileN8<dsv41::F8, 128, 32> w;
    CubeTileM32<dsv41::E8, 32, 4> ws;
    dsv41::Acc acc;
    global_tensor<dsv41::F8, RowMajor<128, 5120>> mw(wb + col);
    global_tensor<dsv41::E8, RowMajor<32, 4>> mws(sb + 4 * col);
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
__attribute__((always_inline)) static void wo_a_panel(
    dsv41::F8 *codes, dsv41::E8 *scales, dsv41::F8 *wa, dsv41::E8 *sa, unsigned col, WideAcc &previous, Rounded &rounded
) {
    using F8 = dsv41::F8;
    using E8 = dsv41::E8;
    CubeTileM32<F8, 8, 128> x;
    CubeTileM32<E8, 8, 4> xs;
    CubeTileN8<F8, 128, 32> w;
    CubeTileM32<E8, 32, 4> ws;
    WideAcc result;
    global_tensor<F8, RowMajor<8, K>> mx(codes + Panel * 128);
    global_tensor<E8, RowMajor<8, K / 32>> ms(scales + Panel * 4);
    global_tensor<F8, RowMajor<128, 128>> mw(wa + Panel * 128 * 128 + col);
    global_tensor<E8, RowMajor<32, K / 32>> mws(sa + col * (K / 32) + Panel * 4);
    TLOAD(x, mx);
    TLOAD(xs, ms);
    TLOAD(w, mw);
    TLOAD(ws, mws);
    if constexpr (Panel == 0) TMATMUL_MX(result, x, xs, w, ws);
    else TMATMUL_MX_ACC(result, previous, x, xs, w, ws, fixp::Options<FixpAttr::keep_acc()>{});
    if constexpr ((Panel + 1) * 128 < K) wo_a_panel<K, Panel + 1>(codes, scales, wa, sa, col, result, rounded);
    else TCVT<LINX_RNE>(rounded, result);
}

static void project(
    dsv41::F8 *codes, dsv41::E8 *scales, dsv41::F8 *wa, dsv41::E8 *sa, dsv41::F8 *wb, dsv41::E8 *sb, float *partial,
    unsigned pe
) {
    WideAcc unused;
    Rounded rounded;
    wo_a_panel<4096>(codes, scales, wa, sa, 32 * pe, unused, rounded);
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
        wo_b_block(wb, sb, partial, col, x, xs);
        wo_b_block(wb, sb, partial, col + 128, x, xs);
        wo_b_block(wb, sb, partial, col + 256, x, xs);
        wo_b_block(wb, sb, partial, col + 384, x, xs);
        wo_b_block(wb, sb, partial, col + 512, x, xs);
    }
}

}  // namespace

extern "C" void project_wo(int64_t *args) {
    operator_linx::invoke(args, [&] {
        const auto &arena = *reinterpret_cast<const Tensor *>(args[0]);
        const auto &published = *reinterpret_cast<const Tensor *>(args[1]);
        auto *base = reinterpret_cast<uint8_t *>(arena.buffer.addr) + arena.start_offset;
        auto *mirror = reinterpret_cast<uint8_t *>(published.buffer.addr) + published.start_offset;
        const unsigned rank = args[2], phase = args[3], pe = get_pe_id();
        auto *partial = reinterpret_cast<float *>(base + wo_layout::Partial);
        const auto lane = phase == 0 ? peer::published_group(
                                           reinterpret_cast<uint8_t *>(partial), mirror, wo_layout::PartialBytes,
                                           wo_layout::PartialBytes, rank, 64
                                       ) :
                                       peer::Group{reinterpret_cast<uint8_t *>(partial),
                                                   mirror,
                                                   wo_layout::PartialBytes,
                                                   wo_layout::PartialBytes,
                                                   rank,
                                                   64};
        if (phase == 0) {
            if (rank < 64) {
                project(
                    reinterpret_cast<dsv41::F8 *>(base + wo_layout::Codes),
                    reinterpret_cast<dsv41::E8 *>(base + wo_layout::Scales),
                    reinterpret_cast<dsv41::F8 *>(base + wo_layout::Wa),
                    reinterpret_cast<dsv41::E8 *>(base + wo_layout::Sa),
                    reinterpret_cast<dsv41::F8 *>(base + wo_layout::Wb),
                    reinterpret_cast<dsv41::E8 *>(base + wo_layout::Sb), partial, pe
                );
                peer::publish_rows(
                    lane, partial, 8, 5120 * sizeof(float), 5120 * sizeof(float), pe, 32 * sizeof(float)
                );
            }
        } else {
            dsv41::wo_projection::reduce(lane, partial, reinterpret_cast<__bf16 *>(base + wo_layout::Out), rank, pe);
        }
    });
}
extern "C" void kernel_entry(int64_t *args) { project_wo(args); }
