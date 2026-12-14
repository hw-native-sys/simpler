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
#include "intrinsic.h"
#include <wse/group.h>
#include "../orchestration/layout.h"
#include "../../../../common/mx_tile.h"
#include "../../../../common/peer.h"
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
__attribute__((always_inline)) static void quantize_tile(Rounded &rounded, Clipped &clipped, Col32<float> &code) {
    M32<float, 32, 32> activation, scaled, low;
    M32<__bf16, 32, 32> absolute;
    M32<__bf16, 32, 1> peak_wide;
    Col32<float> peak;
    Col32<uint32_t> exponent, scale, reciprocal, special;
    PredicateTile<Col32<uint32_t>> mask;
    auto magnitude = reinterpret_tile<uint32_t>(peak);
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
    auto field = reinterpret_tile<float>(scale);
    TCVT(code, field);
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
    TileWriter<WoBLeft> codes;
    constexpr unsigned cells = Part::LogicalTileBytes / 128;
    auto c0 = codes.first<Part>(0);
    TCVT(c0, g0);
    auto c1 = codes.middle<Part>(cells);
    TCVT(c1, g1);
    auto c2 = codes.middle<Part>(2 * cells);
    TCVT(c2, g2);
    auto c3 = codes.last<Part>(3 * cells);
    TCVT(c3, g3);
    return codes.finish();
}

// PE p owns scale column p. Merge the disjoint FP32 bit fields in registers.
// With divergent upstream PE histories a second B.ASSEMBLE can alias the
// codes parent on the pinned Core4 simulator. GMOV and TOR preserve every bit.
__attribute__((always_inline)) static ScaleFields gather_scales(Col32<float> &code, unsigned pe) {
    CubeTileM32<uint32_t, 32, 4, 8, 4> columns;
    TCI(columns, 0u);
    ScaleFields expanded, local;
    PredicateTile<ScaleFields> mask;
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
    unsigned pe, dsv41::F8 *codes, dsv41::E8 *scales, dsv41::F8 *wa, dsv41::E8 *sa, dsv41::F8 *wb, dsv41::E8 *sb,
    float *partial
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

using Sum = pto::VecTileM32<float, 32, 32, 8, 32>;

template <unsigned Rank>
__attribute__((always_inline)) inline void
accumulate(const peer::Group &lane, uint64_t block, Sum &previous, __bf16 *out) {
    Sum input, sum;
    pto::global_tensor<float, pto::RowMajor<8, 5120>> source(
        reinterpret_cast<float *>(lane.peer_address(Rank, block, (7 * 5120 + 32) * sizeof(float)))
    );
    pto::TLOAD(input, source);
    pto::TADD(sum, previous, input);
    if constexpr (Rank + 1 < 64) accumulate<Rank + 1>(lane, block, sum, out);
    else {
        pto::VecTileM32<__bf16, 32, 32, 8, 32> rounded;
        pto::TCVT(rounded, sum);
        pto::global_tensor<__bf16, pto::RowMajor<8, 64>> target(out);
        pto::TSTORE(target, rounded);
    }
}

inline void reduce(const peer::Group &lane, float *partial, __bf16 *out, unsigned rank, unsigned pe) {
    if (lane.size() != 64 || rank >= 80 || pe >= 4) __builtin_trap();
    if ((pe >> 1) != (rank & 1)) return;
    const unsigned half = pe & 1;
    const auto block = reinterpret_cast<uint64_t>(partial + 32 * (2 * rank + half));
    Sum first;
    pto::global_tensor<float, pto::RowMajor<8, 5120>> source(
        reinterpret_cast<float *>(lane.peer_address(0, block, (7 * 5120 + 32) * sizeof(float)))
    );
    pto::TLOAD(first, source);
    accumulate<1>(lane, block, first, out + 32 * half);
}

static void project_wo(
    unsigned phase, unsigned rank, unsigned pe, unsigned device, uint8_t *arena, const peer::Endpoint *endpoints,
    const wse::Group &barrier
) {
    auto lane = peer::mixed_group(arena + layout::PARTIAL, 8 * 5120 * 4, rank % 64, 64, endpoints, device, &barrier);
    lane.observations = reinterpret_cast<peer::RouteObservation *>(arena + layout::OBS) + pe * 64;
    auto *partial = reinterpret_cast<float *>(arena + layout::PARTIAL);
    if (phase == 101) {
        if (rank < 64)
            project(
                pe, reinterpret_cast<dsv41::F8 *>(arena + layout::CODES),
                reinterpret_cast<dsv41::E8 *>(arena + layout::SCALES),
                reinterpret_cast<dsv41::F8 *>(arena + layout::WA), reinterpret_cast<dsv41::E8 *>(arena + layout::SA),
                reinterpret_cast<dsv41::F8 *>(arena + layout::WB), reinterpret_cast<dsv41::E8 *>(arena + layout::SB),
                partial
            );
        lane.sync();
        if (rank < 64) peer::publish_rows(lane, partial, 8, 5120 * 4, 5120 * 4, pe, 32 * 4);
    } else reduce(lane, partial, reinterpret_cast<__bf16 *>(arena + layout::OUT), rank, pe);
}
}  // namespace
extern "C" void kernel_entry(int64_t *args) {
    auto *a = reinterpret_cast<Tensor *>(args[0]);
    auto *e = reinterpret_cast<Tensor *>(args[1]);
    auto *arena = reinterpret_cast<uint8_t *>(a->buffer.addr) + a->start_offset;
    auto *endpoints =
        reinterpret_cast<const peer::Endpoint *>(reinterpret_cast<const uint8_t *>(e->buffer.addr) + e->start_offset);
    const unsigned phase = args[3], rank = args[4], device = args[5], pe = get_pe_id();
    auto lane = wse::init_group(args, pe);
    operator_linx::invoke(args, [&] {
        project_wo(phase, rank, pe, device, arena, endpoints, lane);
    });
}
