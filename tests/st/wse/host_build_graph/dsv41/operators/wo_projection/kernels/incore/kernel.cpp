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
#include <wse/group.h>
#include <wse/pipe_sync.h>
#include "../../../../common/directed_reduce_transport.h"
#include "layout.h"

namespace wo_projection {
using namespace pto;
using F8 = __fp8_e4m3;
using E8 = __fp8_e8m0;
using Acc = CubeAccumulatorM32<float, 8, 32>;

template <class T, int Cols, int ValidCols>
using M32 = Tile<Location::Vec, T, 32, Cols, BLayout::CubeM32, 8, ValidCols, SLayout::NoneBox, 512, PadValue::Zero>;
template <class T>
using Col32 = Tile<Location::Vec, T, 32, 1, BLayout::CubeM32, 8, 1, SLayout::NoneBox, 512, PadValue::Zero>;
using Rounded = M32<__bf16, 32, 32>;
using Clipped = M32<float, 32, 32>;

// Scale fields are unsigned bit carriers; reinterpret_tile is a read-only native view.
__attribute__((always_inline)) static inline void
quantize_tile(Rounded &rounded, Clipped &clipped, Col32<uint32_t> &code) {
    M32<float, 32, 32> activation, scaled, low;
    M32<__bf16, 32, 32> absolute;
    M32<__bf16, 32, 1> peak_wide;
    Col32<float> peak;
    Col32<uint32_t> exponent, clamped, scale, reciprocal, reciprocal_zero, special, zero, tiny, nonfinite;
    Col32<uint32_t> scale_zero, reciprocal_final;
    PredicateTile<Col32<uint32_t>> underflow, reserved;
    TABS(absolute, rounded);
    TROWMAX(peak_wide, absolute);
    TCVT(peak, peak_wide);
    auto magnitude = reinterpret_tile<uint32_t>(peak);
    TANDS(exponent, magnitude, 0x7f800000u);
    TMAXS(clamped, exponent, 0x04000000u);
    TSUBS(scale, clamped, 0x04000000u);
    TEXPANDS(special, 0x7f000000u);
    TSUB(reciprocal, special, scale);
    TCMPS<CmpMode::EQ>(underflow, scale, 0u);
    TEXPANDS(zero, 0u);
    TSEL(reciprocal_zero, underflow, zero, reciprocal);
    TEXPANDS(tiny, 0x00400000u);
    TSEL(scale_zero, underflow, tiny, scale);
    TCMPS<CmpMode::EQ>(reserved, exponent, 0x7f800000u);
    TEXPANDS(nonfinite, 0x7fc00000u);
    TSEL(reciprocal_final, reserved, nonfinite, reciprocal_zero);
    TSEL(code, reserved, nonfinite, scale_zero);
    TCVT(activation, rounded);
    auto factor = reinterpret_tile<float>(reciprocal_final);
    TROWEXPANDMUL(scaled, activation, factor);
    TMAXS(low, scaled, -448.f);
    TMINS(clipped, low, 448.f);
}

using WoBLeft = CubeTileM32<F8, 8, 128>;
using WoBLeftScale = CubeTileM32<E8, 8, 4>;
using ScaleFields = M32<uint32_t, 4, 4>;

__attribute__((always_inline)) static inline WoBLeft
gather_codes(Clipped &clipped, float *mail, unsigned pe, const wse::BlockGroup &block) {
    global_tensor<float, RowMajor<8, 32>> local(mail + pe * 8 * 32);
    TSTORE(local, clipped);
    pipe_sync();
    block.sync();
    Clipped g0, g1, g2, g3;
    global_tensor<float, RowMajor<8, 32>> m0(mail), m1(mail + 256), m2(mail + 512), m3(mail + 768);
    TLOAD(g0, m0);
    TLOAD(g1, m1);
    TLOAD(g2, m2);
    TLOAD(g3, m3);
    using Part = CubeTileM32<F8, 8, 32>;
    constexpr unsigned Cells = Part::LogicalTileBytes / 128;
    TileWriter<WoBLeft> codes;
    auto c0 = codes.first<Part>(0);
    TCVT(c0, g0);
    auto c1 = codes.middle<Part>(Cells);
    TCVT(c1, g1);
    auto c2 = codes.middle<Part>(2 * Cells);
    TCVT(c2, g2);
    auto c3 = codes.last<Part>(3 * Cells);
    TCVT(c3, g3);
    pipe_sync();
    block.sync();
    return codes.finish();
}

__attribute__((always_inline)) static inline ScaleFields
gather_scales(Col32<uint32_t> &code, unsigned pe, uint32_t *mail, const wse::BlockGroup &block) {
    CubeTileM32<uint32_t, 32, 4, 8, 4> columns;
    TCI(columns, 0u);
    ScaleFields expanded, zero, local;
    PredicateTile<ScaleFields> mask;
    TCMPS<CmpMode::EQ>(mask, columns, pe);
    Col32<uint32_t> bits;
    TCVT(bits, code);
    TROWEXPAND(expanded, bits);
    TEXPANDS(zero, 0u);
    TSEL(local, mask, expanded, zero);
    global_tensor<uint32_t, RowMajor<8, 4>> own(mail + pe * 32);
    TSTORE(own, local);
    pipe_sync();
    block.sync();
    ScaleFields g0, g1, g2, g3, low, high, result;
    global_tensor<uint32_t, RowMajor<8, 4>> m0(mail), m1(mail + 32), m2(mail + 64), m3(mail + 96);
    TLOAD(g0, m0);
    TLOAD(g1, m1);
    TLOAD(g2, m2);
    TLOAD(g3, m3);
    TOR(low, g0, g1);
    TOR(high, g2, g3);
    TOR(result, low, high);
    pipe_sync();
    block.sync();
    return result;
}

__attribute__((always_inline)) static inline void
wo_b_block(unsigned col, WoBLeft &x, WoBLeftScale &xs, F8 *wb, E8 *sb, float *partial) {
    CubeTileN8<F8, 128, 32> w;
    CubeTileM32<E8, 32, 4> ws;
    Acc acc;
    global_tensor<F8, RowMajor<128, 5120>> mw(wb + col);
    global_tensor<E8, RowMajor<32, 4>> mws(sb + 4 * col);
    TLOAD(w, mw);
    TLOAD(ws, mws);
    TMATMUL_MX(acc, x, xs, w, ws);
    global_tensor<float, RowMajor<8, 5120>> out(partial + col);
    TSTORE(out, acc);
}

using WideAcc = Tile<Location::Acc, float, 32, 32, BLayout::CubeM32, 8, 32>;

template <unsigned K, unsigned Panel = 0>
__attribute__((always_inline)) static inline void
wo_a_panel(unsigned col, WideAcc &previous, Rounded &rounded, F8 *codes, E8 *scales, F8 *wa, E8 *sa) {
    CubeTileM32<F8, 8, 128> x;
    CubeTileM32<E8, 8, 4> xs;
    CubeTileN8<F8, 128, 32> w;
    CubeTileM32<E8, 32, 4> ws;
    WideAcc panel, result;
    global_tensor<F8, RowMajor<8, K>> mx(codes + Panel * 128);
    global_tensor<E8, RowMajor<8, K / 32>> ms(scales + Panel * 4);
    global_tensor<F8, RowMajor<128, 128>> mw(wa + Panel * 128 * 128 + col);
    global_tensor<E8, RowMajor<32, K / 32>> mws(sa + col * (K / 32) + Panel * 4);
    TLOAD(x, mx);
    TLOAD(xs, ms);
    TLOAD(w, mw);
    TLOAD(ws, mws);
    if constexpr (Panel == 0) TMATMUL_MX(result, x, xs, w, ws);
    else {
        TMATMUL_MX(panel, x, xs, w, ws);
        TADD(result, panel, previous);
    }
    if constexpr ((Panel + 1) * 128 < K) wo_a_panel<K, Panel + 1>(col, result, rounded, codes, scales, wa, sa);
    else TCVT<LINX_RNE>(rounded, result);
}

static inline void project(
    unsigned pe, F8 *codes, E8 *scales, F8 *wa, E8 *sa, F8 *wb, E8 *sb, float *partial, float *clipped_mail,
    uint32_t *scale_mail, const wse::BlockGroup &block
) {
    WideAcc unused;
    Rounded rounded;
    wo_a_panel<4096>(32 * pe, unused, rounded, codes, scales, wa, sa);
    Clipped clipped;
    Col32<uint32_t> code;
    quantize_tile(rounded, clipped, code);
    WoBLeft x = gather_codes(clipped, clipped_mail, pe, block);
    ScaleFields fields = gather_scales(code, pe, scale_mail, block);
    auto field = reinterpret_tile<float>(fields);
    for (unsigned col = 32 * pe; col < 5120; col += 5 * 128) {
        WoBLeftScale xs;
        TCVT(xs, field);
        wo_b_block(col, x, xs, wb, sb, partial);
        wo_b_block(col + 128, x, xs, wb, sb, partial);
        wo_b_block(col + 256, x, xs, wb, sb, partial);
        wo_b_block(col + 384, x, xs, wb, sb, partial);
        wo_b_block(col + 512, x, xs, wb, sb, partial);
    }
}

using Sum = VecTileM32<float, 32, 32, 8, 32>;

template <unsigned Rank>
__attribute__((always_inline)) static inline void
accumulate(const int64_t *args, const float *partials, unsigned col, float *staging, Sum &previous, __bf16 *out) {
    Sum input, sum;
    directed_reduce::pull<8, 32, 5120>(args, staging, partials + Rank * 8 * 5120 + col);
    global_tensor<float, RowMajor<8, 32>> source(staging);
    TLOAD(input, source);
    TADD(sum, previous, input);
    if constexpr (Rank + 1 < 64) accumulate<Rank + 1>(args, partials, col, staging, sum, out);
    else {
        VecTileM32<__bf16, 32, 32, 8, 32> rounded;
        TCVT(rounded, sum);
        global_tensor<__bf16, RowMajor<8, 64>> target(out);
        TSTORE(target, rounded);
    }
}

static inline void
reduce(const int64_t *args, unsigned rank, unsigned pe, const float *partials, float *staging, __bf16 *out) {
    if ((pe >> 1) != (rank & 1)) return;
    const unsigned half = pe & 1;
    const unsigned col = 32 * (2 * rank + half);
    staging += pe * 8 * 32;
    Sum first;
    directed_reduce::pull<8, 32, 5120>(args, staging, partials + col);
    global_tensor<float, RowMajor<8, 32>> source(staging);
    TLOAD(first, source);
    accumulate<1>(args, partials, col, staging, first, out + 32 * half);
}

inline void project_wo(const int64_t *args, uint8_t *base, float *partials, unsigned rank, unsigned phase) {
    const auto pe = static_cast<unsigned>(get_pe_id());
    if (phase == 0) {
        const auto block = wse::init_block_group(args);
        const auto lane = wse::init_group(args, pe);
        if (rank < 64) {
            auto *partial = reinterpret_cast<float *>(base + Partial);
            project(
                pe, reinterpret_cast<F8 *>(base + Codes), reinterpret_cast<E8 *>(base + Scales),
                reinterpret_cast<F8 *>(base + Wa), reinterpret_cast<E8 *>(base + Sa), reinterpret_cast<F8 *>(base + Wb),
                reinterpret_cast<E8 *>(base + Sb), partial, reinterpret_cast<float *>(base + ClippedMail),
                reinterpret_cast<uint32_t *>(base + ScaleMail), block
            );
            for (unsigned col = 32 * pe; col < 5120; col += 128)
                directed_reduce::publish<8, 32, 5120>(partials + rank * 8 * 5120 + col, partial + col);
        }
        pipe_sync();
        lane.sync();
    } else {
        reduce(
            args, rank, pe, partials, reinterpret_cast<float *>(base + Staging),
            reinterpret_cast<__bf16 *>(base + Output)
        );
    }
}
}  // namespace wo_projection

extern "C" void kernel_entry(int64_t *args) {
    const auto &local = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &shared = *reinterpret_cast<const Tensor *>(args[1]);
    auto *base = reinterpret_cast<uint8_t *>(local.buffer.addr) + local.start_offset;
    auto *partials = reinterpret_cast<float *>(shared.buffer.addr + shared.start_offset);
    wo_projection::project_wo(args, base, partials, static_cast<unsigned>(args[2]), static_cast<unsigned>(args[3]));
}
