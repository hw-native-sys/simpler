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
#pragma once
#include <pto/pto-inst.hpp>
#include <wse/pipe_sync.h>
#include "tensor.h"
#include "layout.h"
#include "../../../../common/allreduce_inplace.h"
#include "../../../../common/exchange_segments.h"

namespace wo_projection {
using F8 = __fp8_e4m3;
using E8 = __fp8_e8m0;
template <class T>
inline T *pointer(int64_t descriptor) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(descriptor);
    if (tensor.dtype != DataType::UINT8 || !tensor.is_contiguous) __builtin_trap();
    return reinterpret_cast<T *>(tensor.buffer.addr + tensor.start_offset);
}
// Eight live rows in a 32-row M32 tile. Padded rows stay zero.
template <class T, int Cols, int ValidCols>
using M32 = pto::Tile<
    pto::Location::Vec, T, 32, Cols, pto::BLayout::CubeM32, 8, ValidCols, pto::SLayout::NoneBox, 512,
    pto::PadValue::Zero>;
// A one-column M32 cell. Elementwise ops require Cols to match that cell.
template <class T>
using Col32 = pto::Tile<
    pto::Location::Vec, T, 32, 1, pto::BLayout::CubeM32, 8, 1, pto::SLayout::NoneBox, 512, pto::PadValue::Zero>;
using Rounded = M32<__bf16, 32, 32>;

// Quantize the already-rounded BF16 tile. RowMax uses a 32-column carrier;
// the eight peaks are then narrowed, and the reciprocal stays in that column.
static void quantize_tile(__bf16 *mid_bf, float *mid, uint8_t *s, __fp8_e4m3 *q, unsigned pe, Rounded &rounded) {
    M32<float, 32, 32> activation, scaled, low, clipped;
    M32<__bf16, 32, 32> absolute;
    M32<__bf16, 32, 1> peak_wide;
    pto::Tile<
        pto::Location::Vec, __bf16, 32, 2, pto::BLayout::CubeM32, 8, 1, pto::SLayout::NoneBox, 512, pto::PadValue::Zero>
        peak;
    M32<__fp8_e4m3, 32, 32> quantized;
    pto::TABS(absolute, rounded);
    pto::TROWMAX(peak_wide, absolute);
    auto *slot = mid_bf + 16 * pe;
    pto::global_tensor<__bf16, pto::RowMajor<8, 1>> peak_mem(slot);
    pto::TSTORE(peak_mem, peak_wide);
    pto::TLOAD(peak, peak_mem);
    float reciprocal[8];
    const auto *bits = reinterpret_cast<const uint16_t *>(slot);
    for (unsigned row = 0; row < 8; ++row) {
        const unsigned exponent = (bits[row] & 0x7fff) >> 7;
        const unsigned byte = exponent == 255 ? 255 : exponent > 8 ? exponent - 8 : 0;
        s[4 * row + pe] = static_cast<uint8_t>(byte);
        reciprocal[row] = byte == 255 ? __builtin_nanf("") :
                          byte        ? __builtin_bit_cast(float, uint32_t(254 - byte) << 23) :
                                        0.f;
    }
    Col32<float> factor;
    auto *factor_slot = mid + 8 * pe;
    for (unsigned row = 0; row < 8; ++row)
        factor_slot[row] = reciprocal[row];
    pto::global_tensor<float, pto::RowMajor<8, 1>> factor_mem(factor_slot);
    pto::TLOAD(factor, factor_mem);
    pto::TCVT(activation, rounded);
    pto::TROWEXPANDMUL(scaled, activation, factor);
    pto::TMAXS(low, scaled, -448.f);
    pto::TMINS(clipped, low, 448.f);
    pto::TCVT(quantized, clipped);
    pto::global_tensor<__fp8_e4m3, pto::RowMajor<8, 32, 128>> codes(q + 32 * pe);
    pto::TSTORE(codes, quantized);
}

// Physical M32 is 32 rows. ValidRow 8 matches the eight tokens and keeps the
// descriptor on a full cell, so the BF16 round can stay in the accumulator.
using WideAcc = pto::Tile<pto::Location::Acc, float, 32, 32, pto::BLayout::CubeM32, 8, 32>;

template <unsigned K, unsigned Panel = 0>
__attribute__((always_inline)) static void
wo_a_panel(F8 *codes, E8 *scales, F8 *wa, E8 *sa, unsigned col, WideAcc &previous, Rounded &rounded) {
    pto::CubeTileM32<F8, 8, 128> x;
    pto::CubeTileM32<E8, 8, 4> xs;
    pto::CubeTileN8<F8, 128, 32> w;
    pto::CubeTileM32<E8, 32, 4> ws;
    WideAcc panel, result;
    pto::global_tensor<F8, pto::RowMajor<8, K>> mx(codes + Panel * 128);
    pto::global_tensor<E8, pto::RowMajor<8, K / 32>> ms(scales + Panel * 4);
    pto::global_tensor<F8, pto::RowMajor<128, 128>> mw(wa + Panel * 128 * 128 + col);
    pto::global_tensor<E8, pto::RowMajor<32, K / 32>> mws(sa + col * (K / 32) + Panel * 4);
    pto::TLOAD(x, mx);
    pto::TLOAD(xs, ms);
    pto::TLOAD(w, mw);
    pto::TLOAD(ws, mws);
    if constexpr (Panel == 0) pto::TMATMUL_MX(result, x, xs, w, ws);
    else {
        pto::TMATMUL_MX(panel, x, xs, w, ws);
        pto::TADD(result, panel, previous);
    }
    if constexpr ((Panel + 1) * 128 < K) wo_a_panel<K, Panel + 1>(codes, scales, wa, sa, col, result, rounded);
    else pto::TCVT<pto::LINX_RNE>(rounded, result);
}

template <unsigned K, unsigned N, unsigned Panel = 0, int Width = 32, int OutputPitch = Width>
inline void
mx_tile(F8 *a, E8 *as, F8 *b, E8 *bs, unsigned n, float *out, pto::CubeAccumulatorM32<float, 8, Width> &prev) {
    static_assert(K % 128 == 0 && N % Width == 0 && OutputPitch >= Width);
    pto::CubeTileM32<F8, 8, 128> x;
    pto::CubeTileM32<E8, 8, 4> xs;
    pto::CubeTileN8<F8, 128, Width> w;
    pto::CubeTileM32<E8, Width, 4> ws;
    pto::CubeAccumulatorM32<float, 8, Width> panel, result;
    pto::global_tensor<F8, pto::RowMajor<8, K>> mx(a + Panel * 128);
    pto::global_tensor<E8, pto::RowMajor<8, K / 32>> ms(as + Panel * 4);
    pto::global_tensor<F8, pto::RowMajor<128, N>> mw(b + Panel * 128 * N + n);
    pto::global_tensor<E8, pto::RowMajor<Width, K / 32>> mws(bs + n * (K / 32) + Panel * 4);
    pto::TLOAD(x, mx);
    pto::TLOAD(xs, ms);
    pto::TLOAD(w, mw);
    pto::TLOAD(ws, mws);
    if constexpr (Panel == 0) pto::TMATMUL_MX(result, x, xs, w, ws);
    else {
        pto::TMATMUL_MX(panel, x, xs, w, ws);
        pto::TADD(result, panel, prev);
    }
    if constexpr ((Panel + 1) * 128 < K) mx_tile<K, N, Panel + 1, Width, OutputPitch>(a, as, b, bs, n, out, result);
    else {
        pto::global_tensor<float, pto::RowMajor<8, OutputPitch>> target(out);
        pto::TSTORE(target, result);
    }
}
inline void project_wo_a(
    F8 *codes, E8 *scales, F8 *wa, E8 *sa, float *mid, __bf16 *mid_bf, F8 *q, uint8_t *s, unsigned rank, unsigned pe
) {
    if (rank >= 64) return;
    const unsigned col = 32 * pe;
    WideAcc unused;
    Rounded rounded;
    wo_a_panel<4096>(codes, scales, wa, sa, col, unused, rounded);
    quantize_tile(mid_bf, mid, s, q, pe, rounded);
}
inline void project_wo_b(F8 *q, E8 *s, F8 *wb, E8 *sb, float *partial, unsigned rank, unsigned pe) {
    if (rank >= 64) return;
    for (unsigned col = 1280 * pe; col < 1280 * (pe + 1); col += 32) {
        pto::CubeAccumulatorM32<float, 8, 32> acc;
        mx_tile<128, 5120, 0, 32, 5120>(q, s, wb, sb, col, partial + col, acc);
    }
}
inline void publish_wo_partial(float *partial, float *published, unsigned rank, unsigned pe) {
    // Each producer publishes only its own output columns, without adding a Block barrier.
    for (unsigned row = 0; row < 8; ++row)
        for (unsigned col = 1280 * pe; col < 1280 * (pe + 1); col += 32) {
            allreduce::inplace::Chunk value;
            allreduce::inplace::Memory source(partial + row * 5120 + col);
            allreduce::inplace::Memory target(published + rank * 40960 + row * 5120 + col);
            pto::TLOAD(value, source);
            pto::TSTORE(target, value);
        }
    pipe_sync();
}
inline void reduce_wo(
    const int64_t *args, const wse::Group &lane, float *partial, const float *published, float *reduced, float *scratch,
    unsigned rank, unsigned pe
) {
    allreduce::Fp32View<2, 5120, 5120> view{partial + 10240 * pe};
    allreduce::sum_inplace<2, 5120, 5120, 64>(args, lane, rank, view, published, reduced, 10240 * pe, scratch);
}
inline void replicate_wo(
    const int64_t *args, const wse::Group &lane, float *partial, __bf16 *complete, const float *reduced,
    __bf16 *published, unsigned rank, unsigned pe
) {
    allreduce::Fp32View<2, 5120, 5120> view{partial + 10240 * pe};
    allreduce::allgather_inplace<2, 5120, 5120, 64>(args, lane, rank, view, reduced, 10240 * pe);
    for (unsigned i = 10240 * pe; i < 10240 * (pe + 1); i += 1024) {
        pto::Tile<pto::Location::Vec, float, 32, 32, pto::BLayout::CubeM32, 32, 32> f;
        pto::Tile<pto::Location::Vec, __bf16, 32, 32, pto::BLayout::CubeM32, 32, 32> b;
        pto::global_tensor<float, pto::RowMajor<32, 32>> src(partial + i);
        pto::global_tensor<__bf16, pto::RowMajor<32, 32>> dst(complete + i);
        pto::global_tensor<__bf16, pto::RowMajor<32, 32>> pub(published + rank * 40960 + i);
        pto::TLOAD(f, src);
        pto::TCVT(b, f);
        pto::TSTORE(dst, b);
        pto::TSTORE(pub, b);
    }
    pipe_sync();
}
}  // namespace wo_projection
