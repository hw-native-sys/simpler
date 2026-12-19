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

#include <utility>
#include <wse/group.h>
#include "tensor.h"
#include "intrinsic.h"
#include "../../../../common/indices.h"
#include "../../../window_qkv/kernels/orchestration/layout.h"

#include "../../../../common/mx_tile.h"

namespace {

using namespace pto;
using dsv41::Acc;
using dsv41::E8;
using dsv41::F8;
using BF = __bf16;

constexpr unsigned TokenRows = 8;
constexpr unsigned HeadCols = 512;
constexpr unsigned TileCols = 32;
constexpr unsigned PanelK = 128;
constexpr unsigned RotaryCols = 64;
constexpr unsigned PairsPerTile = TileCols / 2;
constexpr unsigned ColsPerPe = HeadCols / 4;
static_assert(ColsPerPe % TileCols == 0);
static_assert(RotaryCols % TileCols == 0 && RotaryCols <= ColsPerPe);

template <class T, int R, int C>
using Global = global_tensor<T, RowMajor<R, C>>;
using RoundedProjection = CubeAccumulatorM32<BF, TokenRows, TileCols>;

struct MxProjectionArgs {
    F8 *codes;
    E8 *scales;
    F8 *weight;
    E8 *weight_scale;
};
struct QProjectionArgs {
    MxProjectionArgs mx;
    float *rotation;
    BF *query;
};
// PE3 rotates each BF16 tail tile before its first store to SRAM.
__attribute__((always_inline)) inline void
rope_q(const QProjectionArgs &a, unsigned column, RoundedProjection &rounded) {
    using PairWords = VecTileM32<uint32_t, TokenRows, PairsPerTile>;
    using Fp32Pairs = VecTileM32<float, TokenRows, PairsPerTile>;
    using Bf16Pairs = VecTileM32<BF, TokenRows, PairsPerTile>;
    using Indices = CubeTileM32<uint32_t, TokenRows, PairsPerTile>;

    // Each pair holds two floats. MGATHER addresses are byte offsets.
    Indices rows, pairs, row_offsets, pair_offsets, offsets;
    dsv41::indices::row_indices(rows);
    TCI(pairs, uint32_t{0});
    TMULS(row_offsets, rows, RotaryCols * sizeof(float));
    TMULS(pair_offsets, pairs, 2 * sizeof(float));
    TADD(offsets, row_offsets, pair_offsets);

    const unsigned first = column - (HeadCols - RotaryCols);
    const float *coeff = a.rotation + first;
    Global<float, TokenRows, RotaryCols> cos_mem(coeff), sin_mem(coeff + 1);
    Fp32Pairs cosine, sine;
    MGATHER(cosine, cos_mem, offsets);
    MGATHER(sine, sin_mem, offsets);

    // A word holds two adjacent BF16 codes. Expand each to its FP32 bit pattern.
    auto packed = reinterpret_tile<uint16_t>(rounded);
    PairWords even_bits, odd_bits, even_fp32, odd_fp32;
    TUNPACK(even_bits, packed, 0x0200);
    TUNPACK(odd_bits, packed, 0x0202);
    TSHLS(even_fp32, even_bits, 16);
    TSHLS(odd_fp32, odd_bits, 16);
    auto x = reinterpret_tile<float>(even_fp32);
    auto y = reinterpret_tile<float>(odd_fp32);

    Fp32Pairs direct, cross, even, odd;
    TMUL(direct, x, cosine);
    TMUL(cross, y, sine);
    TSUB(even, direct, cross);
    TMUL(cross, x, sine);
    TMUL(direct, y, cosine);
    TADD(odd, cross, direct);

    // Round both components and interleave their BF16 codes for the output store.
    Bf16Pairs even_bf16, odd_bf16;
    TCVT<LINX_RNE>(even_bf16, even);
    TCVT<LINX_RNE>(odd_bf16, odd);
    TCVT(even, even_bf16);
    TCVT(odd, odd_bf16);
    auto even_words = reinterpret_tile<uint32_t>(even);
    auto odd_words = reinterpret_tile<uint32_t>(odd);
    TUNPACK(even_bits, even_words, 0x0202);
    TUNPACK(odd_bits, odd_words, 0x0202);
    VecTileM32<uint16_t, TokenRows, TileCols> interleaved;
    TPACK(interleaved, even_bits, odd_bits, 0x0202);
    Global<uint16_t, TokenRows, HeadCols> output(reinterpret_cast<uint16_t *>(a.query) + column);
    TSTORE(output, interleaved);
}

using Activation = CubeTileM32<F8, TokenRows, PanelK>;
using ActivationScale = CubeTileM32<E8, TokenRows, PanelK / 32>;

template <unsigned K, unsigned Panel>
__attribute__((always_inline)) inline void
load_activation(const MxProjectionArgs &mx, Activation &input, ActivationScale &input_scale) {
    constexpr unsigned k = Panel * PanelK;
    Global<F8, TokenRows, K> x(mx.codes + k);
    Global<E8, TokenRows, K / 32> xs(mx.scales + k / 32);
    TLOAD(input, x);
    TLOAD(input_scale, xs);
}

template <unsigned K, unsigned Panel, bool Accumulate = true>
__attribute__((always_inline)) inline void project_column(
    const MxProjectionArgs &mx, unsigned column, Activation &input, ActivationScale &input_scale, Acc &output
) {
    constexpr unsigned k = Panel * PanelK;
    CubeTileN8<F8, PanelK, TileCols> weight;
    CubeTileM32<E8, TileCols, PanelK / 32> weight_scale;
    Global<F8, PanelK, HeadCols> w(mx.weight + k * HeadCols + column);
    Global<E8, TileCols, K / 32> ws(mx.weight_scale + column * (K / 32) + k / 32);
    TLOAD(weight, w);
    TLOAD(weight_scale, ws);

    if constexpr (Panel == 0 || !Accumulate) {
        TMATMUL_MX(output, input, input_scale, weight, weight_scale);
    } else {
        Acc previous = output;
        TMATMUL_MX(output, input, input_scale, weight, weight_scale);
        TADD(output, output, previous);
    }
}

__attribute__((always_inline)) inline void store_query(const QProjectionArgs &a, unsigned column, Acc &result) {
    RoundedProjection rounded;
    TCVT<LINX_RNE>(rounded, result);
    if (column >= HeadCols - RotaryCols) {
        rope_q(a, column, rounded);
    } else {
        Global<BF, TokenRows, HeadCols> output(a.query + column);
        TSTORE(output, rounded);
    }
}

struct QueryAccumulator {
    Acc sum;
    Acc correction;
};

template <unsigned K, unsigned Panel>
__attribute__((always_inline)) inline void accumulate_query_panel(
    const MxProjectionArgs &mx, unsigned column, Activation &input, ActivationScale &input_scale,
    QueryAccumulator &output
) {
    if constexpr (Panel == 0) {
        project_column<K, Panel>(mx, column, input, input_scale, output.sum);
        TEXPANDS(output.correction, 0.0f);
    } else {
        // TwoSum recovers the low bits discarded at each K128 panel boundary.
        Acc panel, sum, panel_hi, sum_hi, sum_lo, panel_lo, error;
        project_column<K, Panel, false>(mx, column, input, input_scale, panel);
        TADD(sum, output.sum, panel);
        TSUB(panel_hi, sum, output.sum);
        TSUB(sum_hi, sum, panel_hi);
        TSUB(sum_lo, output.sum, sum_hi);
        TSUB(panel_lo, panel, panel_hi);
        TADD(error, sum_lo, panel_lo);
        TADD(output.correction, output.correction, error);
        if constexpr ((Panel + 1) * PanelK < K) {
            // The next TwoSum starts with the rounded high part.
            output.sum = sum;
        } else {
            TADD(output.sum, sum, output.correction);
        }
    }
}

__attribute__((always_inline)) inline Acc &query_sum(QueryAccumulator &output) { return output.sum; }

template <unsigned K, unsigned Panel>
__attribute__((always_inline)) inline void accumulate_query_panel(
    const MxProjectionArgs &mx, unsigned column, Activation &input, ActivationScale &input_scale, Acc &output
) {
    project_column<K, Panel>(mx, column, input, input_scale, output);
}

__attribute__((always_inline)) inline Acc &query_sum(Acc &output) { return output; }

// Share each activation panel across this PE's output accumulators.
template <unsigned Panel, unsigned... Columns, class... Accumulators>
__attribute__((always_inline)) inline void project_query_panels(
    const QProjectionArgs &a, unsigned first, std::integer_sequence<unsigned, Columns...> columns,
    Accumulators &...accumulators
) {
    constexpr unsigned K = 1280;
    Activation input;
    ActivationScale input_scale;
    load_activation<K, Panel>(a.mx, input, input_scale);
    (accumulate_query_panel<K, Panel>(a.mx, first + Columns * TileCols, input, input_scale, accumulators), ...);
    if constexpr ((Panel + 1) * PanelK < K) {
        project_query_panels<Panel + 1>(a, first, columns, accumulators...);
    } else {
        (store_query(a, first + Columns * TileCols, query_sum(accumulators)), ...);
    }
}

template <class Accumulator>
__attribute__((noinline)) void project_query(unsigned pe, const QProjectionArgs &a) {
    static_assert(ColsPerPe == 4 * TileCols);
    Accumulator a0, a1, a2, a3;
    project_query_panels<0>(a, pe * ColsPerPe, std::integer_sequence<unsigned, 0, 1, 2, 3>{}, a0, a1, a2, a3);
}

uint8_t *bytes(int64_t value) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(value);
    return reinterpret_cast<uint8_t *>(tensor.buffer.addr) + tensor.start_offset;
}

template <bool Compensated>
void project_window_q(int64_t *args) {
    auto *local = bytes(args[0]);
    QProjectionArgs a{
        {reinterpret_cast<F8 *>(local + layout::QR_INPUT), reinterpret_cast<E8 *>(local + layout::QR_SCALES),
         reinterpret_cast<F8 *>(local + layout::WQ), reinterpret_cast<E8 *>(local + layout::SQ)},
        reinterpret_cast<float *>(local + layout::ROTATION),
        reinterpret_cast<BF *>(local + layout::QUERY)
    };
    const unsigned pe = get_pe_id();
    if constexpr (Compensated) project_query<QueryAccumulator>(pe, a);
    else project_query<Acc>(pe, a);
}
}  // namespace
