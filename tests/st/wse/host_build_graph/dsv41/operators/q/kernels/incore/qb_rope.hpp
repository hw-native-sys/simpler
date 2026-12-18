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
#include "../../../../common/indices.h"
#pragma once
#include <pto/pto-inst.hpp>
#include <cstdint>

// Four-PE Q_b projection + adjacent-pair RoPE, callable without WSE Runtime.
//
// Eight activation rows and 64 B-major weight rows, each with a scale per 32 codes.
// M64/N64/K128 describes the physical tile. Only the first eight M rows are live.
//
// Eight valid activation rows occupy the first M16 lane. Output offsets
// name final 128-byte half-head spans, or UINT32_MAX for unrequested rows.
// The second half of a head rotates adjacent pairs with FP32 coefficients.
// The supported production instantiations remain K=128 and K=1280.
namespace dsv41_q_path {
using namespace pto;

// Keep the Cube token ownership. Prefix tasks convert/store a bounded batch;
// non-prefix row tasks first select their rows with the dedicated M16 shuffle.
// Both branches round FP32 to BF16 exactly once, immediately before final store.
template <class F>
inline __attribute__((always_inline)) void store_q_rope(F &values, uint8_t *out, const uint32_t *offsets) {
    using Source = VecTileM16<float, 16, 64, DYNAMIC, 64>;
#ifdef DSV41_C2_FUSED_Q
    constexpr unsigned half_bytes = 64 * sizeof(float);
#else
    constexpr unsigned half_bytes = 64 * sizeof(__bf16);
    using Output = VecTileM16<__bf16, 16, 64, DYNAMIC, 64>;
#endif
    for (int begin = 0; begin < 8;) {
        if (offsets[begin] == UINT32_MAX) {
            ++begin;
            continue;
        }
        int end = begin + 1;
        while (end < 8 && offsets[end] == offsets[begin] + half_bytes * (end - begin))
            ++end;
        const int count = end - begin;
        Source bounded(count);
        VecTileM16<float, 16, 64> selected;
        if (!begin) bounded.data() = values.data();
        else {
            CubeTileM16<uint32_t, 16, 64> controls;
            dsv41::indices::row_indices(controls);
            TADDS(controls, controls, uint32_t(begin));
            TSHUF(selected, values, controls, 3ull | (3ull << 8));
            bounded.data() = selected.data();
        }
#ifdef DSV41_C2_FUSED_Q
        global_tensor<float, RowMajor<16, 64>> go(reinterpret_cast<float *>(out + offsets[begin]));
        TSTORE(go, bounded);
#else
        Output rounded(count);
        TCVT(rounded, bounded);
        global_tensor<__bf16, RowMajor<16, 64>> go(reinterpret_cast<__bf16 *>(out + offsets[begin]));
        TSTORE(go, rounded);
#endif
        begin = end;
    }
}
// M16 stores two FP32 columns per CELL row. Permuting its eight bytes swaps
// an even/odd pair without rounding or moving the result through SRAM.
inline __attribute__((always_inline)) void rope_q_tile(
    CubeAccumulatorM16<float, 16, 64> &x, uint8_t *out, const float *sine, const float *cosine, const uint32_t *offsets,
    int channel
) {
    if (get_thread_idx() != 0) return;
    using F = VecTileM16<float, 16, 64>;
    if (channel % 128 == 0) {
        store_q_rope(x, out, offsets);
    } else {
        using I = CubeTileM16<uint16_t, 16, 256>;
        using Bytes = VecTileM16<uint8_t, 16, 256>;
        I pattern;
        TCI(pattern, uint16_t(0));
        TANDS(pattern, pattern, uint16_t(7));
        TXORS(pattern, pattern, uint16_t(4));
        Bytes indices;
        TCVT(indices, pattern);
        F swapped, s, co, base, cross, minus, plus;
        TPERMUTE(swapped, x, x, indices);
        global_tensor<float, RowMajor<16, 64>> gs(const_cast<float *>(sine)), gc(const_cast<float *>(cosine));
        TLOAD(s, gs);
        TLOAD(co, gc);
        TMUL(base, x, co);
        TMUL(cross, swapped, s);
        TSUB(minus, base, cross);
        TADD(plus, cross, base);
        using U = CubeTileM16<uint32_t, 16, 64>;
        U odd;
        TCI(odd, uint32_t(0));
        TANDS(odd, odd, 1u);
        F parity;
        PredicateTile<F> predicate;
        TCVT(parity, odd);
        TCMPS<CmpMode::NE>(predicate, parity, 0.f);
        // Preserve separate FP32 multiply/add boundaries; only then round to BF16.
        TSEL(minus, predicate, plus, minus);
        store_q_rope(minus, out, offsets);
    }
}
// Production Q_b path uses MXFP8 [8,K] @ weights.T [K,64].
// Each PE owns a 16-row lane. Accumulation stays FP32 until the RoPE store.
// K is statically unrolled because the backend cannot carry accumulator PHIs.
template <int K>
__attribute__((noinline)) void project_qb_rope(
    uint8_t *out, __fp8_e4m3 *input, __fp8_e4m3 *weights, __fp8_e8m0 *input_scales, __fp8_e8m0 *weight_scales,
    const float *sine, const float *cosine, const uint32_t *offsets, int channel
) {
    static_assert(K % 128 == 0);
    using Input = SharedMatrixLeft<__fp8_e4m3, 64, 128, 8, 128>;
    using Weight = SharedMatrixRight<__fp8_e4m3, 64, 128>;
    using InputScale = SharedMatrixLeft<__fp8_e8m0, 64, 32, 8, 4>;
    using WeightScale = SharedMatrixRight<__fp8_e8m0, 64, 32, 64, 4>;
    using Accumulator = CubeAccumulatorM16<float, 16, 64>;
    Accumulator accumulator, result;
    constexpr auto options = fixp::keep_acc();

#pragma clang loop unroll(full)
    for (int k = 0; k < K; k += 128) {
        SharedTile<Input> input_tile;
        SharedTile<Weight> weight_tile;
        SharedTile<InputScale> input_scale_tile;
        SharedTile<WeightScale> weight_scale_tile;
        global_tensor<__fp8_e4m3, RowMajor<8, K>> input_view(input + k);
        global_tensor<__fp8_e4m3, RowMajor<64, K>> weight_view(weights + k);
        global_tensor<__fp8_e8m0, RowMajor<8, K / 32>> input_scale_view(input_scales + k / 32);
        global_tensor<__fp8_e8m0, RowMajor<64, K / 32>> weight_scale_view(weight_scales + k / 32);
        TLOAD<1>(input_tile, input_view);
        TLOAD<1>(weight_tile, weight_view);
        TLOAD<1>(input_scale_tile, input_scale_view);
        TLOAD<1>(weight_scale_tile, weight_scale_view);

        if constexpr (K == 128) {
            TMATMUL_MX<3>(result, input_tile, input_scale_tile, weight_tile, weight_scale_tile, options);
        } else if (k == 0) {
            TMATMUL_MX<3>(accumulator, input_tile, input_scale_tile, weight_tile, weight_scale_tile, options.raw_acc());
        } else if (k + 128 == K) {
            TMATMUL_MX_ACC<3>(
                result, accumulator, input_tile, input_scale_tile, weight_tile, weight_scale_tile, options.acc_hint()
            );
        } else {
            Accumulator next;
            TMATMUL_MX_ACC<3>(
                next, accumulator, input_tile, input_scale_tile, weight_tile, weight_scale_tile,
                options.raw_acc().acc_hint()
            );
            accumulator = next;
        }
    }

#ifdef DSV41_C2_FUSED_Q
    if (get_thread_idx() == 0) store_q_rope(result, out, offsets);
#else
    rope_q_tile(result, out, sine, cosine, offsets, channel);
#endif
}

}  // namespace dsv41_q_path
