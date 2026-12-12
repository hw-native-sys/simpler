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
namespace dsv41 {
using namespace pto;
using F8 = __fp8_e4m3;
using E8 = __fp8_e8m0;
using Acc = CubeAccumulatorM32<float, 8, 32>;

// A/scale are one PE's private [8,K] and [8,K/32] rows. The right operand
// is stored [K,N], with output-major scales [N,K/32]. Caller controls
// padding and which of the eight output rows are valid.
template <unsigned K, unsigned N, unsigned Panel = 0, int Width = 32, int OutputPitch = Width>
__attribute__((always_inline)) static inline void
mx_tile(F8 *a, E8 *as, F8 *b, E8 *bs, unsigned n, float *out, CubeAccumulatorM32<float, 8, Width> &prev) {
    static_assert(K % 128 == 0 && N % Width == 0 && (Width == 16 || Width == 32) && OutputPitch >= Width);
    CubeTileM32<F8, 8, 128> x;
    CubeTileM32<E8, 8, 4> xs;
    CubeTileN8<F8, 128, Width> w;
    CubeTileM32<E8, Width, 4> ws;
    CubeAccumulatorM32<float, 8, Width> result;
    global_tensor<F8, RowMajor<8, K>> mx(a + Panel * 128);
    global_tensor<E8, RowMajor<8, K / 32>> ms(as + Panel * 4);
    global_tensor<F8, RowMajor<128, N>> mw(b + Panel * 128 * N + n);
    global_tensor<E8, RowMajor<Width, K / 32>> mws(bs + n * (K / 32) + Panel * 4);
    TLOAD(x, mx);
    TLOAD(xs, ms);
    TLOAD(w, mw);
    TLOAD(ws, mws);
    if constexpr (Panel == 0) TMATMUL_MX(result, x, xs, w, ws);
    else TMATMUL_MX_ACC(result, prev, x, xs, w, ws, fixp::Options<FixpAttr::keep_acc()>{});
    if constexpr ((Panel + 1) * 128 < K) mx_tile<K, N, Panel + 1, Width, OutputPitch>(a, as, b, bs, n, out, result);
    else {
        global_tensor<float, RowMajor<8, OutputPitch>> target(out);
        TSTORE(target, result);
    }
}
}  // namespace dsv41
