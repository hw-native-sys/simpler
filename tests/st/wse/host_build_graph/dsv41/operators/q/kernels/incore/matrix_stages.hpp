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
#include <cstddef>
#include <cstdint>
#include <type_traits>
using namespace pto;
namespace dsv41_compressor_indexer {
// Adapted from basic_op/matmul/matmul_shared{,_lowp}.hpp. M/N loops
// stream tiles; K is unrolled to avoid unsupported accumulator PHIs.
// All matrices are B-major.
// GM strides count logical elements, including FP4 nibbles; C++ pointer
// offsets count byte carriers. Using K/2 as a FP4 row stride aliases rows.
// M is padded to 64; only the first eight projection rows are consumed.
template <
    class D, int Pack, bool MX, int M, int N, int K, int NK = 64, int KK = 128, class Out = float,
    bool QPrefixMax = false, int AStride = K, int BStride = K, int SAStride = K / 32, int SBStride = K / 32,
    class Epilogue = std::nullptr_t>
__attribute__((noinline)) void matrix(
    Out *out, D *a, D *b, __fp8_e8m0 *sa = nullptr, __fp8_e8m0 *sb = nullptr, float *group_max = nullptr,
    Epilogue epilogue = nullptr
) {
    static_assert(M % 64 == 0 && N % NK == 0 && K % KK == 0);
    static_assert(!QPrefixMax || (std::is_same_v<Out, float> && NK == 64 && N % 128 == 0));
    using A = SharedMatrixLeft<D, 64, KK>;
    using B = SharedMatrixRight<D, NK, KK>;
    using AS = SharedTile<A>;
    using BS = SharedTile<B>;
    static_assert(std::is_same_v<Out, float> || std::is_same_v<Out, __bf16>);
    using C = CubeAccumulatorM16<float, 16, NK>;
    using O = CubeAccumulatorM16<Out, 16, NK>;
    using SA = SharedMatrixLeft<__fp8_e8m0, 64, 32, 64, KK / 32>;
    using SB = SharedMatrixRight<__fp8_e8m0, NK, 32, NK, KK / 32>;
    using SAS = SharedTile<SA>;
    using SBS = SharedTile<SB>;
    constexpr auto opt = fixp::keep_acc();
    constexpr auto final_opt = [] {
        if constexpr (std::is_same_v<Out, __bf16>) return fixp::bf16();
        else return fixp::keep_acc();
    }();
    const int pe = get_thread_idx();
#pragma clang loop unroll(disable)
    for (int m = 0; m < M; m += 64) {
#pragma clang loop unroll(disable)
        for (int n = 0; n < N; n += NK) {
            C c;
            O result;
            using GMax = CubeAccumulatorM16<float, 16, NK / 32>;
            GMax maxima;
            // Only non-rotated channels [0,64) of each 128-wide Q head qualify.
            auto finish = [&](auto &at, auto &bt) __attribute__((always_inline)) {
                auto emit = [&](const auto &options) __attribute__((always_inline)) {
                    if constexpr (K == KK) TMATMUL(result, at, bt, options);
                    else TMATMUL_ACC(result, c, at, bt, options.acc_hint());
                };
                if constexpr (QPrefixMax) {
                    if (n % 128 == 0) {
                        emit(final_opt.template group_max<32>(maxima).max_abs());
                        global_tensor<float, RowMajor<16, N / 32>> gm(group_max + (m + pe * 16) * (N / 32) + n / 32);
                        TSTORE(gm, maxima);
                    } else emit(final_opt);
                } else emit(final_opt);
            };
#pragma clang loop unroll(full)
            for (int k = 0; k < K; k += KK) {
                AS at;
                BS bt;
                global_tensor<D, RowMajor<64, AStride>> ga(a + m * (AStride / Pack) + k / Pack);
                global_tensor<D, RowMajor<NK, BStride>> gb(b + n * (BStride / Pack) + k / Pack);
                TLOAD<1>(at, ga);
                TLOAD<1>(bt, gb);
                if constexpr (MX) {
                    SAS ast;
                    SBS bst;
                    global_tensor<__fp8_e8m0, RowMajor<64, SAStride>> gas(sa + m * SAStride + k / 32);
                    global_tensor<__fp8_e8m0, RowMajor<NK, SBStride>> gbs(sb + n * SBStride + k / 32);
                    TLOAD<1>(ast, gas);
                    TLOAD<1>(bst, gbs);
                    auto finish_mx = [&]() __attribute__((always_inline)) {
                        auto emit = [&](const auto &options) __attribute__((always_inline)) {
                            if constexpr (K == KK) TMATMUL_MX<3>(result, at, ast, bt, bst, options);
                            else TMATMUL_MX_ACC<3>(result, c, at, ast, bt, bst, options.acc_hint());
                        };
                        if constexpr (QPrefixMax) {
                            if (n % 128 == 0) {
                                emit(final_opt.template group_max<32>(maxima).max_abs());
                                global_tensor<float, RowMajor<16, N / 32>> gm(
                                    group_max + (m + pe * 16) * (N / 32) + n / 32
                                );
                                TSTORE(gm, maxima);
                            } else emit(final_opt);
                        } else emit(final_opt);
                    };
                    if constexpr (K == KK) finish_mx();
                    else if (k == 0) TMATMUL_MX<3>(c, at, ast, bt, bst, opt.raw_acc());
                    else if (k + KK == K) finish_mx();
                    else {
                        C next;
                        TMATMUL_MX_ACC<3>(next, c, at, ast, bt, bst, opt.raw_acc().acc_hint());
                        c = next;
                    }
                } else {
                    if constexpr (K == KK) finish(at, bt);
                    else if (k == 0) TMATMUL(c, at, bt, opt.raw_acc());
                    else if (k + KK == K) finish(at, bt);
                    else {
                        C next;
                        TMATMUL_ACC(next, c, at, bt, opt.raw_acc().acc_hint());
                        c = next;
                    }
                }
            }
            if constexpr (std::is_same_v<Epilogue, std::nullptr_t>) {
                global_tensor<Out, RowMajor<16, N>> gc(out + (m + pe * 16) * N + n);
                TSTORE(gc, result);
            } else epilogue(result, m + pe * 16, n);
        }
    }
}
}  // namespace dsv41_compressor_indexer
