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
#include "../../../../common/indices.h"
namespace hc_qa_math {
using namespace pto;
using BF = __bf16;
template <class T, int C>
using Vector = VecTileM16<T, 1, C>;
template <class T, int C>
using Memory = global_tensor<T, RowMajor<1, C>>;
using Scalar = VecTileM16<float, 1, 1>;
static float sqrt_value(float x, float *scratch) {
    *scratch = x;
    Memory<float, 1> mem(scratch);
    Scalar a, b;
    TLOAD(a, mem);
    TSQRT(b, a);
    TSTORE(mem, b);
    return *reinterpret_cast<volatile float *>(scratch);
}

// Keep the scalar control math on the device; use the model's vector EXP
// for the nonlinear parts of the 4x4 coefficient matrix.
static float exp_value(float x, float *scratch) {
    *scratch = x;
    Memory<float, 1> mem(scratch);
    Scalar a, b;
    TLOAD(a, mem);
    TEXP(b, a);
    TSTORE(mem, b);
    return *reinterpret_cast<volatile float *>(scratch);
}

template <int C>
static float sum(Vector<float, C> &v, float *scratch) {
    VecTileM16<float, 1, C, 1, 1> total;
    Memory<float, 1> mem(scratch);
    TROWSUM(total, v);
    TSTORE(mem, total);
    return *reinterpret_cast<volatile float *>(scratch);
}

template <int C>
static void mix_chunk(BF *x, unsigned width, const float *pre, BF *y, float *scratch, float &x2, float &y2) {
    Vector<BF, C> raw0, raw1, raw2, raw3, rounded;
    Vector<float, C> a, b, c, d, wa, wb, wc, wd, ab, abc, mixed, yr, ysq;
    Memory<BF, C> m0(x), m1(x + width), m2(x + 2 * width), m3(x + 3 * width), my(y);
    TLOAD(raw0, m0);
    TLOAD(raw1, m1);
    TLOAD(raw2, m2);
    TLOAD(raw3, m3);
    TCVT(a, raw0);
    TCVT(b, raw1);
    TCVT(c, raw2);
    TCVT(d, raw3);
    TMULS(wa, a, pre[0]);
    TMULS(wb, b, pre[1]);
    TMULS(wc, c, pre[2]);
    TMULS(wd, d, pre[3]);
    TADD(ab, wa, wb);
    TADD(abc, ab, wc);
    TADD(mixed, abc, wd);
    TCVT(rounded, mixed);
    TSTORE(my, rounded);
    TCVT(yr, rounded);
    TMUL(ysq, yr, yr);
    y2 += sum(ysq, scratch);
    Vector<float, C> aa, bb, cc, dd, s1, s2, s3;
    TMUL(aa, a, a);
    TMUL(bb, b, b);
    TMUL(cc, c, c);
    TMUL(dd, d, d);
    TADD(s1, aa, bb);
    TADD(s2, cc, dd);
    TADD(s3, s1, s2);
    x2 += sum(s3, scratch);
}

static void weight_stream(BF *source, float weight, Vector<float, 32> &result) {
    Memory<BF, 32> memory(source);
    Vector<BF, 32> raw;
    Vector<float, 32> value;
    TLOAD(raw, memory);
    TCVT(value, raw);
    TMULS(result, value, weight);
}
// Two consecutive tokens occupy one PE. Each 4x4 FP32 matrix uses 16 lanes of
// the same 128 B M32 tile. Indexed shuffles always keep the token bit (bit 4).
using MatrixPair = VecTileM32<float, 32, 1>;
using MatrixIndex = CubeTileM32<uint32_t, 32, 1>;

template <bool Maximum, unsigned Stride>
[[gnu::always_inline]] inline void reduce_four(MatrixPair &result, MatrixPair &values, MatrixIndex &first) {
    constexpr unsigned indexed_32 = 3u | (4u << 8);
    MatrixIndex index;
    MatrixPair a, b, c, d, ab, abc;
    TSHUF(a, values, first, indexed_32);
    TADDS(index, first, Stride);
    TSHUF(b, values, index, indexed_32);
    TADDS(index, first, 2 * Stride);
    TSHUF(c, values, index, indexed_32);
    TADDS(index, first, 3 * Stride);
    TSHUF(d, values, index, indexed_32);
    if constexpr (Maximum) {
        TMAX(ab, a, b);
        TMAX(abc, ab, c);
        TMAX(result, abc, d);
    } else {
        TADD(ab, a, b);
        TADD(abc, ab, c);
        TADD(result, abc, d);
    }
}

template <unsigned Count>
[[gnu::always_inline]] inline void coefficient_logits(
    VecTileM32<float, 32, 1, 2 * Count, 1> &logits, float *statistics, const float *scales, const float *bias,
    unsigned start
) {
    using V = VecTileM32<float, 32, 1, 2 * Count, 1>;
    using I = CubeTileM32<uint32_t, 32, 1, 2 * Count, 1>;
    I lane, token, stat_row, column, local_byte, source_byte;
    dsv41::indices::row_indices(lane);
    TSHRS(token, lane, Count == 16 ? 4 : 3);
    TMULS(stat_row, token, uint32_t(32 * sizeof(float)));
    TANDS(column, lane, uint32_t(Count - 1));
    TMULS(local_byte, column, uint32_t(sizeof(float)));
    TADD(source_byte, stat_row, local_byte);
    V x2, scale_mean, epsilon, stabilized, root, inverse, one, values, normalized, scale, biases;
    global_tensor<float, RowMajor<64, 1>> sum_mem(statistics + 24), data_mem(statistics + start);
    global_tensor<float, RowMajor<Count, 1>> bias_mem(bias + start);
    MGATHER(x2, sum_mem, stat_row);
    MGATHER(values, data_mem, source_byte);
    MGATHER(biases, bias_mem, local_byte);
    // The scalar ABI contracts both scale-adds to FMADD.FS.
    TEXPANDS(scale_mean, 1.f / 20480.f);
    TEXPANDS(epsilon, 1e-20f);
    TFMA(stabilized, x2, scale_mean, epsilon);
    TSQRT(root, stabilized);
    TEXPANDS(one, 1.f);
    TDIV(inverse, one, root);
    TMUL(normalized, values, inverse);
    if constexpr (Count == 16) {
        TEXPANDS(scale, scales[2]);
    } else {
        I group, scale_byte;
        TSHRS(group, column, 2);
        TMULS(scale_byte, group, uint32_t(sizeof(float)));
        global_tensor<float, RowMajor<2, 1>> scale_mem(scales);
        MGATHER(scale, scale_mem, scale_byte);
    }
    TFMA(logits, normalized, scale, biases);
}

template <unsigned Count>
[[gnu::always_inline]] inline void
store_coefficients(float *output, unsigned start, VecTileM32<float, 32, 1, 2 * Count, 1> &values) {
    using I = CubeTileM32<uint32_t, 32, 1, 2 * Count, 1>;
    I lane, token, column, row_byte, column_byte, offsets;
    dsv41::indices::row_indices(lane);
    TSHRS(token, lane, Count == 16 ? 4 : 3);
    TANDS(column, lane, uint32_t(Count - 1));
    TMULS(row_byte, token, uint32_t(24 * sizeof(float)));
    TMULS(column_byte, column, uint32_t(sizeof(float)));
    TADD(offsets, row_byte, column_byte);
    global_tensor<float, RowMajor<48, 1>> dest(output + start);
    MSCATTER(dest, values, offsets);
}

inline void finish_coefficients(float *statistics, const float *scales, const float *bias, float *output) {
    // Two sets of eight sigmoid coefficients, with group-specific numerator and epsilon.
    using V = VecTileM32<float, 32, 1, 16, 1>;
    using I = CubeTileM32<uint32_t, 32, 1, 16, 1>;
    V logits, negated, exponent, denominator, numerator, epsilon, factor, result;
    coefficient_logits<8>(logits, statistics, scales, bias, 0);
    TMULS(negated, logits, -1.f);
    TEXP(exponent, negated);
    TADDS(denominator, exponent, 1.f);
    I lane, bank;
    dsv41::indices::row_indices(lane);
    I bank_index;
    TSHRS(bank, lane, 2);
    TANDS(bank_index, bank, uint32_t{1});
    V group, one, first;
    TCVT(group, bank_index);
    TADDS(numerator, group, 1.f);
    TEXPANDS(one, 1.f);
    TSUB(first, one, group);
    TMULS(epsilon, first, 1e-6f);
    TDIV(factor, numerator, denominator);
    TADD(result, factor, epsilon);
    store_coefficients<8>(output, 0, result);

    MatrixPair input, peak, centered, exponential, sum, normalized, matrix;
    coefficient_logits<16>(input, statistics, scales, bias, 8);
    MatrixIndex indices, row_base, column_base;
    dsv41::indices::row_indices(indices);
    TANDS(row_base, indices, uint32_t{0x1c});
    TANDS(column_base, indices, uint32_t{0x13});
    reduce_four<true, 1>(peak, input, row_base);
    TSUB(centered, input, peak);
    TEXP(exponential, centered);
    reduce_four<false, 1>(sum, exponential, row_base);
    TDIV(normalized, exponential, sum);
    TADDS(matrix, normalized, 1e-6f);
    for (unsigned step = 0; step < 20; ++step) {
        MatrixPair denom, shifted;
        if (step) {
            reduce_four<false, 1>(denom, matrix, row_base);
            TADDS(shifted, denom, 1e-6f);
            TDIV(matrix, matrix, shifted);
        }
        reduce_four<false, 4>(denom, matrix, column_base);
        TADDS(shifted, denom, 1e-6f);
        TDIV(matrix, matrix, shifted);
    }
    store_coefficients<16>(output, 8, matrix);
}

}  // namespace hc_qa_math
