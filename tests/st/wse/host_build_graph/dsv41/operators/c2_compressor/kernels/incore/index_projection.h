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

#ifndef DSV41_LAYER_RMS_NORM_EPS
#define DSV41_LAYER_RMS_NORM_EPS 1e-6f
#endif
#include <pto/pto-inst.hpp>
#include "../../../../common/shared_relay.h"

namespace c2 {
using namespace pto;
using BF = __bf16;
inline constexpr unsigned Rows = 8;
inline constexpr unsigned PooledRows = Rows / 2;
inline constexpr unsigned Channels = 512;
inline constexpr unsigned ShardK = 64;
inline constexpr unsigned Pes = 4;
inline constexpr unsigned ColsPerPe = Channels / Pes;
inline constexpr unsigned CubeCols = 16;
inline constexpr unsigned ChunkCols = 32;
inline constexpr unsigned ChunksPerRow = ColsPerPe / ChunkCols;
static_assert(ColsPerPe == 2 * ShardK);

using ProjectionInput = CubeTileM32<BF, Rows, ShardK>;
template <class T>
using Shard = VecTileM16<T, 1, ShardK>;
template <class T>
using Memory = global_tensor<T, RowMajor<1, ShardK>>;
using Scalar = VecTileM16<float, 1, 1>;

__attribute__((always_inline)) inline void project_tile(ProjectionInput &lhs, BF *weight, float *output) {
    CubeTileN8<BF, ShardK, CubeCols> rhs;
    CubeAccumulatorM32<float, Rows, CubeCols> acc;
    global_tensor<BF, RowMajor<ShardK, Channels>> weights(weight);
    global_tensor<float, RowMajor<Rows, Channels>> dest(output);
    TLOAD(rhs, weights);
    TMATMUL(acc, lhs, rhs);
    TSTORE(dest, acc);
}

// Each PE keeps a contiguous N128 across projection, reduction and pooling.
template <unsigned Col = 0>
__attribute__((always_inline)) inline void project_next(ProjectionInput &lhs, BF *wk, BF *wg, float *k, float *g) {
    project_tile(lhs, wk + Col, k + Col);
    project_tile(lhs, wg + Col, g + Col);
    if constexpr (Col + CubeCols < ColsPerPe) project_next<Col + CubeCols>(lhs, wk, wg, k, g);
}

__attribute__((noinline)) inline void project_shard(BF *x, BF *wk, BF *wg, float *k, float *g) {
    ProjectionInput lhs;
    global_tensor<BF, RowMajor<Rows, ShardK>> input(x);
    // One SRAM read for all four column owners. Keep the M8 local matmul layout.
    SharedTile<SharedMatrixLeft<BF, Rows, ShardK>> shared;
    TLOAD<1>(shared, input);
    TMOV(lhs, shared);
    project_next(lhs, wk, wg, k, g);
}

__attribute__((always_inline)) inline void pool_pair(float *k0, float *g0, float *k1, float *g1, Shard<BF> &out) {
    Shard<float> left_k, right_k, left_g, right_g, peak, dl, dr, l, r;
    Shard<float> lk, rk, numerator, denominator, result;
    Memory<float> left_key(k0), right_key(k1), left_gate(g0), right_gate(g1);
    TLOAD(left_g, left_gate);
    TLOAD(right_g, right_gate);
    TMAX(peak, left_g, right_g);
    TSUB(dl, left_g, peak);
    TSUB(dr, right_g, peak);
    TEXP(l, dl);
    TEXP(r, dr);
    TLOAD(left_k, left_key);
    TLOAD(right_k, right_key);
    TMUL(lk, l, left_k);
    TMUL(rk, r, right_k);
    TADD(numerator, lk, rk);
    TADD(denominator, l, r);
    TDIV(result, numerator, denominator);
    TCVT<LINX_RNE>(out, result);
}

__attribute__((always_inline)) inline void square_sum(Shard<float> &values, Scalar &sum) {
    Shard<float> squared;
    VecTileM16<float, 1, ShardK, 1, 1> reduced;
    TMUL(squared, values, values);
    TROWSUM(reduced, squared);
    TROWEXPAND(sum, reduced);
}

__attribute__((always_inline)) inline void
scale_and_store(Shard<float> &values, float *gamma, Scalar &inverse, BF *output) {
    Shard<float> weights, scaled, weighted;
    Shard<BF> rounded;
    Memory<float> scale(gamma);
    Memory<BF> dest(output);
    TLOAD(weights, scale);
    TROWEXPANDMUL(scaled, values, inverse);
    TMUL(weighted, scaled, weights);
    TCVT<LINX_RNE>(rounded, weighted);
    TSTORE(dest, rounded);
}

// Keep both pool tiles live through RMSNorm and the K64 stores.
__attribute__((always_inline)) inline void
normalize_and_store(Shard<BF> &left_pool, Shard<BF> &right_pool, float *gamma, BF *output) {
    Shard<float> first, second;
    TCVT(first, left_pool);
    TCVT(second, right_pool);
    Scalar first_sum, second_sum, local, sum, mean, stabilized, root, inverse;
    square_sum(first, first_sum);
    square_sum(second, second_sum);
    TADD(local, first_sum, second_sum);
    dsv41::sum_core4_ordered(sum, local);
    TMULS(mean, sum, 1.f / Channels);
    TADDS(stabilized, mean, DSV41_LAYER_RMS_NORM_EPS);
    TSQRT(root, stabilized);
    TRECIP(inverse, root);

    scale_and_store(first, gamma, inverse, output);
    scale_and_store(second, gamma + ShardK, inverse, output + ShardK);
}
}  // namespace c2
