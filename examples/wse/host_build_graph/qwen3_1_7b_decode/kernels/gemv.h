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
#include "layout.h"
#include <pto/pto-inst.hpp>
#include <algorithm>
#include <array>
#include <cstring>
namespace qwen::gemv {
using WeightTile = pto::CubeTileM32<__bf16, 32, 128, 32, pto::DYNAMIC>;
using InputTile = pto::CubeTileN8<__bf16, 128, 1, pto::DYNAMIC, 1>;
using Acc = pto::CubeAccumulatorM32<float, 32, 1>;
using InputView = pto::global_tensor<const __bf16, pto::RowMajor<pto::DYNAMIC, pto::DYNAMIC>>;
using OutputView = pto::global_tensor<float, pto::RowMajor<32, 1>>;

// Paired projections keep two accumulators and use one distinct source for TMATMUL_ACC.
constexpr unsigned ACC_SLOTS = 3;
constexpr unsigned TILE_COUNT = 2 + ACC_SLOTS;
constexpr unsigned TILE_BYTES = WeightTile::StorageBytes + InputTile::StorageBytes + ACC_SLOTS * Acc::StorageBytes;
static_assert(PES * TILE_COUNT <= 256 && PES * TILE_BYTES <= 2 * (1 << 20));

template <unsigned Outputs>
inline void update(
    const std::array<const BF16 *, Outputs> &weights, const BF16 *x, unsigned column, unsigned leading, unsigned k,
    bool fresh, std::array<Acc, Outputs> &acc
) {
    InputTile input(k);
    WeightTile weight(k);
    InputView source_x(reinterpret_cast<const __bf16 *>(x), k, 1, 1);
    pto::TLOAD(input, source_x);
    for (unsigned output = 0; output < Outputs; ++output) {
        InputView source_w(reinterpret_cast<const __bf16 *>(weights[output] + column), 32, k, leading);
        pto::TLOAD(weight, source_w);
        if (fresh) {
            pto::TMATMUL(acc[output], weight, input);
        } else {
            auto previous = acc[output];
            pto::TMATMUL_ACC(acc[output], previous, weight, input);
        }
    }
}

template <unsigned Outputs>
struct ProjectionGroup {
    std::array<const BF16 *, Outputs> weights;
    const BF16 *input;
    unsigned columns;
    const unsigned *boundaries;
    std::array<Acc, Outputs> acc;

    ProjectionGroup(const std::array<const BF16 *, Outputs> &w, const BF16 *x, unsigned k, const unsigned *cuts) :
        weights(w),
        input(x),
        columns(k),
        boundaries(cuts) {
        static_assert(Outputs == 1 || Outputs == 2);
    }

    ProjectionGroup(const BF16 *w, const BF16 *x, unsigned k, const unsigned *cuts) :
        ProjectionGroup(std::array<const BF16 *, Outputs>{w}, x, k, cuts) {
        static_assert(Outputs == 1);
    }

    // Each output accumulates its K shards in the same order and keeps its own FP32 sum.
    void accumulate(unsigned begin, unsigned end, unsigned &next_boundary, const std::array<float *, Outputs> &sums) {
        while (boundaries && boundaries[next_boundary] <= begin)
            ++next_boundary;
        for (unsigned first_column = begin; first_column < end;) {
            const unsigned last_column = boundaries ? std::min(end, boundaries[next_boundary]) : end;
            for (unsigned offset = first_column; offset < last_column; offset += 128)
                update<Outputs>(
                    weights, input + offset, offset, columns, std::min(128u, last_column - offset),
                    offset == first_column, acc
                );
            for (unsigned output = 0; output < Outputs; ++output) {
                float values[32];
                OutputView destination(values);
                pto::TSTORE(destination, acc[output]);
                for (unsigned n = 0; n < 32; ++n)
                    sums[output][n] += values[n];
            }
            if (boundaries && last_column == boundaries[next_boundary]) ++next_boundary;
            first_column = last_column;
        }
    }

    void accumulate(unsigned begin, unsigned end, unsigned &next_boundary, float *sum) {
        static_assert(Outputs == 1);
        accumulate(begin, end, next_boundary, std::array<float *, Outputs>{sum});
    }

    template <typename Round>
    void finish(unsigned step, Round round, float *result, const float *prepared = nullptr, unsigned prepared_col = 0) {
        unsigned next_boundary = 1;
        float prior[32]{};
        for (unsigned begin = 0; begin < columns; begin += step) {
            float sum[32]{};
            if (prepared && begin == prepared_col) std::copy_n(prepared, 32, sum);
            else accumulate(begin, std::min(columns, begin + step), next_boundary, sum);
            for (unsigned n = 0; n < 32; ++n)
                prior[n] = round(prior[n] + sum[n]);
        }
        OutputView rounded(prior), destination(result);
        pto::TLOAD(acc[0], rounded);
        pto::TSTORE(destination, acc[0]);
    }
};

using Projection = ProjectionGroup<1>;
using PairedProjection = ProjectionGroup<2>;

template <typename Round>
inline void project(
    const BF16 *weights, const BF16 *x, unsigned k, unsigned first, float *result, unsigned step, Round round,
    const float *prepared = nullptr, unsigned prepared_col = 0
) {
    Projection(weights + first * k, x, k, nullptr).finish(step, round, result, prepared, prepared_col);
}
}  // namespace qwen::gemv
