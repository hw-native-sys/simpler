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
constexpr unsigned TILE_COUNT = 8;
constexpr unsigned L1_BYTES = 2 * (32 * 128 + 128 * 16) * sizeof(BF16);
constexpr unsigned LEFT_BYTES = 32 * 128 * sizeof(BF16);
constexpr unsigned RIGHT_BYTES = 128 * 16 * sizeof(BF16);
constexpr unsigned ACC_SLOT_BYTES = 32 * 16 * sizeof(float);
constexpr unsigned ACC_BYTES = 2 * ACC_SLOT_BYTES;
static_assert(PES * TILE_COUNT <= 256 && PES * (L1_BYTES + LEFT_BYTES + RIGHT_BYTES + ACC_BYTES) <= 2 * (1 << 20));
static_assert(L1_BYTES <= 512 * 1024 && LEFT_BYTES <= 64 * 1024 && RIGHT_BYTES <= 64 * 1024 && ACC_BYTES <= 256 * 1024);
using Acc = pto::TileAcc<float, 32, 16, 32, 1>;

inline void assign_acc(Acc &acc, unsigned slot) { pto::TASSIGN(acc, slot * ACC_SLOT_BYTES); }

template <unsigned Outputs>
inline void update(
    const std::array<const BF16 *, Outputs> &weights, const BF16 *x, unsigned column, unsigned leading, unsigned k,
    unsigned index, bool fresh, std::array<Acc, Outputs> &acc
) {
    using namespace pto;
    using B = bfloat16_t;
    static_assert(!std::is_same_v<B, _Float16>, "The WSE Qwen kernel requires native BF16 in PTO CPU simulation");
    using W = Tile<TileType::Mat, B, 32, 128, BLayout::ColMajor, 32, DYNAMIC, SLayout::RowMajor, 512>;
    using X = Tile<TileType::Mat, B, 128, 16, BLayout::ColMajor, DYNAMIC, 1, SLayout::RowMajor, 512>;
    using Left = TileLeft<B, 32, 128, 32, DYNAMIC>;
    using Right = TileRight<B, 128, 16, DYNAMIC, 1>;
    using WS = Shape<1, 1, 1, 32, DYNAMIC>;
    using XS = Shape<1, 1, 1, DYNAMIC, 1>;
    using WStride = Stride<1, 1, 1, DYNAMIC, 1>;
    using WSrc = GlobalTensor<B, WS, WStride>;
    using XSrc = GlobalTensor<B, XS, Stride<1, 1, 1, 1, 1>>;
    XSrc source_x(reinterpret_cast<B *>(const_cast<BF16 *>(x)), XS(k));
    W wm(k);
    X xm(k);
    Left left(k);
    Right right(k);
    const unsigned slot = index % 2;
    TASSIGN(wm, slot * 8192);
    TASSIGN(xm, 16384 + slot * 4096);
    TASSIGN(left, 0);
    TASSIGN(right, 0);
    TLOAD(xm, source_x);
    TMOV(right, xm);
    for (unsigned output = 0; output < Outputs; ++output) {
        const auto *w = weights[output] + column;
        WSrc source_w(reinterpret_cast<B *>(const_cast<BF16 *>(w)), WS(k), WStride(leading));
        TLOAD(wm, source_w);
        TMOV(left, wm);
        if (fresh) TMATMUL(acc[output], left, right);
        else TMATMUL_ACC(acc[output], acc[output], left, right);
    }
}

template <unsigned Outputs>
struct ProjectionGroup {
    std::array<const BF16 *, Outputs> weights;
    const BF16 *input;
    unsigned columns;
    const unsigned *boundaries;
    std::array<Acc, Outputs> acc;
    unsigned index{};

    ProjectionGroup(const std::array<const BF16 *, Outputs> &w, const BF16 *x, unsigned k, const unsigned *cuts) :
        weights(w),
        input(x),
        columns(k),
        boundaries(cuts) {
        static_assert(Outputs <= ACC_BYTES / ACC_SLOT_BYTES);
        for (unsigned slot = 0; slot < Outputs; ++slot)
            assign_acc(acc[slot], slot);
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
            for (unsigned offset = first_column; offset < last_column; offset += 128, ++index)
                update<Outputs>(
                    weights, input + offset, offset, columns, std::min(128u, last_column - offset), index,
                    offset == first_column, acc
                );
            for (unsigned output = 0; output < Outputs; ++output)
                for (unsigned n = 0; n < 32; ++n)
                    sums[output][n] += acc[output].GetElement(n, 0);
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
            for (unsigned n = 0; n < 32; ++n) {
                prior[n] = round(prior[n] + sum[n]);
                acc[0].SetElement(n, 0, prior[n]);
            }
        }
        pto::GlobalTensor<float, pto::Shape<1, 1, 1, 32, 1>, pto::Stride<32, 32, 32, 1, 1>> dst(result);
        pto::TSTORE(dst, acc[0]);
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
