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
#include <wse/dma.h>
#include <wse/group.h>
#include <wse/pipe_sync.h>

namespace allreduce {
template <unsigned Rows, unsigned Cols, unsigned Stride>
struct Fp32View {
    static_assert(Rows && Cols && Cols % 32 == 0 && Stride >= Cols);
    float *data;
};
namespace inplace {
using Chunk = pto::Tile<pto::Location::Vec, float, 1, 32>;
using Memory = pto::global_tensor<float, pto::RowMajor<1, 32>>;
inline void pull(const int64_t *args, float *local, const float *source) {
    auto event = wse::dma_submit(
        args, {reinterpret_cast<uint64_t>(local), reinterpret_cast<uint64_t>(source), 1, 128, 128, 128}
    );
    wse::dma_wait(args, event);
    wse::dma_release(args, event);
}
template <unsigned Rank, unsigned Members, unsigned RankElements>
inline void accumulate(
    const int64_t *args, const float *published, unsigned offset, float *scratch, Chunk &previous, float *local,
    float *reduced
) {
    Chunk input, sum;
    pull(args, scratch, published + Rank * RankElements + offset);
    Memory source(scratch);
    pto::TLOAD(input, source);
    pto::TADD(sum, previous, input);
    if constexpr (Rank + 1 < Members)
        accumulate<Rank + 1, Members, RankElements>(args, published, offset, scratch, sum, local, reduced);
    else {
        Memory owner(local), publication(reduced + offset);
        pto::TSTORE(owner, sum);
        pto::TSTORE(publication, sum);
    }
}
}  // namespace inplace

// The source's first two barriers surround chunk-owner sums. Host completion
// supplies their inter-Device readiness and publication edges.
template <unsigned Rows, unsigned Cols, unsigned Stride, unsigned Members, unsigned RankElements = Rows *Stride * 4>
inline void sum_inplace(
    const int64_t *args, const wse::Group &lane, unsigned rank, Fp32View<Rows, Cols, Stride> tile,
    const float *published, float *reduced, unsigned lane_offset, float *scratch
) {
    static_assert(Members > 1 && RankElements >= Rows * Stride);
    if (rank >= Members || lane_offset > RankElements || Rows * Stride > RankElements - lane_offset) __builtin_trap();
    constexpr unsigned per_row = Cols / 32;
    pipe_sync();
    lane.sync();
    for (unsigned chunk = rank; chunk < Rows * per_row; chunk += Members) {
        const unsigned offset = lane_offset + (chunk / per_row) * Stride + (chunk % per_row) * 32;
        auto *local = tile.data + offset - lane_offset;
        inplace::pull(args, scratch, published + offset);
        inplace::Chunk first;
        inplace::Memory source(scratch);
        pto::TLOAD(first, source);
        inplace::accumulate<1, Members, RankElements>(args, published, offset, scratch, first, local, reduced);
    }
    pipe_sync();
    lane.sync();
}

// All Devices have finished chunk-owner sums before this entry is submitted.
template <unsigned Rows, unsigned Cols, unsigned Stride, unsigned Members>
inline void allgather_inplace(
    const int64_t *args, const wse::Group &lane, unsigned rank, Fp32View<Rows, Cols, Stride> tile, const float *reduced,
    unsigned lane_offset
) {
    constexpr unsigned per_row = Cols / 32;
    for (unsigned chunk = 0; chunk < Rows * per_row; ++chunk) {
        const unsigned owner = chunk % Members;
        if (owner == rank) continue;
        const unsigned offset = (chunk / per_row) * Stride + (chunk % per_row) * 32;
        inplace::pull(args, tile.data + offset, reduced + lane_offset + offset);
    }
    pipe_sync();
    lane.sync();
}
}  // namespace allreduce
