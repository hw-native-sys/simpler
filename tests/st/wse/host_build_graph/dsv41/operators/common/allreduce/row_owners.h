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
#include "inplace.h"

namespace dsv41::compressor_wkv::collective {
using SumTile = pto::VecTileM32<float, 32, 1>;
using SumMemory = pto::global_tensor<float, pto::RowMajor<32, 1>>;

template <unsigned Peer, unsigned ComputeCores>
__attribute__((always_inline)) inline void sum_chunk(const peer::Group &lane, float *local, SumTile &previous) {
    auto *remote = reinterpret_cast<float *>(lane.peer_address(Peer, reinterpret_cast<uint64_t>(local)));
    SumTile value, sum;
    SumMemory source(remote);
    pto::TLOAD(value, source);
    pto::TADD(sum, previous, value);
    if constexpr (Peer + 1 < ComputeCores) sum_chunk<Peer + 1, ComputeCores>(lane, local, sum);
    else {
        const auto address = lane.is_local() ? reinterpret_cast<uint64_t>(local) : lane.result_address(local, 128);
        SumMemory dest(reinterpret_cast<float *>(address));
        pto::TSTORE(dest, sum);
    }
}

template <unsigned Rows, unsigned Channels, unsigned ComputeCores>
inline void reduce_to_row_owners(
    const peer::Group &lane, unsigned pe, float *slice, allreduce::Phase phase = allreduce::Phase::Complete
) {
    constexpr unsigned Pes = 4, ColsPerPe = Channels / Pes, ChunkCols = 32;
    constexpr unsigned ChunksPerRow = ColsPerPe / ChunkCols;
    static_assert(ColsPerPe % ChunkCols == 0 && Rows * ChunksPerRow <= ComputeCores);
    const unsigned rank = lane.rank();
    if (pe >= Pes || lane.size() != ComputeCores || rank >= ComputeCores ||
        (!lane.is_local() && phase == allreduce::Phase::Complete))
        __builtin_trap();
    const unsigned rotation = pe * (ComputeCores / Pes);
    if (phase != allreduce::Phase::Gather) {
        if (lane.is_local()) lane.sync();
        const unsigned chunk = (rank + ComputeCores - rotation) % ComputeCores;
        if (chunk < Rows * ChunksPerRow) {
            auto *local = slice + chunk / ChunksPerRow * Channels + chunk % ChunksPerRow * ChunkCols;
            auto *remote = reinterpret_cast<float *>(lane.peer_address(0, reinterpret_cast<uint64_t>(local)));
            SumTile first;
            SumMemory source(remote);
            pto::TLOAD(first, source);
            sum_chunk<1, ComputeCores>(lane, local, first);
        }
        if (lane.is_local()) lane.sync();
    }
    if (phase != allreduce::Phase::Reduce && rank < Rows) {
        for (unsigned col = 0; col < ChunksPerRow; ++col) {
            const unsigned owner = (rank * ChunksPerRow + col + rotation) % ComputeCores;
            if (lane.is_local() && owner == rank) continue;
            auto *local = slice + rank * Channels + col * ChunkCols;
            const auto address = lane.is_local() ? lane.peer_address(owner, reinterpret_cast<uint64_t>(local)) :
                                                   lane.result_address(local, 128);
            SumTile sum;
            SumMemory source(reinterpret_cast<float *>(address)), dest(local);
            pto::TLOAD(sum, source);
            pto::TSTORE(dest, sum);
        }
    }
}
}  // namespace dsv41::compressor_wkv::collective
