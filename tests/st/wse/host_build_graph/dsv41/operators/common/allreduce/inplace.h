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
#include "../peer.h"

namespace allreduce {
template <unsigned Rows, unsigned Cols, unsigned Stride>
struct Fp32View {
    static_assert(Rows && Cols && Cols % 32 == 0 && Stride >= Cols);
    float *data;
};
namespace inplace {
using Chunk = pto::Tile<pto::Location::Vec, float, 1, 32, pto::BLayout::RowMajor, 1, 32>;
using Memory = pto::global_tensor<float, pto::RowMajor<1, 32>>;

template <unsigned Rank, unsigned Members>
__attribute__((always_inline)) inline void accumulate(const peer::Group &group, float *local, Chunk &previous) {
    Chunk input, sum;
    Memory source(reinterpret_cast<float *>(group.peer_address(Rank, reinterpret_cast<uint64_t>(local))));
    pto::TLOAD(input, source);
    pto::TADD(sum, previous, input);
    if constexpr (Rank + 1 < Members) accumulate<Rank + 1, Members>(group, local, sum);
    else {
        const auto address = group.is_local() ? reinterpret_cast<uint64_t>(local) : group.result_address(local, 128);
        Memory owner(reinterpret_cast<float *>(address));
        pto::TSTORE(owner, sum);
    }
}
}  // namespace inplace

enum class Phase { Reduce, Gather, Complete };

template <unsigned Rows, unsigned Cols, unsigned Stride, unsigned Members = 36>
__attribute__((noinline)) void
sum_inplace(const peer::Group &group, Fp32View<Rows, Cols, Stride> tile, Phase phase = Phase::Complete) {
    static_assert(
        Members == 8 || Members == 32 || Members == 36 || Members == 40 || Members == 64 || Members == 80 ||
        Members == 128 || Members == 144
    );
    if (group.size() != Members || group.rank() >= Members || (!group.is_local() && phase == Phase::Complete))
        __builtin_trap();
    constexpr unsigned per_row = Cols / 32;
    if (phase != Phase::Gather) {
        if (group.is_local()) group.sync();
        for (unsigned chunk = group.rank(); chunk < Rows * per_row; chunk += Members) {
            auto *local = tile.data + (chunk / per_row) * Stride + (chunk % per_row) * 32;
            inplace::Chunk first;
            inplace::Memory source(reinterpret_cast<float *>(group.peer_address(0, reinterpret_cast<uint64_t>(local))));
            pto::TLOAD(first, source);
            inplace::accumulate<1, Members>(group, local, first);
        }
        if (group.is_local()) group.sync();
    }
    if (phase != Phase::Reduce) {
        for (unsigned chunk = 0; chunk < Rows * per_row; ++chunk) {
            const unsigned owner = chunk % Members;
            if (group.is_local() && owner == group.rank()) continue;
            auto *local = tile.data + (chunk / per_row) * Stride + (chunk % per_row) * 32;
            inplace::Chunk sum;
            const auto address = group.is_local() ? group.peer_address(owner, reinterpret_cast<uint64_t>(local)) :
                                                    group.result_address(local, 128);
            inplace::Memory from(reinterpret_cast<float *>(address));
            inplace::Memory to(local);
            pto::TLOAD(sum, from);
            pto::TSTORE(to, sum);
        }
        if (group.is_local()) group.sync();
    }
}
}  // namespace allreduce
