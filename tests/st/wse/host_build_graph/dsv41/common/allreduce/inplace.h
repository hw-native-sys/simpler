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
using Chunk = pto::VecTileM32<float, 1, 32>;
using Memory = pto::global_tensor<float, pto::RowMajor<1, 32>>;

// Keep the published chunk in FP32. Only its owner needs a wider accumulator.
template <unsigned Members>
inline void accumulate_wide(const peer::Group &group, float *local, bool publish) {
    using Column = pto::VecTileM32<float, 32, 1>;
    using WideColumn = pto::VecTileM32<double, 32, 1>;
    using ColumnMemory = pto::global_tensor<float, pto::RowMajor<32, 1>>;
    WideColumn total;
    pto::TEXPANDS(total, 0.0);
    for (unsigned rank = 0; rank < Members; ++rank) {
        ColumnMemory source(
            reinterpret_cast<float *>(group.peer_address(rank, reinterpret_cast<uint64_t>(local), 128))
        );
        Column value;
        WideColumn term;
        pto::TLOAD(value, source);
        pto::TCVT(term, value);
        pto::TADD(total, total, term);
    }
    Column result;
    ColumnMemory owner(local);
    pto::TCVT(result, total);
    pto::TSTORE(owner, result);
    if (publish) group.publish(local, 128);
}

template <unsigned Rank, unsigned Members>
__attribute__((always_inline)) inline void
accumulate(const peer::Group &group, float *local, Chunk &previous, Chunk &input, Chunk &sum, bool publish) {
    Memory source(reinterpret_cast<float *>(group.peer_address(Rank, reinterpret_cast<uint64_t>(local), 128)));
    pto::TLOAD(input, source);
    pto::TADD(sum, previous, input);
    if constexpr (Rank + 1 < Members) accumulate<Rank + 1, Members>(group, local, sum, input, previous, publish);
    else {
        Memory owner(local);
        pto::TSTORE(owner, sum);
        if (publish) group.publish(local, 128);
    }
}
}  // namespace inplace

enum class Phase { Reduce, Gather, Complete };

// Members denotes all receivers. A single destination still joins both barriers with every rank.

template <unsigned Rows, unsigned Cols, unsigned Stride, unsigned Members = 36, bool Wide = false>
__attribute__((noinline)) void sum_inplace(
    const peer::Group &group, Fp32View<Rows, Cols, Stride> tile, Phase phase = Phase::Complete,
    unsigned first_owner = 0, unsigned destination = Members
) {
    static_assert(
        Members == 8 || Members == 32 || Members == 36 || Members == 40 || Members == 64 || Members == 80 ||
        Members == 128 || Members == 144
    );
    if (group.size() != Members || group.rank() >= Members || first_owner >= Members || destination > Members ||
        (!group.is_local() && phase == Phase::Complete))
        __builtin_trap();
    constexpr unsigned per_row = Cols / 32;
    if (phase != Phase::Gather) {
        if (group.has_barrier()) group.sync();
        const bool publish = group.endpoints && !group.is_local() &&
                             (destination == Members || group.endpoints[destination].device_id != group.device_id);
        // Rotate chunk ownership independently of the logical order of the FP32 sum.
        const unsigned first_chunk = (group.rank() + Members - first_owner) % Members;
        for (unsigned chunk = first_chunk; chunk < Rows * per_row; chunk += Members) {
            auto *local = tile.data + (chunk / per_row) * Stride + (chunk % per_row) * 32;
            if constexpr (Wide) {
                inplace::accumulate_wide<Members>(group, local, publish);
                continue;
            }
            // Reuse three tiles across the unrolled reduction to bound the simulator PE stack.
            inplace::Chunk first, input, sum;
            inplace::Memory source(
                reinterpret_cast<float *>(group.peer_address(0, reinterpret_cast<uint64_t>(local), 128))
            );
            pto::TLOAD(first, source);
            inplace::accumulate<1, Members>(group, local, first, input, sum, publish);
        }
        if (group.has_barrier()) group.sync();
    }
    if (phase != Phase::Reduce) {
        const unsigned chunks = destination == Members || destination == group.rank() ? Rows * per_row : 0;
        for (unsigned chunk = 0; chunk < chunks; ++chunk) {
            const unsigned owner = (first_owner + chunk) % Members;
            if ((group.is_local() || group.endpoints) && owner == group.rank()) continue;
            auto *local = tile.data + (chunk / per_row) * Stride + (chunk % per_row) * 32;
            inplace::Chunk sum;
            const auto address = group.peer_address(owner, reinterpret_cast<uint64_t>(local), 128);
            inplace::Memory from(reinterpret_cast<float *>(address));
            inplace::Memory to(local);
            pto::TLOAD(sum, from);
            pto::TSTORE(to, sum);
        }
        if (group.has_barrier()) group.sync();
    }
}
}  // namespace allreduce
