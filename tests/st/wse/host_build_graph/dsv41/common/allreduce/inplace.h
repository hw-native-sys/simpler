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
#include <type_traits>
#include "../peer.h"

namespace allreduce {
template <unsigned Rows, unsigned Cols, unsigned Stride>
struct Fp32View {
    static_assert(Rows && Cols && Stride >= Cols && (Cols <= 32 || Cols % 32 == 0));
    float *data;
};
namespace inplace {
template <unsigned Width>
using Chunk = pto::VecTileM32<float, 32, 1, Width, 1>;
template <unsigned Width>
using Memory = pto::global_tensor<float, pto::RowMajor<Width, 1>>;

template <unsigned Width>
inline void load_member(const peer::Group &group, unsigned rank, float *local, Chunk<Width> &value) {
    const auto address = group.peer_address(rank, reinterpret_cast<uint64_t>(local), Width * sizeof(float));
    Memory<Width> source(reinterpret_cast<float *>(address));
    pto::TLOAD(value, source);
}

// Peer storage and the published chunk are FP32 for both owner precisions.
template <unsigned Members, typename Acc, unsigned Width>
inline void accumulate(const peer::Group &group, float *local, bool publish) {
    static_assert(std::is_same_v<Acc, float> || std::is_same_v<Acc, double>);
    using Total = pto::VecTileM32<Acc, 32, 1, Width, 1>;
    Total total;
    constexpr bool wide = std::is_same_v<Acc, double>;
    if constexpr (wide) pto::TEXPANDS(total, 0.0);
    else load_member<Width>(group, 0, local, total);
    for (unsigned rank = wide ? 0 : 1; rank < Members; ++rank) {
        Chunk<Width> input;
        load_member<Width>(group, rank, local, input);
        if constexpr (wide) {
            Total term;
            pto::TCVT(term, input);
            pto::TADD(total, total, term);
        } else {
            pto::TADD(total, total, input);
        }
    }
    Memory<Width> owner(local);
    if constexpr (wide) {
        Chunk<Width> rounded;
        pto::TCVT(rounded, total);
        pto::TSTORE(owner, rounded);
    } else {
        pto::TSTORE(owner, total);
    }
    if (publish) group.publish(local, Width * sizeof(float));
}
}  // namespace inplace

enum class Phase { Reduce, Gather, Complete };

// Members denotes all receivers. A single destination still joins both barriers with every rank.

template <unsigned Rows, unsigned Cols, unsigned Stride, unsigned Members = 36, typename Acc = float>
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
    constexpr unsigned width = Cols < 32 ? Cols : 32;
    constexpr unsigned per_row = Cols / width;
    if (phase != Phase::Gather) {
        if (group.has_barrier()) group.sync();
        const bool publish = group.endpoints && !group.is_local() &&
                             (destination == Members || group.endpoints[destination].device_id != group.device_id);
        // Rotate chunk ownership independently of the logical order of the FP32 sum.
        const unsigned first_chunk = (group.rank() + Members - first_owner) % Members;
        for (unsigned chunk = first_chunk; chunk < Rows * per_row; chunk += Members) {
            auto *local = tile.data + (chunk / per_row) * Stride + (chunk % per_row) * 32;
            inplace::accumulate<Members, Acc, width>(group, local, publish);
        }
        if (group.has_barrier()) group.sync();
    }
    if (phase != Phase::Reduce) {
        const unsigned chunks = destination == Members || destination == group.rank() ? Rows * per_row : 0;
        for (unsigned chunk = 0; chunk < chunks; ++chunk) {
            const unsigned owner = (first_owner + chunk) % Members;
            if ((group.is_local() || group.endpoints) && owner == group.rank()) continue;
            auto *local = tile.data + (chunk / per_row) * Stride + (chunk % per_row) * 32;
            inplace::Chunk<width> sum;
            inplace::load_member<width>(group, owner, local, sum);
            inplace::Memory<width> to(local);
            pto::TSTORE(to, sum);
        }
        if (group.has_barrier()) group.sync();
    }
}
}  // namespace allreduce
