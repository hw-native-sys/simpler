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

#include "../peer.h"

namespace exchange {
// The producer group and output owners can differ. All partials must be
// published before the owner phase. Preserve ascending FP32 rank order.
template <unsigned Producers, unsigned Owners>
struct ReduceScatter8x64 {
    static_assert(Producers >= 2 && Owners > 0);
    static constexpr unsigned Pitch = Owners * 64;
    using Sum = pto::VecTileM32<float, 32, 32, 8, 32>;

    template <unsigned Rank>
    static inline void load(const peer::Group &lane, uint64_t block, Sum &input) {
        pto::global_tensor<float, pto::RowMajor<8, Pitch>> source(
            reinterpret_cast<float *>(lane.peer_address(Rank, block, (7 * Pitch + 32) * sizeof(float)))
        );
        pto::TLOAD(input, source);
    }

    template <unsigned Rank>
    __attribute__((always_inline)) static inline void
    accumulate(const peer::Group &lane, uint64_t block, Sum &previous, __bf16 *out) {
        Sum input, sum;
        load<Rank>(lane, block, input);
        pto::TADD(sum, previous, input);
        if constexpr (Rank + 1 < Producers) accumulate<Rank + 1>(lane, block, sum, out);
        else {
            pto::VecTileM32<__bf16, 32, 32, 8, 32> rounded;
            pto::TCVT(rounded, sum);
            pto::global_tensor<__bf16, pto::RowMajor<8, 64>> target(out);
            pto::TSTORE(target, rounded);
        }
    }

    static void run(const peer::Group &lane, float *partial, __bf16 *out, unsigned owner, unsigned pe) {
        if (lane.size() != Producers || owner >= Owners || pe >= 4) __builtin_trap();
        // Alternate PE pairs between adjacent owners. Each lane owns 32 columns.
        if ((pe >> 1) != (owner & 1)) return;
        const unsigned half = pe & 1;
        const auto block = reinterpret_cast<uint64_t>(partial + 64 * owner + 32 * half);
        Sum first;
        load<0>(lane, block, first);
        accumulate<1>(lane, block, first, out + 32 * half);
    }
};
}  // namespace exchange
