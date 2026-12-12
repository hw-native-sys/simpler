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

namespace dsv41::wo_projection {
using Sum = pto::VecTileM32<float, 32, 32, 8, 32>;

template <unsigned Rank>
__attribute__((always_inline)) inline void
accumulate(const peer::Group &lane, uint64_t block, Sum &previous, __bf16 *out) {
    Sum input, sum;
    pto::global_tensor<float, pto::RowMajor<8, 5120>> source(reinterpret_cast<float *>(lane.peer_address(Rank, block)));
    pto::TLOAD(input, source);
    pto::TADD(sum, previous, input);
    if constexpr (Rank + 1 < 64) accumulate<Rank + 1>(lane, block, sum, out);
    else {
        pto::VecTileM32<__bf16, 32, 32, 8, 32> rounded;
        pto::TCVT(rounded, sum);
        pto::global_tensor<__bf16, pto::RowMajor<8, 64>> target(out);
        pto::TSTORE(target, rounded);
    }
}

inline void reduce(const peer::Group &lane, float *partial, __bf16 *out, unsigned rank, unsigned pe) {
    if (lane.size() != 64 || rank >= 80 || pe >= 4) __builtin_trap();
    if ((pe >> 1) != (rank & 1)) return;
    const unsigned half = pe & 1;
    const auto block = reinterpret_cast<uint64_t>(partial + 32 * (2 * rank + half));
    Sum first;
    pto::global_tensor<float, pto::RowMajor<8, 5120>> source(reinterpret_cast<float *>(lane.peer_address(0, block)));
    pto::TLOAD(first, source);
    accumulate<1>(lane, block, first, out + 32 * half);
}
}  // namespace dsv41::wo_projection
