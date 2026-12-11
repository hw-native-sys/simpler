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

#include "gather_segments.h"

namespace allreduce {

// Cross-reticle sum_inplace phases. The caller joins all publishers before
// reducing and all reducers before restoring the result to every owner.
template <unsigned Elements>
void publish(float *destination, const float *source) {
    constexpr unsigned Chunk = 32;
    static_assert(Elements % Chunk == 0);
    using Tile = pto::Tile<pto::Location::Vec, float, 1, Chunk>;
    using Input = pto::global_tensor<const float, pto::RowMajor<1, Chunk>>;
    using Output = pto::global_tensor<float, pto::RowMajor<1, Chunk>>;
    for (unsigned offset = 0; offset < Elements; offset += Chunk) {
        Tile values;
        pto::TLOAD(values, Input(source + offset));
        Output output(destination + offset);
        pto::TSTORE(output, values);
    }
}

template <unsigned Elements, unsigned RankStride, unsigned Ranks>
void sum_chunk(float *destination, const float *source) {
    using Tile = pto::Tile<pto::Location::Vec, float, 1, Elements>;
    using Input = pto::global_tensor<const float, pto::RowMajor<1, Elements>>;
    using Output = pto::global_tensor<float, pto::RowMajor<1, Elements>>;
    Tile sums[2];
    pto::TLOAD(sums[0], Input(source));
    for (unsigned rank = 1; rank < Ranks; ++rank) {
        Tile input;
        pto::TLOAD(input, Input(source + rank * RankStride));
        pto::TADD(sums[rank % 2], sums[(rank - 1) % 2], input);
    }
    Output output(destination);
    pto::TSTORE(output, sums[(Ranks - 1) % 2]);
}

template <unsigned Elements>
void replicate(int64_t *args, float *destination, const float *source) {
    const exchange::Segment segment{
        reinterpret_cast<const uint8_t *>(source),
        reinterpret_cast<uint8_t *>(destination),
        Elements * sizeof(float),
    };
    exchange::gather_segments(args, &segment, 1);
}
}  // namespace allreduce
