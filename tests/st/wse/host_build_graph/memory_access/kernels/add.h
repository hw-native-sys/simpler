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
#include <wse/pipe_sync.h>
#include "tensor.h"

namespace memory_access {
inline float *data(int64_t descriptor) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(descriptor);
    return reinterpret_cast<float *>(tensor.buffer.addr) + tensor.start_offset;
}

// Move two rows of four FP32 values through PTO, then transfer one scalar tail.
template <int OutputStride = 4>
inline void add(int64_t source, int64_t destination, float increment) {
    using Shape = pto::Shape<1, 1, 1, 2, 4>;
    using Input = pto::GlobalTensor<float, Shape, pto::Stride<8, 8, 8, 4, 1>>;
    using Output = pto::GlobalTensor<
        float, Shape, pto::Stride<2 * OutputStride, 2 * OutputStride, 2 * OutputStride, OutputStride, 1>>;
    using Tile = pto::Tile<pto::TileType::Vec, float, 2, 8, pto::BLayout::RowMajor, 2, 4>;
    float *src = data(source);
    float *dst = data(destination);
    Input input(src);
    Output output(dst);
    Tile values, result;
    pto::TASSIGN(values, 0);
    pto::TASSIGN(result, 64);
    pto::TLOAD(values, input);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pto::TADDS(result, values, increment);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pto::TSTORE(output, result);
    pipe_sync();
    dst[OutputStride + 4] = src[8] + increment;
}
}  // namespace memory_access
