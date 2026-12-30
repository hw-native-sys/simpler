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
#include "tensor.h"

namespace memory_access {
inline float *data(int64_t descriptor) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(descriptor);
    return reinterpret_cast<float *>(tensor.buffer.addr) + tensor.start_offset;
}

// Move two rows of four FP32 values through PTO, then transfer one scalar tail.
template <int OutputStride = 4>
inline void add(int64_t source, int64_t destination, float increment, int64_t replica = 0) {
    using Input = pto::global_tensor<const float, pto::RowMajor<2, 4>>;
    using Output = pto::global_tensor<float, pto::RowMajor<2, 4, OutputStride>>;
    using Tile = pto::VecTileM16<float, 2, 4>;
    float *src = data(source);
    float *dst = data(destination);
    Input input(src);
    Output output(dst);
    Tile values, result;
    pto::TLOAD(values, input);
    pto::TADDS(result, values, increment);
    pto::TSTORE(output, result);
    const auto tail = src[8] + increment;
    dst[OutputStride + 4] = tail;
    if (replica) {
        auto *other = data(replica);
        Output remote(other);
        pto::TSTORE(remote, result);
        other[OutputStride + 4] = tail;
    }
}
}  // namespace memory_access
