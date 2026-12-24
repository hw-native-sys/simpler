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
#include "tensor.h"
#include <stdexcept>
#include <unistd.h>

extern "C" void kernel_entry(int64_t *args) {
    const auto &input = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &output = *reinterpret_cast<const Tensor *>(args[1]);
    const auto *src = reinterpret_cast<const float *>(input.buffer.addr) + input.start_offset;
    auto *dst = reinterpret_cast<float *>(output.buffer.addr) + output.start_offset;
    for (unsigned tile = 0; tile < input.shapes[0]; tile += 64)
        for (unsigned i = 0; i < 8; ++i)
            for (unsigned j = 0; j < 8; ++j) {
                float sum = 0;
                for (unsigned k = 0; k < 8; ++k)
                    sum += src[tile + i * 8 + k] * src[tile + j * 8 + k];
                dst[tile + i * 8 + j] = sum;
            }

    // Core 6's reverse-input GEMM opens the gate on its outgoing DMA.
    if (args[2] && write(static_cast<int>(args[2]), "x", 1) != 1)
        throw std::runtime_error("cannot release WSE DMA gate");
}
