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
#include <pto/pto-inst.hpp>
#include <stdexcept>
#include "intrinsic.h"
#include "tensor.h"

namespace {
using Matrix = pto::global_tensor<float, pto::RowMajor<2, 2>>;

Matrix tile_view(int64_t arg, size_t index) {
    const auto &tensor = *reinterpret_cast<Tensor *>(arg);
    const size_t offset = index * 4;
    if (offset + 4 > tensor.numel()) throw std::out_of_range("matrix index outside Graph argument");
    return Matrix(reinterpret_cast<float *>(tensor.buffer.addr) + tensor.start_offset + offset);
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    const size_t block = get_block_idx(args);
    const size_t tiles_per_block = args[3];
    pto::CubeTileM32<float, 2, 2> input;
    pto::CubeTileN8<float, 2, 2> weight;
    pto::CubeAccumulatorM32<float, 2, 2> accum;
    for (size_t i = 0; i < tiles_per_block; ++i) {
        pto::TLOAD(input, tile_view(args[0], i));
        pto::TLOAD(weight, tile_view(args[1], block + i));
        const auto multiply = [&](auto options) {
            if (i == 0) pto::TMATMUL(accum, input, weight, options);
            else {
                auto previous = accum;
                pto::TMATMUL_ACC(accum, previous, input, weight, options);
            }
        };
        if (i + 1 == tiles_per_block) multiply(pto::fixp::keep_acc().relu());
        else multiply(pto::fixp::keep_acc());
    }
    auto output = tile_view(args[2], block);
    pto::TSTORE(output, accum);
}
