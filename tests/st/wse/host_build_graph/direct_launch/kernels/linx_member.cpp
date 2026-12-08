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
#include "intrinsic.h"
#include "tensor.h"

extern "C" void kernel_entry(int64_t *args) {
    constexpr int width = 32;
    const auto &tensor = *reinterpret_cast<const Tensor *>(args[0]);
    auto *out = reinterpret_cast<float *>(tensor.buffer.addr) + tensor.start_offset;
    if (!args[1]) {
        for (int i = 0; i < width; ++i)
            out[i] = static_cast<float>(i + 1);
        return;
    }

    const int row = 2 * get_block_idx(args) + (get_pe_id() - 2);
    pto::global_tensor<const float, pto::RowMajor<1, width>> seed(reinterpret_cast<const float *>(args[4]));
    pto::global_tensor<float, pto::RowMajor<1, width>> result(out + row * width);
    pto::Tile<pto::Location::Vec, float, 1, width> input, output;
    pto::TLOAD(input, seed);
    pto::TADDS(output, input, static_cast<float>(100 * get_core_id() + pto::get_thread_idx()));
    pto::TSTORE(result, output);
}
