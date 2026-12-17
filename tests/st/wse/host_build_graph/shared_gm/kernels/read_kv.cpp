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
#include "tensor.h"

namespace {
constexpr uint32_t WORDS = 1024;
using PageTile = pto::VecTileM32<int32_t, 32, WORDS / 32>;
using Page = pto::global_tensor<int32_t, pto::RowMajor<PageTile::Rows, PageTile::Cols>>;

int32_t *data(const Tensor &tensor) { return reinterpret_cast<int32_t *>(tensor.buffer.addr) + tensor.start_offset; }
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    const auto &output = *reinterpret_cast<const Tensor *>(args[2]);
    PageTile page;
    for (uint32_t i = 0; i < output.shapes[0] / WORDS; ++i) {
        const auto &input = *reinterpret_cast<const Tensor *>(args[i]);
        Page source(data(input)), destination(data(output) + i * WORDS);
        pto::TLOAD(page, source);
        pto::TSTORE(destination, page);
    }
}
