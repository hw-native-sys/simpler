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
#include <wse/pipe_sync.h>

#include "../../../dsv41/kernels/incore/kernel.h"
#include "intrinsic.h"
#include "tensor.h"

namespace {
uint8_t *tensor_address(int64_t value) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(value);
    return reinterpret_cast<uint8_t *>(tensor.buffer.addr) + tensor.start_offset * get_element_size(tensor.dtype);
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    // K134 reads eight live BF16 rows in each sixteen-row QK tile.
    const auto *compact = tensor_address(args[0]);
    auto *padded = tensor_address(args[1]);
    constexpr uint32_t row_bytes = 512 * 2;
    const uint32_t tile = get_pe_id(args);
    peer::copy_bytes(padded + tile * 16 * row_bytes, compact + tile * 8 * row_bytes, 8 * row_bytes);
    pipe_sync();
}
