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
#include "kernels/incore/kernel.h"
#include "tensor.h"
#include <unistd.h>
namespace {
uint8_t *bytes(int64_t arg) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<uint8_t *>(tensor.buffer.addr) + tensor.start_offset * get_element_size(tensor.dtype);
}
}  // namespace
extern "C" void kernel_entry(int64_t *args) {
    const auto *selector = reinterpret_cast<const uint32_t *>(bytes(args[0]));
    const auto choice = selector[0];
    if (choice >= 4) __builtin_trap();
    auto *output = bytes(args[1]);
    const auto &target = *reinterpret_cast<const Tensor *>(args[1]);
    const bool regions = target.shapes[0] == 68;
    const auto flags = args[regions ? 10 : 6];
    if (flags & 2) {
        char token = 1;
        if (write(selector[1], &token, 1) != 1 || read(selector[2], &token, 1) != 1) __builtin_trap();
    }
    // The selector chooses a member at execution time. A split record omits the gap.
    if (regions) {
        peer::copy_bytes(output, bytes(args[2 + 2 * choice]), 64);
        peer::copy_bytes(output + 64, bytes(args[3 + 2 * choice]), 4);
    } else {
        peer::copy_bytes(output, bytes(args[2 + choice]), target.shapes[0]);
    }
}
