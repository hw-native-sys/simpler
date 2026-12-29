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

extern "C" void kernel_entry(int64_t *args) {
    if (!args[1]) return;  // Read-only and input/output cases preserve initial values.
    const auto &tensor = *reinterpret_cast<const Tensor *>(args[0]);
    auto *data = reinterpret_cast<uint32_t *>(tensor.buffer.addr) + tensor.start_offset;
    for (uint32_t i = 0; i < 16; ++i)
        data[i] = i + 1000;
}
