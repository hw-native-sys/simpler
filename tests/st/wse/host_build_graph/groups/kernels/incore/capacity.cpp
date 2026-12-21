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
#include "wse/group.h"
#include "wse/pipe_sync.h"

extern "C" void kernel_entry(int64_t *args) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(args[0]);
    auto *markers = reinterpret_cast<uint32_t *>(tensor.buffer.addr) + tensor.start_offset;
    auto &observed = markers[get_core_id()];
    observed = 0;
    pipe_sync();
    const uint32_t first = args[1], count = args[2];
    for (uint32_t i = 0; i < count; ++i) {
        const auto group = wse::init_group(args, first + i);
        group.sync();
        observed += group.id() + 1;
    }
}
