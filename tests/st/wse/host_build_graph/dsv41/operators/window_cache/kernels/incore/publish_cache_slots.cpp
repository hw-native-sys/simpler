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
#include "common.h"
extern "C" void kernel_entry(int64_t *args) {
    using namespace window_cache;
    auto *arena = local_arena(args);
    if (!*at<uint64_t>(arena, Active))
        return;
    const unsigned pe = get_pe_id();
    for (unsigned token = 0; token < 8; ++token) {
        const unsigned slot = at<uint32_t>(arena, Slots)[token];
        if (slot >= 256)
            throw std::out_of_range("window cache slot must be below 256");
        copy_bytes(arena + Window + 544 * slot + 136 * pe, arena + Received + 544 * token + 136 * pe, 136);
    }
}
