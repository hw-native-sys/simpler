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
#include "delivery.h"
extern "C" void kernel_entry(int64_t *args) {
    const unsigned pe = get_pe_id(args), owner = args[2];
    auto barrier = wse::init_group(args, args[3]);
    const auto *sources = reinterpret_cast<const peer::Endpoint *>(mla_address(args[1]));
    pipe_sync();
    barrier.sync();
    if (owner >= 80) {
        const unsigned rank = owner - 80;
        auto *target = mla_address(args[0]) + 696640;
        auto hidden = [&](unsigned shard, uint64_t bytes) {
            const auto &source = sources[2 * rank + shard];
            if (!source.sram_visible || source.extent < 117184 + bytes) __builtin_trap();
            return reinterpret_cast<const uint8_t *>(source.sram) + 117184;
        };
        exchange::gather_rows(pe, 1, 2, exchange::UniformColumns{1024}, hidden, target);
    }
    pipe_sync();
    barrier.sync();
}
