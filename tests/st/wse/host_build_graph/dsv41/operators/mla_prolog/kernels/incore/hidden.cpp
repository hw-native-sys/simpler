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
    const unsigned pe = get_pe_id(args);
    auto barrier = wse::init_group(args, args[2]);
    const auto *sources = reinterpret_cast<const peer::Endpoint *>(mla_address(args[1]));
    pipe_sync();
    barrier.sync();
    // Each KV receiver reads two consecutive 1024-byte QA NORM shards.
    // K201 publishes those shards at HC offset 182720; K1 later writes PACKED/QA and leaves NORM intact.
    auto *target = mla_address(args[0]);
    auto hidden = [&](unsigned shard, uint64_t bytes) {
        const auto &source = sources[shard];
        if (!source.sram_visible || source.extent < bytes) __builtin_trap();
        return reinterpret_cast<const uint8_t *>(source.sram);
    };
    exchange::gather_rows(pe, 1, 2, exchange::UniformColumns{1024}, hidden, target);
    pipe_sync();
    barrier.sync();
}
