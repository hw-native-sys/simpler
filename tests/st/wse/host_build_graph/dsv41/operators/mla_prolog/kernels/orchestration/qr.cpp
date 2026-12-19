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
    const unsigned pe = get_pe_id(args), rank = args[3];
    auto *target = mla_address(args[0]);
    auto *table = reinterpret_cast<uint64_t *>(mla_address(args[2]));
    if (pe == 0) table[rank] = reinterpret_cast<uint64_t>(mla_address(args[1]) + 20992);
    auto barrier = wse::init_group(args, args[4]);
    pipe_sync();
    barrier.sync();
    // Each QA owner stores 128 codes followed by four scales. Only the 64 query owners consume them.
    auto codes = [&](unsigned source, uint64_t) {
        return reinterpret_cast<const uint8_t *>(table[source]);
    };
    auto scales = [&](unsigned source, uint64_t bytes) {
        return codes(source, bytes) + 128;
    };
    exchange::gather_rows(pe, 1, 80, exchange::UniformColumns{128}, codes, target, rank, 64);
    exchange::gather_rows(pe, 1, 80, exchange::UniformColumns{4}, scales, target + 10240, rank, 64);
    pipe_sync();
    barrier.sync();
}
