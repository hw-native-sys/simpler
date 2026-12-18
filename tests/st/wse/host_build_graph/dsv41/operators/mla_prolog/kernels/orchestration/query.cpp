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
    auto *frame = mla_address(args[0]);
    auto *table = reinterpret_cast<uint64_t *>(mla_address(args[1]));
    if (args[4] < 64 && pe == 0) table[args[4]] = reinterpret_cast<uint64_t>(frame + 688448);
    auto barrier = wse::init_group(args, args[3]);
    pipe_sync();
    barrier.sync();
    const unsigned column = owner % 6;
    if (column == 0 || column == 1 || column == 3 || column == 4) {
        const unsigned token = 2 * (owner / 30) + column / 3, half = column % 3;
        auto query = [&](unsigned head, uint64_t) {
            return reinterpret_cast<const uint8_t *>(table[32 * half + head]) + token * 1024;
        };
        exchange::gather_rows(pe, 1, 32, exchange::UniformColumns{1024}, query, frame + 785792);
    }
    pipe_sync();
    barrier.sync();
}
