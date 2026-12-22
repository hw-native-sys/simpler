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
#include "intrinsic.h"
#include "exchange/indexed_rows.h"

extern "C" void kernel_entry(int64_t *args) {
    const auto *table = reinterpret_cast<const peer::Endpoint *>(args[0]);
    const unsigned fields = args[2], pe = get_pe_id();
    if ((fields != 2 && fields != 3) || args[5] != get_core_id(args)) __builtin_trap();
    const uint64_t count = args[1] / (sizeof(peer::Endpoint) * fields);
    auto group = wse::init_group(args, args[3]);
    pipe_sync();
    group.sync();
    const bool stripe = fields == 3 || count < 4;
    for (uint64_t i = stripe ? 0 : pe; i < count; i += stripe ? 1 : 4) {
        const auto *record = table + fields * i;
        const auto bytes = record[0].extent;
        if (!bytes || bytes > UINT32_MAX) __builtin_trap();
        for (unsigned j = 1; j < fields; ++j) {
            if (record[j].device_id != args[4] || record[j].core_id != args[5] || record[j].extent != bytes)
                __builtin_trap();
        }
        auto *target = exchange::range(record[1], 0, bytes);
        if (!stripe) exchange::read_indexed_row(record[0], 0, bytes, 1, target);
        else if (fields == 2) exchange::gather_segment(pe, target, record[0], 0, bytes);
        else
            exchange::multicast_indexed_row(
                exchange::range(record[0], 0, bytes), 1, 0, bytes, target, record[2], 0, 1, pe
            );
    }
    pipe_sync();
    group.sync();
}
