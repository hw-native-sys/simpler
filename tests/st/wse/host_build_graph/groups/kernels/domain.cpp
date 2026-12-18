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
#include <wse/group.h>
#include "tensor.h"
static uint32_t *data(int64_t value) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(value);
    return reinterpret_cast<uint32_t *>(tensor.buffer.addr) + tensor.start_offset;
}
extern "C" void kernel_entry(int64_t *args) {
    auto *payload = data(args[0]), *marker = data(args[1]);
    const uint32_t pe = get_pe_id();
    marker[pe - 2] = 42;
    if (!args[2]) return;
    const auto group = wse::init_group(args, 0);
    const uint32_t rank = group.rank();
    for (uint32_t round = 1; round <= 2; ++round) {
        payload[rank] = 100 * round + rank;
        group.sync();
        uint32_t sum = 0;
        for (uint32_t source = 0; source < group.size(); ++source)
            sum += payload[source];
        marker[2 + (pe - 2) * 2 + round - 1] = sum;
        group.sync();
    }
}
