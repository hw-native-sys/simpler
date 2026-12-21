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
#include <stdexcept>
static uint32_t *data(int64_t descriptor) {
    const auto &t = *reinterpret_cast<const Tensor *>(descriptor);
    return reinterpret_cast<uint32_t *>(t.buffer.addr) + t.start_offset;
}
extern "C" void kernel_entry(int64_t *args) {
    auto block = wse::init_block_group(args);
    auto lane = wse::init_group(args, get_pe_id());
    auto *shared = data(args[0]), *out = data(args[1]);
    const uint32_t rank = lane.rank(), pe = get_pe_id();
    if (rank != uint32_t(args[2]) || lane.size() != uint32_t(args[3]) || block.size() != 4)
        throw std::runtime_error("lane mapping mismatch");
    for (uint32_t gen = 1; gen <= 10; ++gen) {
        shared[4 * rank + pe] = 100 * gen + 10 * rank + pe;
        block.sync();
        lane.sync();
        uint32_t sum = 0;
        for (uint32_t r = 0; r < lane.size(); ++r)
            sum += shared[4 * r + pe];
        out[pe] = sum;
        lane.sync();
        block.sync();
    }
}
