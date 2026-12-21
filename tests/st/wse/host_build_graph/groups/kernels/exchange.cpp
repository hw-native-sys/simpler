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
    auto *shared = data(args[0]), *out = data(args[1]);
    const uint32_t mode = args[2], device = args[3], devices = args[4], groups = args[5];
    auto group = wse::init_group(args, 0);
    const uint32_t rank = get_pe_id();
    const uint32_t members = devices;
    out += 3 * get_pe_id();
    if (group.rank() != rank || group.size() != members) throw std::runtime_error("group membership mismatch");
    for (uint32_t generation = 1; generation <= 3; ++generation) {
        shared[rank] = 100 * generation + rank;
        group.sync();
        if (mode == 6 && device == 0) throw std::runtime_error("injected group member failure");
        uint32_t sum = 0;
        for (uint32_t d = 0; d < members; ++d)
            sum += shared[d];
        out[generation - 1] = sum;
        for (uint32_t g = 0; g < groups; ++g) {
            auto view = wse::init_group(args, g);
            view.sync();
        }
    }
}
