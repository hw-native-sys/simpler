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
extern "C" void kernel_entry(int64_t *args) {
    const auto &t = *reinterpret_cast<const Tensor *>(args[0]);
    auto *data = reinterpret_cast<uint32_t *>(t.buffer.addr) + t.start_offset;
    auto block = wse::init_block_group(args);
    if (block.size() != 2) throw std::runtime_error("wrong block membership");
    for (uint32_t generation = 1; generation <= 8; ++generation) {
        data[block.rank()] = 10 * generation + get_pe_id();
        block.sync();
        data[2 + block.rank()] = data[0] + data[1];
        block.sync();
    }
}
