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
#include "wse/dma.h"
#include "wse/group.h"
#include "wse/pipe_sync.h"

extern "C" void kernel_entry(int64_t *args) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &scratch = *reinterpret_cast<const Tensor *>(args[1]);
    const auto dst = scratch.buffer.addr + scratch.start_offset * sizeof(float);
    const auto block = wse::init_block_group(args);
    const auto group = wse::init_group(args, 0);
    const unsigned row = get_pe_id() - 2;
    auto *src = reinterpret_cast<float *>(tensor.buffer.addr) + tensor.start_offset + 32 * row;
    for (unsigned round = 0; round < 3; ++round) {
        for (unsigned i = 0; i < 16; ++i)
            src[i] = float(1000 * round + 100 * group.rank() + i);
        pipe_sync();
        block.sync();
        if (row == 1) {
            const auto from = tensor.buffer.addr + tensor.start_offset * sizeof(float);
            auto event = wse::dma_copy_async(args, {dst, from, 2, 64, 128, 96, dst + 192});
            wse::dma_wait_source(args, event);
        }
        group.sync();
        if (args[2] && row == 1) return;
        group.sync();
    }
}
