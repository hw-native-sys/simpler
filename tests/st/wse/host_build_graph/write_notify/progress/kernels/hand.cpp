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
#include "intrinsic.h"
#include "tensor.h"
#include <wse/dma.h>
#include <wse/group.h>
#include <chrono>
#include <stdexcept>
#include <unistd.h>

extern "C" void kernel_entry(int64_t *args) {
    auto address = [&](unsigned i) {
        const auto &t = *reinterpret_cast<const Tensor *>(args[i]);
        return t.buffer.addr + t.start_offset;
    };
    const auto dst = address(1);
    const auto counter = dst + 64;
    if (get_core_id() == 6) {
        const auto event = wse::dma_submit(args, {dst, address(0), 1, 64, 0, 0, counter});
        wse::dma_wait_source(args, event);
        return;
    }
    const auto ready = wse::dma_subscribe(args, counter, 64);
    auto block = wse::init_block_group(args);
    block.sync();
    // Hold the managed DMA until every selected destination PE is inside this kernel.
    if (get_pe_id() == 0) {
        if (write(static_cast<int>(args[2]), "x", 1) != 1) throw std::runtime_error("cannot release WSE DMA gate");
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
        while (!wse::dma_test(args, ready)) {
            if (std::chrono::steady_clock::now() >= deadline)
                throw std::runtime_error("managed arrival stalled while destination PEs were in the kernel");
        }
    }
    wse::dma_wait_notify(args, ready);
    if (reinterpret_cast<const uint8_t *>(dst)[get_pe_id()] != get_pe_id())
        throw std::runtime_error("private DMA payload not visible to receiver");
}
