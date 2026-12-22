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
#include <pto/pto-inst.hpp>
#include <wse/dma.h>
#include <chrono>
#include <stdexcept>
#include <thread>
#include "intrinsic.h"
#include "tensor.h"

namespace {
struct Signals {
    uint32_t ready, consumed;
};

void wait_for(uint32_t &word, uint32_t value) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    while (__atomic_load_n(&word, __ATOMIC_ACQUIRE) != value) {
        if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("DMA push handshake timed out");
        std::this_thread::yield();
    }
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    auto address = [&](unsigned i) {
        const auto &tensor = *reinterpret_cast<const Tensor *>(args[i]);
        return tensor.buffer.addr + tensor.start_offset * sizeof(float);
    };
    auto &signals = *reinterpret_cast<Signals *>(get_kernel_sync_region(args).at(0, sizeof(Signals), alignof(Signals)));
    const auto notice = address(2) + 160 * sizeof(float);
    if (get_core_id() == 29) {
        const auto *dst = reinterpret_cast<const float *>(address(2));
        const auto ready = wse::dma_subscribe(args, notice, 4 * 128);
        if (wse::dma_test(args, ready)) throw std::runtime_error("DMA counter ready before submission");
        __atomic_store_n(&signals.ready, 1u, __ATOMIC_RELEASE);
        wse::dma_wait(args, ready);
        for (int row = 0; row < 4; ++row) {
            for (int col = 0; col < 40; ++col) {
                const float expected = col < 32 ? float(row * 32 + col) : -1.0f;
                if (dst[row * 40 + col] != expected) throw std::runtime_error("Invalid DMA push payload or guard");
            }
        }
        __atomic_store_n(&signals.consumed, 1u, __ATOMIC_RELEASE);
        return;
    }
    wait_for(signals.ready, 1);
    const auto contiguous = wse::dma_submit(args, {address(1), address(0), 1, 512, 512, 512});
    const auto strided = wse::dma_submit(args, {address(2), address(0), 4, 128, 128, 160, notice});
    wait_for(signals.consumed, 1);
    wse::dma_wait(args, strided);
    if (!wse::dma_test(args, strided)) throw std::runtime_error("Missing DMA push completion");
    wse::dma_release(args, strided);
    wse::dma_wait(args, contiguous);
    wse::dma_release(args, contiguous);
}
