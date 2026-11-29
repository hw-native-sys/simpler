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
#include <chrono>
#include <stdexcept>
#include <thread>

namespace {
auto *words(int64_t descriptor) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(descriptor);
    return reinterpret_cast<uint32_t *>(tensor.buffer.addr) + tensor.start_offset;
}
void wait_one(uint32_t *flag) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    while (__atomic_load_n(flag, __ATOMIC_ACQUIRE) != 1) {
        if (std::chrono::steady_clock::now() >= end) throw std::runtime_error("sync SRAM wait timed out");
        std::this_thread::yield();
    }
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    auto *flags =
        reinterpret_cast<uint32_t *>(get_kernel_sync_region(args).at(0, 3 * sizeof(uint32_t), alignof(uint32_t)));
    auto *payload = words(args[0]);
    auto *out = words(args[1]);
    const bool repeat = args[3] != 0;
    if (get_pe_id() == 2) {
        wait_one(flags + 1);
        *payload = 42;
        __atomic_store_n(flags, 1u, __ATOMIC_RELEASE);
        if (repeat) {
            __atomic_store_n(flags, 1u, __ATOMIC_RELEASE);
            __atomic_store_n(flags + 2, 1u, __ATOMIC_RELEASE);
        }
        return;
    }
    uint32_t expected = 7;
    if (__atomic_compare_exchange_n(flags, &expected, 99u, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE) || expected != 0)
        throw std::runtime_error("unexpected initial flag");
    const bool early = args[2] != 0;
    if (early) *out = *payload;
    __atomic_store_n(flags + 1, 1u, __ATOMIC_RELEASE);
    if (repeat) wait_one(flags + 2);
    wait_one(flags);
    if (!early) *out = *payload;
}
