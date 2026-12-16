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
// Native CPU control metadata only; payload remains in producer SRAM.
#include <chrono>
#include <stdexcept>
#include "tensor.h"

extern "C" void kernel_entry(int64_t *args) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(args[0]);
    auto *words = reinterpret_cast<uint64_t *>(tensor.buffer.addr) + tensor.start_offset;
    const auto word = static_cast<unsigned>(args[1]);
    const auto target = static_cast<uint64_t>(args[2]);
    if (word > 1 || !target || tensor.numel() < 3) throw std::invalid_argument("invalid domain fence control binding");
    if (__atomic_load_n(words + 2, __ATOMIC_ACQUIRE)) throw std::runtime_error("domain fence binding is poisoned");
    const auto arrived = __atomic_add_fetch(words + word, uint64_t{1}, __ATOMIC_ACQ_REL);
    if (target % 4 || arrived > target || arrived <= target - 4) {
        __atomic_store_n(words + 2, target, __ATOMIC_RELEASE);
        throw std::runtime_error("domain fence generation mismatch");
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    while (__atomic_load_n(words + word, __ATOMIC_ACQUIRE) < target) {
        if (__atomic_load_n(words + 2, __ATOMIC_ACQUIRE)) throw std::runtime_error("domain fence peer failed");
        if (std::chrono::steady_clock::now() >= deadline) {
            __atomic_store_n(words + 2, target, __ATOMIC_RELEASE);
            throw std::runtime_error("domain fence timed out");
        }
    }
}
