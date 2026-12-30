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
#include <chrono>
#include <stdexcept>
#include "tensor.h"

extern "C" void kernel_entry(int64_t *args) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(args[0]);
    auto *word = reinterpret_cast<uint64_t *>(tensor.buffer.addr) + tensor.start_offset + args[1];
    const auto target = static_cast<uint64_t>(args[2]);
    // Shared GM counters fence writes to each Device's inbox and its reuse after consumption.
    __atomic_add_fetch(word, uint64_t{1}, __ATOMIC_ACQ_REL);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (__atomic_load_n(word, __ATOMIC_ACQUIRE) < target) {
        if (std::chrono::steady_clock::now() >= deadline) {
            throw std::runtime_error("four-Device SRAM exchange fence timed out");
        }
    }
}
