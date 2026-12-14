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

#pragma once

#include <chrono>

#include "common/sidecar_device.h"

namespace simpler {

struct CpuSidecarMemory {
    uint64_t *words;

    uint64_t read(uint64_t offset) const { return words[offset]; }
    void write(uint64_t offset, uint64_t value) const { words[offset] = value; }
    void flush_request(uint64_t, uint64_t) const {}
    uint64_t observe(uint64_t offset) const { return __atomic_load_n(words + offset, __ATOMIC_ACQUIRE); }
    void publish(uint64_t offset, uint64_t value) const { __atomic_store_n(words + offset, value, __ATOMIC_RELEASE); }
    uint64_t now() const {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }
};

using CpuSidecarDevice = SidecarDevice<CpuSidecarMemory>;

}  // namespace simpler
