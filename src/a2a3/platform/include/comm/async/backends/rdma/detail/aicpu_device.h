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

#include "aicpu/platform_regs.h"
#include "common/memory_barrier.h"
#include "constants.h"

namespace simpler::rdma {

struct InDieAicpuDevice {
    void write32(uint64_t address, uint32_t value) {
        cache_invalidate_range(reinterpret_cast<const void *>(address), sizeof(value));
        __atomic_store_n(reinterpret_cast<uint32_t *>(address), value, __ATOMIC_RELEASE);
        cache_flush_range(reinterpret_cast<const void *>(address), sizeof(value));
    }
    void write64(uint64_t address, uint64_t value) {
        // NIC doorbells are Device memory: no atomics or cache maintenance on this address.
        wmb();
        *reinterpret_cast<volatile uint64_t *>(address) = value;
        wmb();
    }
    uint32_t read32(uint64_t address) {
        const auto line = static_cast<uintptr_t>(address) & ~(uintptr_t(CHIP_ALIGN_SIZE) - 1);
        cache_invalidate_range(reinterpret_cast<const void *>(line), CHIP_ALIGN_SIZE);
        return __atomic_load_n(reinterpret_cast<const uint32_t *>(static_cast<uintptr_t>(address)), __ATOMIC_ACQUIRE);
    }
    uint64_t read64(uint64_t address) {
        const auto line = static_cast<uintptr_t>(address) & ~(uintptr_t(CHIP_ALIGN_SIZE) - 1);
        cache_invalidate_range(reinterpret_cast<const void *>(line), CHIP_ALIGN_SIZE);
        return __atomic_load_n(reinterpret_cast<const uint64_t *>(static_cast<uintptr_t>(address)), __ATOMIC_ACQUIRE);
    }
};

}  // namespace simpler::rdma
