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
#include <cstdint>
#include <stdexcept>
#include "wse/dma_types.h"
#include "wse/group_types.h"
#include "wse/sa_types.h"
#include "wse/urma_types.h"

namespace wse {
struct KernelSyncRegion {
    uint64_t base, bytes;
    uint64_t at(uint64_t offset, uint64_t size, uint64_t alignment = 1) const {
        if (!base || !size || offset > bytes || size > bytes - offset || !alignment || (alignment & (alignment - 1)) ||
            (base + offset) % alignment)
            throw std::out_of_range("WSE kernel sync SRAM access exceeds its bounds or alignment");
        return base + offset;
    }
};
}  // namespace wse

// SRAM address map for the executing PE.
struct GlobalContext {
    uint64_t sram_base;
    uint64_t sram_access_offset;
    wse::KernelSyncRegion kernel_sync;
    wse::DmaPort dma;
    wse::GroupPort groups;
    wse::SaPort sa;
    const wse::UrmaPort *urma;
};
