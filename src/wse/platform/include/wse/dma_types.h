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

#include "common/hardware_spec.h"
#include <cstddef>
#include <stdexcept>

namespace wse {
inline constexpr uint32_t DmaSlotsPerPe = 2;
inline constexpr uint32_t DmaSlotsPerCore = PE_PER_CORE * DmaSlotsPerPe;

struct DmaAddr {
    uint64_t offset;
};
inline constexpr uint32_t DmaUntagged = UINT32_MAX;

// The hardware-facing map contains only a tag and a local destination offset.
struct DmaTag {
    uint32_t tag_id;
    uint64_t dst_offset;
};
struct DmaScratch {
    uint64_t offset{}, bytes{};
};

// Simulator-side receiver configuration, outside the packet. The table and
// bounds are immutable kernel data. No pointers are shared between processes.
struct DmaReceiver {
    uint32_t device, core, group_id;
    const DmaTag *tags;
    const uint64_t *capacities;
    size_t count;
    const uint64_t *origin;
    DmaScratch scratch;

    size_t lookup(uint32_t tag_id) const {
        if (tag_id != DmaUntagged)
            for (size_t i = 0; i < count; ++i)
                if (tags[i].tag_id == tag_id) return i;
        throw std::invalid_argument("unknown WSE DMA target tag");
    }
};

// Simulator routing state. A push carries the physical endpoint and group,
// while the DMA backend selects the corresponding receiver independently.
struct DmaRoutes {
    const DmaReceiver *entries;
    size_t count;
};

struct DmaPush {
    uint32_t device, core, group_id, tag_id;
    bool inbox;
    uint64_t displacement, src, bytes;
};

// Strides measure bytes between the starts of successive rows.
struct DmaTransfer {
    uint64_t dst, src, rows, row_bytes, src_stride_bytes, dst_stride_bytes;
    uint64_t notify_address = 0;
    uint32_t notify_value = 0;
    uint32_t tag_id = DmaUntagged;
};

struct DmaEvent {
    uint32_t slot;
    uint64_t id;
    uintptr_t engine;
};

// Per-PE submission slots live in the owning Core's runtime reserve. A separate
// completion word per slot lives in chip sync SRAM and contains a completed request ID.
struct DmaDescriptor {
    DmaTransfer transfer;
    uint64_t id, row, byte_in_row;
    int32_t src_window;  // GLOBAL_MEMORY or an index in the admitted application SRAM table.
    int32_t dst_window;  // Always an application SRAM window.
};
using DmaCompletionWord = uint64_t;

struct DmaPort {
    void *engine;
    DmaEvent (*submit)(void *, uint32_t, const DmaTransfer &);
    bool (*test)(void *, DmaEvent);
    void (*wait)(void *, DmaEvent);
    void (*release)(void *, DmaEvent);
    MemoryWindow (*sram_window)(void *, uint32_t device, uint32_t core){};
    DmaEvent (*push)(void *, uint32_t pe, const DmaPush &, const DmaRoutes &){};
};
static_assert(std::is_trivially_copyable_v<DmaDescriptor> && std::is_trivially_copyable_v<DmaPort>);
}  // namespace wse
