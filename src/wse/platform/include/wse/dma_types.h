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

namespace wse {
inline constexpr uint32_t DmaSlotsPerPe = 2;
inline constexpr uint32_t DmaSlotsPerCore = PE_PER_CORE * DmaSlotsPerPe;

// Strides measure bytes between the starts of successive rows.
struct DmaTransfer {
    uint64_t dst, src, rows, row_bytes, src_stride_bytes, dst_stride_bytes;
    // A destination SRAM word or a registered key in this Device's kernel
    // sync window. Zero disables byte counting.
    uint64_t notify_address = 0;
};

struct DmaEvent {
    uint32_t slot;
    uint64_t id;
    uintptr_t engine;
};

// An HBG output slot is independent of any physical DMA submission slot.
// Request IDs start at one. A synchronous TSTORE carries no request.
struct OutputWrite {
    uint32_t task, block, slot, core;
    int32_t pe;
    uint32_t offset, bytes;
    uint64_t request_id;
};
struct OutputTracePort {
    void *context{};
    void (*record)(void *, const OutputWrite &) noexcept {};
};

// Per-PE submission slots live in the owning Core's runtime reserve. A separate
// completion word per slot lives in chip sync SRAM and contains a completed request ID.
struct DmaDescriptor {
    DmaTransfer transfer;
    uint64_t id, row, byte_in_row;
    bool prefetch;       // Home GM to local SRAM. All other requests push from local SRAM.
    int32_t dst_window;  // Always an application SRAM window.
};
using DmaCompletionWord = uint64_t;

struct DmaPort {
    void *engine;
    DmaEvent (*submit)(void *, uint32_t, const DmaTransfer &);
    bool (*test)(void *, DmaEvent);
    void (*wait_source)(void *, DmaEvent);
    bool (*has_tickets)(void *, uint32_t);
    void (*wake_waiters)(void *);
};
static_assert(std::is_trivially_copyable_v<DmaDescriptor> && std::is_standard_layout_v<DmaDescriptor>);
static_assert(std::is_trivially_copyable_v<DmaPort>);
}  // namespace wse
