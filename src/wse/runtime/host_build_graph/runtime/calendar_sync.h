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
#include "common/hardware_spec.h"
#include "wse/dma_types.h"

enum class WseSyncRole : uint32_t { COMPLETION = 0, PREDECESSOR = 1 };
enum class WseSyncOperation : uint32_t { LOAD, STORE, ADD };

struct WseSyncWord {
    uint64_t offset;
    uint32_t task, block, initial, target;
    WseSyncRole role;
};

struct WseSyncRecord {
    uint64_t sequence, monotonic_ns, offset;
    uint32_t task, block, previous, value, target;
    WseSyncRole role;
    WseSyncOperation operation;
};

struct WseEvent;
struct WseCalendarBinding {
    wse::SramRegion memory;
    void *context;
    // Host-only, called before launch.
    WseSyncWord (*assign)(void *, uint32_t task, uint32_t block, uint32_t increments, WseSyncRole role);
    // Optional synchronous read-only observations. Must not block, retain the event or re-enter the runtime.
    void *observer_context{};
    void (*observe)(void *, const WseEvent &) noexcept {};
    // Optional Host-only capture, indexed by the validated calendar row.
    uint32_t *ready_checks{};
    wse::OutputTracePort output_trace{};
    bool defer_leaves{};  // No event consumer needs the exact exit time.
};

struct WseRun;
extern "C" {
const WseSyncRecord *wse_sync_records(const WseRun *, uint32_t worker, uint64_t *count);
}
