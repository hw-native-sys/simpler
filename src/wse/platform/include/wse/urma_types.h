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
inline constexpr uint32_t UrmaSlotsPerPe = 2;
inline constexpr uint64_t UrmaMaxPayloadBytes = 256 * 1024;
enum class UrmaOperation : uint32_t { Write = 0, Read = 1 };

// A rank indexes the current grouped submission, not a physical Device ID.
// Both payload addresses and optional Notify are owning-Device L2 PA
// (local simulated byte addresses), never native pointers or L3 VA.
// Write issues at the source; Read issues at the destination. The issuing
// Device is implicit. Source rows may overlap; destination rows must be disjoint.
struct UrmaTransfer {
    uint64_t src_addr, dst_addr;
    uint32_t peer_rank;
    uint64_t rows, row_bytes, src_stride_bytes, dst_stride_bytes;
    uint64_t notify_addr = 0;
    uint32_t notify_value = 0;
    UrmaOperation operation = UrmaOperation::Write;
};

struct UrmaEvent {
    uint32_t slot;
    uint64_t id, engine;
};

struct UrmaPort {
    void *engine;
    UrmaEvent (*submit)(void *, uint32_t worker, const UrmaTransfer &);
    bool (*test)(void *, uint32_t worker, UrmaEvent);
    void (*wait)(void *, uint32_t worker, UrmaEvent, uint32_t timeout_ms);
    void (*release)(void *, uint32_t worker, UrmaEvent);
    void (*wait_notify)(void *, uint32_t worker, uint64_t address, uint32_t value, uint32_t timeout_ms);
    bool (*has_tickets)(void *, uint32_t worker);
    void (*cancel)(void *);
};

static_assert(std::is_trivially_copyable_v<UrmaTransfer> && std::is_standard_layout_v<UrmaTransfer>);
static_assert(std::is_trivially_copyable_v<UrmaEvent> && std::is_trivially_copyable_v<UrmaPort>);
}  // namespace wse
