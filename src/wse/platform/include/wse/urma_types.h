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

// Data access modes are not flags. Notify words always require a separate window.
enum class UrmaAccess : uint32_t { Read = 1, Write = 2, Notify = 3, ReadWrite = 4 };

enum class UrmaMemory : uint32_t { Sram = 0, Global = 1 };
enum class UrmaOperation : uint32_t { Write = 0, Read = 1 };

// An endpoint Core serves its own SRAM or its Device's home GM region.
// The address is local to this Device. Peers receive only a source offset and extent.
struct UrmaRegistration {
    uint32_t core, id, generation;
    UrmaAccess access;
    uint64_t address, bytes;
    UrmaMemory memory = UrmaMemory::Sram;
};

struct UrmaWindow {
    uint32_t device, core, id, generation;
    UrmaMemory memory = UrmaMemory::Sram;
};

// Offsets and strides are in bytes relative to the registered windows.
// Source rows may overlap (zero stride repeats one row). Destination rows must be disjoint.
// A zero notify id disables publication. Empty transfers require a notification.
struct UrmaTransfer {
    UrmaWindow src, dst;
    uint64_t src_offset, dst_offset, rows, row_bytes, src_stride_bytes, dst_stride_bytes;
    UrmaWindow notify{};
    uint64_t notify_offset = 0;
    uint32_t notify_value = 0;
    UrmaOperation operation = UrmaOperation::Write;
};

struct UrmaEvent {
    uint32_t slot;
    uint64_t id, engine;
};

// Each worker is the physical PE index within this device.
struct UrmaPort {
    void *engine;
    UrmaEvent (*submit)(void *, uint32_t worker, const UrmaTransfer &);
    bool (*test)(void *, uint32_t worker, UrmaEvent);
    void (*wait)(void *, uint32_t worker, UrmaEvent, uint32_t timeout_ms);
    void (*release)(void *, uint32_t worker, UrmaEvent);
    void (*wait_notify)(void *, uint32_t worker, UrmaWindow, uint64_t offset, uint32_t value, uint32_t timeout_ms);
    bool (*has_tickets)(void *, uint32_t worker);
    void (*cancel)(void *);
};
static_assert(std::is_trivially_copyable_v<UrmaRegistration> && std::is_standard_layout_v<UrmaRegistration>);
static_assert(std::is_trivially_copyable_v<UrmaWindow> && std::is_standard_layout_v<UrmaWindow>);
static_assert(std::is_trivially_copyable_v<UrmaTransfer> && std::is_standard_layout_v<UrmaTransfer>);
static_assert(std::is_trivially_copyable_v<UrmaEvent> && std::is_trivially_copyable_v<UrmaPort>);
}  // namespace wse
