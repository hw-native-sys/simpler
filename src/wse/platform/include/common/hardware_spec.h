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
#include <cstddef>
#include <cstdint>
#include <type_traits>

// IDs are local to one Core and one submission. ID zero is valid.
struct WseCounterRef {
    uint32_t core;
    uint32_t id{UINT32_MAX};
};

namespace wse {
// Supported implementation limits, independent of the selected device's defaults.
inline constexpr uint32_t MAX_CORE_COUNT = 144;
inline constexpr uint32_t PE_PER_CORE = 4;
// WriteWithNotify encodes a 12-bit index in the destination Core.
inline constexpr uint32_t MAX_NOTIFY_COUNTERS_PER_CORE = 4096;
inline constexpr uint64_t SRAM_ALIGNMENT = 128;
// Negative fixed-window selectors address chip-wide memory rather than a Core.
inline constexpr int32_t GLOBAL_MEMORY = -1;

// Host-visible range of a fixed application memory window on this chip.
struct MemoryWindow {
    uint64_t base;
    uint64_t bytes;
};
// One physical GM domain mapped into the calling device's address space.
struct GlobalMemoryWindow {
    uint32_t domain_id;
    MemoryWindow window;
    uint64_t file_offset;
    uint32_t read_only{};
    uint64_t mapping_id{}, source_byte_origin{};
};
static_assert(std::is_trivially_copyable_v<GlobalMemoryWindow> && std::is_standard_layout_v<GlobalMemoryWindow>);
static_assert(
    sizeof(GlobalMemoryWindow) == 56 && offsetof(GlobalMemoryWindow, read_only) == 32 &&
    offsetof(GlobalMemoryWindow, mapping_id) == 40 && offsetof(GlobalMemoryWindow, source_byte_origin) == 48
);
// An application synchronization window with physical ownership.
struct KernelSyncWindow {
    uint32_t device_id;
    MemoryWindow window;
};
static_assert(std::is_trivially_copyable_v<KernelSyncWindow> && std::is_standard_layout_v<KernelSyncWindow>);
struct SramRegion {
    uint64_t base;
    uint64_t capacity;
    uint64_t reserve;
    uint64_t runtime_base;
};
struct SramAllocation {
    uint64_t base;
    uint64_t bytes;
    uint32_t owner;  // Index in the execution context's complete SRAM region table.
    uint32_t device_id;
};
static_assert(std::is_trivially_copyable_v<SramRegion> && std::is_standard_layout_v<SramRegion>);
static_assert(std::is_trivially_copyable_v<SramAllocation> && std::is_standard_layout_v<SramAllocation>);
}  // namespace wse
