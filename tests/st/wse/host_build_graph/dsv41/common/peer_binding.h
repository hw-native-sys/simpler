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
#include <cstddef>
#include <type_traits>

namespace peer {
// Each address names a bound byte view, with its physical SRAM ownership.
struct Endpoint {
    uint64_t sram;
    uint64_t published;
    uint64_t extent;
    uint32_t device_id;
    uint32_t core_id;
    uint32_t sram_visible;
    uint32_t reserved;
};
static_assert(std::is_standard_layout_v<Endpoint> && std::is_trivially_copyable_v<Endpoint>);
static_assert(sizeof(Endpoint) == 40);
static_assert(offsetof(Endpoint, device_id) == 24);
static_assert(offsetof(Endpoint, core_id) == 28);

// External senders carry a 24-bit transfer size, a full SRAM offset and an 8-bit Core ID.
struct SendTarget {
    uint32_t bytes, notify_off, dst_core;

    constexpr bool fits() const { return bytes <= 0xffffffu && dst_core <= 0xffu; }
    constexpr uint64_t pack() const { return bytes | (uint64_t(notify_off) << 24) | (uint64_t(dst_core) << 56); }
    static constexpr SendTarget unpack(uint64_t word) {
        return {uint32_t(word & 0xffffffu), uint32_t(word >> 24), uint32_t(word >> 56)};
    }
};
static_assert([] {
    constexpr auto target = SendTarget::unpack(SendTarget{48, 0x08000100u, 90}.pack());
    return target.bytes == 48 && target.notify_off == 0x08000100u && target.dst_core == 90;
}());

// The transport is a byte Tensor; native slicing checks the resulting bounds.
template <class Tensor>
inline auto publication_slot(const Tensor &transport, unsigned rank, uint64_t slot_bytes) {
    return transport.slice(0, uint64_t(rank) * slot_bytes, (uint64_t(rank) + 1) * slot_bytes);
}
}  // namespace peer
