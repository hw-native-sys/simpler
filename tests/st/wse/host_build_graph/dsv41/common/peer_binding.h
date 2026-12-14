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
};
static_assert(std::is_standard_layout_v<Endpoint> && std::is_trivially_copyable_v<Endpoint>);
static_assert(sizeof(Endpoint) == 32);
static_assert(offsetof(Endpoint, device_id) == 24);
static_assert(offsetof(Endpoint, core_id) == 28);

struct RouteObservation {
    uint64_t source_base;
    uint64_t source_extent;
    uint64_t relative;
    uint64_t address;
    uint64_t bytes;
    uint32_t source_device;
    uint32_t source_core;
    uint32_t consumer_device;
    uint32_t foreign;
};
static_assert(std::is_standard_layout_v<RouteObservation> && std::is_trivially_copyable_v<RouteObservation>);
static_assert(sizeof(RouteObservation) == 56);
// The transport is a byte Tensor; native slicing checks the resulting bounds.
template <class Tensor>
inline auto publication_slot(const Tensor &transport, unsigned rank, uint64_t slot_bytes) {
    return transport.slice(0, uint64_t(rank) * slot_bytes, (uint64_t(rank) + 1) * slot_bytes);
}
}  // namespace peer
