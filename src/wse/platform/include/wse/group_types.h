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
#include <cstdint>
#include <type_traits>
namespace wse {
inline constexpr uint32_t GROUP_WAIT_SECONDS = 15;
inline constexpr uint32_t GROUP_REGION_CORES = 36;
inline constexpr uint32_t LOCAL_GROUPS_PER_REGION = 16;
inline constexpr uint32_t CROSS_GROUP_COUNT = 8;
static_assert(MAX_CORE_COUNT % GROUP_REGION_CORES == 0);
inline constexpr uint32_t LOCAL_GROUP_COUNT = MAX_CORE_COUNT / GROUP_REGION_CORES * LOCAL_GROUPS_PER_REGION;
}  // namespace wse
// Logical IDs are independent of physical slot numbers.
inline constexpr uint32_t WSE_GROUP_COUNT = wse::LOCAL_GROUP_COUNT + wse::CROSS_GROUP_COUNT;

namespace wse {
// A program declares members within its executing Device, in rank order.
struct GroupMember {
    uint32_t core_id, pe_id;
};
static_assert(std::is_trivially_copyable_v<GroupMember> && std::is_standard_layout_v<GroupMember>);
// Admission and the serialized launch image also track physical ownership.
struct GroupEndpoint {
    uint32_t device_id, core_id, pe_id;
};
static_assert(std::is_trivially_copyable_v<GroupEndpoint> && std::is_standard_layout_v<GroupEndpoint>);
struct GroupPool {
    uint32_t begin, count;
};
inline GroupPool group_pool(const GroupEndpoint *members, uint32_t count) {
    const auto region = members[0].core_id / GROUP_REGION_CORES;
    for (uint32_t i = 1; i < count; ++i) {
        if (members[i].device_id != members[0].device_id || members[i].core_id / GROUP_REGION_CORES != region)
            return {LOCAL_GROUP_COUNT, CROSS_GROUP_COUNT};
    }
    return {region * LOCAL_GROUPS_PER_REGION, LOCAL_GROUPS_PER_REGION};
}
struct GroupPort {
    void *context{};
    uint32_t (*rank)(void *, uint64_t task, uint32_t, uint32_t, uint32_t){};
    uint32_t (*size)(void *, uint64_t task, uint32_t){};
    GroupEndpoint (*member)(void *, uint64_t task, uint32_t, uint32_t){};
    void (*sync)(void *, uint64_t task, uint32_t, uint32_t, uint32_t){};
    void (*abort)(void *, const char *){};
    void (*depart)(void *, uint64_t task, uint32_t core, uint32_t pe){};
};
struct BlockGroupPort {
    void *context{};
    uint32_t rank{}, size{};
    void (*sync)(void *, uint32_t){};
};
static_assert(std::is_trivially_copyable_v<GroupPort> && std::is_standard_layout_v<GroupPort>);
static_assert(std::is_trivially_copyable_v<BlockGroupPort> && std::is_standard_layout_v<BlockGroupPort>);
}  // namespace wse
