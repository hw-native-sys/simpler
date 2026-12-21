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
#include <type_traits>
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
struct GroupPort {
    void *context{};
    uint32_t (*rank)(void *, uint64_t task, uint32_t, uint32_t, uint32_t){};
    uint32_t (*size)(void *, uint64_t task, uint32_t){};
    GroupMember (*member)(void *, uint64_t task, uint32_t, uint32_t){};
    void (*sync)(void *, uint64_t task, uint32_t, uint32_t, uint32_t){};
    void (*abort)(void *, const char *){};
    void (*depart)(void *, uint64_t task, uint32_t group_mask, uint32_t core, uint32_t pe){};
};
struct BlockGroupPort {
    void *context{};
    uint32_t rank{}, size{};
    void (*sync)(void *, uint32_t){};
};
static_assert(std::is_trivially_copyable_v<GroupPort> && std::is_standard_layout_v<GroupPort>);
static_assert(std::is_trivially_copyable_v<BlockGroupPort> && std::is_standard_layout_v<BlockGroupPort>);
}  // namespace wse
