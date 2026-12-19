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
#include "wse/dma_types.h"
#include <cstdint>
#include <type_traits>
namespace wse {
struct GroupMember {
    uint32_t device_id, core_id, pe_id;
};
static_assert(std::is_trivially_copyable_v<GroupMember> && std::is_standard_layout_v<GroupMember>);
// Sender-authored write intervals used only for simulator overlap checks.
struct CollectiveBlock {
    uint32_t offset, bytes;
};
// Process-shared control state per group member. Only offsets cross processes.
struct CollectiveSlot {
    uint64_t published;
    uint64_t origin;
    uint32_t tag_id;
    uint64_t bytes;
    uint8_t kind, reduce, dtype, traffic;
    bool has_layout;
};
// Owned by one PE invocation. Drain before entering the caller's explicit
// barrier and join any outstanding worker before kernel departure.
struct CollectiveWork {
    void *state = nullptr;
    void (*drain)(void *, uint32_t) = nullptr;
    void (*destroy)(void *) = nullptr;
    ~CollectiveWork() {
        if (destroy) destroy(state);
    }
};
struct GroupPort {
    void *context{};
    uint32_t (*rank)(void *, uint64_t task, uint32_t, uint32_t, uint32_t){};
    uint32_t (*size)(void *, uint64_t task, uint32_t){};
    GroupMember (*member)(void *, uint64_t task, uint32_t, uint32_t){};
    void (*sync)(void *, uint64_t task, uint32_t, uint32_t, uint32_t){};
    void (*abort)(void *, const char *){};
    void (*depart)(void *, uint64_t task, uint32_t group_mask, uint32_t core, uint32_t pe){};
    CollectiveSlot *(*collective_slot)(void *, uint64_t task, uint32_t group, uint32_t rank){};
    CollectiveBlock *(*send_blocks)(void *, uint64_t task, uint32_t group, uint32_t rank){};
    void (*descriptor_ready)(void *, uint64_t task, uint32_t group, uint32_t rank, uint64_t epoch, bool publish){};
};
struct BlockGroupPort {
    void *context{};
    uint32_t rank{}, size{};
    void (*sync)(void *, uint32_t){};
};
static_assert(std::is_trivially_copyable_v<GroupPort> && std::is_standard_layout_v<GroupPort>);
static_assert(std::is_trivially_copyable_v<BlockGroupPort> && std::is_standard_layout_v<BlockGroupPort>);
}  // namespace wse
