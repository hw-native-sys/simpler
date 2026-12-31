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

#include <cstring>
#include <new>
#include <type_traits>

#include "dispatch_payload.h"
#include "host_build_graph/shared_memory.h"

namespace simpler::percounter {

// Only packets exceeding the RTS relocation count need ordinary GM slots.
// A Graph shell always needs writable execution state.
struct CalendarBoundArgs {
    DispatchPayload arguments;
    DispatchPredicate predicate;
};
static_assert(std::is_trivially_copyable_v<CalendarBoundArgs> && std::is_standard_layout_v<CalendarBoundArgs>);
union CalendarTaskBinding {
    CalendarBoundArgs ordinary;
    ChipTaskStorage graph;
};
static_assert(offsetof(CalendarBoundArgs, arguments) == 0);
static_assert(sizeof(SharedMemoryHeader) % alignof(CalendarTaskBinding) == 0);

inline constexpr uint64_t calendar_working_bytes(uint64_t tasks) {
    return sizeof(SharedMemoryHeader) + tasks * sizeof(CalendarTaskBinding);
}

// Build the ABI vector in writable memory. All tensor descriptors and
// source pools stay at their original, packet-relative addresses.
inline bool bind_calendar_launch_arguments(CalendarTaskBinding &binding, const ChipTaskStorage &source) {
    if (source.slot.task_kind == TaskKind::GRAPH) {
        auto *shell = new (&binding.graph) ChipTaskStorage{};
        shell->bind_initial_task(source);
        shell->slot.reset_execution_state();
        shell->payload.reset_execution_state();
        return true;
    }
    const auto &payload = source.payload;
    if (static_cast<uint32_t>(payload.tensor_count) > MAX_TENSOR_ARGS ||
        static_cast<uint32_t>(payload.scalar_count) > MAX_SCALAR_ARGS)
        return false;
    auto *bound = new (&binding.ordinary) CalendarBoundArgs;
    bound->predicate = payload.predicate;
    auto *args = bound->arguments.args;
    const auto *tensors = payload.tensor_data();
    for (int32_t j = 0; j < payload.tensor_count; ++j)
        args[j] = reinterpret_cast<uint64_t>(tensors + j);
    if (payload.scalar_count)
        std::memcpy(args + payload.tensor_count, payload.scalar_data(), payload.scalar_count * sizeof(uint64_t));
    return true;
}

}  // namespace simpler::percounter
