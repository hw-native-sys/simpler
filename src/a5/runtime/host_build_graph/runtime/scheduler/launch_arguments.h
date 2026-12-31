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

#include "kernel_args.h"
#include "host_build_graph/shared_memory.h"

namespace simpler::percounter {

// Shells keep their original task ids. Only launches exceeding the RTS table
// need space after the shells for writable argument vectors.
inline constexpr uint64_t calendar_working_bytes(uint64_t shell_slots, uint64_t fallback_argument_words = 0) {
    if (shell_slots > (UINT64_MAX - sizeof(SharedMemoryHeader)) / sizeof(ChipTaskStorage)) return 0;
    const uint64_t prefix = sizeof(SharedMemoryHeader) + shell_slots * sizeof(ChipTaskStorage);
    if (fallback_argument_words > (UINT64_MAX - prefix) / sizeof(uint64_t)) return 0;
    return prefix + fallback_argument_words * sizeof(uint64_t);
}

inline void bind_calendar_graph_shell(ChipTaskStorage &shell, const ChipTaskStorage &source) {
    new (&shell) ChipTaskStorage{};
    shell.bind_initial_task(source);
    shell.slot.reset_execution_state();
    shell.payload.reset_execution_state();
}

// Place each predicate at the end of its last cache line. The kernel
// argument prefix and the predicate can share a line without straddling it.
static_assert(sizeof(DispatchPredicate) <= CHIP_ALIGN_SIZE && sizeof(DispatchPredicate) % sizeof(uint64_t) == 0);
inline constexpr uint32_t CALENDAR_PREDICATE_WORDS = sizeof(DispatchPredicate) / sizeof(uint64_t);

inline uint32_t fallback_tail_words(const ChipTaskStorage &source) {
    return source.slot.task_attrs.has_predicate() ? CALENDAR_PREDICATE_WORDS : 0;
}

inline bool bind_calendar_launch_arguments(KernelArgumentPool &pool, uint64_t *storage, const ChipTaskStorage &source) {
    const auto &payload = source.payload;
    if (!kernel_argument_counts_valid(payload.tensor_count, payload.scalar_count)) return false;
    const uint32_t tail = fallback_tail_words(source);
    KernelArgumentVector args{};
    if (!pool.reserve(storage, args, payload.tensor_count, payload.scalar_count, tail)) return false;
    args.write_tensor_addresses(reinterpret_cast<uint64_t>(payload.tensor_data()), sizeof(simpler::hbg::Tensor));
    args.copy_scalars(payload.scalar_data(), payload.scalar_count);
    args.clear_padding(payload.scalar_count);
    if (tail) std::memcpy(args.next - tail, &payload.predicate, sizeof(payload.predicate));
    return true;
}

}  // namespace simpler::percounter
