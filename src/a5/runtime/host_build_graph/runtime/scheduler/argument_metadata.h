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

#include "kernel_args.h"
#include "host_build_graph/tensor.h"
#include "scheduler/wire_types.h"
#include "scheduler/scheduler_graph.h"

namespace simpler::percounter {

inline constexpr CalendarArgumentPrefetch
calendar_argument_prefetch(uint32_t tensor_count, uint32_t scalar_count, uint32_t tensor_distance) {
    constexpr uint32_t line = CALENDAR_PREFETCH_LINE_BYTES;
    static_assert(CHIP_ALIGN_SIZE == line && sizeof(simpler::hbg::Tensor) % line == 0);
    static_assert(
        MAX_TENSOR_ARGS * sizeof(simpler::hbg::Tensor) <= UINT16_MAX &&
        kernel_argument_words(MAX_TENSOR_ARGS, MAX_SCALAR_ARGS) * sizeof(uint64_t) <= UINT16_MAX
    );
    const auto argument_bytes =
        tensor_count || scalar_count ? kernel_argument_words(tensor_count, scalar_count) * sizeof(uint64_t) : 0;
    const uint32_t tensor_bytes = tensor_count * sizeof(simpler::hbg::Tensor);
    return {tensor_distance, static_cast<uint16_t>(argument_bytes), static_cast<uint16_t>(tensor_bytes)};
}

// Each argument copy places its Tensor descriptors immediately before its vector.
inline constexpr size_t calendar_argument_copy_bytes(CalendarArgumentPrefetch prefetch) {
    return size_t{prefetch.tensor_bytes} + prefetch.argument_bytes;
}

// The upload can have a shorter stride than the execution table. Only inline
// waits move with the dispatch. A nonzero first_copy points past the descriptors.
inline void emit_calendar_dispatches(
    void *first_record, uint32_t write_stride, uint32_t execution_offset, uint32_t execution_stride,
    CalendarDispatch &dispatch, bool inline_wait, CalendarArgumentPrefetch prefetch, uint64_t first_copy
) {
    auto *out = static_cast<uint8_t *>(first_record);
    dispatch.prefetch_word = calendar_argument_prefetch_word(prefetch);
    const uint32_t first_wait =
        inline_wait ? execution_offset + offsetof(CalendarDispatch, inline_wait) : dispatch.waits_offset;
    dispatch.waits_offset = first_wait;
    std::memcpy(out, &dispatch, sizeof(dispatch));
    size_t copy_stride = 0;
    if (first_copy) {
        copy_stride = calendar_argument_copy_bytes(prefetch);
        prefetch.tensor_distance = prefetch.tensor_bytes;
        dispatch.prefetch_word = calendar_argument_prefetch_word(prefetch);
    }
    // Update only the destination so each copy can read the same cache line
    // without an intervening partial store to the source.
    for (uint32_t r = 1; r < CALENDAR_DISPATCH_REPLICAS; ++r) {
        auto *replica = out + r * write_stride;
        std::memcpy(replica, &dispatch, sizeof(dispatch));
        if (inline_wait) {
            const uint32_t wait_offset = first_wait + r * execution_stride;
            std::memcpy(replica + offsetof(CalendarDispatch, waits_offset), &wait_offset, sizeof(wait_offset));
        }
        if (first_copy) {
            const uint64_t args_address = first_copy + (r - 1) * copy_stride;
            std::memcpy(replica + offsetof(CalendarDispatch, args_address), &args_address, sizeof(args_address));
        }
    }
}

// Validate the kernel argument binding before inserting it in the calendar.
inline SchedulerGraphResult percounter_prepare_argument_metadata(
    PercounterCounter &counter, const uint64_t *functions, uint32_t mask, uint64_t arguments_address,
    const uint64_t *arguments, uint32_t tensor_count, uint32_t scalar_count
) {
    if (functions == nullptr || (mask & ~7U) != 0 || !kernel_argument_counts_valid(tensor_count, scalar_count) ||
        ((mask != 0 || tensor_count + scalar_count != 0) &&
         (arguments_address == 0 || arguments_address % CALENDAR_PREFETCH_LINE_BYTES != 0 ||
          arguments_address > UINT64_MAX - kernel_argument_words(tensor_count, scalar_count) * sizeof(uint64_t))))
        return SchedulerGraphResult::INVALID_ARGUMENTS;
    for (uint32_t lane = 0; lane < PLATFORM_CORES_PER_BLOCKDIM; ++lane)
        if ((mask & (1U << lane)) && functions[lane] == 0) return SchedulerGraphResult::INVALID_CALLABLE;
    counter.arguments_address = arguments_address;
    // An in-packet vector gets its distance from the packed layout.
    // A separate working vector uses args[0] across address spaces.
    const uint32_t distance =
        tensor_count == 0 || !arguments ? 0 : static_cast<uint32_t>(arguments_address - arguments[0]);
    counter.prefetch = calendar_argument_prefetch(tensor_count, scalar_count, distance);
    for (uint32_t lane = 0; lane < PLATFORM_CORES_PER_BLOCKDIM; ++lane)
        counter.function_addresses[lane] = functions[lane];
    return SchedulerGraphResult::OK;
}

}  // namespace simpler::percounter
