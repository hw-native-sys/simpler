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

#include "dispatch_payload.h"
#include "host_build_graph/tensor.h"
#include "scheduler/wire_types.h"
#include "scheduler/scheduler_graph.h"

namespace simpler::percounter {

inline constexpr CalendarArgumentPrefetch
calendar_argument_prefetch(uint32_t tensor_count, uint32_t scalar_count, uint32_t tensor_distance) {
    constexpr uint32_t line = CALENDAR_PREFETCH_LINE_BYTES;
    static_assert(alignof(DispatchPayload) == line && sizeof(simpler::hbg::Tensor) % line == 0);
    static_assert(
        MAX_TENSOR_ARGS * sizeof(simpler::hbg::Tensor) <= UINT16_MAX && sizeof(DispatchPayload) <= UINT16_MAX
    );
    const uint32_t argument_bytes = (tensor_count + scalar_count) * sizeof(uint64_t);
    const uint32_t tensor_bytes = tensor_count * sizeof(simpler::hbg::Tensor);
    return {
        tensor_distance, static_cast<uint16_t>((argument_bytes + line - 1) & ~(line - 1)),
        static_cast<uint16_t>(tensor_bytes)
    };
}

// Validate the kernel argument binding before inserting it in the calendar.
inline SchedulerGraphResult percounter_prepare_argument_metadata_with_tensor_base(
    PercounterCounter &counter, const uint64_t *functions, uint32_t mask, uint64_t arguments_address,
    uint64_t first_tensor_address, uint32_t tensor_count, uint32_t scalar_count
) {
    if (functions == nullptr || (mask & ~7U) != 0 || tensor_count > MAX_TENSOR_ARGS || scalar_count > MAX_SCALAR_ARGS ||
        tensor_count + scalar_count > SPMD_LOCAL_CONTEXT_INDEX ||
        ((mask != 0 || tensor_count + scalar_count != 0) &&
         (arguments_address == 0 || arguments_address % alignof(DispatchPayload) != 0 ||
          arguments_address > UINT64_MAX - sizeof(DispatchPayload))))
        return SchedulerGraphResult::INVALID_ARGUMENTS;
    for (uint32_t lane = 0; lane < PLATFORM_CORES_PER_BLOCKDIM; ++lane)
        if ((mask & (1U << lane)) && functions[lane] == 0) return SchedulerGraphResult::INVALID_CALLABLE;
    counter.arguments_address = arguments_address;
    // The descriptor pool precedes the argument vectors in the same 32-bit image.
    const uint32_t distance = tensor_count == 0 ? 0 : static_cast<uint32_t>(arguments_address - first_tensor_address);
    counter.prefetch = calendar_argument_prefetch(tensor_count, scalar_count, distance);
    for (uint32_t lane = 0; lane < PLATFORM_CORES_PER_BLOCKDIM; ++lane)
        counter.function_addresses[lane] = functions[lane];
    return SchedulerGraphResult::OK;
}

inline SchedulerGraphResult percounter_prepare_argument_metadata(
    PercounterCounter &counter, const uint64_t *functions, uint32_t mask, uint64_t arguments_address,
    const DispatchPayload &arguments, uint32_t tensor_count, uint32_t scalar_count
) {
    return percounter_prepare_argument_metadata_with_tensor_base(
        counter, functions, mask, arguments_address, tensor_count == 0 ? 0 : arguments.args[0], tensor_count,
        scalar_count
    );
}

}  // namespace simpler::percounter
