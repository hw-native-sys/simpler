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

#include "host_build_graph/runtime_types.h"
#include "scheduler/argument_metadata.h"

namespace simpler::percounter {

inline constexpr size_t calendar_argument_copy_region_bytes(CalendarArgumentPrefetch prefetch) {
    return (CALENDAR_DISPATCH_REPLICAS - 1) * calendar_argument_copy_bytes(prefetch);
}

// Reserve all copies before writing. The Host stages bytes at a different
// address from the one the kernel uses. AICPU writes directly to device memory.
inline bool calendar_copy_arguments(
    uint8_t *write_base, uint64_t device_base, uint64_t capacity, uint64_t &cursor, const TaskPayload &payload,
    uint64_t &first_copy_address
) {
    const auto tensors = static_cast<uint32_t>(payload.tensor_count);
    const auto scalars = static_cast<uint32_t>(payload.scalar_count);
    if (!kernel_argument_counts_valid(tensors, scalars) || cursor > capacity) return false;
    if (!tensors && !scalars) {
        first_copy_address = 0;
        return true;
    }
    const auto prefetch = calendar_argument_prefetch(tensors, scalars, 0);
    const auto bytes = calendar_argument_copy_region_bytes(prefetch);
    if (bytes > capacity - cursor || !write_base || !device_base || capacity > UINT64_MAX - device_base) return false;

    const auto *descriptors = payload.tensor_data();
    const auto *values = payload.scalar_data();
    const auto stride = calendar_argument_copy_bytes(prefetch);
    for (uint32_t n = 0; n < CALENDAR_DISPATCH_REPLICAS - 1; ++n) {
        const uint64_t offset = cursor + n * stride;
        auto *destination = write_base + offset;
        if (tensors) std::memcpy(destination, descriptors, prefetch.tensor_bytes);
        const KernelArgumentVector replica(
            reinterpret_cast<uint64_t *>(destination + prefetch.tensor_bytes), tensors, scalars
        );
        replica.write_tensor_addresses(device_base + offset, sizeof(*descriptors));
        replica.copy_scalars(values, scalars);
        replica.clear_padding(scalars);
    }
    first_copy_address = device_base + cursor + prefetch.tensor_bytes;
    cursor += bytes;
    return true;
}

}  // namespace simpler::percounter
