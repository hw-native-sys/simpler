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

inline constexpr uint64_t calendar_argument_copy_region_bytes(uint32_t tensors, uint32_t scalars) {
    return (CALENDAR_DISPATCH_REPLICAS - 1) * calendar_argument_copy_bytes(tensors, scalars);
}

// Reserve all copies before writing. The Host stages bytes at a different
// address from the one the kernel uses. AICPU writes directly to device memory.
inline bool calendar_copy_arguments(
    uint8_t *write_base, uint64_t device_base, uint64_t capacity, uint64_t &cursor, const TaskPayload &payload,
    uint64_t &first_copy_address
) {
    if (!kernel_argument_counts_valid(payload.tensor_count, payload.scalar_count) || cursor > capacity) return false;
    const auto tensors = static_cast<uint32_t>(payload.tensor_count);
    const auto scalars = static_cast<uint32_t>(payload.scalar_count);
    if (!tensors && !scalars) {
        first_copy_address = 0;
        return true;
    }
    const auto bytes = calendar_argument_copy_region_bytes(tensors, scalars);
    if (bytes > capacity - cursor || !write_base || !device_base || capacity > UINT64_MAX - device_base ||
        capacity > UINTPTR_MAX - reinterpret_cast<uintptr_t>(write_base) || (device_base + cursor) % CHIP_ALIGN_SIZE)
        return false;

    const auto *descriptors = payload.tensor_data();
    const auto *values = payload.scalar_data();
    if ((tensors && !descriptors) || (scalars && !values)) return false;
    const auto stride = calendar_argument_copy_bytes(tensors, scalars);
    const uint64_t tensor_bytes = uint64_t{tensors} * sizeof(*descriptors);
    for (uint32_t n = 0; n < CALENDAR_DISPATCH_REPLICAS - 1; ++n) {
        const uint64_t offset = cursor + n * stride;
        auto *destination = write_base + offset;
        if (tensors) std::memcpy(destination, descriptors, tensor_bytes);
        const KernelArgumentVector replica(reinterpret_cast<uint64_t *>(destination + tensor_bytes), tensors, scalars);
        replica.write_tensor_addresses(device_base + offset, sizeof(*descriptors));
        replica.copy_scalars(values, scalars);
        replica.clear_padding(scalars);
    }
    first_copy_address = device_base + cursor + tensor_bytes;
    cursor += bytes;
    return true;
}

}  // namespace simpler::percounter
