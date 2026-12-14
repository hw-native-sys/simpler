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

#include "scheduler/argument_metadata.h"
#include "host_build_graph/tensor_fields.h"

namespace simpler::percounter {

// Each copy places contiguous descriptors immediately before its kernel argument vector.
inline constexpr size_t calendar_argument_copy_bytes(uint32_t tensor_count) {
    static_assert(alignof(DispatchPayload) == 64 && simpler::hbg::KERNEL_TENSOR_BYTES == 64);
    return size_t{tensor_count} * simpler::hbg::KERNEL_TENSOR_BYTES + sizeof(DispatchPayload);
}

inline void calendar_copy_arguments(
    uint8_t *destination, uint64_t device_address, const void *descriptors, const uint64_t *arguments, uint32_t tensors,
    uint32_t scalars
) {
    const size_t descriptor_bytes = size_t{tensors} * simpler::hbg::KERNEL_TENSOR_BYTES;
    if (tensors != 0) std::memcpy(destination, descriptors, descriptor_bytes);
    auto *slots = reinterpret_cast<uint64_t *>(destination + descriptor_bytes);
    for (uint32_t i = 0; i < tensors; ++i)
        slots[i] = device_address + size_t{i} * simpler::hbg::KERNEL_TENSOR_BYTES;
    if (scalars != 0) std::memcpy(slots + tensors, arguments + tensors, size_t{scalars} * sizeof(*slots));
    const size_t used = tensors + scalars;
    std::memset(slots + used, 0, sizeof(DispatchPayload) - used * sizeof(*slots));
}

}  // namespace simpler::percounter
