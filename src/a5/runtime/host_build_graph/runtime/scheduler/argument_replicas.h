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

namespace simpler::percounter {

// Each copy places contiguous descriptors immediately before its kernel argument vector.
inline constexpr size_t calendar_argument_copy_bytes(CalendarArgumentPrefetch prefetch) {
    return prefetch.argument_bytes == 0 ?
               0 :
               prefetch.tensor_bytes + ((size_t{prefetch.argument_bytes} + 127) & ~size_t{127});
}

inline constexpr size_t calendar_argument_copy_bytes(uint32_t tensors, uint32_t scalars) {
    return calendar_argument_copy_bytes(calendar_argument_prefetch(tensors, scalars, 0));
}

inline void calendar_copy_arguments(
    uint8_t *destination, uint64_t device_address, const simpler::hbg::Tensor *descriptors, const uint64_t *arguments,
    uint32_t tensors, uint32_t scalars
) {
    const size_t descriptor_bytes = size_t{tensors} * sizeof(*descriptors);
    if (tensors != 0) std::memcpy(destination, descriptors, descriptor_bytes);
    auto *slots = reinterpret_cast<uint64_t *>(destination + descriptor_bytes);
    uint64_t tensor_address = device_address;
    for (uint32_t i = 0; i < tensors; ++i) {
        slots[i] = tensor_address;
        tensor_address += sizeof(*descriptors);
    }
    if (scalars != 0) std::memcpy(slots + tensors, arguments + tensors, size_t{scalars} * sizeof(*slots));
    const size_t used = size_t{tensors} + scalars;
    const size_t used_bytes = used * sizeof(*slots);
    const size_t padding = calendar_argument_copy_bytes(tensors, scalars) - descriptor_bytes - used_bytes;
    if (padding) std::memset(slots + used, 0, padding);
}

}  // namespace simpler::percounter
