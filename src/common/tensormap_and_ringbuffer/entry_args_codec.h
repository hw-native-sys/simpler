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

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include "task_interface/callable_protocol.h"
#include "task_interface/task_args.h"

namespace simpler::tmr {

struct EntryCallableIdentity {
    int32_t callable_id{-1};
    uint64_t generation{0};
    uint32_t tensor_count{0};
    uint32_t scalar_count{0};
};

inline bool valid_callable_residency(const EntryCallableIdentity &identity) noexcept {
    return identity.callable_id >= 0 && identity.callable_id < MAX_REGISTERED_CALLABLE_IDS && identity.generation != 0;
}

inline bool valid_entry_identity(const EntryCallableIdentity &identity) noexcept {
    return valid_callable_residency(identity) && identity.tensor_count <= CHIP_MAX_TENSOR_ARGS &&
           identity.scalar_count <= CHIP_MAX_SCALAR_ARGS;
}

// A Program registration is unconstrained; its bound entry values are
// capacity-checked and the SO's config validates its required arguments.
// Kernel registrations keep their exact original signature contract.
inline bool
registered_entry_counts_match(const EntryCallableIdentity &registered, uint32_t tensors, uint32_t scalars) noexcept {
    if (!valid_callable_residency(registered) || tensors > CHIP_MAX_TENSOR_ARGS || scalars > CHIP_MAX_SCALAR_ARGS)
        return false;
    if (registered.tensor_count == TMR_UNCONSTRAINED_ENTRY_COUNT &&
        registered.scalar_count == TMR_UNCONSTRAINED_ENTRY_COUNT)
        return true;
    return valid_entry_identity(registered) &&
           registered.tensor_count + registered.scalar_count <= CHIP_MAX_TENSOR_ARGS &&
           registered.tensor_count == tensors && registered.scalar_count == scalars;
}

inline bool normalize_entry_tensor(const ChipTensor &input, ChipTensor *output) noexcept {
    const uint64_t element_bytes = get_element_size(input.dtype);
    if (output == nullptr || input.address_space != AddressSpace::DEVICE || element_bytes == 0 || input.ndims == 0 ||
        input.ndims > MAX_TENSOR_DIMS)
        return false;
    bool empty = false;
    for (uint32_t i = 0; i < input.ndims; ++i)
        empty |= input.shapes[i] == 0;
    if (!empty) {
        const uint64_t limit = std::numeric_limits<uint64_t>::max();
        uint64_t elements = 1;
        uint64_t extent = 1;
        for (uint32_t i = 0; i < input.ndims; ++i) {
            if (input.strides[i] == 0 || elements > limit / input.shapes[i]) return false;
            elements *= input.shapes[i];
            const uint64_t term = static_cast<uint64_t>(input.shapes[i] - 1) * input.strides[i];
            if (term > limit - extent) return false;
            extent += term;
        }
        if (elements > limit / element_bytes || input.buffer.addr == 0 ||
            input.buffer.size > limit - input.buffer.addr || input.start_offset > limit - extent ||
            input.start_offset + extent > input.buffer.size / element_bytes)
            return false;
    }
    ChipTensor normalized{};
    normalized.buffer = input.buffer;
    normalized.start_offset = input.start_offset;
    normalized.ndims = input.ndims;
    normalized.dtype = input.dtype;
    normalized.address_space = input.address_space;
    for (uint32_t i = 0; i < input.ndims; ++i) {
        normalized.shapes[i] = input.shapes[i];
        normalized.strides[i] = input.strides[i];
    }
    *output = normalized;
    return true;
}

// The launch payload owns descriptors and scalar bits; DEVICE storage is borrowed.
inline constexpr size_t entry_payload_bytes(uint32_t tensors, uint32_t scalars) {
    return size_t(tensors) * sizeof(ChipTensor) + size_t(scalars) * sizeof(uint64_t);
}

// Validation completes before any invocation storage is changed.
template <typename EntryArgs>
inline bool
consume_entry_payload(const void *payload, size_t bytes, const EntryCallableIdentity &identity, EntryArgs *output) {
    if ((payload == nullptr && bytes != 0) || output == nullptr || !valid_entry_identity(identity) ||
        bytes != entry_payload_bytes(identity.tensor_count, identity.scalar_count))
        return false;
    const auto *source = static_cast<const unsigned char *>(payload);
    for (uint32_t i = 0; i < identity.tensor_count; ++i) {
        ChipTensor tensor{};
        ChipTensor normalized{};
        std::memcpy(&tensor, source + i * sizeof(tensor), sizeof(tensor));
        if (!normalize_entry_tensor(tensor, &normalized)) return false;
    }
    for (uint32_t i = 0; i < identity.tensor_count; ++i) {
        ChipTensor tensor{};
        ChipTensor normalized{};
        std::memcpy(&tensor, source + i * sizeof(tensor), sizeof(tensor));
        normalize_entry_tensor(tensor, &normalized);
        using RuntimeTensor = std::remove_reference_t<decltype(output->tensors_[i])>;
        output->tensors_[i] = RuntimeTensor::from_boundary(normalized);
    }
    if (identity.scalar_count != 0)
        std::memcpy(
            output->scalars_, source + identity.tensor_count * sizeof(ChipTensor),
            identity.scalar_count * sizeof(uint64_t)
        );
    output->tensor_count_ = static_cast<int32_t>(identity.tensor_count);
    output->scalar_count_ = static_cast<int32_t>(identity.scalar_count);
    return true;
}

}  // namespace simpler::tmr
