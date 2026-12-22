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
#include <type_traits>

#include "task_interface/callable_protocol.h"
#include "task_interface/task_args.h"
#include "task_interface/tensor_geometry.h"

#if defined(__clang__) || defined(__GNUC__)
#define SIMPLER_TMR_COLD_NOINLINE __attribute__((noinline, cold))
#define SIMPLER_TMR_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define SIMPLER_TMR_COLD_NOINLINE
#define SIMPLER_TMR_UNLIKELY(x) (x)
#endif

namespace simpler::tmr {

namespace detail {

inline bool u64_mul_overflow(uint64_t a, uint64_t b, uint64_t *out) noexcept {
#if defined(__clang__) || defined(__GNUC__)
    return __builtin_mul_overflow(a, b, out);
#else
    if (a != 0 && b > UINT64_MAX / a) return true;
    *out = a * b;
    return false;
#endif
}

inline bool u64_add_overflow(uint64_t a, uint64_t b, uint64_t *out) noexcept {
#if defined(__clang__) || defined(__GNUC__)
    return __builtin_add_overflow(a, b, out);
#else
    if (a > UINT64_MAX - b) return true;
    *out = a + b;
    return false;
#endif
}

SIMPLER_TMR_COLD_NOINLINE inline uint64_t empty_tensor_extent(const ChipTensor &input) noexcept {
    return input.extent_elem();
}

inline bool validate_entry_tensor(const ChipTensor &input, uint64_t &extent_out) noexcept {
    const uint64_t element_bytes = get_element_size(input.dtype);
    if (SIMPLER_TMR_UNLIKELY(
            input.address_space != AddressSpace::DEVICE || element_bytes == 0 || input.ndims == 0 ||
            input.ndims > MAX_TENSOR_DIMS
        ))
        return false;
    bool empty = false;
    for (uint32_t i = 0; i < input.ndims; ++i)
        empty |= input.shapes[i] == 0;
    if (SIMPLER_TMR_UNLIKELY(empty)) {
        extent_out = empty_tensor_extent(input);
        return true;
    }
    static_assert(
        sizeof(input.shapes[0]) <= sizeof(uint32_t) && sizeof(input.strides[0]) <= sizeof(uint32_t),
        "uint64_t product of 32-bit shape and stride cannot overflow"
    );
    uint64_t elements = 1;
    uint64_t extent = 1;
    for (uint32_t i = 0; i < input.ndims; ++i) {
        if (SIMPLER_TMR_UNLIKELY(input.strides[i] == 0)) return false;
        if (SIMPLER_TMR_UNLIKELY(u64_mul_overflow(elements, static_cast<uint64_t>(input.shapes[i]), &elements)))
            return false;
        const uint64_t term = static_cast<uint64_t>(input.shapes[i] - 1) * static_cast<uint64_t>(input.strides[i]);
        if (SIMPLER_TMR_UNLIKELY(u64_add_overflow(extent, term, &extent))) return false;
    }
    uint64_t total_bytes = 0;
    uint64_t end_addr = 0;
    uint64_t end_elem = 0;
    uint64_t req_bytes = 0;
    if (SIMPLER_TMR_UNLIKELY(
            u64_mul_overflow(elements, element_bytes, &total_bytes) || input.buffer.addr == 0 ||
            u64_add_overflow(input.buffer.addr, input.buffer.size, &end_addr) ||
            u64_add_overflow(input.start_offset, extent, &end_elem) ||
            u64_mul_overflow(end_elem, element_bytes, &req_bytes) || req_bytes > input.buffer.size
        ))
        return false;
    extent_out = extent;
    return true;
}

template <typename RuntimeTensor>
inline void fill_runtime_tensor_from_validated(const ChipTensor &input, uint64_t extent, RuntimeTensor &out) noexcept {
    static_assert(
        offsetof(RuntimeTensor, extent_elem_cache) == 64 &&
            offsetof(RuntimeTensor, strides) + sizeof(out.strides) == offsetof(RuntimeTensor, parallel_group) &&
            offsetof(RuntimeTensor, parallel_group) + sizeof(out.parallel_group) == offsetof(RuntimeTensor, _pad_cl2) &&
            offsetof(RuntimeTensor, _pad_cl2) + sizeof(out._pad_cl2) == sizeof(RuntimeTensor) &&
            sizeof(out._pad_cl2) == 32,
        "fill_runtime_tensor_from_validated must stay aligned with RuntimeTensor fields"
    );
    using OwnerTaskId = decltype(out.owner_task_id);
    out.buffer = input.buffer;
    out.owner_task_id = OwnerTaskId::invalid();
    out.start_offset = input.start_offset;
    out.version = 0;
    out.parallel_group = 0;
    out.ndims = input.ndims;
    out.dtype = input.dtype;
    out.manual_dep = false;
    out.address_space = input.address_space;
    uint64_t expected = 1;
    bool contig = true;
    for (int32_t i = static_cast<int32_t>(input.ndims) - 1; i >= 0; --i) {
        out.shapes[i] = input.shapes[i];
        out.strides[i] = input.strides[i];
        if (!tensor_stride_is_contiguous(input.shapes[i], input.strides[i], expected)) contig = false;
        expected *= input.shapes[i];
    }
    for (uint32_t i = input.ndims; i < MAX_TENSOR_DIMS; ++i) {
        out.shapes[i] = 0;
        out.strides[i] = 0;
    }
    out.is_contiguous = contig;
    out.extent_elem_cache = extent;
    // _pad_cl2 is reserved padding and is never semantically read, matching Tensor::init_from().
}

template <typename EntryArgs>
SIMPLER_TMR_COLD_NOINLINE inline bool rollback_entry_tensors(EntryArgs *output, uint32_t written) noexcept {
    using RuntimeTensor = std::remove_reference_t<decltype(output->tensors_[0])>;
    for (uint32_t j = 0; j < written; ++j)
        output->tensors_[j] = RuntimeTensor{};
    return false;
}

template <typename EntryArgs>
SIMPLER_TMR_COLD_NOINLINE inline bool consume_entry_payload_populated(
    const unsigned char *source, uint32_t tensor_count, uint32_t scalar_count, EntryArgs *output
) noexcept {
    // Validate the whole packet before replacing live slots. Recomputing the extent on the second pass
    // keeps stack usage independent of the argument capacity.
    for (uint32_t i = 0; i < tensor_count; ++i) {
        ChipTensor tensor{};
        std::memcpy(&tensor, source + i * sizeof(tensor), sizeof(tensor));
        uint64_t extent = 0;
        if (!validate_entry_tensor(tensor, extent)) return false;
    }
    for (uint32_t i = 0; i < tensor_count; ++i) {
        ChipTensor tensor{};
        std::memcpy(&tensor, source + i * sizeof(tensor), sizeof(tensor));
        fill_runtime_tensor_from_validated(tensor, tensor.extent_elem(), output->tensors_[i]);
    }
    if (scalar_count != 0)
        std::memcpy(output->scalars_, source + tensor_count * sizeof(ChipTensor), scalar_count * sizeof(uint64_t));
    output->tensor_count_ = static_cast<int32_t>(tensor_count);
    output->scalar_count_ = static_cast<int32_t>(scalar_count);
    return true;
}

}  // namespace detail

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
    return registered.tensor_count == tensors && registered.scalar_count == scalars;
}

inline bool normalize_entry_tensor(const ChipTensor &input, ChipTensor *output) noexcept {
    uint64_t extent = 0;
    if (output == nullptr || !detail::validate_entry_tensor(input, extent)) return false;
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

// On failure, previously admitted storage is unchanged and empty storage rolls
// back any written tensor slots while keeping counts at zero.
template <typename EntryArgs>
inline bool
consume_entry_payload(const void *payload, size_t bytes, const EntryCallableIdentity &identity, EntryArgs *output) {
    if (SIMPLER_TMR_UNLIKELY(
            (payload == nullptr && bytes != 0) || output == nullptr || !valid_entry_identity(identity) ||
            bytes != entry_payload_bytes(identity.tensor_count, identity.scalar_count)
        ))
        return false;
    const auto *source = static_cast<const unsigned char *>(payload);
    if (SIMPLER_TMR_UNLIKELY(output->tensor_count_ != 0 || output->scalar_count_ != 0))
        return detail::consume_entry_payload_populated(source, identity.tensor_count, identity.scalar_count, output);
    for (uint32_t i = 0; i < identity.tensor_count; ++i) {
        ChipTensor tensor{};
        std::memcpy(&tensor, source + i * sizeof(tensor), sizeof(tensor));
        uint64_t extent = 0;
        if (SIMPLER_TMR_UNLIKELY(!detail::validate_entry_tensor(tensor, extent)))
            return detail::rollback_entry_tensors(output, i);
        detail::fill_runtime_tensor_from_validated(tensor, extent, output->tensors_[i]);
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

#undef SIMPLER_TMR_COLD_NOINLINE
#undef SIMPLER_TMR_UNLIKELY
