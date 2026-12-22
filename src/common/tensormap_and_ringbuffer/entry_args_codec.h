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

// Switch avoids both get_element_size()'s 128B stack memcpy in the decode loop
// and STB_GNU_UNIQUE symbols from a block-scope static array in inline code.
inline uint64_t entry_element_bytes(DataType dtype) noexcept {
    static_assert(
        static_cast<size_t>(DataType::DATA_TYPE_NUM) == 16,
        "Update entry_element_bytes when DataType enum entries change"
    );
    switch (dtype) {
    case DataType::INT64:
    case DataType::UINT64:
        return 8;
    case DataType::FLOAT32:
    case DataType::INT32:
    case DataType::UINT32:
        return 4;
    case DataType::FLOAT16:
    case DataType::BFLOAT16:
    case DataType::INT16:
    case DataType::UINT16:
        return 2;
    case DataType::INT8:
    case DataType::UINT8:
    case DataType::BOOL:
    case DataType::FP8E4M3FN:
    case DataType::FP8E8M0:
    case DataType::FP4E2M1:
    case DataType::FP8E5M2:
        return 1;
    default:
        return 0;
    }
}

inline bool validate_entry_buffer_bounds(
    const PTOBufferHandle &buffer, uint64_t start_offset, uint64_t elements, uint64_t extent, uint64_t element_bytes
) noexcept {
    uint64_t total_bytes = 0;
    uint64_t end_addr = 0;
    uint64_t end_elem = 0;
    uint64_t req_bytes = 0;
    return !SIMPLER_TMR_UNLIKELY(
        u64_mul_overflow(elements, element_bytes, &total_bytes) || buffer.addr == 0 ||
        u64_add_overflow(buffer.addr, buffer.size, &end_addr) || u64_add_overflow(start_offset, extent, &end_elem) ||
        u64_mul_overflow(end_elem, element_bytes, &req_bytes) || req_bytes > buffer.size
    );
}

template <typename T>
inline T read_entry_field(const unsigned char *raw, size_t offset) noexcept {
    T value;
    std::memcpy(&value, raw + offset, sizeof(T));
    return value;
}

SIMPLER_TMR_COLD_NOINLINE inline uint64_t empty_tensor_extent(const ChipTensor &input) noexcept {
    return input.extent_elem();
}

inline bool validate_entry_tensor(const ChipTensor &input, uint64_t &extent_out) noexcept {
    const uint64_t element_bytes = entry_element_bytes(input.dtype);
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
    if (!validate_entry_buffer_bounds(input.buffer, input.start_offset, elements, extent, element_bytes)) return false;
    extent_out = extent;
    return true;
}

template <typename RuntimeTensor>
SIMPLER_TMR_COLD_NOINLINE inline void
fill_runtime_tensor_from_validated(const ChipTensor &input, uint64_t extent, RuntimeTensor &out) noexcept {
    static_assert(
        offsetof(RuntimeTensor, extent_elem_cache) == 64 &&
            offsetof(RuntimeTensor, strides) + sizeof(out.strides) == offsetof(RuntimeTensor, _pad_cl2) &&
            offsetof(RuntimeTensor, _pad_cl2) + sizeof(out._pad_cl2) == sizeof(RuntimeTensor) &&
            sizeof(out._pad_cl2) == 36,
        "fill_runtime_tensor_from_validated must stay aligned with RuntimeTensor fields"
    );
    using OwnerTaskId = decltype(out.owner_task_id);
    out.buffer = input.buffer;
    out.owner_task_id = OwnerTaskId::invalid();
    out.start_offset = input.start_offset;
    out.version = 0;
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

template <typename RuntimeTensor>
SIMPLER_TMR_COLD_NOINLINE inline void decode_empty_entry_tensor(const unsigned char *raw, RuntimeTensor &out) noexcept {
    ChipTensor input{};
    std::memcpy(&input, raw, sizeof(input));
    fill_runtime_tensor_from_validated(input, empty_tensor_extent(input), out);
}

template <typename RuntimeTensor>
SIMPLER_TMR_COLD_NOINLINE inline bool
fallback_if_empty_entry_tensor(const unsigned char *raw, uint32_t ndims, RuntimeTensor &out) noexcept {
    for (uint32_t i = 0; i < ndims; ++i) {
        if (read_entry_field<uint32_t>(raw, offsetof(ChipTensor, shapes) + i * sizeof(uint32_t)) == 0) {
            decode_empty_entry_tensor(raw, out);
            return true;
        }
    }
    return false;
}

// Single-pass decode directly from the packed ChipTensor payload into RuntimeTensor.
// On failure, `out` may be partially written; empty-storage callers must roll back slot i as well.
template <typename RuntimeTensor>
inline bool decode_entry_tensor_inplace(const unsigned char *raw, RuntimeTensor &out) noexcept {
    static_assert(
        offsetof(RuntimeTensor, extent_elem_cache) == 64 &&
            offsetof(RuntimeTensor, strides) + sizeof(out.strides) == offsetof(RuntimeTensor, _pad_cl2) &&
            offsetof(RuntimeTensor, _pad_cl2) + sizeof(out._pad_cl2) == sizeof(RuntimeTensor) &&
            sizeof(out._pad_cl2) == 36,
        "decode_entry_tensor_inplace must stay aligned with RuntimeTensor fields"
    );
    static_assert(
        sizeof(ChipTensor::shapes[0]) <= sizeof(uint32_t) && sizeof(ChipTensor::strides[0]) <= sizeof(uint32_t),
        "uint64_t product of 32-bit shape and stride cannot overflow"
    );
    const auto dtype = read_entry_field<DataType>(raw, offsetof(ChipTensor, dtype));
    const auto address_space = read_entry_field<AddressSpace>(raw, offsetof(ChipTensor, address_space));
    const uint32_t ndims = read_entry_field<uint32_t>(raw, offsetof(ChipTensor, ndims));
    const uint64_t element_bytes = entry_element_bytes(dtype);
    if (SIMPLER_TMR_UNLIKELY(
            address_space != AddressSpace::DEVICE || element_bytes == 0 || ndims == 0 || ndims > MAX_TENSOR_DIMS
        ))
        return false;

    uint64_t elements = 1;
    uint64_t extent = 1;
    bool contig = true;
    for (int32_t d = static_cast<int32_t>(ndims) - 1; d >= 0; --d) {
        const size_t dim_off = static_cast<size_t>(d) * sizeof(uint32_t);
        const uint32_t shape = read_entry_field<uint32_t>(raw, offsetof(ChipTensor, shapes) + dim_off);
        const uint32_t stride = read_entry_field<uint32_t>(raw, offsetof(ChipTensor, strides) + dim_off);
        if (SIMPLER_TMR_UNLIKELY(shape == 0)) {
            decode_empty_entry_tensor(raw, out);
            return true;
        }
        if (SIMPLER_TMR_UNLIKELY(stride == 0))
            return fallback_if_empty_entry_tensor(raw, static_cast<uint32_t>(d), out);
        if (!tensor_stride_is_contiguous(shape, stride, elements)) contig = false;
        if (SIMPLER_TMR_UNLIKELY(u64_mul_overflow(elements, static_cast<uint64_t>(shape), &elements)))
            return fallback_if_empty_entry_tensor(raw, static_cast<uint32_t>(d), out);
        const uint64_t term = static_cast<uint64_t>(shape - 1) * static_cast<uint64_t>(stride);
        if (SIMPLER_TMR_UNLIKELY(u64_add_overflow(extent, term, &extent)))
            return fallback_if_empty_entry_tensor(raw, static_cast<uint32_t>(d), out);
        out.shapes[d] = shape;
        out.strides[d] = stride;
    }

    const auto buffer = read_entry_field<PTOBufferHandle>(raw, offsetof(ChipTensor, buffer));
    const uint64_t start_offset = read_entry_field<uint64_t>(raw, offsetof(ChipTensor, start_offset));
    if (!validate_entry_buffer_bounds(buffer, start_offset, elements, extent, element_bytes)) return false;

    using OwnerTaskId = decltype(out.owner_task_id);
    out.buffer = buffer;
    out.owner_task_id = OwnerTaskId::invalid();
    out.start_offset = start_offset;
    out.version = 0;
    out.ndims = ndims;
    out.dtype = dtype;
    out.manual_dep = false;
    out.address_space = address_space;
    for (uint32_t i = ndims; i < MAX_TENSOR_DIMS; ++i) {
        out.shapes[i] = 0;
        out.strides[i] = 0;
    }
    out.is_contiguous = contig;
    out.extent_elem_cache = extent;
    // _pad_cl2 is reserved padding and is never semantically read, matching Tensor::init_from().
    return true;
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
    return valid_entry_identity(registered) &&
           registered.tensor_count + registered.scalar_count <= CHIP_MAX_TENSOR_ARGS &&
           registered.tensor_count == tensors && registered.scalar_count == scalars;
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
        if (SIMPLER_TMR_UNLIKELY(
                !detail::decode_entry_tensor_inplace(source + i * sizeof(ChipTensor), output->tensors_[i])
            ))
            return detail::rollback_entry_tensors(output, i + 1);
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
