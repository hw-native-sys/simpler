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

#include <algorithm>
#include <cstdint>

#include "data_type.h"

// In a size-one dimension the only valid index is zero, so any positive stride is dense.
inline bool tensor_stride_is_contiguous(uint32_t size, uint32_t stride, uint64_t expected) {
    return stride == expected || (size == 1 && stride != 0);
}

// Copy the active view strides and return the element extent. For a dense, zero-offset
// view with every dimension larger than one, cache line 1 fully determines the layout.
template <typename Tensor>
inline uint64_t copy_tensor_view_strides(const Tensor &source, uint32_t *strides) {
    if (source.is_contiguous && source.start_offset == 0 &&
        std::all_of(source.shapes, source.shapes + source.ndims, [](uint32_t size) {
            return size > 1;
        })) {
        uint64_t extent = 1;
        for (int32_t i = static_cast<int32_t>(source.ndims) - 1; i >= 0; --i) {
            strides[i] = static_cast<uint32_t>(extent);
            extent *= source.shapes[i];
        }
        return extent;
    }
    for (uint32_t i = 0; i < source.ndims; ++i)
        strides[i] = source.strides[i];
    return source.extent_elem_cache;
}

// Saturating u64 arithmetic for tensor offsets and extents. Shapes and strides are u32;
// their products and sums can exceed a representable byte extent.
inline uint64_t tensor_mul_sat(uint64_t a, uint64_t b) {
#if defined(__clang__) || defined(__GNUC__)
    uint64_t result = 0;
    return __builtin_mul_overflow(a, b, &result) ? UINT64_MAX : result;
#else
    return (a != 0 && b > UINT64_MAX / a) ? UINT64_MAX : a * b;
#endif
}
inline uint64_t tensor_add_sat(uint64_t a, uint64_t b) {
#if defined(__clang__) || defined(__GNUC__)
    uint64_t result = 0;
    return __builtin_add_overflow(a, b, &result) ? UINT64_MAX : result;
#else
    return (a > UINT64_MAX - b) ? UINT64_MAX : a + b;
#endif
}

// Sentinel for a view whose byte extent does not fit 64 bits.
inline constexpr uint64_t TENSOR_EXTENT_UNREPRESENTABLE = UINT64_MAX;

// Byte extent of a (possibly strided) view: the last addressable element, plus one element.
// Saturates at TENSOR_EXTENT_UNREPRESENTABLE rather than wrapping, so an extent a hostile
// shape/stride cannot express is rejected instead of comparing as a small, in-bounds value.
// Callers that have not yet validated the view must not trust the result for anything but a bound.
template <size_t Capacity>
inline uint64_t view_extent_bytes(
    const uint32_t (&shapes)[Capacity], const uint32_t (&strides)[Capacity], uint32_t ndims, DataType dtype
) {
    uint64_t last_elem = 0;
    for (uint32_t i = 0; i < ndims && i < Capacity; ++i) {
        if (shapes[i] == 0) continue;
        last_elem = tensor_add_sat(
            last_elem, tensor_mul_sat(static_cast<uint64_t>(shapes[i] - 1), static_cast<uint64_t>(strides[i]))
        );
    }
    return tensor_mul_sat(tensor_add_sat(last_elem, 1), get_element_size(dtype));
}
