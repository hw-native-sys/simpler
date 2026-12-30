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

#include "task_interface/data_type.h"
#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace wse {
// Canonical occupied bytes: a dense inner run, repeated over the remaining
// physical axes in descending stride order. Singleton axes are omitted.
struct TensorByteLayout {
    uint64_t dense_bytes;
    uint64_t strides[MAX_TENSOR_DIMS];
    uint32_t shapes[MAX_TENSOR_DIMS];
    uint32_t dims;
};

inline bool tensor_byte_extent(const TensorByteLayout &layout, uint64_t &extent) noexcept {
    extent = layout.dense_bytes;
    if (!extent || layout.dims > MAX_TENSOR_DIMS) return false;
    for (uint32_t i = 0; i < layout.dims; ++i) {
        const auto pitch = layout.strides[i];
        const auto count = layout.shapes[i];
        if (!pitch || count < 2 || (i && pitch > layout.strides[i - 1]) ||
            uint64_t(count - 1) > (UINT64_MAX - extent) / pitch)
            return false;
        extent += uint64_t(count - 1) * pitch;
    }
    return !layout.dims || layout.strides[layout.dims - 1] > layout.dense_bytes;
}

inline bool valid_tensor_byte_layout(const TensorByteLayout &layout, uint64_t expected_extent) noexcept {
    uint64_t extent = 0;
    return tensor_byte_extent(layout, extent) && extent == expected_extent;
}

template <class Emit>
void for_each_occupied_range(const TensorByteLayout &layout, Emit emit) {
    auto visit = [&](auto &self, unsigned dim, uint64_t pos) -> void {
        if (dim == layout.dims || dim >= MAX_TENSOR_DIMS) return emit(pos, layout.dense_bytes);
        for (uint32_t i = 0; i < layout.shapes[dim]; ++i)
            self(self, dim + 1, pos + uint64_t(i) * layout.strides[dim]);
    };
    visit(visit, 0, 0);
}

// Return a covered prefix of the requested interval. Searching only candidate
// indices whose suffix can contain the offset avoids expanding pitched views.
inline uint64_t
occupied_prefix(const TensorByteLayout &layout, const uint64_t *suffix, uint32_t axis, uint64_t offset) {
    if (axis == layout.dims || axis >= MAX_TENSOR_DIMS)
        return offset < layout.dense_bytes ? layout.dense_bytes - offset : 0;
    const uint64_t pitch = layout.strides[axis], available = suffix[axis + 1] - 1;
    const uint64_t minimum = offset > available ? offset - available : 0;
    const uint64_t first = minimum / pitch + (minimum % pitch != 0);
    uint64_t last = std::min(offset / pitch, uint64_t(layout.shapes[axis] - 1));
    if (first > last) return 0;
    for (;;) {
        const uint64_t covered = occupied_prefix(layout, suffix, axis + 1, offset - last * pitch);
        if (covered) return covered;
        if (last-- == first) return 0;
    }
}

inline bool occupied_bytes(const TensorByteLayout &layout, uint64_t offset, uint64_t bytes) {
    uint64_t suffix[MAX_TENSOR_DIMS + 1]{};
    suffix[layout.dims] = layout.dense_bytes;
    for (uint32_t i = layout.dims; i > 0; --i)
        suffix[i - 1] = suffix[i] + uint64_t(layout.shapes[i - 1] - 1) * layout.strides[i - 1];
    if (offset > suffix[0] || bytes > suffix[0] - offset) return false;
    // Distinct sparse axes can also overlap. Extend through their union
    // rather than rejecting a legal interval that spans two dense runs.
    while (bytes) {
        const uint64_t prefix = occupied_prefix(layout, suffix, 0, offset);
        if (!prefix) return false;
        const uint64_t consumed = std::min(bytes, prefix);
        offset += consumed;
        bytes -= consumed;
    }
    return true;
}

// The caller has checked the row geometry against its address window.
inline bool
occupied_rows(const TensorByteLayout &layout, uint64_t offset, uint64_t rows, uint64_t width, uint64_t stride) {
    if (!layout.dims) return occupied_bytes(layout, offset + (rows - 1) * stride, width);
    for (uint64_t row = 0; row < (stride ? rows : 1); ++row)
        if (!occupied_bytes(layout, offset + row * stride, width)) return false;
    return true;
}

static_assert(std::is_standard_layout_v<TensorByteLayout> && std::is_trivially_copyable_v<TensorByteLayout>);
}  // namespace wse
