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
#include "common/hardware_spec.h"
#include "tensor.h"
#include "wse/dma_types.h"
#include <algorithm>
#include <array>
#include <cstdint>

namespace wse {
struct SramAccess {
    uint64_t regions_offset;
    uint64_t allocations_offset;
    uint32_t region_count;
    uint32_t allocation_count;
    uint32_t cores_per_device;
};
struct SramView {
    uint64_t address = 0;
    uint64_t bytes = 0;
    uint32_t owner = 0;
};
inline bool tensor_span(const Tensor &tensor, uint64_t &address, uint64_t &bytes) noexcept {
    const auto width = get_element_size(tensor.dtype);
    if (!width || !tensor.ndims || tensor.ndims > MAX_TENSOR_DIMS || !tensor.buffer.addr ||
        tensor.buffer.size > UINT64_MAX - tensor.buffer.addr)
        return false;
    uint64_t last = tensor.start_offset;
    for (uint32_t i = 0; i < tensor.ndims; ++i) {
        if (!tensor.shapes[i] || !tensor.strides[i] || tensor.shapes[i] - 1 > (UINT64_MAX - last) / tensor.strides[i])
            return false;
        last += static_cast<uint64_t>(tensor.shapes[i] - 1) * tensor.strides[i];
    }
    if (last >= tensor.buffer.size / width) return false;
    address = tensor.buffer.addr + tensor.start_offset * width;
    bytes = (last - tensor.start_offset + 1) * width;
    return true;
}

struct TensorByteLayout {
    uint64_t dense_bytes;
    uint64_t strides[MAX_TENSOR_DIMS];
    uint32_t shapes[MAX_TENSOR_DIMS];
    uint32_t dims;
};

// The union of overlapping or adjacent dense inner intervals is itself dense.
// Access validation can use that union; callers enumerating writable runs must
// preserve self-overlap so the normal dependency checker can reject aliases.
// Keep the remaining physical axes in descending stride order.
template <class Layout>
void tensor_byte_layout(const Tensor &tensor, Layout &layout, bool coalesce_overlaps = true) {
    std::array<unsigned, MAX_TENSOR_DIMS> order{};
    unsigned dims = 0;
    for (unsigned i = 0; i < tensor.ndims; ++i)
        if (tensor.shapes[i] > 1) order[dims++] = i;
    std::sort(order.begin(), order.begin() + dims, [&](unsigned a, unsigned b) {
        return tensor.strides[a] > tensor.strides[b];
    });
    const uint64_t unit = get_element_size(tensor.dtype);
    layout.dense_bytes = unit;
    while (dims) {
        const auto axis = order[dims - 1];
        const uint64_t pitch = uint64_t(tensor.strides[axis]) * unit;
        if (pitch > layout.dense_bytes || (!coalesce_overlaps && pitch != layout.dense_bytes)) break;
        layout.dense_bytes += uint64_t(tensor.shapes[axis] - 1) * pitch;
        --dims;
    }
    layout.dims = dims;
    for (unsigned i = 0; i < dims; ++i) {
        layout.strides[i] = uint64_t(tensor.strides[order[i]]) * unit;
        layout.shapes[i] = tensor.shapes[order[i]];
    }
}

template <class Layout, class Emit>
void for_each_occupied_range(const Layout &layout, Emit emit) {
    auto visit = [&](auto &self, unsigned dim, uint64_t pos) -> void {
        if (dim == layout.dims) return emit(pos, layout.dense_bytes);
        for (uint32_t i = 0; i < layout.shapes[dim]; ++i)
            self(self, dim + 1, pos + uint64_t(i) * layout.strides[dim]);
    };
    visit(visit, 0, 0);
}

// Return a covered prefix of the requested interval. Searching only candidate
// indices whose suffix can contain the offset avoids expanding pitched views.
template <class Layout>
uint64_t occupied_prefix(const Layout &layout, const uint64_t *suffix, uint32_t axis, uint64_t offset) {
    if (axis == layout.dims) return offset < layout.dense_bytes ? layout.dense_bytes - offset : 0;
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

template <class Layout>
bool occupied_bytes(const Layout &layout, uint64_t offset, uint64_t bytes) {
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

// Both callers have checked that each pitched extent fits its Tensor.
// Advance the earlier row until the two sorted sets intersect or one is exhausted.
inline bool local_copy_overlaps(uint64_t src, uint64_t dst, const DmaTransfer &t) {
    const auto last = t.rows - 1;
    if (src < dst ? dst - src >= last * t.src_stride_bytes + t.row_bytes :
                    src - dst >= last * t.dst_stride_bytes + t.row_bytes)
        return false;
    uint64_t read = 0, write = 0;
    while (true) {
        if (src < dst) {
            if (dst - src < t.row_bytes) return true;
            if (read++ == last) return false;
            src += t.src_stride_bytes;
        } else {
            if (src - dst < t.row_bytes) return true;
            if (write++ == last) return false;
            dst += t.dst_stride_bytes;
        }
    }
}

inline bool resolve_sram(
    uint64_t base, const SramAccess &access, uint64_t address, uint64_t bytes, SramView &out,
    uint32_t expected_owner = UINT32_MAX
) noexcept {
    out = {};
    if (!base || !bytes || bytes > UINT64_MAX - address) return false;
    const auto *allocations = reinterpret_cast<const SramAllocation *>(base + access.allocations_offset);
    const auto *regions = reinterpret_cast<const SramRegion *>(base + access.regions_offset);
    for (uint32_t i = 0; i < access.allocation_count; ++i) {
        const auto &a = allocations[i];
        if (address < a.base || address - a.base > a.bytes || bytes > a.bytes - (address - a.base)) continue;
        if (a.owner >= access.region_count || (expected_owner != UINT32_MAX && expected_owner != a.owner)) return false;
        const auto &r = regions[a.owner];
        if (r.reserve >= r.capacity || a.base < r.base || a.base - r.base > r.capacity - r.reserve ||
            a.bytes > r.capacity - r.reserve - (a.base - r.base))
            return false;
        out = {address, bytes, a.owner};
        return true;
    }
    return false;
}
static_assert(std::is_standard_layout_v<SramAccess> && std::is_trivially_copyable_v<SramAccess>);
}  // namespace wse
