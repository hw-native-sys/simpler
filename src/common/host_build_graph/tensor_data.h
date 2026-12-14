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
#include <type_traits>

#include "host_build_graph/task_id.h"
#include "host_build_graph/kernel_tensor_data.h"
#include "task_interface/buffer_handle.h"
#include "task_interface/data_type.h"
#include "task_interface/tensor_geometry.h"

namespace simpler::hbg {

/**
 * TensorData holds the Host working tensor's fields at natural alignment.
 * Only the Host uses this layout. Uploaded arguments and recorded Graphs
 * use the 64-byte kernel layout.
 *
 * The field order is the aligned form's, not the packing-optimal one: the hot set
 * (buffer, owner, origin, version, flags, shapes) ends exactly at offset 64, so a
 * Tensor's first cache line holds all of it and the warm view metadata sits past it.
 *
 * A Tensor array is NOT a TensorData array: the element strides are 128 and 96.
 * Convert one element at a time; never cast the array base and index it.
 */
struct TensorData {
    // === Cache line 1 (64B) — hot path ===
    PTOBufferHandle buffer;  // Underlying memory buffer (addr in bytes, size in bytes)
    // Host provenance identifies a global producer, a boundary parameter or
    // a Graph sub-task. Packing encodes Graph references in the address word.
    TaskId owner_task_id;
    uint64_t start_offset;             // 1D ELEMENT offset of the view origin into `buffer`
    int32_t version;                   // Tensor version for overlap detection
    uint8_t ndims;                     // Number of dimensions used; MAX_TENSOR_DIMS bounds it
    DataType dtype;                    // Data type of tensor elements
    bool manual_dep;                   // True when dependency tracking is creator-only (skip OverlapMap lookup/insert)
    bool is_contiguous;                // Cached row-major contiguity, ignoring singleton strides
    AddressSpace address_space;        // Physical location after argument binding
    uint32_t shapes[MAX_TENSOR_DIMS];  // Current view shape per dimension (elements)

    // === Cache line 2 (64B) — warm path (view metadata) ===
    // Field order: place the 8B-aligned cache before the 4B-aligned strides[]
    // to avoid 4B padding between them.
    uint64_t extent_elem_cache;         // Cached extent_elem (see extent_elem()); maintained by ops
    uint32_t strides[MAX_TENSOR_DIMS];  // Element stride per dimension; ALWAYS > 0 (type-enforced)

    /// Copy the active view geometry between Host tensors.
    void init_from(const TensorData &other) {
        init_geometry_from(other);
        extent_elem_cache = copy_tensor_view_strides(other, strides);
    }

    /// Copy everything except the derived `strides` / `extent_elem_cache`. A view
    /// op then mutates `shapes` / `start_offset` and calls `refresh_derived()`
    /// once, so writing the derived pair here would only be overwritten.
    ///
    /// Only the `ndims` slots in use are copied. A slot past ndims describes no axis and
    /// every reader bounds its loop by ndims; the one op that raises ndims (reshape)
    /// writes the slots it adds before anything can read them.
    void init_geometry_from(const TensorData &other) {
        buffer = other.buffer;
        owner_task_id = other.owner_task_id;
        start_offset = other.start_offset;
        version = other.version;
        ndims = other.ndims;
        dtype = other.dtype;
        manual_dep = other.manual_dep;
        is_contiguous = other.is_contiguous;
        address_space = other.address_space;
        for (uint32_t i = 0; i < other.ndims; i++) {
            shapes[i] = other.shapes[i];
        }
    }

    /// Set `strides` to the row-major stride of `shapes` and `extent_elem_cache`
    /// to the resulting element count — the derived pair of a contiguous view.
    void refresh_row_major_derived() {
        uint32_t s = 1;
        for (int32_t i = static_cast<int32_t>(ndims) - 1; i >= 0; --i) {
            strides[i] = s;
            s *= shapes[i];
        }
        extent_elem_cache = s;
    }
};

static_assert(
    std::is_trivially_copyable_v<TensorData> && std::is_standard_layout_v<TensorData>,
    "Host tensor storage requires bytewise copies"
);
static_assert(sizeof(TensorData) == 96);
static_assert(MAX_TENSOR_DIMS <= UINT8_MAX, "a tensor's rank must fit the byte that records it");
static_assert(offsetof(TensorData, extent_elem_cache) == 64, "the hot set must end at the first cache line");

// Orchestration has validated the view. Only its live dimensions are initialized.
inline void pack_kernel_tensor(const TensorData &source, TensorFields &out) {
    out = {};
    out.buffer.addr = source.buffer.addr;
    out.start_offset = source.start_offset;
    out.ndims = source.ndims;
    out.dtype = source.dtype;
    out.is_contiguous = source.is_contiguous;
    for (uint32_t d = 0; d < source.ndims; ++d) {
        out.shapes[d] = source.shapes[d];
        out.strides[d] = source.strides[d];
    }
}

}  // namespace simpler::hbg
