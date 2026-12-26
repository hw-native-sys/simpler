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
/**
 * The `hbg` runtime's working tensor type. See the struct comment below for how it
 * relates to the boundary `ChipTensor` in src/common/task_interface/tensor.h.
 */

#pragma once

#include <stdint.h>

#include <algorithm>
#include <cstddef>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>

#include "assert_compat.h"
#include "data_type.h"
#include "host_build_graph/task_id.h"
#include "task_interface/tensor.h"
#include "tensor_data.h"

namespace simpler::hbg {

/**
 * The runtime's working tensor (128B = 2 cache lines).
 *
 * A `ChipTensor` names a resolved buffer and a strided view of it; this type adds
 * what the runtime has *decided* about that view — its producing task, its
 * overlap-detection version and dependency treatment, and two caches derived from
 * the geometry. The orchestration entry receives these, never a bare `ChipTensor`:
 * the host converts each boundary argument once, before orchestration runs.
 *
 * Describes a strided memory access pattern on Global Memory (GM) using:
 *   - `buffer`: underlying memory allocation (addr/size in bytes)
 *   - `start_offset`: 1D element offset of the view origin from `buffer.addr`
 *   - `shapes[i]`, `strides[i]`: per-dim view shape and **element** stride
 *
 * Stride semantics:
 *   - Element-granularity (matches start_offset). Byte offset of element
 *     `coords[]` is `(start_offset + Σ coords[i] · strides[i]) · dtype_bytes`.
 *   - strides[i] > 0 STRICTLY. Broadcast (stride=0) and negative slice step
 *     (stride<0) are NOT supported.
 *
 * Fast-path flags on cache line 1:
 *   - manual_dep: when true, dependency tracking is creator-only (skip OverlapMap)
 *   - is_contiguous: cached PyTorch-style contiguous flag — i.e.
 *     `strides[i] == prod(shapes[i+1..ndims-1])` for dimensions of size > 1.
 *     Singleton strides do not affect contiguity. A contiguous view's element
 *     extent can be computed from its shape in the first cache line.
 *
 * Layout: cache line 1 holds hot-path fields (buffer, owner_task_id,
 * start_offset, version, ndims, dtype, flags, shapes); cache line 2 holds
 * stride + cached extent_elem. The fields themselves live in TensorData, which is
 * the same set packed to 96 bytes for the Graph image; Tensor adds only the
 * alignment that puts the hot set in one line.
 *
 * Construction:
 * Default construction is public (Tensor doubles as wire / TaskArgs / blob
 * storage, which needs a default-constructible element) but yields an
 * UNINITIALIZED object that must be filled before use. The parameterized
 * constructor is private, so a *valid* Tensor (real buffer, row-major strides)
 * is obtained only through controlled entry points:
 *   - make_tensor_external(...)
 *   - TaskOutputTensors returned by submit(...)
 *   - Tensor::view() / reshape() / transpose() / permute() / slice() on an existing valid Tensor
 */
/**
 * Tensor — TensorData in the runtime's own working form.
 *
 * Adds 64-byte alignment and nothing else: the hot set then occupies exactly one
 * cache line, so every field a dispatch reads comes in a single fetch. The alignment
 * is also what rounds 96 up to 128, which is where the second line's spare 32 bytes
 * come from — they are padding, not a field, and no reader may rely on their content.
 *
 * Declaring a data member here would end the standard layout the device copy requires:
 * at most one class in a hierarchy may have non-static data members.
 */
struct alignas(64) Tensor : TensorData {
    // Default construction is public: the payload stores these by value in a
    // fixed array, which requires a default-constructible element. A
    // default-constructed Tensor is uninitialized and must be filled via
    // from_boundary() / make_tensor_external() / init_external() / a view op.
    Tensor() = default;

    // --- Copy / move / destroy ---
    // Trivially copyable: the payload is memcpy'd to the device, so the default
    // copy must be byte-for-byte. init_from copies the active view geometry.
    Tensor(const Tensor &) = default;
    Tensor &operator=(const Tensor &) = default;
    Tensor(Tensor &&) = default;
    Tensor &operator=(Tensor &&) = default;
    ~Tensor() = default;

    // ========================================================================
    // Accessors / helpers
    // ========================================================================

    /// Number of logical elements covered by the view (NOT the extent).
    /// ndims > 0 is a construction-time invariant (see init_external /
    /// init_from_create_info), so the loop always runs at least once.
    uint64_t numel() const {
        uint64_t total = 1;
        for (uint32_t i = 0; i < ndims; i++)
            total *= shapes[i];
        return total;
    }

    /// Element extent — the smallest M such that every reachable element lies in [start_offset, start_offset+M).
    /// For strides[i]>0: extent_elem = 1 + Σ (shapes[i]-1) · strides[i].
    uint64_t extent_elem() const {
        if (is_contiguous) return numel();  // fast path: line 2 not needed when contiguous
        return extent_elem_cache;
    }

    /// True when `buffer.addr` is a device pointer allocated by the child process
    /// (host skips the H2D copy-in for bind's arguments). Host-side concept carried
    /// across the wire; runtime views inherit it via the cache-line-1 copy.
    [[nodiscard]] bool is_device_memory() const { return address_space == AddressSpace::DEVICE; }

    /// Logical byte size of the view (numel * element size). For a contiguous
    /// host-constructed tensor this equals buffer.size; provided for parity with
    /// the host-side allocators that size buffers from a tensor's logical bytes.
    [[nodiscard]] uint64_t nbytes() const { return numel() * get_element_size(dtype); }

    /// Typed pointer to the tensor's buffer base (== buffer.addr). Convenience
    /// accessor used by orchestration sources to read raw tensor data; matches
    /// the former ContinuousTensor::data_as<T>() semantics.
    template <typename T>
    T *data_as() const {
        return reinterpret_cast<T *>(static_cast<uintptr_t>(buffer.addr));
    }

    // ========================================================================
    // Initialization (operates on already-constructed Tensor)
    // ========================================================================

    /// Initialize as a contiguous tensor that covers `shapes[]` starting at `addr`.
    /// stride is set to row_major(shapes); start_offset = 0; is_contiguous = true.
    /// Enforces the ndims > 0 invariant relied upon by every downstream op.
    void init_external(
        void *addr, uint64_t buffer_size_bytes, const uint32_t in_shapes[], uint32_t in_ndims, DataType in_dtype,
        int32_t in_version, bool in_manual_dep = false, AddressSpace in_address_space = AddressSpace::DEVICE
    ) {
        always_assert(in_ndims > 0 && in_ndims <= MAX_TENSOR_DIMS);
        buffer = {reinterpret_cast<uint64_t>(addr), buffer_size_bytes};
        ndims = in_ndims;
        dtype = in_dtype;
        version = in_version;
        parallel_group = 0;
        manual_dep = in_manual_dep;
        is_contiguous = true;
        address_space = in_address_space;
        start_offset = 0;
        owner_task_id = TaskId::invalid();
        // Single reverse pass: write shapes, accumulate row-major stride, and
        // track numel — `s` ends as prod(shapes) which is also extent_elem
        // for a contiguous view.
        uint64_t s = 1;
        for (int32_t i = static_cast<int32_t>(in_ndims) - 1; i >= 0; --i) {
            shapes[i] = in_shapes[i];
            strides[i] = static_cast<uint32_t>(s);
            s *= in_shapes[i];
        }
        extent_elem_cache = s;
    }

    /// Backward-compat alias used by orchestrator hot paths that need a full
    /// deep copy. Equivalent to `init_from(other)`.
    void copy(const TensorData &other) { init_from(other); }

    // Materialization from a TensorCreateInfo (runtime-allocated outputs) lives
    // in the runtime tensor_create_info.h as init_tensor_from_create_info(), which
    // operates on a Tensor& through its public members. Kept out of the
    // wire/host-facing Tensor so this header has no dependency on the
    // runtime-only create-info. tensormap_and_ringbuffer additionally has
    // fill_tensor_initial_value(); host_build_graph does not, because that store
    // goes to a device address its host orchestrator cannot reach.

    // ========================================================================
    // Address / offset computation
    // ========================================================================

    /// Compute 1D flat ELEMENT offset of `indices[]` from `buffer.addr`.
    /// Callers multiply by `get_element_size(dtype)` to obtain a byte offset.
    /// Works for any view (transpose / permute / slice / reshape).
    uint64_t compute_flat_offset(const uint32_t indices[], uint32_t in_ndims) const {
        uint64_t elem_off = start_offset;
        for (uint32_t d = 0; d < in_ndims; d++) {
            elem_off += static_cast<uint64_t>(indices[d]) * static_cast<uint64_t>(strides[d]);
        }
        return elem_off;
    }

    // ========================================================================
    // View operations (zero-copy metadata rewrites)
    // ========================================================================

    /// Same-group INOUT writes must be safe to run concurrently. Zero restores ordinary ordering.
    Tensor with_parallel_group(uint32_t group) const {
        Tensor result;
        result.init_from(*this);
        result.parallel_group = group;
        return result;
    }

    /// Sub-tensor at per-dim offsets, with new per-dim shape.
    /// Updates start_offset += Σ off[i]·strides[i]; shapes := new_shape; stride unchanged.
    /// Each (offset[i], new_shape[i]) must stay within the current shapes[i] —
    /// i.e. a view cannot expand any dimension beyond what the parent view sees.
    /// Exception: a zero-size view (any new_shape[i] == 0) captures no bytes,
    /// so out-of-range offsets are harmless and accepted as a no-op. Codegen
    /// relies on this to clamp dynamic context-length / sequence-position
    /// offsets that can run past the parent tensor — it emits guards of the
    /// form ``(off >= shape ? 0 : min(...))`` to set the SHAPE dim and leaves
    /// the OFFSET dim as the raw (possibly out-of-range) value, expecting the
    /// runtime to honour the empty-view contract.
    Tensor view(const uint32_t view_shapes[], const uint32_t view_offsets[], bool in_manual_dep = false) const {
        Tensor result;
        result.init_view_from(*this, ndims, in_manual_dep);
        Geometry geometry;
        bool empty = false;
        for (int32_t i = static_cast<int32_t>(ndims) - 1; i >= 0; --i) {
            result.shapes[i] = view_shapes[i];
            result.strides[i] = strides[i];
            empty |= view_shapes[i] == 0;
            geometry.include(view_shapes[i], strides[i]);
        }
        result.extent_elem_cache = empty ? 0 : geometry.extent;
        result.is_contiguous = empty || geometry.contiguous;
        // An empty view has no origin to resolve, even for out-of-range offsets.
        if (!empty) {
            uint64_t off_delta = 0;
            for (uint32_t i = 0; i < ndims; i++) {
                debug_assert(view_offsets[i] + view_shapes[i] <= shapes[i]);
                off_delta += static_cast<uint64_t>(view_offsets[i]) * strides[i];
            }
            result.start_offset += off_delta;
            result.assert_in_buffer_bounds();
        }
        return result;
    }

    bool valid_transpose(uint32_t x, uint32_t y) const { return x < ndims && y < ndims; }

    /// Swap two dimensions: shapes/stride swapped together. start_offset unchanged.
    Tensor transpose(uint32_t x, uint32_t y, bool in_manual_dep = false) const {
        debug_assert(valid_transpose(x, y));
        Tensor result;
        result.init_geometry_from(*this);
        // init_geometry_from leaves the derived pair alone, so a view op that keeps
        // the source's stride has to bring it forward itself.
        for (uint32_t i = 0; i < ndims; i++)
            result.strides[i] = strides[i];
        std::swap(result.shapes[x], result.shapes[y]);
        std::swap(result.strides[x], result.strides[y]);
        result.manual_dep = in_manual_dep;
        result.refresh_derived();
        return result;
    }

    /// Permute dimensions according to `order[]` (length = ndims).
    /// Both shapes and stride are reordered in-place; start_offset unchanged.
    Tensor permute(const uint32_t order[], bool in_manual_dep = false) const {
        Tensor result;
        result.init_geometry_from(*this);
        for (uint32_t i = 0; i < ndims; i++) {
            debug_assert(order[i] < ndims);
            result.shapes[i] = shapes[order[i]];
            result.strides[i] = strides[order[i]];
        }
        result.manual_dep = in_manual_dep;
        result.refresh_derived();
        return result;
    }

    /// Slice dimension `dim` with `[start, end)` and positive `step`.
    /// strides[dim] *= step; shapes[dim] = ⌈(end-start)/step⌉; start_offset += start·strides[dim_old].
    Tensor slice(uint32_t dim, uint32_t start, uint32_t end, uint32_t step = 1, bool in_manual_dep = false) const {
        debug_assert(dim < ndims);
        debug_assert(step >= 1);
        debug_assert(end > start);
        debug_assert(end <= shapes[dim]);
        Tensor result;
        result.init_geometry_from(*this);
        // init_geometry_from leaves the derived pair alone; carry the source's
        // stride forward before patching the sliced dim.
        for (uint32_t i = 0; i < ndims; i++)
            result.strides[i] = strides[i];
        const uint32_t old_stride_d = strides[dim];
        result.start_offset += static_cast<uint64_t>(start) * static_cast<uint64_t>(old_stride_d);
        const uint32_t new_len = (end - start + step - 1) / step;
        result.shapes[dim] = new_len;
        result.strides[dim] = static_cast<uint32_t>(static_cast<uint64_t>(old_stride_d) * step);
        result.manual_dep = in_manual_dep;
        result.refresh_derived();
        result.assert_in_buffer_bounds();
        return result;
    }

    bool valid_reshape(const uint32_t new_shapes[], uint32_t new_ndims) const {
        uint64_t x = numel();
        uint64_t y = 1;
        for (uint32_t i = 0; i < new_ndims; i++)
            y *= new_shapes[i];
        return x == y;
    }

    /// Reshape — zero-copy only if source is_contiguous; otherwise asserts.
    /// Materialize fallback (allocating a contiguous copy) is NOT in this op;
    /// callers must reach contiguous via a copy before calling reshape on a
    /// non-contiguous view.
    Tensor reshape(const uint32_t new_shapes[], uint32_t new_ndims, bool in_manual_dep = false) const {
        debug_assert(valid_reshape(new_shapes, new_ndims));
        always_assert(is_contiguous);
        Tensor result;
        result.init_view_from(*this, new_ndims, in_manual_dep);
        // Single reverse pass: write new shapes, accumulate row-major stride, track numel in 64-bit.
        uint64_t s = 1;
        for (int32_t i = static_cast<int32_t>(new_ndims) - 1; i >= 0; --i) {
            result.shapes[i] = new_shapes[i];
            result.strides[i] = static_cast<uint32_t>(s);
            s *= new_shapes[i];
        }
        result.is_contiguous = true;
        result.extent_elem_cache = s;
        return result;
    }

    // ========================================================================
    // Boundary conversion
    // ========================================================================

    /// Adopt a boundary `ChipTensor`: its geometry is taken as-is and the
    /// runtime-decided fields start at their unset values. An argument arriving
    /// from outside names no producing task, so `owner_task_id` is invalid and
    /// dependency inference treats it as external.
    static Tensor from_boundary(const ChipTensor &arg) {
        Tensor t{};
        t.buffer = arg.buffer;
        t.start_offset = arg.start_offset;
        t.ndims = arg.ndims;
        t.dtype = arg.dtype;
        t.address_space = arg.address_space;
        for (uint32_t i = 0; i < MAX_TENSOR_DIMS; i++) {
            t.shapes[i] = arg.shapes[i];
            t.strides[i] = arg.strides[i];
        }
        t.owner_task_id = TaskId::invalid();
        t.version = 0;
        t.parallel_group = 0;
        t.manual_dep = false;
        t.refresh_derived();
        return t;
    }

    /// The boundary form of this tensor: geometry and resolved address only.
    // This conversion exports geometry and address only; it does not reconstruct a
    // submission request. A new invocation supplies its own transfer policy.
    ChipTensor to_boundary() const {
        ChipTensor arg{};
        arg.buffer = buffer;
        arg.start_offset = start_offset;
        arg.ndims = ndims;
        arg.dtype = dtype;
        arg.address_space = address_space;
        for (uint32_t i = 0; i < MAX_TENSOR_DIMS; i++) {
            arg.shapes[i] = shapes[i];
            arg.strides[i] = strides[i];
        }
        return arg;
    }

    // ========================================================================
    // Dump for diagnostics
    // ========================================================================

    std::string dump() const {
        std::stringstream ss;
        std::string indent = "    ";
        ss << "{" << '\n';
        ss << indent << "buffer.addr: " << buffer.addr << '\n';
        ss << indent << "buffer.size: " << buffer.size << " bytes" << '\n';
        ss << indent << "dtype: " << get_dtype_name(dtype) << '\n';
        ss << indent << "ndims: " << static_cast<unsigned>(ndims) << '\n';
        ss << indent << "version: " << version << '\n';
        ss << indent << "start_offset: " << start_offset << " (elements)" << '\n';
        ss << indent << "is_contiguous: " << (is_contiguous ? "true" : "false") << '\n';
        ss << indent << "shapes: [";
        for (uint32_t i = 0; i < ndims; i++) {
            if (i > 0) ss << ", ";
            ss << shapes[i];
        }
        ss << "]" << '\n';
        ss << indent << "strides: [";
        for (uint32_t i = 0; i < ndims; i++) {
            if (i > 0) ss << ", ";
            ss << strides[i];
        }
        ss << "]" << '\n';
        ss << "}" << '\n';
        return ss.str();
    }

private:
    // The parameterized constructor is private: a fully-initialized Tensor with
    // a real buffer comes only through make_tensor_external() / view ops. (The
    // default constructor is public — see above — for POD/array storage.)
    Tensor(
        void *addr, uint64_t buffer_size_bytes, const uint32_t in_shapes[], uint32_t in_ndims, DataType in_dtype,
        int32_t in_version, bool in_manual_dep = false, AddressSpace in_address_space = AddressSpace::DEVICE
    ) {
        init_external(
            addr, buffer_size_bytes, in_shapes, in_ndims, in_dtype, in_version, in_manual_dep, in_address_space
        );
    }

    // ------------------------------------------------------------------------
    // Internal helpers
    // ------------------------------------------------------------------------

    // view and reshape replace every axis. Carry only the storage and dependency
    // metadata forward so neither operation copies the old shape first.
    void init_view_from(const Tensor &source, uint32_t rank, bool manual) {
        buffer = source.buffer;
        start_offset = source.start_offset;
        owner_task_id = source.owner_task_id;
        address_space = source.address_space;
        dtype = source.dtype;
        ndims = rank;
        version = source.version;
        parallel_group = source.parallel_group;
        manual_dep = manual;
    }

    // Accumulate from the innermost axis out. Singleton axes may have any positive stride.
    struct Geometry {
        uint64_t extent{1};
        uint64_t expected{1};
        bool contiguous{true};

        __attribute__((always_inline)) void include(uint32_t size, uint32_t stride) {
            if (!tensor_stride_is_contiguous(size, stride, expected)) contiguous = false;
            if (size != 0) extent += static_cast<uint64_t>(size - 1) * stride;
            expected *= size;
        }
    };

    void refresh_derived() {
        Geometry geometry;
        for (int32_t i = static_cast<int32_t>(ndims) - 1; i >= 0; --i)
            geometry.include(shapes[i], strides[i]);
        extent_elem_cache = geometry.extent;
        is_contiguous = geometry.contiguous;
    }

    /// Assert the view stays inside the underlying buffer (byte-range safety).
    __attribute__((always_inline)) void assert_in_buffer_bounds() const {
#ifndef NDEBUG
        const uint64_t elem_size = get_element_size(dtype);
        debug_assert(elem_size != 0);
        const uint64_t buffer_elems = (elem_size != 0 && (elem_size & (elem_size - 1)) == 0) ?
                                          (buffer.size >> __builtin_ctzll(elem_size)) :
                                          (buffer.size / elem_size);
        debug_assert(start_offset + extent_elem_cache <= buffer_elems);
#endif
    }

    // Friends that need to construct ChipTensors
    friend struct TaskPayload;
    friend inline Tensor make_tensor_external(
        void *addr, const uint32_t shapes[], uint32_t ndims, DataType dtype, bool manual_dep, int32_t version,
        AddressSpace address_space
    );
    friend inline Tensor make_tensor_strided(
        void *addr, const uint32_t shapes[], const uint32_t strides[], uint32_t ndims, DataType dtype, bool manual_dep,
        int32_t version, AddressSpace address_space
    );
};

static_assert(
    std::is_trivially_copyable_v<Tensor> && std::is_standard_layout_v<Tensor>,
    "the payload holding these is copied to the device verbatim"
);
static_assert(sizeof(Tensor) == 128, "Tensor must be exactly 2 cache lines (128 bytes)");

// =============================================================================
// Tensor factory — canonical construction entry for pre-allocated external
// memory. Lives here (not in the runtime orchestration header) so host-side
// consumers (the nanobind binding, make_chip_tensor_arg) build ChipTensors through the
// same controlled path as the runtime. The resulting Tensor is contiguous:
// start_offset == 0 and strides == row_major(shapes).
// =============================================================================
inline Tensor make_tensor_external(
    void *addr, const uint32_t shapes[], uint32_t ndims, DataType dtype = DataType::FLOAT32, bool manual_dep = false,
    int32_t version = 0, AddressSpace address_space = AddressSpace::DEVICE
) {
    uint64_t total = 1;
    for (uint32_t i = 0; i < ndims; i++) {
        total *= shapes[i];
    }
    return {addr, total * get_element_size(dtype), shapes, ndims, dtype, version, manual_dep, address_space};
}

// =============================================================================
// Tensor factory — a possibly-strided external view. `addr` is the view origin
// (start_offset == 0); `strides[]` are element strides (may be non-row-major, as
// from a transpose / permute / step-sliced Tensor). Derived fields
// (extent_elem_cache, is_contiguous) are recomputed from shapes + strides;
// buffer.size is the element extent in bytes.
// =============================================================================
inline Tensor make_tensor_strided(
    void *addr, const uint32_t shapes[], const uint32_t strides[], uint32_t ndims, DataType dtype = DataType::FLOAT32,
    bool manual_dep = false, int32_t version = 0, AddressSpace address_space = AddressSpace::DEVICE
) {
    always_assert(ndims > 0 && ndims <= MAX_TENSOR_DIMS);
    Tensor t{};
    t.buffer.addr = reinterpret_cast<uint64_t>(addr);
    t.ndims = ndims;
    t.dtype = dtype;
    t.version = version;
    t.parallel_group = 0;
    t.manual_dep = manual_dep;
    t.address_space = address_space;
    t.start_offset = 0;
    t.owner_task_id = TaskId::invalid();
    for (uint32_t i = 0; i < ndims; i++) {
        t.shapes[i] = shapes[i];
        t.strides[i] = strides[i];
    }
    t.refresh_derived();  // extent_elem_cache + is_contiguous from shapes/strides
    t.buffer.size = t.extent_elem_cache * get_element_size(dtype);
    return t;
}

}  // namespace simpler::hbg
