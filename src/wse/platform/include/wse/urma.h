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

#include "intrinsic.h"
#include "sram_access.h"
#include "wse/urma_types.h"
#include "wse/global_address.h"
#include <stdexcept>

namespace wse {
namespace detail {
inline bool urma_is_local(const UrmaTensor &ref) { return (ref.flags & UrmaTensorLocal) != 0; }

inline void
check_urma_tensor(const UrmaPort &port, const UrmaTensor &ref, uint64_t rows, uint64_t width, uint64_t stride) {
    uint64_t extent = 0;
    if (!ref.address || !ref.bytes || ref.engine != port.identity || !tensor_byte_extent(ref.layout, extent) ||
        ref.offset > extent || ref.bytes > extent - ref.offset || !ref.access ||
        (ref.access & ~(UrmaAccessRead | UrmaAccessWrite)) || ((ref.flags & UrmaTensorContiguous) && ref.layout.dims))
        throw std::invalid_argument("invalid or stale WSE URMA Tensor reference");
    if (!rows || !width || width > ref.bytes || (rows > 1 && stride > (ref.bytes - width) / (rows - 1)))
        throw std::out_of_range("WSE URMA transfer exceeds Tensor view");
    if (ref.layout.dims && !occupied_rows(ref.layout, ref.offset, rows, width, stride))
        throw std::out_of_range("WSE URMA transfer intersects a Tensor view hole");
}

inline void check_urma_contiguous(const UrmaTensor &dst, const UrmaTensor &src) {
    if (!(dst.flags & src.flags & UrmaTensorContiguous))
        throw std::invalid_argument("WSE URMA requires contiguous Tensor views");
}

struct UrmaBinding {
    const UrmaPort &port;
    uint32_t worker;
    uint64_t task;

    UrmaTensor local_tensor(const Tensor &tensor) const {
        uint64_t address = 0, bytes = 0;
        if (!tensor_span(tensor, address, bytes)) throw std::invalid_argument("invalid WSE URMA local Tensor");
        TensorByteLayout layout{};
        tensor_byte_layout(tensor, layout);
        return port.local_tensor(port.engine, worker, address, bytes, tensor.is_contiguous, layout);
    }

    UrmaSubscription subscribe(uint64_t address, uint64_t expected) const {
        if (expected > UINT32_MAX) throw std::out_of_range("WSE URMA byte threshold exceeds counter capacity");
        return port.subscribe(port.engine, worker, task, address, static_cast<uint32_t>(expected));
    }

    UrmaSubscription subscribe(const UrmaTensor &ref, uint64_t expected) const {
        if (!urma_is_local(ref)) throw std::invalid_argument("WSE URMA subscription requires a local counter Tensor");
        check_urma_tensor(port, ref, 1, sizeof(uint32_t), 0);
        return subscribe(ref.address, expected);
    }
};

inline UrmaBinding urma_binding(const int64_t *args) {
    const auto worker = current_worker_id();
    const auto *global = args ? reinterpret_cast<const GlobalContext *>(args[SPMD_GLOBAL_CONTEXT_INDEX]) : nullptr;
    const auto *local = args ? reinterpret_cast<const LocalContext *>(args[SPMD_LOCAL_CONTEXT_INDEX]) : nullptr;
    if (worker < 0 || !global || !global->urma || !local)
        throw std::logic_error("WSE URMA requires an active PE and port");
    return {*global->urma, static_cast<uint32_t>(worker), local->task_ref};
}
}  // namespace detail

// Write is issued by the source Core; Read by the destination Core.
// All addresses are owning-Device L2 PA (local simulated byte addresses).
inline UrmaEvent urma_submit(const int64_t *args, const UrmaTransfer &transfer) {
    const auto [port, worker, task] = detail::urma_binding(args);
    return port.submit(port.engine, worker, task, transfer);
}

inline UrmaEvent urma_write(
    const int64_t *args, uint64_t dst, uint64_t src, uint32_t peer_rank, uint64_t bytes, uint64_t notify_address = 0
) {
    return urma_submit(args, {dst, src, 1, bytes, bytes, bytes, notify_address, peer_rank, UrmaOperation::Write});
}

inline UrmaEvent urma_read(
    const int64_t *args, uint64_t dst, uint64_t src, uint32_t peer_rank, uint64_t bytes, uint64_t notify_address = 0
) {
    return urma_submit(args, {dst, src, 1, bytes, bytes, bytes, notify_address, peer_rank, UrmaOperation::Read});
}

// Local Tensor views use their existing mapped storage; remote views are
// communication-only references to boundary storage selected by the Host.
inline UrmaTensor urma_tensor(const int64_t *args, const Tensor &tensor) {
    return detail::urma_binding(args).local_tensor(tensor);
}

// Forward global_addr and bytes as Graph boundary scalars. Resolve the physical
// Device against this submission, including sparse or reordered rank lists.
inline UrmaTensor urma_peer_tensor(
    const int64_t *args, uint64_t global_addr, uint64_t bytes, uint32_t access, TensorByteLayout layout = {}
) {
    const auto &port = detail::urma_binding(args).port;
    const auto address = global_l2_address(global_addr);
    if (!layout.dims && !layout.dense_bytes) layout.dense_bytes = bytes;
    if (!address || bytes > L2AddressMask + 1 - address || !valid_tensor_byte_layout(layout, bytes))
        throw std::invalid_argument("invalid WSE URMA peer Tensor range or layout");
    const auto rank = port.peer_rank(port.engine, global_device(global_addr));
    return {address, bytes, port.identity, rank, layout.dims ? 0u : UrmaTensorContiguous, 0, access, layout};
}

// TaskArgs.add_peer_tensor supplies a global address, a header and one shape/stride pair per axis.
// The index is the first slot in the kernel argument array, after any local Tensors.
inline UrmaTensor urma_peer_arg(const int64_t *args, uint32_t index) {
    if (index > SPMD_LOCAL_CONTEXT_INDEX - 2) throw std::out_of_range("invalid WSE peer Tensor index");
    const uint64_t header = args[index + 1];
    Tensor view{};
    view.ndims = header & 0xff;
    view.dtype = static_cast<DataType>((header >> 8) & 0xff);
    const auto access = header >> 16;
    if (!view.ndims || view.ndims > MAX_TENSOR_DIMS || index + 2 + view.ndims > SPMD_LOCAL_CONTEXT_INDEX ||
        !get_element_size(view.dtype) || !access || access > (UrmaAccessRead | UrmaAccessWrite))
        throw std::invalid_argument("invalid WSE peer Tensor header");
    uint64_t expected = 1;
    bool contiguous = true;
    for (int i = view.ndims - 1; i >= 0; --i) {
        const uint64_t axis = args[index + 2 + i];
        view.shapes[i] = axis >> 32;
        view.strides[i] = static_cast<uint32_t>(axis);
        if (!view.shapes[i] || !view.strides[i]) throw std::invalid_argument("invalid WSE peer Tensor axis");
        contiguous &= tensor_stride_is_contiguous(view.shapes[i], view.strides[i], expected);
        expected *= view.shapes[i];
    }
    const auto bytes = view_extent_bytes(view.shapes, view.strides, view.ndims, view.dtype);
    TensorByteLayout layout{};
    tensor_byte_layout(view, layout);
    auto peer = urma_peer_tensor(args, args[index], bytes, access, layout);
    if (!contiguous) peer.flags &= ~UrmaTensorContiguous;
    return peer;
}

inline UrmaTensor urma_offset(UrmaTensor ref, uint64_t offset, uint64_t bytes = 0) {
    if (!ref.address || offset >= ref.bytes || offset > UINT64_MAX - ref.address || offset > UINT64_MAX - ref.offset ||
        bytes > ref.bytes - offset)
        throw std::out_of_range("WSE URMA Tensor offset exceeds view");
    ref.address += offset;
    ref.offset += offset;
    ref.bytes = bytes ? bytes : ref.bytes - offset;
    return ref;
}

inline UrmaEvent urma_submit(const int64_t *args, const UrmaTensorTransfer &t) {
    const auto [port, worker, task] = detail::urma_binding(args);
    detail::check_urma_tensor(port, t.dst, t.rows, t.row_bytes, t.dst_stride_bytes);
    detail::check_urma_tensor(port, t.src, t.rows, t.row_bytes, t.src_stride_bytes);
    const bool read = t.operation == UrmaOperation::Read;
    if (t.dst.rank == t.src.rank || detail::urma_is_local(t.dst) != read || detail::urma_is_local(t.src) == read)
        throw std::invalid_argument("WSE URMA Tensor endpoints must match the issuing Device and operation");
    if (!(t.dst.access & UrmaAccessWrite) || !(t.src.access & UrmaAccessRead))
        throw std::invalid_argument("WSE URMA Tensor access role does not permit transfer");
    if (t.notify.address) {
        detail::check_urma_tensor(port, t.notify, 1, sizeof(uint32_t), 0);
        if (t.notify.rank != t.dst.rank || detail::urma_is_local(t.notify) != read ||
            !(t.notify.access & UrmaAccessWrite))
            throw std::invalid_argument("WSE URMA Notify Tensor must belong to the writable destination");
    }
    return port.submit(
        port.engine, worker, task,
        {t.dst.address, t.src.address, t.rows, t.row_bytes, t.src_stride_bytes, t.dst_stride_bytes, t.notify.address,
         read ? t.src.rank : t.dst.rank, t.operation}
    );
}

inline UrmaEvent
urma_write(const int64_t *args, UrmaTensor dst, UrmaTensor src, uint64_t bytes, UrmaTensor notify = {}) {
    detail::check_urma_contiguous(dst, src);
    return urma_submit(args, UrmaTensorTransfer{dst, src, 1, bytes, bytes, bytes, notify, UrmaOperation::Write});
}

inline UrmaEvent
urma_write(const int64_t *args, UrmaTensor dst, const Tensor &src, uint64_t bytes, UrmaTensor notify = {}) {
    return urma_write(args, dst, urma_tensor(args, src), bytes, notify);
}

inline UrmaEvent
urma_read(const int64_t *args, UrmaTensor dst, UrmaTensor src, uint64_t bytes, UrmaTensor notify = {}) {
    detail::check_urma_contiguous(dst, src);
    return urma_submit(args, UrmaTensorTransfer{dst, src, 1, bytes, bytes, bytes, notify, UrmaOperation::Read});
}

inline UrmaEvent
urma_read(const int64_t *args, const Tensor &dst, UrmaTensor src, uint64_t bytes, UrmaTensor notify = {}) {
    return urma_read(args, urma_tensor(args, dst), src, bytes, notify);
}

inline UrmaEvent
urma_read(const int64_t *args, const Tensor &dst, UrmaTensor src, uint64_t bytes, const Tensor &notify) {
    return urma_read(args, dst, src, bytes, urma_tensor(args, notify));
}

// Query completion without consuming the event or releasing its ticket.
inline bool urma_test(const int64_t *args, UrmaEvent event) {
    const auto [port, worker, task] = detail::urma_binding(args);
    return port.test(port.engine, worker, event);
}

// Successful completion includes destination memory commit and optional notification.
// Requests to the same peer complete in order. Different peers may complete independently.
// A successful wait consumes the event and releases the submitting PE's ticket.
inline void urma_wait_source(const int64_t *args, UrmaEvent event) {
    const auto [port, worker, task] = detail::urma_binding(args);
    port.wait_source(port.engine, worker, event);
}

// Subscribe to a cumulative byte count at a local application SRAM L2 PA.
// A subscription owns no ticket and never resets the counter. The application
// initializes/resets the uint32_t counter and must avoid wraparound.
inline UrmaSubscription urma_subscribe(const int64_t *args, uint64_t address, uint64_t expect_cnt) {
    return detail::urma_binding(args).subscribe(address, expect_cnt);
}

inline UrmaSubscription urma_subscribe(const int64_t *args, UrmaTensor ref, uint64_t expect_cnt) {
    return detail::urma_binding(args).subscribe(ref, expect_cnt);
}

inline UrmaSubscription urma_subscribe(const int64_t *args, const Tensor &counter, uint64_t expect_cnt) {
    const auto binding = detail::urma_binding(args);
    return binding.subscribe(binding.local_tensor(counter), expect_cnt);
}

inline bool urma_test(const int64_t *args, UrmaSubscription sub) {
    const auto [port, worker, task] = detail::urma_binding(args);
    return port.test_notify(port.engine, worker, sub);
}

inline void urma_wait_notify(const int64_t *args, UrmaSubscription sub) {
    const auto [port, worker, task] = detail::urma_binding(args);
    port.wait_notify(port.engine, worker, sub);
}
}  // namespace wse
