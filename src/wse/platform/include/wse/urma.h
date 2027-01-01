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
#include <stdexcept>

namespace wse {
namespace detail {

// Collapse logical axes only when a single pitched copy preserves their order.
struct TensorRows {
    uint64_t count, width, stride;
};

inline TensorRows tensor_rows(const simpler::hbg::TensorData &t, uint64_t bytes) {
    if (t.is_contiguous) return {1, bytes, bytes};

    const auto unit = get_element_size(t.dtype);
    TensorRows rows{1, unit, 0};
    for (uint32_t i = t.ndims; i-- > 0;) {
        if (t.shapes[i] == 1) continue;
        const auto pitch = t.strides[i] * unit;
        if (!rows.stride && pitch == rows.width) {
            rows.width *= t.shapes[i];
            continue;
        }
        if (!rows.stride) rows.stride = pitch;
        if (pitch != rows.stride * rows.count)
            throw std::invalid_argument("WSE URMA Tensor requires more than one row pitch");
        rows.count *= t.shapes[i];
    }
    return rows;
}

struct UrmaBinding {
    const UrmaPort &port;
    uint32_t worker;

    UrmaEvent submit(const UrmaRequest &request) const { return port.submit(port.engine, worker, request); }
};

inline UrmaBinding urma_binding(const int64_t *args) {
    const auto worker = current_worker_id();
    const auto *global = args ? reinterpret_cast<const GlobalContext *>(args[SPMD_GLOBAL_CONTEXT_INDEX]) : nullptr;
    if (worker < 0 || !global || !global->urma) throw std::logic_error("WSE URMA requires an active PE and port");
    return {*global->urma, static_cast<uint32_t>(worker)};
}

inline UrmaEvent
transfer_tensors(const int64_t *args, const Tensor &dst, const Tensor &src, uint32_t rank, UrmaOperation operation) {
    const auto binding = urma_binding(args);
    uint64_t dst_addr, dst_bytes, src_addr, src_bytes;
    if (!tensor_span(dst, dst_addr, dst_bytes) || !tensor_span(src, src_addr, src_bytes))
        throw std::invalid_argument("invalid WSE URMA local Tensor");
    const auto src_rows = tensor_rows(src, src_bytes), dst_rows = tensor_rows(dst, dst_bytes);
    const auto &shape = src_rows.count > 1 ? src_rows : dst_rows;
    const auto stride = [&](const TensorRows &r) {
        if (r.count == shape.count && r.width == shape.width) return r.stride;
        // A dense endpoint can pack or unpack the other endpoint's rows.
        if (r.count == 1 && r.width == tensor_mul_sat(shape.count, shape.width)) return shape.width;
        throw std::invalid_argument("incompatible WSE URMA Tensor payloads");
    };
    const auto src_stride = stride(src_rows), dst_stride = stride(dst_rows);
    return binding.submit({dst_addr, src_addr, shape.count, shape.width, src_stride, dst_stride, rank, operation});
}
}  // namespace detail

// The Write destination and Read source are mirrors in this Device's registered win_buffer.
inline UrmaEvent urma_write(const int64_t *args, const Tensor &dst, const Tensor &src, uint32_t peer_rank) {
    return detail::transfer_tensors(args, dst, src, peer_rank, UrmaOperation::Write);
}

inline UrmaEvent urma_read(const int64_t *args, const Tensor &dst, const Tensor &src, uint32_t peer_rank) {
    return detail::transfer_tensors(args, dst, src, peer_rank, UrmaOperation::Read);
}

inline UrmaEvent urma_write(const int64_t *args, uint64_t dst, uint64_t src, uint64_t bytes, uint32_t peer_rank) {
    return detail::urma_binding(args).submit({dst, src, 1, bytes, bytes, bytes, peer_rank, UrmaOperation::Write});
}

inline UrmaEvent urma_read(const int64_t *args, uint64_t dst, uint64_t src, uint64_t bytes, uint32_t peer_rank) {
    return detail::urma_binding(args).submit({dst, src, 1, bytes, bytes, bytes, peer_rank, UrmaOperation::Read});
}

// Query completion without consuming the event or releasing its ticket.
inline bool urma_test(const int64_t *args, UrmaEvent event) {
    const auto [port, worker] = detail::urma_binding(args);
    return port.test(port.engine, worker, event);
}

// Requests to the same peer complete in order. Different peers may complete independently.
// A successful wait consumes the event and releases the submitting PE's ticket.
inline void urma_wait_source(const int64_t *args, UrmaEvent event) {
    const auto [port, worker] = detail::urma_binding(args);
    port.wait_source(port.engine, worker, event);
}
}  // namespace wse
