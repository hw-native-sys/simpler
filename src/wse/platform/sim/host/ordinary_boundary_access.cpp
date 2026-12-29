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
#include "ordinary_boundary_access.h"
#include "descriptor_table.h"
#include "sram_access.h"
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
// The owner checks ordinary callable bindings, not remotely supplied native
// pointers or transfer-window registrations. Copy these compact immutable
// views before starting the communication service.
template <class T>
std::vector<T> boundary_table(const WseGraphDescriptor &d, uint64_t offset, uint64_t count) {
    const auto *first = wse::descriptor_table<T>(d, offset, count);
    if (!count) return {};
    return {first, first + count};
}
}  // namespace

namespace wse {
UrmaAccessCheck ordinary_access(const WseGraphDescriptor &descriptor) {
    auto views = boundary_table<WseBoundaryView>(descriptor, descriptor.boundary_offset, descriptor.boundary_count);
    auto pools = boundary_table<WsePoolPlan>(descriptor, descriptor.pool_offset, descriptor.pool_count);
    for (const auto &view : views) {
        if (!view.base || !view.bytes || view.bytes > UINT64_MAX - view.base || !view.dense_bytes ||
            view.dense_bytes > view.bytes || view.dims > MAX_TENSOR_DIMS || !view.access ||
            (view.access & ~(WseBoundaryRead | WseBoundaryWrite)))
            throw std::invalid_argument("invalid WSE ordinary boundary view");
        uint64_t extent = view.dense_bytes;
        for (uint32_t axis = 0; axis < view.dims; ++axis) {
            if (!view.strides[axis] || !view.shapes[axis] ||
                view.shapes[axis] - 1 > (view.bytes - extent) / view.strides[axis])
                throw std::invalid_argument("invalid WSE ordinary boundary strides");
            extent += uint64_t(view.shapes[axis] - 1) * view.strides[axis];
        }
        if (extent != view.bytes) throw std::invalid_argument("invalid WSE ordinary boundary extent");
    }
    for (const auto &pool : pools)
        if (!pool.base || !pool.bytes || pool.bytes > UINT64_MAX - pool.base)
            throw std::invalid_argument("invalid WSE graph storage pool");
    return
        [views = std::move(views), pools = std::move(pools)](
            uint64_t address, uint64_t rows, uint64_t bytes, uint64_t stride, bool write, bool notify, bool local_source
        ) {
            if (!rows || !bytes || bytes > UINT64_MAX - address ||
                (rows > 1 && stride > (UINT64_MAX - address - bytes) / (rows - 1)))
                throw std::out_of_range("invalid WSE ordinary binding access shape");
            const uint64_t extent = (rows - 1) * stride + bytes;
            for (const auto &pool : pools) {
                const auto end = pool.base + pool.bytes;
                if (address >= end || pool.base >= address + extent) continue;
                // The bounding span can cross a pool only through a stride hole.
                // Check the last row beginning before the pool ends.
                const uint64_t row = stride ? std::min(rows - 1, (end - 1 - address) / stride) : 0;
                if (address + row * stride + bytes > pool.base)
                    throw std::invalid_argument("WSE communication accesses a graph-owned SRAM pool");
            }
            // The issuing PE orders a locally produced Write source. A remote Read
            // cannot assume that an entry-OUT binding has been produced yet.
            const auto access = (write || notify) ? WseBoundaryWrite :
                                local_source      ? (WseBoundaryRead | WseBoundaryWrite) :
                                                    WseBoundaryRead;
            for (const auto &view : views) {
                if (!(view.access & access) || address < view.base || extent > view.bytes ||
                    address - view.base > view.bytes - extent)
                    continue;
                if (!view.dims) return;
                bool covered = true;
                for (uint64_t row = 0; row < rows; ++row)
                    if (!wse::occupied_bytes(view, address - view.base + row * stride, bytes)) {
                        covered = false;
                        break;
                    }
                if (covered) return;
            }
            throw std::out_of_range("WSE communication is outside an ordinary callable binding or its access role");
        };
}
}  // namespace wse
