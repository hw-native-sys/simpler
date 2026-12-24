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

#include "wse/dma_types.h"
#include <algorithm>
#include <stdexcept>

namespace wse {
namespace detail {
inline void validate_notify_address(uint64_t address) {
    if (!address || address % alignof(uint32_t))
        throw std::invalid_argument("WSE WriteWithNotify requires an aligned nonzero counter address");
}
}  // namespace detail

// Validate the complete virtual address calculation before publishing any DMA descriptors.
// The DMA port checks the physical window and Device ownership of each segment.
inline uint32_t write_notify_bytes(const DmaTransfer &t) {
    detail::validate_notify_address(t.notify_address);
    if (!t.rows || !t.row_bytes || t.rows > UINT32_MAX / t.row_bytes)
        throw std::out_of_range("WSE WriteWithNotify byte count outside counter range");
    if (t.rows > 1 && t.dst_stride_bytes < t.row_bytes)
        throw std::invalid_argument("WSE WriteWithNotify destination rows overlap");
    const auto check = [&](uint64_t base, uint64_t stride) {
        const auto tail = t.row_bytes - 1;
        if (!base || tail > UINT64_MAX - base || (t.rows > 1 && stride > (UINT64_MAX - base - tail) / (t.rows - 1)))
            throw std::out_of_range("WSE WriteWithNotify payload address overflow");
        // The final row starting before the counter ends also has the greatest end address.
        const auto last = t.notify_address + (sizeof(uint32_t) - 1);
        if (last < base) return;
        const auto row = stride ? std::min(t.rows - 1, (last - base) / stride) : 0;
        if (base + row * stride + tail >= t.notify_address)
            throw std::invalid_argument("WSE WriteWithNotify counter overlaps payload");
    };
    check(t.src, t.src_stride_bytes);
    check(t.dst, t.dst_stride_bytes);
    return static_cast<uint32_t>(t.rows * t.row_bytes);
}

template <class Emit>
inline void for_each_write_notify_segment(const DmaTransfer &t, Emit &&emit, uint64_t max_bytes = UINT32_MAX) {
    write_notify_bytes(t);
    if (!max_bytes || max_bytes > UINT32_MAX)
        throw std::out_of_range("WSE WriteWithNotify segment size outside descriptor range");
    for (uint64_t row = 0; row < t.rows; ++row) {
        for (uint64_t offset = 0; offset < t.row_bytes; offset += max_bytes) {
            const auto length = std::min(max_bytes, t.row_bytes - offset);
            emit(
                DmaTransfer{
                    t.dst + row * t.dst_stride_bytes + offset, t.src + row * t.src_stride_bytes + offset, 1, length, 0,
                    0, t.notify_address
                }
            );
        }
    }
}
}  // namespace wse
