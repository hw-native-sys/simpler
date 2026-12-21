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
#include "rows.h"
namespace exchange {
inline uint8_t *range(const peer::Endpoint &view, uint64_t offset, uint64_t bytes) {
    if (!view.sram_visible || !view.sram || view.published || offset > view.extent || bytes > view.extent - offset ||
        view.sram > UINT64_MAX - offset || view.sram + offset > UINT64_MAX - bytes)
        __builtin_trap();
    return reinterpret_cast<uint8_t *>(view.sram + offset);
}

inline void
read_indexed_row(const peer::Endpoint &src, unsigned index, unsigned pitch, unsigned rows, uint8_t *destination) {
    if (!pitch || !rows) __builtin_trap();
    const auto length = uint64_t(rows) * pitch;
    copy_bytes(destination, range(src, uint64_t(index) * pitch, length), length);
}

inline void gather_segment(unsigned pe, uint8_t *local, const peer::Endpoint &src, uint64_t offset, uint64_t bytes) {
    const auto first = bytes * pe / 4, end = bytes * (pe + 1) / 4;
    if (end > first) copy_bytes(local + first, range(src, offset, bytes) + first, end - first);
}

inline void
scatter_segment(unsigned pe, const uint8_t *local, const peer::Endpoint &dst, uint64_t offset, uint64_t bytes) {
    const auto first = bytes * pe / 4, end = bytes * (pe + 1) / 4;
    if (end > first) copy_bytes(range(dst, offset, bytes) + first, local + first, end - first);
}

// A short batch stripes a row across all PEs. Otherwise a PE owns complete rows.
inline void multicast_indexed_row(
    const uint8_t *pool, uint64_t rows, uint64_t index, uint32_t pitch, uint8_t *local, const peer::Endpoint &other,
    uint32_t destination, uint32_t count, unsigned pe
) {
    if (!pitch || index >= rows || rows > UINT64_MAX / pitch || destination >= count || pe >= 4 ||
        uint64_t(count) * pitch > other.extent)
        __builtin_trap();
    const auto offset = uint64_t(destination) * pitch;
    auto *remote = range(other, offset, pitch);
    const auto *source = pool + index * pitch;
    const auto end = count < 4 ? uint64_t(pitch) * (pe + 1) / 4 : pitch;
    for (uint64_t i = count < 4 ? uint64_t(pitch) * pe / 4 : 0; i < end; i += 128) {
        const auto width = end - i < 128 ? end - i : 128;
        pto::VecTileM16<uint8_t, 1, 128, 1, pto::DYNAMIC> row(width);
        using Bytes = pto::global_tensor<uint8_t, pto::RowMajor<1, 128>>;
        Bytes input(const_cast<uint8_t *>(source + i)), first(local + offset + i), second(remote + i);
        pto::TLOAD(row, input);
        pto::TSTORE(first, row);
        pto::TSTORE(second, row);
    }
}
}  // namespace exchange
