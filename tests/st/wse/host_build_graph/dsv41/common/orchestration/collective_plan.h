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
#include <wse/collective_requirements.h>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>

namespace dsv41::orchestration {
struct Placement {
    uint32_t device, core, offset;
    auto key() const { return std::tie(device, core); }
};

// Both operands must be contiguous, disjoint views of the executing Core's SRAM.
inline uint32_t frame_offset(
    uint64_t window, uint64_t capacity, uint64_t address, uint64_t size, uint32_t required, uint32_t alignment
) {
    if (size < required)
        throw std::invalid_argument(
            "Operator workspace too small: required " + std::to_string(required) + " bytes, available " +
            std::to_string(size) + " bytes"
        );
    if (!alignment || address < window || size > capacity || address - window > capacity - size ||
        address - window > UINT32_MAX - required || address % alignment || (address - window) % alignment)
        throw std::invalid_argument("Invalid collective frame extent or alignment");
    return static_cast<uint32_t>(address - window);
}

template <class Window, class Tensor>
inline uint32_t workspace_offset(
    const Window &window, const Tensor &io, const Tensor &workspace, unsigned io_bytes, unsigned required,
    unsigned alignment
) {
    auto offset = [&](const Tensor &t, unsigned bytes) {
        const auto address = t.buffer.addr + t.start_offset;
        if (address < t.buffer.addr || !t.is_contiguous || t.dtype != decltype(t.dtype)::UINT8 ||
            t.address_space != decltype(t.address_space)::DEVICE)
            throw std::invalid_argument("Invalid operator SRAM tensor");
        return frame_offset(window.base, window.bytes, address, t.nbytes(), bytes, alignment);
    };
    if (io.nbytes() != io_bytes) throw std::invalid_argument("Invalid operator I/O size");
    const auto input = offset(io, io_bytes);
    const auto start = offset(workspace, required);
    if (start < uint64_t(input) + io_bytes && input < uint64_t(start) + workspace.nbytes())
        throw std::invalid_argument("Operator workspace overlaps I/O");
    return start;
}

// Parent membership is canonicalized in define_group. WO selects eight of
// sixteen local Cores. HC selects the same lane across all eighty Cores.
template <size_t Ranks, size_t Lanes, size_t N, class Buffer>
inline void prepare_tables(
    const std::array<Placement, N> &members, const std::array<uint8_t *, N> &frames, unsigned table_offset,
    unsigned ready_offset, unsigned required, Buffer buffer
) {
    static_assert(N % Ranks == 0);
    struct Table {
        std::array<uint32_t, Ranks> indices;
        std::array<wse::CollectiveBuffer, Ranks> buffers;
    };
    static_assert(sizeof(Table) == Ranks * (sizeof(uint32_t) + sizeof(wse::CollectiveBuffer)));
    if (ready_offset >= table_offset || table_offset > required || sizeof(Table) * Lanes > required - table_offset)
        throw std::invalid_argument("Invalid collective table extent");
    for (size_t first = 0; first < N; first += Ranks) {
        std::array<Table, Lanes> tables;
        bool built = false;
        for (size_t owner = first; owner < first + Ranks; ++owner) {
            auto *frame = frames[owner];
            // Only local frames are mapped here. A new deployment resets the first byte.
            if (!frame || frame[ready_offset]) continue;
            if (!built) {
                for (size_t rank = 0; rank < Ranks; ++rank) {
                    const auto &member = members[first + rank];
                    uint32_t parent = 0;
                    for (const auto &other : members) {
                        if (&member != &other && member.key() == other.key())
                            throw std::invalid_argument("Duplicate collective Core");
                        if (other.key() < member.key()) ++parent;
                    }
                    for (unsigned pe = 0; pe < Lanes; ++pe) {
                        auto &table = tables[pe];
                        table.indices[rank] = 4 * parent + pe;
                        table.buffers[rank] = buffer(member.offset, pe);
                        if (!wse::detail::valid_buffers(table.buffers[rank], uint64_t(member.offset) + required, false))
                            throw std::invalid_argument("Invalid collective buffer layout");
                    }
                }
                built = true;
            }
            std::memset(frame, 0, required);
            std::memcpy(frame + table_offset, tables.data(), sizeof(tables));
            frame[ready_offset] = 1;
        }
    }
}
}  // namespace dsv41::orchestration
