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
#include <wse/collective_group.h>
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

// Each contiguous set of Ranks placements defines an independent collective.
template <size_t Ranks, size_t N, class Buffer>
inline void prepare_tables(
    const std::array<Placement, N> &members, const std::array<uint8_t *, N> &frames, unsigned table_offset,
    unsigned ready_offset, unsigned required, Buffer buffer
) {
    static_assert(N % Ranks == 0);
    using Group = wse::CollectiveGroup<Ranks>;
    using Buffers = std::array<wse::CollectiveBuffer, Ranks>;
    if (ready_offset >= table_offset || table_offset > required || table_offset % alignof(Group) ||
        sizeof(Group) + sizeof(Buffers) > required - table_offset)
        throw std::invalid_argument("Invalid collective table extent");
    for (size_t first = 0; first < N; first += Ranks) {
        Group group{};
        Buffers buffers{};
        bool built = false;
        for (size_t owner = first; owner < first + Ranks; ++owner) {
            auto *frame = frames[owner];
            // Only local frames are mapped here. A new deployment resets the first byte.
            if (!frame || frame[ready_offset]) continue;
            if (!built) {
                for (size_t rank = 0; rank < Ranks; ++rank) {
                    const auto &member = members[first + rank];
                    for (const auto &other : members)
                        if (&member != &other && member.key() == other.key())
                            throw std::invalid_argument("Duplicate collective Core");
                    group.members[rank] = {member.device, member.core};
                    buffers[rank] = buffer(member.offset);
                    if (!wse::detail::valid_buffers(buffers[rank], uint64_t(member.offset) + required, false))
                        throw std::invalid_argument("Invalid collective buffer layout");
                }
                built = true;
            }
            group.local_rank = owner - first;
            std::memset(frame, 0, required);
            std::memcpy(frame + table_offset, &group, sizeof(group));
            std::memcpy(frame + table_offset + sizeof(group), buffers.data(), sizeof(buffers));
            frame[ready_offset] = 1;
        }
    }
}
}  // namespace dsv41::orchestration
