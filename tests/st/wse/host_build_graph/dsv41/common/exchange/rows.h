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
#include <type_traits>
#include "../peer.h"

namespace exchange {
inline void copy_bytes(uint8_t *dst, const uint8_t *src, uint64_t bytes) { peer::copy_bytes(dst, src, bytes); }

// A directory of equal-width shards can be indexed directly by logical owner.
// The caller encloses all fields from the same ready sources in one barrier pair.
struct UniformColumns {
    uint32_t width;
    uint32_t operator[](uint32_t i) const { return width * i; }
};

template <class Prefix, class SourceAt>
inline void gather_rows(
    unsigned pe, unsigned rows, unsigned members, Prefix prefix, SourceAt source_at, uint8_t *dest, unsigned rank = 0,
    unsigned destination_limit = 0, int destination_rank = -1, unsigned source_stripes = 0
) {
    if (!members || rank >= members || pe >= 4 || (source_stripes && source_stripes != destination_limit) ||
        destination_limit > members || (destination_limit && destination_rank != -1) || destination_rank < -1 ||
        (destination_rank >= 0 && static_cast<uint64_t>(destination_rank) >= members) || prefix[0] != 0)
        __builtin_trap();
    if (destination_rank < 0 ? (!destination_limit || rank < destination_limit) :
                               rank == static_cast<uint64_t>(destination_rank)) {
        const uint32_t pitch = prefix[members];
        // Assign whole uniform shards to PEs, including sub-Tile scale records.
        const bool whole = std::is_same_v<Prefix, UniformColumns> && members % 4 == 0 && !source_stripes;
        for (uint32_t peer = whole ? pe : 0; peer < members; peer += whole ? 4 : 1) {
            // Rank zero receives every stripe. Other receivers gather their own stripe.
            if (source_stripes && rank && peer % source_stripes != rank) continue;
            if (prefix[peer + 1] < prefix[peer]) __builtin_trap();
            const auto width = prefix[peer + 1] - prefix[peer];
            if (!width) continue;
            const uint64_t n = static_cast<uint64_t>(rows) * width;
            const auto *src = source_at(peer, n);
            uint64_t pos = whole ? 0 : n * pe / 4, end = whole ? n : n * (pe + 1) / 4;
            while (pos < end) {
                const auto row = pos / width, col = pos % width;
                const uint64_t available = width - col;
                const auto bytes = available < end - pos ? available : end - pos;
                auto *to = dest + row * pitch + prefix[peer] + col;
                copy_bytes(to, src + pos, bytes);
                pos += bytes;
            }
        }
    }
}

// One indexed contribution per receiver. Multiple receivers may select the
// same source. The enclosing Group orders readiness and the final reader.
inline void gather_input(unsigned pe, const peer::Endpoint &source, uint8_t *dest, uint32_t length) {
    if (!source.sram_visible || !source.sram || source.extent != length || !length) __builtin_trap();
    gather_rows(
        pe, 1, 1, UniformColumns{length},
        [&](unsigned, uint64_t) {
            return reinterpret_cast<const uint8_t *>(source.sram);
        },
        dest
    );
}

inline void gather_input(unsigned pe, const Tensor &source, uint8_t *dest, uint32_t length) {
    if (!source.is_contiguous || source.nbytes() != length || !length) __builtin_trap();
    gather_rows(
        pe, 1, 1, UniformColumns{length},
        [&](unsigned, uint64_t) {
            return reinterpret_cast<const uint8_t *>(source.buffer.addr) +
                   source.start_offset * get_element_size(source.dtype);
        },
        dest
    );
}

inline void gather_rows(
    const peer::Group &lane, uint32_t pe, uint32_t rows, const uint32_t *prefix, const uint8_t *local_source,
    uint8_t *dest, int destination_rank, unsigned destination_limit = 0, unsigned source_stripes = 0
) {
    auto source_at = [&](unsigned member, uint64_t bytes) {
        return reinterpret_cast<const uint8_t *>(
            lane.peer_address(member, reinterpret_cast<uint64_t>(local_source), bytes)
        );
    };
    if (lane.has_barrier()) lane.sync();
    gather_rows(
        pe, rows, lane.size(), prefix, source_at, dest, lane.rank(), destination_limit, destination_rank, source_stripes
    );
    if (lane.has_barrier()) lane.sync();
}

inline void allgather_inplace(
    const peer::Group &lane, unsigned pe, const uint32_t *prefix, uint8_t *packet, int destination_rank = -1
) {
    pipe_sync();
    lane.sync();
    if (destination_rank < 0 || lane.rank() == static_cast<unsigned>(destination_rank)) {
        for (unsigned peer = 0; peer < lane.size(); ++peer) {
            if (peer == lane.rank()) continue;
            const unsigned width = prefix[peer + 1] - prefix[peer];
            const unsigned first = prefix[peer] + width * pe / 4;
            const unsigned last = prefix[peer] + width * (pe + 1) / 4;
            auto *dst = packet + first;
            auto *src = reinterpret_cast<const uint8_t *>(
                lane.peer_address(peer, reinterpret_cast<uint64_t>(dst), last - first)
            );
            copy_bytes(dst, src, last - first);
        }
    }
    pipe_sync();
    lane.sync();
}

// The root reads its own contribution directly. All lanes owe a consumed sync after the gather.
inline void begin_gather_others(
    const peer::Group &lane, unsigned pe, const uint8_t *local, uint8_t *dest, unsigned bytes, unsigned root
) {
    if (root >= lane.size()) __builtin_trap();
    pipe_sync();
    lane.sync();
    if (lane.rank() == root) {
        gather_rows(
            pe, 1, lane.size() - 1, UniformColumns{bytes},
            [&](unsigned index, uint64_t n) {
                const unsigned rank = index < root ? index : index + 1;
                return reinterpret_cast<const uint8_t *>(lane.peer_address(rank, reinterpret_cast<uint64_t>(local), n));
            },
            dest
        );
    }
    pipe_sync();
}
}  // namespace exchange
