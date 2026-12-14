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
#include "../peer.h"

namespace exchange {
inline void copy_bytes(uint8_t *dst, const uint8_t *src, uint64_t bytes) { peer::copy_bytes(dst, src, bytes); }

inline void gather_rows(
    const peer::Group &lane, uint32_t pe, uint32_t rows, const uint32_t *prefix, const uint8_t *local_source,
    uint8_t *dest, int destination_rank, unsigned destination_limit = 0, unsigned source_stripes = 0
) {
    const auto members = lane.size(), rank = lane.rank();
    if (!members || rank >= members || pe >= 4 || (source_stripes && source_stripes != destination_limit) ||
        destination_limit > members || (destination_limit && destination_rank != -1) || destination_rank < -1 ||
        (destination_rank >= 0 && static_cast<uint64_t>(destination_rank) >= members) || prefix[0] != 0)
        __builtin_trap();
    if (lane.has_barrier()) lane.sync();
    if (destination_rank < 0 ? (!destination_limit || rank < destination_limit) :
                               rank == static_cast<uint64_t>(destination_rank)) {
        const uint32_t pitch = prefix[members];
        for (uint32_t peer = 0; peer < members; ++peer) {
            // Rank zero receives every stripe. Other receivers gather their own stripe.
            if (source_stripes && rank && peer % source_stripes != rank) continue;
            if (prefix[peer + 1] < prefix[peer]) __builtin_trap();
            const auto width = prefix[peer + 1] - prefix[peer];
            if (!width) continue;
            const auto *src = reinterpret_cast<const uint8_t *>(
                lane.peer_address(peer, reinterpret_cast<uint64_t>(local_source), static_cast<uint64_t>(rows) * width)
            );
            // Give each lane a consecutive interval of the full source shard.
            // Rows can be narrower than four bytes (e.g. grouped scales).
            const uint64_t n = static_cast<uint64_t>(rows) * width;
            uint64_t pos = n * pe / 4, end = n * (pe + 1) / 4;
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
    if (lane.has_barrier()) lane.sync();
}

inline void allgather_inplace(const peer::Group &lane, unsigned pe, const uint32_t *prefix, uint8_t *packet) {
    lane.sync();
    for (unsigned peer = 0; peer < lane.size(); ++peer) {
        if (peer == lane.rank()) continue;
        const unsigned width = prefix[peer + 1] - prefix[peer];
        const unsigned first = prefix[peer] + width * pe / 4;
        const unsigned last = prefix[peer] + width * (pe + 1) / 4;
        auto *dst = packet + first;
        auto *src =
            reinterpret_cast<const uint8_t *>(lane.peer_address(peer, reinterpret_cast<uint64_t>(dst), last - first));
        copy_bytes(dst, src, last - first);
    }
    lane.sync();
}
}  // namespace exchange
