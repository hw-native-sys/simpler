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
#include "collective_test_group.h"
#include <cstring>

template <size_t N>
constexpr auto place(unsigned index) {
    std::array<wse::CollectiveBuffer, N> buffers{};
    for (unsigned r = 0; r < N; ++r) {
        unsigned off = index * 4096 + r * 32;
        buffers[r] = {off, 256, off + 256, 256, off + 512, 2048, off + 2560, 6};
    }
    return buffers;
}

// Construct the complete per-rank transport metadata before submitting any kernel.
inline void store_tables(uint64_t base, const wse::CollectiveGroup<8> &group) {
    // rank_input clears the whole window on a new deployment. Leave replay state intact.
    auto *ready = reinterpret_cast<uint8_t *>(base + TABLE_OFFSET - 1);
    if (*ready) return;
    TestTables t{};
    t.group = group;
    const auto rank = group.rank();
    t.broadcast = place<8>(0);
    t.gather = place<8>(1);
    t.scatter = place<8>(2);
    t.ag = place<8>(3);
    t.aa = place<8>(4);
    t.agv = place<8>(5);
    const auto aav = place<8>(6);
    t.reduce = place<8>(7);
    t.rs = place<8>(8);
    t.ar = place<8>(9);
    t.tail = place<8>(10);
    t.maximum = place<8>(18);
    t.minimum = place<8>(19);

    constexpr unsigned bytes = 128 * 1024;
    for (unsigned r = 0; r < 8; ++r) {
        const unsigned off = 81920 + r * 32;
        const auto req = wse::allreduce_requirements<float>(8, r, bytes);
        t.large[r] = {
            off, bytes, off + bytes, bytes, off + 2 * bytes, req.scratch_bytes, off + 3 * bytes, req.counter_count
        };
        t.agv_blocks[r] = {0, 16 * r, 4 * (r % 5)};
        const auto size = 4 * ((rank + r) % 5);
        if (!size) continue;
        t.sends[t.count++] = {
            r, aav[rank].src_offset + 16 * r, aav[r].dst_offset + 16 * rank, size, aav[r].notify_offset
        };
        if (r != rank) t.receive.remote_bytes += size;
    }
    t.receive.notify_offset = aav[rank].notify_offset;
    if (rank < 6) {
        t.subgroup.local_rank = rank;
        std::copy_n(group.members.begin(), 6, t.subgroup.members.begin());
        t.six = place<6>(11);
        for (unsigned r = 0; r < 6; ++r) {
            const auto req = wse::allreduce_requirements<float>(6, r, 36);
            t.six[r].scratch_bytes = req.scratch_bytes;
            t.six[r].counter_count = req.counter_count;
        }
        t.broadcast6 = place<6>(12);
        t.gather6 = place<6>(13);
        t.scatter6 = place<6>(14);
        t.ag6 = place<6>(15);
        t.reduce6 = place<6>(16);
        t.rs6 = place<6>(17);
    }
    // Sparse AllToAllV and AllGatherV occupy separate holes and counter pairs.
    t.sparse = place<8>(120);
    for (unsigned r = 0; r < 8; ++r) {
        auto &b = t.sparse[r];
        b.src_bytes = 320;
        b.dst_offset = b.src_offset + 192;
        b.dst_bytes = 64;
        b.counter_count = 1;
        t.gather_blocks[r] = {r % 2 ? 256u : 0u, 8 * r, 8};
    }
    for (unsigned i = 0; i < 2; ++i) {
        const auto peer = (rank + i + 1) % 8;
        t.sparse_sends[i] = {
            peer, t.sparse[rank].src_offset + 256 * i, t.sparse[peer].src_offset + 128 + 32 * i, 32,
            t.sparse[peer].notify_offset
        };
    }
    t.sparse_receive = {t.sparse[rank].notify_offset, 64};
    for (auto &b : t.sparse)
        b.notify_offset += wse::collective_counter_bytes(1);
    for (unsigned i = 0; i < t.replay.size(); ++i)
        t.replay[i] = {(rank + 1) % 8, 501000, 501032, 4 * (i + 1), REPLAY_STATE};
    std::memcpy(reinterpret_cast<void *>(base + TABLE_OFFSET), &t, sizeof(t));
    *ready = 1;
}
