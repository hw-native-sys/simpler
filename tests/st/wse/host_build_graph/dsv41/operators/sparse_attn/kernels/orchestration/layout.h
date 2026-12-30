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
#include <array>
#include <cstdint>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>
namespace sparse_attn_layout {
// Pure-sender Block scalar: notify offset (low 32 bits), destination Core (8 bits), byte length (high 24 bits).
struct SenderWord {
    uint32_t notify_offset, dst_core, bytes;

    static constexpr uint64_t pack(uint32_t notify_offset, uint32_t dst_core, uint32_t bytes) {
        return uint64_t(notify_offset) | (uint64_t(dst_core) << 32) | (uint64_t(bytes) << 40);
    }

    static constexpr SenderWord unpack(uint64_t word) {
        return {
            static_cast<uint32_t>(word),
            static_cast<uint32_t>((word >> 32) & 0xffu),
            static_cast<uint32_t>(word >> 40),
        };
    }
};

template <size_t N>
struct GroupTable {
    wse::CollectiveGroup<N> group;
    std::array<wse::CollectiveBuffer, N> buffers;
};
constexpr uint64_t META = 0;
constexpr uint64_t QUERY = 64;
constexpr uint64_t DELIVERY = QUERY + 64 * 512 * 2;
constexpr uint64_t DELIVERY_BYTES = 8192;
constexpr uint64_t DELIVERY_EXT_INFO = DELIVERY + 7424;
constexpr uint64_t DELIVERY_EXT_NOTIFY = DELIVERY + 7936;
constexpr unsigned MAX_EXT_RECVS = 32;
constexpr unsigned MAX_EXT_SENDS_PER_CORE = 6;
struct ExtRecvEntry {
    uint32_t src_core, bytes, notify_offset;
};
struct ExtRecvTable {
    uint32_t count;
    uint32_t local_core;
    ExtRecvEntry entries[MAX_EXT_RECVS];
};
static_assert(DELIVERY_EXT_INFO + sizeof(ExtRecvTable) <= DELIVERY_EXT_NOTIFY);
static_assert(DELIVERY_EXT_NOTIFY + MAX_EXT_RECVS * 8 <= DELIVERY + DELIVERY_BYTES);
constexpr uint64_t ALL_STATS = DELIVERY + DELIVERY_BYTES;
constexpr uint64_t STAT_SRC = ALL_STATS + 5 * 32 * 4;
constexpr uint64_t STAT_SCRATCH = STAT_SRC + 128;
constexpr uint64_t COMM_ACK = STAT_SCRATCH + 640;
constexpr uint64_t RELEASE_NOTIFY = COMM_ACK + 32;
constexpr uint64_t COMM_NOTIFY = COMM_ACK + 64;
constexpr uint64_t MAX_NOTIFY = COMM_NOTIFY + 16;
constexpr uint64_t MASS_NOTIFY = COMM_NOTIFY + 40;
constexpr uint64_t OUTPUT_NOTIFY = COMM_NOTIFY + 64;
constexpr uint64_t SYNC_NOTIFY = COMM_NOTIFY + 96;
constexpr uint64_t STATS_TABLE = COMM_NOTIFY + 128;
static_assert(COMM_ACK + 8 <= RELEASE_NOTIFY && RELEASE_NOTIFY + 8 <= MAX_NOTIFY);
static_assert(MAX_NOTIFY + 3 * 8 <= MASS_NOTIFY);
static_assert(MASS_NOTIFY + 3 * 8 <= OUTPUT_NOTIFY && OUTPUT_NOTIFY + 3 * 8 <= SYNC_NOTIFY);
static_assert(SYNC_NOTIFY + 3 * 8 <= STATS_TABLE);
constexpr uint64_t PARTIAL_O = STATS_TABLE + 2560;
constexpr uint32_t ROW_BYTES = 512 * sizeof(float);
constexpr uint32_t ROUND_BYTES = 4 * ROW_BYTES;
constexpr uint64_t RELAY_O = PARTIAL_O + 56 * 512 * 4;
constexpr uint64_t GATHERED_O = PARTIAL_O + 64 * 512 * 4;
constexpr uint64_t OUTPUT = GATHERED_O + 20 * 512 * 4;
constexpr uint64_t WORKSPACE_BYTES = OUTPUT + 32 * 512 * 2;
constexpr unsigned FIELDS = 11;
constexpr unsigned SINK = 4, DATA = 5, ROW_IDS = 6, PAGES_OR_RESULT = 7;
constexpr unsigned REDUCTION_ID = 9, PAIR_IDS = 10, BLOCK_FLAGS = 11;
constexpr unsigned PAGED_FIELDS = 4;
constexpr unsigned SINK_BYTES = 128;
constexpr unsigned MASK_BYTES = 512;
constexpr unsigned PAIR_BYTES = 80;
constexpr uint64_t REUSE = 1ull << 40;
constexpr uint64_t DYNAMIC_COUNTS = 1ull << 41;
// Reuse the two device-local Scan IDs after their last consumer has drained.
constexpr unsigned PAIR_GROUP = 0;
// Local five-Core reduction Groups live above layer (0-7), Scan (8-15, 24) and cache-pair (16-23) IDs.
constexpr unsigned HEAD_GROUP_BASE = 32;
constexpr unsigned HEAD_CORES = 5;
struct PairExchange {
    wse::CollectiveGroup<2> group;
    wse::AllToAllVSend send;
    uint32_t notify_offset;
};
struct StatsTable {
    GroupTable<5> lanes;
    GroupTable<5> sync;
    GroupTable<5> mass;
    GroupTable<5> release;
    std::array<GroupTable<5>, 8> output;
    std::array<uint32_t, 5> gathered_rank;
    PairExchange pair;
};
static_assert(sizeof(StatsTable) <= PARTIAL_O - STATS_TABLE);
}  // namespace sparse_attn_layout
