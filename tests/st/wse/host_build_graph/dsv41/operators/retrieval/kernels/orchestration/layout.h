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

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>

namespace dsv41::retrieval {
inline constexpr unsigned Stripes = 15;
inline constexpr unsigned Blocks = 2 * Stripes;
inline constexpr unsigned Fields = 5;
// Low bit selects the local token group. Higher bits name the optional full-die group.
inline constexpr unsigned LayerGroup = 4;
inline constexpr unsigned DirectLayerGroup = 24;
inline constexpr uint32_t Absent = UINT32_MAX;
inline constexpr uint32_t ServerArenaBytes = 24576;
inline constexpr uint32_t CommLeafBytes = 16384;
inline constexpr unsigned MaxCacheReaders = 120;
inline constexpr uint32_t PanelReqStride = 136;
inline constexpr uint32_t C1ArenaOffset = 1024;
inline constexpr uint32_t C1ArenaBytes = 1152;
inline constexpr uint32_t FaRootDstOffset = C1ArenaOffset + C1ArenaBytes;        // 2176
inline constexpr uint32_t FaRootDstBytes = 2112;                                 // >= 2052, 64 B aligned
inline constexpr uint32_t PoolRootDstOffset = FaRootDstOffset + FaRootDstBytes;  // 4288
inline constexpr uint32_t PoolRootDstBytes = 8256;                               // >= 8196, 64 B aligned

enum Role : uint32_t {
    Active = 1,
    Merge = 2,
    Root = 4,
    C1 = 8,
    Rescan = 16,
    Gather = 32,
    Return = 64,
    LocalCache = 128,
    Prepadded = 256,
    Observe = 512,
    Candidates = 1024,
    FaReplica = 2048,
    PoolReplica = 4096,
};

struct Participant {
    uint32_t token, stripe, roles, visible;
};

struct Plan {
    Participant member;
    uint32_t first, end, rows, take, count;
    uint32_t first_page, page_count, cache_rows, query_stride;
    uint32_t cache, scores, ids, values, codes, scales;
    uint32_t reserved0, reserved1, returned;
    uint32_t compact_ids, compact_scores, scratch, capacity;
    uint32_t header, total, merge_stripe, root_stripe, block_output, local_blocks;
};

struct PanelReq {
    uint32_t blocks;
    uint32_t row[16];
    uint32_t count[16];
};

struct CacheReaderEntry {
    wse::CollectiveGroup<2> server_pair;
    uint32_t count_notify_offset;
    uint32_t req_notify_offset;
    uint32_t codes_offset;
    uint32_t scales_offset;
    uint32_t data_notify_offset;
};

template <size_t N>
struct BroadcastTable {
    wse::CollectiveGroup<N> group;
    std::array<wse::CollectiveBuffer, N> buffers;
};

struct C1Arena {
    uint32_t fa_count;
    uint32_t fa_bytes;
    uint32_t pool_bytes;
    uint32_t reserved;
    union {
        BroadcastTable<10> fa10;
        BroadcastTable<11> fa11;
    };
    BroadcastTable<Stripes> pool;
};

struct C2FaSend {
    wse::CollectiveGroup<2> pair;
    wse::AllToAllVSend send;
};

struct C2FaArena {
    uint32_t send_count;
    uint32_t recv_bytes;
    uint32_t recv_notify_offset;
    uint32_t self_bytes;
    uint64_t self_src_addr;
    uint64_t self_dst_addr;
    wse::CollectiveGroup<2> recv_pair;
    C2FaSend sends[10];
};

struct alignas(64) ServerArena {
    uint32_t reader_count;
    uint32_t split_k_offset;
    uint32_t split_s_offset;
    uint32_t max_rounds;
    uint32_t fa_recv_bytes;
    uint32_t fa_recv_notify_offset;
    wse::CollectiveGroup<2> fa_recv_pair;
    uint32_t pad[5];

    static constexpr uint32_t EntriesOffset = 64u;
    static constexpr uint32_t PanelCountsOffset = EntriesOffset + MaxCacheReaders * sizeof(CacheReaderEntry);
    static constexpr uint32_t CountNotifiesOffset =
        (PanelCountsOffset + MaxCacheReaders * sizeof(uint32_t) + 63u) & ~63u;
    static constexpr uint32_t ReqNotifiesOffset = CountNotifiesOffset + MaxCacheReaders * 2u * sizeof(uint32_t);
    static constexpr uint32_t ServerReqsOffset =
        (ReqNotifiesOffset + MaxCacheReaders * 2u * sizeof(uint32_t) + 63u) & ~63u;
    static constexpr uint32_t ServerNotifyBytes =
        (ReqNotifiesOffset + MaxCacheReaders * 2u * sizeof(uint32_t)) - CountNotifiesOffset;

    CacheReaderEntry *entries() {
        return reinterpret_cast<CacheReaderEntry *>(reinterpret_cast<uint8_t *>(this) + EntriesOffset);
    }
    const CacheReaderEntry *entries() const {
        return reinterpret_cast<const CacheReaderEntry *>(reinterpret_cast<const uint8_t *>(this) + EntriesOffset);
    }
    uint32_t *panel_counts() {
        return reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(this) + PanelCountsOffset);
    }
    const uint32_t *panel_counts() const {
        return reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(this) + PanelCountsOffset);
    }
    PanelReq &req(unsigned index) {
        return *reinterpret_cast<PanelReq *>(
            reinterpret_cast<uint8_t *>(this) + ServerReqsOffset + index * PanelReqStride
        );
    }
    const PanelReq &req(unsigned index) const {
        return *reinterpret_cast<const PanelReq *>(
            reinterpret_cast<const uint8_t *>(this) + ServerReqsOffset + index * PanelReqStride
        );
    }
};

struct CommConfig {
    uint32_t is_remote_reader;
    wse::CollectiveGroup<2> cache_pair;
    uint32_t server_count_offset;
    uint32_t server_count_notify;
    uint32_t server_req_offset;
    uint32_t server_req_notify;
    uint32_t self_count_offset;
    uint32_t self_req_offset;
    uint32_t self_data_notify;

    uint64_t server_arena_addr;

    uint32_t has_gather;
    wse::CollectiveGroup<Stripes> gather_group;
    uint32_t merge_compact_ids_offset;
    uint32_t merge_compact_scores_offset;
    uint32_t merge_gather_notify;
    uint32_t self_ids_offset;
    uint32_t self_values_offset;

    uint32_t has_return;
    wse::CollectiveGroup<2> return_pair;
    uint32_t return_src_offset;
    uint32_t return_dst_offset;
    uint32_t return_notify_offset;
    uint32_t return_bytes;

    uint32_t has_c1;
    uint32_t has_c2_fa;
};

struct alignas(64) CommArena {
    uint32_t cache_notify[16];     // 0..63
    uint32_t gather_notify[16];    // 64..127
    uint32_t return_notify[16];    // 128..191
    uint32_t fa_notify[16];        // 192..255
    uint32_t pool_notify[16];      // 256..319
    PanelReq reader_req;           // 320..451
    uint8_t reader_req_pad[60];    // 452..511
    uint32_t reader_panel_count;   // 512..515
    uint8_t reader_count_pad[60];  // 516..575
    CommConfig config;             // 576..

    C1Arena &c1() { return *reinterpret_cast<C1Arena *>(reinterpret_cast<uint8_t *>(this) + C1ArenaOffset); }
    const C1Arena &c1() const {
        return *reinterpret_cast<const C1Arena *>(reinterpret_cast<const uint8_t *>(this) + C1ArenaOffset);
    }
    C2FaArena &c2_fa() { return *reinterpret_cast<C2FaArena *>(reinterpret_cast<uint8_t *>(this) + C1ArenaOffset); }
    const C2FaArena &c2_fa() const {
        return *reinterpret_cast<const C2FaArena *>(reinterpret_cast<const uint8_t *>(this) + C1ArenaOffset);
    }
};

static_assert(std::is_trivially_copyable_v<Plan> && std::is_standard_layout_v<Plan> && sizeof(Plan) == 128);
static_assert(
    std::is_trivially_copyable_v<Participant> && std::is_standard_layout_v<Participant> && sizeof(Participant) == 16
);
static_assert(sizeof(PanelReq) == 132 && sizeof(PanelReq) <= PanelReqStride);
static_assert(sizeof(CacheReaderEntry) == 40);
static_assert(sizeof(ServerArena) == 64);
static_assert(sizeof(C1Arena) <= C1ArenaBytes);
static_assert(sizeof(C2FaArena) <= C1ArenaBytes);
static_assert(offsetof(CommArena, config) == 576);
static_assert(sizeof(CommArena) <= C1ArenaOffset);
static_assert(PoolRootDstOffset + PoolRootDstBytes <= CommLeafBytes);
static_assert(ServerArena::ServerReqsOffset + MaxCacheReaders * PanelReqStride <= ServerArenaBytes);
}  // namespace dsv41::retrieval
