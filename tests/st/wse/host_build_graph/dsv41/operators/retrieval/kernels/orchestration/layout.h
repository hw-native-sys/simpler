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

namespace dsv41::retrieval {
// The default C2 deployment permutes stripes within each token's 15 sites.
inline constexpr unsigned scan_slot(bool long_context, unsigned token, unsigned stripe) {
    if (!long_context) return stripe == 0 || stripe == 14 ? 14 - stripe : stripe;
    constexpr unsigned first[2][Stripes] = {
        {0, 1, 2, 3, 4, 5, 7, 10, 8, 9, 14, 11, 12, 13, 6},
        {0, 1, 2, 3, 4, 7, 6, 5, 8, 9, 14, 11, 12, 13, 10},
    };
    return token < 2 ? first[token][stripe] : stripe;
}

inline constexpr unsigned scan_owner(bool long_context, unsigned token, unsigned stripe) {
    const unsigned slot = scan_slot(long_context, token, stripe);
    return 30 * (token / 2) + 3 * (token % 2) + slot / 5 + 6 * (slot % 5);
}
}  // namespace dsv41::retrieval

namespace dsv41::retrieval {
inline constexpr unsigned ScanFields = 8;
inline constexpr unsigned weight_bytes(unsigned) { return 0; }

inline constexpr unsigned frame_bytes(unsigned owner, bool long_context) {
    const bool root = owner % 30 == 0 || owner % 30 == 3;
    if (long_context) return root ? 192640 : 149632;
    return root ? 56960 : 16512;
}

inline constexpr unsigned workspace_bytes(unsigned owner, bool long_context) {
    return frame_bytes(owner, long_context) + (owner < 8 ? ServerArenaBytes : 0);
}
}  // namespace dsv41::retrieval

namespace dsv41::retrieval::c1 {
constexpr unsigned owner(unsigned t, unsigned s) { return 30 * (t / 2) + 3 * (t % 2) + s / 5 + 6 * (s % 5); }

constexpr unsigned rows(unsigned visible, unsigned s, bool rescan) {
    const unsigned blocks = (visible + 7) / 8;
    if (!rescan) {
        const auto end = 8 * (blocks * (s + 1) / 15);
        return (end < visible ? end : visible) - 8 * (blocks * s / 15);
    }
    const unsigned cap = blocks < 2048 ? blocks : 2048;
    unsigned n = 0;
    for (unsigned k = cap > 14 ? cap - 14 : 0; k <= cap; ++k) {
        const auto r = 8 * (k * (s + 1) / 15 - k * s / 15);
        if (r > n) n = r;
    }
    return n < visible ? n : visible;
}

// Plan offsets are relative to each independent frame. Scratch aligns to the absolute SRAM address.
inline unsigned layout(
    Plan &p, unsigned t, unsigned s, unsigned start, bool rescan, uint64_t base, unsigned ratio = 1, unsigned root = 0,
    unsigned merge = 0, bool observe = false
) {
    const auto visible = (start + t + 1) / ratio, blocks = (visible + 7) / 8;
    const auto n = rows(visible, s, rescan);
    p.member = {
        t, s,
        C1 | Gather | (n ? Active : 0u) | (!s ? Merge | Root : 0u) | (rescan ? Rescan : Candidates) |
            (s < 10 ? FaReplica : 0u) | (!rescan ? PoolReplica : 0u) | (owner(t, s) < 8 ? LocalCache : 0u),
        visible
    };
    p.first = rescan ? 0 : blocks * s / 15;
    p.end = rescan ? (n + 7) / 8 : blocks * (s + 1) / 15;
    p.rows = n;
    p.take = n < 512 ? n : 512;
    p.count = visible < 512 ? visible : 512;
    p.first_page = p.first / 16;
    p.cache_rows = ((start + 135) / 128) * 128;
    p.page_count = !n ? 0 : rescan ? p.cache_rows / 128 : (p.end + 15) / 16 - p.first_page;
    p.local_blocks = rescan || ratio != 1 ? 0 : p.end - p.first;
    p.root_stripe = root;
    p.merge_stripe = merge;
    p.total = 0;
    for (unsigned i = 0; i < 15; ++i) {
        const unsigned k = rows(visible, i, rescan);
        p.total += k < 512 ? k : 512;
    }
    if (rescan) p.total = visible < 7680 ? visible : 7680;
    unsigned cursor = 128;
    auto reserve = [&](unsigned bytes, unsigned alignment) {
        if (!bytes) return Absent;
        const unsigned off = (cursor + alignment - 1) & ~(alignment - 1);
        cursor = off + bytes;
        return off;
    };
    if (merge != root && s == merge) p.header = reserve(4 * (p.count + 1), 4);
    reserve(2 * p.local_blocks, 2);
    if (rescan) reserve(4 * n, 4);
    unsigned score_rows = n;
    if (observe) {
        score_rows = 128;
        while (score_rows < 8 * ((((start + 8) / ratio + 7) / 8 + 14) / 15))
            score_rows *= 2;
    }
    p.scores = reserve(2 * score_rows, rescan ? 4 : 2);
    if (n && s != merge) {
        p.ids = reserve(4 * p.take, 4);
        p.values = reserve(2 * p.take, 2);
        reserve(6 * p.local_blocks, 4);
    }
    p.codes = reserve(n ? 8192 : 0, 64);
    p.scales = reserve(n ? 512 : 0, 1);
    unsigned bound = n;
    if (s == merge) {
        const unsigned q = rescan || ratio != 1 ? 0 : blocks;
        p.ids = p.compact_ids = reserve(4 * (p.total + q), 4);
        p.values = p.compact_scores = reserve(2 * (p.total + q), 2);
        for (unsigned i = 0; i < s; ++i) {
            auto k = rows(visible, i, rescan);
            const auto take = k < 512 ? k : 512;
            p.ids += 4 * take;
            p.values += 2 * take;
        }
        if (p.total > bound) bound = p.total;
        if (q > bound) bound = q;
    }
    if (bound) {
        p.capacity = bound <= 128 ? 128 : bound <= 1024 ? 1024 : bound <= 8192 ? 8192 : 16384;
        const auto bytes = bound <= 128 ? 31232 : bound <= 1024 ? 40448 : bound <= 8192 ? 112128 : 194048;
        const auto off = reserve(bytes + 384, 128);
        p.scratch = ((base + off + 511) & ~uint64_t(511)) - base;
    }
    return (cursor + 127) & ~127u;
}

inline unsigned workspace_bytes(unsigned o, unsigned start, bool rescan) {
    const unsigned t = 2 * (o / 30) + (o % 6) / 3, s = 5 * (o % 3) + (o % 30) / 6;
    Plan p{};
    return layout(p, t, s, start, rescan, 0) + CommLeafBytes + (o < 8 ? ServerArenaBytes : 0);
}
}  // namespace dsv41::retrieval::c1

namespace dsv41::retrieval {
inline constexpr unsigned remap_workspace_bytes(unsigned o) {
    const unsigned s = 5 * (o % 3) + (o % 30) / 6;
    return (s == 0 || s == 14 ? 56960 : 16512) + (o && o < 8 ? ServerArenaBytes : 0);
}
inline constexpr unsigned workspace_bytes(unsigned o, unsigned start) {
    if (start != 1023) return workspace_bytes(o, start == 131064);
    const bool root = o % 30 == 0 || o % 30 == 3;
    return (root ? 70528 : 57216) + (o < 8 ? ServerArenaBytes : 0);
}
}  // namespace dsv41::retrieval
