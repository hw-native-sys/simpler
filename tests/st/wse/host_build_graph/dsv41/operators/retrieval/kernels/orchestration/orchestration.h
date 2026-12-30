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

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "orchestration_api.h"
#include <functional>
#include "layout.h"

// ── Business Types ────────────────────

namespace dsv41::retrieval {
using Tasks = std::vector<TaskId>;
using Groups = std::function<void(uint32_t, const std::vector<wse::GroupEndpoint> &, bool)>;
using simpler::hbg::Tensor;

struct ScanInputs {
    bool remapped = false, long_context = false, c1 = false, rescan = false, borrow_pages = false;
    unsigned start = 0;
    std::array<Tensor, 120> candidate;
    Tensor server0;
    bool direct = false, observe = false;
    unsigned ratio = 2, rows = 0;
    std::array<unsigned, 120> slots{}, cores{}, ranks{};
    std::array<unsigned, 80> receivers{};
    std::array<Tensor, 80> reception;
    std::array<unsigned, 8> merge{}, servers{};
    std::array<Tensor, 8> arena;

    std::array<Tensor, 120> workspace, scan_q, scan_w, pages;
    std::array<Tensor, 8> split_k, split_s, split_pages, roots;
    std::array<Tensor, 80> headers;
};

namespace c2 {
inline Tasks dispatch(const Groups &graph, const ScanInputs &in, const Tasks &ready);
}  // namespace c2

// ── Business Orchestration ────────────

// K132 supplies the split cache and Post supplies Q and weights. K134 waits on the returned
// task IDs for all 80 local headers. The pair owner retains eight roots and 80 headers through the last L3 read.
inline Tasks orchestrate(const Groups &graph, const ScanInputs &in, Tasks key, const Tasks &post) {
    key.insert(key.end(), post.begin(), post.end());
    std::sort(key.begin(), key.end());
    key.erase(std::unique(key.begin(), key.end()), key.end());
    return c2::dispatch(graph, in, key);
}

// ── Field Decoding ────────────────────

// The layer grants exactly the remote pages, eight roots and 80 FA headers in physical core order.
inline void decode_fields(ScanInputs &in, const ChipTaskArgs &root, unsigned first, unsigned count, bool large) {
    if (count != (large       ? 200u :
                  in.remapped ? 96u :
                                94u) ||
        uint64_t(first) + count > static_cast<unsigned>(root.tensor_count()))
        throw std::invalid_argument("invalid Scan field range");
    auto next = [&]() -> const Tensor & {
        const auto &field = root.tensor(first++).ref();
        if (field.dtype != DataType::UINT8) throw std::invalid_argument("expected UINT8 Scan field");
        return field;
    };

    if (in.remapped) {
        for (unsigned t = 0; t < 8; ++t)
            in.pages[c1::owner(t, 14)] = next();
        for (unsigned t = 1; t <= 8; ++t)
            in.roots[t % 8] = next();
        for (unsigned k = 1; k <= 120; ++k) {
            unsigned o = k % 120;
            if (o % 3 == 2) continue;
            const unsigned t = 2 * (o / 30) + (o % 6) / 3, l = 5 * (o % 3) + o % 30 / 6;
            in.headers[10 * t + l] = next();
        }
        return;
    }
    in.long_context = large;
    for (unsigned o = 8; o < 120; ++o)
        if (large || o % 30 == 0 || o % 30 == 3) in.pages[o] = next();
    for (auto &v : in.roots)
        v = next();

    // Convert each region's interleaved core pairs to ten consecutive receivers per token.
    for (unsigned r = 0; r < 4; ++r)
        for (unsigned lane = 0; lane < 5; ++lane)
            for (unsigned t = 2 * r; t < 2 * r + 2; ++t)
                for (unsigned half = 0; half < 2; ++half)
                    in.headers[10 * t + 5 * half + lane] = next();
}

// A standalone rescan receives all host pages. In a graph the first eight owners borrow K's original pages.
inline void
decode_c1(ScanInputs &in, const ChipTaskArgs &root, unsigned first, unsigned count, unsigned start, bool rescan) {
    if (start > 131064 || uint64_t(first) + count > unsigned(root.tensor_count()))
        throw std::invalid_argument("invalid C1 Scan span");
    in.start = start;
    in.c1 = true;
    in.rescan = rescan;
    in.borrow_pages = !rescan;
    const auto end = first + count;
    auto take = [&]() {
        if (first >= end || root.tensor(first).ref().dtype != DataType::UINT8)
            throw std::invalid_argument("invalid Scan field");
        return root.tensor(first++).ref();
    };
    for (unsigned o = 0; o < 120; ++o) {
        const unsigned t = 2 * (o / 30) + (o % 6) / 3, s = 5 * (o % 3) + (o % 30) / 6;
        if ((o >= 8 || rescan) && c1::rows(start + t + 1, s, rescan)) in.pages[o] = take();
    }
    for (auto &v : in.candidate)
        v = take();
    for (unsigned o = 0; o < 120; ++o)
        if (o % 3 != 2) {
            const unsigned t = 2 * (o / 30) + (o % 6) / 3, s = 5 * (o % 3) + (o % 30) / 6;
            in.headers[10 * t + s] = take();
        }
    if (first != end) throw std::invalid_argument("extra Scan fields");
}

template <class Row>
void bind_graph(ScanInputs &in, const Row &row) {
    in.start = row.start;
    in.c1 = row.layer >= 20;
    in.long_context = row.start == 131064;
    in.rescan = in.c1 && row.layer != 20;
    in.borrow_pages = true;
    for (unsigned o = 0; o < 120; ++o) {
        const auto core = 36 * (o / 30) + o % 30;
        const unsigned t = 2 * (o / 30) + (o % 6) / 3, s = 5 * (o % 3) + (o % 30) / 6;
        in.workspace[o] = row.workspace("scan", core);
        const auto active = in.c1 ? c1::rows(row.start + t + 1, s, in.rescan) > 0 : in.long_context || !s;
        if (o >= 8 && active) in.pages[o] = row(in.c1 ? "Scan.pages.C1" : "Scan.pages.C2", core);
        if (in.c1 && !in.rescan) in.candidate[o] = row("C1.candidate", core);
        if (!in.c1 && !s) in.roots[t] = row("C2.root", core);
        if (s < 10) in.headers[10 * t + s] = row(in.c1 ? "C1.fa" : "C2.fa", core);
    }
}

inline void decode_direct(ScanInputs &in, const ChipTaskArgs &root, unsigned &tensor, unsigned &scalar) {
    auto next = [&]() {
        if (tensor >= unsigned(root.tensor_count())) throw std::invalid_argument("short Scan argument list");
        return root.tensor(tensor++).ref();
    };
    auto word = [&]() {
        if (scalar >= unsigned(root.scalar_count())) throw std::invalid_argument("short Scan placement");
        return root.scalar<uint64_t>(scalar++);
    };
    in.direct = true;
    in.start = word();
    const auto flags = word();
    in.c1 = flags & 1;
    in.rescan = flags & 2;
    in.observe = flags & 4;
    in.ratio = (flags >> 3) & 3;
    in.rows = word();
    if ((in.ratio != 1 && in.ratio != 2) || in.start > 131064 || in.rows > 131072 ||
        in.rows < (in.start + 8) / in.ratio)
        throw std::invalid_argument("invalid Scan dimensions");
    const auto owners = word();
    for (unsigned i = 0; i < 8; ++i)
        in.servers[i] = (owners >> (8 * i)) & 255;
    if (!(flags & 32)) {
        for (auto &k : in.split_k)
            k = next();
        for (auto &s : in.split_s)
            s = next();
    }
    for (auto &srv : in.arena)
        srv = next();
    for (unsigned t = 0; t < 8; ++t) {
        const auto visible = (in.start + t + 1) / in.ratio;
        unsigned seen = 0;
        for (unsigned s = 0; s < 15; ++s) {
            const auto encoded = word();
            const unsigned slot = (encoded >> 8) & 15;
            const unsigned rank = encoded >> 16;
            const unsigned core = encoded & 255;
            if (slot >= 15 || core >= 144 || rank >= 8 || (seen & (1u << slot)) || ((encoded >> 12) & 15) >= 15)
                throw std::invalid_argument("invalid Scan stripe");
            seen |= 1u << slot;
            const auto o = c1::owner(t, slot);
            in.slots[15 * t + s] = slot;
            in.cores[o] = core;
            in.ranks[o] = rank;
            in.merge[t] = (encoded >> 12) & 15;
            if (in.servers[rank] == core) {
                in.workspace[o] = in.arena[rank];
                const auto end = in.arena[rank].nbytes();
                if (end <= ServerArenaBytes) throw std::invalid_argument("missing Scan server frame");
                in.arena[rank] = in.arena[rank].slice(0, end - ServerArenaBytes, end);
            } else in.workspace[o] = next();
            if (c1::rows(visible, s, in.rescan)) {
                if (!(flags & 32)) {
                    in.scan_q[o] = next();
                    in.scan_w[o] = next();
                }
                in.pages[o] = next();
            }
            if (in.rescan || (in.ratio == 1 && in.c1)) in.candidate[o] = next();
            if (!slot && !in.c1) in.roots[t] = next();
        }
        for (unsigned i = 0; i < 10; ++i) {
            const auto destination = word();
            in.receivers[10 * t + i] = destination & 255;
            in.headers[10 * t + i] = next();
            if (destination & 256) in.reception[10 * t + i] = next();
        }
    }
}

inline unsigned stripe_slot(const ScanInputs &in, unsigned t, unsigned s) {
    if (in.direct) return in.slots[15 * t + s];
    if (in.c1 || in.remapped) return s;
    constexpr unsigned cross[2][15] = {
        {14, 1, 2, 0, 4, 11, 7, 5, 8, 9, 3, 10, 12, 13, 6}, {3, 1, 2, 0, 4, 11, 6, 5, 8, 9, 7, 10, 12, 13, 14}
    };
    if (in.start == 1023) return t < 2 ? cross[t][s] : s == 0 || s == 5 ? 5 - s : s;
    return scan_slot(in.long_context, t, s);
}

// ── Leaf Tasks ────────────────────────

namespace c2 {
struct Block {
    std::array<Tensor, ScanFields> views;
    CommArena *comm;
    unsigned core, frame_off, comm_off, slot = 0, rank = 0;
    Plan plan;
    CoreTaskArgs args;
};

inline void prepare(Block &b, const ScanInputs &in, unsigned t, unsigned s);
inline void prepare_c1(Block &, const ScanInputs &, unsigned, unsigned);
inline void connect_cache(const ScanInputs &in, std::vector<Block> &blocks, unsigned device);
inline void connect_token(Block *blocks, unsigned device);
inline void external_roles(const ScanInputs &, std::vector<Block> &, WseLaunchSpec &, std::vector<Block> &, unsigned);

inline Tasks dispatch(const Groups &graph, const ScanInputs &in, const Tasks &ready) {
    const auto device = rt_wse_device_id();
    std::vector<Block> blocks(120);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    std::vector<wse::GroupEndpoint> layer;
    // Each token group includes all 15 stripes and four PEs per stripe, including idle receivers.
    for (unsigned t = 0; t < 8; ++t) {
        std::vector<wse::GroupEndpoint> group;
        launch.group_ids.push_back(8 + t);
        for (unsigned s = 0; s < Stripes; ++s) {
            auto &b = blocks[t * Stripes + s];
            if (in.c1 || in.direct || in.remapped || in.start == 1023) prepare_c1(b, in, t, s);
            else prepare(b, in, t, s);
            launch.placement.emplace_back(b.core);
            launch.block_args.push_back(&b.args);
            for (unsigned pe = 0; pe < 4; ++pe)
                group.push_back({device, b.core, pe});
        }
        layer.insert(layer.end(), group.begin(), group.end());
        graph(8 + t, group, false);
    }
    // Cache readers and selection destinations use the offsets of the already bound blocks.
    connect_cache(in, blocks, device);
    for (unsigned t = 0; t < 8; ++t)
        connect_token(blocks.data() + t * Stripes, device);
    std::vector<Block> external(in.direct ? 24 : 0);
    if (in.direct) external_roles(in, blocks, launch, external, device);
    if (!in.direct) {
        launch.group_ids.push_back(DirectLayerGroup);
        graph(DirectLayerGroup, layer, true);
    }
    // All 120 blocks start together. K138 closes the token and layer barriers after FA delivery.
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.block_args.size());
    invocation.launch_spec.set_require_sync_start(true);
    invocation.set_dependencies(ready.data(), ready.size());
    const auto task = rt_submit_wse_task(138, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("K138 submission failed");
    return {task.task_id()};
}

inline uint64_t address(const Tensor &v) { return v.buffer.addr + v.start_offset * get_element_size(v.dtype); }

inline uint32_t offset(const Tensor &v, unsigned core, unsigned bytes, unsigned alignment) {
    const auto win = rt_wse_local_sram(core);
    const auto start = address(v);
    if (!bytes || v.dtype != DataType::UINT8 || !v.is_contiguous || v.nbytes() != bytes || start < v.buffer.addr ||
        start < win.base || bytes > win.bytes || start - win.base > win.bytes - bytes ||
        start - win.base > UINT32_MAX - bytes || start % alignment || (start - win.base) % alignment)
        throw std::invalid_argument("invalid Scan field placement, size or alignment");
    return start - win.base;
}

inline Plan make_plan(bool large, unsigned t, unsigned s, unsigned owner, uint64_t base, const Tensor &pages) {
    const unsigned slot = scan_slot(large, t, s);
    const bool root = slot == 0;
    Plan p{};
    // Each stripe owns whole eight-row blocks except the final visible tail.
    const unsigned visible = ((large ? 131064u : 1u) + t + 1) / 2;
    const unsigned blocks = (visible + 7) / 8;
    p.first = blocks * s / Stripes;
    p.end = blocks * (s + 1) / Stripes;
    p.rows = std::min(visible, p.end * 8) - p.first * 8;
    p.take = std::min(512u, p.rows);
    p.count = std::min(512u, visible);
    p.total = large ? 512 * Stripes : visible;
    p.first_page = p.first / 16;
    p.page_count = p.rows ? (p.end + 15) / 16 - p.first_page : 0;
    p.cache_rows = large ? 65536 : 128;
    p.merge_stripe = p.root_stripe = large ? 0 : 14;
    p.member = {
        t, s,
        (p.rows ? Active : 0u) | (root ? Root | Merge : 0u) | (slot < 10 ? FaReplica : 0u) |
            (owner < 8 ? LocalCache : 0u) | (large ? Gather : 0u),
        visible
    };
    p.cache = p.returned = p.header = p.block_output = p.scores = p.codes = p.scales = p.ids = p.values =
        p.compact_ids = p.compact_scores = p.scratch = Absent;
    if (!p.rows) return p;
    auto *frame = reinterpret_cast<uint8_t *>(base);
    p.scores = sizeof(Plan);
    unsigned cursor = (p.scores + 2 * p.rows + 3) & ~3u;
    if (!root) {
        p.ids = cursor;
        p.values = p.ids + 4 * p.take;
        cursor = p.values + 2 * p.take;
    }
    p.codes = (cursor + 63) & ~63u;
    p.scales = p.codes + 8192;
    cursor = p.scales + 512;
    const auto *table = reinterpret_cast<const uint32_t *>(address(pages));
    // A single staged tail shares the codes and scales buffers with no other staged panel.
    unsigned staged = 0;
    for (unsigned i = 0; i < p.rows; i += 128) {
        const unsigned a = p.first * 8 + i;
        if (owner < 8 && i + 128 <= p.rows &&
            table[a / 128 - p.first_page] + (a % 128 != 0) == table[(a + 127) / 128 - p.first_page])
            continue;
        ++staged;
    }
    if (staged == 1 && p.rows % 128) {
        p.member.roles |= Prepadded;
        const unsigned tail = p.rows % 128;
        std::memset(frame + p.codes + tail * 64, 0, (128 - tail) * 64);
        std::memset(frame + p.scales + tail * 4, 127, (128 - tail) * 4);
    }
    if (root) {
        p.ids = p.compact_ids = cursor;
        p.values = p.compact_scores = cursor + 4 * p.total;
        cursor += 6 * p.total;
    }
    p.capacity = large ? 8192 : 128;
    const auto aligned = (cursor + 127) & ~127u;
    p.scratch = ((base + aligned + 511) & ~uint64_t(511)) - base;
    const unsigned bytes = large ? 112128 : 31232;
    if (aligned + bytes + 384 + CommLeafBytes != frame_bytes(owner, large) || p.scratch + bytes > aligned + bytes + 384)
        throw std::invalid_argument("Scan scratch exceeds frame");
    if (root && !large) {
        auto *sentinel = reinterpret_cast<int32_t *>(frame + p.scratch + 2560);
        std::fill(sentinel + p.count, sentinel + 32, INT32_MAX);
    }
    return p;
}

inline void prepare_c1(Block &b, const ScanInputs &in, unsigned t, unsigned s) {
    const auto slot = b.slot = stripe_slot(in, t, s);
    const auto o = c1::owner(t, slot);
    b.core = in.direct ? in.cores[o] : in.remapped && !o ? 143 : 36 * (o / 30) + o % 30;
    const unsigned ratio = in.direct ? in.ratio : in.c1 ? 1 : 2;
    const unsigned rank = b.rank = in.direct ? in.ranks[o] : o % 8;
    const bool local = b.core == (in.direct ? in.servers[rank] : rank);
    unsigned root = 0;
    while (root < 15 && stripe_slot(in, t, root))
        ++root;
    const auto merge = in.direct ? in.merge[t] : in.remapped && t >= 4 ? 14u : root;
    auto &p = b.plan;
    const auto &ws = in.workspace[o];
    const auto size = in.direct   ? unsigned(ws.nbytes()) :
                      in.c1       ? c1::workspace_bytes(o, in.start, in.rescan) :
                      in.remapped ? remap_workspace_bytes(o) :
                                    workspace_bytes(o, in.start);
    b.frame_off = offset(ws, b.core, size, 128);
    auto comm = c1::layout(p, t, s, in.start, in.rescan, address(ws), ratio, root, merge, in.observe);
    if (comm + CommLeafBytes + (in.direct && local ? ServerArenaBytes : 0) > size)
        throw std::invalid_argument("short Scan workspace");
    p.cache_rows = in.direct ? in.rows : ((in.start + 8) / ratio + 127) / 128 * 128;
    p.member.roles = (p.rows ? Active : 0u) | (in.c1 ? C1 : 0u) | (merge == s ? Merge : 0u) | (root == s ? Root : 0u) |
                     (in.rescan  ? Rescan :
                      ratio == 1 ? Candidates :
                                   0u) |
                     (local ? LocalCache : 0u) | (in.observe ? Observe : 0u) | (slot < 10 ? FaReplica : 0u) |
                     (in.c1 && !in.rescan ? PoolReplica : 0u) | (merge != root ? Return : 0u);
    if (in.rescan || p.member.visible > 8 || merge != 14) p.member.roles |= Gather;
    if (!in.c1 && merge == s && ratio == 2 && p.count % 32) {
        const auto aligned = [](unsigned n) {
            return (n + 511) & ~511u;
        };
        const auto tail = aligned(2 * (p.capacity + 32)) + 2 * aligned(4 * (p.capacity + 32));
        auto *sentinel = reinterpret_cast<int32_t *>(address(ws) + p.scratch + tail);
        std::fill(sentinel + p.count, sentinel + ((p.count + 31) & ~31u), INT32_MAX);
    }
    if (in.direct && !in.c1 && ratio == 1 && !slot) {
        p.block_output = size - 8196 - (local ? ServerArenaBytes : 0);
        std::memset(reinterpret_cast<void *>(address(ws) + p.block_output), 255, 8196);
    }
    if (in.observe) {
        unsigned score_rows = 128;
        while (score_rows < 8 * ((((in.start + 8) / ratio + 7) / 8 + 14) / 15))
            score_rows *= 2;
        std::memset(reinterpret_cast<void *>(address(ws) + p.scores), 0, 2 * score_rows);
    }
    b.comm_off = b.frame_off + comm;
    b.comm = reinterpret_cast<CommArena *>(address(ws) + comm);
    std::memset(b.comm, 0, C1ArenaOffset + C1ArenaBytes);
    b.comm->config.has_c1 = in.c1;
    b.comm->config.has_c2_fa = !in.c1;
    auto &v = b.views;
    if (p.rows) {
        v[1] = in.scan_q[o];
        v[2] = in.scan_w[o];
        offset(v[1], b.core, 2176, 1);
        offset(v[2], b.core, 64, 2);
        v[3] = local && (in.borrow_pages || !in.direct && !in.c1) ?
                   in.split_pages[o].slice(0, 4 * p.first_page, 4 * (p.first_page + p.page_count)) :
                   in.pages[o];
        offset(v[3], b.core, 4 * p.page_count, 4);
        // Only a single staged tail can retain its zero codes and neutral exponent.
        if (!in.rescan && p.rows % 128) {
            const auto *pages = reinterpret_cast<const uint32_t *>(address(v[3]));
            unsigned staged = 0;
            for (unsigned i = 0; i < p.rows; i += 128) {
                auto a = 8 * p.first + i;
                if (local && i + 128 <= p.rows &&
                    pages[a / 128 - p.first_page] + (a % 128 != 0) == pages[(a + 127) / 128 - p.first_page])
                    continue;
                ++staged;
            }
            if (staged == 1) {
                auto *base = reinterpret_cast<uint8_t *>(address(ws));
                const auto tail = p.rows % 128;
                std::memset(base + p.codes + 64 * tail, 0, 64 * (128 - tail));
                std::memset(base + p.scales + 4 * tail, 127, 4 * (128 - tail));
                p.member.roles |= Prepadded;
            }
        }
    }
    if (local) {
        v[4] = in.split_k[rank];
        v[5] = in.split_s[rank];
        offset(v[4], b.core, p.cache_rows * 64, 4);
        offset(v[5], b.core, p.cache_rows * 4, 4);
    }
    if (in.c1) {
        const auto &candidate = in.candidate[o];
        offset(candidate, b.core, 8196, 4);
        v[6] = in.rescan ? candidate : candidate.slice(0, 0, 4 * (1 + std::min(2048u, (p.member.visible + 7) / 8)));
    } else if (!slot) {
        offset(in.roots[t], b.core, 2052, 4);
        v[6] = in.roots[t].slice(0, 0, 4 * (1 + p.count));
    }
    const bool has_head = slot < 10 && (!in.direct || in.receivers[10 * t + slot] == b.core);
    if (!has_head) p.member.roles &= ~FaReplica;
    if (has_head) {
        const auto &head = in.headers[10 * t + slot];
        offset(head, b.core, 2052, 4);
        v[7] = head.slice(0, 0, 4 * (1 + p.count));
    }
    // Each absent input instead consumes part of the local plan. The kernel loads these words
    // from their declared slots and addresses the remaining frame relative to the first data byte.
    unsigned mask = 0;
    if (!p.rows) mask |= 14;
    if (!local) mask |= 48;
    if (!in.c1 && slot) mask |= 64;
    if (!has_head) mask |= 128;
    unsigned prefix = 0;
    if (mask) {
        for (unsigned i = 1; i < 8; ++i)
            if (mask & (1u << i)) {
                unsigned end = (mask >> (i + 1)) ? prefix + 4 : 128;
                v[i] = ws.slice(0, prefix, end);
                prefix = end;
            }
        for (auto *field :
             {&p.ids, &p.values, &p.compact_ids, &p.compact_scores, &p.scratch, &p.codes, &p.scales, &p.scores,
              &p.header, &p.block_output})
            if (*field >= 128 && *field != Absent) *field -= 128;
    }
    std::memcpy(reinterpret_cast<void *>(address(ws)), &p, sizeof(Plan));
    v[0] = ws.slice(0, prefix, size);
    b.frame_off += prefix;
    for (unsigned i = 0; i < 8; ++i) {
        v[i].manual_dep = true;
        if (!i) b.args.add_inout(v[i]);
        else if (!(mask & (1u << i)) && ((i == 6 && !in.rescan) || (i == 7 && has_head))) b.args.add_output(v[i]);
        else b.args.add_input(v[i]);
    }
    b.args.add_scalar((8 + t) | (in.direct ? 0u : DirectLayerGroup << 8));
    b.args.add_scalar((uint64_t(1) << 63) | (uint64_t(mask) << 32) | (comm - prefix));
}

template <size_t N>
inline void broadcast(Block *blocks, unsigned device, unsigned slot, unsigned dst, unsigned notify) {
    BroadcastTable<N> table{};
    const auto bytes = static_cast<unsigned>(blocks[blocks[0].plan.root_stripe].views[slot].nbytes());
    for (unsigned r = 0; r < N; ++r) {
        auto &b = *std::find_if(blocks, blocks + 15, [&](const Block &x) {
            return x.slot == r;
        });
        const auto off = offset(b.views[slot], b.core, bytes, 4);
        const auto req = wse::broadcast_requirements(N, r, bytes);
        table.group.members[r] = {device, b.core};
        table.buffers[r] = {
            r ? 0u : off,     r ? 0u : bytes, r ? off : b.comm_off + dst, bytes, 0u, 0u, r ? b.comm_off + notify : 0u,
            req.counter_count
        };
        if (!wse::detail::valid_buffers(table.buffers[r], rt_wse_local_sram(b.core).bytes, false))
            throw std::invalid_argument("invalid Scan broadcast");
    }
    for (unsigned r = 0; r < N; ++r) {
        auto &out = std::find_if(blocks, blocks + 15, [&](const Block &x) {
                        return x.slot == r;
                    })->comm->c1();
        table.group.local_rank = r;
        if constexpr (N == 10) {
            out.fa_count = 10;
            out.fa_bytes = bytes;
            out.fa10 = table;
        } else {
            out.pool_bytes = bytes;
            out.pool = table;
        }
    }
}

inline void prepare(Block &b, const ScanInputs &in, unsigned t, unsigned s) {
    const bool large = in.long_context;
    const unsigned slot = scan_slot(large, t, s), o = scan_owner(large, t, s);
    const auto &ws = in.workspace[o];
    const auto size = workspace_bytes(o, large), frame = frame_bytes(o, large);
    b.core = 36 * (o / 30) + o % 30;
    b.frame_off = offset(ws, b.core, size, 128);
    // Short stripes outside FA store only the participant and communication state.
    const unsigned comm = (!large && slot >= 10 ? 64 : frame - CommLeafBytes);
    b.comm_off = b.frame_off + comm;
    b.comm = reinterpret_cast<CommArena *>(address(ws) + comm);
    std::memset(b.comm, 0, C1ArenaOffset + C1ArenaBytes);
    b.comm->config.has_c2_fa = 1;
    auto &v = b.views;
    const bool active = large || !slot;
    const unsigned rows = large ? 65536 : 128;
    if (o < 8) {
        offset(in.split_k[o], o, rows * 64, 4);
        offset(in.split_s[o], o, rows * 4, 4);
        offset(in.split_pages[o], o, rows / 32, 4);
    }
    // Only scoring stripes consume Post outputs and a page range in four-byte entries.
    if (active) {
        v[1] = in.scan_q[o];
        v[2] = in.scan_w[o];
        offset(v[1], b.core, 2176, 1);
        offset(v[2], b.core, 64, 2);
        const unsigned n = large ? 8192 : 1;
        const unsigned first = n * s / 15 / 16, end = (n * (s + 1) / 15 + 15) / 16;
        v[3] = o < 8 ? in.split_pages[o].slice(0, 4 * first, 4 * end) : in.pages[o];
        offset(v[3], b.core, 4 * (end - first), 4);
    }
    b.plan = make_plan(large, t, s, o, address(ws), v[3]);
    auto &p = b.plan;
    // The root and its ten destinations expose only the count and valid IDs to K138.
    const auto live = 4 * (1 + p.count);
    std::memcpy(reinterpret_cast<void *>(address(ws)), &p, active || slot < 10 ? sizeof(Plan) : sizeof(Participant));
    auto column = [&](const Tensor &target) {
        offset(target, b.core, 2052, 4);
        return target.slice(0, 0, live);
    };
    if (!slot) v[6] = column(in.roots[t]);
    if (slot < 10) v[7] = column(in.headers[10 * t + slot]);
    const auto fa = comm + C1ArenaOffset;
    // Idle stripes still serve local cache requests or receive FA headers through the same eight U8 slots.
    if (!active) {
        const auto cfg = comm + offsetof(CommArena, config);
        auto word = [&](unsigned start) {
            return ws.slice(0, start, start + 4);
        };
        v[0] = word(offsetof(Participant, roles));
        v[1] = word(cfg + offsetof(CommConfig, is_remote_reader));
        const auto server = cfg + offsetof(CommConfig, server_arena_addr);
        v[2] = o < 8 ? ws.slice(0, frame, size) : ws.slice(0, server, server + 8);
        v[3] = word(cfg + offsetof(CommConfig, has_c2_fa));
        if (o < 8) {
            v[1] = in.split_k[o];
            v[3] = in.split_s[o];
        }
        v[4] = word(fa);
        v[5] = ws.slice(0, fa + 4, fa + 12);
        v[6] = ws.slice(0, fa + 12, fa + sizeof(C2FaArena));
        if (slot >= 10) v[7] = word(offsetof(Participant, token));
    } else if (o < 8) {
        v[0] = ws.slice(0, 0, slot ? comm : size);
        v[4] = in.split_k[o];
        v[5] = in.split_s[o];
        if (slot) v[6] = ws.slice(0, comm, slot < 10 ? size : frame);
        if (slot >= 10) v[7] = ws.slice(0, frame, size);
    } else {
        v[0] = ws.slice(0, 0, p.scratch);
        v[4] = ws.slice(0, comm, slot ? fa : frame);
        v[5] = ws.slice(0, p.scratch, comm);
        if (slot) v[6] = ws.slice(0, fa, slot < 10 ? frame : fa + 4);
        if (slot >= 10) v[7] = ws.slice(0, fa + 4, frame);
    }
    // The outer graph supplies the K132 and Post dependencies for these indirect accesses.
    for (auto &view : v)
        view.manual_dep = true;
    auto &args = b.args;
    for (unsigned i = 0; i < ScanFields; ++i) {
        if (i == 7 && slot < 10) args.add_output(v[i]);
        else if ((active && !i) || (!active && o < 8 && i == 2) || (active && o >= 8 && (i == 4 || i == 5)) ||
                 (active && i == 6 && (!slot || o < 8)) || (active && o < 8 && i == 7 && slot >= 10))
            args.add_inout(v[i]);
        else args.add_input(v[i]);
    }
    args.add_scalar((8 + t) | (DirectLayerGroup << 8));
    args.add_scalar(uint64_t(comm) | (uint64_t(active) << 32));
}

inline void connect_cache(const ScanInputs &in, std::vector<Block> &blocks, unsigned device) {
    std::vector<unsigned> idle;
    if (in.rescan && !in.direct)
        for (unsigned o = 0; o < 8; ++o)
            if (!c1::rows(in.start + (o % 6) / 3 + 1, 5 * (o % 3) + o / 6, true)) idle.push_back(o);
    unsigned index = 0;
    std::array<bool, 8> initialized{};
    for (auto &b : blocks) {
        if (!b.plan.rows || (b.plan.member.roles & LocalCache)) continue;
        const unsigned o = b.core / 36 * 30 + b.core % 36;
        const unsigned rank = in.direct                 ? b.rank :
                              in.remapped && o % 8 == 0 ? 1 + o % 7 :
                              index < idle.size()       ? idle[index++] :
                                                          o % 8;
        const auto server = in.direct ? in.servers[rank] : rank;
        const unsigned start = in.direct ? 0 :
                               in.c1     ? c1::workspace_bytes(server, in.start, in.rescan) - ServerArenaBytes :
                               in.remapped && server ? remap_workspace_bytes(server) - ServerArenaBytes :
                               in.start == 1023      ? workspace_bytes(server, in.start) - ServerArenaBytes :
                                                       frame_bytes(server, in.long_context);
        const auto arena = in.direct              ? in.arena[rank] :
                           in.remapped && !server ? in.server0 :
                                                    in.workspace[server].slice(0, start, start + ServerArenaBytes);
        const auto srv_off = offset(arena, server, ServerArenaBytes, 64);
        auto *srv = reinterpret_cast<ServerArena *>(address(arena));
        if (!initialized[rank]) {
            initialized[rank] = true;
            auto owner = std::find_if(blocks.begin(), blocks.end(), [&](const Block &block) {
                return block.core == server;
            });
            if (owner != blocks.end()) owner->comm->config.server_arena_addr = address(arena);
            std::memset(srv, 0, ServerArenaBytes);
            srv->split_k_offset = offset(in.split_k[rank], server, b.plan.cache_rows * 64, 4);
            srv->split_s_offset = offset(in.split_s[rank], server, b.plan.cache_rows * 4, 4);
        }
        // Each reader has count and request counters on the server and a local data counter.
        const auto idx = srv->reader_count++;
        if (idx >= MaxCacheReaders) throw std::invalid_argument("too many Scan cache readers");
        const uint32_t count_notify = srv_off + ServerArena::CountNotifiesOffset + 8 * idx;
        const uint32_t req_notify = srv_off + ServerArena::ReqNotifiesOffset + 8 * idx;
        const uint32_t data_notify = b.comm_off + offsetof(CommArena, cache_notify);
        wse::CollectiveGroup<2> pair{0u, {{{device, server}, {device, b.core}}}};
        srv->entries()[idx] = {
            pair, count_notify, req_notify, b.frame_off + b.plan.codes, b.frame_off + b.plan.scales, data_notify
        };
        auto &cfg = b.comm->config;
        cfg.is_remote_reader = 1;
        pair.local_rank = 1;
        cfg.cache_pair = pair;
        cfg.server_count_offset = srv_off + ServerArena::PanelCountsOffset + 4 * idx;
        cfg.server_count_notify = count_notify;
        cfg.server_req_offset = srv_off + ServerArena::ServerReqsOffset + PanelReqStride * idx;
        cfg.server_req_notify = req_notify;
        cfg.self_count_offset = b.comm_off + offsetof(CommArena, reader_panel_count);
        cfg.self_req_offset = b.comm_off + offsetof(CommArena, reader_req);
        cfg.self_data_notify = data_notify;
    }
}

inline void connect_token(Block *blocks, unsigned device) {
    auto &root = blocks[blocks[0].plan.root_stripe];
    const auto flags = root.plan.member.roles;
    if (flags & C1) {
        broadcast<10>(blocks, device, 7, FaRootDstOffset, offsetof(CommArena, fa_notify));
        if (flags & Candidates) broadcast<15>(blocks, device, 6, PoolRootDstOffset, offsetof(CommArena, pool_notify));
    }
    auto &merge = blocks[root.plan.merge_stripe];
    auto &out = root.comm->c2_fa();
    const unsigned bytes = 4 * (root.plan.count + 1);
    const auto src = flags & C1 ? 0 : offset(root.views[6], root.core, bytes, 4);
    if (flags & Return) {
        for (auto *b : {&merge, &root}) {
            auto &cfg = b->comm->config;
            cfg.has_return = 1;
            cfg.return_pair = {unsigned(b == &root), {{{device, merge.core}, {device, root.core}}}};
            cfg.return_src_offset = merge.frame_off + merge.plan.header;
            cfg.return_dst_offset = src;
            cfg.return_notify_offset = root.comm_off + offsetof(CommArena, return_notify);
            cfg.return_bytes = bytes;
        }
    }
    wse::CollectiveGroup<Stripes> group{};
    for (unsigned s = 0; s < Stripes; ++s)
        group.members[s] = {device, blocks[s].core};
    for (unsigned s = 0; s < Stripes; ++s) {
        auto &b = blocks[s];
        // Long scans gather compact IDs and scores at the token root before selection.
        if (b.plan.member.roles & Gather) {
            auto &cfg = b.comm->config;
            cfg.has_gather = 1;
            cfg.gather_group = group;
            cfg.gather_group.local_rank = s;
            cfg.merge_compact_ids_offset = merge.frame_off + merge.plan.compact_ids;
            cfg.merge_compact_scores_offset = merge.frame_off + merge.plan.compact_scores;
            cfg.merge_gather_notify = merge.comm_off + offsetof(CommArena, gather_notify);
            cfg.self_ids_offset = b.frame_off + b.plan.ids;
            cfg.self_values_offset = b.frame_off + b.plan.values;
        }
        if ((flags & C1) || !(b.plan.member.roles & FaReplica)) continue;
        const auto dst = offset(b.views[7], b.core, bytes, 4);
        // PE 0 copies locally and sends in stripe order. Each of nine peers waits for its own byte count.
        if (&b == &root) {
            if (src < dst + bytes && dst < src + bytes) throw std::invalid_argument("C2 root overlaps FA output");
            out.self_src_addr = address(root.views[6]);
            out.self_dst_addr = address(root.views[7]);
            out.self_bytes = bytes;
        } else {
            auto &recv = b.comm->c2_fa();
            const uint32_t notify = b.comm_off + offsetof(CommArena, fa_notify);
            wse::CollectiveGroup<2> pair{0u, {{{device, root.core}, {device, b.core}}}};
            out.sends[out.send_count++] = {pair, {1u, src, dst, bytes, notify}};
            pair.local_rank = 1;
            recv.recv_pair = pair;
            recv.recv_notify_offset = notify;
            recv.recv_bytes = bytes;
        }
    }
}

// A non-stripe core can service a cache, receive an FA header, or do both in one block.
inline void external_roles(
    const ScanInputs &in, std::vector<Block> &blocks, WseLaunchSpec &launch, std::vector<Block> &extra, unsigned device
) {
    unsigned used = 0;
    for (unsigned core = 0; core < 144; ++core) {
        if (std::find(in.cores.begin(), in.cores.end(), core) != in.cores.end()) continue;
        auto pos = std::find(in.servers.begin(), in.servers.end(), core);
        unsigned rank = pos - in.servers.begin();
        const bool server = rank < 8 && std::any_of(
                                            blocks.begin(), blocks.end(),
                                            [&](const Block &b) {
                                                return b.rank == rank && b.plan.rows;
                                            }
                                        );
        auto target = std::find(in.receivers.begin(), in.receivers.end(), core);
        const bool receive = target != in.receivers.end();
        if (!server && !receive) continue;
        if (used >= extra.size()) throw std::invalid_argument("too many external Scan cores");
        auto &b = extra[used++];
        unsigned n = 0;
        if (server) {
            b.views[n++] = in.arena[rank];
            b.views[n++] = in.split_k[rank];
            b.views[n++] = in.split_s[rank];
        }
        if (receive) {
            const unsigned index = target - in.receivers.begin(), t = index / 10;
            auto *token = blocks.data() + 15 * t;
            auto &root = token[token->plan.root_stripe];
            const unsigned bytes = 4 * (root.plan.count + 1);
            const auto src = offset(root.views[6], root.core, bytes, 4);
            const auto dst = offset(in.headers[index], core, 2052, 4);
            const auto &state = in.reception[index];
            const auto notify = offset(state, core, 64, 4);
            auto *data = reinterpret_cast<uint32_t *>(address(state));
            std::memset(data, 0, 64);
            wse::CollectiveGroup<2> pair{0u, {{{device, root.core}, {device, core}}}};
            auto &out = root.comm->c2_fa();
            out.sends[out.send_count++] = {pair, {1u, src, dst, bytes, notify}};
            pair.local_rank = 1;
            std::memcpy(data + 2, &pair, sizeof(pair));
            data[7] = notify;
            data[8] = bytes;
            b.views[n++] = in.headers[index].slice(0, 0, bytes);
            const unsigned pieces = 8 - n;
            for (unsigned k = 0; k < pieces; ++k)
                b.views[n++] = state.slice(0, 4 * k, k + 1 == pieces ? 36 : 4 * (k + 1));
        } else {
            // The server reads K and scales by contiguous DMA ranges. Partition the K source in row order.
            const unsigned rows = in.rows;
            for (unsigned r = 0; r < 6; ++r)
                b.views[r == 0 ? 1 : 2 + r] = in.split_k[rank].slice(0, 64 * (rows * r / 6), 64 * (rows * (r + 1) / 6));
        }
        for (unsigned i = 0; i < 8; ++i) {
            b.views[i].manual_dep = true;
            if ((!server || i >= 3) && receive) b.args.add_inout(b.views[i]);
            else if (!i) b.args.add_inout(b.views[i]);
            else b.args.add_input(b.views[i]);
        }
        b.args.add_scalar(uint64_t(server) | uint64_t(receive) << 1);
        b.args.add_scalar(1ull << 62);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&b.args);
    }
}
}  // namespace c2
}  // namespace dsv41::retrieval
