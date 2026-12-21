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

#include <wse/group.h>
#include <wse/pipe_sync.h>
#include "../operators/retrieval/kernels/orchestration/layout.h"
#include "exchange/indexed_rows.h"
#include "retrieval/score.hpp"
#include "retrieval/selection.hpp"

namespace index_scan_tile {
using BF = __bf16;
using dsv41::retrieval::Plan;
using dsv41::retrieval::Role;
using dsv41::retrieval::Stripes;
template <int C>
using Scratch = qli_topk_cooperative::Scratch<C>;
static_assert(sizeof(Scratch<128>) == 31232);
static_assert(sizeof(Scratch<1024>) == 40448);
static_assert(sizeof(Scratch<8192>) == 112128);
static_assert(sizeof(Scratch<16384>) == 194048);

struct Span {
    unsigned first, end, rows;
    unsigned take() const { return rows < 512 ? rows : 512; }
};

// The only partial block in an arbitrary candidate order must be scored last in its stripe.
inline unsigned candidate_id(const uint32_t *ids, unsigned index, unsigned first, unsigned end, unsigned visible) {
    const unsigned id = ids[index];
    if (visible % 8 == 0) return id;
    const unsigned tail = visible / 8;
    if (id == tail) return ids[end - 1];
    if (index == end - 1)
        for (unsigned i = first; i < index; ++i)
            if (ids[i] == tail) return tail;
    return id;
}

inline Span span(unsigned visible, unsigned stripe, const uint32_t *candidates) {
    const unsigned limit = (visible + 7) / 8;
    const unsigned blocks = candidates ? candidates[0] : limit;
    if (candidates && (blocks > limit || blocks > 2048)) __builtin_trap();
    const unsigned first = blocks * stripe / Stripes, end = blocks * (stripe + 1) / Stripes;
    unsigned rows = 8 * (end - first);
    if (rows && visible % 8) {
        const unsigned last = candidates ? candidate_id(candidates + 1, end - 1, first, end, visible) : end - 1;
        if (last == visible / 8) rows -= 8 - visible % 8;
    }
    return {first, end, rows};
}

inline unsigned physical_row(const Plan &plan, const uint32_t *pages, unsigned id, unsigned n) {
    const auto page = id / 16;
    if (page < plan.first_page || page - plan.first_page >= plan.page_count) __builtin_trap();
    const uint64_t row = uint64_t(pages[page - plan.first_page]) * 128 + (id % 16) * 8;
    if (row + n > plan.cache_rows) __builtin_trap();
    return static_cast<unsigned>(row);
}

inline void pad(uint8_t *codes, uint8_t *scales, unsigned rows, unsigned pe) {
    for (unsigned i = rows + pe; i < 128; i += 4) {
        pto::VecTileM16<uint8_t, 1, 128, 1, 64> zero;
        pto::TEXPANDS(zero, uint8_t(0));
        pto::global_tensor<uint8_t, pto::RowMajor<1, 64>> dst(codes + 64 * i);
        pto::TSTORE(dst, zero);
    }
    const auto extent = (128 - rows) * 4;
    const auto first = extent * pe / 4, bytes = extent * (pe + 1) / 4 - first;
    if (bytes) {
        pto::VecTileM16<uint8_t, 1, 128, 1, pto::DYNAMIC> unit(bytes);
        pto::TEXPANDS(unit, uint8_t(127));
        pto::global_tensor<uint8_t, pto::RowMajor<1, 128>> dst(scales + rows * 4 + first);
        pto::TSTORE(dst, unit);
    }
}

inline void score_stripe(
    const Plan &p, Span slice, uint8_t *frame, uint8_t *query, const BF *weight, const uint32_t *pages,
    const uint32_t *candidates, BF *scores, int32_t *indices, unsigned pe, const wse::BlockGroup &block
) {
    if (!slice.rows) return;
    if (slice.rows > p.rows) __builtin_trap();
    dsv41_qli_topk::QueryTile q;
    q.load(query + p.member.token * p.query_stride, weight);
    const auto *cache = reinterpret_cast<const peer::Endpoint *>(frame + p.cache);
    for (unsigned base = slice.first; base < slice.end; base += 16) {
        const unsigned done = 8 * (base - slice.first);
        const auto remaining = slice.rows - done;
        const bool observe = p.member.roles & Role::Observe;
        const auto rows = remaining < 128 ? remaining : 128u;
        const auto valid = observe ? (rows + 7) & ~7u : rows;
        uint8_t *codes = nullptr, *scales = nullptr;
        if (!candidates && valid == 128 && (p.member.roles & Role::LocalCache)) {
            const auto row = physical_row(p, pages, base, 8);
            if (physical_row(p, pages, base + 15, 8) == row + 120) {
                codes = exchange::range(cache[0], uint64_t(row) * 64, 8192);
                scales = exchange::range(cache[1], uint64_t(row) * 4, 512);
            }
        }
        if (!codes) {
            if (p.codes == dsv41::retrieval::Absent || p.scales == dsv41::retrieval::Absent) __builtin_trap();
            codes = frame + p.codes;
            scales = frame + p.scales;
            for (unsigned j = pe; j < 16 && base + j < slice.end; j += 4) {
                const unsigned i = base + j;
                const auto id =
                    candidates ? candidate_id(candidates + 1, i, slice.first, slice.end, p.member.visible) : i;
                if (id >= (p.member.visible + 7) / 8) __builtin_trap();
                const unsigned n = valid - j * 8 < 8 ? valid - j * 8 : 8;
                if (candidates) {
                    for (unsigned k = 0; k < n; ++k)
                        indices[done + 8 * j + k] = 8 * id + k;
                }
                const auto row = physical_row(p, pages, id, n);
                exchange::read_indexed_row(cache[0], row, 64, n, codes + 512 * j);
                exchange::read_indexed_row(cache[1], row, 4, n, scales + 32 * j);
            }
            if (valid != 128 && !(p.member.roles & Role::Prepadded)) pad(codes, scales, valid, pe);
            pipe_sync();
            block.sync();
        }
        dsv41_qli_topk::compute_scores(scores + done, q, codes, scales, pe, observe ? 128 : valid);
        pipe_sync();
        block.sync();
    }
}

template <int C>
inline void select_local(
    const Plan &p, Span slice, uint8_t *frame, BF *scores, int32_t *indices, Scratch<C> &scratch, unsigned pe,
    const wse::BlockGroup &block
) {
    const int n = qli_topk_cooperative::select<true, false>(
        reinterpret_cast<BF *>(frame + p.values), reinterpret_cast<int32_t *>(frame + p.ids), scores, indices,
        slice.rows, 512, 8 * slice.first, scratch, pe, block
    );
    if (n != static_cast<int>(slice.take())) __builtin_trap();
    if (p.member.roles & Role::Candidates) {
        const auto blocks = slice.end - slice.first;
        auto *maxima = scores - p.local_blocks;
        dsv41_qli_topk::block_maxima8(scores, maxima, slice.rows, pe);
        pipe_sync();
        block.sync();
        const bool root = p.member.roles & Role::Merge;
        // gather() leaves the merge stripe's block pairs in place after all preceding stripes.
        const auto offset = p.total + slice.first;
        auto *out = root ? reinterpret_cast<int32_t *>(frame + p.compact_ids) + offset :
                           reinterpret_cast<int32_t *>(frame + p.ids + ((6 * slice.take() + 3) & ~3u));
        auto *values =
            root ? reinterpret_cast<BF *>(frame + p.compact_scores) + offset : reinterpret_cast<BF *>(out + blocks);
        const int m = qli_topk_cooperative::select<true, false>(
            values, out, maxima, nullptr, blocks, 2048, slice.first, scratch, pe, block
        );
        if (m != static_cast<int>(blocks)) __builtin_trap();
    }
}

struct Totals {
    unsigned positions = 0;
    unsigned blocks = 0;
};

inline Totals gather(const Plan &p, const uint32_t *candidates, uint8_t *frame, unsigned pe) {
    auto *ids = reinterpret_cast<int32_t *>(frame + p.compact_ids);
    auto *scores = reinterpret_cast<BF *>(frame + p.compact_scores);
    Totals total;
    unsigned index = 0;
    for (unsigned s = 0; s < Stripes; ++s) {
        const auto part = span(p.member.visible, s, candidates);
        const auto n = part.take(), blocks = part.end - part.first;
        if (total.positions + n > p.total) __builtin_trap();
        if (s != p.merge_stripe && (n || candidates)) {
            if (index >= p.summary_count) __builtin_trap();
            const auto &packet = reinterpret_cast<const peer::Endpoint *>(frame + p.summaries)[index++];
            if (n) {
                exchange::gather_segment(pe, reinterpret_cast<uint8_t *>(ids + total.positions), packet, 0, 4 * n);
                // Rescan packets reserve different ID capacities, followed by the same number of BF16 scores.
                if (candidates && (packet.extent % 6 || packet.extent > 6 * 512 || 6 * n > packet.extent))
                    __builtin_trap();
                const auto value_offset = candidates ? 4 * (packet.extent / 6) : 4 * n;
                exchange::gather_segment(
                    pe, reinterpret_cast<uint8_t *>(scores + total.positions), packet, value_offset, 2 * n
                );
                if (p.member.roles & Role::Candidates) {
                    const unsigned start = (6 * n + 3) & ~3u;
                    exchange::gather_segment(
                        pe, reinterpret_cast<uint8_t *>(ids + p.total + total.blocks), packet, start, 4 * blocks
                    );
                    exchange::gather_segment(
                        pe, reinterpret_cast<uint8_t *>(scores + p.total + total.blocks), packet, start + 4 * blocks,
                        2 * blocks
                    );
                }
            }
        }
        total.positions += n;
        total.blocks += blocks;
    }
    if (index != p.summary_count) __builtin_trap();
    return total;
}

template <int C>
inline void select_global(
    int32_t *header, int32_t *ids, BF *scores, unsigned n, unsigned limit, Scratch<C> &scratch, bool cutoff_last,
    bool prefilled_scratch, unsigned writable, unsigned pe, const wse::BlockGroup &block
) {
    if (writable > limit || (n < limit ? n : limit) > writable) __builtin_trap();
    const int count = qli_topk_cooperative::select<true, true>(
        nullptr, header + 1, scores, ids, n, limit, 0, scratch, pe, block, cutoff_last && n >= limit, prefilled_scratch
    );
    if (count != static_cast<int>(n < limit ? n : limit)) __builtin_trap();
    // Only a runtime candidate list can shrink the live prefix below its capacity.
    for (unsigned i = count + 32 * pe; i < writable; i += 128) {
        const unsigned rows = writable - i < 32 ? writable - i : 32;
        pto::VecTileM32<int32_t, 32, 1, pto::DYNAMIC, 1> tail(rows);
        pto::global_tensor<int32_t, pto::RowMajor<32, 1>> out(header + 1 + i);
        pto::TEXPANDS(tail, int32_t{-1});
        pto::TSTORE(out, tail);
    }
    if (!pe) header[0] = count;
    pipe_sync();
    block.sync();
}

inline int32_t *result(const Plan &p, uint8_t *frame, bool blocks = false) {
    auto *field = frame + (blocks ? p.block_output : p.header);
    if (p.member.roles & Role::C1) {
        const auto n = (p.member.visible + 7) / 8;
        const auto count = blocks ? (n < 2048 ? n : 2048) : p.count;
        field = exchange::range(*reinterpret_cast<const peer::Endpoint *>(field), 0, 4 * (1 + count));
    }
    return reinterpret_cast<int32_t *>(field);
}

template <int C>
inline void
run(const Plan &p, uint8_t *frame, uint8_t *query, const BF *weight, const uint32_t *pages, const uint32_t *candidates,
    unsigned pe, const wse::BlockGroup &block, const wse::Group &group) {
    auto *scratch = reinterpret_cast<Scratch<C> *>(frame + p.scratch);
    if (p.capacity != C || reinterpret_cast<uintptr_t>(scratch) % alignof(Scratch<C>)) __builtin_trap();
    const auto slice = span(p.member.visible, p.member.stripe, candidates);
    if (slice.rows) {
        auto *scores = reinterpret_cast<BF *>(frame + p.scores);
        auto *ids = candidates ? reinterpret_cast<int32_t *>(scores) - p.rows : nullptr;
        score_stripe(p, slice, frame, query, weight, pages, candidates, scores, ids, pe, block);
        select_local(p, slice, frame, scores, ids, *scratch, pe, block);
    }
    const auto flags = p.member.roles;
    if (flags & Role::Gather) {
        pipe_sync();
        group.sync();
    }
    Totals n;
    if (flags & Role::Merge) n = gather(p, candidates, frame, pe);
    if (flags & Role::Gather) {
        pipe_sync();
        group.sync();
    }
    if (flags & Role::Merge) {
        auto *ids = reinterpret_cast<int32_t *>(frame + p.compact_ids);
        auto *scores = reinterpret_cast<BF *>(frame + p.compact_scores);
        const bool cutoff = !(flags & Role::C1);
        select_global(
            result(p, frame), ids, scores, n.positions, 512, *scratch, cutoff, cutoff && !(flags & Role::Candidates),
            p.count, pe, block
        );
        if (!candidates) {
            const auto *header = result(p, frame);
            if (unsigned(header[0]) != p.count || p.count != (p.member.visible < 512 ? p.member.visible : 512))
                __builtin_trap();
            for (unsigned i = 32 * pe; i < p.count; i += 128) {
                const unsigned rows = p.count - i < 32 ? p.count - i : 32;
                pto::VecTileM32<int32_t, 32, 1, pto::DYNAMIC, 1> selected(rows);
                pto::global_tensor<const int32_t, pto::RowMajor<32, 1>> src(header + 1 + i);
                pto::TLOAD(selected, src);
                if (pto::TCMPS<pto::CmpMode::LT>(selected, 0) ||
                    pto::TCMPS<pto::CmpMode::GE>(selected, static_cast<int32_t>(p.member.visible)))
                    __builtin_trap();
            }
        }
        if (flags & Role::Candidates)
            select_global(
                result(p, frame, true), ids + p.total, scores + p.total, n.blocks, 2048, *scratch, cutoff, false,
                n.blocks < 2048 ? n.blocks : 2048, pe, block
            );
    }
}
}  // namespace index_scan_tile
