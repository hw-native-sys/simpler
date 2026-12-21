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
#include "exchange/indexed_rows.h"
#include "retrieval/score.hpp"
#include "retrieval/selection.hpp"
namespace index_scan_tile {
using BF = __bf16;
using Scratch = qli_topk_cooperative::Scratch<16384>;
static_assert(sizeof(Scratch) <= 208 * 1024);

// local_selection truncates only the last block. A candidate row may list the
// partial block anywhere, so exchange it with the stripe's last ID before QK.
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

inline void score_stripe(
    unsigned first, unsigned end, unsigned pages, unsigned pe, const uint32_t *split_pages, uint8_t *work,
    uint8_t *query, const BF *weight, BF *score_data, const peer::Group &keys, const peer::Group &scales_group,
    const wse::BlockGroup &block, unsigned visible, const uint32_t *cand_pool, int32_t *ids
) {
    if (first == end) return;
    dsv41_qli_topk::QueryTile q;
    q.load(query, weight);
    auto *codes = work;
    auto *scales = codes + 128 * 64;
    for (unsigned offset = first; offset < end; offset += 16) {
        for (unsigned j = pe; j < 16; j += 4) {
            if (offset + j < end) {
                const unsigned index = offset + j;
                const unsigned id = cand_pool ? candidate_id(cand_pool + 1, index, first, end, visible) : index;
                if (cand_pool) {
                    if (id >= (visible + 7) / 8 || id / 16 >= pages) __builtin_trap();
                    for (unsigned k = 0; k < 8; ++k)
                        ids[8 * (index - first) + k] = 8 * id + k;
                }
                unsigned page = split_pages[id / 16];
                if (page >= pages) __builtin_trap();
                unsigned row = 16 * page + id % 16;
                exchange::read_indexed_row(
                    keys, keys.rank(), reinterpret_cast<uint64_t>(keys.local), row, 16 * pages, 512, 512,
                    codes + j * 512
                );
                exchange::read_indexed_row(
                    scales_group, scales_group.rank(), reinterpret_cast<uint64_t>(scales_group.local), row, 16 * pages,
                    32, 32, scales + j * 32
                );
            } else {
                pto::VecTileM32<uint8_t, 32, 16> zero;
                pto::VecTileM32<uint8_t, 32, 4, 32, 1> unit;
                TEXPANDS(zero, uint8_t(0));
                TEXPANDS(unit, uint8_t(127));
                pto::global_tensor<uint8_t, pto::RowMajor<32, 16>> k(codes + j * 512);
                pto::global_tensor<uint8_t, pto::RowMajor<32, 1>> scale(scales + j * 32);
                TSTORE(k, zero);
                TSTORE(scale, unit);
            }
        }
        block.sync();
        dsv41_qli_topk::compute_scores(score_data + 8 * (offset - first), q, codes, scales, pe);
        // The next iteration reuses the staging buffer on all four PEs.
        block.sync();
    }
}

inline void local_selection(
    unsigned first, unsigned blocks, unsigned positions, unsigned local_k, unsigned local_b, unsigned pe,
    int32_t *packet, Scratch *scratch, BF *score_data, BF *compact_scores, const wse::BlockGroup &block,
    const int32_t *indices
) {
    // Full scans use contiguous logical IDs. Candidate scans supply the original global positions.
    int n = qli_topk_cooperative::select<true, false>(
        reinterpret_cast<BF *>(packet + 2 + local_k), packet + 2, score_data, indices, positions, local_k, 8 * first,
        *scratch, pe, block
    );
    if (pe == 0) packet[0] = n;
    if (local_b) {
        auto *maxima = compact_scores;
        dsv41_qli_topk::block_maxima8(score_data, maxima, positions, pe);
        block.sync();
        auto *dest = packet + 2 + 2 * local_k;
        n = qli_topk_cooperative::select<true, false>(
            reinterpret_cast<BF *>(dest + local_b), dest, maxima, nullptr, blocks, local_b, first, *scratch, pe, block
        );
        if (pe == 0) packet[1] = n;
    }
    block.sync();
}

inline void merge_selection(
    bool blocks, bool cutoff_last, unsigned local_k, unsigned local_b, unsigned pe, int32_t *ids, BF *compact_scores,
    const int32_t *received, int32_t *selected, int32_t *block_output, Scratch *scratch, const wse::BlockGroup &block
) {
    auto *scores = compact_scores;
    unsigned total = 0;
    for (unsigned stripe = 0; stripe < 15; ++stripe) {
        const auto *packet = received + (2 + 2 * (local_k + local_b)) * stripe;
        unsigned n = packet[blocks ? 1 : 0];
        const auto *src = packet + 2 + (blocks ? 2 * local_k : 0);
        const BF *values = reinterpret_cast<const BF *>(src + (blocks ? local_b : local_k));
        const unsigned begin = n * pe / 4, end = n * (pe + 1) / 4;
        peer::copy_bytes(ids + total + begin, src + begin, (end - begin) * sizeof(*src));
        peer::copy_bytes(scores + total + begin, values + begin, (end - begin) * sizeof(*values));
        total += n;
    }
    block.sync();
    auto *header = blocks ? block_output : selected;
    const unsigned capacity = blocks ? 2048 : 512;
    auto *selected_scores = reinterpret_cast<BF *>(header + 1 + capacity);
    int count = qli_topk_cooperative::select<true, true>(
        selected_scores, header + 1, scores, ids, total, capacity, 0, *scratch, pe, block,
        cutoff_last && total >= capacity
    );
    if (count < 0) __builtin_trap();
    for (unsigned i = count + pe * 32; i < capacity; i += 4 * 32) {
        const unsigned rows = capacity - i < 32 ? capacity - i : 32;
        pto::VecTileM32<int32_t, 32, 1, pto::DYNAMIC, 1> invalid(rows);
        pto::global_tensor<int32_t, pto::RowMajor<32, 1>> out(header + 1 + i);
        TEXPANDS(invalid, int32_t{-1});
        TSTORE(out, invalid);
    }
    if (pe == 0) header[0] = count;
}

inline void
run(unsigned visible, unsigned pages, unsigned local_k, unsigned local_b, unsigned stripe, unsigned pe,
    uint32_t *split_pages, uint8_t *work, uint8_t *query, const BF *weight, BF *score_data, int32_t *packet,
    Scratch *scratch, int32_t *ids, BF *compact_scores, uint32_t *prefix, int32_t *received, int32_t *selected,
    int32_t *block_output, const peer::Group &keys, const peer::Group &scales, const peer::Group &lane,
    const wse::BlockGroup &block, bool cutoff_last, const uint32_t *cand_pool) {
    const unsigned visible_blocks = (visible + 7) / 8;
    const unsigned blocks = cand_pool ? cand_pool[0] : visible_blocks;
    if (cand_pool && (blocks > 2048 || blocks > visible_blocks)) __builtin_trap();
    const unsigned first = blocks * stripe / 15, end = blocks * (stripe + 1) / 15;
    score_stripe(
        first, end, pages, pe, split_pages, work, query, weight, score_data, keys, scales, block, visible, cand_pool,
        ids
    );
    unsigned positions = 8 * (end - first);
    // The last block can be partial even in a non-final candidate stripe.
    if (positions && (cand_pool ? unsigned(ids[positions - 1]) >= visible : 8 * end > visible))
        positions -= 8 - visible % 8;
    local_selection(
        first, end - first, positions, local_k, local_b, pe, packet, scratch, score_data, compact_scores, block,
        cand_pool ? ids : nullptr
    );
    exchange::gather_rows(
        lane, pe, 1, prefix, reinterpret_cast<uint8_t *>(packet), reinterpret_cast<uint8_t *>(received), 0
    );
    if (stripe == 0) {
        block.sync();
        merge_selection(
            false, cutoff_last, local_k, local_b, pe, ids, compact_scores, received, selected, block_output, scratch,
            block
        );
        if (local_b)
            merge_selection(
                true, cutoff_last, local_k, local_b, pe, ids, compact_scores, received, selected, block_output, scratch,
                block
            );
    }
}
}  // namespace index_scan_tile
