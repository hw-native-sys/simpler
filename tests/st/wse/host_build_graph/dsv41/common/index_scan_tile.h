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
inline unsigned score_stripe(
    unsigned visible, unsigned pages, unsigned stripe, unsigned pe, uint32_t *block_ids, const uint32_t *split_pages,
    uint8_t *work, uint8_t *query, const BF *weight, BF *score_data, const peer::Group &keys,
    const peer::Group &scales_group, const wse::BlockGroup &block
) {
    const unsigned blocks = (visible + 7) / 8;
    const unsigned first = blocks * stripe / 15, end = blocks * (stripe + 1) / 15;
    auto *codes = work;
    auto *scales = codes + 128 * 64;
    for (unsigned offset = first; offset < end; offset += 16) {
        for (unsigned j = pe; j < 16; j += 4) {
            if (offset + j < end) {
                unsigned id = offset + j;
                block_ids[offset + j - first] = id;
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
        dsv41_qli_topk::compute_scores(
            score_data + 8 * (offset - first), query + 0, codes, scales, weight, 128, pe, block
        );
    }
    return end - first;
}

inline void local_selection(
    unsigned visible, unsigned blocks, unsigned local_k, unsigned local_b, unsigned pe, int32_t *packet,
    Scratch *scratch, int32_t *ids, const int32_t *block_ids, BF *score_data, BF *compact_scores,
    const wse::BlockGroup &block
) {
    unsigned positions = 8 * blocks;
    if (blocks && 8u * (block_ids[blocks - 1] + 1) > visible) positions -= 8 - visible % 8;
    for (unsigned i = pe; i < positions; i += 4)
        ids[i] = 8 * block_ids[i / 8] + i % 8;
    block.sync();
    int n = qli_topk_cooperative::select<true, false>(
        reinterpret_cast<BF *>(packet + 2 + local_k), packet + 2, score_data, ids, positions, local_k, 0, *scratch, pe,
        block
    );
    if (pe == 0) packet[0] = n;
    if (local_b) {
        auto *maxima = compact_scores;
        dsv41_qli_topk::block_maxima8(score_data, maxima, positions, pe);
        block.sync();
        auto *dest = packet + 2 + 2 * local_k;
        n = qli_topk_cooperative::select<true, false>(
            reinterpret_cast<BF *>(dest + local_b), dest, maxima, block_ids, blocks, local_b, 0, *scratch, pe, block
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
        for (unsigned i = pe; i < n; i += 4) {
            ids[total + i] = src[i];
            scores[total + i] = values[i];
        }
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
    for (unsigned i = count + pe; i < capacity; i += 4)
        header[1 + i] = -1;
    if (pe == 0) header[0] = count;
}

inline void
run(unsigned visible, unsigned pages, unsigned local_k, unsigned local_b, unsigned stripe, unsigned pe,
    uint32_t *split_pages, uint8_t *work, uint8_t *query, const BF *weight, BF *score_data, uint32_t *block_ids,
    int32_t *packet, Scratch *scratch, int32_t *ids, BF *compact_scores, uint32_t *prefix, int32_t *received,
    int32_t *selected, int32_t *block_output, const peer::Group &keys, const peer::Group &scales,
    const peer::Group &lane, const wse::BlockGroup &block, bool cutoff_last) {
    unsigned blocks = score_stripe(
        visible, pages, stripe, pe, block_ids, split_pages, work, query, weight, score_data, keys, scales, block
    );
    local_selection(
        visible, blocks, local_k, local_b, pe, packet, scratch, ids, reinterpret_cast<const int32_t *>(block_ids),
        score_data, compact_scores, block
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
