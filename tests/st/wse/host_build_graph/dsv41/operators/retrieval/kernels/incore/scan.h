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

#include "../../../../common/linx_core_context.h"

#include "../orchestration/device_layout.h"
#include "tensor.h"
#include "intrinsic.h"

#include <wse/group.h>
#include "../../../../common/exchange/indexed_rows.h"
#include "../../../../common/retrieval/score.hpp"
#include "../../../../common/retrieval/selection.hpp"
namespace device_scan_tile {
using BF = __bf16;
using Scratch = qli_topk_cooperative::Scratch<16384>;
static_assert(sizeof(Scratch) <= 208 * 1024);

inline void score_stripe(
    unsigned first, unsigned end, unsigned pages, unsigned pe, const uint32_t *split_pages, uint8_t *work,
    uint8_t *query, const BF *weight, BF *score_data, const peer::Group &keys, const peer::Group &scales_group,
    const wse::BlockGroup &block
) {
    if (first == end) return;
    dsv41_qli_topk::QueryTile q;
    q.load(query, weight);
    auto *codes = work;
    auto *scales = codes + 128 * 64;
    for (unsigned offset = first; offset < end; offset += 16) {
        for (unsigned j = pe; j < 16; j += 4) {
            if (offset + j < end) {
                const unsigned id = offset + j;
                unsigned page = split_pages[id / 16];
                if (page >= pages) __builtin_trap();
                unsigned row = 16 * page + id % 16;
                if (uint64_t(row + 1) * 512 > keys.extent || uint64_t(row + 1) * 32 > scales_group.extent)
                    __builtin_trap();
                peer::copy_bytes(codes + j * 512, keys.local + row * 512, 512);
                peer::copy_bytes(scales + j * 32, scales_group.local + row * 32, 32);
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
        dsv41_qli_topk::compute_scores(score_data + 8 * (offset - first), q, codes, scales, pe, 128);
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
    const wse::BlockGroup &block, bool cutoff_last) {
    const unsigned blocks = (visible + 7) / 8;
    const unsigned first = blocks * stripe / 15, end = blocks * (stripe + 1) / 15;
    score_stripe(first, end, pages, pe, split_pages, work, query, weight, score_data, keys, scales, block);
    unsigned positions = 8 * (end - first);
    if (positions && 8 * end > visible) positions -= 8 - visible % 8;
    local_selection(
        first, end - first, positions, local_k, local_b, pe, packet, scratch, score_data, compact_scores, block, nullptr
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
}  // namespace device_scan_tile

namespace dsv41 {
// Query stripes are three columns of five Cores. Only rank zero owns a source header.
inline void publish_selection_fa(
    const peer::Group &group, const wse::BlockGroup &block, unsigned pe, uint64_t root_address, uint8_t *local
) {
    constexpr uint32_t bytes = 513 * sizeof(int32_t);
    constexpr uint32_t prefix[16] = {0,     bytes, bytes, bytes, bytes, bytes, bytes, bytes,
                                     bytes, bytes, bytes, bytes, bytes, bytes, bytes, bytes};
    if (!group.rank()) block.sync();
    const uint64_t sources[15] = {root_address};
    auto *root = reinterpret_cast<uint8_t *>(root_address);
    const peer::Group lane{root, bytes, group.rank(), group.size(), sources, group.barrier};
    exchange::gather_rows(lane, pe, 1, prefix, root, local, -1, 10);
}
}  // namespace dsv41

namespace retrieval {
inline void scan(
    const wse::BlockGroup &block, const wse::Group &barrier, unsigned stripe, uint8_t *arena, uint8_t *query,
    const __bf16 *weight, uint32_t *split_pages, const peer::Group &key_group, const peer::Group &scale_group
) {
    using namespace retrieval_layout;
    const auto *meta = reinterpret_cast<const uint64_t *>(arena);
    const unsigned start = meta[0], ratio = meta[1], pages = meta[2], padded = meta[3], local_k = meta[4],
                   local_b = meta[5], token = meta[6], capacity = meta[9];
    const unsigned pe = get_pe_id();
    const bool publish_fa = meta[11];
    peer::Group lane{arena + summary_offset(padded, capacity),
                     uint64_t(2 + 2 * (local_k + local_b)) * 4,
                     stripe,
                     15,
                     meta + 16,
                     &barrier};
    device_scan_tile::run(
        (start + token + 1) / ratio, pages, local_k, local_b, stripe, pe, split_pages, arena + work_offset(padded),
        query, weight, reinterpret_cast<__bf16 *>(arena + SCORES),
        reinterpret_cast<int32_t *>(arena + summary_offset(padded, capacity)),
        reinterpret_cast<device_scan_tile::Scratch *>(arena + select_work_offset(padded)),
        reinterpret_cast<int32_t *>(arena + ids_offset(padded)),
        reinterpret_cast<__bf16 *>(arena + compact_scores_offset(padded, capacity)),
        reinterpret_cast<uint32_t *>(arena + PREFIX),
        reinterpret_cast<int32_t *>(arena + received_offset(padded, capacity, local_k, local_b)),
        reinterpret_cast<int32_t *>(arena + selected_offset(padded, capacity, local_k, local_b)),
        reinterpret_cast<int32_t *>(arena + block_output_offset(padded, capacity, local_k, local_b)), key_group,
        scale_group, lane, block, !publish_fa
    );
    if (!publish_fa) return;
    const uint64_t root_address =
        meta[16] + selected_offset(padded, capacity, local_k, local_b) - summary_offset(padded, capacity);
    const uint64_t output = stripe ? received_offset(padded, capacity, local_k, local_b) :
                                     workspace_bytes(padded, capacity, local_k, local_b);
    dsv41::publish_selection_fa(lane, block, pe, root_address, stripe < 10 ? arena + output : nullptr);
}
}  // namespace retrieval
