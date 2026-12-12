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
#include "sparse_attn_multi.hpp"

using namespace pto;
using BF = __bf16;

template <bool online_softmax>
static void compute_sparse_attn(
    BF *query, const BF *query_src, float *sink, const int32_t *positions, uint32_t count, uint32_t mode,
    float *local_stat, float *all_stats, float *partial_o, BF *kv_block, const uint8_t *window_pool,
    const uint8_t *cache_pool, const uint32_t *selection, const int32_t *visible, bool chained, unsigned has_selection,
    const uint8_t *records, const uint32_t *lengths, const uint32_t *cache_pages, uint64_t page_count,
    uint64_t cache_rows, sparse_attn_op::ThreadGroups *groups
) {
    const unsigned pe = get_pe_id();
    if (chained && query_src) {
        using QVec = VecTileM32<BF, 1, 32>;
        using QMem = global_tensor<BF, RowMajor<1, 32>>;
        QVec padding;
        TEXPANDS(padding, 0.0f);
        for (unsigned r = 8; r < 16; ++r) {
            for (unsigned k = 0; k < 512; k += 32) {
                QMem dest(query + (16 * pe + r) * 512 + k);
                TSTORE(dest, padding);
            }
        }
        for (unsigned r = 0; r < 8; ++r) {
            const BF *src = query_src + (8 * pe + r) * 512;
            BF *dst = query + (16 * pe + r) * 512;
            for (unsigned k = 0; k < 512; k += 32) {
                QVec value;
                QMem from(const_cast<BF *>(src + k));
                QMem to(dst + k);
                TLOAD(value, from);
                TSTORE(to, value);
            }
        }
        groups[pe].block.sync();
    }
    const bool paged = has_selection == 2;
    if (has_selection) {
        const unsigned lane = groups[pe].lane.rank();
        if (lane == 0) {
            positions = visible;
            count = 128;
            mode = 0;
        } else if (records) {
            count = lengths[1];
            if (count > 128) count = 128;
            mode = 2;
        } else {
            const unsigned total = selection[0];
            if (total > 512) __builtin_trap();
            const unsigned begin = (lane - 1) * 128;
            count = total > begin ? total - begin : 0;
            if (count > 128) count = 128;
            positions = reinterpret_cast<const int32_t *>(selection + 1) + begin;
            mode = paged ? 3 : 1;
        }
    }
    sparse_attn_op::sparse_attn_partial_matmul<BF, 512, online_softmax>(
        local_stat, all_stats, partial_o + 16 * pe * 512, query, window_pool, records ? records : cache_pool, positions,
        count, mode, kv_block, sink + 8 * pe, groups, paged ? cache_pages : nullptr, paged ? page_count : 0, cache_rows
    );
}

using Vec = VecTileM32<float, 1, 32>;
using Mem = global_tensor<float, RowMajor<1, 32>>;
using BFVec = VecTileM32<BF, 1, 32>;
using BFMem = global_tensor<BF, RowMajor<1, 32>>;

template <bool online_softmax>
static void merge_sparse_attn(
    float *local_stat, float *partial_o, float *gathered_o, BF *output, sparse_attn_op::ThreadGroups *groups
) {
    const unsigned pe = get_pe_id();
    const auto &lane = groups[pe].lane;
    constexpr unsigned bytes = 4 * 512 * sizeof(float);
    constexpr uint32_t prefix[] = {0, bytes, 2 * bytes, 3 * bytes, 4 * bytes, 5 * bytes};
    for (unsigned first = 0; first < 32; first += 4) {
        const unsigned row = (first / 8) * 16 + first % 8;
        exchange::gather_rows(
            lane, pe, 1, prefix, reinterpret_cast<const uint8_t *>(partial_o + row * 512),
            reinterpret_cast<uint8_t *>(gathered_o), 0
        );
        if (lane.rank() != 0) continue;
        Vec denominator;
        if constexpr (online_softmax) TEXPANDS(denominator, local_stat[first + pe]);
        for (unsigned k = 0; k < 512; k += 32) {
            Vec total;
            TEXPANDS(total, 0.0f);
            for (unsigned rank = 0; rank < 5; ++rank) {
                Mem src(gathered_o + (rank * 4 + pe) * 512 + k);
                Vec part;
                TLOAD(part, src);
                TADD(total, total, part);
            }
            if constexpr (online_softmax) TDIV(total, total, denominator);
            BFVec result;
            TCVT(result, total);
            BFMem dest(output + (first + pe) * 512 + k);
            TSTORE(dest, result);
        }
    }
}

template <bool online_softmax>
static void execute(
    BF *query, const BF *query_src, float *sink, const int32_t *positions, uint32_t count, uint32_t mode,
    float *local_stat, float *all_stats, float *partial_o, float *gathered_o, BF *output, BF *kv_block,
    const uint8_t *window_pool, const uint8_t *cache_pool, const uint32_t *selection, const int32_t *visible,
    bool chained, unsigned has_selection, const uint8_t *records, const uint32_t *lengths, const uint32_t *cache_pages,
    uint64_t page_count, uint64_t cache_rows, sparse_attn_op::ThreadGroups *groups
) {
    compute_sparse_attn<online_softmax>(
        query, query_src, sink, positions, count, mode, local_stat, all_stats, partial_o, kv_block, window_pool,
        cache_pool, selection, visible, chained, has_selection, records, lengths, cache_pages, page_count, cache_rows,
        groups
    );
    groups[get_pe_id()].block.sync();
    merge_sparse_attn<online_softmax>(local_stat, partial_o, gathered_o, output, groups);
}
