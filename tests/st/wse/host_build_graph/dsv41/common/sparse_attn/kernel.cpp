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

using Vec = VecTileM32<float, 1, 32>;
using Mem = global_tensor<float, RowMajor<1, 32>>;
using BFVec = VecTileM32<BF, 1, 32>;
using BFMem = global_tensor<BF, RowMajor<1, 32>>;

static void merge_sparse_attn(
    float *all_stats, float *partial_o, float *gathered_o, BF *output, unsigned root, bool split_window,
    sparse_attn_op::ThreadGroups *groups
) {
    const unsigned pe = get_pe_id();
    const auto &lane = groups[pe].lane;
    constexpr unsigned bytes = 4 * 512 * sizeof(float);
    for (unsigned first = 0; first < 32; first += 4) {
        const unsigned row = (first / 8) * 16 + first % 8;
        exchange::begin_gather_others(
            lane, pe, reinterpret_cast<const uint8_t *>(partial_o + row * 512), reinterpret_cast<uint8_t *>(gathered_o),
            bytes, root
        );
        if (first + 4 < 32) {
            lane.sync();
        } else if (lane.rank() == root) {
            // Each PE gathered one rank. All four ranks are needed before the last four rows can merge.
            groups[pe].block.sync();
        }
        if (lane.rank() != root) continue;
        Vec denominator;
        TEXPANDS(denominator, all_stats[first + pe]);
        for (unsigned k = 0; k < 512; k += 32) {
            Vec total;
            TEXPANDS(total, 0.0f);
            for (unsigned rank = 0; rank < 5; ++rank) {
                auto *contribution =
                    rank == root ? partial_o + row * 512 : gathered_o + (rank < root ? rank : rank - 1) * 4 * 512;
                Mem src(contribution + pe * 512 + k);
                Vec part;
                TLOAD(part, src);
                if (!split_window && rank) TMULS(total, total, all_stats[rank * 32 + first + pe]);
                TADD(total, total, part);
            }
            TDIV(total, total, denominator);
            BFVec result;
            TCVT(result, total);
            BFMem dest(output + (first + pe) * 512 + k);
            TSTORE(dest, result);
        }
    }
    // The last consumed round also makes all root outputs visible to the head owners.
    pipe_sync();
    lane.sync();
}

static void execute(
    BF *query, const BF *query_src, float *sink, const int32_t *positions, uint32_t count, uint32_t mode,
    float *all_stats, float *partial_o, float *gathered_o, BF *output, const uint8_t *window_pool,
    const uint8_t *cache_pool, unsigned root, const float *mask_row, bool split_window,
    sparse_attn_op::ThreadGroups *groups
) {
    const unsigned pe = get_pe_id();
    if (query_src) {
        // Transfer just the eight live rows per PE into the Shared QK layout.
        for (unsigned group = 0; group < 4; ++group) {
            exchange::gather_rows(
                pe, 1, 1, exchange::UniformColumns{8192},
                [&](unsigned, uint64_t) {
                    return reinterpret_cast<const uint8_t *>(query_src + group * 8 * 512);
                },
                reinterpret_cast<uint8_t *>(query + group * 16 * 512)
            );
        }
        pipe_sync();
        groups[pe].block.sync();
    }
    auto *local_stat = all_stats + groups[pe].lane.rank() * 32;
    sparse_attn_op::sparse_attn_partial_matmul<BF, 512>(
        local_stat, all_stats, partial_o + 16 * pe * 512, query, window_pool, cache_pool, positions, count, mode,
        sink + 8 * pe, groups, root, mask_row, split_window
    );
    pipe_sync();
    groups[pe].block.sync();
    merge_sparse_attn(all_stats, partial_o, gathered_o, output, root, split_window, groups);
    pipe_sync();
}
