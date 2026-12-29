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
    float *all_stats, float *gathered_o, BF *output, unsigned root, bool split_window,
    sparse_attn_op::ThreadGroups *groups
) {
    const unsigned pe = get_pe_id();
    const auto &tg = groups[pe];
    const auto &table = tg.table;
    // Publish PV completion before reusing the relay rows.
    if (pe == 0) wse::allgather(tg.args, table.sync.group, table.sync.buffers, 4u);
    pipe_sync();
    tg.block.sync();

    for (unsigned rd = 0; rd < 8; ++rd) {
        const unsigned first = 4 * rd;
        if (pe == 0)
            wse::gather(tg.args, table.output[rd].group, table.output[rd].buffers, sparse_attn_layout::ROUND_BYTES);
        pipe_sync();
        tg.group.sync();
        if (tg.rank == root) {
            Vec denominator;
            TEXPANDS(denominator, all_stats[first + pe]);
            for (unsigned k = 0; k < 512; k += 32) {
                Vec total;
                TEXPANDS(total, 0.0f);
                for (unsigned rank = 0; rank < 5; ++rank) {
                    const unsigned lr = table.gathered_rank[rank];
                    auto *contribution = gathered_o + lr * 4 * 512;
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
        if (rd + 1 < 8) {
            pipe_sync();
            tg.group.sync();
            if (pe == 0) {
                // Reuse the gather landing only after all four root PEs have consumed it.
                wse::broadcast(tg.args, table.release.group, table.release.buffers, 4u);
            }
            pipe_sync();
            tg.block.sync();
        }
    }
    pipe_sync();
}

static void execute(
    BF *query, const BF *query_src, float *sink, const int32_t *positions, uint32_t count, uint32_t mode,
    float *all_stats, float *partial_o, float *gathered_o, BF *output, const uint8_t *window_pool,
    const uint8_t *cache_pool, unsigned root, const float *mask_row, bool split_window,
    sparse_attn_op::ThreadGroups *groups
) {
    const unsigned pe = get_pe_id();
    if (query_src) {
        // Expand the compact query in local SRAM.
        const uint64_t a = 8192ull * pe / 4, b = 8192ull * (pe + 1) / 4;
        for (unsigned group = 0; group < 4; ++group) {
            peer::copy_bytes(
                reinterpret_cast<uint8_t *>(query + group * 16 * 512) + a,
                reinterpret_cast<const uint8_t *>(query_src + group * 8 * 512) + a, b - a
            );
        }
        pipe_sync();
        groups[pe].block.sync();
    }
    auto *local_stat = reinterpret_cast<float *>(groups[pe].workspace + sparse_attn_layout::STAT_SRC);
    sparse_attn_op::sparse_attn_partial_matmul<BF, 512>(
        local_stat, all_stats, partial_o + 16 * pe * 512, query, window_pool, cache_pool, positions, count, mode,
        sink + 8 * pe, groups, root, mask_row, split_window
    );
    pipe_sync();
    groups[pe].block.sync();
    merge_sparse_attn(all_stats, gathered_o, output, root, split_window, groups);
    pipe_sync();
}
