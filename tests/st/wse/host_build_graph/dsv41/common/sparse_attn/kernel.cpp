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
#include <cstring>
#include "../collective_group.h"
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
    const auto &tg = groups[pe];
    constexpr unsigned bytes = 4 * 512 * sizeof(float);
    std::array<uint32_t, 5> order{};
    std::array<uint32_t, 5> r_ranks{};
    order[0] = root;
    unsigned pos = 1;
    for (unsigned lane = 0; lane < 5; ++lane) {
        if (lane != root) order[pos++] = lane;
    }
    for (unsigned lr = 0; lr < 5; ++lr)
        r_ranks[lr] = tg.table.ranks[order[lr]];
    const auto root_lanes = dsv41::collective_group(tg.group, r_ranks);
    std::array<wse::CollectiveBuffer, 5> ack_bufs{};
    for (unsigned lr = 0; lr < 5; ++lr) {
        const uint32_t b = tg.table.base(order[lr]);
        ack_bufs[lr] = {
            lr == 0 ? b + static_cast<uint32_t>(sparse_attn_layout::COMM_ACK) : 0u,
            lr == 0 ? 4u : 0u,
            b + static_cast<uint32_t>(sparse_attn_layout::COMM_ACK) + 4u,
            4u,
            0u,
            0u,
            lr ? b + static_cast<uint32_t>(sparse_attn_layout::RELEASE_NOTIFY) : 0u,
            lr ? 1u : 0u,
        };
    }

    if (pe == 0) {
        // Barrier all 5 lanes after partial_matmul so Rank 2 finishes writing PARTIAL_O[56..63]
        // (RELAY_O) before Rank 3 enters rd=0 wse::gather.
        std::array<wse::CollectiveBuffer, 5> sync_bufs{};
        for (unsigned lr = 0; lr < 5; ++lr) {
            const uint32_t b = tg.table.base(lr);
            const auto req = wse::allgather_requirements(5, lr, 4u);
            sync_bufs[lr] = {
                b + static_cast<uint32_t>(sparse_attn_layout::COMM_ACK),
                4u,
                b + static_cast<uint32_t>(sparse_attn_layout::COMM_ACK) + 8u,
                20u,
                0u,
                0u,
                b + static_cast<uint32_t>(sparse_attn_layout::SYNC_NOTIFY),
                req.counter_count,
            };
        }
        wse::allgather(tg.args, dsv41::collective_group(tg.group, tg.table.ranks), sync_bufs, 4u);
    }
    pipe_sync();
    tg.block.sync();

    for (unsigned rd = 0; rd < 8; ++rd) {
        const unsigned first = 4 * rd;
        const unsigned row = (first / 8) * 16 + first % 8;
        if (pe == 0) {
            std::array<wse::CollectiveBuffer, 5> g_bufs{};
            for (unsigned lr = 0; lr < 5; ++lr) {
                const uint32_t b = tg.table.base(order[lr]);
                const auto req = wse::gather_requirements(5, lr, bytes);
                g_bufs[lr] = {
                    b + static_cast<uint32_t>(sparse_attn_layout::PARTIAL_O) + row * 512u * 4u,
                    bytes,
                    lr == 0 ? b + static_cast<uint32_t>(sparse_attn_layout::GATHERED_O) : 0u,
                    lr == 0 ? 5u * bytes : 0u,
                    req.scratch_bytes ? b + static_cast<uint32_t>(sparse_attn_layout::RELAY_O) : 0u,
                    req.scratch_bytes,
                    req.counter_count ? b + static_cast<uint32_t>(sparse_attn_layout::OUTPUT_NOTIFY) : 0u,
                    req.counter_count,
                };
            }
            wse::gather(tg.args, root_lanes, g_bufs, bytes);
        }
        pipe_sync();
        tg.block.sync();
        if (tg.rank == root) {
            Vec denominator;
            TEXPANDS(denominator, all_stats[first + pe]);
            for (unsigned k = 0; k < 512; k += 32) {
                Vec total;
                TEXPANDS(total, 0.0f);
                for (unsigned rank = 0; rank < 5; ++rank) {
                    const unsigned lr = rank == root ? 0u : (rank < root ? rank + 1u : rank);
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
            tg.block.sync();
            if (pe == 0) {
                // Reuse the gather landing only after all four root PEs have consumed it.
                wse::broadcast(tg.args, root_lanes, ack_bufs, 4u);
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
        // Transfer just the eight live rows per PE into the Shared QK layout.
        for (unsigned group = 0; group < 4; ++group) {
            std::memcpy(
                reinterpret_cast<uint8_t *>(query + group * 16 * 512) + pe * 2048,
                reinterpret_cast<const uint8_t *>(query_src + group * 8 * 512) + pe * 2048, 2048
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
    merge_sparse_attn(all_stats, partial_o, gathered_o, output, root, split_window, groups);
    pipe_sync();
}
