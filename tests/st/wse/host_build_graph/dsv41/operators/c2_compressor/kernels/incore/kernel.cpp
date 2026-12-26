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
#include <pto/pto-inst.hpp>
#include <algorithm>
#include <array>
#include <cstring>
#include "tensor.h"
#include "intrinsic.h"
#include <wse/collective.h>
#include "../../../../common/collective_group.h"
#include <wse/pipe_sync.h>
#include "index_projection.h"
#include "../../../../common/linx_core_context.h"
#include "../../../../common/index_cache_tile.h"
#include "../../../../common/peer.h"
#include "../orchestration/layout.h"

namespace {
using c2::BF;
using c2::Channels;
using c2::ColsPerPe;
using c2::normalize_and_store;
using c2::Pes;
using c2::pool_pair;
using c2::PooledRows;
using c2::project_shard;
using c2::Rows;
using c2::Shard;
using c2::ShardK;
using namespace dsv41::c2_compressor;

struct C2Collectives {
    std::array<uint32_t, Ranks> ar_indices;
    std::array<wse::CollectiveBuffer, Ranks> ar_buffers[2];
    uint32_t k64_hub;
    uint32_t k64_gather_dst_off;
    uint32_t k64_scatter_src_off;
    uint8_t scatter_cols[8];
    std::array<uint32_t, 4> gather_indices;
    std::array<wse::CollectiveBuffer, 4> gather_buffers[2];
    std::array<uint32_t, 8> scatter_indices;
    std::array<wse::CollectiveBuffer, 8> scatter_buffers[2];
};

uint8_t *data(const Tensor &tensor) {
    return reinterpret_cast<uint8_t *>(tensor.buffer.addr) +
           tensor.start_offset * (tensor.dtype == DataType::BFLOAT16 ? 2 : 1);
}

void exchange_plan(const int64_t *args, wse::Group group, const uint32_t *plan) {
    if (get_pe_id() != 0) return;
    static constexpr auto indices = [] {
        std::array<uint32_t, Ranks> ranks{};
        for (unsigned i = 0; i < Ranks; ++i)
            ranks[i] = 4 * i;
        return ranks;
    }();
    const auto *sends = reinterpret_cast<const wse::AllToAllVSend *>(plan + 3);
    wse::alltoallv(args, dsv41::collective_group(group, indices), sends, plan[0], {plan[1], plan[2]});
}

void save_carry_local(const Layout &layout, uint8_t *base, unsigned pe, uint8_t *inbox) {
    for (unsigned kind = 0; kind < 2; ++kind) {
        auto *src = inbox + kind * 16384 + 7 * 2048 + pe * 512;
        auto *dst = base + layout.next_carry + kind * 2048 + pe * 512;
        peer::copy_bytes(dst, src, 512);
    }
}

void save_state_local(const Layout &layout, uint8_t *base, unsigned pe, bool odd, uint8_t *inbox) {
    const unsigned token = odd ? 7u : 6u;
    const unsigned first = 4 * token + 2 * (layout.state % 2);
    const bool in_gate = layout.reducer == first + 32u || layout.reducer == first + 33u;
    const unsigned offset = token * 2048 + 256 * layout.state;
    auto *target = base + Partial + offset + (in_gate ? 16384 - 256 : 0);
    peer::copy_bytes(target + pe * 128, inbox + offset + (pe / 2) * 16384 + (pe % 2) * 128, 128);
}

__attribute__((noinline)) void write_main_row(
    uint8_t *base, const Layout &layout, unsigned pe, uint64_t home, const uint16_t *values, const uint16_t *tail,
    unsigned batch
) {
    auto *record = reinterpret_cast<uint8_t *>(home + 320ull * layout.slots[batch]);
    auto *scales = reinterpret_cast<uint16_t *>(record + 256);
    constexpr unsigned GroupWidth = 16;
    const unsigned begin = pe * ColsPerPe / GroupWidth;
    for (unsigned group = 0; group < ShardK / GroupWidth; ++group) {
        const unsigned index = begin + group;
        scales[index] = index_cache_tile::encode_main_group(values + group * GroupWidth, record + 8 * index);
    }
    if (pe == Pes - 1) {
        auto *rotated = reinterpret_cast<uint16_t *>(base + layout.rotated);
        const auto *rotation = reinterpret_cast<float *>(base + layout.rotation) + ShardK * batch;
        for (unsigned col = 0; col < ShardK; col += 32)
            index_cache_tile::rotate(tail + col, rotated + col, rotation + col);
        tail = rotated;
    }
    for (unsigned group = 0; group < ShardK / GroupWidth; ++group) {
        const unsigned index = begin + ShardK / GroupWidth + group;
        scales[index] = index_cache_tile::encode_main_group(tail + group * GroupWidth, record + 8 * index);
    }
}

void pool_and_normalize(
    uint8_t *base, const Layout &layout, unsigned pe, bool odd, unsigned batch, uint64_t home, uint8_t *inbox
) {
    const unsigned col = pe * ColsPerPe;
    const unsigned right_token = 2 * layout.pool + 1 - unsigned(odd);
    auto *right = reinterpret_cast<float *>(inbox) + right_token * Channels + col;
    const auto from_carry = odd && layout.pool == 0;
    auto *left = from_carry ? reinterpret_cast<float *>(base + (batch ? layout.next_carry : layout.carry)) + col :
                              right - Channels;
    auto *left_gate = left + (from_carry ? Channels : Rows * Channels);
    auto *right_gate = right + Rows * Channels;
    Shard<BF> first, second;
    pool_pair(left, left_gate, right, right_gate, first);
    pool_pair(left + ShardK, left_gate + ShardK, right + ShardK, right_gate + ShardK, second);
    auto *a = reinterpret_cast<BF *>(base + layout.normalized + 128u * (2u * pe));
    auto *b = reinterpret_cast<BF *>(base + layout.normalized + 128u * (2u * pe + 1u));
    normalize_and_store(first, second, reinterpret_cast<float *>(base + layout.gamma) + col, a, b);
    if (home) {
        pipe_sync();
        write_main_row(
            base, layout, pe, home, reinterpret_cast<const uint16_t *>(a), reinterpret_cast<const uint16_t *>(b), batch
        );
    }
}

void compress(int64_t *args) {
    auto *base = data(*reinterpret_cast<const Tensor *>(args[0]));
    const auto &layout = *reinterpret_cast<const Layout *>(base);
    const unsigned pe = get_pe_id(), batches = args[6];
    const bool odd = args[5] & 1;
    const unsigned rank = args[2];
    if (rank >= 80 || layout.state != (rank < 8 ? rank : Missing) || bool(layout.rotation) != bool(args[9]) ||
        (layout.pool != Missing && (layout.pool >= PooledRows || layout.latent >= 8)) ||
        (layout.latent != Missing) != bool(args[8] || ((layout.flags >> 16) & 0x7fff)))
        __builtin_trap();
    auto group = wse::init_group(args, args[4]);
    auto block = wse::init_block_group(args);
    const auto &coll = *reinterpret_cast<const C2Collectives *>(base + layout.lanes);
    pipe_sync();
    group.sync();
    auto *destination = base + (((layout.flags >> 16) & 0x7fff) * 64);
    auto *k = reinterpret_cast<float *>(base + Partial), *g = k + Rows * Channels;
    for (unsigned batch = 0; batch < batches; ++batch) {
        if (batch && args[8]) {
            const auto &next = *reinterpret_cast<const peer::Endpoint *>(destination);
            if (next.device_id != unsigned(args[3]) || next.core_id != unsigned(get_core_id(args)) ||
                next.extent != 512)
                __builtin_trap();
        }
        if (layout.input_plan[batch]) {
            exchange_plan(args, group, reinterpret_cast<const uint32_t *>(base + layout.input_plan[batch]));
            block.sync();
        }
        auto *x = (layout.flags & (1u << batch)) ?
                      base + ((layout.flags >> 2 & 16383) * 64) + batch * 1024 :
                      (batch ? reinterpret_cast<uint8_t *>(args[7]) : data(*reinterpret_cast<const Tensor *>(args[1])));
        project_shard(
            reinterpret_cast<BF *>(x), reinterpret_cast<BF *>(base + Wk) + 128 * pe,
            reinterpret_cast<BF *>(base + Wg) + 128 * pe, k + 128 * pe, g + 128 * pe
        );
        pipe_sync();
        block.sync();
        if (pe == 0) {
            wse::allreduce<float>(
                args, dsv41::collective_group(group, coll.ar_indices), coll.ar_buffers[batch], ResultBytes,
                wse::ReduceOp::SUM
            );
        }
        pipe_sync();
        block.sync();
        auto *inbox = base + layout.comm;
        const bool final = batch + 1 == batches;
        if (!final && odd && layout.pool == 0) {
            save_carry_local(layout, base, pe, inbox);
            pipe_sync();
        }
        if (layout.pool != Missing) {
            pool_and_normalize(base, layout, pe, odd, batch, args[9], inbox);
            pipe_sync();
            block.sync();
        }
        if (final && layout.state != Missing) {
            save_state_local(layout, base, pe, odd, inbox);
            pipe_sync();
        }
        if (final || args[8]) {
            if (layout.pool != Missing && pe == 0) {
                wse::gather(
                    args, dsv41::collective_group(group, coll.gather_indices), coll.gather_buffers[batch], 1024u
                );
            }
            if (coll.k64_hub && pe == 0) {
                pipe_sync();
                const auto *gd = base + coll.k64_gather_dst_off;
                auto *ss = base + coll.k64_scatter_src_off;
                for (unsigned s_rank = 0; s_rank < 8; ++s_rank) {
                    const unsigned col = coll.scatter_cols[s_rank];
                    for (unsigned p = 0; p < 4; ++p)
                        std::memcpy(ss + s_rank * 512u + p * 128u, gd + p * 1024u + col * 128u, 128u);
                }
                pipe_sync();
            }
            if (layout.latent != Missing && pe == 0) {
                wse::scatter(
                    args, dsv41::collective_group(group, coll.scatter_indices), coll.scatter_buffers[batch], 512u
                );
            }
        }
        pipe_sync();
        block.sync();
    }
}
}  // namespace
extern "C" void c2_compress(int64_t *args) {
    operator_linx::invoke(args, [&] {
        compress(args);
    });
}
extern "C" void kernel_entry(int64_t *args) { c2_compress(args); }
