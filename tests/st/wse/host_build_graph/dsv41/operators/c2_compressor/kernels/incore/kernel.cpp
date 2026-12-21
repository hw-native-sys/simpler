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
#include "tensor.h"
#include "intrinsic.h"
#include "index_projection.h"
#include "../../../../common/linx_core_context.h"
#include "../../../../common/index_cache_tile.h"
#include "../../../../common/allreduce/inplace.h"
#include "../../../../common/exchange/indexed_rows.h"
#include "../orchestration/layout.h"

namespace {
using c2::BF;
using c2::Channels;
using c2::ChunksPerRow;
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

uint8_t *data(const Tensor &tensor) {
    return reinterpret_cast<uint8_t *>(tensor.buffer.addr) +
           tensor.start_offset * (tensor.dtype == DataType::BFLOAT16 ? 2 : 1);
}

inline unsigned offset(unsigned job, unsigned pe) { return job / 4 * 2048 + pe * 512 + job % 4 * 128; }

void reduce(const Layout &layout, uint8_t *base, unsigned pe) {
    if (layout.reducer == Missing) return;
    auto *partial = base + Partial;
    const auto *table = reinterpret_cast<const peer::Endpoint *>(base + layout.table);
    uint64_t sources[80];
    for (unsigned i = 0; i < 80; ++i)
        sources[i] = reinterpret_cast<uint64_t>(exchange::range(table[i], 0, 32768));
    // The receiver owns a chunk number, while the table preserves the original projection rank order.
    const peer::Group lane{partial, 32768, layout.reducer, 80, sources};
    allreduce::sum_inplace<2 * Rows, ColsPerPe, Channels, 80>(
        lane, {reinterpret_cast<float *>(partial) + pe * ColsPerPe}, allreduce::Phase::Reduce
    );
}

unsigned gather_pairs(const Layout &layout, uint8_t *base, unsigned pe, bool odd) {
    if (layout.pool == Missing) return 0;
    const auto *table = reinterpret_cast<const peer::Endpoint *>(base + layout.table);
    const auto *routes = base + layout.routes;
    unsigned next = 0;
    for (unsigned kind = 0; kind < 2; ++kind)
        for (unsigned side = odd && !layout.pool; side < 2; ++side) {
            const auto token = 2 * layout.pool + side - unsigned(odd);
            for (unsigned chunk = 0; chunk < ChunksPerRow; ++chunk) {
                const unsigned job = (kind * Rows + token) * ChunksPerRow + chunk;
                if (job == layout.reducer) continue;
                const unsigned at = offset(job, pe);
                exchange::read_indexed_row(table[routes[next++]], at / 128, 128, 1, base + Partial + at);
            }
        }
    return next;
}

void save_carry(const Layout &layout, uint8_t *base, unsigned pe, unsigned next) {
    const auto *table = reinterpret_cast<const peer::Endpoint *>(base + layout.table);
    const auto *routes = base + layout.routes;
    for (unsigned kind = 0; kind < 2; ++kind)
        for (unsigned chunk = 0; chunk < ChunksPerRow; ++chunk) {
            const auto job = (kind * Rows + Rows - 1) * ChunksPerRow + chunk;
            const auto at = offset(job, pe);
            auto *out = base + layout.next_carry + kind * 2048 + pe * 512 + chunk * 128;
            exchange::read_indexed_row(table[routes[next++]], at / 128, 128, 1, out);
        }
}

void save_state(const Layout &layout, uint8_t *base, unsigned pe, unsigned next, bool odd) {
    const auto *table = reinterpret_cast<const peer::Endpoint *>(base + layout.table);
    const auto *routes = base + layout.routes;
    const unsigned token = odd ? 7 : 6;
    const unsigned first = 4 * token + 2 * (layout.state % 2);
    const bool shared = !odd && layout.pool == 3;
    const bool in_gate = layout.reducer == first + 32 || layout.reducer == first + 33;
    auto *target = base + Partial + token * 2048 + 256 * layout.state + (in_gate ? 16384 - 256 : 0);
    if (shared) {
        // The pooled left token already supplied both branches. The public state is contiguous K then G.
        if (pe < 2) peer::copy_bytes(target + 256 + pe * 128, target + 16384 + pe * 128, 128);
        return;
    }
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned job = first + (i / 2) * 32 + i % 2;
        if (job == layout.reducer) continue;
        if (pe == i) {
            const auto at = offset(job, layout.state / 2);
            exchange::read_indexed_row(table[routes[next]], at / 128, 128, 1, target + i * 128);
        }
        ++next;
    }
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
    uint8_t *base, const Layout &layout, unsigned pe, bool odd, unsigned batch, uint64_t home, uint8_t *prefix
) {
    const unsigned col = pe * ColsPerPe;
    const unsigned right_token = 2 * layout.pool + 1 - unsigned(odd);
    auto *right = reinterpret_cast<float *>(base + Partial) + right_token * Channels + col;
    const auto from_carry = odd && layout.pool == 0;
    auto *left = from_carry ? reinterpret_cast<float *>(base + (batch ? layout.next_carry : layout.carry)) + col :
                              right - Channels;
    auto *left_gate = left + (from_carry ? Channels : Rows * Channels);
    auto *right_gate = right + Rows * Channels;
    Shard<BF> first, second;
    pool_pair(left, left_gate, right, right_gate, first);
    pool_pair(left + ShardK, left_gate + ShardK, right + ShardK, right_gate + ShardK, second);
    auto output = [&](unsigned shard) {
        if (shard == layout.latent) return reinterpret_cast<BF *>(prefix + 128 * layout.pool);
        return reinterpret_cast<BF *>(base + layout.normalized + 128 * (shard - unsigned(shard > layout.latent)));
    };
    auto *a = output(2 * pe), *b = output(2 * pe + 1);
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
    if (layout.reducer != Missing) {
        const auto &own = reinterpret_cast<const peer::Endpoint *>(base + layout.table)[rank];
        if (layout.reducer >= 64 || own.device_id != unsigned(args[3]) || own.core_id != unsigned(get_core_id(args)) ||
            own.sram != reinterpret_cast<uint64_t>(base + Partial))
            __builtin_trap();
    }
    auto barrier = wse::init_group(args, args[4]);
    auto block = wse::init_block_group(args);
    auto *destination = base + (((layout.flags >> 16) & 0x7fff) * 64);
    auto *prefix = args[8] ? reinterpret_cast<uint8_t *>(args[8]) : destination;
    auto *k = reinterpret_cast<float *>(base + Partial), *g = k + Rows * Channels;
    for (unsigned batch = 0; batch < batches; ++batch) {
        if (batch && args[8]) {
            const auto &next = *reinterpret_cast<const peer::Endpoint *>(destination);
            if (next.device_id != unsigned(args[3]) || next.core_id != unsigned(get_core_id(args)) ||
                next.extent != 512)
                __builtin_trap();
            prefix = exchange::range(next, 0, 512);
        }
        auto *x = batch ? reinterpret_cast<uint8_t *>(args[7]) : data(*reinterpret_cast<const Tensor *>(args[1]));
        if (layout.flags & (1u << batch)) {
            const auto *table = reinterpret_cast<const peer::Endpoint *>(x);
            x = base + ((layout.flags >> 2 & 16383) * 64);
            for (unsigned row = pe; row < Rows; row += 4)
                exchange::read_indexed_row(table[row], 0, 128, 1, x + 128 * row);
            pipe_sync();
            block.sync();
        }
        project_shard(
            reinterpret_cast<BF *>(x), reinterpret_cast<BF *>(base + Wk) + 128 * pe,
            reinterpret_cast<BF *>(base + Wg) + 128 * pe, k + 128 * pe, g + 128 * pe
        );
        pipe_sync();
        barrier.sync();
        reduce(layout, base, pe);
        pipe_sync();
        barrier.sync();
        const auto next = gather_pairs(layout, base, pe, odd);
        const bool final = batch + 1 == batches;
        if (!final && odd && layout.pool == 0) save_carry(layout, base, pe, next);
        if (layout.pool != Missing) {
            pipe_sync();
            pool_and_normalize(base, layout, pe, odd, batch, args[9], prefix);
            pipe_sync();
            block.sync();
        }
        if (final && layout.state != Missing) {
            // Only the first batch consumes the optional carry route preceding the state sources.
            const auto state_start = next + (layout.next_carry ? 2 * ChunksPerRow : 0);
            save_state(layout, base, pe, state_start, odd);
        }
        pipe_sync();
        barrier.sync();
        if ((final || args[8]) && layout.latent != Missing && pe != layout.pool) {
            const auto *table = reinterpret_cast<const peer::Endpoint *>(base + layout.latent_table);
            const auto index = pe - unsigned(pe > layout.pool);
            exchange::read_indexed_row(table[index], 0, 128, 1, prefix + pe * 128);
        }
        // All 80 Cores retire the first distributed K prefix before any normalization storage is reused.
        if (!final && (layout.flags & 0x80000000u)) {
            pipe_sync();
            barrier.sync();
        }
    }
    pipe_sync();
    barrier.sync();
}
}  // namespace
extern "C" void c2_compress(int64_t *args) {
    operator_linx::invoke(args, [&] {
        compress(args);
    });
}
extern "C" void kernel_entry(int64_t *args) { c2_compress(args); }
