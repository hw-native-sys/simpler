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
#include "../../../../common/exchange/segments.cpp"
#include "../orchestration/layout.h"
namespace {
using namespace c2;
struct MainCache {
    uint64_t pool, slots;
};
using namespace pto;
constexpr unsigned ComputeCores = 80;
static_assert(layout::G == layout::K + Rows * Channels * sizeof(float));

// K and G share a single row-major reduction view. Each lane owns four N32 chunks per row.
exchange::Segment projection_segment(unsigned token, unsigned kind, unsigned col, unsigned destination) {
    const unsigned row = kind * Rows + token;
    const unsigned owner = row * ChunksPerRow + col % ColsPerPe / ChunkCols;
    const unsigned source = layout::K + (row * Channels + col) * sizeof(float);
    return {owner, source, destination, ChunkCols * sizeof(float)};
}

void gather_projection(const peer::Group &lane, unsigned pe, bool odd, bool final_batch) {
    constexpr unsigned PerBranch = Channels / ChunkCols, PerToken = 2 * PerBranch;
    const unsigned rank = lane.rank();
    const unsigned pairs = rank < PooledRows ? 2 * PerToken : 0;
    const unsigned state = final_batch && rank < Channels / ShardK ? 2 * ShardK / ChunkCols : 0;
    const unsigned carry = odd && !final_batch && rank == 0 ? PerToken : 0;
    exchange::gather_segments(lane, pe, pairs + state + carry, [=](unsigned index) {
        if (index < pairs) {
            const unsigned side = index / PerToken, kind = index % PerToken / PerBranch;
            if (odd && rank == 0 && side == 0) return exchange::Segment{};
            const unsigned col = pe * ColsPerPe + index % PerBranch / Pes * ChunkCols;
            const unsigned to = layout::PAIRS + ((2 * side + kind) * Channels + col) * sizeof(float);
            return projection_segment(2 * rank + side - unsigned(odd), kind, col, to);
        }
        const unsigned i = index - pairs;
        if (state) {
            const unsigned kind = i / (ShardK / ChunkCols);
            const unsigned col = rank * ShardK + (i * ChunkCols) % ShardK;
            return projection_segment(Rows - (odd ? 1 : 2), kind, col, layout::STATE + i * ChunkCols * sizeof(float));
        }
        const unsigned kind = i / PerBranch, col = pe * ColsPerPe + i % PerBranch / Pes * ChunkCols;
        return projection_segment(Rows - 1, kind, col, layout::NEXT_CARRY + (kind * Channels + col) * sizeof(float));
    });
}

__attribute__((noinline)) void write_main_row(
    uint8_t *base, unsigned pe, uint64_t start, const MainCache &cache, const uint16_t *values, unsigned row
) {
    const uint64_t pos = start / 2 + row;
    const uint64_t slot = 128ull * reinterpret_cast<uint32_t *>(base + layout::PAGES)[pos / 128] + pos % 128;
    if (slot >= cache.slots) __builtin_trap();
    auto *record = reinterpret_cast<uint8_t *>(cache.pool + 320 * slot);
    auto *scales = reinterpret_cast<uint16_t *>(record + 256);
    constexpr unsigned GroupWidth = 16;
    const unsigned begin = pe * ColsPerPe / GroupWidth;
    for (unsigned group = 0; group < ShardK / GroupWidth; ++group) {
        const unsigned index = begin + group;
        scales[index] = index_cache_tile::encode_main_group(values + group * GroupWidth, record + 8 * index);
    }
    const uint16_t *tail = values + ShardK;
    if (pe == Pes - 1) {
        auto *rotated = reinterpret_cast<uint16_t *>(base + layout::ROTATED);
        const auto *rotation = reinterpret_cast<float *>(base + layout::ROTATION) + ShardK * row;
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
    uint8_t *base, const peer::Group &lane, unsigned rank, unsigned pe, uint64_t carry, bool odd_start, bool main_cache,
    uint64_t start, unsigned batch, bool final_batch
) {
    const unsigned col = pe * ColsPerPe;
    auto *pairs = reinterpret_cast<float *>(base + layout::PAIRS) + col;
    auto *left = odd_start && rank == 0 ? reinterpret_cast<float *>(base + carry) + col : pairs;
    auto *right = pairs + 2 * Channels;
    Shard<BF> first, second;
    pool_pair(left, left + Channels, right, right + Channels, first);
    pool_pair(left + ShardK, left + Channels + ShardK, right + ShardK, right + Channels + ShardK, second);
    auto *local = reinterpret_cast<BF *>(base + layout::NORMALIZED) + col;
    normalize_and_store(first, second, reinterpret_cast<float *>(base + layout::GAMMA) + col, local);
    if (final_batch) lane.publish(local, ColsPerPe * sizeof(BF));
    if (main_cache)
        write_main_row(
            base, pe, start, *reinterpret_cast<MainCache *>(base + layout::MAIN),
            reinterpret_cast<const uint16_t *>(local), batch * PooledRows + rank
        );
}
}  // namespace
void compress_batch(int64_t *args) {
    const auto &arena = *reinterpret_cast<const Tensor *>(args[0]);
    auto *base = reinterpret_cast<uint8_t *>(arena.buffer.addr) + arena.start_offset;
    const auto &table = *reinterpret_cast<const Tensor *>(args[1]);
    auto *endpoints = reinterpret_cast<const peer::Endpoint *>(table.buffer.addr + table.start_offset);
    const unsigned rank = args[4], device = args[5], phase = args[6], pe = get_pe_id(), batch = args[9];
    const uint64_t start = args[7];
    const bool main_cache = args[8], final_batch = args[10], odd = start & 1;
    auto barrier = wse::init_group(args, pe);
    auto lane = peer::mixed_group(base, layout::ARENA, rank, 80, endpoints, device, &barrier);
    const auto observations = phase == 3 ? layout::LATENT_OBS : phase == 2 ? layout::PROJECTION_OBS : layout::OBS;
    lane.observations = reinterpret_cast<peer::RouteObservation *>(base + observations) + pe * ComputeCores;
    auto *k = reinterpret_cast<float *>(base + layout::K), *g = reinterpret_cast<float *>(base + layout::G);
    if (phase == 0) {
        operator_linx::invoke(args, [&] {
            project_shard(
                reinterpret_cast<BF *>(base + (batch ? layout::FOLLOWING : layout::X)),
                reinterpret_cast<BF *>(base + layout::WK) + 128 * pe,
                reinterpret_cast<BF *>(base + layout::WG) + 128 * pe, k + 128 * pe, g + 128 * pe
            );
        });
        barrier.sync();
        auto published = peer::publish_rows_for_receivers(lane, k, 8, 2048, 2048, pe, 0, 4, 128);
        published += peer::publish_rows_for_receivers(lane, g, 8, 2048, 2048, pe, 32, 4, 128);
        auto *statistics = reinterpret_cast<uint64_t *>(base + layout::PUBLISH_STATS) + pe * 2;
        statistics[0] += published;
        ++statistics[1];
    } else if (phase == 1) {
        allreduce::sum_inplace<2 * Rows, ColsPerPe, Channels, ComputeCores>(
            lane, {k + pe * ColsPerPe}, allreduce::Phase::Reduce
        );
    } else if (phase == 2) {
        gather_projection(lane, pe, odd, final_batch);
        if (rank < 4)
            operator_linx::invoke(args, [&] {
                pool_and_normalize(
                    base, lane, rank, pe, batch ? layout::NEXT_CARRY : layout::CARRY, odd, main_cache, start, batch,
                    final_batch
                );
            });
    } else if (phase == 3) {
        exchange::gather_segments(lane, pe, rank < Channels / ShardK ? PooledRows : 0, [=](unsigned row) {
            constexpr unsigned bytes = ShardK * sizeof(BF);
            const unsigned from = layout::NORMALIZED + rank * bytes;
            const unsigned to = layout::LATENT + row * bytes;
            return exchange::Segment{row, from, to, bytes};
        });
    }
}

extern "C" void c2_compress(int64_t *args) { compress_batch(args); }
extern "C" void kernel_entry(int64_t *args) { c2_compress(args); }
