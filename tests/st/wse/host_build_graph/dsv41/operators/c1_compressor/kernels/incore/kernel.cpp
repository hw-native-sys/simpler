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
#include "../../../../common/shared_relay.h"
#include "tensor.h"
#include "intrinsic.h"
#include "../../../../common/linx_core_context.h"
#include "../../../../common/c1_latent_norm.h"
#include "../../../../common/index_cache_tile.h"
#include "../../../../common/allreduce/inplace.h"
#include "../../../../common/exchange/segments.cpp"
#include "../orchestration/layout.h"
namespace dsv41::compressor_wkv {
namespace {
using namespace pto;
using BF16 = __bf16;
constexpr unsigned Pes = 4, Rows = 8, Channels = 512, ShardK = 64, ComputeCores = 80;
constexpr unsigned ColsPerPe = Channels / Pes, CubeCols = 16, ChunkCols = 32;
using ProjectionInput = CubeTileM32<BF16, Rows, ShardK>;

// Static expansion keeps the LHS descriptor live across the eight Cube blocks.
template <unsigned Column = 0>
__attribute__((always_inline)) inline void project_next(ProjectionInput &lhs, BF16 *weight, float *output) {
    CubeTileN8<BF16, ShardK, CubeCols> rhs;
    CubeAccumulatorM32<float, Rows, CubeCols> result;
    global_tensor<BF16, RowMajor<ShardK, Channels>> packed(weight + Column);
    global_tensor<float, RowMajor<Rows, Channels>> dest(output + Column);
    TLOAD(rhs, packed);
    TMATMUL(result, lhs, rhs);
    TSTORE(dest, result);
    if constexpr (Column + CubeCols < ColsPerPe) project_next<Column + CubeCols>(lhs, weight, output);
}

__attribute__((noinline)) void project_shard(BF16 *x, BF16 *weight, float *output) {
    ProjectionInput lhs;
    global_tensor<BF16, RowMajor<Rows, ShardK>> input(x);
    // One SRAM read for all four column owners. Keep the M8 local matmul layout.
    SharedTile<SharedMatrixLeft<BF16, Rows, ShardK>> shared;
    TLOAD<1>(shared, input);
    TMOV(lhs, shared);
    project_next(lhs, weight, output);
}

constexpr unsigned ChunksPerPe = ColsPerPe / ChunkCols;
constexpr unsigned rotation(unsigned pe) { return pe * (ComputeCores / Pes); }

void gather_projection(const peer::Group &lane, unsigned pe) {
    const unsigned row = lane.rank();
    exchange::gather_segments(lane, pe, row < Rows ? ChunksPerPe * Pes : 0, [=](unsigned index) {
        const unsigned chunk = index / Pes;
        const unsigned owner = (row * ChunksPerPe + chunk + rotation(pe)) % ComputeCores;
        const unsigned col = pe * ColsPerPe + chunk * ChunkCols;
        const unsigned offset = layout::PARTIAL + (row * Channels + col) * sizeof(float);
        return exchange::Segment{owner, offset, offset, owner == row ? 0u : 128u};
    });
}

template <class T>
using NormTile = VecTileM16<T, 1, ColsPerPe>;
template <class T>
using NormMemory = global_tensor<T, RowMajor<1, ColsPerPe>>;
using NormReduction = VecTileM16<float, 1, ColsPerPe, 1, 1>;
using Scalar = VecTileM16<float, 1, 1>;

void rmsnorm_shard(float *input, float *gamma, BF16 *output) {
    NormMemory<float> source(input), scale(gamma);
    NormMemory<BF16> dest(output);
    NormTile<float> raw, values, squared, weights, scaled, weighted;
    NormTile<BF16> rounded, result;
    TLOAD(raw, source);
    TCVT<LINX_RNE>(rounded, raw);
    TCVT(values, rounded);
    TMUL(squared, values, values);

    NormReduction reduced;
    Scalar local, sum, mean, stabilized, root, inverse;
    // The reduction retains the source pitch in its one-valid-column result.
    TROWSUM(reduced, squared);
    TROWEXPAND(local, reduced);

    // Four PEs exchange only their N128 sums and fold them in column order.
    static_assert(Pes == 4);
    dsv41::sum_core4_ordered(sum, local);
    TMULS(mean, sum, 1.f / Channels);
    TADDS(stabilized, mean, 1e-6f);
    TSQRT(root, stabilized);
    TRECIP(inverse, root);

    TLOAD(weights, scale);
    TROWEXPANDMUL(scaled, values, inverse);
    TMUL(weighted, scaled, weights);
    TCVT<LINX_RNE>(result, weighted);
    TSTORE(dest, result);
}

void encode_main_groups(const uint16_t *values, uint8_t *record, unsigned first, unsigned count) {
    auto *scales = reinterpret_cast<uint16_t *>(record + 256);
    for (unsigned group = 0; group < count; ++group) {
        const unsigned index = first + group;
        scales[index] = index_cache_tile::encode_main_group(values + 16 * group, record + 8 * index);
    }
}

__attribute__((noinline)) void write_main_row(
    uint8_t *base, const wse::BlockGroup &block, unsigned pe, unsigned row, float *projection, uint64_t start
) {
    auto *cache = reinterpret_cast<uint64_t *>(base + layout::MAIN);
    auto *normalized = reinterpret_cast<BF16 *>(base + layout::NORMALIZED);
    block.sync();
    if (pe == 0) c1_latent::normalize_row(projection, reinterpret_cast<float *>(base + layout::GAMMA), normalized);
    block.sync();
    const uint64_t pos = start + row;
    const uint64_t slot = 128ull * reinterpret_cast<uint32_t *>(base + layout::PAGES)[pos / 128] + pos % 128;
    if (slot >= cache[1]) __builtin_trap();
    auto *record = reinterpret_cast<uint8_t *>(cache[0] + 320 * slot);
    const auto *values = reinterpret_cast<const uint16_t *>(normalized) + ColsPerPe * pe;
    constexpr unsigned GroupsPerPe = ColsPerPe / 16, RopeGroups = 64 / 16;
    const unsigned first = GroupsPerPe * pe, plain = pe == Pes - 1 ? GroupsPerPe - RopeGroups : GroupsPerPe;
    encode_main_groups(values, record, first, plain);
    if (pe == Pes - 1) {
        auto *rotated = reinterpret_cast<uint16_t *>(base + layout::ROTATED);
        const auto *rotation = reinterpret_cast<float *>(base + layout::ROTATION) + 64 * row;
        for (unsigned column = 0; column < 64; column += 32)
            index_cache_tile::rotate(values + 16 * plain + column, rotated + column, rotation + column);
        encode_main_groups(rotated, record, first + plain, RopeGroups);
    }
}

constexpr unsigned QueryShards = 128, QueryRowBytes = 17, LatentRowBytes = Channels * sizeof(BF16);

void gather_index_q_c1(peer::Group lane, unsigned pe) {
    lane.observations = reinterpret_cast<peer::RouteObservation *>(lane.local + layout::Q_OBS) + pe * ComputeCores;
    exchange::gather_segments(lane, pe, Rows * QueryShards, [](unsigned index) {
        const unsigned shard = index / Rows, row = index % Rows;
        const unsigned from = layout::Q_SOURCE + (shard / ComputeCores * Rows + row) * QueryRowBytes;
        const unsigned to = layout::Q_GATHER + (row * QueryShards + shard) * QueryRowBytes;
        return exchange::Segment{shard % ComputeCores, from, to, QueryRowBytes};
    });
    lane.observations = reinterpret_cast<peer::RouteObservation *>(lane.local + layout::LATENT_OBS) + pe * ComputeCores;
    exchange::gather_segments(lane, pe, Rows * Pes, [&](unsigned index) {
        const unsigned row = index / Pes;
        const unsigned offset = layout::LATENT + index * (LatentRowBytes / Pes);
        return exchange::Segment{row, offset, offset, row == lane.rank() ? 0u : LatentRowBytes / Pes};
    });
}
}  // namespace
}  // namespace dsv41::compressor_wkv
using namespace dsv41::compressor_wkv;
extern "C" void compress_wkv_c1_k64(int64_t *args) {
    const auto &arena = *reinterpret_cast<const Tensor *>(args[0]);
    auto *constants = reinterpret_cast<uint8_t *>(arena.buffer.addr) + arena.start_offset;
    auto *base = constants + args[10] * layout::ARENA;
    const auto &table = *reinterpret_cast<const Tensor *>(args[1]);
    auto *endpoints = reinterpret_cast<const peer::Endpoint *>(table.buffer.addr + table.start_offset);
    const unsigned rank = args[4], device = args[5], phase = args[6], pe = get_pe_id();
    const bool collect = args[7], main_cache = args[8];
    const uint64_t start = args[9];
    auto barrier = wse::init_group(args, pe);
    auto lane = peer::mixed_group(base, layout::ARENA, rank, 80, endpoints, device, &barrier);
    const auto observations = phase == 2 ? layout::PROJECTION_OBS : layout::OBS;
    lane.observations = reinterpret_cast<peer::RouteObservation *>(base + observations) + pe * ComputeCores;
    auto *partial = reinterpret_cast<float *>(base + layout::PARTIAL);
    if (phase == 0) {
        operator_linx::invoke(args, [&] {
            project_shard(
                reinterpret_cast<BF16 *>(base + layout::X), reinterpret_cast<BF16 *>(constants + layout::W) + 128 * pe,
                partial + 128 * pe
            );
        });
        barrier.sync();
        auto *published = reinterpret_cast<uint64_t *>(base + layout::PUBLISH_STATS);
        published[pe] =
            peer::publish_rows_for_receivers(lane, partial, Rows, 2048, 2048, pe, rotation(pe), ChunksPerPe, 128);
    } else if (phase == 1) {
        allreduce::sum_inplace<Rows, ColsPerPe, Channels, ComputeCores>(
            lane, {partial + pe * ColsPerPe}, allreduce::Phase::Reduce, rotation(pe)
        );
    } else if (phase == 2) {
        gather_projection(lane, pe);
        if (rank < 8 && (collect || main_cache))
            operator_linx::invoke(args, [&] {
                if (main_cache)
                    write_main_row(base, wse::init_block_group(args), pe, rank, partial + rank * 512, start);
                else
                    rmsnorm_shard(
                        partial + rank * 512 + pe * 128,
                        reinterpret_cast<float *>(constants + layout::GAMMA) + pe * 128,
                        reinterpret_cast<BF16 *>(base + layout::LATENT) + rank * 512 + pe * 128
                    );
            });
        if (collect) {
            const unsigned shards = 1 + (rank + ComputeCores < QueryShards);
            lane.publish_striped(base + layout::Q_SOURCE, shards * Rows * QueryRowBytes, pe);
            if (rank < 8) lane.publish(base + layout::LATENT + rank * 1024 + pe * 256, 256);
        }
    } else if (phase == 3 && collect) {
        gather_index_q_c1(lane, pe);
    }
}

extern "C" void gather_index_q_c1(int64_t *args) { compress_wkv_c1_k64(args); }
extern "C" void kernel_entry(int64_t *args) {
    if (args[6] == 3) gather_index_q_c1(args);
    else compress_wkv_c1_k64(args);
}
