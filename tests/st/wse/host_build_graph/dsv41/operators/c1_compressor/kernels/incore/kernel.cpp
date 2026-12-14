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
#include "../../../../common/linx_core_context.h"
#include "../../../../common/c1_latent_norm.h"
#include "../../../../common/index_cache_tile.h"
#include "../../../../common/peer.h"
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
    TLOAD(lhs, input);
    project_next(lhs, weight, output);
}

using SumTile = VecTileM32<float, ChunkCols, 1>;
using SumMemory = global_tensor<float, RowMajor<ChunkCols, 1>>;
// Static expansion keeps the running sum in a tile and preserves rank order.
template <unsigned Peer>
__attribute__((always_inline)) inline void sum_chunk(const peer::Group &lane, float *local, SumTile &previous) {
    auto *remote = reinterpret_cast<float *>(lane.peer_address(Peer, reinterpret_cast<uint64_t>(local), 128));
    SumTile value, sum;
    SumMemory source(remote);
    TLOAD(value, source);
    TADD(sum, previous, value);
    if constexpr (Peer + 1 < ComputeCores) sum_chunk<Peer + 1>(lane, local, sum);
    else {
        SumMemory dest(local);
        TSTORE(dest, sum);
        lane.publish(local, 128);
    }
}

void reduce_to_row_owners(const peer::Group &lane, unsigned pe, float *slice, bool gather) {
    constexpr unsigned ChunksPerRow = ColsPerPe / ChunkCols;
    static_assert(ColsPerPe % ChunkCols == 0 && Rows * ChunksPerRow <= ComputeCores);
    const unsigned rank = lane.rank();
    if (lane.size() != ComputeCores || rank >= ComputeCores) __builtin_trap();

    // Each lane waits for its own projection columns, then reduces disjoint N32
    // chunks in logical rank order. Rotate the chunk owners across lanes.
    const unsigned rotation = pe * (ComputeCores / Pes);
    const unsigned chunk = (rank + ComputeCores - rotation) % ComputeCores;
    if (!gather && chunk < Rows * ChunksPerRow) {
        auto *local = slice + chunk / ChunksPerRow * Channels + chunk % ChunksPerRow * ChunkCols;
        auto *remote = reinterpret_cast<float *>(lane.peer_address(0, reinterpret_cast<uint64_t>(local), 128));
        SumTile first;
        SumMemory source(remote);
        TLOAD(first, source);
        sum_chunk<1>(lane, local, first);
    }
    if (!gather && lane.has_barrier()) lane.sync();

    // Only rank r needs the completed row r. A copy overwrites a local slot
    // only when that slot is not the source of the reduced chunk.
    if (gather && rank < Rows) {
        for (unsigned col = 0; col < ChunksPerRow; ++col) {
            const unsigned owner = (rank * ChunksPerRow + col + rotation) % ComputeCores;
            if (owner == rank) continue;
            auto *local = slice + rank * Channels + col * ChunkCols;
            auto *remote = reinterpret_cast<float *>(lane.peer_address(owner, reinterpret_cast<uint64_t>(local), 128));
            SumTile sum;
            SumMemory source(remote), dest(local);
            TLOAD(sum, source);
            TSTORE(dest, sum);
        }
    }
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
    Scalar local, first, second, third, fourth, sum01, sum012, sum, mean, stabilized, root, inverse;
    // The reduction retains the source pitch in its one-valid-column result.
    TROWSUM(reduced, squared);
    TROWEXPAND(local, reduced);

    // Four PEs exchange only their N128 sums and fold them in column order.
    static_assert(Pes == 4);
    GMOV(first, 0, local);
    GMOV(second, 1, local);
    GMOV(third, 2, local);
    GMOV(fourth, 3, local);
    TADD(sum01, first, second);
    TADD(sum012, sum01, third);
    TADD(sum, sum012, fourth);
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
template <unsigned Rows, unsigned QueryShards, unsigned QueryRowBytes, unsigned ComputeCores>
inline void gather_published_q(const peer::Group &lane, unsigned pe, const uint8_t *local_source, uint8_t *output) {
    constexpr unsigned Pes = 4, RowsPerPe = Rows / Pes;
    static_assert(Rows % Pes == 0);
    if (pe >= Pes || lane.size() != ComputeCores) __builtin_trap();
    using QueryTile = pto::VecTileM32<uint8_t, QueryRowBytes, 1>;
    using QueryMemory = pto::global_tensor<uint8_t, pto::RowMajor<QueryRowBytes, 1>>;
    const unsigned first_row = pe * RowsPerPe;
    for (unsigned peer = 0; peer < ComputeCores; ++peer) {
        const auto *source = local_source;
        for (unsigned shard = peer; shard < QueryShards; shard += ComputeCores, source += Rows * QueryRowBytes) {
            for (unsigned row = first_row; row < first_row + RowsPerPe; ++row) {
                QueryTile values;
                QueryMemory from(
                    reinterpret_cast<uint8_t *>(
                        lane.peer_address(peer, reinterpret_cast<uint64_t>(source + row * QueryRowBytes), QueryRowBytes)
                    )
                );
                QueryMemory to(output + (row * QueryShards + shard) * QueryRowBytes);
                pto::TLOAD(values, from);
                pto::TSTORE(to, values);
            }
        }
    }
}

template <unsigned Rows, unsigned QueryShards, unsigned QueryRowBytes, unsigned ComputeCores, unsigned LatentRowBytes>
inline void gather_index_q_c1(
    const peer::Group &lane, unsigned pe, const uint8_t *q_source, uint8_t *q_gather, uint8_t *latent_out
) {
    constexpr unsigned Pes = 4, LatentBytesPerPe = LatentRowBytes / Pes;
    static_assert(LatentRowBytes % Pes == 0 && LatentBytesPerPe % 32 == 0);
    const unsigned rank = lane.rank();
    if (lane.size() != ComputeCores || rank >= ComputeCores || pe >= Pes) __builtin_trap();
    gather_published_q<Rows, QueryShards, QueryRowBytes, ComputeCores>(lane, pe, q_source, q_gather);
    using LatentTile = pto::VecTileM32<uint8_t, 32, LatentBytesPerPe / 32>;
    using LatentMemory = pto::global_tensor<uint8_t, pto::RowMajor<32, LatentBytesPerPe / 32>>;
    auto *latent = latent_out + pe * LatentBytesPerPe;
    for (unsigned row = 0; row < Rows; ++row) {
        if (row == rank) continue;
        auto *dest = latent + row * LatentRowBytes;
        auto *source =
            reinterpret_cast<uint8_t *>(lane.peer_address(row, reinterpret_cast<uint64_t>(dest), LatentBytesPerPe));
        LatentTile values;
        LatentMemory from(source), to(dest);
        pto::TLOAD(values, from);
        pto::TSTORE(to, values);
    }
}

}  // namespace
}  // namespace dsv41::compressor_wkv
using namespace dsv41::compressor_wkv;
extern "C" void compress_wkv_c1_k64(int64_t *args) {
    const auto &arena = *reinterpret_cast<const Tensor *>(args[0]);
    auto *base = reinterpret_cast<uint8_t *>(arena.buffer.addr) + arena.start_offset;
    const auto &table = *reinterpret_cast<const Tensor *>(args[1]);
    auto *endpoints = reinterpret_cast<const peer::Endpoint *>(table.buffer.addr + table.start_offset);
    const unsigned rank = args[4], device = args[5], phase = args[6], pe = get_pe_id();
    const bool collect = args[7], main_cache = args[8];
    const uint64_t start = args[9];
    auto barrier = wse::init_group(args, pe);
    auto lane = peer::mixed_group(base, layout::ARENA, rank, 80, endpoints, device, &barrier);
    lane.observations = reinterpret_cast<peer::RouteObservation *>(base + layout::OBS) + pe * 80;
    auto *partial = reinterpret_cast<float *>(base + layout::PARTIAL);
    if (phase == 0) {
        project_shard(
            reinterpret_cast<BF16 *>(base + layout::X), reinterpret_cast<BF16 *>(base + layout::W) + 128 * pe,
            partial + 128 * pe
        );
        barrier.sync();
        peer::publish_rows(lane, partial, 8, 2048, 2048, pe);
    } else if (phase == 1) {
        reduce_to_row_owners(lane, pe, partial + 128 * pe, false);
    } else if (phase == 2) {
        reduce_to_row_owners(lane, pe, partial + 128 * pe, true);
        if (rank < 8 && (collect || main_cache))
            operator_linx::invoke(args, [&] {
                if (main_cache)
                    write_main_row(base, wse::init_block_group(args), pe, rank, partial + rank * 512, start);
                else
                    rmsnorm_shard(
                        partial + rank * 512 + pe * 128, reinterpret_cast<float *>(base + layout::GAMMA) + pe * 128,
                        reinterpret_cast<BF16 *>(base + layout::LATENT) + rank * 512 + pe * 128
                    );
            });
        if (collect) {
            lane.publish_striped(base + layout::Q_SOURCE, 272, pe);
            if (rank < 8) lane.publish(base + layout::LATENT + rank * 1024 + pe * 256, 256);
        }
    } else if (phase == 3 && collect) {
        gather_index_q_c1<8, 128, 17, 80, 1024>(
            lane, pe, base + layout::Q_SOURCE, base + layout::Q_GATHER, base + layout::LATENT
        );
    }
}

extern "C" void gather_index_q_c1(int64_t *args) { compress_wkv_c1_k64(args); }
extern "C" void kernel_entry(int64_t *args) {
    if (args[6] == 3) gather_index_q_c1(args);
    else compress_wkv_c1_k64(args);
}
