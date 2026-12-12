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
#include "../../../common/linx_core_context.h"
#include "../../../common/allreduce/row_owners.h"
#include "../../../common/exchange/c1_compressor.h"
#include "../orchestration/layout.h"
#include "../../../common/c1_latent_norm.h"
#include "../../../common/index_cache_tile.h"
#include "index_projection.h"

namespace dsv41::compressor_wkv {
namespace {
using namespace pto;
using BF16 = __bf16;
constexpr unsigned Pes = 4;
constexpr unsigned ColsPerPe = Channels / Pes;
constexpr unsigned CubeCols = 16;
constexpr unsigned ChunkCols = 32;
using SumTile = VecTileM32<float, ChunkCols, 1>;
using SumMemory = global_tensor<float, RowMajor<ChunkCols, 1>>;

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
    uint8_t *base, unsigned pe, const MainCache &cache, float *gamma, const wse::BlockGroup &block, unsigned row,
    float *projection
) {
    static_assert(Channels == c1_latent::Width);
    auto *normalized = reinterpret_cast<BF16 *>(base + cache.rows);
    block.sync();
    if (pe == 0) c1_latent::normalize_row(projection, gamma, normalized);
    block.sync();

    const uint64_t pos = cache.start + row;
    const uint64_t slot = 128ull * reinterpret_cast<uint32_t *>(base + cache.pages)[pos / 128] + pos % 128;
    if (slot >= cache.slots) __builtin_trap();
    auto *record = reinterpret_cast<uint8_t *>(cache.pool + 320 * slot);
    const auto *values = reinterpret_cast<const uint16_t *>(normalized) + ColsPerPe * pe;
    constexpr unsigned GroupWidth = 16;
    constexpr unsigned GroupsPerPe = ColsPerPe / GroupWidth;
    constexpr unsigned RopeGroups = 64 / GroupWidth;
    const unsigned first = GroupsPerPe * pe;
    const unsigned plain = pe == Pes - 1 ? GroupsPerPe - RopeGroups : GroupsPerPe;
    encode_main_groups(values, record, first, plain);
    if (pe == Pes - 1) {
        auto *rotated = reinterpret_cast<uint16_t *>(base + cache.rotated);
        const auto *rotation = reinterpret_cast<float *>(base + cache.rotation) + 64 * row;
        for (unsigned column = 0; column < 64; column += 32)
            index_cache_tile::rotate(values + GroupWidth * plain + column, rotated + column, rotation + column);
        encode_main_groups(rotated, record, first + plain, RopeGroups);
    }
}

}  // namespace
}  // namespace dsv41::compressor_wkv

using namespace dsv41::compressor_wkv;

namespace {
uint8_t *tensor_data(int64_t descriptor) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(descriptor);
    return reinterpret_cast<uint8_t *>(tensor.buffer.addr) + tensor.start_offset;
}
}  // namespace
extern "C" void compress_wkv_c1_k64(int64_t *args) {
    auto *base = tensor_data(args[0]);
    const unsigned rank = args[2], phase = args[3], pe = get_pe_id();
    auto lane =
        phase == 0 ?
            peer::published_group(base, tensor_data(args[1]), layout::Extent, layout::Extent, rank, ComputeCores) :
            peer::Group{base, tensor_data(args[1]), layout::Extent, layout::Extent, rank, ComputeCores};
    auto *x = reinterpret_cast<BF16 *>(base + layout::X);
    auto *weight = reinterpret_cast<BF16 *>(base + layout::Weight);
    auto *partial = reinterpret_cast<float *>(base + layout::Partial);
    const unsigned first_col = ColsPerPe * pe;
    if (phase == 0) {
        project_shard(x, weight + first_col, partial + first_col);
        peer::publish_rows(lane, partial, Rows, Channels * 4, Channels * 4, pe);
        if (args[4]) lane.publish_striped(base + layout::QuerySource, layout::QuerySourceBytes, pe);
        return;
    }
    if (phase == 1) {
        collective::reduce_to_row_owners<Rows, Channels, ComputeCores>(
            lane, pe, partial + first_col, allreduce::Phase::Reduce
        );
        return;
    }
    collective::reduce_to_row_owners<Rows, Channels, ComputeCores>(
        lane, pe, partial + first_col, allreduce::Phase::Gather
    );
    if (rank >= Rows) return;
    const auto &cache = *reinterpret_cast<const MainCache *>(base + layout::MainDescriptor);
    if (cache.pool) {
        write_main_row(
            base, pe, cache, reinterpret_cast<float *>(base + layout::Gamma), wse::init_block_group(args), rank,
            partial + rank * Channels
        );
    } else if (args[4]) {
        const unsigned offset = rank * Channels + first_col;
        rmsnorm_shard(
            partial + offset, reinterpret_cast<float *>(base + layout::Gamma) + first_col,
            reinterpret_cast<BF16 *>(base + layout::LatentOut) + offset
        );
        lane.publish(base + layout::LatentOut + 2 * offset, ColsPerPe * 2);
    }
}
extern "C" void gather_index_q_c1(int64_t *args) {
    auto *base = tensor_data(args[0]);
    const unsigned rank = args[2], pe = get_pe_id();
    auto lane = peer::Group{base, tensor_data(args[1]), layout::Extent, layout::Extent, rank, ComputeCores};
    collective::gather_index_q_c1<Rows, QueryShards, QueryRowBytes, ComputeCores, LatentRowBytes>(
        lane, pe, base + layout::QuerySource, base + layout::QueryGather, base + layout::LatentOut
    );
}
extern "C" void kernel_entry(int64_t *args) {
    operator_linx::invoke(args, [&] {
        if (args[3] == 3) gather_index_q_c1(args);
        else compress_wkv_c1_k64(args);
    });
}
