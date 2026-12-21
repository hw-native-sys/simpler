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
#include "../../../../common/exchange/indexed_rows.h"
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

using c1_compressor::Layout;
using c1_compressor::Missing;
using c1_compressor::Mode;

__attribute__((noinline)) void write_main_row(
    uint8_t *base, const Layout &layout, const wse::BlockGroup &block, unsigned pe, unsigned batch, float *projection,
    uint64_t home
) {
    auto *normalized = reinterpret_cast<BF16 *>(base + layout.result[batch]);
    // The cache projection uses the original ordered 32x16 reduction, with a single row writer.
    block.sync();
    if (!pe) {
        c1_latent::normalize_row(projection, reinterpret_cast<float *>(base + layout.gamma), normalized);
        pipe_sync();
    }
    block.sync();
    auto *record = reinterpret_cast<uint8_t *>(home + 320ull * layout.slots[batch]);
    const auto *values = reinterpret_cast<const uint16_t *>(normalized) + ColsPerPe * pe;
    constexpr unsigned GroupsPerPe = ColsPerPe / 16, RopeGroups = 64 / 16;
    const unsigned first = GroupsPerPe * pe, plain = pe == Pes - 1 ? GroupsPerPe - RopeGroups : GroupsPerPe;
    encode_main_groups(values, record, first, plain);
    if (pe == Pes - 1) {
        auto *rotated = reinterpret_cast<uint16_t *>(base + layout.rotated);
        const auto *rotation = reinterpret_cast<float *>(base + layout.rotation) + 64 * batch;
        for (unsigned column = 0; column < 64; column += 32)
            index_cache_tile::rotate(values + 16 * plain + column, rotated + column, rotation + column);
        encode_main_groups(rotated, record, first + plain, RopeGroups);
    }
}

__attribute__((noinline)) void
reduce_row(uint8_t *partial, const peer::Endpoint *table, unsigned row, unsigned rank, unsigned pe) {
    uint64_t sources[ComputeCores];
    for (unsigned r = 0; r < ComputeCores; ++r)
        sources[r] = reinterpret_cast<uint64_t>(exchange::range(table[r], 0, 16384));
    const peer::Group lane{partial, 16384, rank, ComputeCores, sources};
    auto *first = reinterpret_cast<float *>(partial) + row * Channels + pe * ColsPerPe;
    // Each N32 stays on its final row owner. Source rank order is independent of that owner.
    for (unsigned chunk = 0; chunk < ColsPerPe; chunk += ChunkCols)
        allreduce::sum_inplace<1, ChunkCols, Channels, ComputeCores>(
            lane, {first + chunk}, allreduce::Phase::Reduce, rank
        );
}

uint8_t *data(const Tensor &tensor) {
    return reinterpret_cast<uint8_t *>(tensor.buffer.addr) +
           tensor.start_offset * (tensor.dtype == DataType::BFLOAT16 ? 2 : 1);
}

void compress(int64_t *args) {
    auto *base = data(*reinterpret_cast<const Tensor *>(args[0]));
    const auto &layout = *reinterpret_cast<const Layout *>(base);
    const unsigned rank = args[2], device = args[3], pe = get_pe_id(), batches = args[6];
    const auto mode = static_cast<Mode>(args[5]);
    const auto row = layout.row;
    if (rank >= ComputeCores || (row != Missing && row >= Rows) ||
        (mode == Mode::Cache && row != Missing) != bool(args[8] && args[9]))
        __builtin_trap();
    const auto block = wse::init_block_group(args);
    const auto group = wse::init_group(args, args[4]);
    for (unsigned b = 0; b < batches; ++b) {
        auto *partial = base + layout.partial[b];
        auto *x = b ? reinterpret_cast<uint8_t *>(args[7]) : data(*reinterpret_cast<const Tensor *>(args[1]));
        if (layout.gathers & (1u << b)) {
            exchange::gather_input(pe, *reinterpret_cast<const peer::Endpoint *>(x), base + layout.scratch, 1024);
            pipe_sync();
            block.sync();
            x = base + layout.scratch;
        }
        project_shard(
            reinterpret_cast<BF16 *>(x), reinterpret_cast<BF16 *>(base + sizeof(Layout)) + ColsPerPe * pe,
            reinterpret_cast<float *>(partial) + ColsPerPe * pe
        );
        pipe_sync();
        group.sync();
        if (row != Missing) {
            const auto *table = reinterpret_cast<const peer::Endpoint *>(base + layout.table[b]);
            if (table[rank].sram != reinterpret_cast<uint64_t>(partial) || table[rank].device_id != device ||
                table[rank].core_id != unsigned(get_core_id(args)))
                __builtin_trap();
            reduce_row(partial, table, row, rank, pe);
            pipe_sync();
            auto *value = reinterpret_cast<float *>(partial) + row * Channels;
            if (mode == Mode::Collect)
                rmsnorm_shard(
                    value + pe * ColsPerPe, reinterpret_cast<float *>(base + layout.gamma) + pe * ColsPerPe,
                    reinterpret_cast<BF16 *>(base + layout.result[b]) + row * Channels + pe * ColsPerPe
                );
            else if (mode == Mode::Cache) write_main_row(base, layout, block, pe, b, value, args[9]);
        }
        pipe_sync();
        group.sync();
        if (mode == Mode::Project) continue;
        const auto *peers = reinterpret_cast<const peer::Endpoint *>(base + layout.peers[b]);
        if (mode == Mode::Collect) {
            auto *output = base + layout.result[b];
            for (unsigned t = pe; t < Rows; t += Pes) {
                if (t == row) continue;
                exchange::read_indexed_row(peers[t - unsigned(t > row)], 0, 1024, 1, output + 1024 * t);
            }
        } else if (row != Missing) {
            auto *out = reinterpret_cast<uint8_t *>(args[8]);
            if (b) {
                if (peers[8].device_id != device || peers[8].core_id != unsigned(get_core_id(args))) __builtin_trap();
                out = exchange::range(peers[8], 0, 1024);
            }
            // Each K operand is a packed column of eight N64 subrows, including the local row.
            for (unsigned t = pe; t < Rows; t += Pes)
                exchange::read_indexed_row(peers[t], row, 128, 1, out + 128 * t);
        }
        pipe_sync();
        group.sync();
    }
}
}  // namespace
}  // namespace dsv41::compressor_wkv

extern "C" void compress_wkv_c1_k64(int64_t *args) {
    operator_linx::invoke(args, [&] {
        dsv41::compressor_wkv::compress(args);
    });
}

extern "C" void kernel_entry(int64_t *args) { compress_wkv_c1_k64(args); }
