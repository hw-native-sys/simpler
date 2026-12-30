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
#include "../../../../kernels/incore/kernel.h"
#include "tensor.h"
#include "intrinsic.h"

#include <pto/pto-inst.hpp>

namespace dsv41::c1_latent {
inline constexpr unsigned Width = 512;

inline void normalize_row(const float *source, const float *weights, __bf16 *destination) {
    using namespace pto;
    using Values = VecTileM32<float, 32, 16>;
    using Rounded = VecTileM32<__bf16, 32, 16>;
    using ColumnSums = VecTileM32<float, 32, 16, 1, 16>;
    using Scalar = VecTileM32<float, 32, 16, 1, 1>;
    global_tensor<float, RowMajor<32, 16>> input(const_cast<float *>(source));
    global_tensor<float, RowMajor<32, 16>> weights_mem(const_cast<float *>(weights));
    global_tensor<__bf16, RowMajor<32, 16>> output(destination);

    Values raw, values, squares;
    Rounded rounded;
    TLOAD(raw, input);
    TCVT<LINX_RNE>(rounded, raw);
    TCVT(values, rounded);
    TMUL(squares, values, values);

    ColumnSums sums, broadcast, mean, root, inverse;
    Scalar sum;
    TCOLSUM(sums, squares);
    TROWSUM(sum, sums);
    TROWEXPAND(broadcast, sum);
    TMULS(mean, broadcast, 1.f / Width);
    TADDS(mean, mean, 1e-6f);
    TSQRT(root, mean);
    TRECIP(inverse, root);

    Values gamma, unit, weighted;
    TLOAD(gamma, weights_mem);
    TCOLEXPANDMUL(unit, values, inverse);
    TMUL(weighted, unit, gamma);
    TCVT<LINX_RNE>(rounded, weighted);
    TSTORE(output, rounded);
}
}  // namespace dsv41::c1_latent

#include <wse/collective.h>
#include <wse/pipe_sync.h>
#include "../orchestration/layout.h"
#include "../../../indexer_k/kernels/orchestration/layout.h"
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
    uint64_t home, uint8_t *weights, const float *angles
) {
    auto *normalized = reinterpret_cast<BF16 *>(base + layout.result[batch]);
    // The cache projection uses the original ordered 32x16 reduction, with a single row writer.
    block.sync();
    if (!pe) {
        c1_latent::normalize_row(projection, reinterpret_cast<float *>(weights + 65536), normalized);
        pipe_sync();
    }
    block.sync();
    auto *record = reinterpret_cast<uint8_t *>(home);
    const auto *values = reinterpret_cast<const uint16_t *>(normalized) + ColsPerPe * pe;
    constexpr unsigned GroupsPerPe = ColsPerPe / 16, RopeGroups = 64 / 16;
    const unsigned first = GroupsPerPe * pe, plain = pe == Pes - 1 ? GroupsPerPe - RopeGroups : GroupsPerPe;
    encode_main_groups(values, record, first, plain);
    if (pe == Pes - 1) {
        auto *rotated = reinterpret_cast<uint16_t *>(base + layout.rotated);
        const auto *rotation = angles + 64 * batch;
        for (unsigned column = 0; column < 64; column += 32)
            index_cache_tile::rotate(values + 16 * plain + column, rotated + column, rotation + column);
        encode_main_groups(rotated, record, first + plain, RopeGroups);
    }
}

uint8_t *data(const Tensor &tensor) {
    return reinterpret_cast<uint8_t *>(tensor.buffer.addr) +
           tensor.start_offset * (tensor.dtype == DataType::BFLOAT16 ? 2 : 1);
}

void compress(int64_t *args) {
    const auto *params = args + 8;
    auto field = [&](unsigned slot) {
        return data(*reinterpret_cast<const Tensor *>(args[slot]));
    };
    auto *base = data(*reinterpret_cast<const Tensor *>(args[0]));
    if (params[0] == 80) {
        if (!get_pe_id()) {
            const uint64_t dev_core = static_cast<uint64_t>(params[1]);
            const uint32_t local_core = static_cast<uint32_t>(dev_core >> 32);
            const unsigned count = static_cast<unsigned>(params[2]);
            uint32_t first_notify = static_cast<uint32_t>(params[4]);
            if (!dsv41::indexer_k::byte_sender<Tensor>(args, count)) {
                base = dsv41::indexer_k::compressor_span<Tensor>(args, 0, (1u << 3) | (count == 1 ? 1u << 4 : 0), 1024);
                dsv41::indexer_k::compressor_span<Tensor>(
                    args, 1, (count == 1 ? 1u << 5 : 0) | (1u << 6) | (1u << 7), 1024
                );
                // The receive notification immediately precedes the input plan by InputPlanOff bytes.
                const auto *plan = data(*reinterpret_cast<const Tensor *>(args[2]));
                first_notify = static_cast<uint32_t>(params[3] >> 32) + reinterpret_cast<uintptr_t>(plan) -
                               reinterpret_cast<uintptr_t>(base) - c1_compressor::InputPlanOff;
            }
            for (unsigned i = 0; i < count; ++i) {
                const uint64_t w0 = static_cast<uint64_t>(params[3 + 2 * i]);
                const uint64_t w1 = static_cast<uint64_t>(params[4 + 2 * i]);
                wse::CollectiveGroup<2> pair{0u, {{{local_core}, {static_cast<uint32_t>((w1 >> 32) & 0xffu)}}}};
                const wse::AllToAllVSend send{
                    1u, static_cast<uint32_t>(w0), static_cast<uint32_t>(w0 >> 32), static_cast<uint32_t>(w1 >> 40),
                    i ? static_cast<uint32_t>(w1) : first_notify
                };
                wse::alltoallv(args, pair, &send, 1u, {});
            }
        }
        return;
    }
    const auto &layout = *reinterpret_cast<const Layout *>(base);
    const unsigned rank = params[0], pe = get_pe_id(), batches = params[4];
    const auto mode = static_cast<Mode>(params[3]);
    const auto row = layout.row;
    const bool writer = mode == Mode::Cache && row != Missing;
    const auto gm_rows = writer ? batches : 0;
    auto *weights = dsv41::indexer_k::compressor_span<Tensor>(
        args, 2, (gm_rows ? 0 : 1u << 3) | (gm_rows == 2 ? 0 : 1u << 4),
        65536 + (mode != Mode::Project && row != Missing ? 2048 : 0)
    );
    auto *activation = dsv41::indexer_k::compressor_span<Tensor>(
        args, 1, (batches == 1 ? 1u << 5 : 0) | (writer ? 0 : 1u << 6) | (writer && batches == 2 ? 0 : 1u << 7), 1024
    );
    if (rank >= ComputeCores || (row != Missing && row >= Rows)) __builtin_trap();
    const auto block = wse::init_block_group(args);
    const auto group = wse::init_group(args, params[2]);
    struct PeerSend {
        uint32_t dst_core, src_off, dst_off, bytes, notify_off;
    };
    struct InputPhase {
        uint32_t local_core;
        uint32_t has_recv, recv_bytes, recv_src_core, recv_notify_off, send_count;
    };
    for (unsigned b = 0; b < batches; ++b) {
        auto *partial = base + layout.partial[b];
        auto *x = b ? field(5) : activation;
        auto *ws = base + layout.exchange + b * c1_compressor::BatchStride;
        if (!pe) {
            const auto *plan = ws + c1_compressor::InputPlanOff;
            const auto &in = *reinterpret_cast<const InputPhase *>(plan);
            const auto *sends = reinterpret_cast<const PeerSend *>(plan + sizeof(InputPhase));
            for (unsigned i = 0; i < in.send_count; ++i) {
                wse::CollectiveGroup<2> pair{0u, {{{in.local_core}, {sends[i].dst_core}}}};
                const wse::AllToAllVSend s{1u, sends[i].src_off, sends[i].dst_off, sends[i].bytes, sends[i].notify_off};
                wse::alltoallv(args, pair, &s, 1u, {});
            }
            if (in.has_recv) {
                wse::CollectiveGroup<2> pair{1u, {{{in.recv_src_core}, {in.local_core}}}};
                wse::alltoallv(args, pair, nullptr, 0u, {in.recv_notify_off, in.recv_bytes});
            }
        }
        pipe_sync();
        block.sync();
        if (layout.gathers & (1u << b)) x = base + layout.scratch + 1024 * b;
        project_shard(
            reinterpret_cast<BF16 *>(x), reinterpret_cast<BF16 *>(weights) + ColsPerPe * pe,
            reinterpret_cast<float *>(partial) + ColsPerPe * pe
        );
        pipe_sync();
        group.sync();
        if (!pe) {
            const auto &tbl =
                *reinterpret_cast<const c1_compressor::Table<ComputeCores> *>(ws + c1_compressor::ReduceTblOff);
            wse::allreduce<float>(args, tbl.group, tbl.buffers, c1_compressor::ReducePayload, wse::ReduceOp::SUM);
        }
        pipe_sync();
        block.sync();
        if (row != Missing) {
            auto *value = reinterpret_cast<float *>(ws + c1_compressor::ReduceDstOff) + row * Channels;
            peer::copy_bytes(
                partial + (row * Channels + pe * ColsPerPe) * sizeof(float), value + pe * ColsPerPe,
                ColsPerPe * sizeof(float)
            );
            pipe_sync();
            if (mode == Mode::Normalize)
                rmsnorm_shard(
                    value + pe * ColsPerPe, reinterpret_cast<float *>(weights + 65536) + pe * ColsPerPe,
                    reinterpret_cast<BF16 *>(base + layout.result[b]) + pe * ColsPerPe
                );
            else if (mode == Mode::Cache)
                write_main_row(
                    base, layout, block, pe, b, value, reinterpret_cast<uint64_t>(field(3 + b)), weights,
                    reinterpret_cast<const float *>(params[1])
                );
        }
        pipe_sync();
        group.sync();
        if (mode != Mode::Cache) continue;
        if (!pe && row != Missing) {
            const auto &col = *reinterpret_cast<const c1_compressor::Table<8> *>(ws + c1_compressor::ColTblOff);
            wse::alltoall(args, col.group, col.buffers, 128u);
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
