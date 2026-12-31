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

#ifndef DSV41_LAYER_RMS_NORM_EPS
#define DSV41_LAYER_RMS_NORM_EPS 1e-6f
#endif
#include <pto/pto-inst.hpp>

namespace c2 {
using namespace pto;
using BF = __bf16;
inline constexpr unsigned Rows = 8;
inline constexpr unsigned PooledRows = Rows / 2;
inline constexpr unsigned Channels = 512;
inline constexpr unsigned ShardK = 64;
inline constexpr unsigned Pes = 4;
inline constexpr unsigned ColsPerPe = Channels / Pes;
inline constexpr unsigned CubeCols = 16;
inline constexpr unsigned ChunkCols = 32;
inline constexpr unsigned ChunksPerRow = ColsPerPe / ChunkCols;
static_assert(ColsPerPe == 2 * ShardK);

using ProjectionInput = CubeTileM32<BF, Rows, ShardK>;
template <class T>
using Shard = VecTileM16<T, 1, ShardK>;
template <class T>
using Memory = global_tensor<T, RowMajor<1, ShardK>>;
using Scalar = VecTileM16<float, 1, 1>;

__attribute__((always_inline)) inline void project_tile(ProjectionInput &lhs, BF *weight, float *output) {
    CubeTileN8<BF, ShardK, CubeCols> rhs;
    CubeAccumulatorM32<float, Rows, CubeCols> acc;
    global_tensor<BF, RowMajor<ShardK, Channels>> weights(weight);
    global_tensor<float, RowMajor<Rows, Channels>> dest(output);
    TLOAD(rhs, weights);
    TMATMUL(acc, lhs, rhs);
    TSTORE(dest, acc);
}

// Each PE keeps a contiguous N128 across projection, reduction and pooling.
template <unsigned Col = 0>
__attribute__((always_inline)) inline void project_next(ProjectionInput &lhs, BF *wk, BF *wg, float *k, float *g) {
    project_tile(lhs, wk + Col, k + Col);
    project_tile(lhs, wg + Col, g + Col);
    if constexpr (Col + CubeCols < ColsPerPe) project_next<Col + CubeCols>(lhs, wk, wg, k, g);
}

__attribute__((noinline)) inline void project_shard(BF *x, BF *wk, BF *wg, float *k, float *g) {
    ProjectionInput lhs;
    global_tensor<BF, RowMajor<Rows, ShardK>> input(x);
    // One SRAM read for all four column owners. Keep the M8 local matmul layout.
    SharedTile<SharedMatrixLeft<BF, Rows, ShardK>> shared;
    TLOAD<1>(shared, input);
    TMOV(lhs, shared);
    project_next(lhs, wk, wg, k, g);
}

__attribute__((always_inline)) inline void pool_pair(float *k0, float *g0, float *k1, float *g1, Shard<BF> &out) {
    Shard<float> left_k, right_k, left_g, right_g, peak, dl, dr, l, r;
    Shard<float> lk, rk, numerator, denominator, result;
    Memory<float> left_key(k0), right_key(k1), left_gate(g0), right_gate(g1);
    TLOAD(left_g, left_gate);
    TLOAD(right_g, right_gate);
    TMAX(peak, left_g, right_g);
    TSUB(dl, left_g, peak);
    TSUB(dr, right_g, peak);
    TEXP(l, dl);
    TEXP(r, dr);
    TLOAD(left_k, left_key);
    TLOAD(right_k, right_key);
    TMUL(lk, l, left_k);
    TMUL(rk, r, right_k);
    TADD(numerator, lk, rk);
    TADD(denominator, l, r);
    TDIV(result, numerator, denominator);
    TCVT<LINX_RNE>(out, result);
}

__attribute__((always_inline)) inline void square_sum(Shard<float> &values, Scalar &sum) {
    Shard<float> squared;
    VecTileM16<float, 1, ShardK, 1, 1> reduced;
    TMUL(squared, values, values);
    TROWSUM(reduced, squared);
    TROWEXPAND(sum, reduced);
}

__attribute__((always_inline)) inline void
scale_and_store(Shard<float> &values, float *gamma, Scalar &inverse, BF *output) {
    Shard<float> weights, scaled, weighted;
    Shard<BF> rounded;
    Memory<float> scale(gamma);
    Memory<BF> dest(output);
    TLOAD(weights, scale);
    TROWEXPANDMUL(scaled, values, inverse);
    TMUL(weighted, scaled, weights);
    TCVT<LINX_RNE>(rounded, weighted);
    TSTORE(dest, rounded);
}

// Keep both pool tiles live through RMSNorm and the K64 stores.
__attribute__((always_inline)) inline void
normalize_and_store(Shard<BF> &left_pool, Shard<BF> &right_pool, float *gamma, BF *left, BF *right) {
    Shard<float> first, second;
    TCVT(first, left_pool);
    TCVT(second, right_pool);
    Scalar first_sum, second_sum, local, sum, mean, stabilized, root, inverse;
    square_sum(first, first_sum);
    square_sum(second, second_sum);
    TADD(local, first_sum, second_sum);
    dsv41::sum_core4_ordered(sum, local);
    TMULS(mean, sum, 1.f / Channels);
    TADDS(stabilized, mean, DSV41_LAYER_RMS_NORM_EPS);
    TSQRT(root, stabilized);
    TRECIP(inverse, root);

    scale_and_store(first, gamma, inverse, left);
    scale_and_store(second, gamma + ShardK, inverse, right);
}
}  // namespace c2

#include <wse/collective.h>
#include "../orchestration/layout.h"
#include "../../../indexer_k/kernels/orchestration/layout.h"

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

__attribute__((noinline)) void write_main_row(
    uint8_t *base, const Layout &layout, unsigned pe, uint64_t home, const uint16_t *values, const uint16_t *tail,
    const float *rotation
) {
    auto *record = reinterpret_cast<uint8_t *>(home);
    auto *scales = reinterpret_cast<uint16_t *>(record + 256);
    constexpr unsigned GroupWidth = 16;
    const unsigned begin = pe * ColsPerPe / GroupWidth;
    for (unsigned group = 0; group < ShardK / GroupWidth; ++group) {
        const unsigned index = begin + group;
        scales[index] = index_cache_tile::encode_main_group(values + group * GroupWidth, record + 8 * index);
    }
    if (pe == Pes - 1) {
        auto *rotated = reinterpret_cast<uint16_t *>(base + layout.rotated);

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
    uint8_t *base, const Layout &layout, unsigned pe, bool odd, float *carry, uint64_t home, uint8_t *prefix,
    const float *rotation, float *gamma
) {
    const unsigned col = pe * ColsPerPe;
    const unsigned right_token = 2 * layout.pool + 1 - unsigned(odd);
    auto *right = reinterpret_cast<float *>(base + layout.exchange + ArDstOff) + right_token * Channels + col;
    const auto from_carry = odd && layout.pool == 0;
    auto *left = from_carry ? carry + col : right - Channels;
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
    normalize_and_store(first, second, gamma + col, a, b);
    pipe_sync();
    peer::copy_bytes(base + layout.exchange + PoolPackOff + (2 * pe) * 128, a, 128);
    peer::copy_bytes(base + layout.exchange + PoolPackOff + (2 * pe + 1) * 128, b, 128);
    if (home) {
        pipe_sync();
        write_main_row(
            base, layout, pe, home, reinterpret_cast<const uint16_t *>(a), reinterpret_cast<const uint16_t *>(b),
            rotation
        );
    }
}

void compress(int64_t *args) {
    const auto *params = args + 8;
    auto field = [&](unsigned slot) {
        return data(*reinterpret_cast<const Tensor *>(args[slot]));
    };
    auto *base = data(*reinterpret_cast<const Tensor *>(args[0]));

    struct StridedSend {
        uint32_t dst_core, src_off, dst_off, notify_off;
        uint32_t count, stride, bytes;
    };
    struct InputPhase {
        uint32_t local_core;
        uint32_t has_recv, recv_bytes, recv_src_core, recv_notify_off, send_count;
    };
    auto push_strided = [&](uint32_t local_core, const StridedSend &s) {
        wse::AllToAllVSend entries[8];
        for (uint32_t j = 0; j < s.count; ++j)
            entries[j] = {1u, s.src_off + j * s.stride, s.dst_off + j * s.bytes, s.bytes, s.notify_off};
        wse::CollectiveGroup<2> pair{0u, {{{local_core}, {s.dst_core}}}};
        wse::alltoallv(args, pair, entries, s.count, {});
    };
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
                               reinterpret_cast<uintptr_t>(base) - InputPlanOff;
            }
            for (unsigned i = 0; i < count; ++i) {
                const uint64_t w0 = static_cast<uint64_t>(params[3 + 3 * i]);
                const uint64_t w1 = static_cast<uint64_t>(params[4 + 3 * i]);
                const uint64_t w2 = static_cast<uint64_t>(params[5 + 3 * i]);
                StridedSend s{
                    static_cast<uint32_t>((w1 >> 32) & 0xffu), static_cast<uint32_t>(w0),
                    static_cast<uint32_t>(w0 >> 32),           i ? static_cast<uint32_t>(w1) : first_notify,
                    static_cast<uint32_t>(w1 >> 40),           static_cast<uint32_t>(w2),
                    static_cast<uint32_t>(w2 >> 32),
                };
                push_strided(local_core, s);
            }
        }
        return;
    }
    const auto &layout = *reinterpret_cast<const Layout *>(base);
    auto *ws = base + layout.exchange;
    const auto &hdr = *reinterpret_cast<const CommHeader *>(ws + HeaderOff);
    const unsigned pe = get_pe_id(), rank = params[0];
    const bool odd = params[2];
    auto barrier = wse::init_group(args, params[1]);
    auto block = wse::init_block_group(args);
    auto *prefix = params[3] ? field(6) : nullptr;
    const unsigned batches = params[8] ? params[8] : 1;
    const bool local = params[8] != 0;
    const auto gm_rows = params[4] ? batches : 0;
    auto *weights = dsv41::indexer_k::compressor_span<Tensor>(
        args, 2, (gm_rows ? 0 : 1u << 3) | (gm_rows == 2 ? 0 : 1u << 4), 131072 + (layout.pool != Missing ? 2048 : 0)
    );
    auto *activation = dsv41::indexer_k::compressor_span<Tensor>(
        args, 1, (batches == 1 ? 1u << 5 : 0) | (params[3] ? 0 : 1u << 6) | (params[3] && batches == 2 ? 0 : 1u << 7),
        1024
    );
    auto *k = !local && rank < 8 ? reinterpret_cast<float *>(params[5]) : reinterpret_cast<float *>(base + 64);
    auto *g = k + Rows * Channels;
    if (local && !prefix) prefix = base + (((layout.flags >> 16) & 0x7fff) * 64);
    for (unsigned batch = 0; batch < batches; ++batch) {
        const bool final = batch + 1 == batches;
        if (batch && params[3]) prefix = field(7);
        auto *x = batch ? field(5) : activation;
        if (!pe) {
            const auto *plan = ws + batch * InputBatchStride + InputPlanOff;
            const auto &in = *reinterpret_cast<const InputPhase *>(plan);
            const auto *sends = reinterpret_cast<const StridedSend *>(plan + sizeof(InputPhase));
            for (unsigned i = 0; i < in.send_count; ++i)
                push_strided(in.local_core, sends[i]);
            if (in.has_recv) {
                wse::CollectiveGroup<2> pair{1u, {{{in.recv_src_core}, {in.local_core}}}};
                wse::alltoallv(args, pair, nullptr, 0u, {in.recv_notify_off, in.recv_bytes});
            }
        }
        pipe_sync();
        block.sync();
        if (layout.flags & (1u << batch)) x = base + ((layout.flags >> 2 & 16383) * 64) + 1024 * batch;
        project_shard(
            reinterpret_cast<BF *>(x), reinterpret_cast<BF *>(weights) + 128 * pe,
            reinterpret_cast<BF *>(weights + 65536) + 128 * pe, k + 128 * pe, g + 128 * pe
        );
        pipe_sync();
        barrier.sync();
        if (!pe) {
            const auto &ar = *reinterpret_cast<const Table<80> *>(ws + ReduceTblOff);
            wse::allreduce<float>(args, ar.group, ar.buffers, ReducePayload, wse::ReduceOp::SUM);
        }
        pipe_sync();
        barrier.sync();

        if (layout.pool != Missing) {
            pipe_sync();
            auto *carry = local ? reinterpret_cast<float *>(base + (batch ? layout.next_carry : layout.carry)) :
                                  reinterpret_cast<float *>(params[7]);
            auto *rotation = local ? reinterpret_cast<const float *>(base + layout.rotation) + 64 * batch :
                                     reinterpret_cast<const float *>(params[6]);
            pool_and_normalize(
                base, layout, pe, odd, carry, params[4] ? reinterpret_cast<uint64_t>(field(3 + batch)) : 0, prefix,
                rotation, reinterpret_cast<float *>(weights + 131072)
            );
            if (!final && odd && layout.pool == 0) {
                const uint8_t *ar_dst = ws + ArDstOff;
                peer::copy_bytes(base + layout.next_carry + pe * 512, ar_dst + 7 * 2048 + pe * 512, 512);
                peer::copy_bytes(base + layout.next_carry + 2048 + pe * 512, ar_dst + 16384 + 7 * 2048 + pe * 512, 512);
            }
            pipe_sync();
            block.sync();
        }
        if (final && layout.state != Missing && !pe) {
            const unsigned first = 4 * (6 + odd) + 2 * (layout.state % 2);
            const bool gate = layout.reducer == first + 32 || layout.reducer == first + 33;
            auto *dest =
                reinterpret_cast<uint8_t *>(k) + 2048 * (6 + odd) + 256 * layout.state + (gate ? 16384 - 256 : 0);
            const unsigned src_col = (layout.state / 2) * 512 + (layout.state % 2) * 256;
            const uint8_t *ar_dst = ws + ArDstOff;
            peer::copy_bytes(dest, ar_dst + (6 + odd) * 2048 + src_col, 256);
            peer::copy_bytes(dest + 256, ar_dst + 16384 + (6 + odd) * 2048 + src_col, 256);
        }
        pipe_sync();
        barrier.sync();
        if (hdr.run_phase4_mask & (1u << batch)) {
            if (!pe && layout.pool != Missing) {
                const auto &g4 = *reinterpret_cast<const Table<4> *>(ws + GatherTblOff);
                wse::gather(args, g4.group, g4.buffers, 1024u);
            }
            pipe_sync();
            barrier.sync();
            if (!pe && hdr.is_pool0) {
                for (unsigned s = 0; s < 8; ++s) {
                    const unsigned pos = hdr.scatter_pos[s];
                    for (unsigned p = 0; p < 4; ++p)
                        peer::copy_bytes(
                            ws + ScatterSrcOff + (pos * 4 + p) * 128, ws + GatherDstOff + (p * 8 + s) * 128, 128
                        );
                }
                pipe_sync();
            }
            if (!pe && hdr.scatter_n) {
                if (hdr.scatter_n == 8u) {
                    const auto &sc = *reinterpret_cast<const Table<8> *>(ws + ScatterTblOff);
                    wse::scatter(args, sc.group, sc.buffers, 512u);
                } else {
                    const auto &sc = *reinterpret_cast<const Table<9> *>(ws + ScatterTblOff);
                    wse::scatter(args, sc.group, sc.buffers, 512u);
                }
            }
            pipe_sync();
            barrier.sync();
            if (!pe && hdr.has_latent) peer::copy_bytes(prefix, ws + ScatterDstOff, 512u);
            pipe_sync();
            barrier.sync();
        }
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
