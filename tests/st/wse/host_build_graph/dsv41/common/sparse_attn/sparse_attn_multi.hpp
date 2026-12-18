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
#pragma once
#include <pto/pto-inst.hpp>
#include "../exchange/rows.h"

namespace sparse_attn_op {
using namespace pto;

struct ThreadGroups {
    wse::BlockGroup block;
    peer::Group lane;
};

using F8 = __fp8_e4m3;
using F4 = __fp4_e2m1x2;
using BF = __bf16;
using F8Group = VecTileM32<F8, 1, 32>;
using F4Group = VecTileM32<F4, 1, 16>;
using F32Window = VecTileM32<float, 1, 32>;
using F32Cache = VecTileM32<float, 1, 16>;
using BFWindow = VecTileM32<BF, 1, 32>;
using BFCache = VecTileM32<BF, 1, 16>;
using gmF8Group = global_tensor<F8, RowMajor<1, 32>>;
using gmF4Group = global_tensor<F4, RowMajor<1, 16>>;
using gmBFWindow = global_tensor<BF, RowMajor<1, 32>>;
using gmBFCache = global_tensor<BF, RowMajor<1, 16>>;

static inline float expand(uint16_t b) { return __builtin_bit_cast(float, uint32_t(b) << 16); }

// Each query row holds 32 K16 panels. Each key tile holds one panel of
// up to 32 keys. Only the panel sum rounds to FP32 before the ordered add.
inline void cache_scores(float *scores, BF *query, BF *keys, int count) {
    using Query = VecTileM32<float, 32, 16>;
    using Keys = VecTileM32<float, 32, 16, DYNAMIC, 16>;
    using Column = VecTileM32<float, 32, 1>;
    Query heads[8];
    for (int head = 0; head < 8; ++head) {
        VecTileM32<BF, 32, 16> q;
        global_tensor<BF, RowMajor<32, 16>> src(query + head * 512);
        TLOAD(q, src);
        TCVT(heads[head], q);
    }
    global_tensor<BF, RowMajor<128, 512>> cache(keys);
    for (int first = 0; first < count; first += 32) {
        const int rows = count - first < 32 ? count - first : 32;
        Column sums[8];
        for (auto &sum : sums)
            TEXPANDS(sum, 0.0f);
        for (int panel = 0; panel < 32; ++panel) {
            VecTileM32<BF, 32, 16, DYNAMIC, 16> k(rows);
            Keys k32(rows);
            TLOAD(k, cache.subview(first, panel * 16, rows, 16));
            TCVT(k32, k);
            VecTileM32<int32_t, 1, 16> index;
            TEXPANDS(index, panel);
            for (int head = 0; head < 8; ++head) {
                VecTileM32<float, 1, 16> q;
                TGATHER(q, heads[head], index);
                Keys products(rows);
                TCOLEXPANDMUL(products, k32, q);
                VecTileM32<double, 32, 16, DYNAMIC, 16> wide(rows);
                VecTileM32<double, 32, 1, DYNAMIC, 1> partial(rows);
                VecTileM32<float, 32, 1, DYNAMIC, 1> rounded(rows);
                TCVT(wide, products);
                TROWSUM(partial, wide);
                TCVT(rounded, partial);
                TADD(sums[head], sums[head], rounded, 1, rows);
            }
        }
        // M32 key rows are contiguous in SRAM. The M16 consumer uses head rows.
        for (int head = 0; head < 8; ++head) {
            global_tensor<float, RowMajor<32, 1>> dst(scores + head * 128 + first);
            TSTORE(dst, TileReader(sums[head]).read<Column>(0, rows, 1));
        }
    }
}

using Scores = CubeAccumulatorM16<float, 16, 128>;

// The eight columns are independent FP32 sums. Only complete groups
// participate in the balanced tree. The remaining terms follow it in order.
inline float softmax_mass(const float *parts, const float *tail, int count) {
    float total = ((parts[0] + parts[1]) + (parts[2] + parts[3])) + ((parts[4] + parts[5]) + (parts[6] + parts[7]));
    for (int i = 0; i < count; ++i)
        total += tail[i];
    return total;
}

inline void dense_masses(float *dest, const Scores &scores, int count) {
    using Group = VecTileM16<float, 16, 8, 8, 8>;
    TileReader reader(scores);
    Group sums;
    TEXPANDS(sums, 0.0f);
    for (auto group : reader.fragments<Group>(count / 8))
        TADD(sums, sums, group);
    alignas(128) float parts[8][8], tail[8][8];
    global_tensor<float, RowMajor<8, 8>> dst(parts[0]);
    TSTORE(dst, sums);
    const int remaining = count % 8;
    if (remaining) {
        global_tensor<float, RowMajor<8, 8>> rest(tail[0]);
        TSTORE(rest, reader.read<Group>((count / 8) * (Group::LogicalTileBytes / 128), 8, remaining));
    }
    for (int head = 0; head < 8; ++head)
        dest[head] = softmax_mass(parts[head], tail[head], remaining);
}

inline void sparse_masses(float *dest, const Scores &scores, float *scratch, const float *mask, int extent) {
    int live[128], count = 0;
    for (int i = 0; i < extent; ++i)
        if (mask[i] == 0.0f) live[count++] = i;
    global_tensor<float, RowMajor<8, 128>> dst(scratch);
    TSTORE(dst, TileReader(scores).read<Scores>(0, 8, 128));
    const int full = count - count % 8;
    for (int head = 0; head < 8; ++head) {
        const float *weights = scratch + head * 128;
        float parts[8] = {}, tail[8];
        for (int i = 0; i < full; ++i)
            parts[i % 8] += weights[live[i]];
        for (int i = full; i < count; ++i)
            tail[i - full] = weights[live[i]];
        dest[head] = softmax_mass(parts, tail, count - full);
    }
}

// DeepSeek V4.1 SparseAttention quantization:
//   Q is BF16.
//   Window KV pool: FP8 E4M3 + BF16 scale per 32 elements (544 B @ D=512).
//   Compressed KV pool: FP4 E2M1 packed + BF16 scale per 16 elements (320 B).
// Quantized rows are dequantized to BF16 K=V rows. Window QK uses
// cooperative Shared A/B TMATMUL. PV uses Local M16 TMATMUL.  Every core
// carries 32 heads as 4 PE x 8 real heads padded to 16 rows.
//
// All local vector/matrix tiles use CUBE M16/M32 layouts.  KV decoding writes
// BF16 rows into the per-core kv_block because decoded Vec tiles cannot be
// used directly as a Shared QK-B or Local PV-V operand; each PE decodes its
// disjoint 32-key slice and block.sync() publishes the block before QK/PV.
template <class dtype, int HeadDim>
void sparse_attn_partial_matmul(
    float *local_stat, float *all_stats, float *out_num, dtype *q, const uint8_t *window_pool,
    const uint8_t *cache_pool, const int *positions, int count, int mode, dtype *kv_block, float *sink,
    ThreadGroups *groups, unsigned root, const float *mask_row, bool dynamic_selection
) {
    static_assert(sizeof(dtype) == 2, "Cube baseline requires FP16/BF16 storage");
    static_assert(HeadDim > 0 && HeadDim % 64 == 0, "HeadDim must be a multiple of 64");
    constexpr int kHeads = 16, kKeysPerBlock = 128, kDimsPerBlock = 64;
    constexpr int kDimBlocks = HeadDim / kDimsPerBlock;
    constexpr int kQkColumns = 16;
    constexpr int kWindowRecord = HeadDim + (HeadDim / 32) * 2;
    constexpr int kCacheRecord = HeadDim / 2 + (HeadDim / 16) * 2;

    // A is cooperative Shared [64,kQkColumns]: each PE owns 16 rows with eight
    // real heads in its first eight rows. B is Shared [keys,dims], which the
    // cooperative TMATMUL reads as K=dims, N=keys.
    using tileQ = SharedMatrixLeft<dtype, 4 * kHeads, kQkColumns>;
    using tileQShared = SharedTile<tileQ>;
    using tileK = SharedMatrixRight<dtype, kKeysPerBlock, kQkColumns>;
    using tileKShared = SharedTile<tileK>;
    using tileV = CubeTileN8<dtype, kKeysPerBlock, kDimsPerBlock>;
    using tileP = CubeTileM16<dtype, kHeads, kKeysPerBlock>;
    using tileO = CubeAccumulatorM16<float, kHeads, kDimsPerBlock>;

    using tileMax = VecTileM16<float, kHeads, 1, kHeads, 1>;
    using tileReduce = VecTileM16<float, kHeads, kKeysPerBlock, kHeads, 1>;
    using HeadStats = VecTileM32<float, 32, 1, 8, 1>;

    using gmQ = global_tensor<dtype, RowMajor<4 * kHeads, HeadDim>>;
    using gmGatherKV = global_tensor<dtype, RowMajor<kKeysPerBlock, HeadDim>>;
    using gmScore = global_tensor<float, RowMajor<kHeads, kKeysPerBlock>>;
    using gmRow = global_tensor<float, RowMajor<kHeads, 1>>;
    using gmHeadStats = global_tensor<float, RowMajor<8, 1>>;
    using itQ = global_iterator<gmQ, tileQ>;
    using itK = global_iterator<gmGatherKV, tileK>;
    using itV = global_iterator<gmGatherKV, tileV>;
    using gmNum = global_tensor<float, RowMajor<kHeads, HeadDim>>;
    using itNum = global_iterator<gmNum, tileO>;
    itNum num_iter(out_num);

    // 512 FP8 codes followed by 16 BF16 scales for the standard D=512 window
    // record; the group count follows HeadDim for smaller smoke shapes.
    // Decode one quantization group at a time: window uses 32 values/scale,
    // cache uses 16.  TMULS applies the group scale directly to the decoded
    // tile, so no 512 B scale vector is materialized or read back from SRAM.
    auto decode_window = [](const uint8_t *record, BF *dst) {
        const auto *scales = reinterpret_cast<const uint16_t *>(record + HeadDim);
#pragma clang loop unroll(full)
        for (int g = 0; g < HeadDim / 32; ++g) {
            F8Group packed;
            F32Window values, scaled;
            BFWindow out;
            gmF8Group src(reinterpret_cast<F8 *>(const_cast<uint8_t *>(record) + g * 32));
            gmBFWindow dest(dst + g * 32);
            TLOAD(packed, src);
            TCVT(values, packed);
            TMULS(scaled, values, expand(scales[g]));
            TCVT(out, scaled);
            TSTORE(dest, out);
        }
    };

    auto decode_cache = [](const uint8_t *record, BF *dst) {
        const auto *scales = reinterpret_cast<const uint16_t *>(record + HeadDim / 2);
#pragma clang loop unroll(full)
        for (int g = 0; g < HeadDim / 16; ++g) {
            F4Group packed;
            F32Cache values, scaled;
            BFCache out;
            gmF4Group src(reinterpret_cast<F4 *>(const_cast<uint8_t *>(record) + g * 8));
            gmBFCache dest(dst + g * 16);
            TLOAD(packed, src);
            TCVT(values, packed);
            TMULS(scaled, values, expand(scales[g]));
            TCVT(out, scaled);
            TSTORE(dest, out);
        }
    };

    alignas(128) float mask[kKeysPerBlock];
    alignas(128) float reduce_stage[kHeads * kKeysPerBlock] = {};
    gmScore gReduce(reduce_stage);
    itQ gIterQ(q);

    const unsigned pe = get_pe_id();
    if (count < 0 || count > kKeysPerBlock) __builtin_trap();
    for (int key_slot = pe; key_slot < kKeysPerBlock; key_slot += 4) {
        dtype *dst = kv_block + key_slot * HeadDim;
        const int slot = key_slot;
        const int position = slot < count ? (mode == 2 ? 0 : positions[slot]) : -1;
        const bool valid = slot < count && (mode == 2 || position >= 0);
        if (!valid) {
            if (dynamic_selection) {
                BFWindow zeros;
                TEXPANDS(zeros, 0.0f);
                for (int dim = 0; dim < HeadDim; dim += 32) {
                    gmBFWindow dest(dst + dim);
                    TSTORE(dest, zeros);
                }
            }
        } else {
            const uint64_t row = mode == 2 ? slot : position;
            const uint8_t *record = mode == 0 ? window_pool + row * kWindowRecord : cache_pool + row * kCacheRecord;
            if (mode == 0) decode_window(record, dst);
            else decode_cache(record, dst);
        }
    }
    // All 128 KV rows are now visible to every PE before QK/PV.  The QK-B
    // Shared tile and PV-V Local tile are then TLOADed from this staging
    // block; a decoded Vec tile cannot be a TMATMUL B operand directly.
    pipe_sync();
    groups[pe].block.sync();
    int valid_count = 0, extent = 0;
    for (int slot = 0; slot < kKeysPerBlock; ++slot) {
        mask[slot] = mask_row ? mask_row[slot] : (slot < count ? 0.0f : -__builtin_inff());
        if (mask[slot] == 0.0f) {
            ++valid_count;
            extent = slot + 1;
        }
    }
    itK gIterK(kv_block);
    itV gIterV(kv_block);

    Scores scores;
    if (mode == 0 || HeadDim != 512) {
        // Shared B stores [keys,dims]. The cooperative dot consumes it as [dims,keys].
        TEXPANDS(scores, 0.0f);
        tileQShared tq;
        tileKShared tk;
#pragma clang loop unroll(full)
        for (int dim_block = 0; dim_block < HeadDim / kQkColumns; ++dim_block) {
            auto gq = gIterQ(0, dim_block);
            auto gk = gIterK(0, dim_block);
            TLOAD<1>(tq, gq);
            TLOAD<1>(tk, gk);
            // Accumulate panels separately to keep each K16 rounding boundary.
            Scores panel;
            TMATMUL(panel, tq, tk);
            TADD(scores, scores, panel);
        }
    } else {
        cache_scores(reduce_stage, q + pe * kHeads * HeadDim, kv_block, count);
        TLOAD(scores, gReduce);
    }
    TMULS(scores, scores, 1.0f / 22.627416997969522f);  // 1/sqrt(512)
    global_tensor<float, RowMajor<1, kKeysPerBlock>> maskView(mask);
    VecTileM16<float, 1, kKeysPerBlock> maskTile;
#ifndef DSV41_C2_REUSE_MLA
    TLOAD(maskTile, maskView);
    TCOLEXPANDADD(scores, scores, maskTile);
#endif

    // Each PE owns eight real heads. Publish one 32-head vector per rank;
    // gather_rows copies this PE's eight floats from each peer into all_stats.
    constexpr uint32_t stat_prefix[] = {0, 128, 256, 384, 512, 640};
    auto gather_stats = [&](int recipient) {
        exchange::allgather_inplace(
            groups[pe].lane, pe, stat_prefix, reinterpret_cast<uint8_t *>(all_stats), recipient
        );
    };
    auto load_rank_stats = [&](HeadStats &values, unsigned rank) {
        gmHeadStats source(all_stats + 32 * rank + 8 * pe);
        TLOAD(values, source);
    };
    tileReduce reduce;
    // A5 includes padded zeros in partial tile peaks, but never in the mass.
    TROWMAX(reduce, scores);
#ifdef DSV41_C2_REUSE_MLA
    TLOAD(maskTile, maskView);
    TCOLEXPANDADD(scores, scores, maskTile);
#endif
    TSTORE(gReduce, reduce);
    for (unsigned r = 0; r < 8; ++r)
        local_stat[8 * pe + r] = valid_count ? reduce_stage[r * kKeysPerBlock] : -__builtin_inff();
    gather_stats(-1);
    // Rank i uses the maximum through i. At the merge its contribution
    // is added after rescaling the previous prefix into these units.
    alignas(128) float peak[kHeads] = {};
    gmHeadStats sink_mem(sink);
    HeadStats maximum, corrections[5];
    TLOAD(maximum, sink_mem);
    for (unsigned rank = 0; rank < 5; ++rank) {
        HeadStats values, next, delta;
        load_rank_stats(values, rank);
        TMAX(next, maximum, values);
        TSUB(delta, maximum, next);
        TEXP(corrections[rank], delta);
        maximum = next;
        if (rank == groups[pe].lane.rank()) {
            gmHeadStats prefix_mem(peak);
            TSTORE(prefix_mem, maximum);
        }
    }
    tileMax peak_tile;
    gmRow peak_mem(peak);
    TLOAD(peak_tile, peak_mem);
    TROWEXPANDSUB(scores, scores, peak_tile);
    TEXP(scores, scores);
    if (valid_count == extent) dense_masses(local_stat + 8 * pe, scores, valid_count);
    else sparse_masses(local_stat + 8 * pe, scores, reduce_stage, mask, extent);
    gather_stats(static_cast<int>(root));
    if (groups[pe].lane.rank() == root) {
        HeadStats denominator;
        TEXPANDS(denominator, 1.0f);
        for (unsigned rank = 0; rank < 5; ++rank) {
            HeadStats mass, previous;
            load_rank_stats(mass, rank);
            TMUL(previous, denominator, corrections[rank]);
            TADD(denominator, previous, mass);
            // The root reuses each consumed mass slot for the PV merge factor.
            gmHeadStats target(all_stats + 32 * rank + 8 * pe);
            TSTORE(target, corrections[rank]);
        }
        // The initial numerator is zero, so rank zero needs no correction slot.
        gmHeadStats result(all_stats + 8 * pe);
        TSTORE(result, denominator);
    }
    tileP probability;
    TCVT(probability, scores);
#pragma clang loop unroll(full)
    for (int dim_block = 0; dim_block < kDimBlocks; ++dim_block) {
        auto view = num_iter(0, dim_block);
        tileV tv;
        auto gv = gIterV(0, dim_block);
        TLOAD(tv, gv);
        tileO pv;
        TMATMUL(pv, probability, tv);
        TSTORE(view, pv);
    }
}
}  // namespace sparse_attn_op
