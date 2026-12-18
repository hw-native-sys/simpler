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

// FP4 keys carry a separate BF16 scale per K16 panel. A Cube dot rounds
// after each product, which can move a softmax weight across a BF16 midpoint.
// Reduce all 32 panels of a key in parallel and round once per panel.
inline void cache_scores(float *scores, BF *query, BF *keys, int count) {
    using Row = VecTileM32<BF, 32, 16>;
    using Values = VecTileM32<float, 32, 16>;
    using Panels = VecTileM32<double, 32, 16>;
    using RowMem = global_tensor<BF, RowMajor<32, 16>>;
    Values heads[8];
    for (int head = 0; head < 8; ++head) {
        Row q;
        RowMem src(query + head * 512);
        TLOAD(q, src);
        TCVT(heads[head], q);
    }
    for (int i = 0; i < count; ++i) {
        Row k;
        RowMem key(keys + i * 512);
        TLOAD(k, key);
        Values k32;
        TCVT(k32, k);
        for (int head = 0; head < 8; ++head) {
            Values products;
            TMUL(products, heads[head], k32);
            Panels wide;
            TCVT(wide, products);
            VecTileM32<double, 32, 1> partial;
            TROWSUM(partial, wide);
            VecTileM32<float, 32, 1> rounded;
            TCVT(rounded, partial);
            VecTileM32<float, 32, 1, 1, 1> score;
            TCOLSUM(score, rounded);
            global_tensor<float, RowMajor<1, 1>> dst(scores + head * 128 + i);
            TSTORE(dst, score);
        }
    }
}

// Sum eight interleaved columns, then combine them in a balanced tree.
// Only live positions participate, including in the short final group.
inline float softmax_mass(float *weights, int count) {
    float total = 0.0f;
    const int rows = count / 8;
    if (rows) {
        VecTileM16<float, 16, 8, DYNAMIC, 8> values(rows);
        VecTileM16<float, 16, 8, 1, 8> sums;
        global_tensor<float, RowMajor<16, 8>> source(weights);
        TLOAD(values, source);
        TCOLSUM(sums, values);
        alignas(128) float parts[8];
        global_tensor<float, RowMajor<1, 8>> dst(parts);
        TSTORE(dst, sums);
        total = ((parts[0] + parts[1]) + (parts[2] + parts[3])) + ((parts[4] + parts[5]) + (parts[6] + parts[7]));
    }
    for (int i = rows * 8; i < count; ++i)
        total += weights[i];
    return total;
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
    ThreadGroups *groups, const uint32_t *pages, uint64_t page_count, uint64_t cache_rows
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
    using tileScore = CubeAccumulatorM16<float, kHeads, kKeysPerBlock>;
    using tileP = CubeTileM16<dtype, kHeads, kKeysPerBlock>;
    using tileO = CubeAccumulatorM16<float, kHeads, kDimsPerBlock>;

    using tileMax = VecTileM16<float, kHeads, 1, kHeads, 1>;
    using tileReduce = VecTileM16<float, kHeads, kKeysPerBlock, kHeads, 1>;
    using HeadStats = VecTileM32<float, 32, 1, 8, 1>;

    using gmQ = global_tensor<dtype, RowMajor<4 * kHeads, HeadDim>>;
    using gmGatherKV = global_tensor<dtype, RowMajor<kKeysPerBlock, HeadDim>>;
    using gmMask = global_tensor<float, RowMajor<kHeads, kKeysPerBlock>>;
    using gmScore = global_tensor<float, RowMajor<kHeads, kKeysPerBlock>>;
    using gmRow = global_tensor<float, RowMajor<kHeads, 1>>;
    using gmHeadStats = global_tensor<float, RowMajor<8, 1>>;
    using itQ = global_iterator<gmQ, tileQ>;
    using itK = global_iterator<gmGatherKV, tileK>;
    using itV = global_iterator<gmGatherKV, tileV>;
    using itMask = global_iterator<gmMask, tileScore>;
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

    alignas(128) float mask[kHeads * kKeysPerBlock];
    alignas(128) float reduce_stage[kHeads * kKeysPerBlock] = {};
    gmScore gReduce(reduce_stage);
    itMask mask_iter(mask);
    itQ gIterQ(q);

    const unsigned pe = get_pe_id();
    if (count < 0 || count > kKeysPerBlock) __builtin_trap();
    const bool paged = mode == 3;
    for (int key_slot = pe; key_slot < kKeysPerBlock; key_slot += 4) {
        dtype *dst = kv_block + key_slot * HeadDim;
        const int slot = key_slot;
        const int position = slot < count ? (mode == 2 ? 0 : positions[slot]) : -1;
        if (paged && slot < count && position < 0) __builtin_trap();
        const bool valid = slot < count && (mode == 2 || position >= 0);
        if (!valid) {
            for (int dim = 0; dim < HeadDim; ++dim)
                dst[dim] = dtype(0.0f);
        } else {
            uint64_t row = mode == 2 ? slot : position;
            if (paged) {
                if (row / 128 >= page_count) __builtin_trap();
                row = 128ull * pages[row / 128] + row % 128;
                if (row >= cache_rows) __builtin_trap();
            }
            const uint8_t *record = mode == 0 ? window_pool + row * kWindowRecord : cache_pool + row * kCacheRecord;
            if (mode == 0) decode_window(record, dst);
            else decode_cache(record, dst);
        }
    }
    // All 128 KV rows are now visible to every PE before QK/PV.  The QK-B
    // Shared tile and PV-V Local tile are then TLOADed from this staging
    // block; a decoded Vec tile cannot be a TMATMUL B operand directly.
    groups[pe].block.sync();
    for (int key_slot = 0; key_slot < kKeysPerBlock; ++key_slot) {
        const int slot = key_slot;
        const bool valid = slot < count && (mode == 2 || paged || positions[slot] >= 0);
        for (int head = 0; head < kHeads; ++head) {
            mask[head * kKeysPerBlock + key_slot] = valid ? 0.0f : -__builtin_inff();
        }
    }
    itK gIterK(kv_block);
    itV gIterV(kv_block);

    tileScore scores;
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
            tileScore panel;
            TMATMUL(panel, tq, tk);
            TADD(scores, scores, panel);
        }
    } else {
        cache_scores(reduce_stage, q + pe * kHeads * HeadDim, kv_block, count);
        TLOAD(scores, gReduce);
    }
    TMULS(scores, scores, 1.0f / 22.627416997969522f);  // 1/sqrt(512)
    auto maskView = mask_iter(0, 0);
    tileScore maskTile;
    TLOAD(maskTile, maskView);
    TADD(scores, scores, maskTile);

    // Each PE owns eight real heads. Publish one 32-head vector per rank;
    // gather_rows copies this PE's eight floats from each peer into all_stats.
    constexpr uint32_t stat_prefix[] = {0, 128, 256, 384, 512, 640};
    auto gather_stats = [&]() {
        exchange::gather_rows(
            groups[pe].lane, pe, 1, stat_prefix, reinterpret_cast<const uint8_t *>(local_stat),
            reinterpret_cast<uint8_t *>(all_stats), -1
        );
    };
    auto load_rank_stats = [&](HeadStats &values, unsigned rank) {
        gmHeadStats source(all_stats + 32 * rank + 8 * pe);
        TLOAD(values, source);
    };
    tileReduce reduce;
    TROWMAX(reduce, scores);
    TSTORE(gReduce, reduce);
    for (unsigned r = 0; r < 8; ++r)
        local_stat[8 * pe + r] = reduce_stage[r * kKeysPerBlock];
    gather_stats();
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
    TSTORE(gReduce, scores);
    for (unsigned r = 0; r < 8; ++r) {
        float *weights = reduce_stage + r * kKeysPerBlock;
        int valid = count;
        if (mode == 0 && count) {
            valid = 0;
            for (int i = 0; i < count; ++i)
                if (positions[i] >= 0) weights[valid++] = weights[i];
        }
        local_stat[8 * pe + r] = softmax_mass(weights, valid);
    }
    gather_stats();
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
    gmHeadStats result(local_stat + 8 * pe);
    TSTORE(result, denominator);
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
