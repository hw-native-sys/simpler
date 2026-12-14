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
using ExpRow = VecTileM16<float, 1, 16>;
using gmExpRow = global_tensor<float, RowMajor<1, 16>>;

static inline float expand(uint16_t b) { return __builtin_bit_cast(float, uint32_t(b) << 16); }
// DeepSeek V4.1 SparseAttention quantization:
//   Q is BF16.
//   Window KV pool: FP8 E4M3 + BF16 scale per 32 elements (544 B @ D=512).
//   Compressed KV pool: FP4 E2M1 packed + BF16 scale per 16 elements (320 B).
// Quantized rows are dequantized to BF16 K=V rows.  QK uses a four-PE
// cooperative Shared A/B TMATMUL; PV uses Local M16 TMATMUL.  Every core
// carries 32 heads as 4 PE x 8 real heads padded to 16 rows.
//
// All local vector/matrix tiles use CUBE M16/M32 layouts.  KV decoding writes
// BF16 rows into the per-core kv_block because decoded Vec tiles cannot be
// used directly as a Shared QK-B or Local PV-V operand; each PE decodes its
// disjoint 32-key slice and block.sync() publishes the block before QK/PV.
template <class dtype, int HeadDim, bool OnlineSoftmax = false>
void sparse_attn_partial_matmul(
    float *local_stat, float *all_stats, float *out_num, dtype *q, const uint8_t *window_pool,
    const uint8_t *cache_pool, const int *positions, int count, int mode, dtype *kv_block, float *sink,
    ThreadGroups *groups, const uint32_t *pages, uint64_t page_count, uint64_t cache_rows
) {
    static_assert(sizeof(dtype) == 2, "Cube baseline requires FP16/BF16 storage");
    static_assert(HeadDim > 0 && HeadDim % 64 == 0, "HeadDim must be a multiple of 64");
    constexpr int kHeads = 16, kKeysPerBlock = 128, kDimsPerBlock = 64;
    constexpr int kDimBlocks = HeadDim / kDimsPerBlock;
    // Match the C1 Recipes Cube reduction: round each K16 dot to FP32
    // before accumulating it. PV still consumes 128 keys and emits D64 tiles.
    constexpr int kQkColumns = OnlineSoftmax ? 16 : kDimsPerBlock;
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
    alignas(128) float reduce_stage[kHeads * kKeysPerBlock];
    alignas(128) float row_stage[kHeads];
    gmScore gReduce(reduce_stage);
    gmExpRow gExp(row_stage);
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

    // Shared B is [N,K]=[keys,dims]; the cooperative TMATMUL reads it as
    // K=dims,N=keys, so no scalar transpose staging is needed.
    tileScore scores;
    TEXPANDS(scores, 0.0f);
    tileQShared tq;
    tileKShared tk;
#pragma clang loop unroll(full)
    for (int dim_block = 0; dim_block < HeadDim / kQkColumns; ++dim_block) {
        auto gq = gIterQ(0, dim_block);
        auto gk = gIterK(0, dim_block);
        TLOAD<1>(tq, gq);
        TLOAD<1>(tk, gk);
        // Form each QK panel independently before adding its FP32
        // result. Carrying scores into the dot product changes rounding at
        // BF16 softmax boundaries (PR #16, comment 7295573649).
        tileScore panel;
        TMATMUL(panel, tq, tk);
        TADD(scores, scores, panel);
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
    // C1 reuse rounds exp(score - prefix_peak) before PV. The other
    // attention paths round the fully normalized probability instead.
    alignas(128) float peak[kHeads] = {};
    alignas(128) float final_peak[kHeads] = {};
    gmHeadStats sink_mem(sink);
    HeadStats maximum;
    if constexpr (OnlineSoftmax) {
        TLOAD(maximum, sink_mem);
    } else {
        TEXPANDS(maximum, -__builtin_inff());
    }
    for (unsigned rank = 0; rank < 5; ++rank) {
        HeadStats values;
        load_rank_stats(values, rank);
        TMAX(maximum, maximum, values);
        if constexpr (OnlineSoftmax) {
            if (rank == groups[pe].lane.rank()) {
                gmHeadStats prefix_mem(peak);
                TSTORE(prefix_mem, maximum);
            }
        }
    }
    // An empty window/cache has only the sink in its denominator.
    HeadStats sink_values;
    TLOAD(sink_values, sink_mem);
    const auto empty = TCMPS<CmpMode::EQ>(maximum, -__builtin_inff());
    TSEL(maximum, empty, sink_values, maximum);
    gmHeadStats final_peak_mem(final_peak);
    TSTORE(final_peak_mem, maximum);
    tileMax peak_tile, scale;
    gmRow peak_mem(OnlineSoftmax ? peak : final_peak);
    TLOAD(peak_tile, peak_mem);
    TROWEXPANDSUB(scores, scores, peak_tile);
    TEXP(scores, scores);
    TROWSUM(reduce, scores);
    TSTORE(gReduce, reduce);
    alignas(128) float correction[kHeads];
    if constexpr (OnlineSoftmax) {
        // Rescale each lane's mass and numerator into the final peak's units.
        gmExpRow correction_mem(correction);
        for (unsigned r = 0; r < kHeads; ++r)
            correction[r] = peak[r] - final_peak[r];
        ExpRow relative_peak;
        TLOAD(relative_peak, correction_mem);
        TEXP(relative_peak, relative_peak);
        TSTORE(correction_mem, relative_peak);
    }
    for (unsigned r = 0; r < 8; ++r) {
        float mass = reduce_stage[r * kKeysPerBlock];
        if constexpr (OnlineSoftmax) mass *= correction[r];
        local_stat[8 * pe + r] = mass;
    }
    gather_stats();
    for (unsigned r = 0; r < kHeads; ++r)
        row_stage[r] = r < 8 ? sink[r] - final_peak[r] : 0.0f;
    ExpRow sink_mass;
    TLOAD(sink_mass, gExp);
    TEXP(sink_mass, sink_mass);
    TSTORE(gExp, sink_mass);
    HeadStats sum;
    TEXPANDS(sum, 0.0f);
    // Add ranks in order to preserve the FP32 accumulation before adding sink.
    for (unsigned rank = 0; rank < 5; ++rank) {
        HeadStats values;
        load_rank_stats(values, rank);
        TADD(sum, sum, values);
    }
    gmHeadStats sink_mass_mem(row_stage);
    HeadStats denominator;
    TLOAD(denominator, sink_mass_mem);
    TADD(denominator, denominator, sum);
    TSTORE(sink_mass_mem, denominator);
    if constexpr (OnlineSoftmax) {
        // Preserve scalar SRAM publication for the peer PEs in the merge.
        for (unsigned r = 0; r < 8; ++r)
            local_stat[8 * pe + r] = row_stage[r];
    }
    gmRow scale_mem(OnlineSoftmax ? correction : row_stage);
    TLOAD(scale, scale_mem);
    if constexpr (!OnlineSoftmax) TROWEXPANDDIV(scores, scores, scale);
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
        if constexpr (OnlineSoftmax) {
            tileO weighted;
            TROWEXPANDMUL(weighted, pv, scale);
            TSTORE(view, weighted);
        } else {
            TSTORE(view, pv);
        }
    }
}
}  // namespace sparse_attn_op
