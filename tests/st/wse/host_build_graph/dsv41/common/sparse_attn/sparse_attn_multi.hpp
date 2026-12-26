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
#include <algorithm>
#include <array>
#include <pto/pto-inst.hpp>
#include <type_traits>
#include <wse/pipe_sync.h>
#include <wse/collective.h>
#include "../collective_group.h"
#include "../../operators/sparse_attn/kernels/orchestration/layout.h"
#include "../exchange/rows.h"

namespace sparse_attn_op {
using namespace pto;

struct StatsTable {
    std::array<uint32_t, 5> ranks;
    std::array<wse::CollectiveBuffer, 5> buffers;
    uint32_t pair_rank, pair_offset, reserved;
    uint32_t base(unsigned rank) const { return buffers[rank].src_offset - sparse_attn_layout::STAT_SRC; }
};
static_assert(sizeof(StatsTable) == sparse_attn_layout::PARTIAL_O - sparse_attn_layout::STATS_TABLE);
static_assert(wse::allgather_requirements(5, 0, 128).counter_count == 3);

struct ThreadGroups {
    int64_t *args;
    wse::BlockGroup block;
    wse::Group group;
    const StatsTable &table;
    uint8_t *workspace;
    unsigned rank;
};

using F8 = __fp8_e4m3;
using F4 = __fp4_e2m1x2;
using BF = __bf16;

// Each QK panel has four consecutive M32 shards. Offsets count 128-byte CELLs.
using KVShard = SharedMatrixRight<BF, 32, 16>;
using LocalKV = VecTileM32<BF, KVShard::Rows, KVShard::Cols>;
using KVPanel = SharedTile<SharedMatrixRight<BF, 4 * KVShard::Rows, KVShard::Cols>>;
using RowOffsets = VecTileM32<int64_t, KVShard::Rows, 1>;
constexpr int kShardCells = KVShard::LogicalTileBytes / 128;

inline KVPanel assemble_panel(const auto &fragment, unsigned pe) {
    // Reads wait for all four contributions, including zero-filled shards.
    TileWriter<KVPanel> writer;
    TMOV<15>(writer.single<KVShard>(pe * kShardCells), fragment);
    return writer.finish();
}

inline RowOffsets row_offsets(const int32_t *positions, int first, int count, bool sequential, int64_t stride) {
    constexpr int rows = KVShard::Rows;
    const int n = count - first < rows ? count - first : rows;
    VecTileM32<int32_t, rows, 1, DYNAMIC, 1> ids(n);
    if (sequential) {
        VecTileM32<uint8_t, rows, 1, DYNAMIC, 1> lanes(n);
        static_assert(rows == 32 && decltype(lanes)::BFractal == BLayout::CubeM32);
        static_assert(decltype(ids)::BFractal == BLayout::CubeM32 && RowOffsets::BFractal == BLayout::CubeM32);
        // Each GPR holds two 32-bit planes of the lane numbers 0..31, low bit first.
        TGPR2T(lanes, 0xCCCCCCCC'AAAAAAAAULL, 0xFF00FF00'F0F0F0F0ULL, 0xFFFF0000ULL, 0);
        TCVT(ids, lanes);
        TADDS(ids, ids, first);
    } else {
        global_tensor<const int32_t, RowMajor<rows, 1>> src(positions + first);
        TLOAD(ids, src);
    }
    RowOffsets wide, offsets;
    if (n == rows) {
        TCVT(wide, ids);
    } else {
        VecTileM32<int32_t, rows, 1> negative, padded;
        TEXPANDS(negative, -1);
        TSEL(padded, UINT64_MAX << n, negative, ids);
        TCVT(wide, padded);
    }
    // Scaling -1 by the stride keeps every code byte and scale in a masked row negative.
    TMULS(offsets, wide, stride);
    return offsets;
}

template <class Packed, int HeadDim>
inline void decode_panels(KVPanel *panels, const uint8_t *pool, const RowOffsets &rows, unsigned pe) {
    constexpr bool window = std::is_same_v<Packed, F8>;
    constexpr int width = window ? 32 : 16;
    constexpr int bytes = window ? width : width / 2;
    constexpr int groups = HeadDim / width;
    constexpr int panels_per_group = width / KVPanel::Cols;
    using ByteOffsets = VecTileM32<int64_t, 32, bytes>;
    ByteOffsets columns, indices;
    TCI(columns, int64_t{0});
    TROWEXPANDADD(indices, columns, rows);
    PredicateTile<RowOffsets> scale_mask;
    PredicateTile<ByteOffsets> code_mask;
    TCMPS<CmpMode::GE>(scale_mask, rows, 0);
    TCMPS<CmpMode::GE>(code_mask, indices, 0);

    for (int group = 0; group < groups; ++group) {
        global_tensor<const Packed, RowMajor<1, width>> codes(reinterpret_cast<const Packed *>(pool + group * bytes));
        global_tensor<const BF, RowMajor<1, 1>> scales(reinterpret_cast<const BF *>(pool + groups * bytes) + group);
        VecTileM32<Packed, 32, width> packed;
        VecTileM32<BF, 32, 1> scale;
        MGATHER_MASK(packed, codes, indices, code_mask);
        MGATHER_MASK(scale, scales, rows, scale_mask);
        VecTileM32<float, 32, width> values, scaled;
        VecTileM32<float, 32, 1> factors;
        VecTileM32<BF, 32, width> decoded;
        TCVT(values, packed);
        TCVT(factors, scale);
        TROWEXPANDMUL(scaled, values, factors);
        TCVT(decoded, scaled);

        TileReader reader(decoded);
        for (int part = 0; part < panels_per_group; ++part) {
            auto fragment = reader.template read<LocalKV>(part * kShardCells);
            panels[group * panels_per_group + part] = assemble_panel(fragment, pe);
        }
    }
}

// Each query row holds 32 K16 panels. Each key tile holds one panel of
// up to 32 keys. Only the panel sum rounds to FP32 before the ordered add.
inline void cache_scores(float *scores, BF *query, const KVPanel *keys, int count) {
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
    for (int first = 0; first < count; first += 32) {
        const int rows = count - first < 32 ? count - first : 32;
        Column sums[8];
        for (auto &sum : sums)
            TEXPANDS(sum, 0.0f);
        for (int panel = 0; panel < 32; ++panel) {
            VecTileM32<BF, 32, 16, DYNAMIC, 16> k(rows);
            Keys k32(rows);
            TMOV(k, TileReader(keys[panel]).read<KVShard>(first / KVShard::Rows * kShardCells, rows, KVShard::Cols));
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
// Window QK reads Shared B as [dims,keys]. PV reads the same panels
// as [keys,dims] with local probabilities for each PE's eight heads.
template <class dtype, int HeadDim>
void sparse_attn_partial_matmul(
    float *local_stat, float *all_stats, float *out_num, dtype *q, const uint8_t *window_pool,
    const uint8_t *cache_pool, const int *positions, int count, int mode, float *sink, ThreadGroups *groups,
    unsigned root, const float *mask_row, bool split_window
) {
    static_assert(std::is_same_v<dtype, BF>);
    static_assert(HeadDim > 0 && HeadDim % 64 == 0, "HeadDim must be a multiple of 64");
    constexpr int kHeads = 16, kKeysPerBlock = KVPanel::Rows, kDimsPerBlock = KVPanel::Cols;
    constexpr int kDimBlocks = HeadDim / kDimsPerBlock;
    constexpr int kWindowRecord = HeadDim + (HeadDim / 32) * 2;
    constexpr int kCacheRecord = HeadDim / 2 + (HeadDim / 16) * 2;

    using tileQ = SharedMatrixLeft<dtype, 4 * kHeads, kDimsPerBlock>;
    using tileQShared = SharedTile<tileQ>;
    using tileP = CubeTileM16<dtype, kHeads, kKeysPerBlock>;
    using tileO = CubeAccumulatorM16<float, kHeads, kDimsPerBlock>;

    using tileMax = VecTileM16<float, kHeads, 1, kHeads, 1>;
    using tileReduce = VecTileM16<float, kHeads, kKeysPerBlock, kHeads, 1>;
    using HeadStats = VecTileM32<float, 32, 1, 8, 1>;

    using gmQ = global_tensor<dtype, RowMajor<4 * kHeads, HeadDim>>;
    using gmScore = global_tensor<float, RowMajor<kHeads, kKeysPerBlock>>;
    using gmRow = global_tensor<float, RowMajor<kHeads, 1>>;
    using gmHeadStats = global_tensor<float, RowMajor<8, 1>>;
    using itQ = global_iterator<gmQ, tileQ>;
    using gmNum = global_tensor<float, RowMajor<kHeads, HeadDim>>;
    using itNum = global_iterator<gmNum, tileO>;
    itNum num_iter(out_num);

    alignas(128) float mask[kKeysPerBlock];
    alignas(128) float reduce_stage[kHeads * kKeysPerBlock] = {};
    gmScore gReduce(reduce_stage);
    itQ gIterQ(q);

    const unsigned pe = get_pe_id();
    if (count < 0 || count > kKeysPerBlock) __builtin_trap();
    unsigned active_shards = 0;
    int valid_count = 0, extent = 0;
    for (int slot = 0; slot < kKeysPerBlock; ++slot) {
        mask[slot] = mask_row ? mask_row[slot] : (slot < count ? 0.0f : -__builtin_inff());
        if (mask[slot] == 0.0f) {
            ++valid_count;
            extent = slot + 1;
            active_shards |= 1u << (slot / KVShard::Rows);
        }
    }
    KVPanel kv[kDimBlocks];
    if (!(active_shards & (1u << pe))) {
        LocalKV zero;
        TEXPANDS(zero, BF(0));
        for (auto &panel : kv)
            panel = assemble_panel(zero, pe);
    } else {
        const int stride = mode == 0 ? kWindowRecord : kCacheRecord;
        const auto offsets = row_offsets(positions, pe * KVShard::Rows, count, mode == 2, stride);
        if (mode == 0) decode_panels<F8, HeadDim>(kv, window_pool, offsets, pe);
        else decode_panels<F4, HeadDim>(kv, cache_pool, offsets, pe);
    }

    Scores scores;
    if (mode == 0 || HeadDim != 512) {
        // Shared B stores [keys,dims]. The cooperative dot consumes it as [dims,keys].
        TEXPANDS(scores, 0.0f);
        tileQShared tq;
#pragma clang loop unroll(full)
        for (int dim_block = 0; dim_block < kDimBlocks; ++dim_block) {
            auto gq = gIterQ(0, dim_block);
            TLOAD<1>(tq, gq);
            // Accumulate panels separately to keep each K16 rounding boundary.
            Scores panel;
            TMATMUL(panel, tq, kv[dim_block]);
            TADD(scores, scores, panel);
        }
    } else {
        cache_scores(reduce_stage, q + pe * kHeads * HeadDim, kv, count);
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
    // PE0 exchanges 128 B/rank via wse::allgather (Max) and Root-first wse::gather (Mass).
    auto gather_stats = [&](int recipient) {
        const auto &tg = groups[pe];
        pipe_sync();
        tg.block.sync();
        if (pe == 0) {
            const auto &table = tg.table;
            if (recipient < 0) {
                const auto lanes = dsv41::collective_group(tg.group, table.ranks);
                wse::allgather(tg.args, lanes, table.buffers, 128u);
            } else {
                // Remote masses must not overwrite maxima while the root still reads them.
                const auto dst = static_cast<unsigned>(recipient);
                std::array<uint32_t, 5> order{};
                std::array<uint32_t, 5> r_ranks{};
                std::array<wse::CollectiveBuffer, 5> g_bufs{};
                order[0] = dst;
                unsigned pos = 1;
                for (unsigned lane = 0; lane < 5; ++lane) {
                    if (lane != dst) order[pos++] = lane;
                }
                for (unsigned lr = 0; lr < 5; ++lr) {
                    const unsigned lane = order[lr];
                    const uint32_t b = table.base(lane);
                    r_ranks[lr] = table.ranks[lane];
                    const auto req = wse::gather_requirements(5, lr, 128u);
                    g_bufs[lr] = {
                        b + static_cast<uint32_t>(sparse_attn_layout::STAT_SRC),
                        128u,
                        lr == 0 ? b + static_cast<uint32_t>(sparse_attn_layout::STAT_SCRATCH) : 0u,
                        lr == 0 ? 640u : 0u,
                        req.scratch_bytes ? b + static_cast<uint32_t>(sparse_attn_layout::STAT_SCRATCH) : 0u,
                        req.scratch_bytes,
                        req.counter_count ? b + static_cast<uint32_t>(sparse_attn_layout::MASS_NOTIFY) : 0u,
                        req.counter_count,
                    };
                }
                wse::gather(tg.args, dsv41::collective_group(tg.group, r_ranks), g_bufs, 128u);
            }
        }
        pipe_sync();
        tg.block.sync();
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
    // SWA distributes one logical tile across all five ranks.
    constexpr unsigned kRanks = 5;
    alignas(128) float peak[kHeads] = {};
    gmHeadStats sink_mem(sink);
    HeadStats initial, corrections[kRanks];
    TLOAD(initial, sink_mem);
    HeadStats maximum = initial;
    for (unsigned rank = 0; rank < kRanks; ++rank) {
        HeadStats values, next;
        load_rank_stats(values, rank);
        TMAX(next, maximum, values);
        if (!split_window) {
            HeadStats delta;
            TSUB(delta, maximum, next);
            TEXP(corrections[rank], delta);
        }
        maximum = next;
        if (rank == (split_window ? kRanks - 1 : groups[pe].rank)) {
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
    if (groups[pe].rank == root) {
        HeadStats denominator;
        if (split_window) {
            HeadStats delta;
            TSUB(delta, initial, maximum);
            TEXP(denominator, delta);
        } else {
            TEXPANDS(denominator, 1.0f);
        }
        auto *gathered = reinterpret_cast<float *>(groups[pe].workspace + sparse_attn_layout::STAT_SCRATCH);
        for (unsigned rank = 0; rank < kRanks; ++rank) {
            HeadStats mass;
            const unsigned lr = rank == root ? 0u : (rank < root ? rank + 1u : rank);
            gmHeadStats source(gathered + 32 * lr + 8 * pe);
            TLOAD(mass, source);
            if (!split_window) {
                TMUL(denominator, denominator, corrections[rank]);
                // The root reuses each consumed mass slot for the PV merge factor.
                gmHeadStats target(all_stats + 32 * rank + 8 * pe);
                TSTORE(target, corrections[rank]);
            }
            TADD(denominator, denominator, mass);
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
        tileO pv;
        TMATMUL<FixpAttr{}.transpose_b()>(pv, probability, kv[dim_block]);
        TSTORE(view, pv);
    }
}
}  // namespace sparse_attn_op
