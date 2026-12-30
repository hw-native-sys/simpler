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
#include <wse/pipe_sync.h>

#include <pto/pto-inst.hpp>
#include <type_traits>
#include <wse/collective.h>
#include "../orchestration/layout.h"

namespace sparse_attn_op {

using StatsTable = sparse_attn_layout::StatsTable;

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
using KVShard = pto::SharedMatrixRight<BF, 32, 16>;
using LocalKV = pto::VecTileM32<BF, KVShard::Rows, KVShard::Cols>;
using KVPanel = pto::SharedTile<pto::SharedMatrixRight<BF, 4 * KVShard::Rows, KVShard::Cols>>;
using RowOffsets = pto::VecTileM32<int64_t, KVShard::Rows, 1>;
constexpr int kShardCells = KVShard::LogicalTileBytes / 128;

inline KVPanel assemble_panel(const auto &fragment, unsigned pe) {
    // Reads wait for all four contributions, including zero-filled shards.
    pto::TileWriter<KVPanel> writer;
    pto::TMOV<15>(writer.single<KVShard>(pe * kShardCells), fragment);
    return writer.finish();
}

inline RowOffsets row_offsets(const int32_t *positions, int first, int count, bool sequential, int64_t stride) {
    constexpr int rows = KVShard::Rows;
    const int n = count - first < rows ? count - first : rows;
    pto::VecTileM32<int32_t, rows, 1, pto::DYNAMIC, 1> ids(n);
    if (sequential) {
        pto::VecTileM32<uint8_t, rows, 1, pto::DYNAMIC, 1> lanes(n);
        static_assert(rows == 32 && decltype(lanes)::BFractal == pto::BLayout::CubeM32);
        static_assert(
            decltype(ids)::BFractal == pto::BLayout::CubeM32 && RowOffsets::BFractal == pto::BLayout::CubeM32
        );
        // Each GPR holds two 32-bit planes of the lane numbers 0..31, low bit first.
        pto::TGPR2T(lanes, 0xCCCCCCCC'AAAAAAAAULL, 0xFF00FF00'F0F0F0F0ULL, 0xFFFF0000ULL, 0);
        pto::TCVT(ids, lanes);
        pto::TADDS(ids, ids, first);
    } else {
        pto::global_tensor<const int32_t, pto::RowMajor<rows, 1>> src(positions + first);
        pto::TLOAD(ids, src);
    }
    RowOffsets wide, offsets;
    if (n == rows) {
        pto::TCVT(wide, ids);
    } else {
        pto::VecTileM32<int32_t, rows, 1> negative, padded;
        pto::TEXPANDS(negative, -1);
        pto::TSEL(padded, UINT64_MAX << n, negative, ids);
        pto::TCVT(wide, padded);
    }
    // Scaling -1 by the stride keeps every code byte and scale in a masked row negative.
    pto::TMULS(offsets, wide, stride);
    return offsets;
}

template <class Packed, int HeadDim>
inline void decode_panels(KVPanel *panels, const uint8_t *pool, const RowOffsets &rows, unsigned pe) {
    constexpr bool window = std::is_same_v<Packed, F8>;
    constexpr int width = window ? 32 : 16;
    constexpr int bytes = window ? width : width / 2;
    constexpr int groups = HeadDim / width;
    constexpr int panels_per_group = width / KVPanel::Cols;
    using ByteOffsets = pto::VecTileM32<int64_t, 32, bytes>;
    ByteOffsets columns, indices;
    pto::TCI(columns, int64_t{0});
    pto::TROWEXPANDADD(indices, columns, rows);
    pto::PredicateTile<RowOffsets> scale_mask;
    pto::PredicateTile<ByteOffsets> code_mask;
    pto::TCMPS<pto::CmpMode::GE>(scale_mask, rows, 0);
    pto::TCMPS<pto::CmpMode::GE>(code_mask, indices, 0);

    for (int group = 0; group < groups; ++group) {
        pto::global_tensor<const Packed, pto::RowMajor<1, width>> codes(
            reinterpret_cast<const Packed *>(pool + group * bytes)
        );
        pto::global_tensor<const BF, pto::RowMajor<1, 1>> scales(
            reinterpret_cast<const BF *>(pool + groups * bytes) + group
        );
        pto::VecTileM32<Packed, 32, width> packed;
        pto::VecTileM32<BF, 32, 1> scale;
        pto::MGATHER_MASK(packed, codes, indices, code_mask);
        pto::MGATHER_MASK(scale, scales, rows, scale_mask);
        pto::VecTileM32<float, 32, width> values, scaled;
        pto::VecTileM32<float, 32, 1> factors;
        pto::VecTileM32<BF, 32, width> decoded;
        pto::TCVT(values, packed);
        pto::TCVT(factors, scale);
        pto::TROWEXPANDMUL(scaled, values, factors);
        pto::TCVT(decoded, scaled);

        pto::TileReader reader(decoded);
        for (int part = 0; part < panels_per_group; ++part) {
            auto fragment = reader.template read<LocalKV>(part * kShardCells);
            panels[group * panels_per_group + part] = assemble_panel(fragment, pe);
        }
    }
}

// Each query row holds 32 K16 panels. Each key tile holds one panel of
// up to 32 keys. Only the panel sum rounds to FP32 before the ordered add.
inline void cache_scores(float *scores, BF *query, const KVPanel *keys, int count) {
    using Query = pto::VecTileM32<float, 32, 16>;
    using Keys = pto::VecTileM32<float, 32, 16, pto::DYNAMIC, 16>;
    using Column = pto::VecTileM32<float, 32, 1>;
    Query heads[8];
    for (int head = 0; head < 8; ++head) {
        pto::VecTileM32<BF, 32, 16> q;
        pto::global_tensor<BF, pto::RowMajor<32, 16>> src(query + head * 512);
        pto::TLOAD(q, src);
        pto::TCVT(heads[head], q);
    }
    for (int first = 0; first < count; first += 32) {
        const int rows = count - first < 32 ? count - first : 32;
        Column sums[8];
        for (auto &sum : sums)
            pto::TEXPANDS(sum, 0.0f);
        for (int panel = 0; panel < 32; ++panel) {
            pto::VecTileM32<BF, 32, 16, pto::DYNAMIC, 16> k(rows);
            Keys k32(rows);
            pto::TMOV(
                k, pto::TileReader(keys[panel]).read<KVShard>(first / KVShard::Rows * kShardCells, rows, KVShard::Cols)
            );
            pto::TCVT(k32, k);
            pto::VecTileM32<int32_t, 1, 16> index;
            pto::TEXPANDS(index, panel);
            for (int head = 0; head < 8; ++head) {
                pto::VecTileM32<float, 1, 16> q;
                pto::TGATHER(q, heads[head], index);
                Keys products(rows);
                pto::TCOLEXPANDMUL(products, k32, q);
                pto::VecTileM32<double, 32, 16, pto::DYNAMIC, 16> wide(rows);
                pto::VecTileM32<double, 32, 1, pto::DYNAMIC, 1> partial(rows);
                pto::VecTileM32<float, 32, 1, pto::DYNAMIC, 1> rounded(rows);
                pto::TCVT(wide, products);
                pto::TROWSUM(partial, wide);
                pto::TCVT(rounded, partial);
                pto::TADD(sums[head], sums[head], rounded, 1, rows);
            }
        }
        // M32 key rows are contiguous in SRAM. The M16 consumer uses head rows.
        for (int head = 0; head < 8; ++head) {
            pto::global_tensor<float, pto::RowMajor<32, 1>> dst(scores + head * 128 + first);
            pto::TSTORE(dst, pto::TileReader(sums[head]).read<Column>(0, rows, 1));
        }
    }
}

using Scores = pto::CubeAccumulatorM16<float, 16, 128>;

// The eight columns are independent FP32 sums. Only complete groups
// participate in the balanced tree. The remaining terms follow it in order.
inline float softmax_mass(const float *parts, const float *tail, int count) {
    float total = ((parts[0] + parts[1]) + (parts[2] + parts[3])) + ((parts[4] + parts[5]) + (parts[6] + parts[7]));
    for (int i = 0; i < count; ++i)
        total += tail[i];
    return total;
}

inline void dense_masses(float *dest, const Scores &scores, int count) {
    using Group = pto::VecTileM16<float, 16, 8, 8, 8>;
    pto::TileReader reader(scores);
    Group sums;
    pto::TEXPANDS(sums, 0.0f);
    for (auto group : reader.fragments<Group>(count / 8))
        pto::TADD(sums, sums, group);
    alignas(128) float parts[8][8], tail[8][8];
    pto::global_tensor<float, pto::RowMajor<8, 8>> dst(parts[0]);
    pto::TSTORE(dst, sums);
    const int remaining = count % 8;
    if (remaining) {
        pto::global_tensor<float, pto::RowMajor<8, 8>> rest(tail[0]);
        pto::TSTORE(rest, reader.read<Group>((count / 8) * (Group::LogicalTileBytes / 128), 8, remaining));
    }
    for (int head = 0; head < 8; ++head)
        dest[head] = softmax_mass(parts[head], tail[head], remaining);
}

inline void sparse_masses(float *dest, const Scores &scores, float *scratch, const float *mask, int extent) {
    int live[128], count = 0;
    for (int i = 0; i < extent; ++i)
        if (mask[i] == 0.0f) live[count++] = i;
    pto::global_tensor<float, pto::RowMajor<8, 128>> dst(scratch);
    pto::TSTORE(dst, pto::TileReader(scores).read<Scores>(0, 8, 128));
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

    using tileQ = pto::SharedMatrixLeft<dtype, 4 * kHeads, kDimsPerBlock>;
    using tileQShared = pto::SharedTile<tileQ>;
    using tileP = pto::CubeTileM16<dtype, kHeads, kKeysPerBlock>;
    using tileO = pto::CubeAccumulatorM16<float, kHeads, kDimsPerBlock>;

    using tileMax = pto::VecTileM16<float, kHeads, 1, kHeads, 1>;
    using tileReduce = pto::VecTileM16<float, kHeads, kKeysPerBlock, kHeads, 1>;
    using HeadStats = pto::VecTileM32<float, 32, 1, 8, 1>;

    using gmQ = pto::global_tensor<dtype, pto::RowMajor<4 * kHeads, HeadDim>>;
    using gmScore = pto::global_tensor<float, pto::RowMajor<kHeads, kKeysPerBlock>>;
    using gmRow = pto::global_tensor<float, pto::RowMajor<kHeads, 1>>;
    using gmHeadStats = pto::global_tensor<float, pto::RowMajor<8, 1>>;
    using itQ = pto::global_iterator<gmQ, tileQ>;
    using gmNum = pto::global_tensor<float, pto::RowMajor<kHeads, HeadDim>>;
    using itNum = pto::global_iterator<gmNum, tileO>;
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
        pto::TEXPANDS(zero, BF(0));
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
        pto::TEXPANDS(scores, 0.0f);
        tileQShared tq;
#pragma clang loop unroll(full)
        for (int dim_block = 0; dim_block < kDimBlocks; ++dim_block) {
            auto gq = gIterQ(0, dim_block);
            pto::TLOAD<1>(tq, gq);
            // Accumulate panels separately to keep each K16 rounding boundary.
            Scores panel;
            pto::TMATMUL(panel, tq, kv[dim_block]);
            pto::TADD(scores, scores, panel);
        }
    } else {
        cache_scores(reduce_stage, q + pe * kHeads * HeadDim, kv, count);
        pto::TLOAD(scores, gReduce);
    }
    pto::TMULS(scores, scores, 1.0f / 22.627416997969522f);  // 1/sqrt(512)
    pto::global_tensor<float, pto::RowMajor<1, kKeysPerBlock>> maskView(mask);
    pto::VecTileM16<float, 1, kKeysPerBlock> maskTile;
#ifndef DSV41_C2_REUSE_MLA
    pto::TLOAD(maskTile, maskView);
    pto::TCOLEXPANDADD(scores, scores, maskTile);
#endif

    // Each PE owns eight real heads. Publish one 32-head vector per rank;
    // PE0 exchanges 128 B/rank via wse::allgather (Max) and Root-first wse::gather (Mass).
    auto gather_stats = [&](bool maximum) {
        const auto &tg = groups[pe];
        pipe_sync();
        tg.group.sync();
        if (pe == 0) {
            const auto &table = tg.table;
            if (maximum) {
                wse::allgather(tg.args, table.lanes.group, table.lanes.buffers, 128u);
            } else {
                // Remote masses must not overwrite maxima while the root still reads them.
                wse::gather(tg.args, table.mass.group, table.mass.buffers, 128u);
            }
        }
        pipe_sync();
        tg.group.sync();
    };
    auto load_rank_stats = [&](HeadStats &values, unsigned rank) {
        gmHeadStats source(all_stats + 32 * rank + 8 * pe);
        pto::TLOAD(values, source);
    };
    tileReduce reduce;
    // A5 includes padded zeros in partial tile peaks, but never in the mass.
    pto::TROWMAX(reduce, scores);
#ifdef DSV41_C2_REUSE_MLA
    pto::TLOAD(maskTile, maskView);
    pto::TCOLEXPANDADD(scores, scores, maskTile);
#endif
    pto::TSTORE(gReduce, reduce);
    for (unsigned r = 0; r < 8; ++r)
        local_stat[8 * pe + r] = valid_count ? reduce_stage[r * kKeysPerBlock] : -__builtin_inff();
    gather_stats(true);
    // SWA distributes one logical tile across all five ranks.
    constexpr unsigned kRanks = 5;
    alignas(128) float peak[kHeads] = {};
    gmHeadStats sink_mem(sink);
    HeadStats initial, corrections[kRanks];
    pto::TLOAD(initial, sink_mem);
    HeadStats maximum = initial;
    for (unsigned rank = 0; rank < kRanks; ++rank) {
        HeadStats values, next;
        load_rank_stats(values, rank);
        pto::TMAX(next, maximum, values);
        if (!split_window) {
            HeadStats delta;
            pto::TSUB(delta, maximum, next);
            pto::TEXP(corrections[rank], delta);
        }
        maximum = next;
        if (rank == (split_window ? kRanks - 1 : groups[pe].rank)) {
            gmHeadStats prefix_mem(peak);
            pto::TSTORE(prefix_mem, maximum);
        }
    }
    tileMax peak_tile;
    gmRow peak_mem(peak);
    pto::TLOAD(peak_tile, peak_mem);
    pto::TROWEXPANDSUB(scores, scores, peak_tile);
    pto::TEXP(scores, scores);
    if (valid_count == extent) dense_masses(local_stat + 8 * pe, scores, valid_count);
    else sparse_masses(local_stat + 8 * pe, scores, reduce_stage, mask, extent);
    gather_stats(false);
    if (groups[pe].rank == root) {
        HeadStats denominator;
        if (split_window) {
            HeadStats delta;
            pto::TSUB(delta, initial, maximum);
            pto::TEXP(denominator, delta);
        } else {
            pto::TEXPANDS(denominator, 1.0f);
        }
        for (unsigned rank = 0; rank < kRanks; ++rank) {
            HeadStats mass;
            const auto *masses = reinterpret_cast<float *>(groups[pe].workspace + sparse_attn_layout::STAT_SCRATCH);
            gmHeadStats src(masses + groups[pe].table.gathered_rank[rank] * 32 + 8 * pe);
            pto::TLOAD(mass, src);
            if (!split_window) {
                pto::TMUL(denominator, denominator, corrections[rank]);
                // The root reuses each consumed mass slot for the PV merge factor.
                gmHeadStats target(all_stats + 32 * rank + 8 * pe);
                pto::TSTORE(target, corrections[rank]);
            }
            pto::TADD(denominator, denominator, mass);
        }
        // The initial numerator is zero, so rank zero needs no correction slot.
        gmHeadStats result(all_stats + 8 * pe);
        pto::TSTORE(result, denominator);
    }
    tileP probability;
    pto::TCVT(probability, scores);
#pragma clang loop unroll(full)
    for (int dim_block = 0; dim_block < kDimBlocks; ++dim_block) {
        auto view = num_iter(0, dim_block);
        tileO pv;
        pto::TMATMUL<pto::FixpAttr{}.transpose_b()>(pv, probability, kv[dim_block]);
        pto::TSTORE(view, pv);
    }
}
}  // namespace sparse_attn_op

using BF = __bf16;

using Vec = pto::VecTileM32<float, 1, 32>;
using Mem = pto::global_tensor<float, pto::RowMajor<1, 32>>;
using BFVec = pto::VecTileM32<BF, 1, 32>;
using BFMem = pto::global_tensor<BF, pto::RowMajor<1, 32>>;

static void merge_sparse_attn(
    float *all_stats, float *gathered_o, BF *output, unsigned root, bool split_window,
    sparse_attn_op::ThreadGroups *groups
) {
    const unsigned pe = get_pe_id();
    const auto &tg = groups[pe];
    const auto &table = tg.table;
    // Publish PV completion before reusing the relay rows.
    if (pe == 0) wse::allgather(tg.args, table.sync.group, table.sync.buffers, 4u);
    pipe_sync();
    tg.block.sync();

    for (unsigned rd = 0; rd < 8; ++rd) {
        const unsigned first = 4 * rd;
        if (pe == 0)
            wse::gather(tg.args, table.output[rd].group, table.output[rd].buffers, sparse_attn_layout::ROUND_BYTES);
        pipe_sync();
        tg.group.sync();
        if (tg.rank == root) {
            Vec denominator;
            pto::TEXPANDS(denominator, all_stats[first + pe]);
            for (unsigned k = 0; k < 512; k += 32) {
                Vec total;
                pto::TEXPANDS(total, 0.0f);
                for (unsigned rank = 0; rank < 5; ++rank) {
                    const unsigned lr = table.gathered_rank[rank];
                    auto *contribution = gathered_o + lr * 4 * 512;
                    Mem src(contribution + pe * 512 + k);
                    Vec part;
                    pto::TLOAD(part, src);
                    if (!split_window && rank) pto::TMULS(total, total, all_stats[rank * 32 + first + pe]);
                    pto::TADD(total, total, part);
                }
                pto::TDIV(total, total, denominator);
                BFVec result;
                pto::TCVT(result, total);
                BFMem dest(output + (first + pe) * 512 + k);
                pto::TSTORE(dest, result);
            }
        }
        if (rd + 1 < 8) {
            pipe_sync();
            tg.group.sync();
            if (pe == 0) {
                // Reuse the gather landing only after all four root PEs have consumed it.
                wse::broadcast(tg.args, table.release.group, table.release.buffers, 4u);
            }
            pipe_sync();
            tg.block.sync();
        }
    }
    pipe_sync();
}

static void execute(
    BF *query, const BF *query_src, float *sink, const int32_t *positions, uint32_t count, uint32_t mode,
    float *all_stats, float *partial_o, float *gathered_o, BF *output, const uint8_t *window_pool,
    const uint8_t *cache_pool, unsigned root, const float *mask_row, bool split_window,
    sparse_attn_op::ThreadGroups *groups
) {
    const unsigned pe = get_pe_id();
    if (query_src) {
        // Expand the compact query in local SRAM.
        const uint64_t a = 8192ull * pe / 4, b = 8192ull * (pe + 1) / 4;
        for (unsigned group = 0; group < 4; ++group) {
            peer::copy_bytes(
                reinterpret_cast<uint8_t *>(query + group * 16 * 512) + a,
                reinterpret_cast<const uint8_t *>(query_src + group * 8 * 512) + a, b - a
            );
        }
        pipe_sync();
        groups[pe].block.sync();
    }
    auto *local_stat = reinterpret_cast<float *>(groups[pe].workspace + sparse_attn_layout::STAT_SRC);
    sparse_attn_op::sparse_attn_partial_matmul<BF, 512>(
        local_stat, all_stats, partial_o + 16 * pe * 512, query, window_pool, cache_pool, positions, count, mode, sink,
        groups, root, mask_row, split_window
    );
    pipe_sync();
    groups[pe].block.sync();
    merge_sparse_attn(all_stats, gathered_o, output, root, split_window, groups);
    pipe_sync();
}

#include "tensor.h"

namespace {
uint64_t sparse_bytes(int64_t value) { return reinterpret_cast<const Tensor *>(value)->nbytes(); }

template <class T>
T *sparse_tensor(int64_t value) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(value);
    return reinterpret_cast<T *>(tensor.buffer.addr + tensor.start_offset * get_element_size(tensor.dtype));
}

unsigned deliver_cache(
    int64_t *args, const uint64_t *meta, const sparse_attn_layout::PairExchange &pair_ex, uint8_t *local, unsigned lane,
    unsigned pe, const wse::BlockGroup &block
) {
    using namespace sparse_attn_layout;
    unsigned length = meta[5];
    const unsigned first = 128 * (lane - 1);
    const unsigned visible = meta[6] >> 18;
    const bool primary = meta[6] & 4;
    const bool dynamic = meta[7] == 2;
    const bool segment = meta[2] == 1 && !dynamic;
    if (!length) return 0;
    auto pair = wse::init_group(args, static_cast<unsigned>(args[PAIR_IDS]) >> 8);
    pipe_sync();
    pair.sync();
    if (dynamic) {
        const auto total = *sparse_tensor<uint32_t>(args[ROW_IDS]);
        if (total > visible) __builtin_trap();
        length = total <= first ? 0 : total - first < 128 ? total - first : 128;
        if (!pe) *sparse_tensor<uint32_t>(args[3]) = length;
    }
    if (primary && length) {
        const bool roots = args[BLOCK_FLAGS] & 24u;
        const unsigned skip = roots ? unsigned(!first) : segment ? 0 : 1 + first;
        if ((!roots && sparse_bytes(args[ROW_IDS]) < 4 * (skip + length)) ||
            sparse_bytes(args[PAGES_OR_RESULT]) != 4 * meta[3] || sparse_bytes(args[DATA]) != meta[4] * 320)
            __builtin_trap();
        const auto *indices =
            (roots ? reinterpret_cast<uint32_t *>(
                         (args[BLOCK_FLAGS] & 16u) ? sparse_tensor<uint8_t>(args[0]) + PARTIAL_O : local + 128 * 320
                     ) :
                     sparse_tensor<uint32_t>(args[ROW_IDS])) +
            skip;
        if (roots && !first && indices[-1] != (visible < 512 ? visible : 512)) __builtin_trap();
        const auto *pages = sparse_tensor<uint32_t>(args[PAGES_OR_RESULT]);
        const auto *pool = sparse_tensor<uint8_t>(args[DATA]);
        for (unsigned j = length < 4 ? 0 : pe; j < length; j += length < 4 ? 1 : 4) {
            const uint32_t id = indices[j];
            if ((meta[2] == 2 && id >= visible) || id / 128 >= meta[3]) __builtin_trap();
            const uint64_t source = uint64_t(pages[id / 128]) * 128 + id % 128;
            if (source >= meta[4]) __builtin_trap();
            const uint64_t dst_off = uint64_t(j) * 320;
            const uint64_t first_b = length < 4 ? 320ull * pe / 4 : 0;
            const uint64_t end_b = length < 4 ? 320ull * (pe + 1) / 4 : 320;
            peer::copy_bytes(local + dst_off + first_b, pool + source * 320 + first_b, end_b - first_b);
        }
    }
    pipe_sync();
    block.sync();
    if (length && !pe) {
        if (primary) {
            wse::AllToAllVSend send = pair_ex.send;
            send.bytes = 320u * length;
            wse::alltoallv(args, pair_ex.group, &send, 1, {0, 0});
        } else {
            wse::alltoallv(args, pair_ex.group, nullptr, 0, {pair_ex.notify_offset, 320u * length});
        }
    }
    pipe_sync();
    pair.sync();

    return dynamic ? *sparse_tensor<uint32_t>(args[3]) : length;
}
}  // namespace

static void execute_sparse_attn_native(int64_t *args) {
    using namespace sparse_attn_layout;
    const uint64_t flags = args[BLOCK_FLAGS];
    if (flags & 2u) {
        if (!get_pe_id(args)) {
            const uint32_t core = (flags >> 16) & 255, device = flags >> 32;
            const unsigned count = (flags >> 8) & 255;
            // Every declared source byte belongs to exactly one transfer.
            uint64_t live = 0;
            const bool relay = flags & 32u;
            const auto *base = sparse_tensor<uint8_t>(args[0]);
            for (unsigned i = 0; i < 9; ++i) {
                if ((!relay || i < 10 - count) && sparse_tensor<uint8_t>(args[i]) != base + live) __builtin_trap();
                live += sparse_bytes(args[i]);
            }
            if (!relay && live != 4 * (1 + *reinterpret_cast<const uint32_t *>(base))) __builtin_trap();
            unsigned used = 0;
            for (unsigned i = 0; i < count; ++i) {
                const uint64_t a = args[BLOCK_FLAGS + 1 + 2 * i], b = args[BLOCK_FLAGS + 2 + 2 * i];
                const uint32_t src = a, dst = a >> 32, bytes = b & 0xffffffu, notify = (b >> 24) & 0x7ffffffu,
                               peer = b >> 51;
                if (used + bytes > live) __builtin_trap();
                used += bytes;
                wse::CollectiveGroup<2> pair{0u, {{{device, core}, {device, peer}}}};
                const wse::AllToAllVSend send{1, src, dst, bytes, notify};
                wse::alltoallv(args, pair, &send, 1, {0, 0});
            }
            if (used != live) __builtin_trap();
        }
        pipe_sync();
        return;
    }
    auto *workspace = sparse_tensor<uint8_t>(args[0]);
    const auto *meta = sparse_tensor<uint64_t>(args[2]);
    const unsigned pe = get_pe_id(args);
    const unsigned rank = get_block_idx(args) % HEAD_CORES;
    const bool primary = meta[6] & 4;
    const bool separate = meta[2] == 1 && rank && meta[5];
    const bool roots = args[BLOCK_FLAGS] & 8u;
    auto *partial = (separate || (roots && !rank)) ? workspace + PARTIAL_O : sparse_tensor<uint8_t>(args[8]);
    auto *query = reinterpret_cast<BF *>(workspace + QUERY);
    const bool relay = flags & 4u;
    auto *query_src = relay ? nullptr : sparse_tensor<BF>(args[1]);
    if (!meta[0]) {
        query = query_src;
        query_src = nullptr;
    }
    auto block = wse::init_block_group(args);
    auto barrier = wse::init_group(args, args[REDUCTION_ID]);
    auto publication = wse::init_group(args, args[PAIR_IDS] & 255);
    const auto &tables = *reinterpret_cast<const StatsTable *>(workspace + STATS_TABLE);
    sparse_attn_op::ThreadGroups groups[4] = {
        {args, block, barrier, tables, workspace, rank},
        {args, block, barrier, tables, workspace, rank},
        {args, block, barrier, tables, workspace, rank},
        {args, block, barrier, tables, workspace, rank}
    };
    if (!pe) {
        const auto &ext = *reinterpret_cast<const ExtRecvTable *>(workspace + DELIVERY_EXT_INFO);
        for (unsigned i = 0; i < ext.count; ++i) {
            const auto &e = ext.entries[i];
            wse::CollectiveGroup<2> pair{1u, {{{ext.device, e.src_core}, {ext.device, ext.local_core}}}};
            wse::alltoallv(args, pair, nullptr, 0u, {e.notify_offset, e.bytes});
        }
        if (args[BLOCK_FLAGS] & 4u) {
            for (unsigned part = 3; part >= 1; --part)
                peer::copy_bytes(workspace + QUERY + part * 16384, workspace + QUERY + part * 8192, 8192);
        }
        const auto *plan = workspace + DELIVERY + 64;
        const auto &hdr = *reinterpret_cast<const wse::CollectiveGroup<80> *>(plan);
        const auto send_count = *reinterpret_cast<const uint32_t *>(plan + sizeof(hdr));
        const auto &recv = *reinterpret_cast<const wse::AllToAllVReceive *>(plan + sizeof(hdr) + 4);
        const auto *sends = reinterpret_cast<const wse::AllToAllVSend *>(plan + sizeof(hdr) + 12);
        if (send_count || recv.remote_bytes) wse::alltoallv(args, hdr, sends, send_count, recv);
    }
    pipe_sync();
    block.sync();

    auto *cache = separate ? sparse_tensor<uint8_t>(args[8]) : partial;
    unsigned count = meta[5];
    const bool swa = !meta[2];
    const bool dynamic = meta[7] == 2 && rank && count;
    if (rank && !swa) count = deliver_cache(args, meta, tables.pair, cache, rank, pe, block);
    // Every sink slice carries only the PE rows that read it.
    auto *sink = sparse_tensor<float>(args[SINK]);
    if (relay)
        sink = pe == 0 ? sparse_tensor<float>(args[1]) :
               pe == 1 ? sink :
                         sparse_tensor<float>(args[DATA]) + 8 * (pe - 2);
    else if (swa && meta[3])
        sink = pe < 2          ? sink + 8 * pe :
               rank && pe == 3 ? sparse_tensor<float>(args[PAGES_OR_RESULT]) :
                                 sparse_tensor<float>(args[DATA]) + 8 * (pe - 2);
    else if ((args[BLOCK_FLAGS] & 24u) && primary)
        sink = sparse_tensor<float>(args[pe < 2 ? SINK : ROW_IDS]) + 8 * (pe % 2);
    else if (!rank || primary) sink += 8 * pe;
    else if (swa) sink = sparse_tensor<float>(args[pe < 2 ? SINK : PAGES_OR_RESULT]) + 8 * (pe % 2);
    else if (dynamic) sink = pe < 2 ? sink + 8 * pe : sparse_tensor<float>(args[pe == 2 ? DATA : PAGES_OR_RESULT]);
    else sink = sparse_tensor<float>(args[SINK + pe]);
    const bool packed = swa && meta[6];
    if (packed) cache = sparse_tensor<uint8_t>(args[DATA]);
    const bool window = swa || !rank;
    const int32_t *positions = window ? sparse_tensor<int32_t>(args[ROW_IDS]) : nullptr;
    // K221 slots stay in physical order on input. The two possible rows arrive in first-use order.
    alignas(128) int32_t compact[128];
    if (relay) {
        int32_t first = -1;
        for (unsigned i = 0; i < 128; ++i) {
            const int32_t id = positions[i];
            if (first < 0 && id >= 0) first = id;
            compact[i] = id < 0 ? -1 : int(id != first);
        }
        positions = compact;
    }
    execute(
        query, query_src, sink, positions, count,
        packed ? 1 :
        window ? 0 :
                 2,
        reinterpret_cast<float *>(workspace + ALL_STATS), reinterpret_cast<float *>(partial),
        rank ? nullptr : reinterpret_cast<float *>(partial + GATHERED_O - PARTIAL_O),
        rank ? nullptr : sparse_tensor<BF>(args[PAGES_OR_RESULT]),
        relay  ? partial :
        window ? sparse_tensor<uint8_t>(args[DATA]) :
                 nullptr,
        cache, 0, dynamic ? nullptr : sparse_tensor<float>(args[3]), swa && !meta[4], groups
    );
    publication.sync();
}

extern "C" void execute_sparse_attn(int64_t *args) {
    operator_linx::invoke(args, [&] {
        execute_sparse_attn_native(args);
    });
}
extern "C" void kernel_entry(int64_t *args) { execute_sparse_attn(args); }
