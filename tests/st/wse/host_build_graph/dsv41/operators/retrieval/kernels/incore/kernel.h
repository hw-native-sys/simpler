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

#include "../../../../kernels/incore/kernel.h"
#include "../orchestration/layout.h"
#include <pto/pto-inst.hpp>

namespace dsv41_qli_topk {
using namespace pto;
// A physical core owns one sequence shard and ALL 32 heads.
// K[128 tokens,128 D] @ Q[32 heads,128 D]^T -> [128 tokens,32 heads].
// Each PE keeps its own [32 tokens,32 heads] result in Local CUBE_M32.
using HeadVector = VecTileM32<__bf16, 32, 2, 32, 1>;

struct QueryTile {
    SharedTile<SharedMatrixRight<__fp4_e2m1x2, 32, 128>> payload;
    SharedTile<SharedMatrixRight<__fp8_e8m0, 32, 32, 32, 4>> scales;
    HeadVector weights;

    void load(uint8_t *records, const __bf16 *head_weights) {
        // FP4 GM row stride counts logical nibbles: a Q record is 68 bytes.
        global_tensor<__fp4_e2m1x2, RowMajor<32, 136>> gq(reinterpret_cast<__fp4_e2m1x2 *>(records));
        global_tensor<__fp8_e8m0, RowMajor<32, 68>> gqs(reinterpret_cast<__fp8_e8m0 *>(records + 64));
        global_tensor<const __bf16, RowMajor<32, 1>> gw(head_weights);
        SharedTile<SharedMatrixRight<__bf16, 32, 1>> shared_weights;
        TLOAD<1>(payload, gq);
        TLOAD<1>(scales, gqs);
        TLOAD<1>(shared_weights, gw);
        TMOV(weights, shared_weights);
    }
};

// The caller pads each K block to 128 tokens and reuses Q for the whole stripe.
inline void
compute_scores(__bf16 *scores, QueryTile &q, uint8_t *k_payload, uint8_t *k_scale, unsigned pe, unsigned rows) {
    using Head = CubeAccumulatorM32<float, 32, 1>;
    SharedTile<SharedMatrixLeft<__fp4_e2m1x2, 128, 128>> key_payload;
    SharedTile<SharedMatrixLeft<__fp8_e8m0, 128, 32, 128, 4>> key_scales;
    global_tensor<__fp4_e2m1x2, RowMajor<128, 128>> gk(reinterpret_cast<__fp4_e2m1x2 *>(k_payload));
    global_tensor<__fp8_e8m0, RowMajor<128, 4>> gks(reinterpret_cast<__fp8_e8m0 *>(k_scale));
    TLOAD<1>(key_payload, gk);
    TLOAD<1>(key_scales, gks);
    CubeAccumulatorM32<float, 32, 32> product;
    TMATMUL_MX<3>(product, key_payload, key_scales, q.payload, q.scales, fixp::keep_acc().relu());
    TileReader heads(product);
    HeadVector weighted_scores;
    TEXPANDS(weighted_scores, (__bf16)0.0f);
    // Broadcast the selected head across 32 tokens, preserving BF16 FMA order.
    for (int head = 0; head < 32; ++head) {
        auto cell = heads.template read<Head>(head);
        HeadVector positive, weight;
        VecTileM32<int32_t, 32, 1> controls;
        TCVT(positive, cell);
        TEXPANDS(controls, head);
        TSHUF(weight, q.weights, controls, 3ull | (4ull << 8));
        TFMA(weighted_scores, positive, weight, weighted_scores);
    }
    if (rows <= pe * 32) return;
    const unsigned valid = rows - pe * 32;
    global_tensor<__bf16, RowMajor<32, 1>> score_output(scores + pe * 32);
    if (valid >= 32) {
        TSTORE(score_output, weighted_scores);
    } else {
        VecTileM32<__bf16, 32, 2, DYNAMIC, 1> tail(valid);
        TMOV(tail, weighted_scores);
        TSTORE(score_output, tail);
    }
}
}  // namespace dsv41_qli_topk

#include <pto/pto-inst.hpp>
#include <cstdint>
#include <climits>

// Exact non-NaN BF16 selection (including infinities). All score/index data movement, comparisons,
// counting, compaction and output ordering use TileOP. Scalar code sees only
// per-tile counts and controls the threshold search. Global indices must be
// unique, nonnegative int32 values. No input/output padding is required.
namespace qli_topk_bf16 {
using namespace pto;
constexpr int kTile = 512;
// Storage capacity is shared by the independent 2048-block candidate adapter.
// The QLI Plan and its communication packet retain their 512-entry contract.
constexpr int kMaxK = 2048;
using C32 = VecTileM32<int32_t, 32, 1>;
using P32 = PredicateTile<C32>;
inline constexpr int32_t lanes[32] = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
                                      16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};
template <int Capacity>
struct Scratch {
    static_assert(Capacity > 0);
    alignas(512) uint16_t keys[Capacity + 32];
    alignas(512) int32_t global[Capacity + 32];
    alignas(512) int32_t raw[Capacity + 32];
    alignas(512) int32_t selected_index[kMaxK + 32];
    alignas(512) int32_t selected_raw[kMaxK + 32];
    alignas(512) int32_t sorted_raw[kMaxK + 32];
    int32_t slots;
    static constexpr int capacity = Capacity;
};
inline int min_i(int a, int b) { return a < b ? a : b; }

inline __attribute__((always_inline)) C32 load32(const int32_t *p) {
    C32 t;
    global_tensor<int32_t, RowMajor<32, 1>> g(p);
    TLOAD(t, g);
    return t;
}
template <class I>
inline __attribute__((always_inline)) void scatter32(int32_t *p, I &data, I &byte_offset, PredicateTile<I> &mask) {
    global_tensor<int32_t, RowMajor<kMaxK + 32, 1>> g(p);
    MSCATTER_MASK(g, data, byte_offset, mask);
}

// Full blocks reinterpret the contiguous sequence as a 32x16 GM rectangle.
// The remainder uses one-column M32, with dynamic valid rows in the final cell;
// no score/index input padding or scalar element processing is required.
template <int Columns, int C>
inline void prepare_tile(const __bf16 *input, const int32_t *indices, int p, int rows, Scratch<C> &s, bool retain_raw) {
    using I = VecTileM32<int32_t, 32, Columns, DYNAMIC, Columns>;
    using U = VecTileM32<uint16_t, 32, (Columns < 2 ? 2 : Columns), DYNAMIC, Columns>;
    U bits(rows), magnitude(rows), negative(rows), key(rows), zero(rows);
    PredicateTile<U> mask(rows, Columns);
    global_tensor<uint16_t, RowMajor<32, Columns>> in(reinterpret_cast<const uint16_t *>(input) + p), out(s.keys + p);
    TLOAD(bits, in);
    if (retain_raw) {
        // Preserve payload bits, including the sign of zero, before key canonicalization.
        I value(rows);
        TCVT(value, bits);
        global_tensor<int32_t, RowMajor<32, Columns>> raw(s.raw + p);
        TSTORE(raw, value);
    }
    // Key math stays U16, preserving two integer lanes per M32 CELL column pair.
    TANDS(magnitude, bits, uint16_t(0x7fff));
    TCMPS<CmpMode::EQ>(mask, magnitude, uint16_t(0));
    TEXPANDS(zero, uint16_t(0));
    TSEL(bits, mask, zero, bits);
    TNOT(negative, bits);
    TORS(key, bits, uint16_t(0x8000));
    TANDS(magnitude, bits, uint16_t(0x8000));
    TCMPS<CmpMode::NE>(mask, magnitude, uint16_t(0));
    TSEL(key, mask, negative, key);
    TSTORE(out, key);
    if (indices) {
        I index(rows);
        global_tensor<int32_t, RowMajor<32, Columns>> from(indices + p), to(s.global + p);
        TLOAD(index, from);
        TSTORE(to, index);
    }
}

template <int C>
inline void prepare_partition(
    const __bf16 *input, const int32_t *indices, int n, int base, Scratch<C> &s, int pe, int participants,
    bool retain_raw
) {
    const int bulk = n / kTile * kTile;
    for (int p = pe * kTile; p < bulk; p += participants * kTile)
        prepare_tile<16>(input, indices, p, 32, s, retain_raw);
    for (int p = bulk + pe * 32; p < n; p += participants * 32)
        prepare_tile<1>(input, indices, p, min_i(32, n - p), s, retain_raw);
    if (!indices)
        for (int p = pe * 32; p < n; p += participants * 32) {
            using I = VecTileM32<int32_t, 32, 1, DYNAMIC, 1>;
            const int rows = min_i(32, n - p);
            I lane(rows), index(rows);
            global_tensor<int32_t, RowMajor<32, 1>> table(lanes), out(s.global + p);
            TLOAD(lane, table);
            TADDS(index, lane, base + p);
            TSTORE(out, index);
        }
}

// Rank compares complete 32-column M32 blocks. Only the final scratch
// block needs INT_MAX sentinels; they are never less than a valid index.
template <int C>
inline void pad_selected_tail(int take, Scratch<C> &s) {
    const int tail = (32 - take % 32) % 32;
    if (tail) {
        VecTileM32<int32_t, 32, 1, DYNAMIC, 1> sentinel(tail);
        TEXPANDS(sentinel, INT_MAX);
        global_tensor<int32_t, RowMajor<32, 1>> out(s.selected_index + take);
        TSTORE(out, sentinel);
    }
}

// Each 128-byte CELL contains 32 consecutive IDs. Read it as a column
// for the PE's own rows and as a row for comparisons across all PEs.
template <int C>
inline void rank_and_scatter(int32_t *out_indices, int take, Scratch<C> &s, int pe, bool retain_raw) {
    using Buffer = SharedMatrixLeft<int32_t, kMaxK / 32, 32, DYNAMIC, 32>;
    using Matrix = VecTileM32<int32_t, 32, 32>;
    using Cols = VecTileM32<int32_t, 32, 32, 1, 32>;
    using Reduction = VecTileM32<int32_t, 32, 32, 32, 1>;
    const int cells = (take + 31) / 32;
    Buffer shape(cells);
    SharedTile<Buffer> indices(shape);
    global_tensor<int32_t, RowMajor<kMaxK / 32, 32>> source(s.selected_index);
    TLOAD<1>(indices, source);
    TileReader ids(indices);
    C32 lane = load32(lanes);
    for (int p = pe * 32; p < take; p += 4 * 32) {
        C32 global_index, rank;
        TMOV(global_index, ids.template read<SharedMatrixLeft<int32_t, 32, 1>>(p / 32));
        Matrix mine;
        TROWEXPAND(mine, global_index);
        TEXPANDS(rank, 0);
        for (int q = 0; q < cells; ++q) {
            Cols others;
            TMOV(others, ids.template read<SharedMatrixLeft<int32_t, 1, 32>>(q));
            Matrix comparison, diff, chosen;
            PredicateTile<Matrix> less;
            TCOLEXPAND(comparison, others);
            TSUB(diff, mine, comparison);
            TCMPS<CmpMode::GT>(less, diff, 0);
            TEXPANDS(chosen, 1);
            TSELS(chosen, less, 0, chosen);
            Reduction partial;
            TROWSUM(partial, chosen);
            C32 reduced;
            TROWEXPAND(reduced, partial);
            TADD(rank, rank, reduced);
        }
        C32 byte_offset;
        P32 mask;
        TMULS(byte_offset, rank, 4);
        TCMPS<CmpMode::LT>(mask, lane, min_i(32, take - p));
        // Remove the private ordering bit used for cutoff ties.
        TANDS(global_index, global_index, 0xffffff);
        scatter32(out_indices, global_index, byte_offset, mask);
        if (retain_raw) {
            C32 raw = load32(s.selected_raw + p);
            scatter32(s.sorted_raw, raw, byte_offset, mask);
        }
    }
}

template <int C>
inline void restore_scores(__bf16 *out_scores, int take, Scratch<C> &s, int pe, int participants) {
    using I = VecTileM32<int32_t, 32, 1, DYNAMIC, 1>;
    using U = VecTileM32<uint16_t, 32, 2, DYNAMIC, 1>;
    for (int p = pe * 32; p < take; p += participants * 32) {
        const int rows = min_i(32, take - p);
        I raw(rows);
        U bits(rows);
        global_tensor<int32_t, RowMajor<32, 1>> from(s.sorted_raw + p);
        global_tensor<uint16_t, RowMajor<32, 1>> to(reinterpret_cast<uint16_t *>(out_scores) + p);
        TLOAD(raw, from);
        TCVT(bits, raw);
        TSTORE(to, bits);
    }
}

}  // namespace qli_topk_bf16

#include <wse/pipe_sync.h>

// Four PEs cooperate on ONE exact finite-BF16 selection. Histogram/candidate
// arrays are core-local GM, not SharedTreg. Only PE0 scans the 256-bin table.
namespace qli_topk_cooperative {
using namespace pto;
using namespace qli_topk_bf16;

template <int Capacity>
struct Scratch : qli_topk_bf16::Scratch<Capacity> {
    alignas(512) int32_t hist[512];  // suffix helper also reads the zero sentinel
    alignas(128) int32_t control[4][32];
};

template <class Block>
inline void drain(const Block &block) {
    pipe_sync();
    block.sync();
}

using Rows = VecTileM32<int32_t, 32, 1, DYNAMIC, 1>;
using Bits = VecTileM32<uint16_t, 32, 2, DYNAMIC, 1>;

inline __attribute__((always_inline)) Rows load_rows(const int32_t *p, int rows) {
    Rows value(rows);
    global_tensor<int32_t, RowMajor<32, 1>> source(p);
    TLOAD(value, source);
    return value;
}

// Keep the observed-old tile dynamic too. A static destination overrides
// the supplied valid row count on indexed atomics.
inline __attribute__((always_inline)) void add_rows(Rows &old, int32_t *base, Rows &offset, Rows &value, int rows) {
    MGATHER_ADD(old, reinterpret_cast<uint64_t>(base), offset, value, 1, rows);
}

template <int C>
inline void
prepare4(const __bf16 *input, const int32_t *indices, int n, int base, Scratch<C> &s, int pe, bool retain_raw) {
    prepare_partition(input, indices, n, base, s, pe, 4, retain_raw);
}

inline int find_threshold(const int32_t *hist, int remaining) {
    for (int group = 0; group < 8; ++group) {
        C32 values = load32(hist + group * 32);
        const uint64_t mask = TCMPS<CmpMode::LT>(values, remaining);
        if (mask) return group * 32 + int(__builtin_ctzll(mask)) - 1;
    }
    return 255;
}

// Reuse the library's M32/TSHUF suffix-scan algorithm, but load each CELL
// directly: its grouped two-Subview TADD form is rejected by this fixed
// gfrun descriptor validator. No multiply-by-one layout copies are needed.
inline void suffix_cumsum(int32_t *hist) {
    using Controls = VecTileM32<uint32_t, 32, 1>;
    C32 chunks[8];
#pragma clang loop unroll(full)
    for (int g = 0; g < 8; ++g) {
        chunks[g] = load32(hist + 32 * g);
#pragma clang loop unroll(full)
        for (int shift = 1; shift <= 16; shift <<= 1) {
            Controls controls;
            TEXPANDS(controls, uint32_t(shift));
            C32 shifted;
            TSHUF(shifted, chunks[g], controls, 1ull | (4ull << 8) | (1ull << 16));
            TADD(chunks[g], chunks[g], shifted);
        }
    }
#pragma clang loop unroll(full)
    for (int g = 6; g >= 0; --g) {
        Controls first;
        TEXPANDS(first, uint32_t(0));
        C32 carry;
        TSHUF(carry, chunks[g + 1], first, 3ull | (4ull << 8) | (1ull << 16));
        TADD(chunks[g], chunks[g], carry);
    }
#pragma clang loop unroll(full)
    for (int g = 0; g < 8; ++g) {
        global_tensor<int32_t, RowMajor<32, 1>> out(hist + 32 * g);
        TSTORE(out, chunks[g]);
    }
}

// Only PE0 computes the threshold and remaining count for this radix round.
// The block barrier makes the packed control word visible to all four PEs.
template <int C, class Block>
inline int broadcast_control(int value, Scratch<C> &s, int pe, const Block &block) {
    if (pe == 0) *reinterpret_cast<volatile int32_t *>(&s.control[0][0]) = value;
    drain(block);
    int result = *reinterpret_cast<volatile int32_t *>(&s.control[0][0]);
    // The next round's histogram-publication barrier also joins all control
    // readers before PE0 can publish again; after the final round, the slots
    // initialization barrier provides that rendezvous instead.
    return result;
}

// Stage0: score high byte; stage1: low byte within the chosen high byte;
// stage2: descending digit of ~index (i.e. ascending nonnegative index).
template <int C, class Block>
inline int radix_round(
    Scratch<C> &s, int n, int pe, int stage, int score_prefix, int index_prefix, uint32_t index_mask, int shift,
    int remaining, const Block &block
) {
    if (pe == 0) {
        // A 32x16 M32 S32 tile has canonical exact-capacity geometry and
        // clears all 256 bins plus the sentinel/padding half in one GM rectangle.
        VecTileM32<int32_t, 32, 16> zero;
        TEXPANDS(zero, 0);
        global_tensor<int32_t, RowMajor<32, 16>> bins(s.hist);
        TSTORE(bins, zero);
    }
    // I18: ask microarchitecture whether TLSU overlap ordering also orders
    // PE0's clear before other PEs' atomics. Do not infer a cross-PE edge from
    // same-stream hazards. This join also publishes prepare4 in the first
    // round and protects previous control readers before the next overwrite.
    drain(block);
    for (int p = pe * 32; p < n; p += 4 * 32) {
        const int rows = min_i(32, n - p);
        Bits key_bits(rows);
        global_tensor<uint16_t, RowMajor<32, 1>> g(s.keys + p);
        TLOAD(key_bits, g);
        Rows key(rows), lane = load_rows(lanes, rows), active(rows), filter(rows), digit(rows), offset(rows), old(rows);
        PredicateTile<Rows> predicate(rows, 1);
        TCVT(key, key_bits);
        TCMPS<CmpMode::LT>(predicate, lane, rows);
        TEXPANDS(active, 1);
        TSELS(active, predicate, 0, active);
        if (stage == 0) {
            TSHRS(digit, key, 8);
        } else if (stage == 1) {
            Rows high(rows);
            TSHRS(high, key, 8);
            TCMPS<CmpMode::EQ>(predicate, high, score_prefix);
            TEXPANDS(filter, 1);
            TSELS(filter, predicate, 0, filter);
            TAND(active, active, filter);
            TANDS(digit, key, 255);
        } else {
            TCMPS<CmpMode::EQ>(predicate, key, score_prefix);
            TEXPANDS(filter, 1);
            TSELS(filter, predicate, 0, filter);
            TAND(active, active, filter);
            Rows global_index = load_rows(s.global + p, rows), prefix(rows), upper(rows);
            TANDS(prefix, global_index, int32_t(index_mask));
            TCMPS<CmpMode::EQ>(predicate, prefix, index_prefix);
            TEXPANDS(filter, 1);
            TSELS(filter, predicate, 0, filter);
            TAND(active, active, filter);
            TSHRS(digit, global_index, shift);
            TANDS(digit, digit, 255);
            TEXPANDS(upper, 255);
            TSUB(digit, upper, digit);
        }
        TMULS(offset, digit, 4);
        add_rows(old, s.hist, offset, active, rows);
    }
    // Required boundary: GM atomics must complete/be visible before PE0 reads.
    // The real block barrier is used; hardware completion ordering remains a
    // documented ISA/model audit item, separately from functional gfrun checks.
    drain(block);
    int packed = 0;
    if (pe == 0) {
        suffix_cumsum(s.hist);
        pipe_sync();
        int threshold = find_threshold(s.hist, remaining);
        int above = *reinterpret_cast<volatile int32_t *>(s.hist + threshold + 1);
        packed = threshold | ((remaining - above) << 8);
    }
    return broadcast_control(packed, s, pe, block);
}

template <int C>
inline void compact4(Scratch<C> &s, int n, int threshold, int limit, int pe, bool cutoff_last, bool retain_raw) {
    for (int p = pe * 32; p < n; p += 4 * 32) {
        const int rows = min_i(32, n - p);
        Bits key_bits(rows);
        global_tensor<uint16_t, RowMajor<32, 1>> g(s.keys + p);
        TLOAD(key_bits, g);
        Rows key(rows), global_index = load_rows(s.global + p, rows), lane = load_rows(lanes, rows);
        TCVT(key, key_bits);
        Rows active(rows), eq(rows), le(rows), valid(rows), zero(rows);
        PredicateTile<Rows> selection_mask(rows, 1);
        TEXPANDS(zero, 0);
        TCMPS<CmpMode::GT>(selection_mask, key, threshold);
        TEXPANDS(active, 1);
        TSELS(active, selection_mask, 0, active);
        TCMPS<CmpMode::EQ>(selection_mask, key, threshold);
        TEXPANDS(eq, 1);
        TSELS(eq, selection_mask, 0, eq);
        TCMPS<CmpMode::LE>(selection_mask, global_index, limit);
        TEXPANDS(le, 1);
        TSELS(le, selection_mask, 0, le);
        TAND(eq, eq, le);
        TOR(active, active, eq);
        TCMPS<CmpMode::LT>(selection_mask, lane, rows);
        TEXPANDS(valid, 1);
        TSELS(valid, selection_mask, 0, valid);
        TAND(active, active, valid);
        TCMPS<CmpMode::NE>(selection_mask, active, 0);
        Rows slot(rows), byte_offset(rows);
        add_rows(slot, &s.slots, zero, active, rows);
        TMULS(byte_offset, slot, 4);
        if (cutoff_last) {
            // Threshold-last consumers publish stronger scores before cutoff ties.
            // IDs are 17-bit positions. Bit 24 is only a temporary sort key.
            Rows flag(rows);
            TMULS(flag, eq, 1 << 24);
            TOR(global_index, global_index, flag);
        }
        scatter32(s.selected_index, global_index, byte_offset, selection_mask);
        if (retain_raw) {
            Rows raw = load_rows(s.raw + p, rows);
            scatter32(s.selected_raw, raw, byte_offset, selection_mask);
        }
    }
}

template <bool Complete, int C, class Block>
inline void
sort_selected4(__bf16 *out_scores, int32_t *out_indices, int take, Scratch<C> &s, int pe, const Block &block) {
    // Scattered scores cross PE ownership and must rendezvous before restore_scores.
    rank_and_scatter(out_indices, take, s, pe, out_scores != nullptr);
    drain(block);
    if (out_scores) restore_scores(out_scores, take, s, pe, 4);
    if constexpr (Complete) drain(block);
}

// Publish compacted index/score pairs without assigning an index-sorted rank.
// compact4's caller join has already made every selected slot visible.
template <int C>
inline void store_selected4(__bf16 *out_scores, int32_t *out_indices, int take, Scratch<C> &s, int pe) {
    for (int p = pe * 32; p < take; p += 4 * 32) {
        const int rows = min_i(32, take - p);
        Rows index(rows), raw(rows);
        Bits bits(rows);
        global_tensor<int32_t, RowMajor<32, 1>> gi(s.selected_index + p), gr(s.selected_raw + p), go(out_indices + p);
        global_tensor<uint16_t, RowMajor<32, 1>> gs(reinterpret_cast<uint16_t *>(out_scores) + p);
        TLOAD(index, gi);
        TLOAD(raw, gr);
        TCVT(bits, raw);
        TSTORE(go, index);
        TSTORE(gs, bits);
    }
}

// Complete=false requires a caller join before cross-PE consumption or reuse.
// Keep the sorted default for block-candidate consumers; QLI opts out.
template <bool Complete = true, bool Sorted = true, int Capacity, class Block>
inline int select(
    __bf16 *out_scores, int32_t *out_indices, const __bf16 *scores, const int32_t *indices, int n, int k,
    int contiguous_base, Scratch<Capacity> &s, int pe, const Block &block, bool cutoff_last = false,
    bool prefilled_tail = false
) {
    if (n < 0 || n > Capacity || k < 0 || k > kMaxK) return -1;
    int take = min_i(n, k);
    if (!take) return 0;  // uniform arguments on all four PEs
    // Stage 1: preserve score bits and create monotonic score keys/global IDs.
    // The first radix round's histogram-publication barrier also publishes
    // every PE's prepared keys/raw/indices before any histogram reader.
    prepare4(scores, indices, n, contiguous_base, s, pe, out_scores != nullptr);
    // Stage 2: locate the score cutoff with high-byte then low-byte histograms.
    int control = radix_round(s, n, pe, 0, 0, 0, 0, 8, take, block);
    int high = control & 255, remaining = control >> 8;
    control = radix_round(s, n, pe, 1, high, 0, 0, 0, remaining, block);
    int threshold = (high << 8) | (control & 255);
    remaining = control >> 8;
    // Stage 3: resolve cutoff ties by ascending global index, one byte at a time.
    int limit = 0;
    uint32_t prefix_mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        control = radix_round(s, n, pe, 2, threshold, limit, prefix_mask, shift, remaining, block);
        limit |= (255 - (control & 255)) << shift;
        prefix_mask |= uint32_t(255) << shift;
        remaining = control >> 8;
    }
    // Stage 4: compact the exact winners, rank by index, and restore score bits.
    if (pe == 0) {
        s.slots = 0;
        if constexpr (Sorted) {
            if (!prefilled_tail) pad_selected_tail(take, s);
        }
    }
    drain(block);
    compact4(s, n, threshold, limit, pe, cutoff_last, out_scores != nullptr);
    drain(block);
    if (*reinterpret_cast<volatile int32_t *>(&s.slots) != take) return -2;
    if constexpr (Sorted) sort_selected4<Complete>(out_scores, out_indices, take, s, pe, block);
    else {
        store_selected4(out_scores, out_indices, take, s, pe);
        if constexpr (Complete) drain(block);
    }
    return take;
}
}  // namespace qli_topk_cooperative

// Core-local selection utilities. Plain tensor pointers, element counts and
// caller-owned scratch; no Runtime context, Args, Job, Plan or core mapping.
namespace dsv41_qli_topk {
using namespace pto;
inline void block_maxima8(const __bf16 *scores, __bf16 *maxima, int n, int pe) {
    // One M32 row owns exactly one logical block of eight scores. Reduction
    // descriptors preserve physical width; TROWEXPAND narrows the one-column
    // result to its dedicated BF16 CELL before a contiguous GM store.
    using Values = VecTileM32<__bf16, 32, 8, DYNAMIC, 8>;
    using Reduced = VecTileM32<__bf16, 32, 8, DYNAMIC, 1>;
    using Column = VecTileM32<__bf16, 32, 2, DYNAMIC, 1>;
    const int full = n / 8;
    for (int p = pe * 32; p < full; p += 4 * 32) {
        const int rows = qli_topk_bf16::min_i(32, full - p);
        Values values(rows);
        Reduced maximum(rows);
        Column column(rows);
        global_tensor<__bf16, RowMajor<32, 8>> input(scores + p * 8);
        global_tensor<__bf16, RowMajor<32, 1>> output(maxima + p);
        TLOAD(values, input);
        TROWMAX(maximum, values);
        TROWEXPAND(column, maximum);
        TSTORE(output, column);
    }
    if (pe == 0 && n % 8) {
        // The visible partial block must survive candidate selection regardless
        // of score. No scalar numerical stores or padded input reads are used.
        VecTileM32<uint16_t, 32, 2, 1, 1> infinity;
        TEXPANDS(infinity, uint16_t(0x7f80));
        global_tensor<uint16_t, RowMajor<32, 1>> output(reinterpret_cast<uint16_t *>(maxima) + full);
        TSTORE(output, infinity);
    }
}
}  // namespace dsv41_qli_topk

#include <wse/collective.h>
#include <wse/group.h>
#include <wse/pipe_sync.h>

namespace index_scan_tile {
using BF = __bf16;
using dsv41::retrieval::CommArena;
using dsv41::retrieval::PanelReq;
using dsv41::retrieval::Plan;
using dsv41::retrieval::Role;
using dsv41::retrieval::Stripes;
template <int C>
using Scratch = qli_topk_cooperative::Scratch<C>;
static_assert(sizeof(Scratch<128>) == 31232);
static_assert(sizeof(Scratch<1024>) == 40448);
static_assert(sizeof(Scratch<8192>) == 112128);
static_assert(sizeof(Scratch<16384>) == 194048);

struct Span {
    unsigned first, end, rows;
    unsigned take() const { return rows < 512 ? rows : 512; }
};

// The only partial block in an arbitrary candidate order must be scored last in its stripe.
inline unsigned candidate_id(const uint32_t *ids, unsigned index, unsigned first, unsigned end, unsigned visible) {
    const unsigned id = ids[index];
    if (visible % 8 == 0) return id;
    const unsigned tail = visible / 8;
    if (id == tail) return ids[end - 1];
    if (index == end - 1)
        for (unsigned i = first; i < index; ++i)
            if (ids[i] == tail) return tail;
    return id;
}

inline Span span(unsigned visible, unsigned stripe, const uint32_t *candidates) {
    const unsigned limit = (visible + 7) / 8;
    const unsigned blocks = candidates ? candidates[0] : limit;
    if (candidates && (blocks > limit || blocks > 2048)) __builtin_trap();
    const unsigned first = blocks * stripe / Stripes, end = blocks * (stripe + 1) / Stripes;
    unsigned rows = 8 * (end - first);
    if (rows && visible % 8) {
        const unsigned last = candidates ? candidate_id(candidates + 1, end - 1, first, end, visible) : end - 1;
        if (last == visible / 8) rows -= 8 - visible % 8;
    }
    return {first, end, rows};
}

inline unsigned physical_row(const Plan &plan, const uint32_t *pages, unsigned id, unsigned n) {
    const auto page = id / 16;
    if (page < plan.first_page || page - plan.first_page >= plan.page_count) __builtin_trap();
    const uint64_t row = uint64_t(pages[page - plan.first_page]) * 128 + (id % 16) * 8;
    if (row < plan.first_cache_row || row + n > plan.cache_rows) __builtin_trap();
    return static_cast<unsigned>(row) - plan.first_cache_row;
}

inline void pad(uint8_t *codes, uint8_t *scales, unsigned rows, unsigned pe) {
    for (unsigned i = rows + pe; i < 128; i += 4) {
        pto::VecTileM16<uint8_t, 1, 128, 1, 64> zero;
        pto::TEXPANDS(zero, uint8_t(0));
        pto::global_tensor<uint8_t, pto::RowMajor<1, 64>> dst(codes + 64 * i);
        pto::TSTORE(dst, zero);
    }
    const auto extent = (128 - rows) * 4;
    const auto first = extent * pe / 4, bytes = extent * (pe + 1) / 4 - first;
    if (bytes) {
        pto::VecTileM16<uint8_t, 1, 128, 1, pto::DYNAMIC> unit(bytes);
        pto::TEXPANDS(unit, uint8_t(127));
        pto::global_tensor<uint8_t, pto::RowMajor<1, 128>> dst(scales + rows * 4 + first);
        pto::TSTORE(dst, unit);
    }
}

inline void
announce_remote_panels(int64_t *args, CommArena *comm, const Plan *plan, const uint32_t *candidates, unsigned pe) {
    const auto &cfg = comm->config;
    if (!cfg.is_remote_reader || pe) return;
    uint32_t num_panels = 0;
    if (plan && plan->capacity) {
        const auto slice = span(plan->member.visible, plan->member.stripe, candidates);
        if (slice.rows) num_panels = (slice.end - slice.first + 15u) / 16u;
    }
    comm->reader_panel_count = num_panels;
    wse::AllToAllVSend send{0, cfg.self_count_offset, cfg.server_count_offset, 4u, cfg.server_count_notify};
    wse::alltoallv(args, cfg.cache_pair, &send, 1, {0, 0});
}

inline void
serve_cache_readers(int64_t *args, dsv41::retrieval::ServerArena *srv, unsigned pe, const wse::BlockGroup &block) {
    if (!srv || !srv->reader_count) return;
    const unsigned m = srv->reader_count;
    const auto *entries = srv->entries();
    if (!pe) {
        // Wait on each (Server, Reader) pair's disjoint count slot.
        for (unsigned i = 0; i < m; ++i) {
            wse::alltoallv(args, entries[i].server_pair, nullptr, 0, {entries[i].count_notify_offset, 4u});
        }
        const auto *counts = srv->panel_counts();
        uint32_t max_rounds = 0;
        for (unsigned i = 0; i < m; ++i)
            if (counts[i] > max_rounds) max_rounds = counts[i];
        srv->max_rounds = max_rounds;
    }
    pipe_sync();
    block.sync();
    const uint32_t max_rounds = srv->max_rounds;
    const auto *counts = srv->panel_counts();
    for (uint32_t round = 0; round < max_rounds; ++round) {
        if (!pe) {
            for (unsigned i = 0; i < m; ++i) {
                if (round >= counts[i]) continue;
                const auto &entry = entries[i];
                wse::alltoallv(
                    args, entry.server_pair, nullptr, 0,
                    {entry.req_notify_offset, static_cast<uint32_t>(sizeof(PanelReq))}
                );
                const auto &req = srv->req(i);
                wse::AllToAllVSend sends[32];
                uint32_t send_count = 0;
                unsigned j = 0;
                while (j < req.blocks) {
                    const unsigned start_j = j;
                    const uint32_t start_row = req.row[j];
                    uint32_t total_rows = req.count[j];
                    ++j;
                    while (j < req.blocks && req.count[j - 1] == 8 && req.row[j] == start_row + total_rows) {
                        total_rows += req.count[j];
                        ++j;
                    }
                    sends[send_count++] = {
                        1, srv->split_k_offset + start_row * 64u, entry.codes_offset + start_j * 512u, total_rows * 64u,
                        entry.data_notify_offset
                    };
                    sends[send_count++] = {
                        1, srv->split_s_offset + start_row * 4u, entry.scales_offset + start_j * 32u, total_rows * 4u,
                        entry.data_notify_offset
                    };
                }
                if (send_count) wse::alltoallv(args, entry.server_pair, sends, send_count, {0, 0});
            }
        }
        pipe_sync();
        block.sync();
    }
}

inline void score_stripe(
    int64_t *args, CommArena *comm, const Plan &p, Span slice, uint8_t *frame, uint8_t *query, const BF *weight,
    const uint32_t *pages, const uint32_t *candidates, BF *scores, int32_t *indices, unsigned pe,
    const wse::BlockGroup &block, uint8_t *keys = nullptr, uint8_t *scales_base = nullptr
) {
    if (!slice.rows) return;
    if (slice.rows > p.rows) __builtin_trap();
    dsv41_qli_topk::QueryTile q;
    q.load(query + p.member.token * p.query_stride, weight);
    const auto &cfg = comm->config;
    if (cfg.is_remote_reader) {
        if (p.codes == dsv41::retrieval::Absent || p.scales == dsv41::retrieval::Absent) __builtin_trap();
        uint8_t *codes = frame + p.codes;
        uint8_t *scales = frame + p.scales;
        for (unsigned base = slice.first; base < slice.end; base += 16) {
            const unsigned done = 8 * (base - slice.first);
            const auto remaining = slice.rows - done;
            const bool observe = p.member.roles & Role::Observe;
            const auto rows = remaining < 128 ? remaining : 128u;
            const auto valid = observe ? (rows + 7) & ~7u : rows;
            if (!pe) {
                auto &req = comm->reader_req;
                uint32_t expected_bytes = 0;
                unsigned cnt = 0;
                for (unsigned j = 0; j < 16 && base + j < slice.end; ++j) {
                    const unsigned i = base + j;
                    const auto id =
                        candidates ? candidate_id(candidates + 1, i, slice.first, slice.end, p.member.visible) : i;
                    if (id >= (p.member.visible + 7) / 8) __builtin_trap();
                    const unsigned n = valid - j * 8 < 8 ? valid - j * 8 : 8;
                    if (candidates) {
                        for (unsigned k = 0; k < n; ++k)
                            indices[done + 8 * j + k] = 8 * id + k;
                    }
                    req.row[j] = physical_row(p, pages, id, n);
                    req.count[j] = n;
                    expected_bytes += n * 68u;
                    ++cnt;
                }
                req.blocks = cnt;
                wse::AllToAllVSend send{
                    0, cfg.self_req_offset, cfg.server_req_offset, static_cast<uint32_t>(sizeof(PanelReq)),
                    cfg.server_req_notify
                };
                wse::alltoallv(args, cfg.cache_pair, &send, 1, {0, 0});
                wse::alltoallv(args, cfg.cache_pair, nullptr, 0, {cfg.self_data_notify, expected_bytes});
            }
            pipe_sync();
            block.sync();
            if (valid != 128 && !(p.member.roles & Role::Prepadded)) {
                pad(codes, scales, valid, pe);
                pipe_sync();
                block.sync();
            }
            dsv41_qli_topk::compute_scores(scores + done, q, codes, scales, pe, observe ? 128 : valid);
            pipe_sync();
            block.sync();
        }
        return;
    }
    if (!keys || !scales_base) __builtin_trap();
    for (unsigned base = slice.first; base < slice.end; base += 16) {
        const unsigned done = 8 * (base - slice.first);
        const auto remaining = slice.rows - done;
        const bool observe = p.member.roles & Role::Observe;
        const auto rows = remaining < 128 ? remaining : 128u;
        const auto valid = observe ? (rows + 7) & ~7u : rows;
        uint8_t *codes = nullptr, *scales = nullptr;
        if (!candidates && valid == 128 && (p.member.roles & Role::LocalCache)) {
            const auto row = physical_row(p, pages, base, 8);
            if (physical_row(p, pages, base + 15, 8) == row + 120) {
                codes = keys + uint64_t(row) * 64;
                scales = scales_base + uint64_t(row) * 4;
            }
        }
        if (!codes) {
            if (p.codes == dsv41::retrieval::Absent || p.scales == dsv41::retrieval::Absent) __builtin_trap();
            codes = frame + p.codes;
            scales = frame + p.scales;
            for (unsigned j = pe; j < 16 && base + j < slice.end; j += 4) {
                const unsigned i = base + j;
                const auto id =
                    candidates ? candidate_id(candidates + 1, i, slice.first, slice.end, p.member.visible) : i;
                if (id >= (p.member.visible + 7) / 8) __builtin_trap();
                const unsigned n = valid - j * 8 < 8 ? valid - j * 8 : 8;
                if (candidates) {
                    for (unsigned k = 0; k < n; ++k)
                        indices[done + 8 * j + k] = 8 * id + k;
                }
                const auto row = physical_row(p, pages, id, n);
                peer::copy_bytes(codes + 512 * j, keys + 64 * row, 64 * n);
                peer::copy_bytes(scales + 32 * j, scales_base + 4 * row, 4 * n);
            }
            if (valid != 128 && !(p.member.roles & Role::Prepadded)) pad(codes, scales, valid, pe);
            pipe_sync();
            block.sync();
        }
        dsv41_qli_topk::compute_scores(scores + done, q, codes, scales, pe, observe ? 128 : valid);
        pipe_sync();
        block.sync();
    }
}

template <int C>
inline void select_local(
    const Plan &p, Span slice, uint8_t *frame, BF *scores, int32_t *indices, Scratch<C> &scratch, unsigned pe,
    const wse::BlockGroup &block
) {
    const int n = qli_topk_cooperative::select<true, false>(
        reinterpret_cast<BF *>(frame + p.values), reinterpret_cast<int32_t *>(frame + p.ids), scores, indices,
        slice.rows, 512, 8 * slice.first, scratch, pe, block
    );
    if (n != static_cast<int>(slice.take())) __builtin_trap();
    if (p.member.roles & Role::Candidates) {
        const auto blocks = slice.end - slice.first;
        auto *maxima = scores - p.local_blocks;
        dsv41_qli_topk::block_maxima8(scores, maxima, slice.rows, pe);
        pipe_sync();
        block.sync();
        const bool root = p.member.roles & Role::Merge;
        // gather() leaves the merge stripe's block pairs in place after all preceding stripes.
        const auto offset = p.total + slice.first;
        auto *out = root ? reinterpret_cast<int32_t *>(frame + p.compact_ids) + offset :
                           reinterpret_cast<int32_t *>(frame + p.ids + ((6 * slice.take() + 3) & ~3u));
        auto *values =
            root ? reinterpret_cast<BF *>(frame + p.compact_scores) + offset : reinterpret_cast<BF *>(out + blocks);
        const int m = qli_topk_cooperative::select<true, false>(
            values, out, maxima, nullptr, blocks, 2048, slice.first, scratch, pe, block
        );
        if (m != static_cast<int>(blocks)) __builtin_trap();
    }
}

struct Totals {
    unsigned positions = 0;
    unsigned blocks = 0;
};

inline Totals gather(int64_t *args, const Plan &p, const CommArena *comm, const uint32_t *candidates, unsigned pe) {
    const auto flags = p.member.roles;
    Totals total;
    unsigned my_prefix_pos = 0, my_prefix_blk = 0, my_n = 0, my_blocks = 0;
    uint32_t remote_bytes = 0;
    for (unsigned s = 0; s < Stripes; ++s) {
        const auto part = span(p.member.visible, s, candidates);
        const auto n = part.take(), blocks = part.end - part.first;
        if (total.positions + n > p.total) __builtin_trap();
        if (s == p.member.stripe) {
            my_prefix_pos = total.positions;
            my_prefix_blk = total.blocks;
            my_n = n;
            my_blocks = blocks;
        }
        if (s != p.merge_stripe && n) {
            remote_bytes += 6u * n;
            if (flags & Role::Candidates) remote_bytes += 6u * blocks;
        }
        total.positions += n;
        total.blocks += blocks;
    }
    if (!pe && (flags & Role::Gather)) {
        const auto &cfg = comm->config;
        if (!cfg.has_gather) __builtin_trap();
        if (flags & Role::Merge) {
            if (remote_bytes) {
                wse::alltoallv(args, cfg.gather_group, nullptr, 0, {cfg.merge_gather_notify, remote_bytes});
            }
        } else if (my_n) {
            wse::AllToAllVSend sends[4];
            uint32_t send_count = 0;
            sends[send_count++] = {
                p.merge_stripe, cfg.self_ids_offset, cfg.merge_compact_ids_offset + 4u * my_prefix_pos, 4u * my_n,
                cfg.merge_gather_notify
            };
            sends[send_count++] = {
                p.merge_stripe, cfg.self_values_offset, cfg.merge_compact_scores_offset + 2u * my_prefix_pos, 2u * my_n,
                cfg.merge_gather_notify
            };
            if ((flags & Role::Candidates) && my_blocks) {
                const uint32_t start = (6u * my_n + 3u) & ~3u;
                sends[send_count++] = {
                    p.merge_stripe, cfg.self_ids_offset + start,
                    cfg.merge_compact_ids_offset + 4u * (p.total + my_prefix_blk), 4u * my_blocks,
                    cfg.merge_gather_notify
                };
                sends[send_count++] = {
                    p.merge_stripe, cfg.self_ids_offset + start + 4u * my_blocks,
                    cfg.merge_compact_scores_offset + 2u * (p.total + my_prefix_blk), 2u * my_blocks,
                    cfg.merge_gather_notify
                };
            }
            wse::alltoallv(args, cfg.gather_group, sends, send_count, {0, 0});
        }
    }
    return total;
}

template <int C>
inline void select_global(
    int32_t *header, int32_t *ids, BF *scores, unsigned n, unsigned limit, Scratch<C> &scratch, bool cutoff_last,
    bool prefilled_scratch, unsigned writable, unsigned pe, const wse::BlockGroup &block
) {
    if (writable > limit || (n < limit ? n : limit) > writable) __builtin_trap();
    const int count = qli_topk_cooperative::select<true, true>(
        nullptr, header + 1, scores, ids, n, limit, 0, scratch, pe, block, cutoff_last && n >= limit, prefilled_scratch
    );
    if (count != static_cast<int>(n < limit ? n : limit)) __builtin_trap();
    // Only a runtime candidate list can shrink the live prefix below its capacity.
    for (unsigned i = count + 32 * pe; i < writable; i += 128) {
        const unsigned rows = writable - i < 32 ? writable - i : 32;
        pto::VecTileM32<int32_t, 32, 1, pto::DYNAMIC, 1> tail(rows);
        pto::global_tensor<int32_t, pto::RowMajor<32, 1>> out(header + 1 + i);
        pto::TEXPANDS(tail, int32_t{-1});
        pto::TSTORE(out, tail);
    }
    if (!pe) header[0] = count;
    pipe_sync();
    block.sync();
}

template <int C>
inline void
run(int64_t *args, CommArena *comm, const Plan &p, uint8_t *frame, uint8_t *query, const BF *weight,
    const uint32_t *pages, const uint32_t *candidates, unsigned pe, const wse::BlockGroup &block, uint8_t *keys,
    uint8_t *scales_base, int32_t *header_out, int32_t *pool_out) {
    auto *scratch = reinterpret_cast<Scratch<C> *>(frame + p.scratch);
    if (p.capacity != C || reinterpret_cast<uintptr_t>(scratch) % alignof(Scratch<C>)) __builtin_trap();
    const auto slice = span(p.member.visible, p.member.stripe, candidates);
    if (slice.rows) {
        auto *scores = reinterpret_cast<BF *>(frame + p.scores);
        auto *ids = candidates ? reinterpret_cast<int32_t *>(scores) - p.rows : nullptr;
        score_stripe(
            args, comm, p, slice, frame, query, weight, pages, candidates, scores, ids, pe, block, keys, scales_base
        );
        select_local(p, slice, frame, scores, ids, *scratch, pe, block);
    }
    const auto flags = p.member.roles;
    if ((flags & Role::Gather) && slice.rows) {
        pipe_sync();
        block.sync();
    }
    Totals n;
    if (flags & (Role::Gather | Role::Merge)) n = gather(args, p, comm, candidates, pe);
    if (flags & Role::Merge) {
        if (flags & Role::Gather) {
            pipe_sync();
            block.sync();
        }
        auto *ids = reinterpret_cast<int32_t *>(frame + p.compact_ids);
        auto *scores = reinterpret_cast<BF *>(frame + p.compact_scores);
        const bool cutoff = !(flags & Role::C1);
        select_global(
            header_out, ids, scores, n.positions, 512, *scratch, cutoff, cutoff && !(flags & Role::Candidates), p.count,
            pe, block
        );
        if (!candidates) {
            const auto *header = header_out;
            if (unsigned(header[0]) != p.count || p.count != (p.member.visible < 512 ? p.member.visible : 512))
                __builtin_trap();
            for (unsigned i = 32 * pe; i < p.count; i += 128) {
                const unsigned rows = p.count - i < 32 ? p.count - i : 32;
                pto::VecTileM32<int32_t, 32, 1, pto::DYNAMIC, 1> selected(rows);
                pto::global_tensor<const int32_t, pto::RowMajor<32, 1>> src(header + 1 + i);
                pto::TLOAD(selected, src);
                if (pto::TCMPS<pto::CmpMode::LT>(selected, 0) ||
                    pto::TCMPS<pto::CmpMode::GE>(selected, static_cast<int32_t>(p.member.visible)))
                    __builtin_trap();
            }
        }
        if (flags & Role::Candidates)
            select_global(
                pool_out, ids + p.total, scores + p.total, n.blocks, 2048, *scratch, cutoff, false,
                n.blocks < 2048 ? n.blocks : 2048, pe, block
            );
    }
}
}  // namespace index_scan_tile

#include "tensor.h"
#include "intrinsic.h"

namespace dsv41::retrieval::c2 {
template <class T>
inline T *field(int64_t *args, unsigned i) {
    const auto &v = *reinterpret_cast<const Tensor *>(args[i]);
    return reinterpret_cast<T *>(v.buffer.addr + v.start_offset);
}

inline void score_local(
    const Plan &p, index_scan_tile::Span slice, uint8_t *frame, uint8_t *query, const __bf16 *weight,
    const uint32_t *pages, __bf16 *scores, unsigned pe, const wse::BlockGroup &block, uint8_t *split_k, uint8_t *split_s
) {
    using namespace index_scan_tile;
    dsv41_qli_topk::QueryTile q;
    q.load(query, weight);
    for (unsigned base = slice.first; base < slice.end; base += 16) {
        const unsigned done = 8 * (base - slice.first);
        const unsigned remaining = slice.rows - done;
        const unsigned valid = remaining < 128 ? remaining : 128u;
        uint8_t *codes = nullptr, *scales = nullptr;
        if (valid == 128) {
            const auto row = physical_row(p, pages, base, 8);
            if (physical_row(p, pages, base + 15, 8) == row + 120) {
                codes = split_k + row * 64;
                scales = split_s + row * 4;
            }
        }
        if (!codes) {
            codes = frame + p.codes;
            scales = frame + p.scales;
            for (unsigned j = pe; j < 16 && base + j < slice.end; j += 4) {
                const unsigned id = base + j;
                if (id >= (p.member.visible + 7) / 8) __builtin_trap();
                const unsigned n = valid - j * 8 < 8 ? valid - j * 8 : 8;
                const auto row = physical_row(p, pages, id, n);
                peer::copy_bytes(codes + 512 * j, split_k + 64 * row, 64 * n);
                peer::copy_bytes(scales + 32 * j, split_s + 4 * row, 4 * n);
            }
            if (valid != 128 && !(p.member.roles & Prepadded)) pad(codes, scales, valid, pe);
            pipe_sync();
            block.sync();
        }
        dsv41_qli_topk::compute_scores(scores + done, q, codes, scales, pe, valid);
        pipe_sync();
        block.sync();
    }
}

template <int C>
inline void
select(int64_t *args, CommArena *comm, const Plan &p, uint8_t *frame, unsigned pe, const wse::BlockGroup &block) {
    using namespace index_scan_tile;
    const auto flags = p.member.roles;
    auto *scratch =
        (flags & LocalCache) ? reinterpret_cast<Scratch<C> *>(frame + p.scratch) : field<Scratch<C>>(args, 5);
    if (p.capacity != C || reinterpret_cast<uintptr_t>(scratch) % alignof(Scratch<C>)) __builtin_trap();
    const auto slice = span(p.member.visible, p.member.stripe, nullptr);
    auto *local_scores = reinterpret_cast<BF *>(frame + p.scores);
    auto *query = field<uint8_t>(args, 1);
    auto *weight = field<BF>(args, 2);
    auto *pages = field<uint32_t>(args, 3);
    if (comm->config.is_remote_reader)
        score_stripe(args, comm, p, slice, frame, query, weight, pages, nullptr, local_scores, nullptr, pe, block);
    else
        score_local(
            p, slice, frame, query, weight, pages, local_scores, pe, block, field<uint8_t>(args, 4),
            field<uint8_t>(args, 5)
        );
    select_local(p, slice, frame, local_scores, nullptr, *scratch, pe, block);
    if ((flags & Gather) && slice.rows) {
        pipe_sync();
        block.sync();
    }
    Totals n;
    if (flags & (Gather | Merge)) n = gather(args, p, comm, nullptr, pe);
    if (flags & Merge) {
        if (flags & Gather) {
            pipe_sync();
            block.sync();
        }
        auto *ids = reinterpret_cast<int32_t *>(frame + p.compact_ids);
        auto *scores = reinterpret_cast<BF *>(frame + p.compact_scores);
        auto *header = field<int32_t>(args, 6);
        select_global(header, ids, scores, n.positions, 512, *scratch, true, true, p.count, pe, block);
        if (unsigned(header[0]) != p.count || p.count != (p.member.visible < 512 ? p.member.visible : 512))
            __builtin_trap();
        for (unsigned i = 32 * pe; i < p.count; i += 128) {
            const unsigned rows = p.count - i < 32 ? p.count - i : 32;
            pto::VecTileM32<int32_t, 32, 1, pto::DYNAMIC, 1> selected(rows);
            pto::global_tensor<const int32_t, pto::RowMajor<32, 1>> src(header + 1 + i);
            pto::TLOAD(selected, src);
            if (pto::TCMPS<pto::CmpMode::LT>(selected, 0) ||
                pto::TCMPS<pto::CmpMode::GE>(selected, static_cast<int32_t>(p.member.visible)))
                __builtin_trap();
        }
    }
}
}  // namespace dsv41::retrieval::c2
