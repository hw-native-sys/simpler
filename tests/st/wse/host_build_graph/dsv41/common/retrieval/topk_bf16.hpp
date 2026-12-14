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
    alignas(512) int32_t rank[kMaxK + 32];
    alignas(512) int32_t sorted_raw[kMaxK + 32];
    int32_t slots;
    static constexpr int capacity = Capacity;
};
inline int min_i(int a, int b) { return a < b ? a : b; }

// The fixed SDK emits explicit LB0/LB1/LB2 and an early-clobber old-value
// destination for this GM atomic; no operator-owned inline asm is needed.
inline __attribute__((always_inline)) void atomic_slots(C32 &old, int32_t *base, C32 &zero, C32 &value) {
    MGATHER_ADD(old, reinterpret_cast<uint64_t>(base), zero, value, 1, 32);
}
inline __attribute__((always_inline)) C32 load32(const int32_t *p) {
    C32 t;
    global_tensor<int32_t, RowMajor<32, 1>> g(p);
    TLOAD(t, g);
    return t;
}
inline __attribute__((always_inline)) void scatter32(int32_t *p, C32 &data, C32 &byte_offset, P32 &mask) {
    global_tensor<int32_t, RowMajor<kMaxK + 32, 1>> g(p);
    MSCATTER_MASK(g, data, byte_offset, mask);
}

// Full blocks reinterpret the contiguous sequence as a 32x16 GM rectangle.
// The <=31-element final tail uses one-column M32 with dynamic valid rows;
// no score/index input padding or scalar element processing is required.
template <int Columns, int C>
inline void prepare_tile(const __bf16 *input, const int32_t *indices, int p, int rows, Scratch<C> &s) {
    using I = VecTileM32<int32_t, 32, Columns, DYNAMIC, Columns>;
    using U = VecTileM32<uint16_t, 32, (Columns < 2 ? 2 : Columns), DYNAMIC, Columns>;
    U bits(rows), magnitude(rows), negative(rows), key(rows), zero(rows);
    PredicateTile<U> mask(rows, Columns);
    I value(rows);
    global_tensor<uint16_t, RowMajor<32, Columns>> in(reinterpret_cast<const uint16_t *>(input) + p), out(s.keys + p);
    TLOAD(bits, in);
    TCVT(value, bits);
    // Preserve payload bits, including the sign of zero, before key canonicalization.
    global_tensor<int32_t, RowMajor<32, Columns>> raw(s.raw + p);
    TSTORE(raw, value);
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
    const __bf16 *input, const int32_t *indices, int n, int base, Scratch<C> &s, int pe, int participants
) {
    const int bulk = n / kTile * kTile;
    for (int p = pe * kTile; p < bulk; p += participants * kTile)
        prepare_tile<16>(input, indices, p, 32, s);
    for (int p = bulk + pe * 32; p < n; p += participants * 32)
        prepare_tile<1>(input, indices, p, min_i(32, n - p), s);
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

// Rank compares complete 16-column M32 blocks. Only the final scratch
// block needs INT_MAX sentinels; they are never less than a valid index.
template <int C>
inline void pad_selected_tail(int take, Scratch<C> &s) {
    const int tail = (16 - take % 16) % 16;
    if (tail) {
        VecTileM32<int32_t, 32, 1, DYNAMIC, 1> sentinel(tail);
        TEXPANDS(sentinel, INT_MAX);
        global_tensor<int32_t, RowMajor<32, 1>> out(s.selected_index + take);
        TSTORE(out, sentinel);
    }
}

// Rank <=kMaxK unique indices with M32 32x16 comparison blocks. Sixteen
// comparison columns and all 32 rows occupy complete S32 CELLs (2 KiB).
// The rank accumulator stays in GM at the dynamic loop backedge because the
// fixed compiler cannot carry a dynamic Local tile through that PHI.
template <int C>
inline void rank_partition(int take, Scratch<C> &s, int pe, int participants) {
    using Matrix = VecTileM32<int32_t, 32, 16, DYNAMIC, 16>;
    using Predicate = PredicateTile<Matrix>;
    using Rows = VecTileM32<int32_t, 32, 1, DYNAMIC, 1>;
    using Cols = VecTileM32<int32_t, 32, 16, 1, 16>;
    using Reduction = VecTileM32<int32_t, 32, 16, DYNAMIC, 1>;
    for (int p = pe * 32; p < take; p += participants * 32) {
        const int vr = min_i(32, take - p);
        Rows mine(vr), rank(vr);
        global_tensor<int32_t, RowMajor<32, 1>> gm(s.selected_index + p), gr(s.rank + p);
        TLOAD(mine, gm);
        TEXPANDS(rank, 0);
        TSTORE(gr, rank);
        for (int q = 0; q < take; q += 16) {
            Cols others;
            global_tensor<int32_t, RowMajor<1, 16>> go(s.selected_index + q);
            TLOAD(others, go);
            Matrix a(vr), b(vr), diff(vr), chosen(vr);
            Predicate mask(vr, 16);
            TROWEXPAND(a, mine);
            TCOLEXPAND(b, others);
            TSUB(diff, a, b);
            TCMPS<CmpMode::GT>(mask, diff, 0);
            TEXPANDS(chosen, 1);
            TSELS(chosen, mask, 0, chosen);
            Reduction partial(vr);
            TROWSUM(partial, chosen);
            // Fixed reduction descriptors retain the input physical column width.
            // Dedicated TROWEXPAND narrows to a 128B CELL; no add-0/multiply-1 copy.
            Rows reduced(vr), acc(vr);
            TROWEXPAND(reduced, partial);
            TLOAD(acc, gr);
            TADD(acc, acc, reduced);
            TSTORE(gr, acc);
        }
    }
}

template <int C>
inline void scatter_partition(int32_t *out_indices, int take, Scratch<C> &s, int pe, int participants) {
    for (int p = pe * 32; p < take; p += participants * 32) {
        C32 rank = load32(s.rank + p), global_index = load32(s.selected_index + p), raw = load32(s.selected_raw + p),
            lane = load32(lanes), byte_offset;
        P32 mask;
        TMULS(byte_offset, rank, 4);
        TCMPS<CmpMode::LT>(mask, lane, min_i(32, take - p));
        // Remove the private ordering bit used for cutoff ties.
        TANDS(global_index, global_index, 0xffffff);
        scatter32(out_indices, global_index, byte_offset, mask);
        scatter32(s.sorted_raw, raw, byte_offset, mask);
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
