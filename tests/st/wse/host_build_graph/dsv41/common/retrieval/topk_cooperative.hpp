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
#include <wse/pipe_sync.h>
#include "topk_bf16.hpp"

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
