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
#include "../../../../common/shared_relay.h"

// Gate routing scores: sqrtsoftplus scoring + noaux_tc top-6 selection.
// Pipeline stage 40 (gate_select): input is the complete logits[8,384] from stages 38->39,
// with each of 8 query roots (ranks 0..7) handling one token. Implements the final three steps:
//
//   score   = sqrt(softplus(logit)) = sqrt(log(1 + exp(logit)))
//   rank    = score + bias                 (bias affects selection, not weights)
//   weight  = score                        (weights exclude bias)
//   top-6   = argmax_k(rank)                (stable: equal rank favors smaller indices)
//   weights = score[top6] * 1.5 / sum(score[top6])
//
// Nonlinear sqrtsoftplus uses vectorized tile operations on 384 logits (3 chunks x 32 per PE,
// using VEC TEXP/TLOG/TSQRT). Each PE computes its own 96-element slice,
// retaining tile registers for direct key conversion (no SRAM-mediated cross-PE transfer, source principle 5).
//
// Four PEs cooperate on bucket radix selection.
// In-core synchronization relays a tile through shared tile registers (TMOV), without block.sync
// (source principle 6).
// The pinned source rationale (topk-scalar-vs-tile-radix-gate) reports that, for 384->6, bucket selection uses
// 5-15x fewer operations, with TLSU same-bin histogram serialization as the bottleneck (atom_beat_latency=4 + L2 round
// trip); this is source commentary, not a measurement from this migration.

namespace gate_math {
using namespace pto;

// ===== Shared weight normalization: scalar, 6 elements =====
inline void normalize_top6(float *logits, int32_t *ids, float *weights) {
    float total = 1e-20f;
    for (unsigned j = 0; j < 6; ++j) {
        weights[j] = logits[ids[j]];
        total += weights[j];
    }
    for (unsigned j = 0; j < 6; ++j)
        weights[j] = weights[j] / total * 1.5f;
}

// ===== Bucket radix-select scratch =====
//
// The 4 PEs share in-core GM. hist needs 256 bins + 1 padding element (see source topk_tiled.md) +
// the suffix_cumsum zero boundary, for a total of 512 int32 elements.
constexpr unsigned kLane = 32;
constexpr unsigned kHistBins = 256;
constexpr unsigned kNCols = 384;  // 12 cells of 32 lanes
constexpr unsigned kTopK = 6;

struct RadixScratch {
    alignas(512) int32_t hist[kHistBins * 2];     // 256 bin + 256 padding
    alignas(128) int32_t control[4][32];          // Threshold broadcast from PE0 to all 4 PEs
    alignas(512) uint16_t keys[kNCols];           // FP16 sorting keys
    alignas(512) int32_t indices[kNCols];         // Original indices
    alignas(512) int32_t selected_index[kNCols];  // Output (compact may select >6; sort and take the first 6)
    alignas(512) float selected_score[kTopK];     // Output
    int32_t slots;                                // Used by compact
};

using C32 = VecTileM32<int32_t, kLane, 1>;
using U16 = VecTileM32<uint16_t, kLane, 2, kLane, 1>;
using P32 = PredicateTile<C32>;

// Each PE computes three score tiles. The quadratic term preserves small exp(-|x|)
// values when 1 + exp(-|x|) rounds to 1 in FP32.
inline void sqrtsoftplus_tile(VecTileM32<float, kLane, 1> &sv, VecTileM32<float, kLane, 1> &lv) {
    VecTileM32<float, kLane, 1> neg, az, zv, z2v, small, one_z, big, lv_lp, pos, spv;
    TMULS(neg, lv, -1.0f);
    TABS(az, neg);         // |x|
    TMULS(az, az, -1.0f);  // -|x|; exp(-|x|) avoids overflow
    TEXP(zv, az);          // z = exp(-|x|) ∈ (0, 1]
    TMUL(z2v, zv, zv);     // z²
    TMULS(small, z2v, 0.5f);
    TSUB(small, zv, small);  // z - z²/2
    TADDS(one_z, zv, 1.0f);
    TLOG(big, one_z);         // log(1 + z)
    TMAX(lv_lp, small, big);  // log1p(z)
    TMAXS(pos, lv, 0.0f);     // max(x, 0)
    TADD(spv, pos, lv_lp);    // softplus(x)
    TSQRT(sv, spv);           // score = sqrt(softplus)
}

inline constexpr int32_t kLanes[32] = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
                                       16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};

inline C32 load32(const int32_t *p) {
    C32 t;
    global_tensor<int32_t, RowMajor<kLane, 1>> g(p);
    TLOAD(t, g);
    return t;
}
inline C32 load_lanes() { return load32(kLanes); }
inline void store32(int32_t *p, C32 &t) {
    global_tensor<int32_t, RowMajor<kLane, 1>> g(p);
    TSTORE(g, t);
}
inline int min_i(int a, int b) { return a < b ? a : b; }

// MGATHER_ADD: atomic add at base[index] with value, returning the old value; same-address operations serialize.
inline void mgather_add(C32 &old, int32_t *base, C32 &offset, C32 &value) {
    MGATHER_ADD(old, reinterpret_cast<uint64_t>(base), offset, value, 1, kLane);
}
inline void mscatter_mask(int32_t *base, C32 &data, C32 &byte, P32 &mask) {
    global_tensor<int32_t, RowMajor<kNCols, 1>> g(base);
    MSCATTER_MASK(g, data, byte, mask);
}

// 256-bin suffix cumsum: 8 groups of 32 lanes, with intra-group TSHUF reduction and inter-group carry.
inline void suffix_cumsum(int32_t *hist) {
    for (int g = 0; g < 8; ++g) {
        C32 chunk = load32(hist + 32 * g);
        using Ctrl = VecTileM32<uint32_t, kLane, 1>;
        for (int shift = 1; shift <= 16; shift <<= 1) {
            Ctrl ctl;
            TEXPANDS(ctl, uint32_t(shift));
            C32 shifted;
            TSHUF(shifted, chunk, ctl, 1ull | (4ull << 8) | (1ull << 16));
            TADD(chunk, chunk, shifted);
        }
        store32(hist + 32 * g, chunk);
    }
    for (int g = 6; g >= 0; --g) {
        using Ctrl = VecTileM32<uint32_t, kLane, 1>;
        Ctrl first;
        TEXPANDS(first, uint32_t(0));
        C32 carry, cur = load32(hist + 32 * g), next = load32(hist + 32 * (g + 1));
        TSHUF(carry, next, first, 3ull | (4ull << 8) | (1ull << 16));
        TADD(cur, cur, carry);
        store32(hist + 32 * g, cur);
    }
}

// Finds the threshold: first bin with H[bin] < remaining (suffix-cumsum direction, selecting larger keys).
inline int find_threshold(const int32_t *hist, int remaining) {
    for (int g = 0; g < 8; ++g) {
        C32 v = load32(hist + g * kLane);
        const uint64_t m = TCMPS<CmpMode::LT>(v, remaining);
        if (m) return g * kLane + int(__builtin_ctzll(m)) - 1;
    }
    return 255;
}

// Rendezvous: 4 PEs publish a zero tile and read every publication back.
// The data is unused; the four consumes wait until every PE has published.
// Source rationale: cooperative::Group::sync() uses volatile SRAM polling, contrary to source principle 6.
inline void shared_barrier() {
    C32 src, g0, g1, g2, g3;
    TEXPANDS(src, 0);
    dsv41::relay_core4(g0, g1, g2, g3, src);
}

// PE0 broadcasts one int32 through a shared tile register (no SRAM staging, source principle 5).
// Each lane of PE0's tile contains value; every PE reads that publication back.
// Source rationale contrasts this with broadcast_control volatile SRAM stores + block.sync.
//
// A PE-dependent branch (if pe==0) before the relay makes the 4 PEs reach TMOV with different BPCs,
// so they attach to different shared generations.
// A ternary expression performs scalar selection so all 4 PEs follow the same TEXPANDS->TMOV path.
inline int shared_broadcast(int value, RadixScratch &s, int pe) {
    C32 src, g0, g1, g2, g3;
    int myval = (pe == 0) ? value : 0;  // Scalar selection, no branch
    TEXPANDS(src, myval);               // Same instruction on all 4 PEs (myval passed through a GPR)
    dsv41::relay_core4(g0, g1, g2, g3, src);
    if (pe == 0) return value;   // Branch is safe after every PE has published
    store32(s.control[pe], g0);  // PE1-3 extract PE0's lane 0 from the tile
    return s.control[pe][0];
}

// ===== Bucket radix-select: 4 cooperating PEs =====
//
// Uses the radix_round structure from source qli/topk_cooperative.hpp, adapted to gate FP32 scores
// + K=6 + N=384. Stages 0/1 select the high/low key byte; stage 2 uses four original-index rounds
// for tie-breaking (smaller indices preserve stability).
inline int radix_round(
    RadixScratch &s, int n, int pe, int stage, int score_prefix, int index_prefix, uint32_t index_mask, int shift,
    int remaining
) {
    if (pe == 0) {
        VecTileM32<int32_t, kLane, 16> zero;
        TEXPANDS(zero, 0);
        global_tensor<int32_t, RowMajor<kLane, 16>> bins(s.hist);
        TSTORE(bins, zero);
    }
    shared_barrier();  // Publishes zeroed bins and keys/indices from the preceding round

    // Each PE handles n/4 elements in cells of 32, with stride=4*32.
    for (int p = pe * kLane; p < n; p += 4 * kLane) {
        C32 lane = load_lanes(), active, digit, offset, old;
        P32 pred;
        TCMPS<CmpMode::LT>(pred, lane, min_i(kLane, n - p));
        TEXPANDS(active, 1);
        TSELS(active, pred, 0, active);

        if (stage == 0) {
            // High byte of the sorting key.
            U16 ku;
            global_tensor<uint16_t, RowMajor<kLane, 1>> kg(s.keys + p);
            TLOAD(ku, kg);
            C32 key;
            TCVT(key, ku);
            TSHRS(digit, key, 8);
        } else if (stage == 1) {
            // Low key byte; only lanes whose high byte matches score_prefix participate.
            U16 ku;
            global_tensor<uint16_t, RowMajor<kLane, 1>> kg(s.keys + p);
            TLOAD(ku, kg);
            C32 key;
            TCVT(key, ku);
            C32 high;
            TSHRS(high, key, 8);
            TCMPS<CmpMode::EQ>(pred, high, score_prefix);
            TEXPANDS(active, 1);
            TSELS(active, pred, 0, active);
            TANDS(digit, key, 255);
        } else {
            // Stage 2: ties are broken by original-index bytes (smaller index = descending digit).
            U16 ku;
            global_tensor<uint16_t, RowMajor<kLane, 1>> kg(s.keys + p);
            TLOAD(ku, kg);
            C32 key;
            TCVT(key, ku);
            TCMPS<CmpMode::EQ>(pred, key, score_prefix);
            TEXPANDS(active, 1);
            TSELS(active, pred, 0, active);  // Only lanes whose complete key matches the threshold participate
            C32 idx = load32(s.indices + p), prefix, upper;
            TANDS(prefix, idx, int32_t(index_mask));
            TCMPS<CmpMode::EQ>(pred, prefix, index_prefix);
            TEXPANDS(active, 1);
            TSELS(active, pred, 0, active);
            TSHRS(digit, idx, shift);
            TANDS(digit, digit, 255);
            TEXPANDS(upper, 255);
            TSUB(digit, upper, digit);  // 255-digit (descending selection favors smaller indices)
        }
        TMULS(offset, digit, 4);
        mgather_add(old, s.hist, offset, active);
    }
    shared_barrier();  // GM atomic additions are complete and visible

    int packed = 0;
    if (pe == 0) {
        suffix_cumsum(s.hist);
        int threshold = find_threshold(s.hist, remaining);
        int above = *reinterpret_cast<volatile int32_t *>(s.hist + threshold + 1);
        packed = threshold | ((remaining - above) << 8);
    }
    return shared_broadcast(packed, s, pe);
}

// compact scatters elements with key>threshold into selected (selecting the k highest scores).
// After key transformation, larger scores have larger keys; GT selects larger scores.
// PE0 handles all 384 elements (stride=kLane); PE1-3 have already returned.
inline void compact_radix(RadixScratch &s, int n, int threshold, int limit, int pe) {
    for (int p = 0; p < n; p += kLane) {
        U16 ku;
        global_tensor<uint16_t, RowMajor<kLane, 1>> kg(s.keys + p);
        TLOAD(ku, kg);
        C32 key, idx = load32(s.indices + p), lane = load_lanes();
        TCVT(key, ku);
        C32 active, eq, le, valid, zero;
        P32 pm;
        TEXPANDS(zero, 0);
        TCMPS<CmpMode::GT>(pm, key, threshold);
        TEXPANDS(active, 1);
        TSELS(active, pm, 0, active);
        TCMPS<CmpMode::EQ>(pm, key, threshold);
        TEXPANDS(eq, 1);
        TSELS(eq, pm, 0, eq);
        TCMPS<CmpMode::LE>(pm, idx, limit);
        TEXPANDS(le, 1);
        TSELS(le, pm, 0, le);
        TAND(eq, eq, le);
        TOR(active, active, eq);
        TCMPS<CmpMode::LT>(pm, lane, min_i(kLane, n - p));
        TEXPANDS(valid, 1);
        TSELS(valid, pm, 0, valid);
        TAND(active, active, valid);
        TCMPS<CmpMode::NE>(pm, active, 0);
        C32 slot, byte;
        mgather_add(slot, reinterpret_cast<int32_t *>(&s.slots), zero, active);
        TMULS(byte, slot, 4);
        mscatter_mask(s.selected_index, idx, byte, pm);
    }
}

// ===== Bucket top-6 entry: 4 cooperating PEs =====
//
// Input: scores[384] FP32 (raw logits; the caller has not applied sqrtsoftplus).
// Output: ids[6] int32 + weights[6] FP32.
//
// Distributed sqrtsoftplus: each PE computes its 96-element slice (3x32, stride=128),
// retaining tile registers for direct key conversion (no SRAM staging, source principle 5);
// TSTORE also writes SRAM solely for subsequent scalar normalization by PE0.
//
// All synchronization relays tiles through shared tile registers, without block.sync (source principle 6).
inline void
select_six_radix(const float *scores, const float *bias, int32_t *ids, float *weights, RadixScratch &s, int pe) {
    // Each PE computes sqrtsoftplus + key conversion for its 96-element slice (3 chunks x 32).
    // Scores remain in tile registers for reuse, without TLOAD from SRAM (source principle 5).
    {
        int n = kNCols;
        for (int p = pe * kLane; p < n; p += 4 * kLane) {
            VecTileM32<float, kLane, 1> lv, sv;
            global_tensor<float, RowMajor<kLane, 1>> lm(const_cast<float *>(scores) + p);
            TLOAD(lv, lm);
            sqrtsoftplus_tile(sv, lv);
            // TSTORE serves only subsequent PE0 scalar normalization (no cross-PE transfer).
            global_tensor<float, RowMajor<kLane, 1>> sm(const_cast<float *>(scores) + p);
            TSTORE(sm, sv);
            // Key conversion uses sv directly in tile registers, without TLOAD.
            VecTileM32<float, kLane, 1> bv, rv;
            global_tensor<float, RowMajor<kLane, 1>> bg(const_cast<float *>(bias) + p);
            TLOAD(bv, bg);
            TADD(rv, sv, bv);
            VecTileM32<__bf16, kLane, 2, kLane, 1> bf;
            TCVT(bf, rv);
            global_tensor<__bf16, RowMajor<kLane, 1>> bk(reinterpret_cast<__bf16 *>(s.keys + p));
            TSTORE(bk, bf);
            // Sorting-key conversion (qli style): positive key=bits|0x8000 (larger), negative key=~bits (smaller).
            // Ascending keys follow ascending scores; compact uses GT to select larger keys and scores.
            U16 bits;
            global_tensor<uint16_t, RowMajor<kLane, 1>> kg(s.keys + p);
            TLOAD(bits, kg);
            U16 magnitude, negative, key, zero;
            PredicateTile<U16> mask;
            TANDS(magnitude, bits, uint16_t(0x7fff));
            TCMPS<CmpMode::EQ>(mask, magnitude, uint16_t(0));
            TEXPANDS(zero, uint16_t(0));
            TSEL(bits, mask, zero, bits);
            TNOT(negative, bits);
            TORS(key, bits, uint16_t(0x8000));
            TANDS(magnitude, bits, uint16_t(0x8000));
            TCMPS<CmpMode::NE>(mask, magnitude, uint16_t(0));
            TSEL(key, mask, negative, key);
            global_tensor<uint16_t, RowMajor<kLane, 1>> kout(s.keys + p);
            TSTORE(kout, key);
            C32 idx, lane = load_lanes();
            TADDS(idx, lane, p);
            store32(s.indices + p, idx);
        }
    }
    shared_barrier();  // All 4 PEs finish writing keys/indices before radix_round

    // Stage 0: high key byte; stage 1: low byte. Stage 2 index tie-breaking is skipped;
    // compact selects the entire threshold bin, then scalar selection fills the final 6 positions.
    int control = radix_round(s, kNCols, pe, 0, 0, 0, 0, 8, kTopK);
    int high = control & 255, remaining = control >> 8;
    control = radix_round(s, kNCols, pe, 1, high, 0, 0, 0, remaining);
    int threshold = (high << 8) | (control & 255);

    // Only PE0 performs compact + output: radix_round's shared-tile relay has synchronized all 4 PEs,
    // so PE1-3 return here (no block.sync wait for compact is needed).
    if (pe != 0) return;

    s.slots = 0;
    compact_radix(s, kNCols, threshold, 0x7fffffff, pe);

    // compact selects key > threshold directly and all elements with key == threshold.
    // There may be >6 elements: take the first 6 by descending rank and then ascending index.
    int count = s.slots;
    for (unsigned i = 0; i < unsigned(count < kTopK ? count : kTopK); ++i) {
        for (unsigned j = i + 1; j < unsigned(count); ++j) {
            unsigned ai = s.selected_index[i], aj = s.selected_index[j];
            float ri = scores[ai] + bias[ai], rj = scores[aj] + bias[aj];
            if (rj > ri || (rj == ri && ai > aj)) {
                s.selected_index[i] = aj;
                s.selected_index[j] = ai;
            }
        }
    }
    for (unsigned j = 0; j < kTopK; ++j)
        ids[j] = s.selected_index[j];
    normalize_top6(const_cast<float *>(scores), ids, weights);
}

}  // namespace gate_math
