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
#include "../../../../kernels/incore/kernel.h"

// Stable bias-corrected selection for Target (384 to 6) and Draft (128 to 3).
// The radix threshold uses BF16 keys. PE0 resolves the complete boundary bin
// with FP32 scores and original column order, then normalizes unbiased weights.

namespace gate_math {
using namespace pto;

template <unsigned TopK>
inline void normalize_top(const float *logits, int32_t *ids, float *weights) {
    float total = 0.f;
    for (unsigned j = 0; j < TopK; ++j) {
        weights[j] = logits[ids[j]];
        total += weights[j];
    }
    total += 1e-20f;
    for (unsigned j = 0; j < TopK; ++j)
        weights[j] = weights[j] / total * 1.5f;
}

// ===== Bucket radix-select scratch =====
//
// The 4 PEs share local SRAM. hist needs 256 bins + 1 padding element (see source topk_tiled.md) +
// the suffix_cumsum zero boundary, for a total of 512 int32 elements.
constexpr unsigned kLane = 32;
constexpr unsigned kHistBins = 256;
constexpr unsigned kNCols = 384;  // 12 cells of 32 lanes

struct RadixScratch {
    alignas(64) int32_t hist[kHistBins * 2];     // 256 bin + 256 padding
    alignas(64) int32_t control[4][32];          // Threshold broadcast from PE0 to all 4 PEs
    alignas(64) uint16_t keys[kNCols];           // BF16 sorting keys
    alignas(64) int32_t indices[kNCols];         // Original indices
    alignas(64) int32_t selected_index[kNCols];  // Compaction includes the full threshold bin.
    int32_t slots;                               // Used by compact
};

using C32 = VecTileM32<int32_t, kLane, 1>;
using U16 = VecTileM32<uint16_t, kLane, 2, kLane, 1>;
using P32 = PredicateTile<C32>;

// The quadratic term preserves small exp(-|x|)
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
// Stages 0 and 1 of qli/topk_cooperative.hpp select the high and low key bytes.
// Gate resolves ties with the full FP32 scores below.
inline int radix_round(RadixScratch &s, int n, int pe, int score_prefix, int remaining) {
    if (pe == 0) {
        VecTileM32<int32_t, kLane, 16> zero;
        TEXPANDS(zero, 0);
        global_tensor<int32_t, RowMajor<kLane, 16>> bins(s.hist);
        TSTORE(bins, zero);
    }
    shared_barrier();  // Publishes zeroed bins and keys/indices from the preceding round

    // Each PE handles n/4 elements in cells of 32, with stride=4*32.
    for (int p = pe * kLane; p < n; p += 4 * kLane) {
        U16 keys;
        global_tensor<uint16_t, RowMajor<kLane, 1>> kg(s.keys + p);
        TLOAD(keys, kg);
        C32 key, active, digit, offset, old;
        TCVT(key, keys);
        TEXPANDS(active, 1);
        if (score_prefix < 0) {
            TSHRS(digit, key, 8);
        } else {
            C32 high;
            P32 pred;
            TSHRS(high, key, 8);
            TCMPS<CmpMode::EQ>(pred, high, score_prefix);
            TSELS(active, pred, 0, active);
            TANDS(digit, key, 255);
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

// Include the entire boundary bin for the final FP32 tie break on PE0.
inline void compact_radix(RadixScratch &s, int n, int threshold) {
    for (int p = 0; p < n; p += kLane) {
        U16 ku;
        global_tensor<uint16_t, RowMajor<kLane, 1>> kg(s.keys + p);
        TLOAD(ku, kg);
        C32 key, idx = load32(s.indices + p), active, zero;
        TCVT(key, ku);
        P32 pm;
        TEXPANDS(zero, 0);
        TCMPS<CmpMode::GE>(pm, key, threshold);
        TEXPANDS(active, 1);
        TSELS(active, pm, 0, active);
        C32 slot, byte;
        mgather_add(slot, reinterpret_cast<int32_t *>(&s.slots), zero, active);
        TMULS(byte, slot, 4);
        mscatter_mask(s.selected_index, idx, byte, pm);
    }
}

// A score row occupies complete Core4 waves of 32 lanes per PE.
template <unsigned Columns, unsigned TopK>
inline void select_radix(float *scores, const float *bias, int32_t *ids, float *weights, RadixScratch &s, int pe) {
    static_assert(Columns <= kNCols && Columns % (4 * kLane) == 0 && TopK <= Columns);
    // Scores remain in tile registers for reuse, without TLOAD from SRAM (source principle 5).
    {
        int n = Columns;
        for (int p = pe * kLane; p < n; p += 4 * kLane) {
            VecTileM32<float, kLane, 1> lv, sv;
            global_tensor<float, RowMajor<kLane, 1>> lm(scores + p);
            TLOAD(lv, lm);
            sqrtsoftplus_tile(sv, lv);
            // TSTORE serves only subsequent PE0 scalar normalization (no cross-PE transfer).
            global_tensor<float, RowMajor<kLane, 1>> sm(scores + p);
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
            // Ascending keys preserve score order. Compaction keeps the entire threshold bin.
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

    int control = radix_round(s, Columns, pe, -1, TopK);
    int high = control & 255, remaining = control >> 8;
    control = radix_round(s, Columns, pe, high, remaining);
    int threshold = (high << 8) | (control & 255);

    // Only PE0 performs compact + output: radix_round's shared-tile relay has synchronized all 4 PEs,
    // so PE1-3 return here (no block.sync wait for compact is needed).
    if (pe != 0) return;

    s.slots = 0;
    compact_radix(s, Columns, threshold);

    // compact selects key > threshold directly and all elements with key == threshold.
    // There may be excess elements. Take the first TopK by descending rank and then ascending index.
    int count = s.slots;
    for (unsigned i = 0; i < unsigned(count < TopK ? count : TopK); ++i) {
        for (unsigned j = i + 1; j < unsigned(count); ++j) {
            unsigned ai = s.selected_index[i], aj = s.selected_index[j];
            float ri = scores[ai] + bias[ai], rj = scores[aj] + bias[aj];
            if (rj > ri || (rj == ri && ai > aj)) {
                s.selected_index[i] = aj;
                s.selected_index[j] = ai;
            }
        }
    }
    for (unsigned j = 0; j < TopK; ++j)
        ids[j] = s.selected_index[j];
    normalize_top<TopK>(scores, ids, weights);
}

// Eight independent MX32 rows fit one M16 compute tile. A PE handles 40
// consecutive groups, so every iteration has eight complete rows.
constexpr unsigned QuantGroups = 8;
template <bool RoundUp = false>
[[gnu::always_inline]] inline void
quantize_tile(pto::VecTileM16<__bf16, QuantGroups, 32> &input, uint8_t *codes, uint8_t *scales) {
    pto::VecTileM16<__fp8_e4m3, QuantGroups, 32> packed;
    pto::global_tensor<__fp8_e4m3, pto::RowMajor<QuantGroups, 32>> dst(reinterpret_cast<__fp8_e4m3 *>(codes));
    if constexpr (RoundUp) {
        using Values = pto::VecTileM16<float, QuantGroups, 32>;
        using Scale = pto::VecTileM16<float, QuantGroups, 1>;
        Values values, magnitude, normalized;
        pto::VecTileM16<float, QuantGroups, 32, QuantGroups, 1> maximum;
        Scale peak, bounded, raw_scale, factor;
        pto::VecTileM16<__fp8_e8m0, QuantGroups, 1> encoded;
        pto::TCVT(values, input);
        pto::TABS(magnitude, values);
        pto::TROWMAX(maximum, magnitude);
        pto::TROWEXPAND(peak, maximum);
        pto::TMAXS(bounded, peak, 1e-4f);
        pto::TMULS(raw_scale, bounded, 1.f / 448.f);
        pto::TCVT<pto::LINX_RUP>(encoded, raw_scale);
        pto::TCVT(factor, encoded);
        pto::TROWEXPANDDIV(normalized, values, factor);
        pto::TCVT<pto::LINX_RNE>(packed, normalized);
        pto::global_tensor<__fp8_e8m0, pto::RowMajor<QuantGroups, 1>> dst_scale(reinterpret_cast<__fp8_e8m0 *>(scales));
        pto::TSTORE(dst_scale, encoded);
    } else {
        pto::VecTileM16<uint8_t, QuantGroups, 1> scale;
        pto::global_tensor<uint8_t, pto::RowMajor<QuantGroups, 1>> dst_scale(scales);
        dsv41::quantize_ocp32_groups<QuantGroups>(input, packed, scale);
        pto::TSTORE(dst_scale, scale);
    }
    pto::TSTORE(dst, packed);
}
template <bool RoundUp = false>
[[gnu::always_inline]] inline void quantize_mx32(const __bf16 *source, uint8_t *codes, uint8_t *scales) {
    pto::VecTileM16<__bf16, QuantGroups, 32> input;
    pto::global_tensor<__bf16, pto::RowMajor<QuantGroups, 32>> src(source);
    pto::TLOAD(input, src);
    quantize_tile<RoundUp>(input, codes, scales);
}
template <unsigned Columns>
void gate_partial(unsigned rank, unsigned pe, __bf16 *x_input, __bf16 *weight, float *scores) {
    if (rank >= 80) return;
    constexpr unsigned per_pe = Columns / 4;
    for (unsigned n = per_pe * pe; n < per_pe * (pe + 1); n += 16) {
        pto::CubeTileM32<__bf16, 8, 64> x;          // M=8 (batch), K=64 (hidden slice)
        pto::CubeTileN8<__bf16, 64, 16> w;          // K=64, N=16 (expert slice)
        pto::CubeAccumulatorM32<float, 8, 16> acc;  // FP32 accumulator
        pto::global_tensor<__bf16, pto::RowMajor<8, 64>> src(x_input);
        pto::global_tensor<__bf16, pto::RowMajor<64, Columns>> wt(weight + n);
        pto::global_tensor<float, pto::RowMajor<8, Columns>> logits(scores + n);
        pto::TLOAD(x, src);
        pto::TLOAD(w, wt);
        pto::TMATMUL(acc, x, w);
        pto::TSTORE(logits, acc);
    }
}

}  // namespace gate_math
