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

namespace index_cache_tile {
using namespace pto;
using BF = __bf16;

inline float expanded(uint16_t bits) { return __builtin_bit_cast(float, uint32_t(bits) << 16); }

using Floats = VecTileM16<float, 1, 32>;
using Bf16 = VecTileM16<BF, 1, 32>;
using FloatMem = global_tensor<float, RowMajor<1, 32>>;
using PackedPairs = VecTileM32<uint16_t, 32, 2, 16, 2>;
using RoundedPairs = VecTileM32<BF, 32, 2, 16, 2>;
using FloatPairs = VecTileM32<float, 32, 2, 16, 2>;

template <class Input>
__attribute__((always_inline)) inline void rotate_pairs(Input &packed, PackedPairs &interleaved, const float *cs) {
    using Words = VecTileM32<uint32_t, 32, 1, 16, 1>;
    using Pairs = VecTileM32<float, 32, 1, 16, 1>;
    using Bf16Pairs = VecTileM32<BF, 32, 2, 16, 1>;
    global_tensor<float, RowMajor<16, 2>> cos_mem(const_cast<float *>(cs)), sin_mem(const_cast<float *>(cs + 1));
    Pairs cosine, sine;
    TLOAD(cosine, cos_mem);
    TLOAD(sine, sin_mem);

    Words even_bits, odd_bits, even_wide, odd_wide;
    TUNPACK(even_bits, packed, 0x0200);
    TUNPACK(odd_bits, packed, 0x0202);
    TSHLS(even_wide, even_bits, 16);
    TSHLS(odd_wide, odd_bits, 16);
    auto x = reinterpret_tile<float>(even_wide);
    auto y = reinterpret_tile<float>(odd_wide);
    Pairs direct, cross, even, odd;
    TMUL(direct, x, cosine);
    TMUL(cross, y, sine);
    TSUB(even, direct, cross);
    TMUL(direct, y, cosine);
    TMUL(cross, x, sine);
    TADD(odd, direct, cross);

    Bf16Pairs even_bf16, odd_bf16;
    TCVT<LINX_RNE>(even_bf16, even);
    TCVT<LINX_RNE>(odd_bf16, odd);
    TCVT(even, even_bf16);
    TCVT(odd, odd_bf16);
    auto even_words = reinterpret_tile<uint32_t>(even);
    auto odd_words = reinterpret_tile<uint32_t>(odd);
    TUNPACK(even_bits, even_words, 0x0202);
    TUNPACK(odd_bits, odd_words, 0x0202);
    TPACK(interleaved, even_bits, odd_bits, 0x0202);
}

__attribute__((noinline)) inline void rotate(const uint16_t *input, uint16_t *output, const float *cs) {
    global_tensor<uint16_t, RowMajor<16, 2>> source(const_cast<uint16_t *>(input)), dest(output);
    PackedPairs packed, interleaved;
    TLOAD(packed, source);
    rotate_pairs(packed, interleaved, cs);
    TSTORE(dest, interleaved);
}
__attribute__((noinline)) inline uint16_t encode_main_group(const uint16_t *source, uint8_t *output) {
    using Bits = VecTileM16<uint16_t, 1, 16>;
    using Peak = VecTileM16<uint16_t, 1, 16, 1, 1>;
    using Values = VecTileM16<float, 1, 16>;
    using F4 = __fp4_e2m1x2;
    using Codes = VecTileM16<F4, 1, 16>;
    Bits bits, exponents;
    Peak maximum;
    uint16_t max_bits;
    global_tensor<uint16_t, RowMajor<1, 16>> in(const_cast<uint16_t *>(source));
    global_tensor<uint16_t, RowMajor<1, 1>> peak(&max_bits);
    TLOAD(bits, in);
    TANDS(exponents, bits, uint16_t(0x7f80));
    TROWMAX(maximum, exponents);
    TSTORE(peak, maximum);
    const unsigned e = *static_cast<volatile uint16_t *>(&max_bits) >> 7;
    const uint16_t scale = e == 255 ? 0x7f81 : e > 2 ? (e - 2) << 7 : 0;
    if (e == 0 || e == 255) {
        for (unsigned j = 0; j < 8; ++j)
            output[j] = 0;
        return scale;
    }
    auto input = reinterpret_tile<BF>(bits);
    Values values, scaled;
    TCVT(values, input);
    TMULS(scaled, values, expanded(0x7f00 - scale));
    Codes codes;
    Values lower, bounded;
    // Native packed-four overflow represents 4.0; finite saturation preserves
    // the source conversion's positive and negative 6.0 endpoints.
    TMAXS(lower, scaled, -6.0f);
    TMINS(bounded, lower, 6.0f);
    TCVT<LINX_RNE>(codes, bounded);
    // A packed TLSU store uses a wider transaction than this 8-byte Bailu
    // group. Stage the codes locally, then publish exactly the owned bytes.
    alignas(16) uint8_t packed[16];
    global_tensor<F4, RowMajor<1, 16>> dst(reinterpret_cast<F4 *>(packed));
    TSTORE(dst, codes);
    for (unsigned j = 0; j < 8; ++j)
        output[j] = packed[j];
    return scale;
}

__attribute__((noinline)) inline void norm_partial(const float *input, float *output) {
    Floats raw, values, squares;
    Bf16 bf;
    FloatMem src(const_cast<float *>(input));
    TLOAD(raw, src);
    TCVT<LINX_RNE>(bf, raw);
    TCVT(values, bf);
    TMUL(squares, values, values);
    VecTileM16<float, 1, 32, 1, 1> sum;
    global_tensor<float, RowMajor<1, 1>> part(output);
    TROWSUM(sum, squares);
    TSTORE(part, sum);
}

__attribute__((always_inline)) inline void
normalize(const float *input, const float *weights, float inv, RoundedPairs &rounded) {
    FloatPairs raw, values, scaled, gamma;
    RoundedPairs bf;
    global_tensor<float, RowMajor<16, 2>> src(const_cast<float *>(input));
    TLOAD(raw, src);
    TCVT<LINX_RNE>(bf, raw);
    TCVT(values, bf);
    global_tensor<float, RowMajor<16, 2>> gamma_mem(const_cast<float *>(weights));
    TLOAD(gamma, gamma_mem);
    TMULS(scaled, values, inv);
    TMUL(scaled, scaled, gamma);
    TCVT<LINX_RNE>(rounded, scaled);
}

template <class Input>
__attribute__((always_inline)) inline void quantize_index_group(Input &raw, uint8_t *output, uint8_t &scale) {
    using RowPeaks = VecTileM32<float, 32, 2, 16, 1>;
    using Peak = VecTileM32<float, 32, 2, 1, 1>;
    using Codes = VecTileM32<__fp4_e2m1x2, 32, 8, 16, 2>;

    FloatPairs values, magnitude, ordered;
    PredicateTile<FloatPairs> predicate;
    TCVT(values, raw);
    TABS(magnitude, values);
    // The original ordered comparison ignored NaNs when computing the peak.
    TCMP<CmpMode::EQ>(predicate, magnitude, magnitude);
    TEXPANDS(ordered, 0.0f);
    TSEL(ordered, predicate, magnitude, ordered);
    RowPeaks row_maximum;
    Peak maximum;
    float peak;
    global_tensor<float, RowMajor<1, 1>> peak_mem(&peak);
    TROWMAX(row_maximum, ordered);
    TCOLMAX(maximum, row_maximum);
    TSTORE(peak_mem, maximum);

    const uint32_t bits = __builtin_bit_cast(uint32_t, *static_cast<volatile float *>(&peak));
    const int exponent = int(bits >> 23) - 2 + int((bits & 0x7fffff) > 0x400000);
    scale = uint8_t(exponent < 1 ? 1 : exponent);
    FloatPairs divisor, scaled, chosen, level;
    TEXPANDS(divisor, __builtin_bit_cast(float, uint32_t(scale) << 23));
    TDIV(scaled, values, divisor);
    TABS(magnitude, scaled);

    // Select exact representable magnitudes before packing. A strict comparison
    // keeps the lower magnitude at each midpoint, including 0.75 and 1.75.
    constexpr float midpoints[] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
    constexpr float levels[] = {0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    TEXPANDS(chosen, 0.0f);
#pragma clang loop unroll(full)
    for (unsigned i = 0; i < 7; ++i) {
        TCMPS<CmpMode::GT>(predicate, magnitude, midpoints[i]);
        TEXPANDS(level, levels[i]);
        TSEL(chosen, predicate, level, chosen);
    }
    TCMPS<CmpMode::LT>(predicate, scaled, 0.0f);
    TNEG(level, chosen);
    TSEL(chosen, predicate, level, chosen);

    Codes codes;
    TCVT<LINX_RNE>(codes, chosen);
    global_tensor<__fp4_e2m1x2, RowMajor<16, 2>> dest(reinterpret_cast<__fp4_e2m1x2 *>(output));
    TSTORE(dest, codes);
}

// Each shard owns only its code bytes and its two or four scale bytes.
inline void publish_key_bytes(uint8_t *split, uint8_t *combined, const uint8_t *source, unsigned size) {
    for (unsigned i = 0; i < size; ++i) {
        const uint8_t value = source[i];
        split[i] = value;
        combined[i] = value;
    }
}

}  // namespace index_cache_tile
