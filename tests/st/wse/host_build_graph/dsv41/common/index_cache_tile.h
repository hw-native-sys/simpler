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

using PackedPairs = VecTileM32<uint16_t, 32, 2, 16, 2>;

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
    VecTileM16<uint8_t, 1, 8> bytes;
    global_tensor<uint8_t, RowMajor<1, 8>> payload(output);
    if (e == 255) {
        TEXPANDS(bytes, uint8_t{0});
        TSTORE(payload, bytes);
        return scale;
    }
    if (e == 0) TANDS(bits, bits, uint16_t(0x8000));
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
    global_tensor<uint8_t, RowMajor<1, 8>> staging(packed);
    TLOAD(bytes, staging);
    TSTORE(payload, bytes);
    return scale;
}

}  // namespace index_cache_tile
