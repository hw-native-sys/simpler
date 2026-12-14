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
namespace dsv41_li_frontend {
using namespace pto;
template <bool Standalone = true>
inline void k_quant_group32(const __bf16 *input, uint8_t *payload, uint8_t *scale) {
    using X = VecTileM32<__bf16, 32, 32, 1, 32>;
    using F = VecTileM32<float, 32, 32, 1, 32>;
    using R = VecTileM32<__bf16, 32, 32, 1, 1>;
    using C = VecTileM32<float, 32, 1, 1, 1>;
    // One PE quantizes its 32 BF16 channels into 16 payload bytes + one scale.
    X input_values, absolute_values;
    R reduced;
    C amax, scale_fp32, temporary, bit_constant, inverse_scale;
    global_tensor<__bf16, RowMajor<32, 32>> input_tensor(const_cast<__bf16 *>(input));
    TLOAD(input_values, input_tensor);
    TABS(absolute_values, input_values);
    TROWMAX(reduced, absolute_values);
    TCVT(amax, reduced);
    using Bits = VecTileM32<uint32_t, 32, 1, 1, 1>;
    Bits amax_bits, scale_bits, temporary_bits, constant_bits, inverse_scale_bits;
    TMOV(amax_bits, reinterpret_tile<uint32_t>(amax));
    PredicateTile<Bits> predicate_bits;
    // K scale uses a distinct FP32 amax/6 boundary, unlike Q quant.
    TMAXS(temporary, amax, 6.0f * 0x1p-126f);
    TMULS(scale_fp32, temporary, 1.0f / 6.0f);
    TMOV(scale_bits, reinterpret_tile<uint32_t>(scale_fp32));
    TANDS(temporary_bits, scale_bits, 0x007fffffu);
    TCMPS<CmpMode::NE>(predicate_bits, temporary_bits, 0u);
    TANDS(scale_bits, scale_bits, 0x7f800000u);
    TADDS(temporary_bits, scale_bits, 0x00800000u);
    TSEL(scale_bits, predicate_bits, temporary_bits, scale_bits);
    TMOV(scale_fp32, reinterpret_tile<float>(scale_bits));
    using E = VecTileM32<__fp8_e8m0, 32, 4, 1, 1>;
    E encoded_scale;
    TCVT(encoded_scale, scale_fp32);
    global_tensor<__fp8_e8m0, RowMajor<32, 4>> gscale(reinterpret_cast<__fp8_e8m0 *>(scale));
    TSTORE(gscale, encoded_scale);
    TEXPANDS(constant_bits, 0x7f000000u);
    TSUB(inverse_scale_bits, constant_bits, scale_bits);
    if constexpr (Standalone) {
        TCMPS<CmpMode::EQ>(predicate_bits, scale_bits, 0x7f000000u);
        TEXPANDS(constant_bits, 0x00400000u);
        TSEL(inverse_scale_bits, predicate_bits, constant_bits, inverse_scale_bits);
    }
    // Normalize by the encoded power-of-two scale before FP4 conversion.
    F values;
    TCVT(values, input_values);
    TMOV(inverse_scale, reinterpret_tile<float>(inverse_scale_bits));
    TROWEXPANDMUL(values, values, inverse_scale);
    // Standalone mode spells out FP4 rounding thresholds in descending order.
    if constexpr (Standalone) {
        F magnitude, chosen, level, signs;
        PredicateTile<F> flag;
        TABS(magnitude, values);
        TEXPANDS(chosen, 6.0f);
        auto choose = [&](float threshold, float value) __attribute__((always_inline)) {
            TCMPS<CmpMode::LE>(flag, magnitude, threshold);
            TEXPANDS(level, value);
            TSEL(chosen, flag, level, chosen);
        };
        choose(5, 4);
        choose(3.5f, 3);
        choose(2.5f, 2);
        choose(1.75f, 1.5f);
        choose(1.25f, 1);
        choose(.75f, .5f);
        choose(.25f, 0);
        using VBits = VecTileM32<uint32_t, 32, 32, 1, 32>;
        VBits value_bits, chosen_bits, sign_bits;
        TMOV(value_bits, reinterpret_tile<uint32_t>(values));
        TMOV(chosen_bits, reinterpret_tile<uint32_t>(chosen));
        TANDS(sign_bits, value_bits, 0x80000000u);
        TOR(chosen_bits, chosen_bits, sign_bits);
        TMOV(chosen, reinterpret_tile<float>(chosen_bits));
        values = chosen;
    }
    if constexpr (Standalone) {
        F zero, original;
        PredicateTile<F> flag;
        TCVT(original, input_values);
        TEXPANDS(zero, 0.f);
        TCMPS<CmpMode::EQ>(flag, original, 0.f);
        TSEL(values, flag, zero, values);
    }
    using O = VecTileM32<__fp4_e2m1x2, 32, 32, 1, 32>;
    O packed_payload;
    TCVT(packed_payload, values);
    global_tensor<__fp4_e2m1x2, RowMajor<32, 32>> payload_tensor(reinterpret_cast<__fp4_e2m1x2 *>(payload));
    TSTORE(payload_tensor, packed_payload);
}
}  // namespace dsv41_li_frontend
