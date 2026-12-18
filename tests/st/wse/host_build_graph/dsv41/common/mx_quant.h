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
#include <stdint.h>

namespace dsv41 {
using Ocp32Input = pto::VecTileM16<__bf16, 1, 32>;
using Ocp32Codes = pto::VecTileM16<__fp8_e4m3, 1, 32>;
using Ocp32Scale = pto::VecTileM16<uint8_t, 1, 1>;

// OCP MX32 derives its scale from the largest BF16 exponent in each group.
// Preserve scale-underflow, nonfinite and clipping semantics from the scalar exponent path.
template <unsigned Groups>
[[gnu::always_inline]] inline void quantize_ocp32_groups(
    pto::VecTileM16<__bf16, Groups, 32> &input, pto::VecTileM16<__fp8_e4m3, Groups, 32> &codes,
    pto::VecTileM16<uint8_t, Groups, 1> &scale
) {
    using namespace pto;
    using Word = VecTileM16<uint16_t, Groups, 1>;
    using Float = VecTileM16<float, Groups, 32>;
    VecTileM16<uint16_t, Groups, 32> masked;
    auto &magnitude = masked;
    VecTileM16<uint16_t, Groups, 32, Groups, 1> maximum;
    auto bits = reinterpret_tile<uint16_t>(input);
    TANDS(magnitude, bits, uint16_t{0x7f80});
    TROWMAX(maximum, magnitude);
    Word peak, exponent, clamped, byte, max_byte, zero_bits, nan_bits;
    Word biased, reciprocal_exponent, reciprocal_bits;
    TROWEXPAND(peak, maximum);
    TSHRS(exponent, peak, 7);
    TMAXS(clamped, exponent, 8);
    TSUBS(byte, clamped, 8);
    PredicateTile<Word> underflow, nonfinite;
    TCMPS<CmpMode::EQ>(underflow, byte, 0);
    TCMPS<CmpMode::EQ>(nonfinite, exponent, 255);
    TEXPANDS(max_byte, 255);
    TSEL(byte, nonfinite, max_byte, byte);
    TCVT(scale, byte);

    TEXPANDS(biased, 254);
    TSUB(reciprocal_exponent, biased, byte);
    TSHLS(reciprocal_bits, reciprocal_exponent, 7);
    TEXPANDS(zero_bits, 0);
    TEXPANDS(nan_bits, 0x7fc0);
    TSEL(reciprocal_bits, underflow, zero_bits, reciprocal_bits);
    TSEL(reciprocal_bits, nonfinite, nan_bits, reciprocal_bits);
    auto bf_reciprocal = reinterpret_tile<__bf16>(reciprocal_bits);
    VecTileM16<float, Groups, 1> reciprocal;
    TCVT(reciprocal, bf_reciprocal);
    Float values, scaled, lower, clipped;
    TCVT(values, input);
    TROWEXPANDMUL(scaled, values, reciprocal);
    TMAXS(lower, scaled, -448.f);
    TMINS(clipped, lower, 448.f);
    TCVT(codes, clipped);
}

[[gnu::always_inline]] inline void quantize_ocp32(Ocp32Input &input, Ocp32Codes &codes, Ocp32Scale &scale) {
    quantize_ocp32_groups<1>(input, codes, scale);
}

[[gnu::always_inline]] inline void
store_ocp32(Ocp32Codes &codes, Ocp32Scale &scale, __fp8_e4m3 *output, __fp8_e8m0 *output_scale) {
    pto::global_tensor<__fp8_e4m3, pto::RowMajor<1, 32>> dst(output);
    pto::global_tensor<uint8_t, pto::RowMajor<1, 1>> dst_scale(reinterpret_cast<uint8_t *>(output_scale));
    TSTORE(dst, codes);
    TSTORE(dst_scale, scale);
}

[[gnu::always_inline]] inline void quantize_ocp32(Ocp32Input &input, __fp8_e4m3 *output, __fp8_e8m0 *output_scale) {
    Ocp32Codes codes;
    Ocp32Scale scale;
    quantize_ocp32(input, codes, scale);
    store_ocp32(codes, scale, output, output_scale);
}

[[gnu::always_inline]] inline void quantize_ocp32(__bf16 *source, __fp8_e4m3 *codes, __fp8_e8m0 *scale) {
    Ocp32Input input;
    pto::global_tensor<__bf16, pto::RowMajor<1, 32>> in(source);
    TLOAD(input, in);
    quantize_ocp32(input, codes, scale);
}
}  // namespace dsv41
