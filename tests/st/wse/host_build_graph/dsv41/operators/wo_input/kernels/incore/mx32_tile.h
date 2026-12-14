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

#include "../../../../common/rope_tile.h"

namespace dsv41_rope {
// OCP MX32 quantization. Exponent extraction, zero/nonfinite selection,
// reciprocal construction and broadcast all stay in Tile registers. Only the
// final E8M0 byte and E4M3 code tile are written to SRAM.
[[gnu::always_inline]] inline void quantize_mx32(Chunk<Fp8> &codes, Chunk<Bf16> &input, uint8_t *scale) {
    Chunk<float> activation, scaled, lower, clipped;
    TCVT(activation, input);

    Chunk<uint16_t> magnitude;
    auto bits = reinterpret_tile<uint16_t>(input);
    auto &exponents = magnitude;
    using Exponent = Peak<uint16_t>;
    using Byte = Peak<uint8_t>;
    using Scale = Peak<float>;
    Exponent peak, exponent, at_least_eight, code, reciprocal_code, reciprocal_bits, special;
    // TSEL predicates use the same physical shape as the exponent operands.
    PredicateTile<Exponent> zero, nonfinite;
    TANDS(exponents, bits, 0x7f80);
    TCOLMAX(peak, exponents);
    TSHRS(exponent, peak, 7);
    TMAXS(at_least_eight, exponent, 8);
    TSUBS(code, at_least_eight, 8);
    TCMPS<CmpMode::EQ>(zero, code, 0);
    TCMPS<CmpMode::EQ>(nonfinite, exponent, 255);

    TEXPANDS(special, 254);
    TSUB(reciprocal_code, special, code);
    TSHLS(reciprocal_bits, reciprocal_code, 7);
    TEXPANDS(special, 0);
    TSEL(reciprocal_bits, zero, special, reciprocal_bits);
    TSEL(reciprocal_bits, nonfinite, special, reciprocal_bits);
    auto bf_reciprocal = reinterpret_tile<Bf16>(reciprocal_bits);
    Scale factor_inverse;
    TCVT(factor_inverse, bf_reciprocal);
    TCOLEXPANDMUL(scaled, activation, factor_inverse);
    TMAXS(lower, scaled, -448.f);
    TMINS(clipped, lower, 448.f);
    TCVT(codes, clipped);

    // The generic conversion has implementation-defined nonfinite encoding.
    // MX quantization requires E4M3FN 0x7f for every element in such a group.
    Exponent nonfinite_flag;
    Byte byte_flag;
    TEXPANDS(nonfinite_flag, 0);
    TEXPANDS(special, 1);
    TSEL(nonfinite_flag, nonfinite, special, nonfinite_flag);
    TCVT(byte_flag, nonfinite_flag);
    Chunk<uint8_t> group_flag, nan_codes, selected_codes;
    PredicateTile<Chunk<uint8_t>> group_mask;
    TCOLEXPAND(group_flag, byte_flag);
    TCMPS<CmpMode::EQ>(group_mask, group_flag, 1);
    TEXPANDS(nan_codes, 0x7f);
    auto code_bytes = reinterpret_tile<uint8_t>(codes);
    TSEL(selected_codes, group_mask, nan_codes, code_bytes);
    auto selected = reinterpret_tile<Fp8>(selected_codes);
    TCVT(codes, selected);

    // Store the E8M0 encoding itself, including reserved byte 255.
    TEXPANDS(special, 255);
    TSEL(code, nonfinite, special, code);
    Byte encoded_scale;
    TCVT(encoded_scale, code);
    global_tensor<uint8_t, RowMajor<1, 1>> scale_mem(scale);
    TSTORE(scale_mem, encoded_scale);
}
}  // namespace dsv41_rope
