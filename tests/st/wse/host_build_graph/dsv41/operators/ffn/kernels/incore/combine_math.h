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
#include <wse/pipe_sync.h>

namespace dsv41::combine {
using BF = __bf16;
constexpr unsigned width = 64, streams = 4, tile_width = 32;
using BFVec = pto::VecTileM32<BF, 1, tile_width>;
using Vec = pto::VecTileM32<float, 1, tile_width>;
using BFMem = pto::global_tensor<BF, pto::RowMajor<1, tile_width>>;

__attribute__((always_inline)) inline void load_bf16(Vec &values, BF *source) {
    BFVec bits;
    BFMem memory(source);
    pto::TLOAD(bits, memory);
    pto::TCVT(values, bits);
}

__attribute__((always_inline)) inline void round_bf16(Vec &values) {
    BFVec rounded;
    pto::TCVT(rounded, values);
    pto::TCVT(values, rounded);
}

__attribute__((always_inline)) inline void
finish_half(Vec &routed, Vec &moe, BF *post_z, const float *coeff, BF *output) {
    // Decode EP produces BF16 routed output before the model adds shared in BF16.
    round_bf16(routed);
    pto::TADD(moe, routed, moe);
    round_bf16(moe);

    // The four output streams use the same input tiles and distinct coefficients.
    Vec z0, z1, z2, z3;
    load_bf16(z0, post_z);
    load_bf16(z1, post_z + width);
    load_bf16(z2, post_z + 2 * width);
    load_bf16(z3, post_z + 3 * width);
    if (post_z == output) pipe_sync();
    for (unsigned out = 0; out < streams; ++out) {
        Vec contribution, coefficient;
        pto::TMULS(contribution, moe, coeff[4 + out]);
        pto::TEXPANDS(coefficient, coeff[8 + out]);
        pto::TFMA(contribution, z0, coefficient, contribution);
        pto::TEXPANDS(coefficient, coeff[12 + out]);
        pto::TFMA(contribution, z1, coefficient, contribution);
        pto::TEXPANDS(coefficient, coeff[16 + out]);
        pto::TFMA(contribution, z2, coefficient, contribution);
        pto::TEXPANDS(coefficient, coeff[20 + out]);
        pto::TFMA(contribution, z3, coefficient, contribution);
        BFVec result;
        pto::TCVT(result, contribution);
        BFMem dest(output + out * width);
        pto::TSTORE(dest, result);
    }
}

}  // namespace dsv41::combine
