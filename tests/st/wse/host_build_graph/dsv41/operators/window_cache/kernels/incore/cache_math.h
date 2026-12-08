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
#include "common.h"
namespace window_cache {
inline float rms_inverse(const float *raw, float *scratch, wse::BlockGroup &block, unsigned pe) {
    using Block = pto::Tile<pto::Location::Vec, float, 4, 32>;
    Block input, values, squares;
    pto::Tile<pto::Location::Vec, __bf16, 4, 32> rounded;
    Global<float, 4, 32> memory(const_cast<float *>(raw) + 128 * pe);
    pto::TLOAD(input, memory);
    pto::TCVT<pto::LINX_RNE>(rounded, input);
    pto::TCVT(values, rounded);
    pto::TMUL(squares, values, values);
    alignas(64) float lanes[128];
    Global<float, 4, 32> stored(lanes);
    pto::TSTORE(stored, squares);
    float sums[4]{};
    for (unsigned row = 0; row < 4; ++row)
        for (unsigned column = 0; column < 32; ++column)
            sums[row] += lanes[32 * row + column];
    const float first = sums[0] + sums[1];
    const float second = first + sums[2];
    scratch[pe] = second + sums[3];
    pipe_sync();
    block.sync();
    float sum = 0.f;
    for (unsigned lane = 0; lane < 4; ++lane)
        sum += scratch[lane];
    const float mean = sum * (1.f / 512.f);
    const float shifted = mean + 1e-20f;
    return 1.f / std::sqrt(shifted);
}
inline void rotate_chunk(uint16_t *values, const float *angles) {
    for (unsigned pair = 0; pair < 16; ++pair) {
        const float a = from_bf16(values[2 * pair]), b = from_bf16(values[2 * pair + 1]);
        const float cosine = angles[2 * pair], sine = angles[2 * pair + 1];
        const float signed_sine = sine * -1.f;
        const float even_direct = a * cosine, even_cross = b * signed_sine;
        const float odd_direct = b * cosine, odd_cross = a * sine;
        values[2 * pair] = bf16(even_direct + even_cross);
        values[2 * pair + 1] = bf16(odd_direct + odd_cross);
    }
}
inline void quant_group(const uint16_t *input, uint8_t *codes, uint16_t *scale_out) {
    float peak = std::fabs(from_bf16(input[0]));
    for (unsigned i = 1; i < 32; ++i)
        peak = std::fmax(peak, std::fabs(from_bf16(input[i])));
    const float bounded = std::fmax(peak, 1e-4f);
    const float raw_scale = bounded * (1.f / 448.f);
    const uint32_t bits = float_bits(raw_scale);
    uint32_t exponent = (bits >> 23) & 255;
    if (exponent != 255)
        exponent += ((bits & 0x7fffff) != 0);
    const float scale = exponent == 255 ? bits_float(0x7fc00000) : bits_float(exponent << 23);
    *scale_out = bf16(scale);
    alignas(64) float clipped_values[32];
    for (unsigned i = 0; i < 32; ++i) {
        const float divided = from_bf16(input[i]) / scale;
        clipped_values[i] = std::fmin(std::fmax(divided, -448.f), 448.f);
    }
    pto::Tile<pto::Location::Vec, float, 1, 32> values;
    pto::Tile<pto::Location::Vec, F8, 1, 32> encoded;
    Global<float, 1, 32> from(clipped_values);
    Global<F8, 1, 32> to(reinterpret_cast<F8 *>(codes));
    pto::TLOAD(values, from);
    pto::TCVT<pto::LINX_RNE>(encoded, values);
    pto::TSTORE(to, encoded);
}
}  // namespace window_cache
