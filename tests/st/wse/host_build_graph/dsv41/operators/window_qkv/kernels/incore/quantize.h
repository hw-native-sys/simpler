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
namespace window_qkv {
inline uint8_t quantize_group(F8 *codes, const uint16_t *source, float *observed_reciprocal = nullptr) {
    uint16_t peak = 0;
    for (unsigned k = 0; k < 32; ++k)
        peak = std::max(peak, uint16_t(source[k] & 0x7f80));
    const unsigned exponent = peak >> 7;
    const bool finite = exponent != 255;
    const uint8_t scale = finite ? uint8_t(std::max(int(exponent) - 8, 0)) : uint8_t(255);
    const float reciprocal = finite ? (scale ? std::ldexp(1.f, 127 - int(scale)) : 0.f) : from_bf16(0x7fc0);
    if (observed_reciprocal)
        *observed_reciprocal = reciprocal;
    alignas(64) float clipped_values[32];
    for (unsigned k = 0; k < 32; ++k) {
        const float scaled = from_bf16(source[k]) * reciprocal;
        clipped_values[k] = std::fmin(std::fmax(scaled, -448.f), 448.f);
    }
    pto::Tile<pto::Location::Vec, float, 1, 32> values;
    pto::Tile<pto::Location::Vec, F8, 1, 32> encoded;
    Global<float, 1, 32> from(clipped_values);
    Global<F8, 1, 32> to(codes);
    pto::TLOAD(values, from);
    pto::TCVT<pto::LINX_RNE>(encoded, values);
    pto::TSTORE(to, encoded);
    return scale;
}
}  // namespace window_qkv
