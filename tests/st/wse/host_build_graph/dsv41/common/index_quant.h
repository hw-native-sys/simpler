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
#include <stdint.h>
// Indexer Q and K have distinct source kernels. At an E2M1 midpoint Q
// chooses the larger magnitude and K the smaller. The main KV epilogue
// above uses its own nearest-even code path.
template <bool Query>
static uint8_t index_nibble(float x) {
    constexpr float edges[7] = {.25f, .75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.f};
    const float a = __builtin_fabsf(x);
    unsigned code = 0;
    for (float edge : edges)
        code += Query ? a >= edge : a > edge;
    return uint8_t(code | (x < 0 ? 8 : 0));
}
template <bool Query>
static void quant4(const float *x, uint8_t *out, uint8_t &scale) {
    float peak = 0;
    for (unsigned j = 0; j < 32; ++j)
        if (__builtin_fabsf(x[j]) > peak) peak = __builtin_fabsf(x[j]);
    const uint32_t bits = __builtin_bit_cast(uint32_t, peak);
    const int exp = int(bits >> 23) - 2 + int((bits & 0x7fffff) > 0x400000);
    scale = Query && peak == 0 ? 127 : uint8_t(exp < 1 ? 1 : exp);
    const float factor = __builtin_bit_cast(float, uint32_t(scale) << 23);
    for (unsigned j = 0; j < 32; j += 2)
        out[j / 2] = index_nibble<Query>(x[j] / factor) | (index_nibble<Query>(x[j + 1] / factor) << 4);
}
