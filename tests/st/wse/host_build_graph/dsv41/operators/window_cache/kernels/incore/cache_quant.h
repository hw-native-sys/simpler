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
#include "../../../../common/indices.h"

namespace dsv41_cache {
using namespace pto;
using Fp8 = __fp8_e4m3;
using Bf16 = __bf16;

constexpr unsigned kChunk = 32;
constexpr unsigned kWidth = 512;
constexpr unsigned kTailStart = 448;

// A column uses one 128 B M32 cell. Narrow types have padded columns.
template <class T, int ValidRows = kChunk>
using CacheColumn = VecTileM32<T, kChunk, 128 / (kChunk * sizeof(T)), ValidRows, 1>;
template <class T>
using ChunkMem = global_tensor<T, RowMajor<kChunk, 1>>;

// The cache rounds max(abs(x), 1e-4) / 448 up to E8M0 but stores the
// corresponding BF16 value, so a window record retains its 544-byte layout.
inline void quant_group(CacheColumn<Bf16> &input, Fp8 *codes, Bf16 *scale_out) {
    CacheColumn<float> values, magnitude, divided, lower, clipped;
    CacheColumn<float, 1> maximum, bounded, raw_scale, scale;
    CacheColumn<__fp8_e8m0, 1> encoded;
    CacheColumn<Bf16, 1> bf_scale;
    CacheColumn<Fp8> packed;
    TCVT(values, input);
    TABS(magnitude, values);
    TCOLMAX(maximum, magnitude);
    TMAXS(bounded, maximum, 1e-4f);
    TMULS(raw_scale, bounded, 1.f / 448.f);
    TCVT<LINX_RUP>(encoded, raw_scale);
    TCVT(scale, encoded);
    TCOLEXPANDDIV(divided, values, scale);
    TMAXS(lower, divided, -448.f);
    TMINS(clipped, lower, 448.f);
    TCVT(packed, clipped);
    TCVT(bf_scale, scale);

    ChunkMem<Fp8> code_mem(codes);
    global_tensor<Bf16, RowMajor<1, 1>> scale_mem(scale_out);
    TSTORE(code_mem, packed);
    TSTORE(scale_mem, bf_scale);
}
}  // namespace dsv41_cache
