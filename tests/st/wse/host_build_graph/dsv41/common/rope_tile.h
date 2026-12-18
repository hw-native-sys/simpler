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
#include "indices.h"

namespace dsv41_rope {
using namespace pto;
using Fp8 = __fp8_e4m3;
using Bf16 = __bf16;

constexpr unsigned kChunk = 32;
constexpr unsigned kWidth = 512;
constexpr unsigned kTailStart = 448;

// One M32 cell with one valid column. Narrow elements leave padding to its right.
template <class T, int ValidRows = kChunk>
using Chunk = VecTileM32<T, kChunk, 128 / (kChunk * sizeof(T)), ValidRows, 1>;
template <class T>
using Peak = Chunk<T, 1>;
template <class T>
using ChunkMem = global_tensor<T, RowMajor<kChunk, 1>>;

template <bool Inverse>
[[gnu::always_inline]] inline void rotate_chunk(Chunk<Bf16> &output, Chunk<Bf16> &input, const float *rotation) {
    Chunk<float> values, partner, angles, partner_angles, cosine, sine;
    ChunkMem<float> rotation_mem(const_cast<float *>(rotation));
    TLOAD(angles, rotation_mem);
    TCVT(values, input);

    // Lane i ^ 1 holds the other channel and coefficient of the same pair.
    constexpr uint64_t xor_partner = 2ull | (4ull << 8);
    Chunk<uint32_t> distance;
    TEXPANDS(distance, 1u);
    TSHUF(partner, values, distance, xor_partner);
    TSHUF(partner_angles, angles, distance, xor_partner);

    CubeTileM32<uint32_t, kChunk, 1> row, odd;
    Chunk<float> parity;
    PredicateTile<Chunk<float>> odd_lane;
    dsv41::indices::row_indices(row);
    TANDS(odd, row, 1u);
    TCVT(parity, odd);
    TCMPS<CmpMode::NE>(odd_lane, parity, 0.f);
    cosine = angles;
    sine = partner_angles;
    TSEL(cosine, odd_lane, partner_angles, cosine);
    TSEL(sine, odd_lane, angles, sine);

    Chunk<float> direct, cross, plus, minus;
    TMUL(direct, values, cosine);
    TMUL(cross, partner, sine);
    TADD(plus, direct, cross);
    TSUB(minus, direct, cross);
    if constexpr (Inverse) {
        TSEL(plus, odd_lane, minus, plus);
        TCVT(output, plus);
    } else {
        TSEL(minus, odd_lane, plus, minus);
        TCVT(output, minus);
    }
}
}  // namespace dsv41_rope
