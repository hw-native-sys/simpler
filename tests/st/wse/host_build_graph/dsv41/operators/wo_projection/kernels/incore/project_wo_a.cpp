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
#include "common.h"
extern "C" void kernel_entry(int64_t *args) {
    auto *arena = own_arena(args);
    const unsigned pe = get_pe_id();
    auto *mid = reinterpret_cast<float *>(arena + wo::Mid);
    project<4096, 128>(arena, wo::Codes, wo::Scales, wo::Wa, wo::Sa, 32 * pe, mid);
    V<float, 8, 32> f, scaled, low, clipped;
    V<BF, 8, 32> rounded, absolute;
    Tile<Location::Vec, BF, 8, 32, BLayout::RowMajor, 8, 1> peak;
    V<F8, 8, 32> quantized;
    Tile<Location::Vec, float, 8, 8, BLayout::RowMajor, 8, 1> factor;
    V<BF, 8, 32> reduction_tmp;

    G<float, 8, 32, 128> gm(mid + 32 * pe);
    TLOAD(f, gm);
    TCVT<pto::LINX_RNE>(rounded, f);
    // Preserve each complete BF16 midpoint for independent diagnostics before peak scratch use.
    auto *scratch = reinterpret_cast<BF *>(arena + wo::Scratch) + 512 * pe;
    G<BF, 8, 32> rb(scratch);
    TSTORE(rb, rounded);
    TABS(absolute, rounded);
    TROWMAX(peak, absolute);
    G<BF, 8, 1> pm(scratch + 256);
    TSTORE(pm, peak);
    pipe_sync();
    float *reciprocal = reinterpret_cast<float *>(scratch + 272);
    for (unsigned row = 0; row < 8; ++row) {
        const uint16_t bits = std::bit_cast<uint16_t>(scratch[256 + row]);
        const unsigned exponent = (bits & 0x7fff) >> 7;
        const uint8_t byte = exponent == 255 ? 255 : exponent > 8 ? exponent - 8 : 0;
        arena[wo::S + row * 4 + pe] = byte;
        reciprocal[row] = byte == 255 ? __builtin_nanf("") :
                          byte        ? std::bit_cast<float>(uint32_t(254 - byte) << 23) :
                                        0.f;
    }
    G<float, 8, 1> fm(reciprocal);
    TLOAD(factor, fm);
    TCVT<pto::LINX_RNE>(f, rounded);
    TROWEXPANDMUL(scaled, f, factor);
    TMAXS(low, scaled, -448.f);
    TMINS(clipped, low, 448.f);
    TCVT<pto::LINX_RNE>(quantized, clipped);
    G<F8, 8, 32, 128> q(reinterpret_cast<F8 *>(arena + wo::Q) + 32 * pe);
    TSTORE(q, quantized);
    pipe_sync();
    record(args, 0);
}
