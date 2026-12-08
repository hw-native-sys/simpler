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
namespace {
void pack(uint8_t *local, unsigned token, unsigned col, uint8_t *packet) {
    V<BF, 32> input, rounded;
    V<float, 32> value, angles, partner, cosine, sine, signs, signed_sine, direct, cross, rotated;
    V<float, 32> scaled, lower, clipped;
    V<F8, 32> codes;
    V<uint8_t, 32> special;

    G<BF, 1, 32> source(reinterpret_cast<BF *>(local + wi::Heads) + 512 * token + col);
    TLOAD(input, source);
    auto *quant_input = &input;
    if (col >= 448) {
        G<float, 1, 32> coefficients(reinterpret_cast<float *>(local + wi::Rotation) + 64 * token + col - 448);
        TLOAD(angles, coefficients);
        TCVT<pto::LINX_RNE>(value, input);
        alignas(64) float v[32], angle[32], paired[32], cosines[32], sines[32], sign[32];
        G<float, 1, 32> vg(v), ag(angle), pg(paired), cg(cosines), sg(sines), signg(sign);
        TSTORE(vg, value);
        TSTORE(ag, angles);
        for (unsigned i = 0; i < 32; ++i) {
            paired[i] = v[i ^ 1];
            cosines[i] = angle[i & ~1u];
            sines[i] = angle[(i & ~1u) + 1];
            sign[i] = (i & 1) ? 1.f : -1.f;
        }
        TLOAD(partner, pg);
        TLOAD(cosine, cg);
        TLOAD(sine, sg);
        TLOAD(signs, signg);
        TMUL(signed_sine, sine, signs);
        TMUL(direct, value, cosine);
        TMUL(cross, partner, signed_sine);
        TSUB(rotated, direct, cross);
        TCVT<pto::LINX_RNE>(rounded, rotated);
        quant_input = &rounded;
    }
    alignas(64) BF quantized_input[32];
    G<BF, 1, 32> quantized_memory(quantized_input);
    TSTORE(quantized_memory, *quant_input);
    unsigned exponent = 0;
    for (unsigned i = 0; i < 32; ++i) {
        const auto bits = std::bit_cast<uint16_t>(quantized_input[i]);
        const unsigned e = (bits & 0x7f80u) >> 7;
        exponent = exponent > e ? exponent : e;
    }
    uint8_t *out = packet + 512 * token + col, *scale = packet + 4096 + 16 * token + col / 32;
    if (exponent == 255) {
        TEXPANDS(special, uint8_t(0x7f));
        G<uint8_t, 1, 32> destination(out);
        TSTORE(destination, special);
        *scale = 255;
    } else {
        const unsigned code = exponent > 8 ? exponent - 8 : 0;
        const float reciprocal = code ? std::bit_cast<float>(uint32_t(254 - code) << 23) : 0.f;
        TCVT<pto::LINX_RNE>(value, *quant_input);
        TMULS(scaled, value, reciprocal);
        TMAXS(lower, scaled, -448.f);
        TMINS(clipped, lower, 448.f);
        TCVT<pto::LINX_RNE>(codes, clipped);
        G<F8, 1, 32> destination(reinterpret_cast<F8 *>(out));
        TSTORE(destination, codes);
        *scale = code;
    }
}
}  // namespace
extern "C" void kernel_entry(int64_t *args) {
    auto *local = arena(args);
    const unsigned rank = args[2], pe = get_pe_id();
    auto *packet = local + wi::Packet + 4224 * (rank % 8);
    for (unsigned token = 2 * pe; token < 2 * (pe + 1); ++token)
        for (unsigned col = 0; col < 512; col += 32)
            pack(local, token, col, packet);
    pipe_sync();
    observe(args, 1);
}
