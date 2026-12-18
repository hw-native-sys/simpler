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
#include "frame.h"
#include "coefficient_cube.h"

using hc_qa_math::mix_chunk;
using hc_qa_math::sqrt_value;

static void prepare_token(uint8_t *local, unsigned pe, unsigned t, BF *input, float *pre_mix) {
    const unsigned width = HiddenShard;
    BF *x = input + t * 4 * width;
    BF *y = at<BF>(local, layout::Y) + t * width;
    float *stat = at<float>(local, layout::STATISTICS) + t * 32;
    float *scratch = at<float>(local, layout::SCRATCH) + 32 * pe;
    float x2 = 0, y2 = 0;
    for (unsigned k = 0; k < width; k += 32)
        mix_chunk<32>(x + k, width, pre_mix + 4 * t, y + k, scratch, x2, y2);
    stat[24] = x2;
    stat[25] = y2;
}

static void apply_norm32(BF *y, BF *gamma, float inv, BF *out, F8 *codes, E8 *scale_byte, F8 *cube, E8 *cube_scale) {
    Memory<BF, 32> my(y), mg(gamma), mn(out);
    Vector<BF, 32> yb, gb, norm;
    Vector<float, 32> yf, gf, unit, weighted;
    TLOAD(yb, my);
    TLOAD(gb, mg);
    TCVT(yf, yb);
    TCVT(gf, gb);
    TMULS(unit, yf, inv);
    TMUL(weighted, unit, gf);
    TCVT(norm, weighted);
    TSTORE(mn, norm);
    dsv41::Ocp32Codes packed;
    dsv41::Ocp32Scale scale;
    dsv41::quantize_ocp32(norm, packed, scale);
    dsv41::store_ocp32(packed, scale, codes, scale_byte);
    dsv41::store_ocp32(packed, scale, cube, cube_scale);
}

static void normalize_quantize(uint8_t *local, unsigned pe, unsigned t, float rms_epsilon) {
    const auto *stat = at<float>(local, layout::STATISTICS) + 32 * t;
    const float inv =
        1.0f / sqrt_value(stat[25] * (1.0f / 5120) + rms_epsilon, at<float>(local, layout::SCRATCH) + 32 * pe);
    for (unsigned g = 0; g < HiddenShard / 32; ++g) {
        BF *y = at<BF>(local, layout::Y) + t * HiddenShard + 32 * g;
        apply_norm32(
            y, at<BF>(local, layout::GAMMA) + 32 * g, inv, at<BF>(local, layout::NORM) + HiddenShard * t + 32 * g,
            at<F8>(local, layout::Q) + HiddenShard * t + 32 * g,
            at<E8>(local, layout::QSCALE) + (HiddenShard / 32) * t + g,
            at<F8>(local, layout::CUBE_A) + PanelK * t + 32 * g, at<E8>(local, layout::CUBE_AS) + (PanelK / 32) * t + g
        );
    }
}

static void prepare_local(uint8_t *local, unsigned pe, BF *x, float *pre_mix) {
    for (unsigned t = pe * 2; t < pe * 2 + 2; ++t) {
        prepare_token(local, pe, t, x, pre_mix);
    }
    auto *weights = at<BF>(local, layout::FN) + pe * HiddenShard * 48;
    auto *input = x + pe * HiddenShard;
    hc_qa_math::coefficient_tile<HiddenShard, 4 * HiddenShard>(
        input, weights, at<float>(local, layout::STATISTICS), pe
    );
}

extern "C" void kernel_entry(int64_t *args) {
    auto *local = address(args[4]);
    auto *endpoints = reinterpret_cast<peer::Endpoint *>(address(args[5]));
    const unsigned rank = args[6], device = args[7], pe = get_pe_id(args);
    const auto rms_epsilon = __builtin_bit_cast(float, static_cast<uint32_t>(args[9]));
    auto barrier = wse::init_group(args, args[8]);
    const auto lane = peer::mixed_group(local, layout::ARENA_BYTES, rank, FrontMembers, endpoints, device, &barrier);
    const uint64_t offsets[] = {0, 4096, layout::FN, layout::GAMMA};
    for (unsigned field = 0; field < 4; ++field)
        peer::copy_tensor(tensor(args[field]), local + offsets[field], pe);
    if (pe == 0)
        endpoints[rank] = {reinterpret_cast<uint64_t>(local),
                           0,
                           layout::ARENA_BYTES,
                           device,
                           static_cast<uint32_t>(get_core_id(args)),
                           1,
                           0};

    // Only the upper K64 of each activation row and unused statistics columns are padding.
    for (unsigned t = 0; t < 8; ++t) {
        peer::zero_bytes(local + layout::CUBE_A + t * PanelK + HiddenShard, HiddenShard, pe);
        peer::zero_bytes(local + layout::STATISTICS + (t * 32 + 26) * sizeof(float), 6 * sizeof(float), pe);
    }
    for (unsigned t = 2 * pe; t < 2 * pe + 2; ++t) {
        local[layout::CUBE_AS + t * 4 + 2] = 127;
        local[layout::CUBE_AS + t * 4 + 3] = 127;
    }
    pipe_sync();
    operator_linx::invoke(args, [&] {
        prepare_local(local, pe, at<BF>(local, 0), at<float>(local, 4096));
        reduce<32>(local, pe, layout::STATISTICS, lane);
        for (unsigned t = 2 * pe; t < 2 * pe + 2; ++t)
            normalize_quantize(local, pe, t, rms_epsilon);
        pipe_sync();
    });
}
