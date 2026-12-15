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
#define DSV41_FRONT_TP80
#include "coefficient_cube.h"
#include "../../../../common/mx_quant.h"

#include <wse/group.h>
#include "tensor.h"
#include "intrinsic.h"
#include "../../../../common/peer.h"
#include "../../../../common/linx_core_context.h"
#include "../orchestration/layout.h"
#include "../../../../common/allreduce/inplace.h"

#include "../../../../common/mx_tile.h"

using namespace pto;
using BF = __bf16;
using F8 = __fp8_e4m3;
using E8 = __fp8_e8m0;
template <class T, int C>
using Vector = VecTileM16<T, 1, C>;
template <class T, int C>
using Memory = global_tensor<T, RowMajor<1, C>>;
using Scalar = VecTileM16<float, 1, 1>;

template <class T>
T *at(uint8_t *local, uint64_t offset) {
    return reinterpret_cast<T *>(local + offset);
}
#include "mix_ops.h"

using hc_qa_math::exp_value;
using hc_qa_math::mix_chunk;
using hc_qa_math::sqrt_value;
using hc_qa_math::sum;
using hc_qa_math::weight_stream;

#ifdef DSV41_FRONT_TP80
static constexpr unsigned FrontMembers = 80;
#else
static constexpr unsigned FrontMembers = 32;
#endif
static constexpr unsigned HiddenShard = 5120 / FrontMembers;
static constexpr unsigned PanelK = ((HiddenShard + 127) / 128) * 128;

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

template <bool PackCube>
static void apply_norm32(
    BF *y, BF *gamma, float inv, BF *out, F8 *codes, E8 *scale_byte, F8 *cube = nullptr, E8 *cube_scale = nullptr
) {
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
    if constexpr (PackCube) dsv41::store_ocp32(packed, scale, cube, cube_scale);
}

static void normalize_quantize(uint8_t *local, unsigned pe, unsigned t, float rms_epsilon) {
    const auto *stat = at<float>(local, layout::STATISTICS) + 32 * t;
    const float inv =
        1.0f / sqrt_value(stat[25] * (1.0f / 5120) + rms_epsilon, at<float>(local, layout::SCRATCH) + 32 * pe);
    for (unsigned g = 0; g < HiddenShard / 32; ++g) {
        BF *y = at<BF>(local, layout::Y) + t * HiddenShard + 32 * g;
        const unsigned row = FrontMembers == 80 ? t : 8 * pe + (t % 2);
        apply_norm32<true>(
            y, at<BF>(local, layout::GAMMA) + 32 * g, inv, at<BF>(local, layout::NORM) + HiddenShard * t + 32 * g,
            at<F8>(local, layout::Q) + HiddenShard * t + 32 * g,
            at<E8>(local, layout::QSCALE) + (HiddenShard / 32) * t + g,
            at<F8>(local, layout::CUBE_A) + PanelK * row + 32 * g,
            at<E8>(local, layout::CUBE_AS) + (PanelK / 32) * row + g
        );
    }
}

#ifndef DSV41_FRONT_TP80
// Each PE has its own 8-row operand: two real token rows and six zero
// rows. No compute PE reads input written by another PE. K=160 uses two
// K128 panels, with zero codes in the last 96 channels of panel 1.
static void project_qa(uint8_t *local, unsigned pe) {
    const unsigned pitch = 1280;
    for (unsigned n = 0; n < 1280; n += 32) {
        dsv41::Acc prev;
        dsv41::mx_tile<256, 1280>(
            at<F8>(local, layout::CUBE_A) + pe * 8 * 256, at<E8>(local, layout::CUBE_AS) + pe * 8 * 8,
            at<F8>(local, layout::WQA), at<E8>(local, layout::WSCALE), n,
            at<float>(local, layout::CUBE_OUT) + pe * 8 * 32, prev
        );
        for (unsigned row = 0; row < 2; ++row) {
            Memory<float, 32> src(at<float>(local, layout::CUBE_OUT) + 32 * (8 * pe + row));
            Memory<float, 32> dst(at<float>(local, layout::PACKED) + (2 * pe + row) * pitch + n);
            Vector<float, 32> partial;
            TLOAD(partial, src);
            TSTORE(dst, partial);
        }
    }
}

#endif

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

#ifdef DSV41_FRONT_TP80
static void project_qa_columns(uint8_t *local, unsigned pe) {
    // All ten output panels use the same eight K128 activation rows.
    static_assert(PanelK == 128);
    CubeTileM32<F8, 8, PanelK> input;
    CubeTileM32<E8, 8, PanelK / 32> input_scale;
    global_tensor<F8, RowMajor<8, PanelK>> input_rows(at<F8>(local, layout::CUBE_A));
    global_tensor<E8, RowMajor<8, PanelK / 32>> input_scales(at<E8>(local, layout::CUBE_AS));
    TLOAD(input, input_rows);
    TLOAD(input_scale, input_scales);

    // Each PE owns one B panel in SRAM, with its upper K64 zero-filled.
    auto *operand = at<uint8_t>(local, layout::CUBE_A) + 8 * PanelK + pe * PanelK * 32;
    for (unsigned n = 320 * pe; n < 320 * (pe + 1); n += 32) {
        // Both buffers hold one contiguous K64 × N32 payload.
        VecTileM32<uint8_t, 32, HiddenShard> codes;
        global_tensor<uint8_t, RowMajor<32, HiddenShard>> source(at<uint8_t>(local, layout::WQA) + n * HiddenShard);
        global_tensor<uint8_t, RowMajor<32, HiddenShard>> destination(operand);
        TLOAD(codes, source);
        TSTORE(destination, codes);
        CubeTileN8<F8, PanelK, 32> weight;
        CubeTileM32<E8, 32, PanelK / 32> weight_scale;
        global_tensor<F8, RowMajor<PanelK, 32>> weight_panel(reinterpret_cast<F8 *>(operand));
        global_tensor<E8, RowMajor<32, PanelK / 32>> weight_scales(at<E8>(local, layout::WSCALE) + n * (PanelK / 32));
        TLOAD(weight, weight_panel);
        TLOAD(weight_scale, weight_scales);
        dsv41::Acc result;
        TMATMUL_MX(result, input, input_scale, weight, weight_scale);
        global_tensor<float, RowMajor<8, 1280>> output(at<float>(local, layout::PACKED) + n);
        TSTORE(output, result);
    }
}
#endif

template <unsigned Cols, unsigned Members>
static void reduce(uint8_t *local, unsigned pe, uint64_t offset, const peer::Group &lane, allreduce::Phase phase) {
    allreduce::Fp32View<2, Cols, Cols> v{at<float>(local, offset) + pe * 2 * Cols};
    allreduce::sum_inplace<2, Cols, Cols, Members>(lane, v, phase);
}
static void reduce_stats(uint8_t *local, unsigned pe, const peer::Group &lane, allreduce::Phase phase) {
    reduce<32, FrontMembers>(local, pe, layout::STATISTICS, lane, phase);
}
static void reduce_qa(uint8_t *local, unsigned pe, const peer::Group &lane, allreduce::Phase phase) {
    reduce<1280, FrontMembers>(local, pe, layout::PACKED, lane, phase);
}
static void write_coefficients(uint8_t *local, unsigned pe) {
    const unsigned first = 2 * pe;
    hc_qa_math::finish_coefficients(
        at<float>(local, layout::STATISTICS) + 32 * first, at<float>(local, layout::SCALES),
        at<float>(local, layout::BASE), at<float>(local, layout::COEFFICIENTS) + 24 * first
    );
}

static void finalize(uint8_t *local, unsigned pe) {
    const unsigned pitch = 1280;
    for (unsigned t = 2 * pe; t < 2 * pe + 2; ++t) {
        auto *q = at<float>(local, layout::PACKED) + t * pitch;
        for (unsigned n = 0; n < 1280; n += 32) {
            Memory<float, 32> ms(q + n);
            Memory<BF, 32> md(at<BF>(local, layout::QA) + t * 1280 + n);
            Vector<float, 32> src;
            Vector<BF, 32> dest;
            TLOAD(src, ms);
            TCVT(dest, src);
            TSTORE(md, dest);
        }
    }
#ifdef DSV41_QA_RECEIVERS128
    if (rank >= FrontMembers) return;
#endif
    write_coefficients(local, pe);
}

namespace dsv41 {
void prepare_hc_qa_norm(
    uint8_t *local, unsigned pe, unsigned phase, const peer::Group &lane, float rms_epsilon, BF *x, float *pre_mix
) {
    if (phase == 0) prepare_local(local, pe, x, pre_mix);
    if (phase == 1) reduce_stats(local, pe, lane, allreduce::Phase::Reduce);
    if (phase == 2) {
        reduce_stats(local, pe, lane, allreduce::Phase::Gather);
        for (unsigned t = 2 * pe; t < 2 * pe + 2; ++t)
            normalize_quantize(local, pe, t, rms_epsilon);
    }
}
void project_and_finish_hc_qa(
    uint8_t *local, unsigned pe, unsigned phase, const peer::Group &lane, const wse::BlockGroup &block
) {
    if (phase == 3) {
        block.sync();
        project_qa_columns(local, pe);
        block.sync();
    }
    if (phase == 4) reduce_qa(local, pe, lane, allreduce::Phase::Reduce);
    if (phase == 5) {
        reduce_qa(local, pe, lane, allreduce::Phase::Gather);
        finalize(local, pe);
    }
}
}  // namespace dsv41
extern "C" void kernel_entry(int64_t *args) {
    auto tensor = [](int64_t value) {
        const auto &t = *reinterpret_cast<const Tensor *>(value);
        return reinterpret_cast<uint8_t *>(t.buffer.addr) + t.start_offset;
    };
    // The INOUT view starts at FN. Layout offsets are relative to the whole SRAM frame.
    auto *local = tensor(args[0]) - layout::FN;
    const auto *endpoints = reinterpret_cast<const peer::Endpoint *>(tensor(args[1]));
    auto *observations = reinterpret_cast<peer::RouteObservation *>(tensor(args[2]));
    auto *x = reinterpret_cast<BF *>(tensor(args[4]));
    auto *pre_mix = reinterpret_cast<float *>(tensor(args[5]));
    const unsigned rank = args[6], phase = args[7], device = args[8], pe = get_pe_id();
    const auto rms_epsilon = __builtin_bit_cast(float, static_cast<uint32_t>(args[9]));
    auto block = wse::init_block_group(args);
    auto barrier = wse::init_group(args, pe);
    auto lane = peer::mixed_group(local, layout::ARENA_BYTES, rank, 80, endpoints, device, &barrier);
    lane.observations = observations + pe * 80;
    operator_linx::invoke(args, [&] {
        dsv41::prepare_hc_qa_norm(local, pe, phase, lane, rms_epsilon, x, pre_mix);
        dsv41::project_and_finish_hc_qa(local, pe, phase, lane, block);
        if (phase == 0) lane.publish(at<float>(local, layout::STATISTICS) + pe * 64, 64 * sizeof(float));
        if (phase == 3) peer::publish_rows(lane, at<float>(local, layout::PACKED), 8, 1280 * 4, 1280 * 4, pe, 32 * 4);
    });
}
