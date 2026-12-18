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
#include <pto/pto-inst.hpp>
#include "sram_args.h"
#include "../../../../common/peer.h"
#include "tensor.h"
#include "../../../../common/mx_quant.h"
#include "../../../../common/linx_core_context.h"
#include "../orchestration/layout.h"
namespace {
using namespace pto;
using BF = __bf16;
template <class T, int N>
using Memory = global_tensor<T, RowMajor<1, N>>;
template <class T>
using Vector = VecTileM16<T, 1, 32>;
using Scalar = VecTileM16<float, 1, 1>;
void square_sum32(Scalar &sum, BF *source) {
    Memory<BF, 32> input(source);
    Vector<BF> raw;
    Vector<float> value, square;
    TLOAD(raw, input);
    TCVT(value, raw);
    TMUL(square, value, value);
    VecTileM16<float, 1, 32, 1, 1> reduced;
    TROWSUM(reduced, square);
    TROWEXPAND(sum, reduced);
}

void rms_inverse(unsigned pe, BF *qa, Scalar &inverse) {
    Scalar total, chunk;
    TEXPANDS(total, 0.f);
    for (unsigned col = 320 * pe; col < 320 * (pe + 1); col += 32) {
        square_sum32(chunk, qa + col);
        TADD(total, total, chunk);
    }
    Scalar s0, s1, s2, s3, first_two, first_three, sum, mean, shifted, root;
    // Each PE publishes its partial to a separate shared Tile.
    SharedTile<Scalar> partial0, partial1, partial2, partial3;
    TMOV<8>(partial0, total);
    TMOV<4>(partial1, total);
    TMOV<2>(partial2, total);
    TMOV<1>(partial3, total);
    TMOV(s0, partial0);
    TMOV(s1, partial1);
    TMOV(s2, partial2);
    TMOV(s3, partial3);
    TADD(first_two, s0, s1);
    TADD(first_three, first_two, s2);
    TADD(sum, first_three, s3);
    Scalar width;
    TEXPANDS(width, 1280.f);
    TDIV(mean, sum, width);
    TADDS(shifted, mean, 1e-6f);
    TSQRT(root, shifted);
    TRECIP(inverse, root);
}

void normalize32(Vector<BF> &rounded, BF *qa, BF *gamma, Scalar &inverse) {
    Memory<BF, 32> input(qa), weights(gamma);
    Vector<BF> raw, gamma_bits;
    Vector<float> value, scale, unit, weighted;
    TLOAD(raw, input);
    TLOAD(gamma_bits, weights);
    TCVT(value, raw);
    TCVT(scale, gamma_bits);
    TROWEXPANDMUL(unit, value, inverse);
    TMUL(weighted, unit, scale);
    TCVT(rounded, weighted);
}

}  // namespace

namespace dsv41 {
void prepare_qr_shards(
    unsigned rank, unsigned pe, BF *qa_rows, BF *gamma, BF *qr, __fp8_e4m3 *qr_codes, __fp8_e8m0 *qr_scales
) {
    const unsigned row = rank / 10, lane = rank % 10, col = 32 * pe;
    auto *qa = qa_rows + row * 1280;
    Scalar inverse;
    rms_inverse(pe, qa, inverse);
    Vector<BF> rounded;
    normalize32(rounded, qa + 128 * lane + col, gamma + col, inverse);
    if (qr) {
        Memory<BF, 32> output(qr + col);
        TSTORE(output, rounded);
    }
    quantize_ocp32(rounded, qr_codes + col, qr_scales + pe);
}
}  // namespace dsv41

extern "C" void kernel_entry(int64_t *args) {
    const auto &qa_input = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &weights = *reinterpret_cast<const Tensor *>(args[1]);
    const auto &arena = *reinterpret_cast<const Tensor *>(args[2]);
    const unsigned core = get_core_id(args);
    wse::SramView local;
    if (!wse::make_sram_view(args, arena, local, core)) __builtin_trap();
    const unsigned rank = args[3], pe = get_pe_id(args);
    const bool publish_bf16 = args[4] != 0, distributed = args[5] != 0;
    auto *base = reinterpret_cast<uint8_t *>(local.address);
    auto *source = base;
    if (distributed) {
        wse::SramView qa_view;
        if (!wse::make_sram_view(args, qa_input, qa_view, core)) __builtin_trap();
        source = reinterpret_cast<uint8_t *>(qa_view.address);
    } else {
        peer::copy_tensor(qa_input, source, pe);
    }
    using namespace qa_norm_layout;
    peer::copy_tensor(weights, base + qa_norm_layout::gamma, pe);
    if (!publish_bf16) peer::zero_bytes(base + qr, qr_bytes, pe);
    constexpr unsigned end = qr_scales + qr_scales_bytes;
    peer::zero_bytes(base + end, ArenaBytes - end, pe);
    pipe_sync();
    operator_linx::invoke(args, [&] {
        dsv41::prepare_qr_shards(
            rank, pe, reinterpret_cast<__bf16 *>(source), reinterpret_cast<__bf16 *>(base + qa_norm_layout::gamma),
            publish_bf16 ? reinterpret_cast<__bf16 *>(base + qr) : nullptr,
            reinterpret_cast<__fp8_e4m3 *>(base + qr_codes), reinterpret_cast<__fp8_e8m0 *>(base + qr_scales)
        );
    });
}
