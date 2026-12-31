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
#include "../../../../kernels/incore/kernel.h"
#pragma once
#include <pto/pto-inst.hpp>

#include <pto/pto-inst.hpp>
namespace rms_detail {
using namespace pto;
template <typename TileVec>
__attribute__((always_inline)) inline void rsqrt_regbase(TileVec &out, TileVec &a) {
    auto body = [&](auto &recip, auto &y, auto &tmp) __attribute__((always_inline)) {
        // Match the regbase formula: y=sqrt(1/a), one Newton step, then a
        // compensated residual correction using the original reciprocal.
        TRECIP(recip, a);
        TSQRT(y, recip);

        TMULS(tmp, a, -0.5f);
        TMUL(tmp, tmp, y);
        TMUL(tmp, tmp, y);
        TADDS(tmp, tmp, 1.5f);
        TMUL(y, y, tmp);

        // residual = (1 - a*recip) + a*(recip - y*y)
        TMULS(tmp, a, -1.0f);
        TMUL(tmp, tmp, recip);
        TADDS(out, tmp, 1.0f);
        TMULS(tmp, y, -1.0f);
        TMUL(tmp, tmp, y);
        TADD(tmp, recip, tmp);
        TMUL(tmp, a, tmp);
        TADD(out, out, tmp);
        TMUL(out, out, y);
        TMULS(out, out, 0.5f);
        TADD(out, y, out);
    };
    if constexpr (TileVec::ValidRow > 0) {
        TileVec recip, y, tmp;
        body(recip, y, tmp);
    } else {
        const size_t vr = static_cast<size_t>(a.GetValidRow());
        TileVec recip(vr), y(vr), tmp(vr);
        body(recip, y, tmp);
    }
}
}  // namespace rms_detail

#include <cstdint>

#include <pto/pto-inst.hpp>
namespace dsv41_li_frontend {
using namespace pto;
inline void k_quant_group32(const __bf16 *input, uint8_t *payload, uint8_t *scale) {
    using X = VecTileM32<__bf16, 32, 32, 1, 32>;
    using F = VecTileM32<float, 32, 32, 1, 32>;
    using R = VecTileM32<__bf16, 32, 32, 1, 1>;
    using C = VecTileM32<float, 32, 1, 1, 1>;
    // One PE quantizes its 32 BF16 channels into 16 payload bytes + one scale.
    X input_values, absolute_values;
    R reduced;
    C amax, scale_fp32, temporary, bit_constant, inverse_scale;
    global_tensor<__bf16, RowMajor<32, 32>> input_tensor(const_cast<__bf16 *>(input));
    TLOAD(input_values, input_tensor);
    TABS(absolute_values, input_values);
    TROWMAX(reduced, absolute_values);
    TCVT(amax, reduced);
    using Bits = VecTileM32<uint32_t, 32, 1, 1, 1>;
    Bits amax_bits, scale_bits, temporary_bits, constant_bits, inverse_scale_bits;
    TMOV(amax_bits, reinterpret_tile<uint32_t>(amax));
    PredicateTile<Bits> predicate_bits;
    // K scale uses a distinct FP32 amax/6 boundary, unlike Q quant.
    TMAXS(temporary, amax, 6.0f * 0x1p-126f);
    TMULS(scale_fp32, temporary, 1.0f / 6.0f);
    TMOV(scale_bits, reinterpret_tile<uint32_t>(scale_fp32));
    TANDS(temporary_bits, scale_bits, 0x007fffffu);
    TCMPS<CmpMode::NE>(predicate_bits, temporary_bits, 0u);
    TANDS(scale_bits, scale_bits, 0x7f800000u);
    TADDS(temporary_bits, scale_bits, 0x00800000u);
    TSEL(scale_bits, predicate_bits, temporary_bits, scale_bits);
    TMOV(scale_fp32, reinterpret_tile<float>(scale_bits));
    using E = VecTileM32<__fp8_e8m0, 32, 4, 1, 1>;
    E encoded_scale;
    TCVT(encoded_scale, scale_fp32);
    global_tensor<__fp8_e8m0, RowMajor<32, 4>> gscale(reinterpret_cast<__fp8_e8m0 *>(scale));
    TSTORE(gscale, encoded_scale);
    TEXPANDS(constant_bits, 0x7f000000u);
    TSUB(inverse_scale_bits, constant_bits, scale_bits);
    // E8M0 exponent 254 requires the subnormal reciprocal 2^-127.
    TCMPS<CmpMode::EQ>(predicate_bits, scale_bits, 0x7f000000u);
    TEXPANDS(constant_bits, 0x00400000u);
    TSEL(inverse_scale_bits, predicate_bits, constant_bits, inverse_scale_bits);
    // Normalize by the encoded power-of-two scale before FP4 conversion.
    F values;
    TCVT(values, input_values);
    TMOV(inverse_scale, reinterpret_tile<float>(inverse_scale_bits));
    TROWEXPANDMUL(values, values, inverse_scale);
#ifdef DSV41_C2_FUSED_K
    // Fused K selects the lower magnitude at a tie. One FP32 ULP
    // towards zero cannot move any other normalized BF16 value over a cutoff.
    F zero;
    TEXPANDS(zero, 0.f);
    TADD(values, values, zero);
    TMULS(values, values, 0x1.fffffep-1f);
#endif
    using O = VecTileM32<__fp4_e2m1x2, 32, 32, 1, 32>;
    O packed_payload;
    TCVT(packed_payload, values);
    dsv41::store_fp4_group32<16>(payload, packed_payload);
}
}  // namespace dsv41_li_frontend

namespace dsv41_li_frontend {
using namespace pto;
// B-major WK is [128,KSlice]. Physical M128 pads logical rows; host owns zeros.
template <int KSlice>
inline void wk_partial(float *out, __bf16 *x, __bf16 *wk, int row_begin, int row_end, int x_stride, int out_stride) {
    static_assert(KSlice % 32 == 0);
    using A = SharedMatrixLeft<__bf16, 128, KSlice>;
    using B = SharedMatrixRight<__bf16, 128, KSlice>;
    using C = CubeAccumulatorM32<float, 32, 128>;
    for (int m = row_begin; m < row_end; m += 128) {
        SharedTile<A> input_tile;
        SharedTile<B> b;
        C c;
        global_tensor<__bf16, RowMajor<128, DYNAMIC>> ga(x + m * x_stride, 128, KSlice, x_stride);
        global_tensor<__bf16, RowMajor<128, KSlice>> gb(wk);
        TLOAD<1>(input_tile, ga);
        TLOAD<1>(b, gb);
        TMATMUL(c, input_tile, b, fixp::keep_acc());
        global_tensor<float, RowMajor<32, DYNAMIC>> gc(
            out + (m + get_thread_idx() * 32) * out_stride, 32, 128, out_stride
        );
        TSTORE(gc, c);
    }
}
// Caller supplies complete reduced FP32 rows: this is NOT an 8-core SUM.
struct KPostArgs {
    const float *reduced;
    const __bf16 *gamma;
    const float *sin, *cos;
    __bf16 *hadamard_transpose;  // explicit BF16 [128,128], H.T, not inferred symmetric
    __bf16 *rope, *transformed;
    int row_begin, row_end, reduced_stride = 128, row_stride = 128, trig_stride = 64;
    float epsilon = 1e-20f, hadamard_scale = 0.08838834764831845f;
};
__attribute__((always_inline)) inline void k_hadamard_row(
    const KPostArgs &args, int row, int pe, SharedTile<SharedMatrixLeft<__bf16, 128, 128>> &left,
    uint8_t *records = nullptr, int record_stride = 68
) {
    // Each PE produces 32 of the 128 Hadamard channels for this token.
    using A = SharedMatrixLeft<__bf16, 128, 128>;
    using B = SharedMatrixRight<__bf16, 1, 128>;
    using C = CubeAccumulatorM32<float, 32, 1>;
    using H = VecTileM32<__bf16, 32, 2, 32, 1>;
    using F = VecTileM32<float, 32, 1>;
    SharedTile<B> right;
    C c;
    global_tensor<__bf16, RowMajor<1, 128>> gx(args.rope + row * args.row_stride);
    TLOAD<1>(right, gx);
    TMATMUL(c, left, right, fixp::keep_acc());
    F converted, scaled;
    H out;
    TCVT(converted, c);
    TMULS(scaled, converted, args.hadamard_scale);
    TCVT(out, scaled);
    global_tensor<__bf16, RowMajor<32, 1>> go(args.transformed + row * args.row_stride + pe * 32);
    TSTORE(go, out);
    // Compiler 1ff emits unsupported raw S32 spills with direct column quant.
    // Explicit 64B/PE BF16 GM materialization bridges M32 column to row quant.
    if (records)
        k_quant_group32(
            args.transformed + row * args.row_stride + pe * 32, records + row * record_stride + pe * 16,
            records + row * record_stride + 64 + pe
        );
}
using GammaTile = VecTileM32<__bf16, 32, 2, 32, 1>;
struct Gamma {
#ifdef DSV41_K_SINGLE_PE_SRAM
    GammaTile values[4];
#else
    GammaTile values[1];
#endif
    __attribute__((always_inline)) inline void load(const KPostArgs &args, int pe) {
#ifdef DSV41_K_SINGLE_PE_SRAM
        if (pe != 0) return;
#pragma clang loop unroll(full)
        for (int q = 0; q < 4; ++q) {
            global_tensor<__bf16, RowMajor<32, 1>> source(const_cast<__bf16 *>(args.gamma) + q * 32);
            TLOAD(values[q], source);
        }
#else
        global_tensor<__bf16, RowMajor<32, 1>> source(const_cast<__bf16 *>(args.gamma) + pe * 32);
        TLOAD(values[0], source);
#endif
    }
};

#ifndef DSV41_K_SINGLE_PE_SRAM
// One token per iteration; PE p owns dimensions [32*p,32*p+32).
// Explicit TSHUF/TADD trees implement the requested hardware algorithm.
// This is NOT the current TROWSUM left-fold contract: pto-spec issue #438
// requests deterministic tree semantics. No model/ISA behavior is overridden.
inline __attribute__((always_inline)) void k_norm_rope_row(const KPostArgs &args, int row, int pe, Gamma &gamma) {
    using H = VecTileM32<__bf16, 32, 2, 32, 1>;
    using F = VecTileM32<float, 32, 1>;
    using U = VecTileM32<uint32_t, 32, 1>;
    H rounded;
    F raw, source, sum, pairs, other_pair, total, mean, denom, rms, gf, unit, weighted;
    global_tensor<float, RowMajor<32, 1>> input(
        const_cast<float *>(args.reduced) + row * args.reduced_stride + pe * 32
    );
    TLOAD(raw, input);
    TCVT(rounded, raw);
    TCVT(source, rounded);
    TMUL(sum, source, source);
    // Every step combines adjacent complete subtrees. All 32 lanes finish
    // with the same local sum; no scalar extraction or reduction-prefix copy.
#pragma clang loop unroll(full)
    for (unsigned distance = 1; distance <= 16; distance <<= 1) {
        U controls;
        F shifted;
        TEXPANDS(controls, distance);
        TSHUF(shifted, sum, controls, 2ull | (4ull << 8));
        TADD(sum, sum, shifted);
    }
    // Both levels use the same four partials. Each PE pairs with its XOR-1
    // neighbor and then adds the pair rooted at its XOR-2 neighbor.
    F partials[4];
    dsv41::relay_core4(partials[0], partials[1], partials[2], partials[3], sum);
    const int other = pe ^ 2;
    TADD(pairs, sum, partials[pe ^ 1]);
    TADD(other_pair, partials[other], partials[other ^ 1]);
    TADD(total, pairs, other_pair);
    TMULS(mean, total, 1.0f / 128);
    TADDS(denom, mean, args.epsilon);
    rms_detail::rsqrt_regbase(rms, denom);
    TCVT(gf, gamma.values[0]);
    TMUL(unit, source, rms);
    TMUL(weighted, unit, gf);
    TCVT(rounded, weighted);  // Required BF16 Norm boundary stays in Local tile.
    global_tensor<__bf16, RowMajor<32, 1>> output(args.rope + row * args.row_stride + pe * 32);
    if (pe < 2) {
        TSTORE(output, rounded);
    } else {
        // Each tail PE rotates 16 adjacent pairs from its own 32 Norm lanes.
        F value, swapped, s, c, base, cross, minus, plus;
        PredicateTile<F> predicate;
        U controls;
        CubeTileM32<uint32_t, 32, 1> lane, odd;
        TEXPANDS(controls, uint32_t(1));
        TCVT(value, rounded);
        TSHUF(swapped, value, controls, 2ull | (4ull << 8));
        global_tensor<float, RowMajor<32, 1>> sine(
            const_cast<float *>(args.sin) + row * args.trig_stride + (pe - 2) * 32
        );
        global_tensor<float, RowMajor<32, 1>> cosine(
            const_cast<float *>(args.cos) + row * args.trig_stride + (pe - 2) * 32
        );
        TLOAD(s, sine);
        TLOAD(c, cosine);
#ifndef DSV41_C2_FUSED_K
        TCVT<LINX_RNE>(rounded, s);
        TCVT(s, rounded);
        TCVT<LINX_RNE>(rounded, c);
        TCVT(c, rounded);
#endif
        TMUL(base, value, c);
        TMUL(cross, swapped, s);
        TSUB(minus, base, cross);
        TADD(plus, cross, base);
        dsv41::indices::row_indices(lane);
        TANDS(odd, lane, 1u);
        F parity;
        TCVT(parity, odd);
        TCMPS<CmpMode::NE>(predicate, parity, 0.f);
        TSEL(minus, predicate, plus, minus);
        TCVT(rounded, minus);
        TSTORE(output, rounded);
    }
}
template <class Block>
__attribute__((always_inline)) inline void
k_postprocess(const KPostArgs &args, int pe, const Block &block, uint8_t *records = nullptr, int record_stride = 68) {
    if (args.row_begin == args.row_end) return;
    using A = SharedMatrixLeft<__bf16, 128, 128>;
    SharedTile<A> left;
    global_tensor<__bf16, RowMajor<128, 128>> gh(args.hadamard_transpose);
    TLOAD<1>(left, gh);
    Gamma gamma;
    gamma.load(args, pe);
    for (int row = args.row_begin; row < args.row_end; ++row) {
        k_norm_rope_row(args, row, pe, gamma);
        block.sync();
        // Each PE consumes its own Hadamard output and writes its own record
        // piece. Later rows use disjoint GM rows. The entry publishes the records.
        k_hadamard_row(args, row, pe, left, records, record_stride);
    }
}
#else
// PE0 owns all 128 Norm/RoPE channels. Keep the original adjacent FP32
// tree and BF16 boundaries. Use the existing SRAM row and Shared TLOAD
// handoff until canonical CUBE-to-Shared TMOV is supported by the locked
// platform.
using KLaneH = VecTileM32<__bf16, 32, 2, 32, 1>;
using KLaneF = VecTileM32<float, 32, 1>;
using KLaneU = VecTileM32<uint32_t, 32, 1>;

inline __attribute__((always_inline)) void
k_square_sum(const KPostArgs &args, int row, int quarter, KLaneH &rounded, KLaneF &sum) {
    KLaneF raw, source;
    global_tensor<float, RowMajor<32, 1>> input(
        const_cast<float *>(args.reduced) + row * args.reduced_stride + quarter * 32
    );
    TLOAD(raw, input);
    TCVT(rounded, raw);
    TCVT(source, rounded);
    TMUL(sum, source, source);
#pragma clang loop unroll(full)
    for (unsigned distance = 1; distance <= 16; distance <<= 1) {
        KLaneU controls;
        KLaneF shifted;
        TEXPANDS(controls, distance);
        TSHUF(shifted, sum, controls, 2ull | (4ull << 8));
        TADD(sum, sum, shifted);
    }
}

inline __attribute__((always_inline)) void
k_norm_rope_quarter(const KPostArgs &args, int row, int quarter, KLaneH &rounded, KLaneF &rms, Gamma &gamma) {
    KLaneF source, gf, unit, weighted;
    TCVT(source, rounded);
    TCVT(gf, gamma.values[quarter]);
    TMUL(unit, source, rms);
    TMUL(weighted, unit, gf);
    TCVT(rounded, weighted);
    if (quarter >= 2) {
        KLaneF value, swapped, s, c, base, cross, minus, plus;
        PredicateTile<KLaneF> predicate;
        KLaneU controls;
        CubeTileM32<uint32_t, 32, 1> lane, odd;
        TEXPANDS(controls, uint32_t(1));
        TCVT(value, rounded);
        TSHUF(swapped, value, controls, 2ull | (4ull << 8));
        global_tensor<float, RowMajor<32, 1>> sine(
            const_cast<float *>(args.sin) + row * args.trig_stride + (quarter - 2) * 32
        );
        global_tensor<float, RowMajor<32, 1>> cosine(
            const_cast<float *>(args.cos) + row * args.trig_stride + (quarter - 2) * 32
        );
        TLOAD(s, sine);
        TLOAD(c, cosine);
#ifndef DSV41_C2_FUSED_K
        TCVT<LINX_RNE>(rounded, s);
        TCVT(s, rounded);
        TCVT<LINX_RNE>(rounded, c);
        TCVT(c, rounded);
#endif
        TMUL(base, value, c);
        TMUL(cross, swapped, s);
        TSUB(minus, base, cross);
        TADD(plus, cross, base);
        dsv41::indices::row_indices(lane);
        TANDS(odd, lane, 1u);
        KLaneF parity;
        TCVT(parity, odd);
        TCMPS<CmpMode::NE>(predicate, parity, 0.f);
        TSEL(minus, predicate, plus, minus);
        TCVT(rounded, minus);
    }
    global_tensor<__bf16, RowMajor<32, 1>> rope_output(args.rope + row * args.row_stride + quarter * 32);
    TSTORE(rope_output, rounded);  // Four disjoint 64B stores form one 256B SRAM row.
}

inline __attribute__((always_inline)) void k_norm_rope_row(const KPostArgs &args, int row, Gamma &gamma) {
    // PE0 retains four BF16 quarters; combine quarter sums in the fixed tree.
    KLaneH x0, x1, x2, x3;
    KLaneF s0, s1, s2, s3, p01, p23, total, mean, denom, rms;
    k_square_sum(args, row, 0, x0, s0);
    k_square_sum(args, row, 1, x1, s1);
    k_square_sum(args, row, 2, x2, s2);
    k_square_sum(args, row, 3, x3, s3);
    TADD(p01, s0, s1);
    TADD(p23, s2, s3);
    TADD(total, p01, p23);
    TMULS(mean, total, 1.0f / 128);
    TADDS(denom, mean, args.epsilon);
    rms_detail::rsqrt_regbase(rms, denom);
    k_norm_rope_quarter(args, row, 0, x0, rms, gamma);
    k_norm_rope_quarter(args, row, 1, x1, rms, gamma);
    k_norm_rope_quarter(args, row, 2, x2, rms, gamma);
    k_norm_rope_quarter(args, row, 3, x3, rms, gamma);
}

template <class Block>
__attribute__((always_inline)) inline void
k_postprocess(const KPostArgs &args, int pe, const Block &block, uint8_t *records = nullptr, int record_stride = 68) {
    if (args.row_begin == args.row_end) return;
    using A = SharedMatrixLeft<__bf16, 128, 128>;
    SharedTile<A> left;
    global_tensor<__bf16, RowMajor<128, 128>> gh(args.hadamard_transpose);
    TLOAD<1>(left, gh);
    Gamma gamma;
    gamma.load(args, pe);
    for (int row = args.row_begin; row < args.row_end; ++row) {
        if (pe == 0) k_norm_rope_row(args, row, gamma);
        // Publish PE0's four SRAM stores before the Shared TLOAD. On later rows
        // this also joins the previous row's readers before reusing Shared IDs.
        block.sync();
        k_hadamard_row(args, row, pe, left, records, record_stride);
    }
}
#endif
template <class Block>
__attribute__((always_inline)) inline void
k_postprocess_roped(const KPostArgs &args, int pe, const Block &block, uint8_t *records) {
    Gamma gamma;
    gamma.load(args, pe);
    for (int row = args.row_begin; row < args.row_end; ++row) {
#ifdef DSV41_K_SINGLE_PE_SRAM
        if (pe == 0) k_norm_rope_row(args, row, gamma);
#else
        k_norm_rope_row(args, row, pe, gamma);
#endif
        block.sync();  // Publish the quarters; retain the four-PE Norm rendezvous.
        k_quant_group32(
            args.rope + row * args.row_stride + pe * 32, records + row * 68 + pe * 16, records + row * 68 + 64 + pe
        );
    }
}
}  // namespace dsv41_li_frontend

#include <cstdint>

#include "tensor.h"

namespace dsv41::indexer_k {
inline void write_records(const uint8_t *records, int64_t *targets, unsigned rows, unsigned pe) {
    auto address = [](int64_t arg) {
        const auto &view = *reinterpret_cast<const Tensor *>(arg);
        return reinterpret_cast<uint8_t *>(view.buffer.addr) + view.start_offset;
    };
    const unsigned cut = reinterpret_cast<const Tensor *>(targets[0])->nbytes() / 64;
    for (unsigned row = pe; row < rows; row += 4) {
        auto *part = targets + (row < cut ? 0 : 4);
        const auto i = row < cut ? row : row - cut;
        peer::copy_bytes(address(part[0]) + 64 * i, records + row * 68, 64);
        peer::copy_bytes(address(part[2]) + 64 * i, records + row * 68, 64);
        peer::copy_bytes(address(part[1]) + 4 * i, records + row * 68 + 64, 4);
        peer::copy_bytes(address(part[3]) + 4 * i, records + row * 68 + 64, 4);
    }
}
}  // namespace dsv41::indexer_k
