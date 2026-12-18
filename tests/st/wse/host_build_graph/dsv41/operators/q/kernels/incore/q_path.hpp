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
#include "../../../../common/fp4_group32.h"
#include "matrix_stages.hpp"
#include "qb_rope.hpp"
#include <cstdint>
#include <type_traits>
namespace dsv41_q_path {
using namespace pto;
// Publish the final conversion with the exact valid-row count. Merely
// narrowing a C++ alias before TSTORE does not change the source descriptor.
template <int Stride, class O, class T, class Destination>
__attribute__((always_inline)) inline void convert_store_rows(Destination *out, T &tile, int rows) {
    using S = Tile<Location::Vec, typename T::DType, T::Rows, T::Cols, T::BFractal, DYNAMIC, T::ValidCol>;
    using D = Tile<Location::Vec, typename O::DType, O::Rows, O::Cols, O::BFractal, DYNAMIC, O::ValidCol>;
    S bounded(rows);
    bounded.data() = tile.data();
    D converted(rows);
    TCVT(converted, bounded);
    if constexpr (std::is_same_v<typename O::DType, __fp4_e2m1x2>) {
        static_assert(Stride % 2 == 0);
        dsv41::store_fp4_group32<Stride / 2>(out, converted);
    } else {
        global_tensor<typename O::DType, RowMajor<O::Rows, Stride>> go(out);
        TSTORE(go, converted);
    }
}
// Finite BF16 input only. Single complete group32, no scalar tensor arithmetic. Caller assigns
// disjoint groups. QR scale rule is explicit: ceil_pow2(max(abs(x))/fp8_max), min normal FP32;
// zero_scale is injected (fixture=1). This is not a claim of CANN device equivalence.
template <bool FP8, bool Standalone = true, int PayloadStride = 32, int ScaleStride = 4, class X>
__attribute__((always_inline)) inline void quant_group32_tile(
    X &x, uint8_t *payload, uint8_t *scale, float fp8_max = 448.f, float zero_scale = 1.f, int output_rows = X::ValidRow
) {
    constexpr int Rows = X::Rows, VR = X::ValidRow;
    constexpr auto Layout = X::BFractal;
    using F = Tile<Location::Vec, float, Rows, 32, Layout, VR, 32>;
    using R = Tile<Location::Vec, __bf16, Rows, 32, Layout, VR, 1>;
    using C = Tile<Location::Vec, float, Rows, 32 / Rows, Layout, VR, 1>;
    X absolute_values;
    C amax, scale_fp32, temporary, bit_constant, inverse_scale;
    TABS(absolute_values, x);
    if constexpr (__is_same(typename X::DType, float)) {
        Tile<Location::Vec, float, Rows, 32, Layout, VR, 1> peak;
        TROWMAX(peak, absolute_values);
        TROWEXPAND(amax, peak);
    } else {
        R reduced;
        TROWMAX(reduced, absolute_values);
        TCVT(amax, reduced);
    }
    using Bits = Tile<Location::Vec, uint32_t, Rows, 32 / Rows, Layout, VR, 1>;
    Bits amax_bits, scale_bits, temporary_bits, constant_bits, inverse_scale_bits;
    TMOV(amax_bits, reinterpret_tile<uint32_t>(amax));
    PredicateTile<Bits> predicate_bits;
    // Choose a power-of-two scale, preserving the FP8/FP4 rounding contracts.
    if constexpr (FP8) {
        TMULS(scale_fp32, amax, 1.f / fp8_max);
        TMAXS(scale_fp32, scale_fp32, 0x1p-126f);
        TMOV(scale_bits, reinterpret_tile<uint32_t>(scale_fp32));
        TANDS(temporary_bits, scale_bits, 0x007fffffu);
        TCMPS<CmpMode::NE>(predicate_bits, temporary_bits, 0u);
        TANDS(scale_bits, scale_bits, 0x7f800000u);
        TADDS(temporary_bits, scale_bits, 0x00800000u);
        TSEL(scale_bits, predicate_bits, temporary_bits, scale_bits);
        TCMPS<CmpMode::EQ>(predicate_bits, amax_bits, 0u);
        TEXPANDS(bit_constant, zero_scale);
        TMOV(constant_bits, reinterpret_tile<uint32_t>(bit_constant));
        TSEL(scale_bits, predicate_bits, constant_bits, scale_bits);
    } else {
        TANDS(scale_bits, amax_bits, 0x7f800000u);
        TANDS(temporary_bits, amax_bits, 0x007fffffu);
        TCMPS<CmpMode::GT>(predicate_bits, temporary_bits, 0x00400000u);
        TSUBS(scale_bits, scale_bits, 0x01000000u);
        TADDS(temporary_bits, scale_bits, 0x00800000u);
        TSEL(scale_bits, predicate_bits, temporary_bits, scale_bits);
        Tile<Location::Vec, int32_t, Rows, 32 / Rows, Layout, VR, 1> signed_scale_bits;
        TMOV(signed_scale_bits, reinterpret_tile<int32_t>(scale_bits));
        TMAXS(signed_scale_bits, signed_scale_bits, int32_t(0x00800000));
        TMOV(scale_bits, reinterpret_tile<uint32_t>(signed_scale_bits));
        if constexpr (Standalone) {
            TCMPS<CmpMode::EQ>(predicate_bits, amax_bits, 0u);
            TEXPANDS(bit_constant, 1.f);
            TMOV(constant_bits, reinterpret_tile<uint32_t>(bit_constant));
            TSEL(scale_bits, predicate_bits, constant_bits, scale_bits);
        }
    }
    TMOV(scale_fp32, reinterpret_tile<float>(scale_bits));
    using E = Tile<Location::Vec, __fp8_e8m0, Rows, 128 / Rows, Layout, VR, 1>;
    convert_store_rows<ScaleStride, E>(reinterpret_cast<__fp8_e8m0 *>(scale), scale_fp32, output_rows);
    // Reciprocal of the encoded scale, followed by group32 normalization.
    TEXPANDS(constant_bits, 0x7f000000u);
    TSUB(inverse_scale_bits, constant_bits, scale_bits);
    F values;
    if constexpr (__is_same(typename X::DType, float)) values.data() = x.data();
    else TCVT(values, x);
    TMOV(inverse_scale, reinterpret_tile<float>(inverse_scale_bits));
    TROWEXPANDMUL(values, values, inverse_scale);
    if constexpr (!FP8 && Standalone) {
        F zero, original;
        PredicateTile<F> flag;
        if constexpr (__is_same(typename X::DType, float)) original.data() = x.data();
        else TCVT(original, x);
        TEXPANDS(zero, 0.f);
        TCMPS<CmpMode::EQ>(flag, original, 0.f);
        TSEL(values, flag, zero, values);
        if constexpr (__is_same(typename X::DType, float)) {
            // Fused Q rounds E2M1 ties away from zero. Only the four ties
            // whose lower code is even need correction before native RNE.
            F magnitude, adjusted;
            TABS(magnitude, values);
            TMULS(adjusted, values, 0x1.000002p0f);
            TCMPS<CmpMode::EQ>(flag, magnitude, 0.25f);
            TSEL(values, flag, adjusted, values);
            TCMPS<CmpMode::EQ>(flag, magnitude, 1.25f);
            TSEL(values, flag, adjusted, values);
            TCMPS<CmpMode::EQ>(flag, magnitude, 2.5f);
            TSEL(values, flag, adjusted, values);
            TCMPS<CmpMode::EQ>(flag, magnitude, 5.f);
            TSEL(values, flag, adjusted, values);
        }
    }
    if constexpr (FP8) {
        using O = Tile<Location::Vec, __fp8_e4m3, Rows, 32, Layout, VR, 32>;
        convert_store_rows<PayloadStride, O>(reinterpret_cast<__fp8_e4m3 *>(payload), values, output_rows);
    } else {
        using O = Tile<Location::Vec, __fp4_e2m1x2, Rows, 32, Layout, VR, 32>;
        convert_store_rows<PayloadStride, O>(payload, values, output_rows);
    }
}
#ifdef DSV41_C2_FUSED_Q
inline void quantize_fused_q(uint8_t *records, float *input, int heads, float *sine, float *cosine) {
    using F = VecTileM32<float, 32, 32, 1, 32>;
    using Row = global_tensor<float, RowMajor<1, 32>>;
    // Hoist query-invariant trig tables out of the head loop and load each
    // tail half once per head to avoid redundant SRAM reads.
    F s0, s1, c0, c1;
    Row sn0(sine), sn1(sine + 32), cs0(cosine), cs1(cosine + 32);
    TLOAD(s0, sn0);
    TLOAD(s1, sn1);
    TLOAD(c0, cs0);
    TLOAD(c1, cs1);
    for (int head = get_thread_idx(); head < heads; head += 4) {
        auto *src = input + head * 128;
        auto *dst = records + head * 68;
        for (int group = 0; group < 2; ++group) {
            F values;
            Row row(src + group * 32);
            TLOAD(values, row);
            quant_group32_tile<false>(values, dst + group * 16, dst + 64 + group);
        }
        F g2, g3, rot2, rot3, cross;
        Row r2(src + 64), r3(src + 96);
        TLOAD(g2, r2);
        TLOAD(g3, r3);
        TMUL(rot2, g2, c0);
        TMUL(cross, g3, s0);
        TSUB(rot2, rot2, cross);
        quant_group32_tile<false>(rot2, dst + 32, dst + 66);
        TMUL(rot3, g3, c1);
        TMUL(cross, g2, s1);
        TADD(rot3, rot3, cross);
        quant_group32_tile<false>(rot3, dst + 48, dst + 67);
    }
}
#endif

inline void quantize_roped_q(uint8_t *records, __bf16 *input, int heads) {
    using Group = VecTileM32<__bf16, 32, 32, 1, 32>;
    for (int head = get_thread_idx(); head < heads; head += 4) {
#pragma clang loop unroll(full)
        for (int group = 0; group < 4; ++group) {
            Group values;
            global_tensor<__bf16, RowMajor<1, 32>> source(input + head * 128 + group * 32);
            TLOAD(values, source);
            quant_group32_tile<false, true>(values, records + head * 68 + group * 16, records + head * 68 + 64 + group);
        }
    }
}

// Hadamard output stays on the producing Cube PE through FP32 scaling,
// BF16 RNE, and independent group32 FP4 quantization. Only final records store.
// Keep one typed epilogue boundary. Flattening this matmul and quantizer
// into a function with scalar arguments triggers compiler 1ff: "cannot prove
// a complete Local tile descriptor for window COPY". The inlined epilogue
// consumes the Cube result directly; this boundary adds no SRAM conversion.
template <class Epilogue>
__attribute__((noinline)) void hadamard_q_tiles(__bf16 *input, __bf16 *hadamard, Epilogue epilogue) {
    using Input = SharedMatrixLeft<__bf16, 64, 128>;
    using Hadamard = SharedMatrixRight<__bf16, 64, 128>;
    using Result = CubeAccumulatorM16<float, 16, 64>;
    const int pe = get_thread_idx();
    SharedTile<Input> input_tile;
    global_tensor<__bf16, RowMajor<64, 128>> input_view(input);
    TLOAD<1>(input_tile, input_view);
#pragma clang loop unroll(disable)
    for (int column = 0; column < 128; column += 64) {
        Result result;
        SharedTile<Hadamard> hadamard_tile;
        global_tensor<__bf16, RowMajor<64, 128>> hadamard_view(hadamard + column * 128);
        TLOAD<1>(hadamard_tile, hadamard_view);
        TMATMUL(result, input_tile, hadamard_tile, fixp::keep_acc());
        epilogue(result, pe * 16, column);
    }
}
template <bool Standalone>
inline void hadamard_quant_q(uint8_t *records, __bf16 *input, __bf16 *hadamard, int rows, float factor) {
    auto quantize_groups = [&](auto &tile, int row, int column) __attribute__((always_inline)) {
        using Group = CubeAccumulatorM16<float, 16, 32>;
        TileReader reader(tile);
        if (row < rows) {
            for (int group = 0; group < 2; ++group) {
                auto values = reader.template read<Group>(group * (Group::LogicalTileBytes / 128));
                VecTileM16<float, 16, 32> scaled;
                VecTileM16<__bf16, 16, 32> rounded;
                TMULS(scaled, values, factor);
                TCVT(rounded, scaled);
                // Each head record is 64B FP4 payload followed by four E8M0 bytes.
                quant_group32_tile<false, Standalone, 136, 68>(
                    rounded, records + row * 68 + (column / 32 + group) * 16,
                    records + row * 68 + 64 + column / 32 + group, 448.f, 1.f, rows - row < 16 ? rows - row : 16
                );
            }
        }
    };
    hadamard_q_tiles(input, hadamard, quantize_groups);
}
// Standalone component checks below retain unfused stage interfaces.
// Production frontend_entry4threads uses only the fused paths above.
// Physical projection profile: 64 padded M rows; B is [N,K] B-major.
// All padding and scale inputs are caller-owned and explicitly initialized.
template <int K, int N>
inline void project_qb(float *out, __fp8_e4m3 *a, __fp8_e4m3 *b, __fp8_e8m0 *sa, __fp8_e8m0 *sb) {
    dsv41_compressor_indexer::matrix<__fp8_e4m3, 1, true, 64, N, K>(out, a, b, sa, sb);
}
// H is an explicit B-major [D,D] matrix: H_B[n,k]=H[k,n]. No model constant assumed.
// Input must contain 64 padded rows. fp32 scratch is 64*D elements.
template <int D = 128>
inline void hadamard_q(float *scratch, __bf16 *input, __bf16 *h) {
    static_assert(D == 128, "Validated Hadamard profile is D128");
    dsv41_compressor_indexer::matrix<__bf16, 1, false, 64, D, D>(scratch, input, h);
}
template <typename T>
using Lane = VecTileM32<T, 32, (sizeof(T) == 2 ? 2 : 1), 32, 1>;
inline void normalize_bf16(__bf16 *out, const float *input, int rows, int width, float factor) {
    int pe = get_thread_idx();
    for (int r = pe; r < rows; r += 4)
        for (int c = 0; c < width; c += 32) {
            Lane<float> x, y;
            Lane<__bf16> z;
            global_tensor<float, RowMajor<32, 1>> gi(const_cast<float *>(input) + r * width + c);
            global_tensor<__bf16, RowMajor<32, 1>> go(out + r * width + c);
            TLOAD(x, gi);
            TMULS(y, x, factor);
            TCVT(z, y);
            TSTORE(go, z);
        }
}
// FP32 projection -> separate FP32 multiplies/adds -> one BF16 boundary.
// A slice must begin/end at a full 64-channel half-head boundary.
inline void rope_q_slice(
    __bf16 *out, const float *input, const float *sine, const float *cosine, int rows, int row_stride,
    int channel_begin, int channel_end, int head_dim = 128, int rope_dim = 64, int channel_origin = 0
) {
    int pe = get_thread_idx();
    for (int r = pe; r < rows; r += 4)
        for (int c = channel_begin; c < channel_end; c += 64) {
            if (c % head_dim < head_dim - rope_dim) {
                for (int j = 0; j < 64; j += 32) {
                    Lane<float> x;
                    Lane<__bf16> y;
                    global_tensor<float, RowMajor<32, 1>> gi(
                        const_cast<float *>(input) + r * row_stride + c - channel_origin + j
                    );
                    global_tensor<__bf16, RowMajor<32, 1>> go(out + r * row_stride + c - channel_origin + j);
                    TLOAD(x, gi);
                    TCVT(y, x);
                    TSTORE(go, y);
                }
            } else {
                using F = Lane<float>;
                F e, o, s, co, ec, os, es, oc, re, ro;
                Lane<__bf16> be, bo;
                global_tensor<float, RowMajor<32, 1, 2>> ge(
                    const_cast<float *>(input) + r * row_stride + c - channel_origin
                ),
                    go(const_cast<float *>(input) + r * row_stride + c - channel_origin + 1);
                global_tensor<float, RowMajor<32, 1, 2>> gs(const_cast<float *>(sine) + r * rope_dim),
                    gc(const_cast<float *>(cosine) + r * rope_dim);
                global_tensor<float, RowMajor<32, 1, 2>> gso(const_cast<float *>(sine) + r * rope_dim + 1),
                    gco(const_cast<float *>(cosine) + r * rope_dim + 1);
                TLOAD(e, ge);
                TLOAD(o, go);
                TLOAD(s, gs);
                TLOAD(co, gc);
                TMUL(ec, e, co);
                TMUL(os, o, s);
                TSUB(re, ec, os);
                TLOAD(s, gso);
                TLOAD(co, gco);
                TMUL(es, e, s);
                TMUL(oc, o, co);
                TADD(ro, es, oc);
                TCVT(be, re);
                TCVT(bo, ro);
                global_tensor<__bf16, RowMajor<32, 1, 2>> de(out + r * row_stride + c - channel_origin),
                    doo(out + r * row_stride + c - channel_origin + 1);
                TSTORE(de, be);
                TSTORE(doo, bo);
            }
        }
}
template <bool FP8, bool Standalone = true>
inline void
quant_group32(const __bf16 *input, uint8_t *payload, uint8_t *scale, float fp8_max = 448.f, float zero_scale = 1.f) {
    VecTileM32<__bf16, 32, 32, 1, 32> x;
    global_tensor<__bf16, RowMajor<32, 32>> gi(const_cast<__bf16 *>(input));
    TLOAD(x, gi);
    quant_group32_tile<FP8, Standalone>(x, payload, scale, fp8_max, zero_scale);
}
template <bool Standalone>
inline void normalize_quant_q_records(const float *input, uint8_t *records, int rows, float factor, int width = 128) {
    int pe = get_thread_idx();
    for (int r = pe; r < rows; r += 4)
        for (int g = 0; g < width / 32; ++g) {
            VecTileM32<float, 32, 32, 1, 32> source, scaled;
            VecTileM32<__bf16, 32, 32, 1, 32> rounded;
            global_tensor<float, RowMajor<32, 32>> gi(const_cast<float *>(input) + r * width + g * 32);
            TLOAD(source, gi);
            TMULS(scaled, source, factor);
            TCVT(rounded, scaled);
            quant_group32_tile<false, Standalone>(
                rounded, records + r * (width / 2 + width / 32) + g * 16,
                records + r * (width / 2 + width / 32) + width / 2 + g
            );
        }
}
inline void quant_qr_groups(
    const __bf16 *input, uint8_t *payload, uint8_t *scales, int width, int row_begin, int row_end, int group_begin,
    int group_end, float fp8_max = 448.f, float zero_scale = 1.f
) {
    int pe = get_thread_idx();
    for (int r = row_begin + pe; r < row_end; r += 4)
        for (int g = group_begin; g < group_end; ++g)
            quant_group32<true>(
                input + r * width + g * 32, payload + r * width + g * 32, scales + r * (width / 32) + g, fp8_max,
                zero_scale
            );
}
template <bool Standalone>
inline void quant_q_records(const __bf16 *input, uint8_t *records, int rows, int width = 128) {
    int pe = get_thread_idx();
    for (int r = pe; r < rows; r += 4)
        for (int g = 0; g < width / 32; ++g)
            quant_group32<false, Standalone>(
                input + r * width + g * 32, records + r * (width / 2 + width / 32) + g * 16,
                records + r * (width / 2 + width / 32) + width / 2 + g
            );
}
}  // namespace dsv41_q_path
