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
#include "tensor.h"
#include "intrinsic.h"
#include "../../../../kernels/incore/kernel.h"
#include <wse/collective.h>
#include <wse/pipe_sync.h>
#include "../orchestration/layout.h"
#define DSV41_INDEXER_EXCHANGE_INCORE
#include "../../../../common/communication/indexer_exchange.h"
// Four-PE Q_b projection + adjacent-pair RoPE, callable without WSE Runtime.
//
// Eight activation rows and 64 B-major weight rows, each with a scale per 32 codes.
// M64/N64/K128 describes the physical tile. Only the first eight M rows are live.
//
// Eight valid activation rows occupy the first M16 lane. Output offsets
// name final 128-byte half-head spans, or UINT32_MAX for unrequested rows.
// The second half of a head rotates adjacent pairs with FP32 coefficients.
// The supported production instantiations remain K=128 and K=1280.
namespace dsv41_q_path {
using namespace pto;

// Keep the Cube token ownership. Prefix tasks convert/store a bounded batch;
// non-prefix row tasks first select their rows with the dedicated M16 shuffle.
// Both branches round FP32 to BF16 exactly once, immediately before final store.
template <bool Fused = false, class F>
inline __attribute__((always_inline)) void store_q_rope(F &values, uint8_t *out, const uint32_t *offsets) {
    using Source = VecTileM16<float, 16, 64, DYNAMIC, 64>;
    constexpr unsigned half_bytes = Fused ? 256 : 128;
    using Output = VecTileM16<__bf16, 16, 64, DYNAMIC, 64>;

    for (int begin = 0; begin < 8;) {
        if (offsets[begin] == UINT32_MAX) {
            ++begin;
            continue;
        }
        int end = begin + 1;
        while (end < 8 && offsets[end] == offsets[begin] + half_bytes * (end - begin))
            ++end;
        const int count = end - begin;
        Source bounded(count);
        VecTileM16<float, 16, 64> selected;
        if (!begin) bounded.data() = values.data();
        else {
            CubeTileM16<uint32_t, 16, 64> controls;
            dsv41::indices::row_indices(controls);
            TADDS(controls, controls, uint32_t(begin));
            TSHUF(selected, values, controls, 3ull | (3ull << 8));
            bounded.data() = selected.data();
        }
        if constexpr (Fused) {
            global_tensor<float, RowMajor<16, 64>> go(reinterpret_cast<float *>(out + offsets[begin]));
            TSTORE(go, bounded);
        } else {
            Output rounded(count);
            TCVT(rounded, bounded);
            global_tensor<__bf16, RowMajor<16, 64>> go(reinterpret_cast<__bf16 *>(out + offsets[begin]));
            TSTORE(go, rounded);
        }
        begin = end;
    }
}
// M16 stores two FP32 columns per CELL row. Permuting its eight bytes swaps
// an even/odd pair without rounding or moving the result through SRAM.
inline __attribute__((always_inline)) void rope_q_tile(
    CubeAccumulatorM16<float, 16, 64> &x, uint8_t *out, const float *sine, const float *cosine, const uint32_t *offsets,
    int channel
) {
    if (get_thread_idx() != 0) return;
    using F = VecTileM16<float, 16, 64>;
    if (channel % 128 == 0) {
        store_q_rope(x, out, offsets);
    } else {
        using I = CubeTileM16<uint16_t, 16, 256>;
        using Bytes = VecTileM16<uint8_t, 16, 256>;
        I pattern;
        TCI(pattern, uint16_t(0));
        TANDS(pattern, pattern, uint16_t(7));
        TXORS(pattern, pattern, uint16_t(4));
        Bytes indices;
        TCVT(indices, pattern);
        F swapped, s, co, base, cross, minus, plus;
        TPERMUTE(swapped, x, x, indices);
        global_tensor<float, RowMajor<16, 64>> gs(const_cast<float *>(sine)), gc(const_cast<float *>(cosine));
        TLOAD(s, gs);
        TLOAD(co, gc);
        TMUL(base, x, co);
        TMUL(cross, swapped, s);
        TSUB(minus, base, cross);
        TADD(plus, cross, base);
        using U = CubeTileM16<uint32_t, 16, 64>;
        U odd;
        TCI(odd, uint32_t(0));
        TANDS(odd, odd, 1u);
        F parity;
        PredicateTile<F> predicate;
        TCVT(parity, odd);
        TCMPS<CmpMode::NE>(predicate, parity, 0.f);
        // Preserve separate FP32 multiply/add boundaries; only then round to BF16.
        TSEL(minus, predicate, plus, minus);
        store_q_rope(minus, out, offsets);
    }
}
// Production Q_b path uses MXFP8 [8,K] @ weights.T [K,64].
// Each PE owns a 16-row lane. Accumulation stays FP32 until the RoPE store.
// K is statically unrolled because the backend cannot carry accumulator PHIs.
template <int K, bool Fused = false>
__attribute__((noinline)) void project_qb_rope(
    uint8_t *out, __fp8_e4m3 *input, __fp8_e4m3 *weights, __fp8_e8m0 *input_scales, __fp8_e8m0 *weight_scales,
    const float *sine, const float *cosine, const uint32_t *offsets, int channel
) {
    static_assert(K % 128 == 0);
    using Input = SharedMatrixLeft<__fp8_e4m3, 64, 128, 8, 128>;
    using Weight = SharedMatrixRight<__fp8_e4m3, 64, 128>;
    using InputScale = SharedMatrixLeft<__fp8_e8m0, 64, 32, 8, 4>;
    using WeightScale = SharedMatrixRight<__fp8_e8m0, 64, 32, 64, 4>;
    using Accumulator = CubeAccumulatorM16<float, 16, 64>;
    Accumulator accumulator, result;
    constexpr auto options = fixp::keep_acc();

#pragma clang loop unroll(full)
    for (int k = 0; k < K; k += 128) {
        SharedTile<Input> input_tile;
        SharedTile<Weight> weight_tile;
        SharedTile<InputScale> input_scale_tile;
        SharedTile<WeightScale> weight_scale_tile;
        global_tensor<__fp8_e4m3, RowMajor<8, K>> input_view(input + k);
        global_tensor<__fp8_e4m3, RowMajor<64, K>> weight_view(weights + k);
        global_tensor<__fp8_e8m0, RowMajor<8, K / 32>> input_scale_view(input_scales + k / 32);
        global_tensor<__fp8_e8m0, RowMajor<64, K / 32>> weight_scale_view(weight_scales + k / 32);
        TLOAD<1>(input_tile, input_view);
        TLOAD<1>(weight_tile, weight_view);
        TLOAD<1>(input_scale_tile, input_scale_view);
        TLOAD<1>(weight_scale_tile, weight_scale_view);

        if constexpr (K == 128) {
            TMATMUL_MX<3>(result, input_tile, input_scale_tile, weight_tile, weight_scale_tile, options);
        } else if (k == 0) {
            TMATMUL_MX<3>(accumulator, input_tile, input_scale_tile, weight_tile, weight_scale_tile, options.raw_acc());
        } else if (k + 128 == K) {
            TMATMUL_MX_ACC<3>(
                result, accumulator, input_tile, input_scale_tile, weight_tile, weight_scale_tile, options.acc_hint()
            );
        } else {
            Accumulator next;
            TMATMUL_MX_ACC<3>(
                next, accumulator, input_tile, input_scale_tile, weight_tile, weight_scale_tile,
                options.raw_acc().acc_hint()
            );
            accumulator = next;
        }
    }

    if constexpr (Fused) {
        if (get_thread_idx() == 0) store_q_rope<true>(result, out, offsets);
    } else {
        rope_q_tile(result, out, sine, cosine, offsets, channel);
    }
}

}  // namespace dsv41_q_path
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
}  // namespace dsv41_q_path

namespace dsv41_frontend {
inline uint32_t decode_bytes(uint32_t code) {
    if (code == 0u) return 64u;
    if (code == 1u) return 128u;
    if (code == 2u) return 256u;
    if (code == 3u) return 512u;
    __builtin_trap();
}

inline uint8_t *address(int64_t argument) {
    const auto &t = *reinterpret_cast<const Tensor *>(argument);
    return reinterpret_cast<uint8_t *>(t.buffer.addr) + t.start_offset * get_element_size(t.dtype);
}

template <int Width>
inline void
project(const Projection &p, uint8_t *base, uint8_t *codes, uint8_t *scales, const uint8_t *ctl, uint8_t *model) {
    dsv41_q_path::project_qb_rope<Width>(
        base, reinterpret_cast<__fp8_e4m3 *>(codes), reinterpret_cast<__fp8_e4m3 *>(model + p.weight),
        reinterpret_cast<__fp8_e8m0 *>(scales), reinterpret_cast<__fp8_e8m0 *>(model + p.scales),
        reinterpret_cast<const float *>(ctl + p.sine), reinterpret_cast<const float *>(ctl + p.cosine), p.output,
        p.channel
    );
}
}  // namespace dsv41_frontend

extern "C" void frontend_entry4threads(int64_t *args) {
    using namespace dsv41_frontend;
    using dsv41::indexer_exchange::joined_input;
    operator_linx::invoke(args, [&] {
        const uint64_t tag = static_cast<uint64_t>(args[QTensorSlots]);
        const unsigned mode = static_cast<unsigned>(tag & 0xffu);
        if (mode == 4u) {
            if (get_pe_id() == 0) {
                const uint32_t local_core = static_cast<uint32_t>((tag >> 8) & 0xffu);
                const uint32_t count = static_cast<uint32_t>((tag >> 16) & 0xffu);
                for (uint32_t i = 0; i < count; ++i) {
                    const uint32_t p = i / 2u;
                    const uint64_t lo = static_cast<uint64_t>(args[QTensorSlots + 1 + 3 * p + (i % 2u)]);
                    const uint64_t hi =
                        (static_cast<uint64_t>(args[QTensorSlots + 1 + 3 * p + 2u]) >> (32u * (i % 2u))) &
                        0xffffffffull;
                    const uint32_t src_off = static_cast<uint32_t>(lo & 0xfffffffu);
                    const uint32_t dst_off = static_cast<uint32_t>((lo >> 28) & 0xfffffffu);
                    const uint32_t dst_core = static_cast<uint32_t>(lo >> 56);
                    const uint32_t notify_off = static_cast<uint32_t>(hi & 0xfffffffu);
                    const uint32_t bytes = decode_bytes(static_cast<uint32_t>((hi >> 28) & 0x3u));
                    wse::CollectiveGroup<2> pair{0u, {{{local_core}, {dst_core}}}};
                    wse::AllToAllVSend send{1u, src_off, dst_off, bytes, notify_off};
                    wse::alltoallv(args, pair, &send, 1u, {});
                }
            }
            pipe_sync();
            return;
        }
        auto *base = address(args[0]);
#ifdef DSV41_C2_FUSED_Q
        constexpr bool direct = false;
#else
        const bool direct = tag & 256;
#endif
        if (tag == 513u) {
            base -= args[QTensorSlots + 1];
            auto *model = address(args[4]) - args[QTensorSlots + 2];
            const auto *ctl = joined_input(args, 3, args[QTensorSlots + 3]);
            auto *tasks = reinterpret_cast<const Projection *>(ctl);
            for (unsigned i = 0; i < tasks[0].count; ++i) {
                auto &p = tasks[i];
                if (p.width == 128) project<128>(p, base, address(args[1]), address(args[2]), ctl, model);
                else project<1280>(p, base, address(args[1]), address(args[2]), ctl, model);
            }
        } else if (mode == 2) {
            base -= args[QTensorSlots + 1];
            auto *row = address(args[1]) - args[QTensorSlots + 2];
            auto *tasks = reinterpret_cast<const Post *>(joined_input(args, 2, args[QTensorSlots + 3]));
            for (unsigned i = 0; i < tasks[0].count; ++i) {
                auto &p = tasks[i];
                auto *rope = reinterpret_cast<__bf16 *>(row + p.rope);
                auto *matrix = reinterpret_cast<__bf16 *>(address(args[3]));
                float factor = *reinterpret_cast<float *>(address(args[4]));
                if (p.profile == 0)
                    dsv41_q_path::hadamard_quant_q<true>(base + p.record, rope, matrix, p.heads, factor);
                else dsv41_q_path::hadamard_quant_q<false>(base + p.record, rope, matrix, p.heads, factor);
            }
        } else if (mode == 1u) {
            const auto *control = joined_input(args, 0, args[QTensorSlots + 1]);
            const auto &p = *reinterpret_cast<const QbOffsets *>(control);
            if (direct) {
                bool odd = p.channel % 128;
                auto *codes = address(args[1]);
                auto *panel = address(args[odd ? 2 : 3]);
                dsv41_q_path::project_qb_rope<1280>(
                    base, reinterpret_cast<__fp8_e4m3 *>(codes), reinterpret_cast<__fp8_e4m3 *>(panel),
                    reinterpret_cast<__fp8_e8m0 *>(odd ? codes + 10240 : address(args[2])),
                    reinterpret_cast<__fp8_e8m0 *>(odd ? panel + 81920 : address(args[4])),
                    odd ? reinterpret_cast<float *>(address(args[3])) : nullptr,
                    odd ? reinterpret_cast<float *>(address(args[4])) : nullptr, p.output, p.channel
                );
            } else
                dsv41_q_path::project_qb_rope<1280, true>(
                    base, reinterpret_cast<__fp8_e4m3 *>(address(args[1])),
                    reinterpret_cast<__fp8_e4m3 *>(address(args[3])), reinterpret_cast<__fp8_e8m0 *>(address(args[2])),
                    reinterpret_cast<__fp8_e8m0 *>(address(args[4])), nullptr, nullptr, p.output, p.channel
                );
        } else if (mode == 3u) {
            base = const_cast<uint8_t *>(joined_input(args, 0, args[QTensorSlots + 2]));
            if (get_pe_id() == 0) {
                const uint8_t *comm = address(args[direct && tag != 771u ? 2 : 3]);
                const auto &hdr = *reinterpret_cast<const PostPlanHeader *>(comm);
                const auto *plan = joined_input(args, direct ? (tag == 771u ? 4 : 3) : 5, args[QTensorSlots + 1]);
                const auto *hops = reinterpret_cast<const PairRecv *>(plan);
                const auto *spairs = reinterpret_cast<const PairSend *>(hops + hdr.hop_recv_count);
                uint32_t total_sends = 0;
                for (uint32_t i = 0; i < hdr.send_pair_count; ++i)
                    total_sends += spairs[i].send_count;
                const auto *sends = reinterpret_cast<const wse::AllToAllVSend *>(spairs + hdr.send_pair_count);
                const auto *rpairs = reinterpret_cast<const PairRecv *>(sends + total_sends);
                const auto *copies = reinterpret_cast<const SelfCopy *>(rpairs + hdr.recv_pair_count);
                const uint64_t local_base = reinterpret_cast<uint64_t>(base) - hdr.payload_sram_off;
                for (uint32_t i = 0; i < hdr.hop_recv_count; ++i)
                    wse::alltoallv(args, hops[i].pair, nullptr, 0, {hops[i].notify_offset, hops[i].bytes});
                for (uint32_t i = 0; i < hdr.self_copy_count; ++i)
                    wse::detail::tile_copy(
                        local_base + copies[i].dst_offset, local_base + copies[i].src_offset, copies[i].bytes
                    );
                for (uint32_t i = 0; i < hdr.send_pair_count; ++i)
                    wse::alltoallv(args, spairs[i].pair, sends + spairs[i].first_send, spairs[i].send_count, {});
                for (uint32_t i = 0; i < hdr.recv_pair_count; ++i)
                    wse::alltoallv(args, rpairs[i].pair, nullptr, 0, {rpairs[i].notify_offset, rpairs[i].bytes});
            }
            pipe_sync();
            wse::init_block_group(args).sync();
            if (tag == 771u) {
                auto *rope = reinterpret_cast<__bf16 *>(base);
                dsv41_q_path::hadamard_quant_q<true>(
                    address(args[1]), rope, reinterpret_cast<__bf16 *>(address(args[2])), 32, 0x1.6a09e6p-4f
                );
            } else if (direct) {
                dsv41_q_path::quantize_roped_q(address(args[1]), reinterpret_cast<__bf16 *>(base), 32);
            } else {
                auto *sine = reinterpret_cast<float *>(address(args[2]));
                dsv41_q_path::quantize_fused_q(
                    address(args[1]), reinterpret_cast<float *>(base), 32, sine,
                    reinterpret_cast<float *>(address(args[4]))
                );
            }
        } else __builtin_trap();
        pipe_sync();
    });
}
extern "C" void kernel_entry(int64_t *args) { frontend_entry4threads(args); }
