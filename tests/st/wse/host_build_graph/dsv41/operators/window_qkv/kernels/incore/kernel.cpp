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
#include <wse/group.h>
#include <wse/pipe_sync.h>

#include "../../../common/allreduce.h"
#include "layout.h"
#include "tensor.h"

namespace {
using namespace pto;
using namespace window_qkv;
using E8 = __fp8_e8m0;
using F8 = __fp8_e4m3;
using BF = __bf16;

constexpr unsigned TokenRows = 8;
constexpr unsigned HeadCols = 512;
constexpr unsigned TileCols = 32;
constexpr unsigned PanelK = 128;
constexpr unsigned RotaryCols = 64;
constexpr unsigned PairsPerTile = TileCols / 2;
constexpr unsigned ColsPerPe = HeadCols / 4;
static_assert(ColsPerPe % TileCols == 0);
static_assert(RotaryCols % TileCols == 0 && RotaryCols <= ColsPerPe);

template <class T, int R, int C, int Pitch = C>
using Global = global_tensor<T, RowMajor<R, C, Pitch>>;
using RoundedProjection = CubeAccumulatorM32<BF, 32, TileCols, TokenRows, TileCols>;
using Acc = CubeAccumulatorM32<float, 32, TileCols, TokenRows, TileCols>;

// PE3 rotates each BF16 tail tile before its first store to SRAM.
__attribute__((always_inline)) inline void rope_q(
    const float *rotation, uint16_t *query, unsigned column, RoundedProjection &rounded) {
    using PairWords = VecTileM32<uint32_t, 32, PairsPerTile, TokenRows, PairsPerTile>;
    using Fp32Pairs = VecTileM32<float, 32, PairsPerTile, TokenRows, PairsPerTile>;
    using Bf16Pairs = VecTileM32<BF, 32, PairsPerTile, TokenRows, PairsPerTile>;
    using Indices = CubeTileM32<uint32_t, 32, PairsPerTile, TokenRows, PairsPerTile>;
    Indices offsets;
    static constexpr struct RopeOffsets {
        uint32_t bytes[TokenRows][PairsPerTile]{};
        constexpr RopeOffsets() {
            for (unsigned row = 0; row < TokenRows; ++row)
                for (unsigned pair = 0; pair < PairsPerTile; ++pair)
                    bytes[row][pair] = (row * RotaryCols + 2 * pair) * sizeof(float);
        }
    } table;
    TLOAD(offsets, Global<const uint32_t, TokenRows, PairsPerTile>(table.bytes[0]));

    const unsigned first = column - (HeadCols - RotaryCols);
    const float *coeff = rotation + first;
    Global<const float, TokenRows, RotaryCols> cos_mem(coeff), sin_mem(coeff + 1);
    Fp32Pairs cosine, sine;
    MGATHER(cosine, cos_mem, offsets);
    MGATHER(sine, sin_mem, offsets);

    // A word holds two adjacent BF16 codes. Expand each to its FP32 bit pattern.
    auto packed = reinterpret_tile<uint16_t>(rounded);
    PairWords even_bits, odd_bits, even_fp32, odd_fp32;
    TUNPACK(even_bits, packed, 0x0200);
    TUNPACK(odd_bits, packed, 0x0202);
    TSHLS(even_fp32, even_bits, 16);
    TSHLS(odd_fp32, odd_bits, 16);
    auto x = reinterpret_tile<float>(even_fp32);
    auto y = reinterpret_tile<float>(odd_fp32);

    Fp32Pairs direct, cross, even, odd;
    TMUL(direct, x, cosine);
    TMUL(cross, y, sine);
    TSUB(even, direct, cross);
    TMUL(cross, x, sine);
    TMUL(direct, y, cosine);
    TADD(odd, cross, direct);

    // Round both components and interleave their BF16 codes for the output store.
    Bf16Pairs even_bf16, odd_bf16;
    TCVT<LINX_RNE>(even_bf16, even);
    TCVT<LINX_RNE>(odd_bf16, odd);
    TCVT(even, even_bf16);
    TCVT(odd, odd_bf16);
    auto even_words = reinterpret_tile<uint32_t>(even);
    auto odd_words = reinterpret_tile<uint32_t>(odd);
    TUNPACK(even_bits, even_words, 0x0202);
    TUNPACK(odd_bits, odd_words, 0x0202);
    VecTileM32<uint16_t, 32, TileCols, TokenRows, TileCols> interleaved;
    TPACK(interleaved, even_bits, odd_bits, 0x0202);
    Global<uint16_t, TokenRows, TileCols, HeadCols> output(query + column);
    TSTORE(output, interleaved);
}

using Activation = CubeTileM32<F8, 32, PanelK, TokenRows, PanelK>;
using ActivationScale = Tile<Location::Scaling, E8, 32, 4, BLayout::CubeM32, TokenRows, 4>;
using WeightScale = Tile<Location::Scaling, E8, TileCols, 4, BLayout::CubeM32>;

template <unsigned K>
void load_activation(const F8 *codes, const E8 *scales, unsigned k, Activation &input, ActivationScale &input_scale) {
    TLOAD(input, Global<const F8, TokenRows, PanelK, K>(codes + k));
    TLOAD(input_scale, Global<const E8, TokenRows, 4, K / 32>(scales + k / 32));
}

template <unsigned K>
void project_column(
    const F8 *weights, const E8 *scales, unsigned k, unsigned column,
    Activation &input, ActivationScale &input_scale, Acc &output
) {
    CubeTileN8<F8, PanelK, TileCols> weight;
    WeightScale weight_scale;
    TLOAD(weight, Global<const F8, PanelK, TileCols, HeadCols>(weights + k * HeadCols + column));
    TLOAD(weight_scale, Global<const E8, TileCols, 4, K / 32>(scales + column * (K / 32) + k / 32));
    TMATMUL_MX(output, input, input_scale, weight, weight_scale);
}

void store_query(uint16_t *query, const float *rotation, unsigned column, Acc &result) {
    RoundedProjection rounded;
    TCVT<LINX_RNE>(rounded, result);
    if (column >= HeadCols - RotaryCols) {
        rope_q(rotation, query, column, rounded);
    } else {
        Global<BF, TokenRows, TileCols, HeadCols> output(reinterpret_cast<BF *>(query) + column);
        TSTORE(output, rounded);
    }
}

// Share each activation panel across this PE's four output accumulators.
template <unsigned Panel, unsigned TilesPerPe>
void project_query_panels(
    const F8 *codes, const E8 *scales, const F8 *weights, const E8 *weight_scales,
    const float *rotation, uint16_t *query, unsigned first, Acc (&accumulators)[2][TilesPerPe]
) {
    constexpr unsigned K = 1280;
    constexpr unsigned Next = Panel % 2;
    constexpr unsigned k = Panel * PanelK;
    Activation input;
    ActivationScale input_scale;
    load_activation<K>(codes, scales, k, input, input_scale);
    for (unsigned tile = 0; tile < TilesPerPe; ++tile) {
        const unsigned column = first + tile * TileCols;
        if constexpr (Panel == 0) {
            project_column<K>(weights, weight_scales, k, column, input, input_scale, accumulators[Next][tile]);
        } else {
            Acc panel;
            project_column<K>(weights, weight_scales, k, column, input, input_scale, panel);
            TADD(accumulators[Next][tile], panel, accumulators[1 - Next][tile]);
        }
    }
    if constexpr (k + PanelK < K) {
        project_query_panels<Panel + 1>(codes, scales, weights, weight_scales, rotation, query, first, accumulators);
    } else {
        for (unsigned tile = 0; tile < TilesPerPe; ++tile)
            store_query(query, rotation, first + tile * TileCols, accumulators[Next][tile]);
    }
}

void project_query(
    const F8 *codes, const E8 *scales, const F8 *weights, const E8 *weight_scales,
    const float *rotation, uint16_t *query, unsigned pe
) {
    Acc accumulators[2][ColsPerPe / TileCols];
    project_query_panels<0>(codes, scales, weights, weight_scales, rotation, query, pe * ColsPerPe, accumulators);
}

void project_kv(
    const F8 *codes, const E8 *scales, const F8 *weights, const E8 *weight_scales, float *partial, unsigned pe
) {
    Activation input;
    ActivationScale input_scale;
    load_activation<PanelK>(codes, scales, 0, input, input_scale);
    const unsigned first = pe * ColsPerPe;
    for (unsigned column = first; column < first + ColsPerPe; column += TileCols) {
        Acc result;
        project_column<PanelK>(weights, weight_scales, 0, column, input, input_scale, result);
        Global<float, TokenRows, TileCols, HeadCols> output(partial + column);
        TSTORE(output, result);
    }
}

using KvInput = VecTileM32<BF, 32, TileCols, 2 * (PanelK / TileCols), TileCols>;

__attribute__((noinline)) void quantize_kv(const BF *norm, F8 *output_codes, uint8_t *output_scales, unsigned pe) {
    constexpr unsigned ShardK = PanelK / 2;
    constexpr unsigned GroupsPerPe = 2 * (PanelK / TileCols);

    // Read two token rows from each of two local K64 shards.
    // A Tile row is one K32 group, ordered by token, shard, then K32 within the shard.
    using Indices = CubeTileM32<uint32_t, 32, TileCols, GroupsPerPe, TileCols>;
    static constexpr struct QuantOffsets {
        uint32_t bytes[GroupsPerPe][TileCols]{};
        constexpr QuantOffsets() {
            for (unsigned row = 0; row < GroupsPerPe; ++row)
                for (unsigned col = 0; col < TileCols; ++col)
                    bytes[row][col] = ((row / 4 + (row / 2 % 2) * TokenRows) * ShardK +
                                       (row % 2) * TileCols + col) * sizeof(BF);
        }
    } table;
    Indices offsets;
    TLOAD(offsets, Global<const uint32_t, GroupsPerPe, TileCols>(table.bytes[0]));

    const auto *first = norm + (2 * pe) * ShardK;
    Global<const BF, 2 * TokenRows, ShardK> source(first);
    KvInput input;
    MGATHER(input, source, offsets);

    // Reuse the loaded BF16 values for exponent reduction and scaling.
    // Each M32 row is one group.
    VecTileM32<uint16_t, 32, TileCols, GroupsPerPe, 1> peaks;
    auto bits = reinterpret_tile<uint16_t>(input);
    VecTileM32<uint16_t, 32, TileCols, GroupsPerPe, TileCols> exponents;
    TANDS(exponents, bits, uint16_t{0x7f80});
    TROWMAX(peaks, exponents);

    using ScaleColumn = VecTileM32<uint32_t, 32, 1, GroupsPerPe, 1>;
    ScaleColumn peak_bits, peak_exponent, biased_scale, scale, scale_field;
    PredicateTile<ScaleColumn> nonzero, finite;
    TCVT(peak_bits, peaks);
    TSHRS(peak_exponent, peak_bits, 7);
    TMAXS(biased_scale, peak_exponent, uint32_t{8});
    TSUBS(scale, biased_scale, uint32_t{8});
    TCMPS<CmpMode::NE>(nonzero, scale, uint32_t{0});
    TCMPS<CmpMode::NE>(finite, peak_exponent, uint32_t{255});

    ScaleColumn reciprocal_base, reciprocal_exponent, reciprocal_bits, nonzero_bits, finite_bits;
    TEXPANDS(reciprocal_base, uint32_t{254});
    TSUB(reciprocal_exponent, reciprocal_base, scale);
    TSHLS(reciprocal_bits, reciprocal_exponent, 23);
    TSELS(nonzero_bits, nonzero, uint32_t{0}, reciprocal_bits);
    TSELS(finite_bits, finite, uint32_t{0x7fc00000}, nonzero_bits);
    auto factors = reinterpret_tile<float>(finite_bits);

    VecTileM32<uint8_t, 32, 4, GroupsPerPe, 1> scale_bytes;
    TSELS(scale_field, finite, uint32_t{255}, scale);
    TCVT(scale_bytes, scale_field);
    Global<uint8_t, GroupsPerPe, 1> scale_output(output_scales + pe * GroupsPerPe);
    TSTORE(scale_output, scale_bytes);

    VecTileM32<float, 32, TileCols, GroupsPerPe, TileCols> values, scaled, lower, clipped;
    VecTileM32<F8, 32, TileCols, GroupsPerPe, TileCols> codes;
    TCVT(values, input);
    TROWEXPANDMUL(scaled, values, factors);
    TMAXS(lower, scaled, -448.f);
    TMINS(clipped, lower, 448.f);
    TCVT<LINX_RNE>(codes, clipped);
    Global<F8, GroupsPerPe, TileCols> output(output_codes + pe * GroupsPerPe * TileCols);
    TSTORE(output, codes);
}

template <class T>
T *tensor_data(int64_t arg) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<T *>(tensor.buffer.addr) + tensor.start_offset;
}

template <class T>
T *at(uint8_t *arena, unsigned offset) {
    return reinterpret_cast<T *>(arena + offset);
}
}  // namespace

#if defined(WINDOW_QKV_QUERY)
extern "C" void kernel_entry(int64_t *args) {
    auto *arena = tensor_data<uint8_t>(args[0]);
    project_query(at<F8>(arena, Qr), at<E8>(arena, Qs), at<F8>(arena, Wq), at<E8>(arena, Sq),
                  at<float>(arena, Rotation), at<uint16_t>(arena, Query), get_pe_id());
}
#elif defined(WINDOW_QKV_PROJECT_KV)
extern "C" void kernel_entry(int64_t *args) {
    auto *arena = tensor_data<uint8_t>(args[0]);
    auto *gm = tensor_data<float>(args[1]);
    const auto rank = static_cast<unsigned>(args[2]);
    const unsigned pe = get_pe_id();
    const auto block = wse::init_block_group(args);
    auto *codes = at<F8>(arena, X);
    auto *scales = at<uint8_t>(arena, Xs);
    auto *partial = at<float>(arena, Partial);
    quantize_kv(at<BF>(arena, Norm), codes, scales, pe);
    pipe_sync();
    block.sync();
    project_kv(codes, reinterpret_cast<const E8 *>(scales), at<F8>(arena, Wkv), at<E8>(arena, Skv), partial, pe);
    pipe_sync();
    block.sync();
    const unsigned offset = pe * KvElementsPerPe;
    allreduce::publish<KvElementsPerPe>(gm + rank * KvElements + offset, partial + offset);
    pipe_sync();
}
#elif defined(WINDOW_QKV_SUM)
extern "C" void kernel_entry(int64_t *args) {
    const auto *partials = tensor_data<float>(args[0]);
    auto *result = tensor_data<float>(args[1]);
    const unsigned chunk = static_cast<unsigned>(args[2]);
    const unsigned offset = get_pe_id() * KvElementsPerPe + chunk * SumChunk;
    allreduce::sum_chunk<SumChunk, KvElements, KvOwners>(result + offset, partials + offset);
    pipe_sync();
}
#elif defined(WINDOW_QKV_GATHER)
extern "C" void kernel_entry(int64_t *args) {
    auto *arena = tensor_data<uint8_t>(args[0]);
    const auto *result = tensor_data<float>(args[1]);
    const unsigned offset = get_pe_id() * KvElementsPerPe;
    allreduce::replicate<KvElementsPerPe>(args, at<float>(arena, Partial) + offset, result + offset);
}
#endif
