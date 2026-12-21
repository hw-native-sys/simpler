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
#include <utility>
#include <wse/group.h>
#include "tensor.h"
#include "intrinsic.h"
#include "../../../../common/peer.h"
#include "../../../../common/indices.h"
#include "../orchestration/layout.h"

#include "../../../../common/allreduce/inplace.h"

#include "../../../../common/mx_tile.h"

namespace {

using namespace pto;
using dsv41::Acc;
using dsv41::E8;
using dsv41::F8;
using BF = __bf16;

constexpr unsigned TokenRows = 8;
constexpr unsigned HeadCols = 512;
constexpr unsigned TileCols = 32;
constexpr unsigned PanelK = 128;
constexpr unsigned KvBlocks = 40;
constexpr unsigned RotaryCols = 64;
constexpr unsigned PairsPerTile = TileCols / 2;
constexpr unsigned ColsPerPe = HeadCols / 4;
static_assert(ColsPerPe % TileCols == 0);
static_assert(RotaryCols % TileCols == 0 && RotaryCols <= ColsPerPe);

template <class T, int R, int C>
using Global = global_tensor<T, RowMajor<R, C>>;
using RoundedProjection = CubeAccumulatorM32<BF, TokenRows, TileCols>;

struct MxProjectionArgs {
    F8 *codes;
    E8 *scales;
    F8 *weight;
    E8 *weight_scale;
};
struct QProjectionArgs {
    MxProjectionArgs mx;
    float *rotation;
    BF *query;
};
struct KvProjectionArgs {
    BF *norm;
    MxProjectionArgs mx;
    float *partial;
};
// PE3 rotates each BF16 tail tile before its first store to SRAM.
__attribute__((always_inline)) inline void
rope_q(const QProjectionArgs &a, unsigned column, RoundedProjection &rounded) {
    using PairWords = VecTileM32<uint32_t, TokenRows, PairsPerTile>;
    using Fp32Pairs = VecTileM32<float, TokenRows, PairsPerTile>;
    using Bf16Pairs = VecTileM32<BF, TokenRows, PairsPerTile>;
    using Indices = CubeTileM32<uint32_t, TokenRows, PairsPerTile>;

    // Each pair holds two floats. MGATHER addresses are byte offsets.
    Indices rows, pairs, row_offsets, pair_offsets, offsets;
    dsv41::indices::row_indices(rows);
    TCI(pairs, uint32_t{0});
    TMULS(row_offsets, rows, RotaryCols * sizeof(float));
    TMULS(pair_offsets, pairs, 2 * sizeof(float));
    TADD(offsets, row_offsets, pair_offsets);

    const unsigned first = column - (HeadCols - RotaryCols);
    const float *coeff = a.rotation + first;
    Global<float, TokenRows, RotaryCols> cos_mem(coeff), sin_mem(coeff + 1);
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
    VecTileM32<uint16_t, TokenRows, TileCols> interleaved;
    TPACK(interleaved, even_bits, odd_bits, 0x0202);
    Global<uint16_t, TokenRows, HeadCols> output(reinterpret_cast<uint16_t *>(a.query) + column);
    TSTORE(output, interleaved);
}

using Activation = CubeTileM32<F8, TokenRows, PanelK>;
using ActivationScale = CubeTileM32<E8, TokenRows, PanelK / 32>;

template <unsigned K, unsigned Panel>
__attribute__((always_inline)) inline void
load_activation(const MxProjectionArgs &mx, Activation &input, ActivationScale &input_scale) {
    constexpr unsigned k = Panel * PanelK;
    Global<F8, TokenRows, K> x(mx.codes + k);
    Global<E8, TokenRows, K / 32> xs(mx.scales + k / 32);
    TLOAD(input, x);
    TLOAD(input_scale, xs);
}

template <unsigned K, unsigned Panel, bool Accumulate = true>
__attribute__((always_inline)) inline void project_column(
    const MxProjectionArgs &mx, unsigned column, Activation &input, ActivationScale &input_scale, Acc &output
) {
    constexpr unsigned k = Panel * PanelK;
    CubeTileN8<F8, PanelK, TileCols> weight;
    CubeTileM32<E8, TileCols, PanelK / 32> weight_scale;
    Global<F8, PanelK, HeadCols> w(mx.weight + k * HeadCols + column);
    Global<E8, TileCols, K / 32> ws(mx.weight_scale + column * (K / 32) + k / 32);
    TLOAD(weight, w);
    TLOAD(weight_scale, ws);

    if constexpr (Panel == 0 || !Accumulate) {
        TMATMUL_MX(output, input, input_scale, weight, weight_scale);
    } else {
        Acc previous = output;
        TMATMUL_MX(output, input, input_scale, weight, weight_scale);
        TADD(output, output, previous);
    }
}

__attribute__((always_inline)) inline void store_query(const QProjectionArgs &a, unsigned column, Acc &result) {
    RoundedProjection rounded;
    TCVT<LINX_RNE>(rounded, result);
    if (column >= HeadCols - RotaryCols) {
        rope_q(a, column, rounded);
    } else {
        Global<BF, TokenRows, HeadCols> output(a.query + column);
        TSTORE(output, rounded);
    }
}

struct QueryAccumulator {
    Acc sum;
    Acc correction;
};

template <unsigned K, unsigned Panel>
__attribute__((always_inline)) inline void accumulate_query_panel(
    const MxProjectionArgs &mx, unsigned column, Activation &input, ActivationScale &input_scale,
    QueryAccumulator &output
) {
    if constexpr (Panel == 0) {
        project_column<K, Panel>(mx, column, input, input_scale, output.sum);
        TEXPANDS(output.correction, 0.0f);
    } else {
        // TwoSum recovers the low bits discarded at each K128 panel boundary.
        Acc panel, sum, panel_hi, sum_hi, sum_lo, panel_lo, error;
        project_column<K, Panel, false>(mx, column, input, input_scale, panel);
        TADD(sum, output.sum, panel);
        TSUB(panel_hi, sum, output.sum);
        TSUB(sum_hi, sum, panel_hi);
        TSUB(sum_lo, output.sum, sum_hi);
        TSUB(panel_lo, panel, panel_hi);
        TADD(error, sum_lo, panel_lo);
        TADD(output.correction, output.correction, error);
        if constexpr ((Panel + 1) * PanelK < K) {
            // The next TwoSum starts with the rounded high part.
            output.sum = sum;
        } else {
            TADD(output.sum, sum, output.correction);
        }
    }
}

__attribute__((always_inline)) inline Acc &query_sum(QueryAccumulator &output) { return output.sum; }

template <unsigned K, unsigned Panel>
__attribute__((always_inline)) inline void accumulate_query_panel(
    const MxProjectionArgs &mx, unsigned column, Activation &input, ActivationScale &input_scale, Acc &output
) {
    project_column<K, Panel>(mx, column, input, input_scale, output);
}

__attribute__((always_inline)) inline Acc &query_sum(Acc &output) { return output; }

// Share each activation panel across this PE's output accumulators.
template <unsigned Panel, unsigned... Columns, class... Accumulators>
__attribute__((always_inline)) inline void project_query_panels(
    const QProjectionArgs &a, unsigned first, std::integer_sequence<unsigned, Columns...> columns,
    Accumulators &...accumulators
) {
    constexpr unsigned K = 1280;
    Activation input;
    ActivationScale input_scale;
    load_activation<K, Panel>(a.mx, input, input_scale);
    (accumulate_query_panel<K, Panel>(a.mx, first + Columns * TileCols, input, input_scale, accumulators), ...);
    if constexpr ((Panel + 1) * PanelK < K) {
        project_query_panels<Panel + 1>(a, first, columns, accumulators...);
    } else {
        (store_query(a, first + Columns * TileCols, query_sum(accumulators)), ...);
    }
}

template <class Accumulator>
__attribute__((noinline)) void project_query(unsigned pe, const QProjectionArgs &a) {
    static_assert(ColsPerPe == 4 * TileCols);
    Accumulator a0, a1, a2, a3;
    project_query_panels<0>(a, pe * ColsPerPe, std::integer_sequence<unsigned, 0, 1, 2, 3>{}, a0, a1, a2, a3);
}

__attribute__((noinline)) void project_kv(unsigned pe, const KvProjectionArgs &a) {
    Activation input;
    ActivationScale input_scale;
    load_activation<PanelK, 0>(a.mx, input, input_scale);
    const unsigned first = pe * ColsPerPe;
    for (unsigned column = first; column < first + ColsPerPe; column += TileCols) {
        Acc result;
        project_column<PanelK, 0>(a.mx, column, input, input_scale, result);
        Global<float, TokenRows, HeadCols> output(a.partial + column);
        TSTORE(output, result);
    }
}
}  // namespace

using KvInput = VecTileM32<BF, 32, TileCols, 2 * (PanelK / TileCols), TileCols>;

__attribute__((noinline)) static void quantize_kv(unsigned pe, const KvProjectionArgs &a) {
    constexpr unsigned ShardK = PanelK / 2;
    constexpr unsigned GroupsPerPe = KvInput::ValidRow;

    // Read two token rows from each of two local K64 shards.
    // A Tile row is one K32 group, ordered by token, shard, then K32 within the shard.
    using Indices = CubeTileM32<uint32_t, GroupsPerPe, TileCols>;
    Indices rows, tokens, shards, groups, columns, offsets;
    dsv41::indices::row_indices(rows);
    TSHRS(tokens, rows, 2);
    TSHRS(shards, rows, 1);
    TANDS(shards, shards, uint32_t{1});
    TANDS(groups, rows, uint32_t{1});
    TMULS(tokens, tokens, uint32_t{ShardK * sizeof(BF)});
    TMULS(shards, shards, uint32_t{TokenRows * ShardK * sizeof(BF)});
    TMULS(groups, groups, uint32_t{TileCols * sizeof(BF)});
    TCI(columns, uint32_t{0});
    TMULS(columns, columns, uint32_t{sizeof(BF)});
    TADD(offsets, tokens, shards);
    TADD(offsets, offsets, groups);
    TADD(offsets, offsets, columns);

    const auto *first = a.norm + (2 * pe) * ShardK;
    Global<BF, 2 * TokenRows, ShardK> source(first);
    KvInput input;
    MGATHER(input, source, offsets);

    // Reuse the loaded BF16 values for exponent reduction and scaling.
    // Each M32 row is one group.
    VecTileM32<uint16_t, 32, TileCols, GroupsPerPe, 1> peaks;
    auto bits = reinterpret_tile<uint16_t>(input);
    VecTileM32<uint16_t, 32, TileCols, GroupsPerPe, TileCols> exponents;
    TANDS(exponents, bits, uint16_t{0x7f80});
    TROWMAX(peaks, exponents);

    using ScaleWord = VecTileM32<uint32_t, 32, 1, GroupsPerPe, 1>;
    ScaleWord peak_exponent, scale, reciprocal_bits;
    TCVT(peak_exponent, peaks);
    TSHRS(peak_exponent, peak_exponent, 7);
    TMAXS(scale, peak_exponent, uint32_t{8});
    TSUBS(scale, scale, uint32_t{8});
    PredicateTile<ScaleWord> nonzero_mask, finite_mask;
    TCMPS<CmpMode::NE>(nonzero_mask, scale, uint32_t{0});
    TCMPS<CmpMode::NE>(finite_mask, peak_exponent, uint32_t{255});

    TEXPANDS(reciprocal_bits, uint32_t{254});
    TSUB(reciprocal_bits, reciprocal_bits, scale);
    TSHLS(reciprocal_bits, reciprocal_bits, 23);
    TSELS(reciprocal_bits, nonzero_mask, uint32_t{0}, reciprocal_bits);
    TSELS(reciprocal_bits, finite_mask, uint32_t{0x7fc00000}, reciprocal_bits);

    VecTileM32<uint8_t, 32, 4, GroupsPerPe, 1> scale_bytes;
    TSELS(scale, finite_mask, uint32_t{255}, scale);
    TCVT(scale_bytes, scale);
    Global<uint8_t, GroupsPerPe, 1> scale_output(reinterpret_cast<uint8_t *>(a.mx.scales) + pe * GroupsPerPe);
    TSTORE(scale_output, scale_bytes);

    VecTileM32<float, 32, TileCols, GroupsPerPe, TileCols> values, scaled, lower, clipped;
    VecTileM32<F8, 32, TileCols, GroupsPerPe, TileCols> codes;
    TCVT(values, input);
    auto factors = reinterpret_tile<float>(reciprocal_bits);
    TROWEXPANDMUL(scaled, values, factors);
    TMAXS(lower, scaled, -448.f);
    TMINS(clipped, lower, 448.f);
    TCVT(codes, clipped);
    Global<F8, GroupsPerPe, TileCols> output(a.mx.codes + pe * GroupsPerPe * TileCols);
    TSTORE(output, codes);
}

namespace {
uint8_t *bytes(int64_t value) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(value);
    return reinterpret_cast<uint8_t *>(tensor.buffer.addr) + tensor.start_offset;
}

template <unsigned N>
uint8_t *load_fields(int64_t *args, const uint64_t (&offsets)[N]) {
    auto *local = bytes(args[N]);
    for (unsigned field = 0; field < N; ++field) {
        const auto &source = *reinterpret_cast<const Tensor *>(args[field]);
        auto *target = local + offsets[field];
        // MLA delivers the activations directly into their final local rows.
        if (source.is_contiguous && source.buffer.addr + source.start_offset * get_element_size(source.dtype) ==
                                        reinterpret_cast<uint64_t>(target))
            continue;
        peer::copy_tensor(source, target, get_pe_id(args));
    }
    pipe_sync();
    wse::init_block_group(args).sync();
    return local;
}

template <bool Compensated>
void project_window_q(int64_t *args) {
    constexpr uint64_t offsets[] = {layout::QR_INPUT, layout::QR_SCALES, layout::WQ, layout::SQ, layout::ROTATION};
    auto *local = load_fields(args, offsets);
    QProjectionArgs a{
        {reinterpret_cast<F8 *>(local + layout::QR_INPUT), reinterpret_cast<E8 *>(local + layout::QR_SCALES),
         reinterpret_cast<F8 *>(local + layout::WQ), reinterpret_cast<E8 *>(local + layout::SQ)},
        reinterpret_cast<float *>(local + layout::ROTATION),
        reinterpret_cast<BF *>(local + layout::QUERY)
    };
    const unsigned pe = get_pe_id();
    if constexpr (Compensated) project_query<QueryAccumulator>(pe, a);
    else project_query<Acc>(pe, a);
}

void project_window_kv(int64_t *args) {
    constexpr uint64_t offsets[] = {
        0, layout::WKV - layout::HIDDEN, layout::SKV - layout::HIDDEN, layout::KV_ROTATION - layout::HIDDEN
    };
    auto *local = load_fields(args, offsets);
    auto *endpoints = reinterpret_cast<const peer::Endpoint *>(bytes(args[5]));
    const unsigned rank = args[6], device = args[7], group_id = args[8], pe = get_pe_id();
    KvProjectionArgs a{
        reinterpret_cast<BF *>(local),
        {reinterpret_cast<F8 *>(local + (layout::KV_CODES - layout::HIDDEN)),
         reinterpret_cast<E8 *>(local + (layout::KV_SCALES - layout::HIDDEN)),
         reinterpret_cast<F8 *>(local + (layout::WKV - layout::HIDDEN)),
         reinterpret_cast<E8 *>(local + (layout::SKV - layout::HIDDEN))},
        reinterpret_cast<float *>(local + (layout::KV_SUM - layout::HIDDEN))
    };
    constexpr unsigned RowBytes = HeadCols * sizeof(float);
    constexpr unsigned SumBytes = TokenRows * RowBytes;

    quantize_kv(pe, a);
    pipe_sync();
    wse::init_block_group(args).sync();
    project_kv(pe, a);
    pipe_sync();

    auto barrier = wse::init_group(args, group_id);
    auto lane = peer::mixed_group(
        reinterpret_cast<uint8_t *>(a.partial), SumBytes, rank, KvBlocks, endpoints, device, &barrier
    );
    allreduce::Fp32View<2, HeadCols, HeadCols> v{a.partial + 2 * HeadCols * pe};
    allreduce::sum_inplace<2, HeadCols, HeadCols, KvBlocks>(lane, v, allreduce::Phase::Reduce);
    allreduce::sum_inplace<2, HeadCols, HeadCols, KvBlocks>(lane, v, allreduce::Phase::Gather);
    pipe_sync();
}
}  // namespace

#ifndef DSV41_WINDOW_QUERY_ENTRY
extern "C" void kernel_entry(int64_t *args) { project_window_kv(args); }
#endif
