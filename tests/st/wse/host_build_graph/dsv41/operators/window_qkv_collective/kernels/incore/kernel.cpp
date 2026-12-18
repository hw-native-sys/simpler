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
#include "../orchestration/layout.h"
#include "../../../../common/indices.h"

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
constexpr unsigned ColsPerPe = HeadCols / 4;
static_assert(ColsPerPe % TileCols == 0);

template <class T, int R, int C>
using Global = global_tensor<T, RowMajor<R, C>>;

struct MxProjectionArgs {
    F8 *codes;
    E8 *scales;
    F8 *weight;
    E8 *weight_scale;
};
struct KvProjectionArgs {
    BF *norm;
    MxProjectionArgs mx;
    float *partial;
};

// Each KV rank owns one K128 panel. Four PEs produce disjoint column ranges.
__attribute__((noinline)) void project_kv(unsigned pe, const KvProjectionArgs &a) {
    CubeTileM32<F8, TokenRows, PanelK> input;
    CubeTileM32<E8, TokenRows, PanelK / 32> input_scale;
    Global<F8, TokenRows, PanelK> x(a.mx.codes);
    Global<E8, TokenRows, PanelK / 32> xs(a.mx.scales);
    TLOAD(input, x);
    TLOAD(input_scale, xs);
    const unsigned first = pe * ColsPerPe;
    for (unsigned column = first; column < first + ColsPerPe; column += TileCols) {
        CubeTileN8<F8, PanelK, TileCols> weight;
        CubeTileM32<E8, TileCols, PanelK / 32> weight_scale;
        Global<F8, PanelK, HeadCols> w(a.mx.weight + column);
        Global<E8, TileCols, PanelK / 32> ws(a.mx.weight_scale + column * (PanelK / 32));
        TLOAD(weight, w);
        TLOAD(weight_scale, ws);
        Acc result;
        TMATMUL_MX(result, input, input_scale, weight, weight_scale);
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

void project_window_kv(int64_t *args) {
    auto *local = bytes(args[0]);
    const unsigned group_size = args[2], pe = get_pe_id();
    KvProjectionArgs a{
        reinterpret_cast<BF *>(local),
        {reinterpret_cast<F8 *>(local + (layout::KV_CODES - layout::HIDDEN)),
         reinterpret_cast<E8 *>(local + (layout::KV_SCALES - layout::HIDDEN)),
         reinterpret_cast<F8 *>(local + (layout::WKV - layout::HIDDEN)),
         reinterpret_cast<E8 *>(local + (layout::SKV - layout::HIDDEN))},
        reinterpret_cast<float *>(bytes(args[1]))
    };
    if (!group_size) {
        auto block = wse::init_block_group(args);
        quantize_kv(pe, a);
        block.sync();
        project_kv(pe, a);
        block.sync();
        return;
    }

    if (pe == 0) {
        const auto group = wse::init_group(args, 0);
        constexpr DmaOp op{DmaAccess::Write, DmaDelivery::Unicast, DmaAtomicOp::None, DmaReduceOp::Sum, DmaType::F32};
        constexpr size_t payload = TokenRows * HeadCols * sizeof(float);
        const auto src = group.address(a.partial);
        pto::dma_collective_async(
            src, payload, DmaCollective::AllReduce, group, op, DmaTrafficClass::Deterministic, layout::TAG_KV_SUM
        );
        group.sync();
    }
    wse::init_block_group(args).sync();
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) { project_window_kv(args); }
