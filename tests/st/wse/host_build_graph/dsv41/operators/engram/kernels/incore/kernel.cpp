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
#include <wse/group.h>
#include "../orchestration/layout.h"
#include "../../../../common/exchange/rows.h"
#include "../../../../common/mx_tile.h"
#include "../../../../common/linx_core_context.h"

namespace {
using BF = __bf16;
using dsv41::Acc;
using dsv41::E8;
using dsv41::F8;

constexpr unsigned Tokens = 8;
constexpr unsigned Streams = 4;
constexpr unsigned Hidden = 5120;
constexpr unsigned Owners = 80;
constexpr unsigned LookupOwners = 4;
constexpr unsigned Shard = Hidden / Owners;
constexpr unsigned HashCols = 24;
constexpr unsigned RowWidth = 256;
constexpr unsigned InputWidth = HashCols * RowWidth;
constexpr unsigned LocalOutput = (Streams + 1) * Shard;
constexpr unsigned TileCols = 32;
constexpr unsigned PanelK = 128;
constexpr unsigned PeCount = 4;
constexpr unsigned LookupTokens = Tokens / LookupOwners;
constexpr unsigned ScaleCols = InputWidth / 32;
constexpr unsigned PacketRowBytes = InputWidth + ScaleCols;
constexpr unsigned LookupPacketBytes = LookupTokens * PacketRowBytes;
constexpr unsigned LookupRowBytes = LookupTokens * HashCols * sizeof(int32_t);
constexpr unsigned StatsWidth = 32;
constexpr float RmsEps = 1e-20f;
constexpr float GateClamp = 1e-6f;
static_assert(3 * Tokens <= StatsWidth && Shard == 2 * TileCols);
static_assert(LookupOwners == PeCount);
static_assert(PacketRowBytes % 32 == 0 && LookupPacketBytes % 128 == 0);
static_assert(Streams == PeCount && PeCount == 4);

template <class T, int Rows, int Cols>
using Matrix = pto::global_tensor<T, pto::RowMajor<Rows, Cols>>;

using Activation = pto::CubeTileM32<F8, Tokens, PanelK>;
using ActivationScale = pto::CubeTileM32<E8, Tokens, PanelK / 32>;
using ProjectionTile = pto::VecTileM32<BF, Tokens, TileCols>;
using GateData = pto::VecTileM32<float, Tokens, TileCols>;
using GateReduction = pto::VecTileM32<float, Tokens, TileCols, Tokens, 1>;
using GateColumn = pto::VecTileM32<float, Tokens, 1>;
using MaskTile = pto::VecTileM32<uint16_t, Tokens, TileCols>;

static_assert(layout::SourceRows - layout::SourcePacket == LookupPacketBytes);
static_assert(layout::Packet - layout::SourceRows == LookupRowBytes);
static_assert(layout::Weight - layout::Packet == Tokens * PacketRowBytes);
static_assert(layout::WeightScales - layout::Weight == InputWidth * LocalOutput);
static_assert(layout::GateWeight - layout::WeightScales == ScaleCols * LocalOutput);
static_assert(layout::KV - layout::Routes >= (3 * LookupOwners + Owners) * sizeof(peer::RouteObservation));

unsigned table_index(const int32_t *ids, unsigned count, int32_t row) {
    // Deployment verifies that the requested row is present in this shard.
    unsigned first = 0, last = count - 1;
    while (first < last) {
        const unsigned middle = first + (last - first) / 2;
        if (ids[middle] < row) first = middle + 1;
        else last = middle;
    }
    return first;
}

template <unsigned Width, class T>
void copy_row(T *output, T *input) {
    Matrix<T, 1, Width> source(input), target(output);
    pto::VecTileM16<T, 1, Width> data;
    pto::TLOAD(data, source);
    pto::TSTORE(target, data);
}

void gather_lookup(unsigned pe, uint8_t *arena, bool observe, peer::Group lane, peer::RouteObservation *routes) {
    lane.sync();
    lane.observations = routes;
    const auto packet_source =
        lane.peer_address(pe, reinterpret_cast<uint64_t>(arena + layout::SourcePacket), LookupPacketBytes);
    auto *packet = arena + layout::Packet + pe * LookupPacketBytes;
    exchange::copy_bytes(packet, reinterpret_cast<const uint8_t *>(packet_source), LookupPacketBytes);
    if (observe && lane.rank() == 0) {
        lane.observations = routes + LookupOwners;
        const auto source =
            lane.peer_address(pe, reinterpret_cast<uint64_t>(arena + layout::SourceRows), LookupRowBytes);
        copy_row<LookupRowBytes>(arena + layout::Rows + pe * LookupRowBytes, reinterpret_cast<uint8_t *>(source));
        for (unsigned token = pe * LookupTokens; token < (pe + 1) * LookupTokens; ++token) {
            auto *row = arena + layout::Packet + token * PacketRowBytes;
            exchange::copy_bytes(arena + layout::Codes + token * InputWidth, row, InputWidth);
            copy_row<ScaleCols>(arena + layout::Scales + token * ScaleCols, row + InputWidth);
        }
    }
}

template <unsigned Panel>
inline void project_column(
    uint8_t *arena, unsigned column, Activation &activation, ActivationScale &activation_scale, Acc (&pair)[2]
) {
    Acc &accumulator = pair[Panel % 2];
    pto::CubeTileN8<F8, PanelK, TileCols> weights;
    pto::CubeTileM32<E8, TileCols, PanelK / 32> scales;
    Matrix<F8, PanelK, LocalOutput> weight_memory(
        reinterpret_cast<F8 *>(arena + layout::Weight) + Panel * PanelK * LocalOutput + column
    );
    Matrix<E8, TileCols, InputWidth / 32> scale_memory(
        reinterpret_cast<E8 *>(arena + layout::WeightScales) + column * (InputWidth / 32) + Panel * (PanelK / 32)
    );
    pto::TLOAD(weights, weight_memory);
    pto::TLOAD(scales, scale_memory);
    if constexpr (Panel == 0) {
        pto::TMATMUL_MX(accumulator, activation, activation_scale, weights, scales);
    } else {
        pto::TMATMUL_MX_ACC(
            accumulator, pair[(Panel - 1) % 2], activation, activation_scale, weights, scales, pto::fixp::keep_acc()
        );
    }
}

inline void finish_projection(BF *kv, unsigned column, Acc &accumulator, ProjectionTile &out) {
    pto::CubeAccumulatorM32<BF, Tokens, TileCols> rounded;
    pto::TCVT<pto::LINX_RNE>(rounded, accumulator);
    if (kv) {
        Matrix<BF, Tokens, LocalOutput> observation(kv + column);
        pto::TSTORE(observation, rounded);
    }
    pto::TCVT(out, rounded);
}

template <unsigned Panel, bool HasValue>
inline void project_panels(
    uint8_t *arena, unsigned key_column, unsigned value_column, Acc (&key_low)[2], Acc (&key_high)[2], Acc (&value)[2]
) {
    Matrix<F8, Tokens, PacketRowBytes> codes(reinterpret_cast<F8 *>(arena + layout::Packet) + Panel * PanelK);
    Matrix<E8, Tokens, PacketRowBytes> scales(
        reinterpret_cast<E8 *>(arena + layout::Packet) + InputWidth + Panel * (PanelK / 32)
    );
    Activation activation;
    ActivationScale activation_scale;
    pto::TLOAD(activation, codes);
    pto::TLOAD(activation_scale, scales);
    project_column<Panel>(arena, key_column, activation, activation_scale, key_low);
    project_column<Panel>(arena, key_column + TileCols, activation, activation_scale, key_high);
    if constexpr (HasValue) project_column<Panel>(arena, value_column, activation, activation_scale, value);
    if constexpr ((Panel + 1) * PanelK < InputWidth)
        project_panels<Panel + 1, HasValue>(arena, key_column, value_column, key_low, key_high, value);
}

inline void
project(unsigned pe, uint8_t *arena, BF *kv, ProjectionTile &key_low, ProjectionTile &key_high, ProjectionTile &value) {
    const unsigned key_column = pe * Shard;
    const unsigned value_column = Streams * Shard + (pe / 2) * TileCols;
    Acc low_acc[2], high_acc[2], value_acc[2];
    constexpr unsigned last = (InputWidth / PanelK - 1) % 2;
    if (pe % 2 == 0) {
        project_panels<0, true>(arena, key_column, value_column, low_acc, high_acc, value_acc);
        finish_projection(kv, value_column, value_acc[last], value);
    } else {
        project_panels<0, false>(arena, key_column, value_column, low_acc, high_acc, value_acc);
    }
    finish_projection(kv, key_column, low_acc[last], key_low);
    finish_projection(kv, key_column + TileCols, high_acc[last], key_high);
}
inline void reduce_half(
    ProjectionTile &x_bf, ProjectionTile &key, float *weight, GateReduction &x2, GateReduction &k2, GateReduction &dot
) {
    Matrix<float, 1, TileCols> w_mem(weight);
    pto::VecTileM32<float, 1, TileCols> w;
    GateData x_fp, k_fp, xx, kk, product;
    pto::TLOAD(w, w_mem);
    pto::TCVT(x_fp, x_bf);
    pto::TCVT(k_fp, key);
    pto::TMUL(xx, x_fp, x_fp);
    pto::TMUL(kk, k_fp, k_fp);
    pto::TCOLEXPANDMUL(product, x_fp, w);
    pto::TMUL(product, product, k_fp);
    pto::TROWSUM(x2, xx);
    pto::TROWSUM(k2, kk);
    pto::TROWSUM(dot, product);
}

inline void store_stats(float *dest, GateReduction &low, GateReduction &high) {
    GateColumn low_packed, high_packed, total;
    Matrix<float, Tokens, 1> memory(dest);
    pto::TCVT(low_packed, low);
    pto::TCVT(high_packed, high);
    pto::TADD(total, low_packed, high_packed);
    pto::TSTORE(memory, total);
}

inline void accumulate_stats(
    ProjectionTile &x_low, ProjectionTile &x_high, ProjectionTile &key_low, ProjectionTile &key_high, float *weight,
    float *stats
) {
    GateReduction x0, k0, dot0, x1, k1, dot1;
    reduce_half(x_low, key_low, weight, x0, k0, dot0);
    reduce_half(x_high, key_high, weight + TileCols, x1, k1, dot1);
    store_stats(stats, x0, x1);
    store_stats(stats + Tokens, k0, k1);
    store_stats(stats + 2 * Tokens, dot0, dot1);
    constexpr unsigned padding = StatsWidth - 3 * Tokens;
    pto::VecTileM32<float, 1, padding> zero;
    Matrix<float, 1, padding> tail(stats + 3 * Tokens);
    pto::TEXPANDS(zero, 0.f);
    pto::TSTORE(tail, zero);
}

inline void compute_gates(float *stats, GateColumn &gates) {
    Matrix<float, Tokens, 1> x2(stats);
    Matrix<float, Tokens, 1> k2(stats + Tokens);
    Matrix<float, Tokens, 1> dot(stats + 2 * Tokens);
    GateColumn x_rms, k_rms, score, magnitude, positive_exp, signed_exp, one;
    pto::PredicateTile<GateColumn> predicate;
    pto::TLOAD(x_rms, x2);
    pto::TLOAD(k_rms, k2);
    pto::TLOAD(score, dot);
    pto::TMULS(x_rms, x_rms, 1.f / Hidden);
    pto::TMULS(k_rms, k_rms, 1.f / Hidden);
    pto::TADDS(x_rms, x_rms, RmsEps);
    pto::TADDS(k_rms, k_rms, RmsEps);
    pto::TSQRT(x_rms, x_rms);
    pto::TSQRT(k_rms, k_rms);
    pto::TDIV(score, score, x_rms);
    pto::TDIV(score, score, k_rms);
    constexpr float inv_sqrt_hidden = 0.013975424859373685f;
    pto::TMULS(score, score, inv_sqrt_hidden);
    pto::TABS(magnitude, score);
    pto::TMAXS(magnitude, magnitude, GateClamp);
    pto::TSQRT(positive_exp, magnitude);
    pto::TNEG(signed_exp, positive_exp);
    pto::TCMPS<pto::CmpMode::LT>(predicate, score, 0.f);
    pto::TSEL(signed_exp, predicate, positive_exp, signed_exp);
    pto::TEXP(signed_exp, signed_exp);
    pto::TADDS(signed_exp, signed_exp, 1.f);
    pto::TEXPANDS(one, 1.f);
    pto::TDIV(gates, one, signed_exp);
}

inline void write_residual(
    BF *out, ProjectionTile &raw, ProjectionTile &value, GateColumn &gates, pto::PredicateTile<MaskTile> &mask
) {
    Matrix<uint16_t, Tokens, Streams * Shard> target(reinterpret_cast<uint16_t *>(out));
    ProjectionTile rounded;
    GateData input, value_fp, update, result;
    pto::TCVT(input, raw);
    pto::TCVT(value_fp, value);
    pto::TROWEXPANDMUL(update, value_fp, gates);
    pto::TADD(result, input, update);
    pto::TCVT<pto::LINX_RNE>(rounded, result);
    auto raw_bits = pto::reinterpret_tile<uint16_t>(raw);
    auto result_bits = pto::reinterpret_tile<uint16_t>(rounded);
    MaskTile selected;
    pto::TSEL(selected, mask, raw_bits, result_bits);
    pto::TSTORE(target, selected);
}

inline void reduce_gate_stats(peer::Group lane, unsigned owner, float *stats) {
    using StatsTile = pto::VecTileM32<float, 1, StatsWidth>;
    Matrix<float, 1, StatsWidth> local(stats);
    const auto peer_stats = [&](unsigned rank) {
        return reinterpret_cast<float *>(
            lane.peer_address(rank, reinterpret_cast<uint64_t>(stats), sizeof(float) * StatsWidth)
        );
    };

    lane.sync();
    if (lane.rank() == owner) {
        StatsTile sum, contribution;
        Matrix<float, 1, StatsWidth> first(peer_stats(0));
        pto::TLOAD(sum, first);
        for (unsigned rank = 1; rank < Owners; ++rank) {
            Matrix<float, 1, StatsWidth> source(peer_stats(rank));
            pto::TLOAD(contribution, source);
            pto::TADD(sum, sum, contribution);
        }
        pto::TSTORE(local, sum);
        lane.publish(stats, StatsWidth * sizeof(float));
    }

    lane.sync();
}

// Only the two value producers spill BF16 tiles across the cross-Device reduction.
inline void apply_gate(
    unsigned pe, uint8_t *arena, BF *input_x, peer::Group lane, bool all_masked, ProjectionTile &key_low,
    ProjectionTile &key_high, ProjectionTile &local_value, bool finish
) {
    auto *x = input_x + pe * Shard;
    auto *y = reinterpret_cast<BF *>(arena + layout::Y) + pe * Shard;
    Matrix<BF, Tokens, Streams * Shard> x_low_mem(x), x_high_mem(x + TileCols);
    ProjectionTile x_low, x_high;
    pto::TLOAD(x_low, x_low_mem);
    pto::TLOAD(x_high, x_high_mem);
    if (all_masked) {
        Matrix<BF, Tokens, Streams * Shard> y_low_mem(y), y_high_mem(y + TileCols);
        pto::TSTORE(y_low_mem, x_low);
        pto::TSTORE(y_high_mem, x_high);
        return;
    }
    auto *stats = reinterpret_cast<float *>(arena + layout::Stats) + pe * StatsWidth;
    auto *value = reinterpret_cast<BF *>(arena + layout::Value) + (pe / 2) * Tokens * TileCols;
    Matrix<BF, Tokens, TileCols> value_mem(value);
    if (!finish) {
        accumulate_stats(
            x_low, x_high, key_low, key_high, reinterpret_cast<float *>(arena + layout::GateWeight) + pe * Shard, stats
        );
        if (lane.endpoints[pe].device_id != lane.device_id) lane.publish(stats, StatsWidth * sizeof(float));
        if (pe % 2 == 0) pto::TSTORE(value_mem, local_value);
        return;
    }
    GateColumn gates;
    const auto address = lane.peer_address(pe, reinterpret_cast<uint64_t>(stats), 3 * Tokens * sizeof(float));
    compute_gates(reinterpret_cast<float *>(address), gates);
    Matrix<uint8_t, Tokens, 1> mask_mem(arena + layout::ImageMask);
    pto::VecTileM32<uint8_t, Tokens, 1> mask_bytes;
    pto::VecTileM32<uint16_t, Tokens, 1> mask_column;
    MaskTile mask_values;
    pto::PredicateTile<MaskTile> mask;
    pto::TLOAD(mask_bytes, mask_mem);
    pto::TCVT(mask_column, mask_bytes);
    pto::TROWEXPAND(mask_values, mask_column);
    pto::TCMPS<pto::CmpMode::NE>(mask, mask_values, uint16_t{0});

    ProjectionTile value_low, value_high;
    if (pe % 2 == 0) pto::TLOAD(local_value, value_mem);
    else pto::TEXPANDS(local_value, static_cast<BF>(0.f));
    pto::GMOV(value_low, 0, local_value);
    write_residual(y, x_low, value_low, gates, mask);
    pto::GMOV(value_high, 2, local_value);
    write_residual(y + TileCols, x_high, value_high, gates, mask);
}

void lookup_local(unsigned pe, uint8_t *arena, bool observe) {
    const auto *mult = reinterpret_cast<uint64_t *>(arena + layout::Multipliers);
    const auto *buckets = reinterpret_cast<uint32_t *>(arena + layout::Buckets);
    const auto *offsets = reinterpret_cast<uint32_t *>(arena + layout::Offsets);
    const unsigned count = *reinterpret_cast<uint32_t *>(arena + layout::Count);
    constexpr unsigned heads_per_pe = 8 / PeCount;
    for (unsigned token = 0; token < LookupTokens; ++token) {
        const auto *window = reinterpret_cast<uint32_t *>(arena + layout::Windows) + 4 * token;
        uint64_t rolling = window[0] * mult[0];
        for (unsigned order = 1; order < 4; ++order) {
            rolling ^= window[order] * mult[order];
            const unsigned first = 8 * (order - 1) + pe * heads_per_pe;
            for (unsigned bucket = first; bucket < first + heads_per_pe; ++bucket) {
                const unsigned output = token * HashCols + bucket;
                const int32_t row = rolling % buckets[bucket] + offsets[bucket];
                if (observe) reinterpret_cast<int32_t *>(arena + layout::SourceRows)[output] = row;
                const unsigned index = table_index(reinterpret_cast<int32_t *>(arena + layout::TableIds), count, row);
                auto *packet = arena + layout::SourcePacket + token * PacketRowBytes;
                copy_row<RowWidth>(packet + bucket * RowWidth, arena + layout::TableCodes + index * RowWidth);
                copy_row<RowWidth / 32>(
                    packet + InputWidth + bucket * (RowWidth / 32),
                    arena + layout::TableScales + index * (RowWidth / 32)
                );
            }
        }
    }
}
}  // namespace

extern "C" void engram_compute(int64_t *args) {
    const auto tensor = [](int64_t arg) {
        auto *t = reinterpret_cast<Tensor *>(arg);
        return reinterpret_cast<uint8_t *>(t->buffer.addr) + t->start_offset;
    };
    auto *arena = tensor(args[0]);
    auto *x = reinterpret_cast<BF *>(tensor(args[1]));
    auto *endpoints = reinterpret_cast<const peer::Endpoint *>(tensor(args[2]));
    const unsigned phase = args[4], rank = args[5], device = args[6], pe = get_pe_id();
    const bool observe = args[7], all_masked = args[8];
    auto block = wse::init_block_group(args);
    auto lane = peer::mixed_group(arena, layout::Packet, rank, Owners, endpoints, device);
    auto *routes = reinterpret_cast<peer::RouteObservation *>(arena + layout::Routes);
    if (phase == 0) {
        lookup_local(pe, arena, observe);
        block.sync();
        lane.publish_striped(arena + layout::SourcePacket, LookupPacketBytes, pe);
        if (observe && device != endpoints[0].device_id)
            lane.publish_striped(arena + layout::SourceRows, LookupRowBytes, pe);
        return;
    }
    ProjectionTile key_low, key_high, value;
    if (phase == 1) {
        auto barrier = wse::init_group(args, pe);
        lane.barrier = &barrier;
        gather_lookup(pe, arena, observe, lane, routes);
        block.sync();
        project(pe, arena, observe ? reinterpret_cast<BF *>(arena + layout::KV) : nullptr, key_low, key_high, value);
        apply_gate(pe, arena, x, lane, all_masked, key_low, key_high, value, false);
    } else if (phase == 2) {
        auto barrier = wse::init_group(args, pe);
        lane.barrier = &barrier;
        lane.observations = routes + 2 * LookupOwners;
        reduce_gate_stats(lane, pe, reinterpret_cast<float *>(arena + layout::Stats) + pe * StatsWidth);
    } else {
        lane.observations = routes + 2 * LookupOwners + Owners;
        operator_linx::invoke(args, [&] {
            apply_gate(pe, arena, x, lane, false, key_low, key_high, value, true);
        });
    }
}
extern "C" void kernel_entry(int64_t *args) { engram_compute(args); }
