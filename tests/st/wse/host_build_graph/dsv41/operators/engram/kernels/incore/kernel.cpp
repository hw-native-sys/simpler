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
#include <algorithm>
#include <array>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#include <wse/group.h>
#include <wse/pipe_sync.h>
#include "../orchestration/layout.h"
#include <wse/collective.h>
#include "../../../../common/collective_group.h"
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
constexpr unsigned StatsWidth = 3 * Tokens;
constexpr float RmsEps = 1e-20f;
constexpr float GateClamp = 1e-6f;
static_assert(3 * Tokens == StatsWidth && Shard == 2 * TileCols);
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

static_assert(layout::PacketSrc == Streams * StatsWidth * sizeof(float));
static_assert(layout::Weight - layout::Packet == Tokens * PacketRowBytes);
static_assert(layout::WeightScales - layout::Weight == InputWidth * LocalOutput);
static_assert(layout::GateWeight - layout::WeightScales == ScaleCols * LocalOutput);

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

struct Directory {
    std::array<uint32_t, Owners> ranks;
    std::array<wse::CollectiveBuffer, Owners> statistics;
    std::array<uint32_t, LookupOwners> lookup_ranks;
    std::array<wse::CollectiveBuffer, LookupOwners> pkt_ag_buffers;
    std::array<uint32_t, 20> pkt_bcast_ranks;
    std::array<wse::CollectiveBuffer, 20> pkt_bcast_buffers;
    std::array<wse::CollectiveBuffer, LookupOwners> rows_gather_buffers;
};
static_assert(sizeof(Directory) == layout::DirectoryBytes);

// PE 0 gathers 4x12,672 B lookup packets across 4 devices via allgather(4), then broadcasts 50,688 B within each
// device.
void gather_lookup(
    int64_t *args, unsigned pe, uint8_t *arena, bool write_lookup, unsigned rank, const Directory &directory,
    wse::Group group, const wse::BlockGroup &block
) {
    if (pe == 0) {
        if (rank < LookupOwners) {
            wse::allgather(
                args, dsv41::collective_group(group, directory.lookup_ranks), directory.pkt_ag_buffers,
                LookupPacketBytes
            );
        }
        wse::broadcast(
            args, dsv41::collective_group(group, directory.pkt_bcast_ranks), directory.pkt_bcast_buffers,
            Tokens * PacketRowBytes
        );
        if (write_lookup && rank < LookupOwners) {
            wse::gather(
                args, dsv41::collective_group(group, directory.lookup_ranks), directory.rows_gather_buffers,
                LookupRowBytes
            );
        }
    }
    pipe_sync();
    block.sync();
    if (write_lookup && rank == 0) {
        for (unsigned token = pe * LookupTokens; token < (pe + 1) * LookupTokens; ++token) {
            auto *row = arena + layout::Packet + token * PacketRowBytes;
            auto *codes = arena + layout::Codes + token * InputWidth;
            for (unsigned column = 0; column < InputWidth; column += RowWidth)
                copy_row<RowWidth>(codes + column, row + column);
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
        Matrix<BF, Tokens, LocalOutput> kv_output(kv + column);
        pto::TSTORE(kv_output, rounded);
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

// Preserve both value producers' rounded tiles until the last gate statistic is visible.
inline void apply_gate(
    int64_t *args, unsigned pe, uint8_t *arena, BF *input_x, BF *output, const Directory &directory, wse::Group group,
    ProjectionTile &key_low, ProjectionTile &key_high, ProjectionTile &local_value
) {
    auto *x = input_x + pe * Shard;
    auto *y = output + pe * Shard;
    Matrix<BF, Tokens, Streams * Shard> x_low_mem(x), x_high_mem(x + TileCols);
    ProjectionTile x_low, x_high;
    pto::TLOAD(x_low, x_low_mem);
    pto::TLOAD(x_high, x_high_mem);
    auto *stats = reinterpret_cast<float *>(arena + layout::Stats) + pe * StatsWidth;
    accumulate_stats(
        x_low, x_high, key_low, key_high, reinterpret_cast<float *>(arena + layout::GateWeight) + pe * Shard, stats
    );
    pipe_sync();
    auto *partial = reinterpret_cast<double *>(arena + layout::StatsPartial + pe * 256u);
    auto *total = reinterpret_cast<double *>(arena + layout::StatsTotal + pe * 256u);
    for (unsigned i = 0; i < 32; ++i)
        partial[i] = i < StatsWidth ? static_cast<double>(stats[i]) : 0.0;
    pipe_sync();
    wse::init_block_group(args).sync();
    if (pe == 0) {
        wse::allreduce<double>(
            args, dsv41::collective_group(group, directory.ranks), directory.statistics, 1024u, wse::ReduceOp::SUM
        );
    }
    pipe_sync();
    wse::init_block_group(args).sync();
    for (unsigned i = 0; i < StatsWidth; ++i)
        stats[i] = static_cast<float>(total[i]);
    pipe_sync();
    GateColumn gates;
    compute_gates(stats, gates);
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
    if (pe % 2) pto::TEXPANDS(local_value, static_cast<BF>(0.f));
    pto::SharedTile<ProjectionTile> shared_low, shared_high;
    // The mask maps PE 0 to bit 3 and PE 2 to bit 1.
    pto::TMOV<0x8>(shared_low, local_value);
    pto::TMOV(value_low, shared_low);
    write_residual(y, x_low, value_low, gates, mask);
    pto::TMOV<0x2>(shared_high, local_value);
    pto::TMOV(value_high, shared_high);
    write_residual(y + TileCols, x_high, value_high, gates, mask);
}

void lookup_local(unsigned pe, uint8_t *arena, bool write_lookup, unsigned rank) {
    auto *table = arena + layout::lookup_base(rank, write_lookup);
    const auto *mult = reinterpret_cast<uint64_t *>(table + layout::Multipliers);
    const auto *buckets = reinterpret_cast<uint32_t *>(table + layout::Buckets);
    const auto *offsets = reinterpret_cast<uint32_t *>(table + layout::Offsets);
    const unsigned count = *reinterpret_cast<uint32_t *>(table + layout::Count);
    auto *codes = table + layout::table_codes(count);
    auto *scales = codes + count * RowWidth;
    constexpr unsigned heads_per_pe = 8 / PeCount;
    for (unsigned token = 0; token < LookupTokens; ++token) {
        const auto *window = reinterpret_cast<uint32_t *>(table + layout::Windows) + 4 * token;
        uint64_t rolling = window[0] * mult[0];
        for (unsigned order = 1; order < 4; ++order) {
            rolling ^= window[order] * mult[order];
            const unsigned first = 8 * (order - 1) + pe * heads_per_pe;
            for (unsigned bucket = first; bucket < first + heads_per_pe; ++bucket) {
                const unsigned output = token * HashCols + bucket;
                const int32_t row = rolling % buckets[bucket] + offsets[bucket];
                if (write_lookup) reinterpret_cast<int32_t *>(arena + layout::RowSrc)[output] = row;
                const unsigned index = table_index(reinterpret_cast<int32_t *>(table + layout::TableIds), count, row);
                auto *packet = arena + layout::PacketSrc + token * PacketRowBytes;
                copy_row<RowWidth>(packet + bucket * RowWidth, codes + index * RowWidth);
                copy_row<RowWidth / 32>(
                    packet + InputWidth + bucket * (RowWidth / 32), scales + index * (RowWidth / 32)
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
    const auto &directory = *reinterpret_cast<const Directory *>(tensor(args[2]));
    auto *y = reinterpret_cast<BF *>(tensor(args[3]));
    const unsigned rank = args[5], pe = get_pe_id();
    const bool write_lookup = args[7];
    auto block = wse::init_block_group(args);
    auto group = wse::init_group(args, args[4]);
    if (rank >= Owners || reinterpret_cast<Tensor *>(args[2])->nbytes() != sizeof(Directory)) __builtin_trap();
    pipe_sync();
    group.sync();
    if (rank < LookupOwners) lookup_local(pe, arena, write_lookup, rank);
    pipe_sync();
    block.sync();
    gather_lookup(args, pe, arena, write_lookup, rank, directory, group, block);
    ProjectionTile key_low, key_high, value;
    project(pe, arena, write_lookup ? reinterpret_cast<BF *>(arena + layout::KV) : nullptr, key_low, key_high, value);
    operator_linx::invoke(args, [&] {
        apply_gate(args, pe, arena, x, y, directory, group, key_low, key_high, value);
    });
}
extern "C" void kernel_entry(int64_t *args) { engram_compute(args); }
