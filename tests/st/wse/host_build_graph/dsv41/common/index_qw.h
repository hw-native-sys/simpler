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
#include "peer.h"
#include "c1_latent_norm.h"

#include "mx_tile.h"

namespace dsv41::index_qw {
using namespace pto;
using Bf16 = __bf16;

constexpr unsigned QueryCount = 8;
constexpr unsigned QueryOwners = 64;
constexpr unsigned WeightOwners = 80;
constexpr unsigned FirstWeightReducer = QueryOwners;
constexpr unsigned HeadCount = 32;
constexpr unsigned QueryShard = 64;
constexpr unsigned RotationHalf = QueryShard / 2;
constexpr unsigned WeightKShard = 64;
constexpr unsigned PeCount = 4;
constexpr unsigned ProjectionWidth = 16;
constexpr unsigned QueryK = 1280;
constexpr unsigned QuantGroup = 32;
constexpr unsigned GroupsPerHead = 4;

enum class Phase { Project, Reduce };
inline void project_and_sum_weights(
    Bf16 *x, Bf16 *w_weights, float *partial, const peer::Group &lane, unsigned owner, unsigned pe, Phase phase
) {
    const unsigned col = ProjectionWidth * pe;
    if (col >= HeadCount) return;
    if (phase == Phase::Project) {
        CubeTileM32<Bf16, QueryCount, WeightKShard> lhs;
        CubeTileN8<Bf16, WeightKShard, ProjectionWidth> rhs;
        CubeAccumulatorM32<float, QueryCount, ProjectionWidth> result;
        global_tensor<Bf16, RowMajor<QueryCount, WeightKShard>> input(x);
        global_tensor<Bf16, RowMajor<WeightKShard, HeadCount>> weight(w_weights + col);
        global_tensor<float, RowMajor<QueryCount, HeadCount>> dest(partial + col);
        TLOAD(lhs, input);
        TLOAD(rhs, weight);
        TMATMUL(result, lhs, rhs);
        TSTORE(dest, result);

        for (unsigned row = 0; row < QueryCount; ++row)
            lane.publish(partial + row * HeadCount + col, ProjectionWidth * sizeof(float));
        if (lane.has_barrier()) lane.sync();
        return;
    }
    if (owner < FirstWeightReducer || owner >= FirstWeightReducer + QueryCount) return;
    using Slice = VecTileM32<float, 32, 1, ProjectionWidth, 1>;
    using Memory = global_tensor<float, RowMajor<32, 1>>;
    auto *row = partial + (owner - FirstWeightReducer) * HeadCount + col;
    Slice sum;
    Memory first(
        reinterpret_cast<float *>(
            lane.peer_address(0, reinterpret_cast<uint64_t>(row), ProjectionWidth * sizeof(float))
        )
    );
    TLOAD(sum, first);
    for (unsigned rank = 1; rank < WeightOwners; ++rank) {
        Slice values;
        Memory input(
            reinterpret_cast<float *>(
                lane.peer_address(rank, reinterpret_cast<uint64_t>(row), ProjectionWidth * sizeof(float))
            )
        );
        TLOAD(values, input);
        TADD(sum, sum, values);
    }
    Memory output(row);
    TSTORE(output, sum);
    lane.publish(row, ProjectionWidth * sizeof(float));
}

using RotationTile = VecTileM32<float, RotationHalf, 1>;
using RotationMemory = global_tensor<float, RowMajor<RotationHalf, 1>>;

inline void rotate_query_shard(float *query, const float *coefficients) {
    RotationMemory low(query), high(query + RotationHalf);
    RotationMemory cos_low(const_cast<float *>(coefficients)),
        sin_low(const_cast<float *>(coefficients + RotationHalf));
    RotationMemory cos_high(const_cast<float *>(coefficients + QueryShard)),
        sin_high(const_cast<float *>(coefficients + QueryShard + RotationHalf));
    RotationTile x, y, cosine, sine, direct, neg_y, low_rot, high_rot;
    TLOAD(x, low);
    TLOAD(y, high);
    TLOAD(cosine, cos_low);
    TLOAD(sine, sin_low);
    TMUL(direct, x, cosine);
    TNEG(neg_y, y);
    // Preserve the separate cosine multiply and the fused sine term for FP4 encoding.
    TFMA(low_rot, neg_y, sine, direct);
    TLOAD(cosine, cos_high);
    TLOAD(sine, sin_high);
    TMUL(direct, y, cosine);
    TFMA(high_rot, x, sine, direct);
    TSTORE(low, low_rot);
    TSTORE(high, high_rot);
}

inline void project_rotate_sum(
    F8 *qr, E8 *qr_scales, Bf16 *x, F8 *q_weights, E8 *q_scales, Bf16 *w_weights, float *coefficients, float *query,
    float *weight, const peer::Group &lane, const wse::BlockGroup &block, unsigned rank, unsigned pe, Phase phase
) {
    project_and_sum_weights(x, w_weights, weight, lane, rank, pe, phase);
    if (phase == Phase::Project || rank >= QueryOwners) return;
    const unsigned col = ProjectionWidth * pe;
    CubeAccumulatorM32<float, QueryCount, ProjectionWidth> acc;
    mx_tile<QueryK, QueryShard, 0, ProjectionWidth, QueryShard>(
        qr, qr_scales, q_weights, q_scales, col, query + col, acc
    );
    if (rank % 2 != 0) {
        block.sync();
        constexpr unsigned queries_per_pe = QueryCount / PeCount;
        const unsigned first = queries_per_pe * pe;
        for (unsigned q = first; q < first + queries_per_pe; ++q)
            rotate_query_shard(query + QueryShard * q, coefficients + 2 * QueryShard * q);
        for (unsigned q = first; q < first + queries_per_pe; ++q)
            lane.publish(query + QueryShard * q, QueryShard * sizeof(float));
    } else {
        for (unsigned q = 0; q < QueryCount; ++q)
            lane.publish(query + QueryShard * q + col, ProjectionWidth * sizeof(float));
    }
}

// One row contains the two channels that share an output byte.
using QueryGroup = VecTileM32<float, QuantGroup, 2, QuantGroup / 2, 2>;

[[gnu::always_inline]] inline void quantize_query_group(QueryGroup &values, uint8_t *record, uint8_t *scale_dst) {
    using ColumnBits = VecTileM32<uint32_t, QuantGroup, 2, 1, 2>;
    using ScalarBits = VecTileM32<uint32_t, QuantGroup, 1, 1, 1>;
    using Bits = VecTileM32<uint32_t, QuantGroup, 2, QuantGroup / 2, 2>;
    Bits magnitude, zero, bits;
    PredicateTile<Bits> mask;
    TMOV(bits, reinterpret_tile<uint32_t>(values));
    TANDS(magnitude, bits, 0x7fffffffu);
    // The scalar reference ignores NaNs when finding the peak and encodes them as zero.
    TCMPS<CmpMode::GT>(mask, magnitude, 0x7f800000u);
    TEXPANDS(zero, 0u);
    TSEL(magnitude, mask, zero, magnitude);
    TSEL(bits, mask, zero, bits);
    TMOV(values, reinterpret_tile<float>(bits));

    ColumnBits column_peaks;
    ScalarBits peak, mantissa, scale, next_exponent, neutral_scale, reciprocal;
    PredicateTile<ScalarBits> round_up, zero_peak;
    TCOLMAX(column_peaks, magnitude);
    VecTileM32<uint32_t, QuantGroup, 2, 1, 1> row_peak;
    TROWMAX(row_peak, column_peaks);
    // The row reduction keeps the two-column carrier. Repack its one value.
    TROWEXPAND(peak, row_peak);
    TANDS(mantissa, peak, 0x007fffffu);
    TCMPS<CmpMode::GT>(round_up, mantissa, 0x00400000u);
    TSHRS(scale, peak, 23);
    TADDS(next_exponent, scale, 1u);
    TSEL(scale, round_up, next_exponent, scale);
    TMAXS(scale, scale, 3u);
    TSUBS(scale, scale, 2u);
    TCMPS<CmpMode::EQ>(zero_peak, peak, 0u);
    TEXPANDS(neutral_scale, 127u);
    TSEL(scale, zero_peak, neutral_scale, scale);

    // Both the E8M0 scale and its reciprocal are normal FP32 powers of two.
    TEXPANDS(reciprocal, 254u);
    TSUB(reciprocal, reciprocal, scale);
    TSHLS(reciprocal, reciprocal, 23);
    ColumnBits factors;
    TROWEXPAND(factors, reciprocal);
    auto factor = reinterpret_tile<float>(factors);
    QueryGroup scaled;
    TCOLEXPANDMUL(scaled, values, factor);
    TMAXS(scaled, scaled, -6.f);
    TMINS(scaled, scaled, 6.f);
    TADDS(scaled, scaled, 0.f);  // Encode both signs of zero as +0.

    // Every E2M1 midpoint has an even FP32 bit pattern. Setting the low
    // bit moves exact ties outward by one ULP and leaves the ULP below
    // each midpoint in place. RNE then gives Q's ties-away result.
    Bits scaled_bits;
    TMOV(scaled_bits, reinterpret_tile<uint32_t>(scaled));
    TORS(scaled_bits, scaled_bits, 1u);
    TMOV(scaled, reinterpret_tile<float>(scaled_bits));
    // E2M1 finite clipping applies after the bit bias as well as before it.
    TMAXS(scaled, scaled, -6.f);
    TMINS(scaled, scaled, 6.f);

    using Fp4Pair = __fp4_e2m1x2;
    VecTileM32<Fp4Pair, QuantGroup, 2, QuantGroup / 2, 2> packed;
    VecTileM32<uint8_t, QuantGroup, 1, 1, 1> scale_byte;
    TCVT<LINX_RNE>(packed, scaled);
    TCVT(scale_byte, scale);
    global_tensor<Fp4Pair, RowMajor<QuantGroup / 2, 2>> codes(reinterpret_cast<Fp4Pair *>(record));
    global_tensor<uint8_t, RowMajor<1, 1>> output_scale(scale_dst);
    TSTORE(codes, packed);
    TSTORE(output_scale, scale_byte);
}

template <typename Weight = float>
inline void quantize_scan(
    float *local_query, float *local_weight, uint8_t *codes, Weight *scaled_weights, unsigned query, unsigned pe,
    const peer::Group &owners
) {
    constexpr unsigned owners_per_pe = QueryOwners / PeCount;
    constexpr unsigned groups_per_owner = QueryShard / QuantGroup;
    const unsigned first = owners_per_pe * pe;
    for (unsigned owner = first; owner < first + owners_per_pe; ++owner) {
        auto *source = reinterpret_cast<float *>(owners.peer_address(
            owner, reinterpret_cast<uint64_t>(local_query + query * QueryShard), QueryShard * sizeof(float)
        ));
        for (unsigned group = 0; group < groups_per_owner; ++group) {
            QueryGroup values;
            global_tensor<float, RowMajor<QuantGroup / 2, 2>> remote(source + group * QuantGroup);
            TLOAD(values, remote);
            const unsigned index = owner * groups_per_owner + group;
            auto *head = codes + 68 * (index / GroupsPerHead);
            const unsigned within = index % GroupsPerHead;
            quantize_query_group(values, head + 16 * within, head + 64 + within);
        }
    }

    constexpr unsigned heads_per_pe = HeadCount / PeCount;
    const unsigned head = heads_per_pe * pe;
    auto *weights = reinterpret_cast<float *>(owners.peer_address(
        FirstWeightReducer + query, reinterpret_cast<uint64_t>(local_weight + query * HeadCount + head),
        heads_per_pe * sizeof(float)
    ));
    using Heads = VecTileM32<float, 32, 1, heads_per_pe, 1>;
    Heads raw, scaled;
    RotationMemory remote(weights);
    TLOAD(raw, remote);
    TMULS(scaled, raw, 1.f / 64);
    global_tensor<Weight, RowMajor<RotationHalf, 1>> output(scaled_weights + head);
    if constexpr (sizeof(Weight) == sizeof(float)) {
        TSTORE(output, scaled);
    } else {
        VecTileM32<__bf16, 32, 2, heads_per_pe, 1> rounded;
        TCVT(rounded, scaled);
        TSTORE(output, rounded);
    }
}

template <class Consumer>
inline void deliver_records(
    const peer::Group &sources, const void *local_record, unsigned rows, uint64_t record_bytes, Consumer consume
) {
    for (unsigned row = 0; row < rows; ++row) {
        const auto address = sources.peer_address(row, reinterpret_cast<uint64_t>(local_record), record_bytes);
        consume(row, reinterpret_cast<const uint8_t *>(address));
    }
}

constexpr unsigned LatentWidth = 512;
constexpr unsigned ShardWidth = 64;
inline void normalize_latent(
    const float *input, const float *gamma, Bf16 *normalized, Bf16 *shards, unsigned row, const peer::Group &rows,
    bool consume
) {
    if (!consume) {
        c1_latent::normalize_row(input + LatentWidth * row, gamma, normalized);
        using Shard = VecTileM32<Bf16, 32, 2>;
        using ShardMemory = global_tensor<Bf16, RowMajor<32, 2>>;
        for (unsigned block = 0; block < LatentWidth / ShardWidth; ++block) {
            auto *target = reinterpret_cast<Bf16 *>(rows.peer_write_address(
                block, reinterpret_cast<uint64_t>(shards + row * ShardWidth), ShardWidth * sizeof(Bf16)
            ));
            Shard tile;
            ShardMemory source(normalized + block * ShardWidth), dest(target);
            TLOAD(tile, source);
            TSTORE(dest, tile);
        }
        rows.finish_peer_writes();
        return;
    }
    for (unsigned producer = 0; producer < LatentWidth / ShardWidth; ++producer)
        rows.complete_peer_write(producer, shards + producer * ShardWidth, ShardWidth * sizeof(Bf16));
}
}  // namespace dsv41::index_qw
