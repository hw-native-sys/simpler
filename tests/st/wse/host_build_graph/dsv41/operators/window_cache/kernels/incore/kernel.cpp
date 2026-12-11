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
#include <wse/group.h>
#include <wse/pipe_sync.h>

#include "cache_quant.h"
#include "layout.h"
#include "tensor.h"

namespace dsv41_cache {
namespace {
using RmsScalar = CacheColumn<float, 1>;
template <class T>
using RmsBlock = VecTileM32<T, kChunk, kChunk, 4, kChunk>;

void rms_inverse(RmsScalar &inverse, float *raw, float *scratch, unsigned pe, const wse::BlockGroup &block) {
    RmsBlock<float> input, values, squares;
    RmsBlock<Bf16> rounded;
    VecTileM32<float, kChunk, kChunk, 4, 1> row_sums;
    global_tensor<float, RowMajor<4, kChunk>> source(raw + 128 * pe);
    TLOAD(input, source);
    TCVT(rounded, input);
    TCVT(values, rounded);
    TMUL(squares, values, values);
    TROWSUM(row_sums, squares);

    using ScalarMem = global_tensor<float, RowMajor<1, 1>>;
    RmsScalar local_sum, pe0, pe1, pe2, pe3;
    TCOLSUM(local_sum, row_sums);
    ScalarMem local(scratch + pe);
    TSTORE(local, local_sum);
    pipe_sync();
    block.sync();

    // The four source GMOVs broadcast the PE-local sums in rank order.
    TLOAD(pe0, ScalarMem(scratch));
    TLOAD(pe1, ScalarMem(scratch + 1));
    TLOAD(pe2, ScalarMem(scratch + 2));
    TLOAD(pe3, ScalarMem(scratch + 3));
    RmsScalar first_two, first_three, sum;
    TADD(first_two, pe0, pe1);
    TADD(first_three, first_two, pe2);
    TADD(sum, first_three, pe3);

    RmsScalar mean, shifted, root, one;
    TMULS(mean, sum, 1.f / kWidth);
    TADDS(shifted, mean, 1e-20f);
    TSQRT(root, shifted);
    TEXPANDS(one, 1.f);
    TDIV(inverse, one, root);
}

void rotate_cache_tail(CacheColumn<Bf16> &output, CacheColumn<Bf16> &input, float *rotation) {
    CacheColumn<uint32_t> controls;
    CacheColumn<float> values, angles, swapped_angles, swapped_values, cosine, sine;
    CacheColumn<float> direct, cross, even_result, odd_result, combined;
    ChunkMem<float> rotation_mem(rotation);
    TLOAD(angles, rotation_mem);
    TCVT(values, input);
    TEXPANDS(controls, 1u);
    constexpr uint64_t xor_partner = 2ull | (4ull << 8);
    TSHUF(swapped_angles, angles, controls, xor_partner);
    TSHUF(swapped_values, values, controls, xor_partner);

    // Native TSEL accepts a GPR predicate with one bit per row of this FP32 column.
    constexpr uint64_t odd_rows = 0xAAAAAAAAull;
    TSEL(cosine, odd_rows, swapped_angles, angles);
    TSEL(sine, odd_rows, angles, swapped_angles);
    TMUL(direct, values, cosine);
    TMUL(cross, swapped_values, sine);
    TSUB(even_result, direct, cross);
    TADD(odd_result, direct, cross);
    TSEL(combined, odd_rows, odd_result, even_result);
    TCVT(output, combined);
}

void publish_cache_shard(uint8_t *shard, uint8_t *published, unsigned pe) {
    using ScaleMem = global_tensor<Bf16, RowMajor<1, 1>>;
    const unsigned offset = kChunk * pe;
    ChunkMem<Fp8> codes(reinterpret_cast<Fp8 *>(shard + offset));
    ChunkMem<Fp8> gm_codes(reinterpret_cast<Fp8 *>(published + offset));
    ScaleMem scale(reinterpret_cast<Bf16 *>(shard + CodeBytes) + pe);
    ScaleMem gm_scale(reinterpret_cast<Bf16 *>(published + CodeBytes) + pe);
    CacheColumn<Fp8> packed;
    CacheColumn<Bf16, 1> bf_scale;
    pipe_sync();
    TLOAD(packed, codes);
    TLOAD(bf_scale, scale);
    TSTORE(gm_codes, packed);
    TSTORE(gm_scale, bf_scale);
    pipe_sync();
}
}  // namespace

void prepare_cache_shard(
    float *partial, float *rotation, Bf16 *gamma, float *scratch, uint8_t *shard, unsigned rank, unsigned pe,
    const wse::BlockGroup &block
) {
    const unsigned row = rank / ShardsPerToken;
    const unsigned offset = kChunk * pe;
    const unsigned channel = CodeBytes * (rank % ShardsPerToken) + offset;
    auto *raw = partial + kWidth * row;

    RmsScalar inverse;
    CacheColumn<float> input, values, weight, unit, scaled;
    CacheColumn<Bf16> rounded, gamma_bf16, normalized;
    rms_inverse(inverse, raw, scratch, pe, block);
    ChunkMem<float> x(raw + channel);
    ChunkMem<Bf16> gamma_mem(gamma + offset);
    TLOAD(input, x);
    TLOAD(gamma_bf16, gamma_mem);
    TCVT(rounded, input);
    TCVT(values, rounded);
    TCVT(weight, gamma_bf16);
    TCOLEXPANDMUL(unit, values, inverse);
    TMUL(scaled, unit, weight);
    TCVT(normalized, scaled);

    auto *codes = reinterpret_cast<Fp8 *>(shard) + offset;
    auto *scale = reinterpret_cast<Bf16 *>(shard + CodeBytes) + pe;
    if (channel >= kTailStart) {
        CacheColumn<Bf16> rotated;
        rotate_cache_tail(rotated, normalized, rotation + 64 * row + channel - kTailStart);
        quant_group(rotated, codes, scale);
    } else {
        quant_group(normalized, codes, scale);
    }
}
}  // namespace dsv41_cache

extern "C" void kernel_entry(int64_t *args) {
    using namespace dsv41_cache;
    const auto &local = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &publication = *reinterpret_cast<const Tensor *>(args[1]);
    auto *arena = reinterpret_cast<uint8_t *>(local.buffer.addr) + local.start_offset;
    auto *published = reinterpret_cast<uint8_t *>(publication.buffer.addr) + publication.start_offset;
    const unsigned rank = args[2];
    const unsigned pe = get_pe_id();
    const auto block = wse::init_block_group(args);
    prepare_cache_shard(
        reinterpret_cast<float *>(arena + Partial), reinterpret_cast<float *>(arena + Rotation),
        reinterpret_cast<Bf16 *>(arena + Gamma), reinterpret_cast<float *>(arena + RmsScratch), arena + Shard, rank, pe,
        block
    );
    publish_cache_shard(arena + Shard, published + rank * GmShardStride, pe);
}
