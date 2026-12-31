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
#include "tensor.h"
#include "intrinsic.h"
#include "../../../../kernels/incore/kernel.h"

#include <pto/pto-inst.hpp>
#include "../../../../kernels/incore/kernel.h"

namespace dsv41_cache {
using namespace pto;
using Fp8 = __fp8_e4m3;
using Bf16 = __bf16;

constexpr unsigned kChunk = 32;
constexpr unsigned kWidth = 512;
constexpr unsigned kTailStart = 448;

// A column uses one 128 B M32 cell. Narrow types have padded columns.
template <class T, int ValidRows = kChunk>
using CacheColumn = VecTileM32<T, kChunk, 128 / (kChunk * sizeof(T)), ValidRows, 1>;
template <class T>
using ChunkMem = global_tensor<T, RowMajor<kChunk, 1>>;

// The cache rounds max(abs(x), 1e-4) / 448 up to E8M0 but stores the
// corresponding BF16 value, so a window record retains its 544-byte layout.
inline void quant_group(CacheColumn<Bf16> &input, Fp8 *codes, Bf16 *scale_out) {
    CacheColumn<float> values, magnitude, divided, lower, clipped;
    CacheColumn<float, 1> maximum, bounded, raw_scale, scale;
    CacheColumn<__fp8_e8m0, 1> encoded;
    CacheColumn<Bf16, 1> bf_scale;
    CacheColumn<Fp8> packed;
    TCVT(values, input);
    TABS(magnitude, values);
    TCOLMAX(maximum, magnitude);
    TMAXS(bounded, maximum, 1e-4f);
    TMULS(raw_scale, bounded, 1.f / 448.f);
    TCVT<LINX_RUP>(encoded, raw_scale);
    TCVT(scale, encoded);
    TCOLEXPANDDIV(divided, values, scale);
    TMAXS(lower, divided, -448.f);
    TMINS(clipped, lower, 448.f);
    TCVT(packed, clipped);
    TCVT(bf_scale, scale);

    ChunkMem<Fp8> code_mem(codes);
    global_tensor<Bf16, RowMajor<1, 1>> scale_mem(scale_out);
    TSTORE(code_mem, packed);
    TSTORE(scale_mem, bf_scale);
}
}  // namespace dsv41_cache

#include "../../../../kernels/incore/kernel.h"

namespace {
using namespace pto;
using namespace dsv41_cache;
using RmsScalar = CacheColumn<float, 1>;
template <class T>
using RmsBlock = VecTileM32<T, kChunk, kChunk, 4, kChunk>;

void rms_inverse(RmsScalar &inverse, const float *raw, unsigned pe, float rms_epsilon) {
    RmsBlock<float> input, values, squares;
    RmsBlock<Bf16> rounded;
    VecTileM32<float, kChunk, kChunk, 4, 1> row_sums;
    CacheColumn<float, 4> sums;
    global_tensor<float, RowMajor<4, kChunk>> source(raw + 128 * pe);
    TLOAD(input, source);
    TCVT(rounded, input);
    TCVT(values, rounded);
    TMUL(squares, values, values);
    TROWSUM(row_sums, squares);
    // Compact the four valid row sums before the column reduction.
    TCVT(sums, row_sums);

    RmsScalar local_sum, pe0, pe1, pe2, pe3;
    TCOLSUM(local_sum, sums);
    // Each PE publishes its partial to a separate shared Tile.
    SharedTile<RmsScalar> partial0, partial1, partial2, partial3;
    TMOV<8>(partial0, local_sum);
    TMOV<4>(partial1, local_sum);
    TMOV<2>(partial2, local_sum);
    TMOV<1>(partial3, local_sum);
    TMOV(pe0, partial0);
    TMOV(pe1, partial1);
    TMOV(pe2, partial2);
    TMOV(pe3, partial3);

    // Preserve the FP32 accumulation order for every PE.
    RmsScalar first_two, first_three, sum;
    TADD(first_two, pe0, pe1);
    TADD(first_three, first_two, pe2);
    TADD(sum, first_three, pe3);

    RmsScalar mean, shifted, root, one;
    TMULS(mean, sum, 1.f / kWidth);
    TADDS(shifted, mean, rms_epsilon);
    TSQRT(root, shifted);
    TEXPANDS(one, 1.f);
    TDIV(inverse, one, root);
}

void rotate_cache_tail(CacheColumn<Bf16> &output, CacheColumn<Bf16> &input, const float *rotation) {
    CacheColumn<uint32_t> controls;
    CubeTileM32<uint32_t, kChunk, 1> lane, odd;
    CacheColumn<float> values, angles, swapped_angles, swapped_values, cosine, sine, predicate;
    CacheColumn<float> direct, cross, even_result, odd_result;
    PredicateTile<CacheColumn<float>> odd_lane;
    ChunkMem<float> rotation_mem(rotation);
    TLOAD(angles, rotation_mem);
    TCVT(values, input);
    TEXPANDS(controls, 1u);
    // Select the adjacent lane in each even/odd pair of the 32-lane cell.
    constexpr uint64_t xor_partner = 2ull | (4ull << 8);
    TSHUF(swapped_angles, angles, controls, xor_partner);
    TSHUF(swapped_values, values, controls, xor_partner);

    dsv41::indices::row_indices(lane);
    TANDS(odd, lane, 1u);
    CacheColumn<float> parity;
    TCVT(parity, odd);
    TCMPS<CmpMode::NE>(odd_lane, parity, 0.f);
    cosine = angles;
    sine = swapped_angles;
    TSEL(cosine, odd_lane, swapped_angles, cosine);
    TSEL(sine, odd_lane, angles, sine);
    TMUL(direct, values, cosine);
    TMUL(cross, swapped_values, sine);
    TSUB(even_result, direct, cross);
    TADD(odd_result, direct, cross);
    TSEL(even_result, odd_lane, odd_result, even_result);
    TCVT(output, even_result);
}
}  // namespace

namespace dsv41 {
void prepare_cache_shard(
    unsigned rank, unsigned pe, const float *raw, const float *rotation, const Bf16 *gamma_ptr, uint8_t *shard,
    float rms_epsilon
) {
    const unsigned offset = kChunk * pe;
    const unsigned channel = 128 * (rank % 4) + offset;

    RmsScalar inverse;
    CacheColumn<float> input, values, gamma, unit, scaled;
    CacheColumn<Bf16> rounded, weight, normalized;
    rms_inverse(inverse, raw, pe, rms_epsilon);
    ChunkMem<const float> x(raw + channel);
    ChunkMem<const Bf16> gamma_mem(gamma_ptr + offset);
    TLOAD(input, x);
    TLOAD(weight, gamma_mem);
    TCVT(rounded, input);
    TCVT(values, rounded);
    TCVT(gamma, weight);
    TCOLEXPANDMUL(unit, values, inverse);
    TMUL(scaled, unit, gamma);
    TCVT(normalized, scaled);

    auto *codes = reinterpret_cast<Fp8 *>(shard) + offset;
    auto *scale = reinterpret_cast<Bf16 *>(shard + 128) + pe;
    if (channel >= kTailStart) {
        CacheColumn<Bf16> rotated;
        rotate_cache_tail(rotated, normalized, rotation + (channel - kTailStart));
        quant_group(rotated, codes, scale);
    } else {
        quant_group(normalized, codes, scale);
    }
}

}  // namespace dsv41
extern "C" void kernel_entry(int64_t *args) {
    auto tensor = [&](unsigned index) -> const Tensor & {
        return *reinterpret_cast<const Tensor *>(args[index]);
    };
    auto bytes = [&](unsigned index) {
        const auto &t = tensor(index);
        return reinterpret_cast<uint8_t *>(t.buffer.addr) + t.start_offset * get_element_size(t.dtype);
    };
    const unsigned rank = args[4], pe = get_pe_id();
    const auto rms_epsilon = __builtin_bit_cast(float, static_cast<uint32_t>(args[5]));
    operator_linx::invoke(args, [&] {
        if (rank / 4 >= static_cast<unsigned>(args[6])) return;
        const auto &sum = tensor(0);
        constexpr unsigned row_bytes = dsv41_cache::kWidth * sizeof(float);
        const bool tail = rank % 4 == 3;
        if (sum.nbytes() != row_bytes) {
            // The two same-root views jointly authorize the complete contiguous RMS input.
            const auto &second = tensor(1);
            if (tail || sum.dtype != second.dtype || sum.buffer.addr != second.buffer.addr ||
                sum.buffer.size != second.buffer.size || !sum.is_contiguous || !second.is_contiguous ||
                sum.nbytes() != row_bytes / 2 || second.nbytes() != row_bytes / 2 ||
                bytes(0) + row_bytes / 2 != bytes(1))
                __builtin_trap();
        }
        dsv41::prepare_cache_shard(
            rank, pe, reinterpret_cast<const float *>(bytes(0)),
            tail ? reinterpret_cast<const float *>(bytes(1)) : nullptr, reinterpret_cast<const Bf16 *>(bytes(2)),
            bytes(3), rms_epsilon
        );
    });
    pipe_sync();
}
