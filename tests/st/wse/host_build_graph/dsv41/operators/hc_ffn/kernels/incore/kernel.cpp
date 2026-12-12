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
#include "tensor.h"
#include "../../../common/allreduce/inplace.h"

namespace mhc_ref {

using BF = __bf16;

constexpr unsigned kTokenCount = 8;
constexpr unsigned kStreamCount = 4;
constexpr unsigned kHiddenSize = 5120;
constexpr unsigned kTileWidth = 32;
constexpr unsigned kMixCount = 24;

constexpr unsigned kStatSlots = 32;
constexpr unsigned kStatMixes = 0;
constexpr unsigned kStatSumSqZ = 24;
constexpr unsigned kStatSumSqY = 25;
constexpr float kRmsEpsilon = 1e-20f;
constexpr float kSinkhornEpsilon = 1e-6f;
constexpr unsigned kSinkhornPasses = 20;

constexpr unsigned kOwnerCount = 80;

template <class T, unsigned C>
using TileRow = pto::Tile<pto::Location::Vec, T, 32, 1, pto::BLayout::CubeM32, C, 1>;
template <class T, unsigned C>
using GlobalRow = pto::global_tensor<T, pto::RowMajor<C, 1>>;

using ScalarSlot = pto::Tile<pto::Location::Vec, float, 32, 1, pto::BLayout::CubeM32, 1, 1>;

static float tile_sqrt(float x, float *scratch) {
    *scratch = x;
    GlobalRow<float, 1> mem(scratch);
    ScalarSlot a, b;
    pto::TLOAD(a, mem);
    pto::TSQRT(b, a);
    pto::TSTORE(mem, b);
    return *reinterpret_cast<volatile float *>(scratch);
}

[[maybe_unused]] static float tile_exp(float x, float *scratch) {
    *scratch = x;
    GlobalRow<float, 1> mem(scratch);
    ScalarSlot a, b;
    pto::TLOAD(a, mem);
    pto::TEXP(b, a);
    pto::TSTORE(mem, b);
    return *reinterpret_cast<volatile float *>(scratch);
}

template <unsigned C>
static float tile_row_sum(TileRow<float, C> &v, float *scratch) {
    ScalarSlot total;
    GlobalRow<float, 1> dest(scratch);
    pto::TCOLSUM(total, v);
    pto::TSTORE(dest, total);
    return *reinterpret_cast<volatile float *>(scratch);
}

struct Args {
    uint64_t handles, residual, attention, coeff, fn, scale, bias, gamma;
    uint64_t z, work, statistics, ffn_coeff, norm;
    uint64_t replicated;
};

static uint64_t address(int64_t descriptor) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(descriptor);
    return tensor.buffer.addr + tensor.start_offset;
}
static Args decode(const int64_t *args) {
    return {address(args[0]),  address(args[1]),
            address(args[2]),  address(args[3]),
            address(args[4]),  address(args[5]),
            address(args[6]),  address(args[7]),
            address(args[8]),  address(args[9]),
            address(args[10]), address(args[11]),
            address(args[12]), static_cast<uint64_t>(args[13])};
}
static peer::Group stats_group(const Args &args, unsigned rank) {
    constexpr unsigned bytes = kTokenCount * kStatSlots * sizeof(float);
    return {
        reinterpret_cast<uint8_t *>(args.statistics),
        reinterpret_cast<uint8_t *>(args.handles),
        bytes,
        bytes,
        rank,
        kOwnerCount};
}
static void clear_contribution_row(float *stats_row) {
    TileRow<float, kTileWidth> zero;
    pto::TEXPANDS(zero, 0.f);
    GlobalRow<float, kTileWidth> dest(stats_row);
    pto::TSTORE(dest, zero);
}

static void scale_input_stream(BF *source, float weight, TileRow<float, kTileWidth> &result) {
    GlobalRow<BF, kTileWidth> memory(source);
    TileRow<BF, kTileWidth> raw;
    TileRow<float, kTileWidth> value;
    pto::TLOAD(raw, memory);
    pto::TCVT(value, raw);
    pto::TMULS(result, value, weight);
}

struct LocalSums {
    float sum_sq_z_flat;
    float sum_sq_y;
};

static void hc_pre_tile(
    BF *z, unsigned block, unsigned stream_stride, const float *mix_coefficients, BF *y_block, float *scratch,
    LocalSums &sums
) {
    TileRow<BF, kTileWidth> z_raw0, z_raw1, z_raw2, z_raw3, y_bf16;
    TileRow<float, kTileWidth> x0, x1, x2, x3, weighted0, weighted1, weighted2, weighted3;
    TileRow<float, kTileWidth> sum01, sum012, y_fp32, y_upcast, y_squared;
    GlobalRow<BF, kTileWidth> source0(z + block), source1(z + stream_stride + block),
        source2(z + 2 * stream_stride + block), source3(z + 3 * stream_stride + block), y_dest(y_block);
    pto::TLOAD(z_raw0, source0);
    pto::TLOAD(z_raw1, source1);
    pto::TLOAD(z_raw2, source2);
    pto::TLOAD(z_raw3, source3);
    pto::TCVT(x0, z_raw0);
    pto::TCVT(x1, z_raw1);
    pto::TCVT(x2, z_raw2);
    pto::TCVT(x3, z_raw3);

    pto::TMULS(weighted0, x0, mix_coefficients[0]);
    pto::TMULS(weighted1, x1, mix_coefficients[1]);
    pto::TMULS(weighted2, x2, mix_coefficients[2]);
    pto::TMULS(weighted3, x3, mix_coefficients[3]);
    pto::TADD(sum01, weighted0, weighted1);
    pto::TADD(sum012, sum01, weighted2);
    pto::TADD(y_fp32, sum012, weighted3);

    pto::TCVT(y_bf16, y_fp32);
    pto::TSTORE(y_dest, y_bf16);
    pto::TCVT(y_upcast, y_bf16);
    pto::TMUL(y_squared, y_upcast, y_upcast);
    sums.sum_sq_y += tile_row_sum<kTileWidth>(y_squared, scratch);

    TileRow<float, kTileWidth> sq0, sq1, sq2, sq3, sq01, sq23, sq_all;
    pto::TMUL(sq0, x0, x0);
    pto::TMUL(sq1, x1, x1);
    pto::TMUL(sq2, x2, x2);
    pto::TMUL(sq3, x3, x3);
    pto::TADD(sq01, sq0, sq1);
    pto::TADD(sq23, sq2, sq3);
    pto::TADD(sq_all, sq01, sq23);
    sums.sum_sq_z_flat += tile_row_sum<kTileWidth>(sq_all, scratch);
}

template <unsigned KTile, unsigned KTotal, unsigned InputStride>
static void cube_mixes_full(const BF *z_all, const float *packed_weights, float *stats_out) {
    static_assert(KTotal % KTile == 0);
    constexpr auto opt = pto::fixp::Options<pto::FixpAttr::keep_acc()>{};
    pto::CubeTileM32<BF, 8, KTile> a;
    pto::CubeTileN8<float, KTile, 32> b;
    pto::CubeAccumulatorM32<float, 8, 32> acc, next;
    pto::global_tensor<BF, pto::RowMajor<8, InputStride>> x0(const_cast<BF *>(z_all));
    pto::global_tensor<float, pto::RowMajor<KTile, 32>> w0(const_cast<float *>(packed_weights));
    pto::TLOAD(a, x0);
    pto::TLOAD(b, w0);
    pto::TMATMUL(acc, a, b, opt.raw_acc());
    auto *previous = &acc;
    for (unsigned k = KTile; k < KTotal; k += KTile) {
        pto::global_tensor<BF, pto::RowMajor<8, InputStride>> ak(const_cast<BF *>(z_all + k));
        pto::global_tensor<float, pto::RowMajor<KTile, 32>> bk(const_cast<float *>(packed_weights + k * 32));
        pto::TLOAD(a, ak);
        pto::TLOAD(b, bk);
        auto *destination = previous == &acc ? &next : &acc;
        pto::TMATMUL_ACC(*destination, *previous, a, b, opt.raw_acc().acc_hint());
        previous = destination;
    }
    pto::global_tensor<float, pto::RowMajor<8, 32>> dst(stats_out);
    pto::TSTORE(dst, *previous);
}

static void normalize_tile(const BF *y_block, BF *gamma_block, float inv_rms, BF *dst_block, float *scratch) {
    (void)scratch;
    TileRow<BF, kTileWidth> y_raw, gamma_raw, out_bf16;
    TileRow<float, kTileWidth> y_fp32, gamma_fp32, scaled, product;
    GlobalRow<BF, kTileWidth> source(y_block), gamma_source(gamma_block), dest(dst_block);
    pto::TLOAD(y_raw, source);
    pto::TCVT(y_fp32, y_raw);
    pto::TLOAD(gamma_raw, gamma_source);
    pto::TCVT(gamma_fp32, gamma_raw);
    pto::TMULS(scaled, y_fp32, inv_rms);
    pto::TMUL(product, scaled, gamma_fp32);
    pto::TCVT(out_bf16, product);
    pto::TSTORE(dest, out_bf16);
}

using Vec4c = pto::Tile<pto::Location::Vec, float, 32, 1, pto::BLayout::CubeM32, 4, 1>;

using RowSum1 [[maybe_unused]] = pto::Tile<pto::Location::Vec, float, 32, 1, pto::BLayout::CubeM32, 1, 1>;
using G4c = GlobalRow<float, 4>;

static float vec4c_sum(Vec4c &v, float *scratch) {
    G4c mem(scratch);
    pto::TSTORE(mem, v);
    return scratch[0] + scratch[1] + scratch[2] + scratch[3];
}
static float vec4c_max(Vec4c &v, float *scratch) {
    G4c mem(scratch);
    pto::TSTORE(mem, v);
    float m = scratch[0];
    for (unsigned i = 1; i < 4; i++)
        if (scratch[i] > m) m = scratch[i];
    return m;
}

static void sigmoid4(Vec4c &dst, Vec4c &z, float num, Vec4c &one) {
    Vec4c neg, e, den, numv;
    pto::TMULS(neg, z, -1.f);
    pto::TEXP(e, neg);
    pto::TADD(den, e, one);
    pto::TMULS(numv, one, num);
    pto::TDIV(dst, numv, den);
}

static void sink_softmax_row(Vec4c &r, float *scratch) {
    float mx = vec4c_max(r, scratch);
    Vec4c mxb, d, e, sumb, t;
    pto::TEXPANDS(mxb, mx);
    pto::TSUB(d, r, mxb);
    pto::TEXP(e, d);
    float sum = vec4c_sum(e, scratch);
    pto::TEXPANDS(sumb, sum);
    pto::TDIV(t, e, sumb);
    pto::TADDS(r, t, kSinkhornEpsilon);
}

static void sink_row_norm1(Vec4c &r, float *scratch) {
    float sum = vec4c_sum(r, scratch) + kSinkhornEpsilon;
    Vec4c bcast;
    pto::TEXPANDS(bcast, sum);
    pto::TDIV(r, r, bcast);
}

static void sink_col_norm4(Vec4c &r0, Vec4c &r1, Vec4c &r2, Vec4c &r3) {
    Vec4c s01, s012, csum, ce;
    pto::TADD(s01, r0, r1);
    pto::TADD(s012, s01, r2);
    pto::TADD(csum, s012, r3);
    pto::TADDS(ce, csum, kSinkhornEpsilon);
    pto::TDIV(r0, r0, ce);
    pto::TDIV(r1, r1, ce);
    pto::TDIV(r2, r2, ce);
    pto::TDIV(r3, r3, ce);
}

static void sinkhorn_rows(Vec4c &r0, Vec4c &r1, Vec4c &r2, Vec4c &r3, float *scratch) {
    sink_softmax_row(r0, scratch);
    sink_softmax_row(r1, scratch);
    sink_softmax_row(r2, scratch);
    sink_softmax_row(r3, scratch);
    sink_col_norm4(r0, r1, r2, r3);
    for (unsigned pass = 1; pass < kSinkhornPasses; ++pass) {
        sink_row_norm1(r0, scratch);
        sink_row_norm1(r1, scratch);
        sink_row_norm1(r2, scratch);
        sink_row_norm1(r3, scratch);
        sink_col_norm4(r0, r1, r2, r3);
    }
}

#ifndef MHC_FINALIZE_VEC
#define MHC_FINALIZE_VEC 1
#endif
#if MHC_FINALIZE_VEC
static void finalize_coefficients(
    const float *v, float sum_sq_z, const float *scales, const float *bias, float *scratch, float *stage, float *out24
) {
    (void)stage;

    const float inv = 1.f / tile_sqrt(sum_sq_z * (1.f / (kStreamCount * kHiddenSize)) + kRmsEpsilon, scratch);
    float *vp = const_cast<float *>(v);
    float *bp = const_cast<float *>(bias);

    {
        G4c vx(vp + 0), bx(bp + 0), ox(out24 + 0);
        Vec4c vb, bb, z1, z, one, sig, sig_eps;
        pto::TEXPANDS(one, 1.f);
        pto::TLOAD(vb, vx);
        pto::TLOAD(bb, bx);
        pto::TMULS(z1, vb, inv);
        pto::TMULS(z, z1, scales[0]);
        pto::TADD(z, z, bb);
        sigmoid4(sig, z, 1.f, one);
        pto::TADDS(sig_eps, sig, kSinkhornEpsilon);
        pto::TSTORE(ox, sig_eps);
    }

    {
        G4c vx(vp + 4), bx(bp + 4), ox(out24 + 4);
        Vec4c vb, bb, z1, z, one, sig;
        pto::TEXPANDS(one, 1.f);
        pto::TLOAD(vb, vx);
        pto::TLOAD(bb, bx);
        pto::TMULS(z1, vb, inv);
        pto::TMULS(z, z1, scales[1]);
        pto::TADD(z, z, bb);
        sigmoid4(sig, z, 2.f, one);
        pto::TSTORE(ox, sig);
    }

    {
        G4c m0(vp + 8), m1(vp + 12), m2(vp + 16), m3(vp + 20);
        G4c b0(bp + 8), b1(bp + 12), b2(bp + 16), b3(bp + 20);
        Vec4c r0, r1, r2, r3;
        Vec4c t1, t2;

        pto::TLOAD(t1, m0);
        pto::TMULS(t2, t1, inv);
        pto::TMULS(t1, t2, scales[2]);
        pto::TLOAD(t2, b0);
        pto::TADD(r0, t1, t2);
        pto::TLOAD(t1, m1);
        pto::TMULS(t2, t1, inv);
        pto::TMULS(t1, t2, scales[2]);
        pto::TLOAD(t2, b1);
        pto::TADD(r1, t1, t2);
        pto::TLOAD(t1, m2);
        pto::TMULS(t2, t1, inv);
        pto::TMULS(t1, t2, scales[2]);
        pto::TLOAD(t2, b2);
        pto::TADD(r2, t1, t2);
        pto::TLOAD(t1, m3);
        pto::TMULS(t2, t1, inv);
        pto::TMULS(t1, t2, scales[2]);
        pto::TLOAD(t2, b3);
        pto::TADD(r3, t1, t2);

        sinkhorn_rows(r0, r1, r2, r3, scratch);
        G4c o0(out24 + 8), o1(out24 + 12), o2(out24 + 16), o3(out24 + 20);
        pto::TSTORE(o0, r0);
        pto::TSTORE(o1, r1);
        pto::TSTORE(o2, r2);
        pto::TSTORE(o3, r3);
    }
}
#else
static void finalize_coefficients(
    const float *v, float sum_sq_z, const float *scales, const float *bias, float *scratch, float *stage, float *out24
) {
    (void)stage;

    const float inv = 1.f / tile_sqrt(sum_sq_z * (1.f / (kStreamCount * kHiddenSize)) + kRmsEpsilon, scratch);

    for (unsigned n = 0; n < kMixCount; ++n) {
        unsigned scale_index = n < 4 ? 0 : (n < 8 ? 1 : 2);
        float z = v[n] * inv * scales[scale_index] + bias[n];
        out24[n] = n < 8 ? (n < 4 ? 1.f : 2.f) / (1.f + tile_exp(-z, scratch)) + (n < 4 ? kSinkhornEpsilon : 0.f) : z;
    }

    for (unsigned row = 0; row < kStreamCount; ++row) {
        float *comb_row = out24 + 8 + 4 * row;
        float row_max = comb_row[0], denom = 0;
        for (unsigned j = 1; j < kStreamCount; ++j)
            if (comb_row[j] > row_max) row_max = comb_row[j];
        for (unsigned j = 0; j < kStreamCount; ++j) {
            comb_row[j] = tile_exp(comb_row[j] - row_max, scratch);
            denom += comb_row[j];
        }
        for (unsigned j = 0; j < kStreamCount; ++j)
            comb_row[j] = comb_row[j] / denom + kSinkhornEpsilon;
    }

    for (unsigned pass = 0; pass < kSinkhornPasses; ++pass) {
        if (pass)
            for (unsigned row = 0; row < kStreamCount; ++row) {
                float *comb_row = out24 + 8 + 4 * row;
                float denom = comb_row[0] + comb_row[1] + comb_row[2] + comb_row[3] + kSinkhornEpsilon;
                for (unsigned j = 0; j < kStreamCount; ++j)
                    comb_row[j] /= denom;
            }
        for (unsigned col = 0; col < kStreamCount; ++col) {
            float *comb_col = out24 + 8 + col;
            float denom = comb_col[0] + comb_col[4] + comb_col[8] + comb_col[12] + kSinkhornEpsilon;
            for (unsigned row = 0; row < kStreamCount; ++row)
                comb_col[4 * row] /= denom;
        }
    }
}
#endif

}  // namespace mhc_ref

extern "C" void post_and_mix_ffn(int64_t *native_args) {
    using namespace mhc_ref;
    const Args args = decode(native_args);
    const unsigned core_rank = native_args[14], pe_index = get_pe_id();
    const unsigned column_first = 64 * core_rank, column_count = 64;
    if (core_rank >= kOwnerCount) return;

    float *scratch = reinterpret_cast<float *>(args.work) + 128 * pe_index;

    LocalSums saved_sums[2] = {{0.f, 0.f}, {0.f, 0.f}};

    for (unsigned token = (2 * pe_index); token < (2 * pe_index) + 2; ++token) {
        float *stats_row = reinterpret_cast<float *>(args.statistics) + kStatSlots * token;
        clear_contribution_row(stats_row);

        const float *mix_coefficients = reinterpret_cast<float *>(args.coeff) + kMixCount * token;

        const bool replicated = args.replicated != 0;
        const unsigned input_stride = replicated ? kHiddenSize : column_count;
        const unsigned input_col0 = replicated ? column_first : 0;
        BF *attention_row = reinterpret_cast<BF *>(args.attention) + token * input_stride + input_col0;
        BF *residual = reinterpret_cast<BF *>(args.residual) + kStreamCount * token * input_stride + input_col0;
        BF *z = reinterpret_cast<BF *>(args.z) + kStreamCount * token * column_count;
        LocalSums sums = {0.f, 0.f};

        for (unsigned block = 0; block < column_count; block += kTileWidth) {
            TileRow<BF, kTileWidth> post_raw;
            TileRow<float, kTileWidth> post_att;
            GlobalRow<BF, kTileWidth> attention_source(attention_row + block);
            pto::TLOAD(post_raw, attention_source);
            pto::TCVT(post_att, post_raw);
            for (unsigned out_stream = 0; out_stream < kStreamCount; ++out_stream) {
                TileRow<float, kTileWidth> a0, a1, a2, a3;
                TileRow<float, kTileWidth> sum01, sum012, sum4, weighted, output;

                scale_input_stream(residual + block, mix_coefficients[8 + out_stream], a0);
                scale_input_stream(residual + input_stride + block, mix_coefficients[12 + out_stream], a1);
                scale_input_stream(residual + 2 * input_stride + block, mix_coefficients[16 + out_stream], a2);
                scale_input_stream(residual + 3 * input_stride + block, mix_coefficients[20 + out_stream], a3);
                pto::TADD(sum01, a0, a1);
                pto::TADD(sum012, sum01, a2);
                pto::TADD(sum4, sum012, a3);

                pto::TMULS(weighted, post_att, mix_coefficients[4 + out_stream]);
                pto::TADD(output, weighted, sum4);
                pto::TCVT(post_raw, output);
                GlobalRow<BF, kTileWidth> z_dest(z + out_stream * column_count + block);
                pto::TSTORE(z_dest, post_raw);
            }

            BF *y_dest = reinterpret_cast<BF *>(args.norm) + token * column_count + block;
            hc_pre_tile(z, block, column_count, mix_coefficients, y_dest, scratch, sums);
        }

        saved_sums[token - (2 * pe_index)] = sums;
    }

    wse::init_block_group(native_args).sync();
    const BF *z_all = reinterpret_cast<BF *>(args.z);
    const float *all_weights = reinterpret_cast<float *>(args.fn);
    float *gemm_out = reinterpret_cast<float *>(args.work) + 512;
    cube_mixes_full<64, 256, 256>(z_all, all_weights, gemm_out);

    for (unsigned token = (2 * pe_index); token < (2 * pe_index) + 2; ++token) {
        float *stats_row = reinterpret_cast<float *>(args.statistics) + kStatSlots * token;
        float *gemm_row = gemm_out + kStatSlots * token;
        TileRow<float, kTileWidth> row;
        GlobalRow<float, kTileWidth> src(gemm_row), dst(stats_row);
        pto::TLOAD(row, src);
        pto::TSTORE(dst, row);
        stats_row[kStatSumSqZ] = saved_sums[token - (2 * pe_index)].sum_sq_z_flat;
        stats_row[kStatSumSqY] = saved_sums[token - (2 * pe_index)].sum_sq_y;
    }
    stats_group(args, core_rank)
        .publish(
            reinterpret_cast<float *>(args.statistics) + 2 * kStatSlots * pe_index, 2 * kStatSlots * sizeof(float)
        );
}

extern "C" void reduce_ffn_stats(int64_t *native_args) {
    using namespace mhc_ref;
    const Args args = decode(native_args);
    const unsigned core_rank = native_args[14], pe_index = get_pe_id();
    if (core_rank >= kOwnerCount) return;
    const peer::Group lane_group = stats_group(args, core_rank);
    allreduce::Fp32View<2, kStatSlots, kStatSlots> view2{
        reinterpret_cast<float *>(args.statistics) + 2 * kStatSlots * pe_index};
    allreduce::sum_inplace<2, kStatSlots, kStatSlots, kOwnerCount>(
        lane_group, view2, native_args[15] == 1 ? allreduce::Phase::Reduce : allreduce::Phase::Gather
    );
}

extern "C" void normalize_ffn_owner(int64_t *native_args) {
    using namespace mhc_ref;
    const Args args = decode(native_args);
    const unsigned core_rank = native_args[14], pe_index = get_pe_id();
    const unsigned column_first = 64 * core_rank, column_count = 64;
    if (core_rank >= kOwnerCount) return;
    float *scratch = reinterpret_cast<float *>(args.work) + 128 * pe_index;
    for (unsigned token = (2 * pe_index); token < (2 * pe_index) + 2; ++token) {
        float *stats_row = reinterpret_cast<float *>(args.statistics) + kStatSlots * token;
        const float inv_rms = 1.f / tile_sqrt(stats_row[kStatSumSqY] / kHiddenSize + kRmsEpsilon, scratch);
        for (unsigned block = 0; block < column_count; block += kTileWidth) {
            BF *shard = reinterpret_cast<BF *>(args.norm) + token * column_count + block;
            normalize_tile(shard, reinterpret_cast<BF *>(args.gamma) + column_first + block, inv_rms, shard, scratch);
        }

        float *coef_stage = reinterpret_cast<float *>(args.work) + 512 + 64 * pe_index;
        finalize_coefficients(
            stats_row, stats_row[kStatSumSqZ], reinterpret_cast<float *>(args.scale),
            reinterpret_cast<float *>(args.bias), scratch, coef_stage,
            reinterpret_cast<float *>(args.ffn_coeff) + kMixCount * token
        );
    }
}

extern "C" void kernel_entry(int64_t *args) {
    switch (args[15]) {
    case 0:
        post_and_mix_ffn(args);
        break;
    case 1:
    case 2:
        reduce_ffn_stats(args);
        break;
    case 3:
        normalize_ffn_owner(args);
        break;
    default:
        __builtin_trap();
    }
}
