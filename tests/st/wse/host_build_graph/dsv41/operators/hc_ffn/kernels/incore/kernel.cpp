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
#include "../../../../common/allreduce/inplace.h"
using namespace pto;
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
using TileRow = Tile<Location::Vec, T, 32, 1, BLayout::CubeM32, C, 1>;
template <class T, unsigned C>
using GlobalRow = global_tensor<T, RowMajor<C, 1>>;

using ScalarSlot = Tile<Location::Vec, float, 32, 1, BLayout::CubeM32, 1, 1>;

static float tile_sqrt(float x, float *scratch) {
    *scratch = x;
    GlobalRow<float, 1> mem(scratch);
    ScalarSlot a, b;
    TLOAD(a, mem);
    TSQRT(b, a);
    TSTORE(mem, b);
    return *reinterpret_cast<volatile float *>(scratch);
}

[[maybe_unused]] static float tile_exp(float x, float *scratch) {
    *scratch = x;
    GlobalRow<float, 1> mem(scratch);
    ScalarSlot a, b;
    TLOAD(a, mem);
    TEXP(b, a);
    TSTORE(mem, b);
    return *reinterpret_cast<volatile float *>(scratch);
}

template <unsigned C>
static float tile_row_sum(TileRow<float, C> &v, float *scratch) {
    ScalarSlot total;
    GlobalRow<float, 1> dest(scratch);
    TCOLSUM(total, v);
    TSTORE(dest, total);
    return *reinterpret_cast<volatile float *>(scratch);
}

static void clear_contribution_row(float *stats_row) {
    TileRow<float, kTileWidth> zero;
    TEXPANDS(zero, 0.f);
    GlobalRow<float, kTileWidth> dest(stats_row);
    TSTORE(dest, zero);
}

static void scale_input_stream(BF *source, float weight, TileRow<float, kTileWidth> &result) {
    GlobalRow<BF, kTileWidth> memory(source);
    TileRow<BF, kTileWidth> raw;
    TileRow<float, kTileWidth> value;
    TLOAD(raw, memory);
    TCVT(value, raw);
    TMULS(result, value, weight);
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
    TLOAD(z_raw0, source0);
    TLOAD(z_raw1, source1);
    TLOAD(z_raw2, source2);
    TLOAD(z_raw3, source3);
    TCVT(x0, z_raw0);
    TCVT(x1, z_raw1);
    TCVT(x2, z_raw2);
    TCVT(x3, z_raw3);

    TMULS(weighted0, x0, mix_coefficients[0]);
    TMULS(weighted1, x1, mix_coefficients[1]);
    TMULS(weighted2, x2, mix_coefficients[2]);
    TMULS(weighted3, x3, mix_coefficients[3]);
    TADD(sum01, weighted0, weighted1);
    TADD(sum012, sum01, weighted2);
    TADD(y_fp32, sum012, weighted3);

    TCVT(y_bf16, y_fp32);
    TSTORE(y_dest, y_bf16);
    TCVT(y_upcast, y_bf16);
    TMUL(y_squared, y_upcast, y_upcast);
    sums.sum_sq_y += tile_row_sum<kTileWidth>(y_squared, scratch);

    TileRow<float, kTileWidth> sq0, sq1, sq2, sq3, sq01, sq23, sq_all;
    TMUL(sq0, x0, x0);
    TMUL(sq1, x1, x1);
    TMUL(sq2, x2, x2);
    TMUL(sq3, x3, x3);
    TADD(sq01, sq0, sq1);
    TADD(sq23, sq2, sq3);
    TADD(sq_all, sq01, sq23);
    sums.sum_sq_z_flat += tile_row_sum<kTileWidth>(sq_all, scratch);
}

template <unsigned KTile, unsigned KTotal, unsigned InputStride>
static void cube_mixes_full(const BF *z_all, const float *packed_weights, float *stats_out) {
    static_assert(KTotal % KTile == 0);
    constexpr auto opt = fixp::Options<FixpAttr::keep_acc()>{};
    CubeTileM32<BF, 8, KTile> a;
    CubeTileN8<float, KTile, 32> b;
    CubeAccumulatorM32<float, 8, 32> acc;
    global_tensor<BF, RowMajor<8, InputStride>> x0(const_cast<BF *>(z_all));
    global_tensor<float, RowMajor<KTile, 32>> w0(const_cast<float *>(packed_weights));
    TLOAD(a, x0);
    TLOAD(b, w0);
    TMATMUL(acc, a, b, opt.raw_acc());
    for (unsigned k = KTile; k < KTotal; k += KTile) {
        global_tensor<BF, RowMajor<8, InputStride>> ak(const_cast<BF *>(z_all + k));
        global_tensor<float, RowMajor<KTile, 32>> bk(const_cast<float *>(packed_weights + k * 32));
        TLOAD(a, ak);
        TLOAD(b, bk);
        CubeAccumulatorM32<float, 8, 32> next;
        TMATMUL_ACC(next, acc, a, b, opt.raw_acc().acc_hint());
        acc = next;
    }
    global_tensor<float, RowMajor<8, 32>> dst(stats_out);
    TSTORE(dst, acc);
}

static void normalize_tile(const BF *y_block, BF *gamma_block, float inv_rms, BF *dst_block, float *scratch) {
    (void)scratch;
    TileRow<BF, kTileWidth> y_raw, gamma_raw, out_bf16;
    TileRow<float, kTileWidth> y_fp32, gamma_fp32, scaled, product;
    GlobalRow<BF, kTileWidth> source(y_block), gamma_source(gamma_block), dest(dst_block);
    TLOAD(y_raw, source);
    TCVT(y_fp32, y_raw);
    TLOAD(gamma_raw, gamma_source);
    TCVT(gamma_fp32, gamma_raw);
    TMULS(scaled, y_fp32, inv_rms);
    TMUL(product, scaled, gamma_fp32);
    TCVT(out_bf16, product);
    TSTORE(dest, out_bf16);
}

using Vec4c = Tile<Location::Vec, float, 32, 1, BLayout::CubeM32, 4, 1>;

using RowSum1 [[maybe_unused]] = Tile<Location::Vec, float, 32, 1, BLayout::CubeM32, 1, 1>;
using G4c = GlobalRow<float, 4>;

static float vec4c_sum(Vec4c &v, float *scratch) {
    G4c mem(scratch);
    TSTORE(mem, v);
    return scratch[0] + scratch[1] + scratch[2] + scratch[3];
}
static float vec4c_max(Vec4c &v, float *scratch) {
    G4c mem(scratch);
    TSTORE(mem, v);
    float m = scratch[0];
    for (unsigned i = 1; i < 4; i++)
        if (scratch[i] > m) m = scratch[i];
    return m;
}

static void sigmoid4(Vec4c &dst, Vec4c &z, float num, Vec4c &one) {
    Vec4c neg, e, den, numv;
    TMULS(neg, z, -1.f);
    TEXP(e, neg);
    TADD(den, e, one);
    TMULS(numv, one, num);
    TDIV(dst, numv, den);
}

static void sink_softmax_row(Vec4c &r, float *scratch) {
    float mx = vec4c_max(r, scratch);
    Vec4c mxb, d, e, sumb, t;
    TEXPANDS(mxb, mx);
    TSUB(d, r, mxb);
    TEXP(e, d);
    float sum = vec4c_sum(e, scratch);
    TEXPANDS(sumb, sum);
    TDIV(t, e, sumb);
    TADDS(r, t, kSinkhornEpsilon);
}

static void sink_row_norm1(Vec4c &r, float *scratch) {
    float sum = vec4c_sum(r, scratch) + kSinkhornEpsilon;
    Vec4c bcast;
    TEXPANDS(bcast, sum);
    TDIV(r, r, bcast);
}

static void sink_col_norm4(Vec4c &r0, Vec4c &r1, Vec4c &r2, Vec4c &r3) {
    Vec4c s01, s012, csum, ce;
    TADD(s01, r0, r1);
    TADD(s012, s01, r2);
    TADD(csum, s012, r3);
    TADDS(ce, csum, kSinkhornEpsilon);
    TDIV(r0, r0, ce);
    TDIV(r1, r1, ce);
    TDIV(r2, r2, ce);
    TDIV(r3, r3, ce);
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
        TEXPANDS(one, 1.f);
        TLOAD(vb, vx);
        TLOAD(bb, bx);
        TMULS(z1, vb, inv);
        TMULS(z, z1, scales[0]);
        TADD(z, z, bb);
        sigmoid4(sig, z, 1.f, one);
        TADDS(sig_eps, sig, kSinkhornEpsilon);
        TSTORE(ox, sig_eps);
    }

    {
        G4c vx(vp + 4), bx(bp + 4), ox(out24 + 4);
        Vec4c vb, bb, z1, z, one, sig;
        TEXPANDS(one, 1.f);
        TLOAD(vb, vx);
        TLOAD(bb, bx);
        TMULS(z1, vb, inv);
        TMULS(z, z1, scales[1]);
        TADD(z, z, bb);
        sigmoid4(sig, z, 2.f, one);
        TSTORE(ox, sig);
    }

    {
        G4c m0(vp + 8), m1(vp + 12), m2(vp + 16), m3(vp + 20);
        G4c b0(bp + 8), b1(bp + 12), b2(bp + 16), b3(bp + 20);
        Vec4c r0, r1, r2, r3;
        Vec4c t1, t2;

        TLOAD(t1, m0);
        TMULS(t2, t1, inv);
        TMULS(t1, t2, scales[2]);
        TLOAD(t2, b0);
        TADD(r0, t1, t2);
        TLOAD(t1, m1);
        TMULS(t2, t1, inv);
        TMULS(t1, t2, scales[2]);
        TLOAD(t2, b1);
        TADD(r1, t1, t2);
        TLOAD(t1, m2);
        TMULS(t2, t1, inv);
        TMULS(t1, t2, scales[2]);
        TLOAD(t2, b2);
        TADD(r2, t1, t2);
        TLOAD(t1, m3);
        TMULS(t2, t1, inv);
        TMULS(t1, t2, scales[2]);
        TLOAD(t2, b3);
        TADD(r3, t1, t2);

        sinkhorn_rows(r0, r1, r2, r3, scratch);
        G4c o0(out24 + 8), o1(out24 + 12), o2(out24 + 16), o3(out24 + 20);
        TSTORE(o0, r0);
        TSTORE(o1, r1);
        TSTORE(o2, r2);
        TSTORE(o3, r3);
    }
}

}  // namespace mhc_ref
using namespace mhc_ref;

static void post_and_mix_ffn(
    unsigned core_rank, unsigned pe_index, unsigned replicated_input, BF *residual_base, BF *attention_base,
    float *coeff_base, float *fn_base, float *scale_base, float *bias_base, BF *gamma_base, BF *z_base,
    float *work_base, float *statistics_base, float *ffn_coeff_base, BF *norm_base, const wse::BlockGroup &block_group
) {
    using namespace mhc_ref;
    const unsigned column_first = 64 * core_rank, column_count = 64;
    if (core_rank >= kOwnerCount) return;

    float *scratch = work_base + 128 * pe_index;

    LocalSums saved_sums[2] = {{0.f, 0.f}, {0.f, 0.f}};

    for (unsigned token = (2 * pe_index); token < (2 * pe_index) + 2; ++token) {
        float *stats_row = statistics_base + kStatSlots * token;
        clear_contribution_row(stats_row);

        const float *mix_coefficients = coeff_base + kMixCount * token;

        const bool replicated = replicated_input != 0;
        const unsigned input_stride = replicated ? kHiddenSize : column_count;
        const unsigned input_col0 = replicated ? column_first : 0;
        BF *attention_row = attention_base + token * input_stride + input_col0;
        BF *residual = residual_base + kStreamCount * token * input_stride + input_col0;
        BF *z = z_base + kStreamCount * token * column_count;
        LocalSums sums = {0.f, 0.f};

        for (unsigned block = 0; block < column_count; block += kTileWidth) {
            TileRow<BF, kTileWidth> post_raw;
            TileRow<float, kTileWidth> post_att;
            GlobalRow<BF, kTileWidth> attention_source(attention_row + block);
            TLOAD(post_raw, attention_source);
            TCVT(post_att, post_raw);
            for (unsigned out_stream = 0; out_stream < kStreamCount; ++out_stream) {
                TileRow<float, kTileWidth> a0, a1, a2, a3;
                TileRow<float, kTileWidth> sum01, sum012, sum4, weighted, output;

                scale_input_stream(residual + block, mix_coefficients[8 + out_stream], a0);
                scale_input_stream(residual + input_stride + block, mix_coefficients[12 + out_stream], a1);
                scale_input_stream(residual + 2 * input_stride + block, mix_coefficients[16 + out_stream], a2);
                scale_input_stream(residual + 3 * input_stride + block, mix_coefficients[20 + out_stream], a3);
                TADD(sum01, a0, a1);
                TADD(sum012, sum01, a2);
                TADD(sum4, sum012, a3);

                TMULS(weighted, post_att, mix_coefficients[4 + out_stream]);
                TADD(output, weighted, sum4);
                TCVT(post_raw, output);
                GlobalRow<BF, kTileWidth> z_dest(z + out_stream * column_count + block);
                TSTORE(z_dest, post_raw);
            }

            BF *y_dest = norm_base + token * column_count + block;
            hc_pre_tile(z, block, column_count, mix_coefficients, y_dest, scratch, sums);
        }

        saved_sums[token - (2 * pe_index)] = sums;
    }

    block_group.sync();
    const BF *z_all = z_base;
    const float *all_weights = fn_base;
    float *gemm_out = work_base + 512 + 256 * pe_index;
    cube_mixes_full<64, 256, 256>(z_all, all_weights, gemm_out);

    for (unsigned token = (2 * pe_index); token < (2 * pe_index) + 2; ++token) {
        float *stats_row = statistics_base + kStatSlots * token;
        float *gemm_row = gemm_out + kStatSlots * token;
        TileRow<float, kTileWidth> row;
        GlobalRow<float, kTileWidth> src(gemm_row), dst(stats_row);
        TLOAD(row, src);
        TSTORE(dst, row);
        stats_row[kStatSumSqZ] = saved_sums[token - (2 * pe_index)].sum_sq_z_flat;
        stats_row[kStatSumSqY] = saved_sums[token - (2 * pe_index)].sum_sq_y;
    }
}

static void reduce_ffn_stats(
    unsigned core_rank, unsigned pe_index, float *statistics, const peer::Group &lane_group, allreduce::Phase phase
) {
    using namespace mhc_ref;
    if (core_rank >= kOwnerCount) return;
    allreduce::Fp32View<2, kStatSlots, kStatSlots> view2{statistics + 2 * kStatSlots * pe_index};
    allreduce::sum_inplace<2, kStatSlots, kStatSlots, kOwnerCount>(lane_group, view2, phase);
}

static void normalize_ffn_owner(
    unsigned core_rank, unsigned pe_index, unsigned replicated_input, BF *residual_base, BF *attention_base,
    float *coeff_base, float *fn_base, float *scale_base, float *bias_base, BF *gamma_base, BF *z_base,
    float *work_base, float *statistics_base, float *ffn_coeff_base, BF *norm_base, const wse::BlockGroup &block_group
) {
    using namespace mhc_ref;
    const unsigned column_first = 64 * core_rank, column_count = 64;
    if (core_rank >= kOwnerCount) return;
    float *scratch = work_base + 128 * pe_index;
    for (unsigned token = (2 * pe_index); token < (2 * pe_index) + 2; ++token) {
        float *stats_row = statistics_base + kStatSlots * token;
        const float inv_rms = 1.f / tile_sqrt(stats_row[kStatSumSqY] / kHiddenSize + kRmsEpsilon, scratch);
        for (unsigned block = 0; block < column_count; block += kTileWidth) {
            BF *shard = norm_base + token * column_count + block;
            normalize_tile(shard, gamma_base + column_first + block, inv_rms, shard, scratch);
        }

        float *coef_stage = work_base + 512 + 64 * pe_index;
        finalize_coefficients(
            stats_row, stats_row[kStatSumSqZ], scale_base, bias_base, scratch, coef_stage,
            ffn_coeff_base + kMixCount * token
        );
    }
}

extern "C" void kernel_entry(int64_t *args) {
    using namespace mhc_ref;
    auto *a = reinterpret_cast<Tensor *>(args[0]);
    auto *e = reinterpret_cast<Tensor *>(args[1]);
    // The INOUT view starts at ATTENTION. Layout offsets are relative to the whole SRAM frame.
    auto *arena = reinterpret_cast<uint8_t *>(a->buffer.addr) + a->start_offset - layout::ATTENTION;
    auto *endpoints =
        reinterpret_cast<const peer::Endpoint *>(reinterpret_cast<const uint8_t *>(e->buffer.addr) + e->start_offset);
    const auto *x = reinterpret_cast<const Tensor *>(args[3]);
    const unsigned phase = args[4], rank = args[5], device = args[6], pe = get_pe_id();
    auto block = wse::init_block_group(args);
    auto barrier = wse::init_group(args, pe);
    auto lane = peer::mixed_group(arena + layout::STATISTICS, 1024, rank, 80, endpoints, device, &barrier);
    lane.observations = reinterpret_cast<peer::RouteObservation *>(arena + layout::OBS) + pe * 80;
    auto *residual = reinterpret_cast<BF *>(x->buffer.addr + x->start_offset);
    auto *attention = reinterpret_cast<BF *>(arena + layout::ATTENTION);
    auto *coeff = reinterpret_cast<float *>(arena + layout::COEFF);
    auto *fn = reinterpret_cast<float *>(arena + layout::FN);
    auto *scale = reinterpret_cast<float *>(arena + layout::SCALE);
    auto *bias = reinterpret_cast<float *>(arena + layout::BIAS);
    auto *gamma = reinterpret_cast<BF *>(arena + layout::GAMMA);
    auto *z = reinterpret_cast<BF *>(arena + layout::Z);
    auto *work = reinterpret_cast<float *>(arena + layout::WORK);
    auto *statistics = reinterpret_cast<float *>(arena + layout::STATISTICS);
    auto *ffn_coeff = reinterpret_cast<float *>(arena + layout::FFN_COEFF);
    auto *norm = reinterpret_cast<BF *>(arena + layout::NORM);
    if (phase == 34) {
        post_and_mix_ffn(
            rank, pe, 0, residual, attention, coeff, fn, scale, bias, gamma, z, work, statistics, ffn_coeff, norm, block
        );
        lane.publish_striped(statistics, 1024, pe);
    } else if (phase == 35) reduce_ffn_stats(rank, pe, statistics, lane, allreduce::Phase::Reduce);
    else if (phase == 135) reduce_ffn_stats(rank, pe, statistics, lane, allreduce::Phase::Gather);
    else
        normalize_ffn_owner(
            rank, pe, 0, residual, attention, coeff, fn, scale, bias, gamma, z, work, statistics, ffn_coeff, norm, block
        );
}
