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
#include <wse/pipe_sync.h>
#include "tensor.h"
#include "intrinsic.h"
#include <wse/collective.h>
#include "../orchestration/layout.h"

using namespace pto;
namespace mhc_ref {

using BF = __bf16;

constexpr unsigned kStreamCount = 4;
constexpr unsigned kHiddenSize = 5120;
constexpr unsigned kTileWidth = 32;
constexpr unsigned kMixCount = 24;

constexpr unsigned kStatSlots = 32;
constexpr unsigned kStatSumSqZ = 24;
constexpr unsigned kStatSumSqY = 25;
#ifndef DSV41_LAYER_RMS_NORM_EPS
#define DSV41_LAYER_RMS_NORM_EPS 1e-6f
#endif
constexpr float kRmsEpsilon = DSV41_LAYER_RMS_NORM_EPS;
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

template <unsigned C>
static float tile_row_sum(TileRow<float, C> &v, float *scratch) {
    ScalarSlot total;
    GlobalRow<float, 1> dest(scratch);
    TCOLSUM(total, v);
    TSTORE(dest, total);
    return *reinterpret_cast<volatile float *>(scratch);
}

static void add_scaled_stream(BF *source, float weight, TileRow<float, kTileWidth> &result) {
    GlobalRow<BF, kTileWidth> memory(source);
    TileRow<BF, kTileWidth> raw;
    TileRow<float, kTileWidth> value, coefficient;
    TLOAD(raw, memory);
    TCVT(value, raw);
    TEXPANDS(coefficient, weight);
    TFMA(result, value, coefficient, result);
}

struct LocalSums {
    float sum_sq_z_flat;
    float sum_sq_y;
};

static void hc_pre_tile(
    TileRow<BF, kTileWidth> (&post)[kStreamCount], const float *mix_coefficients, BF *y_block, float *scratch,
    LocalSums &sums
) {
    TileRow<BF, kTileWidth> y_bf16;
    TileRow<float, kTileWidth> x0, x1, x2, x3, weighted0, weighted1, weighted2, weighted3;
    TileRow<float, kTileWidth> sum01, sum012, y_fp32, y_upcast, y_squared;
    GlobalRow<BF, kTileWidth> y_dest(y_block);
    TCVT(x0, post[0]);
    TCVT(x1, post[1]);
    TCVT(x2, post[2]);
    TCVT(x3, post[3]);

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
static void cube_mixes_pair(const BF *z_all, const float *packed_weights, float *stats_out) {
    static_assert(KTotal % KTile == 0);
    static_assert(KTotal == 4 * KTile);
    // Each stream contributes a K64 dot. Avoid carrying the rounded accumulator
    // of a preceding stream through all the terms in the next one.
    using Acc = CubeAccumulatorM32<float, 2, 32>;
    Acc panel[4];
    for (unsigned i = 0; i < 4; ++i) {
        CubeTileM32<BF, 2, KTile> a;
        CubeTileN8<float, KTile, 32> b;
        global_tensor<BF, RowMajor<2, InputStride>> x(const_cast<BF *>(z_all + i * KTile));
        global_tensor<float, RowMajor<KTile, 32>> w(const_cast<float *>(packed_weights + i * KTile * 32));
        TLOAD(a, x);
        TLOAD(b, w);
        TMATMUL(panel[i], a, b);
    }
    Acc first, second, acc;
    TADD(first, panel[0], panel[1]);
    TADD(second, panel[2], panel[3]);
    TADD(acc, first, second);
    global_tensor<float, RowMajor<2, 32>> dst(stats_out);
    TSTORE(dst, acc);
}

static void normalize_tile(const BF *y_block, BF *gamma_block, float inv_rms, BF *dst_block) {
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

static void sigmoid4(Vec4c &dst, Vec4c &z, double num) {
    // Post-mix scales large expert outputs. Avoid rounding 1 + exp(-z)
    // before the division near a BF16 activation midpoint.
    using Wide = TileRow<double, 4>;
    Wide value, neg, e, den, numerator, result;
    TCVT(value, z);
    TMULS(neg, value, -1.0);
    TEXP(e, neg);
    TADDS(den, e, 1.0);
    TEXPANDS(numerator, num);
    TDIV(result, numerator, den);
    TCVT(dst, result);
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
    const float *v, float sum_sq_z, const float *scales, const float *bias, float *scratch, float *out24
) {
    Vec4c rms;
    TEXPANDS(rms, tile_sqrt(sum_sq_z / (kStreamCount * kHiddenSize) + kRmsEpsilon, scratch));
    float *vp = const_cast<float *>(v);
    float *bp = const_cast<float *>(bias);

    {
        G4c vx(vp + 0), bx(bp + 0), ox(out24 + 0);
        Vec4c vb, bb, z1, z, sig, sig_eps;
        TLOAD(vb, vx);
        TLOAD(bb, bx);
        TDIV(z1, vb, rms);
        TMULS(z, z1, scales[0]);
        TADD(z, z, bb);
        sigmoid4(sig, z, 1.0);
        TADDS(sig_eps, sig, kSinkhornEpsilon);
        TSTORE(ox, sig_eps);
    }

    {
        G4c vx(vp + 4), bx(bp + 4), ox(out24 + 4);
        Vec4c vb, bb, z1, z, sig;
        TLOAD(vb, vx);
        TLOAD(bb, bx);
        TDIV(z1, vb, rms);
        TMULS(z, z1, scales[1]);
        TADD(z, z, bb);
        sigmoid4(sig, z, 2.0);
        TSTORE(ox, sig);
    }

    {
        G4c m0(vp + 8), m1(vp + 12), m2(vp + 16), m3(vp + 20);
        G4c b0(bp + 8), b1(bp + 12), b2(bp + 16), b3(bp + 20);
        Vec4c r0, r1, r2, r3;
        Vec4c t1, t2;

        TLOAD(t1, m0);
        TDIV(t2, t1, rms);
        TMULS(t1, t2, scales[2]);
        TLOAD(t2, b0);
        TADD(r0, t1, t2);
        TLOAD(t1, m1);
        TDIV(t2, t1, rms);
        TMULS(t1, t2, scales[2]);
        TLOAD(t2, b1);
        TADD(r1, t1, t2);
        TLOAD(t1, m2);
        TDIV(t2, t1, rms);
        TMULS(t1, t2, scales[2]);
        TLOAD(t2, b2);
        TADD(r2, t1, t2);
        TLOAD(t1, m3);
        TDIV(t2, t1, rms);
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
    unsigned core_rank, unsigned pe_index, BF *residual_base, BF *attention_base, float *coeff_base, float *fn_base,
    BF *z_base, float *work_base, float *statistics_base, BF *norm_base
) {
    using namespace mhc_ref;
    constexpr unsigned column_count = 64;
    if (core_rank >= kOwnerCount) return;

    float *scratch = work_base + 128 * pe_index;

    const unsigned first_token = 2 * pe_index;
    LocalSums saved_sums[2] = {};

    for (unsigned token = first_token; token < first_token + 2; ++token) {
        const float *mix_coefficients = coeff_base + kMixCount * token;

        BF *attention_row = attention_base + token * column_count;
        BF *residual = residual_base + kStreamCount * token * column_count;
        BF *z = z_base + kStreamCount * token * column_count;
        LocalSums sums = {0.f, 0.f};

        for (unsigned block = 0; block < column_count; block += kTileWidth) {
            TileRow<BF, kTileWidth> attention_raw, post[kStreamCount];
            TileRow<float, kTileWidth> post_att;
            GlobalRow<BF, kTileWidth> attention_source(attention_row + block);
            TLOAD(attention_raw, attention_source);
            TCVT(post_att, attention_raw);
            for (unsigned out_stream = 0; out_stream < kStreamCount; ++out_stream) {
                // Round once per residual stream, in the production HC Post order.
                TileRow<float, kTileWidth> output;
                TMULS(output, post_att, mix_coefficients[4 + out_stream]);
                add_scaled_stream(residual + block, mix_coefficients[8 + out_stream], output);
                add_scaled_stream(residual + column_count + block, mix_coefficients[12 + out_stream], output);
                add_scaled_stream(residual + 2 * column_count + block, mix_coefficients[16 + out_stream], output);
                add_scaled_stream(residual + 3 * column_count + block, mix_coefficients[20 + out_stream], output);
                TCVT(post[out_stream], output);
                GlobalRow<BF, kTileWidth> z_dest(z + out_stream * column_count + block);
                TSTORE(z_dest, post[out_stream]);
            }

            BF *y_dest = norm_base + token * column_count + block;
            hc_pre_tile(post, mix_coefficients, y_dest, scratch, sums);
        }

        saved_sums[token - first_token] = sums;
    }

    constexpr unsigned input_stride = kStreamCount * column_count;
    float *stats_pair = statistics_base + kStatSlots * first_token;
    cube_mixes_pair<64, input_stride, input_stride>(z_base + first_token * input_stride, fn_base, stats_pair);

    for (unsigned row = 0; row < 2; ++row) {
        float *stats_row = stats_pair + kStatSlots * row;
        stats_row[kStatSumSqZ] = saved_sums[row].sum_sq_z_flat;
        stats_row[kStatSumSqY] = saved_sums[row].sum_sq_y;
    }
}

static void normalize_ffn_owner(
    unsigned core_rank, unsigned pe_index, double *total, float *scale_base, float *bias_base, BF *gamma_base,
    float *work_base, float *statistics_base, float *ffn_coeff_base, BF *pre_norm, BF *norm_base
) {
    using namespace mhc_ref;
    const unsigned column_count = 64;
    if (core_rank >= kOwnerCount) return;
    float *scratch = work_base + 128 * pe_index;
    for (unsigned token = (2 * pe_index); token < (2 * pe_index) + 2; ++token) {
        float *stats_row = statistics_base + kStatSlots * token;
        // Keep the reduced sum in FP64 through the reciprocal square root.
        using Wide = TileRow<double, 1>;
        Wide sum, width, mean_square, mean, root, one, inverse;
        GlobalRow<double, 1> source(total + token * kStatSlots + kStatSumSqY);
        TLOAD(sum, source);
        TEXPANDS(width, static_cast<double>(kHiddenSize));
        TDIV(mean_square, sum, width);
        TADDS(mean, mean_square, static_cast<double>(kRmsEpsilon));
        TSQRT(root, mean);
        TEXPANDS(one, 1.0);
        TDIV(inverse, one, root);
        ScalarSlot scale;
        TCVT(scale, inverse);
        GlobalRow<float, 1> dest(scratch);
        TSTORE(dest, scale);
        const float inv_rms = *reinterpret_cast<volatile float *>(scratch);
        for (unsigned block = 0; block < column_count; block += kTileWidth) {
            const auto offset = token * column_count + block;
            normalize_tile(pre_norm + offset, gamma_base + block, inv_rms, norm_base + offset);
        }

        finalize_coefficients(
            stats_row, stats_row[kStatSumSqZ], scale_base, bias_base, scratch, ffn_coeff_base + kMixCount * token
        );
    }
}

#include "../../../../common/linx_core_context.h"
namespace {
uint8_t *operand_pointer(int64_t value) {
    const auto &t = *reinterpret_cast<const Tensor *>(value);
    return reinterpret_cast<uint8_t *>(t.buffer.addr + t.start_offset * get_element_size(t.dtype));
}
}  // namespace
extern "C" void kernel_entry(int64_t *args) {
    using namespace mhc_ref;
    auto *io = operand_pointer(args[0]);
    auto *arena = operand_pointer(args[1]);
    const unsigned rank = args[8], id = args[9], pe = get_pe_id();
    const uint64_t word = static_cast<uint64_t>(args[10]);
    const unsigned mask = static_cast<unsigned>(word & 15u);
    const unsigned send_count = static_cast<unsigned>((word >> 8) & 0xffu);
    const uint32_t local_core = static_cast<uint32_t>((word >> 16) & 0xffu);
    const uint32_t device = static_cast<uint32_t>(word >> 32);
    auto push_sends = [&]() {
        for (unsigned i = 0; i < send_count; ++i) {
            const uint64_t w0 = static_cast<uint64_t>(args[11 + 2 * i]);
            const uint64_t w1 = static_cast<uint64_t>(args[12 + 2 * i]);
            const uint32_t src_off = static_cast<uint32_t>(w0);
            const uint32_t dst_off = static_cast<uint32_t>(w0 >> 32);
            const uint32_t notify_off = static_cast<uint32_t>(w1);
            const uint32_t dst_core = static_cast<uint32_t>((w1 >> 32) & 0xffu);
            const uint32_t bytes = static_cast<uint32_t>(w1 >> 40);
            wse::CollectiveGroup<2> pair{0u, {{{device, local_core}, {device, dst_core}}}};
            const wse::AllToAllVSend send{1u, src_off, dst_off, bytes, notify_off};
            wse::alltoallv(args, pair, &send, 1u, {});
        }
    };
    if (rank == mhc_ref::kOwnerCount) {
        if (!pe && send_count) push_sends();
        pipe_sync();
        return;
    }
    operator_linx::invoke(args, [&] {
        auto group = wse::init_group(args, id);
        auto block = wse::init_block_group(args);
        pipe_sync();
        // Every producer Device reaches this Group after its incoming tasks.
        group.sync();
        if (mask & 8u) {
            if (!pe) {
                push_sends();
                const auto *src_cores = reinterpret_cast<const uint32_t *>(arena + layout::EXCHANGE + 32);
                const uint32_t meta_core = *reinterpret_cast<const uint32_t *>(arena + layout::EXCHANGE + 44);
                const auto *notify_offs = reinterpret_cast<const uint32_t *>(arena + layout::EXCHANGE + 48);
                for (unsigned field = 0; field < 3; ++field) {
                    if (!(mask & (1u << field))) continue;
                    wse::CollectiveGroup<2> pair{1u, {{{device, src_cores[field]}, {device, meta_core}}}};
                    wse::alltoallv(args, pair, nullptr, 0u, {notify_offs[field], layout::ACTIVATION_BYTES[field]});
                }
            }
            pipe_sync();
            block.sync();
        }
        auto activation = [&](unsigned field) {
            if (!(mask & (1u << field))) return operand_pointer(args[2 + field]);
            return arena + layout::ACTIVATION_OFFSETS[field];
        };
        auto *residual = reinterpret_cast<BF *>(activation(0));
        auto *attention = reinterpret_cast<BF *>(activation(1));
        auto *coeff = reinterpret_cast<float *>(activation(2));
        pipe_sync();
        group.sync();
        auto *work = reinterpret_cast<float *>(arena + layout::WORK);
        auto *statistics = reinterpret_cast<float *>(arena + layout::STATISTICS);
        post_and_mix_ffn(
            rank, pe, residual, attention, coeff, reinterpret_cast<float *>(io + layout::FN),
            reinterpret_cast<BF *>(operand_pointer(args[5])), work, statistics,
            reinterpret_cast<BF *>(arena + layout::PRE_NORM)
        );
        pipe_sync();
        // Keep the FP64 totals for RMSNorm and round the coefficient statistics to FP32.
        static_assert(8 * kStatSlots * sizeof(double) == layout::PAYLOAD);
        auto *partial = reinterpret_cast<double *>(arena + layout::PARTIAL);
        auto *total = reinterpret_cast<double *>(arena + layout::TOTAL);
        for (unsigned row = 2 * pe; row < 2 * pe + 2; ++row) {
            GlobalRow<float, kStatSlots> src(statistics + row * kStatSlots);
            GlobalRow<double, kStatSlots> dst(partial + row * kStatSlots);
            TileRow<float, kStatSlots> value;
            TileRow<double, kStatSlots> wide;
            TLOAD(value, src);
            TCVT(wide, value);
            TSTORE(dst, wide);
        }
        // One Core submits all eight rows together after every local producer finishes.
        pipe_sync();
        block.sync();
        if (pe == 0) {
            const auto *collective =
                reinterpret_cast<const wse::CollectiveGroup<layout::RANKS> *>(arena + layout::TABLE);
            const auto *buffers =
                reinterpret_cast<const std::array<wse::CollectiveBuffer, layout::RANKS> *>(collective + 1);
            wse::allreduce<double>(args, *collective, *buffers, layout::PAYLOAD, wse::ReduceOp::SUM);
        }
        block.sync();
        for (unsigned row = 2 * pe; row < 2 * pe + 2; ++row) {
            GlobalRow<double, kStatSlots> src(total + row * kStatSlots);
            GlobalRow<float, kStatSlots> dst(statistics + row * kStatSlots);
            TileRow<double, kStatSlots> wide;
            TileRow<float, kStatSlots> value;
            TLOAD(wide, src);
            TCVT(value, wide);
            TSTORE(dst, value);
        }
        pipe_sync();
        normalize_ffn_owner(
            rank, pe, total, reinterpret_cast<float *>(io + layout::SCALE),
            reinterpret_cast<float *>(io + layout::BIAS), reinterpret_cast<BF *>(io + layout::GAMMA), work, statistics,
            reinterpret_cast<float *>(operand_pointer(args[7])), reinterpret_cast<BF *>(arena + layout::PRE_NORM),
            reinterpret_cast<BF *>(operand_pointer(args[6]))
        );
        pipe_sync();
        block.sync();
    });
}
