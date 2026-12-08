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
#include <wse/group.h>
#include <wse/dma.h>
#include <wse/pipe_sync.h>
#include "tensor.h"
#include "sram_args.h"
#include "layout.h"
#include <cmath>
#include <stdexcept>
namespace hcffn {
using BF = ::__bf16;
template <class T, int R, int C, int Pitch = C>
using Memory = pto::global_tensor<T, pto::RowMajor<R, C, Pitch>>;
template <class T>
using Vector = pto::Tile<pto::Location::Vec, T, 1, 32>;
using Scalar = pto::Tile<pto::Location::Vec, float, 1, 8, pto::BLayout::RowMajor, 1, 1>;
struct Context {
    int64_t *runtime;
    uint8_t *arena, *exchange;
    unsigned rank, pe, group_base;
    Context(int64_t *args, const Tensor &local, const Tensor &gm, unsigned logical_rank, unsigned first_group = 0) :
        runtime(args), rank(logical_rank), pe(get_pe_id()), group_base(first_group) {
        if (local.dtype != DataType::UINT8 || !local.is_contiguous || local.numel() < ArenaBytes)
            throw std::invalid_argument("hc_ffn requires complete private uint8 arena");
        wse::SramView view;
        if (!wse::make_sram_view(args, local, view, get_core_id()))
            throw std::runtime_error("hc_ffn arena outside executing Core SRAM");
        if (gm.dtype != DataType::UINT8 || !gm.is_contiguous || gm.numel() < ExchangeBytes)
            throw std::invalid_argument("hc_ffn GM exchange extent");
        if (rank >= 80) throw std::invalid_argument("hc_ffn owner rank outside 80");
        arena = reinterpret_cast<uint8_t *>(local.buffer.addr) + local.start_offset;
        exchange = reinterpret_cast<uint8_t *>(gm.buffer.addr) + gm.start_offset;
    }
    template <class T>
    T *at(uint64_t offset) const {
        return reinterpret_cast<T *>(arena + offset);
    }
    auto block() const { return wse::init_block_group(runtime); }
    auto lane() const { return wse::init_group(runtime, group_base + pe); }
};
inline Context context(int64_t *args) {
    return Context(
        args, *reinterpret_cast<const Tensor *>(args[0]), *reinterpret_cast<const Tensor *>(args[1]),
        unsigned(args[2]));
}
inline float sum32(Vector<float> &v, float *scratch) {
    Memory<float, 1, 32> m(scratch);
    pto::TSTORE(m, v);
    pipe_sync();
    float sum = 0;
    for (unsigned i = 0; i < 32; ++i)
        sum += scratch[i];
    return sum;
}
inline float sqrt_value(float x, float *scratch) {
    Scalar a, b;
    Memory<float, 1, 1> m(scratch);
    *scratch = x;
    pto::TLOAD(a, m);
    pto::TSQRT(b, a);
    pto::TSTORE(m, b);
    pipe_sync();
    return *scratch;
}
inline float exp_value(float x, float *scratch) {
    Scalar a, b;
    Memory<float, 1, 1> m(scratch);
    *scratch = x;
    pto::TLOAD(a, m);
    pto::TEXP(b, a);
    pto::TSTORE(m, b);
    pipe_sync();
    return *scratch;
}
inline void mix_token(Context &c, unsigned token) {
    BF *x = c.at<BF>(Residual) + token * 256, *attention = c.at<BF>(Attention) + token * 64,
       *z = c.at<BF>(PostZ) + token * 256, *y = c.at<BF>(Norm) + token * 64;
    const float *coeff = c.at<float>(Previous) + 24 * token;
    float *scratch = c.at<float>(Scratch) + 32 * c.pe;
    float sqz = 0, sqy = 0;
    for (unsigned offset = 0; offset < 64; offset += 32) {
        Vector<BF> raw0, raw1, raw2, raw3, att_raw, rounded;
        Vector<float> a, b, d, e, att, w0, w1, w2, w3, s01, s012, total, weighted, post;

        Memory<BF, 1, 32> m0(x + offset), m1(x + 64 + offset), m2(x + 128 + offset), m3(x + 192 + offset),
            ma(attention + offset);
        pto::TLOAD(raw0, m0);
        pto::TLOAD(raw1, m1);
        pto::TLOAD(raw2, m2);
        pto::TLOAD(raw3, m3);
        pto::TLOAD(att_raw, ma);
        pto::TCVT<pto::LINX_RNE>(a, raw0);
        pto::TCVT<pto::LINX_RNE>(b, raw1);
        pto::TCVT<pto::LINX_RNE>(d, raw2);
        pto::TCVT<pto::LINX_RNE>(e, raw3);
        pto::TCVT<pto::LINX_RNE>(att, att_raw);
        for (unsigned stream = 0; stream < 4; ++stream) {
            pto::TMULS(w0, a, coeff[8 + stream]);
            pto::TMULS(w1, b, coeff[12 + stream]);
            pto::TMULS(w2, d, coeff[16 + stream]);
            pto::TMULS(w3, e, coeff[20 + stream]);
            pto::TADD(s01, w0, w1);
            pto::TADD(s012, s01, w2);
            pto::TADD(total, s012, w3);
            pto::TMULS(weighted, att, coeff[4 + stream]);
            pto::TADD(post, weighted, total);
            pto::TCVT<pto::LINX_RNE>(rounded, post);
            Memory<BF, 1, 32> to(z + 64 * stream + offset);
            pto::TSTORE(to, rounded);
        }
        Vector<BF> z0, z1, z2, z3, yr;
        Vector<float> v0, v1, v2, v3, p0, p1, p2, p3, t01, t012, pre, yup, ysquare, zz0, zz1, zz2, zz3, zz01, zz23,
            zzall;

        Memory<BF, 1, 32> q0(z + offset), q1(z + 64 + offset), q2(z + 128 + offset), q3(z + 192 + offset),
            target(y + offset);
        pto::TLOAD(z0, q0);
        pto::TLOAD(z1, q1);
        pto::TLOAD(z2, q2);
        pto::TLOAD(z3, q3);
        pto::TCVT<pto::LINX_RNE>(v0, z0);
        pto::TCVT<pto::LINX_RNE>(v1, z1);
        pto::TCVT<pto::LINX_RNE>(v2, z2);
        pto::TCVT<pto::LINX_RNE>(v3, z3);
        pto::TMULS(p0, v0, coeff[0]);
        pto::TMULS(p1, v1, coeff[1]);
        pto::TMULS(p2, v2, coeff[2]);
        pto::TMULS(p3, v3, coeff[3]);
        pto::TADD(t01, p0, p1);
        pto::TADD(t012, t01, p2);
        pto::TADD(pre, t012, p3);
        pto::TCVT<pto::LINX_RNE>(yr, pre);
        pto::TSTORE(target, yr);
        pto::TCVT<pto::LINX_RNE>(yup, yr);
        pto::TMUL(ysquare, yup, yup);
        sqy += sum32(ysquare, scratch);
        pto::TMUL(zz0, v0, v0);
        pto::TMUL(zz1, v1, v1);
        pto::TMUL(zz2, v2, v2);
        pto::TMUL(zz3, v3, v3);
        pto::TADD(zz01, zz0, zz1);
        pto::TADD(zz23, zz2, zz3);
        pto::TADD(zzall, zz01, zz23);
        sqz += sum32(zzall, scratch);
    }
    float *row = c.at<float>(Statistics) + token * 32;
    for (unsigned j = 0; j < 32; ++j)
        row[j] = 0;
    row[24] = sqz;
    row[25] = sqy;
}
inline void cube(Context &c) {
    // BF16 values upcast exactly; FP32 weights retain the source HF32 bits.
    for (unsigned token = 0; token < 8; ++token) {
        Vector<BF> raw;
        Vector<float> value;
        for (unsigned chunk = 0; chunk < 2; ++chunk) {
            Memory<BF, 1, 32> from(c.at<BF>(PostZ) + token * 256 + c.pe * 64 + chunk * 32);
            Memory<float, 1, 32> to(c.at<float>(CubeInput) + c.pe * 512 + token * 64 + chunk * 32);
            pto::TLOAD(raw, from);
            pto::TCVT<pto::LINX_RNE>(value, raw);
            pto::TSTORE(to, value);
        }
    }
    pto::CubeTileM32<float, 32, 64, 8, 64> a;
    pto::CubeTileN8<float, 64, 16> b;
    pto::CubeAccumulatorM32<float, 32, 16, 8, 16> acc;
    Memory<float, 8, 64> am(c.at<float>(CubeInput) + c.pe * 512);
    pto::TLOAD(a, am);
    for (unsigned panel = 0; panel < 2; ++panel) {
        Memory<float, 64, 16, 32> bm(c.at<float>(Fn) + c.pe * 64 * 32 + panel * 16);
        Memory<float, 8, 16, 32> cm(c.at<float>(CubeOutput) + c.pe * 256 + panel * 16);
        pto::TLOAD(b, bm);
        pto::TMATMUL(acc, a, b);
        pto::TSTORE(cm, acc);
    }
}
inline void post_and_mix_ffn(Context &c) {
    for (unsigned token = 2 * c.pe; token < 2 * (c.pe + 1); ++token)
        mix_token(c, token);
    pipe_sync();
    c.block().sync();
    cube(c);
    pipe_sync();
    c.block().sync();
    for (unsigned token = c.pe; token < 8; token += 4)
        for (unsigned n = 0; n < 24; ++n) {
            const float *base = c.at<float>(CubeOutput) + token * 32 + n;
            c.at<float>(Statistics)[token * 32 + n] = ((base[0] + base[256]) + base[512]) + base[768];
        }
    pipe_sync();
}
inline void copy32(float *dst, const float *src) {
    Vector<float> v;
    Memory<float, 1, 32> a(const_cast<float *>(src)), b(dst);
    pto::TLOAD(v, a);
    pto::TSTORE(b, v);
}
inline void reduce_ffn_stats(Context &c, unsigned part) {
    auto lane = c.lane();
    if (lane.size() != 20 || lane.rank() != c.rank / 4)
        throw std::runtime_error("hc_ffn ordered native group mismatch");
    float *local = c.at<float>(Statistics) + 64 * c.pe,
          *pub = reinterpret_cast<float *>(c.exchange) + c.rank * 256 + 64 * c.pe,
          *owned = reinterpret_cast<float *>(c.exchange) + 80 * 256 + c.rank * 256 + 64 * c.pe;
    if (part == 0) {
        copy32(pub, local);
        copy32(pub + 32, local + 32);
        pipe_sync();
        lane.sync();
        return;
    }
    if (part == 1) {
        float *stage = c.at<float>(DmaStage) + c.pe * 80 * 32;
        if (c.rank < 2) {
            auto req = wse::dma_submit(
                c.runtime, {reinterpret_cast<uint64_t>(stage),
                            reinterpret_cast<uint64_t>(reinterpret_cast<float *>(c.exchange) + 64 * c.pe + 32 * c.rank),
                            80, 128, 1024, 128});
            wse::dma_wait(c.runtime, req);
            wse::dma_release(c.runtime, req);
            Vector<float> sum, value;
            Memory<float, 1, 32> first(stage);
            pto::TLOAD(sum, first);
            for (unsigned r = 1; r < 80; ++r) {
                Memory<float, 1, 32> next(stage + 32 * r);
                pto::TLOAD(value, next);
                pto::TADD(sum, sum, value);
            }
            Memory<float, 1, 32> to(local + 32 * c.rank), shared(owned + 32 * c.rank);
            pto::TSTORE(to, sum);
            pto::TSTORE(shared, sum);
        }
        pipe_sync();
        lane.sync();
        return;
    }
    for (unsigned chunk = 0; chunk < 2; ++chunk)
        if (chunk != c.rank) {
            auto *source = reinterpret_cast<float *>(c.exchange) + 80 * 256 + chunk * 256 + 64 * c.pe + 32 * chunk;
            auto req = wse::dma_submit(
                c.runtime,
                {reinterpret_cast<uint64_t>(local + 32 * chunk), reinterpret_cast<uint64_t>(source), 1, 128, 0, 0});
            wse::dma_wait(c.runtime, req);
            wse::dma_release(c.runtime, req);
        }
    pipe_sync();
    lane.sync();
}
inline void finish_coefficients(Context &c, unsigned token) {
    const float *stats = c.at<float>(Statistics) + token * 32;
    float *out = c.at<float>(Coefficients) + token * 24, *scratch = c.at<float>(Scratch) + 32 * c.pe;
    const float inv = 1.f / sqrt_value(stats[24] * (1.f / 20480.f) + 1e-20f, scratch);
    for (unsigned j = 0; j < 24; ++j) {
        unsigned s = j < 4 ? 0 : j < 8 ? 1 : 2;
        float t = stats[j] * inv;
        float scaled = t * c.at<float>(Scales)[s];
        float z = scaled + c.at<float>(Bias)[j];
        out[j] = j < 8 ? (j < 4 ? 1.f : 2.f) / (1.f + exp_value(-z, scratch)) + (j < 4 ? 1e-6f : 0.f) : z;
    }
    for (unsigned row = 0; row < 4; ++row) {
        float *r = out + 8 + 4 * row;
        float max = r[0], sum = 0;
        for (unsigned j = 1; j < 4; ++j)
            if (r[j] > max) max = r[j];
        for (unsigned j = 0; j < 4; ++j) {
            r[j] = exp_value(r[j] - max, scratch);
            sum += r[j];
        }
        for (unsigned j = 0; j < 4; ++j)
            r[j] = r[j] / sum + 1e-6f;
    }
    for (unsigned pass = 0; pass < 20; ++pass) {
        if (pass)
            for (unsigned row = 0; row < 4; ++row) {
                float *r = out + 8 + 4 * row;
                float sum = ((r[0] + r[1]) + r[2]) + r[3] + 1e-6f;
                for (unsigned j = 0; j < 4; ++j)
                    r[j] /= sum;
            }
        for (unsigned col = 0; col < 4; ++col) {
            float *r = out + 8 + col;
            float sum = ((r[0] + r[4]) + r[8]) + r[12] + 1e-6f;
            for (unsigned row = 0; row < 4; ++row)
                r[4 * row] /= sum;
        }
    }
}
inline void normalize_ffn_owner(Context &c) {
    for (unsigned token = 2 * c.pe; token < 2 * (c.pe + 1); ++token) {
        float inv =
            1.f /
            sqrt_value(c.at<float>(Statistics)[token * 32 + 25] / 5120.f + 1e-20f, c.at<float>(Scratch) + 32 * c.pe);
        for (unsigned chunk = 0; chunk < 2; ++chunk) {
            Vector<BF> y, g, rounded;
            Vector<float> yf, gf, scaled, result;
            Memory<BF, 1, 32> ym(c.at<BF>(Norm) + token * 64 + chunk * 32), gm(c.at<BF>(Gamma) + chunk * 32);
            pto::TLOAD(y, ym);
            pto::TLOAD(g, gm);
            pto::TCVT<pto::LINX_RNE>(yf, y);
            pto::TCVT<pto::LINX_RNE>(gf, g);
            pto::TMULS(scaled, yf, inv);
            pto::TMUL(result, scaled, gf);
            pto::TCVT<pto::LINX_RNE>(rounded, result);
            pto::TSTORE(ym, rounded);
        }
        finish_coefficients(c, token);
    }
    pipe_sync();
}
}  // namespace hcffn
