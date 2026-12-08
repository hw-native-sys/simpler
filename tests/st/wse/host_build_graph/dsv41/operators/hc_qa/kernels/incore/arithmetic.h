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
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace hcqa {
using BF = ::__bf16;
using F8 = ::__fp8_e4m3;
using E8 = ::__fp8_e8m0;
template <class T, int R, int C, int Pitch = C>
using Memory = pto::global_tensor<T, pto::RowMajor<R, C, Pitch>>;
template <class T>
using Chunk = pto::Tile<pto::Location::Vec, T, 1, 32>;
using Scalar = pto::Tile<pto::Location::Vec, float, 1, 8, pto::BLayout::RowMajor, 1, 1>;
struct Context {
    int64_t *runtime;
    uint8_t *arena, *exchange;
    unsigned rank, pe, group_base;
    Context(int64_t *args, const Tensor &local, const Tensor &gm, unsigned logical_rank, unsigned first_group = 0) :
        runtime(args), rank(logical_rank), pe(get_pe_id()), group_base(first_group) {
        if (local.dtype != DataType::UINT8 || !local.is_contiguous || local.numel() < ArenaBytes)
            throw std::invalid_argument("hc_qa requires its complete contiguous uint8 private arena");
        if (gm.dtype != DataType::UINT8 || !gm.is_contiguous || gm.numel() < 2 * 80 * 8 * 1280 * 4)
            throw std::invalid_argument("hc_qa shared exchange view is too small");
        if (rank >= 120) throw std::invalid_argument("hc_qa logical owner outside configured die");
        wse::SramView view;
        if (!wse::make_sram_view(args, local, view, get_core_id()))
            throw std::runtime_error("hc_qa arena outside executing Core SRAM");
        arena = reinterpret_cast<uint8_t *>(local.buffer.addr) + local.start_offset;
        exchange = reinterpret_cast<uint8_t *>(gm.buffer.addr) + gm.start_offset;
    }
    template <class T>
    T *at(uint64_t offset) const {
        return reinterpret_cast<T *>(arena + offset);
    }
    auto lane() const { return wse::init_group(runtime, group_base + pe); }
    auto block() const { return wse::init_block_group(runtime); }
};
inline Context context(int64_t *args) {
    return Context(
        args, *reinterpret_cast<const Tensor *>(args[0]), *reinterpret_cast<const Tensor *>(args[1]),
        unsigned(args[2]));
}
inline float scalar_sum(Chunk<float> &values, float *scratch) {
    Memory<float, 1, 32> memory(scratch);
    pto::TSTORE(memory, values);
    pipe_sync();
    float total = 0;
    for (unsigned column = 0; column < 32; ++column)
        total += scratch[column];
    return total;
}
inline float scalar_sqrt(float value, float *scratch) {
    Scalar input, result;
    Memory<float, 1, 1> memory(scratch);
    *scratch = value;
    pto::TLOAD(input, memory);
    pto::TSQRT(result, input);
    pto::TSTORE(memory, result);
    pipe_sync();
    return *scratch;
}
inline float scalar_exp(float value, float *scratch) {
    Scalar input, result;
    Memory<float, 1, 1> memory(scratch);
    *scratch = value;
    pto::TLOAD(input, memory);
    pto::TEXP(result, input);
    pto::TSTORE(memory, result);
    pipe_sync();
    return *scratch;
}
inline void copy32(float *target, const float *source) {
    Chunk<float> value;
    Memory<float, 1, 32> from(const_cast<float *>(source)), to(target);
    pto::TLOAD(value, from);
    pto::TSTORE(to, value);
}
inline void mix(Context &c, unsigned token) {
    auto *x = c.at<BF>(X) + token * 256;
    auto *y = c.at<BF>(Y) + token * 64;
    auto *pre = c.at<float>(PreMix) + token * 4;
    auto *scratch = c.at<float>(Scratch) + 32 * c.pe;
    float square_x = 0, square_y = 0;
    for (unsigned first = 0; first < 64; first += 32) {
        Chunk<BF> r0, r1, r2, r3, rounded;
        Chunk<float> a, b, d, e, w0, w1, w2, w3, ab, abc, mixed, yr, ysq, aa, bb, dd, ee, s1, s2, s3;

        Memory<BF, 1, 32> m0(x + first), m1(x + 64 + first), m2(x + 128 + first), m3(x + 192 + first), dest(y + first);
        pto::TLOAD(r0, m0);
        pto::TLOAD(r1, m1);
        pto::TLOAD(r2, m2);
        pto::TLOAD(r3, m3);
        pto::TCVT<pto::LINX_RNE>(a, r0);
        pto::TCVT<pto::LINX_RNE>(b, r1);
        pto::TCVT<pto::LINX_RNE>(d, r2);
        pto::TCVT<pto::LINX_RNE>(e, r3);
        pto::TMULS(w0, a, pre[0]);
        pto::TMULS(w1, b, pre[1]);
        pto::TMULS(w2, d, pre[2]);
        pto::TMULS(w3, e, pre[3]);
        pto::TADD(ab, w0, w1);
        pto::TADD(abc, ab, w2);
        pto::TADD(mixed, abc, w3);
        pto::TCVT<pto::LINX_RNE>(rounded, mixed);
        pto::TSTORE(dest, rounded);
        pto::TCVT<pto::LINX_RNE>(yr, rounded);
        pto::TMUL(ysq, yr, yr);
        square_y += scalar_sum(ysq, scratch);
        pto::TMUL(aa, a, a);
        pto::TMUL(bb, b, b);
        pto::TMUL(dd, d, d);
        pto::TMUL(ee, e, e);
        pto::TADD(s1, aa, bb);
        pto::TADD(s2, dd, ee);
        pto::TADD(s3, s1, s2);
        square_x += scalar_sum(s3, scratch);
    }
    auto *stats = c.at<float>(Statistics) + 32 * token;
    stats[24] = square_x;
    stats[25] = square_y;
}
inline void coefficient_matrix(Context &c) {
    pto::CubeTileM32<BF, 32, 64, 8, 64> input;
    pto::CubeTileN8<BF, 64, 16> weight;
    pto::CubeAccumulatorM32<float, 32, 16, 8, 16> result;

    Memory<BF, 8, 64, 256> source(c.at<BF>(X) + c.pe * 64);
    pto::TLOAD(input, source);
    for (unsigned column = 0; column < 48; column += 16) {
        Memory<BF, 64, 16, 48> weights(c.at<BF>(Fn) + c.pe * 64 * 48 + column);
        Memory<float, 8, 16, 48> output(c.at<float>(CubeOut) + c.pe * 384 + column);
        pto::TLOAD(weight, weights);
        pto::TMATMUL(result, input, weight);
        pto::TSTORE(output, result);
    }
}
inline void prepare_local(Context &c) {
    for (unsigned token = 2 * c.pe; token < 2 * (c.pe + 1); ++token)
        mix(c, token);
    coefficient_matrix(c);
    pipe_sync();
    c.block().sync();
    for (unsigned token = c.pe; token < 8; token += 4)
        for (unsigned column = 0; column < 24; ++column) {
            float total = 0;
            for (unsigned stream = 0; stream < 4; ++stream) {
                const auto *pair = c.at<float>(CubeOut) + stream * 384 + token * 48 + 2 * column;
                total += pair[0] + pair[1];
            }
            c.at<float>(Statistics)[token * 32 + column] = total;
        }
    pipe_sync();
}
inline void quantize32(BF *source, F8 *codes, uint8_t *scale) {
    uint16_t maximum = 0;
    const auto *bits = reinterpret_cast<const uint16_t *>(source);
    for (unsigned i = 0; i < 32; ++i)
        maximum = std::max(maximum, uint16_t(bits[i] & 0x7f80));
    const unsigned exponent = maximum >> 7;
    *scale = exponent == 255 ? 255 : exponent > 8 ? exponent - 8 : 0;
    uint32_t reciprocal_bits = *scale == 255 ? 0x7fc00000u : *scale ? uint32_t(254 - *scale) << 23 : 0;
    float reciprocal;
    std::memcpy(&reciprocal, &reciprocal_bits, 4);
    Chunk<BF> raw;
    Chunk<float> value, scaled, lower, clipped;
    Chunk<F8> output;
    Memory<BF, 1, 32> input(source);
    Memory<F8, 1, 32> destination(codes);
    pto::TLOAD(raw, input);
    pto::TCVT<pto::LINX_RNE>(value, raw);
    pto::TMULS(scaled, value, reciprocal);
    pto::TMAXS(lower, scaled, -448.f);
    pto::TMINS(clipped, lower, 448.f);
    pto::TCVT<pto::LINX_RNE>(output, clipped);
    pto::TSTORE(destination, output);
}
inline void finish_sharded(Context &c) {
    for (unsigned token = 2 * c.pe; token < 2 * (c.pe + 1); ++token) {
        const float inverse = 1.f / scalar_sqrt(
                                        c.at<float>(Statistics)[token * 32 + 25] * (1.f / 5120.f) + 1e-20f,
                                        c.at<float>(Scratch) + 32 * c.pe);
        for (unsigned group = 0; group < 2; ++group) {
            Chunk<BF> raw, gamma, rounded;
            Chunk<float> value, weight, unit, weighted;
            Memory<BF, 1, 32> y(c.at<BF>(Y) + token * 64 + group * 32), g(c.at<BF>(Gamma) + group * 32),
                out(c.at<BF>(Norm) + token * 64 + group * 32);
            pto::TLOAD(raw, y);
            pto::TLOAD(gamma, g);
            pto::TCVT<pto::LINX_RNE>(value, raw);
            pto::TCVT<pto::LINX_RNE>(weight, gamma);
            pto::TMULS(unit, value, inverse);
            pto::TMUL(weighted, unit, weight);
            pto::TCVT<pto::LINX_RNE>(rounded, weighted);
            pto::TSTORE(out, rounded);
            auto *q = c.at<F8>(Q) + token * 64 + group * 32;
            auto *s = c.at<uint8_t>(Qscale) + token * 2 + group;
            quantize32(c.at<BF>(Norm) + token * 64 + group * 32, q, s);
            std::memcpy(c.arena + CubeA + token * 128 + group * 32, q, 32);
            c.arena[CubeAs + token * 4 + group] = *s;
        }
    }
    pipe_sync();
}
inline void project_qa_columns(Context &c) {
    pto::CubeTileM32<F8, 32, 128, 8, 128> input;
    pto::CubeTileN8<F8, 128, 32> weight;
    pto::Tile<pto::Location::Scaling, E8, 32, 4, pto::BLayout::CubeM32, 8, 4> input_scale;
    pto::Tile<pto::Location::Scaling, E8, 32, 4, pto::BLayout::CubeM32, 32, 4> weight_scale;
    pto::CubeAccumulatorM32<float, 32, 32, 8, 32> result;

    Memory<F8, 8, 128> a(c.at<F8>(CubeA));
    Memory<E8, 8, 4> sa(c.at<E8>(CubeAs));
    pto::TLOAD(input, a);
    pto::TLOAD(input_scale, sa);
    auto *panel = c.arena + CubeA + 8 * 128 + c.pe * 128 * 32;
    auto *scale = c.arena + CubeAs + 8 * 4 + c.pe * 32 * 4;
    for (unsigned column = 320 * c.pe; column < 320 * (c.pe + 1); column += 32) {
        std::memcpy(panel, c.arena + Wqa + (column / 32) * 64 * 32, 64 * 32);
        for (unsigned j = 0; j < 32; ++j) {
            scale[j * 4] = c.arena[Wscale + (column + j) * 2];
            scale[j * 4 + 1] = c.arena[Wscale + (column + j) * 2 + 1];
        }
        Memory<F8, 128, 32> b(reinterpret_cast<F8 *>(panel));
        pto::global_tensor<E8, pto::RowMajor<32, 4>> sb(reinterpret_cast<E8 *>(scale));
        pto::TLOAD(weight, b);
        pto::TLOAD(weight_scale, sb);
        pto::TMATMUL_MX(result, input, input_scale, weight, weight_scale);
        Memory<float, 8, 32, 1280> output(c.at<float>(Packed) + column);
        pto::TSTORE(output, result);
    }
    pipe_sync();
}
inline void reduce(Context &c, uint64_t offset, unsigned columns, unsigned part) {
    auto lane = c.lane();
    if (lane.rank() != c.rank / 4 || lane.size() != 20) throw std::runtime_error("hc_qa lane logical rank mismatch");
    const unsigned values = 2 * columns, chunks = values / 32;
    auto *local = c.at<float>(offset) + c.pe * values;
    auto *published = reinterpret_cast<float *>(c.exchange) + c.rank * 8 * columns + c.pe * values;
    auto *owned = reinterpret_cast<float *>(c.exchange) + 80 * 8 * columns + c.rank * 8 * columns + c.pe * values;
    if (part == 0) {
        for (unsigned chunk = 0; chunk < chunks; ++chunk)
            copy32(published + 32 * chunk, local + 32 * chunk);
        pipe_sync();
        lane.sync();
        return;
    }
    if (part == 1) {
        auto *stage = c.at<float>(DmaStage) + c.pe * 80 * 32;
        for (unsigned chunk = c.rank; chunk < chunks; chunk += 80) {
            auto request = wse::dma_submit(
                c.runtime,
                {reinterpret_cast<uint64_t>(stage),
                 reinterpret_cast<uint64_t>(reinterpret_cast<float *>(c.exchange) + c.pe * values + 32 * chunk), 80,
                 128, 8 * columns * 4, 128});
            wse::dma_wait(c.runtime, request);
            wse::dma_release(c.runtime, request);
            Chunk<float> sum, value;
            Memory<float, 1, 32> first(stage);
            pto::TLOAD(sum, first);
            for (unsigned peer = 1; peer < 80; ++peer) {
                Memory<float, 1, 32> from(stage + 32 * peer);
                pto::TLOAD(value, from);
                pto::TADD(sum, sum, value);
            }
            Memory<float, 1, 32> result(local + 32 * chunk), exchange(owned + 32 * chunk);
            pto::TSTORE(result, sum);
            pto::TSTORE(exchange, sum);
        }
        pipe_sync();
        lane.sync();
        return;
    }
    for (unsigned chunk = 0; chunk < chunks; ++chunk)
        if (chunk % 80 != c.rank) {
            auto *source = reinterpret_cast<float *>(c.exchange) + 80 * 8 * columns + (chunk % 80) * 8 * columns +
                           c.pe * values + 32 * chunk;
            auto request = wse::dma_submit(
                c.runtime,
                {reinterpret_cast<uint64_t>(local + 32 * chunk), reinterpret_cast<uint64_t>(source), 1, 128, 0, 0});
            wse::dma_wait(c.runtime, request);
            wse::dma_release(c.runtime, request);
        }
    pipe_sync();
    lane.sync();
}
inline void reduce_stats(Context &c, unsigned part) { reduce(c, Statistics, 32, part); }
inline void reduce_qa(Context &c, unsigned part) { reduce(c, Packed, 1280, part); }
inline void coefficients(Context &c, unsigned token) {
    const auto *v = c.at<float>(Statistics) + token * 32;
    auto *out = c.at<float>(Coefficients) + token * 24;
    auto *scratch = c.at<float>(Scratch) + c.pe * 32;
    const float inverse = 1.f / scalar_sqrt(v[24] * (1.f / 20480.f) + 1e-20f, scratch);
    for (unsigned n = 0; n < 24; ++n) {
        const unsigned p = n < 4 ? 0 : n < 8 ? 1 : 2;
        const float z = std::fma(v[n] * inverse, c.at<float>(Scales)[p], c.at<float>(Bias)[n]);
        out[n] = n < 8 ? (n < 4 ? 1.f : 2.f) / (1.f + scalar_exp(-z, scratch)) + (n < 4 ? 1e-6f : 0.f) : z;
    }
    for (unsigned row = 0; row < 4; ++row) {
        auto *r = out + 8 + 4 * row;
        float maximum = r[0], sum = 0;
        for (unsigned j = 1; j < 4; ++j)
            maximum = std::max(maximum, r[j]);
        for (unsigned j = 0; j < 4; ++j) {
            r[j] = scalar_exp(r[j] - maximum, scratch);
            sum += r[j];
        }
        for (unsigned j = 0; j < 4; ++j)
            r[j] = r[j] / sum + 1e-6f;
    }
    for (unsigned iteration = 0; iteration < 20; ++iteration) {
        if (iteration)
            for (unsigned row = 0; row < 4; ++row) {
                auto *r = out + 8 + 4 * row;
                const float sum = r[0] + r[1] + r[2] + r[3] + 1e-6f;
                for (unsigned j = 0; j < 4; ++j)
                    r[j] /= sum;
            }
        for (unsigned column = 0; column < 4; ++column) {
            auto *p = out + 8 + column;
            const float sum = p[0] + p[4] + p[8] + p[12] + 1e-6f;
            for (unsigned row = 0; row < 4; ++row)
                p[row * 4] /= sum;
        }
    }
}
inline void finalize(Context &c) {
    Chunk<float> input;
    Chunk<BF> rounded;
    for (unsigned token = 2 * c.pe; token < 2 * (c.pe + 1); ++token) {
        for (unsigned first = 0; first < 1280; first += 32) {
            Memory<float, 1, 32> from(c.at<float>(Packed) + token * 1280 + first);
            Memory<BF, 1, 32> to(c.at<BF>(Qa) + token * 1280 + first);
            pto::TLOAD(input, from);
            pto::TCVT<pto::LINX_RNE>(rounded, input);
            pto::TSTORE(to, rounded);
        }
        coefficients(c, token);
    }
    pipe_sync();
}
}  // namespace hcqa
