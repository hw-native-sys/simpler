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
#include <wse/dma.h>
#include <wse/group.h>
#include <wse/pipe_sync.h>
#include "sram_args.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace qa_norm {
constexpr unsigned Owners = 80, PacketBytes = 483648;
// Standalone arena layout; composed callers may bind each field independently.
constexpr unsigned Qa = 0, Gamma = 20480, X = 20736, Norm = 24832;
constexpr unsigned Q = 25856, Qscale = 26368, Coefficients = 26496;
constexpr unsigned Scratch = 27264, Wire = 27904, Prefix = 511616;
constexpr unsigned Observe = 512000, ArenaBytes = 512128;
constexpr unsigned Offsets[] = {Qa, Gamma, X, Norm, Q, Qscale, Coefficients, Scratch, Wire, Prefix, Observe};
constexpr unsigned Extents[] = {20480, 256, 4096, 1024, 512, 16, 768, 528, PacketBytes, 324, 128};
using BF = __bf16;
template <class T, int N>
using Memory = pto::global_tensor<T, pto::RowMajor<1, N>>;
template <class T>
using Vector = pto::Tile<pto::Location::Vec, T, 1, 128, pto::BLayout::RowMajor, 1, 32>;
using Scalar = pto::Tile<pto::Location::Vec, float, 1, 8, pto::BLayout::RowMajor, 1, 1>;

// Ordinary Tensor descriptors in this order: qa,gamma,x,norm,q,qscale,
// coefficients,scratch,wire,prefix,observe,shared_GM; then logical rank.
// The Context is reusable inside a fused entry; args retains native group/DMA context.
struct Context {
    int64_t *args;
    unsigned rank, pe;
    BF *qa, *gamma;
    uint8_t *x, *norm, *q, *qscale, *coefficients;
    float *scratch;
    uint8_t *wire;
    uint32_t *prefix, *observe;
    uint8_t *shared;
    using Bindings = std::array<const Tensor *, 12>;
    static uint8_t *address(const Tensor *t) {
        if (!t) return nullptr;
        return reinterpret_cast<uint8_t *>(t->buffer.addr + t->start_offset * get_element_size(t->dtype));
    }
    static Bindings bindings(int64_t *a) {
        Bindings t{};
        for (unsigned i = 0; i < 12; ++i)
            t[i] = reinterpret_cast<const Tensor *>(a[i]);
        return t;
    }
    explicit Context(int64_t *a) : Context(a, unsigned(a[12]), bindings(a)) {}
    Context(int64_t *runtime, unsigned logical_rank, const Bindings &t) :
        args(runtime), rank(logical_rank), pe(get_pe_id()), qa(reinterpret_cast<BF *>(address(t[0]))),
        gamma(reinterpret_cast<BF *>(address(t[1]))), x(address(t[2])), norm(address(t[3])), q(address(t[4])),
        qscale(address(t[5])), coefficients(address(t[6])), scratch(reinterpret_cast<float *>(address(t[7]))),
        wire(address(t[8])), prefix(reinterpret_cast<uint32_t *>(address(t[9]))),
        observe(reinterpret_cast<uint32_t *>(address(t[10]))), shared(address(t[11])) {
        if (rank >= Owners || pe >= 4) throw std::runtime_error("QA rank/PE out of range");
        for (unsigned i = 0; i < 11; ++i) {
            if (i == 6 && rank != 0) continue;
            wse::SramView view;
            if (!t[i] || !wse::make_sram_view(runtime, *t[i], view, get_core_id()) || view.bytes < Extents[i])
                throw std::runtime_error(
                    "QA private Tensor must belong to executing Core application SRAM with full extent");
        }
        if (prefix[0] || prefix[80] != PacketBytes) throw std::runtime_error("QA packet prefix invalid");
    }
    void record(unsigned stage) {
        auto *o = observe + 8 * pe;
        o[0] = get_core_id();
        o[1] = pe;
        o[2] = rank;
        o[3] |= stage;
    }
};

inline void copy_bytes(uint8_t *dst, const uint8_t *src, unsigned bytes) {
    for (unsigned j = 0; j < bytes; ++j)
        dst[j] = src[j];
}

inline float square_sum32(BF *source) {
    Vector<BF> raw;
    Vector<float> value, square, tmp;
    Scalar sum;

    Memory<BF, 32> input(source);
    pto::TLOAD(raw, input);
    pto::TCVT<pto::LINX_RNE>(value, raw);
    pto::TMUL(square, value, value);
    pto::TROWSUM(sum, square);
    alignas(32) float result = 0;
    Memory<float, 1> output(&result);
    pto::TSTORE(output, sum);
    pipe_sync();
    return result;
}

inline float rms_inverse(Context &c) {
    auto block = wse::init_block_group(c.args);
    auto *qa = c.qa + (c.rank / 10) * 1280;
    float total = 0;
    for (unsigned col = 320 * c.pe; col < 320 * (c.pe + 1); col += 32)
        total += square_sum32(qa + col);
    c.scratch[128 + c.pe] = total;
    pipe_sync();
    block.sync();
    if (c.pe == 0) {
        const float sum = c.scratch[128] + c.scratch[129] + c.scratch[130] + c.scratch[131];
        c.scratch[0] = 1.f / std::sqrt(sum / 1280.f + 1e-20f);
    }
    pipe_sync();
    block.sync();
    return c.scratch[0];
}

inline void normalize_quantize(Context &c, uint8_t *qr, float inverse) {
    using namespace pto;
    const unsigned col = 32 * c.pe;
    auto *source = c.qa + (c.rank / 10) * 1280 + 128 * (c.rank % 10) + col;
    Vector<BF> raw, gamma, rounded;
    Vector<float> value, scale, unit, weighted;

    Memory<BF, 32> input(source), weights(c.gamma + col), output(reinterpret_cast<BF *>(qr) + col);
    TLOAD(raw, input);
    TLOAD(gamma, weights);
    TCVT<pto::LINX_RNE>(value, raw);
    TCVT<pto::LINX_RNE>(scale, gamma);
    TMULS(unit, value, inverse);
    TMUL(weighted, unit, scale);
    TCVT<pto::LINX_RNE>(rounded, weighted);
    TSTORE(output, rounded);
    pipe_sync();
    // Quantize exactly the rounded BF16 values written above, in original MX32 groups.
    unsigned exponent = 0;
    auto *bits = reinterpret_cast<uint16_t *>(qr) + col;
    for (unsigned i = 0; i < 32; ++i)
        exponent = std::max(exponent, unsigned((bits[i] & 0x7f80) >> 7));
    const unsigned byte = exponent == 255 ? 255 : exponent > 8 ? exponent - 8 : 0;
    qr[384 + c.pe] = byte;
    const uint32_t reciprocal_bits = byte && byte != 255 ? (254 - byte) << 23 : 0;
    const float reciprocal = byte == 255 ? __builtin_nanf("") : __builtin_bit_cast(float, reciprocal_bits);
    auto *bf = reinterpret_cast<BF *>(qr) + col;
    alignas(64) float clipped_values[32];
    for (unsigned i = 0; i < 32; ++i) {
        const float scaled = float(bf[i]) * reciprocal;
        clipped_values[i] = std::min(448.f, std::max(-448.f, scaled));
    }
    Vector<float> finite_values;
    Vector<__fp8_e4m3> encoded;
    Memory<float, 32> from(clipped_values);
    Memory<__fp8_e4m3, 32> to(reinterpret_cast<__fp8_e4m3 *>(qr + 256 + col));
    TLOAD(finite_values, from);
    TCVT<LINX_RNE>(encoded, finite_values);
    TSTORE(to, encoded);
}

inline void prepare_qr_packet(Context &c) {
    c.record(1);
    const float inverse = rms_inverse(c);
    auto *packet = c.wire + c.prefix[c.rank];
    copy_bytes(packet + 256 * c.pe, c.norm + 256 * c.pe, 256);
    copy_bytes(packet + 1024 + 128 * c.pe, c.q + 128 * c.pe, 128);
    copy_bytes(packet + 1536 + 4 * c.pe, c.qscale + 4 * c.pe, 4);
    for (unsigned r = 8 * c.pe; r < 8 * (c.pe + 1); ++r)
        copy_bytes(packet + 1552 + 128 * r, c.x + 128 * r, 128);
    normalize_quantize(c, packet + 5648, inverse);
    if (c.rank == 0) copy_bytes(packet + 6036 + 192 * c.pe, c.coefficients + 192 * c.pe, 192);
    pipe_sync();
}

inline void gather_qr_packet(Context &c, unsigned part) {
    c.record(2);
    auto lane = wse::init_group(c.args, c.pe);
    if (lane.rank() != c.rank / 4 || lane.size() != 20)
        throw std::runtime_error("QA gather logical lane mapping mismatch");
    const unsigned width = c.prefix[c.rank + 1] - c.prefix[c.rank];
    const unsigned begin = c.prefix[c.rank] + width * c.pe / 4, end = c.prefix[c.rank] + width * (c.pe + 1) / 4;
    if (part == 0) {
        copy_bytes(c.shared + begin, c.wire + begin, end - begin);
        pipe_sync();
        lane.sync();
        return;
    }
    for (unsigned peer = 0; peer < 80; ++peer) {
        if (peer == c.rank) continue;
        const unsigned n = c.prefix[peer + 1] - c.prefix[peer];
        const unsigned first = c.prefix[peer] + n * c.pe / 4, last = c.prefix[peer] + n * (c.pe + 1) / 4;
        auto event = wse::dma_submit(
            c.args, {reinterpret_cast<uint64_t>(c.wire + first), reinterpret_cast<uint64_t>(c.shared + first), 1,
                     last - first, 0, 0});
        wse::dma_wait(c.args, event);
        wse::dma_release(c.args, event);
    }
    pipe_sync();
    lane.sync();
}

inline void prepare_window_packet(Context &c, unsigned part) {
    auto block = wse::init_block_group(c.args);
    if (part == 0) {
        prepare_qr_packet(c);
        block.sync();
    }
    gather_qr_packet(c, part);
    if (part == 1) block.sync();
}
}  // namespace qa_norm
