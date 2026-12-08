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
#include "../contract.h"
#include "tensor.h"
#include "intrinsic.h"
#include "sram_args.h"
#include <wse/dma.h>
#include <wse/group.h>
#include <pto/pto-inst.hpp>
#include <wse/pipe_sync.h>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
namespace c1 {
inline uint8_t *pointer(int64_t descriptor) {
    const auto &t = *reinterpret_cast<const Tensor *>(descriptor);
    return reinterpret_cast<uint8_t *>(t.buffer.addr) + t.start_offset;
}
struct Context {
    int64_t *args;
    uint8_t *arena;
    uint8_t *pool;
    uint8_t *mail;
    uint32_t group, lane, pe, pages, capacity;
    Context(int64_t *a) :
        args(a), arena(pointer(a[0])), pool(pointer(a[1])), mail(pointer(a[2])), group(a[3]), lane(a[4]),
        pe(get_pe_id()), pages(a[5]), capacity(a[6]) {
        const auto &t = *reinterpret_cast<const Tensor *>(a[0]);
        wse::SramView view;
        if (!wse::make_sram_view(a, t, view, get_core_id()))
            throw std::runtime_error("c1 private arena foreign-Core binding");
        if (lane < 5 && get_core_id() != int(local_core(group, lane)))
            throw std::runtime_error("c1 placement mismatch");
    }
    template <class T>
    T *at(uint64_t offset) const {
        return reinterpret_cast<T *>(arena + offset);
    }
    void dma(void *dst, const void *src, uint64_t rows, uint64_t bytes, uint64_t ss, uint64_t ds) const {
        auto e = wse::dma_submit(
            args, {reinterpret_cast<uint64_t>(dst), reinterpret_cast<uint64_t>(src), rows, bytes, ss, ds});
        wse::dma_wait(args, e);
        wse::dma_release(args, e);
    }
    uint32_t owner() const { return 5 * group + lane; }
};
inline float bf(uint16_t b) { return __builtin_bit_cast(float, uint32_t(b) << 16); }
inline uint16_t bits(float v) {
    uint32_t b = __builtin_bit_cast(uint32_t, v);
    return uint16_t((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}
template <bool WindowRecord>
inline void decode_record(const uint8_t *record, uint16_t *destination) {
    using namespace pto;
    using Encoded = std::conditional_t<WindowRecord, __fp8_e4m3, __fp4_e2m1x2>;
    constexpr int Width = WindowRecord ? 32 : 16, Physical = WindowRecord ? 32 : 64;
    using P = Tile<Location::Vec, Encoded, 1, Physical, BLayout::RowMajor, 1, Width>;
    using F = Tile<Location::Vec, float, 1, Physical, BLayout::RowMajor, 1, Width>;
    using B = Tile<Location::Vec, __bf16, 1, Physical, BLayout::RowMajor, 1, Width>;
    using GP = global_tensor<Encoded, RowMajor<1, Width>>;
    using GB = global_tensor<__bf16, RowMajor<1, Width>>;
    for (unsigned g = 0; g < 512 / Width; ++g) {
        P packed;
        F values, scaled;
        B out;

        auto *source = reinterpret_cast<Encoded *>(const_cast<uint8_t *>(record) + (WindowRecord ? g * 32 : g * 8));
        GP from(source);
        GB to(reinterpret_cast<__bf16 *>(destination + g * Width));
        TLOAD(packed, from);
        TCVT<pto::LINX_RNONE>(values, packed);
        TMULS(scaled, values, bf(reinterpret_cast<const uint16_t *>(record + (WindowRecord ? 512 : 256))[g]));
        TCVT<pto::LINX_RNE>(out, scaled);
        TSTORE(to, out);
    }
    pipe_sync();
}
inline void zero_row(uint16_t *destination) {
    using namespace pto;
    using V = Tile<Location::Vec, __bf16, 1, 512, BLayout::RowMajor, 1, 512>;
    using G = global_tensor<__bf16, RowMajor<1, 512>>;
    V zero;

    G to(reinterpret_cast<__bf16 *>(destination));
    TEXPANDS(zero, __bf16(0.f));
    TSTORE(to, zero);
    pipe_sync();
}
// Native CUBE descriptors retain the source's independent panel operation.
template <int K, int N, int AS, int BR, int BC, int OS = N>
inline void matmul(float *out, uint16_t *left, uint16_t *right) {
    using namespace pto;
    CubeTileM32<__bf16, 16, K> a;
    CubeTileN8<__bf16, K, N> b;
    CubeAccumulatorM32<float, 16, N> acc;
    global_tensor<__bf16, RowMajor<16, K, AS>> ga(reinterpret_cast<__bf16 *>(left));
    global_tensor<__bf16, MatrixLayout<K, N, BR, BC>> gb(reinterpret_cast<__bf16 *>(right));
    global_tensor<float, RowMajor<16, N, OS>> gc(out);
    TLOAD(a, ga);
    TLOAD(b, gb);
    TMATMUL(acc, a, b);
    TSTORE(gc, acc);
    pipe_sync();
}
inline void add_panel(float *score, float *panel, bool first) {
    using namespace pto;
    using V = Tile<Location::Vec, float, 16, 128, BLayout::RowMajor, 16, 128>;
    using G = global_tensor<float, RowMajor<16, 128>>;
    V old, part, total;

    G gs(score), gp(panel);
    if (first)
        TEXPANDS(old, 0.f);
    else
        TLOAD(old, gs);
    TLOAD(part, gp);
    TADD(total, old, part);
    TSTORE(gs, total);
    pipe_sync();
}
inline void gather(Context &c) {
    auto group = wse::init_group(c.args, 0);
    const unsigned owner = 30 * device(c.group) + get_core_id();
    if (group.size() != 476 || group.rank() != 4 * owner + c.pe)
        throw std::runtime_error("c1 selection gather rank mismatch");
    const unsigned first = 2052 * c.pe / 4, end = 2052 * (c.pe + 1) / 4;
    if (c.lane == 0 && c.group % 2 == 0)
        std::memcpy(c.mail + MailHeaders + 2052 * (c.group / 2) + first, c.at<uint8_t>(SourceSelection) + first,
                    end - first);
    pipe_sync();
    group.sync();
    if (c.lane < 5)
        c.dma(c.at<uint8_t>(Selection) + first, c.mail + MailHeaders + 2052 * (c.group / 2) + first, 1, end - first,
              end - first, end - first);
    group.sync();
}
inline void fetch(Context &c) {
    if (c.lane >= 5)
        return;
    const unsigned n = c.at<uint32_t>(Selection)[0];
    if (n > 512)
        throw std::runtime_error("c1 selection overflow");
    const unsigned begin = c.lane ? 128 * (c.lane - 1) : 0;
    const unsigned count = c.lane && n > begin ? std::min(128u, n - begin) : 0;
    if (!c.pe) {
        c.at<uint32_t>(Lengths)[0] = c.lane ? 0 : 128;
        c.at<uint32_t>(Lengths)[1] = count;
    }
    for (unsigned j = c.pe; j < count; j += 4) {
        const unsigned id = c.at<uint32_t>(Selection)[1 + begin + j];
        if (id / 128 >= c.pages)
            throw std::runtime_error("c1 page index out of range");
        uint64_t slot = 128ull * c.at<uint32_t>(Table)[id / 128] + id % 128;
        if (slot >= c.capacity)
            throw std::runtime_error("c1 mapped cache slot out of range");
        c.dma(c.at<uint8_t>(Records) + 320 * j, c.pool + 320 * slot, 1, 320, 320, 320);
    }
    c.at<uint32_t>(Observe)[4 * c.pe] = get_core_id();
    c.at<uint32_t>(Observe)[4 * c.pe + 1] = c.pe;
    c.at<uint32_t>(Observe)[4 * c.pe + 2] = c.group;
    c.at<uint32_t>(Observe)[4 * c.pe + 3] = count;
}
inline void execute(Context &c) {
    if (c.lane >= 5)
        return;
    auto block = wse::init_block_group(c.args);
    auto group = wse::init_group(c.args, c.group / 2);
    if (group.size() != 40 || group.rank() != 20 * (c.group % 2) + 4 * c.lane + c.pe)
        throw std::runtime_error("c1 ordered group rank mismatch");
    float *s = c.at<float>(Scratch + c.pe * ScratchStride);
    auto *probability = reinterpret_cast<uint16_t *>(s);
    float *panel = s + 20480;
    float *score = s + 24576;
    auto *kv = c.at<uint16_t>(KV);
    const unsigned count = c.lane ? c.at<uint32_t>(Lengths)[1] : 128;
    // Each PE publishes eight real heads into its original padded 16-row shard.
    std::memcpy(c.at<uint16_t>(Expanded) + 16 * c.pe * 512, c.at<uint16_t>(Q) + 8 * c.pe * 512, 8 * 512 * 2);
    pipe_sync();
    block.sync();
    for (unsigned key = c.pe; key < 128; key += 4) {
        const int position = c.lane ? int(key) : c.at<int32_t>(Visible)[key];
        const bool valid = key < count && position >= 0;
        const uint8_t *record =
            c.lane ? c.at<uint8_t>(Records) + 320 * key : c.at<uint8_t>(Window) + 544 * std::max(position, 0);
        if (valid && !c.lane && position >= 256)
            throw std::runtime_error("c1 visible slot out of range");
        if (!valid)
            zero_row(kv + key * 512);
        else if (c.lane)
            decode_record<false>(record, kv + key * 512);
        else
            decode_record<true>(record, kv + key * 512);
    }
    block.sync();
    for (unsigned dim = 0; dim < 512; dim += 64) {
        matmul<64, 128, 512, 1, 512>(panel, c.at<uint16_t>(Expanded) + 16 * c.pe * 512 + dim, kv + dim);
        add_panel(score, panel, dim == 0);
    }
    for (unsigned h = 0; h < 8; ++h) {
        float peak = -INFINITY;
        for (unsigned key = 0; key < 128; ++key) {
            float &v = score[h * 128 + key];
            const bool valid = key < count && (c.lane || c.at<int32_t>(Visible)[key] >= 0);
            v = valid ? v * (1.f / 22.627416997969522f) : -INFINITY;
            peak = std::max(peak, v);
        }
        c.at<float>(Stats)[8 * c.pe + h] = peak;
    }
    auto gather_stats = [&]() {
        std::memcpy(c.mail + MailStats + c.owner() * 128 + 32 * c.pe, c.at<float>(Stats) + 8 * c.pe, 32);
        pipe_sync();
        group.sync();
        c.dma(c.at<float>(AllStats) + 8 * c.pe, c.mail + MailStats + 5 * c.group * 128 + 32 * c.pe, 5, 32, 128, 128);
        group.sync();
    };
    gather_stats();
    float peak[8];
    for (unsigned h = 0; h < 8; ++h) {
        peak[h] = -INFINITY;
        for (unsigned r = 0; r < 5; ++r)
            peak[h] = std::max(peak[h], c.at<float>(AllStats)[32 * r + 8 * c.pe + h]);
        if (peak[h] == -INFINITY)
            peak[h] = c.at<float>(Sink)[8 * c.pe + h];
        float sum = 0;
        for (unsigned key = 0; key < 128; ++key) {
            float &v = score[h * 128 + key];
            v = std::exp(v - peak[h]);
            sum += v;
        }
        c.at<float>(Stats)[8 * c.pe + h] = sum;
    }
    gather_stats();
    for (unsigned h = 0; h < 16; ++h) {
        float denominator = 0;
        if (h < 8) {
            float sum = 0;
            for (unsigned r = 0; r < 5; ++r)
                sum += c.at<float>(AllStats)[32 * r + 8 * c.pe + h];
            denominator = std::exp(c.at<float>(Sink)[8 * c.pe + h] - peak[h]) + sum;
        }
        for (unsigned key = 0; key < 128; ++key)
            probability[h * 128 + key] = h < 8 ? bits(score[h * 128 + key] / denominator) : 0;
    }
    for (unsigned dim = 0; dim < 512; dim += 64) {
        matmul<128, 64, 128, 512, 1, 512>(c.at<float>(Partial) + 16 * c.pe * 512 + dim, probability, kv + dim);
    }
    block.sync();
    std::memcpy(c.mail + MailPartial + c.owner() * 131072 + 16 * c.pe * 512 * 4, c.at<float>(Partial) + 16 * c.pe * 512,
                16 * 512 * 4);
    // Every original gather publishes and acknowledges its source before reuse.
    for (unsigned first = 0; first < 32; first += 4) {
        pipe_sync();
        group.sync();
        if (c.lane == 0) {
            const unsigned row = (first / 8) * 16 + first % 8 + c.pe;
            c.dma(c.at<float>(Gathered) + c.pe * 512, c.mail + MailPartial + 5 * c.group * 131072 + row * 512 * 4, 5,
                  512 * 4, 131072, 4 * 512 * 4);
        }
        group.sync();
        if (c.lane == 0)
            for (unsigned d = 0; d < 512; ++d) {
                float sum = 0;
                for (unsigned r = 0; r < 5; ++r)
                    sum += c.at<float>(Gathered)[(4 * r + c.pe) * 512 + d];
                c.at<uint16_t>(Output)[(first + c.pe) * 512 + d] = bits(sum);
            }
    }
    pipe_sync();
}
}  // namespace c1
