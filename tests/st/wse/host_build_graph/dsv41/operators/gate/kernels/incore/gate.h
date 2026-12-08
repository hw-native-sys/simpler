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
#include <cstring>
#include <stdexcept>
namespace gate {
using BF = ::__bf16;
using F8 = ::__fp8_e4m3;
template <class T, int R, int C, int Pitch = C>
using Memory = pto::global_tensor<T, pto::RowMajor<R, C, Pitch>>;
template <class T, int C = 32>
using Vector = pto::Tile<pto::Location::Vec, T, 1, C>;
struct SelectionValue {
    int32_t ids[6];
    float weights[6];
};
struct Origin {
    uint32_t rank, token;
};
struct RoutePair {
    int32_t choice;
    float weight;
};
struct Context {
    int64_t *runtime;
    uint8_t *arena, *exchange;
    unsigned rank, pe;
    Context(int64_t *args, const Tensor &local, const Tensor &gm, unsigned logical) :
        runtime(args), rank(logical), pe(get_pe_id()) {
        wse::SramView view;
        if (local.dtype != DataType::UINT8 || !local.is_contiguous || local.numel() < ArenaBytes ||
            !wse::make_sram_view(args, local, view, get_core_id()))
            throw std::runtime_error("gate arena outside executing Core SRAM or incomplete");
        if (gm.dtype != DataType::UINT8 || !gm.is_contiguous || gm.numel() < ExchangeBytes)
            throw std::invalid_argument("gate GM extent");
        if (rank >= 120) throw std::invalid_argument("gate logical rank");
        arena = reinterpret_cast<uint8_t *>(local.buffer.addr) + local.start_offset;
        exchange = reinterpret_cast<uint8_t *>(gm.buffer.addr) + gm.start_offset;
    }
    template <class T>
    T *at(uint64_t off) const {
        return reinterpret_cast<T *>(arena + off);
    }
    auto lane(unsigned owners) const {
        auto group = wse::init_group(runtime, pe);
        unsigned count = 0, local_rank = 0;
        for (unsigned r = 0; r < owners; ++r) {
            if (Placement[r].device != Placement[rank].device) continue;
            if (r == rank) local_rank = count;
            ++count;
        }
        if (group.rank() != local_rank || group.size() != count)
            throw std::runtime_error("gate Device-local ordered group mismatch");
        return group;
    }
};
inline Context context(int64_t *args) {
    return Context(
        args, *reinterpret_cast<const Tensor *>(args[0]), *reinterpret_cast<const Tensor *>(args[1]),
        unsigned(args[2]));
}
inline void partial(Context &c) {
    if (c.rank >= 80) return;
    pto::CubeTileM32<BF, 8, 64> a;
    pto::CubeTileN8<BF, 64, 16> b;
    pto::CubeAccumulatorM32<float, 8, 16> acc;
    Memory<BF, 8, 64> am(c.at<BF>(X));
    pto::TLOAD(a, am);
    for (unsigned n = 96 * c.pe; n < 96 * (c.pe + 1); n += 16) {
        Memory<BF, 64, 16, 384> bm(c.at<BF>(Weight) + n);
        Memory<float, 8, 16, 384> cm(c.at<float>(Scores) + n);
        pto::TLOAD(b, bm);
        pto::TMATMUL(acc, a, b);
        pto::TSTORE(cm, acc);
    }
    pipe_sync();
}
inline void copy32(float *dst, const float *src) {
    Vector<float> v;
    Memory<float, 1, 32> a(const_cast<float *>(src)), b(dst);
    pto::TLOAD(v, a);
    pto::TSTORE(b, v);
}
inline void sum(Context &c, unsigned part) {
    if (c.rank >= 80) return;
    auto lane = c.lane(80);
    const unsigned values = 768, chunks = 24;
    float *local = c.at<float>(Scores) + values * c.pe,
          *pub = reinterpret_cast<float *>(c.exchange) + c.rank * 3072 + values * c.pe,
          *owned = reinterpret_cast<float *>(c.exchange) + 80 * 3072 + c.rank * 3072 + values * c.pe;
    if (part == 0) {
        for (unsigned ch = 0; ch < chunks; ++ch)
            copy32(pub + 32 * ch, local + 32 * ch);
        pipe_sync();
        lane.sync();
        return;
    }
    if (part == 1) {
        if (c.rank < chunks) {
            auto *stage = c.at<float>(DmaStage) + c.pe * 80 * 32;
            auto req = wse::dma_submit(
                c.runtime,
                {reinterpret_cast<uint64_t>(stage),
                 reinterpret_cast<uint64_t>(reinterpret_cast<float *>(c.exchange) + values * c.pe + 32 * c.rank), 80,
                 128, 3072 * 4, 128});
            wse::dma_wait(c.runtime, req);
            wse::dma_release(c.runtime, req);
            Vector<float> total, value;
            Memory<float, 1, 32> first(stage);
            pto::TLOAD(total, first);
            for (unsigned r = 1; r < 80; ++r) {
                Memory<float, 1, 32> next(stage + 32 * r);
                pto::TLOAD(value, next);
                pto::TADD(total, total, value);
            }
            Memory<float, 1, 32> to(local + 32 * c.rank), shared(owned + 32 * c.rank);
            pto::TSTORE(to, total);
            pto::TSTORE(shared, total);
        }
        pipe_sync();
        lane.sync();
        return;
    }
    for (unsigned ch = 0; ch < chunks; ++ch)
        if (ch != c.rank) {
            auto *source = reinterpret_cast<float *>(c.exchange) + 80 * 3072 + ch * 3072 + values * c.pe + 32 * ch;
            auto req = wse::dma_submit(
                c.runtime,
                {reinterpret_cast<uint64_t>(local + 32 * ch), reinterpret_cast<uint64_t>(source), 1, 128, 0, 0});
            wse::dma_wait(c.runtime, req);
            wse::dma_release(c.runtime, req);
        }
    pipe_sync();
    lane.sync();
}
inline void select(Context &c) {
    if (c.rank >= 8) return;
    float *logits = c.at<float>(Scores) + 384 * c.rank, *bias = c.at<float>(Bias);
    auto *out = c.at<SelectionValue>(Selection);
    for (unsigned chunk = 0; chunk < 3; ++chunk) {
        Vector<float, 128> lv, neg, az, z, z2, small, onez, big, lp, pos, sp, score;
        Memory<float, 1, 128> m(logits + 128 * chunk);
        pto::TLOAD(lv, m);
        pto::TMULS(neg, lv, -1.f);
        pto::TABS(az, neg);
        pto::TMULS(az, az, -1.f);
        pto::TEXP(z, az);
        pto::TMUL(z2, z, z);
        pto::TMULS(small, z2, .5f);
        pto::TSUB(small, z, small);
        pto::TADDS(onez, z, 1.f);
        pto::TLOG(big, onez);
        pto::TMAX(lp, small, big);
        pto::TMAXS(pos, lv, 0.f);
        pto::TADD(sp, pos, lp);
        pto::TSQRT(score, sp);
        pto::TSTORE(m, score);
    }
    pipe_sync();
    float top[6];
    for (unsigned j = 0; j < 6; ++j) {
        top[j] = -__builtin_inff();
        out->ids[j] = -1;
    }
    for (unsigned n = 0; n < 384; ++n) {
        float value = logits[n] + bias[n];
        unsigned j = 0;
        while (j < 6 && value <= top[j])
            ++j;
        if (j < 6) {
            for (unsigned z = 5; z > j; --z) {
                top[z] = top[z - 1];
                out->ids[z] = out->ids[z - 1];
            }
            top[j] = value;
            out->ids[j] = n;
        }
    }
    float total = 1e-20f;
    for (unsigned j = 0; j < 6; ++j) {
        out->weights[j] = logits[out->ids[j]];
        total += out->weights[j];
    }
    for (unsigned j = 0; j < 6; ++j)
        out->weights[j] = out->weights[j] / total * 1.5f;
}
inline void
dma(Context &c, void *dst, const void *src, unsigned bytes, unsigned rows = 1, unsigned src_stride = 0,
    unsigned dst_stride = 0) {
    auto req = wse::dma_submit(
        c.runtime,
        {reinterpret_cast<uint64_t>(dst), reinterpret_cast<uint64_t>(src), rows, bytes, src_stride, dst_stride});
    wse::dma_wait(c.runtime, req);
    wse::dma_release(c.runtime, req);
}
inline int slot_root(unsigned rank) {
    for (unsigned s = 0; s < 4; ++s)
        if (rank == Roots[s]) return s;
    return -1;
}
inline void gather_roots(Context &c, unsigned part) {
    auto lane = c.lane(91);
    if (part == 0) {
        if (c.rank < 80)
            for (unsigned t = 0; t < 8; ++t)
                std::memcpy(
                    c.exchange + 384 + c.rank * 1024 + t * 128 + c.pe * 32, c.arena + X + t * 128 + c.pe * 32, 32);
        if (c.rank < 8) std::memcpy(c.exchange + c.rank * 48 + c.pe * 12, c.arena + Selection + c.pe * 12, 12);
        pipe_sync();
        lane.sync();
        return;
    }
    if (slot_root(c.rank) >= 0) {
        for (unsigned t = 0; t < 8; ++t)
            dma(c, c.arena + Table + t * 48 + c.pe * 12, c.exchange + t * 48 + c.pe * 12, 12);
        for (unsigned r = 0; r < 80; ++r)
            dma(c, c.arena + FullX + r * 128 + c.pe * 32, c.exchange + 384 + r * 1024 + c.pe * 32, 32, 8, 128, 10240);
    }
    pipe_sync();
    lane.sync();
}
inline int choice(const SelectionValue &s, unsigned expert) {
    for (unsigned j = 0; j < 6; ++j)
        if (s.ids[j] == int(expert)) return j;
    return -1;
}
inline void route(Context &c) {
    auto *meta = c.at<uint32_t>(Meta);
    if (!meta[0] || meta[1]) return;
    unsigned slot = meta[0] - 1, requests = meta[2], count = 0;
    bool local[8] = {};
    auto *table = c.at<SelectionValue>(Table);
    auto *origins = c.at<Origin>(Map);
    auto *pairs = c.at<RoutePair>(Pair);
    for (unsigned j = 0; j < requests; ++j) {
        Origin tag = c.at<Origin>(Requests)[j];
        if (tag.token >= 8 || tag.rank >= meta[3]) throw std::runtime_error("gate invalid route origin");
        int index = tag.rank || slot == 3 ? -1 : choice(table[tag.token], slot);
        if (!tag.rank) local[tag.token] = true;
        if (slot != 3 && !tag.rank && index < 0) continue;
        if (count >= Capacity) throw std::runtime_error("gate route overflow");
        origins[count] = tag;
        pairs[count++] = {index, index < 0 ? 0.f : table[tag.token].weights[index]};
    }
    for (unsigned t = 0; t < 8 && slot < 3; ++t) {
        int index = choice(table[t], slot);
        if (local[t] || index < 0) continue;
        if (count >= Capacity) throw std::runtime_error("gate route overflow");
        origins[count] = {0, t};
        pairs[count++] = {index, table[t].weights[index]};
    }
    *c.at<uint64_t>(Count) = count;
}
inline void quantize(BF *input, uint8_t *codes, uint8_t *scale) {
    auto *bits = reinterpret_cast<uint16_t *>(input);
    unsigned exponent = 0;
    for (unsigned i = 0; i < 32; ++i)
        exponent = std::max(exponent, unsigned(bits[i] & 0x7f80) >> 7);
    *scale = exponent == 255 ? 255 : exponent > 8 ? exponent - 8 : 0;
    uint32_t rb = *scale == 255 ? 0x7fc00000u : *scale ? uint32_t(254 - *scale) << 23 : 0;
    float reciprocal;
    std::memcpy(&reciprocal, &rb, 4);
    Vector<BF> raw;
    Vector<float> value, scaled, low, clipped;
    Vector<F8> result;
    Memory<BF, 1, 32> m(input);
    Memory<F8, 1, 32> out(reinterpret_cast<F8 *>(codes));
    pto::TLOAD(raw, m);
    pto::TCVT<pto::LINX_RNE>(value, raw);
    pto::TMULS(scaled, value, reciprocal);
    pto::TMAXS(low, scaled, -448.f);
    pto::TMINS(clipped, low, 448.f);
    if (*scale == 255) pto::TEXPANDS(clipped, -448.f);
    pto::TCVT<pto::LINX_RNE>(result, clipped);
    pto::TSTORE(out, result);
}
inline void pack_routed(Context &c) {
    auto *meta = c.at<uint32_t>(Meta);
    if (!meta[0] || meta[0] == 4 || meta[1]) return;
    unsigned count = *c.at<uint64_t>(Count);
    for (unsigned r = 0; r < count; ++r) {
        auto tag = c.at<Origin>(Map)[r];
        for (unsigned g = 40 * c.pe; g < 40 * (c.pe + 1); ++g) {
            uint8_t *q = c.arena + RoutedQ + r * 5120 + g * 32, *s = c.arena + RoutedS + r * 160 + g;
            if (tag.rank) {
                unsigned row = 8 * tag.rank + tag.token;
                std::memcpy(q, c.arena + ExternalQ + row * 5120 + g * 32, 32);
                *s = c.arena[ExternalS + row * 160 + g];
            } else
                quantize(c.at<BF>(FullX) + tag.token * 5120 + g * 32, q, s);
        }
    }
    pipe_sync();
}
inline void dispatch(Context &c, unsigned part) {
    auto lane = c.lane(120);
    constexpr unsigned stride = 167936, CountGM = 0, MapGM = 128, PairGM = 256, QGM = 384, SGM = 82304, XGM = 84864;
    int root = slot_root(c.rank);
    if (part == 0) {
        if (root >= 0) {
            uint8_t *slot = c.exchange + stride * root;
            auto pub = [&](unsigned offset, unsigned field, unsigned size) {
                unsigned part = size / 4;
                std::memcpy(slot + offset + c.pe * part, c.arena + field + c.pe * part, part);
            };
            pub(CountGM, Count, 8);
            pub(MapGM, Map, 128);
            pub(PairGM, Pair, 128);
            if (root < 3) {
                pub(QGM, RoutedQ, 81920);
                pub(SGM, RoutedS, 2560);
            } else
                pub(XGM, FullX, 81920);
        }
        pipe_sync();
        lane.sync();
        return;
    }
    auto *meta = c.at<uint32_t>(Meta);
    if (meta[0]) {
        unsigned s = meta[0] - 1;
        uint8_t *slot = c.exchange + stride * s;
        auto pull = [&](unsigned field, unsigned offset, unsigned size) {
            unsigned part = size / 4;
            dma(c, c.arena + field + c.pe * part, slot + offset + c.pe * part, part);
        };
        if (c.rank != Roots[s]) {
            pull(Count, CountGM, 8);
            pull(Map, MapGM, 128);
            pull(Pair, PairGM, 128);
        }
        if (s < 3) {
            pull(InputQ, QGM, 81920);
            pull(InputS, SGM, 2560);
        } else if (c.rank != Roots[3])
            pull(FullX, XGM, 81920);
    }
    pipe_sync();
    lane.sync();
}
inline void pack_shared(Context &c) {
    if (c.at<uint32_t>(Meta)[0] != 4) return;
    unsigned count = *c.at<uint64_t>(Count);
    for (unsigned r = 0; r < count; ++r) {
        unsigned token = c.at<Origin>(Map)[r].token;
        for (unsigned g = 40 * c.pe; g < 40 * (c.pe + 1); ++g)
            quantize(
                c.at<BF>(FullX) + token * 5120 + 32 * g, c.arena + InputQ + r * 5120 + 32 * g,
                c.arena + InputS + r * 160 + g);
    }
    pipe_sync();
}
}  // namespace gate
