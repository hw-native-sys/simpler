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
namespace ffn {
using BF = ::__bf16;
using F8 = ::__fp8_e4m3;
using E8 = ::__fp8_e8m0;
template <class T, int R, int C, int Pitch = C>
using Memory = pto::global_tensor<T, pto::RowMajor<R, C, Pitch>>;
template <class T>
using Vector = pto::Tile<pto::Location::Vec, T, 1, 32>;
struct Context {
    int64_t *runtime;
    uint8_t *arena, *exchange;
    unsigned rank, pe, capacity;
    bool remapped;
    Context(int64_t *args, const Tensor &local, const Tensor &gm, unsigned logical, unsigned cap, bool mapped) :
        runtime(args), rank(logical), pe(get_pe_id()), capacity(cap), remapped(mapped) {
        wse::SramView v;
        if (local.dtype != DataType::UINT8 || !local.is_contiguous || local.numel() < ArenaBytes ||
            !wse::make_sram_view(args, local, v, get_core_id()))
            throw std::runtime_error("ffn arena outside executing Core SRAM or incomplete");
        if (gm.dtype != DataType::UINT8 || !gm.is_contiguous || gm.numel() < ExchangeBytes)
            throw std::invalid_argument("ffn GM extent");
        if (cap != 8 && cap != 16) throw std::invalid_argument("ffn source capacity must be eight or sixteen");
        if (rank >= 120) throw std::invalid_argument("ffn owner outside 120");
        arena = reinterpret_cast<uint8_t *>(local.buffer.addr) + local.start_offset;
        exchange = reinterpret_cast<uint8_t *>(gm.buffer.addr) + gm.start_offset;
    }
    template <class T>
    T *at(uint64_t off) const {
        return reinterpret_cast<T *>(arena + off);
    }
    unsigned rows(unsigned slot) const {
        auto n = reinterpret_cast<const uint64_t *>(exchange)[slot];
        if (n > capacity) throw std::runtime_error("ffn live count exceeds capacity");
        return n;
    }
    unsigned device(unsigned logical) const { return Placement[remapped ? 119 - logical : logical].device; }
    auto group(unsigned id) const {
        auto g = wse::init_group(runtime, id);
        unsigned count = 0, local_rank = 0;
        const unsigned n = id == 7 ? 120 : GroupCount[id];
        for (unsigned j = 0; j < n; ++j) {
            const unsigned logical = id == 7 ? j : GroupMembers[id][j];
            if (device(logical) != device(rank)) continue;
            if (logical == rank) local_rank = count;
            ++count;
        }
        if (g.rank() != 4 * local_rank + pe || g.size() != 4 * count)
            throw std::runtime_error("ffn Device-local ordered membership mismatch");
        return g;
    }
};
inline Context context(int64_t *args) {
    return Context(
        args, *reinterpret_cast<const Tensor *>(args[0]), *reinterpret_cast<const Tensor *>(args[1]), args[2], args[3],
        args[4]);
}
inline int member(unsigned group, unsigned rank) {
    for (unsigned j = 0; j < GroupCount[group]; ++j)
        if (GroupMembers[group][j] == rank) return j;
    return -1;
}
inline void phase(Context &c) {
    auto g = c.group(7);
    pipe_sync();
    g.sync();
    ++c.at<uint64_t>(Phases)[c.pe];
}
inline void dma(Context &c, void *dst, const void *src, unsigned bytes) {
    auto req =
        wse::dma_submit(c.runtime, {reinterpret_cast<uint64_t>(dst), reinterpret_cast<uint64_t>(src), 1, bytes, 0, 0});
    wse::dma_wait(c.runtime, req);
    wse::dma_release(c.runtime, req);
}
template <unsigned N, unsigned K, unsigned OutputPitch>
inline void project(
    Context &c, unsigned row, unsigned column, unsigned width, bool packed, const uint8_t *input,
    const uint8_t *input_scale, const uint8_t *weights, const uint8_t *weight_scales, float *output) {
    using namespace pto;
    CubeTileM32<F8, 8, 128> a;
    Tile<Location::Scaling, E8, 32, 4, BLayout::CubeM32, 8, 4> as;
    Tile<Location::Scaling, E8, 32, 4, BLayout::CubeM32, N, 4> bs;
    CubeAccumulatorM32<float, 8, N> acc, panel;
    constexpr unsigned groups = K / 32;
    for (unsigned p = 0; p < K / 128; ++p) {
        Memory<F8, 8, 128, K> am(reinterpret_cast<F8 *>(const_cast<uint8_t *>(input)) + row * K + p * 128);
        Memory<E8, 8, 4, groups> asmem(
            reinterpret_cast<E8 *>(const_cast<uint8_t *>(input_scale)) + row * groups + p * 4);
        TLOAD(a, am);
        TLOAD(as, asmem);
        global_tensor<E8, RowMajor<N, 4, groups>> bsmem(
            reinterpret_cast<E8 *>(const_cast<uint8_t *>(weight_scales)) + column * groups + p * 4);
        TLOAD(bs, bsmem);
        auto dot = [&]<class Weight>(Weight *base) {
            CubeTileN8<Weight, 128, N> b;
            global_tensor<Weight, RowMajor<128, N, DYNAMIC>> bm(base, 128, N, width);
            TLOAD(b, bm);
            TMATMUL_MX(panel, a, as, b, bs);
        };
        if (packed)
            dot(reinterpret_cast<__fp4_e2m1x2 *>(const_cast<uint8_t *>(weights) + (p * 128 * width + column) / 2));
        else
            dot(reinterpret_cast<F8 *>(const_cast<uint8_t *>(weights)) + p * 128 * width + column);
        // Original platform MX_ACC performs MatrixMul from zero, then MatrixAdd
        // with explicit previous C (model34c110 CubeEngine); native b226 _ACC
        // instead seeds each per-k FMA. Preserve original rounding using native ops.
        if (p == 0) acc = panel;
        else
            TADD(acc, acc, panel);
    }
    Memory<float, 8, N, OutputPitch> out(output);
    TSTORE(out, acc);
    pipe_sync();
}
inline void activate(Context &c, unsigned row, unsigned column, unsigned width) {
    for (unsigned t = 0; t < 8; ++t) {
        Vector<float> gate, up, gc, ul, uc, neg, e, den, silu, hidden, absolute, bound, raw_scale, normalized, low, hi;
        Vector<F8> encoded;
        Memory<float, 1, 32> gm(c.at<float>(GateProjection) + c.pe * 256 + t * 32),
            um(c.at<float>(UpProjection) + c.pe * 256 + t * 32);
        pto::TLOAD(gate, gm);
        pto::TLOAD(up, um);
        pto::TMINS(gc, gate, 10.f);
        pto::TMAXS(ul, up, -10.f);
        pto::TMINS(uc, ul, 10.f);
        pto::TMULS(neg, gc, -1.f);
        pto::TEXP(e, neg);
        pto::TADDS(den, e, 1.f);
        pto::TDIV(silu, gc, den);
        pto::TMUL(hidden, silu, uc);
        pto::TABS(absolute, hidden);
        pto::TMAXS(bound, absolute, .0001f);
        pto::TMULS(raw_scale, bound, 1.f / 448.f);
        float *scratch = c.at<float>(Scratch) + c.pe * 32;
        Memory<float, 1, 32> sm(scratch);
        pto::TSTORE(sm, raw_scale);
        pipe_sync();
        float maximum = scratch[0];
        for (unsigned j = 1; j < 32; ++j)
            maximum = std::max(maximum, scratch[j]);
        uint32_t bits;
        std::memcpy(&bits, &maximum, 4);
        unsigned exponent = (bits >> 23) & 255;
        uint8_t code = exponent + bool(bits & 0x7fffff);
        uint32_t scale_bits = uint32_t(code) << 23;
        float scale;
        std::memcpy(&scale, &scale_bits, 4);
        pto::TDIVS(normalized, hidden, scale);
        pto::TMAXS(low, normalized, -448.f);
        pto::TMINS(hi, low, 448.f);
        pto::TCVT<pto::LINX_RNE>(encoded, hi);
        Memory<F8, 1, 32> dest(c.at<F8>(HQ) + (row + t) * width + column);
        pto::TSTORE(dest, encoded);
        c.arena[HS + (row + t) * (width / 32) + column / 32] = code;
    }
    pipe_sync();
}
inline void up(Context &c) {
    unsigned slot = UpSlot[c.rank];
    if (!slot) return;
    --slot;
    unsigned rows = c.rows(slot), width = slot == 3 ? 64 : 96, tiles = ((rows + 7) / 8) * (width / 32);
    for (unsigned tile = c.pe; tile < tiles; tile += 4) {
        unsigned row = (tile / (width / 32)) * 8, column = (tile % (width / 32)) * 32;
        project<32, 5120, 32>(
            c, row, column, width, slot < 3, c.arena + InputQ, c.arena + InputS, c.arena + GateW, c.arena + GateS,
            c.at<float>(GateProjection) + c.pe * 256);
        project<32, 5120, 32>(
            c, row, column, width, slot < 3, c.arena + InputQ, c.arena + InputS, c.arena + UpW, c.arena + UpS,
            c.at<float>(UpProjection) + c.pe * 256);
        activate(c, row, column, width);
    }
}
enum class Transfer { PUBLISH, CONSUME };
inline void gather(Context &c, unsigned slot, bool scales, Transfer transfer) {
    unsigned id = GatherID[slot];
    if (member(id, c.rank) < 0) return;
    auto g = c.group(id);
    unsigned rows = c.rows(slot), width = (slot == 3 ? 64 : 96) / (scales ? 32 : 1), pitch = scales ? 72 : 2304;
    bool producer = UpSlot[c.rank] == slot + 1;
    unsigned stride = scales ? 48 : 1536;
    uint8_t *plane = c.exchange + 4096 + (scales ? 120 * 1536 : 0);
    const uint8_t *src = c.arena + (scales ? HS : HQ);
    if (transfer == Transfer::PUBLISH) {
        if (producer) {
            unsigned first = rows * width * c.pe / 4, last = rows * width * (c.pe + 1) / 4;
            std::memcpy(plane + c.rank * stride + first, src + first, last - first);
        }
        pipe_sync();
        g.sync();
        return;
    }
    uint8_t *dst = c.arena + (scales ? FullS : FullQ) + slot * (scales ? 16 * 72 : 16 * 2304);
    for (unsigned peer = 0; peer < ProducerCount[slot]; ++peer) {
        unsigned logical = Producers[slot][peer], pos = rows * width * c.pe / 4, end = rows * width * (c.pe + 1) / 4;
        while (pos < end) {
            unsigned row = pos / width, col = pos % width, n = std::min(width - col, end - pos);
            dma(c, dst + row * pitch + peer * width + col, plane + logical * stride + pos, n);
            pos += n;
        }
    }
    pipe_sync();
    g.sync();
}
inline void down(Context &c, unsigned slot) {
    if (DownLane[slot][c.rank] < 0) return;
    unsigned rows = c.rows(slot), width = DownWidth[slot], n = width / 4;
    for (unsigned row = 0; row < rows; row += 8) {
        float *result = c.at<float>(GateProjection) + c.pe * 256;
        if (n == 16)
            project<16, 2304, 32>(
                c, row, n * c.pe, width, true, c.arena + FullQ + slot * 16 * 2304, c.arena + FullS + slot * 16 * 72,
                c.arena + DownW + slot * 294912, c.arena + DownS + slot * 9216, result);
        else
            project<32, 2304, 32>(
                c, row, n * c.pe, width, false, c.arena + FullQ + slot * 16 * 2304, c.arena + FullS + slot * 16 * 72,
                c.arena + DownW + slot * 294912, c.arena + DownS + slot * 9216, result);
        for (unsigned t = 0; t < 8; ++t) {
            pto::Tile<pto::Location::Vec, float, 1, 32, pto::BLayout::RowMajor, 1, pto::DYNAMIC> v(n);
            pto::Tile<pto::Location::Vec, BF, 1, 32, pto::BLayout::RowMajor, 1, pto::DYNAMIC> rounded(n);
            Memory<float, 1, 32> m(result + t * 32);
            pto::TLOAD(v, m);
            pto::TCVT<pto::LINX_RNE>(rounded, v);
            pto::global_tensor<BF, pto::RowMajor<1, pto::DYNAMIC, pto::DYNAMIC>> dest(
                c.at<BF>(Local + slot * 4096) + (row + t) * width + n * c.pe, 1, n, width);
            pto::TSTORE(dest, rounded);
        }
    }
    pipe_sync();
}
inline void publish(Context &c, unsigned slot, Transfer transfer) {
    unsigned id = PublishID[slot];
    int lane = member(id, c.rank);
    if (lane < 0) return;
    auto g = c.group(id);
    unsigned rows = c.rows(slot), width = 2 * DownWidth[slot], pos = rows * width * c.pe / 4,
             end = rows * width * (c.pe + 1) / 4;
    uint8_t *plane = c.exchange + 4096 + 120 * 1536 + 120 * 48 + slot * 120 * 4096;
    if (transfer == Transfer::PUBLISH) {
        std::memcpy(plane + c.rank * 4096 + pos, c.arena + Local + slot * 4096 + pos, end - pos);
        pipe_sync();
        g.sync();
        return;
    }
    if (lane == 0) {
        uint8_t *dest = c.arena + Output + slot * 163840;
        for (unsigned peer = 0; peer < GroupCount[id]; ++peer) {
            unsigned logical = GroupMembers[id][peer], at = pos;
            while (at < end) {
                unsigned row = at / width, col = at % width, n = std::min(width - col, end - at);
                dma(c, dest + row * 10240 + peer * width + col, plane + logical * 4096 + at, n);
                at += n;
            }
        }
    }
    pipe_sync();
    g.sync();
    if (lane == 0)
        for (unsigned row = rows + c.pe; row < c.capacity; row += 4)
            std::memset(c.arena + Output + slot * 163840 + row * 10240, 0, 10240);
}
inline void execute(Context &c, unsigned part) {
    switch (part) {
    case 0: {
        unsigned slot = UpSlot[c.rank];
        if (slot && UpLane[c.rank] == 0 && c.pe == 0)
            reinterpret_cast<uint64_t *>(c.exchange)[slot - 1] = *c.at<uint64_t>(InputCount);
        phase(c);
        break;
    }
    case 1:
        up(c);
        phase(c);
        break;
    case 2:
    case 3:
        for (unsigned s = 0; s < 4; ++s) {
            auto transfer = part == 2 ? Transfer::PUBLISH : Transfer::CONSUME;
            gather(c, s, false, transfer);
            gather(c, s, true, transfer);
        }
        if (part == 3) phase(c);
        break;
    case 4:
        for (unsigned s = 0; s < 4; ++s)
            down(c, s);
        phase(c);
        break;
    case 5:
    case 6:
        for (unsigned s = 0; s < 4; ++s)
            publish(c, s, part == 5 ? Transfer::PUBLISH : Transfer::CONSUME);
        break;
    default:
        throw std::invalid_argument("ffn phase outside source communication sequence");
    }
}
}  // namespace ffn
