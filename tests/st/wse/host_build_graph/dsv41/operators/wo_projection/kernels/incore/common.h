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
#include <wse/pipe_sync.h>
#include <wse/dma.h>
#include "tensor.h"
#include "layout.h"
#include "sram_args.h"
#include <bit>
using namespace pto;
using F8 = __fp8_e4m3;
using E8 = __fp8_e8m0;
using BF = __bf16;
inline uint8_t *bytes(int64_t descriptor) {
    const auto &t = *reinterpret_cast<const Tensor *>(descriptor);
    return reinterpret_cast<uint8_t *>(t.buffer.addr) + t.start_offset;
}
inline uint8_t *own_arena(int64_t *args) {
    wse::SramView view;
    if (!wse::make_sram_view(args, *reinterpret_cast<const Tensor *>(args[0]), view, get_core_id()))
        throw std::runtime_error("WO private arena must belong to executing Core application SRAM");
    return bytes(args[0]);
}
template <class T, int R, int C, int Pitch = C>
using G = global_tensor<T, RowMajor<R, C, Pitch>>;
template <class T, int R, int C>
using V = Tile<Location::Vec, T, R, C, BLayout::RowMajor, R, C>;
inline void record(int64_t *args, uint32_t entry) {
    auto *o = reinterpret_cast<uint32_t *>(bytes(args[0]) + wo::Observe) + 8 * get_pe_id();
    o[0] = get_core_id();
    o[1] = get_pe_id();
    o[2] = args[2];
    o[3] |= 1u << entry;
}
inline void dma(int64_t *args, void *dst, const void *src, uint64_t rows, uint64_t rowbytes, uint64_t sp, uint64_t dp) {
    auto e = wse::dma_submit(
        args, {reinterpret_cast<uint64_t>(dst), reinterpret_cast<uint64_t>(src), rows, rowbytes, sp, dp});
    wse::dma_wait(args, e);
    wse::dma_release(args, e);
}
// Source CubeEngine MX_ACC computes each K128 panel from zero, then adds the preceding accumulator.
template <int K, int N>
inline void project(uint8_t *arena, uint64_t ac, uint64_t as, uint64_t bw, uint64_t bs, int col, float *out) {
    CubeTileM32<F8, 32, 128, 8, 128> a;
    CubeTileN8<F8, 128, 32> b;
    Tile<Location::Scaling, E8, 32, 4, BLayout::CubeM32, 8, 4> sa;
    Tile<Location::Scaling, E8, 32, 4, BLayout::CubeM32> sb;
    CubeAccumulatorM32<float, 32, 32, 8, 32> result[2], panel;
    for (int k = 0; k < K; k += 128) {
        G<F8, 8, 128, K> ga(reinterpret_cast<F8 *>(arena + ac) + k);
        G<F8, 128, 32, N> gb(reinterpret_cast<F8 *>(arena + bw) + k * N + col);
        G<E8, 8, 4, K / 32> gas(reinterpret_cast<E8 *>(arena + as) + k / 32);
        using BS = global_tensor<E8, RowMajor<32, 4, K / 32>>;
        BS gbs(reinterpret_cast<E8 *>(arena + bs) + col * (K / 32) + k / 32);
        TLOAD(a, ga);
        TLOAD(b, gb);
        TLOAD(sa, gas);
        TLOAD(sb, gbs);
        const unsigned slot = (k / 128) & 1;
        if (k == 0)
            TMATMUL_MX(result[slot], a, sa, b, sb);
        else {
            TMATMUL_MX(panel, a, sa, b, sb);
            TADD(result[slot], panel, result[1 - slot]);
        }
    }
    G<float, 8, 32, N> dest(out + col);
    TSTORE(dest, result[(K / 128 - 1) & 1]);
    pipe_sync();
}
