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
#include "tensor.h"
#include "sram_args.h"
#include "layout.h"
#include <bit>
using namespace pto;
using BF = __bf16;
using F8 = __fp8_e4m3;
template <class T, int R, int C, int Pitch = C>
using G = global_tensor<T, RowMajor<R, C, Pitch>>;
template <class T, int C, int Valid = C>
using V = Tile<Location::Vec, T, 1, C, BLayout::RowMajor, 1, Valid>;
inline uint8_t *data(int64_t descriptor) {
    const auto &t = *reinterpret_cast<const Tensor *>(descriptor);
    return reinterpret_cast<uint8_t *>(t.buffer.addr) + t.start_offset;
}
inline uint8_t *arena(int64_t *args) {
    wse::SramView view;
    if (!wse::make_sram_view(args, *reinterpret_cast<const Tensor *>(args[0]), view, get_core_id()))
        throw std::runtime_error("WO_input private arena must belong to executing Core application SRAM");
    return data(args[0]);
}
inline void observe(int64_t *args, uint32_t stage) {
    auto *out = reinterpret_cast<uint32_t *>(data(args[0]) + wi::Observe) + 8 * get_pe_id();
    out[0] = get_core_id();
    out[1] = get_pe_id();
    out[2] = args[2];
    out[3] |= 1u << stage;
}
inline void dma(int64_t *args, void *dst, const void *src, uint64_t rows, uint64_t bytes, uint64_t sp, uint64_t dp) {
    auto e =
        wse::dma_submit(args, {reinterpret_cast<uint64_t>(dst), reinterpret_cast<uint64_t>(src), rows, bytes, sp, dp});
    wse::dma_wait(args, e);
    wse::dma_release(args, e);
}
template <int Width>
inline void bytes_copy(uint8_t *dst, const uint8_t *src) {
    static_assert(Width == 16 || Width == 32 || Width == 128);
    V<uint8_t, (Width < 32 ? 32 : Width), Width> values;
    G<uint8_t, 1, Width> input(const_cast<uint8_t *>(src)), output(dst);
    TLOAD(values, input);
    TSTORE(output, values);
}
inline void copy_quarter(uint8_t *dst, const uint8_t *src) {
    for (unsigned j = 0; j < 1024; j += 128)
        bytes_copy<128>(dst + j, src + j);
    bytes_copy<32>(dst + 1024, src + 1024);
}
