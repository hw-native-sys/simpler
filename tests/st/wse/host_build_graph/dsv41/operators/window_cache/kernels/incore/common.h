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
#include <cstring>
#include <algorithm>
#include <stdexcept>
namespace window_cache {
using F8 = __fp8_e4m3;
template <class T>
T *data(int64_t descriptor) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(descriptor);
    return reinterpret_cast<T *>(tensor.buffer.addr) + tensor.start_offset;
}
template <class T>
T *local_tensor(int64_t *args, unsigned index) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(args[index]);
    wse::SramView view;
    if (!wse::make_sram_view(args, tensor, view, get_core_id()))
        throw std::invalid_argument("window_cache arena must belong to executing Core application SRAM");
    return data<T>(args[index]);
}
inline uint8_t *local_arena(int64_t *args) { return local_tensor<uint8_t>(args, 0); }
template <class T>
T *at(uint8_t *arena, uint64_t offset) {
    return reinterpret_cast<T *>(arena + offset);
}
template <class T, int R, int C, int Pitch = C>
using Global = pto::global_tensor<T, pto::RowMajor<R, C, Pitch>>;
inline uint32_t float_bits(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    return bits;
}
inline float bits_float(uint32_t v) {
    float result;
    std::memcpy(&result, &v, 4);
    return result;
}
inline uint16_t bf16(float value) {
    auto bits = float_bits(value);
    if ((bits & 0x7f800000) != 0x7f800000)
        bits += 0x7fff + ((bits >> 16) & 1);
    return bits >> 16;
}
inline float from_bf16(uint16_t value) { return bits_float(uint32_t(value) << 16); }
inline void copy_bytes(uint8_t *dst, const uint8_t *src, uint64_t bytes) {
    if (((reinterpret_cast<uint64_t>(src) ^ reinterpret_cast<uint64_t>(dst)) & 31u) == 0) {
        while (bytes && (reinterpret_cast<uint64_t>(dst) & 31u)) {
            *dst++ = *src++;
            --bytes;
        }
        while (bytes >= 128) {
            pto::Tile<pto::Location::Vec, uint8_t, 1, 128> tile;
            Global<uint8_t, 1, 128> from(const_cast<uint8_t *>(src)), to(dst);
            pto::TLOAD(tile, from);
            pto::TSTORE(to, tile);
            src += 128;
            dst += 128;
            bytes -= 128;
        }
    }
    for (uint64_t i = 0; i < bytes; ++i)
        dst[i] = src[i];
}
inline void dma_read(int64_t *args, uint8_t *dst, const uint8_t *src, uint64_t bytes) {
    auto event =
        wse::dma_submit(args, {reinterpret_cast<uint64_t>(dst), reinterpret_cast<uint64_t>(src), 1, bytes, 0, 0});
    wse::dma_wait(args, event);
    wse::dma_release(args, event);
}
}  // namespace window_cache
