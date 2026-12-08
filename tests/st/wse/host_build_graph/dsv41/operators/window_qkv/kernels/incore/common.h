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
namespace window_qkv {
using F8 = __fp8_e4m3;
using E8 = __fp8_e8m0;
template <class T>
T *data(int64_t descriptor) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(descriptor);
    return reinterpret_cast<T *>(tensor.buffer.addr) + tensor.start_offset;
}
inline uint8_t *local_arena(int64_t *args) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(args[0]);
    wse::SramView view;
    if (!wse::make_sram_view(args, tensor, view, get_core_id()))
        throw std::invalid_argument("window_qkv arena must belong to executing Core application SRAM");
    return data<uint8_t>(args[0]);
}
template <class T>
T *at(uint8_t *arena, uint64_t offset) {
    return reinterpret_cast<T *>(arena + offset);
}
template <class T, int R, int C, int Pitch = C>
using Global = pto::global_tensor<T, pto::RowMajor<R, C, Pitch>>;
inline uint16_t bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, 4);
    if ((bits & 0x7f800000) != 0x7f800000)
        bits += 0x7fff + ((bits >> 16) & 1);
    return bits >> 16;
}
inline float from_bf16(uint16_t value) {
    uint32_t bits = uint32_t(value) << 16;
    float result;
    std::memcpy(&result, &bits, 4);
    return result;
}
using Chunk = pto::Tile<pto::Location::Vec, float, 1, 32>;
inline void copy_chunk(float *dst, float *src) {
    Chunk values;
    Global<float, 1, 32> source(src), target(dst);
    pto::TLOAD(values, source);
    pto::TSTORE(target, values);
}
template <unsigned K>
void project(uint8_t *arena, uint64_t xoff, uint64_t xsoff, uint64_t woff, uint64_t wsoff, uint64_t outoff) {
    pto::CubeTileM32<F8, 32, 128, 8, 128> input;
    pto::CubeTileN8<F8, 128, 32> weight;
    pto::Tile<pto::Location::Scaling, E8, 32, 4, pto::BLayout::CubeM32, 8, 4> input_scale;
    pto::Tile<pto::Location::Scaling, E8, 32, 4, pto::BLayout::CubeM32, 32, 4> weight_scale;
    // Source CubeEngine MX_ACC computes a zero-based panel, then adds the explicit accumulator.
    pto::CubeAccumulatorM32<float, 32, 32, 8, 32> result[2], panel;

    const unsigned pe = get_pe_id();
    for (unsigned column = pe * 128; column < (pe + 1) * 128; column += 32) {
        for (unsigned k = 0; k < K; k += 128) {
            Global<F8, 8, 128, K> x(at<F8>(arena, xoff) + k);
            Global<E8, 8, 4, K / 32> xs(at<E8>(arena, xsoff) + k / 32);
            Global<F8, 128, 32, 512> w(at<F8>(arena, woff) + k * 512 + column);
            using ScaleMemory = pto::global_tensor<E8, pto::RowMajor<32, 4, K / 32>>;
            ScaleMemory ws(at<E8>(arena, wsoff) + column * (K / 32) + k / 32);
            pto::TLOAD(input, x);
            pto::TLOAD(input_scale, xs);
            pto::TLOAD(weight, w);
            pto::TLOAD(weight_scale, ws);
            const unsigned slot = (k / 128) & 1;
            if (k == 0)
                pto::TMATMUL_MX(result[slot], input, input_scale, weight, weight_scale);
            else {
                pto::TMATMUL_MX(panel, input, input_scale, weight, weight_scale);
                pto::TADD(result[slot], panel, result[1 - slot]);
            }
        }
        Global<float, 8, 32, 512> out(at<float>(arena, outoff) + column);
        pto::TSTORE(out, result[(K / 128 - 1) & 1]);
    }
    pipe_sync();
}
}  // namespace window_qkv
