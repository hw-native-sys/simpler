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
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
using namespace pto;

extern "C" void kernel_entry(int64_t *args) {
    constexpr int N = 32;
    auto pointer = [&](int i) {
        auto *t = reinterpret_cast<Tensor *>(args[i]);
        return reinterpret_cast<float *>(t->buffer.addr) + t->start_offset;
    };
    const int block = get_block_idx(args);
    auto *out = pointer(2) + block * N * N;
    using Global = global_tensor<float, RowMajor<N, N>>;
    CubeTileM32<float, N, N> a;
    CubeTileN8<float, N, N> b;
    CubeAccumulatorM32<float, N, N> acc;
    Global ga(pointer(0)), gb(pointer(1)), gc(out);
    TLOAD(a, ga);
    TLOAD(b, gb);
    TMATMUL(acc, a, b);
    TSTORE(gc, acc);
    Tile<Location::Vec, float, N, N> v, result;
    TLOAD(v, gc);
    TADDS(result, v, float(block + 1));
    TSTORE(gc, result);
    pointer(3)[2 * block] = get_core_id();
    pointer(3)[2 * block + 1] = get_pe_id();
}
