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

#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    auto *output = reinterpret_cast<__gm__ Tensor *>(args[0]);
    auto *table = reinterpret_cast<__gm__ uint64_t *>(args[1]);
    dcci(table, SINGLE_CACHE_LINE);
    auto *src = reinterpret_cast<__gm__ int32_t *>(table[0]);
    auto *dst = reinterpret_cast<__gm__ int32_t *>(output->buffer.addr) + output->start_offset;
    dcci(src, SINGLE_CACHE_LINE);
    // Repeat the first element of the 15-element view to fill the output.
    for (int i = 0; i < 16; ++i)
        dst[i] = src[i % 15] + 7;
    dcci(dst, SINGLE_CACHE_LINE, CACHELINE_OUT);
}
