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
    const auto *src = reinterpret_cast<__gm__ Tensor *>(args[0]);
    const auto *dst = reinterpret_cast<__gm__ Tensor *>(args[1]);
    auto *in = reinterpret_cast<__gm__ int32_t *>(src->buffer.addr) + src->start_offset;
    auto *out = reinterpret_cast<__gm__ int32_t *>(dst->buffer.addr) + dst->start_offset;
    dcci(in, SINGLE_CACHE_LINE, CACHELINE_OUT);
    out[0] = in[0] + static_cast<int32_t>(args[2]);
    dcci(out, SINGLE_CACHE_LINE, CACHELINE_OUT);
}
