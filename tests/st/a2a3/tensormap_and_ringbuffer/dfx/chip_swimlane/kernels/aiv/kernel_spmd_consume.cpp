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

#ifndef __gm__
#define __gm__
#endif

#ifndef __aicore__
#define __aicore__ [aicore]  // NOLINT(whitespace/braces)
#endif

#include "intrinsic.h"

static constexpr int32_t FLOATS_PER_CACHE_LINE = 16;
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    __gm__ Tensor *tensor = reinterpret_cast<__gm__ Tensor *>(args[0]);
    __gm__ float *out = reinterpret_cast<__gm__ float *>(tensor->buffer.addr) + tensor->start_offset;
    const int32_t producer_base = static_cast<int32_t>(args[1]);
    const int32_t producer_blocks = static_cast<int32_t>(args[2]);
    const int32_t block = get_block_idx(args);

    // Each producer writes its index. Exactly one consumer checks and clears each marker.
    bool valid = true;
    for (int32_t i = block; i < producer_blocks; i += get_block_num(args)) {
        __gm__ float *marker = out + (producer_base + i) * FLOATS_PER_CACHE_LINE;
#ifndef PTO_CPUSTUB_HPP
        dcci(marker, cache_line_t::SINGLE_CACHE_LINE);
        dsb(static_cast<mem_dsb_t>(0));
#endif
        if (*marker != static_cast<float>(i)) valid = false;
        *marker = -1.0F;
#ifndef PTO_CPUSTUB_HPP
        dcci(marker, cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
#endif
    }
    __gm__ float *result = out + block * FLOATS_PER_CACHE_LINE;
    *result = valid ? static_cast<float>(block) : -1.0F;
#ifndef PTO_CPUSTUB_HPP
    dcci(result, cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
#endif
}
