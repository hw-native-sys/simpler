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

/**
 * Downstream retirement witness for mix_predicated_dispatch.
 *
 * Invalidates and reads every role's per-block sentinel cache line produced by
 * the upstream predicated MIX cohort. Writes count + 101 to retired[0] only
 * when every active role/block sentinel is already visible and every inactive
 * or skipped slot remains untouched (-1.0f).
 *
 * Args: [0]=s_aic, [1]=s_aiv0, [2]=s_aiv1, [3]=retired,
 *       [4]=count, [5]=mask, [6]=block_num.
 */

#include <cstdint>
#include <pto/pto-inst.hpp>

#include "intrinsic.h"
#include "tensor.h"

#ifndef __gm__
#define __gm__
#endif

#ifndef __aicore__
#define __aicore__ [aicore]  // NOLINT(whitespace/braces)
#endif

#ifdef PTO_CPUSTUB_HPP
#define dcci(...) \
    do {          \
    } while (0)
#endif
#ifndef SINGLE_CACHE_LINE
#define SINGLE_CACHE_LINE 0
#endif
#ifndef CACHELINE_OUT
#define CACHELINE_OUT 0
#endif

constexpr int32_t FLOATS_PER_CACHE_LINE = 16;

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    __gm__ Tensor *retired_tensor = reinterpret_cast<__gm__ Tensor *>(args[3]);
    __gm__ int32_t *retired =
        reinterpret_cast<__gm__ int32_t *>(retired_tensor->buffer.addr) + retired_tensor->start_offset;

    const int64_t count = args[4];
    const int64_t mask = args[5];
    const int64_t block_num = args[6];
    const float sentinels[3] = {11.0f, 22.0f, 33.0f};

    for (int32_t role = 0; role < 3; ++role) {
        __gm__ Tensor *role_tensor = reinterpret_cast<__gm__ Tensor *>(args[role]);
        __gm__ float *buf = reinterpret_cast<__gm__ float *>(role_tensor->buffer.addr) + role_tensor->start_offset;
        for (int64_t block = 0; block < block_num; ++block)
            dcci(&buf[block * FLOATS_PER_CACHE_LINE], SINGLE_CACHE_LINE);
    }
    dsb((mem_dsb_t)0);

    int32_t mismatches = 0;
    for (int32_t role = 0; role < 3; ++role) {
        __gm__ Tensor *role_tensor = reinterpret_cast<__gm__ Tensor *>(args[role]);
        __gm__ float *buf = reinterpret_cast<__gm__ float *>(role_tensor->buffer.addr) + role_tensor->start_offset;
        const bool active = count > 0 && ((mask & (int64_t{1} << role)) != 0);
        for (int64_t block = 0; block < block_num; ++block) {
            const int64_t offset = block * FLOATS_PER_CACHE_LINE;
            const float expected_sentinel = active ? sentinels[role] : -1.0f;
            const float expected_block = active ? static_cast<float>(block) : -1.0f;
            const float expected_blocks = active ? static_cast<float>(block_num) : -1.0f;
            if (buf[offset] != expected_sentinel || buf[offset + 1] != expected_block ||
                buf[offset + 2] != expected_blocks) {
                ++mismatches;
            }
        }
    }

    retired[0] = mismatches == 0 ? static_cast<int32_t>(count + 101) : -(mismatches + 1000);
    dcci(&retired[0], SINGLE_CACHE_LINE, CACHELINE_OUT);
}
