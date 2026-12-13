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

#include "common/platform_config.h"
#include "intrinsic.h"
#include "tensor.h"

inline __aicore__ __gm__ int32_t *words(int64_t arg) {
    auto *t = reinterpret_cast<__gm__ const Tensor *>(arg);
    return reinterpret_cast<__gm__ int32_t *>(t->buffer.addr) + t->start_offset;
}

// One output per logical execution, including both Vector roles in each MIX.
// Time actual communication against the budget. Never replay scheduler gaps.
inline __aicore__ void finish(__gm__ int64_t *args, int role, uint64_t begin, uint64_t ns) {
    const int index = args[2] + get_block_idx(args) * (args[4] ? 3 : 1) + role;
    auto *out = words(args[0]) + index;
    const uint32_t value = args[3] + index;
    __builtin_cce_st_dev(value, reinterpret_cast<__gm__ uint32_t *>(out), 0);
    const uint64_t ticks = ns * PLATFORM_PROF_SYS_CNT_FREQ / 1000000000ULL;
    while (get_sys_cnt() - begin < ticks) {
        asm volatile("nop");
    }
}
