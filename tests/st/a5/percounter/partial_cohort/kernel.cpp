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
#include "intrinsic.h"
#include "tensor.h"
#include "common/platform_config.h"

#ifndef __aicore__
#define __aicore__ [aicore]
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    auto *tensor = reinterpret_cast<__gm__ Tensor *>(args[0]);
    auto *out = reinterpret_cast<__gm__ int32_t *>(tensor->buffer.addr) + tensor->start_offset;
    const auto b = get_block_idx(args);
    const auto mask = args[3];
    const bool mixed = mask != 0;
    unsigned role = 0;
#if !defined(__DAV_CUBE__)
    if (mixed) role = 1 + get_sub_block_id(args);
#endif
    auto *slot = out + 16 * (role * 64 + b);
    const uint64_t entered = get_sys_cnt();
    const bool slow = args[1] == 0 && (args[2] == 1 ? b == 0 : args[2] >= 2 && __builtin_cce_ld_dev(slot + 15, 0) != 0);
    if (slow) {
        const uint64_t begin = entered;
        while (get_sys_cnt() - begin < PLATFORM_PROF_SYS_CNT_FREQ / 1000) {}
    }
    (void)atomicAdd(reinterpret_cast<__gm__ uint64_t *>(slot), uint64_t{1});
    bool ready = args[1] == 0;
    const uint64_t begin = get_sys_cnt();
    while (!ready && get_sys_cnt() - begin < PLATFORM_PROF_SYS_CNT_FREQ / 2) {
        ready = true;
        for (int i = 0; i < get_block_num(args); ++i) {
            auto *counter = reinterpret_cast<__gm__ uint64_t *>(out + 16 * i);
            if ((!mixed || (mask & 1)) && __builtin_cce_ld_dev(counter, 0) != 1) ready = false;
            if (mixed) {
                for (uint32_t peer = 1; peer < 3; ++peer) {
                    auto *v = reinterpret_cast<__gm__ uint64_t *>(out + 16 * (peer * 64 + i));
                    if ((mask & (1U << peer)) && __builtin_cce_ld_dev(v, 0) != 1) ready = false;
                }
            }
        }
    }
    // The execution count on this line uses GM atomics. Bypass the scalar cache
    // for metadata too: writing back a cached line could restore its pre-atomic count.
    __builtin_cce_st_dev(static_cast<int32_t>(ready ? 100 * args[1] + b : -1), slot + 2, 0);
    __builtin_cce_st_dev(static_cast<int32_t>(get_coreid()) & AICORE_COREID_MASK, slot + 3, 0);
    __builtin_cce_st_dev(static_cast<int32_t>(slow), slot + 4, 0);
    __builtin_cce_st_dev(entered, reinterpret_cast<__gm__ uint64_t *>(slot) + 3, 0);
    __builtin_cce_st_dev(static_cast<uint64_t>(get_sys_cnt()), reinterpret_cast<__gm__ uint64_t *>(slot) + 4, 0);
}
