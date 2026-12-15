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
#if defined(__CPU_SIM)
#define __aicore__
#define __gm__
#else
#include <pto/pto-inst.hpp>
#endif

#include "tensor.h"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    const auto *tensor = reinterpret_cast<__gm__ const Tensor *>(args[0]);
    auto *value = reinterpret_cast<__gm__ int64_t *>(tensor->buffer.addr) + tensor->start_offset;
#if defined(__CPU_SIM)
    const int64_t previous = __atomic_load_n(value, __ATOMIC_ACQUIRE);
    __atomic_store_n(value, previous + 1, __ATOMIC_RELEASE);
#else
    dcci(value, cache_line_t::SINGLE_CACHE_LINE);
    dsb((mem_dsb_t)0);
    *value = *value + 1;
    dcci(value, cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
    dsb((mem_dsb_t)0);
#endif
}
