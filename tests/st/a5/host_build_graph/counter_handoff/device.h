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

#include <cstdint>

#include "intrinsic.h"
#include "tensor.h"

namespace handoff_test {

inline constexpr int kProduced = 0;
inline constexpr int kSignal = 16;
inline constexpr int kClaimed = 17;
inline constexpr int kConsumed = 32;
inline constexpr int kObservedSignal = 33;

inline __aicore__ __gm__ int32_t *state(__gm__ int64_t *args) {
    const auto *tensor = reinterpret_cast<const __gm__ Tensor *>(args[0]);
    return reinterpret_cast<__gm__ int32_t *>(tensor->buffer.addr) + tensor->start_offset;
}

inline __aicore__ int32_t observe(__gm__ int32_t *address) {
#if defined(__CCE_AICORE__)
    dcci(address, SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    return *reinterpret_cast<volatile __gm__ int32_t *>(address);
#else
    return __atomic_load_n(address, __ATOMIC_ACQUIRE);
#endif
}

inline __aicore__ void publish(__gm__ int32_t *address, int32_t value) {
#if defined(__CCE_AICORE__)
    *address = value;
    dcci(address, SINGLE_CACHE_LINE, CACHELINE_OUT);
    dsb(DSB_DDR);
#else
    __atomic_store_n(address, value, __ATOMIC_RELEASE);
#endif
}

}  // namespace handoff_test
