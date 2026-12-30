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
#include <wse/sa.h>

constexpr unsigned Cores = 4, GatherRounds = 2;
enum class Operation : int64_t { TwoProducers, AllGather, ReduceSum, AllToAll };

inline uintptr_t inbox_key(const int64_t *args, unsigned dst, unsigned round = 0) {
    const auto offset = (round * Cores + dst) * sizeof(uint64_t);
    return get_kernel_sync_region(args).at(offset, sizeof(uint64_t), alignof(uint64_t));
}
