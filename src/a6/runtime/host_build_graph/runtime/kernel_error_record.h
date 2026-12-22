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

#include <stdint.h>
#include <type_traits>

#include "kernel_error.h"

namespace simpler::percounter {

// One record per resident lane. The START generation prevents a stale
// kernel context from publishing details into the next invocation.
struct alignas(64) KernelErrorRecord {
    uint64_t generation;
    uint32_t worker;
    KernelErrorDetail detail;
};
static_assert(sizeof(KernelErrorRecord) == 64 && alignof(KernelErrorRecord) == 64);
static_assert(std::is_trivially_copyable_v<KernelErrorRecord> && std::is_standard_layout_v<KernelErrorRecord>);

}  // namespace simpler::percounter
