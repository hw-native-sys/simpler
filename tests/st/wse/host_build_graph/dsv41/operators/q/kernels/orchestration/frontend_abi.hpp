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
#include <type_traits>

namespace dsv41_frontend {
inline constexpr unsigned Absent = UINT32_MAX;
inline constexpr uint32_t PostCommBytes = 24576u;
// Each destination needs one independently signaled slot per source Core.
inline constexpr uint32_t NotifyAreaBytes = 120u * sizeof(uint64_t);
static_assert(NotifyAreaBytes % 64 == 0);
struct Projection {
    uint32_t count, width, channel, weight, scales, sine, cosine, reserved;
    uint32_t output[8];
};
struct Post {
    uint32_t count, heads, profile, rope, record, hadamard, weight, missing[2];
    float factor;
    uint32_t reserved[6];
};
static_assert(sizeof(Projection) == 64 && sizeof(Post) == 64);
static_assert(std::is_trivially_copyable_v<Projection> && std::is_standard_layout_v<Projection>);
static_assert(std::is_trivially_copyable_v<Post> && std::is_standard_layout_v<Post>);
}  // namespace dsv41_frontend
