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

namespace dsv41::c1_compressor {
enum class Mode : uint32_t { Project, Normalize, Cache };
inline constexpr uint32_t Missing = UINT32_MAX;

struct Layout {
    uint32_t row, gathers;
    uint32_t partial[2], table[2], gamma, result[2], peers[2];
    uint32_t rotation, rotated, slots[2], scratch;
};
static_assert(sizeof(Layout) == 64 && std::is_standard_layout_v<Layout> && std::is_trivially_copyable_v<Layout>);
}  // namespace dsv41::c1_compressor
