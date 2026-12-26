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

namespace dsv41::weights {
constexpr unsigned Ranks = 80;
struct Control {
    uint32_t rank, owner, device, projection;
    uint32_t wt, partial, result, row;
    uint32_t lanes, comm, notify, extent;
    uint32_t reserved[4];
};
static_assert(sizeof(Control) == 64);
static_assert(std::is_trivially_copyable_v<Control> && std::is_standard_layout_v<Control>);
}  // namespace dsv41::weights
