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

#include <array>
#include <cstddef>
#include <cstdint>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>

namespace dsv41::k {
template <size_t N>
struct Table {
    wse::CollectiveGroup<N> group;
    std::array<wse::CollectiveBuffer, N> buffers;
};
struct Layout {
    uint32_t delay, partial, lanes, comm;
    uint32_t standalone, sine, cosine, reserved;
    uint32_t rope, output, records;
    uint32_t split[2], combined[2], first_row;
};
static_assert(sizeof(Layout) == 64);

static_assert(offsetof(Layout, delay) == 0);

struct CollectiveTables {
    uint8_t ready[64];
    Table<8> gather;
    Table<8> bcast;
};
inline constexpr unsigned LanesBytes = 768;
static_assert(sizeof(CollectiveTables) <= LanesBytes);
}  // namespace dsv41::k
