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

#include <wse/collective.h>
#include <array>

namespace layout {
constexpr uint32_t TAG_SUM = 0;
constexpr uint32_t TAG_ALL_GATHER = 17;
constexpr uint32_t TAG_GATHER = 23;
constexpr uint32_t TAG_REDUCE = 24;
constexpr uint32_t TAG_BROADCAST = 25;
constexpr uint32_t TAG_WIDE_SUM = 31;
constexpr uint32_t TAG_SCATTER = 26;
constexpr uint32_t TAG_REDUCE_SCATTER = 27;
constexpr uint32_t TAG_EXCHANGE = 28;
constexpr uint32_t TAG_GATHER_V = 29;
constexpr uint32_t TAG_EXCHANGE_V = 30;
constexpr auto tags = [] {
    std::array<std::array<wse::DmaTag, 11>, 40> rows{};
    for (unsigned r = 0; r < rows.size(); ++r) {
        rows[r] = {
            {{TAG_SUM, 5120 + 8 * r},
             {TAG_ALL_GATHER, 6144 + 8 * r},
             {TAG_GATHER, 7168},
             {TAG_REDUCE, 8192},
             {TAG_BROADCAST, 9216 + 8 * r},
             {TAG_WIDE_SUM, 10240 + 16 * r},
             {TAG_SCATTER, 12288 + 4 * r},
             {TAG_REDUCE_SCATTER, 13312 + 4 * r},
             {TAG_EXCHANGE, 14336 + 4 * r},
             {TAG_GATHER_V, 15360 + 4 * r},
             {TAG_EXCHANGE_V, 16384 + 4 * r}}
        };
    }
    // The same cores use the same broadcast tag in two distinct groups.
    std::array<decltype(rows), 2> maps{rows, rows};
    for (unsigned r = 0; r < rows.size(); ++r)
        maps[1][r][4] = {TAG_BROADCAST, 9728 + 4 * r};
    return maps;
}();
constexpr uint64_t capacities[] = {8, 320, 320, 1016, 8, 1032, 8, 8, 320, 640, 640};
}  // namespace layout

namespace pto {
constexpr CollectiveApi<layout::tags, layout::capacities> dma_collective_async{{}, {17408, 40 * 512}};
}  // namespace pto
