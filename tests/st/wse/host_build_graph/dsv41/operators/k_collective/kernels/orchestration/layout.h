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

namespace layout::k {
// Only the first eight rows of the 128x128 FP32 allocation feed postprocessing.
// Use two disjoint 4 KiB ranges after those rows for the result and inbox.
constexpr unsigned Members = 8, Row = 128 * sizeof(float), Payload = Members * Row;
constexpr uint32_t TAG_REDUCE = 111;
constexpr uint32_t TAG_REDUCE_SCATTER = 112;
constexpr uint32_t TAG_OWNER = 113;
constexpr wse::DmaTag tags[][3] = {{{TAG_REDUCE, Payload}, {TAG_REDUCE_SCATTER, Payload}, {TAG_OWNER, 0}}};
// Simulator bounds follow table column order.
constexpr uint64_t capacities[] = {Payload, Row, Payload};
}  // namespace layout::k

namespace pto {
constexpr CollectiveApi<layout::k::tags, layout::k::capacities> dma_collective_async{
    {2, 0, sizeof(float)}, {2 * layout::k::Payload, layout::k::Payload}
};
}  // namespace pto
