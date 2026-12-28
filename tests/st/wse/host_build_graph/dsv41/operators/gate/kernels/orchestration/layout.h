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
namespace dsv41::gate {
struct Layout {
    uint32_t x, source, weight, scores, score_peers, bias, scratch, selection, x_peers, selection_peers, full, selected,
        requests, external_q, external_s, pair, dispatch, root, shared;
};
static_assert(sizeof(Layout) == 19 * 4);

// Nonzero role bits [42:47] encode layer + 1 on EP2 routed roots only.
constexpr unsigned PacketBytes = 8 * (5120 + 160 + 8);
constexpr unsigned ExchangeBytes = 2 * PacketBytes + sizeof(uint32_t);
constexpr unsigned window_base(unsigned layer, unsigned slot) { return 1 + 9 * layer + 3 * slot; }
}  // namespace dsv41::gate
