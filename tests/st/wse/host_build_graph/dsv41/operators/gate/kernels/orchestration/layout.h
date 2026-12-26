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
    uint32_t x, source, weight, scores, score_lanes, score_comm, score_notify;
    uint32_t bias, scratch, selection;
    uint32_t input_plan, input_notify;
    uint32_t x_lanes, x_stage, x_notify;
    uint32_t selection_peers;
    uint32_t full, selected, requests, external_q, external_s, pair, dispatch, dispatch_src;
    uint32_t slot_lanes, slot_notify;
};
static_assert(sizeof(Layout) == 26 * 4);
}  // namespace dsv41::gate
