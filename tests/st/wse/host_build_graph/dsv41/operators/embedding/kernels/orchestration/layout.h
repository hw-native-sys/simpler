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
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>

#include "../../../lm_head/kernels/orchestration/vocabulary.h"

namespace dsv41::embedding {
// Up to eight local rows, each distributed to the 80 H64 owners.
struct alignas(64) Workspace {
    wse::CollectiveGroup<120> group;
    uint32_t source, destinations[80], ids[8], valid;
    uint16_t rows[8][64];
    uint32_t counter[2];
    wse::AllToAllVSend sends[8 * 80];
};
static_assert(sizeof(Workspace) <= 24576);
static_assert(wse::collective_counter_bytes(1) == sizeof(Workspace::counter));
}  // namespace dsv41::embedding
