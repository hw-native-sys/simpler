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
#include "../../../window_qkv/kernels/orchestration/layout.h"

namespace layout {
constexpr uint32_t TAG_KV_SUM = 18;
constexpr wse::DmaTag tags[][1] = {{{TAG_KV_SUM, KV_SUM}}};
// Simulator bounds follow table column order.
constexpr uint64_t capacities[] = {8 * 512 * sizeof(float)};
}  // namespace layout

namespace pto {
constexpr CollectiveApi<layout::tags, layout::capacities> dma_collective_async{
    {0, layout::HIDDEN}, {layout::ARENA_BYTES, 40 * 512}
};
}  // namespace pto
