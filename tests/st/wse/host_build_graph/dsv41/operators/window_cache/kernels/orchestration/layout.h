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

namespace dsv41::window_cache {
struct ReplicaScratch {
    uint32_t counters[2];
    uint8_t staging[32][136];
    wse::CollectiveGroup<120> group;
    std::array<wse::AllToAllVSend, 80> sends;
    wse::AllToAllVReceive receive;
    unsigned count;
};
static_assert(
    wse::collective_counter_bytes(wse::alltoallv_requirements(32 * 136).counter_count) ==
    sizeof(ReplicaScratch::counters)
);
}  // namespace dsv41::window_cache
