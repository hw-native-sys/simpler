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
#include "../../../gate/kernels/orchestration/draft.h"

namespace dsv41::draft_moe {
constexpr wse::DmaLayout<Ranks> hidden_blocks() {
    wse::DmaLayout<Ranks> blocks{};
    unsigned offset = 0;
    for (unsigned r = 0; r < UpRanks; ++r) {
        unsigned bytes = Tokens * (r < LocalUp ? 99 : 66);
        blocks[r] = {0, offset, bytes};
        offset += bytes;
    }
    return blocks;
}
constexpr auto Hidden = hidden_blocks();
constexpr auto HiddenReq = wse::uniform_requirements(Ranks, 0, [](unsigned, unsigned r, unsigned) {
    return wse::allgatherv_requirements(r, Hidden);
});
static_assert(HiddenReq.scratch_bytes == 0);
struct FfnTables {
    wse::CollectiveGroup<Ranks> group;
    Buffers hidden;
};
struct alignas(64) FfnWorkspace {
    FfnTables table;
    alignas(64) uint8_t hidden_notify[wse::collective_counter_bytes(HiddenReq.counter_count)];
    alignas(64) uint8_t panel[Tokens * 99];
    alignas(64) uint8_t panels[2 * HiddenBytes];
};
static_assert(std::is_standard_layout_v<FfnWorkspace> && sizeof(FfnWorkspace) <= 64 * 1024);
}  // namespace dsv41::draft_moe
