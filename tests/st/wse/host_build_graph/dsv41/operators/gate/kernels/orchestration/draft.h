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
#include <type_traits>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>

namespace dsv41::draft_moe {
constexpr unsigned Ranks = 80, Tokens = 8, Valid = 7, TopK = 3, Experts = 128;
constexpr unsigned LocalUp = 24, SharedUp = 36, UpRanks = LocalUp + SharedUp;
constexpr unsigned XBytes = Tokens * 64 * 2, LogitBytes = Tokens * Experts * sizeof(float);
constexpr unsigned HiddenBytes = Tokens * (2304 + 72);

struct Selection {
    int32_t ids[TopK];
    float weights[TopK];
};
struct Dispatch {
    uint64_t count;
    int32_t rows[Tokens];
};
static_assert(sizeof(Selection) == 24 && sizeof(Dispatch) == 40);
static_assert(std::is_trivially_copyable_v<Selection> && std::is_standard_layout_v<Selection>);
static_assert(std::is_trivially_copyable_v<Dispatch> && std::is_standard_layout_v<Dispatch>);

constexpr wse::DmaLayout<Ranks> selection_blocks() {
    wse::DmaLayout<Ranks> blocks{};
    for (unsigned r = 0; r < Tokens; ++r)
        blocks[r] = {0, r * static_cast<unsigned>(sizeof(Selection)), sizeof(Selection)};
    return blocks;
}

constexpr auto Selections = selection_blocks();
constexpr auto SumReq = wse::uniform_requirements(Ranks, LogitBytes, wse::allreduce_requirements<float>);
constexpr auto XReq = wse::uniform_requirements(Ranks, XBytes, wse::allgather_requirements);
constexpr auto SelectReq = wse::uniform_requirements(Ranks, 0, [](unsigned, unsigned r, unsigned) {
    return wse::allgatherv_requirements(r, Selections);
});
static_assert(XReq.scratch_bytes == 0 && SelectReq.scratch_bytes == 0);

using Buffers = std::array<wse::CollectiveBuffer, Ranks>;
struct GateTables {
    wse::CollectiveGroup<Ranks> group;
    Buffers sum, x, selection;
};
struct alignas(64) GateWorkspace {
    GateTables table;
    alignas(64) uint8_t scratch[SumReq.scratch_bytes];
    alignas(64) uint8_t sum_notify[wse::collective_counter_bytes(SumReq.counter_count)];
    alignas(64) uint8_t x_notify[wse::collective_counter_bytes(XReq.counter_count)];
    alignas(64) uint8_t select_notify[wse::collective_counter_bytes(SelectReq.counter_count)];
    alignas(64) float partial[Tokens * Experts], logits[Tokens * Experts];
    alignas(64) uint8_t x_shards[Ranks * XBytes];
    alignas(64) uint8_t radix[6464];
    alignas(64) Selection choice;
};
static_assert(std::is_standard_layout_v<GateWorkspace> && sizeof(GateWorkspace) <= 128 * 1024);
}  // namespace dsv41::draft_moe
