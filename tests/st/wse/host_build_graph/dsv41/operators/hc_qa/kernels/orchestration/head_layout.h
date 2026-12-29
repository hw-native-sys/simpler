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

namespace dsv41::hc_head {
inline constexpr unsigned HiddenRanks = 80, VocabRanks = vocab::Ranks, Rows = 8, Width = 64;
inline constexpr unsigned ShardBytes = Rows * Width * sizeof(uint16_t);
inline constexpr auto Hidden = [] {
    wse::DmaLayout<VocabRanks> layout{};
    for (unsigned rank = 0; rank < HiddenRanks; ++rank)
        layout[rank] = {0, rank * ShardBytes, ShardBytes};
    return layout;
}();
inline constexpr auto Stats = wse::uniform_requirements(HiddenRanks, Rows * sizeof(float), wse::allgather_requirements);
inline constexpr auto Replica = wse::uniform_requirements(VocabRanks, 0, [](unsigned, unsigned rank, unsigned) {
    return wse::allgatherv_requirements(rank, Hidden);
});
static_assert(Stats.scratch_bytes == 0 && Replica.scratch_bytes == 0);

template <unsigned Ranks>
struct Tables {
    wse::CollectiveGroup<Ranks> group;
    std::array<wse::CollectiveBuffer, Ranks> buffers;
};

struct alignas(64) Statistics {
    Tables<HiddenRanks> square;
    alignas(64) float scratch[4][32];
    alignas(64) float partial[Rows], contributions[HiddenRanks][Rows];
    alignas(Stats.alignment) uint8_t square_counts[wse::collective_counter_bytes(Stats.counter_count)];
};

struct alignas(64) Distribution {
    alignas(64) uint16_t packed[HiddenRanks][Rows][Width];
    alignas(Replica.alignment) uint8_t replica_counts[wse::collective_counter_bytes(Replica.counter_count)];
    Tables<VocabRanks> replica;
};
static_assert(std::is_standard_layout_v<Statistics> && std::is_standard_layout_v<Distribution>);
static_assert(sizeof(Statistics) + sizeof(Distribution) <= 96 * 1024);
}  // namespace dsv41::hc_head
