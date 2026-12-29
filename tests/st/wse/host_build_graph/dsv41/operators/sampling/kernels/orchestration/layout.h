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

namespace dsv41::sampling {
inline constexpr unsigned Ranks = vocab::Ranks, Rows = 8, PeCount = 4;

inline constexpr auto Scores =
    wse::uniform_requirements(Ranks, Rows * sizeof(float), wse::allreduce_requirements<float>);
inline constexpr auto Ids = wse::uniform_requirements(Ranks, Rows * sizeof(int32_t), wse::reduce_requirements<int32_t>);

struct Winner {
    float score;
    int32_t id;
};

struct Tables {
    wse::CollectiveGroup<Ranks> group;
    std::array<wse::CollectiveBuffer, Ranks> scores, ids;
};

struct Result {
    int32_t predictions[Rows];
    int32_t status;
};

struct Workspace {
    Tables tables;
    Winner lanes[PeCount][Rows];
    float local[Rows], maximum[Rows];
    alignas(64) float peaks[PeCount][16];
    alignas(Scores.alignment) uint8_t score_scratch[Scores.scratch_bytes];
    alignas(Ids.alignment) uint8_t id_scratch[Ids.scratch_bytes];
    alignas(uint32_t) uint8_t score_counts[wse::collective_counter_bytes(Scores.counter_count)];
    alignas(uint32_t) uint8_t id_counts[wse::collective_counter_bytes(Ids.counter_count)];
    int32_t candidates[Rows];
};

static_assert(std::is_standard_layout_v<Workspace> && std::is_trivially_copyable_v<Workspace>);
static_assert(sizeof(Result) == (Rows + 1) * sizeof(int32_t) && sizeof(Workspace) <= 10 * 1024);
}  // namespace dsv41::sampling
