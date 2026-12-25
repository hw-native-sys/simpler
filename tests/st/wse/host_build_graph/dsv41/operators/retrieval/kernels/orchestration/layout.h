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
#include <type_traits>

namespace dsv41::retrieval {
inline constexpr unsigned Stripes = 15;
inline constexpr unsigned Blocks = 2 * Stripes;
inline constexpr unsigned Fields = 5;
// Low bit selects the local token group. Higher bits name the optional full-die group.
inline constexpr unsigned LayerGroup = 4;
inline constexpr unsigned DirectLayerGroup = 24;
inline constexpr uint32_t Absent = UINT32_MAX;

enum Role : uint32_t {
    Active = 1,
    Merge = 2,
    Root = 4,
    C1 = 8,
    Rescan = 16,
    Gather = 32,
    Return = 64,
    LocalCache = 128,
    Prepadded = 256,
    Observe = 512,
    Candidates = 1024,
    FaReplica = 2048,
    PoolReplica = 4096,
};

struct Participant {
    uint32_t token, stripe, roles, visible;
};

struct Plan {
    Participant member;
    uint32_t first, end, rows, take, count;
    uint32_t first_page, page_count, cache_rows, query_stride;
    uint32_t cache, scores, ids, values, codes, scales;
    uint32_t summaries, summary_count, returned;
    uint32_t compact_ids, compact_scores, scratch, capacity;
    uint32_t header, total, merge_stripe, root_stripe, block_output, local_blocks;
};

static_assert(std::is_trivially_copyable_v<Plan> && std::is_standard_layout_v<Plan> && sizeof(Plan) == 128);
static_assert(
    std::is_trivially_copyable_v<Participant> && std::is_standard_layout_v<Participant> && sizeof(Participant) == 16
);
}  // namespace dsv41::retrieval
