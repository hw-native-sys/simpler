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
namespace sparse_attn_layout {
constexpr uint64_t META = 0;
constexpr uint64_t QUERY = 64;
constexpr uint64_t ALL_STATS = QUERY + 64 * 512 * 2;
constexpr uint64_t PARTIAL_O = ALL_STATS + 5 * 32 * 4;
constexpr uint64_t GATHERED_O = PARTIAL_O + 64 * 512 * 4;
constexpr uint64_t OUTPUT = GATHERED_O + 16 * 512 * 4;
constexpr uint64_t WORKSPACE_BYTES = OUTPUT + 32 * 512 * 2;
constexpr unsigned FIELDS = 11;
constexpr unsigned PAGED_FIELDS = 4;
constexpr unsigned SINK_BYTES = 128;
constexpr unsigned MASK_BYTES = 512;
constexpr unsigned PAIR_BYTES = 80;
constexpr uint64_t REUSE = 1ull << 40;
constexpr uint64_t DYNAMIC_COUNTS = 1ull << 41;
// Reuse the two device-local Scan IDs after their last consumer has drained.
constexpr unsigned PAIR_GROUP = 0;
// Local five-Core reduction Groups live above layer (0-7), Scan (8-15, 24) and cache-pair (16-23) IDs.
constexpr unsigned HEAD_GROUP_BASE = 32;
constexpr unsigned HEAD_CORES = 5;
static_assert(ALL_STATS == 65600 && PARTIAL_O == 66240);
static_assert(GATHERED_O == 197312 && OUTPUT == 230080 && WORKSPACE_BYTES == 262848);
}  // namespace sparse_attn_layout
