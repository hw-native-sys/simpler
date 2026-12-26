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
constexpr uint64_t STAT_SRC = ALL_STATS + 5 * 32 * 4;
constexpr uint64_t STAT_SCRATCH = STAT_SRC + 128;
constexpr uint64_t COMM_ACK = STAT_SCRATCH + 640;
constexpr uint64_t RELEASE_NOTIFY = COMM_ACK + 32;
constexpr uint64_t COMM_NOTIFY = COMM_ACK + 64;
constexpr uint64_t COMM_NOTIFY_BYTES = 320;
constexpr uint64_t PAIR_NOTIFY = COMM_NOTIFY + 8;
constexpr uint64_t MAX_NOTIFY = COMM_NOTIFY + 16;
constexpr uint64_t MASS_NOTIFY = COMM_NOTIFY + 40;
constexpr uint64_t OUTPUT_NOTIFY = COMM_NOTIFY + 64;
constexpr uint64_t SYNC_NOTIFY = COMM_NOTIFY + 96;
constexpr uint64_t STATS_TABLE = COMM_NOTIFY + 128;
static_assert(COMM_ACK + 8 <= RELEASE_NOTIFY && RELEASE_NOTIFY + 8 <= PAIR_NOTIFY);
static_assert(PAIR_NOTIFY + 8 <= MAX_NOTIFY && MAX_NOTIFY + 3 * 8 <= MASS_NOTIFY);
static_assert(MASS_NOTIFY + 3 * 8 <= OUTPUT_NOTIFY && OUTPUT_NOTIFY + 3 * 8 <= SYNC_NOTIFY);
static_assert(SYNC_NOTIFY + 3 * 8 <= STATS_TABLE);
constexpr uint64_t PARTIAL_O = COMM_NOTIFY + COMM_NOTIFY_BYTES;
constexpr uint64_t RELAY_O = PARTIAL_O + 56 * 512 * 4;
constexpr uint64_t GATHERED_O = PARTIAL_O + 64 * 512 * 4;
constexpr uint64_t OUTPUT = GATHERED_O + 20 * 512 * 4;
constexpr uint64_t WORKSPACE_BYTES = OUTPUT + 32 * 512 * 2;
constexpr unsigned FIELDS = 11;
constexpr unsigned PAGED_FIELDS = 4;
constexpr unsigned SINK_BYTES = 128;
constexpr unsigned MASK_BYTES = 512;
constexpr unsigned PAIR_BYTES = 40;
constexpr uint64_t REUSE = 1ull << 40;
constexpr uint64_t DYNAMIC_COUNTS = 1ull << 41;
// Reuse the two device-local Scan IDs after their last consumer has drained.
constexpr unsigned PAIR_GROUP = 0;
static_assert(ALL_STATS == 65600 && STAT_SRC == 66240 && COMM_NOTIFY == 67072 && PARTIAL_O == 67392);
static_assert(RELAY_O + 16384 == GATHERED_O && GATHERED_O == 198464 && OUTPUT == 239424 && WORKSPACE_BYTES == 272192);
}  // namespace sparse_attn_layout
