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
#include <cstdint>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>

namespace layout {
inline constexpr uint32_t align_up(uint32_t n) { return (n + 63u) & ~63u; }
template <size_t N>
struct Table {
    wse::CollectiveGroup<N> group;
    std::array<wse::CollectiveBuffer, N> buffers;
};
inline constexpr uint64_t QR_INPUT = 0;
inline constexpr uint64_t QR_SCALES = 10240;
inline constexpr uint64_t WQ = 10560;
inline constexpr uint64_t SQ = 665920;
inline constexpr uint64_t ROTATION = 686400;
inline constexpr uint64_t QUERY = 688448;
inline constexpr uint64_t HIDDEN = 0;
inline constexpr uint64_t KV_CODES = 2048;
inline constexpr uint64_t KV_SCALES = 3072;
inline constexpr uint64_t WKV = 3136;
inline constexpr uint64_t SKV = 68672;
inline constexpr uint64_t KV_SUM = 70720;
inline constexpr uint64_t KV_ROTATION = 87104;
inline constexpr uint64_t KV_BYTES = 89152;

inline constexpr uint32_t KV_RANKS = 40;
inline constexpr uint32_t KV_PAYLOAD = 8u * 512u * sizeof(float);
inline constexpr auto KV_REDUCE_REQ =
    wse::uniform_requirements(KV_RANKS, KV_PAYLOAD, wse::allreduce_requirements<float>);
inline constexpr uint32_t KV_READY = 0;
inline constexpr uint32_t KV_TABLE = 64;
inline constexpr uint32_t KV_DST = KV_TABLE + align_up(sizeof(Table<KV_RANKS>));
inline constexpr uint32_t KV_SCRATCH = KV_DST + KV_PAYLOAD;
inline constexpr uint32_t KV_NOTIFY = KV_SCRATCH + align_up(KV_REDUCE_REQ.scratch_bytes);
inline constexpr uint32_t KV_NOTIFY_BYTES =
    align_up(static_cast<uint32_t>(wse::collective_counter_bytes(KV_REDUCE_REQ.counter_count)));
inline constexpr uint32_t KV_REQUIRED = KV_NOTIFY + KV_NOTIFY_BYTES;
inline constexpr uint32_t KV_WORKSPACE_BYTES = 53248;
static_assert(KV_REQUIRED <= KV_WORKSPACE_BYTES);
}  // namespace layout
