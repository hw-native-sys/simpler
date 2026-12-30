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
#include <cstddef>
#include <cstdint>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>

namespace dsv41::window_cache::layout {
template <size_t N>
struct Table {
    wse::CollectiveGroup<N> group;
    std::array<wse::CollectiveBuffer, N> buffers;
};

inline constexpr uint32_t WorkspaceBytes = 24576u;
inline constexpr uint32_t ShardBytes = 136u;
inline constexpr uint32_t ReticleBytes = 8u * ShardBytes;
inline constexpr uint32_t FullBytes = 32u * ShardBytes;

inline constexpr uint32_t BcastDstOff = 0u;
inline constexpr uint32_t BcastSrcOff = 4416u;
inline constexpr uint32_t AgDstOff = 8832u;
inline constexpr uint32_t RetBufOff = 13184u;
inline constexpr uint32_t GatherDstOff = 14272u;
inline constexpr uint32_t GatherScratchOff = 15552u;
inline constexpr uint32_t GatherScratchCap = 1536u;
inline constexpr uint32_t DummySrcOff = 17088u;
inline constexpr uint32_t NotifyOff = 17280u;
inline constexpr uint32_t GatherNotifyStride = 128u;
inline constexpr uint32_t AgNotifyOff = NotifyOff + 4u * GatherNotifyStride;
inline constexpr uint32_t BcastNotifyOff = AgNotifyOff + 128u;
inline constexpr uint32_t HeaderOff = 18048u;
inline constexpr uint32_t GatherTblBaseOff = 18112u;
inline constexpr uint32_t GatherTblStride = 384u;
inline constexpr uint32_t AgTblOff = GatherTblBaseOff + 4u * GatherTblStride;
inline constexpr uint32_t BcastTblOff = AgTblOff + 256u;

struct Header {
    uint32_t gather_mask;
    uint32_t gather_n[4];
    uint32_t is_rep;
    uint32_t rep_ret;
    uint32_t is_recv;
    uint8_t gather_perm[4][8];
};
inline constexpr uint32_t ReceiveFlag = WorkspaceBytes - 4;
inline constexpr uint32_t Representative = HeaderOff + offsetof(Header, is_rep);
inline constexpr uint32_t GatherSize = HeaderOff + offsetof(Header, gather_n);
static_assert(BcastTblOff + sizeof(Table<20>) <= ReceiveFlag);
static_assert(sizeof(Header) == 64);
static_assert(wse::uniform_requirements(9, ShardBytes, wse::gather_requirements).scratch_bytes <= GatherScratchCap);
static_assert(
    wse::collective_counter_bytes(wse::uniform_requirements(9, ShardBytes, wse::gather_requirements).counter_count) <=
    GatherNotifyStride
);
static_assert(
    wse::collective_counter_bytes(
        wse::uniform_requirements(4, ReticleBytes, wse::allgather_requirements).counter_count
    ) <= 128u
);
static_assert(
    wse::collective_counter_bytes(
        wse::uniform_requirements(20, FullBytes, wse::broadcast_requirements).counter_count
    ) <= 64u
);
static_assert(sizeof(Table<9>) <= GatherTblStride);
static_assert(sizeof(Table<4>) <= 256u);
static_assert(BcastTblOff + sizeof(Table<20>) <= WorkspaceBytes);
}  // namespace dsv41::window_cache::layout
