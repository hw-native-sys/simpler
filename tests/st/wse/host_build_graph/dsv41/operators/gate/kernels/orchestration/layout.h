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

namespace dsv41::gate {
struct Layout {
    uint32_t x, source, weight, scores, reduced, collective, collective_table, bias, scratch, selection, full, selected,
        requests, external_q, external_s, pair, dispatch, workspace;
};
static_assert(sizeof(Layout) == 18 * 4);

template <size_t N>
struct Table {
    wse::CollectiveGroup<N> group;
    std::array<wse::CollectiveBuffer, N> buffers;
};

struct CommHeader {
    uint32_t device;
    uint32_t local_core;
    uint32_t hidden_gather_mask;
    uint32_t hidden_gather_n[4];
    uint32_t hidden_rep_slot;
    uint32_t sel_gather_n;
    uint32_t sel_is_root;
    uint32_t disp_bcast_n;
    uint32_t disp_bcast_bytes;
    uint32_t is_slot_root;
    uint32_t reserved[3];
};
static_assert(sizeof(CommHeader) == 64);

inline constexpr uint32_t BaseWsBytes = 18432u;
inline constexpr uint32_t HiddenChunkBytes = 1024u;
inline constexpr uint32_t HiddenRetBytes = 20u * HiddenChunkBytes;
inline constexpr uint32_t HiddenFullBytes = 80u * HiddenChunkBytes;
inline constexpr uint32_t SelBytes = 48u;
inline constexpr uint32_t SelFullBytes = 8u * SelBytes;

inline constexpr uint32_t InputPlanOff = 64u;
inline constexpr uint32_t NotifyOff = 2048u;
inline constexpr uint32_t HiddenGatherNotifyStride = 128u;
inline constexpr uint32_t HiddenAgNotifyOff = NotifyOff + 4u * HiddenGatherNotifyStride;
inline constexpr uint32_t SelGatherNotifyOff = HiddenAgNotifyOff + 128u;
inline constexpr uint32_t SelBcastNotifyOff = SelGatherNotifyOff + 128u;
inline constexpr uint32_t DispBcastNotifyOff = SelBcastNotifyOff + 64u;
inline constexpr uint32_t HeaderOff = 2944u;
inline constexpr uint32_t HiddenGatherTblBase = 3008u;
inline constexpr uint32_t HiddenGatherTblStride = 896u;
inline constexpr uint32_t HiddenAgTblOff = HiddenGatherTblBase + 4u * HiddenGatherTblStride;
inline constexpr uint32_t SelGatherTblOff = HiddenAgTblOff + 256u;
inline constexpr uint32_t SelBcastTblOff = SelGatherTblOff + 448u;
inline constexpr uint32_t DispBcastTblOff = SelBcastTblOff + 192u;
inline constexpr uint32_t HiddenGatherScratchOff = 9024u;
inline constexpr uint32_t HiddenGatherScratchCap = 8192u;
inline constexpr uint32_t SelGatherScratchOff = 17216u;
inline constexpr uint32_t SelGatherScratchCap = 512u;
inline constexpr uint32_t PermOff = 17728u;

inline constexpr uint32_t HiddenGatherDstOff = BaseWsBytes;
inline constexpr uint32_t HiddenRetSrcOff = HiddenGatherDstOff + 21u * HiddenChunkBytes;
inline constexpr uint32_t HiddenAgDstOff = HiddenRetSrcOff + HiddenRetBytes;
inline constexpr uint32_t SelGatherDstOff = HiddenAgDstOff + HiddenFullBytes;
inline constexpr uint32_t SelBcastSrcOff = SelGatherDstOff + 512u;
inline constexpr uint32_t DummyHiddenSrcOff = SelBcastSrcOff + 384u;
inline constexpr uint32_t DummySelSrcOff = DummyHiddenSrcOff + HiddenChunkBytes;
inline constexpr uint32_t DispBcastSrcOff = DummySelSrcOff + 64u;

static_assert(DispBcastTblOff + sizeof(Table<36>) <= HiddenGatherScratchOff);
static_assert(sizeof(Table<21>) <= HiddenGatherTblStride);
static_assert(sizeof(Table<4>) <= 256u);
static_assert(sizeof(Table<9>) <= 448u);
static_assert(sizeof(Table<3>) <= 192u);
static_assert(
    wse::uniform_requirements(21, HiddenChunkBytes, wse::gather_requirements).scratch_bytes <= HiddenGatherScratchCap
);
static_assert(wse::uniform_requirements(9, SelBytes, wse::gather_requirements).scratch_bytes <= SelGatherScratchCap);
static_assert(
    wse::collective_counter_bytes(
        wse::uniform_requirements(21, HiddenChunkBytes, wse::gather_requirements).counter_count
    ) <= HiddenGatherNotifyStride
);
static_assert(
    wse::collective_counter_bytes(
        wse::uniform_requirements(4, HiddenRetBytes, wse::allgather_requirements).counter_count
    ) <= 128u
);
static_assert(
    wse::collective_counter_bytes(wse::uniform_requirements(9, SelBytes, wse::gather_requirements).counter_count) <=
    128u
);
static_assert(
    wse::collective_counter_bytes(
        wse::uniform_requirements(3, SelFullBytes, wse::broadcast_requirements).counter_count
    ) <= 64u
);
static_assert(
    wse::collective_counter_bytes(wse::uniform_requirements(36, 81920, wse::broadcast_requirements).counter_count) <=
    64u
);
static_assert(PermOff + 128u <= BaseWsBytes);

// Nonzero role bits [42:47] encode layer + 1 on EP2 routed roots only.
constexpr unsigned PacketBytes = 8 * (5120 + 160 + 8);
constexpr unsigned ReadyOffset = 2 * PacketBytes;
constexpr unsigned ExchangeBytes = ReadyOffset + sizeof(uint32_t);
}  // namespace dsv41::gate
