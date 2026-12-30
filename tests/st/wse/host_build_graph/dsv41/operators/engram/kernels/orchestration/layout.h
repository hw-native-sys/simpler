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
namespace dsv41::engram::layout {
template <size_t N>
struct Table {
    wse::CollectiveGroup<N> group;
    std::array<wse::CollectiveBuffer, N> buffers;
};
constexpr unsigned Stats = 0;
constexpr unsigned PacketSrc = 384;
constexpr unsigned RowSrc = PacketSrc + 12672;
constexpr unsigned StatsF64Bytes = 4 * 24 * sizeof(double);
constexpr auto StatsReq = wse::uniform_requirements(80, StatsF64Bytes, wse::allreduce_requirements<double>);
constexpr unsigned StatsF64Src = RowSrc + 192;
constexpr unsigned StatsF64Dst = StatsF64Src + StatsF64Bytes;
constexpr unsigned StatsF64Scratch = StatsF64Dst + StatsF64Bytes;
constexpr unsigned Notify = 17344;
static_assert(StatsF64Scratch + StatsReq.scratch_bytes <= Notify);
constexpr unsigned NotifyBytes = 512;
constexpr unsigned Packet = Notify + NotifyBytes;
constexpr unsigned KV = 119744;
constexpr unsigned Rows = KV + 5120, Codes = Rows + 768, Scales = Codes + 49152;
static_assert(64 + static_cast<unsigned>(wse::collective_counter_bytes(StatsReq.counter_count)) <= NotifyBytes);
static_assert(Notify == 17344 && Packet == 17856 && Packet + 50688 == 68544);

struct Directory {
    uint8_t ready[64];
    Table<80> statistics;
    Table<4> pkt_ag;
    Table<20> pkt_bcast;
    Table<4> rows_gather;
};
constexpr unsigned DirectoryBytes = 4608;
constexpr unsigned LookupExtra = 51200;
static_assert(sizeof(Directory) <= DirectoryBytes);
}  // namespace dsv41::engram::layout

namespace dsv41::engram {
constexpr unsigned LayerOwners = 80;
constexpr unsigned owner_rank(unsigned o) { return 4 * (o % 30) + o / 30; }
constexpr unsigned work_bytes(unsigned rank) { return layout::Packet + 50688 + (rank < 4 ? layout::LookupExtra : 0); }
constexpr unsigned directory_offset(unsigned rank) { return (work_bytes(rank) + 127) / 128 * 128; }
constexpr unsigned workspace_bytes(unsigned o) {
    return owner_rank(o) < LayerOwners ? directory_offset(owner_rank(o)) + layout::DirectoryBytes : 0;
}
constexpr unsigned PanelBytes = 128 * 320;
constexpr unsigned PanelGroupBytes = 8 * PanelBytes;
constexpr unsigned ScaleOffset = 6 * PanelGroupBytes;
constexpr unsigned GateOffset = 61440;
constexpr unsigned TableOffset = ScaleOffset + GateOffset + 1024;
constexpr unsigned weight_bytes(unsigned o) {
    const auto rank = owner_rank(o);
    return rank < LayerOwners ? TableOffset + (rank < 4 ? 48 * 264 : 0) : 0;
}
}  // namespace dsv41::engram
