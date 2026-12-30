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
constexpr unsigned Weight = Packet + 50688;
constexpr unsigned WeightScales = Weight + 1966080;
constexpr unsigned GateWeight = WeightScales + 61440;
constexpr unsigned ImageMask = GateWeight + 1024;
constexpr unsigned KV = ImageMask + 64;
constexpr unsigned Rows = KV + 5120, Codes = Rows + 768, Scales = Codes + 49152;
constexpr unsigned Windows = 0, Multipliers = 32, Buckets = 64, Offsets = 160, Count = 256, TableIds = 260;
static_assert(64 + static_cast<unsigned>(wse::collective_counter_bytes(StatsReq.counter_count)) <= NotifyBytes);
static_assert(Notify == 17344 && Packet == 17856 && Weight == 68544 && KV == 2097152);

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
constexpr unsigned lookup_base(unsigned rank, bool observe) {
    return !observe ? KV : (rank == 0 ? Scales + 1536 : Rows + 192);
}
constexpr unsigned table_codes(unsigned count) { return (TableIds + 4 * count + 63) / 64 * 64; }
}  // namespace dsv41::engram::layout
