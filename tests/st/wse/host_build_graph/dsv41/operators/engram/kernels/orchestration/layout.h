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
#include <wse/collective_requirements.h>
namespace layout {
constexpr unsigned Stats = 0;
constexpr unsigned PacketSrc = 384;
constexpr unsigned RowSrc = PacketSrc + 12672;
constexpr unsigned StatsPartial = RowSrc + 192;
constexpr unsigned StatsTotal = StatsPartial + 4 * 256;
constexpr unsigned StatsScratch = StatsTotal + 4 * 256;
constexpr unsigned Notify = StatsScratch + 4 * 512;
constexpr unsigned NotifyBytes = 512;
constexpr unsigned Packet = Notify + NotifyBytes;
constexpr unsigned Weight = Packet + 50688;
constexpr unsigned WeightScales = Weight + 1966080;
constexpr unsigned GateWeight = WeightScales + 61440;
constexpr unsigned ImageMask = GateWeight + 1024;
constexpr unsigned KV = ImageMask + 64;
constexpr unsigned Rows = KV + 5120, Codes = Rows + 768, Scales = Codes + 49152;
constexpr unsigned Windows = 0, Multipliers = 32, Buckets = 64, Offsets = 160, Count = 256, TableIds = 260;
constexpr auto StatsReq = wse::allreduce_requirements<double>(80, 0, 1024);
static_assert(StatsReq.scratch_bytes == 2032 && StatsReq.counter_count == 13);
static_assert(Packet == 17856 && Weight == 68544 && KV == 2097152);
constexpr unsigned DirectoryBytes = 80 * 4 + 80 * 32 + 4 * 4 + 4 * 32 + 20 * 4 + 20 * 32 + 4 * 32;
constexpr unsigned lookup_base(unsigned rank, bool observe) {
    return !observe ? KV : (rank == 0 ? Scales + 1536 : Rows + 192);
}
constexpr unsigned table_codes(unsigned count) { return (TableIds + 4 * count + 63) / 64 * 64; }
}  // namespace layout
