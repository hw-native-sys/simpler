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

#include <wse/collective.h>
#include "../../../engram/kernels/orchestration/layout.h"

namespace layout::engram {
constexpr unsigned Tokens = 8;
constexpr unsigned Streams = 4;
constexpr unsigned Hidden = 5120;
constexpr unsigned Owners = 80;
constexpr unsigned LookupOwners = 4;
constexpr unsigned Shard = Hidden / Owners;
constexpr unsigned HashCols = 24;
constexpr unsigned RowWidth = 256;
constexpr unsigned InputWidth = HashCols * RowWidth;
constexpr unsigned LocalOutput = (Streams + 1) * Shard;
constexpr unsigned TileCols = 32;
constexpr unsigned PanelK = 128;
constexpr unsigned PeCount = 4;
constexpr unsigned LookupTokens = Tokens / LookupOwners;
constexpr unsigned ScaleCols = InputWidth / 32;
constexpr unsigned PacketRowBytes = InputWidth + ScaleCols;
constexpr unsigned LookupPacketBytes = LookupTokens * PacketRowBytes;
constexpr unsigned LookupRowBytes = LookupTokens * HashCols * sizeof(int32_t);
constexpr unsigned StatsWidth = 32;

// Once projection finishes, the lookup packet storage can hold the reduction inbox.
constexpr unsigned StatBytes = Streams * StatsWidth * sizeof(float);
static_assert(Owners * StatBytes <= layout::Weight - layout::Packet);
static_assert(StatBytes <= LookupPacketBytes);
constexpr uint32_t TAG_LOOKUP = 121;
constexpr uint32_t TAG_ROWS = 122;
constexpr uint32_t TAG_STATS = 123;
constexpr wse::DmaTag tags[][3] = {
    {{TAG_LOOKUP, layout::Packet}, {TAG_ROWS, layout::Rows}, {TAG_STATS, layout::SourcePacket}}
};
// Simulator bounds follow table column order.
constexpr uint64_t capacities[] = {LookupOwners * LookupPacketBytes, LookupOwners *LookupRowBytes, StatBytes};
}  // namespace layout::engram

namespace pto {
constexpr CollectiveApi<layout::engram::tags, layout::engram::capacities> dma_collective_async{
    {0}, {layout::Packet, layout::engram::Owners *layout::engram::StatBytes}
};
}  // namespace pto
