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
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>

// One immutable table per Core. Keep it above the replay state in the 512 KiB test window.
constexpr unsigned TABLE_OFFSET = 502000;
constexpr unsigned REPLAY_STATE = 501064;
template <size_t N>
using Buffers = std::array<wse::CollectiveBuffer, N>;

struct TestTables {
    wse::CollectiveGroup<8> group;
    Buffers<8> broadcast, gather, scatter, ag, aa, agv, reduce, rs, ar, tail, maximum, minimum, large;
    wse::DmaLayout<8> agv_blocks, gather_blocks;
    wse::CollectiveGroup<6> subgroup;
    Buffers<6> six, broadcast6, gather6, scatter6, ag6, reduce6, rs6;
    Buffers<8> sparse;
    std::array<wse::AllToAllVSend, 2> sparse_sends;
    wse::AllToAllVReceive sparse_receive;
    std::array<wse::AllToAllVSend, 8> sends;
    uint32_t count;
    wse::AllToAllVReceive receive;
    std::array<wse::AllToAllVSend, 8> replay;  // Prefixes of 4 through 32 bytes.
};
static_assert(TABLE_OFFSET % alignof(TestTables) == 0 && TABLE_OFFSET + sizeof(TestTables) <= 512 * 1024);
