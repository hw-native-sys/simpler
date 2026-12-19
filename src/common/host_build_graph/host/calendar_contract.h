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
#include <stdint.h>

#include <vector>

// All IDs are logical, never pointers or physical lane numbers. Rounds start at
// one. A zero predecessor denotes a root. Peers and participants are rank masks.
enum class CalendarPortRole : uint32_t { Publish = 1, FusedPublish = 2, Receive = 3 };

struct CalendarPort {
    uint32_t round;
    CalendarPortRole role;
    uint32_t first_block, block_count, contribution, window;
    uint64_t participants, peers;
    uint32_t predecessor;
    // The code generator supplies these trailing fields. Local PGO uses measured row costs.
    uint32_t model, prefix, tail, transit, margin{0};
};

namespace simpler::hbg {
struct CalendarResources {
    int32_t task;
    std::vector<int32_t> predecessors;
};

struct CalendarCommunication {
    int32_t task;
    std::vector<CalendarPort> ports;
};

// One bind owns all storage. Nothing in this declaration enters a device image.
struct CalendarContract {
    std::vector<CalendarResources> resources;
    std::vector<CalendarCommunication> communication;
};
}  // namespace simpler::hbg
