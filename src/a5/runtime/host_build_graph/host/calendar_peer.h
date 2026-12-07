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
#include <utility>
#include <vector>

#include "scheduler/calendar_wire.h"

namespace simpler::percounter {

struct CalendarPhase;
struct RangeCalendarImage;

namespace range_calendar_detail {

struct CalendarWaitPlan;
struct RangeCalendarTemplate;

// One wait per physical worker per launch. The send list can contain several workers
// (fan-out); the ordinal identifies a source within its destination's wait.
struct PeerTask {
    std::vector<CalendarPeerSend> sends;
    uint16_t input_count{0};
    std::vector<uint32_t> spmd_targets;
    uint32_t first_spmd_receiver{UINT32_MAX};
    bool multiple_spmd_receivers{false};
    uint32_t token_begin{0};
    uint32_t fanout_index{UINT32_MAX};
};

struct CalendarPeerPlan {
    std::vector<std::pair<uint32_t, uint16_t>> row_flags;
    std::vector<std::pair<uint32_t, PeerTask>> tasks;
    std::vector<CalendarPeerEndpoint> endpoints;
    uint32_t fanout_count{0};
    uint32_t single_waits{0};
    uint32_t double_waits{0};
    uint32_t spmd_edges{0};
    uint32_t spmd_wait_rows{0};
};

CalendarPeerPlan plan_peer_notifications(
    const CalendarPhase &phase, const RangeCalendarTemplate &tmpl, const CalendarWaitPlan &waits, bool enable_peer_hints
);

bool emit_peer_notifications(
    RangeCalendarImage &image, const RangeCalendarTemplate &tmpl, const CalendarPeerPlan &plan,
    std::vector<uint32_t> &fanout_offsets
);

}  // namespace range_calendar_detail

}  // namespace simpler::percounter
