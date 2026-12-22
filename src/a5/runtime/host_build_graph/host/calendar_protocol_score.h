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

#include "calendar_event_score.h"
#include "calendar_template.h"

namespace simpler::percounter {

struct CalendarPhase;

namespace calendar_detail {

// Replays already encoded rows. The caller has validated the placement against shape.
bool replay_calendar_protocol(
    const CalendarPhase &phase, uint32_t clusters, const CalendarPlan &plan, const Shape &shape,
    const range_calendar_detail::RangeCalendarTemplate &layout, const std::vector<std::byte> &bytes,
    const std::vector<CalendarRowCost> &costs, const CalendarEventCosts &events, uint64_t &prediction,
    bool allow_fused_fanins
);

}  // namespace calendar_detail

bool evaluate_calendar_protocol(
    const CalendarPhase &phase, uint32_t clusters, const CalendarPlan &plan, const std::vector<CalendarRowCost> &costs,
    const CalendarEventCosts &events, uint64_t *prediction, bool allow_fused_fanins,
    const range_calendar_detail::PreparedOrdinaryCalendar *prepared = nullptr
);

}  // namespace simpler::percounter
