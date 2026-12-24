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
#include <vector>

#include "scheduler/calendar_wire.h"
#include "calendar_waits.h"

namespace simpler::percounter {

struct CalendarPhase;
struct CalendarPlan;
struct HostGraphTemplate;
struct RangeCalendarImage;

namespace range_calendar_detail {

enum class CompletionObserver : uint8_t { PhaseExit, DoneWait, BarrierOnly };

struct RangeCalendarTemplate {
    uint32_t worker_count{0};
    std::vector<uint32_t> indexes;
    std::vector<CalendarRow> rows;
    std::vector<CalendarLocalJoin> joins;
    std::vector<std::array<uint32_t, PLATFORM_CORES_PER_BLOCKDIM>> binding_indexes;
    std::vector<bool> plain_workers;
    std::vector<bool> polls_task_fanins;
    std::vector<CompletionObserver> completion_observers;
    CalendarWaitPlan waits;
    uint32_t binding_count{0};
    uint32_t rows_offset{0};
};

// Ordinary single-phase rows and joins have image-relative offsets and no
// bind-local addresses. Keep the emitted prefix together with its wait plan.
struct PreparedOrdinaryCalendar {
    RangeCalendarTemplate layout;
    std::vector<std::byte> prefix;

    CalendarExecutionRow row(uint32_t index) const;
};

bool prepare_ordinary_calendar(
    const CalendarPhase &phase, const CalendarPlan &plan, uint32_t clusters, PreparedOrdinaryCalendar &prepared
);

struct PreparedRangeTemplate {
    RangeCalendarTemplate layout;
    std::vector<CalendarExecutionRow> execution_rows;
    bool has_join_table{false};
};

bool prepare_range_template(
    const CalendarPhase &phase, const CalendarPlan &plan, uint32_t clusters, PreparedRangeTemplate &prepared
);

uint32_t append_range_template(RangeCalendarImage &image, const PreparedRangeTemplate &prepared);

bool emit_template(
    RangeCalendarImage &image, const CalendarPhase &phase, const CalendarPlan &plan, uint32_t clusters,
    RangeCalendarTemplate &result
);

}  // namespace range_calendar_detail

}  // namespace simpler::percounter
