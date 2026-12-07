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

#include "calendar_peer.h"
#include "calendar_waits.h"

namespace simpler::percounter {

struct CalendarPhase;
struct CalendarPlan;
struct HostGraphTemplate;
struct RangeCalendarImage;

namespace range_calendar_detail {

inline uint32_t materialized_task_count(uint32_t body_task, uint32_t body_size) {
    return static_cast<uint32_t>(std::min<uint64_t>(
        body_size, (uint64_t{body_task} / PERCOUNTER_GRAPH_SLICE_TASKS + 1) * PERCOUNTER_GRAPH_SLICE_TASKS
    ));
}

struct RangeCalendarTemplate {
    uint32_t worker_count{0};
    std::vector<uint32_t> indexes;
    std::vector<CalendarRow> rows;
    std::vector<CalendarLocalJoin> joins;
    std::vector<std::array<uint32_t, 3>> binding_indexes;
    std::vector<bool> polls_task_fanins;
    std::vector<bool> exit_barriers;
    std::vector<int32_t> barrier_predecessors;
    std::vector<CalendarBarrierKind> handoffs;
    std::vector<CalendarBarrierKind> entry_kinds;
    std::vector<std::vector<int32_t>> barrier_inputs;
    std::vector<bool> aligned_entry;
    CalendarWaitPlan barrier_waits;
    uint32_t binding_count{0};
    uint32_t rows_offset{0};
    uint32_t graph_row_gates_offset{0};

    bool has_entry(size_t task) const { return !entry_kinds.empty() && entry_kinds[task] != CalendarBarrierKind::None; }
};

// Ordinary single-phase rows and joins have image-relative offsets and no
// bind-local addresses. Keep the emitted prefix together with its wait plan.
struct PreparedOrdinaryCalendar {
    RangeCalendarTemplate layout;
    std::vector<std::byte> prefix;
    CalendarPeerPlan peers;
    uint32_t barrier_kinds_offset{0};
    uint32_t barrier_count{0};
    bool uses_cluster_input_share{false};

    CalendarExecutionRow row(uint32_t index) const;
};

bool prepare_ordinary_calendar(
    const CalendarPhase &phase, const CalendarPlan &plan, uint32_t clusters, PreparedOrdinaryCalendar &prepared,
    bool enable_peer_hints = false
);

inline bool calendar_handoff_receives(CalendarBarrierKind kind, uint32_t lane) {
    return (kind == CalendarBarrierKind::CubeToMix && lane != 0) ||
           (kind == CalendarBarrierKind::VectorToMix && lane == 0);
}

bool plan_calendar_barriers(
    const CalendarPhase &phase, const std::vector<std::vector<int32_t>> &ordinary_fanins, RangeCalendarTemplate &table,
    std::vector<CalendarBarrierKind> &schedule
);

bool emit_template(
    RangeCalendarImage &image, const CalendarPhase &phase, const CalendarPlan &plan, const HostGraphTemplate *graph,
    uint32_t clusters, bool allow_barriers, RangeCalendarTemplate &result
);

}  // namespace range_calendar_detail

}  // namespace simpler::percounter
