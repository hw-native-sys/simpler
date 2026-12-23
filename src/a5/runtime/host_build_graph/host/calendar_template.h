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
#include <atomic>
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

inline bool deferred_vector_task(const TaskInput &task) {
    return task.may_defer && !task.inline_completed && (task.active_mask & 6U) != 0;
}

struct RangeCalendarTemplate {
    uint32_t worker_count{0};
    std::vector<uint32_t> indexes;
    std::vector<CalendarRow> rows;
    std::vector<CalendarLocalJoin> joins;
    std::vector<std::array<uint32_t, 3>> binding_indexes;
    std::vector<bool> shared_urma_rows;
    std::vector<bool> plain_workers;
    std::vector<bool> polls_task_fanins;
    std::vector<CompletionObserver> completion_observers;
    std::vector<bool> exit_barriers;
    // Producer whose HWTS generation this physical row participates in.
    struct PartialWave {
        int32_t prefix{-1};  // Additional generation before this entry.
        int32_t entry{-1};
        int32_t exit{-1};
        // The other core type reached this cut. Consume the local
        // SSBUF ordinal instead of observing the global counter.
        int32_t relay_source{-1};
        uint32_t relay_token{0};
        // An additional Vector generation follows the cut for this Cube's input.
        int32_t collect_cube{-1};
    };
    std::vector<PartialWave> partial;
    std::vector<uint32_t> collect_mask;
    std::vector<int32_t> barrier_predecessors;
    std::vector<CalendarBarrierKind> handoffs;
    std::vector<CalendarBarrierKind> entry_kinds;
    std::vector<CalendarBarrierKind> barrier_schedule;
    std::vector<std::vector<int32_t>> barrier_inputs;
    std::vector<bool> aligned_entry;
    CalendarWaitPlan barrier_waits;
    uint32_t binding_count{0};
    uint32_t rows_offset{0};

    CalendarExecutionRow row(const std::vector<std::byte> &bytes, uint32_t index) const;
    bool has_entry(size_t task) const { return !entry_kinds.empty() && entry_kinds[task] != CalendarBarrierKind::None; }
};

// Ordinary single-phase rows and joins have image-relative offsets and no
// bind-local addresses. Keep the emitted prefix together with its wait plan.
struct PreparedOrdinaryCalendar {
    RangeCalendarTemplate layout;
    std::vector<std::byte> prefix;
    uint32_t barrier_kinds_offset{0};
    uint32_t barrier_count{0};
    bool uses_cluster_input_share{false};

    CalendarExecutionRow row(uint32_t index) const;
};

bool prepare_ordinary_calendar(
    const CalendarPhase &phase, const CalendarPlan &plan, uint32_t clusters, PreparedOrdinaryCalendar &prepared
);

struct PreparedRangeTemplate {
    RangeCalendarTemplate layout;
    std::vector<CalendarExecutionRow> execution_rows;
    bool uses_cluster_input_share{false};
    bool has_join_table{false};
};

bool prepare_range_template(
    const CalendarPhase &phase, const CalendarPlan &plan, uint32_t clusters, PreparedRangeTemplate &prepared
);

uint32_t append_range_template(RangeCalendarImage &image, const PreparedRangeTemplate &prepared);

inline bool calendar_handoff_receives(CalendarBarrierKind kind, uint32_t lane) {
    return (kind == CalendarBarrierKind::CubeToMix && lane != 0) ||
           (kind == CalendarBarrierKind::VectorToMix && lane == 0);
}

// Process-wide counters incremented on every barrier / paced-wait template plan pass.
inline std::atomic<uint64_t> &barrier_planning_call_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline std::atomic<uint64_t> &paced_wait_planning_call_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

// When requested, report all full event-graph checks during cut planning for this phase.
bool plan_calendar_barriers(
    const CalendarPhase &phase, const std::vector<std::vector<int32_t>> &ordinary_fanins, RangeCalendarTemplate &table,
    std::vector<CalendarBarrierKind> &schedule, size_t *cut_order_checks = nullptr
);

bool emit_template(
    RangeCalendarImage &image, const CalendarPhase &phase, const CalendarPlan &plan, uint32_t clusters,
    RangeCalendarTemplate &result
);

}  // namespace range_calendar_detail

}  // namespace simpler::percounter
