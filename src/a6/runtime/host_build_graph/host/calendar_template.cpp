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

#include "calendar_template.h"

#include <algorithm>

#include "calendar_image.h"
#include "calendar_plan.h"

namespace simpler::percounter::range_calendar_detail {

bool emit_template(
    RangeCalendarImage &image, const CalendarPhase &phase, const CalendarPlan &plan, uint32_t clusters,
    RangeCalendarTemplate &result
) {
    const uint32_t workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    if (!calendar_detail::valid_calendar_indices(plan, workers) ||
        !plan.waits.has_dimensions(plan.rows.size(), phase.tasks.size()))
        return false;
    result.worker_count = workers;
    result.indexes = plan.indices;
    result.rows = plan.rows;
    result.joins = plan.joins;
    result.waits = plan.waits;
    const auto &rows = result.rows;
    const auto &joins = result.joins;
    const auto &indices = plan.indices;
    const auto &waits = result.waits;
    if (!waits.has_dimensions(rows.size(), phase.tasks.size())) return false;
    result.rows_offset = image.allocate<CalendarExecutionRow>(rows.size());
    if (result.rows_offset == 0) return false;
    uint32_t joins_offset = 0;

    result.binding_indexes.resize(phase.tasks.size());
    result.plain_workers.assign(workers, true);
    result.polls_task_fanins.resize(phase.tasks.size());
    for (size_t task = 0; task < phase.tasks.size(); ++task) {
        result.binding_indexes[task].fill(UINT32_MAX);
        const auto mask = phase.tasks[task].active_mask;
        for (uint32_t role = 0; role < calendar_detail::lane_count; ++role) {
            if ((mask & (1U << role)) || (mask == 0 && role == 1))
                result.binding_indexes[task][role] = result.binding_count++;
        }
    }
    for (uint32_t worker = 0; worker < workers; ++worker) {
        const uint32_t begin = indices[worker];
        const uint32_t end = indices[worker + 1];
        const uint32_t lane = calendar_detail::worker_lane(clusters, worker);
        for (uint32_t i = begin; i < end; ++i) {
            const auto &row = rows[i];
            const uint32_t task = static_cast<uint32_t>(percounter_order_task_id(row.entry));
            if (task >= phase.tasks.size()) return false;
            const auto &input = phase.tasks[task];
            if (input.active_mask == 0 || input.has_predicate || input.may_defer) result.plain_workers[worker] = false;
            const uint32_t role = calendar_logical_role(input.active_mask, lane);
            const uint32_t binding = result.binding_indexes[task][role];
            if (binding == UINT32_MAX || waits.task_fanins[task].size() > UINT16_MAX) return false;
            const uint32_t offset = result.rows_offset + i * sizeof(CalendarExecutionRow);
            uint32_t mix_delta = 0;
            uint16_t wait_count = waits.row_waits[i] ? static_cast<uint16_t>(waits.task_fanins[task].size()) : 0;
            if (row.local_join != CALENDAR_NO_JOIN) {
                if (row.local_join >= joins.size()) return false;
                mix_delta = calendar_inline_join(joins[row.local_join], lane);
                if (mix_delta == 0) {
                    if (joins_offset == 0) joins_offset = image.append_table(joins);
                    if (joins_offset == 0) return false;
                    mix_delta = joins_offset + row.local_join * sizeof(CalendarLocalJoin) - offset;
                }
                if ((joins[row.local_join].leader_lane & CALENDAR_JOIN_LANE_MASK) != lane) wait_count = 0;
            }
            uint16_t flags = static_cast<uint16_t>(role);
            if (input.sync_start) flags |= CALENDAR_EXEC_SYNC_START;
            if (input.has_predicate) flags |= CALENDAR_EXEC_PREDICATE;
            if (input.active_mask == 0) flags |= CALENDAR_EXEC_CONTROL;
            if (mix_delta == 0) flags |= CALENDAR_EXEC_ZERO_MIX_DELTA;
            if (wait_count != 0) {
                result.polls_task_fanins[task] = true;
                if (waits.has_inline_wait(task)) flags |= CALENDAR_EXEC_INLINE_WAIT;
            }
            if (i != begin && calendar_row_prefetchable(flags)) {
                const auto previous_offset = offset - sizeof(CalendarExecutionRow);
                auto previous = image.load<CalendarExecutionRow>(previous_offset);
                previous.flags |= CALENDAR_EXEC_PREFETCH_SUCCESSOR;
                image.store(previous_offset, previous);
            }
            uint32_t dispatch = binding * sizeof(CalendarDispatch);
            image.store(
                offset, CalendarExecutionRow{
                            dispatch, mix_delta, static_cast<uint16_t>(percounter_order_block_idx(row.entry)),
                            static_cast<uint16_t>(percounter_order_block_num(row.entry)), wait_count, flags
                        }
            );
        }
    }

    auto &observers = result.completion_observers;
    observers.assign(phase.tasks.size(), CompletionObserver::PhaseExit);
    for (size_t task = 0; task < phase.tasks.size(); ++task) {
        if (!result.polls_task_fanins[task]) continue;
        for (int32_t predecessor : waits.task_fanins[task]) {
            if (predecessor < 0 || static_cast<size_t>(predecessor) >= observers.size()) return false;
            observers[predecessor] = CompletionObserver::DoneWait;
        }
    }
    return true;
}

CalendarExecutionRow PreparedOrdinaryCalendar::row(uint32_t index) const {
    CalendarExecutionRow row;
    std::memcpy(&row, prefix.data() + layout.rows_offset + index * sizeof(row), sizeof(row));
    return row;
}

bool prepare_ordinary_calendar(
    const CalendarPhase &phase, const CalendarPlan &plan, uint32_t clusters, PreparedOrdinaryCalendar &prepared
) {
    RangeCalendarImage image;
    image.bytes.resize(sizeof(CalendarRangeHeader));
    if (!emit_template(image, phase, plan, clusters, prepared.layout)) return false;
    prepared.prefix = std::move(image.bytes);
    return true;
}

bool prepare_range_template(
    const CalendarPhase &phase, const CalendarPlan &plan, uint32_t clusters, PreparedRangeTemplate &prepared
) {
    RangeCalendarImage image;
    image.bytes.resize(sizeof(CalendarRangeHeader));
    PreparedRangeTemplate result;
    if (!emit_template(image, phase, plan, clusters, result.layout)) return false;
    result.execution_rows.resize(result.layout.rows.size());
    const size_t rows_bytes = result.execution_rows.size() * sizeof(CalendarExecutionRow);
    std::memcpy(result.execution_rows.data(), image.bytes.data() + result.layout.rows_offset, rows_bytes);
    result.has_join_table = image.bytes.size() > result.layout.rows_offset + rows_bytes;
    result.layout.rows_offset = 0;
    prepared = std::move(result);
    return true;
}

uint32_t append_range_template(RangeCalendarImage &image, const PreparedRangeTemplate &prepared) {
    // When materialized, joins immediately follow aligned rows in both images,
    // so each row's relative join delta is invariant.
    static_assert(alignof(CalendarExecutionRow) % alignof(CalendarLocalJoin) == 0);
    const uint32_t rows_offset = image.append_table(prepared.execution_rows);
    if (rows_offset == 0 || (prepared.has_join_table && image.append_table(prepared.layout.joins) == 0)) return 0;
    return rows_offset;
}

}  // namespace simpler::percounter::range_calendar_detail
