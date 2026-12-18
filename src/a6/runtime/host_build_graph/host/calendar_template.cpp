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
    auto &schedule = result.barrier_schedule;
    if (!plan_calendar_barriers(phase, plan.waits.task_fanins, result, schedule)) return false;
    const auto &rows = result.rows;
    const auto &joins = result.joins;
    const auto &indices = plan.indices;
    const auto &waits = result.barrier_waits;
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
        const bool cube = lane == 0;
        uint32_t barrier_cursor = 0;
        const auto next_barrier = [&]() {
            while (barrier_cursor < schedule.size()) {
                const auto kind = schedule[barrier_cursor++];
                if (calendar_barrier_participant(kind, cube)) return kind;
            }
            return CalendarBarrierKind::None;
        };
        const auto encode_barrier = [&](bool entry, uint32_t &dispatch) {
            const auto kind = next_barrier();
            for (uint32_t tag = 1; tag <= CALENDAR_BARRIER_TAG_MASK; ++tag) {
                if (kind != calendar_decode_barrier(tag, cube, entry)) continue;
                dispatch |= tag << (entry ? 0 : CALENDAR_BARRIER_EXIT_SHIFT);
                return true;
            }
            return false;
        };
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
            if (!result.exit_barriers.empty() && result.exit_barriers[task]) flags |= CALENDAR_EXEC_COMPLETION_BARRIER;
            if ((!result.handoffs.empty() && calendar_handoff_receives(result.handoffs[task], lane)) ||
                result.has_entry(task))
                flags |= CALENDAR_EXEC_BARRIER_RECEIVE;
            if (!result.partial.empty()) {
                if (result.partial[i].entry >= 0) flags |= CALENDAR_EXEC_BARRIER_RECEIVE;
                if (result.partial[i].exit >= 0) flags |= CALENDAR_EXEC_COMPLETION_BARRIER;
            }
            if (input.has_predicate) flags |= CALENDAR_EXEC_PREDICATE;
            if (input.active_mask == 0) flags |= CALENDAR_EXEC_CONTROL;
            if (!result.partial.empty() && result.partial[i].relay_token) {
                if (mix_delta || wait_count || row.local_join != CALENDAR_NO_JOIN) return false;
                flags |= CALENDAR_EXEC_INPUT_FOLLOWER;
                mix_delta = result.partial[i].relay_token;
            }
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
            if (!result.partial.empty() && result.partial[i].prefix >= 0) {
                const auto prefix = next_barrier();
                if (!cube && prefix == CalendarBarrierKind::Vector) dispatch |= CALENDAR_VECTOR_PREFIX;
                else if (prefix != CalendarBarrierKind::Mix) return false;
                dispatch |= CALENDAR_MIX_PREFIX;
            }
            if ((flags & CALENDAR_EXEC_BARRIER_RECEIVE) != 0 && !encode_barrier(true, dispatch)) return false;
            if ((flags & CALENDAR_EXEC_COMPLETION_BARRIER) != 0 && !encode_barrier(false, dispatch)) return false;
            if (!cube && !result.partial.empty() && result.partial[i].entry >= 0 && result.partial[i].prefix < 0)
                dispatch |= CALENDAR_VECTOR_LOOKAHEAD;
            if (cube && i != begin && mix_delta == 0 && wait_count == 0 &&
                (flags & CALENDAR_EXEC_SEPARATE_INPUT) == 0) {
                const uint32_t previous_offset = offset - sizeof(CalendarExecutionRow);
                auto previous = image.load<CalendarExecutionRow>(previous_offset);
                const auto tag =
                    (previous.dispatch_and_barriers >> CALENDAR_BARRIER_EXIT_SHIFT) & CALENDAR_BARRIER_TAG_MASK;
                if ((previous.dispatch_and_barriers & CALENDAR_BARRIER_TAG_MASK) == 0 &&
                    calendar_decode_barrier(tag, true, false) == CalendarBarrierKind::Mix) {
                    previous.dispatch_and_barriers |= CALENDAR_CUBE_LATE_RELEASE;
                    image.store(previous_offset, previous);
                }
            }
            if (!result.collect_mask.empty()) {
                if (cube && input.active_mask == 1 && result.collect_mask[task]) {
                    if (!(flags & CALENDAR_EXEC_INPUT_FOLLOWER)) return false;
                    mix_delta |= CALENDAR_ROW_COLLECT;
                } else if (!cube && result.partial[i].collect_cube >= 0) {
                    if (!(flags & CALENDAR_ROW_AUX)) return false;
                    mix_delta |= CALENDAR_ROW_COLLECT;
                    const auto cluster = calendar_detail::worker_cluster(clusters, worker);
                    if (lane == 1 && (result.collect_mask[task] & (uint64_t{1} << cluster)))
                        mix_delta |= CALENDAR_ROW_LOCAL_CUBE;
                }
            }
            image.store(
                offset, CalendarExecutionRow{
                            dispatch, mix_delta, static_cast<uint16_t>(percounter_order_block_idx(row.entry)),
                            static_cast<uint16_t>(percounter_order_block_num(row.entry)), wait_count, flags
                        }
            );
        }
        if (next_barrier() != CalendarBarrierKind::None) return false;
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
    if (!schedule.empty()) {
        for (const auto &producers : result.barrier_inputs) {
            for (int32_t producer : producers) {
                if (observers[producer] != CompletionObserver::DoneWait)
                    observers[producer] = CompletionObserver::BarrierOnly;
            }
        }
    }
    if (phase.phase_exit_sync) {
        // An explicit phase rendezvous observes synchronous exits without a DONE counter.
        for (size_t task = 0; task < observers.size(); ++task)
            if (observers[task] == CompletionObserver::PhaseExit && !phase.tasks[task].may_defer)
                observers[task] = CompletionObserver::BarrierOnly;
    }
    // Follower fallback waits are known only after all lanes have been encoded.
    // Bake the final classification into the reusable rows before copying the prefix.
    // A window may start at any row after an input wait. Compute its
    // bounded suffix within this worker and phase, before Graph relocation.
    for (uint32_t worker = 0; worker < workers; ++worker) {
        uint32_t following = 0;
        for (uint32_t end = indices[worker + 1]; end > indices[worker];) {
            const uint32_t i = --end;
            const uint32_t offset = result.rows_offset + i * sizeof(CalendarExecutionRow);
            auto row = image.load<CalendarExecutionRow>(offset);
            if (observers[percounter_order_task_id(rows[i].entry)] == CompletionObserver::BarrierOnly)
                row.flags |= CALENDAR_EXEC_BARRIER_ONLY_COMPLETION;
            if (calendar_can_bind(row)) {
                if (!(row.flags & (CALENDAR_EXEC_COMPLETION_BARRIER | CALENDAR_EXEC_BARRIER_ONLY_COMPLETION)))
                    following = 0;
                row.flags |= CALENDAR_EXEC_WINDOW;
                row.mix_delta |= std::min(following, CALENDAR_WINDOW_SIZE - 1) << CALENDAR_WINDOW_SHIFT;
                ++following;
            } else {
                following = 0;
            }
            image.store(offset, row);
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
    const auto &schedule = prepared.layout.barrier_schedule;
    prepared.barrier_kinds_offset = image.append_table(schedule);
    prepared.barrier_count = static_cast<uint32_t>(schedule.size());
    if (!schedule.empty() && prepared.barrier_kinds_offset == 0) return false;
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
