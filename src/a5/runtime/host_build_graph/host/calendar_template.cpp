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

#include "calendar_image.h"
#include "calendar_plan.h"

namespace simpler::percounter::range_calendar_detail {

bool emit_template(
    RangeCalendarImage &image, const CalendarPhase &phase, const CalendarPlan &plan, const HostGraphTemplate *graph,
    uint32_t clusters, bool allow_barriers, RangeCalendarTemplate &result
) {
    const uint32_t workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    if (!calendar_detail::valid_calendar_indices(plan, workers) ||
        !plan.waits.has_dimensions(plan.rows.size(), phase.tasks.size()))
        return false;
    std::vector<CalendarBarrierKind> schedule;
    if (allow_barriers) {
        result.worker_count = workers;
        result.indexes = plan.indices;
        result.rows = plan.rows;
        result.joins = plan.joins;
        if (!plan_calendar_barriers(phase, plan.waits.task_fanins, result, schedule)) return false;
        if (!schedule.empty()) {
            image.barrier_count = static_cast<uint32_t>(schedule.size());
            image.barrier_kinds_offset = image.append_table(schedule);
            if (image.barrier_kinds_offset == 0) return false;
        }
    }
    const auto &rows = allow_barriers ? result.rows : plan.rows;
    const auto &joins = allow_barriers ? result.joins : plan.joins;
    const auto &indices = plan.indices;
    const auto &waits = allow_barriers ? result.barrier_waits : plan.waits;
    if (allow_barriers && !waits.has_dimensions(rows.size(), phase.tasks.size())) return false;
    result.rows_offset = image.allocate<CalendarExecutionRow>(rows.size());
    const uint32_t joins_offset = image.append_table(joins);
    if (result.rows_offset == 0 || (!joins.empty() && joins_offset == 0)) return false;

    result.binding_indexes.resize(phase.tasks.size());
    result.polls_task_fanins.resize(phase.tasks.size());
    for (size_t task = 0; task < phase.tasks.size(); ++task) {
        result.binding_indexes[task].fill(UINT32_MAX);
        const auto mask = phase.tasks[task].active_mask;
        for (uint32_t role = 0; role < 3; ++role) {
            if ((mask & (1U << role)) || (mask == 0 && role == 1))
                result.binding_indexes[task][role] = result.binding_count++;
        }
    }

    if (phase.unified_graph && result.binding_count != 0) {
        std::vector<uint32_t> body_sizes(phase.graph_sole_sinks.size(), 0);
        for (size_t rank = 0; rank < body_sizes.size() && rank < phase.graph_body_sizes.size(); ++rank)
            body_sizes[rank] = phase.graph_body_sizes[rank];
        for (size_t task = 0; task < phase.tasks.size(); ++task) {
            const auto rank = phase.task_invocations[task];
            if (rank >= 0) body_sizes[rank] = std::max(body_sizes[rank], phase.task_ids[task] + 1);
        }
        result.graph_row_gates_offset = image.allocate<CalendarGraphRowGate>(result.binding_count);
        if (result.graph_row_gates_offset == 0) return false;
        for (size_t task = 0; task < phase.tasks.size(); ++task) {
            const auto rank = phase.task_invocations[task];
            CalendarGraphRowGate gate{UINT32_MAX, 0};
            if (rank >= 0) {
                gate = {static_cast<uint32_t>(rank), materialized_task_count(phase.task_ids[task], body_sizes[rank])};
            }
            for (uint32_t role = 0; role < 3; ++role) {
                const uint32_t binding = result.binding_indexes[task][role];
                if (binding != UINT32_MAX) {
                    image.store(result.graph_row_gates_offset + binding * sizeof(CalendarGraphRowGate), gate);
                }
            }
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
            const uint32_t role = calendar_logical_role(input.active_mask, lane);
            const uint32_t binding = result.binding_indexes[task][role];
            if (binding == UINT32_MAX || waits.task_fanins[task].size() > UINT16_MAX) return false;
            const uint32_t offset = result.rows_offset + i * sizeof(CalendarExecutionRow);
            uint32_t mix_delta = 0;
            uint16_t wait_count = waits.row_waits[i] ? static_cast<uint16_t>(waits.task_fanins[task].size()) : 0;
            if (row.local_join != CALENDAR_NO_JOIN) {
                if (row.local_join >= joins.size()) return false;
                mix_delta = joins_offset + row.local_join * sizeof(CalendarLocalJoin) - offset;
                if ((joins[row.local_join].leader_lane & CALENDAR_JOIN_LANE_MASK) != lane) wait_count = 0;
            }
            uint16_t flags = static_cast<uint16_t>(role);
            if (input.sync_start) flags |= CALENDAR_EXEC_SYNC_START;
            if (!result.exit_barriers.empty() && result.exit_barriers[task]) flags |= CALENDAR_EXEC_COMPLETION_BARRIER;
            if ((!result.handoffs.empty() && calendar_handoff_receives(result.handoffs[task], lane)) ||
                result.has_entry(task))
                flags |= CALENDAR_EXEC_BARRIER_RECEIVE;
            if (input.has_predicate) flags |= CALENDAR_EXEC_PREDICATE;
            if (input.active_mask == 0) flags |= CALENDAR_EXEC_CONTROL;
            if (wait_count != 0 && waits.summarized_fanins[task]) {
                flags |= CALENDAR_EXEC_FANIN;
                const auto &assignment = waits.row_assignments[i];
                mix_delta = assignment.begin;
                wait_count = assignment.count;
            }
            const uint32_t owner = waits.row_input_owners[i];
            if (owner != CALENDAR_NO_INPUT_OWNER) {
                const bool summary = (flags & CALENDAR_EXEC_FANIN) != 0;
                if (lane == 0 || input.is_mix || input.sync_start || input.has_predicate || input.active_mask == 0 ||
                    row.local_join != CALENDAR_NO_JOIN || (!summary && wait_count != 1) ||
                    (summary && owner != i && wait_count != 0) || owner >= rows.size() ||
                    waits.row_input_owners[owner] != owner || percounter_order_task_id(rows[owner].entry) != task)
                    return false;
                const uint32_t owner_worker = owner == i ? worker : (lane == 1 ? worker + 1 : worker - 1);
                const uint32_t owner_begin = indices[owner_worker];
                if (owner < owner_begin || owner >= indices[owner_worker + 1]) return false;
                if (owner == i) {
                    // A summary helper keeps its assignment's begin in mix_delta.
                    flags |= CALENDAR_EXEC_INPUT_OWNER;
                } else {
                    flags |= CALENDAR_EXEC_INPUT_FOLLOWER;
                    mix_delta = owner - owner_begin + 1;
                    wait_count = 0;
                }
                image.uses_cluster_input_share = true;
            }
            // A cluster follower can fall back to its producer's original DONE wait.
            result.polls_task_fanins[task] =
                result.polls_task_fanins[task] || wait_count != 0 || (flags & CALENDAR_EXEC_INPUT_FOLLOWER) != 0;
            uint32_t dispatch = binding * sizeof(CalendarDispatch);
            if (phase.unified_graph) {
                if (phase.task_invocations[task] >= 0) dispatch |= CALENDAR_EXEC_GRAPH_BODY;
            } else if (graph != nullptr && graph->tasks[phase.task_ids[task]].sink) {
                flags |= CALENDAR_EXEC_SINK;
            }
            if ((flags & CALENDAR_EXEC_BARRIER_RECEIVE) != 0 && !encode_barrier(true, dispatch)) return false;
            if ((flags & CALENDAR_EXEC_COMPLETION_BARRIER) != 0 && !encode_barrier(false, dispatch)) return false;
            if (allow_barriers && cube && i != begin && mix_delta == 0 && wait_count == 0 &&
                (flags & CALENDAR_EXEC_SEPARATE_INPUT) == 0) {
                const uint32_t previous_offset = offset - sizeof(CalendarExecutionRow);
                auto previous = image.load<CalendarExecutionRow>(previous_offset);
                const auto tag =
                    (previous.dispatch_and_barriers >> CALENDAR_BARRIER_EXIT_SHIFT) & CALENDAR_BARRIER_TAG_MASK;
                if (calendar_decode_barrier(tag, true, false) == CalendarBarrierKind::Mix) {
                    previous.dispatch_and_barriers |= CALENDAR_CUBE_LATE_RELEASE;
                    image.store(previous_offset, previous);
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
    return true;
}

CalendarExecutionRow PreparedOrdinaryCalendar::row(uint32_t index) const {
    CalendarExecutionRow row;
    std::memcpy(&row, prefix.data() + layout.rows_offset + index * sizeof(row), sizeof(row));
    return row;
}

bool prepare_ordinary_calendar(
    const CalendarPhase &phase, const CalendarPlan &plan, uint32_t clusters, PreparedOrdinaryCalendar &prepared,
    bool enable_peer_hints
) {
    RangeCalendarImage image;
    image.bytes.resize(sizeof(CalendarRangeHeader));
    if (!emit_template(image, phase, plan, nullptr, clusters, true, prepared.layout)) return false;
    prepared.peers = plan_peer_notifications(phase, prepared.layout, prepared.layout.barrier_waits, enable_peer_hints);
    prepared.prefix = std::move(image.bytes);
    prepared.barrier_kinds_offset = image.barrier_kinds_offset;
    prepared.barrier_count = image.barrier_count;
    prepared.uses_cluster_input_share = image.uses_cluster_input_share;
    return true;
}

}  // namespace simpler::percounter::range_calendar_detail
