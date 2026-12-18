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

#include "calendar_protocol_score.h"

#include "calendar_phases.h"
#include "calendar_template.h"

namespace simpler::percounter {

namespace {

bool build_calendar_row_protocols(
    const CalendarPhase &phase, uint32_t clusters, const CalendarPlan &plan,
    const range_calendar_detail::PreparedOrdinaryCalendar &prepared, std::vector<CalendarRowProtocol> &rows
) {
    const auto &layout = prepared.layout;
    rows.assign(plan.rows.size(), {});
    const bool plain_run = std::none_of(phase.tasks.begin(), phase.tasks.end(), [](const TaskInput &task) {
        return task.may_defer || task.timing_slot != TASK_TIMING_SLOT_NONE;
    });
    const uint32_t workers = clusters * calendar_detail::lane_count;
    for (uint32_t worker = 0; worker < workers; ++worker) {
        const bool cube = worker < clusters;
        const bool plain = plain_run && layout.plain_workers[worker];
        const uint32_t end = plan.indices[worker + 1];
        uint32_t window_end = plan.indices[worker];
        bool call_prepared = false;
        for (uint32_t i = plan.indices[worker]; i < end; ++i) {
            const auto row = prepared.row(i);
            // prepare_successor binds a single call. Its encoded suffix is
            // ignored, and its own exit may prepare another single call.
            if (i >= window_end && !call_prepared) window_end = i + calendar_window_length(row);
            call_prepared = false;
            auto &protocol = rows[i];
            // A sibling encoded as a compact join no longer polls DONE.
            protocol.follower_can_probe = (row.flags & CALENDAR_EXEC_INPUT_FOLLOWER) != 0;
            const auto task = percounter_order_task_id(plan.rows[i].entry);
            if (!layout.partial.empty()) {
                protocol.partial_prefix = layout.partial[i].prefix;
                protocol.partial_entry = layout.partial[i].entry;
                protocol.partial_exit = layout.partial[i].exit;
                protocol.relay_source = layout.partial[i].relay_source;
                protocol.collect_cube = layout.partial[i].collect_cube;
            }
            const auto packed = row.dispatch_and_barriers;
            if ((row.flags & CALENDAR_EXEC_BARRIER_RECEIVE) != 0) {
                const auto kind = calendar_decode_barrier(packed & CALENDAR_BARRIER_TAG_MASK, cube, true);
                if (kind == CalendarBarrierKind::CubeToMix || kind == CalendarBarrierKind::VectorToMix) {
                    protocol.handoff_source = layout.barrier_predecessors[task];
                    if (protocol.handoff_source < 0) return false;
                } else {
                    protocol.entry_barrier = true;
                }
            }
            protocol.exit_barrier = (row.flags & CALENDAR_EXEC_COMPLETION_BARRIER) != 0;
            if (!plain || !protocol.exit_barrier || i + 1 == end) continue;
            const auto kind = calendar_decode_barrier(
                (packed >> CALENDAR_BARRIER_EXIT_SHIFT) & CALENDAR_BARRIER_TAG_MASK, cube, false
            );
            if (i + 1 == window_end) continue;
            const auto next = prepared.row(i + 1);
            if (i >= window_end && calendar_can_prepare_successor(kind))
                call_prepared = !calendar_resume_window(kind, cube, next);
            if (kind != CalendarBarrierKind::Mix) continue;
            if (i < window_end) {
                const bool peer_release = !(next.flags & CALENDAR_EXEC_ZERO_MIX_DELTA) &&
                                          (next.mix_delta & UINT16_MAX) >= (1U << CALENDAR_JOIN_PAYLOAD_SHIFT);
                protocol.late_exit_acquire =
                    calendar_can_defer_mix_exit(next.dispatch_and_barriers, cube, peer_release);
                continue;
            }
            protocol.late_exit_acquire = (next.flags & CALENDAR_EXEC_ZERO_MIX_DELTA) && next.wait_count == 0 &&
                                         (next.flags & CALENDAR_EXEC_SEPARATE_INPUT) == 0;
        }
    }
    return true;
}

}  // namespace

bool evaluate_calendar_protocol(
    const CalendarPhase &phase, uint32_t clusters, const CalendarPlan &plan, const std::vector<CalendarRowCost> &costs,
    const CalendarEventCosts &events, uint64_t *prediction, bool allow_fused_fanins,
    const range_calendar_detail::PreparedOrdinaryCalendar *prepared
) {
    using namespace range_calendar_detail;
    // Verify the source placement before constructing its executable rows.
    calendar_detail::Shape shape;
    if (prediction == nullptr || !calendar_detail::describe(phase.tasks, clusters, costs, &shape) ||
        !calendar_detail::validate_calendar_layout(phase.tasks, clusters, shape, plan))
        return false;
    PreparedOrdinaryCalendar fallback;
    if (prepared == nullptr) prepared = plan.prepared.get();
    if (prepared == nullptr) {
        if (!prepare_ordinary_calendar(phase, plan, clusters, fallback)) return false;
        prepared = &fallback;
    }
    std::vector<CalendarRowProtocol> rows;
    if (!build_calendar_row_protocols(phase, clusters, plan, *prepared, rows)) return false;
    const auto &layout = prepared->layout;
    const CalendarEventLayout executable{layout.rows, layout.joins, layout.barrier_waits, rows};
    return calendar_detail::replay_calendar_events(
        phase.tasks, clusters, plan, costs, shape, events, *prediction, allow_fused_fanins, &executable
    );
}

bool evaluate_calendar_dual_pass_lp(
    const CalendarPhase &phase, uint32_t clusters, const CalendarPlan &plan, const std::vector<CalendarRowCost> &costs,
    const CalendarEventCosts &events, CalendarDualPassLpMetrics *metrics, bool allow_fused_fanins,
    const range_calendar_detail::PreparedOrdinaryCalendar *prepared, const std::vector<bool> *direct_interior_rows
) {
    using namespace range_calendar_detail;
    calendar_detail::Shape shape;
    if (metrics == nullptr || !calendar_detail::describe(phase.tasks, clusters, costs, &shape) ||
        !calendar_detail::validate_calendar_layout(phase.tasks, clusters, shape, plan))
        return false;
    PreparedOrdinaryCalendar fallback;
    if (prepared == nullptr) prepared = plan.prepared.get();
    if (prepared == nullptr) {
        if (!prepare_ordinary_calendar(phase, plan, clusters, fallback)) return false;
        prepared = &fallback;
    }
    std::vector<CalendarRowProtocol> rows;
    if (!build_calendar_row_protocols(phase, clusters, plan, *prepared, rows)) return false;
    const auto &layout = prepared->layout;
    const CalendarEventLayout executable{layout.rows, layout.joins, layout.barrier_waits, rows, direct_interior_rows};
    return calendar_detail::replay_calendar_dual_pass_lp(
        phase.tasks, clusters, plan, costs, shape, events, allow_fused_fanins, &executable, *metrics
    );
}

// Replay one candidate. A dependent launch pays the gap after both its inputs and
// lanes are ready. The initial wave starts at zero, as in AICore wall timing.
std::optional<CalendarReplay> evaluate_static_calendar(
    const std::vector<TaskInput> &tasks, uint32_t cluster_count, const CalendarPlan &plan,
    const std::vector<CalendarRowCost> &costs, uint64_t launch_gap_cycles
) {
    using namespace calendar_detail;
    Shape shape;
    if (!describe(tasks, cluster_count, costs, &shape) || !validate_calendar_layout(tasks, cluster_count, shape, plan))
        return std::nullopt;

    const size_t graph_nodes = static_cast<size_t>(shape.group_count) + tasks.size();
    struct Edge {
        size_t successor;
        uint64_t lag;
    };
    std::vector<std::vector<Edge>> next(graph_nodes);
    std::vector<size_t> pending(graph_nodes, 0);
    const auto edge = [&](size_t src, size_t dst, uint64_t lag) {
        next[src].push_back({dst, lag});
        ++pending[dst];
    };
    for (size_t id = 0; id < tasks.size(); ++id) {
        const auto &task = tasks[id];
        if (task.inline_completed) continue;
        const auto &s = shape.tasks[id];
        for (uint32_t g = s.first_group; g < s.first_group + s.group_count; ++g) {
            for (int32_t i = 0; i < task.fanin_count; ++i) {
                const auto predecessor = static_cast<size_t>(task.fanin_ids[i]);
                if (!tasks[predecessor].inline_completed) edge(shape.group_count + predecessor, g, 0);
            }
        }
    }
    for (uint32_t worker = 0; worker < cluster_count * lane_count; ++worker) {
        size_t prev_group = graph_nodes;
        uint64_t prev_occupancy = 0;
        for (uint32_t i = plan.indices[worker]; i < plan.indices[worker + 1]; ++i) {
            const auto &row = plan.rows[i];
            const auto id = static_cast<uint32_t>(percounter_order_task_id(row.entry));
            const auto block = static_cast<uint32_t>(percounter_order_block_idx(row.entry));
            const size_t group = shape.tasks[id].first_group + (tasks[id].sync_start ? 0 : block);
            const auto cost = row_cost(costs, plan.logical_row_by_packed[i]);
            if (prev_group != graph_nodes) edge(prev_group, group, prev_occupancy);
            edge(group, shape.group_count + static_cast<size_t>(id), cost.output_latency());
            prev_group = group;
            prev_occupancy = cost.occupancy_cycles;
        }
    }

    std::vector<size_t> ready;
    for (size_t node = 0; node < graph_nodes; ++node)
        if (pending[node] == 0) ready.push_back(node);
    std::vector<CalendarReplay> starts(graph_nodes);
    CalendarReplay finish;
    for (size_t cursor = 0; cursor < ready.size(); ++cursor) {
        const size_t node = ready[cursor];
        const auto &start = starts[node];
        finish.zero_cycles = std::max(finish.zero_cycles, start.zero_cycles);
        finish.gap_cycles = std::max(finish.gap_cycles, start.gap_cycles);
        for (const auto &arc : next[node]) {
            if (arc.lag > UINT64_MAX - start.gap_cycles) return std::nullopt;
            auto &successor = starts[arc.successor];
            successor.zero_cycles = std::max(successor.zero_cycles, start.zero_cycles + arc.lag);
            successor.gap_cycles = std::max(successor.gap_cycles, start.gap_cycles + arc.lag);
            if (--pending[arc.successor] != 0) continue;
            if (arc.successor < shape.group_count) {
                if (launch_gap_cycles > UINT64_MAX - successor.gap_cycles) return std::nullopt;
                successor.gap_cycles += launch_gap_cycles;
            }
            ready.push_back(arc.successor);
        }
    }
    if (ready.size() != graph_nodes) return std::nullopt;
    return finish;
}

}  // namespace simpler::percounter
