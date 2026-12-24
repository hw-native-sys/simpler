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

#include "calendar_plan.h"

namespace simpler::percounter {

// All intervals are in cycles. The row sample supplies occupancy and the observed defer tail.
struct CalendarEventCosts {
    // Previous row retirement to reaching the wait for a new row.
    uint64_t row_prepare_cycles{0};
    uint64_t direct_observe_cycles{0};
    uint64_t fanin_credit_cycles{0};
    uint64_t fanin_observe_cycles{0};
    uint64_t mix_arrival_cycles{0};
    uint64_t mix_release_cycles{0};
    uint64_t mix_follower_observe_cycles{0};
    uint64_t entry_cycles{0};
    // Logical output readiness to publishing DONE, including on a deferred path.
    uint64_t done_publish_cycles{0};
    // End of occupancy to lane retirement, including any on-lane publication.
    uint64_t retire_after_occupancy_cycles{0};
    // Estimated cost of an SSBUF polling iteration between fallback probes.
    uint64_t input_follower_poll_cycles{1};
    uint64_t barrier_entry_cycles{0};
    uint64_t barrier_exit_cycles{0};
};

struct CalendarRowProtocol {
    bool entry_barrier{false};
    bool exit_barrier{false};
    bool late_exit_acquire{false};
    bool follower_can_probe{false};
    int32_t handoff_source{-1};
    int32_t partial_prefix{-1};
    int32_t partial_entry{-1};
    int32_t partial_exit{-1};
    int32_t relay_source{-1};
    int32_t collect_cube{-1};
};

struct CalendarEventLayout {
    const std::vector<CalendarRow> &rows;
    const std::vector<CalendarLocalJoin> &joins;
    const range_calendar_detail::CalendarWaitPlan &waits;
    const std::vector<CalendarRowProtocol> &protocol;
};

namespace calendar_detail {

class CalendarEventGraph {
public:
    explicit CalendarEventGraph(uint32_t rows) {
        events_.reserve(static_cast<size_t>(rows) * 7);
        edges_.reserve(static_cast<size_t>(rows) * 12);
    }

    size_t add_event() {
        const size_t index = events_.size();
        events_.emplace_back();
        return index;
    }

    void link(size_t from, size_t to, uint64_t cost = 0) {
        edges_.push_back({to, cost, events_[from].first});
        events_[from].first = edges_.size() - 1;
        ++events_[to].pending;
    }

    bool replay(uint64_t &makespan) {
        std::vector<size_t> ready;
        ready.reserve(events_.size());
        for (size_t i = 0; i < events_.size(); ++i) {
            if (events_[i].pending == 0) ready.push_back(i);
        }
        uint64_t last = 0;
        for (size_t cursor = 0; cursor < ready.size(); ++cursor) {
            auto &event = events_[ready[cursor]];
            last = std::max(last, event.cycles);
            for (size_t index = event.first; index != no_edge; index = edges_[index].next) {
                const auto &edge = edges_[index];
                if (edge.lag > UINT64_MAX - event.cycles) return false;
                auto &next = events_[edge.successor];
                next.cycles = std::max(next.cycles, event.cycles + edge.lag);
                if (--next.pending == 0) ready.push_back(edge.successor);
            }
        }
        if (ready.size() != events_.size()) return false;
        makespan = last;
        return true;
    }

private:
    static constexpr size_t no_edge = SIZE_MAX;
    struct CalendarEventEdge {
        size_t successor;
        uint64_t lag;
        size_t next;
    };
    struct Event {
        size_t first{no_edge};
        size_t pending{0};
        uint64_t cycles{0};
    };
    std::vector<Event> events_;
    std::vector<CalendarEventEdge> edges_;
};

struct CalendarTaskEvents {
    size_t done;
    size_t all_dependencies;
    size_t wait_gate;
    size_t cohort_start;
    size_t output;
    size_t entry_barrier;
    size_t exit_barrier;
    uint64_t direct_observe_cycles{0};
};

struct CalendarMixEvents {
    size_t arrivals;
    size_t release;
};

// An ordered direct wait folds into one shared maximum of DONE times plus suffix costs.
inline bool wire_calendar_task(
    const TaskInput &task, const std::vector<int32_t> &waits, const std::vector<TaskInput> &tasks,
    const std::vector<CalendarTaskEvents> &task_events, uint64_t observe_cycles, CalendarTaskEvents &events,
    CalendarEventGraph &graph
) {
    size_t kept = 0;
    for (int32_t i = 0; i < task.fanin_count; ++i) {
        const auto pred = static_cast<size_t>(task.fanin_ids[i]);
        if (tasks[pred].inline_completed) continue;
        graph.link(task_events[pred].output, events.all_dependencies);
        if (kept < waits.size() && waits[kept] == task.fanin_ids[i]) ++kept;
    }
    if (kept != waits.size()) return false;
    uint64_t lag = 0;
    for (auto it = waits.rbegin(); it != waits.rend(); ++it) {
        if (observe_cycles > UINT64_MAX - lag) return false;
        lag += observe_cycles;
        graph.link(task_events[*it].done, events.wait_gate, lag);
    }
    events.direct_observe_cycles = lag;
    return true;
}

// Replays a validated placement through its last task DONE or lane retirement.
inline bool replay_calendar_events(
    const std::vector<TaskInput> &tasks, uint32_t cluster_count, const CalendarPlan &plan,
    const std::vector<CalendarRowCost> &row_costs, const Shape &shape, const CalendarEventCosts &costs,
    uint64_t &predicted_cycles, const CalendarEventLayout *execution
) {
    const auto &rows = execution == nullptr ? plan.rows : execution->rows;
    const auto &joins = execution == nullptr ? plan.joins : execution->joins;
    const auto &waits = execution == nullptr ? plan.waits : execution->waits;
    if (execution != nullptr && (rows.size() != plan.rows.size() || execution->protocol.size() != rows.size()))
        return false;
    if (!waits.has_dimensions(rows.size(), tasks.size())) return false;

    CalendarEventGraph graph(shape.row_count);
    const size_t initial = graph.add_event();
    std::vector<CalendarTaskEvents> task_events;
    task_events.reserve(tasks.size());
    for (const auto &task : tasks) {
        const auto done = graph.add_event();
        const bool physical = execution != nullptr;
        task_events.push_back(
            {done, graph.add_event(), graph.add_event(), task.sync_start ? graph.add_event() : initial,
             physical ? graph.add_event() : done, physical ? graph.add_event() : initial,
             physical ? graph.add_event() : initial}
        );
    }
    for (size_t id = 0; id < tasks.size(); ++id) {
        if (!wire_calendar_task(
                tasks[id], waits.task_fanins[id], tasks, task_events, costs.direct_observe_cycles, task_events[id],
                graph
            ))
            return false;
    }
    std::vector<CalendarMixEvents> mix;
    mix.reserve(joins.size());
    for (size_t i = 0; i < joins.size(); ++i) {
        mix.push_back({graph.add_event(), graph.add_event()});
    }

    for (uint32_t worker = 0; worker < cluster_count * lane_count; ++worker) {
        size_t previous_retire = initial;
        size_t pending_exit = initial;
        const uint32_t lane = worker_lane(cluster_count, worker);
        for (uint32_t i = plan.indices[worker]; i < plan.indices[worker + 1]; ++i) {
            const auto &row = rows[i];
            if (row.entry != plan.rows[i].entry ||
                (row.local_join != CALENDAR_NO_JOIN && row.local_join >= joins.size()))
                return false;
            const auto id = static_cast<uint32_t>(percounter_order_task_id(row.entry));
            const auto &task = tasks[id];
            auto &events = task_events[id];
            const size_t arrival = graph.add_event();
            const size_t ready = graph.add_event();
            const size_t entry = graph.add_event();
            const size_t occupancy_end = graph.add_event();
            const size_t retire = graph.add_event();
            graph.link(previous_retire, arrival, costs.row_prepare_cycles);
            const auto row_duration = row_cost(row_costs, plan.logical_row_by_packed[i]);
            graph.link(ready, entry, costs.entry_cycles);
            graph.link(entry, occupancy_end, row_duration.occupancy_cycles);
            graph.link(occupancy_end, retire, costs.retire_after_occupancy_cycles);
            size_t protocol_gate = initial;
            if (execution != nullptr) {
                const auto &signals = execution->protocol[i];
                if (signals.entry_barrier) {
                    protocol_gate = signals.partial_entry < 0 ? events.entry_barrier :
                                                                task_events[signals.partial_entry].exit_barrier;
                    if (signals.partial_prefix >= 0) {
                        const auto prefix = task_events[signals.partial_prefix].exit_barrier;
                        graph.link(previous_retire, prefix);
                        graph.link(prefix, protocol_gate, costs.barrier_entry_cycles);
                    } else {
                        graph.link(previous_retire, protocol_gate);
                    }
                } else if (signals.handoff_source >= 0) {
                    const auto source = static_cast<uint32_t>(signals.handoff_source);
                    if (source >= id) return false;
                    protocol_gate = task_events[source].exit_barrier;
                }
                graph.link(protocol_gate, ready, protocol_gate == initial ? 0 : costs.barrier_entry_cycles);
                if (signals.relay_source >= 0)
                    graph.link(task_events[signals.relay_source].exit_barrier, ready, costs.barrier_entry_cycles);
                if (signals.collect_cube >= 0) {
                    // All sending Cubes already depend on the original Vector
                    // gate. Only the portion after that gate waits for their
                    // completion, never the gate itself.
                    const auto producer = static_cast<uint32_t>(signals.collect_cube);
                    if (producer >= tasks.size() || tasks[producer].fanin_count != 1) return false;
                    const auto source = tasks[producer].fanin_ids[0];
                    const auto output = task_events[producer].output;
                    if (signals.partial_prefix == source) graph.link(output, protocol_gate, costs.barrier_entry_cycles);
                    else if (signals.partial_entry == source) graph.link(output, ready, costs.barrier_entry_cycles);
                    else if (signals.partial_exit == source) graph.link(output, retire, costs.barrier_entry_cycles);
                    else return false;
                }
                graph.link(pending_exit, ready);
                pending_exit = initial;
                if (signals.exit_barrier) {
                    const auto release =
                        signals.partial_exit < 0 ? events.exit_barrier : task_events[signals.partial_exit].exit_barrier;
                    graph.link(occupancy_end, release, costs.barrier_exit_cycles);
                    if (signals.late_exit_acquire) pending_exit = release;
                    else graph.link(release, retire);
                }
                graph.link(occupancy_end, events.output, row_duration.defer_tail_cycles);
                graph.link(events.output, events.done, costs.done_publish_cycles);
            } else {
                if (costs.done_publish_cycles > UINT64_MAX - row_duration.defer_tail_cycles) return false;
                graph.link(occupancy_end, events.done, row_duration.defer_tail_cycles + costs.done_publish_cycles);
            }
            previous_retire = retire;

            const bool is_mix = row.local_join != CALENDAR_NO_JOIN;
            const uint32_t leader_flags = is_mix ? joins[row.local_join].leader_lane : 0;
            const bool leader = !is_mix || (leader_flags & CALENDAR_JOIN_LANE_MASK) == lane;
            size_t arrive_at_inputs = arrival;
            if (is_mix) {
                const auto &join = mix[row.local_join];
                if (leader || (leader_flags & CALENDAR_JOIN_RELEASE_ONLY) == 0)
                    graph.link(arrival, join.arrivals, costs.mix_arrival_cycles);
                else graph.link(arrival, ready);
                graph.link(join.release, ready, leader ? 0 : costs.mix_follower_observe_cycles);
                if (!leader) continue;
                arrive_at_inputs = join.arrivals;
            }
            const size_t inputs_ready = graph.add_event();
            graph.link(events.all_dependencies, inputs_ready);
            if (protocol_gate != initial) graph.link(protocol_gate, arrive_at_inputs, costs.barrier_entry_cycles);
            if (!waits.row_waits[i]) {
                graph.link(arrive_at_inputs, inputs_ready);
            } else {
                if (waits.task_fanins[id].empty()) return false;
                graph.link(arrive_at_inputs, inputs_ready, events.direct_observe_cycles);
                graph.link(events.wait_gate, inputs_ready);
            }
            size_t start_permission = inputs_ready;
            if (task.sync_start) {
                graph.link(inputs_ready, events.cohort_start);
                start_permission = events.cohort_start;
            }
            if (is_mix) {
                graph.link(start_permission, mix[row.local_join].release, costs.mix_release_cycles);
            } else {
                graph.link(start_permission, ready);
            }
        }
    }
    return graph.replay(predicted_cycles);
}

}  // namespace calendar_detail

inline bool evaluate_calendar_events(
    const std::vector<TaskInput> &tasks, uint32_t cluster_count, const CalendarPlan &plan,
    const std::vector<CalendarRowCost> &row_costs, const CalendarEventCosts &costs, uint64_t *predicted_cycles
) {
    calendar_detail::Shape shape;
    if (predicted_cycles == nullptr || !calendar_detail::describe(tasks, cluster_count, row_costs, &shape) ||
        !calendar_detail::validate_calendar_layout(tasks, cluster_count, shape, plan))
        return false;
    return calendar_detail::replay_calendar_events(
        tasks, cluster_count, plan, row_costs, shape, costs, *predicted_cycles, nullptr
    );
}

}  // namespace simpler::percounter
