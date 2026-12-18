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
    const std::vector<bool> *direct_interior_rows{nullptr};  // p > 0 inside an active CalendarDirectRun (0 CALLR tax)
};

struct CalendarCriticalPathBreakdown {
    uint32_t critical_calls{0};               // Executed rows on longest path.
    uint32_t critical_barrier_half_edges{0};  // Barrier entry/exit half-edges on longest path.
    uint32_t critical_slow_edges{0};          // Direct/fanin SoC-SRAM observe/credit edges on longest path.
    uint64_t service_cycles{0};               // Sum of occupancy + defer_tail on longest path.
    uint64_t wrapper_cycles{0};               // row_prepare + entry + done_publish + retire on longest path.
    uint64_t barrier_cycles{0};               // barrier_entry + barrier_exit on longest path.
    uint64_t slow_cycles{0};                  // direct_observe + fanin_credit + fanin_observe on longest path.
    uint64_t handoff_cycles{0};               // mix_arrival + mix_release + follower_observe on longest path.
};

struct CalendarDualPassLpMetrics {
    uint64_t full_cycles{0};          // Longest path with full runtime edge costs.
    uint64_t zero_runtime_cycles{0};  // Longest path with runtime edge costs zeroed.
    uint64_t runtime_tax_cycles{0};   // Exact runtime overhead: full_cycles - zero_runtime_cycles.
    CalendarCriticalPathBreakdown critical{};
    // Weighted critical-path overhead reference:
    // 409 * critical_calls + 200 * critical_barrier_half_edges + 1750 * critical_slow_edges + handoff_cycles.
    uint64_t gate_formula_ticks{0};
};

namespace calendar_detail {

struct FaninHelper {
    size_t arrival{};
    std::array<size_t, CALENDAR_FANIN_TASKS_PER_LANE> producers{};
    size_t count{};
};

struct InputFollower {
    size_t arrival;
    size_t owner_release;
    size_t done;
    bool summarized;
};

enum class CalendarEventEdgeKind : uint8_t {
    Zero = 0,
    Service,
    Wrapper,
    WrapperEntry,
    BarrierHalf,
    SlowEdge,
    LocalHandoff,
};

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

    void link(
        size_t from, size_t to, uint64_t cost = 0, CalendarEventEdgeKind kind = CalendarEventEdgeKind::Zero,
        uint32_t slow_count = 1
    ) {
        edges_.push_back({to, cost, events_[from].first, kind, slow_count});
        events_[from].first = edges_.size() - 1;
        ++events_[to].pending;
    }

    void add_helper(const FaninHelper &helper, size_t summary) {
        const size_t index = add_event();
        events_[index].helper = helpers_.size();
        helpers_.push_back(helper);
        link(helper.arrival, index);
        for (size_t i = 0; i < helper.count; ++i) {
            link(helper.producers[i], index);
        }
        link(index, summary);
    }

    void add_follower(const InputFollower &follower, size_t ready) {
        events_[ready].follower = followers_.size();
        followers_.push_back(follower);
        link(follower.arrival, ready);
        link(follower.owner_release, ready);
        link(follower.done, ready);
    }

    bool
    replay(const CalendarEventCosts &costs, uint64_t &makespan, CalendarCriticalPathBreakdown *breakdown = nullptr) {
        std::vector<size_t> ready;
        ready.reserve(events_.size());
        for (size_t i = 0; i < events_.size(); ++i) {
            if (events_[i].pending == 0) ready.push_back(i);
        }
        uint64_t last = 0;
        size_t last_event = no_event;
        for (size_t cursor = 0; cursor < ready.size(); ++cursor) {
            const size_t cur_id = ready[cursor];
            auto &event = events_[cur_id];
            if (event.helper != no_event) {
                size_t pred_ev = no_event;
                uint64_t slow_added = 0;
                uint32_t slow_cnt = 0;
                if (!finish_helper(
                        helpers_[event.helper], costs.fanin_credit_cycles, event.cycles, &pred_ev, &slow_added,
                        &slow_cnt
                    ))
                    return false;
                event.crit_parent = pred_ev;
                event.crit_lag = slow_added;
                event.crit_kind = slow_added != 0 ? CalendarEventEdgeKind::SlowEdge : CalendarEventEdgeKind::Zero;
                event.crit_slow_count = slow_cnt;
            }
            if (event.follower != no_event) {
                size_t pred_ev = no_event;
                uint64_t added = 0;
                CalendarEventEdgeKind fkind = CalendarEventEdgeKind::LocalHandoff;
                if (!finish_follower(followers_[event.follower], costs, event.cycles, &pred_ev, &added, &fkind))
                    return false;
                event.crit_parent = pred_ev;
                event.crit_lag = added;
                event.crit_kind = fkind;
                event.crit_slow_count = (fkind == CalendarEventEdgeKind::SlowEdge && added != 0) ? 1U : 0U;
            }
            if (event.cycles >= last) {
                last = event.cycles;
                last_event = cur_id;
            }
            for (size_t index = event.first; index != no_edge; index = edges_[index].next) {
                const auto &edge = edges_[index];
                if (edge.lag > UINT64_MAX - event.cycles) return false;
                auto &next = events_[edge.successor];
                const uint64_t cand = event.cycles + edge.lag;
                if (cand > next.cycles || (cand == next.cycles && next.crit_parent == no_event)) {
                    next.cycles = cand;
                    next.crit_parent = cur_id;
                    next.crit_lag = edge.lag;
                    next.crit_kind = edge.kind;
                    next.crit_slow_count =
                        (edge.kind == CalendarEventEdgeKind::SlowEdge && edge.lag != 0) ? edge.slow_count : 0U;
                }
                if (--next.pending == 0) ready.push_back(edge.successor);
            }
        }
        if (ready.size() != events_.size()) return false;
        makespan = last;
        if (breakdown != nullptr) {
            *breakdown = {};
            size_t cur = last_event;
            size_t guard = 0;
            while (cur != no_event && guard++ < events_.size()) {
                const auto &ev = events_[cur];
                if (ev.crit_parent == no_event) break;
                switch (ev.crit_kind) {
                case CalendarEventEdgeKind::Service:
                    breakdown->service_cycles += ev.crit_lag;
                    break;
                case CalendarEventEdgeKind::WrapperEntry:
                    ++breakdown->critical_calls;
                    breakdown->wrapper_cycles += ev.crit_lag;
                    break;
                case CalendarEventEdgeKind::Wrapper:
                    breakdown->wrapper_cycles += ev.crit_lag;
                    break;
                case CalendarEventEdgeKind::BarrierHalf:
                    if (ev.crit_lag != 0) ++breakdown->critical_barrier_half_edges;
                    breakdown->barrier_cycles += ev.crit_lag;
                    break;
                case CalendarEventEdgeKind::SlowEdge:
                    if (ev.crit_lag != 0)
                        breakdown->critical_slow_edges += (ev.crit_slow_count ? ev.crit_slow_count : 1U);
                    breakdown->slow_cycles += ev.crit_lag;
                    break;
                case CalendarEventEdgeKind::LocalHandoff:
                    breakdown->handoff_cycles += ev.crit_lag;
                    break;
                case CalendarEventEdgeKind::Zero:
                    break;
                }
                cur = ev.crit_parent;
            }
        }
        return true;
    }

private:
    static constexpr size_t no_event = SIZE_MAX;
    static constexpr size_t no_edge = SIZE_MAX;
    struct CalendarEventEdge {
        size_t successor;
        uint64_t lag;
        size_t next;
        CalendarEventEdgeKind kind;
        uint32_t slow_count{1};
    };
    struct Event {
        size_t first{no_edge};
        size_t pending{0};
        uint64_t cycles{0};
        size_t helper{no_event};
        size_t follower{no_event};
        size_t crit_parent{no_event};
        uint64_t crit_lag{0};
        CalendarEventEdgeKind crit_kind{CalendarEventEdgeKind::Zero};
        uint32_t crit_slow_count{0};
    };
    std::vector<Event> events_;
    std::vector<CalendarEventEdge> edges_;
    std::vector<FaninHelper> helpers_;
    std::vector<InputFollower> followers_;

    bool finish_follower(
        const InputFollower &follower, const CalendarEventCosts &costs, uint64_t &cycles, size_t *pred_out = nullptr,
        uint64_t *added_out = nullptr, CalendarEventEdgeKind *kind_out = nullptr
    ) const {
        const uint64_t arrival = events_[follower.arrival].cycles;
        const uint64_t owner_ev_cyc = events_[follower.owner_release].cycles;
        const uint64_t owner = std::max(arrival, owner_ev_cyc);
        if (costs.mix_follower_observe_cycles > UINT64_MAX - owner) return false;
        cycles = owner + costs.mix_follower_observe_cycles;
        size_t pred = (owner_ev_cyc >= arrival) ? follower.owner_release : follower.arrival;
        uint64_t added = costs.mix_follower_observe_cycles;
        CalendarEventEdgeKind kind = CalendarEventEdgeKind::LocalHandoff;

        const uint64_t interval =
            follower.summarized ? CALENDAR_FOLLOWER_FANIN_INTERVAL : CALENDAR_FOLLOWER_DONE_INTERVAL;
        const uint64_t probe = follower.summarized ? costs.fanin_observe_cycles : costs.direct_observe_cycles;
        if (costs.input_follower_poll_cycles > (UINT64_MAX - probe) / interval) return false;
        const uint64_t delay = interval * costs.input_follower_poll_cycles;
        if (delay <= UINT64_MAX - arrival) {
            uint64_t next_probe = arrival + delay;
            const uint64_t done = events_[follower.done].cycles;
            const uint64_t period = delay + probe;
            bool waited_done = false;
            if (done > next_probe) {
                const uint64_t remainder = period == 0 ? 0 : (done - next_probe) % period;
                const uint64_t wait = remainder == 0 ? 0 : period - remainder;
                if (wait <= UINT64_MAX - done) {
                    next_probe = done + wait;
                    waited_done = true;
                }
            }
            if (probe <= UINT64_MAX - next_probe && next_probe + probe < cycles) {
                cycles = next_probe + probe;
                pred = waited_done ? follower.done : follower.arrival;
                added = cycles - events_[pred].cycles;
                kind = CalendarEventEdgeKind::SlowEdge;
            }
        }
        if (pred_out != nullptr) *pred_out = pred;
        if (added_out != nullptr) *added_out = added;
        if (kind_out != nullptr) *kind_out = kind;
        return true;
    }

    bool finish_helper(
        const FaninHelper &helper, uint64_t cost, uint64_t &cycles, size_t *pred_out = nullptr,
        uint64_t *added_out = nullptr, uint32_t *cnt_out = nullptr
    ) const {
        std::array<std::pair<uint64_t, size_t>, CALENDAR_FANIN_TASKS_PER_LANE> ready{};
        for (size_t i = 0; i < helper.count; ++i) {
            ready[i] = {events_[helper.producers[i]].cycles, helper.producers[i]};
        }
        // Ready credits use work-conserving serial service on this helper.
        std::sort(ready.begin(), ready.begin() + helper.count, [](const auto &a, const auto &b) {
            return a.first < b.first;
        });
        cycles = events_[helper.arrival].cycles;
        size_t anchor = helper.arrival;
        uint32_t credits_since_anchor = 0;
        for (size_t i = 0; i < helper.count; ++i) {
            if (ready[i].first > cycles) {
                cycles = ready[i].first;
                anchor = ready[i].second;
                credits_since_anchor = 0;
            }
            if (cost > UINT64_MAX - cycles) return false;
            cycles += cost;
            ++credits_since_anchor;
        }
        if (pred_out != nullptr) *pred_out = anchor;
        if (added_out != nullptr) *added_out = cycles - events_[anchor].cycles;
        if (cnt_out != nullptr) *cnt_out = credits_since_anchor;
        return true;
    }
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
    uint32_t direct_observe_count{0};
    std::vector<bool> assigned{};
    size_t helper_count{0};
};

struct CalendarMixEvents {
    size_t arrivals;
    size_t release;
};

// An ordered direct wait folds into one shared maximum of DONE times plus suffix costs.
inline bool wire_calendar_task(
    const TaskInput &task, const std::vector<int32_t> &waits, const std::vector<TaskInput> &tasks,
    const std::vector<CalendarTaskEvents> &task_events, bool summarized, uint64_t observe_cycles,
    bool has_local_lease_edge, CalendarTaskEvents &events, CalendarEventGraph &graph
) {
    size_t kept = 0;
    for (int32_t i = 0; i < task.fanin_count; ++i) {
        const auto pred = static_cast<size_t>(task.fanin_ids[i]);
        if (tasks[pred].inline_completed) continue;
        if (!(has_local_lease_edge && task.lease_producer == static_cast<int32_t>(pred))) {
            graph.link(task_events[pred].output, events.all_dependencies);
        }
        if (kept < waits.size() && waits[kept] == task.fanin_ids[i]) ++kept;
    }
    if (kept != waits.size()) return false;
    if (summarized) {
        if (waits.size() < 2 || task.is_mix || task.sync_start) return false;
        events.assigned.resize(waits.size(), false);
        return true;
    }
    uint64_t lag = 0;
    uint32_t slow_count = 0;
    for (auto it = waits.rbegin(); it != waits.rend(); ++it) {
        if (observe_cycles > UINT64_MAX - lag) return false;
        lag += observe_cycles;
        ++slow_count;
        graph.link(task_events[*it].done, events.wait_gate, lag, CalendarEventEdgeKind::SlowEdge, slow_count);
    }
    events.direct_observe_cycles = lag;
    events.direct_observe_count = slow_count;
    return true;
}

inline bool wire_calendar_helper(
    const range_calendar_detail::CalendarFaninAssignment &assignment, const std::vector<int32_t> &waits,
    const std::vector<CalendarTaskEvents> &task_events, size_t arrival, CalendarTaskEvents &events,
    CalendarEventGraph &graph, bool fused, const std::vector<bool> &has_defer
) {
    if (assignment.count == 0) return true;
    const size_t begin = assignment.begin;
    const size_t count = assignment.count;
    if (count > CALENDAR_FANIN_TASKS_PER_LANE || begin + count > waits.size()) return false;
    FaninHelper helper;
    helper.arrival = arrival;
    helper.count = count;
    for (size_t i = 0; i < count; ++i) {
        if (events.assigned[begin + i]) return false;
        events.assigned[begin + i] = true;
        const auto producer = waits[begin + i];
        helper.producers[i] = task_events[producer].done;
        if (fused) {
            graph.link(helper.producers[i], events.wait_gate);
            if (has_defer[producer]) graph.link(arrival, events.wait_gate);
        }
    }
    ++events.helper_count;
    if (!fused) graph.add_helper(helper, events.wait_gate);
    return true;
}

// Replays a validated placement through its last task DONE or lane retirement.
inline bool replay_calendar_events(
    const std::vector<TaskInput> &tasks, uint32_t cluster_count, const CalendarPlan &plan,
    const std::vector<CalendarRowCost> &row_costs, const Shape &shape, const CalendarEventCosts &costs,
    uint64_t &predicted_cycles, bool allow_fused_fanins, const CalendarEventLayout *execution,
    CalendarCriticalPathBreakdown *breakdown = nullptr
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
    std::vector<bool> entry_synced;
    if (execution != nullptr) {
        entry_synced.assign(tasks.size(), true);
        std::vector<bool> saw_row(tasks.size(), false);
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto tid = static_cast<size_t>(percounter_order_task_id(rows[i].entry));
            if (tid >= entry_synced.size()) continue;
            saw_row[tid] = true;
            if (!execution->protocol[i].entry_barrier || execution->protocol[i].partial_entry >= 0) {
                entry_synced[tid] = false;
            }
        }
        for (size_t id = 0; id < tasks.size(); ++id) {
            if (!saw_row[id]) entry_synced[id] = false;
        }
    }
    const auto local_lease_only = range_calendar_detail::compute_local_lease_only(
        tasks, rows, plan.indices, &joins, entry_synced.empty() ? nullptr : &entry_synced
    );
    for (size_t id = 0; id < tasks.size(); ++id) {
        if (!wire_calendar_task(
                tasks[id], waits.task_fanins[id], tasks, task_events, waits.summarized_fanins[id],
                costs.direct_observe_cycles, local_lease_only[id], task_events[id], graph
            ))
            return false;
    }
    std::vector<CalendarMixEvents> mix;
    mix.reserve(joins.size());
    for (size_t i = 0; i < joins.size(); ++i) {
        mix.push_back({graph.add_event(), graph.add_event()});
    }

    std::vector<size_t> input_releases(plan.rows.size(), initial);
    const bool use_fusion = allow_fused_fanins && !waits.fused_fanin_credits.empty();
    std::vector<bool> has_defer(use_fusion ? tasks.size() : 0);
    for (size_t i = 0; i < plan.rows.size(); ++i) {
        if (waits.row_input_owners[i] == i) input_releases[i] = graph.add_event();
        if (use_fusion && row_cost(row_costs, plan.logical_row_by_packed[i]).defer_tail_cycles != 0)
            has_defer[percounter_order_task_id(plan.rows[i].entry)] = true;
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
            const bool direct_interior = execution != nullptr && execution->direct_interior_rows != nullptr &&
                                         i < execution->direct_interior_rows->size() &&
                                         (*execution->direct_interior_rows)[i];
            graph.link(
                previous_retire, arrival, direct_interior ? 0ULL : costs.row_prepare_cycles,
                direct_interior ? CalendarEventEdgeKind::Zero : CalendarEventEdgeKind::Wrapper
            );
            const auto row_duration = row_cost(row_costs, plan.logical_row_by_packed[i]);
            graph.link(
                ready, entry, direct_interior ? 0ULL : costs.entry_cycles,
                direct_interior ? CalendarEventEdgeKind::Zero : CalendarEventEdgeKind::WrapperEntry
            );
            graph.link(entry, occupancy_end, row_duration.occupancy_cycles, CalendarEventEdgeKind::Service);
            graph.link(
                occupancy_end, retire, direct_interior ? 0ULL : costs.retire_after_occupancy_cycles,
                direct_interior ? CalendarEventEdgeKind::Zero : CalendarEventEdgeKind::Wrapper
            );
            size_t protocol_gate = initial;
            if (execution != nullptr) {
                const auto &signals = execution->protocol[i];
                if (signals.entry_barrier) {
                    protocol_gate = signals.partial_entry < 0 ? events.entry_barrier :
                                                                task_events[signals.partial_entry].exit_barrier;
                    if (signals.partial_prefix >= 0) {
                        const auto prefix = task_events[signals.partial_prefix].exit_barrier;
                        graph.link(previous_retire, prefix);
                        graph.link(
                            prefix, protocol_gate, costs.barrier_entry_cycles, CalendarEventEdgeKind::BarrierHalf
                        );
                    } else {
                        graph.link(previous_retire, protocol_gate);
                    }
                } else if (signals.handoff_source >= 0) {
                    const auto source = static_cast<uint32_t>(signals.handoff_source);
                    if (source >= id) return false;
                    protocol_gate = task_events[source].exit_barrier;
                }
                graph.link(
                    protocol_gate, ready, protocol_gate == initial ? 0 : costs.barrier_entry_cycles,
                    protocol_gate == initial ? CalendarEventEdgeKind::Zero : CalendarEventEdgeKind::BarrierHalf
                );
                if (signals.relay_source >= 0)
                    graph.link(
                        task_events[signals.relay_source].exit_barrier, ready, costs.barrier_entry_cycles,
                        CalendarEventEdgeKind::BarrierHalf
                    );
                if (signals.collect_cube >= 0) {
                    // All sending Cubes already depend on the original Vector
                    // gate. Only the portion after that gate waits for their
                    // completion, never the gate itself.
                    const auto producer = static_cast<uint32_t>(signals.collect_cube);
                    if (producer >= tasks.size() || tasks[producer].fanin_count != 1) return false;
                    const auto source = tasks[producer].fanin_ids[0];
                    const auto output = task_events[producer].output;
                    if (signals.partial_prefix == source)
                        graph.link(
                            output, protocol_gate, costs.barrier_entry_cycles, CalendarEventEdgeKind::BarrierHalf
                        );
                    else if (signals.partial_entry == source)
                        graph.link(output, ready, costs.barrier_entry_cycles, CalendarEventEdgeKind::BarrierHalf);
                    else if (signals.partial_exit == source)
                        graph.link(output, retire, costs.barrier_entry_cycles, CalendarEventEdgeKind::BarrierHalf);
                    else return false;
                }
                graph.link(pending_exit, ready);
                pending_exit = initial;
                if (signals.exit_barrier) {
                    const auto release =
                        signals.partial_exit < 0 ? events.exit_barrier : task_events[signals.partial_exit].exit_barrier;
                    graph.link(occupancy_end, release, costs.barrier_exit_cycles, CalendarEventEdgeKind::BarrierHalf);
                    if (signals.late_exit_acquire) pending_exit = release;
                    else graph.link(release, retire);
                }
                graph.link(
                    occupancy_end, events.output, row_duration.defer_tail_cycles, CalendarEventEdgeKind::Service
                );
                graph.link(events.output, events.done, costs.done_publish_cycles, CalendarEventEdgeKind::Wrapper);
            } else {
                if (row_duration.defer_tail_cycles != 0) {
                    const size_t deferred = graph.add_event();
                    graph.link(occupancy_end, deferred, row_duration.defer_tail_cycles, CalendarEventEdgeKind::Service);
                    graph.link(deferred, events.done, costs.done_publish_cycles, CalendarEventEdgeKind::Wrapper);
                } else {
                    graph.link(occupancy_end, events.done, costs.done_publish_cycles, CalendarEventEdgeKind::Wrapper);
                }
            }
            previous_retire = retire;

            const bool is_mix = row.local_join != CALENDAR_NO_JOIN;
            const uint32_t leader_flags = is_mix ? joins[row.local_join].leader_lane : 0;
            const bool leader = !is_mix || (leader_flags & CALENDAR_JOIN_LANE_MASK) == lane;
            const auto assignment = waits.row_assignments[i];
            if (assignment.count != 0 && (!waits.row_waits[i] || !waits.summarized_fanins[id])) return false;

            const uint32_t input_owner = waits.row_input_owners[i];
            if (input_owner != CALENDAR_NO_INPUT_OWNER) {
                if (input_owner >= input_releases.size() || input_releases[input_owner] == initial || is_mix ||
                    task.sync_start || !waits.row_waits[i] ||
                    (!waits.summarized_fanins[id] && waits.task_fanins[id].size() != 1))
                    return false;
                if (input_owner != i) {
                    if (assignment.count != 0) return false;
                    if (execution != nullptr && !execution->protocol[i].follower_can_probe) {
                        // Observe the release after both local arrival and owner publication.
                        graph.link(
                            arrival, ready, costs.mix_follower_observe_cycles, CalendarEventEdgeKind::LocalHandoff
                        );
                        graph.link(
                            input_releases[input_owner], ready, costs.mix_follower_observe_cycles,
                            CalendarEventEdgeKind::LocalHandoff
                        );
                        continue;
                    }
                    const bool summarized = waits.summarized_fanins[id];
                    const size_t done = summarized ? events.wait_gate : task_events[waits.task_fanins[id][0]].done;
                    graph.add_follower({arrival, input_releases[input_owner], done, summarized}, ready);
                    continue;
                }
            }

            size_t arrive_at_inputs = arrival;
            if (is_mix) {
                const auto &join = mix[row.local_join];
                if (leader || (leader_flags & CALENDAR_JOIN_RELEASE_ONLY) == 0)
                    graph.link(arrival, join.arrivals, costs.mix_arrival_cycles, CalendarEventEdgeKind::LocalHandoff);
                else graph.link(arrival, ready);
                graph.link(
                    join.release, ready, leader ? 0 : costs.mix_follower_observe_cycles,
                    leader ? CalendarEventEdgeKind::Zero : CalendarEventEdgeKind::LocalHandoff
                );
                if (!leader) continue;
                arrive_at_inputs = join.arrivals;
            }
            const size_t inputs_ready = graph.add_event();
            graph.link(events.all_dependencies, inputs_ready);
            if (protocol_gate != initial)
                graph.link(
                    protocol_gate, arrive_at_inputs, costs.barrier_entry_cycles, CalendarEventEdgeKind::BarrierHalf
                );
            if (!waits.row_waits[i]) {
                graph.link(arrive_at_inputs, inputs_ready);
            } else if (waits.summarized_fanins[id]) {
                if (!wire_calendar_helper(
                        assignment, waits.task_fanins[id], task_events, arrive_at_inputs, events, graph,
                        use_fusion && waits.fused_fanin_credits[id] != 0, has_defer
                    ))
                    return false;
                graph.link(arrive_at_inputs, inputs_ready, costs.fanin_observe_cycles, CalendarEventEdgeKind::SlowEdge);
                graph.link(events.wait_gate, inputs_ready, costs.fanin_observe_cycles, CalendarEventEdgeKind::SlowEdge);
            } else {
                if (waits.task_fanins[id].empty()) return false;
                graph.link(
                    arrive_at_inputs, inputs_ready, events.direct_observe_cycles, CalendarEventEdgeKind::SlowEdge,
                    events.direct_observe_count
                );
                graph.link(events.wait_gate, inputs_ready);
            }
            size_t start_permission = inputs_ready;
            if (task.sync_start) {
                graph.link(inputs_ready, events.cohort_start);
                start_permission = events.cohort_start;
            }
            if (is_mix) {
                graph.link(
                    start_permission, mix[row.local_join].release, costs.mix_release_cycles,
                    CalendarEventEdgeKind::LocalHandoff
                );
            } else if (input_owner == i) {
                graph.link(
                    start_permission, input_releases[i], costs.mix_release_cycles, CalendarEventEdgeKind::LocalHandoff
                );
                graph.link(input_releases[i], ready);
            } else {
                graph.link(start_permission, ready);
            }
        }
    }
    for (size_t id = 0; id < tasks.size(); ++id) {
        const auto &events = task_events[id];
        if (waits.summarized_fanins[id] &&
            (events.helper_count < 2 || std::any_of(
                                            events.assigned.begin(), events.assigned.end(),
                                            [](bool assigned) {
                                                return !assigned;
                                            }
                                        )))
            return false;
    }
    return graph.replay(costs, predicted_cycles, breakdown);
}

// Same-plan two-pass longest-path replay:
//   runtime_tax = LP(plan, cost) - LP(plan, zero_runtime_edges)
// fixing exact kernel service durations and physical lane mapping across both passes.
inline bool replay_calendar_dual_pass_lp(
    const std::vector<TaskInput> &tasks, uint32_t cluster_count, const CalendarPlan &plan,
    const std::vector<CalendarRowCost> &row_costs, const Shape &shape, const CalendarEventCosts &costs,
    bool allow_fused_fanins, const CalendarEventLayout *execution, CalendarDualPassLpMetrics &out
) {
    out = {};
    if (!replay_calendar_events(
            tasks, cluster_count, plan, row_costs, shape, costs, out.full_cycles, allow_fused_fanins, execution,
            &out.critical
        ))
        return false;
    CalendarEventCosts zero_costs{};
    zero_costs.input_follower_poll_cycles = 0;
    if (!replay_calendar_events(
            tasks, cluster_count, plan, row_costs, shape, zero_costs, out.zero_runtime_cycles, allow_fused_fanins,
            execution, nullptr
        ))
        return false;
    out.runtime_tax_cycles = out.full_cycles >= out.zero_runtime_cycles ? out.full_cycles - out.zero_runtime_cycles : 0;
    const uint64_t per_call =
        costs.row_prepare_cycles + costs.entry_cycles + costs.done_publish_cycles + costs.retire_after_occupancy_cycles;
    const uint64_t per_barrier_half = std::max(costs.barrier_entry_cycles, costs.barrier_exit_cycles);
    const uint64_t per_slow =
        std::max({costs.direct_observe_cycles, costs.fanin_credit_cycles, costs.fanin_observe_cycles});
    out.gate_formula_ticks = per_call * out.critical.critical_calls +
                             per_barrier_half * out.critical.critical_barrier_half_edges +
                             per_slow * out.critical.critical_slow_edges + out.critical.handoff_cycles;
    return true;
}

}  // namespace calendar_detail

inline bool evaluate_calendar_events(
    const std::vector<TaskInput> &tasks, uint32_t cluster_count, const CalendarPlan &plan,
    const std::vector<CalendarRowCost> &row_costs, const CalendarEventCosts &costs, uint64_t *predicted_cycles,
    bool allow_fused_fanins = false
) {
    calendar_detail::Shape shape;
    if (predicted_cycles == nullptr || !calendar_detail::describe(tasks, cluster_count, row_costs, &shape) ||
        !calendar_detail::validate_calendar_layout(tasks, cluster_count, shape, plan))
        return false;
    return calendar_detail::replay_calendar_events(
        tasks, cluster_count, plan, row_costs, shape, costs, *predicted_cycles, allow_fused_fanins, nullptr
    );
}

}  // namespace simpler::percounter
