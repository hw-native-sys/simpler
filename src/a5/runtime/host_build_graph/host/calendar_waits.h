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

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include "region_plan.h"
#include "scheduler/calendar_wire.h"

namespace simpler::percounter {

struct CalendarRow {
    uint64_t entry;
    uint32_t local_join;
    uint32_t reserved{0};
};

static_assert(sizeof(CalendarRow) == 16);

namespace range_calendar_detail {

struct CalendarFaninAssignment {
    uint16_t begin{0};
    uint16_t count{0};
};

struct CalendarWaitPlan {
    std::vector<std::vector<int32_t>> task_fanins;
    std::vector<bool> row_waits;
    std::vector<bool> summarized_fanins;
    std::vector<CalendarFaninAssignment> row_assignments;
    std::vector<uint32_t> row_input_owners;
    // Empty without fused groups. Otherwise indexed by task, with zero for ordinary waits.
    std::vector<uint32_t> fused_fanin_credits;

    bool has_inline_wait(size_t task) const {
        return task_fanins[task].size() == 1 && !summarized_fanins[task] &&
               (fused_fanin_credits.empty() || fused_fanin_credits[task] == 0);
    }

    bool has_dimensions(size_t row_count, size_t task_count) const {
        return row_waits.size() == row_count && row_assignments.size() == row_count &&
               row_input_owners.size() == row_count && task_fanins.size() == task_count &&
               summarized_fanins.size() == task_count &&
               (fused_fanin_credits.empty() || fused_fanin_credits.size() == task_count);
    }
};

inline constexpr size_t calendar_wait_reach_width = std::numeric_limits<uint64_t>::digits;

// A bit at distance d - 1 denotes a DONE dependency already ordered by another direct predecessor.
// Edges listed in local_lease_only prove only block-local ordering (not whole-task completion) and
// are excluded from whole-task transitive reachability.
inline bool calendar_transitive_waits(
    const std::vector<TaskInput> &tasks, std::vector<uint64_t> &covered,
    const std::vector<bool> *local_lease_only = nullptr
) {
    std::array<uint64_t, calendar_wait_reach_width> reachable{};
    covered.resize(tasks.size(), 0);
    for (size_t task = 0; task < tasks.size(); ++task) {
        const auto &input = tasks[task];
        if (input.fanin_count < 0 || (input.fanin_count != 0 && input.fanin_ids == nullptr)) return false;
        uint64_t direct = 0;
        uint64_t via = 0;
        const bool skip_local_lease = local_lease_only != nullptr && task < local_lease_only->size() &&
                                      (*local_lease_only)[task] && input.has_cluster_lease();
        for (int32_t edge = 0; edge < input.fanin_count; ++edge) {
            const int32_t pred = input.fanin_ids[edge];
            if (pred < 0 || static_cast<size_t>(pred) >= task) return false;
            if (input.inline_completed || tasks[pred].inline_completed) continue;
            if (skip_local_lease && pred == input.lease_producer) continue;
            const size_t distance = task - static_cast<size_t>(pred);
            if (distance > calendar_wait_reach_width) continue;
            direct |= uint64_t{1} << (distance - 1);
            if (distance < calendar_wait_reach_width) {
                via |= reachable[pred % calendar_wait_reach_width] << distance;
            }
        }
        covered[task] = via;
        reachable[task % calendar_wait_reach_width] = direct | via;
    }
    return true;
}

// Each selected chain is a real directed path. Reaching a later node
// on a chain proves that all earlier nodes on that chain have completed.
inline constexpr size_t calendar_wait_chain_count = 8;
struct CalendarWaitChains {
    static constexpr uint32_t unassigned = UINT32_MAX;
    using Positions = std::array<uint32_t, calendar_wait_chain_count>;
    std::vector<uint32_t> chain_by_task;
    std::vector<Positions> via_parent;

    explicit CalendarWaitChains(
        const std::vector<TaskInput> &tasks, const std::vector<bool> *local_lease_only = nullptr
    ) :
        chain_by_task(tasks.size(), unassigned),
        via_parent(tasks.size()) {
        const auto is_local_lease_edge = [&](size_t task_idx, int32_t pred_id) {
            return local_lease_only != nullptr && task_idx < local_lease_only->size() &&
                   (*local_lease_only)[task_idx] && tasks[task_idx].has_cluster_lease() &&
                   pred_id == tasks[task_idx].lease_producer;
        };
        std::vector<size_t> weight(tasks.size(), 1);
        for (size_t id = 0; id < tasks.size(); ++id) {
            const auto &task = tasks[id];
            if (task.inline_completed || task.fanin_count < 2) continue;
            for (int32_t edge = 0; edge < task.fanin_count; ++edge) {
                if (is_local_lease_edge(id, task.fanin_ids[edge])) continue;
                ++weight[task.fanin_ids[edge]];
            }
        }

        // Greedily cover the paths with the most potential repeated waits.
        std::vector<size_t> length(tasks.size());
        std::vector<uint32_t> previous(tasks.size());
        for (uint32_t chain = 0; chain < calendar_wait_chain_count; ++chain) {
            size_t best = 0;
            uint32_t end = unassigned;
            for (uint32_t id = 0; id < tasks.size(); ++id) {
                if (tasks[id].inline_completed || chain_by_task[id] != unassigned) continue;
                size_t longest = 0;
                previous[id] = unassigned;
                for (int32_t edge = 0; edge < tasks[id].fanin_count; ++edge) {
                    const int32_t raw_parent = tasks[id].fanin_ids[edge];
                    if (is_local_lease_edge(id, raw_parent)) continue;
                    const auto parent = static_cast<uint32_t>(raw_parent);
                    if (!tasks[parent].inline_completed && chain_by_task[parent] == unassigned &&
                        length[parent] > longest) {
                        longest = length[parent];
                        previous[id] = parent;
                    }
                }
                length[id] = longest + weight[id];
                if (length[id] > best) {
                    best = length[id];
                    end = id;
                }
            }
            if (best < 2) break;
            for (uint32_t id = end; id != unassigned; id = previous[id])
                chain_by_task[id] = chain;
        }

        std::vector<Positions> ancestor(tasks.size());
        for (uint32_t id = 0; id < tasks.size(); ++id) {
            const auto &task = tasks[id];
            if (task.inline_completed) continue;
            // Merge strict ancestors before adding the direct producers.
            // A wait is removable only when reached through another input.
            auto &via = via_parent[id];
            for (int32_t edge = 0; edge < task.fanin_count; ++edge) {
                const int32_t raw_parent = task.fanin_ids[edge];
                if (is_local_lease_edge(id, raw_parent)) continue;
                const auto parent = static_cast<uint32_t>(raw_parent);
                for (size_t chain = 0; chain < calendar_wait_chain_count; ++chain)
                    via[chain] = std::max(via[chain], ancestor[parent][chain]);
            }
            auto &strict = ancestor[id];
            strict = via;
            for (int32_t edge = 0; edge < task.fanin_count; ++edge) {
                const int32_t raw_parent = task.fanin_ids[edge];
                if (is_local_lease_edge(id, raw_parent)) continue;
                const auto parent = static_cast<uint32_t>(raw_parent);
                const auto chain = chain_by_task[parent];
                if (chain != unassigned) strict[chain] = std::max(strict[chain], parent + 1U);
            }
        }
    }

    bool orders(size_t task, size_t predecessor) const {
        const auto chain = chain_by_task[predecessor];
        return chain != unassigned && via_parent[task][chain] >= predecessor + 1;
    }
};

inline void plan_fused_fanin_credits(
    const std::vector<TaskInput> &tasks, const std::vector<std::vector<uint32_t>> &pollers,
    const std::vector<size_t> &first_gate, size_t no_gate, CalendarWaitPlan &plan,
    const std::vector<std::vector<int32_t>> &barrier_inputs
) {
    const size_t count = tasks.size();
    std::vector<bool> consumed(count);
    std::vector<uint32_t> observers(count);
    uint64_t edges = 0;
    for (size_t task = 0; task < count; ++task) {
        const auto &input = tasks[task];
        edges += input.fanin_count;
        for (int32_t edge = 0; edge < input.fanin_count; ++edge)
            consumed[input.fanin_ids[edge]] = true;
        if (first_gate[task] != no_gate) {
            for (int32_t producer : plan.task_fanins[task])
                ++observers[producer];
        }
    }

    for (const auto &inputs : barrier_inputs)
        for (int32_t producer : inputs)
            ++observers[producer];

    // Bound repeated walks over shared ancestors by the phase's edge count.
    uint64_t remaining = std::min(edges, UINT64_MAX / 16) * 16;
    std::vector<uint32_t> pending;
    std::vector<uint32_t> visited(count, UINT32_MAX);
    const auto independent = [&](const std::vector<int32_t> &producers) {
        const auto earliest = *std::min_element(producers.begin(), producers.end());
        for (int32_t producer : producers) {
            pending.assign(1, producer);
            while (!pending.empty()) {
                const auto &task = tasks[pending.back()];
                pending.pop_back();
                for (int32_t edge = 0; edge < task.fanin_count; ++edge) {
                    if (remaining == 0) return false;
                    --remaining;
                    const int32_t pred = task.fanin_ids[edge];
                    if (pred < earliest || visited[pred] == static_cast<uint32_t>(producer)) continue;
                    if (std::find(producers.begin(), producers.end(), pred) != producers.end()) return false;
                    visited[pred] = producer;
                    pending.push_back(pred);
                }
            }
        }
        return true;
    };

    for (size_t consumer = 0; consumer < count; ++consumer) {
        const auto &producers = plan.task_fanins[consumer];
        if (!consumed[consumer] || !plan.summarized_fanins[consumer] ||
            producers.size() > CALENDAR_FUSED_FANIN_MAX_PRODUCERS || pollers[consumer].size() < producers.size())
            continue;
        uint32_t credits = 0;
        for (int32_t producer : producers) {
            const auto &shape = tasks[producer];
            const uint64_t contribution = uint64_t{static_cast<uint32_t>(shape.block_num)} * shape.subtask_count;
            if (observers[producer] != 1 || !consumed[producer] || shape.active_mask == 0 || contribution == 0 ||
                contribution > CALENDAR_COUNT_MASK - credits) {
                credits = 0;
                break;
            }
            credits += static_cast<uint32_t>(contribution);
        }
        if (credits == 0 || !independent(producers)) continue;
        if (plan.fused_fanin_credits.empty()) plan.fused_fanin_credits.resize(count);
        plan.fused_fanin_credits[consumer] = credits;
    }
}

// Rows have one gate. Their successors, in event-ID order, are the next
// gate on the lane, the task's DONE and the next row's optional cohort.
// Only joins and task events need explicit lists of outgoing edges.
struct CalendarWaitEvents {
    const std::vector<CalendarRow> &rows;
    const size_t gate_base;
    const size_t done_base;
    const size_t cohort_base;
    const size_t count;
    std::vector<uint32_t> row_workers;
    std::vector<size_t> join_tasks;
    std::vector<uint32_t> gate_counts;
    bool has_controls{false};
    std::vector<uint32_t> order;
    std::vector<uint32_t> ranks;

    CalendarWaitEvents(const std::vector<CalendarRow> &rows, size_t join_count, size_t tasks) :
        rows(rows),
        gate_base(rows.size()),
        done_base(2 * rows.size() + join_count),
        cohort_base(done_base + tasks),
        count(cohort_base + tasks),
        join_tasks(join_count, tasks),
        gate_counts(tasks) {}

    size_t gate_of(size_t row) const {
        const auto join = rows[row].local_join;
        return gate_base + (join == CALENDAR_NO_JOIN ? row : rows.size() + join);
    }

    bool index_rows(const std::vector<TaskInput> &tasks) {
        for (const auto &row : rows) {
            const auto task = static_cast<size_t>(percounter_order_task_id(row.entry));
            if (task >= tasks.size()) return false;
            if (row.local_join != CALENDAR_NO_JOIN) {
                if (row.local_join >= join_tasks.size()) return false;
                auto &owner = join_tasks[row.local_join];
                if (owner == task) continue;
                if (owner != tasks.size()) return false;
                owner = task;
            }
            ++gate_counts[task];
            has_controls |= tasks[task].active_mask == 0;
        }
        return true;
    }

    size_t gate_task(size_t gate) const {
        const auto index = gate - gate_base;
        if (index >= rows.size()) return join_tasks[index - rows.size()];
        const auto &row = rows[index];
        return row.local_join == CALENDAR_NO_JOIN ? static_cast<size_t>(percounter_order_task_id(row.entry)) :
                                                    gate_counts.size();
    }

    // The prefix budget bounds every event ID to 24 bits.
    bool build_order(const std::vector<TaskInput> &tasks, const std::vector<uint32_t> &indexes) {
        const size_t task_count = tasks.size();
        std::vector<uint32_t> pending(count);
        std::vector<uint32_t> first_join_row(join_tasks.size(), UINT32_MAX), next_join_row(rows.size());
        row_workers.resize(rows.size());
        for (size_t worker = indexes.size() - 1; worker-- > 0;) {
            for (uint32_t row = indexes[worker + 1]; row-- > indexes[worker];) {
                const auto task = percounter_order_task_id(rows[row].entry);
                const auto gate = gate_of(row);
                row_workers[row] = static_cast<uint32_t>(worker);
                ++pending[done_base + task];
                if (row != indexes[worker]) {
                    ++pending[gate];
                    if (tasks[task].sync_start) ++pending[cohort_base + task];
                }
                const auto join = rows[row].local_join;
                if (join != CALENDAR_NO_JOIN) {
                    next_join_row[row] = first_join_row[join];
                    first_join_row[join] = row;
                }
            }
        }

        // DONE and cohort successors occupy contiguous ranges in gate order.
        std::vector<size_t> offsets(2 * task_count + 1);
        for (size_t task = 0; task < task_count; ++task) {
            const auto &input = tasks[task];
            for (int32_t edge = 0; edge < input.fanin_count; ++edge) {
                const auto pred = input.fanin_ids[edge];
                if (!tasks[pred].inline_completed) offsets[pred + 1] += gate_counts[task];
            }
            if (input.sync_start) offsets[task_count + task + 1] = gate_counts[task];
        }
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        auto cursor = offsets;
        std::vector<uint32_t> successors(offsets.back());

        size_t unused = 0;
        order.reserve(count);
        for (size_t gate = gate_base; gate < done_base; ++gate) {
            const auto task = gate_task(gate);
            if (task == task_count) {
                ++unused;
                continue;
            }
            const auto &input = tasks[task];
            if (input.sync_start) {
                successors[cursor[task_count + task]++] = gate;
                ++pending[gate];
            }
            for (int32_t edge = 0; edge < input.fanin_count; ++edge) {
                const auto pred = input.fanin_ids[edge];
                if (tasks[pred].inline_completed) continue;
                successors[cursor[pred]++] = gate;
                ++pending[gate];
            }
            if (!pending[gate]) order.push_back(gate);
        }
        for (size_t event = done_base; event < count; ++event)
            if (!pending[event]) order.push_back(event);

        const auto release = [&](size_t event) {
            if (--pending[event] == 0) order.push_back(event);
        };
        // FIFO order and ascending successors determine poller and owner ties.
        for (size_t i = 0; i < order.size(); ++i) {
            const auto node = order[i];
            // A dequeued event has no outstanding edges. Its count slot holds its final rank.
            pending[node] = static_cast<uint32_t>(i);
            if (node < gate_base) {
                const auto task = percounter_order_task_id(rows[node].entry);
                if (node + 1 < indexes[row_workers[node] + 1]) {
                    const auto next = percounter_order_task_id(rows[node + 1].entry);
                    release(gate_of(node + 1));
                    release(done_base + task);
                    if (tasks[next].sync_start) release(cohort_base + next);
                } else {
                    release(done_base + task);
                }
            } else if (node < gate_base + rows.size()) {
                order.push_back(node - gate_base);
            } else if (node < done_base) {
                for (auto row = first_join_row[node - gate_base - rows.size()]; row != UINT32_MAX;
                     row = next_join_row[row])
                    order.push_back(row);
            } else {
                const size_t index = node - done_base;
                for (size_t j = offsets[index]; j < offsets[index + 1]; ++j)
                    release(successors[j]);
            }
        }
        // Unused gates have neither parents nor successors.
        if (order.size() + unused != count) return false;
        ranks.swap(pending);
        return true;
    }
};

template <typename NeedsDone>
inline void plan_control_waits(
    const std::vector<TaskInput> &tasks, const std::vector<uint32_t> &indexes, const CalendarWaitEvents &events,
    const NeedsDone &needs_done, CalendarWaitPlan &result, std::vector<bool> &gate_waits
) {
    const auto task_count = tasks.size();
    const auto &ranks = events.ranks;
    const auto &row_workers = events.row_workers;
    const size_t worker_count = indexes.size() - 1;
    const auto done_base = events.done_base;
    std::vector<std::vector<uint32_t>> last_rows(task_count);
    for (uint32_t row = 0; row < events.rows.size(); ++row) {
        const auto task = percounter_order_task_id(events.rows[row].entry);
        if (tasks[task].active_mask != 0) continue;
        auto &last = last_rows[task];
        if (!last.empty() && row_workers[last.back()] == row_workers[row]) last.back() = row;
        else last.push_back(row);
    }
    std::vector<std::vector<size_t>> ordered_inputs(task_count);
    std::vector<std::vector<bool>> kept(task_count);
    for (size_t task = 0; task < task_count; ++task) {
        const auto &input = tasks[task];
        auto &order = ordered_inputs[task];
        order.resize(input.fanin_count);
        kept[task].resize(input.fanin_count);
        std::iota(order.begin(), order.end(), size_t{0});
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return ranks[done_base + input.fanin_ids[a]] > ranks[done_base + input.fanin_ids[b]];
        });
        order.erase(
            std::remove_if(
                order.begin(), order.end(),
                [&](size_t edge) {
                    return !needs_done(task, input.fanin_ids[edge]);
                }
            ),
            order.end()
        );
    }

    // The resource proof can only discharge dependency-only producers.
    // With at most one machine word of such producers, propagate just their
    // retirements instead of maintaining a wide prefix in every lane.
    std::vector<uint64_t> control_bits(task_count);
    size_t control_count = 0;
    bool compact_proof = true;
    for (size_t task = 0; task < task_count; ++task) {
        if (tasks[task].active_mask != 0 || last_rows[task].empty()) continue;
        if (last_rows[task].size() != 1 || control_count == 64) {
            compact_proof = false;
            break;
        }
        control_bits[task] = uint64_t{1} << control_count++;
    }

    std::vector<uint64_t> known_controls(compact_proof ? events.count : 0, 0);
    std::vector<uint32_t> prefixes(compact_proof ? 0 : events.count * worker_count, 0);
    const auto prefix = [&](size_t node) {
        return prefixes.data() + node * worker_count;
    };
    const auto merge = [&](size_t node, size_t parent) {
        if (compact_proof) {
            known_controls[node] |= known_controls[parent];
            return;
        }
        auto *dst = prefix(node);
        const auto *src = prefix(parent);
        for (size_t worker = 0; worker < worker_count; ++worker)
            dst[worker] = std::max(dst[worker], src[worker]);
    };

    for (const size_t node : events.order) {
        if (node >= done_base) continue;
        if (node < events.gate_base) {
            const auto task = percounter_order_task_id(events.rows[node].entry);
            merge(node, events.gate_of(node));
            if (compact_proof) known_controls[node] |= control_bits[task];
            else prefix(node)[row_workers[node]] = static_cast<uint32_t>(node + 1);
            merge(done_base + task, node);
            // A cohort validates progress but carries no proof of retirement.
            if (node + 1 < indexes[row_workers[node] + 1]) merge(events.gate_of(node + 1), node);
            continue;
        }
        const auto id = events.gate_task(node);
        for (const size_t edge : ordered_inputs[id]) {
            const auto pred = static_cast<size_t>(tasks[id].fanin_ids[edge]);
            const auto &required = last_rows[pred];
            // A deferred row can retire before its completion is published.
            if (tasks[pred].active_mask == 0 && !required.empty()) {
                const bool retired = compact_proof ? (known_controls[node] & control_bits[pred]) != 0 :
                                                     std::all_of(required.begin(), required.end(), [&](uint32_t row) {
                                                         return prefix(node)[row_workers[row]] >= row + 1;
                                                     });
                if (retired) continue;
            }
            kept[id][edge] = true;
            gate_waits[node - events.gate_base] = true;
            merge(node, done_base + pred);
        }
    }

    for (size_t task = 0; task < task_count; ++task) {
        for (size_t edge = 0; edge < kept[task].size(); ++edge) {
            if (kept[task][edge]) result.task_fanins[task].push_back(tasks[task].fanin_ids[edge]);
        }
    }
}

inline bool proven_local_lease_edge(
    const std::vector<TaskInput> &tasks, const std::vector<CalendarRow> &rows, const std::vector<uint32_t> &indexes,
    size_t task, size_t pred, const std::vector<CalendarLocalJoin> *joins = nullptr,
    const std::vector<bool> *entry_synced = nullptr
) {
    if (task >= tasks.size() || pred >= tasks.size() || indexes.size() < 2) return false;
    const size_t worker_count = indexes.size() - 1;
    const auto &cons = tasks[task];
    if (!cons.has_cluster_lease() || cons.lease_producer != static_cast<int32_t>(pred) ||
        (cons.lease_space_mask & SIMPLER_CLUSTER_LEASE_LOCAL_DEP) == 0)
        return false;
    const auto &prod = tasks[pred];
    if (prod.may_defer || cons.may_defer || prod.has_predicate || cons.has_predicate || prod.inline_completed ||
        cons.inline_completed)
        return false;
    if (!cons.fixed_cluster || !prod.fixed_cluster || worker_count % PLATFORM_CORES_PER_BLOCKDIM != 0) return false;
    const size_t clusters = worker_count / PLATFORM_CORES_PER_BLOCKDIM;
    const auto find_task_row = [&](size_t w, size_t target, bool want_last) -> size_t {
        size_t pos = SIZE_MAX;
        for (size_t i = indexes[w]; i < indexes[w + 1]; ++i) {
            if (static_cast<size_t>(percounter_order_task_id(rows[i].entry)) == target) {
                pos = i;
                if (!want_last) break;
            }
        }
        return pos;
    };
    const auto precedes_on_worker = [&](size_t w) -> bool {
        if (w >= worker_count) return false;
        const size_t p_pos = find_task_row(w, pred, true);
        const size_t c_pos = find_task_row(w, task, false);
        return p_pos != SIZE_MAX && c_pos != SIZE_MAX && p_pos < c_pos;
    };
    if (!cons.is_mix && cons.core_type_index == 1) {
        for (uint32_t b = 0; b < static_cast<uint32_t>(cons.block_num); ++b) {
            const size_t aiv = 2U * static_cast<size_t>(cons.cluster_base) + b;
            const size_t w = clusters + aiv;
            if (!precedes_on_worker(w)) return false;
        }
        return true;
    }
    const auto prod_uses_aiv = [&](size_t c, uint32_t sub) -> bool {
        if (!prod.is_mix && prod.core_type_index == 1) {
            const size_t aiv = 2U * c + sub;
            const size_t p_lo = 2U * static_cast<size_t>(prod.cluster_base);
            const size_t p_hi = p_lo + static_cast<size_t>(prod.block_num);
            return aiv >= p_lo && aiv < p_hi;
        }
        if ((prod.active_mask & (2U << sub)) == 0) return false;
        const size_t p_lo = static_cast<size_t>(prod.cluster_base);
        const size_t p_hi = p_lo + static_cast<size_t>(prod.block_num);
        return c >= p_lo && c < p_hi;
    };
    const bool mix_aic_leader = cons.is_mix && (cons.active_mask & 1U) != 0 && (prod.active_mask & 1U) != 0;
    const bool has_entry_sync = entry_synced != nullptr && task < entry_synced->size() && (*entry_synced)[task];
    for (uint32_t b = 0; b < static_cast<uint32_t>(cons.block_num); ++b) {
        const size_t c = static_cast<size_t>(cons.cluster_base) + b;
        if (c >= clusters) return false;
        if ((cons.active_mask & 1U) != 0 && !precedes_on_worker(c)) return false;
        for (uint32_t sub = 0; sub < 2U; ++sub) {
            if ((cons.active_mask & (2U << sub)) == 0) continue;
            const size_t w_aiv = clusters + 2U * c + sub;
            if (prod_uses_aiv(c, sub)) {
                if (!precedes_on_worker(w_aiv)) return false;
                continue;
            }
            if (!mix_aic_leader) return false;
            if (has_entry_sync) continue;
            const size_t aic_row = find_task_row(c, task, false);
            const size_t aiv_row = find_task_row(w_aiv, task, false);
            if (aic_row == SIZE_MAX || aiv_row == SIZE_MAX) return false;
            const uint32_t join_id = rows[aic_row].local_join;
            if (join_id == CALENDAR_NO_JOIN || rows[aiv_row].local_join != join_id) return false;
            if (joins != nullptr) {
                if (join_id >= joins->size()) return false;
                const auto &j = (*joins)[join_id];
                const bool aic_leads = (j.leader_lane & CALENDAR_JOIN_LANE_MASK) == 0;
                const bool release_only = (j.leader_lane & CALENDAR_JOIN_RELEASE_ONLY) != 0;
                if (j.arrive[0] == 0 || (release_only && !aic_leads)) return false;
            }
        }
    }
    return true;
}

inline std::vector<bool> compute_local_lease_only(
    const std::vector<TaskInput> &tasks, const std::vector<CalendarRow> &rows, const std::vector<uint32_t> &indexes,
    const std::vector<CalendarLocalJoin> *joins = nullptr, const std::vector<bool> *entry_synced = nullptr
) {
    std::vector<bool> local_lease_only(tasks.size(), false);
    for (size_t task = 0; task < tasks.size(); ++task) {
        const auto &cons = tasks[task];
        if (!cons.has_cluster_lease() || cons.lease_producer < 0 ||
            static_cast<size_t>(cons.lease_producer) >= tasks.size())
            continue;
        if (proven_local_lease_edge(
                tasks, rows, indexes, task, static_cast<size_t>(cons.lease_producer), joins, entry_synced
            ))
            local_lease_only[task] = true;
    }
    return local_lease_only;
}

inline bool plan_calendar_waits(
    const std::vector<TaskInput> &tasks, const std::vector<CalendarRow> &rows, const std::vector<uint32_t> &indexes,
    size_t join_count, CalendarWaitPlan &result, const std::vector<std::vector<int32_t>> &barrier_inputs = {},
    const std::vector<CalendarLocalJoin> *joins = nullptr, const std::vector<bool> *entry_synced = nullptr
) {
    const size_t row_count = rows.size();
    if (indexes.size() < 2 || indexes.front() != 0 || indexes.back() != row_count ||
        !std::is_sorted(indexes.begin(), indexes.end()))
        return false;
    const size_t task_count = tasks.size();
    CalendarWaitEvents events(rows, join_count, task_count);
    const size_t worker_count = indexes.size() - 1;
    constexpr size_t max_prefix_bytes = 64 * 1024 * 1024;
    const bool use_prefixes = events.count <= max_prefix_bytes / sizeof(uint32_t) / worker_count;
    const auto local_lease_only = compute_local_lease_only(tasks, rows, indexes, joins, entry_synced);
    std::vector<uint64_t> covered;
    if (!calendar_transitive_waits(tasks, covered, &local_lease_only)) return false;
    const CalendarWaitChains chains(tasks, &local_lease_only);
    const auto needs_done = [&](size_t task, size_t pred) {
        if (!barrier_inputs.empty()) {
            const auto &inputs = barrier_inputs[task];
            if (std::find(inputs.begin(), inputs.end(), static_cast<int32_t>(pred)) != inputs.end()) return false;
        }
        if (tasks[pred].inline_completed || chains.orders(task, pred)) return false;
        if (local_lease_only[task] && static_cast<int32_t>(pred) == tasks[task].lease_producer) return false;
        const size_t distance = task - pred;
        return distance > calendar_wait_reach_width || (covered[task] & (uint64_t{1} << (distance - 1))) == 0;
    };

    if (!events.index_rows(tasks)) return false;

    result.task_fanins.resize(task_count);
    result.row_waits.assign(row_count, false);
    result.summarized_fanins.resize(task_count);
    result.row_assignments.resize(row_count);
    result.row_input_owners.assign(row_count, CALENDAR_NO_INPUT_OWNER);
    result.fused_fanin_credits.clear();
    if (use_prefixes && !events.build_order(tasks, indexes)) return false;
    std::vector<bool> gate_waits;
    if (use_prefixes && events.has_controls) {
        gate_waits.resize(row_count + join_count);
        plan_control_waits(tasks, indexes, events, needs_done, result, gate_waits);
    } else {
        // Without control retirement proofs all gates of a task have the same DONE inputs.
        for (size_t task = 0; task < task_count; ++task) {
            if (use_prefixes && !events.gate_counts[task]) continue;
            const auto &input = tasks[task];
            for (int32_t i = 0; i < input.fanin_count; ++i) {
                const auto pred = input.fanin_ids[i];
                if (needs_done(task, pred)) result.task_fanins[task].push_back(pred);
            }
        }
        if (!use_prefixes) {
            for (size_t row = 0; row < row_count; ++row)
                result.row_waits[row] = !result.task_fanins[percounter_order_task_id(rows[row].entry)].empty();
            return true;
        }
    }
    const auto &ranks = events.ranks;
    const auto &row_workers = events.row_workers;
    std::vector<size_t> first_gate(task_count, events.count);
    std::vector<size_t> observed(task_count, worker_count);
    for (size_t worker = 0; worker < worker_count; ++worker) {
        for (size_t row = indexes[worker]; row < indexes[worker + 1]; ++row) {
            const size_t gate = events.gate_of(row);
            const auto task = percounter_order_task_id(rows[row].entry);
            if (events.has_controls ? !gate_waits[gate - events.gate_base] : result.task_fanins[task].empty()) continue;
            const auto &shape = tasks[task];
            const auto &inputs = result.task_fanins[task];
            // A prior ordinary row only retires after observing its inputs.
            // Reuse that proof on this same lane. A predicated row need not wait.
            if (!shape.is_mix && !shape.sync_start && !shape.has_predicate) {
                const bool already_observed = std::all_of(inputs.begin(), inputs.end(), [&](int32_t parent) {
                    return observed[parent] == worker;
                });
                if (already_observed) continue;
                for (const auto parent : inputs)
                    observed[parent] = worker;
            }
            result.row_waits[row] = true;
            first_gate[task] = std::min<size_t>(first_gate[task], ranks[gate]);
        }
    }

    std::vector<std::vector<uint32_t>> pollers(task_count);
    std::vector<size_t> last_worker(task_count, worker_count);
    for (size_t row = 0; row < row_count; ++row) {
        if (!result.row_waits[row]) continue;
        const auto task = static_cast<size_t>(percounter_order_task_id(rows[row].entry));
        const auto &shape = tasks[task];
        if (shape.is_mix || shape.sync_start || result.task_fanins[task].size() < 2) continue;
        const size_t worker = row_workers[row];
        if (last_worker[task] == worker) continue;
        last_worker[task] = worker;
        // The helper reaches its wait after its preceding row. Adding that
        // row as a prerequisite of every consumer gate retains event order.
        if (row == indexes[worker] || ranks[row - 1] < first_gate[task])
            pollers[task].push_back(static_cast<uint32_t>(row));
    }
    for (size_t task = 0; task < task_count; ++task) {
        const size_t fanin = result.task_fanins[task].size();
        const size_t count = std::min(fanin, pollers[task].size());
        if (count < 2 || fanin > count * CALENDAR_FANIN_TASKS_PER_LANE) continue;
        result.summarized_fanins[task] = true;
        for (size_t i = 0; i < count; ++i) {
            const size_t begin = i * fanin / count;
            const size_t end = (i + 1) * fanin / count;
            result.row_assignments[pollers[task][i]] = {
                static_cast<uint16_t>(begin), static_cast<uint16_t>(end - begin)
            };
        }
    }
    plan_fused_fanin_credits(tasks, pollers, first_gate, events.count, result, barrier_inputs);
    // Calendar workers are the AIC lanes followed by adjacent pairs of AIV
    // lanes. A second block of the same ordinary task can acquire the first
    // block's DONE or fan-in observation through the cluster's release token.
    if (worker_count % PLATFORM_CORES_PER_BLOCKDIM != 0) return true;
    const size_t cluster_count = worker_count / PLATFORM_CORES_PER_BLOCKDIM;
    std::vector<uint32_t> first_lane_row(task_count, CALENDAR_NO_INPUT_OWNER);
    const auto candidate = [&](size_t row) {
        const auto task = static_cast<size_t>(percounter_order_task_id(rows[row].entry));
        const auto &shape = tasks[task];
        return result.row_waits[row] && shape.core_type_index == 1 && !shape.is_mix && !shape.sync_start &&
               !shape.has_predicate && shape.active_mask != 0 && rows[row].local_join == CALENDAR_NO_JOIN &&
               (result.task_fanins[task].size() == 1 || result.summarized_fanins[task]);
    };
    // A saved row below the current lane pair belongs to an earlier cluster.
    for (size_t worker = cluster_count; worker < worker_count; worker += 2) {
        for (uint32_t row = indexes[worker]; row < indexes[worker + 1]; ++row) {
            if (!candidate(row)) continue;
            const auto task = percounter_order_task_id(rows[row].entry);
            auto &first = first_lane_row[task];
            if (first == CALENDAR_NO_INPUT_OWNER || first < indexes[worker]) first = row;
        }
        for (uint32_t row = indexes[worker + 1]; row < indexes[worker + 2]; ++row) {
            if (!candidate(row)) continue;
            const auto task = percounter_order_task_id(rows[row].entry);
            auto &other = first_lane_row[task];
            if (other == CALENDAR_NO_INPUT_OWNER || other < indexes[worker]) continue;
            // This extra edge follows the existing topological order, so
            // it also composes with the edges from summarized fan-in helpers.
            const uint32_t owner = ranks[events.gate_of(other)] < ranks[events.gate_of(row)] ? other : row;
            const uint32_t follower = owner == row ? other : row;
            // A helper must keep running its original resolver loop.
            if (result.row_assignments[follower].count == 0) {
                result.row_input_owners[owner] = owner;
                result.row_input_owners[follower] = owner;
            }
            other = CALENDAR_NO_INPUT_OWNER;
        }
    }
    return true;
}

}  // namespace range_calendar_detail
}  // namespace simpler::percounter
