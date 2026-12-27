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
#include <bitset>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

#include "calendar_phases.h"
#include "calendar_protocol_score.h"

namespace simpler::percounter {

struct CalendarTimingView {
    const CalendarTiming *rows{};
    size_t count{};
};

struct SampledLaneRefinement {
    CalendarPlan plan;
    uint64_t baseline_cycles{0};
    uint64_t selected_cycles{0};
    uint32_t moved{0};
};

// Compare interchangeable vector slots immediately before the same dependent
// task. Start from the measured prefix only where the candidate and sampled
// lane agree. Never move a synchronized block, a MIX member, or a row with
// deferred/predicated execution semantics.
inline bool refine_sampled_vector_lanes(
    const CalendarPhase &phase, uint32_t clusters, const CalendarPlan &placement,
    const std::vector<CalendarRowCost> &costs, const CalendarPlan &sampled, CalendarTimingView records,
    const CalendarEventCosts &events, SampledLaneRefinement &result
) {
    using namespace calendar_detail;
    const auto &tasks = phase.tasks;
    const uint32_t workers = clusters * lane_count;
    if (!records.rows || !valid_calendar_indices(placement, workers) || !valid_calendar_indices(sampled, workers) ||
        placement.rows.size() != costs.size() || sampled.rows.size() != records.count ||
        sampled.logical_row_by_packed.size() != records.count || placement.logical_row_by_packed.size() != costs.size())
        return false;
    Shape shape;
    if (phase.fanins.size() != tasks.size() || !describe(tasks, clusters, costs, &shape) ||
        !validate_calendar_layout(tasks, clusters, shape, placement) ||
        !validate_calendar_layout(tasks, clusters, shape, sampled))
        return false;
    const auto task_at = [](const CalendarPlan &plan, uint32_t row) {
        return static_cast<uint32_t>(percounter_order_task_id(plan.rows[row].entry));
    };
    const auto movable = [&](uint32_t task) {
        const auto &t = tasks[task];
        return !t.is_mix && (t.active_mask == 2 || t.active_mask == 4) && !t.sync_start && !t.inline_completed &&
               !t.has_predicate && !t.may_defer && t.block_num < static_cast<int32_t>(2 * clusters) &&
               calendar_barrier_kind(t, clusters) == CalendarBarrierKind::None;
    };
    uint64_t first_entry = UINT64_MAX;
    std::vector<uint64_t> completion(tasks.size());
    for (uint32_t i = 0; i < records.count; ++i) {
        const auto &record = records.rows[i];
        const auto task = task_at(sampled, i);
        if (task >= tasks.size() || record.start == 0 || record.end < record.start) return false;
        first_entry = std::min(first_entry, record.start);
        completion[task] = std::max(completion[task], std::max(record.end, record.defer_completion));
    }
    std::vector<uint64_t> ready(tasks.size(), first_entry);
    for (uint32_t task = 0; task < tasks.size(); ++task)
        for (int32_t dep : phase.fanins[task])
            ready[task] = std::max(ready[task], completion[dep]);

    // The prefix of a different trained plan is not a timestamp observation.
    // Keep matched lane-root skew in both scores, without polluting the
    // reusable per-block kernel cost model.
    std::vector<uint64_t> prefix(placement.rows.size(), UINT64_MAX);
    auto measured = costs;
    for (uint32_t worker = 0; worker < workers; ++worker) {
        const uint32_t start = placement.indices[worker];
        const uint32_t end = placement.indices[worker + 1];
        uint32_t other = sampled.indices[worker];
        const uint32_t other_end = sampled.indices[worker + 1];
        uint64_t available = first_entry;
        for (uint32_t row = start; row < end; ++row) {
            prefix[row] = available;
            if (other == other_end || placement.logical_row_by_packed[row] != sampled.logical_row_by_packed[other]) {
                // The insertion before this row still has a measured preceding prefix.
                break;
            }
            const auto &sample = records.rows[other++];
            if (row == start && phase.fanins[task_at(placement, row)].empty() && sample.defer_register == 0 &&
                sample.end > first_entry) {
                measured[placement.logical_row_by_packed[row]].occupancy_cycles = sample.end - first_entry;
            }
            available = std::max(sample.end, sample.defer_register);
        }
    }
    struct Slot {
        uint32_t worker;
        uint32_t row;
        uint64_t ready_at;
    };
    const bool large_graph = placement.rows.size() > 4096;
    const size_t trial_limit = large_graph ? 16 : 128;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(400);
    const auto budget_spent = [&] {
        return large_graph && std::chrono::steady_clock::now() >= deadline;
    };
    using Pair = std::pair<uint32_t, uint32_t>;
    std::map<Pair, std::vector<Slot>> sources;
    std::map<uint32_t, std::vector<Slot>> successors;
    static_assert(PLATFORM_MAX_BLOCKDIM * lane_count <= PLATFORM_MAX_CORES);
    std::vector<std::bitset<PLATFORM_MAX_CORES>> task_lanes(tasks.size());
    for (uint32_t worker = clusters; worker < workers; ++worker) {
        if (budget_spent()) return false;
        const uint32_t start = placement.indices[worker];
        const uint32_t end = placement.indices[worker + 1];
        for (uint32_t row = start; row < end; ++row) {
            const uint32_t task = task_at(placement, row);
            if (task >= tasks.size()) return false;
            // A lane may already own this task beyond its measured prefix.
            task_lanes[task].set(worker);
            if (prefix[row] == UINT64_MAX) continue;
            successors[task].push_back({worker, row, prefix[row]});
            if (row + 1 == end || !movable(task) || placement.rows[row].local_join != CALENDAR_NO_JOIN) continue;
            const uint32_t successor = task_at(placement, row + 1);
            const auto &consumer = tasks[successor];
            // The optimization is useful at a shared launch/completion
            // constraint, regardless of the business kernel or graph shape.
            if (!consumer.sync_start && calendar_barrier_kind(consumer, clusters) == CalendarBarrierKind::None)
                continue;
            const auto &fanin = phase.fanins[successor];
            if (std::find(fanin.begin(), fanin.end(), static_cast<int32_t>(task)) == fanin.end()) continue;
            sources[{task, successor}].push_back({worker, row, std::max(prefix[row], ready[task])});
        }
    }
    if (sources.empty() || budget_spent() ||
        !evaluate_calendar_protocol(phase, clusters, placement, measured, events, &result.baseline_cycles, true))
        return false;
    result.selected_cycles = result.baseline_cycles;
    uint64_t best_gain = 0;
    constexpr uint32_t missing = UINT32_MAX;
    struct MoveProposal {
        uint64_t gain{0};
        uint32_t moved{0};
        Pair pair;
        std::vector<uint32_t> removed;
        std::vector<uint32_t> inserted;
        std::vector<uint32_t> insert_at;
    };
    const auto better = [](const MoveProposal &a, const MoveProposal &b) {
        return a.gain != b.gain ? a.gain > b.gain : a.pair < b.pair;
    };
    // The weakest retained proposal is at the front. Retain at most one
    // trial budget's worth of proposals, then score them by decreasing gain.
    std::vector<MoveProposal> proposals;
    proposals.reserve(std::min(sources.size(), trial_limit));
    for (auto &[pair, occupied] : sources) {
        if (budget_spent()) break;
        const auto [task, consumer] = pair;
        std::vector<Slot> vacant;
        for (const auto &slot : successors[consumer])
            if (!task_lanes[task].test(slot.worker))
                vacant.push_back({slot.worker, slot.row, std::max(slot.ready_at, ready[task])});
        if (vacant.empty()) continue;
        // Moving to a lane that is already available at the input release
        // time does not help if the original lane is also available then.
        std::sort(occupied.begin(), occupied.end(), [](const Slot &a, const Slot &b) {
            return std::pair{a.ready_at, a.worker} > std::pair{b.ready_at, b.worker};
        });
        std::sort(vacant.begin(), vacant.end(), [](const Slot &a, const Slot &b) {
            return std::pair{a.ready_at, a.worker} < std::pair{b.ready_at, b.worker};
        });
        MoveProposal prop;
        prop.pair = pair;
        prop.removed.assign(workers, missing);
        prop.inserted.assign(workers, missing);
        prop.insert_at.assign(workers, missing);
        size_t j = 0;
        for (const auto &source : occupied) {
            if (prop.removed[source.worker] != missing) continue;
            while (j < vacant.size() && prop.inserted[vacant[j].worker] != missing)
                ++j;
            if (j == vacant.size() || source.ready_at <= vacant[j].ready_at) break;
            const auto improvement = source.ready_at - vacant[j].ready_at;
            prop.gain += std::min(improvement, UINT64_MAX - prop.gain);
            prop.removed[source.worker] = source.row;
            prop.inserted[vacant[j].worker] = source.row;
            prop.insert_at[vacant[j].worker] = vacant[j].row;
            ++j;
            ++prop.moved;
        }
        if (prop.moved == 0) continue;
        if (proposals.size() == trial_limit) {
            if (!better(prop, proposals.front())) continue;
            std::pop_heap(proposals.begin(), proposals.end(), better);
            proposals.pop_back();
        }
        proposals.push_back(std::move(prop));
        std::push_heap(proposals.begin(), proposals.end(), better);
    }
    std::sort_heap(proposals.begin(), proposals.end(), better);
    for (const auto &prop : proposals) {
        if (budget_spent()) break;
        const auto &removed = prop.removed;
        const auto &inserted = prop.inserted;
        const auto &insert_at = prop.insert_at;
        const uint32_t moved = prop.moved;
        const uint64_t gain = prop.gain;
        PlacementState state;
        state.workers.resize(workers);
        state.joins = placement.joins;
        for (uint32_t worker = 0; worker < workers; ++worker) {
            auto &lane = state.workers[worker];
            const auto append = [&](uint32_t row) {
                lane.push_back({placement.rows[row], placement.logical_row_by_packed[row]});
            };
            for (uint32_t row = placement.indices[worker]; row < placement.indices[worker + 1]; ++row) {
                if (row == removed[worker]) continue;
                if (row == insert_at[worker]) append(inserted[worker]);
                append(row);
                const uint32_t join = placement.rows[row].local_join;
                if (join != CALENDAR_NO_JOIN)
                    state.joins[join].arrive[worker_lane(clusters, worker)] = static_cast<uint32_t>(lane.size());
            }
        }
        CalendarPlan candidate;
        uint64_t predicted = 0;
        if (!pack(state, tasks, static_cast<uint32_t>(placement.rows.size()), &candidate) || budget_spent() ||
            !evaluate_calendar_protocol(phase, clusters, candidate, measured, events, &predicted, true) ||
            predicted > result.selected_cycles || (predicted == result.selected_cycles && gain <= best_gain))
            continue;
        best_gain = gain;
        result.plan = std::move(candidate);
        result.selected_cycles = predicted;
        result.moved = moved;
    }
    return result.moved != 0;
}

}  // namespace simpler::percounter
