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
#include <chrono>
#include <cstdint>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include "calendar_cache.h"

namespace simpler::percounter::calendar_phase_detail {

inline constexpr uint64_t INVALID_PHASE_SCORE = UINT64_MAX / 4;

inline bool apply_ordinary_placement(
    const std::vector<TaskInput> &outer, const std::vector<uint32_t> &positions, std::vector<CalendarPhase> &phases
) {
    if (positions.empty()) return true;
    if (positions.size() != outer.size()) return false;
    std::vector<std::vector<uint32_t>> ids(phases.size());
    for (uint32_t task = 0; task < positions.size(); ++task) {
        const uint32_t slot = positions[task];
        if (slot == UINT32_MAX) {
            if (outer[task].graph_invocation < 0 && !outer[task].inline_completed) return false;
            continue;
        }
        if (slot >= phases.size() || phases[slot].invocation >= 0 || outer[task].graph_invocation >= 0 ||
            outer[task].inline_completed)
            return false;
        ids[slot].push_back(task);
    }
    std::vector<int32_t> local_ids(outer.size(), -1);
    std::vector<CalendarPhase> replanned;
    replanned.reserve(phases.size());
    for (size_t phase = 0; phase < phases.size(); ++phase) {
        if (phases[phase].invocation >= 0) {
            // Delay moving graph buffers until every resource edge has been remapped.
            replanned.emplace_back().invocation = phases[phase].invocation;
        } else if (!ids[phase].empty()) {
            const bool handoffs = phases[phase].allow_cross_group_handoffs;
            if (!append_ordinary_phase(
                    outer, std::move(ids[phase]), local_ids, replanned, phases[phase].phase_exit_sync
                ))
                return false;
            replanned.back().allow_cross_group_handoffs = handoffs;
        }
    }
    size_t next = 0;
    for (auto &phase : replanned) {
        if (phase.invocation < 0) continue;
        while (phases[next].invocation < 0)
            ++next;
        phase = std::move(phases[next++]);
    }
    phases = std::move(replanned);
    return true;
}

inline void apply_ordinary_placement_skeleton(
    const std::vector<TaskInput> &outer, const std::vector<uint32_t> &positions, std::vector<CalendarPhase> &phases
) {
    if (positions.empty()) return;
    struct PlacementSkeletonScratch {
        std::vector<uint32_t> counts;
        std::vector<uint32_t> write_cursor;
        std::vector<uint32_t> flat_ids;
    };
    static BoundedScratchPool<PlacementSkeletonScratch> placement_scratch_pool;
    BoundedScratchLease<PlacementSkeletonScratch> lease(placement_scratch_pool);
    auto &s = *lease.item;

    const size_t phase_count = phases.size();
    s.counts.assign(phase_count, 0);
    size_t total_placed = 0;
    for (uint32_t task = 0; task < positions.size(); ++task) {
        const uint32_t target = positions[task];
        if (target != UINT32_MAX) {
            ++s.counts[target];
            ++total_placed;
        }
    }
    s.write_cursor.resize(phase_count);
    uint32_t running = 0;
    for (size_t p = 0; p < phase_count; ++p) {
        s.write_cursor[p] = running;
        running += s.counts[p];
    }
    s.flat_ids.resize(total_placed);
    for (uint32_t task = 0; task < positions.size(); ++task) {
        const uint32_t target = positions[task];
        if (target != UINT32_MAX) s.flat_ids[s.write_cursor[target]++] = task;
    }

    std::vector<CalendarPhase> replanned;
    replanned.reserve(phase_count);
    uint32_t begin = 0;
    for (size_t phase = 0; phase < phase_count; ++phase) {
        const uint32_t count = s.counts[phase];
        if (phases[phase].invocation >= 0) {
            replanned.push_back(std::move(phases[phase]));
        } else if (count != 0) {
            auto &dst = replanned.emplace_back();
            dst.invocation = -1;
            dst.phase_exit_sync = phases[phase].phase_exit_sync;
            dst.allow_cross_group_handoffs = phases[phase].allow_cross_group_handoffs;
            dst.materialized = false;
            dst.task_ids.assign(s.flat_ids.begin() + begin, s.flat_ids.begin() + begin + count);
            dst.skeleton_task_count = count;
            size_t rows = 0;
            for (uint32_t id : dst.task_ids) {
                const auto &task = outer[id];
                if (!task.inline_completed) rows += static_cast<size_t>(task.block_num) * task.subtask_count;
            }
            dst.execution_rows = rows;
        }
        begin += count;
    }
    phases = std::move(replanned);
}

inline uint64_t score_ordinary_phase(
    const CalendarPhase &phase, uint32_t clusters, const std::vector<CalendarRowCost> &costs,
    const CalendarPlan *trained = nullptr
) {
    constexpr uint64_t ordinary_phase_boundary =
        calendar_event_costs.barrier_entry_cycles + calendar_event_costs.barrier_exit_cycles;
    uint64_t best = INVALID_PHASE_SCORE;
    const auto consider = [&](const CalendarPlan &plan) {
        uint64_t score = 0;
        if (evaluate_calendar_protocol(phase, clusters, plan, costs, calendar_event_costs, &score, true))
            best = std::min(best, score);
    };
    if (trained != nullptr) consider(*trained);
    CalendarResourceIndex resource_index;
    const bool has_start_cohorts = calendar_has_start_cohorts(phase.tasks);
    std::vector<CalendarCohortWindow> seed_cohorts;
    bool cohort_seed_ok = !has_start_cohorts;
    if (has_start_cohorts) {
        CalendarPlan cold;
        if (build_static_calendar(
                phase.tasks, clusters, {}, &cold, {.stable_mix_blocks = true, .resource_index = &resource_index}
            )) {
            if (trained == nullptr) consider(cold);
            cohort_seed_ok = evaluate_static_calendar(
                                 phase.tasks, clusters, cold, costs, CALENDAR_COHORT_LAUNCH_GAP_CYCLES, &seed_cohorts
            )
                                 .has_value();
        }
    }
    const auto consider_candidate = [&](const CalendarPlan &plan) {
        if (has_start_cohorts) {
            if (!cohort_seed_ok) return;
            std::vector<CalendarCohortWindow> candidate_cohorts;
            if (!evaluate_static_calendar(
                    phase.tasks, clusters, plan, costs, CALENDAR_COHORT_LAUNCH_GAP_CYCLES, &candidate_cohorts
                ) ||
                check_calendar_cohort_start(phase.tasks, seed_cohorts, candidate_cohorts))
                return;
        }
        consider(plan);
    };
    if (calendar_allows_training_variant("submission", has_start_cohorts)) {
        CalendarPlan submission;
        auto options = calendar_training_placement_options({}, has_start_cohorts);
        options.resource_index = &resource_index;
        if (build_static_calendar(phase.tasks, clusters, costs, &submission, options)) consider_candidate(submission);
    }
    if (calendar_allows_training_variant("wait_aware", has_start_cohorts) ||
        calendar_allows_training_variant("vector_4", has_start_cohorts)) {
        std::vector<CalendarRowCost> weights;
        if (calendar_placement_costs(phase.tasks, clusters, costs, calendar_priority_costs, &weights)) {
            for (const auto &variant : calendar_training_variants) {
                if (std::string_view(variant.name) != "wait_aware" && std::string_view(variant.name) != "vector_4")
                    continue;
                if (!calendar_allows_training_variant(variant.name, has_start_cohorts)) continue;
                CalendarPlan candidate;
                auto options = calendar_training_placement_options(variant.placement, has_start_cohorts);
                options.resource_index = &resource_index;
                if (build_static_calendar(phase.tasks, clusters, weights, &candidate, options))
                    consider_candidate(candidate);
            }
        }
    }
    return best < INVALID_PHASE_SCORE - ordinary_phase_boundary ? best + ordinary_phase_boundary : INVALID_PHASE_SCORE;
}

struct PhaseMoveStats {
    uint32_t moves{0};
    uint32_t rescores{0};
    uint64_t savings{0};
    uint32_t pair_checks{0};
};

// Each local search pass has a separate budget for phase recomputation. Charge
// both the origin and the destination; an origin alone cannot evaluate a move.
inline constexpr uint32_t PHASE_RESCORE_LIMIT = 1024;
// Bound enumeration independently of rescoring: an illegal pair need not
// rebuild either phase, but still costs dependency and destination checks.
inline constexpr uint32_t PHASE_PAIR_CHECK_LIMIT = 16384;
inline constexpr uint64_t PHASE_MINIMUM_SAVING = PLATFORM_PROF_SYS_CNT_FREQ / 1'000'000;

template <typename Score>
PhaseMoveStats place_earlier_phase_moves(
    const std::vector<TaskInput> &outer, const std::vector<uint32_t> &slots, std::vector<uint32_t> &positions,
    std::vector<uint32_t> &dependency_phases, std::vector<uint64_t> &scores, Score rescore
) {
    PhaseMoveStats result;
    for (uint32_t id = 0; id < outer.size() && result.rescores + 1 < PHASE_RESCORE_LIMIT; ++id) {
        const uint32_t origin = positions[id];
        const auto &task = outer[id];
        if (origin == UINT32_MAX || !task.can_move_between_phases()) continue;
        uint32_t earliest = 0;
        for (int32_t i = 0; i < task.fanin_count; ++i)
            earliest = std::max(earliest, dependency_phases[task.fanin_ids[i]]);
        auto destination = std::lower_bound(slots.begin(), slots.end(), earliest);
        if (destination == slots.end() || *destination >= origin) continue;

        positions[id] = UINT32_MAX;
        ++result.rescores;
        const auto remaining = rescore(origin);
        if (remaining >= INVALID_PHASE_SCORE) {
            positions[id] = origin;
            continue;
        }
        auto best = origin;
        uint64_t best_saving = 0;
        uint64_t best_score = scores[origin];
        for (; destination != slots.end() && *destination < origin && result.rescores < PHASE_RESCORE_LIMIT;
             ++destination) {
            ++result.rescores;
            positions[id] = *destination;
            const auto added = rescore(*destination);
            const auto baseline = scores[origin] + scores[*destination];
            if (remaining + added + best_saving + PHASE_MINIMUM_SAVING >= baseline) continue;
            best_saving = baseline - remaining - added;
            best_score = added;
            best = *destination;
        }
        positions[id] = best;
        if (best == origin) continue;
        dependency_phases[id] = best;
        scores[origin] = remaining;
        scores[best] = best_score;
        result.savings += best_saving;
        ++result.moves;
    }
    return result;
}

// Two parallel tasks can both hold up a phase. Moving only one leaves
// the phase's end unchanged even when another phase has room for both.
template <typename Score>
PhaseMoveStats refine_paired_phase_moves(
    const std::vector<TaskInput> &outer, const std::vector<uint32_t> &slots,
    const std::vector<std::vector<uint32_t>> &consumers, std::vector<uint32_t> &positions,
    std::vector<uint32_t> &dependency_phases, std::vector<uint64_t> &scores, Score rescore
) {
    struct PairedMove {
        uint32_t first{UINT32_MAX};
        uint32_t second{UINT32_MAX};
        uint32_t destination{UINT32_MAX};
        uint64_t origin_score{0};
        uint64_t destination_score{0};
        uint64_t saving{0};
    };
    PhaseMoveStats result;
    constexpr uint32_t move_limit = 8;
    for (; result.moves < move_limit && result.rescores + 1 < PHASE_RESCORE_LIMIT &&
           result.pair_checks < PHASE_PAIR_CHECK_LIMIT;
         ++result.moves) {
        std::vector<std::vector<uint32_t>> members(scores.size());
        for (uint32_t id = 0; id < positions.size(); ++id)
            if (positions[id] != UINT32_MAX) members[positions[id]].push_back(id);

        PairedMove best;
        const auto consider_pair = [&](uint32_t origin, uint32_t first, uint32_t second) {
            ++result.pair_checks;
            if (!outer[first].can_move_between_phases() || !outer[second].can_move_between_phases()) return;
            uint32_t earliest = 0;
            uint32_t latest = static_cast<uint32_t>(scores.size() - 1);
            for (auto id : {first, second}) {
                const auto &task = outer[id];
                for (int32_t edge = 0; edge < task.fanin_count; ++edge) {
                    const auto pred = static_cast<uint32_t>(task.fanin_ids[edge]);
                    if (pred != first && pred != second) earliest = std::max(earliest, dependency_phases[pred]);
                }
                for (auto consumer : consumers[id]) {
                    if (consumer != first && consumer != second) latest = std::min(latest, dependency_phases[consumer]);
                }
            }

            const auto legal = [&](uint32_t destination) {
                return destination != origin && !members[destination].empty();
            };
            const auto begin = std::lower_bound(slots.begin(), slots.end(), earliest);
            const auto end = std::upper_bound(begin, slots.end(), latest);
            auto to = std::find_if(begin, end, legal);
            if (to == end) return;

            positions[first] = positions[second] = UINT32_MAX;
            ++result.rescores;
            const auto remaining = rescore(origin);
            if (remaining >= INVALID_PHASE_SCORE) {
                positions[first] = positions[second] = origin;
                return;
            }
            for (; to != end && result.rescores < PHASE_RESCORE_LIMIT; ++to) {
                const auto destination = *to;
                if (!legal(destination)) continue;
                ++result.rescores;
                positions[first] = positions[second] = destination;
                const auto added = rescore(destination);
                const auto baseline = scores[origin] + scores[destination];
                if (remaining + added + best.saving + PHASE_MINIMUM_SAVING >= baseline) continue;
                best = {first, second, destination, remaining, added, baseline - remaining - added};
            }
            positions[first] = positions[second] = origin;
        };

        for (auto origin : slots) {
            if (result.pair_checks == PHASE_PAIR_CHECK_LIMIT || result.rescores + 1 >= PHASE_RESCORE_LIMIT) break;
            const auto &ids = members[origin];
            // Both ordinary phases stay populated, preserving their barriers.
            if (ids.size() <= 2) continue;
            for (size_t i = 0; i < ids.size() && result.rescores + 1 < PHASE_RESCORE_LIMIT &&
                               result.pair_checks < PHASE_PAIR_CHECK_LIMIT;
                 ++i)
                for (size_t j = i + 1; j < ids.size() && result.rescores + 1 < PHASE_RESCORE_LIMIT &&
                                       result.pair_checks < PHASE_PAIR_CHECK_LIMIT;
                     ++j)
                    consider_pair(origin, ids[i], ids[j]);
        }
        if (best.saving == 0) break;
        scores[positions[best.first]] = best.origin_score;
        scores[best.destination] = best.destination_score;
        for (auto id : {best.first, best.second})
            positions[id] = dependency_phases[id] = best.destination;
        result.savings += best.saving;
    }
    return result;
}

// A paired move can change the available lanes in two phases. Revisit single
// tasks in both directions instead of keeping an earlier greedy move that no
// longer improves the schedule.
template <typename Score>
PhaseMoveStats refine_single_phase_moves(
    const std::vector<TaskInput> &outer, const std::vector<uint32_t> &slots,
    const std::vector<std::vector<uint32_t>> &consumers, std::vector<uint32_t> &positions,
    std::vector<uint32_t> &dependency_phases, std::vector<uint64_t> &scores, Score rescore
) {
    PhaseMoveStats result;
    constexpr uint32_t move_limit = 8;
    if (slots.size() > PHASE_RESCORE_LIMIT - 2) return result;
    for (auto slot : slots) {
        ++result.rescores;
        scores[slot] = rescore(slot);
        if (scores[slot] >= INVALID_PHASE_SCORE) return result;
    }
    struct Move {
        uint32_t task{UINT32_MAX};
        uint32_t destination{UINT32_MAX};
        uint64_t origin_score{0};
        uint64_t destination_score{0};
        uint64_t saving{0};
    };
    for (; result.moves < move_limit && result.rescores + 1 < PHASE_RESCORE_LIMIT; ++result.moves) {
        Move best;
        for (uint32_t id = 0; id < outer.size() && result.rescores + 1 < PHASE_RESCORE_LIMIT; ++id) {
            const uint32_t origin = positions[id];
            const auto &task = outer[id];
            if (origin == UINT32_MAX || !task.can_move_between_phases()) continue;
            uint32_t earliest = 0;
            uint32_t latest = static_cast<uint32_t>(scores.size() - 1);
            for (int32_t edge = 0; edge < task.fanin_count; ++edge)
                earliest = std::max(earliest, dependency_phases[task.fanin_ids[edge]]);
            for (auto consumer : consumers[id])
                latest = std::min(latest, dependency_phases[consumer]);
            const auto begin = std::lower_bound(slots.begin(), slots.end(), earliest);
            const auto end = std::upper_bound(begin, slots.end(), latest);
            auto to = std::find_if(begin, end, [&](uint32_t destination) {
                return destination != origin;
            });
            if (to == end) continue;

            positions[id] = UINT32_MAX;
            ++result.rescores;
            const auto remaining = rescore(origin);
            if (remaining >= INVALID_PHASE_SCORE) {
                positions[id] = origin;
                continue;
            }
            for (; to != end && result.rescores < PHASE_RESCORE_LIMIT; ++to) {
                const uint32_t destination = *to;
                if (destination == origin) continue;
                ++result.rescores;
                positions[id] = destination;
                const auto added = rescore(destination);
                if (added >= INVALID_PHASE_SCORE) continue;
                const auto baseline = scores[origin] + scores[destination];
                if (remaining + added >= baseline) continue;
                const auto saving = baseline - remaining - added;
                if (saving <= PHASE_MINIMUM_SAVING || saving - PHASE_MINIMUM_SAVING <= best.saving) continue;
                best = {id, destination, remaining, added, saving};
            }
            positions[id] = origin;
        }
        if (best.saving == 0) break;
        scores[positions[best.task]] = best.origin_score;
        scores[best.destination] = best.destination_score;
        positions[best.task] = dependency_phases[best.task] = best.destination;
        result.savings += best.saving;
    }
    return result;
}

struct OrdinaryPhaseLayout {
    std::vector<uint32_t> slots;
    std::vector<uint32_t> positions;
    std::vector<uint32_t> dependency_phases;
};

inline OrdinaryPhaseLayout describe_initial_ordinary_phases(
    const std::vector<TaskInput> &outer, const GraphPlanInput &graph, const std::vector<CalendarPhase> &phases
) {
    OrdinaryPhaseLayout layout;
    layout.positions.assign(outer.size(), UINT32_MAX);
    layout.dependency_phases.resize(outer.size());
    for (uint32_t p = 0; p < phases.size(); ++p) {
        const auto &phase = phases[p];
        if (phase.invocation >= 0) {
            if (graph.invocations != nullptr && static_cast<size_t>(phase.invocation) < graph.invocation_count) {
                layout.dependency_phases[graph.invocations[phase.invocation].shell_task_id] = p;
            }
            continue;
        }
        layout.slots.push_back(p);
        for (uint32_t id : phase.task_ids) {
            layout.dependency_phases[id] = p;
            layout.positions[id] = p;
        }
    }
    return layout;
}

// The search scores ordinary tasks only. Graph bodies stay with the live bind until a move is accepted.
inline std::vector<CalendarPhase> proposed_ordinary_phases(
    const std::vector<TaskInput> &outer, const std::vector<uint32_t> &positions,
    const std::vector<CalendarPhase> &phases
) {
    std::vector<CalendarPhase> proposed(phases.size());
    for (size_t p = 0; p < phases.size(); ++p) {
        proposed[p].invocation = phases[p].invocation;
        proposed[p].phase_exit_sync = phases[p].phase_exit_sync;
        proposed[p].allow_cross_group_handoffs = phases[p].allow_cross_group_handoffs;
    }
    if (!apply_ordinary_placement(outer, positions, proposed)) return {};
    return proposed;
}

inline bool slice_ordinary_task_costs(
    const std::vector<TaskInput> &outer, const std::vector<CalendarPhase> &phases, const std::vector<uint32_t> &slots,
    const std::vector<std::vector<CalendarRowCost>> &costs_by_slot,
    std::vector<std::vector<CalendarRowCost>> *task_costs_out
) {
    if (costs_by_slot.size() != slots.size()) return false;
    task_costs_out->assign(outer.size(), {});
    for (size_t s = 0; s < slots.size(); ++s) {
        const auto &phase = phases[slots[s]];
        const auto &costs = costs_by_slot[s];
        size_t offset = 0;
        for (uint32_t id : phase.task_ids) {
            if (outer[id].inline_completed) continue;
            const size_t count = static_cast<size_t>(outer[id].block_num) * outer[id].subtask_count;
            if (count > costs.size() - offset) return false;
            (*task_costs_out)[id].assign(costs.begin() + offset, costs.begin() + offset + count);
            offset += count;
        }
        if (offset != costs.size()) return false;
    }
    return true;
}

inline void log_phase_placement_moves(
    const PhaseMoveStats &greedy, const PhaseMoveStats &paired, const PhaseMoveStats &refinement
) {
    LOG_TIMING(
        "A5 calendar: phase placement moved=%u rescores=%u estimated_cycles=%" PRIu64, greedy.moves, greedy.rescores,
        greedy.savings
    );
    if (paired.pair_checks != 0) {
        LOG_TIMING(
            "A5 calendar: paired phase moves=%u rescores=%u pair_checks=%u estimated_cycles=%" PRIu64, paired.moves,
            paired.rescores, paired.pair_checks, paired.savings
        );
    }
    if (refinement.rescores != 0) {
        LOG_TIMING(
            "A5 calendar: single phase refinement moved=%u rescores=%u estimated_cycles=%" PRIu64, refinement.moves,
            refinement.rescores, refinement.savings
        );
    }
}

struct OrdinaryPlacementResult {
    std::vector<std::shared_ptr<const CalendarPlan>> plans;
    uint64_t cycles{0};
};

inline bool build_trained_ordinary_plans_for_placed_phases(
    const std::vector<CalendarPhase> &initial_phases, const std::vector<uint32_t> &initial_slots,
    const std::vector<std::shared_ptr<const CalendarPlan>> &initial_plans,
    const std::vector<CalendarPhase> &placed_phases, uint32_t clusters,
    const std::vector<std::vector<CalendarRowCost>> &task_costs, uint64_t log_key_id,
    std::chrono::steady_clock::time_point training_start, OrdinaryPlacementResult &result
) {
    result = {};
    for (const auto &phase : placed_phases) {
        if (phase.invocation >= 0) continue;
        std::shared_ptr<const CalendarPlan> plan;
        for (size_t s = 0; s < initial_slots.size(); ++s) {
            const auto &orig = initial_phases[initial_slots[s]];
            if (orig.task_ids == phase.task_ids && orig.phase_exit_sync == phase.phase_exit_sync &&
                orig.allow_cross_group_handoffs == phase.allow_cross_group_handoffs) {
                plan = initial_plans[s];
                break;
            }
        }
        std::vector<CalendarRowCost> combined;
        for (uint32_t id : phase.task_ids) {
            const auto &costs = task_costs[id];
            combined.insert(combined.end(), costs.begin(), costs.end());
        }
        if (!plan) {
            auto baseline = std::make_shared<CalendarPlan>();
            if (!build_static_calendar(phase.tasks, clusters, {}, baseline.get(), {.stable_mix_blocks = true}))
                return false;
            PhaseOptimizationResult opt;
            if (!optimize_sampled_phase(
                    phase, clusters, baseline, combined, nullptr, false, log_key_id, training_start, &opt
                ))
                return false;
            result.cycles += opt.selected_cycles;
            plan = std::move(opt.selected);
        } else {
            uint64_t cycles = 0;
            if (!evaluate_calendar_protocol(phase, clusters, *plan, combined, calendar_event_costs, &cycles, true))
                return false;
            result.cycles += cycles;
        }
        result.plans.push_back(std::move(plan));
    }
    return true;
}

inline void search_ordinary_placement(
    const std::vector<TaskInput> &outer, const std::vector<CalendarPhase> &phases, uint32_t clusters,
    const std::vector<std::vector<CalendarRowCost>> &task_costs, std::vector<uint64_t> scores,
    OrdinaryPhaseLayout &layout
) {
    const auto &slots = layout.slots;
    auto &positions = layout.positions;
    auto &dependency_phases = layout.dependency_phases;
    std::vector<int32_t> local_ids(outer.size(), -1);
    const auto rescore = [&](uint32_t slot) {
        if (task_costs.empty()) return INVALID_PHASE_SCORE;
        std::vector<uint32_t> ids;
        std::vector<CalendarRowCost> costs;
        for (uint32_t id = 0; id < positions.size(); ++id) {
            if (positions[id] != slot) continue;
            ids.push_back(id);
            costs.insert(costs.end(), task_costs[id].begin(), task_costs[id].end());
        }
        if (ids.empty()) return uint64_t{0};
        std::vector<CalendarPhase> phase;
        if (!append_ordinary_phase(outer, std::move(ids), local_ids, phase, phases[slot].phase_exit_sync))
            return UINT64_MAX;
        phase.front().allow_cross_group_handoffs = phases[slot].allow_cross_group_handoffs;
        return score_ordinary_phase(phase.front(), clusters, costs);
    };

    const auto greedy = place_earlier_phase_moves(outer, slots, positions, dependency_phases, scores, rescore);
    std::vector<std::vector<uint32_t>> consumers(outer.size());
    for (uint32_t id = 0; id < outer.size(); ++id) {
        const auto &task = outer[id];
        if (task.inline_completed) continue;
        for (int32_t edge = 0; edge < task.fanin_count; ++edge)
            consumers[task.fanin_ids[edge]].push_back(id);
    }
    const auto paired =
        refine_paired_phase_moves(outer, slots, consumers, positions, dependency_phases, scores, rescore);
    const auto refinement =
        refine_single_phase_moves(outer, slots, consumers, positions, dependency_phases, scores, rescore);
    log_phase_placement_moves(greedy, paired, refinement);
    if (!greedy.moves && !paired.moves && !refinement.moves) positions.clear();
}

inline void compute_single_rank_ordinary_placement(
    const std::vector<TaskInput> &outer, const std::vector<CalendarPhase> &initial_phases, const GraphPlanInput &graph,
    uint32_t clusters, const std::vector<std::vector<CalendarRowCost>> &costs_by_slot,
    const std::vector<std::shared_ptr<const CalendarPlan>> &initial_plans,
    std::vector<std::vector<CalendarRowCost>> *task_costs_out, std::vector<uint32_t> *positions_out
) {
    positions_out->clear();
    auto layout = describe_initial_ordinary_phases(outer, graph, initial_phases);
    const auto &slots = layout.slots;
    if (slots.size() < 2 || !slice_ordinary_task_costs(outer, initial_phases, slots, costs_by_slot, task_costs_out))
        return;

    std::vector<uint64_t> scores(initial_phases.size(), 0);
    for (size_t s = 0; s < slots.size(); ++s) {
        const auto slot = slots[s];
        const CalendarPlan *trained = s < initial_plans.size() ? initial_plans[s].get() : nullptr;
        scores[slot] = score_ordinary_phase(initial_phases[slot], clusters, costs_by_slot[s], trained);
        if (scores[slot] >= INVALID_PHASE_SCORE) return;
    }

    search_ordinary_placement(outer, initial_phases, clusters, *task_costs_out, std::move(scores), layout);
    *positions_out = std::move(layout.positions);
}

}  // namespace simpler::percounter::calendar_phase_detail

namespace simpler::percounter {

inline void OuterCalendarTraining::finish(
    const HostApi &api, const std::vector<const void *> &device_timings, void (*after_score_hook)(void *),
    void *after_score_ctx
) {
    const size_t slot_count = baselines.size();
    if (slot_count == 0 || device_timings.size() != slot_count || ordinary_phase_indices.size() != slot_count) return;

    std::vector<std::vector<CalendarTiming>> records_by_slot(slot_count);
    std::vector<std::vector<CalendarRowCost>> costs_by_slot(slot_count);
    size_t total_deferred_rows = 0;
    for (size_t s = 0; s < slot_count; ++s) {
        const auto &phase = initial_phases[ordinary_phase_indices[s]];
        size_t slot_deferred = 0;
        if (!read_sampled_phase_costs(
                api, device_timings[s], phase, *baselines[s], cluster_count, &records_by_slot[s], &costs_by_slot[s],
                &slot_deferred
            )) {
            return;
        }
        total_deferred_rows += slot_deferred;
    }

    auto outer_plan = std::make_shared<OuterCalendarPlan>();
    const auto training_start = std::chrono::steady_clock::now();
    std::vector<std::shared_ptr<const CalendarPlan>> initial_plans(slot_count);
    uint64_t total_base_cycles = 0;
    uint64_t total_selected_cycles = 0;
    unsigned any_changed = 0;
    const char *primary_variant = "cold";
    for (size_t s = 0; s < slot_count; ++s) {
        const auto &phase = initial_phases[ordinary_phase_indices[s]];
        PhaseOptimizationResult opt;
        if (!optimize_sampled_phase(
                phase, cluster_count, baselines[s], costs_by_slot[s], &records_by_slot[s],
                whole_calendar && slot_count == 1, outer_hash, training_start, &opt
            )) {
            return;
        }
        total_base_cycles += opt.baseline_cycles;
        total_selected_cycles += opt.selected_cycles;
        if (opt.changed != 0) {
            any_changed = 1;
            primary_variant = opt.selected_variant;
        } else if (s == 0) {
            primary_variant = opt.selected_variant;
        }
        initial_plans[s] = std::move(opt.selected);
    }

    const GraphPlanInput graph_input{
        nullptr, 0, invocations.empty() ? nullptr : invocations.data(), invocations.size()
    };
    std::vector<uint32_t> single_rank_positions;
    std::vector<CalendarPhase> placed_phases;
    std::vector<std::shared_ptr<const CalendarPlan>> placed_plans = initial_plans;
    if (slot_count >= 2) {
        std::vector<std::vector<CalendarRowCost>> task_costs;
        calendar_phase_detail::compute_single_rank_ordinary_placement(
            outer_tasks, initial_phases, graph_input, cluster_count, costs_by_slot, initial_plans, &task_costs,
            &single_rank_positions
        );
        if (!single_rank_positions.empty()) {
            placed_phases =
                calendar_phase_detail::proposed_ordinary_phases(outer_tasks, single_rank_positions, initial_phases);
            calendar_phase_detail::OrdinaryPlacementResult candidate;
            constexpr uint64_t ordinary_phase_boundary =
                calendar_event_costs.barrier_entry_cycles + calendar_event_costs.barrier_exit_cycles;
            const uint64_t initial_total = total_selected_cycles + slot_count * ordinary_phase_boundary;
            if (!placed_phases.empty() &&
                calendar_phase_detail::build_trained_ordinary_plans_for_placed_phases(
                    initial_phases, ordinary_phase_indices, initial_plans, placed_phases, cluster_count, task_costs,
                    outer_hash, training_start, candidate
                ) &&
                candidate.cycles + candidate.plans.size() * ordinary_phase_boundary < initial_total) {
                placed_plans = std::move(candidate.plans);
                total_selected_cycles = candidate.cycles;
                any_changed = 1;
                primary_variant = "phase_placed";
            } else {
                single_rank_positions.clear();
            }
        }
    }

    outer_plan->contract = std::move(outer_contract);
    outer_plan->initial_phase_count = static_cast<uint32_t>(initial_phases.size());
    auto &final_phases = single_rank_positions.empty() ? initial_phases : placed_phases;
    outer_plan->placed_phase_count = static_cast<uint32_t>(final_phases.size());
    outer_plan->graph_slots = extract_outer_graph_slots(final_phases, graph_input);
    outer_plan->clusters = cluster_count;
    outer_plan->task_count = task_count;
    outer_plan->folded = std::move(folded);
    outer_plan->sinks = std::move(sinks);
    if (!whole_calendar) {
        size_t slot = 0;
        for (auto &phase : final_phases) {
            if (phase.invocation < 0 && !prepare_cached_phase(phase, placed_plans[slot++], cluster_count)) return;
        }
    }
    outer_plan->phases = std::move(final_phases);
    outer_plan->positions = std::move(single_rank_positions);
    outer_plan->ordinary_plans = std::move(placed_plans);
    outer_plan->variant = primary_variant;

    const auto training_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - training_start).count()
    );
    if (after_score_hook != nullptr) after_score_hook(after_score_ctx);

    const auto id = outer_calendar_plan_id(*outer_plan);
    const auto rows = outer_calendar_ordinary_rows(*outer_plan);
    const auto plan_retained = [&](const std::shared_ptr<const CalendarPlan> &seed) {
        const auto &plans = outer_plan->ordinary_plans;
        return seed && std::find(plans.begin(), plans.end(), seed) != plans.end();
    };

    const std::scoped_lock lock(cache->mutex);
    const bool inserted = cache->publish_outer(outer_hash, {outer_plan, std::move(reference_structure)});
    published_baselines.assign(baselines.size(), false);
    for (size_t s = 0; s < baselines.size(); ++s) {
        if (inserted && plan_retained(baselines[s])) {
            published_baselines[s] = true;
        } else if (baselines[s] != nullptr) {
            cache->erase_cached_for_plan(baselines[s].get());
        }
    }
    if (inserted) {
        LOG_INFO(
            "A5 calendar: STORE plan=%016" PRIx64 " rows=%u changed=%u pid=%d base_cycles=%" PRIu64
            " selected_cycles=%" PRIu64 " deferred_rows=%zu variant=%s training_us=%" PRIu64
            " kind=outer key=%016" PRIx64,
            id, rows, any_changed, getpid(), total_base_cycles, total_selected_cycles, total_deferred_rows,
            primary_variant, training_us, outer_hash
        );
    }
}

}  // namespace simpler::percounter
