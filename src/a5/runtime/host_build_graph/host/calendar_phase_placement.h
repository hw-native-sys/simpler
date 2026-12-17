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
#include <cstdint>
#include <vector>

#include "calendar_phase_group.h"

namespace simpler::percounter::calendar_phase_detail {

inline void apply_ordinary_placement(
    const std::vector<TaskInput> &outer, const std::vector<uint32_t> &positions, std::vector<CalendarPhase> &phases
) {
    if (positions.empty()) return;
    std::vector<std::vector<uint32_t>> ids(phases.size());
    for (uint32_t task = 0; task < positions.size(); ++task)
        if (positions[task] != UINT32_MAX) ids[positions[task]].push_back(task);
    std::vector<int32_t> local_ids(outer.size(), -1);
    std::vector<CalendarPhase> replanned;
    replanned.reserve(phases.size());
    for (size_t phase = 0; phase < phases.size(); ++phase) {
        if (phases[phase].invocation >= 0) {
            replanned.push_back(std::move(phases[phase]));
        } else if (!ids[phase].empty()) {
            const bool handoffs = phases[phase].allow_cross_group_handoffs;
            append_ordinary_phase(outer, std::move(ids[phase]), local_ids, replanned, phases[phase].phase_exit_sync);
            replanned.back().allow_cross_group_handoffs = handoffs;
        }
    }
    phases = std::move(replanned);
}

inline uint64_t score_ordinary_phase(
    const CalendarPhase &phase, uint32_t clusters, const std::vector<CalendarRowCost> &costs,
    const CalendarPlan *trained = nullptr
) {
    constexpr uint64_t invalid_score = UINT64_MAX / 4;
    constexpr uint64_t ordinary_phase_boundary =
        calendar_event_costs.barrier_entry_cycles + calendar_event_costs.barrier_exit_cycles;
    uint64_t best = invalid_score;
    const auto consider = [&](const CalendarPlan &plan) {
        uint64_t score = 0;
        if (evaluate_calendar_protocol(phase, clusters, plan, costs, calendar_event_costs, &score, true))
            best = std::min(best, score);
    };
    if (trained != nullptr) consider(*trained);
    CalendarPlan submission;
    if (build_static_calendar(phase.tasks, clusters, costs, &submission, {.stable_mix_blocks = true}))
        consider(submission);
    std::vector<CalendarRowCost> weights;
    if (calendar_placement_costs(phase.tasks, clusters, costs, calendar_priority_costs, &weights)) {
        for (const auto options : {ranked_calendar_options(), ranked_calendar_options(20000, true, 4)}) {
            CalendarPlan candidate;
            if (build_static_calendar(phase.tasks, clusters, weights, &candidate, options)) consider(candidate);
        }
    }
    return best < invalid_score - ordinary_phase_boundary ? best + ordinary_phase_boundary : invalid_score;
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

// Graphs retain their order. Move ordinary tasks only within their dependency
// windows, and rescore the available lanes after changing phase membership.
inline void use_sampled_ordinary_placement(
    CalendarCache &cache, uint64_t signature, const std::vector<TaskInput> &outer, const GraphPlanInput &graph,
    uint32_t clusters, std::vector<CalendarPhase> &phases, const CalendarPhaseGroup *group = nullptr
) {
    const std::unique_lock<std::mutex> lock(cache.mutex);
    const auto *cached = cache.ordinary_phase_placements.find_and_touch(signature);
    const auto use_independent = [&] {
        if (cached == nullptr) return false;
        apply_ordinary_placement(outer, *cached, phases);
        return true;
    };
    if (group == nullptr && use_independent()) return;
    std::vector<uint32_t> slots;
    std::vector<uint32_t> positions(outer.size(), UINT32_MAX);
    std::vector<uint32_t> dependency_phases(outer.size(), 0);
    for (uint32_t p = 0; p < phases.size(); ++p) {
        const auto &phase = phases[p];
        if (phase.invocation >= 0) {
            dependency_phases[graph.invocations[phase.invocation].shell_task_id] = p;
            continue;
        }
        slots.push_back(p);
        for (uint32_t id : phase.task_ids) {
            dependency_phases[id] = p;
            positions[id] = p;
        }
    }
    if (slots.size() < 2) {
        if (group == nullptr) {
            cache.ordinary_phase_placements.try_emplace(signature);
            return;
        }
        const auto *collective = cache.collective_phase_placements.find_and_touch({signature, group->group_id});
        const bool selected = collective != nullptr;
        const uint64_t membership =
            selected ? membership_fingerprint(collective->empty() ? positions : *collective) : 0;
        const auto status = exchange_phase_status(
            *group, phase_group_shape(outer, positions, dependency_phases, slots), outer.size(), slots.size(), false,
            selected, membership
        );
        if (!status.compatible) {
            if (use_independent()) return;
            cache.ordinary_phase_placements.try_emplace(signature);
        } else if (status.selected) {
            apply_ordinary_placement(outer, *collective, phases);
        }
        return;
    }
    const auto initial = positions;
    const auto initial_dependencies = dependency_phases;
    std::vector<std::vector<CalendarRowCost>> task_costs(outer.size());
    std::vector<const SampledCalendar *> samples(phases.size());
    // Cross-phase ordinary placement requires simultaneous cost samples for every
    // ordinary phase in the bind. When a bind exceeds the OUTER plan partition
    // capacity, skip cross-phase re-placement cleanly without thrashing OUTER LRU
    // entries while still participating in any multi-rank status exchange below.
    const bool fits_outer_cache = slots.size() <= cache.plans.max_entries(CalendarKeyKind::OUTER);
    bool ready = slots.size() >= 2 && fits_outer_cache;
    if (ready) {
        for (auto p : slots) {
            const auto &phase = phases[p];
            const auto *entry = cache.plans.find_and_touch(make_ordinary_phase_key(signature, phase));
            if (entry == nullptr || entry->costs.empty()) {
                ready = false;
                break;
            }
            samples[p] = entry;
            const auto &costs = entry->costs;
            size_t offset = 0;
            for (uint32_t id : phase.task_ids) {
                const size_t count = static_cast<size_t>(outer[id].block_num) * outer[id].subtask_count;
                if (count > costs.size() - offset) {
                    ready = false;
                    break;
                }
                task_costs[id].assign(costs.begin() + offset, costs.begin() + offset + count);
                offset += count;
            }
            if (offset != costs.size()) ready = false;
            if (!ready) break;
        }
    }
    if (group != nullptr) {
        const auto *collective = cache.collective_phase_placements.find_and_touch({signature, group->group_id});
        const bool selected = collective != nullptr;
        const uint64_t membership = selected ? membership_fingerprint(collective->empty() ? initial : *collective) : 0;
        const auto status = exchange_phase_status(
            *group, phase_group_shape(outer, initial, dependency_phases, slots), outer.size(), slots.size(), ready,
            selected, membership
        );
        if (!status.compatible) {
            group = nullptr;
            if (use_independent()) return;
        } else if (status.selected) {
            apply_ordinary_placement(outer, *collective, phases);
            return;
        } else if (!status.ready) {
            return;  // All ranks keep their original phases until every rank has measurements.
        }
    }
    constexpr auto invalid_score = INVALID_PHASE_SCORE;
    std::vector<uint64_t> scores(phases.size(), 0);
    if (ready) {
        for (auto slot : slots) {
            scores[slot] =
                score_ordinary_phase(phases[slot], clusters, samples[slot]->costs, samples[slot]->plan.get());
            if (scores[slot] >= invalid_score) ready = false;
        }
    }
    if (group != nullptr) {
        const auto status = exchange_phase_status(
            *group, phase_group_shape(outer, initial, dependency_phases, slots), outer.size(), slots.size(), ready,
            false, 0
        );
        if (!status.compatible) {
            group = nullptr;
            if (use_independent()) return;
        } else if (!status.ready) {
            return;
        }
    }
    if (!ready) return;
    std::vector<int32_t> local_ids(outer.size(), -1);
    const auto rescore = [&](uint32_t slot) {
        std::vector<uint32_t> ids;
        std::vector<CalendarRowCost> costs;
        for (uint32_t id = 0; id < positions.size(); ++id) {
            if (positions[id] != slot) continue;
            ids.push_back(id);
            costs.insert(costs.end(), task_costs[id].begin(), task_costs[id].end());
        }
        if (ids.empty()) return uint64_t{0};
        std::vector<CalendarPhase> phase;
        append_ordinary_phase(outer, std::move(ids), local_ids, phase, phases[slot].phase_exit_sync);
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

    const auto before_refinement = group != nullptr ? positions : std::vector<uint32_t>{};
    const auto refinement =
        refine_single_phase_moves(outer, slots, consumers, positions, dependency_phases, scores, rescore);
    if (group != nullptr) {
        select_group_membership(
            *group, outer, initial, initial_dependencies, slots, before_refinement, positions, rescore
        );
        if (positions == initial) positions.clear();
        const auto &entry =
            cache.collective_phase_placements.insert_or_assign({signature, group->group_id}, std::move(positions));
        apply_ordinary_placement(outer, entry, phases);
    } else {
        if (greedy.moves == 0 && paired.moves == 0 && refinement.moves == 0) positions.clear();
        const auto &entry = cache.ordinary_phase_placements.insert_or_assign(signature, std::move(positions));
        apply_ordinary_placement(outer, entry, phases);
    }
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

}  // namespace simpler::percounter::calendar_phase_detail
