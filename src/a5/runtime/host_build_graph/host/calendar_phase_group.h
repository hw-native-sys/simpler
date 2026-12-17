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
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "calendar_cache.h"
#include "common/calendar_phase_exchange.h"

namespace simpler::percounter::calendar_phase_detail {

inline constexpr uint64_t INVALID_PHASE_SCORE = UINT64_MAX / 4;

// Every group member sees the same rank-ordered result, or bind fails. A
// transport failure cannot silently select a different membership on one rank.
template <typename T>
std::vector<T> gather_phase_values(const CalendarPhaseGroup &group, const std::vector<T> &local) {
    if (group.size < 2 || group.rank >= group.size || group.allgather == nullptr || local.empty() ||
        local.size() > SIZE_MAX / sizeof(T) / group.size)
        throw std::runtime_error("invalid calendar phase exchange");
    std::vector<T> peers(local.size() * group.size);
    if (group.allgather(
            group.context, local.data(), local.size() * sizeof(T), peers.data(), peers.size() * sizeof(T)
        ) != 0)
        throw std::runtime_error("calendar phase exchange failed");
    return peers;
}

struct PhaseGroupStatus {
    bool compatible{true};
    bool ready{true};
    bool selected{true};
};

inline PhaseGroupStatus exchange_phase_status(
    const CalendarPhaseGroup &group, uint64_t shape, size_t tasks, size_t slots, bool ready, bool selected,
    uint64_t membership
) {
    constexpr size_t kLocalWords = 7;
    const std::array<uint64_t, kLocalWords> local{group.group_id, shape, tasks, slots, ready, selected, membership};
    if (group.size < 2 || group.rank >= group.size || group.allgather == nullptr ||
        local.size() > SIZE_MAX / sizeof(uint64_t) / group.size)
        throw std::runtime_error("invalid calendar phase exchange");
    std::array<uint64_t, kLocalWords * 16> stack_peers;
    std::vector<uint64_t> heap_peers;
    uint64_t *peers = stack_peers.data();
    const size_t total = local.size() * group.size;
    if (group.size > 16) {
        heap_peers.resize(total);
        peers = heap_peers.data();
    }
    if (group.allgather(
            group.context, local.data(), local.size() * sizeof(uint64_t), peers, total * sizeof(uint64_t)
        ) != 0)
        throw std::runtime_error("calendar phase exchange failed");
    PhaseGroupStatus result;
    for (uint32_t r = 0; r < group.size; ++r) {
        const auto *peer = peers + r * local.size();
        result.compatible &= std::equal(local.begin(), local.begin() + 4, peer);
        result.ready &= peer[4] != 0;
        result.selected &= peer[5] != 0 && peer[6] == membership;
    }
    return result;
}

inline uint64_t membership_fingerprint(const std::vector<uint32_t> &membership) {
    return membership.empty() ? 0 : calendar_fingerprint(membership.data(), membership.size() * sizeof(uint32_t));
}

inline uint64_t phase_group_shape(
    const std::vector<TaskInput> &outer, const std::vector<uint32_t> &initial,
    const std::vector<uint32_t> &dependency_phases, const std::vector<uint32_t> &slots
) {
    uint64_t h = 14695981039346656037ULL;
    const auto mix = [&](uint64_t v) {
        h = (h ^ v) * 1099511628211ULL;
    };
    mix(outer.size());
    mix(slots.size());
    for (size_t id = 0; id < outer.size(); ++id) {
        const auto &task = outer[id];
        mix(initial[id]);
        mix(dependency_phases[id]);
        mix(task.active_mask);
        mix(static_cast<uint64_t>(task.block_num));
        mix(static_cast<uint64_t>(task.subtask_count));
        mix(static_cast<uint64_t>(task.graph_invocation) + 1ULL);
        mix(task.sync_start);
        mix(task.may_defer);
        mix(task.phase_anchor);
        mix(task.inline_completed);
        mix(task.has_predicate);
        mix(static_cast<uint64_t>(task.fanin_count));
        for (int32_t e = 0; e < task.fanin_count; ++e)
            mix(static_cast<uint64_t>(task.fanin_ids[e]));
    }
    for (uint32_t sl : slots)
        mix(sl);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

inline bool valid_group_membership(
    const std::vector<TaskInput> &outer, const std::vector<uint32_t> &initial,
    const std::vector<uint32_t> &dependency_phases, const std::vector<uint32_t> &slots,
    const std::vector<uint32_t> &candidate
) {
    if (candidate.size() != outer.size()) return false;
    for (size_t id = 0; id < outer.size(); ++id) {
        const auto pos = candidate[id];
        if (initial[id] == UINT32_MAX) {
            if (pos != UINT32_MAX) return false;
        } else if (!std::binary_search(slots.begin(), slots.end(), pos) ||
                   (!outer[id].can_move_between_phases() && pos != initial[id])) {
            return false;
        }
    }
    const auto phase = [&](size_t id) {
        return candidate[id] == UINT32_MAX ? dependency_phases[id] : candidate[id];
    };
    for (size_t id = 0; id < outer.size(); ++id) {
        for (int32_t e = 0; e < outer[id].fanin_count; ++e) {
            const auto producer = outer[id].fanin_ids[e];
            if (producer < 0 || static_cast<size_t>(producer) >= id ||
                (phase(producer) > phase(id) && !outer[id].inline_completed))
                return false;
        }
    }
    return true;
}

// The objective is additive across phases, but a phase advances at the
// slowest participating rank. No rank's individual calendar is copied.
inline size_t
select_group_phase_score(const std::vector<uint64_t> &scores, size_t rank_count, size_t candidates, size_t phases) {
    if (rank_count == 0 || candidates == 0 || phases == 0 || candidates > SIZE_MAX / phases / rank_count ||
        scores.size() != rank_count * candidates * phases)
        throw std::runtime_error("invalid calendar phase score matrix");
    uint64_t best = INVALID_PHASE_SCORE;
    size_t winner = candidates;
    for (size_t c = 0; c < candidates; ++c) {
        uint64_t total = 0;
        for (size_t p = 0; p < phases; ++p) {
            uint64_t worst = 0;
            for (size_t r = 0; r < rank_count; ++r)
                worst = std::max(worst, scores[(r * candidates + c) * phases + p]);
            if (worst >= INVALID_PHASE_SCORE || total >= INVALID_PHASE_SCORE - worst) {
                total = INVALID_PHASE_SCORE;
                break;
            }
            total += worst;
        }
        if (total < best) {
            best = total;
            winner = c;
        }
    }
    return winner;
}

template <typename Score>
void select_group_membership(
    const CalendarPhaseGroup &group, const std::vector<TaskInput> &outer, const std::vector<uint32_t> &initial,
    const std::vector<uint32_t> &dependency_phases, const std::vector<uint32_t> &slots,
    const std::vector<uint32_t> &before_refinement, std::vector<uint32_t> &positions, Score rescore
) {
    if (positions.empty() || before_refinement.size() != positions.size())
        throw std::runtime_error("invalid calendar phase proposals");
    // A local improvement need not improve the collective phase maximum.
    // Keep both proposals available to the group election.
    std::vector<uint32_t> proposals = before_refinement;
    proposals.insert(proposals.end(), positions.begin(), positions.end());
    const auto gathered = gather_phase_values(group, proposals);
    std::vector<std::vector<uint32_t>> candidates{initial};
    for (size_t offset = 0; offset < gathered.size(); offset += positions.size()) {
        const auto first = gathered.begin() + offset;
        candidates.emplace_back(first, first + positions.size());
    }
    // Identical candidate order is essential for deterministic ties.
    std::sort(candidates.begin(), candidates.end());
    candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
    if (candidates.size() > SIZE_MAX / slots.size())
        throw std::runtime_error("calendar phase candidate matrix overflow");
    std::vector<uint64_t> local(candidates.size() * slots.size(), INVALID_PHASE_SCORE);
    for (size_t c = 0; c < candidates.size(); ++c) {
        if (!valid_group_membership(outer, initial, dependency_phases, slots, candidates[c])) continue;
        positions = candidates[c];
        for (size_t p = 0; p < slots.size(); ++p)
            local[c * slots.size() + p] = rescore(slots[p]);
    }
    const auto scores = gather_phase_values(group, local);
    const auto selected = select_group_phase_score(scores, group.size, candidates.size(), slots.size());
    // An unscorable group keeps the original (dependency-validated) membership.
    positions = selected == candidates.size() ? initial : candidates[selected];
    LOG_TIMING(
        "A5 calendar: group phase membership ranks=%u candidates=%zu plan=%016" PRIx64, group.size, candidates.size(),
        membership_fingerprint(positions)
    );
}

}  // namespace simpler::percounter::calendar_phase_detail
