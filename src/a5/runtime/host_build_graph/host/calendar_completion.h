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
#include <queue>
#include <vector>

#include "calendar_phases.h"
#include "scheduler/calendar_wire.h"

namespace simpler::percounter {

struct CalendarCompletionPlan {
    struct TaskCounter {
        uint32_t slot{UINT32_MAX};
        uint32_t target{0};
        uint32_t defer_bit{0};
    };
    std::vector<TaskCounter> tasks;
    uint32_t slot_count{0};
};

// Eligible earlier chain tips in descending task order. The reservation
// check consults these local ordinals only when a chain may saturate.
struct CalendarChainLinks {
    struct Step {
        uint32_t task;
        uint32_t demand;
        size_t begin, end;
    };
    std::vector<Step> steps;
    std::vector<uint32_t> tips;
};

namespace range_calendar_detail {

class CompletionChains {
public:
    bool build(
        const CalendarPhase &phase, const std::vector<bool> &skip_counter, CalendarCompletionPlan &plan,
        std::vector<CalendarChain> &summary, std::vector<CalendarChainMember> &members, CalendarChainLinks *links
    ) {
        if (phase.tasks.empty() || phase.task_ids.size() != phase.tasks.size() ||
            phase.fanins.size() != phase.tasks.size() ||
            (!skip_counter.empty() && skip_counter.size() != phase.tasks.size()))
            return false;
        plan.tasks.resize(phase.tasks.size());
        std::vector<uint32_t> slots(phase.tasks.size(), UINT32_MAX);
        std::vector<uint32_t> ordinals(links ? phase.tasks.size() : 0);
        uint32_t ordinal = 0;
        std::vector<uint32_t> visited(phase.tasks.size(), UINT32_MAX);
        for (uint32_t task = 0; task < phase.tasks.size(); ++task) {
            const auto &shape = phase.tasks[task];
            if (shape.block_num <= 0 || shape.subtask_count <= 0) return false;
            for (int32_t pred : phase.fanins[task])
                if (pred < 0 || static_cast<uint32_t>(pred) >= task) return false;
            if (!skip_counter.empty() && skip_counter[task]) continue;
            const uint64_t credits = uint64_t{static_cast<uint32_t>(shape.block_num)} * shape.subtask_count;
            const bool deferred = shape.active_mask != 0 && shape.may_defer;
            if (!credits || credits > CALENDAR_COUNT_MASK) return false;
            const auto first = links ? links->tips.size() : 0;
            const uint32_t slot = find_ancestor(phase, slots, visited, task, credits, deferred, links, ordinals);
            if (links) {
                ordinals[task] = ordinal++;
                links->steps.push_back(
                    {phase.task_ids[task], static_cast<uint32_t>(credits) | (uint32_t{deferred} << 24), first,
                     links->tips.size()}
                );
            }
            const uint32_t local = slot == UINT32_MAX ? static_cast<uint32_t>(chains_.size()) : slot;
            if (slot == UINT32_MAX) chains_.emplace_back();
            auto &chain = chains_[local];
            chain.tip = task;
            ++chain.members;
            chain.target += static_cast<uint32_t>(credits);
            const uint32_t bit = deferred ? uint32_t{1} << (24 + chain.deferred_count++) : 0;
            plan.tasks[task] = {local, chain.target, bit};
            slots[task] = local;
        }
        plan.slot_count = static_cast<uint32_t>(chains_.size());
        // A standalone calendar binds its counters once and never relocates chains.
        if (!links) return true;
        const size_t first = members.size();
        uint32_t end = 0;
        for (auto &chain : chains_) {
            end += chain.members;
            chain.members = end - chain.members;
            summary.push_back({chain.target | (chain.deferred_count << 24), end});
        }
        members.resize(first + end);
        for (uint32_t t = 0; t < plan.tasks.size(); ++t) {
            const auto &counter = plan.tasks[t];
            if (counter.slot == UINT32_MAX) continue;
            members[first + chains_[counter.slot].members++] = {phase.task_ids[t], counter.target, counter.defer_bit};
        }
        return true;
    }

private:
    struct Chain {
        uint32_t tip{UINT32_MAX};
        uint32_t members{};
        uint32_t target{0};
        uint32_t deferred_count{0};
    };

    bool fits(uint32_t slot, uint64_t credits, bool deferred) const {
        const auto &chain = chains_[slot];
        return credits <= CALENDAR_COUNT_MASK - chain.target && (!deferred || chain.deferred_count < 8);
    }

    uint32_t find_ancestor(
        const CalendarPhase &phase, const std::vector<uint32_t> &slots, std::vector<uint32_t> &visited, uint32_t task,
        uint64_t credits, bool deferred, CalendarChainLinks *links, const std::vector<uint32_t> &ordinals
    ) const {
        CalendarPlanningObserver::record(&CalendarPlanningStats::ancestor);
        // Each chain advances only along dependency edges. Reject unrelated
        // tips even if the current calendar happens to execute them in order.
        std::priority_queue<uint32_t> pending;
        const auto enqueue = [&](uint32_t predecessor) {
            if (visited[predecessor] == task) return;
            visited[predecessor] = task;
            pending.push(predecessor);
        };
        for (int32_t predecessor : phase.fanins[task])
            enqueue(static_cast<uint32_t>(predecessor));
        uint32_t selected = UINT32_MAX;
        size_t edge_budget = 256;
        while (!pending.empty()) {
            const uint32_t ancestor = pending.top();
            pending.pop();
            const uint32_t slot = slots[ancestor];
            if (slot != UINT32_MAX) {
                if (links) links->tips.push_back(ordinals[ancestor]);
                if (selected == UINT32_MAX && chains_[slot].tip == ancestor && fits(slot, credits, deferred)) {
                    if (!links) return slot;
                    selected = slot;
                }
            }
            const auto &row = phase.fanins[ancestor];
            if (row.size() > edge_budget) continue;
            edge_budget -= row.size();
            for (int32_t predecessor : row)
                enqueue(static_cast<uint32_t>(predecessor));
        }
        return selected;
    }

    std::vector<Chain> chains_;
};

}  // namespace range_calendar_detail
}  // namespace simpler::percounter
