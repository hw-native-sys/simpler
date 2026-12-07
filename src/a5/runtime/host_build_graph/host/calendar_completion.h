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
#include <numeric>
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

namespace range_calendar_detail {

inline int32_t task_invocation(uint32_t local, const CalendarPhase &phase) {
    return phase.unified_graph ? phase.task_invocations[local] : phase.invocation;
}

inline uint32_t physical_task(uint32_t local, const CalendarPhase &phase, const std::vector<uint32_t> &body_base) {
    const int32_t invocation = task_invocation(local, phase);
    return phase.task_ids[local] + (invocation < 0 ? 0 : body_base[invocation]);
}

class CompletionChains {
public:
    explicit CompletionChains(CalendarCompletionPlan &plan) :
        plan_(plan) {}

    bool append_phase(
        const CalendarPhase &phase, const std::vector<uint32_t> &body_base, uint32_t shell, uint64_t sink_credits,
        const std::vector<bool> &fused_producers, uint32_t single_sink, const GraphPlanInput &graphs
    ) {
        if (phase.tasks.empty() || phase.task_ids.size() != phase.tasks.size() ||
            phase.fanins.size() != phase.tasks.size() ||
            (!fused_producers.empty() && fused_producers.size() != phase.tasks.size()))
            return false;
        available_.resize(chains_.size());
        std::iota(available_.begin(), available_.end(), uint32_t{0});
        if (shell != UINT32_MAX && single_sink == UINT32_MAX &&
            !append(shell, UINT32_MAX, sink_credits, false, UINT32_MAX))
            return false;

        std::vector<uint32_t> slots(phase.tasks.size(), UINT32_MAX);
        std::vector<uint32_t> visited(phase.tasks.size(), UINT32_MAX);
        for (uint32_t task = 0; task < phase.tasks.size(); ++task) {
            const auto &shape = phase.tasks[task];
            if (shape.block_num <= 0 || shape.subtask_count <= 0) return false;
            for (int32_t pred : phase.fanins[task])
                if (pred < 0 || static_cast<uint32_t>(pred) >= task) return false;
            if (!fused_producers.empty() && fused_producers[task]) continue;
            const uint64_t credits = uint64_t{static_cast<uint32_t>(shape.block_num)} * shape.subtask_count;
            const bool deferred = shape.active_mask != 0 && shape.may_defer;
            const uint32_t slot = find_ancestor(phase, slots, visited, task, credits, deferred);
            const uint32_t global = physical_task(task, phase, body_base);
            if (!append(global, task, credits, deferred, slot)) return false;
            slots[task] = plan_.tasks[global].slot;
        }
        if (single_sink != UINT32_MAX && !alias_shell(phase, body_base, shell, single_sink)) return false;
        if (phase.unified_graph) {
            for (size_t k = 0; k < graphs.invocation_count; ++k) {
                const auto &invocation = graphs.invocations[k];
                const auto graph_shell = static_cast<uint32_t>(invocation.shell_task_id);
                const uint32_t sink = phase.graph_sole_sinks[k];
                if (sink != UINT32_MAX && (fused_producers.empty() || !fused_producers[sink])) {
                    if (!alias_shell(phase, body_base, graph_shell, sink)) return false;
                } else if (!append(
                               graph_shell, UINT32_MAX, graphs.templates[invocation.template_index].sink_subtask_total,
                               false, UINT32_MAX
                           )) {
                    return false;
                }
            }
        }
        plan_.slot_count = static_cast<uint32_t>(chains_.size());
        return true;
    }

private:
    bool
    alias_shell(const CalendarPhase &phase, const std::vector<uint32_t> &body_base, uint32_t shell, uint32_t sink) {
        if (sink >= phase.tasks.size() || shell >= plan_.tasks.size() || plan_.tasks[shell].slot != UINT32_MAX)
            return false;
        const auto &counter = plan_.tasks[physical_task(sink, phase, body_base)];
        if (counter.slot == UINT32_MAX) return false;
        // The shell observes settled credits. The body owns deferred registrations.
        plan_.tasks[shell] = {counter.slot, counter.target, 0};
        return true;
    }

    struct Chain {
        uint32_t tip{UINT32_MAX};
        uint32_t target{0};
        uint32_t deferred_count{0};
    };

    bool fits(uint32_t slot, uint64_t credits, bool deferred) const {
        const auto &chain = chains_[slot];
        return credits <= CALENDAR_COUNT_MASK - chain.target && (!deferred || chain.deferred_count < 8);
    }

    uint32_t find_ancestor(
        const CalendarPhase &phase, const std::vector<uint32_t> &slots, std::vector<uint32_t> &visited, uint32_t task,
        uint64_t credits, bool deferred
    ) const {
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
        size_t edge_budget = 256;
        while (!pending.empty()) {
            const uint32_t ancestor = pending.top();
            pending.pop();
            const uint32_t slot = slots[ancestor];
            if (slot != UINT32_MAX && chains_[slot].tip == ancestor && fits(slot, credits, deferred)) return slot;
            const auto &row = phase.fanins[ancestor];
            if (row.size() > edge_budget) continue;
            edge_budget -= row.size();
            for (int32_t predecessor : row)
                enqueue(static_cast<uint32_t>(predecessor));
        }
        return UINT32_MAX;
    }

    bool append(uint32_t global, uint32_t task, uint64_t credits, bool deferred, uint32_t slot) {
        if (global >= plan_.tasks.size() || plan_.tasks[global].slot != UINT32_MAX || credits == 0 ||
            credits > CALENDAR_COUNT_MASK)
            return false;
        if (slot == UINT32_MAX) {
            // A following phase waits for every completion in the previous
            // phase. Reuse a slot without resetting its count or sticky bits.
            const auto available = std::find_if(available_.begin(), available_.end(), [&](uint32_t candidate) {
                return fits(candidate, credits, deferred);
            });
            if (available != available_.end()) {
                slot = *available;
                *available = available_.back();
                available_.pop_back();
            } else {
                slot = static_cast<uint32_t>(chains_.size());
                chains_.emplace_back();
            }
        }
        auto &chain = chains_[slot];
        chain.tip = task;
        chain.target += static_cast<uint32_t>(credits);
        const uint32_t bit = deferred ? uint32_t{1} << (24 + chain.deferred_count++) : 0;
        plan_.tasks[global] = CalendarCompletionPlan::TaskCounter{slot, chain.target, bit};
        return true;
    }

    CalendarCompletionPlan &plan_;
    std::vector<Chain> chains_;
    std::vector<uint32_t> available_;
};

}  // namespace range_calendar_detail
}  // namespace simpler::percounter
