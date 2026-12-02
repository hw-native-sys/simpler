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

#include <map>

#include "region_plan.h"

namespace simpler::percounter {

struct PartialJoinStats {
    size_t groups{};
    size_t removed_refs{};
    size_t single_block_members{};
    size_t removed_terminal_refs{};
    size_t mapped_sync{};
    size_t mapped_chains{};
    size_t mapped_chain_tasks{};
};

struct PartialJoinGroup {
    size_t consumer;
    int representative_edge;
    std::vector<size_t> members;
};

// Group members have one common observer: an ordinary consumer or the terminal
// entry frontier. Its representative carries the sum of their completion credits.
inline std::vector<PartialJoinGroup>
plan_partial_joins(const std::vector<TaskInput> &tasks, const PercounterLayout &layout, void *host, uint64_t device) {
    std::vector<PartialJoinGroup> groups;
    if (layout.graph_invocation_count) return groups;
    const size_t n = tasks.size();
    auto *rows = region_at<PercounterFanin>(host, layout.fanin_offset);
    auto *refs = region_at<uint64_t>(host, layout.fanin_addr_offset);
    auto *control = region_at<PercounterControl>(host, layout.control_offset);
    auto &terminal = control->terminal;
    std::vector<bool> terminal_step(n), boundary(n);
    for (uint32_t i = 0; i < terminal.step_count; ++i)
        terminal_step[terminal.steps[i]] = true;
    const auto unseen = n + 1, shared = n + 2;
    std::vector<size_t> owner(n, unseen);
    const auto *sinks = region_at<uint64_t>(host, layout.sinks_offset);
    for (uint64_t i = 0; i < control->sink_count; ++i)
        owner[sinks[i]] = shared;
    // Row n is the single entry frontier of the proven terminal schedule. Inside the
    // suffix, lanes wait directly on the preceding step and never probe its CSR row.
    const auto count = [&](size_t c) {
        if (c == n) return static_cast<int>(terminal.prerequisite_count);
        return terminal_step[c] ? 0 : rows[c].count;
    };
    const auto producer = [&](size_t c, int i) -> size_t {
        if (c == n) return terminal.prerequisites[i];
        const auto ref = refs[rows[c].begin + i];
        return table_fanin_producer_id(ref, device, layout);
    };
    for (size_t c = 0; c <= n; ++c) {
        if (c < n)
            boundary[c] =
                terminal_step[c] || tasks[c].inline_completed || tasks[c].published_off_lane || tasks[c].has_predicate;
        for (int i = 0; i < count(c); ++i) {
            auto &consumer = owner[producer(c, i)];
            if (consumer != c) consumer = consumer == unseen ? c : shared;
        }
    }
    std::vector<size_t> members;
    for (size_t c = 0; c <= n; ++c) {
        const int width = count(c);
        if ((c < n && boundary[c]) || width < 2) continue;
        members.clear();
        uint64_t total = 0;
        int last = -1;
        for (int i = 0; i < width; ++i) {
            const auto p = producer(c, i);
            if (boundary[p] || owner[p] != c) continue;
            last = i;
            if (std::find(members.begin(), members.end(), p) != members.end()) continue;
            members.push_back(p);
            total += uint64_t(tasks[p].block_num) * tasks[p].subtask_count;
        }
        if (members.size() < 2 || total > UINT32_MAX) continue;
        groups.push_back({c, last, std::move(members)});
    }
    return groups;
}

inline PartialJoinStats bind_partial_joins(
    const std::vector<TaskInput> &tasks, const PercounterLayout &layout, void *host, uint64_t device,
    const std::vector<PartialJoinGroup> &groups, const std::vector<uint64_t> &lease, size_t next_slot
) {
    PartialJoinStats stats;
    if (groups.empty() || next_slot >= lease.size()) return stats;
    const size_t n = tasks.size();
    auto *rows = region_at<PercounterFanin>(host, layout.fanin_offset);
    auto *refs = region_at<uint64_t>(host, layout.fanin_addr_offset);
    auto *counters = region_at<PercounterCounter>(host, layout.counters_offset);
    auto &terminal = region_at<PercounterControl>(host, layout.control_offset)->terminal;
    std::vector<bool> joined(n);
    bool moved_chain_writer = false;
    const auto credits = [&](size_t p) {
        return uint64_t(tasks[p].block_num) * tasks[p].subtask_count;
    };
    for (const auto &group : groups) {
        if (next_slot == lease.size()) break;
        const uint64_t slot = lease[next_slot++];
        const auto &members = group.members;
        const size_t c = group.consumer;
        const int last = group.representative_edge;
        const int width = c == n ? static_cast<int>(terminal.prerequisite_count) : rows[c].count;
        uint32_t threshold = 0;
        for (auto p : members) {
            joined[p] = true;
            moved_chain_writer |= counters[p].completion_notify_address != 0;
            stats.single_block_members += tasks[p].block_num == 1;
            counters[p].completion_notify_address = slot;
            threshold += static_cast<uint32_t>(credits(p));
            counters[p].completion_notify_target = threshold;
        }
        // The first member resets the slot through the original head rule. The last
        // distinct member carries the full threshold even if the CSR has duplicate edges.
        const auto representative = device + layout.counters_offset + members.back() * sizeof(PercounterCounter);
        int kept = 0;
        for (int i = 0; i < width; ++i) {
            const size_t p =
                c == n ? terminal.prerequisites[i] : table_fanin_producer_id(refs[rows[c].begin + i], device, layout);
            if (i != last && joined[p]) continue;
            if (c == n) {
                terminal.prerequisites[kept++] = i == last ? members.back() : terminal.prerequisites[i];
            } else {
                auto *edges = refs + rows[c].begin;
                edges[kept++] = i == last ? representative | PERCOUNTER_COMPLETION_NOTIFY : edges[i];
            }
        }
        ++stats.groups;
        if (c == n) {
            stats.removed_terminal_refs = width - kept;
            terminal.prerequisite_count = kept;
        } else {
            stats.removed_refs += width - kept;
            rows[c].count = kept;
        }
    }
    if (moved_chain_writer) {
        std::map<uint64_t, uint32_t> thresholds;
        for (size_t p = 0; p < n; ++p) {
            auto &counter = counters[p];
            if (joined[p] || !counter.completion_notify_address) continue;
            auto &target = thresholds[counter.completion_notify_address];
            target += static_cast<uint32_t>(credits(p));
            counter.completion_notify_target = target;
        }
    }
    return stats;
}

// Only chains with a writer outside the planned joins need their own slot.
// If a join cannot be mapped, its members use a surviving chain or their GM counters.
inline void remove_vacated_chains(
    SchedulerCompletionCounterPlan &plan, const std::vector<PartialJoinGroup> &groups,
    const std::vector<TaskInput> &tasks
) {
    if (groups.empty() || plan.chains.empty()) return;
    std::vector<uint32_t> moved(plan.chains.size());
    for (const auto &group : groups) {
        for (auto id : group.members) {
            const auto chain = plan.task_chains[id];
            if (chain != UINT32_MAX) moved[chain] += uint32_t(tasks[id].block_num) * tasks[id].subtask_count;
        }
    }
    std::vector<uint32_t> remap(plan.chains.size(), UINT32_MAX);
    uint32_t retained = 0;
    for (size_t chain = 0; chain < plan.chains.size(); ++chain) {
        if (moved[chain] == plan.chains[chain].limit) continue;
        remap[chain] = retained;
        plan.chains[retained++] = plan.chains[chain];
    }
    if (retained == plan.chains.size()) return;
    plan.chains.resize(retained);
    for (size_t id = 0; id < plan.task_chains.size(); ++id) {
        auto &chain = plan.task_chains[id];
        if (chain == UINT32_MAX) continue;
        chain = remap[chain];
        if (chain == UINT32_MAX) plan.thresholds[id] = 0;
    }
}

template <typename Acquire>
inline PartialJoinStats bind_planned_notifications(
    const std::vector<TaskInput> &tasks, const PercounterLayout &layout, void *host, uint64_t device,
    SchedulerCompletionCounterPlan &completion_plan, Acquire acquire
) {
    const auto groups = plan_partial_joins(tasks, layout, host, device);
    remove_vacated_chains(completion_plan, groups, tasks);
    const size_t join_begin = layout.sync_cohort_count + completion_plan.chains.size();
    const size_t requested = join_begin + groups.size();
    if (requested == 0) return {};
    auto lease = acquire(requested);
    if (!groups.empty()) {
        lease.erase(
            std::remove_if(
                lease.begin(), lease.end(),
                [](uint64_t address) {
                    return !a5_cnt_notify_increment_address(address);
                }
            ),
            lease.end()
        );
    }
    bind_table_notifications(layout, host, device, completion_plan, lease);
    auto stats = bind_partial_joins(tasks, layout, host, device, groups, lease, join_begin);
    const auto mapped = [&](size_t i) {
        return i < lease.size() && a5_cnt_notify_increment_address(lease[i]);
    };
    for (size_t i = 0; i < layout.sync_cohort_count; ++i)
        stats.mapped_sync += mapped(i);
    for (size_t i = layout.sync_cohort_count; i < join_begin; ++i)
        stats.mapped_chains += mapped(i);
    for (auto chain : completion_plan.task_chains)
        stats.mapped_chain_tasks += chain != UINT32_MAX && mapped(layout.sync_cohort_count + chain);
    return stats;
}

}  // namespace simpler::percounter
