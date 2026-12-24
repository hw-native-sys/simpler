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
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "common/unified_log.h"
#include "region_plan.h"

namespace simpler::percounter {

struct CalendarPhase {
    CalendarPhase() = default;
    CalendarPhase(const CalendarPhase &) = delete;
    CalendarPhase &operator=(const CalendarPhase &) = delete;
    CalendarPhase(CalendarPhase &&) noexcept = default;
    CalendarPhase &operator=(CalendarPhase &&) noexcept = default;

    // Ordinary phases carry outer task IDs; Graph phases carry body task IDs.
    int32_t invocation{-1};
    bool allow_cross_group_handoffs{true};
    // Every phase in a calendar containing a Graph ends at a rendezvous,
    // including ordinary work on either side of the invocation.
    bool phase_exit_sync{false};
    size_t execution_rows{0};
    std::vector<uint32_t> task_ids;
    std::vector<TaskInput> tasks;
    // Each TaskInput points into its row. Moving the phase transfers ownership
    // without relocating these buffers.
    std::vector<std::vector<int32_t>> fanins;
    simpler::hbg::CalendarContract contract;
};

// Outer endpoints include Graph shells. Phase-local endpoints are kernels.
inline bool bind_calendar_contract(std::vector<TaskInput> &tasks, const simpler::hbg::CalendarContract &contract) {
    const auto active = [&](int32_t id) {
        return id >= 0 && static_cast<size_t>(id) < tasks.size() && !tasks[id].inline_completed;
    };
    for (const auto &row : contract.resources) {
        if (!active(row.task) || row.predecessors.empty() || row.predecessors.size() > INT32_MAX) return false;
        for (const int32_t producer : row.predecessors) {
            if (!active(producer) || producer >= row.task) return false;
            tasks[producer].protects_resources = true;
        }
        tasks[row.task].resource_count = static_cast<int32_t>(row.predecessors.size());
        tasks[row.task].resource_ids = row.predecessors.data();
    }
    return true;
}

namespace calendar_phase_detail {

inline void bind_fanins(CalendarPhase &phase) {
    phase.execution_rows = 0;
    for (size_t id = 0; id < phase.tasks.size(); ++id) {
        const auto &row = phase.fanins[id];
        auto &task = phase.tasks[id];
        task.fanin_count = static_cast<int32_t>(row.size());
        task.fanin_ids = row.empty() ? nullptr : row.data();
        if (!task.inline_completed) phase.execution_rows += static_cast<size_t>(task.block_num) * task.subtask_count;
    }
}

inline bool valid_outer(const std::vector<TaskInput> &outer, const GraphPlanInput &graph) {
    if (outer.size() > INT32_MAX || graph.invocation_count > outer.size() ||
        (graph.invocation_count != 0 && (graph.invocations == nullptr || graph.templates == nullptr)))
        return false;
    for (size_t k = 0; k < graph.invocation_count; ++k) {
        const auto &invocation = graph.invocations[k];
        if (invocation.template_index >= graph.template_count || invocation.shell_task_id < 0 ||
            static_cast<uint64_t>(invocation.shell_task_id) >= outer.size() ||
            outer[invocation.shell_task_id].graph_invocation != static_cast<int32_t>(k))
            return false;
    }
    for (size_t id = 0; id < outer.size(); ++id) {
        const auto &task = outer[id];
        if (task.fanin_count < 0 || (task.fanin_count != 0 && task.fanin_ids == nullptr) || task.graph_invocation < -1)
            return false;
        if (task.resource_count < 0 || (task.resource_count && (!task.resource_ids || task.inline_completed)))
            return false;
        for (int32_t i = 0; i < task.resource_count; ++i) {
            const int32_t dep = task.resource_ids[i];
            if (dep < 0 || static_cast<size_t>(dep) >= id || outer[dep].inline_completed) return false;
        }
        if (task.graph_invocation >= 0) {
            if (task.inline_completed || task.sync_start || task.has_predicate ||
                static_cast<size_t>(task.graph_invocation) >= graph.invocation_count ||
                graph.invocations[task.graph_invocation].shell_task_id != static_cast<int64_t>(id))
                return false;
        }
        for (int32_t e = 0; e < task.fanin_count; ++e) {
            const int32_t producer = task.fanin_ids[e];
            if (producer < 0 || static_cast<size_t>(producer) >= id) return false;
        }
    }
    return true;
}

inline bool validate_graph_body_task(
    const HostBodyTask &src, uint8_t *core_type_out, TaskPlacement *placement_out, int32_t *subtasks_out
) {
    const uint32_t mask = src.active_mask;
    const uint32_t blocks = src.block_num;
    const bool sync = src.sync_start;
    uint8_t core_type = 1;
    const auto placement =
        mask == 0 ? TaskPlacement::AIV : task_placement_from_active_mask(static_cast<uint8_t>(mask), &core_type);
    const int32_t subtasks = mask == 0 ? 1 : __builtin_popcount(mask);
    if (mask > 7 || placement == TaskPlacement::UNSUPPORTED || blocks == 0 || blocks > PERCOUNTER_ORDER_BLOCK_MASK ||
        src.subtask_total != blocks * subtasks || (mask == 0 && blocks != 1) || (sync && (mask == 0 || blocks < 2)))
        return false;
    *core_type_out = core_type;
    *placement_out = placement;
    *subtasks_out = subtasks;
    return true;
}

inline TaskInput
make_graph_body_task_input(const HostBodyTask &src, uint8_t core_type, TaskPlacement placement, int32_t subtasks) {
    TaskInput task{};
    task.core_type_index = core_type;
    task.is_mix = placement == TaskPlacement::MIX;
    task.block_num = static_cast<int32_t>(src.block_num);
    task.subtask_count = subtasks;
    task.sync_start = src.sync_start;
    task.has_predicate = src.has_predicate;
    task.may_defer = src.may_defer;
    task.phase_anchor = src.phase_anchor;
    task.barrier_resources_available = true;
    task.active_mask = src.active_mask;
    task.timing_slot = src.timing_slot;
    return task;
}

inline bool populate_graph_phase(const HostGraphTemplate &body, CalendarPhase &phase) {
    const size_t count = body.tasks.size();
    if (count == 0 || count > INT32_MAX || body.fanin_indices.size() > INT32_MAX ||
        body.fanin_offsets.size() != count + 1 || body.fanin_offsets.front() != 0 ||
        body.fanin_offsets.back() != static_cast<int32_t>(body.fanin_indices.size()))
        return false;

    phase.task_ids.clear();
    phase.tasks.clear();
    phase.fanins.clear();
    phase.task_ids.reserve(count);
    phase.tasks.reserve(count);
    phase.fanins.reserve(count);

    bool has_active_kernel = false;
    bool has_control_task = false;
    for (size_t id = 0; id < count; ++id) {
        const int32_t begin = body.fanin_offsets[id];
        const int32_t end = body.fanin_offsets[id + 1];
        if (begin > end || end > body.fanin_offsets.back()) return false;
        for (int32_t e = begin; e < end; ++e) {
            if (body.fanin_indices[e] < 0 || static_cast<size_t>(body.fanin_indices[e]) >= id) return false;
        }

        const auto &src = body.tasks[id];
        uint8_t core_type = 1;
        TaskPlacement placement = TaskPlacement::UNSUPPORTED;
        int32_t subtasks = 0;
        if (!validate_graph_body_task(src, &core_type, &placement, &subtasks)) return false;

        has_active_kernel |= src.active_mask != 0;
        has_control_task |= src.active_mask == 0 && src.block_num == 1 && !src.has_predicate && !src.sync_start;
        phase.task_ids.push_back(static_cast<uint32_t>(id));
        phase.tasks.push_back(make_graph_body_task_input(src, core_type, placement, subtasks));
        phase.fanins.emplace_back(body.fanin_indices.begin() + begin, body.fanin_indices.begin() + end);
    }

    bind_fanins(phase);
    if (has_active_kernel && has_control_task) {
        std::vector<std::vector<int32_t>> folded_fanins;
        std::vector<int64_t> folded;
        if (!percounter_fold_dependency_tasks(phase.tasks, folded_fanins, folded)) return false;
        // Each folded dependency-only task previously contributed one AIV completion row.
        phase.execution_rows -= folded.size();
        if (!folded.empty()) phase.fanins.swap(folded_fanins);
    }
    phase.contract = body.contract;
    return bind_calendar_contract(phase.tasks, phase.contract);
}

inline void
filter_local_fanins(const TaskInput &task, const std::vector<int32_t> &local_ids, std::vector<int32_t> &row) {
    if (task.fanin_count == 0) return;
    constexpr int32_t kStackCap = 128;
    if (task.fanin_count <= kStackCap) {
        int32_t buf[kStackCap];
        int32_t kept = 0;
        for (int32_t e = 0; e < task.fanin_count; ++e) {
            const int32_t local = local_ids[task.fanin_ids[e]];
            if (local >= 0) buf[kept++] = local;
        }
        if (kept > 0) row.assign(buf, buf + kept);
        return;
    }
    row.reserve(static_cast<size_t>(task.fanin_count));
    for (int32_t e = 0; e < task.fanin_count; ++e) {
        const int32_t local = local_ids[task.fanin_ids[e]];
        if (local >= 0) row.push_back(local);
    }
}

// The ancestor closure and placement check order every external predecessor
// before this phase. SyncAll satisfies it. Rebind only local edges below.
inline bool append_ordinary_contract(CalendarPhase &phase, int32_t recipient, const int32_t *local_ids) {
    auto &task = phase.tasks[recipient];
    task.protects_resources = false;
    if (task.resource_count) {
        if (task.resource_count < 0 || !task.resource_ids) return false;
        std::vector<int32_t> predecessors;
        for (int32_t e = 0; e < task.resource_count; ++e) {
            const int32_t source = task.resource_ids[e];
            const int32_t local = local_ids ? local_ids[source] : source;
            if (local < 0) continue;
            if (predecessors.empty()) predecessors.reserve(task.resource_count - e);
            predecessors.push_back(local);
        }
        if (!predecessors.empty()) phase.contract.resources.push_back({recipient, std::move(predecessors)});
        task.resource_count = 0;
        task.resource_ids = nullptr;
    }
    return true;
}

inline bool append_ordinary_phase(
    const std::vector<TaskInput> &outer, std::vector<uint32_t> ids, std::vector<int32_t> &local_ids,
    std::vector<CalendarPhase> &phases, bool phase_exit_sync
) {
    if (ids.empty()) return true;
    auto &phase = phases.emplace_back();
    phase.phase_exit_sync = phase_exit_sync;
    phase.task_ids = std::move(ids);
    phase.tasks.reserve(phase.task_ids.size());
    phase.fanins.reserve(phase.task_ids.size());
    for (uint32_t id : phase.task_ids) {
        const auto &task = outer[id];
        auto &row = phase.fanins.emplace_back();
        filter_local_fanins(task, local_ids, row);
        const auto recipient = static_cast<int32_t>(phase.tasks.size());
        phase.tasks.push_back(task);
        if (!append_ordinary_contract(phase, recipient, local_ids.data())) return false;
        local_ids[id] = recipient;
    }
    for (uint32_t id : phase.task_ids)
        local_ids[id] = -1;
    bind_fanins(phase);
    return bind_calendar_contract(phase.tasks, phase.contract);
}

}  // namespace calendar_phase_detail

// Follow completion and resource dependencies before emitting a Graph.
// Independent ordinary tasks remain available for later placement.
inline bool plan_calendar_phases(
    const std::vector<TaskInput> &outer, const GraphPlanInput &graph, std::vector<CalendarPhase> *out
) {
    CalendarPlanningObserver::record(&CalendarPlanningStats::partition);
    using namespace calendar_phase_detail;
    if (out == nullptr || !valid_outer(outer, graph)) return false;
    out->clear();
    std::vector<int32_t> local_ids(outer.size(), -1);
    std::vector<uint8_t> scheduled(outer.size());
    std::vector<uint32_t> ancestors;
    for (size_t id = 0; id < outer.size(); ++id)
        scheduled[id] = static_cast<uint8_t>(outer[id].inline_completed);

    // The outer table is topological. By the time we visit a Graph shell,
    // any other Graph in its predecessor closure has already been emitted.
    size_t anchor_cursor = 0;
    for (const auto &shell : outer) {
        if (shell.graph_invocation < 0) continue;

        ancestors.clear();
        const auto collect_producers = [&](const TaskInput &task) {
            const auto collect = [&](uint32_t dep) {
                if (!scheduled[dep]) {
                    scheduled[dep] = 1;
                    ancestors.push_back(dep);
                }
            };
            for (int32_t e = 0; e < task.fanin_count; ++e)
                collect(task.fanin_ids[e]);
            for (int32_t e = 0; e < task.resource_count; ++e)
                collect(task.resource_ids[e]);
        };
        // A phase anchor has dependencies outside the local DAG. Preserve its
        // submitted position relative to every Graph even on the cold plan.
        const size_t shell_id = static_cast<size_t>(graph.invocations[shell.graph_invocation].shell_task_id);
        for (; anchor_cursor < shell_id; ++anchor_cursor) {
            if (outer[anchor_cursor].phase_anchor && !scheduled[anchor_cursor]) {
                scheduled[anchor_cursor] = 1;
                ancestors.push_back(static_cast<uint32_t>(anchor_cursor));
            }
        }
        collect_producers(shell);
        for (size_t i = 0; i < ancestors.size(); ++i)
            collect_producers(outer[ancestors[i]]);
        std::sort(ancestors.begin(), ancestors.end());
        if (!append_ordinary_phase(outer, std::move(ancestors), local_ids, *out, true)) return false;
        auto &slot = out->emplace_back();
        slot.invocation = shell.graph_invocation;
        slot.phase_exit_sync = true;
        scheduled[shell_id] = 1;
    }

    ancestors.clear();
    for (uint32_t id = 0; id < outer.size(); ++id) {
        if (!scheduled[id]) ancestors.push_back(id);
    }
    return append_ordinary_phase(outer, std::move(ancestors), local_ids, *out, graph.invocation_count != 0);
}

}  // namespace simpler::percounter
