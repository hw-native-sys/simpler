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
    // Count dispatch rows while binding the current tasks, before selecting a cached plan.
    size_t execution_rows{0};
    std::vector<uint32_t> task_ids;
    std::vector<TaskInput> tasks;
    // Each TaskInput points into its row. Moving the phase transfers ownership
    // without relocating these buffers.
    std::vector<std::vector<int32_t>> fanins;
    simpler::hbg::CalendarContract contract;
};

// Resource declarations refer to roots of the ordinary task table. Folding may
// change fanins, but must never turn an endpoint into an unobserved completion.
inline bool bind_calendar_contract(std::vector<TaskInput> &tasks, const simpler::hbg::CalendarContract &contract) {
    const auto ordinary = [&](int32_t id) {
        return id >= 0 && static_cast<size_t>(id) < tasks.size() && !tasks[id].inline_completed &&
               tasks[id].graph_invocation < 0;
    };
    for (const auto &row : contract.resources) {
        if (!ordinary(row.task) || row.predecessors.empty() || row.predecessors.size() > INT32_MAX) return false;
        for (const int32_t producer : row.predecessors) {
            if (!ordinary(producer) || producer >= row.task) return false;
            tasks[producer].protects_resources = true;
        }
        tasks[row.task].resource_count = static_cast<int32_t>(row.predecessors.size());
        tasks[row.task].resource_ids = row.predecessors.data();
    }
    for (const auto &row : contract.communication) {
        if (!ordinary(row.task) || row.ports.empty() || row.ports.size() > UINT32_MAX) return false;
        tasks[row.task].port_count = static_cast<uint32_t>(row.ports.size());
        tasks[row.task].ports = row.ports.data();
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
        if (task.resource_count < 0 || (task.resource_count && !task.resource_ids) ||
            (task.port_count && !task.ports) ||
            ((task.resource_count || task.port_count) && (task.inline_completed || task.graph_invocation >= 0)))
            return false;
        for (int32_t i = 0; i < task.resource_count; ++i) {
            const int32_t dep = task.resource_ids[i];
            if (dep < 0 || static_cast<size_t>(dep) >= id || outer[dep].inline_completed ||
                outer[dep].graph_invocation >= 0)
                return false;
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

inline bool build_graph_phase(const HostGraphTemplate &body, int32_t invocation, std::vector<CalendarPhase> &phases) {
    const size_t count = body.tasks.size();
    if (count == 0 || count > INT32_MAX || body.fanin_indices.size() > INT32_MAX ||
        body.fanin_offsets.size() != count + 1 || body.fanin_offsets.front() != 0 ||
        body.fanin_offsets.back() != static_cast<int32_t>(body.fanin_indices.size()))
        return false;

    auto &phase = phases.emplace_back();
    phase.invocation = invocation;
    phase.phase_exit_sync = true;
    phase.task_ids.reserve(count);
    phase.tasks.reserve(count);
    phase.fanins.reserve(count);
    for (size_t id = 0; id < count; ++id) {
        const int32_t begin = body.fanin_offsets[id];
        const int32_t end = body.fanin_offsets[id + 1];
        if (begin > end || end > body.fanin_offsets.back()) return false;
        for (int32_t e = begin; e < end; ++e) {
            if (body.fanin_indices[e] < 0 || static_cast<size_t>(body.fanin_indices[e]) >= id) return false;
        }

        const auto &src = body.tasks[id];
        const uint32_t mask = src.active_mask;
        const uint32_t blocks = src.block_num;
        const bool sync = src.sync_start;
        uint8_t core_type = 1;
        const auto placement =
            mask == 0 ? TaskPlacement::AIV : task_placement_from_active_mask(static_cast<uint8_t>(mask), &core_type);
        const int32_t subtasks = mask == 0 ? 1 : __builtin_popcount(mask);
        if (mask > 7 || placement == TaskPlacement::UNSUPPORTED || blocks == 0 ||
            blocks > PERCOUNTER_ORDER_BLOCK_MASK || src.subtask_total != blocks * subtasks ||
            (mask == 0 && blocks != 1) || (sync && (mask == 0 || blocks < 2)))
            return false;

        TaskInput task{};
        task.core_type_index = core_type;
        task.is_mix = placement == TaskPlacement::MIX;
        task.block_num = static_cast<int32_t>(blocks);
        task.subtask_count = subtasks;
        task.sync_start = sync;
        task.has_predicate = src.has_predicate;
        task.may_defer = src.may_defer;
        task.phase_anchor = src.phase_anchor;
        task.barrier_resources_available = true;
        task.active_mask = mask;
        task.timing_slot = src.timing_slot;
        phase.task_ids.push_back(static_cast<uint32_t>(id));
        phase.tasks.push_back(task);
        phase.fanins.emplace_back(body.fanin_indices.begin() + begin, body.fanin_indices.begin() + end);
    }
    bind_fanins(phase);
    if (std::any_of(phase.tasks.begin(), phase.tasks.end(), [](const TaskInput &task) {
            return task.active_mask != 0;
        })) {
        std::vector<std::vector<int32_t>> folded_fanins;
        std::vector<int64_t> folded;
        if (!percounter_fold_dependency_tasks(phase.tasks, folded_fanins, folded)) return false;
        // Each folded dependency-only task previously contributed one AIV completion row.
        phase.execution_rows -= folded.size();
        if (!folded.empty()) phase.fanins.swap(folded_fanins);
    }
    return true;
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

// A single all-active phase keeps the outer IDs. Folded and split phases
// translate both resource endpoints to the phase's local task table.
inline bool
append_ordinary_contract(CalendarPhase &phase, const TaskInput &task, int32_t recipient, const int32_t *local_ids) {
    if (task.resource_count) {
        auto &deps = phase.contract.resources.emplace_back();
        deps.task = recipient;
        for (int32_t e = 0; e < task.resource_count; ++e) {
            const int32_t source = task.resource_ids[e];
            const int32_t local = local_ids ? local_ids[source] : source;
            if (local < 0) return false;
            deps.predecessors.push_back(local);
        }
    }
    if (task.port_count)
        phase.contract.communication.push_back({recipient, {task.ports, task.ports + task.port_count}});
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
        if (!append_ordinary_contract(phase, task, recipient, local_ids.data())) return false;
        local_ids[id] = recipient;
        phase.tasks.push_back(task);
    }
    for (uint32_t id : phase.task_ids)
        local_ids[id] = -1;
    bind_fanins(phase);
    return bind_calendar_contract(phase.tasks, phase.contract);
}

}  // namespace calendar_phase_detail

// Only a Graph's ordinary ancestors must run before that Graph. Keep
// independent ordinary work available for later range and tail placement.
inline bool plan_calendar_phases(
    const std::vector<TaskInput> &outer, const GraphPlanInput &graph, std::vector<CalendarPhase> *out
) {
    using namespace calendar_phase_detail;
    if (out == nullptr || !valid_outer(outer, graph)) return false;

    if (graph.invocation_count == 0) {
        size_t active_count = 0;
        for (const auto &task : outer)
            active_count += !task.inline_completed ? 1U : 0U;
        if (active_count == 0) {
            out->clear();
            return true;
        }
        std::vector<CalendarPhase> phases(1);
        auto &phase = phases.front();
        phase.phase_exit_sync = false;
        if (active_count == outer.size()) {
            phase.task_ids.resize(active_count);
            phase.tasks = outer;
            phase.fanins.resize(active_count);
            for (size_t id = 0; id < active_count; ++id) {
                phase.task_ids[id] = static_cast<uint32_t>(id);
                const auto &task = outer[id];
                if (!append_ordinary_contract(phase, task, static_cast<int32_t>(id), nullptr)) return false;
                if (task.fanin_count > 0) {
                    phase.fanins[id].assign(task.fanin_ids, task.fanin_ids + task.fanin_count);
                }
            }
        } else {
            std::vector<int32_t> local_ids(outer.size(), -1);
            phase.task_ids.reserve(active_count);
            phase.tasks.reserve(active_count);
            phase.fanins.reserve(active_count);
            for (size_t id = 0; id < outer.size(); ++id) {
                const auto &task = outer[id];
                if (task.inline_completed) continue;
                auto &row = phase.fanins.emplace_back();
                filter_local_fanins(task, local_ids, row);
                const auto recipient = static_cast<int32_t>(phase.tasks.size());
                if (!append_ordinary_contract(phase, task, recipient, local_ids.data())) return false;
                local_ids[id] = recipient;
                phase.task_ids.push_back(static_cast<uint32_t>(id));
                phase.tasks.push_back(task);
            }
        }
        bind_fanins(phase);
        if (!bind_calendar_contract(phase.tasks, phase.contract)) return false;
        *out = std::move(phases);
        return true;
    }

    std::vector<CalendarPhase> phases;
    std::vector<int32_t> local_ids(outer.size(), -1);
    std::vector<bool> scheduled(outer.size(), false);
    for (size_t id = 0; id < outer.size(); ++id)
        scheduled[id] = outer[id].inline_completed;

    // The outer table is topological. By the time we visit a Graph shell,
    // any other Graph in its predecessor closure has already been emitted.
    size_t anchor_cursor = 0;
    for (const auto &shell : outer) {
        if (shell.graph_invocation < 0) continue;

        std::vector<uint32_t> ancestors;
        const auto collect_producers = [&](const TaskInput &task) {
            for (int32_t e = 0; e < task.fanin_count; ++e) {
                const auto dep = static_cast<uint32_t>(task.fanin_ids[e]);
                if (!scheduled[dep]) {
                    scheduled[dep] = true;
                    ancestors.push_back(dep);
                }
            }
        };
        // A phase anchor has dependencies outside the local DAG. Preserve its
        // submitted position relative to every Graph even on the cold plan.
        const size_t shell_id = graph.invocations[shell.graph_invocation].shell_task_id;
        for (; anchor_cursor < shell_id; ++anchor_cursor) {
            if (outer[anchor_cursor].phase_anchor && !scheduled[anchor_cursor]) {
                scheduled[anchor_cursor] = true;
                ancestors.push_back(static_cast<uint32_t>(anchor_cursor));
            }
        }
        collect_producers(shell);
        for (size_t i = 0; i < ancestors.size(); ++i)
            collect_producers(outer[ancestors[i]]);
        std::sort(ancestors.begin(), ancestors.end());
        if (!append_ordinary_phase(outer, std::move(ancestors), local_ids, phases, true)) return false;

        const auto &invocation = graph.invocations[shell.graph_invocation];
        if (!build_graph_phase(graph.templates[invocation.template_index], shell.graph_invocation, phases))
            return false;
        scheduled[invocation.shell_task_id] = true;
    }

    std::vector<uint32_t> tail;
    for (uint32_t id = 0; id < outer.size(); ++id) {
        if (!scheduled[id]) tail.push_back(id);
    }
    if (!append_ordinary_phase(outer, std::move(tail), local_ids, phases, graph.invocation_count != 0)) return false;
    *out = std::move(phases);
    return true;
}

}  // namespace simpler::percounter
