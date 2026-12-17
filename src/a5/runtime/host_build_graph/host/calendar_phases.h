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
    std::vector<uint32_t> task_ids;
    std::vector<TaskInput> tasks;
    // Each TaskInput points into its row. Moving the phase transfers ownership
    // without relocating these buffers.
    std::vector<std::vector<int32_t>> fanins;
    // Flat CSR storage for the 0-graph steady-state fast path; avoids per-task
    // std::vector allocations on cache hits. Call materialize_fanins() before
    // any cold-path consumer that indexes `fanins[id]` directly.
    std::vector<int32_t> flat_fanin_storage;
    bool uses_flat_fanins{false};

    void materialize_fanins() {
        if (!uses_flat_fanins) return;
        fanins.resize(tasks.size());
        for (size_t id = 0; id < tasks.size(); ++id) {
            const auto &task = tasks[id];
            if (task.fanin_count > 0) {
                fanins[id].assign(task.fanin_ids, task.fanin_ids + task.fanin_count);
                tasks[id].fanin_ids = fanins[id].data();
            } else {
                fanins[id].clear();
                tasks[id].fanin_ids = nullptr;
            }
        }
        flat_fanin_storage.clear();
        uses_flat_fanins = false;
    }
};

namespace calendar_phase_detail {

inline void bind_fanins(CalendarPhase &phase) {
    for (size_t id = 0; id < phase.tasks.size(); ++id) {
        const auto &row = phase.fanins[id];
        phase.tasks[id].fanin_count = static_cast<int32_t>(row.size());
        phase.tasks[id].fanin_ids = row.empty() ? nullptr : row.data();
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

inline void append_ordinary_phase(
    const std::vector<TaskInput> &outer, std::vector<uint32_t> ids, std::vector<int32_t> &local_ids,
    std::vector<CalendarPhase> &phases, bool phase_exit_sync
) {
    if (ids.empty()) return;
    auto &phase = phases.emplace_back();
    phase.phase_exit_sync = phase_exit_sync;
    phase.task_ids = std::move(ids);
    phase.tasks.reserve(phase.task_ids.size());
    phase.fanins.reserve(phase.task_ids.size());
    for (uint32_t id : phase.task_ids) {
        const auto &task = outer[id];
        auto &row = phase.fanins.emplace_back();
        filter_local_fanins(task, local_ids, row);
        local_ids[id] = static_cast<int32_t>(phase.tasks.size());
        phase.tasks.push_back(task);
    }
    for (uint32_t id : phase.task_ids)
        local_ids[id] = -1;
    bind_fanins(phase);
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
                local_ids[id] = static_cast<int32_t>(phase.tasks.size());
                phase.task_ids.push_back(static_cast<uint32_t>(id));
                phase.tasks.push_back(task);
            }
        }
        bind_fanins(phase);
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
        append_ordinary_phase(outer, std::move(ancestors), local_ids, phases, true);

        const auto &invocation = graph.invocations[shell.graph_invocation];
        if (!build_graph_phase(graph.templates[invocation.template_index], shell.graph_invocation, phases))
            return false;
        scheduled[invocation.shell_task_id] = true;
    }

    std::vector<uint32_t> tail;
    for (uint32_t id = 0; id < outer.size(); ++id) {
        if (!scheduled[id]) tail.push_back(id);
    }
    append_ordinary_phase(outer, std::move(tail), local_ids, phases, graph.invocation_count != 0);
    *out = std::move(phases);
    return true;
}

// Steady-state fast path for 0-graph binds: keeps phase fanins in one flat CSR
// buffer (or borrows `outer`'s immutable fanin pointers when no tasks are
// inline-completed) so cache-hit binds perform zero per-task vector allocations.
inline bool plan_calendar_phases_flat(
    const std::vector<TaskInput> &outer, const GraphPlanInput &graph, std::vector<CalendarPhase> *out,
    bool prevalidated = false
) {
    using namespace calendar_phase_detail;
    if (graph.invocation_count != 0) return plan_calendar_phases(outer, graph, out);
    if (out == nullptr || (!prevalidated && !valid_outer(outer, graph))) return false;

    size_t active_count = 0;
    size_t total_edges = 0;
    for (const auto &task : outer) {
        if (!task.inline_completed) {
            ++active_count;
            total_edges += static_cast<size_t>(task.fanin_count);
        }
    }
    if (active_count == 0) {
        out->clear();
        return true;
    }
    std::vector<CalendarPhase> phases(1);
    auto &phase = phases.front();
    phase.phase_exit_sync = false;
    phase.uses_flat_fanins = true;
    if (active_count == outer.size()) {
        phase.task_ids.resize(active_count);
        for (size_t id = 0; id < active_count; ++id)
            phase.task_ids[id] = static_cast<uint32_t>(id);
        phase.tasks = outer;
    } else {
        std::vector<int32_t> local_ids(outer.size(), -1);
        phase.task_ids.reserve(active_count);
        phase.tasks.reserve(active_count);
        phase.flat_fanin_storage.reserve(total_edges);
        std::vector<uint32_t> edge_offsets;
        edge_offsets.reserve(active_count);
        for (size_t id = 0; id < outer.size(); ++id) {
            const auto &task = outer[id];
            if (task.inline_completed) continue;
            const uint32_t off = static_cast<uint32_t>(phase.flat_fanin_storage.size());
            edge_offsets.push_back(off);
            for (int32_t e = 0; e < task.fanin_count; ++e) {
                const int32_t local = local_ids[static_cast<size_t>(task.fanin_ids[e])];
                if (local >= 0) phase.flat_fanin_storage.push_back(local);
            }
            const int32_t kept = static_cast<int32_t>(phase.flat_fanin_storage.size() - off);
            local_ids[id] = static_cast<int32_t>(phase.tasks.size());
            phase.task_ids.push_back(static_cast<uint32_t>(id));
            TaskInput copy = task;
            copy.fanin_count = kept;
            copy.fanin_ids = nullptr;
            phase.tasks.push_back(copy);
        }
        const int32_t *base = phase.flat_fanin_storage.data();
        for (size_t i = 0; i < phase.tasks.size(); ++i) {
            if (phase.tasks[i].fanin_count > 0) phase.tasks[i].fanin_ids = base + edge_offsets[i];
        }
    }
    *out = std::move(phases);
    return true;
}

}  // namespace simpler::percounter
