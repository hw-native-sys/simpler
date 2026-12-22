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
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "common/unified_log.h"
#include "region_plan.h"

namespace simpler::percounter {

inline std::atomic<uint64_t> &phase_planning_call_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

struct CachedPhaseTemplate;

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
    // False for skeleton phases whose `tasks` and `fanins` are populated lazily on cache miss.
    bool materialized{true};
    std::shared_ptr<const CachedPhaseTemplate> prepared;
    size_t execution_rows{0};
    size_t skeleton_task_count{0};
    std::vector<uint32_t> task_ids;
    std::vector<TaskInput> tasks;
    // Each TaskInput points into its row. Moving the phase transfers ownership
    // without relocating these buffers.
    std::vector<std::vector<int32_t>> fanins;
    simpler::hbg::CalendarContract contract;

    size_t task_count() const { return materialized ? tasks.size() : skeleton_task_count; }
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
            (task.resource_count && (task.inline_completed || task.graph_invocation >= 0)))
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

template <bool Materialize>
inline bool build_graph_phase_impl(const HostGraphTemplate &body, CalendarPhase *phase, size_t *execution_rows_out) {
    const size_t count = body.tasks.size();
    if (count == 0 || count > INT32_MAX || body.fanin_indices.size() > INT32_MAX ||
        body.fanin_offsets.size() != count + 1 || body.fanin_offsets.front() != 0 ||
        body.fanin_offsets.back() != static_cast<int32_t>(body.fanin_indices.size()))
        return false;

    if constexpr (Materialize) {
        phase->task_ids.clear();
        phase->tasks.clear();
        phase->fanins.clear();
        phase->task_ids.reserve(count);
        phase->tasks.reserve(count);
        phase->fanins.reserve(count);
    }

    size_t execution_rows = 0;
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

        execution_rows += static_cast<size_t>(src.block_num) * subtasks;
        has_active_kernel |= src.active_mask != 0;
        has_control_task |= src.active_mask == 0 && src.block_num == 1 && !src.has_predicate && !src.sync_start;
        if constexpr (Materialize) {
            phase->task_ids.push_back(static_cast<uint32_t>(id));
            phase->tasks.push_back(make_graph_body_task_input(src, core_type, placement, subtasks));
            phase->fanins.emplace_back(body.fanin_indices.begin() + begin, body.fanin_indices.begin() + end);
        }
    }

    if constexpr (Materialize) {
        bind_fanins(*phase);
        if (has_active_kernel && has_control_task) {
            std::vector<std::vector<int32_t>> folded_fanins;
            std::vector<int64_t> folded;
            if (!percounter_fold_dependency_tasks(phase->tasks, folded_fanins, folded)) return false;
            // Each folded dependency-only task previously contributed one AIV completion row.
            phase->execution_rows -= folded.size();
            if (!folded.empty()) phase->fanins.swap(folded_fanins);
        }
        phase->skeleton_task_count = phase->tasks.size();
        phase->materialized = true;
        if (execution_rows_out != nullptr) *execution_rows_out = phase->execution_rows;
    } else {
        if (has_active_kernel && has_control_task) {
            struct BodyFoldScratch {
                std::vector<TaskInput> tasks;
                std::vector<int32_t> fanin_storage;
                std::vector<int64_t> folded;
            };
            static BoundedScratchPool<BodyFoldScratch> body_fold_pool;
            BoundedScratchLease<BodyFoldScratch> lease(body_fold_pool);
            auto &s = *lease.item;
            s.tasks.resize(count);
            for (size_t id = 0; id < count; ++id) {
                const auto &src = body.tasks[id];
                uint8_t core_type = 1;
                TaskPlacement placement = TaskPlacement::UNSUPPORTED;
                int32_t subtasks = 0;
                validate_graph_body_task(src, &core_type, &placement, &subtasks);
                auto task = make_graph_body_task_input(src, core_type, placement, subtasks);
                const int32_t begin = body.fanin_offsets[id];
                const int32_t end = body.fanin_offsets[id + 1];
                task.fanin_count = end - begin;
                task.fanin_ids = task.fanin_count > 0 ? body.fanin_indices.data() + begin : nullptr;
                s.tasks[id] = task;
            }
            if (!percounter_fold_dependency_tasks_flat(s.tasks, s.fanin_storage, s.folded)) return false;
            execution_rows -= s.folded.size();
        }
        *execution_rows_out = execution_rows;
    }
    return true;
}

inline bool populate_graph_phase(const HostGraphTemplate &body, CalendarPhase &phase) {
    phase_planning_call_counter().fetch_add(1, std::memory_order_relaxed);
    return build_graph_phase_impl<true>(body, &phase, nullptr);
}

inline bool validate_graph_body_skeleton(const HostGraphTemplate &body, size_t *execution_rows_out) {
    return build_graph_phase_impl<false>(body, nullptr, execution_rows_out);
}

inline bool build_graph_phase(const HostGraphTemplate &body, int32_t invocation, std::vector<CalendarPhase> &phases) {
    CalendarPhase phase{};
    phase.invocation = invocation;
    phase.phase_exit_sync = true;
    if (!populate_graph_phase(body, phase)) return false;
    phases.push_back(std::move(phase));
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
        if (task.resource_count < 0 || !task.resource_ids) return false;
        auto &deps = phase.contract.resources.emplace_back();
        deps.task = recipient;
        deps.predecessors.reserve(task.resource_count);
        for (int32_t e = 0; e < task.resource_count; ++e) {
            const int32_t source = task.resource_ids[e];
            const int32_t local = local_ids ? local_ids[source] : source;
            if (local < 0) {
                LOG_ERROR("A5 calendar: resource predecessor %d outside phase of local task %d", source, recipient);
                return false;
            }
            deps.predecessors.push_back(local);
        }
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
        if (!append_ordinary_contract(phase, task, recipient, local_ids.data())) return false;
        local_ids[id] = recipient;
        phase.tasks.push_back(task);
    }
    for (uint32_t id : phase.task_ids)
        local_ids[id] = -1;
    bind_fanins(phase);
    phase.skeleton_task_count = phase.tasks.size();
    phase.materialized = true;
    return bind_calendar_contract(phase.tasks, phase.contract);
}

inline bool
materialize_calendar_phase(CalendarPhase &phase, const std::vector<TaskInput> &outer, const GraphPlanInput &graph) {
    if (phase.materialized) return true;
    phase.contract.resources.clear();
    if (phase.invocation >= 0) {
        if (graph.invocations == nullptr || graph.templates == nullptr ||
            static_cast<size_t>(phase.invocation) >= graph.invocation_count)
            return false;
        const auto &invocation = graph.invocations[phase.invocation];
        if (invocation.template_index >= graph.template_count) return false;
        return populate_graph_phase(graph.templates[invocation.template_index], phase);
    }
    phase.tasks.clear();
    phase.fanins.clear();
    if (phase.task_ids.size() == outer.size()) {
        bool identity = true;
        for (size_t id = 0; id < outer.size(); ++id) {
            if (phase.task_ids[id] != static_cast<uint32_t>(id)) {
                identity = false;
                break;
            }
        }
        if (identity) {
            phase.tasks = outer;
            phase.fanins.resize(outer.size());
            for (size_t id = 0; id < outer.size(); ++id) {
                const auto &task = outer[id];
                if (!append_ordinary_contract(phase, task, static_cast<int32_t>(id), nullptr)) return false;
                if (task.fanin_count > 0) {
                    phase.fanins[id].assign(task.fanin_ids, task.fanin_ids + task.fanin_count);
                }
            }
            bind_fanins(phase);
            if (!bind_calendar_contract(phase.tasks, phase.contract)) return false;
            phase.skeleton_task_count = phase.tasks.size();
            phase.materialized = true;
            return true;
        }
    }
    static BoundedScratchPool<std::vector<int32_t>> local_ids_pool;
    BoundedScratchLease<std::vector<int32_t>> lease(local_ids_pool);
    auto &local_ids = *lease.item;
    if (local_ids.size() < outer.size()) {
        local_ids.assign(outer.size(), -1);
    }
    // Restores every written slot to -1 on early return or bad_alloc before returning to the pool.
    size_t written_count = 0;
    struct LocalIdsResetGuard {
        std::vector<int32_t> &ids;
        const std::vector<uint32_t> &task_ids;
        size_t &count;
        ~LocalIdsResetGuard() noexcept {
            for (size_t i = 0; i < count; ++i)
                ids[task_ids[i]] = -1;
        }
        LocalIdsResetGuard(const LocalIdsResetGuard &) = delete;
        LocalIdsResetGuard &operator=(const LocalIdsResetGuard &) = delete;
    } reset_guard{local_ids, phase.task_ids, written_count};

    phase.tasks.reserve(phase.task_ids.size());
    phase.fanins.reserve(phase.task_ids.size());
    for (size_t i = 0; i < phase.task_ids.size(); ++i) {
        const uint32_t id = phase.task_ids[i];
        if (id >= outer.size()) return false;
        const auto &task = outer[id];
        auto &row = phase.fanins.emplace_back();
        filter_local_fanins(task, local_ids, row);
        const auto recipient = static_cast<int32_t>(phase.tasks.size());
        if (!append_ordinary_contract(phase, task, recipient, local_ids.data())) return false;
        local_ids[id] = recipient;
        written_count = i + 1;
        phase.tasks.push_back(task);
    }
    bind_fanins(phase);
    if (!bind_calendar_contract(phase.tasks, phase.contract)) return false;
    phase.skeleton_task_count = phase.tasks.size();
    phase.materialized = true;
    return true;
}

// An outer plan owns ordinary phases and Graph slots. Each Graph body
// belongs to its own cache bucket and is populated only on a bucket miss.
enum class PhaseScope { Skeleton, Outer, Full };

template <PhaseScope Scope>
inline bool plan_calendar_phases_impl(
    const std::vector<TaskInput> &outer, const GraphPlanInput &graph, std::vector<CalendarPhase> *out
) {
    constexpr bool Materialize = Scope != PhaseScope::Skeleton;
    phase_planning_call_counter().fetch_add(1, std::memory_order_relaxed);
    if (out == nullptr || !valid_outer(outer, graph)) return false;

    if (graph.invocation_count == 0) {
        size_t active_count = 0;
        size_t execution_rows = 0;
        for (const auto &task : outer) {
            if (task.inline_completed) continue;
            ++active_count;
            execution_rows += static_cast<size_t>(task.block_num) * task.subtask_count;
        }
        if (active_count == 0) {
            out->clear();
            return true;
        }
        out->resize(1);
        auto &phase = out->front();
        phase.invocation = -1;
        phase.allow_cross_group_handoffs = true;
        phase.phase_exit_sync = false;
        phase.materialized = false;
        phase.prepared.reset();
        phase.contract.resources.clear();
        phase.execution_rows = execution_rows;
        phase.skeleton_task_count = active_count;
        phase.tasks.clear();
        phase.fanins.clear();
        phase.task_ids.clear();
        phase.task_ids.reserve(active_count);
        if (active_count == outer.size()) {
            phase.task_ids.resize(active_count);
            for (size_t id = 0; id < active_count; ++id)
                phase.task_ids[id] = static_cast<uint32_t>(id);
        } else {
            for (size_t id = 0; id < outer.size(); ++id) {
                if (!outer[id].inline_completed) phase.task_ids.push_back(static_cast<uint32_t>(id));
            }
        }
        if constexpr (Materialize) return materialize_calendar_phase(phase, outer, graph);
        return true;
    }

    struct PhasePlanScratch {
        std::vector<uint8_t> scheduled;
        std::vector<uint32_t> ancestors;
        std::vector<uint8_t> template_checked;
        std::vector<size_t> template_rows;
    };
    static BoundedScratchPool<PhasePlanScratch> phase_plan_pool;
    BoundedScratchLease<PhasePlanScratch> lease(phase_plan_pool);
    auto &s = *lease.item;

    if constexpr (Scope != PhaseScope::Outer) {
        // Validate every referenced Graph template before mutating *out.
        s.template_checked.assign(graph.template_count, 0);
        s.template_rows.assign(graph.template_count, 0);
        for (const auto &shell : outer) {
            if (shell.graph_invocation < 0) continue;
            const uint32_t tmpl_idx = graph.invocations[shell.graph_invocation].template_index;
            if (!s.template_checked[tmpl_idx]) {
                if (!validate_graph_body_skeleton(graph.templates[tmpl_idx], &s.template_rows[tmpl_idx])) return false;
                s.template_checked[tmpl_idx] = 1;
            }
        }
    }
    s.scheduled.resize(outer.size());
    for (size_t id = 0; id < outer.size(); ++id)
        s.scheduled[id] = static_cast<uint8_t>(outer[id].inline_completed);

    size_t phase_cursor = 0;
    const auto next_phase = [&]() -> CalendarPhase & {
        if (phase_cursor < out->size()) return (*out)[phase_cursor++];
        ++phase_cursor;
        return out->emplace_back();
    };
    const auto emit_ordinary = [&](const std::vector<uint32_t> &ids, bool phase_exit_sync) -> bool {
        if (ids.empty()) return true;
        auto &phase = next_phase();
        phase.invocation = -1;
        phase.allow_cross_group_handoffs = true;
        phase.phase_exit_sync = phase_exit_sync;
        phase.materialized = false;
        phase.prepared.reset();
        phase.contract.resources.clear();
        phase.tasks.clear();
        phase.fanins.clear();
        phase.task_ids.assign(ids.begin(), ids.end());
        phase.skeleton_task_count = ids.size();
        if constexpr (Materialize) {
            return materialize_calendar_phase(phase, outer, graph);
        }
        size_t rows = 0;
        for (uint32_t id : ids) {
            const auto &task = outer[id];
            if (!task.inline_completed) rows += static_cast<size_t>(task.block_num) * task.subtask_count;
        }
        phase.execution_rows = rows;
        return true;
    };

    // The outer table is topological. By the time we visit a Graph shell,
    // any other Graph in its predecessor closure has already been emitted.
    size_t anchor_cursor = 0;
    for (const auto &shell : outer) {
        if (shell.graph_invocation < 0) continue;

        s.ancestors.clear();
        const auto collect_producers = [&](const TaskInput &task) {
            for (int32_t e = 0; e < task.fanin_count; ++e) {
                const auto dep = static_cast<uint32_t>(task.fanin_ids[e]);
                if (!s.scheduled[dep]) {
                    s.scheduled[dep] = 1;
                    s.ancestors.push_back(dep);
                }
            }
        };
        // A phase anchor has dependencies outside the local DAG. Preserve its
        // submitted position relative to every Graph even on the cold plan.
        const size_t shell_id = static_cast<size_t>(graph.invocations[shell.graph_invocation].shell_task_id);
        for (; anchor_cursor < shell_id; ++anchor_cursor) {
            if (outer[anchor_cursor].phase_anchor && !s.scheduled[anchor_cursor]) {
                s.scheduled[anchor_cursor] = 1;
                s.ancestors.push_back(static_cast<uint32_t>(anchor_cursor));
            }
        }
        collect_producers(shell);
        for (size_t i = 0; i < s.ancestors.size(); ++i)
            collect_producers(outer[s.ancestors[i]]);
        std::sort(s.ancestors.begin(), s.ancestors.end());
        if (!emit_ordinary(s.ancestors, true)) return false;

        const auto &invocation = graph.invocations[shell.graph_invocation];
        auto &gphase = next_phase();
        gphase.invocation = shell.graph_invocation;
        gphase.allow_cross_group_handoffs = true;
        gphase.phase_exit_sync = true;
        gphase.materialized = false;
        gphase.prepared.reset();
        gphase.contract.resources.clear();
        gphase.execution_rows = 0;
        gphase.skeleton_task_count = 0;
        gphase.task_ids.clear();
        gphase.tasks.clear();
        gphase.fanins.clear();
        if constexpr (Scope == PhaseScope::Full) {
            if (!populate_graph_phase(graph.templates[invocation.template_index], gphase)) return false;
        } else if constexpr (Scope == PhaseScope::Skeleton) {
            gphase.skeleton_task_count = graph.templates[invocation.template_index].tasks.size();
            gphase.execution_rows = s.template_rows[invocation.template_index];
        }
        s.scheduled[static_cast<size_t>(invocation.shell_task_id)] = 1;
    }

    s.ancestors.clear();
    for (uint32_t id = 0; id < outer.size(); ++id) {
        if (!s.scheduled[id]) s.ancestors.push_back(id);
    }
    if (!emit_ordinary(s.ancestors, true)) return false;
    out->resize(phase_cursor);
    return true;
}

}  // namespace calendar_phase_detail

// Only a Graph's ordinary ancestors must run before that Graph. Keep
// independent ordinary work available for later range and tail placement.
inline bool plan_calendar_phases(
    const std::vector<TaskInput> &outer, const GraphPlanInput &graph, std::vector<CalendarPhase> *out
) {
    using namespace calendar_phase_detail;
    return plan_calendar_phases_impl<PhaseScope::Full>(outer, graph, out);
}

inline bool plan_outer_calendar_phases(
    const std::vector<TaskInput> &outer, const GraphPlanInput &graph, std::vector<CalendarPhase> *out
) {
    using namespace calendar_phase_detail;
    return plan_calendar_phases_impl<PhaseScope::Outer>(outer, graph, out);
}

// Validate the outer DAG and every referenced Graph body, populating only the
// phase skeleton (`invocation`, `phase_exit_sync`, `execution_rows`, `skeleton_task_count`,
// and ordinary `task_ids`). `tasks` and `fanins` remain empty until `materialize_calendar_phase`.
inline bool plan_calendar_phases_skeleton(
    const std::vector<TaskInput> &outer, const GraphPlanInput &graph, std::vector<CalendarPhase> *out
) {
    using namespace calendar_phase_detail;
    return plan_calendar_phases_impl<PhaseScope::Skeleton>(outer, graph, out);
}

}  // namespace simpler::percounter
