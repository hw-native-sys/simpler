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
#include <unordered_map>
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
    std::vector<uint32_t> task_ids;
    std::vector<TaskInput> tasks;
    // Each TaskInput points into its row. Moving the phase transfers ownership
    // without relocating these buffers.
    std::vector<std::vector<int32_t>> fanins;
    bool unified_graph{false};
    std::vector<int32_t> task_invocations;
    std::vector<int32_t> task_shells;
    std::vector<uint8_t> task_is_sink;
    std::vector<uint32_t> graph_sole_sinks;
    std::vector<uint8_t> graph_needs_shell_completion;
    std::vector<uint32_t> graph_body_sizes;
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
        task.active_mask = mask;
        task.timing_slot = src.timing_slot;
        phase.task_ids.push_back(static_cast<uint32_t>(id));
        phase.tasks.push_back(task);
        phase.fanins.emplace_back(body.fanin_indices.begin() + begin, body.fanin_indices.begin() + end);
    }
    bind_fanins(phase);
    return true;
}

inline void append_ordinary_phase(
    const std::vector<TaskInput> &outer, std::vector<uint32_t> ids, std::vector<int32_t> &local_ids,
    std::vector<CalendarPhase> &phases
) {
    if (ids.empty()) return;
    auto &phase = phases.emplace_back();
    phase.task_ids = std::move(ids);
    phase.tasks.reserve(phase.task_ids.size());
    phase.fanins.reserve(phase.task_ids.size());
    for (uint32_t id : phase.task_ids) {
        const auto &task = outer[id];
        auto &row = phase.fanins.emplace_back();
        for (int32_t e = 0; e < task.fanin_count; ++e) {
            const int32_t local = local_ids[task.fanin_ids[e]];
            if (local >= 0) row.push_back(local);
        }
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

    std::vector<CalendarPhase> phases;
    std::vector<int32_t> local_ids(outer.size(), -1);
    std::vector<bool> scheduled(outer.size(), false);
    for (size_t id = 0; id < outer.size(); ++id)
        scheduled[id] = outer[id].inline_completed;

    // The outer table is topological. By the time we visit a Graph shell,
    // any other Graph in its predecessor closure has already been emitted.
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
        collect_producers(shell);
        for (size_t i = 0; i < ancestors.size(); ++i)
            collect_producers(outer[ancestors[i]]);
        std::sort(ancestors.begin(), ancestors.end());
        append_ordinary_phase(outer, std::move(ancestors), local_ids, phases);

        const auto &invocation = graph.invocations[shell.graph_invocation];
        if (!build_graph_phase(graph.templates[invocation.template_index], shell.graph_invocation, phases))
            return false;
        scheduled[invocation.shell_task_id] = true;
    }

    std::vector<uint32_t> tail;
    for (uint32_t id = 0; id < outer.size(); ++id) {
        if (!scheduled[id]) tail.push_back(id);
    }
    append_ordinary_phase(outer, std::move(tail), local_ids, phases);
    *out = std::move(phases);
    return true;
}

inline constexpr size_t kMaxUnifiedBoundaryEdges = 65536;

inline bool plan_unified_calendar_phase(
    const std::vector<TaskInput> &outer, const GraphPlanInput &graph, CalendarPhase *out,
    size_t max_boundary_edges = kMaxUnifiedBoundaryEdges
) {
    using namespace calendar_phase_detail;
    if (out == nullptr || !valid_outer(outer, graph)) return false;

    CalendarPhase phase;
    phase.unified_graph = true;
    phase.graph_sole_sinks.resize(graph.invocation_count, UINT32_MAX);
    phase.graph_needs_shell_completion.assign(graph.invocation_count, 0);
    phase.graph_body_sizes.assign(graph.invocation_count, 0);
    std::vector<uint8_t> outer_consumed(outer.size(), 0);
    for (const auto &outer_task : outer) {
        if (outer_task.inline_completed) continue;
        for (int32_t edge = 0; edge < outer_task.fanin_count; ++edge)
            outer_consumed[outer_task.fanin_ids[edge]] = 1;
    }
    std::vector<int32_t> outer_local_ids(outer.size(), -1);
    std::vector<std::vector<int32_t>> graph_sinks(graph.invocation_count);
    std::unordered_map<uint64_t, int32_t> last_heap_graph_by_base;
    size_t boundary_edges = 0;
    const auto normalize = [](std::vector<int32_t> &row) {
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
    };
    for (uint32_t id = 0; id < outer.size(); ++id) {
        const auto &task = outer[id];
        if (task.inline_completed) continue;

        std::vector<int32_t> incoming;
        bool had_graph_pred = false;
        for (int32_t edge = 0; edge < task.fanin_count; ++edge) {
            const int32_t pred = task.fanin_ids[edge];
            const int32_t graph_pred = outer[pred].graph_invocation;
            if (graph_pred >= 0) {
                had_graph_pred = true;
                const auto &sinks = graph_sinks[graph_pred];
                if (sinks.size() > max_boundary_edges || incoming.size() > max_boundary_edges - sinks.size())
                    return false;
                incoming.insert(incoming.end(), sinks.begin(), sinks.end());
            } else if (outer_local_ids[pred] >= 0) {
                if (incoming.size() >= max_boundary_edges) return false;
                incoming.push_back(outer_local_ids[pred]);
            }
        }

        const int32_t rank = task.graph_invocation;
        const auto base = static_cast<int32_t>(phase.tasks.size());
        if (rank < 0) {
            if (base == INT32_MAX) return false;
            normalize(incoming);
            if (had_graph_pred) {
                if (incoming.size() > max_boundary_edges - boundary_edges) return false;
                boundary_edges += incoming.size();
            }
            outer_local_ids[id] = base;
            phase.task_ids.push_back(id);
            phase.tasks.push_back(task);
            phase.fanins.push_back(std::move(incoming));
            phase.task_invocations.push_back(-1);
            phase.task_shells.push_back(-1);
            phase.task_is_sink.push_back(0);
            continue;
        }

        const auto &invocation = graph.invocations[rank];
        const auto &body = graph.templates[invocation.template_index];
        phase.graph_body_sizes[rank] = static_cast<uint32_t>(body.tasks.size());
        std::vector<CalendarPhase> body_phases;
        if (body.tasks.size() > static_cast<size_t>(INT32_MAX - base) || !build_graph_phase(body, rank, body_phases))
            return false;
        auto &lowered = body_phases.front();

        // A shared heap can be overwritten only after all previous sink work settles.
        if (invocation.packed_buffer_base != 0 && invocation.required_heap != 0) {
            auto [previous, inserted] = last_heap_graph_by_base.try_emplace(invocation.packed_buffer_base, rank);
            if (!inserted) {
                const auto &sinks = graph_sinks[previous->second];
                if (sinks.size() > max_boundary_edges || incoming.size() > max_boundary_edges - sinks.size())
                    return false;
                incoming.insert(incoming.end(), sinks.begin(), sinks.end());
                previous->second = rank;
            }
        }
        normalize(incoming);
        if (!incoming.empty()) {
            size_t entry_count = 0;
            for (const auto &fanins : lowered.fanins)
                entry_count += fanins.empty();
            if (entry_count != 0 && incoming.size() > (max_boundary_edges - boundary_edges) / entry_count) return false;
            boundary_edges += entry_count * incoming.size();
        }
        std::vector<bool> consumed(lowered.tasks.size(), false);
        for (int32_t pred : body.fanin_indices)
            consumed[pred] = true;

        const bool needs_shell = !outer_consumed[id];
        phase.graph_needs_shell_completion[rank] = needs_shell;
        auto &sinks = graph_sinks[rank];
        for (size_t local = 0; local < lowered.tasks.size(); ++local) {
            auto &fanins = lowered.fanins[local];
            if (fanins.empty()) {
                fanins = incoming;
            } else {
                for (int32_t &pred : fanins)
                    pred += base;
                normalize(fanins);
            }
            const bool sink = !consumed[local];
            if (sink != body.tasks[local].sink) return false;
            if (sink) sinks.push_back(base + static_cast<int32_t>(local));
            lowered.tasks[local].graph_sink = sink && needs_shell;
            phase.task_is_sink.push_back(sink);
        }
        if (sinks.size() == 1 && body.tasks[sinks.front() - base].subtask_total == body.sink_subtask_total)
            phase.graph_sole_sinks[rank] = sinks.front();

        phase.task_ids.insert(phase.task_ids.end(), lowered.task_ids.begin(), lowered.task_ids.end());
        phase.tasks.insert(phase.tasks.end(), lowered.tasks.begin(), lowered.tasks.end());
        for (auto &fanins : lowered.fanins)
            phase.fanins.push_back(std::move(fanins));
        phase.task_invocations.insert(phase.task_invocations.end(), lowered.tasks.size(), rank);
        phase.task_shells.insert(phase.task_shells.end(), lowered.tasks.size(), static_cast<int32_t>(id));
    }

    // Fold interior dependency-only (active_mask == 0) body tasks so they do not
    // materialize control rows or block plain-call calendar lowering.
    {
        const size_t count = phase.tasks.size();
        const auto is_foldable = [&](size_t idx) {
            const auto &t = phase.tasks[idx];
            return !t.inline_completed && !t.graph_sink && t.active_mask == 0 && t.block_num == 1 &&
                   t.subtask_count == 1 && !t.has_predicate && !t.sync_start && !t.is_mix;
        };
        bool any_foldable = false;
        for (size_t idx = 0; idx < count; ++idx) {
            if (is_foldable(idx)) {
                any_foldable = true;
                break;
            }
        }
        if (any_foldable) {
            constexpr size_t kMaxFoldedFanin = 256;
            std::vector<std::vector<uint32_t>> consumers(count);
            for (uint32_t idx = 0; idx < count; ++idx) {
                for (int32_t pred : phase.fanins[idx])
                    consumers[static_cast<size_t>(pred)].push_back(idx);
            }
            std::vector<uint8_t> removed(count, 0);
            bool any_removed = false;
            for (size_t u = 0; u < count; ++u) {
                if (!is_foldable(u)) continue;
                auto &u_consumers = consumers[u];
                std::sort(u_consumers.begin(), u_consumers.end());
                u_consumers.erase(std::unique(u_consumers.begin(), u_consumers.end()), u_consumers.end());
                const auto &u_fanins = phase.fanins[u];
                bool fits = true;
                std::vector<std::vector<int32_t>> merged(u_consumers.size());
                for (size_t ci = 0; ci < u_consumers.size(); ++ci) {
                    const uint32_t v = u_consumers[ci];
                    auto &row = merged[ci];
                    row.reserve(phase.fanins[v].size() + u_fanins.size());
                    for (int32_t pred : phase.fanins[v])
                        if (pred != static_cast<int32_t>(u)) row.push_back(pred);
                    row.insert(row.end(), u_fanins.begin(), u_fanins.end());
                    normalize(row);
                    if (row.size() > kMaxFoldedFanin) {
                        fits = false;
                        break;
                    }
                }
                if (!fits) continue;
                for (size_t ci = 0; ci < u_consumers.size(); ++ci) {
                    const uint32_t v = u_consumers[ci];
                    phase.fanins[v] = std::move(merged[ci]);
                    for (int32_t pred : u_fanins)
                        consumers[static_cast<size_t>(pred)].push_back(v);
                }
                phase.fanins[u].clear();
                removed[u] = 1;
                any_removed = true;
            }
            if (any_removed) {
                std::vector<int32_t> remap(count, -1);
                size_t kept = 0;
                for (size_t i = 0; i < count; ++i) {
                    if (removed[i]) continue;
                    remap[i] = static_cast<int32_t>(kept);
                    if (kept != i) {
                        phase.task_ids[kept] = phase.task_ids[i];
                        phase.tasks[kept] = phase.tasks[i];
                        phase.fanins[kept] = std::move(phase.fanins[i]);
                        phase.task_invocations[kept] = phase.task_invocations[i];
                        phase.task_shells[kept] = phase.task_shells[i];
                        phase.task_is_sink[kept] = phase.task_is_sink[i];
                    }
                    for (int32_t &pred : phase.fanins[kept])
                        pred = remap[static_cast<size_t>(pred)];
                    ++kept;
                }
                phase.task_ids.resize(kept);
                phase.tasks.resize(kept);
                phase.fanins.resize(kept);
                phase.task_invocations.resize(kept);
                phase.task_shells.resize(kept);
                phase.task_is_sink.resize(kept);
                for (uint32_t &sole : phase.graph_sole_sinks) {
                    if (sole != UINT32_MAX) {
                        const int32_t mapped = remap[sole];
                        sole = mapped >= 0 ? static_cast<uint32_t>(mapped) : UINT32_MAX;
                    }
                }
            }
        }
    }

    bind_fanins(phase);
    *out = std::move(phase);
    return true;
}

}  // namespace simpler::percounter
