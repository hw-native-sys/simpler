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
/** Read each Graph body shape and its dependency DAG from the recorded Graph. */

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "graph_execution.h"
#include "graph_image_view.h"
#include "region_plan.h"
#include "scheduler/argument_metadata.h"
#include "scheduler/argument_replicas.h"
#include "scheduler/scheduler_graph.h"
#include "scheduler/wire_types.h"

namespace simpler::percounter {

/** One body task, as read from its GraphSubTask. */
struct BodyTaskShape {
    uint8_t active_mask;
    bool sync_start;
    bool has_predicate;
    int32_t block_num;
    int32_t total_required_subtasks;
    std::array<int32_t, PLATFORM_CORES_PER_BLOCKDIM> kernel_ids{};
    int32_t timing_slot{TASK_TIMING_SLOT_NONE};
    CalendarArgumentPrefetch prefetch{};
    bool may_defer{false};
    bool phase_anchor{false};
};

enum class TemplateStatus : uint8_t {
    OK,
    MALFORMED,    // the image cannot be decoded or bound
    UNSUPPORTED,  // a body task percounter does not run; the bind fails
};

/** Why a template was not built, and on which body task (-1 when on none). */
struct TemplateResult {
    TemplateStatus status{TemplateStatus::OK};
    const char *reason{""};
    int32_t body_index{-1};
};

// A hit needs the current task dimensions and argument sizes. Its
// dependency protocol has already been encoded in the selected Graph plan.
template <typename ReadShape>
inline TemplateResult
build_graph_tasks(int32_t task_count, uint64_t worker_count, HostGraphTemplate *out, ReadShape read) {
    const auto fail = [](TemplateStatus status, const char *reason, int32_t index) {
        return TemplateResult{status, reason, index};
    };
    if (!out || task_count <= 0) return fail(TemplateStatus::MALFORMED, "empty or null body", -1);
    if (worker_count == 0 || worker_count % PLATFORM_CORES_PER_BLOCKDIM != 0)
        return fail(TemplateStatus::MALFORMED, "invalid worker topology", -1);

    HostGraphTemplate next{};
    next.tasks.resize(task_count);
    for (int32_t i = 0; i < task_count; ++i) {
        BodyTaskShape shape{};
        const auto result = read(i, shape);
        if (result.status != TemplateStatus::OK) return result;
        // A dependency-only task publishes one completion credit on an AIV lane.
        const bool dummy = shape.active_mask == 0;
        uint8_t core_type = 1;
        const TaskPlacement placement =
            dummy ? TaskPlacement::AIV : task_placement_from_active_mask(shape.active_mask, &core_type);
        if (placement == TaskPlacement::UNSUPPORTED)
            return fail(TemplateStatus::UNSUPPORTED, "an unsupported body role mask", i);
        if (shape.sync_start &&
            (dummy || shape.block_num < 2 || static_cast<uint32_t>(shape.block_num) > PERCOUNTER_ORDER_BLOCK_MASK))
            return fail(TemplateStatus::MALFORMED, "a sync-start body task with an impossible block count", i);
        // A cohort wider than the lanes that can serve it never fills: each of
        // them takes a block and waits for one nobody is left to take. The
        // entry gate requires every block. Body and top-level tasks use the same
        // worker-demand check and topology bound.
        SchedulerMinimumWorkerDemand demand{};
        if (shape.sync_start && !scheduler_worker_demand_checked(
                                    lane_mask_from_active_mask(shape.active_mask),
                                    static_cast<uint32_t>(shape.block_num), true, worker_count, &demand
                                ))
            return fail(TemplateStatus::UNSUPPORTED, "a sync-start body task wider than the worker pool", i);
        const int32_t subtasks = dummy ? 1 : __builtin_popcount(shape.active_mask);
        if (dummy ? (shape.block_num != 1 || shape.total_required_subtasks != 0 || shape.has_predicate) :
                    (shape.block_num < 1 || shape.block_num > UINT16_MAX / subtasks ||
                     shape.total_required_subtasks != shape.block_num * subtasks))
            return fail(TemplateStatus::MALFORMED, "inconsistent block and subtask counts", i);
        HostBodyTask &task = next.tasks[static_cast<size_t>(i)];
        task.subtask_total = static_cast<uint32_t>(shape.block_num * subtasks);
        task.active_mask = shape.active_mask;
        task.block_num = static_cast<uint32_t>(shape.block_num);
        task.sync_start = shape.sync_start;
        task.has_predicate = shape.has_predicate;
        task.may_defer = shape.may_defer;
        task.phase_anchor = shape.phase_anchor;
        task.kernel_ids = shape.kernel_ids;
        if (!dummy) next.entry_count += subtasks;
        task.prefetch = shape.prefetch;
        if (!dummy && task.prefetch.argument_bytes) {
            const auto tensors = task.prefetch.tensor_bytes / sizeof(simpler::hbg::Tensor);
            if (tensors > MAX_TENSOR_ARGS) return fail(TemplateStatus::MALFORMED, "too many tensor arguments", i);
            const auto bytes = calendar_argument_copy_region_bytes(task.prefetch);
            if (bytes > UINT64_MAX - next.argument_bytes)
                return fail(TemplateStatus::MALFORMED, "argument copy size overflow", i);
            next.argument_bytes += bytes;
        }
        if (!dummy) task.timing_slot = shape.timing_slot;
        if (!dummy && task.may_defer) next.defer_rows += task.subtask_total;
        next.executable_blocks += task.block_num;
        next.execution_rows += task.subtask_total;
        next.mix_task_count += placement == TaskPlacement::MIX;
    }
    *out = std::move(next);
    return TemplateResult{};
}

// Only a planner or the structural diagnostic checker needs the CSR rows.
inline TemplateResult validate_graph_fanins(HostGraphTemplate &body) {
    const auto &rows = body.fanin_offsets;
    const auto &edges = body.fanin_indices;
    if (rows.size() != body.tasks.size() + 1 || rows.front() != 0 || static_cast<size_t>(rows.back()) != edges.size())
        return {TemplateStatus::MALFORMED, "fanin rows do not cover the edges", -1};
    for (int32_t i = 0; i < static_cast<int32_t>(body.tasks.size()); ++i) {
        body.tasks[i].sink = true;
        const int32_t end = rows[i + 1];
        if (end < rows[i] || static_cast<size_t>(end) > edges.size())
            return {TemplateStatus::MALFORMED, "fanin row out of order", i};
        for (int32_t e = rows[i]; e < end; ++e) {
            const int32_t producer = edges[e];
            if (producer < 0 || producer >= i)
                return {TemplateStatus::MALFORMED, "a fanin edge does not point backwards", i};
            body.tasks[producer].sink = false;
        }
    }
    return {};
}

inline TemplateResult build_graph_template(
    const BodyTaskShape *shapes, int32_t task_count, const int32_t *fanin_offsets, const int32_t *fanin_indices,
    int32_t edge_count, uint64_t worker_count, HostGraphTemplate *out
) {
    if (!out || !shapes || !fanin_offsets || edge_count < 0 || (edge_count && !fanin_indices))
        return {TemplateStatus::MALFORMED, "empty or null body", -1};
    HostGraphTemplate body;
    const auto tasks = build_graph_tasks(task_count, worker_count, &body, [&](int32_t i, BodyTaskShape &shape) {
        shape = shapes[i];
        return TemplateResult{};
    });
    if (tasks.status != TemplateStatus::OK) return tasks;
    body.fanin_offsets.assign(fanin_offsets, fanin_offsets + task_count + 1);
    if (edge_count) body.fanin_indices.assign(fanin_indices, fanin_indices + edge_count);
    const auto result = validate_graph_fanins(body);
    if (result.status == TemplateStatus::OK) *out = std::move(body);
    return result;
}

// Validate the entire array against both the Graph and the enclosing section.
// The section can be unaligned. Copy each record into a local before using it.
inline const std::byte *graph_subtask_bytes(const GraphImageView &view, const GraphImageValue &object) {
    const auto &graph = object.graph;
    if (graph.task_count <= 0 || graph.task_count > SUB_TASK_MAX_NUM) return nullptr;
    static_assert(SUB_TASK_MAX_NUM <= UINT32_MAX / sizeof(GraphSubTask));
    const uint32_t bytes = graph.task_count * sizeof(GraphSubTask);
    uint32_t offset = 0;
    if (!object.absolute(view, graph.off_sub_tasks, bytes, &offset)) return nullptr;
    return view.section + offset;
}

inline TemplateResult read_graph_tasks(
    const GraphImageView &view, const GraphImageValue &object, uint64_t worker_count, HostGraphTemplate *out
) {
    const Graph &recorded_graph = object.graph;
    GraphExecutionStorageLayout layout{};
    if (!graph_kernel_execution_layout(recorded_graph, &layout))
        return TemplateResult{TemplateStatus::MALFORMED, "the Graph's counts are out of range", -1};

    if (recorded_graph.tensor_arg_count > 0) {
        const auto bytes = static_cast<uint64_t>(recorded_graph.tensor_arg_count) * sizeof(simpler::hbg::TensorData);
        uint32_t absolute = 0;
        if (bytes > UINT32_MAX ||
            !object.absolute(view, recorded_graph.off_tensors, static_cast<uint32_t>(bytes), &absolute))
            return TemplateResult{TemplateStatus::MALFORMED, "the body tensor array is out of range", -1};
    }
    const auto *subtasks = graph_subtask_bytes(view, object);
    if (!subtasks) return TemplateResult{TemplateStatus::MALFORMED, "the body task array is out of range", -1};
    KernelArgumentPool arguments{static_cast<uint64_t>(recorded_graph.kernel_argument_words)};
    const auto read = [&](int32_t i, BodyTaskShape &shape) {
        GraphSubTask source{};
        std::memcpy(&source, subtasks + i * sizeof(source), sizeof(source));
        const TaskAttrs attrs(source.task_attrs);
        shape = BodyTaskShape{source.active_mask.raw(), attrs.requires_sync_start(),    attrs.has_predicate(),
                              source.logical_block_num, source.total_required_subtasks, {},
                              attrs.timing_slot()};
        shape.may_defer = source.may_defer != 0;
        shape.phase_anchor = source.phase_anchor != 0;
        if (source.tensor_count < 0 || source.tensor_count > MAX_TENSOR_ARGS || source.scalar_count < 0 ||
            source.scalar_count > MAX_SCALAR_ARGS || source.tensor_offset < 0 ||
            source.tensor_offset > recorded_graph.tensor_arg_count ||
            source.tensor_count > recorded_graph.tensor_arg_count - source.tensor_offset)
            return TemplateResult{TemplateStatus::MALFORMED, "a body task has invalid argument spans", i};
        const size_t tensor_offset =
            layout.tensors_offset + static_cast<size_t>(source.tensor_offset) * sizeof(simpler::hbg::Tensor);
        const size_t argument_offset = layout.arguments_offset + arguments.used * sizeof(uint64_t);
        const size_t distance = source.tensor_count == 0 ? 0 : argument_offset - tensor_offset;
        if (distance > UINT32_MAX)
            return TemplateResult{TemplateStatus::MALFORMED, "a body task's argument span is too large", i};
        shape.prefetch =
            calendar_argument_prefetch(source.tensor_count, source.scalar_count, static_cast<uint32_t>(distance));
        if (!arguments.reserve(source.tensor_count, source.scalar_count) ||
            (i + 1 == recorded_graph.task_count && !arguments.full()))
            return TemplateResult{TemplateStatus::MALFORMED, "the Graph's argument pool size is inconsistent", i};
        std::copy_n(source.kernel_id, shape.kernel_ids.size(), shape.kernel_ids.begin());
        if (source.predicate_slot != 0) {
            if (source.predicate_slot > recorded_graph.predicate_count)
                return TemplateResult{TemplateStatus::MALFORMED, "a body predicate slot is out of range", i};
            GraphPredicate predicate{};
            if (!graph_image_load_element<GraphPredicate>(
                    view, object, recorded_graph.off_predicates, recorded_graph.predicate_count,
                    static_cast<int32_t>(source.predicate_slot - 1), &predicate
                ))
                return TemplateResult{TemplateStatus::MALFORMED, "a body predicate does not decode", i};
        }
        return TemplateResult{};
    };
    return build_graph_tasks(recorded_graph.task_count, worker_count, out, read);
}

inline TemplateResult
read_graph_dependencies(const GraphImageView &view, const GraphImageValue &object, HostGraphTemplate &body) {
    CalendarPlanningObserver::record_graph_dependency_read();
    const auto &graph = object.graph;
    if (graph.task_count <= 0 || graph.task_count > SUB_TASK_MAX_NUM ||
        static_cast<size_t>(graph.task_count) != body.tasks.size() || graph.edge_count < 0 ||
        static_cast<uint64_t>(graph.edge_count) * sizeof(uint16_t) > graph.total_bytes)
        return {TemplateStatus::MALFORMED, "invalid Graph dimensions", -1};
    body.fanin_offsets.resize(body.tasks.size() + 1);
    std::vector<uint16_t> indices(graph.edge_count);
    if (!graph_image_copy_array<int32_t>(
            view, object, graph.off_fanin_offsets, graph.task_count + 1, body.fanin_offsets.data()
        ) ||
        (graph.edge_count &&
         !graph_image_copy_array<uint16_t>(view, object, graph.off_fanin_indices, graph.edge_count, indices.data())))
        return {TemplateStatus::MALFORMED, "the fanin rows do not decode", -1};
    body.fanin_indices.assign(indices.begin(), indices.end());
    return validate_graph_fanins(body);
}

inline TemplateResult read_graph_template(
    const GraphImageView &view, const GraphImageValue &object, uint64_t worker_count, HostGraphTemplate *out
) {
    const auto tasks = read_graph_tasks(view, object, worker_count, out);
    if (tasks.status != TemplateStatus::OK) return tasks;
    return read_graph_dependencies(view, object, *out);
}

}  // namespace simpler::percounter
