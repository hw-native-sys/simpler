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

#include <cstdint>
#include <cstring>
#include <vector>

#include "aicpu/args_dump_aicpu.h"
#include "callable_entry.h"
#include "host_build_graph/graph_image_view.h"
#include "host_build_graph/runtime.h"
#include "host_build_graph/shared_memory.h"
#include "image/image_pack.h"
#include "region_plan.h"
#include "host_build_graph/scheduler_args_dump.h"

namespace simpler::percounter {

struct CalendarArgsDumpPlan {
    SchedulerArgsDumpLayout layout;
    std::vector<SchedulerArgsDumpTask> tasks;
    // Borrowed until the Host finishes writing this run's scheduler image.
    struct Row {
        SchedulerWideDumpSignature signature;
        const uint8_t *source{nullptr};
    };
    std::vector<Row> rows;
    uint64_t metadata_bytes{0};

    // Each expanded task can contribute at most one selection and one wide row.
    void reserve(size_t task_count) {
        tasks.reserve(task_count);
        rows.reserve(task_count);
    }
};

template <class Signature>
inline void calendar_dump_output_words(
    DumpArgsLevel level, int32_t tensors, const Signature &signature, const uint64_t *selection, uint64_t *outputs
) {
    for (int32_t i = 0; i < tensors && i < signature.sig_count(); ++i) {
        const uint64_t bit = UINT64_C(1) << (i % 64);
        if (level != DumpArgsLevel::FULL && !(selection[i / 64] & bit)) continue;
        const auto direction = signature.sig(i);
        if (direction == ArgDirection::OUT || direction == ArgDirection::INOUT) outputs[i / 64] |= bit;
    }
}

template <bool Wide = false>
inline bool append_calendar_args_dump_task(
    CalendarArgsDumpPlan &plan, const Runtime &runtime, SchedulerCallableAddressSpace space, DumpArgsLevel level,
    SchedulerArgsDumpTask &task, int32_t tensors, int32_t scalars, const void *base = nullptr, uint64_t capacity = 0,
    uint32_t offset = 0
) {
    if (level == DumpArgsLevel::OFF || !(tensors || scalars)) return true;
    if (tensors < 0 || scalars < 0) return false;
    const uint64_t arguments = static_cast<uint64_t>(tensors) + scalars;
    const uint64_t mask_words = args_dump_mask_words(arguments);
    CalendarArgsDumpPlan::Row row{};
    auto &metadata = task.dump_metadata;
    if (offset) {
        if (!Wide || !base || offset % sizeof(uint64_t) || offset > capacity ||
            args_dump_source_bytes(tensors, scalars) > capacity - offset)
            return false;
        row.source = static_cast<const uint8_t *>(base) + offset;
        // A Graph section can start at an unaligned address.
        std::memcpy(&metadata.dump_arg_mask, row.source, sizeof(uint64_t));
        std::memcpy(&metadata.dump_arg_flags, row.source + mask_words * sizeof(uint64_t), sizeof(uint64_t));
        if (scalars <= CORE_MAX_SCALAR_ARGS)
            std::memcpy(metadata.scalar_dtypes, row.source + 2 * mask_words * sizeof(uint64_t), scalars);
    }
    uint64_t mask = metadata.dump_arg_mask;
    if (level == DumpArgsLevel::PARTIAL && row.source) {
        for (uint64_t i = 1; i < mask_words && !mask; ++i)
            std::memcpy(&mask, row.source + i * sizeof(uint64_t), sizeof(mask));
    }
    if (!dump_args_task_selected(level, mask)) return true;
    if constexpr (Wide) {
        if (plan.tasks.size() == plan.tasks.capacity() || plan.rows.size() == plan.rows.capacity()) return false;
    }
    if ((!Wide && (tensors > CORE_MAX_TENSOR_ARGS || scalars > CORE_MAX_SCALAR_ARGS)) ||
        (!row.source && (scalars > CORE_MAX_SCALAR_ARGS ||
                         (arguments > ARGS_DUMP_ARG_MASK_BITS && (scalars || level != DumpArgsLevel::FULL)))))
        return false;
    if (!scheduler_resolve_dump_signature(
            runtime, space, task.kernel_id, task.active_mask, task.signature, Wide ? &row.signature : nullptr
        ))
        return false;
    task.tensor_count = tensors;
    task.scalar_count = scalars;
    const uint64_t bytes = scheduler_args_dump_metadata_bytes(tensors, scalars, task.signature.count);
    task.output_tensor_mask = 0;
    if (bytes) {
        if (!scheduler_layout_checked_add(plan.metadata_bytes, bytes, &plan.metadata_bytes)) return false;
        plan.rows.push_back(row);
    } else {
        calendar_dump_output_words(level, tensors, task.signature, &mask, &task.output_tensor_mask);
    }
    plan.tasks.push_back(task);
    return true;
}

template <bool Wide = false>
inline bool plan_calendar_args_dump(
    Runtime *runtime, const SharedMemoryHandle &host_sm, const void *uploaded_sm,
    const sm_layout::SegmentOffsets &segments, const std::vector<SchedulerTaskMetadata> &metadata,
    const GraphPlanInput &graph, const GraphImageView &view, SchedulerCallableAddressSpace space,
    CalendarArgsDumpPlan *plan, uint64_t expanded_tasks = 0
) {
    *plan = {};
    const auto level = static_cast<DumpArgsLevel>(runtime->dev.dump_args_level);
    if (level == DumpArgsLevel::OFF) return true;
    if constexpr (Wide) {
        if (expanded_tasks > INT32_MAX || metadata.size() > expanded_tasks) return false;
        plan->reserve(expanded_tasks);
    }
    const uint64_t device_sm = reinterpret_cast<uint64_t>(runtime->get_gm_sm_ptr());
    const auto image_address = [&](const void *address) {
        return device_sm +
               static_cast<uint64_t>(static_cast<const char *>(address) - static_cast<const char *>(uploaded_sm));
    };

    for (size_t id = 0; id < metadata.size(); ++id) {
        const auto &shape = metadata[id];
        if (shape.active_mask.is_empty() || shape.inline_task) continue;
        const auto &source = host_sm.header->tasks.storage_at(id);
        const auto &payload = task_image::payload(uploaded_sm, segments, id);
        if (source.payload.dump_source_offset && source.payload.dump_source_offset < sizeof(SharedMemoryHeader))
            return false;
        SchedulerArgsDumpTask task{};
        task.task_ref = id;
        task.task_id = source.task.task_id;
        task.dump_metadata = source.payload.dump_metadata;
        task.active_mask = shape.active_mask.raw();
        const uint32_t participants = shape.logical_block_num * shape.active_mask.count();
        if (participants > INT16_MAX) return false;
        task.expected_participants = static_cast<uint16_t>(participants);
        for (uint32_t role = 0; role < SUBTASK_SLOT_COUNT; ++role)
            task.kernel_id[role] = shape.kernel_ids[role];
        task.argument_region_base = device_sm;
        task.argument_region_bytes = runtime->dev.sm_image_bytes;
        if (payload.tensor_count > 0) task.tensors_address = image_address(payload.tensor_data());
        if (payload.scalar_count > 0) task.scalars_address = image_address(payload.scalar_data());
        if (!append_calendar_args_dump_task<Wide>(
                *plan, *runtime, space, level, task, payload.tensor_count, payload.scalar_count, host_sm.sm_base,
                host_sm.sm_size, source.payload.dump_source_offset
            ))
            return false;
    }

    uint64_t body_base = metadata.size();
    for (size_t index = 0; index < graph.invocation_count; ++index) {
        const auto &invocation = graph.invocations[index];
        if (invocation.shell_task_id < 0 || static_cast<uint64_t>(invocation.shell_task_id) >= metadata.size())
            return false;
        const int32_t shell = static_cast<int32_t>(invocation.shell_task_id);
        const auto &outer = host_sm.header->tasks.storage_at(shell);
        GraphImageValue value{};
        if (!graph_image_decode_framed(view, outer.task.graph_image_offset, &value) || value.graph.task_count < 0)
            return false;
        const auto &recorded_graph = value.graph;
        uint64_t source_cursor = sizeof(Graph);
        for (int32_t id = 0; id < recorded_graph.task_count; ++id) {
            GraphSubTask child{};
            if (!graph_image_load_element(
                    view, value, recorded_graph.off_sub_tasks, recorded_graph.task_count, id, &child
                ))
                return false;
            if (child.dump_source_offset) {
                if (child.dump_source_offset != source_cursor ||
                    recorded_graph.off_fanout_offsets > recorded_graph.total_bytes)
                    return false;
                source_cursor += args_dump_source_bytes(child.tensor_count, child.scalar_count);
                if (source_cursor > recorded_graph.off_fanout_offsets) return false;
            }
            if (child.active_mask.is_empty()) continue;
            SchedulerArgsDumpTask task{};
            task.task_ref = body_base + id;
            task.task_id = TaskId::make_sub_task(shell, id);
            task.dump_metadata = child.dump_metadata;
            task.active_mask = child.active_mask.raw();
            task.expected_participants = child.total_required_subtasks;
            for (uint32_t role = 0; role < SUBTASK_SLOT_COUNT; ++role)
                task.kernel_id[role] = child.kernel_id[role];
            // The materializer binds the arguments before its calendar watermark.
            if (!append_calendar_args_dump_task<Wide>(
                    *plan, *runtime, space, level, task, child.tensor_count, child.scalar_count,
                    view.section + value.image_offset, recorded_graph.off_fanout_offsets, child.dump_source_offset
                ))
                return false;
        }
        body_base += recorded_graph.task_count;
    }
    if (Wide && body_base != expanded_tasks) return false;
    return scheduler_args_dump_plan_layout(
        body_base, plan->tasks.size(), runtime->get_worker_count(), !plan->tasks.empty(), &plan->layout,
        plan->metadata_bytes
    );
}

inline bool initialize_calendar_args_dump_image(void *base, const CalendarArgsDumpPlan &plan, DumpArgsLevel level) {
    if (!scheduler_args_dump_init_image(base, plan.layout.total_size, plan.layout, level)) return false;
    auto *header = static_cast<SchedulerArgsDumpHeader *>(base);
    uint64_t offset = header->metadata_offset;
    size_t index = 0;
    for (auto task : plan.tasks) {
        const uint64_t bytes =
            scheduler_args_dump_metadata_bytes(task.tensor_count, task.scalar_count, task.signature.count);
        if (bytes) {
            if (index >= plan.rows.size() || offset > header->total_size || bytes > header->total_size - offset)
                return false;
            const auto &row = plan.rows[index++];
            task.metadata_offset = offset;
            auto *outputs = reinterpret_cast<uint64_t *>(static_cast<uint8_t *>(base) + offset);
            auto *directions = outputs + args_dump_mask_words(task.tensor_count);
            const uint64_t words = args_dump_signature_words(task.signature.count);
            if (row.signature.callable) {
                if (row.signature.callable->sig_count() != task.signature.count ||
                    !ArgsDumpSignature::pack(*row.signature.callable, directions))
                    return false;
            } else if (words) {
                if (!row.signature.words && words > 1) return false;
                const auto *packed = row.signature.words ? row.signature.words : task.signature.directions;
                std::memcpy(directions, packed, words * sizeof(uint64_t));
            }
            auto *selection = directions + words;
            const auto source_bytes = args_dump_source_bytes(task.tensor_count, task.scalar_count);
            if (row.source) {
                std::memcpy(selection, row.source, source_bytes);
            } else if (args_dump_mask_words(task.tensor_count + task.scalar_count) == 1) {
                std::memcpy(selection, &task.dump_metadata, source_bytes);
            } else if (task.scalar_count || level != DumpArgsLevel::FULL) {
                return false;
            }
            ArgsDumpBoundTask bound{directions, task.signature.count, {}};
            calendar_dump_output_words(level, task.tensor_count, bound, selection, outputs);
            offset += bytes;
        }
        if (!scheduler_args_dump_select_task(base, task)) return false;
    }
    return index == plan.rows.size() && offset - header->metadata_offset == plan.metadata_bytes;
}

}  // namespace simpler::percounter
