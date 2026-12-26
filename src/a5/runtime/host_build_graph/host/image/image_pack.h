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

#include <cstring>
#include <vector>

#include "common/launch_entry_args.h"
#include "host_build_graph/shared_memory.h"
#include "host_build_graph/graph_execution.h"
#include "task_image_layout.h"
#include "host_build_graph/kernel_argument_layout.h"

static_assert(sizeof(ChipTaskStorage) == SCHEDULER_GRAPH_TASK_STORAGE_STRIDE);
static_assert(offsetof(ChipTaskStorage, payload) == SCHEDULER_GRAPH_PAYLOAD_OFFSET);
static_assert(offsetof(TaskPayload, predicate) == SCHEDULER_GRAPH_PREDICATE_OFFSET);
static_assert(offsetof(SharedMemoryHeader, sched_error_code) == TASK_IMAGE_ERROR_CODE_OFFSET);

namespace task_image {
using Storage = ChipTaskStorage;
template <class T>
inline bool pool_contains(const T *pool, uint64_t used, const T *data, int32_t count) {
    if (count == 0) return true;
    const uintptr_t base = reinterpret_cast<uintptr_t>(pool);
    const uintptr_t address = reinterpret_cast<uintptr_t>(data);
    if (count < 0 || address < base || (address - base) % sizeof(T) != 0) return false;
    const uint64_t index = (address - base) / sizeof(T);
    return index <= used && static_cast<uint64_t>(count) <= used - index;
}

struct ArgumentPlan {
    uint64_t bytes{0};
    bool has_graph{false};
};

inline uint32_t argument_bytes(const ChipTaskStorage &task) {
    if (task.slot.task_kind == TaskKind::GRAPH) return task.task.kernel_args_bytes;
    if (task.slot.active_mask.is_empty()) return 0;
    return simpler::hbg::kernel_vector_bytes(task.payload.tensor_count, task.payload.scalar_count);
}

inline sm_layout::SegmentOffsets
layout(const char *source, uint64_t capacity, const sm_layout::BindUsage &used, ArgumentPlan *arguments = nullptr) {
    const auto limits = sm_layout::host_argument_extents(capacity, used);
    always_assert(
        used.submitted_tasks <= capacity && used.tensor_elems <= limits.tensor_elems &&
        used.scalar_elems <= limits.scalar_elems && used.fanin_elems <= limits.fanin_elems
    );
    // Calendar counters own device progress. Only the host mirror needs
    // task states to classify tasks already completed during orchestration.
    auto extents = sm_layout::image_extents(used);
    extents.task_state_slots = 0;
    auto result = sm_layout::segment_offsets(extents);
    const auto from = sm_layout::segment_offsets(sm_layout::host_argument_extents(capacity, used));
    const auto *storage = reinterpret_cast<const ChipTaskStorage *>(source + from.storage);
    const auto *source_tensors = reinterpret_cast<const simpler::hbg::Tensor *>(source + from.tensor_pool);
    const auto *source_scalars = reinterpret_cast<const uint64_t *>(source + from.scalar_pool);
    const auto *source_fanins = reinterpret_cast<const int32_t *>(source + from.fanin_pool);
    ArgumentPlan plan;
    for (uint64_t i = 0; i < used.submitted_tasks; ++i) {
        const auto &payload = storage[i].payload;
        always_assert(pool_contains(source_fanins, used.fanin_elems, payload.fanin_data(), payload.fanin_count));
        always_assert(pool_contains(source_tensors, used.tensor_elems, payload.tensor_data(), payload.tensor_count));
        always_assert(pool_contains(source_scalars, used.scalar_elems, payload.scalar_data(), payload.scalar_count));
        const bool graph = storage[i].slot.task_kind == TaskKind::GRAPH;
        if (graph) {
            always_assert(static_cast<uint64_t>(payload.scalar_count) <= GRAPH_MAX_SCALAR_ARGS);
            plan.has_graph = true;
        } else {
            always_assert(simpler::hbg::kernel_args_fit(payload.tensor_count, payload.scalar_count));
        }
        const uint32_t bytes = argument_bytes(storage[i]);
        always_assert(bytes % simpler::hbg::KERNEL_ARGUMENT_LINE == 0);
        plan.bytes += bytes;
        always_assert(plan.bytes / simpler::hbg::KERNEL_ARGUMENT_LINE <= UINT32_MAX);
    }
    if (arguments) *arguments = plan;
    result.end = CHIP_ALIGN_UP(result.end, HBG_SNAPSHOT_HEADER_BYTES);
    always_assert(result.end <= static_cast<uint64_t>(INT32_MAX));
    return result;
}
// The layout describes the validated host mirror and remains valid through prepare retries.
inline uint64_t pack(
    const char *source, uint64_t capacity, const sm_layout::BindUsage &used, const sm_layout::SegmentOffsets &to,
    const sm_layout::HeapRebase &heap, char *out
) {
    const auto from = sm_layout::segment_offsets(sm_layout::host_argument_extents(capacity, used));
    const auto copy = [&](uint64_t destination, uint64_t origin, uint64_t bytes) {
        std::memcpy(out + destination, source + origin, static_cast<size_t>(bytes));
    };
    copy(0, 0, to.storage);
    auto &tasks = reinterpret_cast<SharedMemoryHeader *>(out)->tasks;
    tasks.initial_storage = nullptr;
    tasks.task_storage = nullptr;
    tasks.task_states = nullptr;
    copy(to.fanin_pool, from.fanin_pool, used.fanin_elems * sizeof(int32_t));
    const auto *input = reinterpret_cast<const ChipTaskStorage *>(source + from.storage);
    const auto *source_tensors = reinterpret_cast<const simpler::hbg::Tensor *>(source + from.tensor_pool);
    const auto *source_fanins = reinterpret_cast<const int32_t *>(source + from.fanin_pool);
    auto *storage = reinterpret_cast<ChipTaskStorage *>(out + to.storage);
    auto *tensors = reinterpret_cast<simpler::hbg::Tensor *>(out + to.tensor_pool);
    auto *fanins = reinterpret_cast<int32_t *>(out + to.fanin_pool);
    const auto *source_scalars = reinterpret_cast<const uint64_t *>(source + from.scalar_pool);
    auto *scalars = reinterpret_cast<uint64_t *>(out + to.scalar_pool);
    copy(to.scalar_pool, from.scalar_pool, used.scalar_elems * sizeof(uint64_t));
    uint64_t cursor = 0;

    constexpr uint64_t kTaskTile = 64;
    for (uint64_t base = 0; base < used.submitted_tasks; base += kTaskTile) {
        const uint64_t end = base + kTaskTile < used.submitted_tasks ? base + kTaskTile : used.submitted_tasks;
        std::memcpy(storage + base, input + base, static_cast<size_t>((end - base) * sizeof(ChipTaskStorage)));
        for (uint64_t i = base; i < end; ++i) {
            const auto &src = input[i].payload;
            auto &dst = storage[i].payload;
            const bool graph = input[i].slot.task_kind == TaskKind::GRAPH;
            const auto *input_tensors = src.tensor_data();
            const auto *input_scalars = src.scalar_data();
            const auto *input_fanins = src.fanin_data();
            auto *task_tensors = src.tensor_count == 0 ? nullptr : tensors + (input_tensors - source_tensors);
            auto *task_scalars = src.scalar_count == 0 ? nullptr : scalars + (input_scalars - source_scalars);
            dst.bind_regions(
                task_tensors, task_scalars, src.fanin_count == 0 ? nullptr : fanins + (input_fanins - source_fanins)
            );
            storage[i].task.kernel_args_line = static_cast<uint32_t>(cursor / simpler::hbg::KERNEL_ARGUMENT_LINE);
            storage[i].task.kernel_args_bytes = argument_bytes(input[i]);
            cursor += storage[i].task.kernel_args_bytes;
            storage[i].task.packed_buffer_base = reinterpret_cast<void *>(
                sm_layout::rebased_heap_addr(reinterpret_cast<uint64_t>(storage[i].task.packed_buffer_base), heap)
            );
            storage[i].task.packed_buffer_end = reinterpret_cast<void *>(
                sm_layout::rebased_heap_addr(reinterpret_cast<uint64_t>(storage[i].task.packed_buffer_end), heap)
            );
            storage[i].task.graph_execution_address =
                graph ? sm_layout::rebased_heap_addr(storage[i].task.graph_execution_address, heap) : 0;
            if (!graph) storage[i].task.graph_execution_bytes = 0;
            dst.predicate.addr = sm_layout::rebased_heap_addr(dst.predicate.addr, heap);
        }
    }
    auto *written_end = reinterpret_cast<char *>(scalars + used.scalar_elems);
    const auto *pool_end = out + to.end;
    if (written_end < pool_end) {
        std::memset(written_end, 0, static_cast<size_t>(pool_end - written_end));
    }

    for (uint64_t i = 0; i < used.tensor_elems; ++i) {
        const auto &src = source_tensors[i];
        const TaskId owner = src.owner_task_id;
        always_assert(!owner.is_valid() || owner.is_global());
        std::memcpy(tensors + i, &src, sizeof(src));
        tensors[i].buffer.addr = sm_layout::rebased_heap_addr(src.buffer.addr, heap);
    }
    return to.end;
}
inline const ChipTaskStorage &task_at(const void *image, const sm_layout::SegmentOffsets &layout, uint64_t task) {
    return reinterpret_cast<const ChipTaskStorage *>(static_cast<const char *>(image) + layout.storage)[task];
}
inline const TaskPayload &payload(const void *image, const sm_layout::SegmentOffsets &layout, uint64_t task) {
    return task_at(image, layout, task).payload;
}
inline bool graph_storage_bytes(const Graph &recorded_graph, uint64_t *bytes) {
    GraphExecutionStorageLayout layout{};
    if (!graph_execution_storage_layout(
            recorded_graph.task_count, recorded_graph.tensor_arg_count, recorded_graph.scalar_arg_count,
            recorded_graph.edge_count, &layout, GraphArgumentStorage::EXTERNAL_KERNEL_ARGUMENTS
        ) ||
        layout.total_bytes > static_cast<size_t>(INT32_MAX))
        return false;
    *bytes = layout.total_bytes;
    return true;
}
}  // namespace task_image
