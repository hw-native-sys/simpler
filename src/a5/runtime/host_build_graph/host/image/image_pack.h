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
#include "dispatch_payload.h"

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

// One RTS host input per ordinary Tensor. A packet that exceeds the
// uint16_t table must still run, using the working-memory binder.
struct PacketLayout {
    uint64_t tensor_slots{0};
    bool has_graph{false};
    bool relocatable() const { return tensor_slots <= UINT16_MAX; }
};

inline uint64_t packet_argument_words(const TaskPayload &payload, bool graph) {
    const uint64_t words = payload.scalar_count + (graph ? 0 : payload.tensor_count);
    // Even a zero-argument ordinary call needs a valid aligned args pointer.
    constexpr auto line = alignof(DispatchPayload) / sizeof(uint64_t);
    return CHIP_ALIGN_UP(words == 0 && !graph ? 1 : words, line);
}

inline sm_layout::SegmentOffsets
layout(const char *source, uint64_t capacity, const sm_layout::BindUsage &used, PacketLayout *packet = nullptr) {
    const auto limits = sm_layout::mirror_extents(capacity);
    always_assert(
        used.submitted_tasks <= capacity && used.tensor_elems <= limits.tensor_elems &&
        used.scalar_elems <= limits.scalar_elems && used.fanin_elems <= limits.fanin_elems
    );
    // Calendar counters own device progress. Only the host mirror needs
    // task states to classify tasks already completed during orchestration.
    auto extents = sm_layout::image_extents(used);
    extents.task_state_slots = 0;
    auto result = sm_layout::segment_offsets(extents);
    const auto from = sm_layout::segment_offsets(capacity);
    const auto *storage = reinterpret_cast<const ChipTaskStorage *>(source + from.storage);
    const auto *source_tensors = reinterpret_cast<const simpler::hbg::Tensor *>(source + from.tensor_pool);
    const auto *source_scalars = reinterpret_cast<const uint64_t *>(source + from.scalar_pool);
    const auto *source_fanins = reinterpret_cast<const int32_t *>(source + from.fanin_pool);
    uint64_t boundary_scalars = 0;
    uint64_t packet_words = 0;
    if (packet) *packet = {};
    for (uint64_t i = 0; i < used.submitted_tasks; ++i) {
        const auto &payload = storage[i].payload;
        always_assert(pool_contains(source_fanins, used.fanin_elems, payload.fanin_data(), payload.fanin_count));
        always_assert(pool_contains(source_tensors, used.tensor_elems, payload.tensor_data(), payload.tensor_count));
        always_assert(pool_contains(source_scalars, used.scalar_elems, payload.scalar_data(), payload.scalar_count));
        const bool graph = storage[i].slot.task_kind == TaskKind::GRAPH;
        if (graph) {
            always_assert(static_cast<uint64_t>(payload.scalar_count) <= GRAPH_MAX_SCALAR_ARGS);
            boundary_scalars += static_cast<uint64_t>(payload.scalar_count);
        } else {
            always_assert(payload.tensor_count <= MAX_TENSOR_ARGS && payload.scalar_count <= MAX_SCALAR_ARGS);
        }
        if (packet) {
            packet->has_graph |= graph;
            if (!graph) packet->tensor_slots += payload.tensor_count;
            packet_words += packet_argument_words(payload, graph);
        }
    }
    const uint64_t argument_bytes =
        packet ? (packet->relocatable() ? packet_words : used.scalar_elems) * sizeof(uint64_t) :
                 used.submitted_tasks * sizeof(DispatchPayload) + boundary_scalars * sizeof(uint64_t);
    result.end = CHIP_ALIGN_UP(result.scalar_pool + argument_bytes, HBG_SNAPSHOT_HEADER_BYTES);
    always_assert(result.end <= static_cast<uint64_t>(INT32_MAX));
    return result;
}
// The layout describes the validated host mirror and remains valid through prepare retries.
inline uint64_t pack(
    const char *source, uint64_t capacity, const sm_layout::BindUsage &used, const sm_layout::SegmentOffsets &to,
    const sm_layout::HeapRebase &heap, char *out, uint64_t device_base, bool launch_image = false,
    std::vector<HbgImageRelocation> *relocations = nullptr
) {
    const auto from = sm_layout::segment_offsets(capacity);
    always_assert(!relocations || launch_image);
    if (relocations) relocations->clear();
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
    auto *arguments = reinterpret_cast<DispatchPayload *>(out + to.scalar_pool);
    auto *boundary = reinterpret_cast<uint64_t *>(arguments + (launch_image ? 0 : used.submitted_tasks));

    // Block-copy and patch ChipTaskStorage + DispatchPayload in L1-sized tiles so
    // each payload and argument vector is touched once instead of twice across L2.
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
            auto *task_scalars = (launch_image || graph) ? boundary : arguments[i].args + src.tensor_count;
            if (relocations) {
                const auto words = packet_argument_words(src, graph);
                std::memset(boundary, 0, words * sizeof(uint64_t));
                if (!graph) {
                    // RTS fills absolute descriptor addresses at the final packet base.
                    // The child kernel sees the usual [Tensor*, ..., scalar, ...] ABI.
                    task_scalars += src.tensor_count;
                    for (int32_t j = 0; j < src.tensor_count; ++j) {
                        relocations->push_back(
                            {static_cast<uint32_t>(reinterpret_cast<char *>(boundary + j) - out),
                             static_cast<uint32_t>(reinterpret_cast<char *>(task_tensors + j) - out)}
                        );
                    }
                }
                boundary += words;
            }
            dst.bind_regions(
                task_tensors, task_scalars, src.fanin_count == 0 ? nullptr : fanins + (input_fanins - source_fanins)
            );
            if (src.scalar_count != 0)
                std::memcpy(task_scalars, input_scalars, static_cast<size_t>(src.scalar_count) * sizeof(uint64_t));
            if (launch_image || graph) {
                if (!launch_image) std::memset(&arguments[i], 0, sizeof(DispatchPayload));
                if (!relocations) boundary += src.scalar_count;
            } else {
                const uint64_t tensor_dev_base =
                    src.tensor_count == 0 ?
                        0 :
                        device_base + static_cast<uint64_t>(reinterpret_cast<char *>(task_tensors) - out);
                for (int32_t j = 0; j < src.tensor_count; ++j)
                    arguments[i].args[j] = tensor_dev_base + static_cast<uint64_t>(j) * sizeof(simpler::hbg::Tensor);
                const size_t used_args = static_cast<size_t>(src.tensor_count) + static_cast<size_t>(src.scalar_count);
                std::memset(arguments[i].args + used_args, 0, sizeof(DispatchPayload) - used_args * sizeof(uint64_t));
            }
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
    const auto *written_end = reinterpret_cast<const char *>(boundary);
    const auto *pool_end = out + to.end;
    if (written_end < pool_end) {
        std::memset(reinterpret_cast<char *>(boundary), 0, static_cast<size_t>(pool_end - written_end));
    }

    // Tile tensor copy + heap rebase in L1-friendly 8 KB chunks (64 * 128B).
    constexpr uint64_t kTensorTile = 64;
    for (uint64_t base = 0; base < used.tensor_elems; base += kTensorTile) {
        const uint64_t end = base + kTensorTile < used.tensor_elems ? base + kTensorTile : used.tensor_elems;
        if (end < used.tensor_elems) {
            __builtin_prefetch(source_tensors + end, 0, 0);
            __builtin_prefetch(tensors + end, 1, 1);
        }
        std::memcpy(
            tensors + base, source_tensors + base, static_cast<size_t>((end - base) * sizeof(simpler::hbg::Tensor))
        );
        for (uint64_t i = base; i < end; ++i) {
            const TaskId owner = tensors[i].owner_task_id;
            always_assert(!owner.is_valid() || owner.is_global());
            const uint64_t addr = tensors[i].buffer.addr;
            if (addr >= HEAP_VIRTUAL_BASE) {
                tensors[i].buffer.addr = sm_layout::rebased_heap_addr(addr, heap);
            }
        }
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
            recorded_graph.edge_count, &layout, GraphArgumentStorage::KERNEL_ARGUMENTS
        ) ||
        layout.total_bytes > static_cast<size_t>(INT32_MAX))
        return false;
    *bytes = layout.total_bytes;
    return true;
}
}  // namespace task_image
