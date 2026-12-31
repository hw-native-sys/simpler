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
#include "scheduler/launch_arguments.h"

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
struct PacketLayout : sm_layout::SegmentOffsets {
    uint64_t argument_words{0};  // Excludes the final snapshot alignment.
    uint64_t tensor_slots{0};
    uint64_t fallback_argument_words{0};
    uint64_t graph_count{0};
    bool relocatable() const { return tensor_slots <= UINT16_MAX; }
};

inline PacketLayout
layout(const char *source, uint64_t capacity, const sm_layout::BindUsage &used, bool launch_image = false) {
    always_assert(source && capacity <= static_cast<uint64_t>(TaskId::GLOBAL_TASK_MAX_NUM));
    const auto limits = sm_layout::mirror_extents(capacity);
    always_assert(
        used.submitted_tasks <= capacity && used.tensor_elems <= limits.tensor_elems &&
        used.scalar_elems <= limits.scalar_elems && used.fanin_elems <= limits.fanin_elems
    );
    // Calendar counters own device progress. Only the host mirror needs
    // task states to classify tasks already completed during orchestration.
    auto extents = sm_layout::image_extents(used);
    extents.task_state_slots = 0;
    PacketLayout result{sm_layout::segment_offsets(extents)};
    const auto from = sm_layout::segment_offsets(capacity);
    always_assert(from.end <= INT32_MAX && from.end <= UINTPTR_MAX - reinterpret_cast<uintptr_t>(source));
    const auto *storage = reinterpret_cast<const ChipTaskStorage *>(source + from.storage);
    const auto *source_tensors = reinterpret_cast<const simpler::hbg::Tensor *>(source + from.tensor_pool);
    const auto *source_scalars = reinterpret_cast<const uint64_t *>(source + from.scalar_pool);
    const auto *source_fanins = reinterpret_cast<const int32_t *>(source + from.fanin_pool);
    KernelArgumentPool packed{UINT64_MAX};
    for (uint64_t i = 0; i < used.submitted_tasks; ++i) {
        const auto &payload = storage[i].payload;
        always_assert(
            !payload.image_arguments && kernel_argument_counts_valid(payload.tensor_count, payload.scalar_count)
        );
        always_assert(pool_contains(source_fanins, used.fanin_elems, payload.fanin_data(), payload.fanin_count));
        always_assert(pool_contains(source_tensors, used.tensor_elems, payload.tensor_data(), payload.tensor_count));
        always_assert(pool_contains(source_scalars, used.scalar_elems, payload.scalar_data(), payload.scalar_count));
        const bool graph = storage[i].slot.task_kind == TaskKind::GRAPH;
        if (graph) {
            always_assert(
                payload.tensor_count <= GRAPH_MAX_TENSOR_ARGS && payload.scalar_count <= GRAPH_MAX_SCALAR_ARGS
            );
            // A Graph shell carries only its boundary Scalars, without an empty Kernel row.
            if (payload.scalar_count) always_assert(packed.reserve(0, payload.scalar_count));
            ++result.graph_count;
        } else {
            always_assert(packed.reserve(payload.tensor_count, payload.scalar_count));
            if (launch_image) result.tensor_slots += payload.tensor_count;
        }
    }
    result.argument_words = packed.used;
    if (!result.relocatable()) {
        // Only launches exceeding the RTS table need a scalar-only packet and writable vectors.
        KernelArgumentPool scalar_only{UINT64_MAX};
        KernelArgumentPool fallback{UINT64_MAX / sizeof(uint64_t)};
        for (uint64_t i = 0; i < used.submitted_tasks; ++i) {
            const auto &payload = storage[i].payload;
            if (payload.scalar_count) always_assert(scalar_only.reserve(0, payload.scalar_count));
            if (storage[i].slot.task_kind != TaskKind::GRAPH && !storage[i].slot.active_mask.is_empty()) {
                always_assert(fallback.reserve(
                    payload.tensor_count, payload.scalar_count, simpler::percounter::fallback_tail_words(storage[i])
                ));
            }
        }
        result.argument_words = scalar_only.used;
        result.fallback_argument_words = fallback.used;
    }
    always_assert(
        result.scalar_pool <= INT32_MAX && result.argument_words <= (INT32_MAX - result.scalar_pool) / sizeof(uint64_t)
    );
    const uint64_t argument_bytes = result.argument_words * sizeof(uint64_t);
    result.end = CHIP_ALIGN_UP(result.scalar_pool + argument_bytes, HBG_SNAPSHOT_HEADER_BYTES);
    always_assert(result.end <= static_cast<uint64_t>(INT32_MAX));
    return result;
}
// The layout describes the validated host mirror and remains valid through prepare retries.
inline uint64_t pack(
    const char *source, uint64_t capacity, const sm_layout::BindUsage &used, const PacketLayout &to,
    const sm_layout::HeapRebase &heap, char *out, uint64_t device_base, bool launch_image = false,
    std::vector<HbgImageRelocation> *relocations = nullptr
) {
    const auto from = sm_layout::segment_offsets(capacity);
    always_assert((relocations != nullptr) == (launch_image && to.relocatable()));
    always_assert(to.end <= INT32_MAX && to.end <= UINTPTR_MAX - reinterpret_cast<uintptr_t>(out));
    always_assert(
        (launch_image || to.end <= UINT64_MAX - device_base) && heap.used_bytes <= UINT64_MAX - heap.real_base
    );
    always_assert(to.scalar_pool <= to.end && to.argument_words <= (to.end - to.scalar_pool) / sizeof(uint64_t));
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
    auto *argument_base = reinterpret_cast<uint64_t *>(out + to.scalar_pool);
    KernelArgumentPool pool{to.argument_words};
    const bool pack_vectors = to.relocatable();

    // Patch the task records and their argument vectors in L1-sized tiles.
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
            const bool has_vector = pack_vectors && !graph;
            const uint32_t tensor_slots = has_vector ? src.tensor_count : 0;
            KernelArgumentVector args{};
            if (has_vector || src.scalar_count) {
                always_assert(pool.reserve(argument_base, args, tensor_slots, src.scalar_count));
                args.copy_scalars(input_scalars, src.scalar_count);
                args.clear_padding(src.scalar_count);
            }
            if (tensor_slots) {
                const uint64_t tensor_offset = reinterpret_cast<char *>(task_tensors) - out;
                if (relocations) {
                    // RTS patches these slots at the packet's final address.
                    const uint64_t arg_offset = reinterpret_cast<char *>(args.tensor_addresses) - out;
                    for (uint32_t j = 0; j < tensor_slots; ++j) {
                        args.tensor_addresses[j] = 0;
                        relocations->push_back(
                            {static_cast<uint32_t>(arg_offset + j * sizeof(uint64_t)),
                             static_cast<uint32_t>(tensor_offset + j * sizeof(*task_tensors))}
                        );
                    }
                } else {
                    args.write_tensor_addresses(device_base + tensor_offset, sizeof(*task_tensors));
                }
            }
            dst.dump_source_offset = 0;  // Only the Host mirror contains the capture source.
            dst.bind_regions(
                task_tensors, args.scalars, src.fanin_count == 0 ? nullptr : fanins + (input_fanins - source_fanins)
            );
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
    always_assert(pool.full());
    const uint64_t written_end = to.scalar_pool + pool.used * sizeof(uint64_t);
    std::memset(out + written_end, 0, static_cast<size_t>(to.end - written_end));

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
    if (!graph_kernel_execution_layout(recorded_graph, &layout) || layout.total_bytes > static_cast<size_t>(INT32_MAX))
        return false;
    *bytes = layout.total_bytes;
    return true;
}
}  // namespace task_image
