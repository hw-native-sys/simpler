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

inline sm_layout::SegmentOffsets layout(const char *source, uint64_t capacity, const sm_layout::BindUsage &used) {
    const auto limits = sm_layout::mirror_extents(capacity);
    always_assert(
        used.submitted_tasks <= capacity && used.tensor_elems <= limits.tensor_elems &&
        used.scalar_elems <= limits.scalar_elems && used.fanin_elems <= limits.fanin_elems
    );
    auto result = sm_layout::segment_offsets(sm_layout::image_extents(used));
    const auto from = sm_layout::segment_offsets(capacity);
    const auto *storage = reinterpret_cast<const ChipTaskStorage *>(source + from.storage);
    const auto *source_tensors = reinterpret_cast<const simpler::hbg::Tensor *>(source + from.tensor_pool);
    const auto *source_scalars = reinterpret_cast<const uint64_t *>(source + from.scalar_pool);
    const auto *source_fanins = reinterpret_cast<const int32_t *>(source + from.fanin_pool);
    uint64_t boundary_scalars = 0;
    for (uint64_t i = 0; i < used.submitted_tasks; ++i) {
        const auto &payload = storage[i].payload;
        always_assert(pool_contains(source_fanins, used.fanin_elems, payload.fanin_data(), payload.fanin_count));
        always_assert(pool_contains(source_tensors, used.tensor_elems, payload.tensor_data(), payload.tensor_count));
        always_assert(pool_contains(source_scalars, used.scalar_elems, payload.scalar_data(), payload.scalar_count));
        if (storage[i].slot.task_kind == TaskKind::GRAPH) {
            always_assert(static_cast<uint64_t>(payload.scalar_count) <= GRAPH_MAX_SCALAR_ARGS);
            boundary_scalars += static_cast<uint64_t>(payload.scalar_count);
        } else {
            always_assert(payload.tensor_count <= MAX_TENSOR_ARGS && payload.scalar_count <= MAX_SCALAR_ARGS);
        }
    }
    result.end =
        result.scalar_pool +
        CHIP_ALIGN_UP(
            used.submitted_tasks * sizeof(DispatchPayload) + boundary_scalars * sizeof(uint64_t), CHIP_ALIGN_SIZE
        );
    always_assert(result.end <= static_cast<uint64_t>(INT32_MAX));
    return result;
}
struct DispatchTailState {
    void *buffer{nullptr};
    uint64_t image_bytes{0};
    uint64_t scalar_pool_off{0};
    uint64_t submitted_tasks{0};
    std::vector<uint8_t> used_args;
};

struct TensorShadowDiff {
    std::vector<uint64_t> shadow_words;         // 12 uint64_t (96B TensorData) per tracked tensor element
    std::vector<uint8_t> tracked_mask;          // 1 byte per tensor element: 1=tracked for replica diff
    std::vector<uint8_t> dirty_flags;           // 1 byte per tensor element: 0=unchanged, 1=changed
    std::vector<uint8_t> scratch_tracked_mask;  // reusable scratch for per-bind tracked mask
    size_t tensor_elems{0};
    size_t tracked_elems{0};
    bool committed{false};  // true only after previous bind finished updating host copies
    bool valid{false};      // true iff dirty_flags reflects diff against committed shadow
};

// The layout describes the validated host mirror and remains valid through prepare retries.
inline uint64_t pack(
    const char *source, uint64_t capacity, const sm_layout::BindUsage &used, const sm_layout::SegmentOffsets &to,
    const sm_layout::HeapRebase &heap, char *out, uint64_t device_base, DispatchTailState *tail_state = nullptr,
    TensorShadowDiff *tensor_shadow = nullptr, const uint8_t *replicate_tasks = nullptr
) {
    const auto from = sm_layout::segment_offsets(capacity);
    const auto copy = [&](uint64_t destination, uint64_t origin, uint64_t bytes) {
        std::memcpy(out + destination, source + origin, static_cast<size_t>(bytes));
    };
    copy(0, 0, to.storage);
    auto &tasks = reinterpret_cast<SharedMemoryHeader *>(out)->tasks;
    tasks.task_storage = nullptr;
    tasks.task_states = nullptr;
    copy(to.task_states, from.task_states, used.submitted_tasks * sizeof(std::atomic<ChipTaskState>));
    copy(to.fanin_pool, from.fanin_pool, used.fanin_elems * sizeof(int32_t));
    const auto *input = reinterpret_cast<const ChipTaskStorage *>(source + from.storage);
    const auto *source_tensors = reinterpret_cast<const simpler::hbg::Tensor *>(source + from.tensor_pool);
    const auto *source_fanins = reinterpret_cast<const int32_t *>(source + from.fanin_pool);
    auto *storage = reinterpret_cast<ChipTaskStorage *>(out + to.storage);
    auto *tensors = reinterpret_cast<simpler::hbg::Tensor *>(out + to.tensor_pool);
    auto *fanins = reinterpret_cast<int32_t *>(out + to.fanin_pool);
    auto *arguments = reinterpret_cast<DispatchPayload *>(out + to.scalar_pool);
    auto *boundary = reinterpret_cast<uint64_t *>(arguments + used.submitted_tasks);

    const bool can_elide_tail = tail_state != nullptr && tail_state->buffer == out &&
                                tail_state->image_bytes == to.end && tail_state->scalar_pool_off == to.scalar_pool &&
                                tail_state->submitted_tasks == used.submitted_tasks &&
                                tail_state->used_args.size() == used.submitted_tasks;
    uint8_t *tail_used_ptr = nullptr;
    if (tail_state != nullptr) {
        if (!can_elide_tail) {
            tail_state->buffer = nullptr;
            tail_state->used_args.resize(static_cast<size_t>(used.submitted_tasks));
        }
        tail_used_ptr = tail_state->used_args.data();
    }
    bool had_graph = false;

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
            auto *task_scalars = graph ? boundary : arguments[i].args + src.tensor_count;
            dst.bind_regions(
                task_tensors, task_scalars, src.fanin_count == 0 ? nullptr : fanins + (input_fanins - source_fanins)
            );
            if (src.scalar_count != 0)
                std::memcpy(task_scalars, input_scalars, static_cast<size_t>(src.scalar_count) * sizeof(uint64_t));
            if (graph) {
                had_graph = true;
                std::memset(&arguments[i], 0, sizeof(DispatchPayload));
                boundary += src.scalar_count;
            } else {
                const uint64_t tensor_dev_base =
                    src.tensor_count == 0 ?
                        0 :
                        device_base + static_cast<uint64_t>(reinterpret_cast<char *>(task_tensors) - out);
                for (int32_t j = 0; j < src.tensor_count; ++j)
                    arguments[i].args[j] = tensor_dev_base + static_cast<uint64_t>(j) * sizeof(simpler::hbg::Tensor);
                const size_t used_args = static_cast<size_t>(src.tensor_count) + static_cast<size_t>(src.scalar_count);
                if (can_elide_tail) {
                    const size_t prev_used = tail_used_ptr[i];
                    if (used_args < prev_used) {
                        std::memset(arguments[i].args + used_args, 0, (prev_used - used_args) * sizeof(uint64_t));
                    }
                } else {
                    std::memset(
                        arguments[i].args + used_args, 0, sizeof(DispatchPayload) - used_args * sizeof(uint64_t)
                    );
                }
                if (tail_used_ptr != nullptr) tail_used_ptr[i] = static_cast<uint8_t>(used_args);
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
    if (tail_state != nullptr) {
        if (had_graph) {
            tail_state->buffer = nullptr;
        } else {
            tail_state->buffer = out;
            tail_state->image_bytes = to.end;
            tail_state->scalar_pool_off = to.scalar_pool;
            tail_state->submitted_tasks = used.submitted_tasks;
        }
    }

    // Tile tensor copy + heap rebase (+ optional L1-hot shadow diff) in 8 KB chunks (64 * 128B).
    static_assert(sizeof(simpler::hbg::TensorData) == 96 && (sizeof(simpler::hbg::TensorData) % sizeof(uint64_t)) == 0);
    constexpr size_t kTensorWords = 12;
    bool diff_shadow = false;
    bool record_shadow = false;
    uint64_t *shadow_ptr = nullptr;
    uint8_t *dirty_ptr = nullptr;
    const uint8_t *tracked_ptr = nullptr;
    if (tensor_shadow != nullptr) {
        auto &cur_tracked_mask = tensor_shadow->scratch_tracked_mask;
        const size_t n_elems = static_cast<size_t>(used.tensor_elems);
        size_t tracked_elems = n_elems;
        if (replicate_tasks != nullptr && n_elems != 0) {
            cur_tracked_mask.assign(n_elems, 0);
            tracked_elems = 0;
            uint8_t *m = cur_tracked_mask.data();
            for (uint64_t i = 0; i < used.submitted_tasks; ++i) {
                if (replicate_tasks[i] == 0) continue;
                const auto &src = input[i].payload;
                if (src.tensor_count <= 0) continue;
                const size_t ti = static_cast<size_t>(src.tensor_data() - source_tensors);
                const size_t tc = static_cast<size_t>(src.tensor_count);
                for (size_t k = 0; k < tc; ++k) {
                    if (m[ti + k] == 0) {
                        m[ti + k] = 1;
                        ++tracked_elems;
                    }
                }
            }
            const bool mask_matches =
                tensor_shadow->committed && tensor_shadow->tensor_elems == n_elems &&
                tensor_shadow->tracked_elems == tracked_elems && tensor_shadow->tracked_mask.size() == n_elems &&
                tensor_shadow->shadow_words.size() == tracked_elems * kTensorWords &&
                std::memcmp(tensor_shadow->tracked_mask.data(), cur_tracked_mask.data(), n_elems) == 0;
            diff_shadow = mask_matches;
            tensor_shadow->committed = false;
            tensor_shadow->valid = false;
            if (!diff_shadow) {
                tensor_shadow->tensor_elems = n_elems;
                tensor_shadow->tracked_elems = tracked_elems;
                tensor_shadow->tracked_mask.assign(cur_tracked_mask.begin(), cur_tracked_mask.end());
                tensor_shadow->shadow_words.resize(tracked_elems * kTensorWords);
            }
            tracked_ptr = tensor_shadow->tracked_mask.data();
        } else {
            diff_shadow = tensor_shadow->committed && tensor_shadow->tensor_elems == n_elems &&
                          tensor_shadow->tracked_elems == n_elems && tensor_shadow->tracked_mask.empty() &&
                          tensor_shadow->shadow_words.size() == n_elems * kTensorWords;
            tensor_shadow->committed = false;
            tensor_shadow->valid = false;
            if (!diff_shadow) {
                tensor_shadow->tensor_elems = n_elems;
                tensor_shadow->tracked_elems = n_elems;
                tensor_shadow->tracked_mask.clear();
                tensor_shadow->shadow_words.resize(n_elems * kTensorWords);
            }
        }
        tensor_shadow->dirty_flags.resize(n_elems);
        shadow_ptr = tensor_shadow->shadow_words.data();
        dirty_ptr = tensor_shadow->dirty_flags.data();
        record_shadow = (tracked_elems != 0);
    }
    size_t sh_cursor = 0;
    constexpr uint64_t kTensorTile = 64;
    for (uint64_t base = 0; base < used.tensor_elems; base += kTensorTile) {
        const uint64_t end = base + kTensorTile < used.tensor_elems ? base + kTensorTile : used.tensor_elems;
        if (end < used.tensor_elems) {
            __builtin_prefetch(source_tensors + end, 0, 0);
            __builtin_prefetch(tensors + end, 1, 1);
            if (diff_shadow && sh_cursor + 32 < tensor_shadow->tracked_elems) {
                __builtin_prefetch(shadow_ptr + (sh_cursor + 16) * kTensorWords, 0, 0);
                __builtin_prefetch(shadow_ptr + (sh_cursor + 32) * kTensorWords, 0, 0);
            }
        }
        std::memcpy(
            tensors + base, source_tensors + base, static_cast<size_t>((end - base) * sizeof(simpler::hbg::Tensor))
        );
        if (diff_shadow) {
            for (uint64_t i = base; i < end; ++i) {
                const TaskId owner = tensors[i].owner_task_id;
                always_assert(!owner.is_valid() || owner.is_global());
                const uint64_t addr = tensors[i].buffer.addr;
                if (addr >= HEAP_VIRTUAL_BASE) {
                    tensors[i].buffer.addr = sm_layout::rebased_heap_addr(addr, heap);
                }
                if (tracked_ptr != nullptr && tracked_ptr[i] == 0) {
                    dirty_ptr[i] = 1;
                    continue;
                }
                uint64_t *sh = shadow_ptr + sh_cursor * kTensorWords;
                ++sh_cursor;
                const auto *cur = reinterpret_cast<const uint64_t *>(&tensors[i]);
                if (sh[0] == cur[0] && (((sh[1] ^ cur[1]) | (sh[2] ^ cur[2]) | (sh[3] ^ cur[3]) | (sh[4] ^ cur[4]) |
                                         (sh[5] ^ cur[5]) | (sh[6] ^ cur[6]) | (sh[7] ^ cur[7]) | (sh[8] ^ cur[8]) |
                                         (sh[9] ^ cur[9]) | (sh[10] ^ cur[10]) | (sh[11] ^ cur[11])) == 0)) {
                    dirty_ptr[i] = 0;
                } else {
                    for (size_t w = 0; w < kTensorWords; ++w)
                        sh[w] = cur[w];
                    dirty_ptr[i] = 1;
                }
            }
        } else if (record_shadow) {
            for (uint64_t i = base; i < end; ++i) {
                const TaskId owner = tensors[i].owner_task_id;
                always_assert(!owner.is_valid() || owner.is_global());
                const uint64_t addr = tensors[i].buffer.addr;
                if (addr >= HEAP_VIRTUAL_BASE) {
                    tensors[i].buffer.addr = sm_layout::rebased_heap_addr(addr, heap);
                }
                if (tracked_ptr != nullptr && tracked_ptr[i] == 0) {
                    dirty_ptr[i] = 1;
                    continue;
                }
                uint64_t *sh = shadow_ptr + sh_cursor * kTensorWords;
                ++sh_cursor;
                const auto *cur = reinterpret_cast<const uint64_t *>(&tensors[i]);
                for (size_t w = 0; w < kTensorWords; ++w)
                    sh[w] = cur[w];
                dirty_ptr[i] = 1;
            }
        } else {
            for (uint64_t i = base; i < end; ++i) {
                const TaskId owner = tensors[i].owner_task_id;
                always_assert(!owner.is_valid() || owner.is_global());
                const uint64_t addr = tensors[i].buffer.addr;
                if (addr >= HEAP_VIRTUAL_BASE) {
                    tensors[i].buffer.addr = sm_layout::rebased_heap_addr(addr, heap);
                }
            }
        }
    }
    if (tensor_shadow != nullptr) {
        tensor_shadow->valid = diff_shadow;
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
