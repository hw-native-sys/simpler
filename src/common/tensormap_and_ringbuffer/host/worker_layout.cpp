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

#include <cinttypes>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>

#include "call_config.h"
#include "common/unified_log.h"
#include "host/kernel_pipeline_contract.h"
#include "host/scope_stats_capacity.h"
#include "runtime_core.h"
#include "shared_memory.h"
#include "task_args.h"
#include "utils/device_arena.h"
#include "worker/pipeline_contract.h"
#include "worker_layout.h"

extern "C" const PipelineContract *get_pipeline_contract(void) {
    // Runs deliver separate arguments. AICPU stream ordering lets them
    // share the worker's heap, shared memory and runtime arena.
    static const PipelineContract contract = {
        PTO_PIPELINE_CONTRACT_ABI_VERSION,
        6,
        UINT32_MAX,
        {
            {PTO_PIPELINE_TASK_ARGS, PTO_PIPELINE_DELIVERED, 0},
            {PTO_PIPELINE_GM_HEAP, PTO_PIPELINE_SCRATCH, 0},
            {PTO_PIPELINE_GM_SM, PTO_PIPELINE_SCRATCH, 0},
            {PTO_PIPELINE_RUNTIME_IMAGE, PTO_PIPELINE_SCRATCH, 0},
            {PTO_PIPELINE_AICPU_STREAM, PTO_PIPELINE_EXEC_HANDLE, 0},
            {PTO_PIPELINE_AICORE_STREAM, PTO_PIPELINE_EXEC_HANDLE, 0},
        },
    };
    return &contract;
}

static bool resolve_arena_layout(const RuntimeEnv &env, WorkerLayout &layout) {
    static_assert(RUNTIME_ENV_RING_COUNT == CHIP_MAX_RING_DEPTH);
    static_assert(CHIP_MAX_RING_DEPTH == SCOPE_STATS_MAX_RING_DEPTH);
    ArenaSizingKey sizing;
    uint64_t total_window = 0;
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; ++r) {
        const uint64_t window = env.ring_task_window[r] ? env.ring_task_window[r] : CHIP_TASK_WINDOW_SIZE;
        const uint64_t heap = env.ring_heap[r] ? env.ring_heap[r] : CHIP_HEAP_SIZE;
        const uint64_t pool = env.ring_dep_pool[r] ? env.ring_dep_pool[r] : CHIP_DEP_LIST_POOL_SIZE;
        if (window < 4 || window > INT32_MAX || (window & (window - 1))) {
            LOG_ERROR("ring_task_window[%d]=%" PRIu64 " must be a power of 2 in [4, INT32_MAX]", r, window);
            return false;
        }
        if (heap < 1024 || heap > std::numeric_limits<uint64_t>::max() - layout.total_heap) {
            LOG_ERROR("Invalid ring_heap[%d]=%" PRIu64 " or total ring heap overflow", r, heap);
            return false;
        }
        if (pool < 4 || pool > INT32_MAX) {
            LOG_ERROR("ring_dep_pool[%d]=%" PRIu64 " must be in [4, INT32_MAX]", r, pool);
            return false;
        }
        sizing.task_window_sizes[r] = window;
        sizing.heap_sizes[r] = heap;
        sizing.dep_pool_capacities[r] = static_cast<int32_t>(pool);
        total_window += window;
        layout.total_heap += heap;
        layout.scope_stats.task_window[r] = static_cast<int32_t>(window);
        layout.scope_stats.heap[r] = heap;
        layout.scope_stats.dep_pool[r] = static_cast<int32_t>(pool);
    }
    layout.sm_size = SharedMemoryHandle::calculate_size_per_ring(sizing.task_window_sizes);
    // OrchestratorLayout stores the sum in int32_t and asserts before narrowing.
    if (total_window > static_cast<uint64_t>(INT32_MAX)) {
        LOG_ERROR("Total task window %" PRIu64 " exceeds the int32 layout bound", total_window);
        return false;
    }

    // A region's committed span is forward-aligned to the arena's base alignment,
    // so a size within that much of SIZE_MAX cannot be committed.
    // Layout has a fixed number of regions; window/dep counts are int32-bounded.
    // Their reserve-only size arithmetic requires the platform's 64-bit size_t.
    static_assert(sizeof(size_t) == sizeof(uint64_t));
    constexpr size_t max_usable = std::numeric_limits<size_t>::max() - (DeviceArena::kDefaultBaseAlign - 1);
    if (layout.total_heap > max_usable || layout.sm_size > max_usable) {
        LOG_ERROR("Heap or shared-memory size leaves no room for base alignment");
        return false;
    }

    DeviceArena sizing_arena;
    layout.runtime =
        runtime_reserve_layout(sizing_arena, sizing.task_window_sizes, sizing.heap_sizes, sizing.dep_pool_capacities);
    if (layout.runtime.offsets.arena_size > max_usable) {
        LOG_ERROR("Runtime arena size leaves no room for base alignment");
        return false;
    }
    layout.scope_stats.tensormap = layout.runtime.offsets.orch.tensor_map.pool_size;
    return true;
}

static int describe_kernel_layout(const WorkerLayout &layout, PipelineContract *out) {
    // TASK_ARGS only covers per-run host argument storage.
    PipelineContract candidate = *get_pipeline_contract();
    for (uint32_t i = 0; i < candidate.resource_count; ++i) {
        auto &resource = candidate.resources[i];
        switch (resource.kind) {
        case PTO_PIPELINE_TASK_ARGS:
            resource.bytes_per_copy = sizeof(ChipStorageTaskArgs);
            break;
        case PTO_PIPELINE_GM_HEAP:
            resource.bytes_per_copy = layout.total_heap;
            break;
        case PTO_PIPELINE_GM_SM:
            resource.bytes_per_copy = layout.sm_size;
            break;
        case PTO_PIPELINE_RUNTIME_IMAGE:
            resource.bytes_per_copy = layout.runtime.offsets.arena_size;
            break;
        default:
            break;
        }
    }
    if (!is_valid_tmr_kernel_pipeline_contract(&candidate)) return PTO_RUNTIME_ERR_INTERNAL;
    *out = candidate;
    return 0;
}

int resolve_worker_layout_impl(const RuntimeEnv &env, WorkerLayoutPtr &layout, PipelineContract *kernel_contract) {
    auto candidate = std::make_shared<WorkerLayout>();
    if (!resolve_arena_layout(env, *candidate)) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    if (kernel_contract) {
        if (const int rc = describe_kernel_layout(*candidate, kernel_contract); rc != 0) return rc;
    }
    layout = std::move(candidate);
    return 0;
}

extern "C" int build_kernel_pipeline_contract_impl(const RuntimeEnv *runtime_env, PipelineContract *out) {
    if (out == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    WorkerLayout layout;
    if (runtime_env == nullptr || !resolve_arena_layout(*runtime_env, layout)) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    return describe_kernel_layout(layout, out);
}
