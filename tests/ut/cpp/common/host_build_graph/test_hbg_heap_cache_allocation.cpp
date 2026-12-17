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

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <new>

#include "host/raii_scope_guard.h"
#include "host_build_graph/host/heap_planner.h"
#include "host_build_graph/host/orchestrator.h"
#include "host_build_graph/shared_memory.h"
#include "utils/device_arena.h"

namespace {

struct PlanAllocations {
    size_t count = 0;
    size_t fail_at = 0;
    bool failed = false;
};
thread_local PlanAllocations *plan_allocations = nullptr;

}  // namespace

// Only the calling thread's planner invocation participates in fault injection.
extern "C" void *__real__Znwm(std::size_t bytes);
extern "C" void *__wrap__Znwm(std::size_t bytes) {
    if (plan_allocations != nullptr && ++plan_allocations->count == plan_allocations->fail_at) {
        plan_allocations->failed = true;
        throw std::bad_alloc();
    }
    return __real__Znwm(bytes);
}

TEST(HbgHeapCacheTest, CacheAllocationFailurePreservesThePlacementAndPreviousEntry) {
    DeviceArena arena;
    auto *sm = SharedMemoryHandle::create_and_init_default(arena);
    ASSERT_NE(sm, nullptr);
    OrchestratorState orch{};
    PlanAllocations allocations;
    auto bind = [&](uint64_t budget, bool expect_hit, size_t fail_at = 0) {
        ASSERT_TRUE(orch.init(
            sm->sm_base, reinterpret_cast<void *>(HEAP_VIRTUAL_BASE), MAX_HEAP_CAPACITY, CHIP_DEFAULT_GRAPH_TASKS
        ));
        orch.begin_scope();
        MixedKernels kernels{};
        kernels.aiv0_kernel_id = 0;
        uint32_t shape[] = {16};
        TensorCreateInfo output(shape, 1, DataType::INT32);
        CoreTaskArgs task;
        task.add_output(output);
        // The final output can share only the first producer's slot.
        constexpr int independent = 256;
        const TaskId first = orch.submit_task(kernels, task).task_id();
        ASSERT_TRUE(first.is_valid());
        for (int i = 1; i < independent; ++i)
            ASSERT_TRUE(orch.submit_task(kernels, task).task_id().is_valid());
        task.set_dependencies(&first, 1);
        const TaskId last = orch.submit_task(kernels, task).task_id();
        ASSERT_TRUE(last.is_valid());
        orch.end_scope();

        const auto &sink = orch.sm_header->tasks.storage_at(last.local_id());
        ASSERT_NE(sink.payload.tensor_data(), nullptr);
        ASSERT_EQ(sink.payload.tensor_data()[0].buffer.addr, HEAP_VIRTUAL_BASE + independent * PACKED_OUTPUT_ALIGN);
        simpler::hbg::HeapPlanOptions options;
        options.max_conflict_checks = budget;
        simpler::hbg::HeapPlanStats stats;
        allocations = {0, fail_at};
        bool planned;
        {
            plan_allocations = &allocations;
            RAIIScopeGuard stop([] {
                plan_allocations = nullptr;
            });
            planned =
                simpler::hbg::plan_and_rewrite_host_heap(orch, orch.task_allocator.active_count(), options, &stats);
        }
        ASSERT_TRUE(planned);
        EXPECT_EQ(allocations.failed, fail_at != 0);
        EXPECT_EQ(stats.placement_cache_hit, expect_hit);
        EXPECT_FALSE(stats.fell_back_to_raw);
        EXPECT_EQ(stats.planned_heap_bytes, independent * PACKED_OUTPUT_ALIGN);
        EXPECT_EQ(stats.reused_buffer_count, 1u);
        EXPECT_EQ(sink.payload.tensor_data()[0].buffer.addr, HEAP_VIRTUAL_BASE);
        EXPECT_EQ(reinterpret_cast<uint64_t>(sink.task.packed_buffer_base), HEAP_VIRTUAL_BASE);
    };

    // Warm thread-local scratch and populate the cache. Steady-state hits perform zero
    // allocations; warm misses end with key construction, offset vector, and shared snapshot.
    constexpr uint64_t budget = simpler::hbg::kDefaultHeapPlannerMaxConflictChecks;
    bind(budget, false);
    bind(budget, true);
    EXPECT_EQ(allocations.count, 0u);
    bind(budget + 1, false);
    const size_t miss = allocations.count;
    ASSERT_GE(miss, 3u);
    for (size_t fail_at : {miss - 2, miss - 1, miss}) {
        SCOPED_TRACE(fail_at);
        EXPECT_NO_THROW(bind(budget + 2, false, fail_at));
        bind(budget + 1, true);
    }
    bind(budget + 2, false);
    bind(budget + 2, true);
}
