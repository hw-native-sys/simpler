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
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <vector>

#include "host/raii_scope_guard.h"
#include "host_build_graph/host/heap_planner.h"
#include "host_build_graph/host/orchestrator.h"
#include "host_build_graph/shared_memory.h"
#include "utils/device_arena.h"

namespace {

struct PlanAllocations {
    size_t count = 0;
    size_t fail_at = 0;
    bool fail_all_after_hit = false;
    bool failed = false;
};
thread_local PlanAllocations *plan_allocations = nullptr;

}  // namespace

// Only the calling thread's planner invocation participates in fault injection.
extern "C" void *__real__Znwm(std::size_t bytes);
extern "C" void *__wrap__Znwm(std::size_t bytes) {
    if (plan_allocations != nullptr) {
        if (plan_allocations->fail_all_after_hit && plan_allocations->failed) {
            throw std::bad_alloc();
        }
        if (++plan_allocations->count == plan_allocations->fail_at) {
            plan_allocations->failed = true;
            throw std::bad_alloc();
        }
    }
    return __real__Znwm(bytes);
}

TEST(HbgHeapCacheTest, ColdStartScratchReturnNeverAllocates) {
    constexpr const char *kChildEnv = "SIMPLER_HEAP_COLD_START_CHILD";
    if (std::getenv(kChildEnv) == nullptr) {
        // Isolate the cold-start pool check in a fresh child process so --gtest_shuffle
        // and --gtest_repeat cannot pre-warm the process-static scratch pool.
        const pid_t pid = fork();
        ASSERT_NE(pid, -1);
        if (pid == 0) {
            setenv(kChildEnv, "1", 1);
            unsetenv("GTEST_OUTPUT");
            unsetenv("GTEST_REPEAT");
            unsetenv("GTEST_SHUFFLE");
            unsetenv("GTEST_SHARD_INDEX");
            unsetenv("GTEST_TOTAL_SHARDS");
            unsetenv("GTEST_FILTER");
            char exe[] = "/proc/self/exe";
            char filter[] = "--gtest_filter=HbgHeapCacheTest.ColdStartScratchReturnNeverAllocates";
            char repeat[] = "--gtest_repeat=1";
            char *argv[] = {exe, filter, repeat, nullptr};
            execv(exe, argv);
            _exit(127);
        }
        int status = 0;
        pid_t waited = -1;
        do {
            waited = waitpid(pid, &status, 0);
        } while (waited == -1 && errno == EINTR);
        ASSERT_EQ(waited, pid);
        ASSERT_TRUE(WIFEXITED(status)) << "child terminated abnormally with status=" << status;
        EXPECT_EQ(WEXITSTATUS(status), 0);
        return;
    }

    DeviceArena arena;
    auto *sm = SharedMemoryHandle::create_and_init_default(arena);
    ASSERT_NE(sm, nullptr);
    OrchestratorState orch{};
    ASSERT_TRUE(
        orch.init(sm->sm_base, reinterpret_cast<void *>(HEAP_VIRTUAL_BASE), MAX_HEAP_CAPACITY, CHIP_DEFAULT_GRAPH_TASKS)
    );
    orch.begin_scope();
    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 0;
    uint32_t shape[] = {16};
    TensorCreateInfo output(shape, 1, DataType::INT32);
    CoreTaskArgs task;
    task.add_output(output);
    ASSERT_TRUE(orch.submit_task(kernels, task).task_id().is_valid());
    orch.end_scope();

    // Alloc #1 constructs the cold-start HeapPlanScratch; alloc #2 fails and keeps failing
    // during stack unwinding so returning the lease to the empty fixed-slot pool must not
    // allocate (otherwise noexcept destruction would call std::terminate).
    PlanAllocations allocations{0, 2, true, false};
    simpler::hbg::HeapPlanOptions options;
    simpler::hbg::HeapPlanStats stats;
    bool threw = false;
    {
        plan_allocations = &allocations;
        RAIIScopeGuard stop([] {
            plan_allocations = nullptr;
        });
        try {
            simpler::hbg::plan_and_rewrite_host_heap(orch, orch.task_allocator.active_count(), options, &stats);
        } catch (const std::bad_alloc &) {
            threw = true;
        }
    }
    EXPECT_TRUE(threw);
    EXPECT_TRUE(allocations.failed);
    EXPECT_EQ(allocations.count, 2u);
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
        allocations = {0, fail_at, false, false};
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

    // Warm the shared scratch pool and populate the cache. Steady-state hits perform zero
    // allocations; warm misses end with 5 cache-publication allocations: key, offsets,
    // old_vaddrs, live_mask, and the shared HeapPlacement snapshot.
    constexpr uint64_t budget = simpler::hbg::kDefaultHeapPlannerMaxConflictChecks;
    bind(budget, false);
    bind(budget, true);
    EXPECT_EQ(allocations.count, 0u);
    bind(budget + 1, false);
    const size_t miss = allocations.count;
    ASSERT_GE(miss, 5u);
    for (size_t fail_at : {miss - 4, miss - 3, miss - 2, miss - 1, miss}) {
        SCOPED_TRACE(fail_at);
        EXPECT_NO_THROW(bind(budget + 2, false, fail_at));
        bind(budget + 1, true);
        EXPECT_EQ(allocations.count, 0u);
    }
    bind(budget + 2, false);
    bind(budget + 2, true);
    EXPECT_EQ(allocations.count, 0u);
}

TEST(HbgHeapCacheTest, InvalidFaninRollsBackSpeculativeRewrites) {
    DeviceArena arena;
    auto *sm = SharedMemoryHandle::create_and_init_default(arena);
    ASSERT_NE(sm, nullptr);
    OrchestratorState orch{};
    constexpr int tail_independent = 256;

    auto build_graph = [&]() -> TaskId {
        EXPECT_TRUE(orch.init(
            sm->sm_base, reinterpret_cast<void *>(HEAP_VIRTUAL_BASE), MAX_HEAP_CAPACITY, CHIP_DEFAULT_GRAPH_TASKS
        ));
        orch.begin_scope();
        MixedKernels kernels{};
        kernels.aiv0_kernel_id = 0;
        uint32_t shape[] = {16};
        TensorCreateInfo output(shape, 1, DataType::INT32);

        CoreTaskArgs producer;
        producer.add_output(output);
        const TaskId first = orch.submit_task(kernels, producer).task_id();
        EXPECT_TRUE(first.is_valid());

        // Task 1 depends on task 0, so its output reuses task 0's slot (HEAP_VIRTUAL_BASE)
        // during speculative pass-1 rewriting on a matching prefix.
        CoreTaskArgs consumer;
        consumer.add_output(output);
        consumer.set_dependencies(&first, 1);
        const TaskId second = orch.submit_task(kernels, consumer).task_id();
        EXPECT_TRUE(second.is_valid());

        CoreTaskArgs indep;
        indep.add_output(output);
        for (int i = 0; i < tail_independent; ++i)
            EXPECT_TRUE(orch.submit_task(kernels, indep).task_id().is_valid());

        CoreTaskArgs final_task;
        final_task.add_output(output);
        final_task.set_dependencies(&second, 1);
        const TaskId last = orch.submit_task(kernels, final_task).task_id();
        EXPECT_TRUE(last.is_valid());
        orch.end_scope();
        return last;
    };

    // Warm the placement cache (may already hit under --gtest_repeat), then confirm a second
    // valid bind hits so the corrupted-fanin bind below exercises speculative pass-1 rewriting.
    simpler::hbg::HeapPlanOptions options;
    simpler::hbg::HeapPlanStats stats;
    build_graph();
    ASSERT_TRUE(simpler::hbg::plan_and_rewrite_host_heap(orch, orch.task_allocator.active_count(), options, &stats));
    EXPECT_EQ(orch.sm_header->tasks.storage_at(1).payload.tensor_data()[0].buffer.addr, HEAP_VIRTUAL_BASE);

    stats = {};
    build_graph();
    ASSERT_TRUE(simpler::hbg::plan_and_rewrite_host_heap(orch, orch.task_allocator.active_count(), options, &stats));
    EXPECT_TRUE(stats.placement_cache_hit);
    EXPECT_EQ(orch.sm_header->tasks.storage_at(1).payload.tensor_data()[0].buffer.addr, HEAP_VIRTUAL_BASE);

    // Rebuild the same graph, record original tensor addresses, then corrupt the final task's
    // fanin to a self-edge (p == i). Earlier tasks were speculatively rewritten before the
    // failure and must be completely restored.
    const TaskId last = build_graph();
    const int32_t total_tasks = orch.task_allocator.active_count();
    std::vector<uint64_t> original_addrs(static_cast<size_t>(total_tasks));
    for (int32_t i = 0; i < total_tasks; ++i) {
        original_addrs[static_cast<size_t>(i)] =
            orch.sm_header->tasks.storage_at(i).payload.tensor_data()[0].buffer.addr;
    }
    ASSERT_EQ(original_addrs[1], HEAP_VIRTUAL_BASE + PACKED_OUTPUT_ALIGN);
    auto &last_payload = orch.sm_header->tasks.storage_at(last.local_id()).payload;
    ASSERT_EQ(last_payload.fanin_count, 1);
    last_payload.fanin_data()[0] = last.local_id();

    EXPECT_FALSE(simpler::hbg::plan_and_rewrite_host_heap(orch, total_tasks, options, &stats));
    for (int32_t i = 0; i < total_tasks; ++i) {
        EXPECT_EQ(
            orch.sm_header->tasks.storage_at(i).payload.tensor_data()[0].buffer.addr,
            original_addrs[static_cast<size_t>(i)]
        ) << "task "
          << i << " left mutated after planning failure";
    }
}
