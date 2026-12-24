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

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <string>
#include <vector>

#include "host/raii_scope_guard.h"
#include "host_build_graph/host/heap_planner.h"
#include "host_build_graph/host/orchestrator.h"
#include "host_build_graph/shared_memory.h"
#include "utils/device_arena.h"
#include "support/shared_memory_fixture.h"

namespace {

struct PlanAllocations {
    size_t count = 0;
    size_t fail_at = 0;
    bool fail_all_after_hit = false;
    bool failed = false;
    const uint64_t *watch_addr = nullptr;
    uint64_t observed_addr = 0;
    bool observed = false;
};
thread_local PlanAllocations *plan_allocations = nullptr;

// Run a single gtest case in a fresh child process so process-static scratch/cache state
// starts empty regardless of --gtest_shuffle or --gtest_repeat. Returns true in the parent
// after asserting child exit code 0, and false in the child so the test body proceeds.
bool run_in_isolated_child(const char *env_flag, const char *gtest_filter) {
    if (std::getenv(env_flag) != nullptr) return false;
    std::string filter_arg = std::string("--gtest_filter=") + gtest_filter;
    const pid_t pid = fork();
    EXPECT_NE(pid, -1);
    if (pid == -1) return true;
    if (pid == 0) {
        setenv(env_flag, "1", 1);
        unsetenv("GTEST_OUTPUT");
        unsetenv("GTEST_REPEAT");
        unsetenv("GTEST_SHUFFLE");
        unsetenv("GTEST_SHARD_INDEX");
        unsetenv("GTEST_TOTAL_SHARDS");
        unsetenv("GTEST_FILTER");
        char exe[] = "/proc/self/exe";
        char repeat[] = "--gtest_repeat=1";
        char *argv[] = {exe, filter_arg.data(), repeat, nullptr};
        execv(exe, argv);
        _exit(127);
    }
    int status = 0;
    pid_t waited = -1;
    do {
        waited = waitpid(pid, &status, 0);
    } while (waited == -1 && errno == EINTR);
    EXPECT_EQ(waited, pid);
    EXPECT_TRUE(WIFEXITED(status)) << "child terminated abnormally with status=" << status;
    if (WIFEXITED(status)) EXPECT_EQ(WEXITSTATUS(status), 0);
    return true;
}

}  // namespace

// Only the calling thread's planner invocation participates in fault injection.
extern "C" void *__real__Znwm(std::size_t bytes);
extern "C" void *__wrap__Znwm(std::size_t bytes) {
    if (plan_allocations != nullptr) {
        if (plan_allocations->fail_all_after_hit && plan_allocations->failed) {
            throw std::bad_alloc();
        }
        if (++plan_allocations->count == plan_allocations->fail_at) {
            if (plan_allocations->watch_addr != nullptr && !plan_allocations->observed) {
                plan_allocations->observed_addr = *plan_allocations->watch_addr;
                plan_allocations->observed = true;
            }
            plan_allocations->failed = true;
            throw std::bad_alloc();
        }
    }
    return __real__Znwm(bytes);
}

TEST(HbgHeapCacheTest, ColdStartScratchReturnNeverAllocates) {
    if (run_in_isolated_child(
            "SIMPLER_HEAP_COLD_START_CHILD", "HbgHeapCacheTest.ColdStartScratchReturnNeverAllocates"
        )) {
        return;
    }

    DeviceArena arena;
    auto *sm = simpler::ut::make_shared_memory(arena, CHIP_DEFAULT_GRAPH_TASKS);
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
    auto *sm = simpler::ut::make_shared_memory(arena, CHIP_DEFAULT_GRAPH_TASKS);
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
    // allocations; warm misses end with 4 cache-publication allocations: key_tasks, key_users,
    // buf_info, and the shared HeapPlacement snapshot.
    // Advance budget per repeat so multi-slot LRU entries from earlier --gtest_repeat passes do not mask misses.
    static uint64_t repeat_epoch = 0;
    const uint64_t budget = simpler::hbg::kDefaultHeapPlannerMaxConflictChecks + (repeat_epoch++) * 8;
    bind(budget, false);
    bind(budget, true);
    EXPECT_EQ(allocations.count, 0u);
    bind(budget + 1, false);
    const size_t miss = allocations.count;
    ASSERT_GE(miss, 4u);
    for (size_t fail_at : {miss - 3, miss - 2, miss - 1, miss}) {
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
    auto *sm = simpler::ut::make_shared_memory(arena, CHIP_DEFAULT_GRAPH_TASKS);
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

TEST(HbgHeapCacheTest, AlternatingShapesHitMultiSlotLruWithZeroAllocations) {
    DeviceArena arena;
    auto *sm = simpler::ut::make_shared_memory(arena, CHIP_DEFAULT_GRAPH_TASKS);
    ASSERT_NE(sm, nullptr);
    OrchestratorState orch{};
    static uint64_t repeat_epoch = 0;
    const uint64_t base_budget = simpler::hbg::kDefaultHeapPlannerMaxConflictChecks + 1000 + (repeat_epoch++) * 16;

    auto run_shape = [&](int extra_tasks, uint64_t budget, bool expect_hit, size_t *alloc_out) {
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
        const int independent = 256 + extra_tasks;
        const TaskId first = orch.submit_task(kernels, task).task_id();
        ASSERT_TRUE(first.is_valid());
        for (int i = 1; i < independent; ++i)
            ASSERT_TRUE(orch.submit_task(kernels, task).task_id().is_valid());
        task.set_dependencies(&first, 1);
        const TaskId last = orch.submit_task(kernels, task).task_id();
        ASSERT_TRUE(last.is_valid());
        orch.end_scope();

        simpler::hbg::HeapPlanOptions options;
        options.max_conflict_checks = budget;
        simpler::hbg::HeapPlanStats stats;
        PlanAllocations allocations{0, 0, false, false};
        bool planned = false;
        {
            plan_allocations = &allocations;
            RAIIScopeGuard stop([] {
                plan_allocations = nullptr;
            });
            planned =
                simpler::hbg::plan_and_rewrite_host_heap(orch, orch.task_allocator.active_count(), options, &stats);
        }
        ASSERT_TRUE(planned);
        EXPECT_EQ(stats.placement_cache_hit, expect_hit);
        EXPECT_FALSE(stats.fell_back_to_raw);
        EXPECT_EQ(stats.planned_heap_bytes, static_cast<uint64_t>(independent) * PACKED_OUTPUT_ALIGN);
        EXPECT_EQ(stats.reused_buffer_count, 1u);
        const auto &sink = orch.sm_header->tasks.storage_at(last.local_id());
        EXPECT_EQ(sink.payload.tensor_data()[0].buffer.addr, HEAP_VIRTUAL_BASE);
        if (alloc_out != nullptr) *alloc_out = allocations.count;
    };

    // Cold-populate 4 distinct shapes (differing task counts & raw heap sizes).
    for (int s = 0; s < 4; ++s) {
        run_shape(s * 3, base_budget + static_cast<uint64_t>(s), false, nullptr);
    }
    // Alternate across all 4 shapes twice: every bind must hit with zero heap allocations.
    for (int round = 0; round < 2; ++round) {
        for (int s = 0; s < 4; ++s) {
            size_t allocs = 999;
            run_shape(s * 3, base_budget + static_cast<uint64_t>(s), true, &allocs);
            EXPECT_EQ(allocs, 0u);
        }
    }
}

TEST(HbgHeapCacheTest, SameHeaderDifferentTopologyRollsBackAndPromotesSecondaryHitToMru) {
    if (run_in_isolated_child(
            "SIMPLER_HEAP_SECONDARY_MRU_CHILD",
            "HbgHeapCacheTest.SameHeaderDifferentTopologyRollsBackAndPromotesSecondaryHitToMru"
        )) {
        return;
    }

    DeviceArena arena;
    auto *sm = simpler::ut::make_shared_memory(arena, CHIP_DEFAULT_GRAPH_TASKS);
    ASSERT_NE(sm, nullptr);
    OrchestratorState orch{};
    constexpr uint64_t shared_budget = simpler::hbg::kDefaultHeapPlannerMaxConflictChecks + 2000;
    constexpr int tail_independent = 256;

    // Topologies A (dep_idx=0) and B (dep_idx=1) share identical (raw_heap_bytes, respect_ed,
    // max_host_bytes, max_conflict_checks, ntasks) and a shared prefix where pre1 reuses pre0's
    // slot (0) before the diverging task c. That forces Pass 1 to speculatively rewrite pre1, p0,
    // and p1 to NON-IDENTITY offsets (0, 1*ALIGN, 2*ALIGN vs raw 1*ALIGN, 2*ALIGN, 3*ALIGN) before
    // fanin[c] diverges, so a secondary hit must roll back Pass-1 writes cleanly before reapplying.
    auto run_pair = [&](int dep_idx, bool expect_hit, size_t *alloc_out) {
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
        const TaskId pre0 = orch.submit_task(kernels, task).task_id();
        ASSERT_TRUE(pre0.is_valid());
        CoreTaskArgs pre1_args;
        pre1_args.add_output(output);
        pre1_args.set_dependencies(&pre0, 1);
        const TaskId pre1 = orch.submit_task(kernels, pre1_args).task_id();
        const TaskId p0 = orch.submit_task(kernels, task).task_id();
        const TaskId p1 = orch.submit_task(kernels, task).task_id();
        ASSERT_TRUE(pre1.is_valid() && p0.is_valid() && p1.is_valid());
        const TaskId dep = (dep_idx == 0) ? p0 : p1;
        CoreTaskArgs consumer;
        consumer.add_output(output);
        consumer.set_dependencies(&dep, 1);
        const TaskId c = orch.submit_task(kernels, consumer).task_id();
        ASSERT_TRUE(c.is_valid());
        for (int i = 0; i < tail_independent; ++i)
            ASSERT_TRUE(orch.submit_task(kernels, task).task_id().is_valid());
        orch.end_scope();

        simpler::hbg::HeapPlanOptions options;
        options.max_conflict_checks = shared_budget;
        simpler::hbg::HeapPlanStats stats;
        PlanAllocations allocations{0, 0, false, false};
        bool planned = false;
        {
            plan_allocations = &allocations;
            RAIIScopeGuard stop([] {
                plan_allocations = nullptr;
            });
            planned =
                simpler::hbg::plan_and_rewrite_host_heap(orch, orch.task_allocator.active_count(), options, &stats);
        }
        ASSERT_TRUE(planned);
        EXPECT_EQ(stats.placement_cache_hit, expect_hit);
        EXPECT_FALSE(stats.fell_back_to_raw);
        EXPECT_EQ(stats.reused_buffer_count, 2u);
        auto expect_task_addr = [&](TaskId tid, uint64_t expected_addr) {
            const auto &st = orch.sm_header->tasks.storage_at(tid.local_id());
            EXPECT_EQ(st.payload.tensor_data()[0].buffer.addr, expected_addr);
            EXPECT_EQ(reinterpret_cast<uint64_t>(st.task.packed_buffer_base), expected_addr);
        };
        expect_task_addr(pre0, HEAP_VIRTUAL_BASE);
        expect_task_addr(pre1, HEAP_VIRTUAL_BASE);
        expect_task_addr(p0, HEAP_VIRTUAL_BASE + PACKED_OUTPUT_ALIGN);
        expect_task_addr(p1, HEAP_VIRTUAL_BASE + 2 * PACKED_OUTPUT_ALIGN);
        expect_task_addr(c, HEAP_VIRTUAL_BASE + static_cast<uint64_t>(1 + dep_idx) * PACKED_OUTPUT_ALIGN);
        if (alloc_out != nullptr) *alloc_out = allocations.count;
    };

    auto run_filler = [&](uint64_t budget, bool expect_hit) {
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
        const TaskId first = orch.submit_task(kernels, task).task_id();
        ASSERT_TRUE(first.is_valid());
        for (int i = 1; i < tail_independent; ++i)
            ASSERT_TRUE(orch.submit_task(kernels, task).task_id().is_valid());
        task.set_dependencies(&first, 1);
        ASSERT_TRUE(orch.submit_task(kernels, task).task_id().is_valid());
        orch.end_scope();
        simpler::hbg::HeapPlanOptions options;
        options.max_conflict_checks = budget;
        simpler::hbg::HeapPlanStats stats;
        ASSERT_TRUE(
            simpler::hbg::plan_and_rewrite_host_heap(orch, orch.task_allocator.active_count(), options, &stats)
        );
        EXPECT_EQ(stats.placement_cache_hit, expect_hit);
    };

    run_pair(0, false, nullptr);
    run_pair(1, false, nullptr);
    for (uint64_t f = 0; f < 14; ++f)
        run_filler(shared_budget + 100 + f, false);

    size_t allocs = 999;
    run_pair(0, true, &allocs);
    EXPECT_EQ(allocs, 0u);

    run_filler(shared_budget + 200, false);
    run_pair(0, true, &allocs);
    EXPECT_EQ(allocs, 0u);
    run_pair(1, false, nullptr);
}

TEST(HbgHeapCacheTest, BoundedLruEvictsLeastRecentlyUsedEntry) {
    if (run_in_isolated_child(
            "SIMPLER_HEAP_LRU_EVICTION_CHILD", "HbgHeapCacheTest.BoundedLruEvictsLeastRecentlyUsedEntry"
        )) {
        return;
    }

    DeviceArena arena;
    auto *sm = simpler::ut::make_shared_memory(arena, CHIP_DEFAULT_GRAPH_TASKS);
    ASSERT_NE(sm, nullptr);
    OrchestratorState orch{};
    constexpr size_t kCacheSlots = 16;
    constexpr uint64_t base_budget = simpler::hbg::kDefaultHeapPlannerMaxConflictChecks + 4000;

    auto run_key = [&](size_t idx, bool expect_hit) {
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
        constexpr int independent = 256;
        const TaskId first = orch.submit_task(kernels, task).task_id();
        ASSERT_TRUE(first.is_valid());
        for (int i = 1; i < independent; ++i)
            ASSERT_TRUE(orch.submit_task(kernels, task).task_id().is_valid());
        task.set_dependencies(&first, 1);
        ASSERT_TRUE(orch.submit_task(kernels, task).task_id().is_valid());
        orch.end_scope();

        simpler::hbg::HeapPlanOptions options;
        options.max_conflict_checks = base_budget + static_cast<uint64_t>(idx);
        simpler::hbg::HeapPlanStats stats;
        ASSERT_TRUE(
            simpler::hbg::plan_and_rewrite_host_heap(orch, orch.task_allocator.active_count(), options, &stats)
        );
        EXPECT_EQ(stats.placement_cache_hit, expect_hit) << "idx=" << idx;
    };

    for (size_t i = 0; i < kCacheSlots; ++i)
        run_key(i, false);
    run_key(0, true);
    run_key(kCacheSlots, false);
    run_key(0, true);
    run_key(kCacheSlots, true);
    run_key(1, false);
}

TEST(HbgHeapCacheTest, ByteCapEvictsLeastRecentlyUsedBeforeSlotLimit) {
    if (run_in_isolated_child(
            "SIMPLER_HEAP_BYTE_CAP_CHILD", "HbgHeapCacheTest.ByteCapEvictsLeastRecentlyUsedBeforeSlotLimit"
        )) {
        return;
    }

    DeviceArena arena;
    auto *sm = simpler::ut::make_shared_memory(arena, CHIP_DEFAULT_GRAPH_TASKS);
    ASSERT_NE(sm, nullptr);
    OrchestratorState orch{};
    constexpr uint64_t base_budget = simpler::hbg::kDefaultHeapPlannerMaxConflictChecks + 6000;

    // Each graph has 7,000 tasks in a sequential chain with 120 explicit fanin edges per task
    // after the warm prefix: ~826k fanin edges -> ~3.42 MiB retained snapshot (< 4 MiB single-entry cap).
    // Five entries (~17.1 MiB) exceed the 16 MiB total cache byte cap well before the 16-slot limit.
    auto run_large_entry = [&](uint64_t idx, bool expect_hit) {
        ASSERT_TRUE(orch.init(
            sm->sm_base, reinterpret_cast<void *>(HEAP_VIRTUAL_BASE), MAX_HEAP_CAPACITY, CHIP_DEFAULT_GRAPH_TASKS
        ));
        orch.begin_scope();
        MixedKernels kernels{};
        kernels.aiv0_kernel_id = 0;
        uint32_t shape[] = {16};
        TensorCreateInfo output(shape, 1, DataType::INT32);
        constexpr int kTasks = 7000;
        constexpr int kFaninWindow = 120;
        std::vector<TaskId> tids;
        tids.reserve(kTasks);
        for (int i = 0; i < kTasks; ++i) {
            CoreTaskArgs task;
            task.add_output(output);
            if (i >= kFaninWindow) {
                task.set_dependencies(tids.data() + (i - kFaninWindow), kFaninWindow);
            } else if (i > 0) {
                task.set_dependencies(tids.data() + (i - 1), 1);
            }
            const TaskId tid = orch.submit_task(kernels, task).task_id();
            ASSERT_TRUE(tid.is_valid()) << "task " << i;
            tids.push_back(tid);
        }
        orch.end_scope();

        simpler::hbg::HeapPlanOptions options;
        options.max_conflict_checks = base_budget + idx;
        simpler::hbg::HeapPlanStats stats;
        ASSERT_TRUE(
            simpler::hbg::plan_and_rewrite_host_heap(orch, orch.task_allocator.active_count(), options, &stats)
        );
        EXPECT_FALSE(stats.fell_back_to_raw);
        EXPECT_EQ(stats.placement_cache_hit, expect_hit) << "idx=" << idx;
    };

    for (uint64_t i = 0; i < 4; ++i)
        run_large_entry(i, false);
    run_large_entry(0, true);
    for (uint64_t i = 2; i < 4; ++i)
        run_large_entry(i, true);

    run_large_entry(4, false);
    run_large_entry(0, true);
    run_large_entry(4, true);
    run_large_entry(1, false);
}

TEST(HbgHeapCacheTest, SingleEntryByteLimitUsesUnifiedSnapshotAccounting) {
    if (run_in_isolated_child(
            "SIMPLER_HEAP_SINGLE_ENTRY_CAP_CHILD", "HbgHeapCacheTest.SingleEntryByteLimitUsesUnifiedSnapshotAccounting"
        )) {
        return;
    }

    DeviceArena arena;
    auto *sm = simpler::ut::make_shared_memory(arena, CHIP_DEFAULT_GRAPH_TASKS);
    ASSERT_NE(sm, nullptr);
    OrchestratorState orch{};
    constexpr int kTasks = 8500;
    constexpr int kMaxFanin = 120;
    constexpr uint64_t base_budget = simpler::hbg::kDefaultHeapPlannerMaxConflictChecks + 7000;

    // With kTasks = 8500 (nbufs = 8500, flat_users = 8500):
    //   task headers + users = (8500 + 8500) * 4 = 68,000 bytes
    //   per-buffer CachedBufferInfo = 8500 * 32 = 272,000 bytes
    //   base excluding sizeof(HeapPlacement) = 340,000 bytes.
    // Adding 963,576 int32 fanin words reaches exactly 4,194,304 bytes (4 MiB) before sizeof(HeapPlacement),
    // so unified accounting must reject it; 963,500 fanin words stays within 4 MiB including
    // sizeof(HeapPlacement) and must be admitted and hit with zero allocations.
    auto run_with_fanins = [&](size_t target_fanins, uint64_t budget, bool expect_hit, size_t *alloc_out) {
        ASSERT_TRUE(orch.init(
            sm->sm_base, reinterpret_cast<void *>(HEAP_VIRTUAL_BASE), MAX_HEAP_CAPACITY, CHIP_DEFAULT_GRAPH_TASKS
        ));
        orch.begin_scope();
        MixedKernels kernels{};
        kernels.aiv0_kernel_id = 0;
        uint32_t shape[] = {16};
        TensorCreateInfo output(shape, 1, DataType::INT32);
        std::vector<TaskId> tids;
        tids.reserve(kTasks);
        size_t extra_remaining = target_fanins - static_cast<size_t>(kTasks - 1);
        for (int i = 0; i < kTasks; ++i) {
            CoreTaskArgs task;
            task.add_output(output);
            if (i > 0) {
                const size_t max_extra = static_cast<size_t>(std::min(i - 1, kMaxFanin - 1));
                const size_t take_extra = std::min(max_extra, extra_remaining);
                extra_remaining -= take_extra;
                const int dep_count = 1 + static_cast<int>(take_extra);
                task.set_dependencies(tids.data() + (i - dep_count), static_cast<size_t>(dep_count));
            }
            const TaskId tid = orch.submit_task(kernels, task).task_id();
            ASSERT_TRUE(tid.is_valid()) << "task " << i;
            tids.push_back(tid);
        }
        ASSERT_EQ(extra_remaining, 0u);
        orch.end_scope();

        simpler::hbg::HeapPlanOptions options;
        options.max_conflict_checks = budget;
        simpler::hbg::HeapPlanStats stats;
        PlanAllocations allocations{0, 0, false, false};
        bool planned = false;
        {
            plan_allocations = &allocations;
            RAIIScopeGuard stop([] {
                plan_allocations = nullptr;
            });
            planned =
                simpler::hbg::plan_and_rewrite_host_heap(orch, orch.task_allocator.active_count(), options, &stats);
        }
        ASSERT_TRUE(planned);
        EXPECT_FALSE(stats.fell_back_to_raw);
        EXPECT_EQ(stats.placement_cache_hit, expect_hit) << "target_fanins=" << target_fanins;
        if (alloc_out != nullptr) *alloc_out = allocations.count;
    };

    // Over 4 MiB once sizeof(HeapPlacement) is included: never cached.
    run_with_fanins(963576, base_budget, false, nullptr);
    run_with_fanins(963576, base_budget, false, nullptr);

    // Just below 4 MiB including sizeof(HeapPlacement): admitted and hits with zero allocations.
    size_t allocs = 999;
    run_with_fanins(963500, base_budget + 1, false, nullptr);
    run_with_fanins(963500, base_budget + 1, true, &allocs);
    EXPECT_EQ(allocs, 0u);
}

TEST(HbgHeapCacheTest, WarmGraphCacheHitPerformsZeroHeapAllocations) {
    if (run_in_isolated_child(
            "SIMPLER_HEAP_GRAPH_ZERO_ALLOC_CHILD", "HbgHeapCacheTest.WarmGraphCacheHitPerformsZeroHeapAllocations"
        )) {
        return;
    }

    DeviceArena arena;
    auto *sm = simpler::ut::make_shared_memory(arena, CHIP_DEFAULT_GRAPH_TASKS);
    ASSERT_NE(sm, nullptr);
    OrchestratorState orch{};
    constexpr uint64_t kBufferBytes = PACKED_OUTPUT_ALIGN;
    constexpr uint64_t base_budget = simpler::hbg::kDefaultHeapPlannerMaxConflictChecks + 8000;

    auto run_graph_bind = [&](bool with_tail_consumer, uint64_t budget, bool expect_hit, size_t *alloc_out) {
        ASSERT_TRUE(orch.init(
            sm->sm_base, reinterpret_cast<void *>(HEAP_VIRTUAL_BASE), MAX_HEAP_CAPACITY, CHIP_DEFAULT_GRAPH_TASKS
        ));
        orch.begin_scope();
        MixedKernels kernels{};
        kernels.aiv0_kernel_id = 0;
        uint32_t shape[] = {16};
        TensorCreateInfo output(shape, 1, DataType::INT32);

        CoreTaskArgs prod_args;
        prod_args.add_output(output);
        auto pre0 = orch.submit_task(kernels, prod_args);
        ASSERT_TRUE(pre0.task_id().is_valid());
        CoreTaskArgs pre1_args;
        pre1_args.add_output(output);
        TaskId pre0_id = pre0.task_id();
        pre1_args.set_dependencies(&pre0_id, 1);
        auto pre1 = orch.submit_task(kernels, pre1_args);
        ASSERT_TRUE(pre1.task_id().is_valid());

        auto pre1_ref = pre1.get_ref(0);
        CoreTaskArgs g_args;
        g_args.add_input(pre1_ref);
        TaskId pre1_id = pre1.task_id();
        g_args.set_dependencies(&pre1_id, 1);
        auto g0 = orch.submit_task(kernels, g_args);
        ASSERT_TRUE(g0.task_id().is_valid());

        TaskId consumer_id{};
        if (with_tail_consumer) {
            CoreTaskArgs c_args;
            c_args.add_input(pre1_ref);
            c_args.add_output(output);
            TaskId g0_id = g0.task_id();
            c_args.set_dependencies(&g0_id, 1);
            consumer_id = orch.submit_task(kernels, c_args).task_id();
            ASSERT_TRUE(consumer_id.is_valid());
        }

        for (int i = 0; i < 256; ++i)
            ASSERT_TRUE(orch.submit_task(kernels, prod_args).task_id().is_valid());

        auto g1 = orch.submit_task(kernels, g_args);
        ASSERT_TRUE(g1.task_id().is_valid());
        orch.end_scope();

        // Reserve tail-allocated execution storage for both Graph shells and one shared packed output range.
        void *g0_exec_base = nullptr;
        void *g0_exec_end = nullptr;
        void *g1_exec_base = nullptr;
        void *g1_exec_end = nullptr;
        void *shared_base = nullptr;
        void *shared_end = nullptr;
        ASSERT_TRUE(
            orch.task_allocator.reserve_deferred_heap(static_cast<int32_t>(kBufferBytes), &g0_exec_base, &g0_exec_end)
        );
        ASSERT_TRUE(
            orch.task_allocator.reserve_deferred_heap(static_cast<int32_t>(kBufferBytes), &g1_exec_base, &g1_exec_end)
        );
        ASSERT_TRUE(
            orch.task_allocator.reserve_deferred_heap(static_cast<int32_t>(2 * kBufferBytes), &shared_base, &shared_end)
        );

        auto &g0_entry = orch.sm_header->tasks.storage_at(g0.task_id().local_id());
        g0_entry.slot.task_kind = TaskKind::GRAPH;
        g0_entry.task.graph_execution_address = reinterpret_cast<uint64_t>(g0_exec_base);
        g0_entry.task.graph_execution_bytes = kBufferBytes;
        g0_entry.task.packed_buffer_base = shared_base;
        g0_entry.task.packed_buffer_end = shared_end;

        auto &g1_entry = orch.sm_header->tasks.storage_at(g1.task_id().local_id());
        g1_entry.slot.task_kind = TaskKind::GRAPH;
        g1_entry.task.graph_execution_address = reinterpret_cast<uint64_t>(g1_exec_base);
        g1_entry.task.graph_execution_bytes = kBufferBytes;
        g1_entry.task.packed_buffer_base = shared_base;
        g1_entry.task.packed_buffer_end = shared_end;

        if (with_tail_consumer) {
            auto &c_entry = orch.sm_header->tasks.storage_at(consumer_id.local_id());
            c_entry.payload.tensor_data()[0].buffer.addr = reinterpret_cast<uint64_t>(shared_base) + 64;
            c_entry.payload.tensor_data()[0].owner_task_id = g0.task_id();
        }

        simpler::hbg::HeapPlanOptions options;
        options.max_conflict_checks = budget;
        simpler::hbg::HeapPlanStats stats;
        PlanAllocations allocations{0, 0, false, false};
        bool planned = false;
        {
            plan_allocations = &allocations;
            RAIIScopeGuard stop([] {
                plan_allocations = nullptr;
            });
            planned =
                simpler::hbg::plan_and_rewrite_host_heap(orch, orch.task_allocator.active_count(), options, &stats);
        }
        ASSERT_TRUE(planned);
        EXPECT_FALSE(stats.fell_back_to_raw);
        EXPECT_EQ(stats.placement_cache_hit, expect_hit);
        EXPECT_EQ(stats.planned_heap_bytes, stats.raw_heap_bytes - kBufferBytes);
        const auto &pre0_st = orch.sm_header->tasks.storage_at(pre0.task_id().local_id());
        const auto &pre1_st = orch.sm_header->tasks.storage_at(pre1.task_id().local_id());
        EXPECT_EQ(pre0_st.payload.tensor_data()[0].buffer.addr, pre1_st.payload.tensor_data()[0].buffer.addr);
        EXPECT_EQ(g0_entry.task.packed_buffer_base, g1_entry.task.packed_buffer_base);
        EXPECT_EQ(g0_entry.task.packed_buffer_end, g1_entry.task.packed_buffer_end);
        EXPECT_EQ(g0_entry.payload.tensor_data()[0].buffer.addr, pre1_st.payload.tensor_data()[0].buffer.addr);
        EXPECT_EQ(g1_entry.payload.tensor_data()[0].buffer.addr, pre1_st.payload.tensor_data()[0].buffer.addr);
        if (with_tail_consumer) {
            const auto &c_entry = orch.sm_header->tasks.storage_at(consumer_id.local_id());
            EXPECT_EQ(
                c_entry.payload.tensor_data()[0].buffer.addr,
                reinterpret_cast<uint64_t>(g0_entry.task.packed_buffer_base) + 64
            );
        }
        if (alloc_out != nullptr) *alloc_out = allocations.count;
    };

    // Speculative Pass-1 hit path (no tail-output tensor references).
    run_graph_bind(false, base_budget, false, nullptr);
    size_t allocs = 999;
    run_graph_bind(false, base_budget, true, &allocs);
    EXPECT_EQ(allocs, 0u);

    // Speculative Pass-1 hit path with deferred Graph tail-output consumer.
    run_graph_bind(true, base_budget + 1, false, nullptr);
    allocs = 999;
    run_graph_bind(true, base_budget + 1, true, &allocs);
    EXPECT_EQ(allocs, 0u);
}

TEST(HbgHeapCacheTest, WarmShuffledIndirectInputHitsPerformZeroHeapAllocations) {
    if (run_in_isolated_child(
            "SIMPLER_HEAP_INDIRECT_ZERO_ALLOC_CHILD",
            "HbgHeapCacheTest.WarmShuffledIndirectInputHitsPerformZeroHeapAllocations"
        )) {
        return;
    }

    DeviceArena arena;
    auto *sm = simpler::ut::make_shared_memory(arena, CHIP_DEFAULT_GRAPH_TASKS);
    ASSERT_NE(sm, nullptr);
    OrchestratorState orch{};
    constexpr uint64_t base_budget = simpler::hbg::kDefaultHeapPlannerMaxConflictChecks + 9000;

    auto run_indirect_bind = [&](bool swap_last_source, bool expect_hit, size_t *alloc_out) {
        ASSERT_TRUE(orch.init(
            sm->sm_base, reinterpret_cast<void *>(HEAP_VIRTUAL_BASE), MAX_HEAP_CAPACITY, CHIP_DEFAULT_GRAPH_TASKS
        ));
        orch.begin_scope();
        MixedKernels kernels{};
        kernels.aiv0_kernel_id = 0;
        uint32_t shape[] = {16};
        TensorCreateInfo output(shape, 1, DataType::INT32);
        CoreTaskArgs prod_args;
        prod_args.add_output(output);
        std::vector<TaskOutputTensors> tasks;
        tasks.reserve(264);
        tasks.push_back(orch.submit_task(kernels, prod_args));
        const TaskId t0_id = tasks[0].task_id();
        for (int i = 1; i < 260; ++i) {
            CoreTaskArgs args;
            args.add_output(output);
            // Make t1 and all indirect consumers (tasks[20..51]) depend on t0 so t1 reuses t0's slot,
            // shifting t1..t4 to non-identity addresses and proving indirect views actively relocate.
            if (i == 1 || (i >= 20 && i < 52)) args.set_dependencies(&t0_id, 1);
            tasks.push_back(orch.submit_task(kernels, args));
        }
        orch.end_scope();

        uint64_t table[32]{};
        uint64_t raw_views[32]{};
        for (int k = 0; k < 32; ++k) {
            const int slot_idx = (k * 13 + 5) & 31;  // Shuffled non-monotonic slots.
            const int src_idx = (k == 31 && swap_last_source) ? 4 : ((k % 3) + 1);
            const uint64_t view_addr =
                (k == 15) ? 0x20000ULL : tasks[static_cast<size_t>(src_idx)].get_ref(0).buffer.addr;
            raw_views[k] = view_addr;
            orch.indirect_inputs.push_back(
                {&table[slot_idx], view_addr, tasks[static_cast<size_t>(20 + k)].task_id().local_id(), UINT32_MAX}
            );
        }

        simpler::hbg::HeapPlanOptions options;
        options.max_conflict_checks = base_budget;
        simpler::hbg::HeapPlanStats stats;
        PlanAllocations allocations{0, 0, false, false};
        bool planned = false;
        {
            plan_allocations = &allocations;
            RAIIScopeGuard stop([] {
                plan_allocations = nullptr;
            });
            planned =
                simpler::hbg::plan_and_rewrite_host_heap(orch, orch.task_allocator.active_count(), options, &stats);
        }
        ASSERT_TRUE(planned);
        EXPECT_FALSE(stats.fell_back_to_raw);
        EXPECT_EQ(stats.placement_cache_hit, expect_hit);
        const uint64_t t0_addr = orch.sm_header->tasks.storage_at(0).payload.tensor_data()[0].buffer.addr;
        const uint64_t t1_addr = orch.sm_header->tasks.storage_at(1).payload.tensor_data()[0].buffer.addr;
        EXPECT_EQ(t1_addr, t0_addr);
        EXPECT_NE(t1_addr, raw_views[0]);
        for (int k = 0; k < 32; ++k) {
            if (k == 15) {
                EXPECT_EQ(orch.indirect_inputs[static_cast<size_t>(k)].view_address, 0x20000ULL);
            } else {
                const int src_idx = (k == 31 && swap_last_source) ? 4 : ((k % 3) + 1);
                const uint64_t expected_addr =
                    orch.sm_header->tasks.storage_at(src_idx).payload.tensor_data()[0].buffer.addr;
                EXPECT_EQ(orch.indirect_inputs[static_cast<size_t>(k)].view_address, expected_addr);
                EXPECT_NE(orch.indirect_inputs[static_cast<size_t>(k)].view_address, raw_views[k]);
            }
        }
        if (alloc_out != nullptr) *alloc_out = allocations.count;
    };

    // Populate both same-header indirect variants so scratch reaches steady-state capacity.
    run_indirect_bind(false, false, nullptr);
    run_indirect_bind(true, false, nullptr);

    // Warm MRU hit and warm same-header secondary hit must both perform zero heap allocations.
    size_t allocs = 999;
    run_indirect_bind(true, true, &allocs);
    EXPECT_EQ(allocs, 0u);

    allocs = 999;
    run_indirect_bind(false, true, &allocs);
    EXPECT_EQ(allocs, 0u);

    allocs = 999;
    run_indirect_bind(true, true, &allocs);
    EXPECT_EQ(allocs, 0u);
}

TEST(HbgHeapCacheTest, SpeculativeRollbackPreservesOriginalAddressesOnBadAlloc) {
    if (run_in_isolated_child(
            "SIMPLER_HEAP_SPEC_OOM_ROLLBACK_CHILD",
            "HbgHeapCacheTest.SpeculativeRollbackPreservesOriginalAddressesOnBadAlloc"
        )) {
        return;
    }

    DeviceArena arena;
    auto *sm = simpler::ut::make_shared_memory(arena, CHIP_DEFAULT_GRAPH_TASKS);
    ASSERT_NE(sm, nullptr);
    OrchestratorState orch{};
    constexpr uint64_t kBufferBytes = PACKED_OUTPUT_ALIGN;
    constexpr uint64_t base_budget = simpler::hbg::kDefaultHeapPlannerMaxConflictChecks + 9500;

    auto build_graph = [&](bool with_many_tail_refs) {
        ASSERT_TRUE(orch.init(
            sm->sm_base, reinterpret_cast<void *>(HEAP_VIRTUAL_BASE), MAX_HEAP_CAPACITY, CHIP_DEFAULT_GRAPH_TASKS
        ));
        orch.begin_scope();
        MixedKernels kernels{};
        kernels.aiv0_kernel_id = 0;
        uint32_t shape[] = {16};
        TensorCreateInfo output(shape, 1, DataType::INT32);
        CoreTaskArgs prod_args;
        prod_args.add_output(output);
        auto pre0 = orch.submit_task(kernels, prod_args);
        CoreTaskArgs pre1_args;
        pre1_args.add_output(output);
        TaskId pre0_id = pre0.task_id();
        pre1_args.set_dependencies(&pre0_id, 1);
        auto pre1 = orch.submit_task(kernels, pre1_args);
        CoreTaskArgs g0_args;
        g0_args.add_input(pre1.get_ref(0));
        auto g0 = orch.submit_task(kernels, g0_args);
        std::vector<TaskId> tail_readers;
        CoreTaskArgs reader_args;
        reader_args.add_input(pre1.get_ref(0));
        reader_args.add_output(output);
        for (int i = 0; i < 256; ++i) {
            auto r = orch.submit_task(kernels, i < 64 ? reader_args : prod_args);
            if (with_many_tail_refs && i < 64) tail_readers.push_back(r.task_id());
        }
        orch.end_scope();

        void *exec_base = nullptr;
        void *exec_end = nullptr;
        void *out_base = nullptr;
        void *out_end = nullptr;
        ASSERT_TRUE(
            orch.task_allocator.reserve_deferred_heap(static_cast<int32_t>(kBufferBytes), &exec_base, &exec_end)
        );
        ASSERT_TRUE(
            orch.task_allocator.reserve_deferred_heap(static_cast<int32_t>(2 * kBufferBytes), &out_base, &out_end)
        );
        auto &g0_st = orch.sm_header->tasks.storage_at(g0.task_id().local_id());
        g0_st.slot.task_kind = TaskKind::GRAPH;
        g0_st.task.graph_execution_address = reinterpret_cast<uint64_t>(exec_base);
        g0_st.task.graph_execution_bytes = kBufferBytes;
        g0_st.task.packed_buffer_base = out_base;
        g0_st.task.packed_buffer_end = out_end;

        for (TaskId tid : tail_readers) {
            auto &st = orch.sm_header->tasks.storage_at(tid.local_id());
            st.payload.tensor_data()[0].buffer.addr = reinterpret_cast<uint64_t>(out_base);
            st.payload.tensor_data()[0].owner_task_id = g0.task_id();
        }
    };

    // Warm the cache with zero tail refs so tail_rewrites/tail_users start with 0 capacity,
    // while pre1 reuses pre0's slot (non-identity speculative rewrite!).
    simpler::hbg::HeapPlanOptions options;
    options.max_conflict_checks = base_budget;
    simpler::hbg::HeapPlanStats stats;
    build_graph(false);
    ASSERT_TRUE(simpler::hbg::plan_and_rewrite_host_heap(orch, orch.task_allocator.active_count(), options, &stats));
    const uint64_t planned_pre0 = orch.sm_header->tasks.storage_at(0).payload.tensor_data()[0].buffer.addr;
    const uint64_t planned_pre1 = orch.sm_header->tasks.storage_at(1).payload.tensor_data()[0].buffer.addr;
    EXPECT_EQ(planned_pre1, planned_pre0);
    EXPECT_NE(planned_pre1, HEAP_VIRTUAL_BASE + kBufferBytes);

    // Now build same-header graph with 64 tail refs and fail the very first allocation (tail_rewrites growth)
    // AFTER pre0 and pre1 have been speculatively rewritten. Every original tensor address must be restored.
    build_graph(true);
    const int32_t total_tasks = orch.task_allocator.active_count();
    std::vector<std::vector<uint64_t>> orig_addrs(static_cast<size_t>(total_tasks));
    for (int32_t i = 0; i < total_tasks; ++i) {
        const auto &payload = orch.sm_header->tasks.storage_at(i).payload;
        orig_addrs[static_cast<size_t>(i)].reserve(static_cast<size_t>(payload.tensor_count));
        for (int32_t j = 0; j < payload.tensor_count; ++j) {
            orig_addrs[static_cast<size_t>(i)].push_back(payload.tensor_data()[j].buffer.addr);
        }
    }
    ASSERT_EQ(orig_addrs[1][0], HEAP_VIRTUAL_BASE + kBufferBytes);

    PlanAllocations allocations{0, 1, true, false};
    allocations.watch_addr = &orch.sm_header->tasks.storage_at(1).payload.tensor_data()[0].buffer.addr;
    bool threw = false;
    {
        plan_allocations = &allocations;
        RAIIScopeGuard stop([] {
            plan_allocations = nullptr;
        });
        try {
            simpler::hbg::plan_and_rewrite_host_heap(orch, total_tasks, options, &stats);
        } catch (const std::bad_alloc &) {
            threw = true;
        }
    }
    EXPECT_TRUE(threw);
    EXPECT_TRUE(allocations.failed);
    // Confirm the fault fired AFTER pre1 had already been speculatively rewritten to its cached offset,
    // proving rollback actively undid the speculative write rather than throwing before Pass 1 wrote anything.
    EXPECT_TRUE(allocations.observed);
    EXPECT_EQ(allocations.observed_addr, planned_pre1);
    EXPECT_NE(allocations.observed_addr, orig_addrs[1][0]);
    for (int32_t i = 0; i < total_tasks; ++i) {
        const auto &payload = orch.sm_header->tasks.storage_at(i).payload;
        for (int32_t j = 0; j < payload.tensor_count; ++j) {
            EXPECT_EQ(payload.tensor_data()[j].buffer.addr, orig_addrs[static_cast<size_t>(i)][static_cast<size_t>(j)])
                << "task=" << i << " tensor=" << j << " leaked speculative write after bad_alloc";
        }
    }
}
