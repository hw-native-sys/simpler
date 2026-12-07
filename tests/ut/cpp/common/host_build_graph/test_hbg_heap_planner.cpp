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

#include <cstdint>
#include <initializer_list>

#include "host_build_graph/host/heap_planner.h"
#include "host_build_graph/host/orchestrator.h"
#include "host_build_graph/shared_memory.h"
#include "utils/device_arena.h"

namespace {

using simpler::hbg::HeapPlanOptions;
using simpler::hbg::HeapPlanStats;
using simpler::hbg::Tensor;

constexpr uint64_t kBufferBytes = PACKED_OUTPUT_ALIGN;

class HbgHeapPlannerTest : public ::testing::Test {
protected:
    DeviceArena arena;
    OrchestratorState orch{};
    uint32_t shape[1]{16};
    TensorCreateInfo output{shape, 1, DataType::INT32};

    void SetUp() override {
        auto *sm = SharedMemoryHandle::create_and_init_default(arena);
        ASSERT_NE(sm, nullptr);
        ASSERT_TRUE(orch.init(
            sm->sm_base, reinterpret_cast<void *>(HEAP_VIRTUAL_BASE), MAX_HEAP_CAPACITY, CHIP_DEFAULT_GRAPH_TASKS
        ));
        orch.begin_scope();
    }

    TaskOutputTensors submit(const CoreTaskArgs &args) {
        MixedKernels kernels{};
        kernels.aiv0_kernel_id = 0;
        auto result = orch.submit_task(kernels, args);
        EXPECT_TRUE(result.task_id().is_valid());
        return result;
    }

    TaskOutputTensors produce(std::initializer_list<TaskId> deps = {}) {
        CoreTaskArgs args;
        args.add_output(output);
        if (deps.size() != 0) args.set_dependencies(deps.begin(), deps.size());
        return submit(args);
    }

    ChipTaskStorage &entry(TaskId id) { return orch.sm_header->tasks.storage_at(id.local_id()); }

    uint64_t addr(const TaskOutputTensors &task, int arg = 0) {
        return entry(task.task_id()).payload.tensor_data()[arg].buffer.addr;
    }

    bool plan(HeapPlanStats &stats, const HeapPlanOptions &options = {}) {
        orch.end_scope();
        return simpler::hbg::plan_and_rewrite_host_heap(orch, orch.task_allocator.active_count(), options, &stats);
    }
};

TEST_F(HbgHeapPlannerTest, SequentialChainUsesTwoBuffers) {
    auto first = produce();
    const Tensor first_out = first.get_ref(0);
    CoreTaskArgs args2;
    args2.add_input(first_out);
    args2.add_output(output);
    auto second = submit(args2);
    const Tensor second_out = second.get_ref(0);
    CoreTaskArgs args3;
    args3.add_input(second_out);
    args3.add_output(output);
    auto third = submit(args3);
    const Tensor third_out = third.get_ref(0);
    CoreTaskArgs args4;
    args4.add_input(third_out);
    args4.add_output(output);
    auto fourth = submit(args4);

    HeapPlanStats stats{};
    ASSERT_TRUE(plan(stats));
    EXPECT_EQ(stats.raw_heap_bytes, 4 * kBufferBytes);
    EXPECT_EQ(stats.planned_heap_bytes, 2 * kBufferBytes);
    EXPECT_EQ(stats.buffer_count, 4u);
    EXPECT_EQ(stats.reused_buffer_count, 2u);
    EXPECT_FALSE(stats.fell_back_to_raw);
    EXPECT_GT(stats.estimated_host_bytes, 0u);
    EXPECT_NE(addr(first), addr(second, 1));
    EXPECT_EQ(addr(first), addr(third, 1));
    EXPECT_EQ(addr(second, 1), addr(fourth, 1));
    EXPECT_EQ(addr(second, 1), addr(third));
}

TEST_F(HbgHeapPlannerTest, DiamondBranchesCannotAlias) {
    auto root = produce();
    auto left = produce({root.task_id()});
    auto right = produce({root.task_id()});
    auto join = produce({left.task_id(), right.task_id()});

    HeapPlanStats stats{};
    ASSERT_TRUE(plan(stats));
    EXPECT_EQ(stats.raw_heap_bytes, 4 * kBufferBytes);
    EXPECT_EQ(stats.planned_heap_bytes, 2 * kBufferBytes);
    EXPECT_NE(addr(left), addr(right));
    EXPECT_NE(addr(root), addr(right));
    EXPECT_EQ(addr(root), addr(left));
    EXPECT_EQ(addr(join), addr(root));
}

TEST_F(HbgHeapPlannerTest, InlineAllocationOutputsReuseIndependently) {
    CoreTaskArgs alloc_args;
    alloc_args.add_output(output);
    alloc_args.add_output(output);
    auto allocated = orch.alloc_tensors(alloc_args);
    ASSERT_TRUE(allocated.task_id().is_valid());
    ASSERT_TRUE(orch.sm_header->tasks.is_completed(allocated.task_id().local_id()));

    const Tensor early_out = allocated.get_ref(0);
    const Tensor late_out = allocated.get_ref(1);
    ASSERT_NE(early_out.buffer.addr, late_out.buffer.addr);
    CoreTaskArgs early_args;
    early_args.add_output(early_out);
    auto early = submit(early_args);
    auto middle = produce({early.task_id()});
    CoreTaskArgs late_args;
    late_args.add_output(late_out);
    TaskId dep = middle.task_id();
    late_args.set_dependencies(&dep, 1);
    auto late = submit(late_args);

    HeapPlanStats stats{};
    ASSERT_TRUE(plan(stats));
    EXPECT_EQ(stats.raw_heap_bytes, 3 * kBufferBytes);
    EXPECT_EQ(stats.planned_heap_bytes, kBufferBytes);
    EXPECT_EQ(stats.buffer_count, 3u);
    EXPECT_EQ(addr(allocated, 0), addr(allocated, 1));
    EXPECT_EQ(addr(early), addr(late));
    EXPECT_EQ(addr(early), addr(middle));
    const auto &descriptor = entry(allocated.task_id()).task;
    EXPECT_EQ(reinterpret_cast<uint64_t>(descriptor.packed_buffer_base), HEAP_VIRTUAL_BASE);
    EXPECT_EQ(descriptor.packed_buffer_base, descriptor.packed_buffer_end);
}

TEST_F(HbgHeapPlannerTest, TensorViewAndPredicateKeepRelocatedBufferLive) {
    auto first = produce();
    auto relocated = produce({first.task_id()});
    const Tensor tensor = relocated.get_ref(0);
    const Tensor view = tensor.slice(0, 3, 10);
    CoreTaskArgs read_args;
    read_args.add_input(view);
    auto read = submit(read_args);

    CoreTaskArgs predicate_args;
    predicate_args.add_output(output);
    CoreTaskPredicate predicate{};
    predicate.operand.tensor = &view;
    predicate.operand.ndims = 1;
    predicate.operand.indices[0] = 2;
    predicate.op = PredicateOp::GT;
    predicate_args.set_predicate(predicate);
    TaskId deps[]{relocated.task_id(), read.task_id()};
    predicate_args.set_dependencies(deps, 2);
    auto predicated = submit(predicate_args);
    const uint64_t predicate_delta = 5 * sizeof(int32_t);
    ASSERT_EQ(entry(predicated.task_id()).payload.predicate.addr, tensor.buffer.addr + predicate_delta);

    HeapPlanStats stats{};
    ASSERT_TRUE(plan(stats));
    EXPECT_EQ(stats.planned_heap_bytes, 2 * kBufferBytes);
    EXPECT_NE(addr(relocated), tensor.buffer.addr);
    EXPECT_EQ(addr(read), addr(relocated));
    EXPECT_EQ(entry(read.task_id()).payload.tensor_data()[0].start_offset, 3u);
    EXPECT_EQ(entry(predicated.task_id()).payload.predicate.addr, addr(relocated) + predicate_delta);
    EXPECT_NE(addr(predicated), addr(relocated));
}

TEST_F(HbgHeapPlannerTest, UnusedInlineAllocationConsumesNoPhysicalBytes) {
    CoreTaskArgs args;
    args.add_output(output);
    auto first = orch.alloc_tensors(args);
    auto second = orch.alloc_tensors(args);
    ASSERT_TRUE(first.task_id().is_valid());
    ASSERT_TRUE(second.task_id().is_valid());
    ASSERT_NE(addr(first), addr(second));

    HeapPlanStats stats{};
    ASSERT_TRUE(plan(stats));
    EXPECT_EQ(stats.raw_heap_bytes, 2 * kBufferBytes);
    EXPECT_EQ(stats.planned_heap_bytes, 0u);
    EXPECT_EQ(addr(first), HEAP_VIRTUAL_BASE);
    EXPECT_EQ(addr(second), HEAP_VIRTUAL_BASE);
    EXPECT_EQ(entry(second.task_id()).task.packed_buffer_base, entry(second.task_id()).task.packed_buffer_end);
    EXPECT_EQ(sm_layout::rebased_heap_addr(addr(second), {0x1000, 0}), 0x1000u);
}

TEST_F(HbgHeapPlannerTest, GraphBufferIsPinnedForTheWholeRun) {
    auto first = produce();
    auto graph = produce({first.task_id()});
    auto last = produce({graph.task_id()});
    auto &graph_entry = entry(graph.task_id());
    graph_entry.slot.task_kind = TaskKind::GRAPH;
    const auto &descriptor = graph_entry.task;

    HeapPlanStats stats{};
    ASSERT_TRUE(plan(stats));
    EXPECT_EQ(stats.raw_heap_bytes, 3 * kBufferBytes);
    EXPECT_EQ(stats.planned_heap_bytes, 2 * kBufferBytes);
    EXPECT_EQ(addr(first), addr(last));
    const uint64_t graph_base = reinterpret_cast<uint64_t>(descriptor.packed_buffer_base);
    const uint64_t graph_end = reinterpret_cast<uint64_t>(descriptor.packed_buffer_end);
    EXPECT_EQ(graph_end - graph_base, kBufferBytes);
    EXPECT_EQ(graph_base % PACKED_OUTPUT_ALIGN, 0u);
    EXPECT_EQ(graph_end % CHIP_ALIGN_SIZE, 0u);
    EXPECT_EQ(addr(graph), graph_base);
    EXPECT_GE(addr(first), graph_end);
}

class HbgGraphHeapCapacityTest : public HbgHeapPlannerTest,
                                 public ::testing::WithParamInterface<bool> {};

TEST_P(HbgGraphHeapCapacityTest, PacksGraphOutputsWithinCapacity) {
    constexpr uint64_t kKiB = 1024;
    constexpr uint64_t kFirstOutputBytes = 160 * kKiB;
    constexpr uint64_t kSecondOutputBytes = 192 * kKiB;
    constexpr uint64_t kExecutionBytes = 64 * kKiB;
    auto first = produce();
    auto second = produce();
    auto &first_entry = entry(first.task_id());
    auto &second_entry = entry(second.task_id());
    for (auto *graph : {&first_entry, &second_entry}) {
        graph->slot.task_kind = TaskKind::GRAPH;
        graph->payload.tensor_count = 0;
        void *base = nullptr;
        void *end = nullptr;
        ASSERT_TRUE(orch.task_allocator.reserve_deferred_heap(kExecutionBytes, &base, &end));
        graph->task.graph_execution_address = reinterpret_cast<uint64_t>(base);
        graph->task.graph_execution_bytes = kExecutionBytes;
    }
    ASSERT_TRUE(orch.task_allocator.reserve_deferred_heap(
        kFirstOutputBytes, &first_entry.task.packed_buffer_base, &first_entry.task.packed_buffer_end
    ));
    ASSERT_TRUE(orch.task_allocator.reserve_deferred_heap(
        kSecondOutputBytes, &second_entry.task.packed_buffer_base, &second_entry.task.packed_buffer_end
    ));

    const bool tight_heap = GetParam();
    HeapPlanOptions options;
    options.heap_capacity = tight_heap ? 448 * kKiB : 256 * 1024 * kKiB;
    HeapPlanStats stats;
    ASSERT_TRUE(plan(stats, options));
    EXPECT_FALSE(stats.fell_back_to_raw);
    EXPECT_LE(stats.planned_heap_bytes, options.heap_capacity);
    EXPECT_NE(first_entry.task.graph_execution_address, second_entry.task.graph_execution_address);
    const uint64_t first_base = reinterpret_cast<uint64_t>(first_entry.task.packed_buffer_base);
    const uint64_t first_end = reinterpret_cast<uint64_t>(first_entry.task.packed_buffer_end);
    const uint64_t second_base = reinterpret_cast<uint64_t>(second_entry.task.packed_buffer_base);
    const uint64_t second_end = reinterpret_cast<uint64_t>(second_entry.task.packed_buffer_end);
    EXPECT_EQ(first_base % PACKED_OUTPUT_ALIGN, 0u);
    EXPECT_EQ(second_base % PACKED_OUTPUT_ALIGN, 0u);
    EXPECT_EQ(second_end - second_base, kSecondOutputBytes);
    if (tight_heap) {
        EXPECT_EQ(first_base, second_base);
        EXPECT_EQ(first_end, second_end);
        EXPECT_LT(options.heap_capacity, stats.raw_heap_bytes);
    } else {
        EXPECT_EQ(first_end - first_base, kFirstOutputBytes);
        EXPECT_TRUE(first_end <= second_base || second_end <= first_base);
    }
}

INSTANTIATE_TEST_SUITE_P(DisjointAndShared, HbgGraphHeapCapacityTest, ::testing::Bool());

class HbgGraphBudgetFallbackTest : public HbgHeapPlannerTest,
                                   public ::testing::WithParamInterface<bool> {};

TEST_P(HbgGraphBudgetFallbackTest, CoalescesGraphOutputsWithinCapacity) {
    constexpr uint64_t kKiB = 1024;
    constexpr uint64_t kFirstOutputBytes = 160 * kKiB;
    constexpr uint64_t kSecondOutputBytes = 192 * kKiB;
    constexpr uint64_t kExecutionBytes = 64 * kKiB;
    auto ordinary = produce();
    auto first = produce();
    auto second = produce();
    auto &first_entry = entry(first.task_id());
    auto &second_entry = entry(second.task_id());
    for (auto *graph : {&first_entry, &second_entry}) {
        graph->slot.task_kind = TaskKind::GRAPH;
        graph->payload.tensor_count = 0;
        void *base = nullptr;
        void *end = nullptr;
        ASSERT_TRUE(orch.task_allocator.reserve_deferred_heap(kExecutionBytes, &base, &end));
        graph->task.graph_execution_address = reinterpret_cast<uint64_t>(base);
        graph->task.graph_execution_bytes = kExecutionBytes;
    }
    ASSERT_TRUE(orch.task_allocator.reserve_deferred_heap(
        kFirstOutputBytes, &first_entry.task.packed_buffer_base, &first_entry.task.packed_buffer_end
    ));
    ASSERT_TRUE(orch.task_allocator.reserve_deferred_heap(
        kSecondOutputBytes, &second_entry.task.packed_buffer_base, &second_entry.task.packed_buffer_end
    ));

    HeapPlanOptions options;
    options.heap_capacity = 448 * kKiB;
    if (GetParam()) {
        options.max_host_bytes = 1;
    } else {
        options.max_conflict_checks = 1;
    }
    HeapPlanStats stats;
    ASSERT_TRUE(plan(stats, options));
    EXPECT_TRUE(stats.fell_back_to_raw);
    EXPECT_LT(options.heap_capacity, stats.raw_heap_bytes);
    EXPECT_LE(stats.planned_heap_bytes, options.heap_capacity);
    const uint64_t first_base = reinterpret_cast<uint64_t>(first_entry.task.packed_buffer_base);
    const uint64_t first_end = reinterpret_cast<uint64_t>(first_entry.task.packed_buffer_end);
    const uint64_t second_base = reinterpret_cast<uint64_t>(second_entry.task.packed_buffer_base);
    const uint64_t second_end = reinterpret_cast<uint64_t>(second_entry.task.packed_buffer_end);
    EXPECT_EQ(first_base % PACKED_OUTPUT_ALIGN, 0u);
    EXPECT_EQ(first_base, second_base);
    EXPECT_EQ(first_end, second_end);
    EXPECT_EQ(first_end - first_base, kSecondOutputBytes);
    EXPECT_GE(first_base, addr(ordinary) + kBufferBytes);
    EXPECT_GE(first_base, first_entry.task.graph_execution_address + kExecutionBytes);
    EXPECT_GE(first_base, second_entry.task.graph_execution_address + kExecutionBytes);
}

INSTANTIATE_TEST_SUITE_P(HostBudgetAndConflictCap, HbgGraphBudgetFallbackTest, ::testing::Bool());

TEST_F(HbgHeapPlannerTest, EarlyDispatchRetainsCompletionGuaranteesOfAncestorsOnly) {
    auto root = produce();
    auto early = produce({root.task_id()});
    CoreTaskArgs bridge_args;
    TaskId root_id = root.task_id();
    bridge_args.set_dependencies(&root_id, 1);
    auto bridge = submit(bridge_args);
    auto descendant = produce({bridge.task_id()});
    entry(early.task_id()).slot.ed_flags |= ED_FLAG_CANDIDATE;
    entry(descendant.task_id()).slot.ed_flags |= ED_FLAG_CANDIDATE;

    HeapPlanStats stats{};
    ASSERT_TRUE(plan(stats, {/*respect_early_dispatch=*/true}));
    EXPECT_EQ(stats.planned_heap_bytes, 2 * kBufferBytes);
    EXPECT_NE(addr(root), addr(early));
    EXPECT_EQ(addr(root), addr(descendant));
}

TEST_F(HbgHeapPlannerTest, ParallelTasksNeverAddDependenciesOrAlias) {
    // Independent tasks (including deferred-completion waiters and independent notifiers)
    // must never receive synthetic WAR dependencies or share physical storage.
    auto first = produce();
    auto second = produce();
    auto third = produce();
    auto fourth = produce();
    entry(third.task_id()).slot.ed_flags |= ED_FLAG_CANDIDATE;
    entry(fourth.task_id()).slot.ed_flags |= ED_FLAG_CANDIDATE;
    const auto old_cursor = orch.fanin_pool_cursor;

    HeapPlanStats stats{};
    ASSERT_TRUE(plan(stats, {/*respect_early_dispatch=*/true}));
    EXPECT_EQ(stats.raw_heap_bytes, 4 * kBufferBytes);
    EXPECT_EQ(stats.planned_heap_bytes, 4 * kBufferBytes);
    EXPECT_EQ(stats.reused_buffer_count, 0u);
    EXPECT_EQ(orch.fanin_pool_cursor, old_cursor);
    EXPECT_EQ(entry(third.task_id()).payload.fanin_count, 0);
    EXPECT_EQ(entry(fourth.task_id()).payload.fanin_count, 0);
    EXPECT_NE(entry(third.task_id()).slot.ed_flags & ED_FLAG_CANDIDATE, 0);
    EXPECT_NE(entry(fourth.task_id()).slot.ed_flags & ED_FLAG_CANDIDATE, 0);
    EXPECT_EQ(addr(first), HEAP_VIRTUAL_BASE);
    EXPECT_EQ(addr(second), HEAP_VIRTUAL_BASE + kBufferBytes);
    EXPECT_EQ(addr(third), HEAP_VIRTUAL_BASE + 2 * kBufferBytes);
    EXPECT_EQ(addr(fourth), HEAP_VIRTUAL_BASE + 3 * kBufferBytes);
}

TEST_F(HbgHeapPlannerTest, HostMemoryCapFallsBackToRawLayout) {
    auto first = produce();
    auto second = produce({first.task_id()});
    auto third = produce({second.task_id()});
    const uint64_t raw0 = addr(first);
    const uint64_t raw1 = addr(second);
    const uint64_t raw2 = addr(third);

    HeapPlanStats stats{};
    HeapPlanOptions opts{};
    opts.max_host_bytes = 1;  // Force immediate fallback before allocating CompAncGraph.
    ASSERT_TRUE(plan(stats, opts));
    EXPECT_TRUE(stats.fell_back_to_raw);
    EXPECT_EQ(stats.planned_heap_bytes, stats.raw_heap_bytes);
    EXPECT_EQ(stats.reused_buffer_count, 0u);
    EXPECT_EQ(addr(first), raw0);
    EXPECT_EQ(addr(second), raw1);
    EXPECT_EQ(addr(third), raw2);
}

TEST_F(HbgHeapPlannerTest, ConflictCheckCapFallsBackToRawLayout) {
    auto first = produce();
    auto second = produce({first.task_id()});
    auto third = produce({second.task_id()});
    const uint64_t raw0 = addr(first);
    const uint64_t raw1 = addr(second);
    const uint64_t raw2 = addr(third);

    HeapPlanStats stats{};
    HeapPlanOptions opts{};
    opts.max_conflict_checks = 1;  // 3 buffers need 0 + 1 + 2 = 3 pair checks.
    ASSERT_TRUE(plan(stats, opts));
    EXPECT_TRUE(stats.fell_back_to_raw);
    EXPECT_EQ(stats.planned_heap_bytes, stats.raw_heap_bytes);
    EXPECT_EQ(stats.reused_buffer_count, 0u);
    EXPECT_EQ(addr(first), raw0);
    EXPECT_EQ(addr(second), raw1);
    EXPECT_EQ(addr(third), raw2);
}

TEST_F(HbgHeapPlannerTest, DeferredHeapGraphTaskSortsAndPinsCorrectly) {
    // Task 0 is a GRAPH task whose heap is reserved after task 1 (out of task-id order).
    CoreTaskArgs graph_args;
    auto graph = submit(graph_args);
    auto &graph_entry = entry(graph.task_id());
    graph_entry.slot.task_kind = TaskKind::GRAPH;

    auto first = produce({graph.task_id()});
    auto second = produce({first.task_id()});

    void *deferred_base = nullptr;
    void *deferred_end = nullptr;
    ASSERT_TRUE(
        orch.task_allocator.reserve_deferred_heap(static_cast<int32_t>(kBufferBytes), &deferred_base, &deferred_end)
    );
    graph_entry.task.packed_buffer_base = deferred_base;
    graph_entry.task.packed_buffer_end = deferred_end;

    HeapPlanStats stats{};
    ASSERT_TRUE(plan(stats));
    EXPECT_EQ(stats.raw_heap_bytes, 3 * kBufferBytes);
    EXPECT_EQ(stats.planned_heap_bytes, 2 * kBufferBytes);
    EXPECT_EQ(addr(first), addr(second));
    const uint64_t g_base = reinterpret_cast<uint64_t>(graph_entry.task.packed_buffer_base);
    const uint64_t g_end = reinterpret_cast<uint64_t>(graph_entry.task.packed_buffer_end);
    EXPECT_EQ(g_base, HEAP_VIRTUAL_BASE);
    EXPECT_EQ(g_end - g_base, kBufferBytes);
    EXPECT_GE(addr(first), g_end);
}

TEST_F(HbgHeapPlannerTest, GraphShellsShareOutputsAndKeepSeparateExecutionState) {
    auto prefix = produce();
    CoreTaskArgs args;
    auto first = submit(args);
    auto second = submit(args);
    void *output_base = nullptr;
    void *output_end = nullptr;
    ASSERT_TRUE(orch.task_allocator.reserve_deferred_heap(2 * kBufferBytes, &output_base, &output_end));
    for (auto id : {first.task_id(), second.task_id()}) {
        auto &storage = entry(id);
        void *begin = nullptr;
        void *end = nullptr;
        ASSERT_TRUE(orch.task_allocator.reserve_deferred_heap(kBufferBytes, &begin, &end));
        storage.slot.task_kind = TaskKind::GRAPH;
        storage.task.graph_execution_address = reinterpret_cast<uint64_t>(begin);
        storage.task.graph_execution_bytes = kBufferBytes;
        storage.task.packed_buffer_base = output_base;
        storage.task.packed_buffer_end = output_end;
    }

    HeapPlanStats stats{};
    ASSERT_TRUE(plan(stats));
    const auto &a = entry(first.task_id()).task;
    const auto &b = entry(second.task_id()).task;
    EXPECT_EQ(a.packed_buffer_base, b.packed_buffer_base);
    EXPECT_EQ(a.packed_buffer_end, b.packed_buffer_end);
    const auto graph_end = reinterpret_cast<uint64_t>(a.packed_buffer_end);
    EXPECT_EQ(graph_end - reinterpret_cast<uint64_t>(a.packed_buffer_base), 2 * kBufferBytes);
    EXPECT_GE(a.graph_execution_address, graph_end);
    EXPECT_GE(b.graph_execution_address, graph_end);
    EXPECT_NE(a.graph_execution_address, b.graph_execution_address);
    EXPECT_GE(addr(prefix), graph_end);
    EXPECT_NE(addr(prefix), a.graph_execution_address);
    EXPECT_NE(addr(prefix), b.graph_execution_address);
    EXPECT_EQ(stats.buffer_count, 4u);
}

TEST_F(HbgHeapPlannerTest, ZeroOutputTaskNormalizedForRebaseAfterShrink) {
    auto t0 = produce();
    auto t1 = produce({t0.task_id()});
    auto t2 = produce({t1.task_id()});
    CoreTaskArgs empty_args;
    TaskId dep = t2.task_id();
    empty_args.set_dependencies(&dep, 1);
    auto tail = submit(empty_args);

    // Raw bump top is 3 * kBufferBytes, so tail starts at HEAP_VIRTUAL_BASE + 3 * kBufferBytes.
    ASSERT_EQ(
        reinterpret_cast<uint64_t>(entry(tail.task_id()).task.packed_buffer_base), HEAP_VIRTUAL_BASE + 3 * kBufferBytes
    );

    HeapPlanStats stats{};
    ASSERT_TRUE(plan(stats));
    EXPECT_EQ(stats.raw_heap_bytes, 3 * kBufferBytes);
    EXPECT_EQ(stats.planned_heap_bytes, kBufferBytes);
    const uint64_t tail_base = reinterpret_cast<uint64_t>(entry(tail.task_id()).task.packed_buffer_base);
    const uint64_t tail_end = reinterpret_cast<uint64_t>(entry(tail.task_id()).task.packed_buffer_end);
    EXPECT_EQ(tail_base, HEAP_VIRTUAL_BASE);
    EXPECT_EQ(tail_end, HEAP_VIRTUAL_BASE);
    EXPECT_EQ(sm_layout::rebased_heap_addr(tail_base, {0x10000, stats.planned_heap_bytes}), 0x10000u);
}

TEST_F(HbgHeapPlannerTest, PackGraphHeapCompactsSequentialSubTasks) {
    std::vector<simpler::hbg::HeapBuffer> buffers(3);
    for (int i = 0; i < 3; ++i) {
        buffers[i].vaddr = static_cast<uint64_t>(i) * kBufferBytes;
        buffers[i].vsize = kBufferBytes;
        buffers[i].users = {i};
    }
    std::vector<std::vector<int32_t>> fanins{{}, {0}, {1}};
    std::vector<uint8_t> ed_flags{0, 0, 0};
    uint64_t peak = 0;
    ASSERT_TRUE(simpler::hbg::pack_graph_heap(buffers, fanins, ed_flags, peak));
    EXPECT_EQ(peak, kBufferBytes);
    EXPECT_EQ(buffers[0].new_offset, 0u);
    EXPECT_EQ(buffers[1].new_offset, 0u);
    EXPECT_EQ(buffers[2].new_offset, 0u);
}

TEST_F(HbgHeapPlannerTest, GraphHeapRestoresAllOffsetsWhenPlacementBudgetRunsOut) {
    std::vector<simpler::hbg::HeapBuffer> buffers(3);
    for (int i = 0; i < 3; ++i) {
        buffers[i].vaddr = static_cast<uint64_t>(i) * kBufferBytes;
        buffers[i].vsize = kBufferBytes;
        buffers[i].users = {i};
    }
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {}};
    const std::vector<uint8_t> ed_flags{0, 0, 0};
    uint64_t peak = 0;
    ASSERT_TRUE(simpler::hbg::pack_graph_heap(buffers, fanins, ed_flags, peak));
    ASSERT_EQ(buffers[0].new_offset, buffers[1].new_offset);

    ASSERT_TRUE(simpler::hbg::pack_graph_heap(buffers, fanins, ed_flags, peak, /*max_conflict_checks=*/1));
    EXPECT_EQ(peak, 3 * kBufferBytes);
    for (const auto &buffer : buffers)
        EXPECT_EQ(buffer.new_offset, buffer.vaddr);
}

TEST_F(HbgHeapPlannerTest, GraphHeapPacksInlineAllocationsUsingExecutionLifetimes) {
    // Allocation 0 has no execution access at its owner. Task 1 uses the
    // other buffer first, then task 2 uses the inline allocation's span.
    std::vector<simpler::hbg::HeapBuffer> buffers(2);
    buffers[0].vaddr = 0;
    buffers[0].vsize = kBufferBytes;
    buffers[0].owner_task = 0;
    buffers[0].users = {2};
    buffers[1].vaddr = kBufferBytes;
    buffers[1].vsize = kBufferBytes;
    buffers[1].owner_task = 1;
    buffers[1].users = {1};
    const std::vector<std::vector<int32_t>> fanins{{}, {}, {1}};
    uint64_t peak = 0;
    ASSERT_TRUE(simpler::hbg::pack_graph_heap(buffers, fanins, {0, 0, 0}, peak));
    EXPECT_EQ(peak, kBufferBytes);
    EXPECT_EQ(buffers[0].new_offset, buffers[1].new_offset);
}

TEST_F(HbgHeapPlannerTest, GraphHeapWaitsForAllReadersAcrossAncestryWords) {
    constexpr int32_t next_writer = 131;
    std::vector<std::vector<int32_t>> fanins(next_writer + 1);
    std::vector<simpler::hbg::HeapBuffer> buffers(2);
    buffers[0].vsize = buffers[1].vsize = kBufferBytes;
    buffers[1].vaddr = kBufferBytes;
    buffers[0].users = {0};
    buffers[1].users = {next_writer};
    for (int32_t reader = 1; reader < next_writer; ++reader) {
        fanins[reader].push_back(0);
        buffers[0].users.push_back(reader);
        if (reader != next_writer - 1) fanins[next_writer].push_back(reader);
    }

    const std::vector<uint8_t> ed_flags(fanins.size(), 0);
    uint64_t peak = 0;
    ASSERT_TRUE(simpler::hbg::pack_graph_heap(buffers, fanins, ed_flags, peak));
    EXPECT_EQ(peak, 2 * kBufferBytes);

    fanins[next_writer].push_back(next_writer - 1);
    ASSERT_TRUE(simpler::hbg::pack_graph_heap(buffers, fanins, ed_flags, peak));
    EXPECT_EQ(peak, kBufferBytes);
}

TEST_F(HbgHeapPlannerTest, MultiMinimalUsersIntersectsCompletionAncestors) {
    // Inline-allocated buffer has two unordered readers (left, right), so common_comp_anc
    // must intersect both readers' completion ancestors:
    //   {r0, r1, r2} -> a -> left (reads shared), {r0, r1, r2} -> b -> right (reads shared).
    // a and b reuse r0 and r1; shared reuses r2 (common ancestor of both left and right)
    // and must NOT alias a or b (each precedes only one reader).
    auto r0 = produce();
    auto r1 = produce();
    auto r2 = produce();
    auto a = produce({r0.task_id(), r1.task_id(), r2.task_id()});
    auto b = produce({r0.task_id(), r1.task_id(), r2.task_id()});

    CoreTaskArgs alloc_args;
    alloc_args.add_output(output);
    auto alloc = orch.alloc_tensors(alloc_args);
    ASSERT_TRUE(alloc.task_id().is_valid());
    const Tensor shared = alloc.get_ref(0);

    CoreTaskArgs left_args;
    left_args.add_input(shared);
    TaskId dep_a = a.task_id();
    left_args.set_dependencies(&dep_a, 1);
    auto left = submit(left_args);

    CoreTaskArgs right_args;
    right_args.add_input(shared);
    TaskId dep_b = b.task_id();
    right_args.set_dependencies(&dep_b, 1);
    auto right = submit(right_args);

    HeapPlanStats stats{};
    ASSERT_TRUE(plan(stats));
    EXPECT_EQ(stats.planned_heap_bytes, 3 * kBufferBytes);
    EXPECT_EQ(addr(left), addr(right));
    EXPECT_EQ(addr(left), addr(r2));
    EXPECT_NE(addr(left), addr(a));
    EXPECT_NE(addr(left), addr(b));
}

TEST_F(HbgHeapPlannerTest, CountsNoReuseForUnorderedBuffers) {
    auto t0 = produce();
    auto t1 = produce();
    (void)t0;
    (void)t1;
    HeapPlanStats stats{};
    ASSERT_TRUE(plan(stats));
    EXPECT_EQ(stats.reused_buffer_count, 0u);
}

TEST_F(HbgHeapPlannerTest, CountsReusedBuffersInATaskChain) {
    // T0 writes b0 -> T1 reads b0, writes b1 -> T2 reads b1, writes b2 (reuses b0) -> T3 reads b2.
    auto t0 = produce();
    CoreTaskArgs t1_args;
    t1_args.add_input(t0.get_ref(0));
    t1_args.add_output(output);
    auto t1 = submit(t1_args);
    CoreTaskArgs t2_args;
    t2_args.add_input(t1.get_ref(0));
    t2_args.add_output(output);
    auto t2 = submit(t2_args);
    CoreTaskArgs t3_args;
    t3_args.add_input(t2.get_ref(0));
    auto t3 = submit(t3_args);
    (void)t3;

    HeapPlanStats stats{};
    ASSERT_TRUE(plan(stats));
    EXPECT_EQ(stats.planned_heap_bytes, 2 * kBufferBytes);
    EXPECT_EQ(addr(t0), addr(t2, 1));
    EXPECT_EQ(stats.reused_buffer_count, 1u);
}

}  // namespace
