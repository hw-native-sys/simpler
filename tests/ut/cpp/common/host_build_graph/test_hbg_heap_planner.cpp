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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "host/raii_scope_guard.h"
#include "host_build_graph/host/heap_planner.h"
#include "host_build_graph/host/orchestrator.h"
#include "host_build_graph/shared_memory.h"
#include "utils/device_arena.h"
#include "support/shared_memory_fixture.h"

namespace {

using simpler::hbg::HeapPlacementStrategy;
using simpler::hbg::HeapPlanOptions;
using simpler::hbg::HeapPlanStats;
using simpler::hbg::IndirectTensorInput;
using simpler::hbg::Tensor;

constexpr uint64_t kBufferBytes = PACKED_OUTPUT_ALIGN;

class HbgHeapPlannerTest : public ::testing::Test {
protected:
    DeviceArena arena;
    OrchestratorState orch{};
    uint32_t shape[1]{16};
    TensorCreateInfo output{shape, 1, DataType::INT32};

    void SetUp() override {
        auto *sm = simpler::ut::make_shared_memory(arena, CHIP_DEFAULT_GRAPH_TASKS);
        ASSERT_NE(sm, nullptr);
        begin_graph(sm->sm_base);
    }

    void begin_graph(void *sm_base, uint64_t task_window = CHIP_DEFAULT_GRAPH_TASKS) {
        ASSERT_TRUE(orch.init(sm_base, reinterpret_cast<void *>(HEAP_VIRTUAL_BASE), MAX_HEAP_CAPACITY, task_window));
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

    TaskOutputTensors submit_indirect(const CoreTaskArgs &args, std::initializer_list<IndirectTensorInput> inputs) {
        MixedKernels kernels{};
        kernels.aiv0_kernel_id = 0;
        return orch.submit_task(kernels, args, inputs.begin(), static_cast<uint32_t>(inputs.size()));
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

TEST_F(HbgHeapPlannerTest, IndirectViewKeepsSourceLiveUntilItsReader) {
    auto first = produce();
    auto source = produce({first.task_id()});
    auto writer = produce({source.task_id()});
    const Tensor view = source.get_ref(0).slice(0, 3, 10);
    uint64_t address = 0;
    CoreTaskArgs args;
    const TaskId dep = writer.task_id();
    args.set_dependencies(&dep, 1);
    args.add_scalar(reinterpret_cast<uint64_t>(&address));
    auto reader = submit_indirect(args, {{view, address}});
    ASSERT_TRUE(reader.task_id().is_valid());

    HeapPlanStats stats{};
    ASSERT_TRUE(plan(stats));
    EXPECT_EQ(stats.planned_heap_bytes, 2 * kBufferBytes);
    EXPECT_NE(addr(source), view.buffer.addr);
    EXPECT_NE(addr(source), addr(writer));
    ASSERT_EQ(orch.indirect_inputs.size(), 1u);
    EXPECT_EQ(orch.indirect_inputs[0].view_address, addr(source) + 3 * sizeof(int32_t));
    EXPECT_EQ(address, 0u);
    EXPECT_EQ(entry(reader.task_id()).payload.fanin_count, 2);
    EXPECT_EQ(entry(reader.task_id()).payload.tensor_count, 0);
}

TEST_F(HbgHeapPlannerTest, IndirectViewRejectsZeroStrideBeforePublishingAnAddress) {
    auto source = produce();
    Tensor view = source.get_ref(0);
    view.strides[0] = 0;
    uint64_t word = 123;
    EXPECT_FALSE(submit_indirect({}, {{view, word}}).task_id().is_valid());
    EXPECT_TRUE(orch.is_fatal());
    EXPECT_EQ(word, 123u);
}

TEST_F(HbgHeapPlannerTest, IndirectViewRejectsStaleShapeWithinAllocationPadding) {
    const auto original = produce();
    const Tensor old_view = original.get_ref(0).slice(0, 14, 16);
    orch.end_scope();
    begin_graph(orch.sm_header);
    output.shapes[0] = 8;
    const auto smaller = produce();
    ASSERT_EQ(smaller.get_ref(0).buffer.addr, old_view.buffer.addr);
    ASSERT_EQ(smaller.get_ref(0).buffer.size, old_view.buffer.size);
    uint64_t word = 123;
    EXPECT_FALSE(submit_indirect({}, {{old_view, word}}).task_id().is_valid());
    EXPECT_TRUE(orch.is_fatal());
    EXPECT_EQ(word, 123u);
}

TEST_F(HbgHeapPlannerTest, IndirectViewsWithMatchingGeometryUseCurrentDependencies) {
    const auto first = produce();
    const Tensor first_view = first.get_ref(0).slice(0, 3, 10);
    uint64_t first_word = 0;
    const auto first_reader = submit_indirect({}, {{first_view, first_word}});
    ASSERT_TRUE(first_reader.task_id().is_valid());
    ASSERT_EQ(entry(first_reader.task_id()).payload.fanin_count, 1);
    HeapPlanStats first_stats{};
    ASSERT_TRUE(plan(first_stats));

    ASSERT_NO_FATAL_FAILURE(begin_graph(orch.sm_header));
    const auto current = produce();
    const Tensor view = current.get_ref(0).slice(0, 3, 10);
    // Both binds can produce identical descriptors. Only the current view is valid for submission.
    ASSERT_EQ(view.owner_task_id, first_view.owner_task_id);
    ASSERT_EQ(view.buffer.addr, first_view.buffer.addr);
    ASSERT_EQ(view.buffer.size, first_view.buffer.size);
    ASSERT_EQ(view.start_offset, first_view.start_offset);
    ASSERT_EQ(view.dtype, first_view.dtype);
    ASSERT_EQ(view.shapes[0], first_view.shapes[0]);
    ASSERT_EQ(view.strides[0], first_view.strides[0]);

    CoreTaskArgs update;
    update.add_inout(current.get_ref(0));
    const auto writer = submit(update);
    uint64_t word = 0;
    const auto reader = submit_indirect({}, {{view, word}});
    ASSERT_TRUE(reader.task_id().is_valid());
    const auto &payload = entry(reader.task_id()).payload;
    ASSERT_EQ(payload.fanin_count, 2);
    EXPECT_EQ(payload.fanin_data()[0], current.task_id().local_id());
    EXPECT_EQ(payload.fanin_data()[1], writer.task_id().local_id());
    HeapPlanStats stats{};
    ASSERT_TRUE(plan(stats));
    ASSERT_EQ(orch.indirect_inputs.size(), 1u);
    EXPECT_EQ(orch.indirect_inputs[0].slot, &word);
    EXPECT_EQ(orch.indirect_inputs[0].view_address, addr(current) + 3 * sizeof(int32_t));
}

TEST_F(HbgHeapPlannerTest, IndirectAliasesFindLatestModifierAndKeepExternalOriginsOnRawFallback) {
    CoreTaskArgs allocate;
    allocate.add_output(output);
    const auto storage = orch.alloc_tensors(allocate);
    const auto &tensor = storage.get_ref(0);
    CoreTaskArgs write;
    write.add_output(tensor);
    const auto writer = submit(write);
    const auto external =
        simpler::hbg::make_tensor_external(reinterpret_cast<void *>(0x10000), shape, 1, DataType::INT32);
    uint64_t table[3]{};
    auto reader = submit_indirect(
        {},
        {{tensor.slice(0, 2, 10), table[0]}, {tensor.slice(0, 6, 12, 2), table[1]}, {external.slice(0, 4, 8), table[2]}}
    );
    ASSERT_TRUE(reader.task_id().is_valid());
    const auto &payload = entry(reader.task_id()).payload;
    ASSERT_EQ(payload.fanin_count, 2);
    EXPECT_EQ(payload.fanin_data()[0], storage.task_id().local_id());
    EXPECT_EQ(payload.fanin_data()[1], writer.task_id().local_id());
    HeapPlanStats stats{};
    HeapPlanOptions options{};
    options.max_host_bytes = 1;
    ASSERT_TRUE(plan(stats, options));
    ASSERT_TRUE(stats.fell_back_to_raw);
    ASSERT_EQ(orch.indirect_inputs.size(), 3u);
    EXPECT_EQ(orch.indirect_inputs[0].view_address, addr(storage) + 8);
    EXPECT_EQ(orch.indirect_inputs[1].view_address, addr(storage) + 24);
    EXPECT_EQ(orch.indirect_inputs[2].view_address, 0x10010u);
}

TEST_F(HbgHeapPlannerTest, IndirectTableRejectsConflictingRewritesOfOneWord) {
    const auto source = produce();
    uint64_t word = 73;
    ASSERT_TRUE(submit_indirect({}, {{source.get_ref(0), word}}).task_id().is_valid());
    ASSERT_TRUE(submit_indirect({}, {{source.get_ref(0).slice(0, 2, 8), word}}).task_id().is_valid());
    HeapPlanStats stats{};
    EXPECT_FALSE(plan(stats));
    EXPECT_EQ(word, 73u);
}

TEST_F(HbgHeapPlannerTest, IndirectReadsParticipateInPlacementCacheWithFreshViewOffsets) {
    // Keep the same edges, changing only the source inside the table or its view offset.
    static uint64_t repeat_epoch = 0;
    HeapPlanOptions options{};
    options.max_host_bytes += 2048 + repeat_epoch++;
    for (uint32_t i = 0; i < 4; ++i) {
        SCOPED_TRACE(i);
        if (i != 0) ASSERT_NO_FATAL_FAILURE(begin_graph(orch.sm_header));
        const auto first = produce();
        const auto second = produce();
        const auto &source = i < 2 ? first : second;
        const TaskId deps[]{first.task_id(), second.task_id()};
        CoreTaskArgs args;
        args.add_output(output);
        args.set_dependencies(deps, 2);
        uint64_t word = 0;
        const auto sink = submit_indirect(args, {{source.get_ref(0).slice(0, i, 8), word}});
        ASSERT_TRUE(sink.task_id().is_valid());
        for (int j = 0; j < 256; ++j)
            produce();

        HeapPlanStats stats{};
        ASSERT_TRUE(plan(stats, options));
        EXPECT_EQ(stats.placement_cache_hit, i % 2 == 1);
        EXPECT_NE(addr(sink), addr(source));
        EXPECT_EQ(addr(sink), addr(i < 2 ? second : first));
        ASSERT_EQ(orch.indirect_inputs.size(), 1u);
        EXPECT_EQ(orch.indirect_inputs[0].view_address, addr(source) + i * sizeof(int32_t));
    }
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

TEST_F(HbgHeapPlannerTest, RepeatedBindUsesCurrentCompletionEdgesAndSearchBudget) {
    // The two producers can run concurrently. The sink can reuse only the one it waits for.
    struct Bind {
        bool wait_for_first;
        bool early_dispatch;
        uint64_t max_checks;
        bool expect_hit;
        HeapPlacementStrategy strategy{HeapPlacementStrategy::GREEDY};
    };
    // Bounded multi-slot LRU keeps {false, false, 0} cached across the intervening early-dispatch bind (i=4 -> i=5).
    const Bind binds[] = {
        {true, false, 0, false},
        {true, false, 0, true},
        {false, false, 0, false},
        {false, false, 0, true},
        {false, true, 0, false},
        {false, false, 0, true},
        {false, false, 1, false},
        {false, false, 0, true},
        {false, false, 0, false, HeapPlacementStrategy::CONFLICT_SEARCH},
        {false, false, 0, true, HeapPlacementStrategy::CONFLICT_SEARCH},
        {false, false, 0, true},
    };
    static uint64_t repeat_epoch = 0;
    const uint64_t host_cap = simpler::hbg::kDefaultHeapPlannerMaxHostBytes + (repeat_epoch++);
    for (size_t i = 0; i < std::size(binds); ++i) {
        SCOPED_TRACE(i);
        if (i != 0) ASSERT_NO_FATAL_FAILURE(begin_graph(orch.sm_header));
        const auto &bind = binds[i];
        auto first = produce();
        auto second = produce();
        auto sink = produce({bind.wait_for_first ? first.task_id() : second.task_id()});
        if (bind.early_dispatch) entry(sink.task_id()).slot.ed_flags |= ED_FLAG_CANDIDATE;
        for (int j = 0; j < 256; ++j)
            produce();

        HeapPlanOptions options{/*respect_early_dispatch=*/true};
        options.max_host_bytes = host_cap;
        options.max_conflict_checks = bind.max_checks;
        options.strategy = bind.strategy;
        HeapPlanStats stats{};
        ASSERT_TRUE(plan(stats, options));
        EXPECT_EQ(stats.placement_cache_hit, bind.expect_hit);
        EXPECT_EQ(stats.fell_back_to_raw, bind.max_checks == 1);
        const bool can_reuse = !bind.early_dispatch && bind.max_checks != 1;
        EXPECT_EQ(stats.reused_buffer_count, can_reuse ? 1u : 0u);
        EXPECT_EQ(addr(first), HEAP_VIRTUAL_BASE);
        EXPECT_EQ(addr(second), HEAP_VIRTUAL_BASE + kBufferBytes);
        EXPECT_EQ(addr(sink) == addr(first), can_reuse && bind.wait_for_first);
        EXPECT_EQ(addr(sink) == addr(second), can_reuse && !bind.wait_for_first);
        EXPECT_EQ(reinterpret_cast<uint64_t>(entry(sink.task_id()).task.packed_buffer_base), addr(sink));
    }
}

TEST_F(HbgHeapPlannerTest, RepeatedBindTracksTheBufferReadByAPredicate) {
    // Swap the readers without changing any completion edge or either buffer's user count.
    // The sink may overwrite the gate's input, but it still needs its own predicate.
    static uint64_t repeat_epoch = 0;
    const uint64_t host_cap = simpler::hbg::kDefaultHeapPlannerMaxHostBytes + 1024 + (repeat_epoch++);
    const bool read_first[] = {true, true, false, false, true};
    for (size_t i = 0; i < std::size(read_first); ++i) {
        SCOPED_TRACE(i);
        if (i != 0) ASSERT_NO_FATAL_FAILURE(begin_graph(orch.sm_header));
        auto first = produce();
        auto second = produce();
        auto gate_input = read_first[i] ? second.get_ref(0) : first.get_ref(0);
        auto sink_input = read_first[i] ? first.get_ref(0) : second.get_ref(0);
        CoreTaskPredicate predicate{};
        predicate.operand.tensor = &gate_input;
        predicate.operand.ndims = 1;
        predicate.op = PredicateOp::GT;
        CoreTaskArgs gate_args;
        gate_args.set_predicate(predicate);
        TaskId deps[]{first.task_id(), second.task_id()};
        gate_args.set_dependencies(deps, 2);
        auto gate = submit(gate_args);
        CoreTaskArgs sink_args;
        sink_args.add_output(output);
        predicate.operand.tensor = &sink_input;
        sink_args.set_predicate(predicate);
        TaskId gate_id = gate.task_id();
        sink_args.set_dependencies(&gate_id, 1);
        auto sink = submit(sink_args);
        for (int j = 0; j < 256; ++j)
            produce();

        HeapPlanOptions options{};
        options.max_host_bytes = host_cap;
        HeapPlanStats stats{};
        ASSERT_TRUE(plan(stats, options));
        EXPECT_FALSE(stats.fell_back_to_raw);
        EXPECT_EQ(stats.placement_cache_hit, i == 1 || i == 3 || i == 4);
        EXPECT_NE(addr(first), addr(second));
        EXPECT_EQ(addr(sink), read_first[i] ? addr(second) : addr(first));
        EXPECT_EQ(reinterpret_cast<uint64_t>(entry(sink.task_id()).task.packed_buffer_base), addr(sink));
        EXPECT_EQ(entry(sink.task_id()).payload.predicate.addr, read_first[i] ? addr(first) : addr(second));
        EXPECT_EQ(entry(gate.task_id()).payload.predicate.addr, addr(sink));
    }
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

class HbgHeapCapacityTest : public HbgHeapPlannerTest,
                            public ::testing::WithParamInterface<bool> {
protected:
    static constexpr int kTaskWindow = 24000;

    void SetUp() override {
        const auto bytes = SharedMemoryHandle::calculate_size(kTaskWindow);
        const auto offset = arena.reserve(bytes, CHIP_ALIGN_SIZE);
        ASSERT_NE(arena.commit(), nullptr);
        SharedMemoryHandle sm{};
        ASSERT_TRUE(sm.init(arena.region_ptr(offset), bytes, kTaskWindow));
        begin_graph(sm.sm_base, kTaskWindow);
    }
};

TEST_P(HbgHeapCapacityTest, FitsPublishedDeviceCapacityWithBoundedPlanning) {
    // Independent outputs must coexist. Only the last output, after the first
    // producer has completed, can reuse its slot. A full search exceeds 16M checks.
    constexpr uint64_t buffers = 6000;
    auto first = produce();
    for (uint64_t i = 1; i < buffers - 1; ++i)
        produce();
    auto last = produce({first.task_id()});
    const uint64_t raw = buffers * kBufferBytes;
    const bool raw_fits = GetParam();
    const uint64_t capacity = raw_fits ? raw : raw - kBufferBytes;
    const auto options = HeapPlanOptions::for_bind(raw, capacity);
    EXPECT_TRUE(options.respect_early_dispatch);
    EXPECT_EQ(options.max_conflict_checks, raw_fits ? 16'000'000u : 512'000'000u);
    HeapPlanStats stats{};
    ASSERT_TRUE(plan(stats, options));
    EXPECT_EQ(stats.raw_heap_bytes, raw);
    EXPECT_EQ(stats.planned_heap_bytes, capacity);
    EXPECT_EQ(stats.reused_buffer_count, raw_fits ? 0u : 1u);
    EXPECT_EQ(stats.fell_back_to_raw, raw_fits);
    EXPECT_EQ(addr(first) == addr(last), !raw_fits);
}

TEST_P(HbgHeapCapacityTest, LargeTaskGraphNeedsMoreHostMemoryButOnlyOneConflictCheck) {
    // Two outputs isolate the host budget from the search budget. The completion
    // matrix alone takes 24,000 * 375 * 8 bytes, above the default 64 MiB.
    auto first = produce();
    for (int i = 1; i < kTaskWindow - 1; ++i)
        submit(CoreTaskArgs{});
    auto last = produce({first.task_id()});
    constexpr uint64_t raw = 2 * kBufferBytes;
    const bool raw_fits = GetParam();
    const uint64_t capacity = raw_fits ? raw : kBufferBytes;
    const auto options = HeapPlanOptions::for_bind(raw, capacity);
    EXPECT_EQ(options.max_host_bytes, (raw_fits ? 64ULL : 512ULL) * 1024 * 1024);
    HeapPlanStats stats{};
    ASSERT_TRUE(plan(stats, options));
    EXPECT_GT(stats.estimated_host_bytes, simpler::hbg::kDefaultHeapPlannerMaxHostBytes);
    EXPECT_EQ(stats.raw_heap_bytes, raw);
    EXPECT_EQ(stats.planned_heap_bytes, capacity);
    EXPECT_EQ(stats.fell_back_to_raw, raw_fits);
    EXPECT_EQ(addr(first) == addr(last), !raw_fits);
}

INSTANTIATE_TEST_SUITE_P(RawLayoutFits, HbgHeapCapacityTest, ::testing::Bool());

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

TEST_F(HbgHeapPlannerTest, InterleavedGraphPass1HandlesBoundariesPredicatesSharedOutputsAndCacheHits) {
    // Matches the bind_recorded_graphs layout: ordinary tasks interleaved with multiple Graph shells
    // carrying inline or deferred execution storage, a shared tail-allocated packed output range,
    // boundary inputs (heap, external GM, zero-size), ordinary consumers of Graph outputs, and
    // predicates targeting both ordinary and Graph output buffers.
    static uint64_t repeat_epoch = 0;
    const uint64_t budget = simpler::hbg::kDefaultHeapPlannerMaxConflictChecks + 10000 + (repeat_epoch++) * 16;

    struct Snapshot {
        uint64_t planned_peak{0};
        uint32_t reused{0};
        uint32_t buffer_count{0};
        std::vector<uint64_t> tensor_addrs;
        std::vector<uint64_t> pred_addrs;
        std::vector<uint64_t> packed_bases;
        std::vector<uint64_t> packed_ends;
        std::vector<uint64_t> graph_exec_addrs;
    };

    auto capture_snapshot = [&](const HeapPlanStats &stats) -> Snapshot {
        Snapshot snap{};
        snap.planned_peak = stats.planned_heap_bytes;
        snap.reused = stats.reused_buffer_count;
        snap.buffer_count = stats.buffer_count;
        const int32_t total = orch.task_allocator.active_count();
        for (int32_t i = 0; i < total; ++i) {
            const auto &st = orch.sm_header->tasks.storage_at(i);
            const auto *ts = st.payload.tensor_data();
            for (int32_t j = 0; j < st.payload.tensor_count; ++j)
                snap.tensor_addrs.push_back(ts[j].buffer.addr);
            if (st.payload.predicate.op != PredicateOp::NONE) snap.pred_addrs.push_back(st.payload.predicate.addr);
            snap.packed_bases.push_back(reinterpret_cast<uint64_t>(st.task.packed_buffer_base));
            snap.packed_ends.push_back(reinterpret_cast<uint64_t>(st.task.packed_buffer_end));
            snap.graph_exec_addrs.push_back(st.task.graph_execution_address);
        }
        return snap;
    };

    auto run_graph_topology = [&](int dep_variant, uint64_t run_budget, bool expect_hit) -> Snapshot {
        begin_graph(orch.sm_header);
        // Non-identity reused prefix so Pass 1 speculatively rewrites earlier tasks on warm hits.
        auto pre0 = produce();
        auto pre1 = produce({pre0.task_id()});
        auto pred_src = produce();
        auto p0 = produce();
        auto p1 = produce();

        // Graph #0: inline execution storage allocated in task-id order, boundary heap input from
        // pre1, external GM input, zero-size heap tensor, and a predicate reading pred_src.
        auto pre1_ref = pre1.get_ref(0);
        auto pred_src_ref = pred_src.get_ref(0);
        Tensor ext_tensor = pred_src_ref;
        ext_tensor.buffer.addr = 0x4000;
        ext_tensor.owner_task_id = TaskId{};
        Tensor zero_tensor = pred_src_ref;
        zero_tensor.buffer.size = 0;
        CoreTaskPredicate g0_pred{};
        g0_pred.operand.tensor = &pred_src_ref;
        g0_pred.operand.ndims = 1;
        g0_pred.op = PredicateOp::GT;
        CoreTaskArgs g0_args;
        g0_args.add_output(output);  // Claim inline bump range to serve as Graph #0 execution storage.
        g0_args.add_input(pre1_ref);
        g0_args.add_input(ext_tensor);
        g0_args.add_input(zero_tensor);
        g0_args.set_predicate(g0_pred);
        TaskId g0_deps[]{pre1.task_id()};
        g0_args.set_dependencies(g0_deps, 1);
        auto g0 = submit(g0_args);

        // Interleaved ordinary tasks, including a fanin variant for secondary LRU testing and
        // >= 256 buffers so the placement is admitted to the cache.
        const TaskId chosen = (dep_variant == 0) ? p0.task_id() : p1.task_id();
        auto mid_reuse = produce({chosen});
        CoreTaskArgs tail_consumer_args;
        tail_consumer_args.add_input(pre1_ref);  // Patched below to point into shared Graph tail output.
        tail_consumer_args.add_output(output);
        CoreTaskPredicate tail_pred{};
        tail_pred.operand.tensor = &pred_src_ref;  // Patched below to point into shared Graph tail output.
        tail_pred.operand.ndims = 1;
        tail_pred.op = PredicateOp::GT;
        tail_consumer_args.set_predicate(tail_pred);
        TaskId tc_deps[]{g0.task_id()};
        tail_consumer_args.set_dependencies(tc_deps, 1);
        auto tail_consumer = submit(tail_consumer_args);

        for (int i = 0; i < 256; ++i)
            produce();

        // Graph #1: deferred (tail-allocated) execution storage + same shared tail output range.
        CoreTaskArgs g1_args;
        g1_args.add_input(mid_reuse.get_ref(0));
        TaskId g1_deps[]{mid_reuse.task_id()};
        g1_args.set_dependencies(g1_deps, 1);
        auto g1 = submit(g1_args);

        auto suffix = produce({g1.task_id(), tail_consumer.task_id()});
        (void)suffix;

        // Wire bind_recorded_graphs layout: Graph #0 uses its inline slot as execution storage;
        // Graph #1 reserves deferred execution storage at the tail; both share one packed output
        // range reserved at the very tail after all execution storage.
        auto &g0_entry = entry(g0.task_id());
        g0_entry.slot.task_kind = TaskKind::GRAPH;
        const uint64_t g0_exec_base = reinterpret_cast<uint64_t>(g0_entry.task.packed_buffer_base);
        const uint64_t g0_exec_end = reinterpret_cast<uint64_t>(g0_entry.task.packed_buffer_end);
        g0_entry.task.graph_execution_address = g0_exec_base;
        g0_entry.task.graph_execution_bytes = g0_exec_end - g0_exec_base;
        // Repoint Graph #0's arg 0 (originally its inline output) to an external tensor so its
        // boundary tensors reflect real Graph inputs rather than pointing inside execution storage.
        g0_entry.payload.tensor_data()[0].buffer.addr = 0x5000;

        void *g1_exec_base = nullptr;
        void *g1_exec_end = nullptr;
        EXPECT_TRUE(
            orch.task_allocator.reserve_deferred_heap(static_cast<int32_t>(kBufferBytes), &g1_exec_base, &g1_exec_end)
        );
        auto &g1_entry = entry(g1.task_id());
        g1_entry.slot.task_kind = TaskKind::GRAPH;
        g1_entry.task.graph_execution_address = reinterpret_cast<uint64_t>(g1_exec_base);
        g1_entry.task.graph_execution_bytes = kBufferBytes;

        void *shared_out_base = nullptr;
        void *shared_out_end = nullptr;
        EXPECT_TRUE(orch.task_allocator.reserve_deferred_heap(
            static_cast<int32_t>(2 * kBufferBytes), &shared_out_base, &shared_out_end
        ));
        g0_entry.task.packed_buffer_base = shared_out_base;
        g0_entry.task.packed_buffer_end = shared_out_end;
        g1_entry.task.packed_buffer_base = shared_out_base;
        g1_entry.task.packed_buffer_end = shared_out_end;

        // Point tail_consumer's input tensor and predicate inside Graph #0's tail output buffer.
        const uint64_t shared_out_vaddr = reinterpret_cast<uint64_t>(shared_out_base);
        auto &tc_entry = entry(tail_consumer.task_id());
        tc_entry.payload.tensor_data()[0].buffer.addr = shared_out_vaddr + 64;
        tc_entry.payload.tensor_data()[0].owner_task_id = g0.task_id();
        tc_entry.payload.predicate.addr = shared_out_vaddr + 128;

        HeapPlanOptions opts{};
        opts.max_conflict_checks = run_budget;
        HeapPlanStats stats{};
        EXPECT_TRUE(plan(stats, opts));
        EXPECT_EQ(stats.placement_cache_hit, expect_hit);
        EXPECT_FALSE(stats.fell_back_to_raw);

        // Verify key invariants on every run (cold, warm MRU, and secondary LRU).
        const auto &g0_desc = entry(g0.task_id()).task;
        const auto &g1_desc = entry(g1.task_id()).task;
        EXPECT_EQ(g0_desc.packed_buffer_base, g1_desc.packed_buffer_base);
        EXPECT_EQ(g0_desc.packed_buffer_end, g1_desc.packed_buffer_end);
        const uint64_t out_base = reinterpret_cast<uint64_t>(g0_desc.packed_buffer_base);
        const uint64_t out_end = reinterpret_cast<uint64_t>(g0_desc.packed_buffer_end);
        EXPECT_EQ(out_end - out_base, 2 * kBufferBytes);
        EXPECT_NE(g0_desc.graph_execution_address, g1_desc.graph_execution_address);
        EXPECT_EQ(entry(tail_consumer.task_id()).payload.tensor_data()[0].buffer.addr, out_base + 64);
        EXPECT_EQ(entry(tail_consumer.task_id()).payload.predicate.addr, out_base + 128);
        EXPECT_EQ(entry(g0.task_id()).payload.tensor_data()[0].buffer.addr, 0x5000u);
        EXPECT_EQ(entry(g0.task_id()).payload.tensor_data()[1].buffer.addr, addr(pre1));
        EXPECT_EQ(entry(g0.task_id()).payload.tensor_data()[2].buffer.addr, 0x4000u);
        EXPECT_EQ(entry(g0.task_id()).payload.tensor_data()[3].buffer.addr, HEAP_VIRTUAL_BASE);
        EXPECT_EQ(entry(g0.task_id()).payload.predicate.addr, addr(pred_src));
        EXPECT_EQ(addr(pre0), addr(pre1));
        EXPECT_EQ(addr(mid_reuse), dep_variant == 0 ? addr(p0) : addr(p1));
        return capture_snapshot(stats);
    };

    const Snapshot cold_a = run_graph_topology(0, budget, false);
    const Snapshot warm_a = run_graph_topology(0, budget, true);
    EXPECT_EQ(warm_a.planned_peak, cold_a.planned_peak);
    EXPECT_EQ(warm_a.reused, cold_a.reused);
    EXPECT_EQ(warm_a.buffer_count, cold_a.buffer_count);
    EXPECT_EQ(warm_a.tensor_addrs, cold_a.tensor_addrs);
    EXPECT_EQ(warm_a.pred_addrs, cold_a.pred_addrs);
    EXPECT_EQ(warm_a.packed_bases, cold_a.packed_bases);
    EXPECT_EQ(warm_a.packed_ends, cold_a.packed_ends);
    EXPECT_EQ(warm_a.graph_exec_addrs, cold_a.graph_exec_addrs);

    // Same header, distinct topology B -> cold miss, then A hits secondary LRU, then B hits secondary LRU.
    const Snapshot cold_b = run_graph_topology(1, budget, false);
    const Snapshot sec_a = run_graph_topology(0, budget, true);
    const Snapshot sec_b = run_graph_topology(1, budget, true);
    EXPECT_EQ(sec_a.tensor_addrs, cold_a.tensor_addrs);
    EXPECT_EQ(sec_a.pred_addrs, cold_a.pred_addrs);
    EXPECT_EQ(sec_a.packed_bases, cold_a.packed_bases);
    EXPECT_EQ(sec_a.graph_exec_addrs, cold_a.graph_exec_addrs);
    EXPECT_EQ(sec_b.tensor_addrs, cold_b.tensor_addrs);
    EXPECT_EQ(sec_b.pred_addrs, cold_b.pred_addrs);
    EXPECT_EQ(sec_b.packed_bases, cold_b.packed_bases);
    EXPECT_EQ(sec_b.graph_exec_addrs, cold_b.graph_exec_addrs);
}

TEST_F(HbgHeapPlannerTest, MalformedDuplicateGraphOutputRangeRollsBackSpeculativeRewrites) {
    static uint64_t repeat_epoch = 0;
    const uint64_t budget = simpler::hbg::kDefaultHeapPlannerMaxConflictChecks + 20000 + (repeat_epoch++) * 16;

    auto build_two_graph_run = [&](TaskId &g0_out, TaskId &g1_out) {
        begin_graph(orch.sm_header);
        auto pre0 = produce();
        auto pre1 = produce({pre0.task_id()});
        CoreTaskArgs g_args;
        g_args.add_input(pre1.get_ref(0));
        TaskId deps[]{pre1.task_id()};
        g_args.set_dependencies(deps, 1);
        g0_out = submit(g_args).task_id();
        for (int i = 0; i < 256; ++i)
            produce();
        g1_out = submit(g_args).task_id();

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

        auto &g0_entry = entry(g0_out);
        g0_entry.slot.task_kind = TaskKind::GRAPH;
        g0_entry.task.graph_execution_address = reinterpret_cast<uint64_t>(g0_exec_base);
        g0_entry.task.graph_execution_bytes = kBufferBytes;
        g0_entry.task.packed_buffer_base = shared_base;
        g0_entry.task.packed_buffer_end = shared_end;

        auto &g1_entry = entry(g1_out);
        g1_entry.slot.task_kind = TaskKind::GRAPH;
        g1_entry.task.graph_execution_address = reinterpret_cast<uint64_t>(g1_exec_base);
        g1_entry.task.graph_execution_bytes = kBufferBytes;
        g1_entry.task.packed_buffer_base = shared_base;
        g1_entry.task.packed_buffer_end = shared_end;
    };

    // Warm the cache so speculative Pass-1 rewriting is active before Graph #1 is reached.
    HeapPlanOptions opts{};
    opts.max_conflict_checks = budget;
    TaskId g0{}, g1{};
    ASSERT_NO_FATAL_FAILURE(build_two_graph_run(g0, g1));
    HeapPlanStats stats{};
    ASSERT_TRUE(plan(stats, opts));
    EXPECT_FALSE(stats.placement_cache_hit);

    ASSERT_NO_FATAL_FAILURE(build_two_graph_run(g0, g1));
    stats = {};
    ASSERT_TRUE(plan(stats, opts));
    EXPECT_TRUE(stats.placement_cache_hit);

    auto assert_fails_with_full_rollback = [&](auto corrupt_g1) {
        ASSERT_NO_FATAL_FAILURE(build_two_graph_run(g0, g1));
        corrupt_g1(entry(g1));
        const int32_t total = orch.task_allocator.active_count();
        std::vector<uint64_t> original_addrs;
        for (int32_t i = 0; i < total; ++i) {
            const auto &p = orch.sm_header->tasks.storage_at(i).payload;
            for (int32_t j = 0; j < p.tensor_count; ++j)
                original_addrs.push_back(p.tensor_data()[j].buffer.addr);
        }
        HeapPlanStats fail_stats{};
        EXPECT_FALSE(plan(fail_stats, opts));
        size_t idx = 0;
        for (int32_t i = 0; i < total; ++i) {
            const auto &p = orch.sm_header->tasks.storage_at(i).payload;
            for (int32_t j = 0; j < p.tensor_count; ++j, ++idx) {
                EXPECT_EQ(p.tensor_data()[j].buffer.addr, original_addrs[idx]) << "task " << i << " arg " << j;
            }
        }
    };

    // Case 1: duplicate packed_buffer_base with mismatched packed_buffer_end.
    assert_fails_with_full_rollback([](ChipTaskStorage &st) {
        st.task.packed_buffer_end = static_cast<char *>(st.task.packed_buffer_base) + kBufferBytes;
    });
    // Case 2: duplicate packed_buffer_base..end with graph_execution_bytes == 0.
    assert_fails_with_full_rollback([](ChipTaskStorage &st) {
        st.task.graph_execution_address = 0;
        st.task.graph_execution_bytes = 0;
    });
}

TEST_F(HbgHeapPlannerTest, OutOfOrderGraphBuffersFallBackToPass2AndRejectOverlap) {
    static uint64_t repeat_epoch = 0;
    const uint64_t budget = simpler::hbg::kDefaultHeapPlannerMaxConflictChecks + 30000 + (repeat_epoch++) * 16;

    // Deliberately place Graph #0's execution storage at a higher vaddr than Graph #0's packed output,
    // and interleave ordinary tasks between Graph #0 and Graph #1 to force Pass-2 sorting fallback.
    auto run_out_of_order = [&](bool expect_hit) {
        begin_graph(orch.sm_header);
        auto pre0 = produce();
        auto pre1 = produce({pre0.task_id()});
        CoreTaskArgs g_args;
        g_args.add_input(pre1.get_ref(0));
        TaskId deps[]{pre1.task_id()};
        g_args.set_dependencies(deps, 1);
        auto g0 = submit(g_args);
        for (int i = 0; i < 256; ++i)
            produce();
        auto g1 = submit(g_args);

        void *shared_base = nullptr;
        void *shared_end = nullptr;
        void *g1_exec_base = nullptr;
        void *g1_exec_end = nullptr;
        void *g0_exec_base = nullptr;
        void *g0_exec_end = nullptr;
        ASSERT_TRUE(
            orch.task_allocator.reserve_deferred_heap(static_cast<int32_t>(2 * kBufferBytes), &shared_base, &shared_end)
        );
        // Reserve g1_exec BEFORE g0_exec so tail_exec_buffers is strictly descending (out of order).
        ASSERT_TRUE(
            orch.task_allocator.reserve_deferred_heap(static_cast<int32_t>(kBufferBytes), &g1_exec_base, &g1_exec_end)
        );
        ASSERT_TRUE(
            orch.task_allocator.reserve_deferred_heap(static_cast<int32_t>(kBufferBytes), &g0_exec_base, &g0_exec_end)
        );

        auto &g0_entry = entry(g0.task_id());
        g0_entry.slot.task_kind = TaskKind::GRAPH;
        g0_entry.task.graph_execution_address = reinterpret_cast<uint64_t>(g0_exec_base);
        g0_entry.task.graph_execution_bytes = kBufferBytes;
        g0_entry.task.packed_buffer_base = shared_base;
        g0_entry.task.packed_buffer_end = shared_end;

        auto &g1_entry = entry(g1.task_id());
        g1_entry.slot.task_kind = TaskKind::GRAPH;
        g1_entry.task.graph_execution_address = reinterpret_cast<uint64_t>(g1_exec_base);
        g1_entry.task.graph_execution_bytes = kBufferBytes;
        g1_entry.task.packed_buffer_base = shared_base;
        g1_entry.task.packed_buffer_end = shared_end;

        HeapPlanOptions opts{};
        opts.max_conflict_checks = budget;
        HeapPlanStats stats{};
        ASSERT_TRUE(plan(stats, opts));
        EXPECT_EQ(stats.placement_cache_hit, expect_hit);
        EXPECT_FALSE(stats.fell_back_to_raw);
        EXPECT_EQ(stats.planned_heap_bytes, stats.raw_heap_bytes - kBufferBytes);
        EXPECT_EQ(addr(pre0), addr(pre1));
        EXPECT_EQ(g0_entry.task.packed_buffer_base, g1_entry.task.packed_buffer_base);
        EXPECT_EQ(g0_entry.task.packed_buffer_end, g1_entry.task.packed_buffer_end);
        EXPECT_NE(g0_entry.task.graph_execution_address, g1_entry.task.graph_execution_address);
        EXPECT_EQ(g0_entry.payload.tensor_data()[0].buffer.addr, addr(pre1));
        EXPECT_EQ(g1_entry.payload.tensor_data()[0].buffer.addr, addr(pre1));
    };

    ASSERT_NO_FATAL_FAILURE(run_out_of_order(false));
    ASSERT_NO_FATAL_FAILURE(run_out_of_order(true));

    // Overlapping execution and packed output buffers on a Graph task must be rejected cleanly.
    begin_graph(orch.sm_header);
    auto g = submit(CoreTaskArgs{});
    void *buf_base = nullptr;
    void *buf_end = nullptr;
    ASSERT_TRUE(orch.task_allocator.reserve_deferred_heap(static_cast<int32_t>(2 * kBufferBytes), &buf_base, &buf_end));
    auto &g_entry = entry(g.task_id());
    g_entry.slot.task_kind = TaskKind::GRAPH;
    g_entry.task.graph_execution_address = reinterpret_cast<uint64_t>(buf_base);
    g_entry.task.graph_execution_bytes = kBufferBytes;
    g_entry.task.packed_buffer_base = buf_base;
    g_entry.task.packed_buffer_end = buf_end;
    HeapPlanStats overlap_stats{};
    EXPECT_FALSE(plan(overlap_stats));

    // The same overlapping layout must also be rejected before raw fallback under a tight host budget.
    begin_graph(orch.sm_header);
    auto g_tight = submit(CoreTaskArgs{});
    void *tight_base = nullptr;
    void *tight_end = nullptr;
    ASSERT_TRUE(
        orch.task_allocator.reserve_deferred_heap(static_cast<int32_t>(2 * kBufferBytes), &tight_base, &tight_end)
    );
    auto &g_tight_entry = entry(g_tight.task_id());
    g_tight_entry.slot.task_kind = TaskKind::GRAPH;
    g_tight_entry.task.graph_execution_address = reinterpret_cast<uint64_t>(tight_base);
    g_tight_entry.task.graph_execution_bytes = kBufferBytes;
    g_tight_entry.task.packed_buffer_base = tight_base;
    g_tight_entry.task.packed_buffer_end = tight_end;
    HeapPlanOptions tight_opts{};
    tight_opts.max_host_bytes = 8;
    HeapPlanStats tight_overlap_stats{};
    EXPECT_FALSE(plan(tight_overlap_stats, tight_opts));
    EXPECT_FALSE(tight_overlap_stats.fell_back_to_raw);

    // Disjoint Graph execution and packed output ranges under the same tight host budget still fall back to raw.
    begin_graph(orch.sm_header);
    auto g_disjoint = submit(CoreTaskArgs{});
    void *disjoint_exec_base = nullptr;
    void *disjoint_exec_end = nullptr;
    void *disjoint_out_base = nullptr;
    void *disjoint_out_end = nullptr;
    ASSERT_TRUE(orch.task_allocator.reserve_deferred_heap(
        static_cast<int32_t>(kBufferBytes), &disjoint_exec_base, &disjoint_exec_end
    ));
    ASSERT_TRUE(orch.task_allocator.reserve_deferred_heap(
        static_cast<int32_t>(kBufferBytes), &disjoint_out_base, &disjoint_out_end
    ));
    auto &g_disjoint_entry = entry(g_disjoint.task_id());
    g_disjoint_entry.slot.task_kind = TaskKind::GRAPH;
    g_disjoint_entry.task.graph_execution_address = reinterpret_cast<uint64_t>(disjoint_exec_base);
    g_disjoint_entry.task.graph_execution_bytes = kBufferBytes;
    g_disjoint_entry.task.packed_buffer_base = disjoint_out_base;
    g_disjoint_entry.task.packed_buffer_end = disjoint_out_end;
    HeapPlanStats tight_disjoint_stats{};
    EXPECT_TRUE(plan(tight_disjoint_stats, tight_opts));
    EXPECT_TRUE(tight_disjoint_stats.fell_back_to_raw);
    EXPECT_EQ(tight_disjoint_stats.planned_heap_bytes, tight_disjoint_stats.raw_heap_bytes);

    // Out-of-order descending Graph output ranges switch deduplication to the map path while
    // preserving duplicate-base validation (matching end + execution storage).
    auto setup_descending_graphs = [&](bool duplicate_mismatched_end, bool duplicate_without_exec) {
        begin_graph(orch.sm_header);
        auto g_hi = submit(CoreTaskArgs{});
        auto g_lo = submit(CoreTaskArgs{});
        auto g_dup = submit(CoreTaskArgs{});
        void *lo_out_base = nullptr;
        void *lo_out_end = nullptr;
        void *hi_out_base = nullptr;
        void *hi_out_end = nullptr;
        void *exec0_base = nullptr;
        void *exec0_end = nullptr;
        void *exec1_base = nullptr;
        void *exec1_end = nullptr;
        void *exec2_base = nullptr;
        void *exec2_end = nullptr;
        ASSERT_TRUE(
            orch.task_allocator.reserve_deferred_heap(static_cast<int32_t>(2 * kBufferBytes), &lo_out_base, &lo_out_end)
        );
        ASSERT_TRUE(
            orch.task_allocator.reserve_deferred_heap(static_cast<int32_t>(kBufferBytes), &hi_out_base, &hi_out_end)
        );
        ASSERT_TRUE(
            orch.task_allocator.reserve_deferred_heap(static_cast<int32_t>(kBufferBytes), &exec0_base, &exec0_end)
        );
        ASSERT_TRUE(
            orch.task_allocator.reserve_deferred_heap(static_cast<int32_t>(kBufferBytes), &exec1_base, &exec1_end)
        );
        ASSERT_TRUE(
            orch.task_allocator.reserve_deferred_heap(static_cast<int32_t>(kBufferBytes), &exec2_base, &exec2_end)
        );

        auto &hi = entry(g_hi.task_id());
        hi.slot.task_kind = TaskKind::GRAPH;
        hi.task.graph_execution_address = reinterpret_cast<uint64_t>(exec0_base);
        hi.task.graph_execution_bytes = kBufferBytes;
        hi.task.packed_buffer_base = hi_out_base;
        hi.task.packed_buffer_end = hi_out_end;

        auto &lo = entry(g_lo.task_id());
        lo.slot.task_kind = TaskKind::GRAPH;
        lo.task.graph_execution_address = reinterpret_cast<uint64_t>(exec1_base);
        lo.task.graph_execution_bytes = kBufferBytes;
        lo.task.packed_buffer_base = lo_out_base;
        lo.task.packed_buffer_end = lo_out_end;

        auto &dup = entry(g_dup.task_id());
        dup.slot.task_kind = TaskKind::GRAPH;
        dup.task.graph_execution_address = duplicate_without_exec ? 0 : reinterpret_cast<uint64_t>(exec2_base);
        dup.task.graph_execution_bytes = duplicate_without_exec ? 0 : kBufferBytes;
        dup.task.packed_buffer_base = lo_out_base;
        dup.task.packed_buffer_end =
            duplicate_mismatched_end ?
                reinterpret_cast<void *>(reinterpret_cast<uint64_t>(lo_out_base) + kBufferBytes) :
                lo_out_end;
    };

    ASSERT_NO_FATAL_FAILURE(setup_descending_graphs(false, false));
    HeapPlanStats desc_ok_stats{};
    EXPECT_TRUE(plan(desc_ok_stats));
    EXPECT_EQ(desc_ok_stats.buffer_count, 5u);

    ASSERT_NO_FATAL_FAILURE(setup_descending_graphs(true, false));
    HeapPlanStats desc_bad_end_stats{};
    EXPECT_FALSE(plan(desc_bad_end_stats));

    ASSERT_NO_FATAL_FAILURE(setup_descending_graphs(false, true));
    HeapPlanStats desc_no_exec_stats{};
    EXPECT_FALSE(plan(desc_no_exec_stats));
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

TEST_F(HbgHeapPlannerTest, ConflictSearchRecoversTheTwoSlotLayout) {
    std::vector<simpler::hbg::HeapBuffer> buffers(4);
    const std::vector<std::vector<int32_t>> users{{1}, {4}, {2, 5}, {0, 3}};
    for (size_t i = 0; i < buffers.size(); ++i) {
        buffers[i].vaddr = i * kBufferBytes;
        buffers[i].vsize = (4 - i) * kBufferBytes / 4;
        buffers[i].users = users[i];
    }
    const std::vector<std::vector<int32_t>> chain{{}, {0}, {1}, {2}, {3}, {4}};
    std::vector<uint8_t> flags(6);
    uint64_t peak = 0;
    const auto search = [&](uint64_t checks = 0) {
        return simpler::hbg::pack_graph_heap(
            buffers, chain, flags, peak, checks, true, HeapPlacementStrategy::CONFLICT_SEARCH
        );
    };
    ASSERT_TRUE(simpler::hbg::pack_graph_heap(buffers, chain, flags, peak));
    EXPECT_EQ(peak, 2304u);
    ASSERT_TRUE(search());
    EXPECT_EQ(peak, 1792u);
    EXPECT_EQ(buffers[0].new_offset, 0u);
    EXPECT_EQ(buffers[1].new_offset, 1024u);
    EXPECT_EQ(buffers[2].new_offset, 0u);
    EXPECT_EQ(buffers[3].new_offset, 1024u);

    // Enough checks to pack once, but not to build the whole conflict graph.
    ASSERT_TRUE(search(6));
    EXPECT_EQ(peak, 2304u);

    // Early dispatch leaves A unordered with B.
    flags[2] = ED_FLAG_CANDIDATE;
    ASSERT_TRUE(search());
    EXPECT_EQ(peak, 2560u);
}

TEST_F(HbgHeapPlannerTest, ConflictSearchPacksEveryDeclarationOrderOfAChain) {
    const std::vector<std::vector<int32_t>> chain{{}, {0}, {1}, {2}, {3}};
    std::vector<int32_t> order{0, 1, 2, 3};
    do {
        std::vector<simpler::hbg::HeapBuffer> buffers(order.size());
        for (size_t i = 0; i < order.size(); ++i) {
            buffers[i].vaddr = i * kBufferBytes;
            buffers[i].vsize = kBufferBytes;
            buffers[i].users = {order[i], order[i] + 1};
        }
        uint64_t peak = 0;
        ASSERT_TRUE(
            simpler::hbg::pack_graph_heap(
                buffers, chain, std::vector<uint8_t>(chain.size()), peak, 0, true,
                HeapPlacementStrategy::CONFLICT_SEARCH
            )
        );
        EXPECT_EQ(peak, 2 * kBufferBytes);
        for (size_t i = 1; i < order.size(); ++i)
            EXPECT_EQ(buffers[i].new_offset == buffers[0].new_offset, order[i] % 2 == order[0] % 2);
    } while (std::next_permutation(order.begin(), order.end()));
}

TEST_F(HbgHeapPlannerTest, ConflictSearchProtectsFixedAndPinnedBuffers) {
    // The 1152-byte buffer can omit 896 bytes of padding at the very top.
    std::vector<simpler::hbg::HeapBuffer> buffers(16);
    for (size_t i = 0; i < buffers.size(); ++i) {
        buffers[i].vaddr = i * 2048;
        buffers[i].vsize = 2048;
        buffers[i].pinned = true;
    }
    buffers[14].vsize = 1152;
    buffers[15].vsize = 1024;
    uint64_t peak = 0;
    ASSERT_TRUE(
        simpler::hbg::pack_graph_heap(buffers, {{}}, {0}, peak, 0, true, HeapPlacementStrategy::CONFLICT_SEARCH)
    );
    EXPECT_EQ(peak, 14 * 2048 + 1024 + 1152);
    for (const auto &a : buffers) {
        EXPECT_LE(a.new_offset + a.aligned_size, peak);
        for (const auto &b : buffers)
            if (&a != &b)
                EXPECT_TRUE(
                    a.new_offset + a.aligned_size <= b.new_offset || b.new_offset + b.aligned_size <= a.new_offset
                );
    }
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

TEST_F(HbgHeapPlannerTest, PackGraphHeapRespectEarlyDispatchPolicy) {
    auto make_chain_buffers = []() {
        std::vector<simpler::hbg::HeapBuffer> buffers(4);
        for (int32_t i = 0; i < 4; ++i) {
            buffers[i].vaddr = static_cast<uint64_t>(i) * kBufferBytes;
            buffers[i].vsize = kBufferBytes;
            buffers[i].users = {i};
            if (i + 1 < 4) buffers[i].users.push_back(i + 1);
        }
        return buffers;
    };
    const std::vector<std::vector<int32_t>> fanins{{}, {0}, {1}, {2}};
    const std::vector<uint8_t> ed_flags{0, ED_FLAG_CANDIDATE, ED_FLAG_CANDIDATE, ED_FLAG_CANDIDATE};

    auto conservative = make_chain_buffers();
    uint64_t conservative_peak = 0;
    ASSERT_TRUE(simpler::hbg::pack_graph_heap(conservative, fanins, ed_flags, conservative_peak));
    EXPECT_EQ(conservative_peak, 4 * kBufferBytes);

    auto relaxed = make_chain_buffers();
    uint64_t relaxed_peak = 0;
    ASSERT_TRUE(
        simpler::hbg::pack_graph_heap(
            relaxed, fanins, ed_flags, relaxed_peak, simpler::hbg::kDefaultHeapPlannerMaxConflictChecks,
            /*respect_early_dispatch=*/false
        )
    );
    EXPECT_EQ(relaxed_peak, 2 * kBufferBytes);
    EXPECT_NE(relaxed[0].new_offset, relaxed[1].new_offset);
    EXPECT_NE(relaxed[1].new_offset, relaxed[2].new_offset);
    EXPECT_NE(relaxed[2].new_offset, relaxed[3].new_offset);
    EXPECT_EQ(relaxed[0].new_offset, relaxed[2].new_offset);
    EXPECT_EQ(relaxed[1].new_offset, relaxed[3].new_offset);

    auto mismatched = make_chain_buffers();
    uint64_t mismatched_peak = 0;
    EXPECT_FALSE(
        simpler::hbg::pack_graph_heap(
            mismatched, fanins, {0, ED_FLAG_CANDIDATE}, mismatched_peak,
            simpler::hbg::kDefaultHeapPlannerMaxConflictChecks, /*respect_early_dispatch=*/false
        )
    );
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

TEST_F(HbgHeapPlannerTest, StreamingMruRejectsSwappedReadersWithIdenticalUserCounts) {
    // Two same-header graphs where buffers p0 and p1 each have identical user_count (2),
    // differing only in which later consumer reads which buffer. Streaming MRU verification
    // must reject the swap, flush verified prefix users via abort_stream_mru, and cache both.
    static uint64_t repeat_epoch = 0;
    const uint64_t shared_budget = simpler::hbg::kDefaultHeapPlannerMaxConflictChecks + 50100 + (repeat_epoch++) * 16;
    auto *sm_base = orch.sm_header;

    auto run_variant = [&](bool swap_readers, bool expect_hit) {
        begin_graph(sm_base);
        auto pre0 = produce();
        auto pre1 = produce({pre0.task_id()});
        auto p0 = produce();
        auto p1 = produce();
        // Keep both consumers' task fanins identical ({p0, p1}) across variants so AUTO-scope
        // dependency inference never alters task keys; only each buffer's user list changes.
        // Variant A: c0 reads p0, c1 reads p1 -> p0 dies at c0, so after_c0 can reuse p0.
        // Variant B: c0 reads p1, c1 reads p0 -> p0 stays live through c1 (cannot alias after_c0).
        TaskId both_deps[2] = {p0.task_id(), p1.task_id()};
        CoreTaskArgs c0_args;
        c0_args.add_input(swap_readers ? p1.get_ref(0) : p0.get_ref(0));
        c0_args.add_output(output);
        c0_args.set_dependencies(both_deps, 2);
        auto c0 = submit(c0_args);

        CoreTaskArgs c1_args;
        c1_args.add_input(swap_readers ? p0.get_ref(0) : p1.get_ref(0));
        c1_args.add_output(output);
        c1_args.set_dependencies(both_deps, 2);
        auto c1 = submit(c1_args);

        const auto &c0_payload = entry(c0.task_id()).payload;
        const auto &c1_payload = entry(c1.task_id()).payload;
        ASSERT_EQ(c0_payload.fanin_count, 2);
        ASSERT_EQ(c1_payload.fanin_count, 2);
        EXPECT_EQ(c0_payload.fanin_data()[0], p0.task_id().local_id());
        EXPECT_EQ(c0_payload.fanin_data()[1], p1.task_id().local_id());
        EXPECT_EQ(c1_payload.fanin_data()[0], p0.task_id().local_id());
        EXPECT_EQ(c1_payload.fanin_data()[1], p1.task_id().local_id());

        // Task depending only on c0: can reuse p0 only when swap_readers == false.
        auto after_c0 = produce({c0.task_id()});
        for (int i = 0; i < 256; ++i)
            (void)produce();

        HeapPlanOptions options{};
        options.max_conflict_checks = shared_budget;
        HeapPlanStats stats{};
        ASSERT_TRUE(plan(stats, options));
        EXPECT_EQ(stats.placement_cache_hit, expect_hit);
        EXPECT_FALSE(stats.fell_back_to_raw);
        EXPECT_EQ(addr(pre0), addr(pre1));
        if (!swap_readers) {
            EXPECT_EQ(addr(after_c0), addr(p0));
        } else {
            EXPECT_NE(addr(after_c0), addr(p0));
        }
        (void)c1;
    };

    run_variant(false, false);
    run_variant(false, true);
    run_variant(true, false);
    run_variant(false, true);
    run_variant(true, true);
}

TEST_F(HbgHeapPlannerTest, StreamingMruRejectsCompletedTaskStateAndBufferSplitDiff) {
    static uint64_t repeat_epoch = 0;
    const uint64_t epoch_base = (repeat_epoch++) * 16;
    const uint64_t budget_completed = simpler::hbg::kDefaultHeapPlannerMaxConflictChecks + 50200 + epoch_base;
    const uint64_t budget_split = simpler::hbg::kDefaultHeapPlannerMaxConflictChecks + 50201 + epoch_base;
    auto *sm_base = orch.sm_header;

    // Part A: same-header graphs differing only in whether task 0 is already completed (dead buffer vs live buffer).
    auto run_completed = [&](bool mark_first_completed, bool expect_hit) {
        begin_graph(sm_base);
        auto t0 = produce();
        auto t1 = produce({t0.task_id()});
        for (int i = 0; i < 256; ++i)
            (void)produce();
        if (mark_first_completed) {
            orch.sm_header->tasks.store_completed(t0.task_id().local_id());
        }
        HeapPlanOptions options{};
        options.max_conflict_checks = budget_completed;
        HeapPlanStats stats{};
        ASSERT_TRUE(plan(stats, options));
        EXPECT_EQ(stats.placement_cache_hit, expect_hit);
        if (mark_first_completed) {
            EXPECT_EQ(entry(t0.task_id()).payload.tensor_data()[0].buffer.size, 0u);
            EXPECT_EQ(addr(t0), HEAP_VIRTUAL_BASE);
            EXPECT_EQ(addr(t1), HEAP_VIRTUAL_BASE);
        } else {
            EXPECT_GT(entry(t0.task_id()).payload.tensor_data()[0].buffer.size, 0u);
            EXPECT_EQ(addr(t0), addr(t1));
        }
    };
    run_completed(false, false);
    run_completed(true, false);
    run_completed(false, true);
    run_completed(true, true);
    run_completed(true, true);

    // Part B: same raw_heap_bytes & ntasks, differing only in whether task 0's 2-slot packed range
    // splits into 2 owned buffers or falls back to 1 merged buffer with fallback owner user.
    auto run_split = [&](bool force_fallback_merge, bool expect_hit) {
        begin_graph(sm_base);
        CoreTaskArgs two_out;
        two_out.add_output(output);
        two_out.add_output(output);
        auto t0 = submit(two_out);
        if (force_fallback_merge) {
            // Clearing owner on tensor 0 prevents split_owned_buffer_range from starting at base,
            // forcing a single fallback buffer with has_fallback_owner_user=1.
            entry(t0.task_id()).payload.tensor_data()[0].owner_task_id = TaskId::invalid();
        }
        CoreTaskArgs read_first;
        read_first.add_input(t0.get_ref(0));
        read_first.add_output(output);
        auto t1 = submit(read_first);
        for (int i = 0; i < 256; ++i)
            (void)produce();

        HeapPlanOptions options{};
        options.max_conflict_checks = budget_split;
        HeapPlanStats stats{};
        ASSERT_TRUE(plan(stats, options));
        EXPECT_EQ(stats.placement_cache_hit, expect_hit);
        EXPECT_EQ(stats.buffer_count, force_fallback_merge ? 258u : 259u);
        (void)t1;
    };
    run_split(false, false);
    run_split(true, false);
    run_split(false, true);
    run_split(true, true);
}

TEST_F(HbgHeapPlannerTest, OrdinaryTailOrdinarySpeculationRollbackAndTailUserMismatch) {
    static uint64_t repeat_epoch = 0;
    const uint64_t shared_budget = simpler::hbg::kDefaultHeapPlannerMaxConflictChecks + 50300 + (repeat_epoch++) * 16;
    auto *sm_base = orch.sm_header;

    struct GraphFixtureIds {
        TaskId pre0;
        TaskId pre1;
        TaskId g0;
        TaskId tail_consumer;
        TaskId pred_only_task;
        TaskId post_reuser;
        TaskId last_task;
        uint64_t shared_base{0};
    };

    auto build_fixture = [&](bool use_alt_tail_pred, bool corrupt_late_extent) -> GraphFixtureIds {
        begin_graph(sm_base);
        auto pre0 = produce();
        // Zero-size tensor before speculative suffix
        auto pre1 = produce({pre0.task_id()});
        auto z_before = produce();
        entry(z_before.task_id()).payload.tensor_data()[0].buffer.size = 0;

        CoreTaskArgs g0_args;
        g0_args.add_input(pre1.get_ref(0));
        TaskId pre1_dep = pre1.task_id();
        g0_args.set_dependencies(&pre1_dep, 1);
        auto g0_res = submit(g0_args);
        CoreTaskArgs tc_args;
        tc_args.add_input(pre1.get_ref(0));
        tc_args.add_output(output);
        TaskId g0_dep = g0_res.task_id();
        tc_args.set_dependencies(&g0_dep, 1);
        auto tc = submit(tc_args);

        // Two identical-fanin sibling tasks reading pre1 untouched; moving only the tail predicate
        // between them keeps every task key and ordinary-buffer user list identical while changing
        // the tail_users sequence from [tc, pred_only] to [tc, pred_alt].
        CoreTaskArgs po_args;
        po_args.add_input(pre1.get_ref(0));
        po_args.add_output(output);
        po_args.set_dependencies(&g0_dep, 1);
        auto pred_only = submit(po_args);

        CoreTaskArgs pa_args;
        pa_args.add_input(pre1.get_ref(0));
        pa_args.add_output(output);
        pa_args.set_dependencies(&g0_dep, 1);
        auto pred_alt = submit(pa_args);

        // Ordinary speculative suffix after tail references + zero-size tensor after.
        auto post_p = produce();
        auto post_r = produce({post_p.task_id()});
        auto z_after = produce();
        entry(z_after.task_id()).payload.tensor_data()[0].buffer.size = 0;

        TaskId last_id{};
        for (int i = 0; i < 256; ++i)
            last_id = produce().task_id();

        void *exec_base = nullptr;
        void *exec_end = nullptr;
        void *out_base = nullptr;
        void *out_end = nullptr;
        EXPECT_TRUE(
            orch.task_allocator.reserve_deferred_heap(static_cast<int32_t>(kBufferBytes), &exec_base, &exec_end)
        );
        EXPECT_TRUE(
            orch.task_allocator.reserve_deferred_heap(static_cast<int32_t>(2 * kBufferBytes), &out_base, &out_end)
        );

        auto &g0_st = entry(g0_res.task_id());
        g0_st.slot.task_kind = TaskKind::GRAPH;
        g0_st.task.graph_execution_address = reinterpret_cast<uint64_t>(exec_base);
        g0_st.task.graph_execution_bytes = kBufferBytes;
        g0_st.task.packed_buffer_base = out_base;
        g0_st.task.packed_buffer_end = out_end;

        const uint64_t tail_addr = reinterpret_cast<uint64_t>(out_base) + 64;
        auto &tc_st = entry(tc.task_id());
        tc_st.payload.tensor_data()[0].buffer.addr = tail_addr;
        tc_st.payload.tensor_data()[0].owner_task_id = g0_res.task_id();

        // Tail predicate without tail tensor moves between pred_only and pred_alt.
        TaskId pred_target = use_alt_tail_pred ? pred_alt.task_id() : pred_only.task_id();
        auto &p_st = entry(pred_target);
        p_st.payload.predicate.op = PredicateOp::EQ;
        p_st.payload.predicate.addr = reinterpret_cast<uint64_t>(out_base) + 128;
        p_st.payload.predicate.elem_size = 4;

        if (corrupt_late_extent) {
            entry(last_id).payload.tensor_data()[0].buffer.size = kBufferBytes * 4;
        }
        return {pre0.task_id(), pre1.task_id(),   g0_res.task_id(), tc.task_id(),
                pred_target,    post_r.task_id(), last_id,          reinterpret_cast<uint64_t>(out_base)};
    };

    HeapPlanOptions options{};
    options.max_conflict_checks = shared_budget;

    // 1. Cold miss + warm MRU hit verifying ordinary->tail->ordinary speculation & tail predicate rewrite.
    auto ids1 = build_fixture(false, false);
    const uint64_t raw_pre1 = entry(ids1.pre1).payload.tensor_data()[0].buffer.addr;
    const uint64_t raw_post_r = entry(ids1.post_reuser).payload.tensor_data()[0].buffer.addr;
    HeapPlanStats stats{};
    ASSERT_TRUE(plan(stats, options));
    EXPECT_FALSE(stats.placement_cache_hit);
    const uint64_t expected_pre1 = entry(ids1.pre1).payload.tensor_data()[0].buffer.addr;
    const uint64_t expected_post_r = entry(ids1.post_reuser).payload.tensor_data()[0].buffer.addr;
    EXPECT_NE(expected_pre1, raw_pre1);
    EXPECT_NE(expected_post_r, raw_post_r);
    const uint64_t expected_tail_base = reinterpret_cast<uint64_t>(entry(ids1.g0).task.packed_buffer_base);
    EXPECT_EQ(entry(ids1.tail_consumer).payload.tensor_data()[0].buffer.addr, expected_tail_base + 64);
    EXPECT_EQ(entry(ids1.pred_only_task).payload.predicate.addr, expected_tail_base + 128);

    auto ids2 = build_fixture(false, false);
    stats = {};
    ASSERT_TRUE(plan(stats, options));
    EXPECT_TRUE(stats.placement_cache_hit);
    EXPECT_EQ(entry(ids2.pre1).payload.tensor_data()[0].buffer.addr, expected_pre1);
    EXPECT_EQ(entry(ids2.post_reuser).payload.tensor_data()[0].buffer.addr, expected_post_r);
    EXPECT_EQ(entry(ids2.tail_consumer).payload.tensor_data()[0].buffer.addr, expected_tail_base + 64);
    EXPECT_EQ(entry(ids2.pred_only_task).payload.predicate.addr, expected_tail_base + 128);

    // 2. Late invalid tensor extent after ordinary + tail refs must roll back ALL speculative writes cleanly.
    auto ids_bad = build_fixture(false, true);
    const int32_t ntasks = orch.task_allocator.active_count();
    std::vector<std::vector<uint64_t>> orig_addrs(static_cast<size_t>(ntasks));
    for (int32_t i = 0; i < ntasks; ++i) {
        const auto &p = orch.sm_header->tasks.storage_at(i).payload;
        for (int32_t j = 0; j < p.tensor_count; ++j) {
            orig_addrs[static_cast<size_t>(i)].push_back(p.tensor_data()[j].buffer.addr);
        }
    }
    stats = {};
    EXPECT_FALSE(plan(stats, options));
    for (int32_t i = 0; i < ntasks; ++i) {
        const auto &p = orch.sm_header->tasks.storage_at(i).payload;
        for (int32_t j = 0; j < p.tensor_count; ++j) {
            EXPECT_EQ(p.tensor_data()[j].buffer.addr, orig_addrs[static_cast<size_t>(i)][static_cast<size_t>(j)])
                << "task=" << i << " tensor=" << j;
        }
    }
    (void)ids_bad;

    // 3. Same-header Graph with identical task keys & ordinary users but different tail reader ID triggers
    // abort_stream_mru in tail_users loop.
    auto ids_swap = build_fixture(true, false);
    stats = {};
    ASSERT_TRUE(plan(stats, options));
    EXPECT_FALSE(stats.placement_cache_hit);
    const uint64_t swap_tail_base = reinterpret_cast<uint64_t>(entry(ids_swap.g0).task.packed_buffer_base);
    EXPECT_EQ(entry(ids_swap.tail_consumer).payload.tensor_data()[0].buffer.addr, swap_tail_base + 64);
    EXPECT_EQ(entry(ids_swap.pred_only_task).payload.predicate.addr, swap_tail_base + 128);

    auto ids_alt_hit = build_fixture(true, false);
    stats = {};
    ASSERT_TRUE(plan(stats, options));
    EXPECT_TRUE(stats.placement_cache_hit);
    EXPECT_EQ(entry(ids_alt_hit.tail_consumer).payload.tensor_data()[0].buffer.addr, swap_tail_base + 64);
    EXPECT_EQ(entry(ids_alt_hit.pred_only_task).payload.predicate.addr, swap_tail_base + 128);

    // Original pred_only variant stays concurrently resident and hits via secondary lookup.
    auto ids_orig_again = build_fixture(false, false);
    stats = {};
    ASSERT_TRUE(plan(stats, options));
    EXPECT_TRUE(stats.placement_cache_hit);
    EXPECT_EQ(entry(ids_orig_again.tail_consumer).payload.tensor_data()[0].buffer.addr, expected_tail_base + 64);
    EXPECT_EQ(entry(ids_orig_again.pred_only_task).payload.predicate.addr, expected_tail_base + 128);

    // 4. Same-header resource fallback AFTER non-identity speculative prefix rewrites must roll back
    //    every task tensor to its exact original raw virtual address.
    {
        HeapPlanOptions bounded_opts{};
        bounded_opts.max_conflict_checks = 600;
        constexpr int kTasks = 260;

        // Graph 1: sequential chain fits well within 600 conflict checks and caches pre1 -> HEAP_VIRTUAL_BASE.
        begin_graph(sm_base);
        TaskId prev = produce().task_id();
        TaskId pre1_chain{};
        for (int i = 1; i < kTasks; ++i) {
            prev = produce({prev}).task_id();
            if (i == 1) pre1_chain = prev;
        }
        HeapPlanStats chain_stats{};
        ASSERT_TRUE(plan(chain_stats, bounded_opts));
        EXPECT_FALSE(chain_stats.fell_back_to_raw);
        EXPECT_EQ(entry(pre1_chain).payload.tensor_data()[0].buffer.addr, HEAP_VIRTUAL_BASE);

        // Graph 2: identical header (raw_heap_bytes, ntasks, max_conflict_checks=600) and matching pre0->pre1
        // prefix (triggering real non-identity speculative rewrite on pre1), followed by independent tasks
        // whose packing exhausts max_conflict_checks=600 and triggers fallback to raw layout.
        begin_graph(sm_base);
        auto pre0_fb = produce();
        auto pre1_fb = produce({pre0_fb.task_id()});
        for (int i = 2; i < kTasks; ++i)
            (void)produce();

        std::vector<uint64_t> orig_raw_addrs(kTasks);
        for (int i = 0; i < kTasks; ++i) {
            orig_raw_addrs[static_cast<size_t>(i)] =
                orch.sm_header->tasks.storage_at(i).payload.tensor_data()[0].buffer.addr;
        }
        ASSERT_EQ(orig_raw_addrs[1], HEAP_VIRTUAL_BASE + kBufferBytes);

        HeapPlanStats fb_stats{};
        ASSERT_TRUE(plan(fb_stats, bounded_opts));
        EXPECT_FALSE(fb_stats.placement_cache_hit);
        EXPECT_TRUE(fb_stats.fell_back_to_raw);
        EXPECT_EQ(fb_stats.planned_heap_bytes, fb_stats.raw_heap_bytes);
        for (int i = 0; i < kTasks; ++i) {
            EXPECT_EQ(
                orch.sm_header->tasks.storage_at(i).payload.tensor_data()[0].buffer.addr,
                orig_raw_addrs[static_cast<size_t>(i)]
            ) << "task="
              << i << " leaked speculative write after resource fallback";
        }
    }
}

TEST_F(HbgHeapPlannerTest, IndirectInputsShuffledSlotsTailViewsAndMruMismatch) {
    static uint64_t repeat_epoch = 0;
    const uint64_t shared_budget = simpler::hbg::kDefaultHeapPlannerMaxConflictChecks + 50400 + (repeat_epoch++) * 16;
    auto *sm_base = orch.sm_header;

    // 1. Shuffled non-monotonic slots with conflicting address must still be rejected even on raw fallback.
    {
        begin_graph(sm_base);
        auto p0 = produce();
        auto p1 = produce();
        uint64_t slots[4] = {0, 0, 0, 0};
        CoreTaskArgs r_args;
        r_args.add_output(output);
        auto r0 = submit_indirect(r_args, {{p0.get_ref(0), slots[3]}, {p1.get_ref(0), slots[1]}});
        auto r1 = submit_indirect(r_args, {{p0.get_ref(0), slots[2]}, {p0.get_ref(0), slots[1]}});
        (void)r0;
        (void)r1;
        HeapPlanOptions tiny_host{};
        tiny_host.max_host_bytes = 1;
        HeapPlanStats stats{};
        EXPECT_FALSE(plan(stats, tiny_host));
    }

    // 2. Shuffled slots with shared (slot, addr) readers, Graph tail indirect view, external indirect view,
    //    and same-header MRU mismatch on the final indirect input.
    auto run_indirect = [&](bool alternate_last_indirect, bool expect_hit) {
        begin_graph(sm_base);
        auto p0 = produce();
        auto p1 = produce({p0.task_id()});
        auto p2 = produce();
        CoreTaskArgs g0_args;
        g0_args.add_input(p1.get_ref(0));
        TaskId p1_dep = p1.task_id();
        g0_args.set_dependencies(&p1_dep, 1);
        auto g0 = submit(g0_args);
        for (int i = 0; i < 256; ++i)
            (void)produce();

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
        auto &g0_st = entry(g0.task_id());
        g0_st.slot.task_kind = TaskKind::GRAPH;
        g0_st.task.graph_execution_address = reinterpret_cast<uint64_t>(exec_base);
        g0_st.task.graph_execution_bytes = kBufferBytes;
        g0_st.task.packed_buffer_base = out_base;
        g0_st.task.packed_buffer_end = out_end;

        uint64_t table[6] = {0, 0, 0, 0, 0, 0};
        // Non-monotonic slot order: &table[4], &table[1], &table[3], &table[1] (duplicate), &table[0].
        orch.indirect_inputs.push_back(
            {&table[4], p1.get_ref(0).buffer.addr + 16, p1.task_id().local_id(), UINT32_MAX}
        );
        orch.indirect_inputs.push_back(
            {&table[1], reinterpret_cast<uint64_t>(out_base) + 32, g0.task_id().local_id(), UINT32_MAX}
        );
        orch.indirect_inputs.push_back({&table[3], 0x10000ULL, p2.task_id().local_id(), UINT32_MAX});  // external view
        orch.indirect_inputs.push_back(
            {&table[1], reinterpret_cast<uint64_t>(out_base) + 32, p2.task_id().local_id(), UINT32_MAX}
        );
        const uint64_t last_view = alternate_last_indirect ? p2.get_ref(0).buffer.addr : p0.get_ref(0).buffer.addr;
        orch.indirect_inputs.push_back({&table[0], last_view, p2.task_id().local_id(), UINT32_MAX});

        HeapPlanOptions options{};
        options.max_conflict_checks = shared_budget;
        HeapPlanStats stats{};
        ASSERT_TRUE(plan(stats, options));
        EXPECT_EQ(stats.placement_cache_hit, expect_hit);
        EXPECT_FALSE(stats.fell_back_to_raw);
        // Host table words must NOT be written prematurely by the planner.
        for (uint64_t w : table)
            EXPECT_EQ(w, 0u);
        // Rebased view_address entries must match relocated buffers.
        const uint64_t reloc_p1 = addr(p1);
        const uint64_t reloc_tail = reinterpret_cast<uint64_t>(entry(g0.task_id()).task.packed_buffer_base);
        EXPECT_EQ(orch.indirect_inputs[0].view_address, reloc_p1 + 16);
        EXPECT_EQ(orch.indirect_inputs[1].view_address, reloc_tail + 32);
        EXPECT_EQ(orch.indirect_inputs[2].view_address, 0x10000ULL);
        EXPECT_EQ(orch.indirect_inputs[3].view_address, reloc_tail + 32);
        EXPECT_EQ(orch.indirect_inputs[4].view_address, alternate_last_indirect ? addr(p2) : addr(p0));
        if (alternate_last_indirect) {
            EXPECT_EQ(addr(p1), addr(p0));
        } else {
            EXPECT_NE(addr(p1), addr(p0));
        }
    };

    run_indirect(false, false);
    run_indirect(false, true);
    run_indirect(true, false);
    run_indirect(false, true);
    run_indirect(true, true);
}

TEST_F(HbgHeapPlannerTest, RetainedScratchHighWaterShrinksCleanlyAcrossBinds) {
    // Grow all high-water scratch vectors (ed_flags, is_completed, task_buf_span, tensor_rewrites,
    // raw_users, flat_users, user_cursor, vaddrs, indirect_views, buf_new_offset, buf_aligned_size)
    // with a large out-of-order + indirect bind, then run smaller binds on the same thread to verify
    // no code path reads stale elements past the current bind's logical bounds.
    static uint64_t repeat_epoch = 0;
    const uint64_t epoch_base = simpler::hbg::kDefaultHeapPlannerMaxConflictChecks + 50600 + (repeat_epoch++) * 16;
    auto *sm_base = orch.sm_header;

    auto run_sized_bind = [&](int n_indep, int n_indirect, bool force_pass2, uint64_t budget, bool expect_hit) {
        begin_graph(sm_base);
        std::vector<TaskOutputTensors> tasks;
        tasks.reserve(static_cast<size_t>(n_indep + 4));
        auto t0 = produce();
        auto t1 = produce({t0.task_id()});
        tasks.push_back(t0);
        tasks.push_back(t1);
        for (int i = 0; i < n_indep; ++i) {
            tasks.push_back(produce());
        }
        if (force_pass2) {
            // Swap packed ranges of two independent tasks so Pass 1 observes out-of-order vaddrs
            // and falls back to Pass 2 sorting + vaddrs binary search.
            auto &a = entry(tasks[2].task_id());
            auto &b = entry(tasks[3].task_id());
            std::swap(a.task.packed_buffer_base, b.task.packed_buffer_base);
            std::swap(a.task.packed_buffer_end, b.task.packed_buffer_end);
            std::swap(a.payload.tensor_data()[0].buffer.addr, b.payload.tensor_data()[0].buffer.addr);
        }
        std::vector<uint64_t> table(static_cast<size_t>(n_indirect), 0);
        for (int k = 0; k < n_indirect; ++k) {
            const int slot = (n_indirect - 1) - k;  // Reverse order forces indirect_views sort.
            const auto &src = tasks[static_cast<size_t>(k % 2)];
            orch.indirect_inputs.push_back(
                {&table[static_cast<size_t>(slot)], src.get_ref(0).buffer.addr, tasks.back().task_id().local_id(),
                 UINT32_MAX}
            );
        }

        HeapPlanOptions options{};
        options.max_conflict_checks = budget;
        HeapPlanStats stats{};
        ASSERT_TRUE(plan(stats, options));
        EXPECT_EQ(stats.placement_cache_hit, expect_hit);
        EXPECT_FALSE(stats.fell_back_to_raw);
        // t0 stays live until tasks.back() when indirect_inputs reference t0; otherwise t1 reuses t0.
        if (n_indirect == 0) {
            EXPECT_EQ(addr(t0), addr(t1));
        } else {
            EXPECT_NE(addr(t0), addr(t1));
            EXPECT_EQ(orch.indirect_inputs[0].view_address, addr(t0));
        }
        EXPECT_EQ(stats.buffer_count, static_cast<uint32_t>(n_indep + 2));
    };

    // 1. Large bind (320 tasks, 16 reverse-ordered indirect inputs, Pass 2 vaddrs) expands scratch high-water marks.
    run_sized_bind(318, 16, /*force_pass2=*/true, epoch_base, false);
    run_sized_bind(318, 16, /*force_pass2=*/true, epoch_base, true);

    // 2. Tiny uncached Pass-2 bind after the 320-task bind expanded vaddrs to 320 entries:
    //    include a multi-alignment-unit last buffer plus an outputless predicate reader (owner_hint = -1)
    //    whose address exceeds stale residual vaddrs[nbufs..319] so lookup_buffer must binary-search
    //    strictly within vaddrs[0..nbufs).
    {
        begin_graph(sm_base);
        auto t0 = produce();
        auto t1 = produce({t0.task_id()});
        auto t2 = produce();
        auto t3 = produce();
        auto t4 = produce();
        // Produce a 16-unit buffer spanning past stale vaddrs[6..20] left by the 320-task bind.
        uint32_t big_shape[] = {static_cast<uint32_t>((16 * kBufferBytes) / sizeof(int32_t))};
        TensorCreateInfo big_output(big_shape, 1, DataType::INT32);
        CoreTaskArgs big_args;
        big_args.add_output(big_output);
        auto big_out = submit(big_args);
        const uint64_t big_raw_addr = big_out.get_ref(0).buffer.addr;
        // Outputless consumer whose predicate reads inside big_out beyond stale vaddrs[6..15].
        CoreTaskArgs pred_args;
        TaskId big_dep = big_out.task_id();
        pred_args.set_dependencies(&big_dep, 1);
        auto pred_reader = submit(pred_args);
        const uint64_t pred_offset = 10 * kBufferBytes + 64;
        auto &pred_st = entry(pred_reader.task_id());
        pred_st.payload.predicate.op = PredicateOp::EQ;
        pred_st.payload.predicate.addr = big_raw_addr + pred_offset;
        pred_st.payload.predicate.elem_size = 4;

        // Swap t2 and t3 ranges/addresses so Pass 1 falls back to Pass 2 sorting + vaddrs binary search.
        auto &a = entry(t2.task_id());
        auto &b = entry(t3.task_id());
        std::swap(a.task.packed_buffer_base, b.task.packed_buffer_base);
        std::swap(a.task.packed_buffer_end, b.task.packed_buffer_end);
        std::swap(a.payload.tensor_data()[0].buffer.addr, b.payload.tensor_data()[0].buffer.addr);

        // Two reverse-ordered indirect inputs referencing t2/t3 keep t1 able to reuse t0 so big_out relocates.
        uint64_t table[2] = {0, 0};
        orch.indirect_inputs.push_back(
            {&table[1], entry(t2.task_id()).payload.tensor_data()[0].buffer.addr, t4.task_id().local_id(), UINT32_MAX}
        );
        orch.indirect_inputs.push_back(
            {&table[0], entry(t3.task_id()).payload.tensor_data()[0].buffer.addr, t4.task_id().local_id(), UINT32_MAX}
        );

        HeapPlanOptions options{};
        options.max_conflict_checks = epoch_base + 1;
        HeapPlanStats stats{};
        ASSERT_TRUE(plan(stats, options));
        EXPECT_FALSE(stats.placement_cache_hit);
        EXPECT_FALSE(stats.fell_back_to_raw);
        EXPECT_EQ(stats.buffer_count, 6u);
        EXPECT_EQ(addr(t0), addr(t1));
        EXPECT_NE(addr(big_out), big_raw_addr);
        EXPECT_EQ(entry(pred_reader.task_id()).payload.predicate.addr, addr(big_out) + pred_offset);
        EXPECT_EQ(orch.indirect_inputs[0].view_address, addr(t2));
        EXPECT_EQ(orch.indirect_inputs[1].view_address, addr(t3));
    }

    // 3. Smaller cacheable bind (260 tasks, 4 indirect inputs, Pass 1 + cache miss -> cache hit).
    run_sized_bind(258, 4, /*force_pass2=*/false, epoch_base + 2, false);
    run_sized_bind(258, 4, /*force_pass2=*/false, epoch_base + 2, true);

    // 4. Even smaller no-indirect bind confirming zero stale indirect/ed_flags leakage.
    run_sized_bind(2, 0, /*force_pass2=*/false, epoch_base + 3, false);
}

}  // namespace

namespace {

struct ConcurrentGraphImage {
    DeviceArena arena;
    SharedMemoryHandle *sm{nullptr};
    std::unique_ptr<OrchestratorState> orch;
    TaskId last_task{};
    simpler::hbg::HeapPlanOptions options{};
    uint64_t expected_peak{0};
    uint64_t expected_last_addr{0};

    bool init_storage() {
        sm = simpler::ut::make_shared_memory(arena, CHIP_DEFAULT_GRAPH_TASKS);
        if (sm == nullptr) return false;
        orch = std::make_unique<OrchestratorState>();
        return true;
    }
};

// Serial task-image builder: OrchestratorState::submit_task increments non-atomic DFX
// global g_orch_submit_idx under default SIMPLER_DFX, so worker threads must only run
// plan_and_rewrite_host_heap() concurrently against pre-built per-worker task images.
bool build_concurrent_graph_image(
    ConcurrentGraphImage &img, int independent, int dep_index, uint64_t max_conflict_checks
) {
    if (!img.orch->init(
            img.sm->sm_base, reinterpret_cast<void *>(HEAP_VIRTUAL_BASE), MAX_HEAP_CAPACITY, CHIP_DEFAULT_GRAPH_TASKS
        )) {
        return false;
    }
    img.orch->begin_scope();
    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 0;
    uint32_t shape[] = {16};
    TensorCreateInfo output(shape, 1, DataType::INT32);
    CoreTaskArgs task;
    task.add_output(output);
    TaskId dep_task{};
    for (int i = 0; i < independent; ++i) {
        const TaskId tid = img.orch->submit_task(kernels, task).task_id();
        if (!tid.is_valid()) return false;
        if (i == dep_index) dep_task = tid;
    }
    task.set_dependencies(&dep_task, 1);
    const TaskId last = img.orch->submit_task(kernels, task).task_id();
    if (!last.is_valid()) return false;
    img.orch->end_scope();
    img.last_task = last;
    img.options = simpler::hbg::HeapPlanOptions{};
    img.options.max_conflict_checks = max_conflict_checks;
    img.expected_peak = static_cast<uint64_t>(independent) * PACKED_OUTPUT_ALIGN;
    img.expected_last_addr = HEAP_VIRTUAL_BASE + static_cast<uint64_t>(dep_index) * PACKED_OUTPUT_ALIGN;
    return true;
}

uint64_t rewritten_last_addr(const ConcurrentGraphImage &img) {
    return img.orch->sm_header->tasks.storage_at(img.last_task.local_id()).payload.tensor_data()[0].buffer.addr;
}

}  // namespace

uint64_t allocate_concurrent_budget_base(uint64_t span) {
    static uint64_t next_budget = simpler::hbg::kDefaultHeapPlannerMaxConflictChecks + 8000;
    const uint64_t base = next_budget;
    next_budget += span;
    return base;
}

TEST(HbgHeapPlannerConcurrentTest, ConcurrentMultiShapeBindsAreThreadSafe) {
    constexpr int kThreads = 4;
    constexpr int kWarmKeys = 8;
    constexpr int kWarmRounds = 8;
    constexpr int kChurnKeys = 20;
    constexpr int kChurnRounds = 24;
    const uint64_t base_budget = allocate_concurrent_budget_base(64);

    // Keys 0..3 form two same-header topology pairs (dep_index 0 vs 3 sharing budget/task-count/raw-bytes);
    // keys 4..19 have distinct headers so the churn phase (> 16 cache slots) forces concurrent LRU eviction.
    auto build_for_key = [base_budget](ConcurrentGraphImage &img, int key_id) -> bool {
        const bool same_header_pair = key_id < 4;
        const int dep_index = same_header_pair ? ((key_id % 2 == 0) ? 0 : 3) : 0;
        const int budget_bucket = same_header_pair ? (key_id / 2) : key_id;
        const int independent = same_header_pair ? 256 : (256 + (key_id % 5));
        return build_concurrent_graph_image(
            img, independent, dep_index, base_budget + static_cast<uint64_t>(budget_bucket)
        );
    };

    std::vector<ConcurrentGraphImage> images(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        ASSERT_TRUE(images[t].init_storage());
    }

    // Pre-warm an 8-key working set (< 16 slots, including both same-header topology pairs) serially.
    for (int k = 0; k < kWarmKeys; ++k) {
        ASSERT_TRUE(build_for_key(images[0], k));
        HeapPlanStats stats{};
        ASSERT_TRUE(
            simpler::hbg::plan_and_rewrite_host_heap(
                *images[0].orch, images[0].orch->task_allocator.active_count(), images[0].options, &stats
            )
        );
        EXPECT_FALSE(stats.placement_cache_hit) << "warm key=" << k;
        EXPECT_FALSE(stats.fell_back_to_raw) << "warm key=" << k;
        EXPECT_EQ(stats.planned_heap_bytes, images[0].expected_peak);
        EXPECT_EQ(rewritten_last_addr(images[0]), images[0].expected_last_addr);
    }

    std::mutex round_mu;
    std::condition_variable round_cv;
    uint64_t round_gen = 0;
    int completed_in_round = 0;
    bool require_hit = false;
    bool stop = false;
    std::atomic<bool> failed{false};
    std::atomic<size_t> warm_hits{0};
    std::atomic<size_t> churn_hits{0};
    std::atomic<size_t> churn_misses{0};

    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    RAIIScopeGuard join_workers([&] {
        {
            std::lock_guard<std::mutex> lock(round_mu);
            stop = true;
        }
        round_cv.notify_all();
        for (auto &w : workers) {
            if (w.joinable()) w.join();
        }
    });

    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t] {
            uint64_t seen_gen = 0;
            for (;;) {
                bool must_hit = false;
                {
                    std::unique_lock<std::mutex> lock(round_mu);
                    round_cv.wait(lock, [&] {
                        return stop || round_gen > seen_gen;
                    });
                    if (stop) return;
                    seen_gen = round_gen;
                    must_hit = require_hit;
                }

                auto &img = images[static_cast<size_t>(t)];
                HeapPlanStats stats{};
                const bool ok = simpler::hbg::plan_and_rewrite_host_heap(
                    *img.orch, img.orch->task_allocator.active_count(), img.options, &stats
                );
                if (!ok || stats.fell_back_to_raw || stats.planned_heap_bytes != img.expected_peak ||
                    rewritten_last_addr(img) != img.expected_last_addr || (must_hit && !stats.placement_cache_hit)) {
                    failed.store(true, std::memory_order_relaxed);
                } else if (must_hit) {
                    warm_hits.fetch_add(1, std::memory_order_relaxed);
                } else if (stats.placement_cache_hit) {
                    churn_hits.fetch_add(1, std::memory_order_relaxed);
                } else {
                    churn_misses.fetch_add(1, std::memory_order_relaxed);
                }

                {
                    std::lock_guard<std::mutex> lock(round_mu);
                    if (++completed_in_round == kThreads) round_cv.notify_all();
                }
            }
        });
    }

    auto dispatch_round = [&](bool must_hit) -> bool {
        {
            std::lock_guard<std::mutex> lock(round_mu);
            completed_in_round = 0;
            require_hit = must_hit;
            ++round_gen;
        }
        round_cv.notify_all();
        std::unique_lock<std::mutex> lock(round_mu);
        return round_cv.wait_for(lock, std::chrono::seconds(30), [&] {
            return completed_in_round == kThreads;
        });
    };

    // Synchronized concurrent bursts over the warm 8-key working set must achieve 100% cache hits.
    for (int r = 0; r < kWarmRounds; ++r) {
        for (int t = 0; t < kThreads; ++t) {
            ASSERT_TRUE(build_for_key(images[static_cast<size_t>(t)], (r + t) % kWarmKeys));
        }
        ASSERT_TRUE(dispatch_round(/*must_hit=*/true)) << "warm round=" << r;
    }

    // Concurrent churn across 20 keys (> 16 slots) exercises concurrent misses, hits, and LRU eviction.
    for (int r = 0; r < kChurnRounds; ++r) {
        for (int t = 0; t < kThreads; ++t) {
            ASSERT_TRUE(build_for_key(images[static_cast<size_t>(t)], (t * 7 + r) % kChurnKeys));
        }
        ASSERT_TRUE(dispatch_round(/*must_hit=*/false)) << "churn round=" << r;
    }

    EXPECT_FALSE(failed.load());
    EXPECT_EQ(warm_hits.load(), static_cast<size_t>(kThreads * kWarmRounds));
    EXPECT_GT(churn_hits.load(), 0u);
    EXPECT_GT(churn_misses.load(), 0u);
}

TEST(HbgHeapPlannerConcurrentTest, InFlightSnapshotSurvivesFullLruEviction) {
    constexpr int kCacheSlots = 16;
    constexpr int kIndependent = 256;
    constexpr int kTargetDepIndex = 3;
    const uint64_t base_budget = allocate_concurrent_budget_base(32);

    ConcurrentGraphImage main_img;
    ConcurrentGraphImage reader_img;
    ASSERT_TRUE(main_img.init_storage());
    ASSERT_TRUE(reader_img.init_storage());

    // Warm target key K0 on the main thread (cold miss, then confirmed cache hit).
    {
        ASSERT_TRUE(build_concurrent_graph_image(main_img, kIndependent, kTargetDepIndex, base_budget));
        HeapPlanStats stats{};
        ASSERT_TRUE(
            simpler::hbg::plan_and_rewrite_host_heap(
                *main_img.orch, main_img.orch->task_allocator.active_count(), main_img.options, &stats
            )
        );
        EXPECT_FALSE(stats.placement_cache_hit);
        EXPECT_FALSE(stats.fell_back_to_raw);
        EXPECT_EQ(stats.planned_heap_bytes, main_img.expected_peak);
        EXPECT_EQ(rewritten_last_addr(main_img), main_img.expected_last_addr);
    }
    {
        ASSERT_TRUE(build_concurrent_graph_image(main_img, kIndependent, kTargetDepIndex, base_budget));
        HeapPlanStats stats{};
        ASSERT_TRUE(
            simpler::hbg::plan_and_rewrite_host_heap(
                *main_img.orch, main_img.orch->task_allocator.active_count(), main_img.options, &stats
            )
        );
        EXPECT_TRUE(stats.placement_cache_hit);
        EXPECT_FALSE(stats.fell_back_to_raw);
        EXPECT_EQ(stats.planned_heap_bytes, main_img.expected_peak);
        EXPECT_EQ(rewritten_last_addr(main_img), main_img.expected_last_addr);
    }

    // Build reader's task image serially before spawning the reader thread.
    ASSERT_TRUE(build_concurrent_graph_image(reader_img, kIndependent, kTargetDepIndex, base_budget));

    struct EvictionHandshake {
        std::atomic<bool> armed{true};
        std::mutex mu;
        std::condition_variable cv;
        bool reader_holding{false};
        bool eviction_done{false};
        bool wait_succeeded{false};
    } handshake;

    // Destruction order: release & join reader first, then clear global hook, then destroy reader outputs and
    // handshake.
    bool reader_planned = false;
    HeapPlanStats reader_stats{};
    RAIIScopeGuard clear_hook([] {
        simpler::hbg::set_placement_cache_after_lookup_hook_for_test(nullptr, nullptr);
    });
    std::thread reader;
    RAIIScopeGuard release_and_join_reader([&] {
        {
            std::lock_guard<std::mutex> lock(handshake.mu);
            handshake.eviction_done = true;
        }
        handshake.cv.notify_all();
        if (reader.joinable()) reader.join();
    });

    auto on_after_lookup = [](void *raw_ctx) {
        auto *hs = static_cast<EvictionHandshake *>(raw_ctx);
        if (!hs->armed.exchange(false, std::memory_order_acq_rel)) return;
        std::unique_lock<std::mutex> lock(hs->mu);
        hs->reader_holding = true;
        hs->cv.notify_all();
        hs->wait_succeeded = hs->cv.wait_for(lock, std::chrono::seconds(30), [hs] {
            return hs->eviction_done;
        });
    };
    simpler::hbg::set_placement_cache_after_lookup_hook_for_test(on_after_lookup, &handshake);

    // Reader fetches K0's shared_ptr snapshot, exits cache mutex_, and pauses at the hook.
    reader = std::thread([&] {
        reader_planned = simpler::hbg::plan_and_rewrite_host_heap(
            *reader_img.orch, reader_img.orch->task_allocator.active_count(), reader_img.options, &reader_stats
        );
    });

    {
        std::unique_lock<std::mutex> lock(handshake.mu);
        const bool held = handshake.cv.wait_for(lock, std::chrono::seconds(30), [&] {
            return handshake.reader_holding;
        });
        ASSERT_TRUE(held) << "reader did not reach post-lookup hook";
    }

    // While reader holds K0's in-flight snapshot, fill all 16 cache slots with K1..K16
    // and verify every K1..K16 hits on a follow-up check (proving K0 is fully evicted).
    for (int k = 1; k <= kCacheSlots; ++k) {
        ASSERT_TRUE(build_concurrent_graph_image(main_img, kIndependent, 0, base_budget + static_cast<uint64_t>(k)));
        HeapPlanStats stats{};
        ASSERT_TRUE(
            simpler::hbg::plan_and_rewrite_host_heap(
                *main_img.orch, main_img.orch->task_allocator.active_count(), main_img.options, &stats
            )
        );
        EXPECT_FALSE(stats.placement_cache_hit) << "cold fill k=" << k;
        EXPECT_FALSE(stats.fell_back_to_raw) << "cold fill k=" << k;
    }
    for (int k = 1; k <= kCacheSlots; ++k) {
        ASSERT_TRUE(build_concurrent_graph_image(main_img, kIndependent, 0, base_budget + static_cast<uint64_t>(k)));
        HeapPlanStats stats{};
        ASSERT_TRUE(
            simpler::hbg::plan_and_rewrite_host_heap(
                *main_img.orch, main_img.orch->task_allocator.active_count(), main_img.options, &stats
            )
        );
        EXPECT_TRUE(stats.placement_cache_hit) << "resident verify k=" << k;
        EXPECT_FALSE(stats.fell_back_to_raw) << "resident verify k=" << k;
    }

    // Release reader and verify it finishes cleanly using its retained K0 snapshot.
    {
        std::lock_guard<std::mutex> lock(handshake.mu);
        handshake.eviction_done = true;
    }
    handshake.cv.notify_all();
    reader.join();

    ASSERT_TRUE(handshake.wait_succeeded);
    ASSERT_TRUE(reader_planned);
    EXPECT_TRUE(reader_stats.placement_cache_hit);
    EXPECT_FALSE(reader_stats.fell_back_to_raw);
    EXPECT_EQ(reader_stats.planned_heap_bytes, reader_img.expected_peak);
    EXPECT_EQ(rewritten_last_addr(reader_img), reader_img.expected_last_addr);

    // K0 must miss now, proving it was evicted and touch() on an evicted snapshot did not re-insert it.
    {
        ASSERT_TRUE(build_concurrent_graph_image(main_img, kIndependent, kTargetDepIndex, base_budget));
        HeapPlanStats stats{};
        ASSERT_TRUE(
            simpler::hbg::plan_and_rewrite_host_heap(
                *main_img.orch, main_img.orch->task_allocator.active_count(), main_img.options, &stats
            )
        );
        EXPECT_FALSE(stats.placement_cache_hit);
        EXPECT_FALSE(stats.fell_back_to_raw);
        EXPECT_EQ(stats.planned_heap_bytes, main_img.expected_peak);
        EXPECT_EQ(rewritten_last_addr(main_img), main_img.expected_last_addr);
    }
}
