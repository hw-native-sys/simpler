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
/**
 * Deterministic tests for incremental graph activation.
 *
 * Under incremental activation a sub-task may reach the ready queue before the
 * whole GRAPH task is materialized, so a producer can complete while a later
 * consumer is still being registered. Scene tests hit that interleaving only
 * probabilistically; these host-side tests force it, exercising the exact path
 * (graph_first_unmet_producer re-reading the execution's task_states) that keeps the
 * consumer from being lost on a producer's already-drained wake list.
 */

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "utils/device_arena.h"
#include "scheduler/scheduler.h"
#include "host_build_graph/host/orchestrator.h"
#include "host_build_graph/shared_memory.h"
#include "common/host_build_graph/hbg_graph_image_test_support.h"

class GraphActivationTest : public ::testing::Test {
protected:
    DeviceArena sm_arena;
    DeviceArena runtime_arena;
    SharedMemoryHandle *sm_handle = nullptr;
    SchedulerState sched{};
    SchedulerLayout sched_layout{};

    void SetUp() override {
        sm_handle = SharedMemoryHandle::create_and_init_default(sm_arena);
        ASSERT_NE(sm_handle, nullptr);
        sched_layout = SchedulerState::reserve_layout(runtime_arena);
        ASSERT_NE(runtime_arena.commit(), nullptr);
        ASSERT_TRUE(sched.init_data_from_layout(sched_layout, runtime_arena, sm_handle->sm_base));
        sched.wire_arena_pointers(sched_layout, runtime_arena);
        // Same order the AICPU boots in: the slot arrays are not part of the
        // uploaded image, so nothing can push until they carry their ramp.
        sched.seed_queue_slots();
    }

    void TearDown() override {
        sched.destroy();
        runtime_arena.release();
        sm_arena.release();
    }

    // One sub-task whose slot is a routable single-block KERNEL/AIC
    // task in the given completion state, with its payload wired the way
    // materialization leaves it for the wake/route path.
    static void
    init_sub_task(ChipTaskStorage &task, std::atomic<ChipTaskState> *states, int32_t task_index, ChipTaskState state) {
        memset(&task, 0, sizeof(ChipTaskStorage));
        states[task_index].store(state);
        task.slot.sub_task_local_id = task_index;
        task.slot.active_mask = LaneMask::aic();
        task.slot.task_kind = TaskKind::KERNEL;
        task.slot.total_required_subtasks = 1;
        task.slot.logical_block_num = 1;
    }
};

// A consumer registered after its only producer has completed and drained (head
// == SENTINEL) reaches graph_first_unmet_producer, which reads the state array and
// routes it — it is never lost on the closed wake list.
TEST_F(GraphActivationTest, WakeRoutesConsumerWhenProducerCompletedBeforeRegister) {
    auto tasks = std::make_unique<ChipTaskStorage[]>(2);
    auto states = std::make_unique<std::atomic<ChipTaskState>[]>(2);
    init_sub_task(tasks[0], states.get(), 0, CHIP_TASK_COMPLETED);  // producer, already completed
    init_sub_task(tasks[1], states.get(), 1, CHIP_TASK_PENDING);    // consumer of task 0
    tasks[0].slot.wake_list_head.store(WAKE_LIST_SENTINEL);         // its wake list already drained

    std::vector<int32_t> fanin_offsets{0, 0, 1};  // task 0 is a root; task 1 <- {0}
    std::vector<uint16_t> fanin_indices{0};
    GraphExecution exec{};
    exec.task_storage = tasks.get();
    exec.task_states = states.get();
    exec.fanin_offsets = fanin_offsets.data();
    exec.fanin_indices = fanin_indices.data();

    sched.register_graph_wake(exec, &tasks[0].slot, &tasks[1].slot, 0);

    ChipTaskSlotState *out[2];
    ASSERT_EQ(sched.get_ready_tasks_batch(sched.ready_queues, ResourceShape::AIC, out, 2), 1)
        << "consumer must route to ready, not hang on the SENTINEL wake list";
    EXPECT_EQ(out[0], &tasks[1].slot);
}

// admit_graph_tasks routes a sub-task whose producers are all COMPLETED at
// publish time, and wake-chains one with a still-pending producer so it
// routes exactly once that producer completes and drains its wake list.
TEST_F(GraphActivationTest, IncrementalPublishRoutesCompletedDepsAndWakeChainsPending) {
    auto tasks = std::make_unique<ChipTaskStorage[]>(4);
    auto states = std::make_unique<std::atomic<ChipTaskState>[]>(4);
    init_sub_task(tasks[0], states.get(), 0, CHIP_TASK_COMPLETED);  // root, completed
    init_sub_task(tasks[1], states.get(), 1, CHIP_TASK_PENDING);    // root, pending
    init_sub_task(tasks[2], states.get(), 2, CHIP_TASK_PENDING);    // consumer of task 0 (completed)
    init_sub_task(tasks[3], states.get(), 3, CHIP_TASK_PENDING);    // consumer of task 1 (pending)

    std::vector<int32_t> fanin_offsets{0, 0, 0, 1, 2};  // task 2 <- {0}, task 3 <- {1}
    std::vector<uint16_t> fanin_indices{0, 1};
    GraphExecution exec{};
    exec.task_storage = tasks.get();
    exec.task_states = states.get();
    exec.fanin_offsets = fanin_offsets.data();
    exec.fanin_indices = fanin_indices.data();

    sched.admit_graph_tasks(exec, 0, 4, 0);
    EXPECT_EQ(exec.admitted_tasks.load(), 4);

    ChipTaskSlotState *out[4];
    ASSERT_EQ(sched.get_ready_tasks_batch(sched.ready_queues, ResourceShape::AIC, out, 4), 1)
        << "only the consumer whose producers are all COMPLETED routes at publish time";
    EXPECT_EQ(out[0], &tasks[2].slot);

    states[1].store(CHIP_TASK_COMPLETED);
    sched.drain_graph_wake_list(exec, tasks[1].slot, 0);
    ASSERT_EQ(sched.get_ready_tasks_batch(sched.ready_queues, ResourceShape::AIC, out, 4), 1)
        << "the wake-chained consumer must route once its pending producer completes";
    EXPECT_EQ(out[0], &tasks[3].slot);
}

// Published sub-tasks may complete while the rest of the body is still SUBMITTED.
TEST_F(GraphActivationTest, CompleteTaskAcceptsCompletionBeforeMaterialized) {
    auto complete_in_state = [&](GraphExecutionPhase state) {
        auto task = std::make_unique<ChipTaskStorage[]>(1);
        auto states = std::make_unique<std::atomic<ChipTaskState>[]>(1);
        memset(task.get(), 0, sizeof(ChipTaskStorage));
        task[0].slot.sub_task_local_id = 0;
        task[0].slot.total_required_subtasks = 1;

        GraphExecution exec{};
        // Any nonzero offset stands for "bound to a Definition": this path reads
        // the value only to separate a localized execution from a zeroed one, and
        // decodes nothing from the section.
        exec.definition_offset = static_cast<uint32_t>(GRAPH_DEFINITION_OBJECT_ALIGN);
        exec.task_storage = task.get();
        exec.task_states = states.get();
        exec.task_count = 1;
        exec.remaining_tasks.store(1);
        exec.outer_slot = nullptr;
        graph_execution_set_phase(exec, state);
        task[0].slot.graph_context = &exec;
        return sched.complete_task(task[0].slot, 0).error_code;
    };

    EXPECT_EQ(complete_in_state(GraphExecutionPhase::SUBMITTED), SIMPLER_ERROR_NONE);
    EXPECT_EQ(complete_in_state(GraphExecutionPhase::MATERIALIZED), SIMPLER_ERROR_NONE);
    EXPECT_EQ(complete_in_state(GraphExecutionPhase::COMPLETED), SIMPLER_ERROR_INVALID_ARGS);
}

// The outer Graph task completes as a task of the run, not into its execution's
// counters. It is the one slot where a non-null graph_context does NOT mean "in a
// Graph body": localize puts the body's own GraphExecution there, so the
// `task_kind == GRAPH` half of complete_task's predicate is the only thing keeping
// the shell's completion out of the counters that same execution keeps for its
// sub-tasks. Drop it and the shell retires as a member of the body it owns.
TEST_F(GraphActivationTest, CompleteTaskTakesTheOrdinaryPathForTheOuterGraphTask) {
    // Bound and running, so nothing about the execution's own state can be what
    // routes this completion: with the kind check dropped, the shell would reach
    // the body's task-index bound and fail there instead of retiring as a task of
    // the run.
    GraphExecution execution{};
    execution.definition_offset = static_cast<uint32_t>(GRAPH_DEFINITION_OBJECT_ALIGN);
    graph_execution_set_phase(execution, GraphExecutionPhase::MATERIALIZED);
    // A whole storage entry, not a bare slot state: a slot reaches its descriptor by
    // ChipTaskStorage's layout, so one on its own would resolve outside itself.
    ChipTaskStorage outer{};
    outer.task.task_id = TaskId::make_global(0);

    ChipTaskSlotState &slot = outer.slot;
    slot.task_kind = TaskKind::GRAPH;
    slot.graph_context = &execution;

    const SchedulerState::TaskCompletionOutcome outcome = sched.complete_task(slot, 0);

    EXPECT_EQ(outcome.error_code, SIMPLER_ERROR_NONE);
    EXPECT_EQ(outcome.stream_tasks_completed, 1) << "the outer Graph task is one completed task of the run";
    EXPECT_TRUE(sm_handle->header->tasks.is_completed(slot.to_descriptor().task_id.local_id()));
}

class GraphRootRoutingTest : public GraphActivationTest {
protected:
    static constexpr int TASK_COUNT = 6;
    std::array<ChipTaskStorage, TASK_COUNT> tasks{};
    std::array<std::atomic<ChipTaskState>, TASK_COUNT> states{};
    std::array<int32_t, TASK_COUNT + 1> fanin_offsets{};
    ChipTaskSlotState shell{};
    GraphExecution execution{};

    void SetUp() override {
        GraphActivationTest::SetUp();
        shell.task_kind = TaskKind::GRAPH;
        shell.graph_context = &execution;
        execution.outer_slot = &shell;
        execution.task_storage = tasks.data();
        execution.task_states = states.data();
        execution.task_count = TASK_COUNT;
        execution.fanin_offsets = fanin_offsets.data();
        for (int i = 0; i < TASK_COUNT; ++i) {
            init_sub_task(tasks[i], states.data(), i, CHIP_TASK_PENDING);
        }
    }

    void expect_routed_range(int first, int last) {
        std::array<int, TASK_COUNT> seen{};
        ChipTaskSlotState *out[TASK_COUNT + 1]{};
        const int count = sched.get_ready_tasks_batch(sched.ready_queues, ResourceShape::AIC, out, TASK_COUNT + 1);
        EXPECT_EQ(count, last - first);
        for (int i = 0; i < count; ++i) {
            const int id = out[i]->sub_task_local_id;
            ASSERT_GE(id, first);
            ASSERT_LT(id, last);
            EXPECT_EQ(out[i], &tasks[id].slot);
            seen[id]++;
        }
        for (int i = first; i < last; ++i)
            EXPECT_EQ(seen[i], 1);
    }
};

TEST_F(GraphRootRoutingTest, ExternalReadyFirstRoutesEachPublishedSlice) {
    EXPECT_EQ(sched.signal_graph_external_ready(shell, 0), 0);
    sched.admit_graph_tasks(execution, 0, 2, 0);
    EXPECT_EQ(graph_execution_phase(execution), GraphExecutionPhase::SUBMITTED);
    EXPECT_EQ(execution.route_cursor.load(), 2);
    expect_routed_range(0, 2);

    graph_execution_set_phase(execution, GraphExecutionPhase::MATERIALIZED);
    sched.admit_graph_tasks(execution, 2, TASK_COUNT, 0);
    expect_routed_range(2, TASK_COUNT);
    EXPECT_EQ(sched.signal_graph_external_ready(shell, 0), 0);
    expect_routed_range(0, 0);
}

TEST_F(GraphRootRoutingTest, PublishedRootsReleaseBeforeFullMaterialization) {
    sched.admit_graph_tasks(execution, 0, 2, 0);
    expect_routed_range(0, 0);
    EXPECT_EQ(sched.signal_graph_external_ready(shell, 0), 2);
    EXPECT_EQ(graph_execution_phase(execution), GraphExecutionPhase::SUBMITTED);
    expect_routed_range(0, 2);

    sched.admit_graph_tasks(execution, 2, TASK_COUNT, 0);
    expect_routed_range(2, TASK_COUNT);
}

TEST_F(GraphRootRoutingTest, MaterializedFirstWaitsForExternalReady) {
    graph_execution_set_phase(execution, GraphExecutionPhase::MATERIALIZED);
    sched.admit_graph_tasks(execution, 0, TASK_COUNT, 0);
    EXPECT_EQ(execution.route_cursor.load(), 0);
    expect_routed_range(0, 0);

    EXPECT_EQ(sched.signal_graph_external_ready(shell, 0), TASK_COUNT);
    EXPECT_EQ(graph_execution_phase(execution), GraphExecutionPhase::MATERIALIZED);
    expect_routed_range(0, TASK_COUNT);
    EXPECT_EQ(sched.signal_graph_external_ready(shell, 0), 0);
    expect_routed_range(0, 0);
}

TEST_F(GraphRootRoutingTest, ConcurrentFinalPublicationAndReadinessRouteEveryRootOnce) {
    sched.admit_graph_tasks(execution, 0, 4, 0);
    expect_routed_range(0, 0);
    std::atomic<bool> start{false};
    std::thread publisher([&] {
        while (!start.load(std::memory_order_acquire))
            std::this_thread::yield();
        graph_execution_set_phase(execution, GraphExecutionPhase::MATERIALIZED);
        sched.admit_graph_tasks(execution, 4, TASK_COUNT, 0);
    });
    start.store(true, std::memory_order_release);
    sched.signal_graph_external_ready(shell, 0);
    publisher.join();
    EXPECT_EQ(execution.route_cursor.load(), TASK_COUNT);
    expect_routed_range(0, TASK_COUNT);
}

TEST_F(GraphActivationTest, ShellReadinessCannotRouteUnpreparedTasks) {
    const auto definition = make_test_definition(0x1234, 0x1000);
    const TestDefinitionObject object(definition);
    for (bool early_ready : {false, true}) {
        OuterHeap heap(definition, 0xAA);
        auto *execution = heap.initialize_execution(object, 0x2000, 17, true);
        ASSERT_NE(execution, nullptr);
        auto &outer = *execution->outer_slot;
        outer.to_descriptor().task_id = TaskId::make_global(7);
        if (early_ready) {
            outer.graph_context = nullptr;
            EXPECT_EQ(sched.signal_graph_external_ready(outer, 0), 0);
            execution = sched.initialize_graph_shell(outer, heap.image(), 0);
            ASSERT_NE(execution, nullptr);
        }
        ChipTaskSlotState *ready[2]{};
        EXPECT_EQ(sched.graph_route_ready_roots(*execution, 0), 0);
        ASSERT_TRUE(graph_execution_prepare_topology(*execution, heap.image()));
        EXPECT_EQ(sched.graph_route_ready_roots(*execution, 0), 0);
        ASSERT_EQ(sched.prepare_graph_task(outer, heap.image(), 0, 1), GraphMaterializeResult::PENDING);
        sched.admit_graph_tasks(*execution, 0, 1, 0);
        if (!early_ready) {
            EXPECT_EQ(sched.get_ready_tasks_batch(sched.ready_queues, ResourceShape::AIC, ready, 2), 0);
            EXPECT_EQ(sched.signal_graph_external_ready(outer, 0), 1);
        }
        EXPECT_EQ(sched.signal_graph_external_ready(outer, 0), 0);
        ASSERT_EQ(sched.get_ready_tasks_batch(sched.ready_queues, ResourceShape::AIC, ready, 2), 1);
        EXPECT_EQ(ready[0], &execution->task_at(0).slot);
        EXPECT_EQ(sched.get_ready_tasks_batch(sched.ready_queues, ResourceShape::AIC, ready, 2), 0);
        EXPECT_EQ(execution->published_tasks.load(), 1);
        EXPECT_EQ(sched.prepare_graph_task(outer, heap.image(), 0, 1), GraphMaterializeResult::MATERIALIZED);
        sched.admit_graph_tasks(*execution, 1, 2, 0);
        EXPECT_EQ(execution->published_tasks.load(), 2);
        EXPECT_EQ(sched.get_ready_tasks_batch(sched.ready_queues, ResourceShape::AIC, ready, 2), 0);
    }
}
