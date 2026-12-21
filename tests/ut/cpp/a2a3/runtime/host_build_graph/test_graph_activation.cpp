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
#include "support/shared_memory_fixture.h"

class GraphActivationTest : public ::testing::Test {
protected:
    DeviceArena sm_arena;
    DeviceArena runtime_arena;
    SharedMemoryHandle *sm_handle = nullptr;
    SchedulerState sched{};
    SchedulerLayout sched_layout{};

    void SetUp() override {
        sm_handle = simpler::ut::make_shared_memory(sm_arena, CHIP_DEFAULT_GRAPH_TASKS);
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
        // Any nonzero offset stands for "bound to a Graph": this path reads
        // the value only to separate a localized execution from a zeroed one, and
        // decodes nothing from the section.
        exec.graph_image_offset = static_cast<uint32_t>(GRAPH_IMAGE_OBJECT_ALIGN);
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
    execution.graph_image_offset = static_cast<uint32_t>(GRAPH_IMAGE_OBJECT_ALIGN);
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
    const auto recorded_image = make_test_graph_image(0x1234, 0x1000);
    const TestGraphImageObject object(recorded_image);
    for (bool early_ready : {false, true}) {
        OuterHeap heap(recorded_image, 0xAA);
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

class GraphPrestageTest : public GraphActivationTest {
protected:
    std::array<ChipTaskStorage, 3> outer{};
    std::array<std::atomic<ChipTaskState>, 3> outer_states{};
    std::array<ChipTaskStorage, 3> previous_tasks{};
    std::array<std::atomic<ChipTaskState>, 3> previous_states{};
    std::array<int32_t, 4> previous_rows{0, 0, 1, 2};
    std::array<ChipTaskStorage, 1> next_tasks{};
    std::array<std::atomic<ChipTaskState>, 1> next_states{};
    std::array<int32_t, 2> next_rows{0, 0};
    std::array<int32_t, 2> external{0, 0};
    GraphExecution previous{}, next{}, other{};

    void SetUp() override {
        GraphActivationTest::SetUp();
        auto &header = sm_handle->header->tasks;
        header.total_tasks = 3;
        header.task_storage = outer.data();
        header.task_states = outer_states.data();
        sched.task_view.tasks = &header;
        for (int i = 0; i < 3; ++i) {
            outer[i].task.task_id = TaskId::make_global(i);
            outer[i].slot.task_kind = TaskKind::GRAPH;
            outer_states[i].store(CHIP_TASK_PENDING);
            init_sub_task(previous_tasks[i], previous_states.data(), i, CHIP_TASK_PUBLISHED);
            previous_tasks[i].slot.graph_context = &previous;
        }
        outer[0].slot.graph_context = &previous;
        outer[1].slot.graph_context = &next;
        outer[2].slot.graph_context = &other;
        previous.outer_slot = &outer[0].slot;
        previous.task_storage = previous_tasks.data();
        previous.task_states = previous_states.data();
        previous.task_count = 3;
        previous.fanin_offsets = previous_rows.data();
        previous.published_tasks.store(3);
        previous.admitted_tasks.store(3);
        previous_tasks[2].slot.active_mask = LaneMask::aiv0();
        previous_tasks[2].slot.ed_flags = ED_FLAG_CANDIDATE | ED_FLAG_GRAPH_FRONTIER;
        init_sub_task(next_tasks[0], next_states.data(), 0, CHIP_TASK_PENDING);
        next_tasks[0].task.task_id = TaskId::make_sub_task(1, 0);
        next_tasks[0].slot.graph_context = &next;
        next_tasks[0].slot.ed_flags = ED_FLAG_CANDIDATE;
        next.outer_slot = &outer[1].slot;
        next.task_storage = next_tasks.data();
        next.task_states = next_states.data();
        next.task_count = 1;
        next.fanin_offsets = next_rows.data();
        next.published_tasks.store(1);
        next.admitted_tasks.store(1);
        outer[1].slot.ed_flags = ED_FLAG_GRAPH_PRESTAGE;
        outer[1].payload.bind_regions(nullptr, nullptr, external.data());
        outer[1].payload.fanin_count = 1;
    }

    ChipTaskSlotState *pop_staged() {
        sched.service_graph_prestage(next);
        return sched.early_dispatch_queues[static_cast<int>(ResourceShape::AIC)].pop_tagged(nullptr);
    }
};

TEST_F(GraphPrestageTest, FrontierOnlyNotifiesAndCompletionDoesNotWaitForOwner) {
    sched.register_graph_prestage(next);
    sched.publish_graph_frontier(previous_tasks[2].slot);
    auto &queue = sched.early_dispatch_queues[static_cast<int>(ResourceShape::AIC)];
    EXPECT_EQ(queue.pop(), nullptr) << "P must only notify the successor's S";
    EXPECT_EQ(next.route_cursor.load(), 0);
    EXPECT_EQ(sched.signal_graph_external_ready(outer[1].slot, 0), 1);
    EXPECT_EQ(sched.ready_queues[static_cast<int>(ResourceShape::AIC)].pop(), &next_tasks[0].slot);
    EXPECT_EQ(sched.ready_queues[static_cast<int>(ResourceShape::AIC)].pop(), nullptr);
}

TEST_F(GraphPrestageTest, RegistrationBeforeFrontierStagesOnceAndWaitsForExternalReady) {
    sched.register_graph_prestage(next);
    EXPECT_EQ(pop_staged(), nullptr);
    sched.publish_graph_frontier(previous_tasks[2].slot);
    EXPECT_EQ(pop_staged(), &next_tasks[0].slot);
    EXPECT_FALSE(graph_execution_external_ready(next));
    EXPECT_EQ(next.route_cursor.load(), 0);
    sched.publish_graph_frontier(previous_tasks[2].slot);
    EXPECT_EQ(pop_staged(), nullptr);
    EXPECT_EQ(sched.signal_graph_external_ready(outer[1].slot, 0), 1);
    ChipTaskSlotState *ready[2]{};
    ASSERT_EQ(sched.get_ready_tasks_batch(sched.ready_queues, ResourceShape::AIC, ready, 2), 1);
    EXPECT_EQ(ready[0], &next_tasks[0].slot);
    EXPECT_EQ(sched.signal_graph_external_ready(outer[1].slot, 0), 0);
}

TEST_F(GraphPrestageTest, FrontierBeforeRegistrationIsRetained) {
    sched.publish_graph_frontier(previous_tasks[2].slot);
    EXPECT_EQ(pop_staged(), nullptr);
    sched.register_graph_prestage(next);
    EXPECT_EQ(pop_staged(), &next_tasks[0].slot);
    sched.register_graph_prestage(next);
    EXPECT_EQ(pop_staged(), nullptr);
}

TEST_F(GraphPrestageTest, UnplacedProducerOnRequiredCoreTypeBlocksPrestage) {
    previous_states[1].store(CHIP_TASK_PENDING);
    sched.register_graph_prestage(next);
    sched.publish_graph_frontier(previous_tasks[2].slot);
    EXPECT_EQ(pop_staged(), nullptr);
    previous_states[1].store(CHIP_TASK_PUBLISHED);
    sched.publish_graph_frontier(previous_tasks[2].slot);
    EXPECT_EQ(pop_staged(), &next_tasks[0].slot);
}

TEST_F(GraphPrestageTest, OwnerRetriesPlacementWithoutAnotherCompletionNotification) {
    previous_states[1].store(CHIP_TASK_PENDING);
    sched.register_graph_prestage(next);
    sched.publish_graph_frontier(previous_tasks[2].slot);
    EXPECT_FALSE(sched.service_graph_prestage(next));
    EXPECT_EQ(pop_staged(), nullptr);
    previous_states[1].store(CHIP_TASK_PUBLISHED, std::memory_order_release);
    EXPECT_TRUE(sched.service_graph_prestage(next));
    EXPECT_EQ(pop_staged(), &next_tasks[0].slot);
    EXPECT_EQ(pop_staged(), nullptr);
}

TEST_F(GraphPrestageTest, DirectGraphMustPlaceItsAicWorkBeforeAnAivRootCanStage) {
    // The AIC and AIV branches both depend on task 0. The AIV terminal can
    // publish its frontier while the AIC branch still has no placement.
    std::array<uint16_t, 2> previous_inputs{0, 0};
    previous.fanin_indices = previous_inputs.data();
    previous_states[1].store(CHIP_TASK_PENDING);
    next_tasks[0].slot.active_mask = LaneMask::aiv0();
    auto &queue = sched.early_dispatch_queues[static_cast<int>(ResourceShape::AIV)];

    sched.register_graph_prestage(next);
    sched.publish_graph_frontier(previous_tasks[2].slot);
    EXPECT_FALSE(sched.service_graph_prestage(next));
    EXPECT_EQ(queue.pop(), nullptr);

    previous_states[1].store(CHIP_TASK_PUBLISHED);
    EXPECT_TRUE(sched.service_graph_prestage(next));
    EXPECT_EQ(queue.pop(), &next_tasks[0].slot);
    EXPECT_EQ(queue.pop(), nullptr);
    EXPECT_FALSE(previous.is_completed(1));
    EXPECT_FALSE(graph_execution_external_ready(next));
}

TEST_F(GraphPrestageTest, PendingMixedSyncRootStillReleasesWithoutOwnerService) {
    auto &root = next_tasks[0].slot;
    root.active_mask = LaneMask(true, true, true);
    root.task_attrs.set_sync_start();
    sched.register_graph_prestage(next);
    sched.publish_graph_frontier(previous_tasks[2].slot);
    EXPECT_TRUE(sched.service_graph_prestage(next));
    EXPECT_EQ(sched.early_sync_start_queue.pop(), &root);
    EXPECT_EQ(next.route_cursor.load(), 0);
    EXPECT_FALSE(graph_execution_external_ready(next));
    EXPECT_EQ(sched.signal_graph_external_ready(outer[1].slot, 0), 1);
    EXPECT_EQ(sched.ready_sync_queues[static_cast<int>(ResourceShape::MIX)].pop(), &root);
    EXPECT_EQ(sched.signal_graph_external_ready(outer[1].slot, 0), 0);
}

TEST_F(GraphPrestageTest, MultipleGraphPredecessorsUseOrdinaryReadiness) {
    external[1] = 2;
    outer[1].payload.fanin_count = 2;
    sched.register_graph_prestage(next);
    sched.publish_graph_frontier(previous_tasks[2].slot);
    EXPECT_EQ(pop_staged(), nullptr);
    EXPECT_EQ(sched.signal_graph_external_ready(outer[1].slot, 0), 1);
}

TEST_F(GraphPrestageTest, SecondSuccessorUsesOrdinaryRoutingWithoutPendingOwnerWork) {
    ChipTaskStorage other_root{};
    std::atomic<ChipTaskState> other_state{CHIP_TASK_PENDING};
    init_sub_task(other_root, &other_state, 0, CHIP_TASK_PENDING);
    other_root.task.task_id = TaskId::make_sub_task(2, 0);
    other_root.slot.ed_flags = ED_FLAG_CANDIDATE;
    other_root.slot.graph_context = &other;
    other.outer_slot = &outer[2].slot;
    other.task_storage = &other_root;
    other.task_states = &other_state;
    other.task_count = 1;
    other.fanin_offsets = next_rows.data();
    other.published_tasks.store(1);
    outer[2].slot.ed_flags = ED_FLAG_GRAPH_PRESTAGE;
    outer[2].payload.bind_regions(nullptr, nullptr, external.data());
    outer[2].payload.fanin_count = 1;

    sched.register_graph_prestage(next);
    sched.admit_graph_tasks(other, 0, 1, 0);
    EXPECT_EQ(other.prestage_previous, nullptr);
    sched.publish_graph_frontier(previous_tasks[2].slot);
    EXPECT_EQ(pop_staged(), &next_tasks[0].slot);
    EXPECT_EQ(pop_staged(), nullptr);
    EXPECT_EQ(sched.signal_graph_external_ready(outer[2].slot, 0), 1);
    EXPECT_EQ(sched.ready_queues[static_cast<int>(ResourceShape::AIC)].pop(), &other_root.slot);
}

TEST_F(GraphPrestageTest, UnfinishedExternalProducerPreventsPrestage) {
    external[1] = 2;
    outer[2].slot.task_kind = TaskKind::KERNEL;
    outer[1].payload.fanin_count = 2;
    sched.register_graph_prestage(next);
    sched.publish_graph_frontier(previous_tasks[2].slot);
    EXPECT_EQ(pop_staged(), nullptr);
    outer_states[2].store(CHIP_TASK_COMPLETED);
    sched.publish_graph_frontier(previous_tasks[2].slot);
    EXPECT_EQ(pop_staged(), &next_tasks[0].slot);
}

TEST_F(GraphPrestageTest, PreparedSuccessorWaitsForFinalAdmission) {
    next.admitted_tasks.store(0);
    sched.register_graph_prestage(next);
    sched.publish_graph_frontier(previous_tasks[2].slot);
    EXPECT_EQ(pop_staged(), nullptr);
    sched.admit_graph_tasks(next, 0, 1, 0);
    EXPECT_EQ(pop_staged(), &next_tasks[0].slot);
}

TEST_F(GraphPrestageTest, PreparedPredecessorCannotExposeAnUnadmittedBody) {
    previous.admitted_tasks.store(0);
    sched.register_graph_prestage(next);
    sched.publish_graph_frontier(previous_tasks[2].slot);
    EXPECT_EQ(pop_staged(), nullptr);
    previous.admitted_tasks.store(previous.task_count, std::memory_order_release);
    sched.publish_graph_frontier(previous_tasks[2].slot);
    EXPECT_EQ(pop_staged(), &next_tasks[0].slot);
    EXPECT_FALSE(graph_execution_external_ready(next));
}

TEST_F(GraphPrestageTest, ExternalReadyBeforeAdmissionRoutesRootOnceWithoutPrestage) {
    next.admitted_tasks.store(0);
    EXPECT_EQ(sched.signal_graph_external_ready(outer[1].slot, 0), 0);
    sched.publish_graph_frontier(previous_tasks[2].slot);
    sched.admit_graph_tasks(next, 0, 1, 0);
    EXPECT_EQ(pop_staged(), nullptr);
    ChipTaskSlotState *ready[2]{};
    ASSERT_EQ(sched.get_ready_tasks_batch(sched.ready_queues, ResourceShape::AIC, ready, 2), 1);
    EXPECT_EQ(ready[0], &next_tasks[0].slot);
    EXPECT_EQ(sched.signal_graph_external_ready(outer[1].slot, 0), 0);
    EXPECT_EQ(sched.get_ready_tasks_batch(sched.ready_queues, ResourceShape::AIC, ready, 2), 0);
}

TEST_F(GraphPrestageTest, SharedAivPlacementPreparesRootBeforeProducerCompletes) {
    next_tasks[0].slot.active_mask = LaneMask::aiv0();
    previous_tasks[2].slot.ed_flags |= ED_FLAG_TRACKED;
    previous_states[2].store(CHIP_TASK_PENDING);
    sched.register_graph_prestage(next);
    sched.publish_graph_frontier(previous_tasks[2].slot);
    auto &queue = sched.early_dispatch_queues[static_cast<int>(ResourceShape::AIV)];
    EXPECT_EQ(queue.pop_tagged(nullptr), nullptr);
    ASSERT_TRUE(sched.account_published_blocks(previous_tasks[2].slot, 1));
    sched.seal_ed_publish_list(previous_tasks[2].slot);
    sched.service_graph_prestage(next);
    EXPECT_EQ(queue.pop_tagged(nullptr), &next_tasks[0].slot);
    EXPECT_FALSE(previous.is_completed(2));
    EXPECT_FALSE(graph_execution_external_ready(next));
}

TEST_F(GraphPrestageTest, FatalHeaderDoesNotQueueSuccessor) {
    sched.register_graph_prestage(next);
    sm_handle->header->sched_error_code.store(SIMPLER_ERROR_INVALID_ARGS);
    sched.publish_graph_frontier(previous_tasks[2].slot);
    EXPECT_EQ(pop_staged(), nullptr);
}

TEST(GraphPrestageHandoff, ConcurrentEventsHaveOneFirstNotificationAndRejectSecondSuccessor) {
    using Registration = GraphPrestageHandoff::Registration;
    for (int round = 0; round < 64; ++round) {
        GraphPrestageHandoff handoff;
        ChipTaskStorage first{}, second{};
        ChipTaskSlotState *frontier = nullptr;
        std::atomic<bool> start{false};
        std::thread publisher([&] {
            while (!start.load(std::memory_order_acquire))
                std::this_thread::yield();
            frontier = handoff.publish_frontier();
        });
        start.store(true, std::memory_order_release);
        const auto registration = handoff.register_successor(&first.slot);
        publisher.join();
        EXPECT_EQ(registration, frontier == &first.slot ? Registration::Waiting : Registration::FrontierSeen);
        EXPECT_EQ(handoff.register_successor(&second.slot), Registration::Rejected);
        EXPECT_EQ(handoff.publish_frontier(), &first.slot);
    }
}

class GraphTransitivePrestageTest : public GraphPrestageTest {
protected:
    ChipTaskStorage ancestor_task{};
    std::atomic<ChipTaskState> ancestor_state{CHIP_TASK_PENDING};
    GraphExecution ancestor{};

    void SetUp() override {
        GraphPrestageTest::SetUp();
        ancestor.task_storage = &ancestor_task;
        ancestor.task_states = &ancestor_state;
        ancestor.task_count = 1;
        ancestor.published_tasks.store(1);
        ancestor.admitted_tasks.store(1);
        ancestor.outer_slot = &outer[0].slot;
        ancestor_task.slot.task_kind = TaskKind::KERNEL;
        ancestor_task.slot.active_mask = LaneMask::aic();
        outer[0].slot.graph_context = &ancestor;
        outer[1].slot.graph_context = &previous;
        previous.outer_slot = &outer[1].slot;
        for (auto &task : previous_tasks)
            task.slot.active_mask = LaneMask::aiv0();
        previous_states[0].store(CHIP_TASK_PUBLISHED);
        previous_states[1].store(CHIP_TASK_PUBLISHED);
        outer[2].slot.graph_context = &next;
        next.outer_slot = &outer[2].slot;
        outer[2].slot.ed_flags = ED_FLAG_GRAPH_PRESTAGE;
        external[0] = 1;
        outer[2].payload.bind_regions(nullptr, nullptr, external.data());
        outer[2].payload.fanin_count = 1;
        next_tasks[0].task.task_id = TaskId::make_sub_task(2, 0);
    }
};

TEST_F(GraphTransitivePrestageTest, ThirdGraphCannotClaimAnAncestorsUnpublishedCoreType) {
    sched.register_graph_prestage(next);
    sched.publish_graph_frontier(previous_tasks[2].slot);
    EXPECT_EQ(pop_staged(), nullptr);
    ancestor_state.store(CHIP_TASK_PUBLISHED);
    sched.publish_graph_frontier(previous_tasks[2].slot);
    EXPECT_EQ(pop_staged(), &next_tasks[0].slot);
    EXPECT_FALSE(graph_execution_external_ready(next));
    EXPECT_FALSE(ancestor.is_completed(0));
}

TEST_F(GraphTransitivePrestageTest, ThirdGraphWaitsForUnplacedEarlierOrdinaryTask) {
    outer[0].slot.task_kind = TaskKind::KERNEL;
    outer[0].slot.graph_context = nullptr;
    outer[0].slot.active_mask = LaneMask::aic();
    sched.register_graph_prestage(next);
    sched.publish_graph_frontier(previous_tasks[2].slot);
    EXPECT_EQ(pop_staged(), nullptr);
    outer_states[0].store(CHIP_TASK_PUBLISHED);
    sched.publish_graph_frontier(previous_tasks[2].slot);
    EXPECT_EQ(pop_staged(), &next_tasks[0].slot);
    EXPECT_FALSE(graph_execution_external_ready(next));
}
