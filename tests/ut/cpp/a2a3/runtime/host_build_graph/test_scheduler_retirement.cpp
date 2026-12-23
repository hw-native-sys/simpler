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

#include "../support/scheduler_retirement_fixture.h"

#include <chrono>
#include <cstring>
#include <thread>

#include "common/host_build_graph/hbg_graph_image_test_support.h"
#include "common/native_invocation_evidence.h"
// Exercise the private HBG executor that snapshots the scheduler header.
// NOLINTNEXTLINE(bugprone-suspicious-include)
#include "aicpu/aicpu_executor.cpp"

using namespace retirement_test;

struct SchedulerContextTestPeer::RuntimePeer : SchedulerContextTestPeer {
    static void fail_requeue(SchedulerContext &ctx, Runtime *runtime) {
        ctx.fail_scheduler(runtime, 0, SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
    }
    static auto prepared_token(uint64_t &data_main) {
        return SchedulerContext::PublishHandle{
            reinterpret_cast<uint64_t>(&data_main) - reg_offset(RegId::DATA_MAIN_BASE), 17, 1, nullptr,
            TASK_TIMING_SLOT_NONE
        };
    }
    static void publish_prepared(SchedulerContext &ctx, const SchedulerContext::PublishHandle &handle) {
        RegisterPublications::CoreMask cores{};
        ctx.publish_task_batch(1, &handle, 1, cores, [&] {
            ctx.publish_subtask_to_core(handle, 0, 1);
        });
    }
    static DeferredCompletionSlab &finish_first_core(SchedulerContext &context, int thread, ChipTaskSlotState &slot) {
        auto &tracker = context.core_trackers_[thread];
        const int core_id = tracker.get_core_id_by_offset(0);
        auto &core = context.core_exec_states_[core_id];
        core.running_slot_state = &slot;
        core.running_reg_task_id = 0;
        core.running_subslot = SubtaskSlot::AIC;
        tracker.change_core_state(0);
        probes.at(core_id).condition = MAKE_FIN_VALUE(0);
        return context.deferred_slab_per_core_[core_id][0];
    }

    static CompletedTaskQueue &completion_queue(SchedulerContext &context, int thread) {
        return context.sp_queues_[thread];
    }

    // Production retains the buffers on its static executor for the next attach.
    static void release_completed_queues(SchedulerContext &context) {
        for (auto &queue : context.sp_queues_)
            queue.destroy();
    }
    static void enable_graphs(SchedulerContext &context) {
        context.thread_plan_ = {4, true};
        context.materializer_.reset(true);
    }
};

void SchedulerContextTestPeer::configure_two_threads(SchedulerContext &context) { context.thread_plan_ = {2, false}; }

namespace retirement_test {
struct SchedulerRetirement::Executor : AicpuExecutor {};

void check_exit_target(const AicoreExitTarget &target, const AicoreExitReadiness &, const CoreProbe &) {
    EXPECT_EQ(target.exit_ack, nullptr);
}

SchedulerRetirement::SchedulerRetirement() :
    executor(std::make_unique<Executor>()),
    context(&executor->sched_ctx_) {}
SchedulerRetirement::~SchedulerRetirement() = default;

int32_t SchedulerRetirement::initialize() {
    return context->pre_handshake_init(runtime.get(), 3, reinterpret_cast<uint64_t>(regs.data()));
}

void SchedulerRetirement::TearDown() {
    exit_probe = nullptr;
    peer_dispatch_exits = {};
    SchedulerContextTestPeer::RuntimePeer::release_completed_queues(*context);
}
}  // namespace retirement_test

using HbgPeer = SchedulerContextTestPeer::RuntimePeer;

namespace {
void seed_two_slots(ChipReadyQueue &queue, ChipReadyQueueSlot (&slots)[2]) {
    queue.slots = slots;
    queue.capacity = 2;
    queue.mask = 1;
    queue.seed_slots();
}
}  // namespace

class HbgDispatchFailure : public SchedulerRetirement {
protected:
    NativeInvocationResultStorage storage{};
    SharedMemoryHeader header{};
    SchedulerState scheduler{};
    RuntimeContext rt{};
    ChipReadyQueueSlot ready_slots[NUM_RESOURCE_SHAPES][2]{}, sync_slots[NUM_RESOURCE_SHAPES][2]{};
    ChipReadyQueueSlot early_slots[NUM_RESOURCE_SHAPES][2]{}, early_sync_slots[2]{}, dummy_slots[2]{};

    void SetUp() override {
        SchedulerRetirement::SetUp();
        ASSERT_EQ(aicpu_begin_native_invocation(3, reinterpret_cast<uint64_t>(&storage)), 0);
        handshake();
        runtime->set_gm_sm_ptr(&header);
        scheduler.sm_header = &header;
        rt.scheduler = &scheduler;
        context->bind_runtime(&rt);
        seed_two_slots(scheduler.early_sync_start_queue, early_sync_slots);
        seed_two_slots(scheduler.dummy_ready_queue, dummy_slots);
        for (int shape = 0; shape < NUM_RESOURCE_SHAPES; ++shape) {
            seed_two_slots(scheduler.ready_queues[shape], ready_slots[shape]);
            seed_two_slots(scheduler.ready_sync_queues[shape], sync_slots[shape]);
            seed_two_slots(scheduler.early_dispatch_queues[shape], early_slots[shape]);
        }
    }

    void attach_tasks(int32_t count) {
        header.tasks.total_tasks = count;
        context->on_graph_attached(&rt, 0, header.tasks.total_tasks);
    }

    void expect_header_terminal(int32_t code) {
        executor->snapshot_run_terminal(runtime.get());
        executor->handoff_run_terminal();
        EXPECT_EQ(aicpu_finish_native_invocation(0, 0), 0);
        EXPECT_EQ(aicpu_finish_native_invocation(1, 0), 0);
        EXPECT_EQ(aicpu_finish_native_invocation(2, 0), -code);
        auto terminal = device_run_result_terminal(storage.result);
        EXPECT_EQ(terminal.state, DeviceRunTerminalState::Failed);
        EXPECT_EQ(terminal.source, DeviceRunCodeSource::Header);
        EXPECT_EQ(terminal.code, -code);
    }
};

class HbgSlabFailure : public HbgDispatchFailure,
                       public testing::WithParamInterface<int32_t> {};

TEST_P(HbgSlabFailure, FailedFinPreservesReporterRetiresCoresAndReturnsNoCompletion) {
    attach_tasks(1);
    ChipTaskStorage task{};
    auto &slab = HbgPeer::finish_first_core(*context, 1, task.slot);
    const int32_t expected = GetParam();
    if (expected == SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED) {
        slab.count = MAX_COMPLETIONS_PER_TASK + 1;
    } else {
        slab.error_code = expected;
    }

    EXPECT_EQ(context->resolve_and_dispatch(runtime.get(), 1), 0);
    EXPECT_EQ(header.sched_error_code.load(), expected);
    EXPECT_EQ(header.sched_error_thread.load(), 1);
    EXPECT_EQ(header.sched_error_bitmap.load(), 1u << 1);
    EXPECT_EQ(task.slot.completed_subtasks.load(), 0);
    EXPECT_EQ(batches.load(), 1);
    expect_once();
    expect_header_terminal(expected);
}
INSTANTIATE_TEST_SUITE_P(
    DeferredSlab, HbgSlabFailure,
    testing::Values(
        SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW,
        SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED
    )
);

class HbgWakeStop : public HbgDispatchFailure,
                    public testing::WithParamInterface<bool> {};

TEST_P(HbgWakeStop, FailedFirstWaiterLeavesSecondWaiterUnrouted) {
    std::array<ChipTaskStorage, 3> tasks{};
    std::array<std::atomic<ChipTaskState>, 3> states{};
    header.tasks.task_storage = tasks.data();
    header.tasks.task_states = states.data();
    header.tasks.total_tasks = 3;
    scheduler.task_view.tasks = &header.tasks;
    GraphExecution graph{};
    int32_t offsets[] = {0, 0, 1, 2};
    graph.fanin_offsets = offsets;
    graph.graph_image_offset = GRAPH_IMAGE_OBJECT_ALIGN;
    graph.task_storage = tasks.data();
    graph.task_states = states.data();
    graph.task_count = 3;
    graph.remaining_tasks.store(3);
    graph_execution_set_phase(graph, GraphExecutionPhase::MATERIALIZED);
    for (int i = 0; i < 3; ++i) {
        header.tasks.reset_task_state(i);
        tasks[i].task.task_id = TaskId::make_global(i);
        tasks[i].slot.sub_task_local_id = i;
        tasks[i].slot.graph_context = GetParam() ? &graph : nullptr;
    }
    tasks[0].slot.wake_list_head.store(&tasks[1].slot);
    tasks[1].slot.next_in_wake_list = &tasks[2].slot;
    tasks[1].payload.fanin_count = tasks[2].payload.fanin_count = 1;
    tasks[1].slot.active_mask = LaneMask::aic();
    // The first waiter's AIC queue is full. The second waiter's DUMMY queue has room.
    auto &full = scheduler.ready_queues[static_cast<int>(ResourceShape::AIC)];
    ASSERT_TRUE(full.push(&tasks[0].slot));
    ASSERT_TRUE(full.push(&tasks[0].slot));
    const auto outcome = scheduler.complete_task(tasks[0].slot, 1);
    EXPECT_EQ(outcome.error_code, SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
    EXPECT_EQ(outcome.stream_tasks_completed, 0);
    EXPECT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
    EXPECT_EQ(header.sched_error_thread.load(), 1);
    EXPECT_EQ(scheduler.dummy_ready_queue.size(), 0u);
}
INSTANTIATE_TEST_SUITE_P(OrdinaryAndGraph, HbgWakeStop, testing::Bool());

TEST_F(HbgDispatchFailure, NormalFinWaitsForSpaceOnFullCompletionQueue) {
#ifdef __linux__
    attach_tasks(1);
    auto &queue = HbgPeer::completion_queue(*context, 0);
    ChipTaskStorage queued{}, next{};
    const std::atomic<bool> stopped{false};
    ASSERT_EQ(queue.cap, 256u);
    for (uint64_t i = 0; i < queue.cap; ++i)
        ASSERT_TRUE(queue.push(&queued.slot, stopped));
    std::promise<void> polling;
    auto entered = polling.get_future();
    auto producer = std::async(std::launch::async, [&] {
        observe_next_poll(polling);
        return queue.push(&next.slot, stopped);
    });
    EXPECT_EQ(entered.wait_for(std::chrono::seconds(3)), std::future_status::ready);
    EXPECT_EQ(queue.size(), queue.cap);
    EXPECT_EQ(queue.pop(), &queued.slot);
    EXPECT_TRUE(producer.get());
    for (uint64_t i = 1; i < queue.cap; ++i)
        EXPECT_EQ(queue.pop(), &queued.slot);
    EXPECT_EQ(queue.pop(), &next.slot);
#else
    GTEST_SKIP() << "Requires GNU ld sched_yield wrapping on Linux";
#endif
}

TEST_F(HbgDispatchFailure, FullCompletionQueueReleasesOrdinaryFinProducerOnStop) {
    attach_tasks(2);
    ChipTaskStorage queued{}, blocked{};
    blocked.task.task_id = TaskId::make_global(0);
    blocked.slot.total_required_subtasks = 1;
    HbgPeer::finish_first_core(*context, 0, blocked.slot);
    auto &queue = HbgPeer::completion_queue(*context, 0);
    const std::atomic<bool> stopped{false};
    for (uint64_t i = 0; i < queue.cap; ++i)
        ASSERT_TRUE(queue.push(&queued.slot, stopped));
    auto producer = std::async(std::launch::async, [&] {
        return context->resolve_and_dispatch(runtime.get(), 0);
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!blocked.slot.completed_subtasks.load() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    EXPECT_EQ(blocked.slot.completed_subtasks.load(), 1);
    HbgPeer::fail_requeue(*context, runtime.get());
    if (producer.wait_for(std::chrono::seconds(2)) != std::future_status::ready) {
        ADD_FAILURE() << "ordinary FIN waited for a stopped completion consumer";
        queue.pop();  // Unblock a regressed producer so the suite can finish.
    }
    EXPECT_EQ(producer.get(), 0);
    EXPECT_EQ(queue.tail.load(), queue.cap);
    expect_header_terminal(SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
}

class HbgMailboxStop : public HbgDispatchFailure,
                       public testing::WithParamInterface<uint32_t> {};

TEST_P(HbgMailboxStop, BlockedFinExitsWhenAnotherSchedulerStopsTheRun) {
    auto mailbox = std::make_unique<AICoreCompletionMailbox>();
    mailbox->init_empty();
    rt.aicore_mailbox = mailbox.get();
    attach_tasks(2);
    ChipTaskStorage blocked{}, failed{};
    blocked.task.task_id = TaskId::make_global(0);
    blocked.slot.total_required_subtasks = 1;
    auto &slab = HbgPeer::finish_first_core(*context, 0, blocked.slot);
    if (GetParam() == MSG_KIND_CONDITION) {
        slab.count = 1;  // The CONDITION cannot be published.
    } else {
        blocked.slot.mark_any_subtask_deferred();  // The last subtask must publish NORMAL_DONE.
    }
    HbgPeer::finish_first_core(*context, 1, failed.slot).error_code = SIMPLER_ERROR_ASYNC_COMPLETION_INVALID;
    for (uint64_t i = 0; i < AICORE_COMPLETION_MAILBOX_CAPACITY; ++i)
        ASSERT_TRUE(mailbox->try_push_normal_done(blocked.task.task_id, 0));

    auto producer = std::async(std::launch::async, [&] {
        return context->resolve_and_dispatch(runtime.get(), 0);
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (scheduler.async_wait_list.mpsc_skipped_count.load() == 0 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    EXPECT_GT(scheduler.async_wait_list.mpsc_skipped_count.load(), 0u);
    EXPECT_EQ(context->resolve_and_dispatch(runtime.get(), 1), 0);
    if (producer.wait_for(std::chrono::seconds(2)) != std::future_status::ready) {
        ADD_FAILURE() << "FIN producer still waits on a stopped mailbox consumer";
        // Unblock the old producer so a regression fails instead of hanging the suite.
        AICoreCompletionMsgView msg{};
        mailbox->try_pop(msg);
        mailbox->try_pop(msg);
    }
    EXPECT_EQ(producer.get(), 0);
    EXPECT_EQ(mailbox->head.load(), AICORE_COMPLETION_MAILBOX_CAPACITY);
    EXPECT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(header.sched_error_thread.load(), 1);
    EXPECT_EQ(header.sched_error_bitmap.load(), 1u << 1);
    EXPECT_EQ(batches.load(), 1);
    expect_once();
    expect_header_terminal(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}
INSTANTIATE_TEST_SUITE_P(FullMailbox, HbgMailboxStop, testing::Values(MSG_KIND_CONDITION, MSG_KIND_TASK_NORMAL_DONE));

TEST_F(HbgDispatchFailure, GraphBodyReadyOverflowStopsBeforeDispatchingQueuedTask) {
    auto recorded_image = make_test_graph_image(42, 0, 1, TestRoot::ORDINARY, TestEdDefect::NONE, TestBoundary::NONE);
    TestGraphImageObject image(recorded_image);
    const auto view = image.view();
    runtime->publish_graph_section(
        GraphSectionSource::HostSnapshot, reinterpret_cast<uint64_t>(view.section), view.bytes
    );
    OuterHeap heap(recorded_image);
    ChipTaskStorage graph{};
    std::atomic<ChipTaskState> state{};
    attach_tasks(1);
    header.tasks.task_storage = &graph;
    header.tasks.task_states = &state;
    scheduler.task_view.tasks = &header.tasks;
    uint64_t boundary_scalar = 17;
    graph.payload.scalar_count = 1;
    graph.payload.bind_regions(nullptr, &boundary_scalar, nullptr);
    graph.slot.task_kind = TaskKind::GRAPH;
    graph.task.task_id = TaskId::make_global(0);
    graph.task.graph_image_offset = image.image_offset();
    graph.task.packed_buffer_base = heap.base();
    graph.task.packed_buffer_end = heap.end();
    header.tasks.reset_task_state(0);
    HbgPeer::enable_graphs(*context);
    context->intake_tasks(0);
    ASSERT_EQ(graph.slot.graph_context.load(), nullptr);
    ASSERT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_NONE);

    // A second ready task still has blocks to dispatch when the Graph root finds the AIC queue full.
    ChipTaskStorage waiting{};
    waiting.slot.active_mask = LaneMask::aic();
    waiting.slot.logical_block_num = 2;
    auto &queue = scheduler.ready_queues[static_cast<int>(ResourceShape::AIC)];
    ChipTaskStorage other{};
    other.slot.active_mask = LaneMask::aic();
    ASSERT_TRUE(queue.push(&other.slot));
    ASSERT_TRUE(queue.push(&waiting.slot));
    // A consumer has claimed the first cell but has not freed it. Dispatch can still take the second.
    queue.dequeue_pos.store(1);
    EXPECT_GT(context->run_materialization_thread(runtime.get(), 1), 0);
    context->intake_tasks(0);
    EXPECT_EQ(context->resolve_and_dispatch(runtime.get(), 1), 0);
    EXPECT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
    EXPECT_EQ(header.sched_error_thread.load(), 0);
    EXPECT_EQ(header.sched_error_bitmap.load(), 1u << 0);
    EXPECT_EQ(queue.dequeue_pos.load(), 1u);
    EXPECT_EQ(waiting.slot.next_block_idx.load(), 0);
    EXPECT_EQ(batches.load(), 1);
    expect_once();
    expect_header_terminal(SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
}

TEST_F(SchedulerRetirement, ClassifyPartitionReportsOrdinaryReadyQueueOverflowWithThreadIdentity) {
    SharedMemoryHeader header{};
    SchedulerState scheduler{};
    scheduler.sm_header = &header;
    RuntimeContext rt{};
    rt.scheduler = &scheduler;
    context->bind_runtime(&rt);
    context->on_graph_attached(&rt, 0, 3);
    std::array<ChipTaskStorage, 3> tasks{};
    std::array<std::atomic<ChipTaskState>, 3> states{};
    header.tasks.total_tasks = 3;
    header.tasks.task_storage = tasks.data();
    header.tasks.task_states = states.data();
    scheduler.task_view.tasks = &header.tasks;
    ChipReadyQueueSlot slots[2]{};
    auto &queue = scheduler.ready_queues[static_cast<int>(ResourceShape::AIC)];
    seed_two_slots(queue, slots);
    for (int i = 0; i < 3; ++i) {
        tasks[i].slot.active_mask = {true, false, false};
        tasks[i].task.task_id = TaskId::make_global(i);
        header.tasks.reset_task_state(i);
        context->classify_task(i, i);
        if (i < 2) ASSERT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_NONE);
    }
    EXPECT_EQ(queue.size(), 2u);
    EXPECT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
    EXPECT_EQ(header.sched_error_thread.load(), 2);
    EXPECT_EQ(header.sched_error_bitmap.load(), 1u << 2);
}

class HbgEarlySyncCancel : public HbgDispatchFailure,
                           public testing::WithParamInterface<bool> {};

TEST_P(HbgEarlySyncCancel, ReadyCohortReentersTheSyncQueueExactlyOnceOrReportsOverflow) {
    ChipTaskStorage task{}, first{}, second{};
    task.slot.active_mask = LaneMask::aic();
    task.slot.logical_block_num = 2;
    task.slot.ed_flags = ED_FLAG_CANDIDATE;
    task.slot.task_attrs.set_sync_start();
    task.task.task_id = TaskId::make_global(7);
    auto &ready = scheduler.ready_sync_queues[static_cast<int>(ResourceShape::AIC)];
    if (GetParam()) {
        ASSERT_TRUE(ready.push_sync_start(&first.slot, TaskId::make_global(1)));
        ASSERT_TRUE(ready.push_sync_start(&second.slot, TaskId::make_global(2)));
    }
    scheduler.enqueue_early_dispatch_candidate(task.slot);
    TaskId id;
    auto captured = scheduler.early_sync_start_queue.pop_sync_start(&id);
    ASSERT_EQ(captured.ptr(), &task.slot);
    ASSERT_TRUE(SchedulerState::try_claim_early_sync_drain(task.payload));
    ASSERT_TRUE(scheduler.push_ready_routed(&task.slot, 0));
    EXPECT_EQ(scheduler.cancel_early_sync_drain(task.slot, captured, id, 1), !GetParam());
    EXPECT_TRUE(scheduler.cancel_early_sync_drain(task.slot, captured, id, 1));
    EXPECT_EQ(ready.size(), GetParam() ? 2u : 1u);
    EXPECT_EQ(header.sched_error_code.load(), GetParam() ? SIMPLER_ERROR_READY_QUEUE_OVERFLOW : SIMPLER_ERROR_NONE);
    if (GetParam()) EXPECT_EQ(header.sched_error_thread.load(), 1);
    else EXPECT_EQ(ready.pop_sync_start(&id).ptr(), &task.slot);
}

INSTANTIATE_TEST_SUITE_P(ReadyQueueFull, HbgEarlySyncCancel, testing::Bool());

TEST_F(HbgDispatchFailure, FullDispatchRequeueElectsOneGlobalRetirementAndReleasesObserver) {
    attach_tasks(2);
    auto &queue = scheduler.ready_queues[static_cast<int>(ResourceShape::AIC)];
    ChipTaskStorage first{}, second{};
    second.slot.active_mask = {true, false, false};
    second.slot.logical_block_num = 2;  // The reporter owns one AIC, so it must requeue the remaining block.
    ASSERT_TRUE(queue.push(&first.slot));
    ASSERT_TRUE(queue.push(&second.slot));
    // Pause a competing dequeue after it has claimed cell 0 and before it
    // releases the sequence. The reporter can pop cell 1, but cannot refill cell 0.
    queue.dequeue_pos.store(1);
    std::promise<void> observer_left;
    peer_dispatch_exits = observer_left.get_future().share();
    std::thread observer([&] {
        while (!context->is_completed())
            std::this_thread::yield();
        EXPECT_EQ(context->run_resolution_thread(runtime.get(), 2), 0);
        observer_left.set_value();
    });
    EXPECT_EQ(context->resolve_and_dispatch(runtime.get(), 0), 0);
    observer.join();
    EXPECT_EQ(second.slot.next_block_idx.load(), 1);
    EXPECT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
    EXPECT_EQ(header.sched_error_thread.load(), 0);
    EXPECT_EQ(header.sched_error_bitmap.load(), 1u);
    EXPECT_EQ(batches.load(), 1);
    EXPECT_EQ(deadlines.load(), 1);
    expect_once();
    expect_header_terminal(SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
}

TEST_F(HbgDispatchFailure, RetirementWaitsForBothWritersOfAnUpperMaskCore) {
    auto &publications = scheduler.register_publications;
    const int core = 70;
    RegisterPublications::CoreMask upper{0, 1ULL << (core - 64)};
    RegisterPublications::CoreMask peer{1, 0};
    // Keep both logical writers inside publication while the retiree closes
    // their shared target. Completing either one alone cannot permit EXIT.
    EXPECT_TRUE(publications.publish(0, upper, [&] {
        EXPECT_TRUE(publications.publish(1, upper, [&] {
            EXPECT_TRUE(publications.close_and_check_writers(upper));
            EXPECT_FALSE(publications.idle(core));
        }));
        EXPECT_FALSE(publications.idle(core));
        EXPECT_FALSE(publications.publish(2, upper, [] {
            ADD_FAILURE() << "write to retiring core";
        }));
        EXPECT_TRUE(publications.publish(2, peer, [] {}));
    }));
    EXPECT_TRUE(publications.idle(core));
}

TEST_F(HbgDispatchFailure, PreparedTokenAndDoorbellCannotOverwriteExit) {
    attach_tasks(2);
    ExitProbe probe;
    exit_probe = &probe;
    auto first_sweep = probe.first_sweep.get_future();
    auto handle = HbgPeer::prepared_token(probe.data_main);
    auto shutdown = std::async(std::launch::async, [&] {
        HbgPeer::fail_requeue(*context, runtime.get());
    });
    ASSERT_EQ(first_sweep.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    HbgPeer::publish_prepared(*context, handle);
    scheduler.early_dispatch_doorbell_table[1] = {2, 19};
    scheduler.ring_staged_doorbells({1ULL << 1}, 2);
    EXPECT_EQ(probe.data_main, AICORE_EXIT_SIGNAL);
    probe.resume_ack.set_value();
    shutdown.get();
    ASSERT_TRUE(probe.ack);
    ASSERT_EQ(runtime->get_teardown_gates()[1].post_close_release, AICORE_POST_CLOSE_RELEASE);
    HbgPeer::publish_prepared(*context, handle);
    EXPECT_FALSE(scheduler.ring_staged_doorbells({1ULL << 1}, 2));
    EXPECT_EQ(probe.data_main, AICORE_EXIT_SIGNAL);
    EXPECT_EQ(context->retirement_error(), 0);
    expect_once();
    expect_header_terminal(SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
}

TEST_F(HbgDispatchFailure, RetirementFinishesWhileDoorbellWriterIsPaused) {
    attach_tasks(2);
    ExitProbe probe;
    exit_probe = &probe;
    probe.pause_doorbell = true;
    scheduler.early_dispatch_doorbell_table[1] = {2, 19};
    auto writer = std::async(std::launch::async, [&] {
        scheduler.ring_staged_doorbells({1ULL << 1}, 2);
    });
    ASSERT_EQ(probe.doorbell_entered.get_future().wait_for(std::chrono::seconds(2)), std::future_status::ready);
    auto shutdown = std::async(std::launch::async, [&] {
        HbgPeer::fail_requeue(*context, runtime.get());
    });
    EXPECT_EQ(probe.first_sweep.get_future().wait_for(std::chrono::seconds(2)), std::future_status::ready);
    EXPECT_EQ(deadlines.load(), 1);
    for (int i = 0; i < kCores; ++i)
        EXPECT_EQ(probes.at(i).retired.load(), i == 1 ? 0 : 1);
    probe.resume_ack.set_value();
    // Five peers can release while the sixth writer is still parked.
    EXPECT_EQ(shutdown.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    probe.resume_doorbell.set_value();
    writer.get();
    shutdown.get();
    EXPECT_FALSE(probe.ack);
    EXPECT_EQ(context->retirement_error(), -1);
    for (int i = 0; i < kCores; ++i) {
        EXPECT_EQ(runtime->get_teardown_gates()[i].post_close_release, i == 1 ? 0U : AICORE_POST_CLOSE_RELEASE);
        EXPECT_EQ(runtime->get_workers()[i].aicore_done != 0, i == 1);
    }
    expect_header_terminal(SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
}

TEST_F(HbgDispatchFailure, LastArrivalRetainsMissingAckAlongsideQueueFailure) {
    attach_tasks(2);
    ExitProbe probe;
    exit_probe = &probe;
    silent_first_core = true;
    auto first_sweep = probe.first_sweep.get_future();
    auto arrive = [&] {
        executor->completion_gate_.arrive_and_finalize_if_last(2, [&] {
            executor->snapshot_run_terminal(runtime.get());
        });
    };
    auto reporter = std::async(std::launch::async, [&] {
        HbgPeer::fail_requeue(*context, runtime.get());
        arrive();
    });
    ASSERT_EQ(first_sweep.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    EXPECT_EQ(context->shutdown(1, runtime.get()), 0);
    arrive();
    probe.resume_ack.set_value();
    reporter.get();
    executor->handoff_run_terminal();
    EXPECT_EQ(aicpu_finish_native_invocation(0, 0), 0);
    EXPECT_EQ(aicpu_finish_native_invocation(1, 0), 0);
    EXPECT_EQ(aicpu_finish_native_invocation(2, 0), -SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
    const auto terminal = device_run_result_terminal(storage.result);
    EXPECT_EQ(terminal.source, DeviceRunCodeSource::Header);
    EXPECT_EQ(terminal.code, -SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
    ASSERT_EQ(storage.result.payload_bytes, sizeof(int32_t));
    int32_t retirement_rc = 0;
    std::memcpy(&retirement_rc, storage.result.payload, sizeof(retirement_rc));
    EXPECT_EQ(retirement_rc, -1);
    EXPECT_EQ(batches.load(), 1);
    expect_once();
}

TEST_F(SchedulerRetirement, DeferredHandshakeRetirementFailureSurvivesSuccessfulPeerShutdown) {
    // Request retirement before any core is READY. The handshake publisher
    // owns the eventual return code, and the peer's shutdown claims no core.
    silent_first_core = true;
    EXPECT_EQ(request_all(), 0);
    handshake();
    EXPECT_EQ(context->shutdown(1, runtime.get()), 0);
    EXPECT_EQ(context->retirement_error(), -1);
    executor->snapshot_run_terminal(runtime.get());
    EXPECT_TRUE(executor->terminal_.has_failure());
    EXPECT_EQ(executor->terminal_.source(), DeviceRunCodeSource::ShutdownRc);
    ASSERT_EQ(initialize(), 0);
    EXPECT_EQ(context->retirement_error(), 0);
}

TEST_F(SchedulerRetirement, GraphShellFailureStopsSchedulersAndPublishesHeaderError) {
    NativeInvocationResultStorage storage{};
    ASSERT_EQ(aicpu_begin_native_invocation(3, reinterpret_cast<uint64_t>(&storage)), 0);
    ASSERT_EQ(initialize(), 0);
    HbgPeer::assign(*context);
    handshake();

    SharedMemoryHeader header{};
    runtime->set_gm_sm_ptr(&header);
    SchedulerState scheduler{};
    scheduler.sm_header = &header;
    RuntimeContext rt_context{};
    rt_context.scheduler = &scheduler;
    context->bind_runtime(&rt_context);
    context->on_graph_attached(&rt_context, 0, 3);
    // Each graph has independent execution storage; M rejects the first shell.
    auto recorded_image = make_test_graph_image(42, 0, 0, TestRoot::ORDINARY, TestEdDefect::NONE, TestBoundary::NONE);
    TestGraphImageObject image(recorded_image);
    std::array<OuterHeap, 3> heaps{OuterHeap(recorded_image), OuterHeap(recorded_image), OuterHeap(recorded_image)};
    std::array<ChipTaskStorage, 3> graphs{};
    std::array<std::atomic<ChipTaskState>, 3> states{};
    header.tasks.total_tasks = 3;
    header.tasks.task_storage = graphs.data();
    header.tasks.task_states = states.data();
    scheduler.task_view.tasks = &header.tasks;
    HbgPeer::enable_graphs(*context);
    for (int i = 0; i < 3; ++i) {
        auto &graph = graphs[i];
        graph.slot.task_kind = TaskKind::GRAPH;
        graph.task.task_id = TaskId::make_global(i);
        graph.task.graph_image_offset = image.image_offset();
        graph.task.packed_buffer_base = heaps[i].base();
        graph.task.packed_buffer_end = heaps[i].end();
        header.tasks.reset_task_state(i);
        context->classify_task(i, i);
        ASSERT_EQ(graph.slot.graph_context.load(), nullptr);
        ASSERT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_NONE);
    }
    // M rejects a malformed first shell; peers see its terminal header error.
    graphs[0].task.packed_buffer_base = nullptr;
    EXPECT_LT(context->run_materialization_thread(runtime.get(), 2), 0);
    ASSERT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_INVALID_ARGS);
    ASSERT_TRUE(context->is_completed());
    ASSERT_EQ(batches.load(), 1);

    // Both dispatchers and the resolution thread see the fatal header after retirement.
    std::array<int32_t, 3> counts{};
    std::atomic<int> arrived{0};
    std::array<std::thread, 3> workers;
    for (int i = 0; i < 3; ++i) {
        workers[i] = std::thread([&, i] {
            ++arrived;
            while (arrived.load() != 3)
                std::this_thread::yield();
            counts[i] = i == 2 ? context->run_resolution_thread(runtime.get(), i) :
                                 context->resolve_and_dispatch(runtime.get(), i);
        });
    }
    for (auto &worker : workers)
        worker.join();
    EXPECT_TRUE(context->is_completed());
    EXPECT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_EQ(header.sched_error_thread.load(), 2);
    EXPECT_EQ(header.sched_error_bitmap.load(), 1u << 2);
    EXPECT_EQ(batches.load(), 1);
    EXPECT_EQ(deadlines.load(), 1);
    expect_once();

    // A thread can return a successful completion count even though the run failed.
    for (int32_t count : counts)
        EXPECT_EQ(count, 0);
    executor->snapshot_run_terminal(runtime.get());
    executor->handoff_run_terminal();
    EXPECT_EQ(aicpu_finish_native_invocation(0, counts[0]), 0);
    EXPECT_EQ(aicpu_finish_native_invocation(1, counts[1]), 0);
    EXPECT_EQ(aicpu_finish_native_invocation(2, counts[2]), -SIMPLER_ERROR_INVALID_ARGS);
    auto terminal = device_run_result_terminal(storage.result);
    EXPECT_EQ(terminal.state, DeviceRunTerminalState::Failed);
    EXPECT_EQ(terminal.source, DeviceRunCodeSource::Header);
    EXPECT_EQ(terminal.code, -SIMPLER_ERROR_INVALID_ARGS);
}
