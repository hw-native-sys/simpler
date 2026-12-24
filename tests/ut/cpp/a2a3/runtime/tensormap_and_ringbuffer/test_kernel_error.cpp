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
#include <memory>
#include <cstring>
#include <thread>
#include <future>
#include <chrono>
#include <vector>
#include "kernel_error_api.h"
#include "runtime_core.h"
#include "scheduler/scheduler_context.h"
#include "aicpu/device_run_result_base_aicpu.h"
#include "support/shared_memory_fixture.h"

// Reuse the normal test logger, intercepting only the failure diagnostic so
// the orchestrator can run between primary publication and scheduler metadata.
#define unified_log_error default_unified_log_error
#include "../../../support/unified_log_stubs.cpp"
#undef unified_log_error
thread_local std::promise<void> *diagnostic_entered = nullptr;
thread_local std::shared_future<void> release_diagnostic;
extern "C" void unified_log_error(const char *func, const char *fmt, ...) {
    if (diagnostic_entered != nullptr && std::strstr(fmt, "Kernel failure:") != nullptr) {
        diagnostic_entered->set_value();
        release_diagnostic.wait();
    }
    va_list args;
    va_start(args, fmt);
    fprintf(stderr, "[ERROR] %s: ", func);
    vfprintf(stderr, fmt, args);
    fprintf(stderr, "\n");
    va_end(args);
}

// Replace only the hardware clock. The second read is inside the actual
// blocked wait, after its first fatal-channel poll. No timing sleeps.
thread_local std::promise<void> *wait_entered = nullptr;
thread_local std::shared_future<void> release_wait;
thread_local int clock_reads = 0;
uint64_t get_sys_cnt_aicpu() {
    if (wait_entered != nullptr && ++clock_reads == 2) {
        wait_entered->set_value();
        release_wait.wait();
    }
    return 0;
}

class SchedulerContextTestPeer {
public:
    static void stop(SchedulerContext &context) { context.completed_.store(true, std::memory_order_release); }
    static void bind_runtime(SchedulerContext &context, RuntimeContext &runtime) { context.rt_ = &runtime; }
    static const DeferredCompletionSlab &slab(SchedulerContext &context) {
        return context.deferred_slab_per_core_[0][0];
    }
    static void bind(SchedulerContext &context, SchedulerState &scheduler) { context.sched_ = &scheduler; }
    static void finish(
        SchedulerContext &context, ChipTaskSlotState &producer, int core, int block, const DeferredCompletionSlab &slab
    ) {
        context.deferred_slab_per_core_[core][0] = slab;
        context.payload_per_core_[core][0].local_context.block_idx = block;
        int completed = 0, released = 0;
        ChipTaskSlotState *release[1]{};
        context.complete_slot_task(
            producer, 0, SubtaskSlot::AIV0, core, core, nullptr, completed, release, released
#if SIMPLER_DFX
            ,
            0, 0
#endif
        );
        EXPECT_EQ(completed, 0);
        EXPECT_EQ(released, 0);
    }
};

namespace {

TEST(KernelError, PublicApiPreservesFirstError) {
    DeferredCompletionSlab slab{};
    auto context = AsyncCtx::make(TaskId::make(1, 264), &slab);
    ASSERT_TRUE(report_kernel_error(context, KernelErrorCode::INDEX_OUT_OF_RANGE));
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE);
    EXPECT_FALSE(report_kernel_error(context, KernelErrorCode::INVALID_OUTPUT));
    EXPECT_EQ(slab.count, 0u);
}

TEST(KernelError, DeferredErrorsPreserveTheFirstCodeAndDetail) {
    DeferredCompletionSlab slab{};
    auto ctx = AsyncCtx::make(TaskId::make(1, 264), &slab);
    ASSERT_TRUE(report_kernel_error(ctx, KernelErrorCode::INDEX_OUT_OF_RANGE, {130, 0, 128, 2}));
    const int32_t first = slab.error_code;
    pto2::detail::defer_error(ctx, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
    EXPECT_EQ(slab.error_code, first);
    EXPECT_EQ(slab.kernel_error_detail.value, 130);
    pto2::detail::defer_error(ctx, 0);
    EXPECT_EQ(slab.error_code, first);
}

TEST(KernelError, DeferredErrorNeedsAValidTokenSlotAndNonZeroCode) {
    DeferredCompletionSlab slab{};
    auto ctx = AsyncCtx::make(TaskId::make(1, 264), &slab);
    pto2::detail::defer_error(ctx, SIMPLER_ERROR_NONE);
    auto missing_slot = ctx;
    missing_slot.completion_error_code = nullptr;
    pto2::detail::defer_error(missing_slot, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
    auto invalid_token = ctx;
    invalid_token.task_token = TaskId::invalid();
    pto2::detail::defer_error(invalid_token, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_NONE);
    pto2::detail::defer_error(ctx, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
}

TEST(KernelError, MissingContextAndInvalidCodeDoNotWrite) {
    AsyncCtx missing{};
    EXPECT_FALSE(report_kernel_error(missing, KernelErrorCode::INVALID_OUTPUT));
    DeferredCompletionSlab slab{};
    auto context = AsyncCtx::make(TaskId::make(0, 1), &slab);
    EXPECT_FALSE(report_kernel_error(context, static_cast<KernelErrorCode>(0)));
    EXPECT_EQ(slab.error_code, 0);
}

TEST(KernelError, MissingArgumentIndexKeepsTheCodeAndFirstError) {
    DeferredCompletionSlab slab{};
    auto context = AsyncCtx::make(TaskId::make(0, 1), &slab);
    const KernelErrorDetail unknown{129280, 0, 129280, -1};
    AsyncCtx missing{};
    EXPECT_FALSE(report_kernel_error(missing, KernelErrorCode::INDEX_OUT_OF_RANGE, unknown));
    EXPECT_FALSE(report_kernel_error(context, static_cast<KernelErrorCode>(0), unknown));
    ASSERT_TRUE(report_kernel_error(context, KernelErrorCode::INDEX_OUT_OF_RANGE, unknown));
    EXPECT_FALSE(report_kernel_error(context, KernelErrorCode::INVALID_OUTPUT, {7, 0, 1, 0}));
    EXPECT_EQ(slab.error_code, SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE);
    EXPECT_EQ(slab.kernel_error_detail.value, 0);
}

TEST(KernelError, FailedBlockDoesNotCompleteOrReleaseConsumers) {
    auto context = std::make_unique<SchedulerContext>();
    auto scheduler = std::make_unique<SchedulerState>();
    auto header = std::make_unique<SharedMemoryHeader>();
    scheduler->sm_header = header.get();
    SchedulerContextTestPeer::bind(*context, *scheduler);
    TaskDescriptor task{};
    task.task_id = TaskId::make(1, 264);
    task.kernel_id[static_cast<int>(SubtaskSlot::AIV0)] = 219;
    TaskPayload payload{};
    ChipTaskSlotState producer{}, consumer{};
    producer.task = &task;
    producer.payload = &payload;
    producer.total_required_subtasks = 1;
    producer.task_state.store(CHIP_TASK_PENDING);
    consumer.fanin_count = 2;
    consumer.task_state.store(CHIP_TASK_PENDING);
    DepListEntry edge{&consumer, nullptr};
    producer.fanout_head = &edge;
    producer.fanout_count = 1;
    DeferredCompletionSlab slab{};
    auto kernel_context = AsyncCtx::make(task.task_id, &slab);
    ASSERT_TRUE(report_kernel_error(kernel_context, KernelErrorCode::INDEX_OUT_OF_RANGE));
    SchedulerContextTestPeer::finish(*context, producer, 0, 3, slab);
    EXPECT_TRUE(context->is_completed());
    EXPECT_EQ(header->sched_error_code.load(), SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE);
    EXPECT_EQ(header->orch_error_code.load(), SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE);
    EXPECT_EQ(producer.completed_subtasks.load(), 0);
    EXPECT_EQ(producer.task_state.load(), CHIP_TASK_PENDING);
    EXPECT_EQ(consumer.fanin_refcount.load(), 0);
    scheduler->on_task_complete(producer);
    EXPECT_EQ(consumer.fanin_refcount.load(), 1);
}

TEST(KernelError, LegacySlabPreservesCodeAndCapturesOnlyTaggedDetail) {
    for (const int code : {105, 106, 107}) {
        for (const bool tagged : {false, true}) {
            SCOPED_TRACE(code);
            auto context = std::make_unique<SchedulerContext>();
            auto scheduler = std::make_unique<SchedulerState>();
            auto header = std::make_unique<SharedMemoryHeader>();
            scheduler->sm_header = header.get();
            SchedulerContextTestPeer::bind(*context, *scheduler);
            TaskDescriptor task{};
            task.task_id = TaskId::make(1, 2);
            task.kernel_id[static_cast<int>(SubtaskSlot::AIV0)] = 9;
            TaskPayload payload{};
            ChipTaskSlotState producer{};
            producer.task = &task;
            producer.payload = &payload;
            DeferredCompletionSlab slab{};
            slab.error_code = tagged ? (code | kernel_validation::detail_bit) : code;
            slab.kernel_error_detail = {15, 3, 10, 1};
            SchedulerContextTestPeer::finish(*context, producer, 0, 4, slab);
            EXPECT_EQ(header->sched_error_code.load(), code);
            EXPECT_EQ(header->orch_error_code.load(), code);
            const auto &failure = header->kernel_failure;
            EXPECT_EQ(failure.code, code);
            EXPECT_EQ(failure.task, TaskId::to_uint64(task.task_id));
            EXPECT_EQ(failure.func, 9);
            EXPECT_EQ(failure.block, 4);
            EXPECT_EQ(failure.arg_index, tagged ? 1 : -1);
            EXPECT_EQ(failure.value, tagged ? 15 : 0);
            EXPECT_EQ(failure.lower, tagged ? 3 : 0);
            EXPECT_EQ(failure.upper, tagged ? 10 : 0);
        }
    }
}

TEST(KernelError, ConcurrentBlocksPreserveFirstCode) {
    auto context = std::make_unique<SchedulerContext>();
    auto scheduler = std::make_unique<SchedulerState>();
    auto header = std::make_unique<SharedMemoryHeader>();
    scheduler->sm_header = header.get();
    SchedulerContextTestPeer::bind(*context, *scheduler);
    TaskDescriptor task{};
    task.task_id = TaskId::make(0, 17);
    TaskPayload payload{};
    ChipTaskSlotState producer{};
    producer.task = &task;
    producer.payload = &payload;
    producer.total_required_subtasks = 8;
    std::vector<std::thread> threads;
    for (int i = 0; i < 8; ++i) {
        threads.emplace_back([&, i] {
            DeferredCompletionSlab slab{};
            auto ctx = AsyncCtx::make(task.task_id, &slab);
            ASSERT_TRUE(report_kernel_error(
                ctx, static_cast<KernelErrorCode>(SIMPLER_ERROR_KERNEL_INVALID_OUTPUT + i % 3),
                {129280 + i, 0, 129280, i}
            ));
            SchedulerContextTestPeer::finish(*context, producer, i, i, slab);
        });
    }
    for (auto &thread : threads)
        thread.join();
    EXPECT_TRUE(is_kernel_error(header->sched_error_code.load()));
    EXPECT_TRUE(is_kernel_error(header->orch_error_code.load()));
    const auto &failure = header->kernel_failure;
    ASSERT_GE(failure.block, 0);
    ASSERT_LT(failure.block, 8);
    EXPECT_EQ(failure.code, header->orch_error_code.load());
    EXPECT_EQ(failure.code, SIMPLER_ERROR_KERNEL_INVALID_OUTPUT + failure.block % 3);
    EXPECT_EQ(failure.arg_index, failure.block);
    EXPECT_EQ(failure.value, 129280 + failure.block);
    EXPECT_EQ(
        runtime_status_from_error_codes(header->orch_error_code.load(), header->sched_error_code.load()),
        -header->orch_error_code.load()
    );
    EXPECT_EQ(producer.completed_subtasks.load(), 0);
}
TEST(KernelError, CancelledMailboxProducerPreservesUnforwardedConditions) {
    auto context = std::make_unique<SchedulerContext>();
    auto scheduler = std::make_unique<SchedulerState>();
    auto mailbox = std::make_unique<AICoreCompletionMailbox>();
    auto runtime = std::make_unique<RuntimeContext>();
    runtime->aicore_mailbox = mailbox.get();
    SchedulerContextTestPeer::bind_runtime(*context, *runtime);
    SchedulerContextTestPeer::bind(*context, *scheduler);
    const auto token = TaskId::make(0, 19);
    for (uint32_t i = 0; i < AICORE_COMPLETION_MAILBOX_CAPACITY - 1; ++i) {
        ASSERT_TRUE(mailbox->try_push_condition(token, 1, 0, 1, COMPLETION_ENGINE_SDMA, COMPLETION_TYPE_COUNTER));
    }
    TaskDescriptor task{};
    task.task_id = token;
    TaskPayload payload{};
    ChipTaskSlotState producer{};
    producer.task = &task;
    producer.payload = &payload;
    producer.total_required_subtasks = 2;
    DeferredCompletionSlab slab{};
    slab.count = 2;
    slab.entries[0] = {100, 200, 3, COMPLETION_ENGINE_SDMA, COMPLETION_TYPE_COUNTER, 0};
    slab.entries[1] = {101, 201, 4, COMPLETION_ENGINE_SDMA, COMPLETION_TYPE_SDMA_EVENT_RECORD, 0};
    SchedulerContextTestPeer::stop(*context);
    SchedulerContextTestPeer::finish(*context, producer, 0, 0, slab);
    const auto &remaining = SchedulerContextTestPeer::slab(*context);
    ASSERT_EQ(remaining.count, 1u);
    EXPECT_EQ(remaining.entries[0].addr, 101u);
    EXPECT_EQ(remaining.entries[0].backend_cookie, 201u);
    EXPECT_EQ(remaining.entries[0].expected_value, 4u);
    EXPECT_EQ(remaining.entries[0].completion_type, COMPLETION_TYPE_SDMA_EVENT_RECORD);
    EXPECT_EQ(producer.completed_subtasks.load(), 0);
    AICoreCompletionMsgView msg{};
    for (uint32_t i = 0; i < AICORE_COMPLETION_MAILBOX_CAPACITY; ++i) {
        ASSERT_TRUE(mailbox->try_pop(msg));
    }
    EXPECT_EQ(msg.addr, 100u);
    EXPECT_FALSE(mailbox->try_pop(msg));
}
}  // namespace

TEST(KernelError, FailureWakesAlreadyWaitingOrchestrator) {
    DeviceArena sm_arena, runtime_arena;
    auto *sm = simpler::ut::make_shared_memory(sm_arena, CHIP_TASK_WINDOW_SIZE, CHIP_HEAP_SIZE);
    ASSERT_NE(sm, nullptr);
    auto rt = std::make_unique<RuntimeContext>();
    int32_t windows[CHIP_MAX_RING_DEPTH];
    std::fill_n(windows, CHIP_MAX_RING_DEPTH, CHIP_TASK_WINDOW_SIZE);
    auto orch_layout = OrchestratorState::reserve_layout(runtime_arena, windows);
    auto sched_layout = SchedulerState::reserve_layout(runtime_arena);
    ASSERT_NE(runtime_arena.commit(), nullptr);
    std::vector<char> heap(4096 * CHIP_MAX_RING_DEPTH);
    ASSERT_TRUE(rt->orchestrator.init_data_from_layout(
        orch_layout, runtime_arena, sm->sm_base, heap.data(), 4096, CHIP_TASK_WINDOW_SIZE
    ));
    ASSERT_TRUE(rt->scheduler.init_data_from_layout(sched_layout, runtime_arena, sm->sm_base));
    rt->scheduler.wire_arena_pointers(sched_layout, runtime_arena);
    rt->orchestrator.wire_arena_pointers(orch_layout, runtime_arena, &rt->scheduler);
    runtime_bind_execution(rt.get(), 1, 1);
    rt->orchestrator.begin_scope();
    uint32_t shape[] = {1};
    TensorCreateInfo info(shape, 1, DataType::INT32);
    CoreTaskArgs args;
    args.add_output(info);
    auto output = rt->orchestrator.submit_dummy_task(args);
    ASSERT_TRUE(output.task_id().is_valid());
    auto &slot = sm->header->rings[output.task_id().ring()].get_slot_state_by_task_id(output.task_id().local_id());
    slot.task_state.store(CHIP_TASK_PENDING);
    auto context = std::make_unique<SchedulerContext>();
    SchedulerContextTestPeer::bind(*context, rt->scheduler);
    std::promise<void> entered, resume;
    auto entered_event = entered.get_future();
    auto resume_event = resume.get_future().share();
    auto waiter = std::async(std::launch::async, [&] {
        wait_entered = &entered;
        release_wait = resume_event;
        uint32_t index[] = {0};
        return rt->ops->get_tensor_data(rt.get(), output.get_ref(0), 1, index, nullptr, 0);
    });
    ASSERT_EQ(entered_event.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    DeferredCompletionSlab slab{};
    auto ctx = AsyncCtx::make(output.task_id(), &slab);
    ASSERT_TRUE(report_kernel_error(ctx, KernelErrorCode::INDEX_OUT_OF_RANGE));
    SchedulerContextTestPeer::finish(*context, slot, 0, 0, slab);
    resume.set_value();
    ASSERT_EQ(waiter.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_EQ(waiter.get(), 0u);
    EXPECT_TRUE(rt->ops->is_fatal(rt.get()));
    rt->orchestrator.report_fatal(SIMPLER_ERROR_TENSOR_WAIT_TIMEOUT, "test", nullptr);
    EXPECT_EQ(sm->header->orch_error_code.load(), SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE);
    EXPECT_EQ(sm->header->sched_error_code.load(), SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE);
    EXPECT_EQ(slot.task_state.load(), CHIP_TASK_PENDING);
}

TEST(KernelError, FailureWakesAllocationBackpressure) {
    auto context = std::make_unique<SchedulerContext>();
    auto scheduler = std::make_unique<SchedulerState>();
    auto header = std::make_unique<SharedMemoryHeader>();
    scheduler->sm_header = header.get();
    SchedulerContextTestPeer::bind(*context, *scheduler);
    TaskDescriptor descriptors[2]{};
    TaskPayload payload{};
    ChipTaskSlotState producer{};
    descriptors[0].task_id = TaskId::make(0, 0);
    producer.task = &descriptors[0];
    producer.payload = &payload;
    std::atomic<int32_t> current{0}, alive{0};
    char heap[256]{};
    TaskAllocator allocator;
    ChipTaskSlotState slots[2]{};
    allocator.init(descriptors, 2, &current, &alive, heap, sizeof(heap), &header->orch_error_code, slots, 1);
    std::promise<void> entered, resume;
    auto entered_event = entered.get_future();
    auto resume_event = resume.get_future().share();
    auto waiter = std::async(std::launch::async, [&] {
        wait_entered = &entered;
        release_wait = resume_event;
        return allocator.alloc(0).failed();
    });
    ASSERT_EQ(entered_event.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    DeferredCompletionSlab slab{};
    auto ctx = AsyncCtx::make(descriptors[0].task_id, &slab);
    ASSERT_TRUE(report_kernel_error(ctx, KernelErrorCode::INDEX_OUT_OF_RANGE));
    SchedulerContextTestPeer::finish(*context, producer, 0, 0, slab);
    resume.set_value();
    ASSERT_EQ(waiter.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_TRUE(waiter.get());
    EXPECT_EQ(header->orch_error_code.load(), SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE);
}

TEST(KernelError, OrchestrationStopObservesSharedFailure) {
    auto rt = std::make_unique<RuntimeContext>();
    auto header = std::make_unique<SharedMemoryHeader>();
    rt->orchestrator.sm_header = header.get();
    runtime_bind_execution(rt.get(), 1, 1);
    EXPECT_FALSE(rt->ops->is_fatal(rt.get()));
    header->orch_error_code.store(SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE, std::memory_order_release);
    EXPECT_TRUE(rt->ops->is_fatal(rt.get()));
    EXPECT_TRUE(rt->orchestrator.fatal);
}

TEST(KernelError, LaterPoolFailuresPreserveValidationCode) {
    std::atomic<int32_t> error{SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE};
    FaninPool fanin{};
    fanin.error_code_ptr = &error;
    EXPECT_EQ(fanin.alloc(), nullptr);
    EXPECT_EQ(error.load(), SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE);
    DepListPool fanout{};
    fanout.error_code_ptr = &error;
    EXPECT_EQ(fanout.alloc(), nullptr);
    EXPECT_EQ(error.load(), SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE);
}

TEST(KernelError, TimeoutBetweenPrimaryPublicationAndDiagnosticsKeepsKernelCode) {
    auto context = std::make_unique<SchedulerContext>();
    auto scheduler = std::make_unique<SchedulerState>();
    auto header = std::make_unique<SharedMemoryHeader>();
    scheduler->sm_header = header.get();
    SchedulerContextTestPeer::bind(*context, *scheduler);
    OrchestratorState orch{};
    orch.sm_header = header.get();
    TaskDescriptor task{};
    task.task_id = TaskId::make(0, 1);
    TaskPayload payload{};
    ChipTaskSlotState producer{};
    producer.task = &task;
    producer.payload = &payload;
    DeferredCompletionSlab slab{};
    auto ctx = AsyncCtx::make(task.task_id, &slab);
    ASSERT_TRUE(report_kernel_error(ctx, KernelErrorCode::INDEX_OUT_OF_RANGE));
    std::promise<void> entered, resume;
    auto entered_event = entered.get_future();
    auto resume_event = resume.get_future().share();
    auto completion = std::async(std::launch::async, [&] {
        diagnostic_entered = &entered;
        release_diagnostic = resume_event;
        SchedulerContextTestPeer::finish(*context, producer, 0, 0, slab);
    });
    ASSERT_EQ(entered_event.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    // Run the real timeout publication while completion is paused at its log.
    orch.report_fatal(SIMPLER_ERROR_TENSOR_WAIT_TIMEOUT, "test", nullptr);
    resume.set_value();
    completion.get();
    EXPECT_EQ(header->orch_error_code.load(), SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE);
    EXPECT_EQ(
        runtime_status_from_error_codes(header->orch_error_code.load(), header->sched_error_code.load()),
        -SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE
    );
}

TEST(KernelError, AsyncFinAndApplicationReportWithSameCodePreserveFirstSource) {
    for (const int code : {101, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID}) {
        for (const bool application_first : {false, true}) {
            SCOPED_TRACE(code);
            SCOPED_TRACE(application_first);
            auto context = std::make_unique<SchedulerContext>();
            auto runtime = std::make_unique<RuntimeContext>();
            SharedMemoryHeader header{};
            runtime->orchestrator.sm_header = &header;
            runtime->scheduler.sm_header = &header;
            SchedulerContextTestPeer::bind(*context, runtime->scheduler);
            TaskDescriptor task{};
            task.task_id = TaskId::make(0, 1);
            TaskPayload payload{};
            ChipTaskSlotState producer{};
            producer.task = &task;
            producer.payload = &payload;
            DeferredCompletionSlab slab{};
            slab.error_code = code;
            if (application_first) rt_report_fatal(runtime.get(), code, __func__, "application");
            SchedulerContextTestPeer::finish(*context, producer, 0, 0, slab);
            if (!application_first) rt_report_fatal(runtime.get(), code, __func__, "application");
            EXPECT_EQ(header.sched_error_code.load(), code);
            EXPECT_EQ(header.orch_error_code.load(), code);
            EXPECT_EQ(header.is_application_error(code), application_first);
        }
    }
}

TEST(KernelError, EarlierOrchestrationFailureRemainsPrimary) {
    auto context = std::make_unique<SchedulerContext>();
    auto scheduler = std::make_unique<SchedulerState>();
    auto header = std::make_unique<SharedMemoryHeader>();
    scheduler->sm_header = header.get();
    SchedulerContextTestPeer::bind(*context, *scheduler);
    OrchestratorState orch{};
    orch.sm_header = header.get();
    orch.report_fatal(SIMPLER_ERROR_TENSOR_WAIT_TIMEOUT, "test", nullptr);
    TaskDescriptor task{};
    task.task_id = TaskId::make(0, 1);
    TaskPayload payload{};
    ChipTaskSlotState producer{};
    producer.task = &task;
    producer.payload = &payload;
    DeferredCompletionSlab slab{};
    auto ctx = AsyncCtx::make(task.task_id, &slab);
    ASSERT_TRUE(report_kernel_error(ctx, KernelErrorCode::INDEX_OUT_OF_RANGE));
    SchedulerContextTestPeer::finish(*context, producer, 0, 0, slab);
    EXPECT_EQ(header->sched_error_code.load(), SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE);
    EXPECT_EQ(header->orch_error_code.load(), SIMPLER_ERROR_TENSOR_WAIT_TIMEOUT);
    EXPECT_EQ(
        runtime_status_from_error_codes(header->orch_error_code.load(), header->sched_error_code.load()),
        -SIMPLER_ERROR_TENSOR_WAIT_TIMEOUT
    );
}

TEST(KernelError, ExistingSchedulerFailureRemainsPrimary) {
    auto context = std::make_unique<SchedulerContext>();
    auto scheduler = std::make_unique<SchedulerState>();
    auto header = std::make_unique<SharedMemoryHeader>();
    scheduler->sm_header = header.get();
    header->sched_error_code.store(SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    SchedulerContextTestPeer::bind(*context, *scheduler);
    TaskDescriptor task{};
    task.task_id = TaskId::make(0, 1);
    TaskPayload payload{};
    ChipTaskSlotState producer{};
    producer.task = &task;
    producer.payload = &payload;
    DeferredCompletionSlab slab{};
    auto ctx = AsyncCtx::make(task.task_id, &slab);
    ASSERT_TRUE(report_kernel_error(ctx, KernelErrorCode::INDEX_OUT_OF_RANGE));
    SchedulerContextTestPeer::finish(*context, producer, 0, 0, slab);
    EXPECT_EQ(header->sched_error_code.load(), SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(
        runtime_status_from_error_codes(header->orch_error_code.load(), header->sched_error_code.load()),
        -SIMPLER_ERROR_SCHEDULER_TIMEOUT
    );
}
