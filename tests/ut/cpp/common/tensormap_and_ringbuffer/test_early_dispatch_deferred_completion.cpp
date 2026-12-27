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

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "aicpu/aicpu_device_config.h"
#include "aicpu/device_phase_aicpu.h"
#include "callable.h"
#include "orchestrator.h"
#include "runtime.h"
#include "runtime_core.h"
#include "common/runtime_phase.h"
#include "scheduler/scheduler_context.h"

class MixAdmissionTestPeer {
public:
    static void bind(
        SchedulerContext &context, SchedulerState &scheduler, RuntimeContext &runtime, AICoreCompletionMailbox &mailbox,
        uint64_t *callables, uint32_t *conditions, uint64_t *registers, int clusters
    ) {
        runtime.aicore_mailbox = &mailbox;
        context.rt_ = &runtime;
        context.sched_ = &scheduler;
        scheduler.core_publications = &context.core_publications_;
        context.active_sched_threads_ = 1;
        context.aicpu_thread_num_ = 1;
        context.cores_total_num_ = clusters * 3;
        context.aic_count_ = clusters;
        context.aiv_count_ = clusters * 2;
        context.func_id_to_addr_ = callables;
        context.func_id_to_addr_count_ = 1;
        auto &tracker = context.core_trackers_[0];
        for (int cluster = 0; cluster < clusters; ++cluster)
            tracker.set_cluster(cluster, cluster * 3, cluster * 3 + 1, cluster * 3 + 2);
        tracker.init(clusters);
        for (int core = 0; core < 6; ++core) {
            auto &state = context.core_exec_states_[core];
            state = {};
            state.reg_addr = reinterpret_cast<uint64_t>(registers + core * (0x6000 / sizeof(uint64_t)));
            state.cond_ptr = conditions + core;
            state.running_reg_task_id = AICPU_TASK_INVALID;
            state.pending_reg_task_id = AICPU_TASK_INVALID;
            for (auto &slab : context.deferred_slab_per_core_[core]) {
                slab.count = 0;
                slab.error_code = SIMPLER_ERROR_NONE;
            }
        }
        mailbox.head.store(0, std::memory_order_relaxed);
        mailbox.tail.store(0, std::memory_order_relaxed);
        for (auto &entry : mailbox.entries)
            entry.seq.store(0, std::memory_order_relaxed);
    }

    static int dispatch(SchedulerContext &context, int owner = 0) {
        if (context.drain_state_.sync_start_pending.load(std::memory_order_acquire) != 0) {
            context.handle_drain_mode(owner);
            return 0;
        }
        bool progress = false, pushed = false;
        auto &tracker = context.core_trackers_[owner];
        context.dispatch_ready_tasks(owner, tracker, false, progress, pushed);
        return context.try_early_dispatch(owner, tracker, false, progress, pushed);
    }

    static int poll(SchedulerContext &context, int owner = 0) {
        int completed = 0, thread_completed = 0, release_count = 0;
        bool progress = false;
        ChipTaskSlotState *releases[256]{};
        context.check_running_cores_for_completion(
            owner, nullptr, completed, thread_completed, progress, releases, release_count
        );
        release(context, releases, release_count);
        return completed;
    }

    static AsyncPollResult poll_async(SchedulerContext &context) {
        ChipTaskSlotState *releases[256]{};
        int release_count = 0;
        const auto result = context.sched_->async_wait_list.poll_and_complete<false>(
            context.rt_->aicore_mailbox, context.sched_, releases, release_count, 256
#if SIMPLER_SCHED_PROFILING
            ,
            0
#endif
        );
        release(context, releases, release_count);
        return result;
    }

    static CoreExecState &core(SchedulerContext &context, int core) { return context.core_exec_states_[core]; }

    static void split_clusters(SchedulerContext &context) {
        context.aicpu_thread_num_ = 3;
        context.sched_thread_num_ = 2;
        for (int cluster = 0; cluster < 2; ++cluster) {
            context.aic_worker_ids_[cluster] = 3 * cluster;
            context.aiv_worker_ids_[2 * cluster] = 3 * cluster + 1;
            context.aiv_worker_ids_[2 * cluster + 1] = 3 * cluster + 2;
        }
        ASSERT_TRUE(context.assign_cores_to_threads());
    }

    static void publish_completed(SchedulerContext &context, int count) {
        context.completed_tasks_.fetch_add(count, std::memory_order_relaxed);
    }

    static int32_t poll_task_count(SchedulerContext &context, SharedMemoryHeader *header, int owner = 0) {
        int32_t count = 0;
        EXPECT_EQ(context.handle_orchestrator_exit(owner, header, nullptr, count), LoopAction::NONE);
        return count;
    }

    static bool should_latch_timeout(SchedulerContext &context, int32_t count, int owner = 0) {
        return context.should_latch_timeout(owner, count);
    }

    static auto classification(SchedulerContext &context) { return context.classify_stall_reason(0); }

    static std::string stall_dump(SchedulerContext &context) {
        testing::internal::CaptureStderr();
        context.classify_stall_reason(0, 42, 0);
        return testing::internal::GetCapturedStderr();
    }

    static void timeout(
        SchedulerContext &context, SharedMemoryHeader &header, int32_t thread_idx = 0,
        int32_t expected_status = -SIMPLER_ERROR_SCHEDULER_TIMEOUT
    ) {
        testing::internal::CaptureStderr();
        EXPECT_EQ(context.handle_timeout_exit(thread_idx, &header, nullptr, 42, 0), expected_status);
        (void)testing::internal::GetCapturedStderr();
    }

    static uint64_t running_gate(SchedulerContext &context, int core) {
        const auto token = context.core_exec_states_[core].running_reg_task_id;
        return token == AICPU_TASK_INVALID ? 0 : context.payload_per_core_[core][token & 1].src_payload;
    }

    static void register_counter(SchedulerContext &context, int core, volatile uint32_t *counter, int count = 1) {
        const int token = context.core_exec_states_[core].running_reg_task_id;
        ASSERT_NE(token, AICPU_TASK_INVALID);
        auto &slab = context.deferred_slab_per_core_[core][token & 1];
        for (int i = 0; i < count; ++i) {
            slab.entries[i].addr = reinterpret_cast<uint64_t>(counter);
            slab.entries[i].backend_cookie = 0;
            slab.entries[i].expected_value = 1;
            slab.entries[i].engine = COMPLETION_ENGINE_CCU;
            slab.entries[i].completion_type = COMPLETION_TYPE_COUNTER;
        }
        slab.count = count;
    }

    static void fail_slab(SchedulerContext &context, int core, int code) {
        const int token = context.core_exec_states_[core].running_reg_task_id;
        ASSERT_NE(token, AICPU_TASK_INVALID);
        context.deferred_slab_per_core_[core][token & 1].error_code = code;
    }

    static int free_aiv_slots(SchedulerContext &context) {
        const auto &tracker = context.core_trackers_[0];
        return tracker.get_dispatchable_cores(ResourceShape::AIV, CoreTracker::DispatchPhase::IDLE).count() +
               tracker.get_dispatchable_cores(ResourceShape::AIV, CoreTracker::DispatchPhase::PENDING).count();
    }

    static int drain_pending(SchedulerContext &context) {
        return context.drain_state_.sync_start_pending.load(std::memory_order_acquire);
    }

    static ChipTaskSlotState *drain_task(SchedulerContext &context) {
        return context.drain_state_.pending_task.load(std::memory_order_acquire);
    }

private:
    static void release(SchedulerContext &context, ChipTaskSlotState **releases, int count) {
        for (int i = 0; i < count; ++i) {
#if SIMPLER_SCHED_PROFILING
            (void)context.sched_->on_task_release(*releases[i], 0);
#else
            context.sched_->on_task_release(*releases[i]);
#endif
        }
    }
};

namespace {

enum class KernelKind { Aic, Aiv, Mix };
enum class ProgressPath { UnsafeEarly, GlobalProducerHintDisabled, LocalDummyGuard };

MixedKernels kernels(KernelKind kind) {
    MixedKernels result;
    if (kind != KernelKind::Aiv) result.aic_kernel_id = 0;
    if (kind != KernelKind::Aic) result.aiv0_kernel_id = 0;
    if (kind == KernelKind::Mix) result.aiv1_kernel_id = 0;
    return result;
}

// ACK/FIN, kernel-side registration and notifications are controlled by the CPU test.
class EarlyDispatchDeferredCompletion : public testing::Test {
protected:
    static constexpr int kWindow = 16;
    static constexpr uint64_t kHeapBytes = 4096;
    DeviceArena shared_arena;
    DeviceArena runtime_arena;
    SharedMemoryHandle shared{};
    std::unique_ptr<OrchestratorState> orch = std::make_unique<OrchestratorState>();
    std::unique_ptr<SchedulerState> scheduler = std::make_unique<SchedulerState>();
    std::unique_ptr<SchedulerContext> context = std::make_unique<SchedulerContext>();
    std::unique_ptr<RuntimeContext> runtime = std::make_unique<RuntimeContext>();
    std::unique_ptr<AICoreCompletionMailbox> mailbox = std::make_unique<AICoreCompletionMailbox>();
    std::vector<char> heap = std::vector<char>(kHeapBytes * CHIP_MAX_RING_DEPTH);
    std::vector<uint8_t> callable = make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, nullptr, 0);
    uint64_t callables[1]{};
    std::array<uint32_t, 6> conditions{};
    std::vector<uint64_t> registers = std::vector<uint64_t>(6 * (0x6000 / sizeof(uint64_t)));
    int core_count = 3;

    void SetUp() override {
        const auto shared_bytes = SharedMemoryHandle::calculate_size(kWindow);
        const auto shared_offset = shared_arena.reserve(shared_bytes, CHIP_ALIGN_SIZE);
        ASSERT_NE(shared_arena.commit(), nullptr);
        void *base = shared_arena.region_ptr(shared_offset);
        std::memset(base, 0, static_cast<size_t>(shared_bytes));
        ASSERT_TRUE(shared.init(base, shared_bytes, kWindow, kHeapBytes));
        int32_t windows[CHIP_MAX_RING_DEPTH];
        for (auto &window : windows)
            window = kWindow;
        const auto orch_layout = OrchestratorState::reserve_layout(runtime_arena, windows, 128);
        const auto sched_layout = SchedulerState::reserve_layout(runtime_arena, 128);
        ASSERT_NE(runtime_arena.commit(), nullptr);
        ASSERT_TRUE(
            orch->init_data_from_layout(orch_layout, runtime_arena, shared.sm_base, heap.data(), kHeapBytes, kWindow)
        );
        ASSERT_TRUE(scheduler->init_data_from_layout(sched_layout, runtime_arena, shared.sm_base));
        scheduler->wire_arena_pointers(sched_layout, runtime_arena);
        orch->wire_arena_pointers(orch_layout, runtime_arena, scheduler.get());
        reinterpret_cast<CoreCallable *>(callable.data())->set_resolved_addr(1);
        callables[0] = reinterpret_cast<uint64_t>(callable.data());
        configure_clusters(1);
        orch->begin_scope();
    }

    void configure_clusters(int clusters) {
        core_count = clusters * 3;
        orch->total_cluster_count = clusters;
        orch->total_aiv_count = clusters * 2;
        MixAdmissionTestPeer::bind(
            *context, *scheduler, *runtime, *mailbox, callables, conditions.data(), registers.data(), clusters
        );
    }

    TaskId submit(
        KernelKind kind, int16_t blocks = 1, bool early = false, const TaskId *dependencies = nullptr,
        int dependency_count = 1
    ) {
        CoreTaskArgs args;
        args.launch_spec.set_block_num(blocks);
        args.set_allow_early_resolve(early);
        const std::vector<DepFlags> flags(dependency_count, DEP_WAIT);
        if (dependencies != nullptr) args.set_dependencies_with_kinds(dependencies, flags.data(), dependency_count);
        const auto result = orch->submit_task(kernels(kind), args);
        EXPECT_FALSE(orch->fatal);
        EXPECT_TRUE(result.task_id().is_valid());
        return result.task_id();
    }

    TaskId submit_guard(TaskId producer) {
        CoreTaskArgs args;
        args.set_allow_early_resolve(false);
        const DepFlags flags = DEP_WAIT;
        args.set_dependencies_with_kinds(&producer, &flags, 1);
        const auto result = orch->submit_dummy_task(args);
        EXPECT_FALSE(orch->fatal);
        EXPECT_TRUE(result.task_id().is_valid());
        return result.task_id();
    }

    template <typename Entry>
    int complete_dummy_batch(int (ChipReadyQueue::*pop_batch)(Entry *, int)) {
        Entry batch[8]{};
        ChipTaskSlotState *slots[8]{};
        const int count = (scheduler->dummy_ready_queue.*pop_batch)(batch, 8);
        for (int i = 0; i < count; ++i) {
            if constexpr (std::is_pointer_v<Entry>) {
                slots[i] = batch[i];
            } else {
                slots[i] = batch[i].ptr();
            }
        }
        for (int i = 0; i < count; ++i) {
#if SIMPLER_SCHED_PROFILING
            (void)scheduler->on_task_complete(*slots[i], 0);
#else
            (void)scheduler->on_task_complete(*slots[i]);
#endif
        }
        for (int i = 0; i < count; ++i) {
#if SIMPLER_SCHED_PROFILING
            (void)scheduler->on_task_release(*slots[i], 0);
#else
            scheduler->on_task_release(*slots[i]);
#endif
        }
        return count;
    }

    int complete_dummies() { return complete_dummy_batch(&ChipReadyQueue::pop_batch); }

    ChipTaskSlotState *slot(TaskId id) {
        return &shared.header->rings[id.ring()].get_slot_state_by_task_id(id.local_id());
    }

    CoreExecState &core(int id) { return MixAdmissionTestPeer::core(*context, id); }

    void dispatch() { MixAdmissionTestPeer::dispatch(*context); }

    int poll() { return MixAdmissionTestPeer::poll(*context); }

    int poll_async() {
        const auto result = MixAdmissionTestPeer::poll_async(*context);
        EXPECT_EQ(result.error_code, SIMPLER_ERROR_NONE);
        return result.completed;
    }

    void ack(int core_id) {
        ASSERT_NE(core(core_id).running_reg_task_id, AICPU_TASK_INVALID);
        conditions[core_id] = MAKE_ACK_VALUE(core(core_id).running_reg_task_id);
        EXPECT_EQ(poll(), 0);
    }

    void finish(TaskId task) {
        int occupied = 0;
        for (int id = 0; id < core_count; ++id) {
            if (core(id).running_slot_state != slot(task)) continue;
            ASSERT_NE(core(id).running_reg_task_id, AICPU_TASK_INVALID);
            ASSERT_EQ(core(id).pending_slot_state, nullptr);
            conditions[id] = MAKE_ACK_VALUE(core(id).running_reg_task_id);
            ++occupied;
        }
        ASSERT_GT(occupied, 0);
        ASSERT_EQ(poll(), 0);
        for (int id = 0; id < core_count; ++id) {
            if (core(id).running_slot_state == slot(task))
                conditions[id] = MAKE_FIN_VALUE(core(id).running_reg_task_id);
        }
        ASSERT_EQ(poll(), 1);
        EXPECT_GE(slot(task)->task_state.load(), CHIP_TASK_COMPLETED);
    }

    void expect_no_occupancy(TaskId task, EarlyDispatchState early_state = EARLY_DISPATCH_NONE) {
        auto *state = slot(task);
        for (int id = 0; id < core_count; ++id) {
            EXPECT_NE(core(id).running_slot_state, state);
            EXPECT_NE(core(id).pending_slot_state, state);
        }
        EXPECT_EQ(state->next_block_idx.load(), 0);
        EXPECT_EQ(state->payload->published_block_count.load(), 0);
        EXPECT_EQ(state->payload->early_dispatch_state.load(), early_state);
        EXPECT_EQ(state->payload->early_sync_drain_state.load(), EARLY_SYNC_DRAIN_NONE);
        for (auto &mask : state->payload->staged_core_mask)
            EXPECT_EQ(mask.load(), 0U);
        EXPECT_EQ(scheduler->early_sync_start_queue.size(), 0U);
        EXPECT_EQ(MixAdmissionTestPeer::drain_pending(*context), 0);
        EXPECT_EQ(MixAdmissionTestPeer::drain_task(*context), nullptr);
    }

    int32_t dispatch_with_device_timing() {
        Runtime launch;
        context->on_orchestration_done(&launch, runtime.get(), 1, 1);

        DevicePhaseBufferStorage<1> buffer{};
        reset_device_phase_buffer(&buffer, 1);
        set_platform_phase_base(reinterpret_cast<uint64_t>(&buffer));
        const int32_t result = context->resolve_and_dispatch(&launch, 0);
        set_platform_phase_base(0);

        const auto &window = buffer.phases[static_cast<int>(device_phase::Sched)];
        EXPECT_NE(window.start_cycle, kPhaseUnset);
        EXPECT_GT(window.end_cycle, window.start_cycle);
        return result;
    }
};

TEST_F(EarlyDispatchDeferredCompletion, DeviceTimingRecordsDispatchWithoutChipSwimlane) {
    ASSERT_TRUE(orch->submit_dummy_task(CoreTaskArgs{}).task_id().is_valid());
    EXPECT_EQ(dispatch_with_device_timing(), 1);
}

TEST_F(EarlyDispatchDeferredCompletion, DeviceTimingRecordsDispatchTimeoutWithoutChipSwimlane) {
    submit(KernelKind::Aic);  // The simulated core never acknowledges the launch.
    const int previous_timeout = get_scheduler_timeout_ms();
    set_scheduler_timeout_ms(1);
    EXPECT_EQ(dispatch_with_device_timing(), -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    set_scheduler_timeout_ms(previous_timeout);
}

TEST_F(EarlyDispatchDeferredCompletion, ReusedRingDoesNotPublishThePreviousRunsTaskCount) {
    Runtime launch;
    launch.set_worker_count(core_count);
    launch.set_gm_sm_ptr(shared.sm_base);
    // The leader handshakes before the orchestrator resets the retired ring.
    auto &fc = shared.header->rings[0].fc;
    fc.current_task_index.store(7);
    fc.last_task_alive.store(7);
    ASSERT_EQ(context->pre_handshake_init(&launch, 2, 1, 0), 0);
    fc.init();

    const int32_t before = MixAdmissionTestPeer::poll_task_count(*context, shared.header);
    EXPECT_EQ(before, 0);
    EXPECT_EQ(MixAdmissionTestPeer::classification(*context).total, 0);
    EXPECT_FALSE(MixAdmissionTestPeer::should_latch_timeout(*context, before));

    // Publication can fall between the exit check and the timeout check.
    // The next iteration gets the first chance to dispatch this task.
    submit(KernelKind::Aic);
    EXPECT_EQ(MixAdmissionTestPeer::classification(*context).total, 1);
    context->on_orchestration_done(&launch, runtime.get(), 1, 1);
    EXPECT_FALSE(MixAdmissionTestPeer::should_latch_timeout(*context, before));
    const int32_t after = MixAdmissionTestPeer::poll_task_count(*context, shared.header);
    EXPECT_EQ(after, 1);
    EXPECT_TRUE(MixAdmissionTestPeer::should_latch_timeout(*context, after));
}

TEST(IdleDeadlines, WorkResumingBeforeConfirmationCancelsTheStall) {
    IdleDeadlines deadlines;
    EXPECT_EQ(deadlines.observe(0, 2), IdleDecision::Poll);
    // Owner 0 finds new work. Owner 1 expires before owner 0 finishes its turn.
    EXPECT_EQ(deadlines.observe(1, 2), IdleDecision::Confirm);
    deadlines.withdraw(0);
    EXPECT_EQ(deadlines.observe(1, 2), IdleDecision::Poll);

    // Only a fresh confirmation from both owners can time out a WAIT-only stall.
    EXPECT_EQ(deadlines.observe(0, 2), IdleDecision::Confirm);
    EXPECT_EQ(deadlines.observe(1, 2), IdleDecision::Timeout);
    deadlines.reset();
    EXPECT_EQ(deadlines.observe(1, 2), IdleDecision::Poll);
}

class EarlySyncStartLocalOwner : public EarlyDispatchDeferredCompletion,
                                 public testing::WithParamInterface<KernelKind> {};

TEST_P(EarlySyncStartLocalOwner, StagesAllBlocksLocallyBeforeProducerCompletion) {
    configure_clusters(2);
    constexpr int aivs[] = {1, 2, 4, 5};
    const bool pending = GetParam() == KernelKind::Aiv;
    const TaskId producer = submit(GetParam(), pending ? 4 : 1, true);
    dispatch();
    if (pending) {
        for (int id : aivs)
            ack(id);
    } else {
        ack(0);
    }

    CoreTaskArgs args;
    args.launch_spec.set_block_num(4);
    args.launch_spec.set_require_sync_start(true);
    args.set_dependencies(&producer, 1);
    const TaskId consumer = orch->submit_task(kernels(KernelKind::Aiv), args).task_id();
    ASSERT_TRUE(consumer.is_valid());
    auto *cohort = slot(consumer);

    // Two schedulers can each finish a dummy batch before either reaches early dispatch.
    const TaskId first = orch->submit_dummy_task(CoreTaskArgs{}).task_id();
    const TaskId second = submit_guard(first);
    ASSERT_EQ(complete_dummies(), 1);
    ASSERT_EQ(complete_dummies(), 1);
    ASSERT_GE(slot(second)->task_state.load(), CHIP_TASK_COMPLETED);
    ASSERT_EQ(cohort->next_block_idx.load(), 0);

    ASSERT_EQ(MixAdmissionTestPeer::dispatch(*context), 4);
    ASSERT_EQ(MixAdmissionTestPeer::drain_pending(*context), 0);

    ASSERT_EQ(cohort->payload->early_dispatch_state.load(), EARLY_DISPATCH_STAGING);
    ASSERT_EQ(cohort->payload->early_dispatch_launch_state.load(), EARLY_DISPATCH_LAUNCH_NONE);
    for (int id : aivs) {
        ASSERT_EQ(pending ? core(id).pending_slot_state : core(id).running_slot_state, cohort);
    }

    if (pending) {
        for (int id : aivs)
            conditions[id] = MAKE_FIN_VALUE(core(id).running_reg_task_id);
        ASSERT_EQ(poll(), 1);
    } else {
        finish(producer);
    }
    ASSERT_EQ(cohort->payload->early_dispatch_launch_state.load(), EARLY_DISPATCH_LAUNCH_COMPLETE);
    for (int id : aivs)
        ASSERT_EQ(core(id).running_slot_state, cohort);
    finish(consumer);
    orch->end_scope();
}

INSTANTIATE_TEST_SUITE_P(LocalSlots, EarlySyncStartLocalOwner, testing::Values(KernelKind::Aic, KernelKind::Aiv));

TEST_F(EarlyDispatchDeferredCompletion, ReadyWorkPrefersAnIdlePeerBeforeLocalPending) {
    using Peer = MixAdmissionTestPeer;
    configure_clusters(2);
    Peer::split_clusters(*context);
    const TaskId first = submit(KernelKind::Aic);
    dispatch();
    ASSERT_EQ(core(0).running_slot_state, slot(first));
    ack(0);

    // A local pending slot is available, but the peer still owns an idle AIC.
    const TaskId second = submit(KernelKind::Aic);
    dispatch();
    ASSERT_EQ(core(0).pending_slot_state, nullptr);
    Peer::dispatch(*context, 1);
    ASSERT_EQ(core(3).running_slot_state, slot(second));

    // The peer releases its AIC. Its next idle publication must take effect.
    conditions[3] = MAKE_FIN_VALUE(core(3).running_reg_task_id);
    ASSERT_EQ(Peer::poll(*context, 1), 1);
    const TaskId third = submit(KernelKind::Aic);
    dispatch();
    ASSERT_EQ(core(0).pending_slot_state, nullptr);
    Peer::dispatch(*context, 1);
    ASSERT_EQ(core(3).running_slot_state, slot(third));

    // Once both AICs are busy, local pending admission must resume.
    const TaskId fourth = submit(KernelKind::Aic);
    dispatch();
    EXPECT_EQ(core(0).pending_slot_state, slot(fourth));
}

TEST_F(EarlyDispatchDeferredCompletion, IdlePeerCannotTimeOutAnUnpublishedCompletion) {
    using Peer = MixAdmissionTestPeer;
    configure_clusters(2);
    Peer::split_clusters(*context);
    const TaskId task = submit(KernelKind::Aic);
    dispatch();
    ASSERT_EQ(core(0).running_slot_state, slot(task));
    ack(0);
    Runtime launch;
    context->on_orchestration_done(&launch, runtime.get(), 2, 1);
    const auto total = Peer::poll_task_count(*context, shared.header, 1);
    ASSERT_EQ(total, 1);
    EXPECT_FALSE(Peer::should_latch_timeout(*context, total, 1));

    // The owner has observed FIN and released its core. The dispatch loop
    // has not yet added this poll's completions to the shared count.
    conditions[0] = MAKE_FIN_VALUE(core(0).running_reg_task_id);
    const int completed = poll();
    ASSERT_EQ(completed, 1);
    ASSERT_EQ(core(0).running_slot_state, nullptr);
    EXPECT_FALSE(Peer::should_latch_timeout(*context, total, 1));
    Peer::publish_completed(*context, completed);
    EXPECT_FALSE(Peer::should_latch_timeout(*context, total, 0));
}

TEST_F(EarlyDispatchDeferredCompletion, RejectedFlushDoesNotCreditBlocksOrTriggerFollowupDispatch) {
    const TaskId producer = submit(KernelKind::Aic, 1, true);
    const TaskId consumer = submit(KernelKind::Aiv, 1, false, &producer);
    const TaskId independent = submit(KernelKind::Aiv);
    const int32_t core_id = 0;
    scheduler->core_publications->close(&core_id, 1);
    dispatch();
    // The AIC range was claimed and prepared before its final publication check.
    ASSERT_EQ(slot(producer)->next_block_idx.load(), 1);
    ASSERT_TRUE(slot(producer)->task_attrs.allow_early_resolve());
    EXPECT_EQ(slot(producer)->payload->published_block_count.load(), 0);
    EXPECT_FALSE(slot(producer)->has_dispatch_propagated());
    EXPECT_EQ(read_reg(core(0).reg_addr, RegId::DATA_MAIN_BASE), 0U);
    expect_no_occupancy(consumer);
    expect_no_occupancy(independent);
}

TEST_F(EarlyDispatchDeferredCompletion, FinFailureStopsBeforeIndependentReadyTaskIsDispatched) {
    const TaskId running = submit(KernelKind::Aic);
    dispatch();
    ASSERT_EQ(core(0).running_slot_state, slot(running));
    ack(0);
    const TaskId ready = submit(KernelKind::Aiv);
    MixAdmissionTestPeer::fail_slab(*context, 0, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    conditions[0] = MAKE_FIN_VALUE(core(0).running_reg_task_id);
    auto device_runtime = std::make_unique<Runtime>();
    context->resolve_and_dispatch(device_runtime.get(), 0);
    EXPECT_EQ(shared.header->sched_error_code.load(), SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(shared.header->sched_error_thread.load(), 0);
    EXPECT_EQ(shared.header->sched_error_bitmap.load(), 1U);
    EXPECT_TRUE(context->is_completed());
    EXPECT_LT(slot(running)->task_state.load(), CHIP_TASK_COMPLETED);
    expect_no_occupancy(ready);
}

TEST_F(EarlyDispatchDeferredCompletion, MailboxFailureStopsDispatchAndPreservesFirstReporter) {
    const TaskId running = submit(KernelKind::Aic);
    dispatch();
    const TaskId ready = submit(KernelKind::Aiv);
    ASSERT_TRUE(latch_scheduler_error(shared.header, 2, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID));
    // A second registration for a full per-task condition list must fail during poll.
    auto &waits = scheduler->async_wait_list;
    waits.entries[0].task_token = running;
    waits.entries[0].condition_count = MAX_COMPLETIONS_PER_TASK;
    waits.count.store(1);
    ASSERT_TRUE(mailbox->try_push_condition(running, 0, 0, 1, COMPLETION_ENGINE_CCU, COMPLETION_TYPE_COUNTER));
    auto device_runtime = std::make_unique<Runtime>();
    context->resolve_and_dispatch(device_runtime.get(), 0);
    EXPECT_TRUE(context->is_completed());
    EXPECT_EQ(shared.header->sched_error_code.load(), SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(shared.header->sched_error_thread.load(), 2);
    EXPECT_EQ(shared.header->sched_error_bitmap.load(), 5U);
    expect_no_occupancy(ready);
}

TEST_F(EarlyDispatchDeferredCompletion, AsyncCompletionWaitIsNotReadyBeforeOrAfterMailboxDrain) {
    alignas(64) volatile uint32_t notification = 0;
    const TaskId producer = submit(KernelKind::Aic);
    const TaskId consumer = submit(KernelKind::Aiv, 1, false, &producer);
    dispatch();
    ack(0);
    MixAdmissionTestPeer::register_counter(*context, 0, &notification, 2);
    conditions[0] = MAKE_FIN_VALUE(core(0).running_reg_task_id);
    ASSERT_EQ(poll(), 0);
    ASSERT_EQ(core(0).running_slot_state, nullptr);
    ASSERT_EQ(scheduler->async_wait_list.count.load(), 0);
    ASSERT_TRUE(mailbox->has_pending());

    const TaskId independent = submit(KernelKind::Aic);
    Runtime launch;
    context->on_orchestration_done(&launch, runtime.get(), 1, 3);
    const auto ready = MixAdmissionTestPeer::classification(*context);
    EXPECT_EQ(ready.detail, SIMPLER_STALL_DETAIL_READY_IDLE);
    EXPECT_EQ(ready.cnt_ready, 1);
    EXPECT_EQ(ready.cnt_async_wait, 1);
    dispatch();
    finish(independent);

    for (int stage = 0; stage < 2; ++stage) {
        const auto cls = MixAdmissionTestPeer::classification(*context);
        EXPECT_STREQ(stall_detail_name(cls.detail), "S6:async-completion-wait");
        EXPECT_EQ(cls.cnt_running, 0);
        EXPECT_EQ(cls.cnt_ready, 0);
        EXPECT_EQ(cls.cnt_waiting, 1);
        EXPECT_EQ(cls.cnt_async_wait, 1);
        EXPECT_EQ(cls.stuck_task_id, producer);
        EXPECT_EQ(cls.stuck_core, -1);
        const auto dump = MixAdmissionTestPeer::stall_dump(*context);
        EXPECT_NE(dump.find("state=ASYNC_WAIT"), std::string::npos) << dump;
        EXPECT_NE(dump.find("scan_async_wait=1"), std::string::npos) << dump;
        EXPECT_EQ(poll_async(), 0);
    }

    ASSERT_EQ(scheduler->async_wait_list.count.load(), 1);
    EXPECT_EQ(scheduler->async_wait_list.entries[0].condition_count, 2);

    notification = 1;
    ASSERT_EQ(poll_async(), 1);
    EXPECT_EQ(poll_async(), 0);
    EXPECT_GE(slot(producer)->task_state.load(), CHIP_TASK_COMPLETED);
    EXPECT_EQ(slot(consumer)->fanin_refcount.load(), slot(consumer)->fanin_count);
    const auto cls = MixAdmissionTestPeer::classification(*context);
    EXPECT_EQ(cls.detail, SIMPLER_STALL_DETAIL_READY_IDLE);
    EXPECT_EQ(cls.cnt_ready, 1);
    EXPECT_EQ(cls.cnt_async_wait, 0);
    dispatch();
    finish(consumer);
}

TEST_F(EarlyDispatchDeferredCompletion, RunningAndAsyncWaitRemainSeparateAndTimeoutKeepsCode100) {
    alignas(64) volatile uint32_t notification = 0;
    const TaskId producer = submit(KernelKind::Aic);
    const TaskId running = submit(KernelKind::Aiv);
    dispatch();
    ack(0);
    MixAdmissionTestPeer::register_counter(*context, 0, &notification);
    conditions[0] = MAKE_FIN_VALUE(core(0).running_reg_task_id);
    ASSERT_EQ(poll(), 0);
    // A live ring can still be rewired. Only the pinned running task is safe to inspect.
    ASSERT_FALSE(orch->rings[producer.ring()].task_allocator.alloc(0).failed());
    const auto building = MixAdmissionTestPeer::classification(*context);
    EXPECT_EQ(building.stuck_task_id, running);
    EXPECT_EQ(building.cnt_async_wait, 0);

    // An unwired slot left at the head must not mask the outstanding async completion.
    Runtime launch;
    context->on_orchestration_done(&launch, runtime.get(), 1, 3);
    const auto mixed = MixAdmissionTestPeer::classification(*context);
    EXPECT_EQ(mixed.cnt_running, 1);
    EXPECT_TRUE(MixAdmissionTestPeer::should_latch_timeout(*context, 0));
    EXPECT_EQ(mixed.cnt_async_wait, 1);
    EXPECT_EQ(mixed.cnt_ready, 0);
    EXPECT_EQ(mixed.detail, SIMPLER_STALL_DETAIL_RUNNING_STALLED);
    EXPECT_EQ(mixed.stuck_task_id, running);
    finish(running);
    EXPECT_EQ(poll_async(), 0);

    const auto dump = MixAdmissionTestPeer::stall_dump(*context);
    EXPECT_NE(dump.find("scan_ready=0 scan_waiting=0"), std::string::npos) << dump;
    MixAdmissionTestPeer::timeout(*context, *shared.header);
    EXPECT_EQ(shared.header->sched_error_code.load(), SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(shared.header->sched_stall_detail.load(), SIMPLER_STALL_DETAIL_ASYNC_WAIT);
    EXPECT_EQ(shared.header->sched_stall_cnt_async_wait.load(), 1);
    EXPECT_EQ(shared.header->sched_stall_cnt_ready.load(), 0);
    EXPECT_EQ(shared.header->sched_stall_task_id.load(), producer);
    EXPECT_EQ(shared.header->sched_stall_core.load(), -1);
    EXPECT_EQ(slot(producer)->task_state.load(), CHIP_TASK_PENDING);
}

TEST_F(EarlyDispatchDeferredCompletion, LateReportPreservesTheFirstTimeoutSnapshot) {
    const TaskId running = submit(KernelKind::Aic);
    dispatch();
    MixAdmissionTestPeer::timeout(*context, *shared.header);
    ASSERT_EQ(shared.header->sched_error_code.load(), SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    ASSERT_EQ(shared.header->sched_stall_detail.load(), SIMPLER_STALL_DETAIL_RUNNING_STALLED);
    ASSERT_EQ(shared.header->sched_stall_task_id.load(), running);

    finish(running);
    ASSERT_NE(MixAdmissionTestPeer::classification(*context).detail, SIMPLER_STALL_DETAIL_RUNNING_STALLED);
    MixAdmissionTestPeer::timeout(*context, *shared.header, 1);
    EXPECT_EQ(shared.header->sched_error_thread.load(), 0);
    EXPECT_EQ(shared.header->sched_error_bitmap.load(), 3U);
    EXPECT_EQ(shared.header->sched_stall_detail.load(), SIMPLER_STALL_DETAIL_RUNNING_STALLED);
    EXPECT_EQ(shared.header->sched_stall_cnt_running.load(), 1);
    EXPECT_EQ(shared.header->sched_stall_task_id.load(), running);
}

TEST_F(EarlyDispatchDeferredCompletion, LateTimeoutReportPreservesAnEarlierSchedulerFailure) {
    ASSERT_TRUE(latch_scheduler_error(shared.header, 2, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW));
    MixAdmissionTestPeer::timeout(*context, *shared.header, 0, -SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
    EXPECT_EQ(shared.header->sched_error_code.load(), SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
    EXPECT_EQ(shared.header->sched_error_thread.load(), 2);
    EXPECT_EQ(shared.header->sched_error_bitmap.load(), 5U);
    EXPECT_EQ(shared.header->sched_stall_detail.load(), SIMPLER_STALL_DETAIL_NONE);
}

TEST_F(EarlyDispatchDeferredCompletion, DeferredRegistrationDoesNotHideUnfinishedSubtasks) {
    alignas(64) volatile uint32_t notification = 0;
    const TaskId producer = submit(KernelKind::Mix);
    Runtime launch;
    context->on_orchestration_done(&launch, runtime.get(), 1, 1);
    dispatch();
    ack(0);
    MixAdmissionTestPeer::register_counter(*context, 0, &notification);
    conditions[0] = MAKE_FIN_VALUE(core(0).running_reg_task_id);
    ASSERT_EQ(poll(), 0);
    ASSERT_EQ(poll_async(), 0);
    ASSERT_TRUE(slot(producer)->has_any_subtask_deferred());
    ASSERT_EQ(slot(producer)->completed_subtasks.load(), 1);
    const auto partial = MixAdmissionTestPeer::classification(*context);
    EXPECT_EQ(partial.detail, SIMPLER_STALL_DETAIL_RUNNING_STALLED);
    EXPECT_EQ(partial.cnt_running, 1);
    EXPECT_EQ(partial.cnt_async_wait, 0);
    for (int id : {1, 2}) {
        ack(id);
        conditions[id] = MAKE_FIN_VALUE(core(id).running_reg_task_id);
        EXPECT_EQ(poll(), 0);
    }
    const auto deferred = MixAdmissionTestPeer::classification(*context);
    EXPECT_EQ(deferred.detail, SIMPLER_STALL_DETAIL_ASYNC_WAIT);
    EXPECT_EQ(deferred.cnt_async_wait, 1);
    notification = 1;
    EXPECT_EQ(poll_async(), 1);
    EXPECT_EQ(MixAdmissionTestPeer::classification(*context).cnt_async_wait, 0);
}

class DeferredCompletionProgress : public EarlyDispatchDeferredCompletion,
                                   public testing::WithParamInterface<ProgressPath> {};

TEST_P(DeferredCompletionProgress, LateNotifierNeedsAnUnoccupiedExecutionSlot) {
    const auto path = GetParam();
    const bool producer_early = path != ProgressPath::GlobalProducerHintDisabled;
    const bool guarded = path == ProgressPath::LocalDummyGuard;
    const bool progress_expected = path != ProgressPath::UnsafeEarly;
    alignas(64) volatile uint32_t notification = 0;
    const TaskId producer = submit(KernelKind::Aic, 1, producer_early);
    dispatch();
    ASSERT_EQ(core(0).running_slot_state, slot(producer));
    ack(0);
    MixAdmissionTestPeer::register_counter(*context, 0, &notification);
    conditions[0] = MAKE_FIN_VALUE(core(0).running_reg_task_id);
    ASSERT_EQ(poll(), 0);
    ASSERT_EQ(core(0).running_slot_state, nullptr);
    ASSERT_EQ(poll_async(), 0);
    const auto &waits = scheduler->async_wait_list;
    ASSERT_EQ(waits.count.load(std::memory_order_relaxed), 1);
    const auto &deferred = waits.entries[0];
    ASSERT_EQ(deferred.task_token, producer);
    ASSERT_TRUE(deferred.normal_done);
    ASSERT_EQ(deferred.waiting_completion_count, 1);
    ASSERT_EQ(slot(producer)->completed_subtasks.load(), 1);
    ASSERT_EQ(slot(producer)->task_state.load(), CHIP_TASK_PENDING);
    ASSERT_EQ(slot(producer)->has_dispatch_propagated(), producer_early);

    const TaskId guard = guarded ? submit_guard(producer) : TaskId::invalid();
    const TaskId dependency = guarded ? guard : producer;
    const TaskId waiter = submit(KernelKind::Aiv, 2, true, &dependency);
    ASSERT_EQ(slot(waiter)->fanin_count, 2);
    ASSERT_EQ(slot(waiter)->fanin_refcount.load(), 1);
    ASSERT_TRUE(slot(waiter)->task_attrs.allow_early_resolve());
    dispatch();
    if (guarded) {
        expect_no_occupancy(guard);
        ASSERT_FALSE(slot(guard)->task_attrs.allow_early_resolve());
        ASSERT_FALSE(slot(guard)->has_dispatch_propagated());
        ASSERT_EQ(scheduler->dummy_ready_queue.size(), 0U);
        ASSERT_EQ(complete_dummies(), 0);
    }

    const TaskId enabling_task = submit(KernelKind::Aic);
    const TaskId notifier = submit(KernelKind::Aiv, 1, false, &enabling_task);
    dispatch();
    ASSERT_EQ(core(0).running_slot_state, slot(enabling_task));
    finish(enabling_task);
    ASSERT_EQ(slot(notifier)->fanin_refcount.load(), slot(notifier)->fanin_count);
    ASSERT_EQ(slot(notifier)->next_block_idx.load(), 0);
    ASSERT_EQ(poll_async(), 0);

    if (progress_expected) {
        expect_no_occupancy(waiter);
        ASSERT_EQ(MixAdmissionTestPeer::free_aiv_slots(*context), 2);
        dispatch();
        ASSERT_EQ(core(1).running_slot_state, slot(notifier));
        ack(1);
        notification = 1;
        conditions[1] = MAKE_FIN_VALUE(core(1).running_reg_task_id);
        ASSERT_EQ(poll(), 1);
        ASSERT_EQ(poll_async(), 1);
        ASSERT_EQ(slot(notifier)->next_block_idx.load(), 1);
        ASSERT_GE(slot(producer)->task_state.load(), CHIP_TASK_COMPLETED);
        ASSERT_EQ(slot(waiter)->next_block_idx.load(), 0);
        if (guarded) {
            expect_no_occupancy(guard, EARLY_DISPATCH_DISPATCHED);
            ASSERT_EQ(slot(waiter)->fanin_refcount.load(), 1);
            ASSERT_EQ(scheduler->dummy_ready_queue.size(), 1U);
            ASSERT_EQ(complete_dummies(), 1);
            ASSERT_GE(slot(guard)->task_state.load(), CHIP_TASK_COMPLETED);
            expect_no_occupancy(guard, EARLY_DISPATCH_DISPATCHED);
            ASSERT_EQ(slot(waiter)->fanin_refcount.load(), slot(waiter)->fanin_count);
        }
        dispatch();
    } else {
        ASSERT_EQ(slot(waiter)->payload->staged_core_mask[0].load(), 6U);
        ASSERT_EQ(slot(waiter)->next_block_idx.load(), 2);
        ASSERT_EQ(MixAdmissionTestPeer::free_aiv_slots(*context), 0);
        for (int turn = 0; turn < 8; ++turn) {
            ASSERT_EQ(poll(), 0);
            ASSERT_EQ(poll_async(), 0);
            dispatch();
            ASSERT_EQ(slot(notifier)->next_block_idx.load(), 0);
            ASSERT_EQ(notification, 0U);
            ASSERT_EQ(slot(producer)->task_state.load(), CHIP_TASK_PENDING);
            ASSERT_EQ(scheduler->ready_queues[static_cast<int>(ResourceShape::AIV)].size(), 1U);
            for (int id = 1; id <= 2; ++id) {
                ASSERT_EQ(core(id).running_slot_state, slot(waiter));
                ASSERT_NE(MixAdmissionTestPeer::running_gate(*context, id), 0U);
            }
        }
        // External notification contains the negative control; the notifier has not run.
        notification = 1;
        ASSERT_EQ(poll_async(), 1);
        ASSERT_EQ(slot(notifier)->next_block_idx.load(), 0);
    }

    finish(waiter);
    if (!progress_expected) {
        dispatch();
        ASSERT_EQ(core(1).running_slot_state, slot(notifier));
        finish(notifier);
    }
    EXPECT_EQ(scheduler->async_wait_list.count, 0);
    EXPECT_FALSE(mailbox->has_pending());
    EXPECT_EQ(MixAdmissionTestPeer::free_aiv_slots(*context), 2);
    orch->end_scope();
}

INSTANTIATE_TEST_SUITE_P(
    ExistingPolicies, DeferredCompletionProgress,
    testing::Values(ProgressPath::UnsafeEarly, ProgressPath::GlobalProducerHintDisabled, ProgressPath::LocalDummyGuard)
);

TEST_F(EarlyDispatchDeferredCompletion, LocalGuardKeepsOtherConsumersAndWaiterSuccessorsEarlyEligible) {
    const TaskId producer = submit(KernelKind::Aic, 1, true);
    dispatch();
    ack(0);
    const TaskId other_consumer = submit(KernelKind::Aiv, 1, false, &producer);
    const TaskId guard = submit_guard(producer);
    const TaskId waiter = submit(KernelKind::Aiv, 1, true, &guard);
    const TaskId successor = submit(KernelKind::Aic, 1, false, &waiter);
    dispatch();
    ASSERT_TRUE(slot(producer)->task_attrs.allow_early_resolve());
    ASSERT_EQ(core(1).running_slot_state, slot(other_consumer));
    ASSERT_NE(MixAdmissionTestPeer::running_gate(*context, 1), 0U);
    expect_no_occupancy(guard);
    expect_no_occupancy(waiter);
    finish(producer);
    ASSERT_EQ(complete_dummies(), 1);
    dispatch();
    ASSERT_TRUE(slot(waiter)->task_attrs.allow_early_resolve());
    ASSERT_TRUE(slot(waiter)->has_dispatch_propagated());
    ASSERT_EQ(core(2).running_slot_state, slot(waiter));
    ASSERT_EQ(core(0).running_slot_state, slot(successor));
    ASSERT_NE(MixAdmissionTestPeer::running_gate(*context, 0), 0U);
    finish(other_consumer);
    finish(waiter);
    finish(successor);
    orch->end_scope();
}

TEST_F(EarlyDispatchDeferredCompletion, CompletedGuardAndScopedSlotReuseDoNotInventAStaleBarrier) {
    const TaskId producer = submit(KernelKind::Aic, 1, true);
    const TaskId guard = submit_guard(producer);
    auto *guard_slot = slot(guard);
    dispatch();
    finish(producer);
    ASSERT_EQ(complete_dummies(), 1);
    ASSERT_GE(slot(guard)->task_state.load(), CHIP_TASK_COMPLETED);
    expect_no_occupancy(guard, EARLY_DISPATCH_DISPATCHED);
    const TaskId waiter = submit(KernelKind::Aiv, 1, true, &guard);
    ASSERT_EQ(slot(waiter)->fanin_refcount.load(), slot(waiter)->fanin_count);
    dispatch();
    finish(waiter);
    orch->end_scope();
    for (int task = 3; task < kWindow; ++task) {
        orch->begin_scope();
        const TaskId ordinary = submit(KernelKind::Aic);
        dispatch();
        finish(ordinary);
        orch->end_scope();
    }
    ASSERT_EQ(orch->rings[0].task_allocator.task_head(), kWindow);
    ASSERT_EQ(orch->rings[0].task_allocator.task_tail(), kWindow);
    orch->begin_scope();
    const TaskId next_producer = submit(KernelKind::Aic, 1, true);
    dispatch();
    ack(0);
    const TaskId ordinary = submit(KernelKind::Aiv, 1, false, &next_producer);
    ASSERT_EQ(slot(ordinary), guard_slot);
    ASSERT_EQ(slot(ordinary)->payload->early_dispatch_blocked, 0);
    dispatch();
    ASSERT_EQ(core(1).running_slot_state, slot(ordinary));
    ASSERT_NE(MixAdmissionTestPeer::running_gate(*context, 1), 0U);
    finish(next_producer);
    finish(ordinary);
    orch->end_scope();
}

TEST_F(EarlyDispatchDeferredCompletion, ReducedDummyWaitEdgeKeepsItsEarlyAdmissionBlocker) {
    const TaskId producer = submit(KernelKind::Aic, 1, true);
    const TaskId guard = submit_guard(producer);
    const TaskId intermediate = submit(KernelKind::Aiv, 1, true, &guard);
    const TaskId dependencies[] = {guard, intermediate};
    const TaskId waiter = submit(KernelKind::Aiv, 1, true, dependencies, 2);
    ASSERT_EQ(slot(waiter)->payload->fanin_actual_count, 2);
    ASSERT_EQ(slot(waiter)->payload->fanin_wait_count, 1);
    ASSERT_EQ(slot(waiter)->payload->early_dispatch_blocked, 1);
    ASSERT_EQ(slot(waiter)->payload->early_dispatch_target(), 2);
    bool guard_present = false;
    for_each_fanin_slot_state(*slot(waiter)->payload, [&](ChipTaskSlotState *input, DepFlags flags) {
        if (input == slot(guard)) {
            guard_present = true;
            EXPECT_FALSE(dep_has_wait(flags));
        }
    });
    ASSERT_TRUE(guard_present);
    dispatch();
    expect_no_occupancy(guard);
    expect_no_occupancy(waiter);
    finish(producer);
    ASSERT_EQ(complete_dummies(), 1);
    dispatch();
    ASSERT_EQ(core(1).running_slot_state, slot(intermediate));
    ASSERT_TRUE(slot(intermediate)->has_dispatch_propagated());
    ASSERT_EQ(slot(waiter)->payload->dispatch_fanin.load(), 1);
    expect_no_occupancy(waiter);
    finish(intermediate);
    ASSERT_EQ(slot(waiter)->fanin_refcount.load(), slot(waiter)->fanin_count);
    dispatch();
    finish(waiter);
    orch->end_scope();
}

}  // namespace
