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
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#include "common/runtime_phase.h"
#include "runtime.h"
#include "kernel_binding.h"
#include "scheduler/scheduler_context.h"
#include "aicpu/platform_entry_args.h"

namespace {
std::mutex gate_mutex;
std::condition_variable gate_cv;
bool entered = false;
bool released = false;
GraphMaterializeResult injected = GraphMaterializeResult::MATERIALIZED;
std::atomic<int> slices{0};
bool zero_progress = false;
bool topology_valid = true;
GraphExecution *shell_execution = nullptr;
bool hold_shell = false;
std::vector<int> shell_order;
thread_local std::function<uint64_t()> controlled_clock;
uint64_t phase_base = 0;
std::atomic<int> published_registers{0};
}  // namespace
uint64_t get_sys_cnt_aicpu() {
    if (controlled_clock) return controlled_clock();
    const auto elapsed = std::chrono::steady_clock::now().time_since_epoch();
    const uint64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
    return (ns / 1000000000ULL) * PLATFORM_PROF_SYS_CNT_FREQ +
           (ns % 1000000000ULL) * PLATFORM_PROF_SYS_CNT_FREQ / 1000000000ULL;
}
extern "C" uint64_t get_platform_phase_base() { return phase_base; }
uint64_t platform_aicore_exit_deadline() { return 0; }
int32_t platform_retire_aicore_group(const AicoreExitTarget *, size_t, uint64_t, bool *, AicoreExitReadiness) {
    return 0;
}
uint64_t read_reg(uint64_t, RegId) { return 0; }
void reg_store_release(volatile uint32_t *, uint32_t) { ++published_registers; }
PlatformEntryArgs get_platform_entry_args(int) { return {}; }
int platform_aicpu_affinity_thread_idx() { return 4; }
GraphExecution *
graph_execution_initialize_shell(ChipTaskSlotState &slot, const GraphImageView &, GraphArgumentStorage) {
    if (hold_shell) {
        std::unique_lock<std::mutex> lock(gate_mutex);
        entered = true;
        gate_cv.notify_all();
        gate_cv.wait(lock, [] {
            return released;
        });
    }
    shell_order.push_back(slot.to_descriptor().task_id.local_id());
    slot.graph_context.store(shell_execution, std::memory_order_release);
    return shell_execution;
}
bool graph_execution_prepare_topology(GraphExecution &execution, const GraphImageView &) {
    execution.topology_prepared = topology_valid;
    return topology_valid;
}
GraphMaterializeResult graph_execution_materialize_slice(
    ChipTaskSlotState &, GraphExecution &execution, const GraphImageView &, int, int *made
) {
    ++slices;
    std::unique_lock<std::mutex> lock(gate_mutex);
    entered = true;
    gate_cv.notify_all();
    gate_cv.wait(lock, [] {
        return released;
    });
    *made = !zero_progress &&
                    (injected == GraphMaterializeResult::MATERIALIZED || injected == GraphMaterializeResult::PENDING) ?
                1 :
                0;
    if (*made) execution.materialized_tasks = 1;
    return injected;
}

class SchedulerContextTestPeer {
public:
    static void bind(SchedulerContext &c, SchedulerState &scheduler) {
        c.sched_ = &scheduler;
        c.rt_ = nullptr;
        c.thread_plan_ = {5, true};
        c.total_tasks_ = 2;
        c.materializer_.reset(true);
        c.completed_.store(false);
        c.sp_queues_[0].init(4);
        for (int t = 0; t < 5; ++t)
            c.intake_[t] = {t, t};
    }
    static void set_total(SchedulerContext &c, int count) { c.total_tasks_ = count; }
    static void completed_tasks(SchedulerContext &c, int count) { c.completed_tasks_.store(count); }
    static LoopAction check_exit(SchedulerContext &c, SharedMemoryHeader &h, Runtime &r) {
        int count = 0;
        return c.check_exit_conditions(0, &h, &r, count);
    }
    static bool roles(SchedulerContext &c, int threads, bool graph) {
        c.thread_plan_ = {threads, graph};
        c.aic_count_ = 1;
        c.aic_worker_ids_[0] = 0;
        c.aiv_worker_ids_[0] = 1;
        c.aiv_worker_ids_[1] = 2;
        return c.assign_cores_to_threads();
    }
    static auto plan(const SchedulerContext &c) { return c.thread_plan_; }
    static int schedulers(SchedulerContext &c) { return c.thread_plan_.scheduler_count(); }
    static int cores(SchedulerContext &c, int thread) { return c.core_trackers_[thread].core_num(); }
    static uint64_t dispatch(SchedulerContext &c, ChipTaskSlotState &slot) {
        c.core_trackers_[0].init(1);
        c.core_trackers_[0].set_cluster(0, 0, 1, 2);
        SchedulerContext::PublishHandle handles[3];
        const int count = c.prepare_block_for_dispatch(0, 0, slot, ResourceShape::AIC, false, 0, handles);
        for (int i = 0; i < count; ++i)
            c.publish_subtask_to_core(handles[i], 0, 0);
        EXPECT_EQ(c.core_exec_states_[0].running_slot_state, &slot);
        return c.payload_per_core_[0][c.core_exec_states_[0].dispatch_seq & 1u].function_bin_addr;
    }
    static int32_t
    timeout_running_core(SchedulerContext &c, SharedMemoryHeader &header, Runtime &runtime, AicpuPhaseTimer &timer) {
        c.core_trackers_[0].init(1);
        c.core_trackers_[0].set_cluster(0, 0, 1, 2);
        c.core_trackers_[0].change_core_state(0);
        int32_t idle = 0;
        int32_t rc = 0;
        EXPECT_TRUE(c.check_idle_timeout(0, &header, &runtime, 50, 100, idle, 0, rc, timer));
        return rc;
    }
    static bool done(SchedulerContext &c) { return c.materializer_.done(); }
    static void stop(SchedulerContext &c) { c.completed_.store(true); }
    static void idle_since(SchedulerContext &c, uint64_t ts) { c.sp_queues_[0].idle_since.store(ts); }
    static void finish_task(SchedulerContext &c, ChipTaskSlotState *s) { c.sp_queues_[0].push(s, c.completed_); }
    static void free(SchedulerContext &c) { c.sp_queues_[0].destroy(); }
};

class GraphMaterializerTest : public testing::Test,
                              public testing::WithParamInterface<bool> {
protected:
    std::unique_ptr<SchedulerContext> context = std::make_unique<SchedulerContext>();
    std::unique_ptr<SchedulerState> scheduler = std::make_unique<SchedulerState>();
    Runtime runtime{};
    SharedMemoryHeader header{};
    ChipReadyQueueSlot ready_slots[2]{}, dummy_slots[2]{};
    ChipTaskStorage host_tasks[2]{}, body{};
    ChipTaskStorage &outer = host_tasks[1];
    ChipTaskStorage &ordinary = host_tasks[0];
    GraphExecution execution{};
    int32_t offsets[2]{};
    std::atomic<ChipTaskState> task_states[2]{};
    int result = 0;
    std::thread m;
    static constexpr int kThreads = PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH;
    DevicePhaseBufferStorage<kThreads> phase_buffer{};
    void enable_device_timing() {
        reset_device_phase_buffer(&phase_buffer, kThreads);
        phase_base = reinterpret_cast<uint64_t>(&phase_buffer);
    }
    const AicpuPhaseRecord &sched_window(int role) const {
        return phase_buffer.phases[role * NUM_AICPU_PHASES + static_cast<int>(device_phase::Sched)];
    }
    void SetUp() override {
        entered = false;
        released = false;
        slices = 0;
        zero_progress = false;
        topology_valid = true;
        shell_execution = &execution;
        hold_shell = false;
        shell_order.clear();
        header.tasks.task_storage = host_tasks;
        header.tasks.total_tasks = 2;
        injected = GraphMaterializeResult::MATERIALIZED;
        header.tasks.task_states = task_states;
        scheduler->sm_header = &header;
        scheduler->task_view.tasks = &header.tasks;
        for (int i = 0; i < 2; ++i) {
            dummy_slots[i].sequence.store(i);
            ready_slots[i].sequence.store(i);
        }
        auto &ready = scheduler->ready_queues[static_cast<int>(ResourceShape::AIC)];
        ready.slots = ready_slots;
        ready.capacity = 2;
        ready.mask = 1;
        scheduler->dummy_ready_queue.slots = dummy_slots;
        scheduler->dummy_ready_queue.capacity = 2;
        scheduler->dummy_ready_queue.mask = 1;
        execution.task_count = 1;
        execution.task_storage = &body;
        execution.outer_slot = &outer.slot;
        execution.fanin_offsets = offsets;
        outer.task.task_id = TaskId::make_global(1);
        outer.slot.task_kind = TaskKind::GRAPH;
        outer.slot.graph_context = &execution;
        body.slot.graph_context = &execution;
        ordinary.task.task_id = TaskId::make_global(0);
        ordinary.slot.task_kind = TaskKind::KERNEL;
        SchedulerContextTestPeer::bind(*context, *scheduler);
    }
    void start(std::function<uint64_t()> clock = {}) {
        m = std::thread([this, clock = std::move(clock)]() mutable {
            controlled_clock = std::move(clock);
            result = context->run_materialization_thread(&runtime, 4);
        });
        std::unique_lock<std::mutex> lock(gate_mutex);
        ASSERT_TRUE(gate_cv.wait_for(lock, std::chrono::seconds(5), [] {
            return entered;
        }));
    }
    void release() {
        {
            std::scoped_lock lock(gate_mutex);
            released = true;
        }
        gate_cv.notify_all();
    }
    void TearDown() override {
        release();
        if (m.joinable()) m.join();
        phase_base = 0;
        SchedulerContextTestPeer::free(*context);
    }
};
TEST_F(GraphMaterializerTest, PreparesWithoutOpeningExternalGate) {
    start();
    EXPECT_FALSE(SchedulerContextTestPeer::done(*context));
    release();
    m.join();
    EXPECT_EQ(result, 1);
    EXPECT_EQ(execution.published_tasks.load(), 1);
    EXPECT_FALSE(graph_execution_external_ready(execution));
    EXPECT_TRUE(SchedulerContextTestPeer::done(*context));
}
TEST_F(GraphMaterializerTest, RecordsMaterializerWindowWithoutChipSwimlane) {
    enable_device_timing();
    std::atomic<uint64_t> tick{100};
    start([&] {
        return tick.load(std::memory_order_relaxed);
    });
    tick.store(200, std::memory_order_relaxed);
    release();
    m.join();

    EXPECT_EQ(sched_window(4).start_cycle, 100u);
    EXPECT_EQ(sched_window(4).end_cycle, 200u);
}
TEST_F(GraphMaterializerTest, SchedulerClosesWindowAtTimeoutBeforeCleanup) {
    enable_device_timing();
    AicpuPhaseTimer timer(device_phase::Sched, 0);
    timer.start(100);
    controlled_clock = [] {
        return 200;
    };
    EXPECT_EQ(
        SchedulerContextTestPeer::timeout_running_core(*context, header, runtime, timer),
        -SIMPLER_ERROR_SCHEDULER_TIMEOUT
    );
    controlled_clock = {};
    timer.finish(300);

    EXPECT_EQ(sched_window(0).start_cycle, 100u);
    EXPECT_EQ(sched_window(0).end_cycle, 200u);
}
TEST_F(GraphMaterializerTest, ResolutionProgressesWhileMaterializerIsHeld) {
    start();
    SchedulerContextTestPeer::finish_task(*context, &ordinary.slot);
    std::thread p([&] {
        context->run_resolution_thread(&runtime, 3);
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!header.tasks.is_completed(0) && std::chrono::steady_clock::now() < deadline) {}
    EXPECT_TRUE(header.tasks.is_completed(0));
    EXPECT_FALSE(SchedulerContextTestPeer::done(*context));
    SchedulerContextTestPeer::stop(*context);
    p.join();
    release();
    m.join();
    EXPECT_EQ(slices.load(), 1);
}
TEST_F(GraphMaterializerTest, PeerStopIsObservedAtSliceBoundary) {
    injected = GraphMaterializeResult::PENDING;
    start();
    SchedulerContextTestPeer::stop(*context);
    release();
    m.join();
    EXPECT_EQ(slices.load(), 1);
    EXPECT_TRUE(SchedulerContextTestPeer::done(*context));
    EXPECT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_NONE);
}
TEST_F(GraphMaterializerTest, BusyFailsRatherThanRequeueing) {
    injected = GraphMaterializeResult::BUSY;
    start();
    release();
    m.join();
    EXPECT_LT(result, 0);
    EXPECT_NE(header.sched_error_code.load(), SIMPLER_ERROR_NONE);
    EXPECT_EQ(slices.load(), 1);
}
TEST_F(GraphMaterializerTest, ZeroProgressFailsRatherThanRetrying) {
    zero_progress = true;
    injected = GraphMaterializeResult::PENDING;
    start();
    release();
    m.join();
    EXPECT_LT(result, 0);
    EXPECT_NE(header.sched_error_code.load(), SIMPLER_ERROR_NONE);
    EXPECT_EQ(slices.load(), 1);
}
TEST_F(GraphMaterializerTest, InvalidPrepareFails) {
    injected = GraphMaterializeResult::INVALID;
    start();
    release();
    m.join();
    EXPECT_LT(result, 0);
    EXPECT_NE(header.sched_error_code.load(), SIMPLER_ERROR_NONE);
}

TEST_F(GraphMaterializerTest, InvalidTopologyFailsBeforeAnySlice) {
    topology_valid = false;
    result = context->run_materialization_thread(&runtime, 4);
    EXPECT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_LT(result, 0);
    EXPECT_EQ(slices.load(), 0);
    EXPECT_EQ(execution.published_tasks.load(), 0);
    EXPECT_FALSE(execution.topology_prepared);
    EXPECT_TRUE(SchedulerContextTestPeer::done(*context));
}

TEST_F(GraphMaterializerTest, CompletedTasksWaitForPublicationTail) {
    start();
    SchedulerContextTestPeer::completed_tasks(*context, 2);
    EXPECT_EQ(SchedulerContextTestPeer::check_exit(*context, header, runtime), LoopAction::NONE);
    EXPECT_FALSE(context->is_completed());
    release();
    m.join();
    EXPECT_EQ(SchedulerContextTestPeer::check_exit(*context, header, runtime), LoopAction::BREAK_LOOP);
    EXPECT_TRUE(context->is_completed());
}

TEST_F(GraphMaterializerTest, ResolutionDrainsLateCompletionBeforeTimingOutStalledMaterializer) {
    enable_device_timing();
    start();
    // Advance past a full timeout interval on each read, starting with a busy S.
    SchedulerContextTestPeer::idle_since(*context, CompletedTaskQueue::kRunning);
    constexpr uint64_t budget = SCHEDULER_TIMEOUT_CYCLES + 1;
    uint64_t ticks = 0;
    uint64_t last_active_tick = 0;
    controlled_clock = [&] {
        const auto now = ticks;
        if (header.sched_error_code.load() == SIMPLER_ERROR_NONE) last_active_tick = now;
        ticks += budget;
        if (now == 2 * budget) {
            // A partial retirement of a wide task publishes only the idle timestamp.
            SchedulerContextTestPeer::idle_since(*context, now - 1);
        }
        if (now == 3 * budget) {
            // The timestamp has expired. Only a FIN arriving after P's drain can prevent timeout.
            SchedulerContextTestPeer::finish_task(*context, &ordinary.slot);
        }
        if (now > 8 * budget) SchedulerContextTestPeer::stop(*context);
        return now;
    };
    context->run_resolution_thread(&runtime, 3);
    controlled_clock = {};
    // P closes its own window when the watchdog expires, before diagnostics or cleanup.
    EXPECT_EQ(sched_window(3).start_cycle, 0u);
    EXPECT_EQ(sched_window(3).end_cycle, last_active_tick);
    EXPECT_TRUE(header.tasks.is_completed(0));
    EXPECT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_FALSE(SchedulerContextTestPeer::done(*context));
    release();
    m.join();
}

TEST_F(GraphMaterializerTest, GraphThreadRolesReserveBothAuxiliaries) {
    for (int threads : {3, 4, 5}) {
        ASSERT_TRUE(SchedulerContextTestPeer::roles(*context, threads, true));
        EXPECT_EQ(SchedulerContextTestPeer::schedulers(*context), threads - 2);
        EXPECT_EQ(SchedulerContextTestPeer::plan(*context).resolution_thread(), threads - 2);
        EXPECT_EQ(SchedulerContextTestPeer::plan(*context).materialization_thread(), threads - 1);
        EXPECT_EQ(SchedulerContextTestPeer::cores(*context, threads - 2), 0);
        EXPECT_EQ(SchedulerContextTestPeer::cores(*context, threads - 1), 0);
    }
}

TEST_F(GraphMaterializerTest, NonGraphKeepsThreeSchedulersAndResolution) {
    ASSERT_TRUE(SchedulerContextTestPeer::roles(*context, 4, false));
    EXPECT_EQ(SchedulerContextTestPeer::schedulers(*context), 3);
    EXPECT_EQ(SchedulerContextTestPeer::plan(*context).resolution_thread(), 3);
    EXPECT_EQ(SchedulerContextTestPeer::plan(*context).materialization_thread(), -1);
}

TEST_F(GraphMaterializerTest, SchedulerStagesOrdinaryKernelWhileMaterializerIsHeld) {
    start();
    TaskPayload initial{};
    initial.kernel_entries[0] = 0x1000;
    ordinary.payload.image_arguments = &initial;
    ordinary.slot.active_mask = LaneMask::aic();
    ordinary.slot.logical_block_num = 1;
    ordinary.task.kernel_id[0] = 0;
    published_registers = 0;
    EXPECT_EQ(SchedulerContextTestPeer::dispatch(*context, ordinary.slot), 0x1000u);
    EXPECT_EQ(published_registers.load(), 1);
    EXPECT_FALSE(SchedulerContextTestPeer::done(*context));
    release();
    m.join();
}

TEST_F(GraphMaterializerTest, GraphInvocationsShareEntriesAndOnlySelectedChildrenCarrySignatures) {
    struct Launch {
        TaskPayload shells[2];
        GraphKernelBinding children[2];
        ArgsDumpSignature signature;
    } launch{};
    launch.children[1].dump_signature_offset =
        offsetof(Launch, signature) - offsetof(Launch, children) - sizeof(GraphKernelBinding);
    execution.task_count = 2;
    for (auto &shell : launch.shells) {
        shell.graph_bindings_offset =
            static_cast<uint32_t>(reinterpret_cast<char *>(launch.children) - reinterpret_cast<char *>(&shell));
        outer.payload.image_arguments = &shell;
        body.slot.sub_task_local_id = 0;
        ASSERT_EQ(graph_kernel_binding(body.slot), &launch.children[0]);
        EXPECT_EQ(kernel_dump_signature(*graph_kernel_binding(body.slot)), nullptr);
        body.slot.sub_task_local_id = 1;
        ASSERT_EQ(graph_kernel_binding(body.slot), &launch.children[1]);
        EXPECT_EQ(kernel_dump_signature(*graph_kernel_binding(body.slot)), &launch.signature);
    }
}

TEST_F(GraphMaterializerTest, UnpreparedGraphDoesNotBlockLaterOrdinaryTaskInTheSameStride) {
    std::array<ChipTaskStorage, 5> tasks{};
    std::array<std::atomic<ChipTaskState>, 5> states{};
    for (auto &state : states)
        state.store(CHIP_TASK_COMPLETED);
    states[0].store(CHIP_TASK_PENDING);
    states[4].store(CHIP_TASK_PENDING);
    tasks[0].slot.task_kind = TaskKind::GRAPH;
    tasks[0].task.task_id = TaskId::make_global(0);
    tasks[4].slot.task_kind = TaskKind::KERNEL;
    tasks[4].slot.active_mask = LaneMask::aic();
    tasks[4].task.task_id = TaskId::make_global(4);
    header.tasks.task_storage = tasks.data();
    header.tasks.task_states = states.data();
    header.tasks.total_tasks = 5;
    SchedulerContextTestPeer::set_total(*context, 5);
    EXPECT_EQ(context->intake_tasks(0), 2);
    EXPECT_EQ(tasks[0].slot.graph_context.load(), nullptr);
    EXPECT_EQ(scheduler->ready_queues[static_cast<int>(ResourceShape::AIC)].pop(), &tasks[4].slot);
    // Other P/S partitions have not entered intake, and this owner's next pass
    // must not classify its ordinary task a second time.
    EXPECT_EQ(context->intake_tasks(0), 0);
    EXPECT_EQ(scheduler->ready_queues[static_cast<int>(ResourceShape::AIC)].pop(), nullptr);
}

TEST_F(GraphMaterializerTest, DiscoveryFollowsHostOrder) {
    ChipTaskStorage tasks[3]{};
    std::atomic<ChipTaskState> states[3]{};
    header.tasks.task_storage = tasks;
    header.tasks.task_states = states;
    for (int i : {0, 2}) {
        tasks[i].slot.task_kind = TaskKind::GRAPH;
        tasks[i].task.task_id = TaskId::make_global(i);
        tasks[i].slot.graph_context = &execution;
    }
    SchedulerContextTestPeer::set_total(*context, 3);
    released = true;
    EXPECT_EQ(context->run_materialization_thread(&runtime, 4), 2);
    EXPECT_EQ(shell_order, (std::vector<int>{0, 2}));
}

TEST_P(GraphMaterializerTest, BootstrapReadinessAndPublicationRouteRootExactlyOnce) {
    const bool complete_before_shell = GetParam();
    outer.slot.graph_context = nullptr;
    struct Launch {
        TaskPayload shell;
        GraphKernelBinding child;
        int32_t predecessor;
    } launch{};
    launch.shell.bind_regions(nullptr, nullptr, &launch.predecessor);
    launch.shell.graph_bindings_offset = offsetof(Launch, child);
    launch.child.kernel_entries[0] = 0x2000;
    outer.payload.image_arguments = &launch.shell;
    outer.payload.fanin_count = 1;
    body.slot.sub_task_local_id = 0;
    ordinary.slot.active_mask = body.slot.active_mask = LaneMask::aic();
    ordinary.slot.logical_block_num = body.slot.logical_block_num = 1;
    ordinary.task.kernel_id[0] = body.task.kernel_id[0] = 0;
    EXPECT_EQ(context->intake_tasks(0), 1);
    EXPECT_EQ(context->intake_tasks(1), 1);
    EXPECT_EQ(outer.slot.graph_context.load(), nullptr);
    hold_shell = true;
    start();
    EXPECT_EQ(outer.slot.graph_context.load(), nullptr);
    if (!complete_before_shell) {
        release();
        m.join();
        EXPECT_EQ(execution.published_tasks.load(), 1);
        EXPECT_FALSE(graph_execution_external_ready(execution));
    }
    ChipTaskSlotState *ready[2]{};
    ASSERT_EQ(scheduler->get_ready_tasks_batch(scheduler->ready_queues, ResourceShape::AIC, ready, 2), 1);
    ASSERT_EQ(ready[0], &ordinary.slot);
    ordinary.payload.kernel_entries[0] = 0x1000;
    published_registers = 0;
    EXPECT_EQ(SchedulerContextTestPeer::dispatch(*context, ordinary.slot), 0x1000u);
    SchedulerContextTestPeer::finish_task(*context, &ordinary.slot);
    std::thread resolver([&] {
        context->run_resolution_thread(&runtime, 3);
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!header.tasks.is_completed(0) && std::chrono::steady_clock::now() < deadline) {}
    EXPECT_TRUE(header.tasks.is_completed(0));
    EXPECT_EQ(published_registers.load(), 1);
    if (complete_before_shell) {
        while (!outer.slot.graph_ready_latch.load() && std::chrono::steady_clock::now() < deadline) {}
        EXPECT_EQ(outer.slot.graph_context.load(), nullptr);
        EXPECT_TRUE(outer.slot.graph_ready_latch.load());
        release();
        m.join();
    }
    EXPECT_EQ(execution.admitted_tasks.load(), 0);
    EXPECT_EQ(context->intake_tasks(1), 1);
    EXPECT_EQ(context->intake_tasks(1), 0);
    while (execution.route_cursor.load() != 1 && std::chrono::steady_clock::now() < deadline) {}
    EXPECT_EQ(execution.route_cursor.load(), 1);
    EXPECT_EQ(scheduler->signal_graph_external_ready(outer.slot, 0), 0);
    int root_count = 0;
    // Claiming the route cursor precedes publication into the ready queue.
    while (root_count == 0 && std::chrono::steady_clock::now() < deadline)
        root_count = scheduler->get_ready_tasks_batch(scheduler->ready_queues, ResourceShape::AIC, ready, 2);
    EXPECT_EQ(root_count, 1);
    EXPECT_EQ(ready[0], &body.slot);
    if (root_count == 1 && ready[0] == &body.slot)
        EXPECT_EQ(SchedulerContextTestPeer::dispatch(*context, *ready[0]), 0x2000u);
    EXPECT_EQ(published_registers.load(), 2);
    EXPECT_EQ(scheduler->get_ready_tasks_batch(scheduler->ready_queues, ResourceShape::AIC, ready, 2), 0);
    SchedulerContextTestPeer::stop(*context);
    resolver.join();
}
INSTANTIATE_TEST_SUITE_P(CompletionOrder, GraphMaterializerTest, testing::Bool());
