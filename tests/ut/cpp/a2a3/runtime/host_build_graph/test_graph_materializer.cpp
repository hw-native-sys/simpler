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
#include <memory>
#include <mutex>
#include <thread>
#include "runtime.h"
#include "callable.h"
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
std::atomic<bool> controlled_clock{false};
std::atomic<uint64_t> clock_ticks{0};
std::atomic<int> clock_reads{0};
std::atomic<int> published_registers{0};
}  // namespace
uint64_t get_sys_cnt_aicpu() {
    if (controlled_clock.load()) {
        ++clock_reads;
        return clock_ticks.load();
    }
    const auto elapsed = std::chrono::steady_clock::now().time_since_epoch();
    const uint64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
    return (ns / 1000000000ULL) * PLATFORM_PROF_SYS_CNT_FREQ +
           (ns % 1000000000ULL) * PLATFORM_PROF_SYS_CNT_FREQ / 1000000000ULL;
}
extern "C" uint64_t get_platform_phase_base() { return 0; }
uint64_t platform_aicore_exit_deadline() { return 0; }
int32_t platform_retire_aicore_group(const AicoreExitTarget *, size_t, uint64_t, bool *, AicoreExitReadiness) {
    return 0;
}
uint64_t read_reg(uint64_t, RegId) { return 0; }
void reg_store_release(volatile uint32_t *, uint32_t) { ++published_registers; }
PlatformEntryArgs get_platform_entry_args(int) { return {}; }
int platform_aicpu_affinity_thread_idx() { return 4; }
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
    }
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
    static bool dispatch(SchedulerContext &c, ChipTaskSlotState &slot, uint64_t *table) {
        c.func_id_to_addr_ = table;
        c.func_id_to_addr_count_ = 1;
        c.core_trackers_[0].init(1);
        c.core_trackers_[0].set_cluster(0, 0, 1, 2);
        SchedulerContext::PublishHandle handles[3];
        const int count = c.prepare_block_for_dispatch(0, 0, slot, ResourceShape::AIC, false, 0, handles);
        for (int i = 0; i < count; ++i)
            c.publish_subtask_to_core(handles[i], 0, 0);
        return c.core_exec_states_[0].running_slot_state == &slot;
    }
    static bool done(SchedulerContext &c) { return c.materializer_.done(); }
    static void stop(SchedulerContext &c) { c.completed_.store(true); }
    static void finish_task(SchedulerContext &c, ChipTaskSlotState *s) { c.sp_queues_[0].push(s, c.completed_); }
    static void free(SchedulerContext &c) { c.sp_queues_[0].destroy(); }
};

class GraphMaterializerTest : public testing::Test {
protected:
    std::unique_ptr<SchedulerContext> context = std::make_unique<SchedulerContext>();
    std::unique_ptr<SchedulerState> scheduler = std::make_unique<SchedulerState>();
    Runtime runtime{};
    SharedMemoryHeader header{};
    ChipReadyQueueSlot prepare_slots[2]{}, dummy_slots[2]{};
    ChipTaskStorage outer{}, body{}, ordinary{};
    GraphExecution execution{};
    int32_t offsets[2]{};
    std::atomic<ChipTaskState> task_states[2]{};
    int result = 0;
    std::thread m;
    void SetUp() override {
        controlled_clock = false;
        clock_ticks = 0;
        clock_reads = 0;
        entered = false;
        released = false;
        slices = 0;
        zero_progress = false;
        injected = GraphMaterializeResult::MATERIALIZED;
        header.tasks.task_states = task_states;
        scheduler->sm_header = &header;
        scheduler->task_view.tasks = &header.tasks;
        auto &q = scheduler->graph_prepare_queue;
        q.slots = prepare_slots;
        q.capacity = 2;
        q.mask = 1;
        for (int i = 0; i < 2; ++i) {
            prepare_slots[i].sequence.store(i);
            dummy_slots[i].sequence.store(i);
        }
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
        ASSERT_TRUE(scheduler->push_graph_prepare(&outer.slot, outer.task.task_id, 4));
        SchedulerContextTestPeer::bind(*context, *scheduler);
    }
    void start() {
        m = std::thread([&] {
            result = context->run_materialization_thread(&runtime, 4);
        });
        std::unique_lock<std::mutex> lock(gate_mutex);
        ASSERT_TRUE(gate_cv.wait_for(lock, std::chrono::seconds(5), [] {
            return entered;
        }));
    }
    void release() {
        {
            std::lock_guard<std::mutex> lock(gate_mutex);
            released = true;
        }
        gate_cv.notify_all();
    }
    void TearDown() override {
        release();
        if (m.joinable()) m.join();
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

TEST_F(GraphMaterializerTest, StalledMaterializerDoesNotDisableWatchdog) {
    start();
    controlled_clock = true;
    std::thread p([&] {
        context->run_resolution_thread(&runtime, 3);
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (clock_reads.load() < 3 && std::chrono::steady_clock::now() < deadline) {}
    EXPECT_GE(clock_reads.load(), 3);
    clock_ticks = 2 * SCHEDULER_TIMEOUT_CYCLES + 1;
    while (header.sched_error_code.load() == SIMPLER_ERROR_NONE && std::chrono::steady_clock::now() < deadline) {}
    EXPECT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_FALSE(SchedulerContextTestPeer::done(*context));
    SchedulerContextTestPeer::stop(*context);
    p.join();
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
    CoreCallable callable{};
    callable.set_resolved_addr(0x1000);
    uint64_t table[] = {reinterpret_cast<uint64_t>(&callable)};
    ordinary.slot.active_mask = LaneMask::aic();
    ordinary.slot.logical_block_num = 1;
    ordinary.task.kernel_id[0] = 0;
    published_registers = 0;
    EXPECT_TRUE(SchedulerContextTestPeer::dispatch(*context, ordinary.slot, table));
    EXPECT_EQ(published_registers.load(), 1);
    EXPECT_FALSE(SchedulerContextTestPeer::done(*context));
    release();
    m.join();
}
