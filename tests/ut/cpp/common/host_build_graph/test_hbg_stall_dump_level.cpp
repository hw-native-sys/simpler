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
#include <memory>
#include <string>

#include "scheduler/scheduler_context.h"

uint64_t __attribute__((weak)) read_reg(uint64_t, RegId) { return 0; }

void __attribute__((weak)) reg_store_release(volatile uint32_t *, uint32_t) {}

extern "C" uint64_t get_platform_pmu_reg_addrs() { return 0; }

extern "C" uint64_t get_platform_regs() { return 0; }

int SchedulerContext::prepare_block_for_dispatch(
    int32_t, int32_t, ChipTaskSlotState &, ResourceShape, bool, int32_t, PublishHandle *, bool
) {
    return 0;
}

// The cold path also holds the emergency-shutdown half, which reaches the platform's
// register entries and the graph-execution lookup. Nothing below is called by these
// tests — only the link needs them. Weak, so a target that does link a real
// implementation keeps it. The target supplies its retirement entry separately.
GraphExecution *__attribute__((weak))
graph_execution_initialize_shell(ChipTaskSlotState &, const GraphImageView &, GraphArgumentStorage) {
    return nullptr;
}

void __attribute__((weak)) platform_init_aicore_regs(uint64_t) {}

uint32_t __attribute__((weak)) platform_get_physical_cores_count() { return 0; }

// The SUMMARY line is the one part of a dump that needs neither a task table nor an
// owned cluster, so a context with an empty task view and no clusters emits exactly
// it — which keeps this test about the level a dump leaves at, and bounds the wiring
// it has to stand up. Named for the friend declaration in SchedulerContext, the
// sanctioned reach into its private state.
class SchedulerContextTestPeer {
public:
    static void set_completion(SchedulerContext &context, int32_t total, int32_t completed) {
        context.total_tasks_ = total;
        context.completed_tasks_.store(completed, std::memory_order_relaxed);
    }

    static LoopAction check_exit(SchedulerContext &context, SharedMemoryHeader &header) {
        int32_t task_count = -1;
        return context.check_exit_conditions(0, &header, nullptr, task_count);
    }

    static void seed_dispatch(SchedulerContext &context) {
        auto &tracker = context.core_trackers_[0];
        tracker.init(1);
        tracker.set_cluster(0, 0, 1, 2);
        tracker.change_core_state(1);
        for (int i = 0; i < 3; ++i) {
            auto &core = context.core_exec_states_[i];
            core = {};
            core.running_reg_task_id = AICPU_TASK_INVALID;
            core.pending_reg_task_id = AICPU_TASK_INVALID;
#if SIMPLER_DFX
            context.physical_core_ids_[i] = 35 + i;
#else
            core.physical_core_id = 35 + i;
#endif
        }
        auto &core = context.core_exec_states_[1];
        core.running_reg_task_id = 5;
        core.pending_reg_task_id = 6;
        for (int bank = 0; bank < 2; ++bank) {
            auto &payload = context.payload_per_core_[1][bank];
            payload = {};
            payload.function_bin_addr = bank == 1 ? 0x123400 : 0x567800;
            payload.src_payload = bank == 1 ? 0 : 0x9abc00;
        }
    }

    static void
    emit(SchedulerContext &context, SchedulerState &state, StallDumpReport report, int task_count = 0, int owner = 0) {
        context.sched_ = &state;
        context.thread_plan_ = {3, false};
        set_completion(context, task_count, 0);
        if (report == StallDumpReport::Shutdown) {
            context.log_shutdown_stall_snapshot(owner, 480000, 0);
        } else {
            context.log_stall_diagnostics(owner, task_count, 480000, 0, report);
        }
    }

    static void set_running(SchedulerContext &context, ChipTaskSlotState *slot) {
        context.cores_total_num_ = 6;
        for (int owner = 0; owner < 2; ++owner) {
            auto &tracker = context.core_trackers_[owner];
            tracker.init(1);
            tracker.set_cluster(0, owner * 3, owner * 3 + 1, owner * 3 + 2);
        }
        context.core_exec_states_[3].running_slot_state = slot;
    }
};

namespace {

std::string capture_dump(StallDumpReport report, bool with_dispatch = false) {
    auto state = std::make_unique<SchedulerState>();
    SharedMemoryTaskHeader tasks{};
    state->task_view.tasks = &tasks;

    SchedulerContext context;
    if (with_dispatch) SchedulerContextTestPeer::seed_dispatch(context);
    testing::internal::CaptureStderr();
    SchedulerContextTestPeer::emit(context, *state, report);
    return testing::internal::GetCapturedStderr();
}

}  // namespace

// A shutdown snapshot is the post-mortem of a run the scheduler is about to kill,
// and whoever reads that log did not know in advance to raise the device log level.
// Its lines therefore leave at the level of the SHUTDOWN_SNAPSHOT line that
// announces them. At INFO the default device log level drops them
// (`CheckLogLevel(AICPU, DLOG_INFO)` is false there), leaving a log that announces
// a dump and carries none of it.
TEST(StallDumpLevelTest, AShutdownSnapshotEmitsAboveTheDefaultLogLevel) {
    const std::string dump = capture_dump(StallDumpReport::Shutdown);

    ASSERT_NE(dump.find("SUMMARY"), std::string::npos) << "the shutdown dump emitted no summary at all";
    EXPECT_NE(dump.find("[WARN]"), std::string::npos)
        << "the shutdown snapshot's lines sit below the default device log level, so a stall reports nothing";
    EXPECT_EQ(dump.find("[INFO]"), std::string::npos) << "a shutdown snapshot line was left at INFO";
}

// The periodic round is the opposite case: it fires every STALL_LOG_INTERVAL idle
// iterations, from every scheduler thread, on a run that may still be progressing
// elsewhere. It stays at INFO, so raising the device log level is what turns it on —
// a cadence that survived the default level would flood device_log on any run that
// idles, and an AICPU log flood is slow enough to trip the op-execute timeout it was
// meant to diagnose.
TEST(StallDumpLevelTest, APeriodicRoundStaysBehindTheLogLevel) {
    const std::string dump = capture_dump(StallDumpReport::Periodic);

    ASSERT_NE(dump.find("SUMMARY"), std::string::npos) << "the periodic round emitted no summary at all";
    EXPECT_NE(dump.find("[INFO]"), std::string::npos) << "the periodic round is not at INFO";
    EXPECT_EQ(dump.find("[WARN]"), std::string::npos)
        << "the periodic round would reach the default log level, where its cadence floods device_log";
}

TEST(StallDumpLevelTest, ShutdownIdentifiesBothPublishedDispatchBanksAndThePhysicalCore) {
    const std::string dump = capture_dump(StallDumpReport::Shutdown, true);
    EXPECT_NE(dump.find("DISPATCH core=1 physical_core=36 slot=running token=5 bank=1"), std::string::npos);
    EXPECT_NE(dump.find("function_bin_addr=0x123400 src_payload=0x0"), std::string::npos);
    EXPECT_NE(dump.find("DISPATCH core=1 physical_core=36 slot=pending token=6 bank=0"), std::string::npos);
    EXPECT_NE(dump.find("function_bin_addr=0x567800 src_payload=0x9abc00"), std::string::npos);
    EXPECT_EQ(dump.find("DISPATCH core=0"), std::string::npos);
    EXPECT_EQ(dump.find("DISPATCH core=2"), std::string::npos);
}

TEST(StallDumpLevelTest, PeriodicReportsDoNotDumpDispatchPayloads) {
    const std::string dump = capture_dump(StallDumpReport::Periodic, true);
    EXPECT_NE(dump.find("CLUSTER"), std::string::npos);
    EXPECT_EQ(dump.find("DISPATCH"), std::string::npos);
}

TEST(SchedulerCompletionTest, FinalEmptyGraphCompletes) {
    SchedulerContext context;
    SharedMemoryHeader header{};
    SchedulerContextTestPeer::set_completion(context, 0, 0);

    EXPECT_EQ(SchedulerContextTestPeer::check_exit(context, header), LoopAction::BREAK_LOOP);
    EXPECT_EQ(SchedulerContextTestPeer::check_exit(context, header), LoopAction::BREAK_LOOP);
}

TEST(StallDumpStateTest, DeferredTaskWaitsForAllSubtasksAndStopsCountingAfterCompletion) {
    auto storage = std::make_unique<ChipTaskStorage>();
    storage->task.task_id = TaskId::make_global(0);
    storage->slot.total_required_subtasks = 2;
    storage->slot.completed_subtasks.store(2);
    storage->slot.mark_any_subtask_deferred();
    std::atomic<ChipTaskState> progress{CHIP_TASK_PENDING};
    SharedMemoryTaskHeader tasks{};
    tasks.task_storage = storage.get();
    tasks.task_states = &progress;
    auto state = std::make_unique<SchedulerState>();
    state->task_view.tasks = &tasks;
    SchedulerContext context;
    auto dump = [&](int owner = 0) {
        testing::internal::CaptureStderr();
        SchedulerContextTestPeer::emit(context, *state, StallDumpReport::Shutdown, 1, owner);
        return testing::internal::GetCapturedStderr();
    };

    const auto waiting = dump();
    EXPECT_NE(waiting.find("state=ASYNC_WAIT"), std::string::npos) << waiting;
    EXPECT_NE(waiting.find("scan_ready=0 scan_waiting=0 scan_running=0 scan_async_wait=1"), std::string::npos);
    storage->slot.completed_subtasks.store(1);
    const auto partial = dump();
    EXPECT_NE(partial.find("state=READY"), std::string::npos) << partial;
    EXPECT_NE(partial.find("scan_async_wait=0"), std::string::npos);
    SchedulerContextTestPeer::set_running(context, &storage->slot);
    EXPECT_EQ(dump(0).find("state=RUNNING"), std::string::npos);
    EXPECT_NE(dump(1).find("running_on=[owner_thread=1 cores=[core=3"), std::string::npos);
    const auto resolution = dump(2);
    EXPECT_NE(resolution.find("SUMMARY"), std::string::npos);
    EXPECT_EQ(resolution.find("CLUSTER"), std::string::npos);
    EXPECT_EQ(resolution.find("state=RUNNING"), std::string::npos);
    tasks.store_completed(0);
    const auto completed = dump(1);
    EXPECT_EQ(completed.find(" TASK "), std::string::npos);
    EXPECT_NE(completed.find("scan_ready=0 scan_waiting=0 scan_running=0 scan_async_wait=0"), std::string::npos);
}

TEST(SchedulerCompletionTest, NonemptyGraphWaitsForItsLastTask) {
    SchedulerContext context;
    SharedMemoryHeader header{};
    SchedulerContextTestPeer::set_completion(context, 1, 0);
    EXPECT_EQ(SchedulerContextTestPeer::check_exit(context, header), LoopAction::NONE);

    SchedulerContextTestPeer::set_completion(context, 1, 1);
    EXPECT_EQ(SchedulerContextTestPeer::check_exit(context, header), LoopAction::BREAK_LOOP);
}
