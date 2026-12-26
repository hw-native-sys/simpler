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
#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "aicpu/device_run_result_base_aicpu.h"
#include "aicpu/platform_aicpu_affinity.h"
#include "common/core_swimlane_profiling.h"
#include "common/native_invocation_evidence.h"
#include "runtime.h"
#include "runtime_core.h"
#include "scheduler/scheduler_context.h"

extern "C" int32_t aicpu_execute(Runtime *runtime);

namespace {
constexpr int kCores = 6;
std::array<std::atomic<int>, kCores> retirements{};
std::atomic<int> retirement_batches{0};
std::atomic<int> deadlines{0};
bool silent_core = false;
std::atomic<int> nonce_batches{0};
bool diagnostic_registers = false;
uint64_t diagnostic_cond = 0;
struct PausedDoorbell {
    std::promise<void> entered;
    std::promise<void> resume;
};
PausedDoorbell *paused_doorbell = nullptr;
uint64_t data_main = 0;
uint64_t diagnostic_dmb = 0;
int diagnostic_reads = 0;
bool core_swimlane_enabled = false;
std::array<const Handshake *, kCores> reports_by_physical_id{};
std::array<int, kCores> start_cursors{};
std::vector<uint32_t> core_swimlane_checkpoints;
int snapshots = 0;
std::array<int, kCores> snapshot_types{};
std::array<int, kCores> snapshot_workers{};
}  // namespace

extern "C" uint64_t get_platform_phase_base() { return 0; }
extern "C" bool is_chip_swimlane_enabled() { return true; }
extern "C" bool is_core_swimlane_enabled() { return core_swimlane_enabled; }
bool is_core_swimlane_incremental_copy_enabled() { return core_swimlane_enabled; }
void checkpoint_core_swimlane_capture(uint32_t physical_id) { core_swimlane_checkpoints.push_back(physical_id); }
void core_swimlane_task_start(uint32_t physical_id) {
    ASSERT_LT(physical_id, reports_by_physical_id.size());
    const auto *worker = reports_by_physical_id[physical_id];
    ASSERT_NE(worker, nullptr);
    EXPECT_EQ(worker->task, 0u);
    ++start_cursors[physical_id];
}

uint64_t get_platform_regs() {
    static const uint64_t regs[kCores] = {1, 2, 3, 4, 5, 6};
    return reinterpret_cast<uint64_t>(regs);
}
uint32_t platform_get_physical_cores_count() { return kCores; }
void platform_init_aicore_regs(uint64_t reg_addr) {
    ASSERT_GE(reg_addr, 1u);
    ASSERT_LE(reg_addr, kCores);
    const auto physical_id = reg_addr - 1;
    EXPECT_EQ(start_cursors[physical_id], core_swimlane_enabled ? 1 : 0);
    EXPECT_NE(reports_by_physical_id[physical_id]->task, 0u);
}

extern "C" void simpler_aicpu_core_swimlane_snapshot() { ++snapshots; }
void core_swimlane_note_worker(uint32_t physical_id, uint32_t worker_id, bool is_aic) {
    ASSERT_LT(physical_id, snapshot_types.size());
    snapshot_types[physical_id] = is_aic;
    snapshot_workers[physical_id] = worker_id;
}

uint64_t platform_aicore_exit_deadline() { return ++deadlines; }
uint32_t reg_load_acquire(const volatile uint32_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
uint64_t read_reg(uint64_t address, RegId reg) {
    if (!diagnostic_registers) return AICORE_EXITED_VALUE;
    EXPECT_EQ(address, 1u);
    ++diagnostic_reads;
    if (reg == RegId::COND) return diagnostic_cond;
    EXPECT_EQ(reg, RegId::DATA_MAIN_BASE);
    return diagnostic_dmb;
}
volatile uint32_t *get_reg_ptr(uint64_t, RegId) {
    if (paused_doorbell != nullptr) {
        paused_doorbell->entered.set_value();
        paused_doorbell->resume.get_future().wait();
    }
    return reinterpret_cast<volatile uint32_t *>(&data_main);
}
void write_reg(uint64_t, RegId, uint64_t value) { data_main = value; }
int32_t platform_retire_aicore_group(
    const AicoreExitTarget *targets, size_t count, uint64_t, bool *released, AicoreExitReadiness readiness
) {
    ++nonce_batches;
    ++retirement_batches;
    bool failed = silent_core;
    for (size_t i = 0; i < count; ++i) {
        if (readiness.ready && !readiness.ready(readiness.context, i)) {
            if (released != nullptr) released[i] = false;
            failed = true;
            continue;
        }
        if (targets[i].reg_addr == 1) data_main = AICORE_EXIT_SIGNAL;
        EXPECT_GE(targets[i].reg_addr, 1U);
        EXPECT_LE(targets[i].reg_addr, kCores);
        if (targets[i].reg_addr >= 1 && targets[i].reg_addr <= kCores) ++retirements[targets[i].reg_addr - 1];
        if (released != nullptr) released[i] = !(silent_core && targets[i].reg_addr == 1);
        EXPECT_NE(targets[i].teardown, nullptr);
        if (targets[i].teardown != nullptr && !(silent_core && targets[i].reg_addr == 1)) {
            __atomic_store_n(&targets[i].teardown->post_close_release, AICORE_POST_CLOSE_RELEASE, __ATOMIC_RELAXED);
        }
    }
    return failed ? -1 : 0;
}

class SchedulerRetirementTestPeer {
public:
    static auto prepare_token() { return SchedulerContext::PublishHandle{1, 17, 0, nullptr, TASK_TIMING_SLOT_NONE}; }
    static void publish(SchedulerContext &ctx, const SchedulerContext::PublishHandle &handle) {
        ctx.publish_task_batch(&handle, 1, 0, 0);
    }
    static void publish_orchestration(SchedulerContext &context, int total, int completed, bool done) {
        context.total_tasks_ = total;
        context.completed_tasks_.store(completed, std::memory_order_relaxed);
        context.orchestrator_done_.store(done, std::memory_order_release);
    }
    static LoopAction check_exit(SchedulerContext &context, SharedMemoryHeader &header, Runtime *runtime) {
        int32_t count = -1;
        return context.handle_orchestrator_exit(0, &header, runtime, count);
    }
    static int32_t deadline(SchedulerContext &context, SharedMemoryHeader &header, Runtime *runtime) {
        return context.handle_timeout_exit(1, &header, runtime, 42, 0);
    }
    static void open_cores(SchedulerContext &context) {
        for (int i = 0; i < kCores; ++i)
            context.core_exec_states_[i].reg_addr = i + 1;
    }
    static uint64_t reg_addr(const SchedulerContext &context, int worker) {
        return context.core_exec_states_[worker].reg_addr;
    }
    static void start_assignment(SchedulerContext &context, int owner) { context.core_trackers_[owner].init(1); }
    static bool fatal(const SchedulerContext &context) { return context.fatal_shutdown_started_.load(); }
    static void fail_handshake(SchedulerContext &context) { context.handshake_failed_.store(true); }
    static void set_core_types(SchedulerContext &context) {
        for (int i = 0; i < kCores; ++i) {
            context.core_type_compact_[i] = static_cast<uint8_t>(i < 2 ? CoreType::AIC : CoreType::AIV);
        }
    }
    static void configure_diagnostic(
        SchedulerContext &context, ChipTaskSlotState *running, int32_t running_token, int32_t pending_token,
        bool busy = true
    ) {
        auto &tracker = context.core_trackers_[0];
        tracker.init(1);
        tracker.set_cluster(0, 0, 1, 2);
        if (busy) tracker.change_core_state(0);
        auto &core = context.core_exec_states_[0];
        core.reg_addr = 1;
        core.running_slot_state = running;
        core.running_subslot = SubtaskSlot::AIC;
        core.running_reg_task_id = running_token;
        core.pending_reg_task_id = pending_token;
        // A raw-token snapshot does not inspect pending task memory.
        core.pending_slot_state = reinterpret_cast<ChipTaskSlotState *>(uintptr_t{1});
    }
    static void log_diagnostic(SchedulerContext &context) {
        context.log_stall_diagnostics(0, 42, StallDumpReport::Shutdown);
    }
};

class SchedulerRetirement : public testing::Test {
protected:
    std::unique_ptr<SchedulerContext> context = std::make_unique<SchedulerContext>();
    std::unique_ptr<Runtime> runtime = std::make_unique<Runtime>();

    void SetUp() override {
        nonce_batches = 0;
        retirement_batches = 0;
        deadlines = 0;
        silent_core = false;
        diagnostic_registers = false;
        diagnostic_reads = 0;
        core_swimlane_enabled = false;
        reports_by_physical_id.fill(nullptr);
        start_cursors.fill(0);
        core_swimlane_checkpoints.clear();
        snapshots = 0;
        snapshot_types.fill(-1);
        snapshot_workers.fill(-1);
        for (auto &count : retirements)
            count.store(0);
        runtime->dev.worker_count = kCores;
        runtime->dev.serial_orch_sched = false;
        ASSERT_EQ(context->pre_handshake_init(runtime.get(), 3, 2, 0), 0);
    }
    Handshake *open_assigned_cores() {
        SchedulerRetirementTestPeer::open_cores(*context);
        context->assign_own_clusters(0);
        context->assign_own_clusters(1);
        auto *workers = runtime->get_workers();
        for (int i = 0; i < kCores; ++i)
            workers[i].aicore_done = i + 1;
        return workers;
    }
    void expect_once() {
        for (int i = 0; i < kCores; ++i)
            EXPECT_EQ(retirements[i].load(), 1) << "core " << i;
    }
};

class SchedulerHandshakeCursors : public SchedulerRetirement,
                                  public testing::WithParamInterface<bool> {
protected:
    std::array<uint64_t, kCores> regs{};
    void handshake(bool invalid) {
        auto *workers = runtime->get_workers();
        for (int i = 0; i < kCores; ++i) {
            const auto physical_id = kCores - 1 - i;
            regs[physical_id] = physical_id + 1;
            workers[i].physical_core_id = physical_id;
            workers[i].aicore_done = i + 1;
            workers[i].task = 0;
            reports_by_physical_id[physical_id] = &workers[i];
        }
        // An out-of-range report has no usable physical identity. Its window must remain closed.
        if (invalid) workers[0].physical_core_id = kCores;
        core_swimlane_enabled = true;
        ASSERT_EQ(context->pre_handshake_init(runtime.get(), 3, 2, reinterpret_cast<uint64_t>(regs.data())), 0);
        for (int owner = 0; owner < 2; ++owner) {
            if (GetParam()) {
                context->handshake_owned_clusters(runtime.get(), owner, 2);
            } else {
                context->handshake_partition(runtime.get(), owner, 2);
            }
        }
    }
};

TEST_P(SchedulerHandshakeCursors, EachCheckpointVisitsOnlyItsOwnersPhysicalCores) {
    handshake(false);
    ASSERT_FALSE(context->handshake_failed());
    context->assign_own_clusters(0);
    context->assign_own_clusters(1);
    context->checkpoint_core_swimlane_partition(0);
    EXPECT_EQ(core_swimlane_checkpoints, (std::vector<uint32_t>{5, 3, 2}));
    core_swimlane_checkpoints.clear();
    context->checkpoint_core_swimlane_partition(1);
    EXPECT_EQ(core_swimlane_checkpoints, (std::vector<uint32_t>{4, 1, 0}));
}

TEST_P(SchedulerHandshakeCursors, OnlyAcceptedPhysicalWorkersSampleBeforePayloadPublication) {
    handshake(true);
    const auto *workers = runtime->get_workers();
    EXPECT_TRUE(context->handshake_failed());
    EXPECT_EQ(workers[0].task, 0u);
    for (int physical_id = 0; physical_id < kCores; ++physical_id)
        EXPECT_EQ(start_cursors[physical_id], physical_id == kCores - 1 ? 0 : 1);
}

TEST_P(SchedulerHandshakeCursors, ReplayWaitsForNewReportsAtTheSameAddress) {
    const bool owned = GetParam();
    runtime->dev.serial_orch_sched = !owned;
    std::array<uint64_t, kCores> regs{};
    auto *workers = runtime->get_workers();
    for (int replay = 0; replay < 2; ++replay) {
        SCOPED_TRACE(replay);
        const auto physical_id = [replay](int i) {
            return replay == 0 ? i : kCores - 1 - i;
        };
        ASSERT_EQ(context->pre_handshake_init(runtime.get(), 3, 2, reinterpret_cast<uint64_t>(regs.data())), 0);
        for (int i = 0; i < kCores; ++i) {
            // The next Core has not started yet. A captured launch reuses the previous report storage.
            ASSERT_FALSE(aicore_report_accepted(&workers[i])) << "worker " << i;
            const int id = physical_id(i);
            regs[id] = id + 1;
            reports_by_physical_id[id] = &workers[i];
            workers[i].physical_core_id = id;
            workers[i].core_type = i < 2 ? CoreType::AIC : CoreType::AIV;
            workers[i].aicore_done = i + 1;
        }
        if (owned) {
            for (int owner = 0; owner < 2; ++owner) {
                context->handshake_owned_clusters(runtime.get(), owner, 2);
                context->assign_own_clusters(owner);
            }
        } else {
            for (int thread = 0; thread < 3; ++thread)
                context->handshake_partition(runtime.get(), thread, 3);
            ASSERT_EQ(context->post_handshake_init(runtime.get()), 0);
        }
        ASSERT_FALSE(context->handshake_failed());
        for (int i = 0; i < kCores; ++i) {
            EXPECT_EQ(SchedulerRetirementTestPeer::reg_addr(*context, i), regs[physical_id(i)]);
        }
        ASSERT_EQ(context->shutdown(0), 0);
        ASSERT_EQ(context->shutdown(1), 0);
        for (int i = 0; i < kCores; ++i) {
            EXPECT_EQ(workers[i].aicore_done, 0u);
        }
        context->deinit();
    }
}

INSTANTIATE_TEST_SUITE_P(ContiguousAndOwnedClusters, SchedulerHandshakeCursors, testing::Bool());

TEST_F(SchedulerRetirement, StallSnapshotPreservesDualSlotRegisterIdentity) {
    struct Observation {
        int32_t token;
        int32_t state;
        int32_t pending;
        const char *match;
    };
    const Observation observations[] = {
        {41, TASK_FIN_STATE, 42, "running"},
        {42, TASK_ACK_STATE, 42, "pending"},
        {42, TASK_FIN_STATE, 42, "pending"},
        {41, TASK_ACK_STATE, 42, "running"},
        {99, TASK_ACK_STATE, 42, "other"},
        {99, TASK_FIN_STATE, 42, "other"},
        {41, TASK_FIN_STATE, AICPU_TASK_INVALID, "running"},
        {AICPU_TASK_INVALID, TASK_FIN_STATE, AICPU_TASK_INVALID, "other"},
    };
    TaskDescriptor task{};
    task.task_id = TaskId::make(3, 67);
    task.kernel_id[0] = 25;
    ChipTaskSlotState slot{};
    slot.task = &task;
    diagnostic_registers = true;
    diagnostic_dmb = 42;
    for (const auto &observation : observations) {
        SCOPED_TRACE(observation.token);
        SchedulerRetirementTestPeer::configure_diagnostic(*context, &slot, 41, observation.pending);
        diagnostic_cond =
            observation.state == TASK_ACK_STATE ? MAKE_ACK_VALUE(observation.token) : MAKE_FIN_VALUE(observation.token);
        testing::internal::CaptureStderr();
        SchedulerRetirementTestPeer::log_diagnostic(*context);
        const std::string output = testing::internal::GetCapturedStderr();
        EXPECT_EQ(output.find("ANOMALY"), std::string::npos);
        EXPECT_NE(
            output.find(observation.state == TASK_ACK_STATE ? "cond_reg_state=ack" : "cond_reg_state=fin"),
            std::string::npos
        );
        EXPECT_NE(output.find("cond_tok=" + std::to_string(EXTRACT_TASK_ID(diagnostic_cond))), std::string::npos);
        EXPECT_NE(output.find("running_tok=41 pending_tok=" + std::to_string(observation.pending)), std::string::npos);
        EXPECT_NE(output.find(std::string("cond_match=") + observation.match), std::string::npos);
        EXPECT_NE(output.find("dmb_low=0x2a"), std::string::npos);
        EXPECT_NE(output.find("snapshot=best_effort"), std::string::npos);
    }
}

TEST_F(SchedulerRetirement, StallSnapshotKeepsMissingMetadataAndWideRegisterValues) {
    SchedulerRetirementTestPeer::configure_diagnostic(*context, nullptr, INT32_MAX - 1, INT32_MAX - 2);
    diagnostic_registers = true;
    diagnostic_cond = UINT32_MAX;
    diagnostic_dmb = UINT32_MAX;
    testing::internal::CaptureStderr();
    SchedulerRetirementTestPeer::log_diagnostic(*context);
    const std::string output = testing::internal::GetCapturedStderr();
    EXPECT_NE(output.find("kernel=-1 task=0x"), std::string::npos);
    EXPECT_NE(output.find("cond_raw=0xffffffff"), std::string::npos);
    EXPECT_NE(output.find("running_tok=2147483646 pending_tok=2147483645"), std::string::npos);
    EXPECT_NE(output.find("cond_match=other dmb_low=0xffffffff)"), std::string::npos);
    EXPECT_EQ(diagnostic_reads, 2);
}

TEST_F(SchedulerRetirement, IdleStallSnapshotDoesNotReadRegisters) {
    SchedulerRetirementTestPeer::configure_diagnostic(*context, nullptr, AICPU_TASK_INVALID, AICPU_TASK_INVALID, false);
    diagnostic_registers = true;
    testing::internal::CaptureStderr();
    SchedulerRetirementTestPeer::log_diagnostic(*context);
    const std::string output = testing::internal::GetCapturedStderr();
    EXPECT_NE(output.find("core0(idle)"), std::string::npos);
    EXPECT_EQ(diagnostic_reads, 0);
}

TEST_F(SchedulerRetirement, RetirementRejectsPreparedTaskAndPreviouslyClaimedDoorbell) {
    SchedulerRetirementTestPeer::open_cores(*context);
    context->assign_own_clusters(0);
    context->assign_own_clusters(1);
    auto rt = std::make_unique<RuntimeContext>();
    context->bind_runtime(rt.get());
    const auto prepared = SchedulerRetirementTestPeer::prepare_token();
    data_main = 0;
    SchedulerRetirementTestPeer::publish(*context, prepared);
    EXPECT_EQ(data_main, 17u);
    EXPECT_TRUE(rt->scheduler.ring_claimed_local_doorbell(1, 0, 1, 17));
    EXPECT_EQ(data_main, (17ULL << 32) | 17);
    ASSERT_EQ(context->retire_all_cores(), 0);
    SchedulerRetirementTestPeer::publish(*context, prepared);
    EXPECT_EQ(data_main, AICORE_EXIT_SIGNAL);
    EXPECT_FALSE(rt->scheduler.ring_claimed_local_doorbell(1, 0, 1, 17));
    EXPECT_EQ(data_main, AICORE_EXIT_SIGNAL);
}

TEST_F(SchedulerRetirement, PausedDoorbellDoesNotPreventPeerRetirement) {
    SchedulerRetirementTestPeer::open_cores(*context);
    context->assign_own_clusters(0);
    context->assign_own_clusters(1);
    auto rt = std::make_unique<RuntimeContext>();
    context->bind_runtime(rt.get());
    PausedDoorbell paused;
    paused_doorbell = &paused;
    auto entered = paused.entered.get_future();
    auto writer = std::async(std::launch::async, [&] {
        return rt->scheduler.ring_claimed_local_doorbell(1, 0, 1, 17);
    });
    EXPECT_EQ(entered.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    auto retire = std::async(std::launch::async, [&] {
        return context->retire_all_cores();
    });
    // The platform stub expires the deadline in one sweep while the writer is paused.
    EXPECT_EQ(retire.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    paused.resume.set_value();
    EXPECT_TRUE(writer.get());
    EXPECT_EQ(retire.get(), -1);
    paused_doorbell = nullptr;
    EXPECT_EQ(context->retirement_error(), -1);
    EXPECT_EQ(deadlines.load(), 1);
    for (int i = 0; i < kCores; ++i)
        EXPECT_EQ(retirements[i].load(), i == 0 ? 0 : 1);
    EXPECT_EQ(data_main, (17ULL << 32) | 17);
    EXPECT_FALSE(rt->scheduler.ring_claimed_local_doorbell(1, 0, 1, 18));
}

TEST_F(SchedulerRetirement, EmergencyUsesOneBatchAndDeadlineAcrossOwners) {
    auto *workers = open_assigned_cores();
    silent_core = true;
    EXPECT_EQ(context->retire_all_cores(), -1);
    for (int i = 0; i < kCores; ++i)
        EXPECT_EQ(workers[i].aicore_done, i == 0 ? 1u : 0u) << "worker " << i;
    expect_once();
    EXPECT_EQ(retirement_batches.load(), 1);
    EXPECT_EQ(deadlines.load(), 1);
}

TEST_F(SchedulerRetirement, EmergencyRetirementErrorSurvivesLaterEmptySweepUntilNextRun) {
    SchedulerRetirementTestPeer::open_cores(*context);
    context->assign_own_clusters(0);
    context->assign_own_clusters(1);
    silent_core = true;
    context->abort_and_shutdown(runtime.get());
    EXPECT_EQ(context->retire_all_cores(), 0);
    EXPECT_EQ(context->retirement_error(), -1);
    ASSERT_EQ(context->pre_handshake_init(runtime.get(), 3, 2, 0), 0);
    EXPECT_EQ(context->retirement_error(), 0);
}

TEST_F(SchedulerRetirement, OverlappingCoreSetsAreClaimedIndependently) {
    auto *workers = open_assigned_cores();
    const int32_t subset[] = {0, 3, 0};
    EXPECT_EQ(context->retire_cores(subset, 3), 0);
    for (int i = 0; i < kCores; ++i)
        EXPECT_EQ(workers[i].aicore_done, (i == 0 || i == 3) ? 0u : i + 1u) << "worker " << i;
    EXPECT_EQ(context->retire_all_cores(), 0);
    expect_once();
    EXPECT_EQ(retirement_batches.load(), 2);
}

TEST_F(SchedulerRetirement, NewGenerationClearsEveryReturnGateBeforePublication) {
    SchedulerRetirementTestPeer::open_cores(*context);
    context->assign_own_clusters(0);
    context->assign_own_clusters(1);
    ASSERT_EQ(context->retire_all_cores(), 0);
    for (int i = 0; i < kCores; ++i)
        ASSERT_EQ(runtime->get_teardown_gates()[i].post_close_release, AICORE_POST_CLOSE_RELEASE);
    context->deinit();
    ASSERT_EQ(context->pre_handshake_init(runtime.get(), 3, 2, 0), 0);
    for (int i = 0; i < kCores; ++i)
        EXPECT_EQ(runtime->get_teardown_gates()[i].post_close_release, 0U);
}

TEST_F(SchedulerRetirement, OrchestrationSetupFailureReleasesPeersForPerThreadRetirement) {
    SchedulerRetirementTestPeer::open_cores(*context);
    context->assign_own_clusters(0);
    context->assign_own_clusters(1);
    std::atomic<bool> ready{false};
    context->handle_failure(runtime.get(), 2, simpler::tmr::OrchestrationSetupFailure{ready});
    EXPECT_TRUE(ready.load(std::memory_order_acquire));
    EXPECT_FALSE(context->is_completed());
    EXPECT_FALSE(SchedulerRetirementTestPeer::fatal(*context));
    EXPECT_EQ(retirement_batches.load(), 0);
    EXPECT_EQ(context->shutdown(0), 0);
    EXPECT_EQ(context->shutdown(1), 0);
    expect_once();
}

TEST_F(SchedulerRetirement, SetupFailureCannotPublishThePreviousRunsHeader) {
    runtime->set_aicpu_thread_num(1);
    runtime->set_active_callable_id(-1);  // Reject the invocation before shared memory reset.
    auto *workers = runtime->get_workers();
    for (int i = 0; i < kCores; ++i) {
        reports_by_physical_id[i] = &workers[i];
        workers[i].physical_core_id = i;
        workers[i].core_type = i < 2 ? CoreType::AIC : CoreType::AIV;
        workers[i].aicore_done = i + 1;
    }
    SharedMemoryHeader previous{};
    previous.orch_error_code.store(SIMPLER_ERROR_EXPLICIT_ORCH_FATAL);
    runtime->set_gm_sm_ptr(&previous);

    NativeInvocationResultStorage storage{};
    ASSERT_EQ(aicpu_begin_native_invocation(1, reinterpret_cast<uint64_t>(&storage)), 0);
    int32_t affinity_index = 0;
    ASSERT_EQ(platform_aicpu_affinity_bind_thread(&affinity_index), 0);
    aicpu_reset_execution_entry();
    const auto rc = aicpu_execute(runtime.get());
    EXPECT_EQ(platform_aicpu_affinity_bind_thread(nullptr), 0);
    EXPECT_EQ(rc, -1);
    // A neutral callback status keeps a missing runtime handoff observable.
    EXPECT_EQ(aicpu_finish_native_invocation(0, 0), -1);

    const auto result = device_run_result_terminal(storage.result);
    EXPECT_EQ(result.state, DeviceRunTerminalState::Failed);
    EXPECT_EQ(result.code, -1);
    EXPECT_EQ(result.source, DeviceRunCodeSource::ThreadRc);
    EXPECT_EQ(storage.result.payload_bytes, 0U);
    EXPECT_EQ(previous.orch_error_code.load(), SIMPLER_ERROR_EXPLICIT_ORCH_FATAL);
}

TEST_F(SchedulerRetirement, SharedOrchestratorErrorRetiresOnceAndSurvivesParticipantShutdown) {
    SchedulerRetirementTestPeer::open_cores(*context);
    context->assign_own_clusters(0);
    context->assign_own_clusters(1);
    auto header = std::make_unique<SharedMemoryHeader>();
    header->orch_error_code.store(SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_EQ(SchedulerRetirementTestPeer::check_exit(*context, *header, runtime.get()), LoopAction::BREAK_LOOP);
    EXPECT_TRUE(SchedulerRetirementTestPeer::fatal(*context));
    EXPECT_EQ(retirement_batches.load(), 1);
    EXPECT_EQ(context->shutdown(0), 0);
    EXPECT_EQ(context->shutdown(1), 0);
    EXPECT_EQ(retirement_batches.load(), 1);
    expect_once();
    EXPECT_EQ(header->orch_error_code.load(), SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_EQ(header->sched_error_code.load(), SIMPLER_ERROR_NONE);
}

TEST_F(SchedulerRetirement, PeerDeadlineUsesFirstReportersTimeoutAndOwnDispatchRecords) {
    open_assigned_cores();
    auto header = std::make_unique<SharedMemoryHeader>();
    // Thread 0 has reported the timeout but has not yet claimed shutdown.
    ASSERT_TRUE(latch_scheduler_error(header.get(), 0, SIMPLER_ERROR_SCHEDULER_TIMEOUT));
    header->sched_stall_detail.store(SIMPLER_STALL_DETAIL_RUNNING_STALLED);
    testing::internal::CaptureStderr();
    const int32_t rc = SchedulerRetirementTestPeer::deadline(*context, *header, runtime.get());
    const std::string output = testing::internal::GetCapturedStderr();
    EXPECT_EQ(rc, -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_NE(output.find("trigger_thread=1 reason=scheduler_timeout idle_iterations=42"), std::string::npos);
    EXPECT_NE(output.find("[STALL thread=1] publication_records=owner_local"), std::string::npos);
    EXPECT_EQ(header->sched_error_thread.load(), 0);
    EXPECT_EQ(header->sched_error_bitmap.load(), 3U);
    EXPECT_EQ(header->sched_stall_detail.load(), SIMPLER_STALL_DETAIL_RUNNING_STALLED);
    expect_once();
}

TEST_F(SchedulerRetirement, ConcurrentOrchestrationErrorLeavesLatchedTimeoutDumpToScheduler) {
    open_assigned_cores();
    auto rt = std::make_unique<RuntimeContext>();
    auto header = std::make_unique<SharedMemoryHeader>();
    rt->scheduler.sm_header = header.get();
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; ++r)
        rt->scheduler.ring_sched_states[r].ring = &header->rings[r];
    context->bind_runtime(rt.get());
    ASSERT_TRUE(latch_scheduler_error(header.get(), 0, SIMPLER_ERROR_SCHEDULER_TIMEOUT));
    header->orch_error_code.store(SIMPLER_ERROR_INVALID_ARGS);
    context->on_orchestration_done(runtime.get(), rt.get(), 2, 1);
    EXPECT_FALSE(context->is_completed());
    EXPECT_EQ(retirement_batches.load(), 0);
    testing::internal::CaptureStderr();
    const int32_t rc = SchedulerRetirementTestPeer::deadline(*context, *header, runtime.get());
    const std::string output = testing::internal::GetCapturedStderr();
    EXPECT_NE(output.find("trigger_thread=1 reason=scheduler_timeout"), std::string::npos);
    EXPECT_EQ(rc, -SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_EQ(header->sched_error_code.load(), SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(header->sched_error_thread.load(), 0);
    expect_once();
}

TEST_F(SchedulerRetirement, EmergencyBeforeInitializationRetiresLateCores) {
    context->abort_and_shutdown(runtime.get());
    ASSERT_TRUE(context->is_completed());
    ASSERT_TRUE(SchedulerRetirementTestPeer::fatal(*context));
    SchedulerRetirementTestPeer::open_cores(*context);
    context->assign_own_clusters(0);
    context->assign_own_clusters(1);
    // Failed init need not reach run()/shutdown(): assignment must honor the request.
    expect_once();
    EXPECT_EQ(context->shutdown(0), 0);
    EXPECT_EQ(context->shutdown(1), 0);
    expect_once();
}

TEST_F(SchedulerRetirement, FailedEmergencyRetirementBlocksTerminalSnapshot) {
    SchedulerRetirementTestPeer::open_cores(*context);
    context->assign_own_clusters(0);
    context->assign_own_clusters(1);
    silent_core = true;

    context->abort_and_shutdown(runtime.get());

    EXPECT_EQ(context->shutdown(0), 0);
    EXPECT_EQ(context->shutdown(1), 0);
    EXPECT_FALSE(context->snapshot_retired_core_swimlane(*runtime));
    EXPECT_EQ(snapshots, 0);
    expect_once();
}

TEST_F(SchedulerRetirement, RetirementProofRequiresEveryCoreAcknowledgement) {
    SchedulerRetirementTestPeer::open_cores(*context);
    context->assign_own_clusters(0);
    context->assign_own_clusters(1);
    for (int i = 0; i < kCores; ++i) {
        runtime->get_workers()[i].physical_core_id = kCores - 1 - i;
        runtime->get_workers()[i].core_type = i % 3 == 0 ? CoreType::AIC : CoreType::AIV;
    }
    EXPECT_FALSE(context->snapshot_retired_core_swimlane(*runtime));
    ASSERT_EQ(context->shutdown(0), 0);
    EXPECT_FALSE(context->snapshot_retired_core_swimlane(*runtime));
    ASSERT_EQ(context->shutdown(1), 0);
    EXPECT_EQ(snapshots, 0);
    EXPECT_TRUE(context->snapshot_retired_core_swimlane(*runtime));
    EXPECT_EQ(snapshots, 1);
    EXPECT_EQ(snapshot_types, (std::array<int, kCores>{0, 0, 1, 0, 0, 1}));
    EXPECT_EQ(snapshot_workers, (std::array<int, kCores>{5, 4, 3, 2, 1, 0}));

    context->deinit();
    ASSERT_EQ(context->pre_handshake_init(runtime.get(), 3, 2, 0), 0);
    EXPECT_FALSE(context->snapshot_retired_core_swimlane(*runtime));
    ASSERT_EQ(context->shutdown(0), 0);
    EXPECT_FALSE(context->snapshot_retired_core_swimlane(*runtime));
}

TEST_F(SchedulerRetirement, OrdinaryShutdownDoesNotTouchSampler) {
    SchedulerRetirementTestPeer::open_cores(*context);
    context->assign_own_clusters(0);
    context->assign_own_clusters(1);

    EXPECT_EQ(context->shutdown(0), 0);
    EXPECT_EQ(context->shutdown(1), 0);
    EXPECT_EQ(snapshots, 0);
    EXPECT_EQ(snapshot_types, (std::array<int, kCores>{-1, -1, -1, -1, -1, -1}));
    expect_once();
}

TEST_F(SchedulerRetirement, EmergencyDoesNotReadPartiallyAssignedTrackers) {
    SchedulerRetirementTestPeer::open_cores(*context);
    SchedulerRetirementTestPeer::start_assignment(*context, 1);
    context->abort_and_shutdown(runtime.get());
    for (auto &count : retirements)
        EXPECT_EQ(count.load(), 0);
    context->assign_own_clusters(0);
    context->assign_own_clusters(1);
    expect_once();
}

TEST_F(SchedulerRetirement, NormalAndEmergencyRetireEachReadyCoreOnce) {
    SchedulerRetirementTestPeer::open_cores(*context);
    context->assign_own_clusters(0);
    context->assign_own_clusters(1);
    std::thread normal([&] {
        context->shutdown(0);
    });
    std::thread emergency([&] {
        context->abort_and_shutdown(runtime.get());
    });
    context->shutdown(1);
    normal.join();
    emergency.join();
    expect_once();
}

TEST_F(SchedulerRetirement, AssignmentAndEmergencyCanPublishConcurrently) {
    SchedulerRetirementTestPeer::open_cores(*context);
    std::thread first([&] {
        context->assign_own_clusters(0);
    });
    std::thread second([&] {
        context->assign_own_clusters(1);
    });
    context->abort_and_shutdown(runtime.get());
    first.join();
    second.join();
    expect_once();
}

TEST_F(SchedulerRetirement, SerialHandshakeFailureUsesOneFallbackOwner) {
    runtime->dev.serial_orch_sched = true;
    ASSERT_EQ(context->pre_handshake_init(runtime.get(), 3, 2, 0), 0);
    SchedulerRetirementTestPeer::open_cores(*context);
    SchedulerRetirementTestPeer::fail_handshake(*context);
    EXPECT_EQ(context->post_handshake_init(runtime.get()), -1);
    expect_once();
    context->retire_all_cores();
    expect_once();
}

TEST_F(SchedulerRetirement, SerialInitializationPublishesAssignedGroups) {
    runtime->dev.serial_orch_sched = true;
    ASSERT_EQ(context->pre_handshake_init(runtime.get(), 3, 2, 0), 0);
    SchedulerRetirementTestPeer::open_cores(*context);
    SchedulerRetirementTestPeer::set_core_types(*context);
    ASSERT_EQ(context->post_handshake_init(runtime.get()), 0);
    context->shutdown(0);
    context->shutdown(1);
    context->shutdown(2);
    expect_once();
}

TEST_F(SchedulerRetirement, NewGenerationDoesNotInheritPendingRetirement) {
    context->abort_and_shutdown(runtime.get());
    context->deinit();
    ASSERT_EQ(context->pre_handshake_init(runtime.get(), 3, 2, 0), 0);
    SchedulerRetirementTestPeer::open_cores(*context);
    context->assign_own_clusters(0);
    context->assign_own_clusters(1);
    for (auto &count : retirements)
        EXPECT_EQ(count.load(), 0);
    EXPECT_FALSE(context->is_completed());
    EXPECT_FALSE(SchedulerRetirementTestPeer::fatal(*context));
    context->shutdown(0);
    context->shutdown(1);
    expect_once();
}

TEST_F(SchedulerRetirement, CompletionObserverSeesFatalPublication) {
    std::thread emergency([&] {
        context->abort_and_shutdown(runtime.get());
    });
    while (!context->is_completed()) {}
    EXPECT_TRUE(SchedulerRetirementTestPeer::fatal(*context));
    emergency.join();
}

// Claim is per core, not per caller: concurrent calls naming arbitrary
// overlapping sets must each win only the cores no other call has claimed. A
// per-caller claim lets two overlapping callers both retire a shared core, which
// shows up below as a count above 1 for that core.
TEST_F(SchedulerRetirement, ConcurrentOverlappingSetsClaimEachCoreOnce) {
    SchedulerRetirementTestPeer::open_cores(*context);
    context->assign_own_clusters(0);
    context->assign_own_clusters(1);

    const int32_t sets[][6] = {
        {0, 1, 2, 3, 4, 5}, {5, 4, 3, 2, 1, 0}, {0, 2, 4, 0, 2, 4}, {1, 3, 5, 1, 3, 5}, {2, 3, 0, 5, 4, 1},
    };
    constexpr int kCallers = static_cast<int>(sizeof(sets) / sizeof(sets[0]));

    // A start line, so the calls contend on the per-core claim instead of being
    // serialized by thread creation order.
    std::atomic<bool> go{false};
    std::array<std::thread, kCallers> callers;
    for (int t = 0; t < kCallers; ++t) {
        callers[t] = std::thread([&, t] {
            while (!go.load(std::memory_order_acquire))
                std::this_thread::yield();
            context->retire_cores(sets[t], 6);
        });
    }
    go.store(true, std::memory_order_release);
    for (auto &caller : callers)
        caller.join();

    // Exactly once per core is the property: a bare total would hide a double
    // claim offset by a miss.
    expect_once();
}

TEST_F(SchedulerRetirement, EmptyGraphCompletesOnlyAfterOrchestrationPublication) {
    auto header = std::make_unique<SharedMemoryHeader>();
    SchedulerRetirementTestPeer::publish_orchestration(*context, 0, 0, false);
    EXPECT_EQ(SchedulerRetirementTestPeer::check_exit(*context, *header, runtime.get()), LoopAction::NONE);
    SchedulerRetirementTestPeer::publish_orchestration(*context, 0, 0, true);
    EXPECT_EQ(SchedulerRetirementTestPeer::check_exit(*context, *header, runtime.get()), LoopAction::BREAK_LOOP);
    EXPECT_EQ(SchedulerRetirementTestPeer::check_exit(*context, *header, runtime.get()), LoopAction::BREAK_LOOP);
    EXPECT_FALSE(SchedulerRetirementTestPeer::fatal(*context));
}

TEST_F(SchedulerRetirement, NonemptyGraphStillWaitsForItsLastTask) {
    auto header = std::make_unique<SharedMemoryHeader>();
    SchedulerRetirementTestPeer::publish_orchestration(*context, 1, 0, true);
    EXPECT_EQ(SchedulerRetirementTestPeer::check_exit(*context, *header, runtime.get()), LoopAction::NONE);
    SchedulerRetirementTestPeer::publish_orchestration(*context, 1, 1, true);
    EXPECT_EQ(SchedulerRetirementTestPeer::check_exit(*context, *header, runtime.get()), LoopAction::BREAK_LOOP);
}

TEST_F(SchedulerRetirement, InitializationClearsRequestAndReleaseForEveryCore) {
    for (int i = 0; i < kCores; ++i) {
        auto &control = runtime->get_teardown_gates()[i];
        control.post_close_release = AICORE_POST_CLOSE_RELEASE;
        control.exit_request = 9;
    }
    ASSERT_EQ(context->pre_handshake_init(runtime.get(), 3, 2, 0), 0);
    for (int i = 0; i < kCores; ++i) {
        const auto &control = runtime->get_teardown_gates()[i];
        EXPECT_EQ(control.post_close_release, 0u);
        EXPECT_EQ(control.exit_request, 0u);
    }
}

TEST_F(SchedulerRetirement, NativeRetirementUsesNonceAfterAssignment) {
    SchedulerRetirementTestPeer::open_cores(*context);
    context->assign_own_clusters(0);
    context->assign_own_clusters(1);
    EXPECT_EQ(context->retire_all_cores(), 0);
    expect_once();
    EXPECT_EQ(nonce_batches.load(), 1);
}

TEST_F(SchedulerRetirement, UnstampedRetirementUsesNonce) {
    SchedulerRetirementTestPeer::open_cores(*context);
    context->assign_own_clusters(0);
    context->assign_own_clusters(1);
    EXPECT_EQ(context->retire_all_cores(), 0);
    expect_once();
    EXPECT_EQ(nonce_batches.load(), 1);
}
