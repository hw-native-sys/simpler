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
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "common/runtime_phase.h"
#include "common/args_dump.h"
#include "common/core_swimlane_profiling.h"
#include "aicore_lifecycle.h"
#include "aicpu/device_time.h"
#include "aicpu/platform_regs.h"
#include "aicpu/pmu_collector_aicpu.h"
#include "host_build_graph/runtime_status.h"
#include "host_build_graph/shared_memory.h"
#include "runtime.h"
#include "scheduler/wire_types.h"
#include "scheduler_timeout.h"
#include "supervisor.h"

// The register-layer tests exercise the real ACK, close, read-back, drain and
// release sequence. This seam verifies that the HBG lifecycle passes the real
// per-core gate on normal shutdown and failed startup.
namespace {
struct RetireCall {
    std::vector<uint64_t> addrs;
    std::vector<AicoreTeardownControl *> gates;
};

struct HandshakeRetireCall {
    uint32_t expected_exit_signal{0};
    uint64_t deadline{0};
    bool has_poll_fn{false};
    std::vector<const volatile uint32_t *> acks;
    std::vector<AicoreTeardownControl *> gates;
};

std::vector<RetireCall> retire_calls;
std::vector<HandshakeRetireCall> handshake_retire_calls;
std::vector<uint64_t> exit_signals;
int32_t retirement_result = 0;
uint64_t released_despite_failure = 0;
int32_t handshake_retirement_result = 0;
const volatile uint32_t *handshake_released_despite_failure = nullptr;
Runtime *observed_retirement_runtime = nullptr;
std::mutex retire_mutex;
int scheduler_timeout_ms = 0;
bool core_swimlane_enabled = false;
std::vector<uint32_t> core_swimlane_starts;
std::vector<uint32_t> core_swimlane_checkpoints;
std::vector<CoreType> core_swimlane_types;
std::vector<uint32_t> core_swimlane_workers;
size_t starts_at_notification = 0;
int core_swimlane_snapshots = 0;
bool dump_enabled = false;
uint64_t dump_base = 0;
std::array<uint64_t, PLATFORM_MAX_CORES> pmu_registers{};
uint32_t register_reads = 0;
uint32_t register_writes = 0;
int32_t dump_initializations = 0;
std::vector<int> dump_flushes;
std::vector<int> dump_closes;
uint32_t physical_cores_count_override = 3;
uint64_t phase_base = 0;
uint64_t phase_clock = 0;
uint64_t retry_ack_cycle = 0;
uint64_t release_cycle = 0;
int phase_clock_reads = 0;
}  // namespace

uint32_t platform_get_physical_cores_count() { return physical_cores_count_override; }
extern "C" uint64_t get_platform_phase_base() { return phase_base; }
uint64_t get_sys_cnt_aicpu() {
    if (phase_base == 0) return sys_cnt_now_ticks();
    ++phase_clock_reads;
    return phase_clock;
}

uint32_t platform_cluster_from_core_id(uint32_t core_id, uint32_t launch_clusters) {
    if (physical_cores_count_override > 3U) {
        constexpr uint32_t kLanesPerDie = PLATFORM_AICORE_PER_DIE * PLATFORM_CORES_PER_BLOCKDIM;
        if (core_id >= PLATFORM_NUM_DIES * kLanesPerDie) return UINT32_MAX;
        const uint32_t local = core_id % kLanesPerDie;
        const uint32_t cluster = local < PLATFORM_AICORE_PER_DIE ?
                                     local :
                                     (local - PLATFORM_AICORE_PER_DIE) / PLATFORM_AIV_CORES_PER_BLOCKDIM;
        return (core_id / kLanesPerDie) * PLATFORM_AICORE_PER_DIE + cluster;
    }
    if (launch_clusters > PLATFORM_MAX_BLOCKDIM || core_id >= launch_clusters * PLATFORM_CORES_PER_BLOCKDIM)
        return UINT32_MAX;
    return core_id < launch_clusters ? core_id : (core_id - launch_clusters) / PLATFORM_AIV_CORES_PER_BLOCKDIM;
}

uint64_t platform_aicore_exit_deadline() { return std::numeric_limits<uint64_t>::max(); }

int32_t platform_retire_aicore_group(
    const AicoreExitTarget *targets, size_t count, uint64_t, bool *released, AicoreExitReadiness
) {
    RetireCall call;
    for (size_t i = 0; i < count; ++i) {
        call.addrs.push_back(targets[i].reg_addr);
        call.gates.push_back(targets[i].teardown);
        if (observed_retirement_runtime != nullptr) {
            const auto worker = targets[i].teardown - observed_retirement_runtime->get_teardown_gates();
            EXPECT_NE(observed_retirement_runtime->get_workers()[worker].aicore_done, 0u);
            EXPECT_NE(observed_retirement_runtime->get_workers()[worker].aicpu_ready, 0u);
        }
        if (released != nullptr)
            released[i] = retirement_result == 0 || targets[i].reg_addr == released_despite_failure;
    }
    {
        std::lock_guard<std::mutex> lock(retire_mutex);
        retire_calls.push_back(std::move(call));
    }
    return retirement_result;
}

int32_t platform_retire_calendar_handshake_group(
    const AicoreHandshakeExitTarget *targets, size_t count, uint32_t expected_exit_signal, uint64_t deadline,
    bool *released, AicoreHandshakeRetirePollFn poll_fn, void *, uint64_t *last_ack_cycle
) {
    const bool retry_acked = released == nullptr && retry_ack_cycle != 0;
    const int32_t rc = retry_acked ? 0 : handshake_retirement_result;
    if (retry_acked) phase_clock = retry_ack_cycle;
    if (rc == 0 && count != 0 && last_ack_cycle != nullptr) *last_ack_cycle = get_sys_cnt_aicpu();
    HandshakeRetireCall call;
    call.expected_exit_signal = expected_exit_signal;
    call.deadline = deadline;
    call.has_poll_fn = poll_fn != nullptr;
    for (size_t i = 0; i < count; ++i) {
        call.acks.push_back(targets[i].retired_lifecycle);
        call.gates.push_back(targets[i].teardown);
        if (released != nullptr) {
            released[i] =
                handshake_retirement_result == 0 || targets[i].retired_lifecycle == handshake_released_despite_failure;
        }
    }
    {
        std::lock_guard<std::mutex> lock(retire_mutex);
        handshake_retire_calls.push_back(std::move(call));
    }
    if (rc == 0 && release_cycle != 0) phase_clock = release_cycle;
    return rc;
}

void platform_signal_aicore_exit(uint64_t reg_addr) { exit_signals.push_back(reg_addr); }
void publish_aicore_lifecycle_word(volatile uint32_t *word, uint32_t value) {
    starts_at_notification = core_swimlane_starts.size();
    __atomic_store_n(word, value, __ATOMIC_RELEASE);
}
void platform_init_aicore_regs(uint64_t) {}
void write_reg(uint64_t, RegId, uint64_t) { ++register_writes; }
uint64_t read_reg(uint64_t, RegId) {
    ++register_reads;
    return 0;
}
uint64_t get_platform_regs() { return reinterpret_cast<uint64_t>(pmu_registers.data()); }
extern "C" bool is_core_swimlane_enabled() { return core_swimlane_enabled; }
bool is_core_swimlane_incremental_copy_enabled() { return core_swimlane_enabled; }
void core_swimlane_note_worker(uint32_t physical_id, uint32_t worker_id, bool is_aic) {
    if (core_swimlane_workers.size() <= physical_id) core_swimlane_workers.resize(physical_id + 1, UINT32_MAX);
    core_swimlane_workers[physical_id] = worker_id;
    core_swimlane_types.push_back(is_aic ? CoreType::AIC : CoreType::AIV);
}
void checkpoint_core_swimlane_capture(uint32_t id) { core_swimlane_checkpoints.push_back(id); }
void core_swimlane_task_start(uint32_t id) { core_swimlane_starts.push_back(id); }
extern "C" void simpler_aicpu_core_swimlane_snapshot() { ++core_swimlane_snapshots; }

extern "C" int get_scheduler_timeout_ms() { return scheduler_timeout_ms; }
extern "C" unsigned long long get_dma_workspace_addr(int) { return 0; }
extern "C" bool is_dump_args_enabled() { return dump_enabled; }
extern "C" uint64_t get_platform_dump_base() { return dump_base; }
void dump_args_flush(int thread) { dump_flushes.push_back(thread); }
void dump_args_close_run(int thread) { dump_closes.push_back(thread); }
void dump_args_init(int, DumpArgsLevel) { ++dump_initializations; }

class AicoreLifecycleTestPeer {
public:
    static void seed(AicoreLifecycle &lifecycle, const std::array<uint64_t, 3> &addrs, int32_t threads = 1) {
        lifecycle.core_count_ = 3;
        lifecycle.aicpu_thread_num_ = threads;
        lifecycle.retired_core_count_.store(0, std::memory_order_release);
        for (int i = 0; i < 3; ++i) {
            lifecycle.cores_[i].reg_addr = addrs[i];
            lifecycle.cores_[i].reported_protocol = SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL;
        }
    }

    static void prepare_handshake(AicoreLifecycle &lifecycle, const uint64_t *registers) {
        lifecycle.core_count_ = 3;
        lifecycle.aicpu_thread_num_ = 1;
        lifecycle.regs_base_ = reinterpret_cast<uint64_t>(registers);
        for (auto &core : lifecycle.cores_)
            core = {};
    }
    static bool handshake_failed(const AicoreLifecycle &lifecycle) { return lifecycle.handshake_failed_.load(); }

    static int32_t retired_cores(const AicoreLifecycle &lifecycle) {
        return lifecycle.retired_core_count_.load(std::memory_order_acquire);
    }
    static int32_t core_count(const AicoreLifecycle &lifecycle) { return lifecycle.core_count_; }
};

namespace {
constexpr std::array<uint64_t, 3> kAddrs = {0x1000, 0x2000, 0x3000};

class HbgRetirementWiring : public testing::Test {
protected:
    void SetUp() override {
        retire_calls.clear();
        handshake_retire_calls.clear();
        exit_signals.clear();
        core_swimlane_enabled = false;
        core_swimlane_starts.clear();
        core_swimlane_checkpoints.clear();
        core_swimlane_types.clear();
        core_swimlane_workers.clear();
        starts_at_notification = 0;
        core_swimlane_snapshots = 0;
        retirement_result = 0;
        released_despite_failure = 0;
        handshake_retirement_result = 0;
        handshake_released_despite_failure = nullptr;
        observed_retirement_runtime = nullptr;
        scheduler_timeout_ms = 0;
        dump_enabled = false;
        dump_base = 0;
        dump_initializations = 0;
        dump_flushes.clear();
        dump_closes.clear();
        pmu_registers.fill(0);
        register_reads = 0;
        register_writes = 0;
        physical_cores_count_override = 3;
        phase_clock = 0;
        retry_ack_cycle = 0;
        release_cycle = 0;
        phase_clock_reads = 0;
        set_platform_pmu_base(0);
        set_pmu_enabled(false);
    }

    void TearDown() override {
        phase_base = 0;
        set_pmu_enabled(false);
        set_platform_pmu_base(0);
    }

    static void expect_group(Runtime &runtime) {
        ASSERT_EQ(retire_calls.size(), 1u);
        EXPECT_EQ(retire_calls[0].addrs, std::vector<uint64_t>(kAddrs.begin(), kAddrs.end()));
        for (size_t i = 0; i < kAddrs.size(); ++i)
            EXPECT_EQ(retire_calls[0].gates[i], &runtime.get_teardown_gates()[i]);
    }
};

TEST_F(HbgRetirementWiring, OnlyAcknowledgedReportsAreInvalidatedOnEveryExitRoute) {
    for (int route = 0; route < 2; ++route) {
        for (int failure = 0; failure < 3; ++failure) {
            const bool fail = failure != 0;
            auto runtime = std::make_unique<Runtime>();
            for (int i = 0; i < 3; ++i) {
                auto &report = runtime->get_workers()[i];
                report.aicore_done = i + 1;
                report.aicpu_ready = 2;
                report.task = 0x1234;
            }
            observed_retirement_runtime = runtime.get();
            retirement_result = fail ? -1 : 0;
            released_despite_failure = failure == 1 ? kAddrs[1] : 0;
            AicoreLifecycle lifecycle;
            AicoreLifecycleTestPeer::seed(lifecycle, kAddrs);
            const int rc = route == 0 ? lifecycle.release_partition(runtime.get(), 0, false) :
                                        lifecycle.finish_shutdown_partition(0, runtime.get());
            EXPECT_EQ(rc, fail ? -1 : 0);
            for (int i = 0; i < 3; ++i) {
                const auto &report = runtime->get_workers()[i];
                const bool acknowledged = !fail || (failure == 1 && i == 1);
                EXPECT_EQ(report.aicore_done, acknowledged ? 0u : static_cast<uint32_t>(i + 1));
                EXPECT_EQ(report.aicpu_ready, acknowledged ? 0u : 2u);
                EXPECT_EQ(report.task, 0x1234u);
            }
            observed_retirement_runtime = nullptr;
        }
    }
}

TEST_F(HbgRetirementWiring, WorkWindowIsCapturedByRetiringPartitionsAndNotReadAgain) {
    auto runtime = std::make_unique<Runtime>();
    runtime->set_worker_count(3);
    runtime->get_workers()[0].work_start_cycle = 100;
    runtime->get_workers()[0].work_end_cycle = 200;
    runtime->get_workers()[2].work_start_cycle = 150;
    runtime->get_workers()[2].work_end_cycle = 300;
    AicoreLifecycle lifecycle;
    AicoreLifecycleTestPeer::seed(lifecycle, kAddrs, 2);
    AicoreWorkWindow result{};
    ASSERT_EQ(lifecycle.finish_shutdown_partition(0, runtime.get()), 0);
    EXPECT_FALSE(lifecycle.retired_work_window(result, true));
    ASSERT_EQ(lifecycle.finish_shutdown_partition(1, runtime.get()), 0);
    // Final aggregation consumes the retired snapshots, not the report lines.
    for (int i = 0; i < 3; ++i) {
        runtime->get_workers()[i].work_start_cycle = 0;
        runtime->get_workers()[i].work_end_cycle = 0;
    }
    ASSERT_TRUE(lifecycle.retired_work_window(result, true));
    EXPECT_EQ(result.start_cycle, 100u);
    EXPECT_EQ(result.end_cycle, 300u);
    EXPECT_FALSE(lifecycle.retired_work_window(result, false));
    EXPECT_EQ(result.start_cycle, 0u);
    EXPECT_EQ(result.end_cycle, 0u);
    ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 2, 0), 0);
    EXPECT_FALSE(lifecycle.retired_work_window(result, true));
}

TEST_F(HbgRetirementWiring, WorkWindowRejectsIncompleteEndpointsAndEntirelyIdleRuns) {
    for (bool incomplete : {false, true}) {
        auto runtime = std::make_unique<Runtime>();
        if (incomplete) {
            runtime->get_workers()[0].work_start_cycle = 100;
            runtime->get_workers()[0].work_end_cycle = 200;
            runtime->get_workers()[2].work_end_cycle = 300;
        }
        AicoreLifecycle lifecycle;
        AicoreLifecycleTestPeer::seed(lifecycle, kAddrs, 2);
        ASSERT_EQ(lifecycle.finish_shutdown_partition(0, runtime.get()), 0);
        ASSERT_EQ(lifecycle.finish_shutdown_partition(1, runtime.get()), 0);
        AicoreWorkWindow result{1, 2};
        EXPECT_FALSE(lifecycle.retired_work_window(result, true));
        EXPECT_EQ(result.start_cycle, 0u);
        EXPECT_EQ(result.end_cycle, 0u);
    }
}

TEST_F(HbgRetirementWiring, SchedulerTimeoutUsesCurrentPositiveOverrideOrDefault) {
    EXPECT_EQ(scheduler_timeout_cycles(), SCHEDULER_TIMEOUT_CYCLES);
    scheduler_timeout_ms = 1;
    EXPECT_EQ(scheduler_timeout_cycles(), PLATFORM_PROF_SYS_CNT_FREQ / 1000);
    scheduler_timeout_ms = 5000;
    EXPECT_EQ(scheduler_timeout_cycles(), 5ULL * PLATFORM_PROF_SYS_CNT_FREQ);
    scheduler_timeout_ms = -1;
    EXPECT_EQ(scheduler_timeout_cycles(), SCHEDULER_TIMEOUT_CYCLES);
}

TEST_F(HbgRetirementWiring, PartialHandshakeTimeoutRetiresEveryAcceptedReport) {
    scheduler_timeout_ms = 1;
    auto runtime = std::make_unique<Runtime>();
    SharedMemoryHeader header{};
    runtime->set_gm_sm_ptr(&header);
    AicoreLifecycle lifecycle;
    AicoreLifecycleTestPeer::prepare_handshake(lifecycle, kAddrs.data());
    for (int i : {0, 2}) {
        runtime->get_workers()[i].physical_core_id = i;
        runtime->get_workers()[i].core_type = CoreType::AIV;
        runtime->get_workers()[i].aicore_done = i + 1;
    }
    lifecycle.handshake_partition(runtime.get(), 0, 1);
    ASSERT_TRUE(AicoreLifecycleTestPeer::handshake_failed(lifecycle));
    EXPECT_EQ(lifecycle.release_partition(runtime.get(), 0, false), -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(AicoreLifecycleTestPeer::retired_cores(lifecycle), 2);
    EXPECT_FALSE(lifecycle.cores_retired());
    EXPECT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    ASSERT_EQ(retire_calls.size(), 1u);
    EXPECT_EQ(retire_calls[0].addrs, (std::vector<uint64_t>{kAddrs[0], kAddrs[2]}));
    EXPECT_EQ(retire_calls[0].gates[0], &runtime->get_teardown_gates()[0]);
    EXPECT_EQ(retire_calls[0].gates[1], &runtime->get_teardown_gates()[2]);
}

TEST_F(HbgRetirementWiring, CoreSwimlaneUsesReportedPhysicalIdsBeforeStartAndSnapshotsOnlyAfterAllCoresRetire) {
    auto runtime = std::make_unique<Runtime>();
    runtime->set_worker_count(3);
    alignas(32) uint32_t notify = 0;
    runtime->dev.scheduler_bootstrap.lifecycle_notify_address = reinterpret_cast<uint64_t>(&notify);
    AicoreLifecycle lifecycle;
    ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 2, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
    const std::vector<uint32_t> ids{2, 0, 1};
    for (int i = 0; i < 3; ++i) {
        auto &report = runtime->get_workers()[i];
        report.physical_core_id = ids[i];
        report.core_type = i == 1 ? CoreType::AIC : CoreType::AIV;
        report.aicore_done = i + 1;
    }
    lifecycle.handshake_partition(runtime.get(), 0, 2);
    lifecycle.handshake_partition(runtime.get(), 1, 2);
    ASSERT_EQ(lifecycle.validate_discovery(), 0);
    core_swimlane_enabled = true;
    lifecycle.publish_lifecycle_start();
    EXPECT_EQ(core_swimlane_starts, ids);
    EXPECT_EQ(core_swimlane_workers, (std::vector<uint32_t>{1, 2, 0}));
    EXPECT_EQ(core_swimlane_types, (std::vector<CoreType>{CoreType::AIV, CoreType::AIC, CoreType::AIV}));
    EXPECT_EQ(starts_at_notification, ids.size());
    EXPECT_FALSE(lifecycle.settle_run_diagnostics(runtime.get(), true));
    EXPECT_EQ(core_swimlane_snapshots, 0);
    lifecycle.checkpoint_core_swimlane_partition(0);
    EXPECT_EQ(core_swimlane_checkpoints, (std::vector<uint32_t>{2}));
    lifecycle.checkpoint_core_swimlane_partition(1);
    EXPECT_EQ(core_swimlane_checkpoints, ids);
    ASSERT_EQ(lifecycle.release_partition(runtime.get(), 0, true), 0);
    ASSERT_EQ(lifecycle.release_partition(runtime.get(), 1, true), 0);
    lifecycle.signal_shutdown_partition(0);
    lifecycle.signal_shutdown_partition(1);
    ASSERT_EQ(lifecycle.finish_shutdown_partition(0, runtime.get()), 0);
    ASSERT_EQ(lifecycle.finish_shutdown_partition(1, runtime.get()), 0);
    EXPECT_TRUE(lifecycle.settle_run_diagnostics(runtime.get(), false));
    EXPECT_EQ(core_swimlane_snapshots, 1);
}

TEST_F(HbgRetirementWiring, CalendarWindowSpansStartThroughTheLastRetirementAck) {
    constexpr int32_t kPartitions = 2;
    DevicePhaseBufferStorage<kPartitions> buffer{};
    reset_device_phase_buffer(&buffer, kPartitions);
    auto runtime = std::make_unique<Runtime>();
    runtime->set_worker_count(3);
    alignas(32) uint32_t lifecycle_word = 0;
    runtime->dev.scheduler_bootstrap.lifecycle_notify_address = reinterpret_cast<uint64_t>(&lifecycle_word);
    AicoreLifecycle lifecycle;
    ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), kPartitions, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
    for (int32_t core = 0; core < 3; ++core) {
        auto &report = runtime->get_workers()[core];
        report.physical_core_id = core;
        report.core_type = core == 0 ? CoreType::AIC : CoreType::AIV;
        report.aicore_done = core + 1;
    }
    lifecycle.handshake_partition(runtime.get(), 0, kPartitions);
    lifecycle.handshake_partition(runtime.get(), 1, kPartitions);
    ASSERT_EQ(lifecycle.validate_discovery(), 0);

    phase_base = reinterpret_cast<uint64_t>(&buffer);
    phase_clock = 100;
    lifecycle.publish_lifecycle_start();
    // The partition with the earlier ACK finishes its release last.
    phase_clock = 140;
    release_cycle = 210;
    ASSERT_EQ(lifecycle.finish_shutdown_partition(0, runtime.get()), 0);
    phase_clock = 190;
    release_cycle = 200;
    ASSERT_EQ(lifecycle.finish_shutdown_partition(1, runtime.get()), 0);

    uint64_t starts[NUM_AICPU_PHASES]{}, spans[NUM_AICPU_PHASES]{};
    reduce_aicpu_phase_windows(buffer.phases, kPartitions, starts, spans);
    constexpr auto calendar = static_cast<int>(device_phase::Calendar);
    EXPECT_EQ(starts[calendar], kPhaseUnset);
    phase_clock = 220;
    ASSERT_TRUE(lifecycle.settle_run_diagnostics(runtime.get(), true));
    reduce_aicpu_phase_windows(buffer.phases, kPartitions, starts, spans);
    EXPECT_EQ(starts[calendar], 100u);
    EXPECT_EQ(spans[calendar], 90u);
    EXPECT_EQ(phase_clock_reads, 3);
}

TEST_F(HbgRetirementWiring, MissingReportsLeaveRetirementUnknownWithoutOpeningAWindow) {
    auto runtime = std::make_unique<Runtime>();
    SharedMemoryHeader header{};
    runtime->set_gm_sm_ptr(&header);
    AicoreLifecycle lifecycle;
    AicoreLifecycleTestPeer::prepare_handshake(lifecycle, kAddrs.data());
    EXPECT_EQ(lifecycle.release_partition(runtime.get(), 0, false), -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_TRUE(retire_calls.empty());
    EXPECT_EQ(AicoreLifecycleTestPeer::retired_cores(lifecycle), 0);
    EXPECT_FALSE(lifecycle.cores_retired());
    EXPECT_FALSE(lifecycle.settle_run_diagnostics(runtime.get(), false));
    EXPECT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_SCHEDULER_TIMEOUT);
}

TEST_F(HbgRetirementWiring, DuplicateReportsKeepOneWindowOwnerAndLeaveRetirementUnproved) {
    auto runtime = std::make_unique<Runtime>();
    SharedMemoryHeader header{};
    runtime->set_gm_sm_ptr(&header);
    AicoreLifecycle lifecycle;
    AicoreLifecycleTestPeer::prepare_handshake(lifecycle, kAddrs.data());
    for (int32_t worker = 0; worker < 3; ++worker) {
        auto &report = runtime->get_workers()[worker];
        report.physical_core_id = 0;
        report.core_type = CoreType::AIC;
        report.aicore_done = worker + 1;
    }
    lifecycle.handshake_partition(runtime.get(), 0, 1);
    EXPECT_EQ(lifecycle.validate_discovery(), -SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_TRUE(lifecycle.core_reported(0));
    EXPECT_FALSE(lifecycle.core_reported(1));
    EXPECT_FALSE(lifecycle.core_reported(2));
    EXPECT_EQ(lifecycle.release_partition(runtime.get(), 0, false), -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    ASSERT_EQ(retire_calls.size(), 1u);
    EXPECT_EQ(retire_calls[0].addrs, (std::vector<uint64_t>{kAddrs[0]}));
    ASSERT_EQ(retire_calls[0].gates.size(), 1u);
    EXPECT_EQ(retire_calls[0].gates[0], &runtime->get_teardown_gates()[0]);
    EXPECT_EQ(runtime->get_workers()[0].aicore_done, 0u);
    EXPECT_EQ(runtime->get_workers()[1].aicore_done, 2u);
    EXPECT_EQ(runtime->get_workers()[2].aicore_done, 3u);
    EXPECT_EQ(AicoreLifecycleTestPeer::retired_cores(lifecycle), 1);
    EXPECT_FALSE(lifecycle.cores_retired());
    EXPECT_FALSE(lifecycle.settle_run_diagnostics(runtime.get(), false));
}

TEST_F(HbgRetirementWiring, AReportedCoreWithoutARegisterWindowCannotProveDiscoveryOrRetirement) {
    auto runtime = std::make_unique<Runtime>();
    SharedMemoryHeader header{};
    runtime->set_gm_sm_ptr(&header);
    AicoreLifecycle lifecycle;
    const std::array<uint64_t, 3> registers{kAddrs[0], 0, kAddrs[2]};
    AicoreLifecycleTestPeer::prepare_handshake(lifecycle, registers.data());
    for (int32_t worker = 0; worker < 3; ++worker) {
        auto &report = runtime->get_workers()[worker];
        report.physical_core_id = worker;
        report.core_type = CoreType::AIV;
        report.aicore_done = worker + 1;
    }
    lifecycle.handshake_partition(runtime.get(), 0, 1);
    EXPECT_EQ(lifecycle.validate_discovery(), -SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_EQ(lifecycle.release_partition(runtime.get(), 0, false), -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    ASSERT_EQ(retire_calls.size(), 1u);
    EXPECT_EQ(retire_calls[0].addrs, (std::vector<uint64_t>{kAddrs[0], kAddrs[2]}));
    EXPECT_EQ(runtime->get_workers()[1].aicore_done, 2u);
    EXPECT_EQ(AicoreLifecycleTestPeer::retired_cores(lifecycle), 2);
    EXPECT_FALSE(lifecycle.cores_retired());
}

TEST_F(HbgRetirementWiring, CompleteHandshakePreservesFailureRetirementError) {
    auto runtime = std::make_unique<Runtime>();
    AicoreLifecycle lifecycle;
    AicoreLifecycleTestPeer::prepare_handshake(lifecycle, kAddrs.data());
    for (int i = 0; i < 3; ++i) {
        runtime->get_workers()[i].physical_core_id = i;
        runtime->get_workers()[i].core_type = CoreType::AIV;
        runtime->get_workers()[i].aicore_done = i + 1;
    }
    lifecycle.handshake_partition(runtime.get(), 0, 1);
    ASSERT_FALSE(AicoreLifecycleTestPeer::handshake_failed(lifecycle));
    retirement_result = -1;
    EXPECT_EQ(lifecycle.release_partition(runtime.get(), 0, false), -1);
    expect_group(*runtime);
}

TEST_F(HbgRetirementWiring, ShutdownSignalsAndRetiresTheSameGatedPartition) {
    auto runtime = std::make_unique<Runtime>();
    AicoreLifecycle lifecycle;
    AicoreLifecycleTestPeer::seed(lifecycle, kAddrs);

    lifecycle.signal_shutdown_partition(0);
    EXPECT_EQ(exit_signals, std::vector<uint64_t>(kAddrs.begin(), kAddrs.end()));
    EXPECT_EQ(lifecycle.finish_shutdown_partition(0, runtime.get()), 0);
    expect_group(*runtime);
}

TEST_F(HbgRetirementWiring, ClearsStaleRequestAndReleaseBeforeHandshake) {
    auto runtime = std::make_unique<Runtime>();
    runtime->set_worker_count(3);
    for (size_t i = 0; i < RUNTIME_MAX_WORKER; ++i) {
        auto &gate = runtime->get_teardown_gates()[i];
        gate.post_close_release = AICORE_POST_CLOSE_RELEASE;
        gate.exit_request = AICORE_EXIT_NONCE_1;
    }
    AicoreLifecycle lifecycle;

    ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, 0), 0);
    for (size_t i = 0; i < kAddrs.size(); ++i) {
        EXPECT_EQ(runtime->get_teardown_gates()[i].post_close_release, 0u);
        EXPECT_EQ(runtime->get_teardown_gates()[i].exit_request, 0u);
    }
}

TEST_F(HbgRetirementWiring, ReusedLifecycleWordSeparatesStartExitAndRejectedLaunchAcrossWrap) {
    auto runtime = std::make_unique<Runtime>();
    runtime->set_worker_count(3);
    alignas(32) uint32_t notification = UINT32_MAX;
    runtime->dev.scheduler_bootstrap.lifecycle_notify_address = reinterpret_cast<uint64_t>(&notification);
    AicoreLifecycle lifecycle;
    for (bool start : {true, false, true}) {
        const uint32_t previous = notification;
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, 0), 0);
        AicoreLifecycleTestPeer::seed(lifecycle, kAddrs);
        ASSERT_EQ(notification, previous);
        if (start) {
            lifecycle.publish_lifecycle_start();
            const uint32_t running = notification;
            EXPECT_NE(running, previous);
            EXPECT_EQ(running & AICORE_LIFECYCLE_EXIT_BIT, 0u);
            EXPECT_EQ(lifecycle.release_partition(runtime.get(), 0, true), 0);
            lifecycle.signal_shutdown_partition(0);
            EXPECT_EQ(notification, running | AICORE_LIFECYCLE_EXIT_BIT);
            EXPECT_EQ(lifecycle.finish_shutdown_partition(0, runtime.get()), 0);
        } else {
            EXPECT_EQ(lifecycle.release_partition(runtime.get(), 0, false), 0);
        }
        EXPECT_NE(notification, previous);
        EXPECT_NE(notification & AICORE_LIFECYCLE_EXIT_BIT, 0u);
        EXPECT_TRUE(lifecycle.cores_retired());
        EXPECT_TRUE(exit_signals.empty());
        EXPECT_TRUE(retire_calls.empty());
        ASSERT_FALSE(handshake_retire_calls.empty());
        EXPECT_EQ(handshake_retire_calls.back().expected_exit_signal, notification);
        lifecycle.deinit();
    }
}

TEST_F(HbgRetirementWiring, RejectedDiscoveryOnlyMarksWorkersWithoutRetirementTargets) {
    auto runtime = std::make_unique<Runtime>();
    runtime->set_worker_count(3);
    alignas(32) uint32_t notification = UINT32_MAX;
    alignas(64) std::array<uint32_t, 3> requests{};
    runtime->dev.scheduler_bootstrap.lifecycle_notify_address = reinterpret_cast<uint64_t>(&notification);
    runtime->dev.scheduler_bootstrap.rejected_exit_address = reinterpret_cast<uint64_t>(requests.data());
    AicoreLifecycle lifecycle;
    ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, 0), 0);
    AicoreLifecycleTestPeer::seed(lifecycle, {kAddrs[0], 0, kAddrs[0]});
    ASSERT_NE(lifecycle.validate_discovery(), 0);
    EXPECT_EQ(notification, UINT32_MAX);
    EXPECT_EQ(requests, (std::array<uint32_t, 3>{0, 1, 1}));
    EXPECT_NE(lifecycle.release_partition(runtime.get(), 0, false), 0);
    EXPECT_EQ(notification, requests[1]);
    EXPECT_TRUE(retire_calls.empty());
    ASSERT_EQ(handshake_retire_calls.size(), 1u);
    EXPECT_EQ(handshake_retire_calls[0].expected_exit_signal, requests[1]);
    EXPECT_EQ(
        handshake_retire_calls[0].acks,
        (std::vector<const volatile uint32_t *>{&runtime->get_workers()[0].retired_lifecycle})
    );
    EXPECT_FALSE(lifecycle.cores_retired());
}

TEST_F(HbgRetirementWiring, FailedStartupStillRetiresThroughPerCoreGates) {
    auto runtime = std::make_unique<Runtime>();
    AicoreLifecycle lifecycle;
    AicoreLifecycleTestPeer::seed(lifecycle, kAddrs);
    retirement_result = -1;

    EXPECT_EQ(lifecycle.release_partition(runtime.get(), 0, false), -1);
    expect_group(*runtime);
}

// --- What gates reading a core's data, and what the run owed ---------------

/**
 * A partition that could not retire its cores contributes no proof.
 *
 * `finish_shutdown_partition` returning failure is the partition's own report;
 * what the settlement needs is per-core, because a core that never
 * acknowledged exit may still be executing and is neither a safe source to
 * read nor a safe target to restore registers on.
 */
TEST_F(HbgRetirementWiring, AFailedPartitionRetirementProvesNoCoreStopped) {
    auto runtime = std::make_unique<Runtime>();
    AicoreLifecycle lifecycle;
    AicoreLifecycleTestPeer::seed(lifecycle, kAddrs);
    retirement_result = -1;

    EXPECT_NE(lifecycle.finish_shutdown_partition(0, runtime.get()), 0);
    EXPECT_EQ(AicoreLifecycleTestPeer::retired_cores(lifecycle), 0)
        << "a partition whose cores were not released was counted as proof that they had stopped";
}

TEST_F(HbgRetirementWiring, ARetiredPartitionProvesEveryCoreItAcknowledged) {
    auto runtime = std::make_unique<Runtime>();
    AicoreLifecycle lifecycle;
    AicoreLifecycleTestPeer::seed(lifecycle, kAddrs);

    EXPECT_EQ(lifecycle.finish_shutdown_partition(0, runtime.get()), 0);
    EXPECT_EQ(AicoreLifecycleTestPeer::retired_cores(lifecycle), AicoreLifecycleTestPeer::core_count(lifecycle));
}

/**
 * The shape the gate cannot see: one partition fails to retire and the *other*
 * is the last participant to arrive. Arrival order says nothing about whether
 * the cores stopped, so the settlement must refuse on the aggregate rather
 * than run because the last arrival got there.
 */
TEST_F(HbgRetirementWiring, ALastArrivingParticipantDoesNotSettleAnotherPartitionsLiveCores) {
    auto runtime = std::make_unique<Runtime>();
    AicoreLifecycle lifecycle;
    AicoreLifecycleTestPeer::seed(lifecycle, kAddrs, /*threads=*/3);

    // Partition 0 cannot retire its core; partitions 1 and 2 can, and the last
    // of them is the thread that would close the completion gate.
    retirement_result = -1;
    EXPECT_NE(lifecycle.finish_shutdown_partition(0, runtime.get()), 0);
    retirement_result = 0;
    EXPECT_EQ(lifecycle.finish_shutdown_partition(1, runtime.get()), 0);
    EXPECT_EQ(lifecycle.finish_shutdown_partition(2, runtime.get()), 0);

    EXPECT_LT(AicoreLifecycleTestPeer::retired_cores(lifecycle), AicoreLifecycleTestPeer::core_count(lifecycle));
    EXPECT_FALSE(lifecycle.settle_run_diagnostics(runtime.get(), /*graph_completed=*/true))
        << "the run settled its diagnostics while a core had not acknowledged exit";
}

TEST_F(HbgRetirementWiring, AProvedRetirementWithNoOwnersEnabledSettles) {
    auto runtime = std::make_unique<Runtime>();
    AicoreLifecycle lifecycle;
    AicoreLifecycleTestPeer::seed(lifecycle, kAddrs);

    ASSERT_EQ(lifecycle.finish_shutdown_partition(0, runtime.get()), 0);
    EXPECT_TRUE(lifecycle.settle_run_diagnostics(runtime.get(), /*graph_completed=*/true));
}

}  // namespace

TEST_F(HbgRetirementWiring, EnabledDumpWithoutItsTransportRefusesBeforeProducerInitialization) {
    auto runtime = std::make_unique<Runtime>();
    runtime->set_worker_count(3);
    dump_enabled = true;
    AicoreLifecycle lifecycle;
    EXPECT_NE(lifecycle.pre_handshake_init(runtime.get(), 1, 0), 0);
    EXPECT_EQ(dump_initializations, 0);
}

TEST_F(HbgRetirementWiring, ArgumentAccountingWaitsForRetirementAndDoesNotCertifyAnIncompleteGraph) {
    auto runtime = std::make_unique<Runtime>();
    AicoreLifecycle lifecycle;
    AicoreLifecycleTestPeer::seed(lifecycle, kAddrs, 3);
    dump_enabled = true;
    EXPECT_FALSE(lifecycle.settle_run_diagnostics(runtime.get(), true));
    EXPECT_TRUE(dump_flushes.empty());
    EXPECT_TRUE(dump_closes.empty());
    for (int thread = 0; thread < 3; ++thread)
        ASSERT_EQ(lifecycle.finish_shutdown_partition(thread, runtime.get()), 0);
    ASSERT_TRUE(lifecycle.settle_run_diagnostics(runtime.get(), false));
    EXPECT_EQ(dump_flushes, (std::vector<int>{0, 1, 2}));
    EXPECT_TRUE(dump_closes.empty());
    dump_flushes.clear();
    ASSERT_TRUE(lifecycle.settle_run_diagnostics(runtime.get(), true));
    EXPECT_EQ(dump_flushes, (std::vector<int>{0, 1, 2}));
    EXPECT_EQ(dump_closes, (std::vector<int>{0, 1, 2}));
}

TEST_F(HbgRetirementWiring, RetainsPacketForOnlyUnacknowledgedReadersAfterStart) {
    DevicePhaseBufferStorage<1> buffer{};
    reset_device_phase_buffer(&buffer, 1);
    auto runtime = std::make_unique<Runtime>();
    runtime->set_worker_count(3);
    std::array<uint64_t, 3> regs = {0x1000, 0x2000, 0x3000};
    alignas(32) uint32_t lifecycle_word = 0x2U | AICORE_LIFECYCLE_EXIT_BIT;
    runtime->publish_scheduler_bootstrap(
        SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, 0, reinterpret_cast<uint64_t>(&lifecycle_word), 0
    );

    AicoreLifecycle lifecycle;
    ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, reinterpret_cast<uint64_t>(regs.data())), 0);
    for (int i = 0; i < 3; ++i) {
        runtime->get_workers()[i].physical_core_id = static_cast<uint32_t>(i);
        runtime->get_workers()[i].aicore_done = static_cast<uint32_t>(i + 1);
    }
    lifecycle.handshake_partition(runtime.get(), 0, 1);
    ASSERT_EQ(lifecycle.validate_discovery(), 0);
    phase_base = reinterpret_cast<uint64_t>(&buffer);
    phase_clock = 100;
    lifecycle.publish_lifecycle_start();
    runtime->dev.host_total_tasks = 1;
    runtime->dev.image_section.bytes = 1024;
    phase_clock = 140;
    retry_ack_cycle = 190;
    release_cycle = 210;
    handshake_retirement_result = -1;
    handshake_released_despite_failure = &runtime->get_workers()[1].retired_lifecycle;
    EXPECT_EQ(lifecycle.finish_shutdown_partition(0, runtime.get()), -1);
    EXPECT_EQ(AicoreLifecycleTestPeer::retired_cores(lifecycle), 3);
    ASSERT_EQ(handshake_retire_calls.size(), 2U);
    EXPECT_EQ(
        handshake_retire_calls[1].acks,
        (std::vector<const volatile uint32_t *>{
            &runtime->get_workers()[0].retired_lifecycle, &runtime->get_workers()[2].retired_lifecycle
        })
    );
    EXPECT_EQ(handshake_retire_calls[1].expected_exit_signal, handshake_retire_calls[0].expected_exit_signal);
    EXPECT_EQ(handshake_retire_calls[1].deadline, UINT64_MAX);

    phase_clock = 220;
    ASSERT_TRUE(lifecycle.settle_run_diagnostics(runtime.get(), /*graph_completed=*/false));
    const auto &calendar = buffer.phases[static_cast<int>(device_phase::Calendar)];
    EXPECT_EQ(calendar.start_cycle, 100u);
    EXPECT_EQ(calendar.end_cycle, 190u);
}

TEST_F(HbgRetirementWiring, UsesHandshakeRetirementInCalendarModeAndIsolatesSilentCores) {
    auto runtime = std::make_unique<Runtime>();
    runtime->set_worker_count(3);
    std::array<uint64_t, 3> regs = {0x1000, 0x2000, 0x3000};
    alignas(32) uint32_t lifecycle_word = 0x2U | AICORE_LIFECYCLE_EXIT_BIT;
    runtime->publish_scheduler_bootstrap(
        SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, 0, reinterpret_cast<uint64_t>(&lifecycle_word), 0
    );

    AicoreLifecycle lifecycle;
    ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, reinterpret_cast<uint64_t>(regs.data())), 0);
    for (int i = 0; i < 3; ++i) {
        runtime->get_workers()[i].physical_core_id = static_cast<uint32_t>(i);
        runtime->get_workers()[i].aicore_done = static_cast<uint32_t>(i + 1);
    }
    lifecycle.handshake_partition(runtime.get(), 0, 1);
    ASSERT_EQ(lifecycle.validate_discovery(), 0);
    lifecycle.publish_lifecycle_start();
    const uint32_t expected_exit = (lifecycle_word & AICORE_LIFECYCLE_GENERATION_MASK) | AICORE_LIFECYCLE_EXIT_BIT;

    ASSERT_EQ(lifecycle.finish_shutdown_partition(0, runtime.get()), 0);
    EXPECT_TRUE(retire_calls.empty());
    ASSERT_EQ(handshake_retire_calls.size(), 1u);
    EXPECT_FALSE(handshake_retire_calls[0].has_poll_fn);
    EXPECT_EQ(handshake_retire_calls[0].expected_exit_signal, expected_exit);
    EXPECT_EQ(
        handshake_retire_calls[0].acks, (std::vector<const volatile uint32_t *>{
                                            &runtime->get_workers()[0].retired_lifecycle,
                                            &runtime->get_workers()[1].retired_lifecycle,
                                            &runtime->get_workers()[2].retired_lifecycle,
                                        })
    );
    EXPECT_EQ(AicoreLifecycleTestPeer::retired_cores(lifecycle), 3);

    // Timeout during Calendar handshake retirement only counts acknowledged cores
    // and keeps diagnostics unsettled when any core remains unretired.
    handshake_retire_calls.clear();
    lifecycle.deinit();
    ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, reinterpret_cast<uint64_t>(regs.data())), 0);
    for (int i = 0; i < 3; ++i) {
        runtime->get_workers()[i].physical_core_id = static_cast<uint32_t>(i);
        runtime->get_workers()[i].aicore_done = static_cast<uint32_t>(i + 1);
    }
    lifecycle.handshake_partition(runtime.get(), 0, 1);
    ASSERT_EQ(lifecycle.validate_discovery(), 0);
    handshake_retirement_result = -1;
    handshake_released_despite_failure = &runtime->get_workers()[1].retired_lifecycle;
    EXPECT_NE(lifecycle.finish_shutdown_partition(0, runtime.get()), 0);
    EXPECT_EQ(AicoreLifecycleTestPeer::retired_cores(lifecycle), 1);
    EXPECT_FALSE(lifecycle.settle_run_diagnostics(runtime.get(), /*graph_completed=*/true));
}

TEST_F(HbgRetirementWiring, OneshotAbortPublishesExitWordAndResetsCleanlyOnDeinit) {
    auto runtime = std::make_unique<Runtime>();
    runtime->set_worker_count(3);
    std::array<uint64_t, 3> regs = {0x1000, 0x2000, 0x3000};
    alignas(32) uint32_t lifecycle_word = 0;
    runtime->publish_scheduler_bootstrap(
        SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, 0, reinterpret_cast<uint64_t>(&lifecycle_word), 0
    );

    auto test_poll = +[](void *, size_t, uint64_t deadline) {
        return deadline;
    };
    AicoreLifecycle lifecycle;
    ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, reinterpret_cast<uint64_t>(regs.data())), 0);
    for (int i = 0; i < 3; ++i) {
        runtime->get_workers()[i].physical_core_id = static_cast<uint32_t>(i);
        runtime->get_workers()[i].aicore_done = static_cast<uint32_t>(i + 1);
    }
    lifecycle.handshake_partition(runtime.get(), 0, 1);
    ASSERT_EQ(lifecycle.validate_discovery(), 0);
    lifecycle.publish_lifecycle_start();
    EXPECT_EQ(lifecycle_word, 2U);
    EXPECT_EQ(lifecycle.oneshot_teardown_deadline(), 0U);
    ASSERT_EQ(lifecycle.finish_shutdown_partition(0, runtime.get(), test_poll, nullptr), 0);
    ASSERT_EQ(handshake_retire_calls.size(), 1u);
    EXPECT_TRUE(handshake_retire_calls[0].has_poll_fn);
    EXPECT_EQ(handshake_retire_calls[0].deadline, std::numeric_limits<uint64_t>::max());

    EXPECT_TRUE(lifecycle.claim_oneshot_abort());
    EXPECT_FALSE(lifecycle.claim_oneshot_abort());
    lifecycle.complete_oneshot_abort();
    EXPECT_EQ(lifecycle_word, 2U | AICORE_LIFECYCLE_EXIT_BIT);
    EXPECT_NE(lifecycle.oneshot_teardown_deadline(), 0U);
    handshake_retire_calls.clear();
    ASSERT_EQ(lifecycle.finish_shutdown_partition(0, runtime.get(), test_poll, nullptr), 0);
    ASSERT_EQ(handshake_retire_calls.size(), 1u);
    EXPECT_TRUE(handshake_retire_calls[0].has_poll_fn);
    EXPECT_EQ(handshake_retire_calls[0].deadline, lifecycle.oneshot_teardown_deadline());

    lifecycle.deinit();
    EXPECT_EQ(lifecycle.oneshot_teardown_deadline(), 0U);
    EXPECT_TRUE(lifecycle.claim_oneshot_abort());
}

TEST_F(HbgRetirementWiring, SteadySelfClearedReportsSkipDirtyClearWhileFallbackClearsAllMarkers) {
    auto runtime = std::make_unique<Runtime>();
    runtime->set_worker_count(3);
    std::array<uint64_t, 3> regs = {0x1000, 0x2000, 0x3000};
    alignas(32) uint32_t lifecycle_word = 0x4U | AICORE_LIFECYCLE_EXIT_BIT;
    runtime->publish_scheduler_bootstrap(
        SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, 0, reinterpret_cast<uint64_t>(&lifecycle_word), 0
    );

    AicoreLifecycle lifecycle;
    ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, reinterpret_cast<uint64_t>(regs.data())), 0);
    for (int i = 0; i < 3; ++i) {
        runtime->get_workers()[i].physical_core_id = static_cast<uint32_t>(i);
        runtime->get_workers()[i].aicore_done = static_cast<uint32_t>(i + 1);
    }
    lifecycle.handshake_partition(runtime.get(), 0, 1);
    ASSERT_EQ(lifecycle.validate_discovery(), 0);
    lifecycle.publish_lifecycle_start();
    const uint32_t expected_exit = (lifecycle_word & AICORE_LIFECYCLE_GENERATION_MASK) | AICORE_LIFECYCLE_EXIT_BIT;

    // Workers 0 and 1 self-cleared startup markers alongside their exit ACK.
    // Worker 2 represents an asymmetric fallback report with non-zero startup markers.
    for (int i = 0; i < 3; ++i) {
        runtime->get_workers()[i].retired_lifecycle = expected_exit;
        runtime->get_workers()[i].aicore_done = (i == 2) ? 3u : 0u;
        runtime->get_workers()[i].aicpu_ready = (i == 2) ? 1u : 0u;
    }

    ASSERT_EQ(lifecycle.finish_shutdown_partition(0, runtime.get()), 0);
    EXPECT_EQ(runtime->get_workers()[0].retired_lifecycle, expected_exit);
    EXPECT_EQ(runtime->get_workers()[1].retired_lifecycle, expected_exit);
    EXPECT_EQ(runtime->get_workers()[2].retired_lifecycle, 0u);
    EXPECT_EQ(runtime->get_workers()[2].aicore_done, 0u);
    EXPECT_EQ(runtime->get_workers()[2].aicpu_ready, 0u);
}

TEST_F(HbgRetirementWiring, FallsBackToCondGroupWhenLifecycleNotifyIsAbsent) {
    auto runtime = std::make_unique<Runtime>();
    AicoreLifecycle lifecycle;
    AicoreLifecycleTestPeer::seed(lifecycle, kAddrs);

    ASSERT_EQ(lifecycle.finish_shutdown_partition(0, runtime.get()), 0);
    EXPECT_EQ(retire_calls.size(), 1u);
    EXPECT_TRUE(handshake_retire_calls.empty());
    EXPECT_EQ(retire_calls[0].addrs.size(), 3u);
}

TEST(HandshakeReport, ReuseRequiresNewPublicationAndPreservesWorkWindow) {
    Handshake report{};
    EXPECT_FALSE(aicore_report_accepted(&report));
    for (uint32_t id : {3u, 1u}) {
        report.physical_core_id = id;
        EXPECT_FALSE(aicore_report_accepted(&report));
        report.aicore_done = 1;
        ASSERT_TRUE(aicore_report_accepted(&report));
        report.aicpu_ready = 2;
        report.retired_lifecycle = 2U | AICORE_LIFECYCLE_EXIT_BIT;
        report.work_start_cycle = 100;
        report.work_end_cycle = 200;
        aicore_invalidate_retired_report(&report);
        EXPECT_FALSE(aicore_report_accepted(&report));
        EXPECT_EQ(report.aicpu_ready, 0u);
        EXPECT_EQ(report.retired_lifecycle, 0u);
        EXPECT_EQ(report.physical_core_id, id);
        EXPECT_EQ(report.work_start_cycle, 100u);
        EXPECT_EQ(report.work_end_cycle, 200u);
    }
}

TEST(HandshakeReport, RetiredReportInvalidationTracksStartupMarkersOnly) {
    Handshake report{};
    report.physical_core_id = 7u;
    report.work_start_cycle = 100u;
    report.work_end_cycle = 200u;
    report.retired_lifecycle = 0xdead0001u;
    EXPECT_FALSE(aicore_retired_report_needs_invalidation(&report));

    report.aicore_done = 2u;
    EXPECT_TRUE(aicore_retired_report_needs_invalidation(&report));
    aicore_invalidate_retired_report(&report);
    EXPECT_FALSE(aicore_retired_report_needs_invalidation(&report));
    EXPECT_EQ(report.aicore_done, 0u);
    EXPECT_EQ(report.retired_lifecycle, 0u);
    EXPECT_EQ(report.physical_core_id, 7u);
    EXPECT_EQ(report.work_start_cycle, 100u);
    EXPECT_EQ(report.work_end_cycle, 200u);

    report.aicpu_ready = 1u;
    report.retired_lifecycle = 0xdead0003u;
    EXPECT_TRUE(aicore_retired_report_needs_invalidation(&report));
    aicore_invalidate_retired_report(&report);
    EXPECT_FALSE(aicore_retired_report_needs_invalidation(&report));
    EXPECT_EQ(report.aicpu_ready, 0u);
    EXPECT_EQ(report.retired_lifecycle, 0u);
}

TEST(HandshakeReport, WorkWindowUsesChipEndpointsRatherThanCoreDurationSum) {
    Handshake reports[3]{};
    reports[0].work_start_cycle = 100;
    reports[0].work_end_cycle = 250;
    reports[1].work_start_cycle = 140;
    reports[1].work_end_cycle = 400;
    reports[2].work_start_cycle = 120;
    reports[2].work_end_cycle = 220;
    AicoreWorkWindow window{};
    ASSERT_TRUE(aicore_reduce_work_window(reports, 3, window));
    EXPECT_EQ(window.start_cycle, 100u);
    EXPECT_EQ(window.end_cycle, 400u);

    reports[1].work_end_cycle = 0;
    EXPECT_FALSE(aicore_reduce_work_window(reports, 3, window));
    EXPECT_EQ(window.start_cycle, 0u);
    EXPECT_EQ(window.end_cycle, 0u);
}

TEST(HandshakeReport, WorkWindowDoesNotSurvivePhaseBufferReuse) {
    DevicePhaseBufferStorage<2> buffer{};
    buffer.header.aicore_work = {100, 400};
    reset_device_phase_buffer(&buffer, 2);
    EXPECT_EQ(buffer.header.aicore_work.start_cycle, 0u);
    EXPECT_EQ(buffer.header.aicore_work.end_cycle, 0u);
}

TEST(HandshakeReport, KernelWindowExcludesIdleCoresButRejectsIncompleteEndpoints) {
    Handshake reports[3]{};
    reports[0].work_start_cycle = 100;
    reports[0].work_end_cycle = 200;
    reports[2].work_start_cycle = 150;
    reports[2].work_end_cycle = 300;
    AicoreWorkWindow window{};
    ASSERT_TRUE(aicore_reduce_work_window(reports, 3, window, true));
    EXPECT_EQ(window.start_cycle, 100u);
    EXPECT_EQ(window.end_cycle, 300u);
    EXPECT_FALSE(aicore_reduce_work_window(reports, 3, window));
    reports[1].work_end_cycle = 250;
    EXPECT_FALSE(aicore_reduce_work_window(reports, 3, window, true));
    Handshake idle[2]{};
    EXPECT_FALSE(aicore_reduce_work_window(idle, 2, window, true));
}

TEST_F(HbgRetirementWiring, SkipsTeardownGateClearAcrossMonotonicRetiredCalendarLaunches) {
    auto runtime = std::make_unique<Runtime>();
    runtime->set_worker_count(3);
    alignas(32) uint32_t notification = 1U;
    runtime->dev.scheduler_bootstrap.lifecycle_notify_address = reinterpret_cast<uint64_t>(&notification);
    AicoreLifecycle lifecycle;

    ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 2, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
    for (int i = 0; i < 3; ++i) {
        runtime->get_workers()[i].physical_core_id = static_cast<uint32_t>(i);
        runtime->get_workers()[i].core_type = i == 0 ? CoreType::AIC : CoreType::AIV;
        runtime->get_workers()[i].aicore_done = static_cast<uint32_t>(i + 1);
    }
    lifecycle.handshake_partition(runtime.get(), 0, 2);
    lifecycle.handshake_partition(runtime.get(), 1, 2);
    ASSERT_EQ(lifecycle.validate_discovery(), 0);
    lifecycle.publish_lifecycle_start();
    ASSERT_EQ(lifecycle.release_partition(runtime.get(), 0, true), 0);
    ASSERT_EQ(lifecycle.release_partition(runtime.get(), 1, true), 0);
    lifecycle.signal_shutdown_partition(0);
    ASSERT_EQ(lifecycle.finish_shutdown_partition(0, runtime.get()), 0);
    ASSERT_EQ(lifecycle.finish_shutdown_partition(1, runtime.get()), 0);
    ASSERT_TRUE(lifecycle.cores_retired());
    lifecycle.deinit();

    constexpr uint32_t kSentinel = 0x55AA55AAU;
    for (int i = 0; i < 3; ++i)
        runtime->get_teardown_gates()[i].post_close_release = kSentinel;

    ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 2, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
    for (int i = 0; i < 3; ++i)
        runtime->get_workers()[i].aicore_done = static_cast<uint32_t>(i + 1);
    lifecycle.handshake_partition(runtime.get(), 0, 2);
    lifecycle.handshake_partition(runtime.get(), 1, 2);
    for (int i = 0; i < 3; ++i)
        EXPECT_EQ(runtime->get_teardown_gates()[i].post_close_release, kSentinel);

    // Consecutive one-shot retire (even START without EXIT broadcast) and mixed
    // supervisor <-> one-shot transitions also preserve monotonic gate skipping.
    ASSERT_EQ(lifecycle.validate_discovery(), 0);
    lifecycle.publish_lifecycle_start();
    ASSERT_EQ(notification, 4U);
    ASSERT_EQ(lifecycle.release_partition(runtime.get(), 0, true), 0);
    ASSERT_EQ(lifecycle.release_partition(runtime.get(), 1, true), 0);
    ASSERT_EQ(lifecycle.finish_shutdown_partition(0, runtime.get()), 0);
    ASSERT_EQ(lifecycle.finish_shutdown_partition(1, runtime.get()), 0);
    ASSERT_TRUE(lifecycle.cores_retired());
    lifecycle.deinit();

    constexpr uint32_t kOneshotSentinel = 0x66BB66BBU;
    for (int i = 0; i < 3; ++i)
        runtime->get_teardown_gates()[i].post_close_release = kOneshotSentinel;
    ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 2, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
    for (int i = 0; i < 3; ++i)
        runtime->get_workers()[i].aicore_done = static_cast<uint32_t>(i + 1);
    lifecycle.handshake_partition(runtime.get(), 0, 2);
    lifecycle.handshake_partition(runtime.get(), 1, 2);
    for (int i = 0; i < 3; ++i)
        EXPECT_EQ(runtime->get_teardown_gates()[i].post_close_release, kOneshotSentinel);

    ASSERT_EQ(lifecycle.validate_discovery(), 0);
    lifecycle.publish_lifecycle_start();
    ASSERT_EQ(notification, 6U);
    lifecycle.signal_shutdown_partition(0);
    ASSERT_EQ(notification, 7U);
    ASSERT_EQ(lifecycle.finish_shutdown_partition(0, runtime.get()), 0);
    ASSERT_EQ(lifecycle.finish_shutdown_partition(1, runtime.get()), 0);
    lifecycle.deinit();

    constexpr uint32_t kMixedSentinel = 0x77CC77CCU;
    for (int i = 0; i < 3; ++i)
        runtime->get_teardown_gates()[i].post_close_release = kMixedSentinel;
    ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 2, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
    for (int i = 0; i < 3; ++i)
        runtime->get_workers()[i].aicore_done = static_cast<uint32_t>(i + 1);
    lifecycle.handshake_partition(runtime.get(), 0, 2);
    lifecycle.handshake_partition(runtime.get(), 1, 2);
    for (int i = 0; i < 3; ++i)
        EXPECT_EQ(runtime->get_teardown_gates()[i].post_close_release, kMixedSentinel);
}

TEST_F(HbgRetirementWiring, ClearsTeardownGatesOnWrapLeaseRuntimeChangeMutationFailureAndReset) {
    auto run_complete = [](AicoreLifecycle &lc, Runtime *rt, int workers) {
        rt->set_worker_count(workers);
        if (lc.pre_handshake_init(rt, 1, reinterpret_cast<uint64_t>(kAddrs.data())) != 0) return false;
        for (int i = 0; i < workers; ++i) {
            rt->get_workers()[i].physical_core_id = static_cast<uint32_t>(i);
            rt->get_workers()[i].core_type = i == 0 ? CoreType::AIC : CoreType::AIV;
            rt->get_workers()[i].aicore_done = static_cast<uint32_t>(i + 1);
        }
        lc.handshake_partition(rt, 0, 1);
        if (lc.validate_discovery() != 0) return false;
        lc.publish_lifecycle_start();
        if (lc.release_partition(rt, 0, true) != 0) return false;
        lc.signal_shutdown_partition(0);
        if (lc.finish_shutdown_partition(0, rt) != 0) return false;
        lc.deinit();
        return true;
    };

    const auto set_sentinels = [](Runtime *rt) {
        for (int i = 0; i < 3; ++i)
            rt->get_teardown_gates()[i].post_close_release = 0xCAFE0001U + i;
    };
    const auto expect_cleared = [](Runtime *rt, int count) {
        for (int i = 0; i < count; ++i)
            EXPECT_EQ(rt->get_teardown_gates()[i].post_close_release, 0u);
    };

    // 1. Wrap to lifecycle_start_ == 0 clears gates.
    {
        auto runtime = std::make_unique<Runtime>();
        alignas(32) uint32_t notify = 0x7FFFFFFDU;
        runtime->dev.scheduler_bootstrap.lifecycle_notify_address = reinterpret_cast<uint64_t>(&notify);
        AicoreLifecycle lifecycle;
        ASSERT_TRUE(run_complete(lifecycle, runtime.get(), 3));
        ASSERT_EQ(notify, 0x7FFFFFFFU);
        set_sentinels(runtime.get());
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
        expect_cleared(runtime.get(), 3);
    }

    // 2. Changed lifecycle_notify_ address clears gates.
    {
        auto runtime = std::make_unique<Runtime>();
        alignas(32) uint32_t notify_a = 1U;
        alignas(32) uint32_t notify_b = 3U;
        runtime->dev.scheduler_bootstrap.lifecycle_notify_address = reinterpret_cast<uint64_t>(&notify_a);
        AicoreLifecycle lifecycle;
        ASSERT_TRUE(run_complete(lifecycle, runtime.get(), 3));
        runtime->dev.scheduler_bootstrap.lifecycle_notify_address = reinterpret_cast<uint64_t>(&notify_b);
        set_sentinels(runtime.get());
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
        expect_cleared(runtime.get(), 3);
    }

    // 3. Changed Runtime / teardown_gates pointer clears gates.
    {
        auto runtime_a = std::make_unique<Runtime>();
        auto runtime_b = std::make_unique<Runtime>();
        alignas(32) uint32_t notify = 1U;
        runtime_a->dev.scheduler_bootstrap.lifecycle_notify_address = reinterpret_cast<uint64_t>(&notify);
        runtime_b->dev.scheduler_bootstrap.lifecycle_notify_address = reinterpret_cast<uint64_t>(&notify);
        runtime_b->set_worker_count(3);
        AicoreLifecycle lifecycle;
        ASSERT_TRUE(run_complete(lifecycle, runtime_a.get(), 3));
        set_sentinels(runtime_b.get());
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime_b.get(), 1, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
        expect_cleared(runtime_b.get(), 3);
    }

    // 4. Increased worker count clears gates.
    {
        auto runtime = std::make_unique<Runtime>();
        alignas(32) uint32_t notify = 1U;
        runtime->dev.scheduler_bootstrap.lifecycle_notify_address = reinterpret_cast<uint64_t>(&notify);
        AicoreLifecycle lifecycle;
        ASSERT_TRUE(run_complete(lifecycle, runtime.get(), 2));
        set_sentinels(runtime.get());
        runtime->set_worker_count(3);
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
        expect_cleared(runtime.get(), 3);
    }

    // 5. External lifecycle slot mutation clears gates.
    {
        auto runtime = std::make_unique<Runtime>();
        alignas(32) uint32_t notify = 1U;
        runtime->dev.scheduler_bootstrap.lifecycle_notify_address = reinterpret_cast<uint64_t>(&notify);
        AicoreLifecycle lifecycle;
        ASSERT_TRUE(run_complete(lifecycle, runtime.get(), 3));
        notify = 5U;
        set_sentinels(runtime.get());
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
        expect_cleared(runtime.get(), 3);
    }

    // 6. Unretired prior run (after publishing EXIT) clears gates.
    {
        auto runtime = std::make_unique<Runtime>();
        alignas(32) uint32_t notify = 1U;
        runtime->dev.scheduler_bootstrap.lifecycle_notify_address = reinterpret_cast<uint64_t>(&notify);
        runtime->set_worker_count(3);
        AicoreLifecycle lifecycle;
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
        for (int i = 0; i < 3; ++i) {
            runtime->get_workers()[i].physical_core_id = static_cast<uint32_t>(i);
            runtime->get_workers()[i].core_type = i == 0 ? CoreType::AIC : CoreType::AIV;
            runtime->get_workers()[i].aicore_done = static_cast<uint32_t>(i + 1);
        }
        lifecycle.handshake_partition(runtime.get(), 0, 1);
        ASSERT_EQ(lifecycle.validate_discovery(), 0);
        lifecycle.publish_lifecycle_start();
        lifecycle.signal_shutdown_partition(0);
        ASSERT_EQ(notify, 3U);
        handshake_retirement_result = -1;
        EXPECT_NE(lifecycle.finish_shutdown_partition(0, runtime.get()), 0);
        handshake_retirement_result = 0;
        EXPECT_FALSE(lifecycle.cores_retired());
        lifecycle.deinit();
        set_sentinels(runtime.get());
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
        expect_cleared(runtime.get(), 3);
    }

    // 6b. Partial-ACK retirement after publishing EXIT also clears gates on the next run.
    {
        auto runtime = std::make_unique<Runtime>();
        alignas(32) uint32_t notify = 1U;
        runtime->dev.scheduler_bootstrap.lifecycle_notify_address = reinterpret_cast<uint64_t>(&notify);
        runtime->set_worker_count(3);
        AicoreLifecycle lifecycle;
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
        for (int i = 0; i < 3; ++i) {
            runtime->get_workers()[i].physical_core_id = static_cast<uint32_t>(i);
            runtime->get_workers()[i].core_type = i == 0 ? CoreType::AIC : CoreType::AIV;
            runtime->get_workers()[i].aicore_done = static_cast<uint32_t>(i + 1);
        }
        lifecycle.handshake_partition(runtime.get(), 0, 1);
        ASSERT_EQ(lifecycle.validate_discovery(), 0);
        lifecycle.publish_lifecycle_start();
        lifecycle.signal_shutdown_partition(0);
        ASSERT_EQ(notify, 3U);
        handshake_retirement_result = -1;
        handshake_released_despite_failure = &runtime->get_workers()[0].retired_lifecycle;
        EXPECT_NE(lifecycle.finish_shutdown_partition(0, runtime.get()), 0);
        handshake_retirement_result = 0;
        handshake_released_despite_failure = nullptr;
        EXPECT_EQ(AicoreLifecycleTestPeer::retired_cores(lifecycle), 1);
        EXPECT_FALSE(lifecycle.cores_retired());
        lifecycle.deinit();
        set_sentinels(runtime.get());
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
        expect_cleared(runtime.get(), 3);
    }

    // 7. Explicit reset_teardown_gate_history clears gates.
    {
        auto runtime = std::make_unique<Runtime>();
        alignas(32) uint32_t notify = 1U;
        runtime->dev.scheduler_bootstrap.lifecycle_notify_address = reinterpret_cast<uint64_t>(&notify);
        AicoreLifecycle lifecycle;
        ASSERT_TRUE(run_complete(lifecycle, runtime.get(), 3));
        lifecycle.reset_teardown_gate_history();
        set_sentinels(runtime.get());
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
        expect_cleared(runtime.get(), 3);
    }

    // 8. Re-entering pre_handshake_init without an intervening retired deinit clears gates.
    {
        auto runtime = std::make_unique<Runtime>();
        alignas(32) uint32_t notify = 1U;
        runtime->dev.scheduler_bootstrap.lifecycle_notify_address = reinterpret_cast<uint64_t>(&notify);
        AicoreLifecycle lifecycle;
        ASSERT_TRUE(run_complete(lifecycle, runtime.get(), 3));
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
        set_sentinels(runtime.get());
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
        expect_cleared(runtime.get(), 3);
    }

    // 9. Changed or zero shared_state_generation clears gates even at the same notify/gate pointers.
    {
        auto runtime = std::make_unique<Runtime>();
        alignas(32) uint32_t notify = 1U;
        runtime->dev.scheduler_bootstrap.lifecycle_notify_address = reinterpret_cast<uint64_t>(&notify);
        AicoreLifecycle lifecycle;
        ASSERT_TRUE(run_complete(lifecycle, runtime.get(), 3));
        runtime->dev.scheduler_bootstrap.shared_state_generation += 1U;
        set_sentinels(runtime.get());
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
        expect_cleared(runtime.get(), 3);

        ASSERT_TRUE(run_complete(lifecycle, runtime.get(), 3));
        runtime->dev.scheduler_bootstrap.shared_state_generation = 0;
        set_sentinels(runtime.get());
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
        expect_cleared(runtime.get(), 3);
    }

    auto run_oneshot_complete = [](AicoreLifecycle &lc, Runtime *rt, int workers) {
        rt->set_worker_count(workers);
        if (lc.pre_handshake_init(rt, 1, reinterpret_cast<uint64_t>(kAddrs.data())) != 0) return false;
        for (int i = 0; i < workers; ++i) {
            rt->get_workers()[i].physical_core_id = static_cast<uint32_t>(i);
            rt->get_workers()[i].core_type = i == 0 ? CoreType::AIC : CoreType::AIV;
            rt->get_workers()[i].aicore_done = static_cast<uint32_t>(i + 1);
        }
        lc.handshake_partition(rt, 0, 1);
        if (lc.validate_discovery() != 0) return false;
        lc.publish_lifecycle_start();
        if (lc.release_partition(rt, 0, true) != 0) return false;
        if (lc.finish_shutdown_partition(0, rt) != 0) return false;
        lc.deinit();
        return true;
    };

    // 10. Consecutive oneshot runs skip gates, and oneshot wrap (0x7FFFFFFDU -> 0x7FFFFFFEU -> 0) clears gates.
    {
        auto runtime = std::make_unique<Runtime>();
        alignas(32) uint32_t notify = 0x7FFFFFFBU;
        runtime->dev.scheduler_bootstrap.lifecycle_notify_address = reinterpret_cast<uint64_t>(&notify);
        AicoreLifecycle lifecycle;
        ASSERT_TRUE(run_oneshot_complete(lifecycle, runtime.get(), 3));
        ASSERT_EQ(notify, 0x7FFFFFFCU);
        set_sentinels(runtime.get());
        ASSERT_TRUE(run_oneshot_complete(lifecycle, runtime.get(), 3));
        EXPECT_EQ(notify, 0x7FFFFFFEU);
        for (int i = 0; i < 3; ++i)
            EXPECT_EQ(runtime->get_teardown_gates()[i].post_close_release, 0xCAFE0001U + i);

        set_sentinels(runtime.get());
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
        expect_cleared(runtime.get(), 3);
    }

    // 11. External mutation after oneshot (leaving odd EXIT when last_expected_prior_ was even START) clears gates.
    {
        auto runtime = std::make_unique<Runtime>();
        alignas(32) uint32_t notify = 1U;
        runtime->dev.scheduler_bootstrap.lifecycle_notify_address = reinterpret_cast<uint64_t>(&notify);
        AicoreLifecycle lifecycle;
        ASSERT_TRUE(run_oneshot_complete(lifecycle, runtime.get(), 3));
        ASSERT_EQ(notify, 2U);
        notify = 3U;
        set_sentinels(runtime.get());
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
        expect_cleared(runtime.get(), 3);
    }

    // 12. Synthetic run retiring without publish_lifecycle_start or signal_shutdown_partition resets history.
    {
        auto runtime = std::make_unique<Runtime>();
        alignas(32) uint32_t notify = 1U;
        runtime->dev.scheduler_bootstrap.lifecycle_notify_address = reinterpret_cast<uint64_t>(&notify);
        runtime->set_worker_count(3);
        AicoreLifecycle lifecycle;
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
        for (int i = 0; i < 3; ++i) {
            runtime->get_workers()[i].physical_core_id = static_cast<uint32_t>(i);
            runtime->get_workers()[i].core_type = i == 0 ? CoreType::AIC : CoreType::AIV;
            runtime->get_workers()[i].aicore_done = static_cast<uint32_t>(i + 1);
        }
        lifecycle.handshake_partition(runtime.get(), 0, 1);
        ASSERT_EQ(lifecycle.validate_discovery(), 0);
        ASSERT_EQ(lifecycle.finish_shutdown_partition(0, runtime.get()), 0);
        ASSERT_TRUE(lifecycle.cores_retired());
        lifecycle.deinit();
        set_sentinels(runtime.get());
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
        expect_cleared(runtime.get(), 3);
    }
}

TEST_F(HbgRetirementWiring, FastPathValidateDiscoveryAndTopologyFallbackCases) {
    // 1. Multi-thread fast path with valid physical cores.
    {
        auto runtime = std::make_unique<Runtime>();
        runtime->set_worker_count(3);
        AicoreLifecycle lifecycle;
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 2, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
        for (int i = 0; i < 3; ++i) {
            runtime->get_workers()[i].physical_core_id = static_cast<uint32_t>(i);
            runtime->get_workers()[i].core_type = i == 0 ? CoreType::AIC : CoreType::AIV;
            runtime->get_workers()[i].aicore_done = static_cast<uint32_t>(i + 1);
        }
        std::thread peer([&] {
            lifecycle.handshake_partition(runtime.get(), 1, 2);
        });
        lifecycle.handshake_partition(runtime.get(), 0, 2);
        peer.join();
        EXPECT_EQ(lifecycle.validate_discovery(), 0);
        EXPECT_TRUE(lifecycle.has_valid_topology_summary());
    }

    // 1b. Multiple fused-off zero slots in regs[] do not break injectivity fast path.
    {
        auto runtime = std::make_unique<Runtime>();
        runtime->set_worker_count(1);
        const std::array<uint64_t, 3> sparse_regs{kAddrs[0], 0, 0};
        AicoreLifecycle lifecycle;
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 1, reinterpret_cast<uint64_t>(sparse_regs.data())), 0);
        runtime->get_workers()[0].physical_core_id = 0;
        runtime->get_workers()[0].core_type = CoreType::AIC;
        runtime->get_workers()[0].aicore_done = 1;
        lifecycle.handshake_partition(runtime.get(), 0, 1);
        EXPECT_EQ(lifecycle.validate_discovery(), 0);
    }

    // 2. Cross-thread duplicate physical_core_id falls back and rejects duplicate owner.
    {
        auto runtime = std::make_unique<Runtime>();
        runtime->set_worker_count(3);
        AicoreLifecycle lifecycle;
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 2, reinterpret_cast<uint64_t>(kAddrs.data())), 0);
        const std::array<uint32_t, 3> dup_ids{0, 1, 0};
        for (int i = 0; i < 3; ++i) {
            runtime->get_workers()[i].physical_core_id = dup_ids[i];
            runtime->get_workers()[i].core_type = i == 0 ? CoreType::AIC : CoreType::AIV;
            runtime->get_workers()[i].aicore_done = static_cast<uint32_t>(i + 1);
        }
        std::thread peer([&] {
            lifecycle.handshake_partition(runtime.get(), 1, 2);
        });
        lifecycle.handshake_partition(runtime.get(), 0, 2);
        peer.join();
        EXPECT_EQ(lifecycle.validate_discovery(), -SIMPLER_ERROR_INVALID_ARGS);
        EXPECT_TRUE(lifecycle.core_reported(0));
        EXPECT_TRUE(lifecycle.core_reported(1));
        EXPECT_FALSE(lifecycle.core_reported(2));
        EXPECT_FALSE(lifecycle.has_valid_topology_summary());
    }

    // 3. Duplicate non-zero entries in regs[] force fallback and reject duplicate window.
    {
        auto runtime = std::make_unique<Runtime>();
        runtime->set_worker_count(3);
        const std::array<uint64_t, 3> aliased_regs{kAddrs[0], kAddrs[0], kAddrs[2]};
        AicoreLifecycle lifecycle;
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 2, reinterpret_cast<uint64_t>(aliased_regs.data())), 0);
        for (int i = 0; i < 3; ++i) {
            runtime->get_workers()[i].physical_core_id = static_cast<uint32_t>(i);
            runtime->get_workers()[i].core_type = i == 0 ? CoreType::AIC : CoreType::AIV;
            runtime->get_workers()[i].aicore_done = static_cast<uint32_t>(i + 1);
        }
        std::thread peer([&] {
            lifecycle.handshake_partition(runtime.get(), 1, 2);
        });
        lifecycle.handshake_partition(runtime.get(), 0, 2);
        peer.join();
        EXPECT_EQ(lifecycle.validate_discovery(), -SIMPLER_ERROR_INVALID_ARGS);
        EXPECT_TRUE(lifecycle.core_reported(0));
        EXPECT_FALSE(lifecycle.core_reported(1));
        EXPECT_TRUE(lifecycle.core_reported(2));
    }
}

TEST_F(HbgRetirementWiring, HighIdMultiWaveDiscoveryAndPostHandshakeTopologyReduction) {
    physical_cores_count_override = DAV_3510::PLATFORM_MAX_PHYSICAL_CORES * PLATFORM_CORES_PER_BLOCKDIM;
    ASSERT_EQ(physical_cores_count_override, 108U);
    constexpr uint32_t kLanesPerDie = PLATFORM_AICORE_PER_DIE * PLATFORM_CORES_PER_BLOCKDIM;
    ASSERT_EQ(kLanesPerDie, 54U);

    // 1. Multi-wave discovery spanning dies 0 and 1 (IDs 0, 63, 64, 107) + summary consumption.
    {
        constexpr uint32_t kWorkers = 12;
        struct ControlImage {
            simpler::percounter::PercounterControl control{};
            simpler::percounter::CalendarHeader calendar{};
            simpler::percounter::CalendarLane lanes[kWorkers]{};
            uint64_t notify_slot{0};
            uint32_t notify_value{1};
            uint32_t lifecycle_word{0};
        } image{};
        alignas(64) std::array<uint64_t, 108> full_regs{};
        for (size_t i = 0; i < full_regs.size(); ++i)
            full_regs[i] = 0x100000ULL + i * 0x1000ULL;

        // Launch 4 clusters (12 workers): clusters die0={0}, die1={9, 10, 17}
        // covering physical IDs 0, 63, 64, 71 (AIC) and 18, 19, 90, 91, 92, 93, 106, 107 (AIV).
        const std::array<uint32_t, kWorkers> phys_ids{0, 63, 64, 71, 18, 19, 90, 91, 92, 93, 106, 107};
        const size_t cal = offsetof(ControlImage, calendar);
        image.control.image_bytes = static_cast<uint32_t>(offsetof(ControlImage, notify_value));
        image.control.calendar_offset = cal;
        image.calendar.worker_count = kWorkers;
        image.calendar.lanes_offset = static_cast<uint32_t>(offsetof(ControlImage, lanes) - cal);
        image.calendar.source_bytes = static_cast<uint32_t>(offsetof(ControlImage, notify_value) - cal);
        image.calendar.execution_bytes = image.calendar.source_bytes;
        image.calendar.notify_slots_offset = static_cast<uint32_t>(offsetof(ControlImage, notify_slot) - cal);
        image.calendar.notify_slots_count = 1;
        image.notify_slot = reinterpret_cast<uint64_t>(&image.notify_value);

        auto runtime = std::make_unique<Runtime>();
        runtime->set_worker_count(kWorkers);
        runtime->publish_scheduler_bootstrap(
            SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&image.control),
            reinterpret_cast<uint64_t>(&image.lifecycle_word)
        );

        AicoreLifecycle lifecycle;
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 4, reinterpret_cast<uint64_t>(full_regs.data())), 0);
        // Only the even workers have valid identities when polling starts.
        for (uint32_t i = 0; i < kWorkers; ++i) {
            auto &report = runtime->get_workers()[i];
            if ((i & 1U) != 0U) {
                report.physical_core_id = UINT32_MAX;
                report.core_type = i < 4 ? CoreType::AIV : CoreType::AIC;
                continue;
            }
            report.physical_core_id = phys_ids[i];
            report.core_type = i < 4 ? CoreType::AIC : CoreType::AIV;
            report.task = SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL;
            __atomic_store_n(&report.aicore_done, i + 1U, __ATOMIC_RELEASE);
        }
        struct WaveState {
            const std::array<uint32_t, kWorkers> &ids;
            std::atomic<uint32_t> idle_mask{0};
        } wave_state{phys_ids};
        const auto on_idle = [](void *ctx, Runtime *rt, int32_t tidx, int32_t) -> bool {
            auto *state = static_cast<WaveState *>(ctx);
            const uint32_t bit = uint32_t{1} << tidx;
            const uint32_t prior = state->idle_mask.fetch_or(bit, std::memory_order_acq_rel);
            if (prior == 0xFU || (prior | bit) != 0xFU) return false;
            // The last partition publishes each second-wave identity before its ready marker.
            for (uint32_t i = 1; i < kWorkers; i += 2) {
                auto &report = rt->get_workers()[i];
                report.physical_core_id = state->ids[i];
                report.core_type = i < 4 ? CoreType::AIC : CoreType::AIV;
                report.task = SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL;
                __atomic_store_n(&report.aicore_done, i + 1U, __ATOMIC_RELEASE);
            }
            return true;
        };
        std::vector<std::thread> peers;
        for (int32_t t = 1; t < 4; ++t) {
            peers.emplace_back([&, t] {
                lifecycle.handshake_partition(runtime.get(), t, 4, on_idle, &wave_state);
            });
        }
        lifecycle.handshake_partition(runtime.get(), 0, 4, on_idle, &wave_state);
        for (auto &p : peers)
            p.join();
        EXPECT_EQ(wave_state.idle_mask.load(std::memory_order_acquire), 0xFU);
        for (uint32_t i = 0; i < kWorkers; ++i) {
            EXPECT_EQ(lifecycle.physical_core_id(i), phys_ids[i]) << "worker=" << i;
            EXPECT_EQ(lifecycle.core_type(i), i < 4 ? CoreType::AIC : CoreType::AIV) << "worker=" << i;
        }

        ASSERT_EQ(lifecycle.validate_discovery(), 0);
        ASSERT_TRUE(lifecycle.has_valid_topology_summary());
        ASSERT_EQ(simpler::percounter::percounter_post_handshake_init(runtime.get(), lifecycle, 1000), 0);
        EXPECT_EQ(image.control.cluster_count, 4U);
        // Expected replicas: die 0 active={0} -> upper={}, replica=0;
        // die 1 active={9,10,17} (popcount=3) -> strips (3+1)/2=2 LSBs -> upper={17}: 9->2, 10->2, 17->3.
        const std::array<uint8_t, kWorkers> expected_replicas{0, 2, 2, 3, 0, 0, 2, 2, 2, 2, 3, 3};
        for (uint32_t i = 0; i < kWorkers; ++i)
            EXPECT_EQ(image.control.dispatch_replica_by_worker[i], expected_replicas[i]) << "worker=" << i;
    }

    // 2. Empty partition when aicpu_thread_num > core_count still populates valid summary & consumes it.
    {
        constexpr uint32_t kSmallWorkers = 3;
        struct SmallControlImage {
            simpler::percounter::PercounterControl control{};
            simpler::percounter::CalendarHeader calendar{};
            simpler::percounter::CalendarLane lanes[kSmallWorkers]{};
            uint64_t notify_slot{0};
            uint32_t notify_value{1};
            uint32_t lifecycle_word{0};
        } small_image{};
        const size_t cal = offsetof(SmallControlImage, calendar);
        small_image.control.image_bytes = static_cast<uint32_t>(offsetof(SmallControlImage, notify_value));
        small_image.control.calendar_offset = cal;
        small_image.calendar.worker_count = kSmallWorkers;
        small_image.calendar.lanes_offset = static_cast<uint32_t>(offsetof(SmallControlImage, lanes) - cal);
        small_image.calendar.source_bytes = static_cast<uint32_t>(offsetof(SmallControlImage, notify_value) - cal);
        small_image.calendar.execution_bytes = small_image.calendar.source_bytes;
        small_image.calendar.notify_slots_offset =
            static_cast<uint32_t>(offsetof(SmallControlImage, notify_slot) - cal);
        small_image.calendar.notify_slots_count = 1;
        small_image.notify_slot = reinterpret_cast<uint64_t>(&small_image.notify_value);

        auto runtime = std::make_unique<Runtime>();
        runtime->set_worker_count(kSmallWorkers);
        runtime->publish_scheduler_bootstrap(
            SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&small_image.control),
            reinterpret_cast<uint64_t>(&small_image.lifecycle_word)
        );
        std::array<uint64_t, 108> regs{};
        for (size_t i = 0; i < regs.size(); ++i)
            regs[i] = 0x200000ULL + i * 0x1000ULL;
        AicoreLifecycle lifecycle;
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 4, reinterpret_cast<uint64_t>(regs.data())), 0);
        const std::array<uint32_t, kSmallWorkers> small_ids{0, 18, 19};
        for (uint32_t i = 0; i < kSmallWorkers; ++i) {
            runtime->get_workers()[i].physical_core_id = small_ids[i];
            runtime->get_workers()[i].core_type = i == 0 ? CoreType::AIC : CoreType::AIV;
            runtime->get_workers()[i].task = SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL;
            __atomic_store_n(&runtime->get_workers()[i].aicore_done, i + 1U, __ATOMIC_RELEASE);
        }
        for (int32_t t = 0; t < 4; ++t)
            lifecycle.handshake_partition(runtime.get(), t, 4);
        EXPECT_EQ(lifecycle.validate_discovery(), 0);
        EXPECT_TRUE(lifecycle.has_valid_topology_summary());
        ASSERT_EQ(simpler::percounter::percounter_post_handshake_init(runtime.get(), lifecycle, 1000), 0);
        EXPECT_EQ(small_image.control.cluster_count, 1U);
        for (uint32_t w = 0; w < kSmallWorkers; ++w)
            EXPECT_EQ(small_image.control.dispatch_replica_by_worker[w], 0U);
    }

    // 3. Cross-partition duplicate high physical ID (>= 64, specifically 64) triggers upper-mask rejection.
    {
        auto runtime = std::make_unique<Runtime>();
        runtime->set_worker_count(4);
        std::array<uint64_t, 108> regs{};
        for (size_t i = 0; i < regs.size(); ++i)
            regs[i] = 0x300000ULL + i * 0x1000ULL;
        AicoreLifecycle lifecycle;
        ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 2, reinterpret_cast<uint64_t>(regs.data())), 0);
        const std::array<uint32_t, 4> dup_hi_ids{64, 18, 64, 107};
        for (int i = 0; i < 4; ++i) {
            runtime->get_workers()[i].physical_core_id = dup_hi_ids[i];
            runtime->get_workers()[i].core_type = i == 0 ? CoreType::AIC : CoreType::AIV;
            runtime->get_workers()[i].aicore_done = static_cast<uint32_t>(i + 1);
        }
        std::thread peer([&] {
            lifecycle.handshake_partition(runtime.get(), 1, 2);
        });
        lifecycle.handshake_partition(runtime.get(), 0, 2);
        peer.join();
        EXPECT_EQ(lifecycle.validate_discovery(), -SIMPLER_ERROR_INVALID_ARGS);
        EXPECT_TRUE(lifecycle.core_reported(0));
        EXPECT_FALSE(lifecycle.core_reported(2));
        EXPECT_FALSE(lifecycle.has_valid_topology_summary());
    }
}

TEST_F(HbgRetirementWiring, SubCapacitySimulationRegisterTableLeavesTrailingZeroes) {
    // Model an a5sim launch with fewer workers than A5's 108 physical cores
    // (8 clusters x 3 cores = 24), where the full 108-slot regs[] table is
    // heap-allocated and zero-padded beyond the active worker entries.
    physical_cores_count_override = DAV_3510::PLATFORM_MAX_PHYSICAL_CORES * PLATFORM_CORES_PER_BLOCKDIM;
    ASSERT_EQ(physical_cores_count_override, 108U);
    constexpr uint32_t kWorkers = 24;

    struct SubCapControlImage {
        simpler::percounter::PercounterControl control{};
        simpler::percounter::CalendarHeader calendar{};
        simpler::percounter::CalendarLane lanes[kWorkers]{};
        uint64_t notify_slot{0};
        uint32_t notify_value{1};
        uint32_t lifecycle_word{0};
    } image{};
    const size_t cal = offsetof(SubCapControlImage, calendar);
    image.control.image_bytes = static_cast<uint32_t>(offsetof(SubCapControlImage, notify_value));
    image.control.calendar_offset = cal;
    image.calendar.worker_count = kWorkers;
    image.calendar.lanes_offset = static_cast<uint32_t>(offsetof(SubCapControlImage, lanes) - cal);
    image.calendar.source_bytes = static_cast<uint32_t>(offsetof(SubCapControlImage, notify_value) - cal);
    image.calendar.execution_bytes = image.calendar.source_bytes;
    image.calendar.notify_slots_offset = static_cast<uint32_t>(offsetof(SubCapControlImage, notify_slot) - cal);
    image.calendar.notify_slots_count = 1;
    image.notify_slot = reinterpret_cast<uint64_t>(&image.notify_value);

    std::vector<uint64_t> regs(physical_cores_count_override, 0ULL);
    for (uint32_t i = 0; i < kWorkers; ++i)
        regs[i] = 0x500000ULL + static_cast<uint64_t>(i) * 0x1000ULL;

    auto runtime = std::make_unique<Runtime>();
    runtime->set_worker_count(kWorkers);
    runtime->publish_scheduler_bootstrap(
        SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&image.control),
        reinterpret_cast<uint64_t>(&image.lifecycle_word)
    );

    AicoreLifecycle lifecycle;
    ASSERT_EQ(lifecycle.pre_handshake_init(runtime.get(), 4, reinterpret_cast<uint64_t>(regs.data())), 0);
    for (uint32_t i = 0; i < kWorkers; ++i) {
        auto &report = runtime->get_workers()[i];
        report.physical_core_id = i;
        report.core_type = (i % 3 == 0) ? CoreType::AIC : CoreType::AIV;
        report.task = SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL;
        __atomic_store_n(&report.aicore_done, i + 1U, __ATOMIC_RELEASE);
    }

    std::vector<std::thread> peers;
    for (int32_t t = 1; t < 4; ++t) {
        peers.emplace_back([&, t] {
            lifecycle.handshake_partition(runtime.get(), t, 4);
        });
    }
    lifecycle.handshake_partition(runtime.get(), 0, 4);
    for (auto &p : peers)
        p.join();

    ASSERT_EQ(lifecycle.validate_discovery(), 0);
    EXPECT_TRUE(lifecycle.has_valid_topology_summary());
    ASSERT_EQ(simpler::percounter::percounter_post_handshake_init(runtime.get(), lifecycle, 1000), 0);
}
