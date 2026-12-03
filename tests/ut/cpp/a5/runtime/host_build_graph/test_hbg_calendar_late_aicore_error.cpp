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
// What a5 host_build_graph's resident executor publishes when the AICore claims
// its error late.
//
// The AICore's exit-wait watchdog claims `lane_error` after the
// supervisor's last look at it, then acknowledges exit normally — so the
// AICPU's shutdown succeeds, every participant's rc is zero, every participant
// claims the audited path, and the shared header is the only place that error
// can still land.
//
// These cases call `AicpuExecutor::snapshot_run_terminal` and
// `AicpuExecutor::handoff_run_terminal` **themselves**, on a real executor, and
// read the record out of a host region. So they cover the call site, not only
// the rule it calls: reverting the finalizer to a bare header read fails the
// first case.
//
// The executor's struct is defined in its own translation unit, so this test
// compiles that unit rather than duplicating anything from it. The finalizer
// cases enter it directly with the state a finished run leaves behind. That the
// production call sits inside the completion gate's finalizer — the
// all-participant boundary — is reviewed statically and is not what these cases
// establish.
#include "common/native_invocation_evidence.h"
#include "host_build_graph/shared_memory.h"
#include "scheduler/wire_types.h"
#include "aicpu_executor.cpp"  // NOLINT(bugprone-suspicious-include): drives the executor in its own TU

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace {
uint64_t simulated_ticks = 0;
}

// Each read advances time. A test can also let an entire watchdog interval elapse.
uint64_t get_sys_cnt_aicpu() { return ++simulated_ticks; }

namespace {

constexpr uint64_t kEpoch = 0x5100'0000'0000'0007ULL;

/** A finished calendar run: one participant, the audited path claimed, nothing failed. */
class CalendarFinalizer : public ::testing::Test {
protected:
    void SetUp() override {
        runtime.set_worker_count(8);
        runtime.set_gm_sm_ptr(&header_storage);
        runtime.publish_scheduler_bootstrap(
            SCHEDULER_RUNTIME_MODE_CALENDAR, reinterpret_cast<uint64_t>(&run_control),
            reinterpret_cast<uint64_t>(&lifecycle)
        );
        executor.aicpu_thread_num_ = 1;
        executor.normal_path_claims_.store(1);
        ASSERT_EQ(aicpu_begin_native_invocation(1, reinterpret_cast<uint64_t>(&result_storage), kEpoch), 0);
    }

    std::atomic<int32_t> &header() { return header_storage.sched_error_code; }

    /** What the AICore's exit-wait watchdog does after the supervisor stopped looking. */
    bool exit_wait_watchdog_fires() {
        if (run_control.lane_error != 0) return false;
        run_control.lane_error = static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT);
        return true;
    }

    /** The finalizer, then the cleanup owner's commit — both the executor's own. */
    DeviceRunTerminal finalize_and_publish(bool cores_retired = true) {
        executor.snapshot_run_terminal(&runtime, cores_retired);
        executor.handoff_run_terminal();
        aicpu_finish_native_invocation(0, 0);
        return device_run_result_terminal(region, kEpoch);
    }

    SharedMemoryHeader header_storage{};
    simpler::percounter::PercounterControl run_control{};
    alignas(32) uint32_t lifecycle{};
    NativeInvocationResultStorage result_storage{};
    DeviceRunResultRegion &region{result_storage.result};
    Runtime runtime{};
    AicpuExecutor executor{};
};

// The case the fold exists for. Without it the finalizer reads a clean header
// and publishes Ok for a run the AICore recorded a timeout against.
TEST_F(CalendarFinalizer, AnErrorClaimedAfterTheSupervisorsReadStillDecidesTheRun) {
    ASSERT_TRUE(exit_wait_watchdog_fires());
    ASSERT_EQ(header().load(), SIMPLER_ERROR_NONE) << "nothing has folded it yet";

    const DeviceRunTerminal terminal = finalize_and_publish();

    EXPECT_EQ(terminal.state, DeviceRunTerminalState::Failed);
    EXPECT_EQ(terminal.code, -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(terminal.source, DeviceRunCodeSource::Header);
}

// Settling is not a licence to invent: a control the AICore left clean still
// publishes the success every participant claimed.
TEST_F(CalendarFinalizer, ACleanControlPublishesTheSuccessItClaimed) {
    const DeviceRunTerminal terminal = finalize_and_publish();

    EXPECT_EQ(terminal.state, DeviceRunTerminalState::Succeeded);
    EXPECT_EQ(terminal.code, 0);
    EXPECT_EQ(header().load(), SIMPLER_ERROR_NONE) << "no write on a clean path";
}

// First-wins: an error already latched keeps its own code, so a late timeout
// cannot relabel the failure the run actually had.
TEST_F(CalendarFinalizer, AnEarlierHeaderErrorKeepsPrecedence) {
    header().store(SIMPLER_ERROR_INVALID_ARGS);
    ASSERT_TRUE(exit_wait_watchdog_fires());

    const DeviceRunTerminal terminal = finalize_and_publish();

    EXPECT_EQ(header().load(), SIMPLER_ERROR_INVALID_ARGS) << "the first error owns the slot";
    EXPECT_EQ(terminal.state, DeviceRunTerminalState::Failed);
    EXPECT_EQ(terminal.code, -SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_EQ(terminal.source, DeviceRunCodeSource::Header);
}

// A participant's own failure stays the run's business result; settling a clean
// control gives the header no new precedence over it.
TEST_F(CalendarFinalizer, AParticipantFailureIsNotReplacedBySettling) {
    executor.terminal_.record_participant(/*run_rc=*/-1, /*shutdown_rc=*/0);

    const DeviceRunTerminal terminal = finalize_and_publish();

    EXPECT_EQ(terminal.state, DeviceRunTerminalState::Failed);
    EXPECT_EQ(terminal.code, -1);
    EXPECT_EQ(terminal.source, DeviceRunCodeSource::ThreadRc);
}

// A participant that never claimed the audited path withholds the success, and
// settling does not supply one.
TEST_F(CalendarFinalizer, AnUnclaimedAuditedPathPublishesNothing) {
    executor.normal_path_claims_.store(0);

    executor.snapshot_run_terminal(&runtime, /*cores_retired=*/true);
    executor.handoff_run_terminal();
    aicpu_finish_native_invocation(0, 0);

    EXPECT_EQ(region.published, 0u) << "no record to publish";
    EXPECT_EQ(device_run_result_terminal(region, kEpoch).state, DeviceRunTerminalState::Undecided);
}

// A run whose cores did not prove they stopped did not finish the audited path,
// whatever every participant returned. The record is still published — the host
// reading no verdict at all is worse than reading a failure — but it cannot be
// the success a proved run gets.
TEST_F(CalendarFinalizer, AnUnprovedStopCannotPublishTheSuccessItsParticipantsClaimed) {
    const DeviceRunTerminal terminal = finalize_and_publish(/*cores_retired=*/false);

    EXPECT_NE(terminal.state, DeviceRunTerminalState::Succeeded)
        << "a run that could not prove its cores stopped published a success";
    EXPECT_EQ(header().load(), SIMPLER_ERROR_NONE) << "no write on a clean path";
}

// The supervisor sees one unfinished sink and one deferred URMA record.
// Queue and calendar storage have the same shape as the retained Run data.
class CalendarUrmaWatchdog : public ::testing::Test {
protected:
    static constexpr uint32_t kDepth = 32;
    static constexpr uint32_t kRow = 1;  // Local rank 0, peer 1, one physical sender.

    UrmaRowOwner owners[2]{};
    struct alignas(128) QueueTables {
        pto::comm::urma::UrmaInfo info{};
        pto::comm::urma::UrmaWQCtx sq[2]{};
        pto::comm::urma::UrmaCqCtx cq[2]{};
    } workspace;

    struct Image {
        simpler::percounter::PercounterControl control{};
        simpler::percounter::CalendarRangeHeader calendar{};
        uint64_t notify_slot{};
        uint64_t sink{};
        simpler::percounter::PercounterCounter counter{};
        simpler::percounter::PercounterGraphPrepare prepare{};
        UrmaRunBinding binding{};
        simpler::percounter::PercounterAsyncCompletion group{};
    } image;

    template <typename T>
    static uint64_t address(const T &value) {
        return reinterpret_cast<uintptr_t>(&value);
    }

    void SetUp() override {
        auto &control = image.control;
        control.image_bytes = sizeof(image);
        control.calendar_offset = offsetof(Image, calendar);
        control.sink_count = control.table_task_count = 1;
        control.sinks_offset = offsetof(Image, sink);
        control.counters_offset = offsetof(Image, counter);
        control.graph_invocation_count = 1;
        control.graph_prepare_offset = offsetof(Image, prepare);
        control.async_registered = control.async_completion_capacity = 1;
        control.async_completions_offset = offsetof(Image, group);
        control.urma = {offsetof(Image, binding), 1};
        image.calendar.notify_slots_offset = offsetof(Image, notify_slot) - offsetof(Image, calendar);
        image.calendar.notify_slots_count = 1;
        image.notify_slot = address(notification);
        image.counter.completion_notify_address = image.notify_slot;
        image.counter.completion_notify_target = 1;

        constexpr uint64_t queue_metadata_bytes = offsetof(QueueTables, cq) + sizeof(QueueTables::cq);
        image.binding = {address(workspace), queue_metadata_bytes, address(owners), 0, 1, 2, 1};
        image.group.calendar_defer_owner = 3;
        image.group.completion_add_cmd = 1;
        image.group.urma_sender_plus_one = 1;
        image.group.pending_mask = 1;
        image.group.entries[0] = {
            0, image.binding.workspace, 0, COMPLETION_ENGINE_URMA, COMPLETION_TYPE_URMA_EVENT_HANDLE, 0
        };

        using pto::comm::urma::UrmaLayout;
        auto &tables = workspace;
        tables.info.layout = UrmaLayout::PER_PEER;
        tables.info.rankCount = tables.info.jettyCount = 2;
        tables.info.rowsPerPeer = tables.info.jettiesPerCore = 1;
        tables.info.sqPtr = address(tables.sq);
        tables.info.scqPtr = address(tables.cq);
        tables.sq[kRow].depth = kDepth;
        tables.sq[kRow].headAddr = address(sq_head);
        tables.sq[kRow].tailAddr = address(sq_tail);
        tables.sq[kRow].dbAddr = address(sq_doorbell);
        tables.cq[kRow].depth = kDepth;
        tables.cq[kRow].cqeShiftSize = 6;
        tables.cq[kRow].bufAddr = address(cq_words);
        tables.cq[kRow].tailAddr = address(cq_tail);
        tables.cq[kRow].dbAddr = address(cq_doorbell);
        set_queue(15, 18);

        runtime.dev.host_total_tasks = 1;
        runtime.set_worker_count(1);
        runtime.set_gm_sm_ptr(&header);
        runtime.publish_scheduler_bootstrap(SCHEDULER_RUNTIME_MODE_CALENDAR, address(control), address(lifecycle));
    }

    void set_queue(uint32_t tail, uint32_t target) {
        sq_tail = cq_tail = tail;
        sq_head = workspace.sq[kRow].submittedWqeCount = target;
        auto &entry = image.group.entries[0];
        entry.addr = (uint64_t{kRow} << 32) | target;
        entry.expected_value = target;
        owners[kRow].value = UrmaRowOwner::publishing;
        owners[kRow].verified_targets = (uint64_t{target} << 32) | target;
    }

    std::string run_watchdog(int32_t first_error = SIMPLER_ERROR_NONE) {
        header.sched_error_code.store(first_error);
        const auto saved_cq = cq_words;
        const auto saved_cq_tail = cq_tail;
        const auto saved_sq_tail = sq_tail;
        const auto saved_sq_head = sq_head;
        const auto saved_submitted = workspace.sq[kRow].submittedWqeCount;
        const auto saved_owner = owners[kRow];
        const auto saved_cq_doorbell = cq_doorbell;
        const auto saved_sq_doorbell = sq_doorbell;
        testing::internal::CaptureStderr();
        // The assistant owns Graph preparation. The half-budget leaves time for
        // the supervisor's periodic refresh of the deferred counts.
        const int32_t rc =
            simpler::percounter::percounter_supervise(&runtime, 256, 2, 0, executor.watchdog_snapshot_, [] {
                return false;
            });
        auto log = testing::internal::GetCapturedStderr();
        EXPECT_NE(log.find("0 of 1 sinks complete, 1 deferred completions outstanding"), std::string::npos) << log;
        EXPECT_NE(log.find("registered=1 settled=0"), std::string::npos) << log;
        EXPECT_EQ(image.prepare.error, static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT))
            << "Graph assistants must receive the stop";
        EXPECT_EQ(image.prepare.error_invocation, 0u);
        const int32_t expected = first_error == SIMPLER_ERROR_NONE ? SIMPLER_ERROR_SCHEDULER_TIMEOUT : first_error;
        EXPECT_EQ(header.sched_error_code.load(), expected);
        EXPECT_EQ(rc, -expected);
        EXPECT_EQ(image.group.pending_mask, 1u);
        EXPECT_EQ(image.group.calendar_defer_owner, 3u);
        EXPECT_EQ(image.control.async_registered, 1u);
        EXPECT_EQ(image.control.async_settled, 0u);
        EXPECT_EQ(notification, 0u);
        EXPECT_EQ(sq_head, saved_sq_head);
        EXPECT_EQ(sq_tail, saved_sq_tail);
        EXPECT_EQ(workspace.sq[kRow].submittedWqeCount, saved_submitted);
        EXPECT_EQ(cq_tail, saved_cq_tail);
        EXPECT_EQ(cq_words, saved_cq);
        EXPECT_EQ(owners[kRow].value, saved_owner.value);
        EXPECT_EQ(owners[kRow].verified_targets, saved_owner.verified_targets);
        EXPECT_EQ(sq_doorbell, saved_sq_doorbell);
        EXPECT_EQ(cq_doorbell, saved_cq_doorbell);
        return log;
    }

    void publish_terminal(uint64_t epoch) {
        ASSERT_EQ(aicpu_begin_native_invocation(1, address(result), epoch), 0);
        executor.snapshot_run_terminal(&runtime, true);
        executor.handoff_run_terminal();
        aicpu_finish_native_invocation(0, 0);
    }

    template <typename Publish>
    void expect_progress_at_final_scan(Publish publish) {
        using namespace simpler::percounter;
        constexpr uint64_t half_budget = 128;
        // Let the periodic counter read see the starting state before the two stall observations.
        constexpr unsigned first_counter_read = 64;
        unsigned polls = 0;
        testing::internal::CaptureStderr();
        const int32_t rc = percounter_supervise(&runtime, 2 * half_budget, 2, 0, executor.watchdog_snapshot_, [&] {
            ++polls;
            if (polls == first_counter_read || polls == first_counter_read + 1) simulated_ticks += half_budget;
            if (polls == first_counter_read + 2) publish();
            if (polls == first_counter_read + 3) {
                image.group.pending_mask = 0;
                image.control.async_settled = 1;
                image.group.calendar_defer_owner = UINT64_MAX;
                notification = image.counter.completion_notify_target;
            }
            return false;
        });
        const auto log = testing::internal::GetCapturedStderr();
        EXPECT_EQ(rc, 0) << log;
        EXPECT_GE(polls, first_counter_read + 3);
        EXPECT_EQ(image.prepare.error, 0u);
        EXPECT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_NONE);
        EXPECT_EQ(executor.watchdog_snapshot_.header.version, 0u);
        EXPECT_EQ(log.find("no progress"), std::string::npos) << log;
    }

    SharedMemoryHeader header{};
    Runtime runtime{};
    AicpuExecutor executor{};
    NativeInvocationResultStorage result{};
    uint32_t lifecycle{};
    uint32_t notification{};
    uint32_t sq_head{}, sq_tail{}, cq_tail{};
    uint32_t sq_doorbell{93}, cq_doorbell{94};
    alignas(64) std::array<std::array<uint32_t, 16>, kDepth> cq_words{};
};

TEST_F(CalendarUrmaWatchdog, RegistrationDuringFinalScanKeepsTheRunAlive) {
    image.control.async_registered = 0;
    expect_progress_at_final_scan([&] {
        image.control.async_registered = 1;
    });
}

TEST_F(CalendarUrmaWatchdog, SettlementDuringFinalScanKeepsTheRunAlive) {
    // The Core has issued its credit. The sink will publish its own after the group settles.
    image.counter.completion_notify_target = 2;
    notification = 1;
    image.group.pending_mask = 0;
    expect_progress_at_final_scan([&] {
        image.control.async_settled = 1;
        image.group.calendar_defer_owner = UINT64_MAX;
    });
}

TEST_F(CalendarUrmaWatchdog, SettledGroupWithAnUnpublishedSinkStillTimesOut) {
    using namespace simpler::percounter;
    image.group.pending_mask = 0;
    image.group.calendar_defer_owner = UINT64_MAX;
    image.control.async_settled = image.control.async_registered;
    unsigned polls = 0;
    const int32_t rc = percounter_supervise(&runtime, 256, 2, 0, executor.watchdog_snapshot_, [&] {
        ++polls;
        return false;
    });
    EXPECT_EQ(rc, -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(image.prepare.error, static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT));
    EXPECT_EQ(notification, 0u);
    EXPECT_EQ(executor.watchdog_snapshot_.header.registered, 1u);
    EXPECT_EQ(executor.watchdog_snapshot_.header.settled, 1u);
    EXPECT_GE(polls, 256u);
    // Allow one deferred-counter refresh on top of the two half-budget intervals.
    EXPECT_LE(polls, 321u);
}

TEST_F(CalendarUrmaWatchdog, CapturesPendingTokenAndQueueWithoutConsumingIt) {
    // The driver doorbells need not be readable by an AICPU.
    workspace.sq[kRow].dbAddr = 1;
    workspace.cq[kRow].dbAddr = 1;
    const auto log = run_watchdog();
    EXPECT_NE(log.find("ref=1 owner=3 sender_plus_one=1 pending=0x0000000000000001"), std::string::npos) << log;
    EXPECT_NE(log.find("ref=1 entry=0 row=1 target_bb=18 target_cqe=18"), std::string::npos) << log;
    EXPECT_NE(log.find("row=1 local=0 peer=1 owner=2 receipt_bb=18 receipt_cqe=18"), std::string::npos) << log;
    EXPECT_NE(log.find("row=1 sq_head=18 sq_tail=15 submitted_cqe=18 cq_tail=15"), std::string::npos) << log;
    EXPECT_NE(log.find("first_nonready_cqe=15 owner=0 empty_owner=0 status=0x00000000"), std::string::npos) << log;
    EXPECT_NE(log.find("sample=cqe-not-ready"), std::string::npos) << log;

    publish_terminal(kEpoch);
    const auto &region = result.result;
    EXPECT_EQ(device_run_result_terminal(region, kEpoch).code, -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    ASSERT_TRUE(device_run_result_published(region, kEpoch));
    EXPECT_FALSE(device_run_result_published(region, kEpoch + 1));
    testing::internal::CaptureStderr();
    const bool read = simpler::percounter::log_urma_watchdog_payload(region.payload, region.payload_bytes);
    const auto host = testing::internal::GetCapturedStderr();
    EXPECT_TRUE(read);
    EXPECT_NE(host.find("from Run terminal"), std::string::npos) << host;
    EXPECT_NE(host.find("ref=1 entry=0 row=1 target_bb=18 target_cqe=18"), std::string::npos) << host;
    EXPECT_NE(host.find("row=1 sq_head=18 sq_tail=15 submitted_cqe=18 cq_tail=15"), std::string::npos) << host;
    EXPECT_NE(host.find("first_nonready_cqe=15 owner=0 empty_owner=0 status=0x00000000"), std::string::npos) << host;
}

TEST_F(CalendarUrmaWatchdog, ReportsCqeErrorAfterReadyEntryAndKeepsEarlierRunError) {
    cq_words[15][0] = 4;
    cq_words[16][0] = 0x00aa0004;
    const auto log = run_watchdog(SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_NE(log.find("first_nonready_cqe=16 owner=1 empty_owner=0 status=0x00aa0004"), std::string::npos) << log;
    EXPECT_NE(log.find("sample=cqe-error"), std::string::npos) << log;
    publish_terminal(kEpoch);
    EXPECT_EQ(device_run_result_terminal(result.result, kEpoch).code, -SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_TRUE(device_run_result_published(result.result, kEpoch));
}

TEST_F(CalendarUrmaWatchdog, ReadyPrefixWrapsThroughZeroWithoutRetiringIt) {
    set_queue(0xfffffffcu, 1);
    cq_words[0][0] = 4;  // Slots 28-31 have the opposite ready owner before wrap.
    const auto log = run_watchdog();
    EXPECT_NE(log.find("row=1 sq_head=1 sq_tail=4294967292 submitted_cqe=1 cq_tail=4294967292"), std::string::npos)
        << log;
    EXPECT_NE(log.find("sample=cq-prefix-ready"), std::string::npos) << log;
    EXPECT_EQ(log.find("first_nonready_cqe"), std::string::npos) << log;
}

TEST_F(CalendarUrmaWatchdog, RefusesOutOfImageCompletionRegionAndStillStops) {
    image.control.image_bytes = offsetof(Image, group);
    const auto log = run_watchdog();
    EXPECT_NE(log.find("invalid completion region"), std::string::npos) << log;
    EXPECT_EQ(log.find("target_bb="), std::string::npos) << log;
}

TEST_F(CalendarUrmaWatchdog, RefusesUnmatchedWorkspaceCookie) {
    image.group.entries[0].backend_cookie = 1;
    const auto log = run_watchdog();
    EXPECT_NE(log.find("sample=no-matched-binding"), std::string::npos) << log;
    EXPECT_EQ(log.find("sq_head="), std::string::npos) << log;
}

TEST_F(CalendarUrmaWatchdog, IgnoresRowOwnerThatOverlapsTheNativeWorkspace) {
    image.binding.row_owner = image.binding.workspace;
    const auto log = run_watchdog();
    EXPECT_EQ(log.find("receipt_bb="), std::string::npos) << log;
    EXPECT_NE(log.find("row=1 sq_head=18 sq_tail=15 submitted_cqe=18 cq_tail=15"), std::string::npos) << log;
}

TEST_F(CalendarUrmaWatchdog, RefusesCompletionQueueTableOutsideWorkspace) {
    workspace.info.scqPtr = image.binding.workspace + image.binding.workspace_bytes;
    const auto log = run_watchdog();
    EXPECT_NE(log.find("sample=queue-table"), std::string::npos) << log;
    EXPECT_EQ(log.find("sq_head="), std::string::npos) << log;
}

TEST_F(CalendarUrmaWatchdog, NextRunDoesNotPublishThePreviousWatchdogSnapshot) {
    run_watchdog();
    publish_terminal(kEpoch);
    ASSERT_TRUE(device_run_result_published(result.result, kEpoch));

    executor.reset_entry_state();
    header.sched_error_code.store(SIMPLER_ERROR_INVALID_ARGS);
    publish_terminal(kEpoch + 1);
    EXPECT_EQ(device_run_result_terminal(result.result, kEpoch + 1).code, -SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_EQ(result.result.payload_bytes, 0u);
    EXPECT_FALSE(device_run_result_published(result.result, kEpoch + 1));
    EXPECT_FALSE(device_run_result_published(result.result, kEpoch));
}

TEST_F(CalendarUrmaWatchdog, TimeoutWithoutSamplingPublishesOnlyAnAbsenceMarker) {
    header.sched_error_code.store(SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    publish_terminal(kEpoch);
    const auto &region = result.result;
    ASSERT_TRUE(device_run_result_published(region, kEpoch));
    EXPECT_EQ(region.payload_bytes, sizeof(simpler::percounter::UrmaWatchdogSnapshotHeader));
    testing::internal::CaptureStderr();
    const bool read = simpler::percounter::log_urma_watchdog_payload(region.payload, region.payload_bytes);
    const auto host = testing::internal::GetCapturedStderr();
    EXPECT_TRUE(read);
    EXPECT_NE(host.find("no supervisor no-progress snapshot for this timeout"), std::string::npos) << host;
    EXPECT_EQ(host.find("first_nonready_cqe"), std::string::npos) << host;
}

TEST(CalendarUrmaWatchdogPayload, IgnoresMissingVersionMismatchAndInvalidLength) {
    using namespace simpler::percounter;
    UrmaWatchdogSnapshot snapshot{};
    snapshot.header.version = URMA_WATCHDOG_PAYLOAD_VERSION + 1;
    snapshot.header.flags = URMA_WATCHDOG_SAMPLED;
    testing::internal::CaptureStderr();
    EXPECT_FALSE(log_urma_watchdog_payload(nullptr, 0));
    EXPECT_FALSE(log_urma_watchdog_payload(&snapshot, sizeof(snapshot)));
    snapshot.header.version = URMA_WATCHDOG_PAYLOAD_VERSION;
    EXPECT_FALSE(log_urma_watchdog_payload(&snapshot, sizeof(snapshot) - 1));
    EXPECT_FALSE(log_urma_watchdog_payload(&snapshot, sizeof(snapshot) + 1));
    EXPECT_FALSE(log_urma_watchdog_payload(&snapshot, sizeof(snapshot.header)));
    snapshot.header.token_count = URMA_WATCHDOG_MAX_TOKENS + 1;
    EXPECT_FALSE(log_urma_watchdog_payload(&snapshot, sizeof(snapshot)));
    EXPECT_TRUE(testing::internal::GetCapturedStderr().empty());
}

}  // namespace
