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
// A lane claims `lane_error` after the supervisor stops watching, then
// acknowledges exit normally. The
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
// compiles that unit directly. The terminal tests enter the finalizer with
// the state a finished run leaves behind. The bootstrap test drives init()
// with simulated registers. FailedInitBarrier holds back the last participant
// until the first has returned from the timed wait.
#include "aicpu/aicpu_device_config.h"
#include "aicpu/hbg_execution_image.h"
#include "aicpu/native_invocation_entry.h"
#include "common/host_build_graph/hbg_graph_image_test_support.h"
#include "common/host_build_graph/hbg_urma_shutdown_fixture.h"
#include "common/native_invocation_evidence.h"
#include "common/runtime_phase.h"
#include "graph_template.h"
#include "image_pack.h"
#include "host_build_graph/shared_memory.h"
#include "runtime_status/kernel_validation_log.h"
#include "scheduler/wire_types.h"
#include "aicpu_executor.cpp"  // NOLINT(bugprone-suspicious-include): drives the executor in its own TU

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <future>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

thread_local bool g_is_non_leader_peer = false;
thread_local std::function<uint64_t()> g_run_clock;
uint64_t g_phase_base = 0;

struct ClockHookState {
    std::function<uint64_t()> failed_init_clock;
    std::atomic<bool> enabled{false};
    std::atomic<uint64_t> extra_ticks{0};
    AicpuExecutor *executor{nullptr};
    std::mutex mu;
    std::condition_variable cv;
    uint32_t leader_wait_samples{0};
    bool paused_once{false};
    bool non_leader_paused{false};
    bool release_non_leader{false};
} g_clock_hook;

}  // namespace

uint64_t get_sys_cnt_aicpu() {
    if (g_clock_hook.failed_init_clock) return g_clock_hook.failed_init_clock();
    if (g_run_clock) return g_run_clock();
    if (g_clock_hook.enabled.load(std::memory_order_acquire) && g_clock_hook.executor != nullptr &&
        g_clock_hook.executor->hs_arrived_.load(std::memory_order_acquire) >= 2 &&
        !g_clock_hook.executor->hs_config_done_.load(std::memory_order_acquire)) {
        std::unique_lock<std::mutex> lk(g_clock_hook.mu);
        if (g_is_non_leader_peer) {
            if (!g_clock_hook.paused_once) {
                g_clock_hook.paused_once = true;
                g_clock_hook.non_leader_paused = true;
                g_clock_hook.cv.notify_all();
                g_clock_hook.cv.wait(lk, [] {
                    return g_clock_hook.release_non_leader;
                });
            }
        } else {
            ++g_clock_hook.leader_wait_samples;
            g_clock_hook.cv.notify_all();
        }
    }
    const auto now = std::chrono::steady_clock::now();
    const uint64_t elapsed_ns =
        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count());
    constexpr uint64_t kNsPerSec = std::nano::den;
    const uint64_t base = (elapsed_ns / kNsPerSec) * PLATFORM_PROF_SYS_CNT_FREQ +
                          ((elapsed_ns % kNsPerSec) * PLATFORM_PROF_SYS_CNT_FREQ) / kNsPerSec;
    return base + g_clock_hook.extra_ticks.load(std::memory_order_acquire);
}

int32_t platform_aicpu_affinity_thread_idx() { return -1; }
extern "C" uint64_t get_platform_phase_base() { return g_phase_base; }

class AicoreLifecycleTestPeer {
public:
    static void seed_retired(AicoreLifecycle &lifecycle, int32_t cores) {
        lifecycle.core_count_ = cores;
        lifecycle.retired_core_count_.store(cores, std::memory_order_release);
    }

    static void clear_topology_summary(AicoreLifecycle &lifecycle) {
        lifecycle.partition_summaries_[0].populated = false;
    }
};

namespace {

/** A finished calendar run: one participant, the audited path claimed, nothing failed. */
class CalendarFinalizer : public ::testing::Test {
protected:
    void SetUp() override { begin_run(1, reinterpret_cast<uint64_t>(&result_storage)); }

    void begin_run(int32_t participants, uint64_t private_result) {
        runtime.set_worker_count(8);
        runtime.set_gm_sm_ptr(&header_storage);
        runtime.publish_scheduler_bootstrap(
            SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&run_control),
            reinterpret_cast<uint64_t>(&lifecycle)
        );
        executor.aicpu_thread_num_ = participants;
        executor.normal_path_claims_.store(participants);
        ASSERT_EQ(aicpu_begin_native_invocation(participants, private_result), 0);
    }

    std::atomic<int32_t> &header() { return header_storage.sched_error_code; }

    /** Model a lane reporting its timeout after the supervisor stopped watching. */
    bool report_late_lane_timeout() {
        if (run_control.lane_error != 0) return false;
        run_control.lane_error = static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT);
        return true;
    }

    /** The finalizer, then the cleanup owner's commit — both the executor's own. */
    DeviceRunTerminal finalize_and_publish(bool cores_retired = true) {
        executor.snapshot_run_terminal(&runtime, cores_retired);
        executor.handoff_run_terminal();
        aicpu_finish_native_invocation(0, 0);
        return device_run_result_terminal(region);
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
    ASSERT_TRUE(report_late_lane_timeout());
    ASSERT_EQ(header().load(), SIMPLER_ERROR_NONE) << "nothing has folded it yet";

    const DeviceRunTerminal terminal = finalize_and_publish();

    EXPECT_EQ(terminal.state, DeviceRunTerminalState::Failed);
    EXPECT_EQ(terminal.code, -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(terminal.source, DeviceRunCodeSource::Header);
}

TEST_F(CalendarFinalizer, KernelFailureSnapshotKeepsTheWinningLanesDetailAcrossReuse) {
    run_control.lane_error = static_cast<uint64_t>(SchedulerGraphResult::KERNEL_INDEX_OUT_OF_RANGE);
    run_control.kernel_failure = {7, 1073741824, 0, 129280, 219, 0, 11, 106};
    executor.terminal_.record_participant(/*run_rc=*/0, /*shutdown_rc=*/-SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    const DeviceRunTerminal terminal = finalize_and_publish(/*cores_retired=*/false);
    EXPECT_EQ(terminal.state, DeviceRunTerminalState::Failed);
    EXPECT_EQ(terminal.code, -106);
    EXPECT_EQ(terminal.source, DeviceRunCodeSource::Header);
    run_control.kernel_failure.value = 0;
    ASSERT_EQ(region.payload_bytes, sizeof(kernel_validation::Failure));
    kernel_validation::Failure failure{};
    std::memcpy(&failure, region.payload, sizeof(failure));
    EXPECT_EQ(failure.code, 106);
    EXPECT_EQ(failure.task, 7U);
    EXPECT_EQ(failure.func, 219);
    EXPECT_EQ(failure.block, 11);
    EXPECT_EQ(failure.arg_index, 0);
    EXPECT_EQ(failure.value, 1073741824);
    EXPECT_EQ(failure.lower, 0);
    EXPECT_EQ(failure.upper, 129280);
    EXPECT_TRUE(log_kernel_validation(terminal.code, region.payload, region.payload_bytes));
    EXPECT_FALSE(log_kernel_validation(-105, region.payload, region.payload_bytes));
    EXPECT_FALSE(log_kernel_validation(terminal.code, region.payload, region.payload_bytes - 1));
    EXPECT_FALSE(log_kernel_validation(terminal.code, nullptr, region.payload_bytes));
}

TEST_F(CalendarFinalizer, UnretiredValidationFailureCannotReadLaneScratchOrPublishSuccess) {
    run_control.lane_error = static_cast<uint64_t>(SchedulerGraphResult::KERNEL_NON_FINITE_VALUE);
    const DeviceRunTerminal terminal = finalize_and_publish(false);
    EXPECT_EQ(terminal.state, DeviceRunTerminalState::Failed);
    EXPECT_EQ(terminal.code, -107);
    EXPECT_EQ(region.payload_bytes, 0U);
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
    ASSERT_TRUE(report_late_lane_timeout());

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

    EXPECT_EQ(region.verdict, static_cast<uint32_t>(DeviceRunVerdict::None)) << "no record to publish";
    EXPECT_EQ(device_run_result_terminal(region).state, DeviceRunTerminalState::Undecided);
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

struct CalendarSample {
    simpler::percounter::CalendarSampleHeader header;
    simpler::percounter::CalendarTiming timing;
};

// Eager Kernel calls without a private result region still need the terminal
// decision from all platform callbacks.
class CalendarEagerSample : public CalendarFinalizer {
protected:
    CalendarSample sample{};
    simpler::percounter::CalendarHeader calendar{};

    void SetUp() override { begin_run(2, /*private_result=*/0); }

    void handoff_success(bool requested = true) {
        calendar.sample_bytes = requested ? sizeof(sample) : 0;
        run_control.packet_calendar = reinterpret_cast<uint64_t>(&calendar);
        run_control.packet_calendar_bytes = sizeof(calendar);
        run_control.calendar_sample_base = requested ? reinterpret_cast<uint64_t>(&sample) : 0;
        ASSERT_TRUE(arm_calendar_sample(&run_control));
        executor.snapshot_run_terminal(&runtime, /*cores_retired=*/true);
        executor.handoff_run_terminal();
    }
};

TEST_F(CalendarEagerSample, ProgramSampleRequiresSuccessfulTerminalPublication) {
    for (const int status : {0, -57}) {
        begin_run(2, reinterpret_cast<uint64_t>(&result_storage));
        handoff_success();
        ASSERT_EQ(aicpu_finish_native_invocation(0, 0), 0);
        EXPECT_EQ(sample.header.complete, 0u);
        ASSERT_EQ(aicpu_finish_native_invocation(1, status), status);
        EXPECT_EQ(
            device_run_result_terminal(region).state,
            status ? DeviceRunTerminalState::Failed : DeviceRunTerminalState::Succeeded
        );
        EXPECT_EQ(sample.header.complete, status ? 0u : 1u);
    }
}

TEST_F(CalendarEagerSample, InvalidSampleBindingCannotArmAnOldHeader) {
    run_control.packet_calendar = reinterpret_cast<uint64_t>(&calendar);
    run_control.packet_calendar_bytes = sizeof(calendar);
    sample.header.complete = 1;
    run_control.calendar_sample_base = reinterpret_cast<uint64_t>(&sample);
    for (const uint32_t bytes : {0U, 64U, 191U, 193U}) {
        calendar.sample_bytes = bytes;
        EXPECT_FALSE(arm_calendar_sample(&run_control));
    }
    calendar.sample_bytes = sizeof(sample);
    ++run_control.calendar_sample_base;
    EXPECT_FALSE(arm_calendar_sample(&run_control));
    run_control.calendar_sample_base = UINT64_MAX - 63;
    EXPECT_FALSE(arm_calendar_sample(&run_control));
    EXPECT_EQ(sample.header.complete, 1u);
}

TEST_F(CalendarEagerSample, LastSuccessfulCallbackConfirmsSampleWithoutPrivateResult) {
    handoff_success();
    EXPECT_EQ(sample.header.complete, 0u);

    EXPECT_EQ(aicpu_finish_native_invocation(1, 0), 0);
    EXPECT_EQ(sample.header.complete, 0u);
    EXPECT_EQ(aicpu_finish_native_invocation(0, 0), 0);
    EXPECT_EQ(sample.header.complete, 1u);
}

TEST_F(CalendarEagerSample, ReusedSampleCannotInheritPreviousSuccess) {
    handoff_success();
    ASSERT_EQ(aicpu_finish_native_invocation(0, 0), 0);
    ASSERT_EQ(aicpu_finish_native_invocation(1, 0), 0);
    ASSERT_EQ(sample.header.complete, 1u);

    begin_run(2, /*private_result=*/0);
    handoff_success();
    EXPECT_EQ(sample.header.complete, 0u);
    EXPECT_EQ(aicpu_finish_native_invocation(0, 0), 0);
    EXPECT_EQ(aicpu_finish_native_invocation(1, -57), -57);
    EXPECT_EQ(sample.header.complete, 0u);
}

TEST_F(CalendarEagerSample, LatePlatformErrorPreventsPublishingSuccessfulRuntimeSample) {
    handoff_success();
    EXPECT_EQ(aicpu_finish_native_invocation(0, 0), 0);
    EXPECT_EQ(sample.header.complete, 0u);

    constexpr int32_t platform_error = -57;
    EXPECT_EQ(aicpu_finish_native_invocation(1, platform_error), platform_error);
    EXPECT_EQ(sample.header.complete, 0u);
}

TEST_F(CalendarEagerSample, UnrequestedSampleHasNoCompletion) {
    handoff_success(false);
    EXPECT_EQ(aicpu_finish_native_invocation(0, 0), 0);
    EXPECT_EQ(aicpu_finish_native_invocation(1, 0), 0);
    EXPECT_EQ(sample.header.complete, 0u);
}

TEST_F(CalendarEagerSample, NextRunWithoutARequestCannotConfirmThePreviousSample) {
    handoff_success();
    ASSERT_EQ(aicpu_finish_native_invocation(0, 0), 0);
    ASSERT_EQ(aicpu_finish_native_invocation(1, 0), 0);
    ASSERT_EQ(sample.header.complete, 1u);

    // The owner has consumed the first sample. A later invocation has no request.
    sample.header.complete = 0;
    begin_run(2, /*private_result=*/0);
    handoff_success(false);
    EXPECT_EQ(aicpu_finish_native_invocation(0, 0), 0);
    EXPECT_EQ(aicpu_finish_native_invocation(1, 0), 0);
    EXPECT_EQ(sample.header.complete, 0u);
}

struct alignas(128) CalendarGraphMockImage {
    static constexpr int32_t kWorkers = 6;
    simpler::percounter::PercounterControl control{};
    uint64_t sink_index{0};
    simpler::percounter::PercounterCounter counters[4]{};
    simpler::percounter::PercounterGraphInvocation invocations[2]{};
    simpler::percounter::PercounterGraphTemplate graph_template{1, 1};
    uint64_t graph_entry{0x1000};
    simpler::percounter::PercounterGraphPrepare prepare{};
    alignas(128) simpler::percounter::CalendarHeader calendar{};
    simpler::percounter::CalendarLane lanes[kWorkers]{};
    simpler::percounter::CalendarSpanRecord span{};
    simpler::percounter::CalendarLaneSlice slices[kWorkers]{};
    uint32_t graph_order[2]{0, 1};
    simpler::percounter::CalendarGraphBinding bindings[2]{};
    uint64_t notify_slot{0};
    alignas(128) uint8_t dispatch[512]{};
    alignas(64) simpler::percounter::CalendarExecutionRow rows[kWorkers]{};
    alignas(ChipTaskStorage) uint64_t dummy_storage{0};

    void init(uint32_t workers, uint32_t graphs, uint32_t *progress_word) {
        const uint64_t cal = offsetof(CalendarGraphMockImage, calendar);
        notify_slot = calendar.progress_notify = reinterpret_cast<uint64_t>(progress_word);
        calendar.worker_count = workers;
        calendar.lanes_offset = static_cast<uint32_t>(offsetof(CalendarGraphMockImage, lanes) - cal);
        calendar.span_offset = offsetof(CalendarGraphMockImage, span) - cal;
        calendar.span_count = graphs ? 1 : 0;
        calendar.graph_order_offset = static_cast<uint32_t>(offsetof(CalendarGraphMockImage, graph_order) - cal);
        calendar.notify_slots_offset = static_cast<uint32_t>(offsetof(CalendarGraphMockImage, notify_slot) - cal);
        calendar.notify_slots_count = 1;
        calendar.patch_offset = offsetof(CalendarGraphMockImage, bindings) - cal;
        calendar.source_bytes = calendar.dispatch_offset = offsetof(CalendarGraphMockImage, dispatch) - cal;
        calendar.replica_stride = 128;
        calendar.graph_output_end = offsetof(CalendarGraphMockImage, rows) - cal;
        control.counters_offset = offsetof(CalendarGraphMockImage, counters);
        calendar.execution_bytes = static_cast<uint32_t>(sizeof(CalendarGraphMockImage) - cal);
        span.slices_offset = offsetof(CalendarGraphMockImage, slices) - cal;
        span.rows_offset = calendar.source_bytes;
        span.binding_offset = calendar.dispatch_offset;
        for (uint32_t w = 0; w < workers; ++w) {
            lanes[w].dispatch_replica_stride = calendar.replica_stride;
            lanes[w].rows_offset =
                static_cast<uint32_t>(offsetof(CalendarGraphMockImage, rows) + w * sizeof(rows[0]) - cal);
        }
        control.table_task_count = 2;
        control.task_count = control.table_task_count + graphs;
        for (uint32_t g = 0; g < graphs; ++g)
            invocations[g] = {
                offsetof(CalendarGraphMockImage, graph_template), g, control.table_task_count + g, 1, 0, 0
            };
        control.sink_count = 1;
        control.sinks_offset = offsetof(CalendarGraphMockImage, sink_index);
        control.graph_invocation_count = graphs;
        control.graph_invocations_offset = offsetof(CalendarGraphMockImage, invocations);
        control.graph_templates_offset = graphs ? offsetof(CalendarGraphMockImage, graph_template) : 0;
        control.graph_templates_bytes = graphs ? sizeof(graph_template) + sizeof(graph_entry) : 0;
        control.graph_prepare_offset = offsetof(CalendarGraphMockImage, prepare);
        control.calendar_offset = cal;
        control.image_bytes = sizeof(CalendarGraphMockImage);
        control.graph_storage_address = reinterpret_cast<uint64_t>(&dummy_storage);
        control.graph_storage_count = control.table_task_count;
    }
};

namespace graph_prepare_tests {
using namespace simpler::percounter;

constexpr uint32_t kBodySize = 12;
constexpr uint32_t kEntryCount = kBodySize + 2;
constexpr uint32_t kLastKernelId = 37;
constexpr uint64_t kLastEntry = 0x2000;

std::vector<std::byte> scalar_graph(uint32_t boundary_tensors = 0) {
    std::vector<std::byte> image(sizeof(Graph));
    Graph graph{};
    graph.graph_key = 17;
    graph.task_count = graph.root_count = graph.scalar_arg_count = kBodySize;
    graph.kernel_argument_words = kBodySize * 8;
    graph.boundary_scalar_count = 1;
    graph.boundary_tensor_count = boundary_tensors;
    std::vector<GraphSubTask> tasks(kBodySize);
    std::vector<uint16_t> roots(kBodySize);
    for (uint32_t i = 0; i < kBodySize; ++i) {
        roots[i] = i;
        auto &task = tasks[i];
        std::fill(std::begin(task.kernel_id), std::end(task.kernel_id), INVALID_KERNEL_ID);
        task.kernel_id[0] = 0;
        task.active_mask = LaneMask::aic();
        task.logical_block_num = task.total_required_subtasks = task.scalar_count = 1;
        task.scalar_offset = i;
    }
    auto &mix = tasks.back();
    mix.active_mask = LaneMask::all();
    mix.total_required_subtasks = 3;
    mix.kernel_id[1] = 36;
    mix.kernel_id[2] = kLastKernelId;
    graph.off_fanin_offsets = graph.off_fanout_offsets = append_section(image, std::vector<int32_t>(kBodySize + 1));
    graph.off_root_indices = append_section(image, roots);
    graph.off_sub_task_offsets = append_section(image, std::vector<uint64_t>(kBodySize));
    graph.off_sub_tasks = append_section(image, tasks);
    graph.off_scalars = append_section(image, std::vector<uint64_t>(kBodySize));
    graph.off_scalar_inheritance =
        append_section(image, std::vector<GraphScalarInheritance>(kBodySize, GraphScalarInheritance::from_boundary(0)));
    size_t bytes = 0;
    always_assert(graph_execution_storage_bytes(kBodySize, 0, kBodySize, 0, &bytes));
    graph.execution_storage_bytes = bytes;
    graph.total_bytes = image.size();
    std::memcpy(image.data(), &graph, sizeof(graph));
    return image;
}

class CalendarInvocation : public ::testing::Test {
protected:
    static constexpr uint32_t kWindow = 8;
    static constexpr uint32_t kCount = kWindow + 1;
    static constexpr uint32_t kTaskCount = 2 * kCount;
    // An ordinary task precedes each Graph in the source table.
    static constexpr uint32_t shell_id(uint32_t rank) { return 2 * rank + 1; }
    struct Image {
        PercounterControl control{};
        PercounterGraphInvocation invocations[kCount]{};
        PercounterGraphTemplate body{};
        uint64_t entries[kEntryCount]{};
        PercounterCounter counters[kTaskCount + kCount * kBodySize]{};
        PercounterGraphPrepare prepare{};
        CalendarHeader calendar{};
        uint32_t order[kCount]{2, 0, 1, 3, 4, 5, 6, 8, 7};
        CalendarGraphBinding bindings[kCount]{};
        CalendarGraphTask tasks[kBodySize]{};
        CalendarExecutionExtra extras[kCount][kBodySize]{};
        alignas(
            128
        ) uint8_t copies[kCount][kBodySize][(CALENDAR_DISPATCH_REPLICAS - 1) * CALENDAR_PREFETCH_LINE_BYTES]{};
        CalendarDispatch dispatches[kCount][CALENDAR_DISPATCH_REPLICAS]{};
    } image;
    Runtime runtime{};
    TestGraphImageObject graph{scalar_graph()};
    ChipTaskStorage shells[kTaskCount]{};
    uint64_t scalars[kCount]{};
    std::unique_ptr<AlignedStorage> storage[kCount];
    PercounterGraphProfile profiles[kCount]{};

    void SetUp() override {
        constexpr uint32_t workers = 6;
        GraphImageValue recorded{};
        ASSERT_TRUE(graph_image_decode_framed(graph.view(), graph.image_offset(), &recorded));
        HostGraphTemplate body{};
        ASSERT_EQ(read_graph_tasks(graph.view(), recorded, workers, &body).status, TemplateStatus::OK);
        const auto resolve = [](int32_t id) -> uint64_t {
            if (id == 0) return 0x1000;
            if (id == 36) return 0x1800;
            return id == kLastKernelId ? kLastEntry : 0;
        };
        std::vector<GraphInstanceLayout> instances;
        for (uint32_t rank = 0; rank < kCount; ++rank)
            instances.push_back({shell_id(rank), 0, kTaskCount + rank * kBodySize, kBodySize});
        PercounterLayout layout{};
        layout.task_count = kTaskCount + kCount * kBodySize;
        layout.table_task_count = kTaskCount;
        layout.graph_invocation_count = kCount;
        layout.graph_invocations_offset = offsetof(Image, invocations);
        layout.graph_templates_offset = offsetof(Image, body);
        layout.graph_templates_bytes = sizeof(image.body) + sizeof(image.entries);
        layout.graph_prepare_offset = offsetof(Image, prepare);
        layout.upload_size = layout.counters_offset = offsetof(Image, counters);
        const ExternalAddresses external{reinterpret_cast<uint64_t>(shells), kTaskCount};
        ASSERT_TRUE(build_tables({}, layout, &image, external, {&body, 1, nullptr, kCount}, resolve, instances));
        ASSERT_EQ(image.control.graph_templates_offset, offsetof(Image, body));
        ASSERT_EQ(image.control.graph_templates_bytes, sizeof(image.body) + sizeof(image.entries));
        ASSERT_EQ(image.body.task_count, kBodySize);
        ASSERT_EQ(image.body.entry_count, kEntryCount);
        ASSERT_EQ(image.entries[kEntryCount - 1], kLastEntry);
        auto &control = image.control;
        control.calendar_offset = offsetof(Image, calendar);
        control.profiling_address = reinterpret_cast<uint64_t>(profiles);
        control.profiling_bytes = sizeof(profiles);
        auto &header = image.calendar;
        header.worker_count = workers;
        header.source_bytes = sizeof(Image) - control.calendar_offset;
        header.graph_order_offset = offsetof(Image, order) - control.calendar_offset;
        header.patch_offset = offsetof(Image, bindings) - control.calendar_offset;
        header.replica_stride = sizeof(CalendarDispatch);
        control.image_bytes = sizeof(image);
        image.prepare.scheduled_graph_steps = kCount;
        for (uint32_t i = 0; i < kBodySize; ++i) {
            auto &t = image.tasks[i];
            std::fill_n(t.bindings, 3, UINT32_MAX);
            t.extra = i * sizeof(CalendarExecutionExtra);
            t.mask = body.tasks[i].active_mask;
            t.rows = body.tasks[i].subtask_total;
            t.timing_slot = TASK_TIMING_SLOT_NONE;
        }
        // Only the last MIX task's AIV1 has a dispatch. All active roles consume template entries.
        image.tasks[kBodySize - 1].bindings[2] = 0;
        reset_calendar_graph_prepare_counters(image.prepare, calendar_full_lane_cut(header));
        runtime.publish_graph_section(GraphSectionSource::HostSnapshot, graph.address(), graph.section_bytes());
        GraphExecutionStorageLayout execution_layout{};
        ASSERT_TRUE(graph_kernel_execution_layout(*graph.graph(), &execution_layout));
        for (uint32_t rank = 0; rank < kCount; ++rank) {
            ASSERT_EQ(image.invocations[rank].template_offset, offsetof(Image, body));
            ASSERT_EQ(image.invocations[rank].shell_task_id, shell_id(rank));
            auto &g = image.bindings[rank];
            g.tasks = offsetof(Image, tasks) - control.calendar_offset;
            g.task_count = kBodySize;
            g.bindings = offsetof(Image, dispatches) + rank * sizeof(image.dispatches[0]) - control.calendar_offset;
            g.binding_count = 1;
            g.auxiliary = offsetof(Image, extras) + rank * sizeof(image.extras[0]) - control.calendar_offset;
            g.auxiliary_bytes = sizeof(image.extras[0]);
            g.argument_base = reinterpret_cast<uint64_t>(image.copies[rank]);
            g.argument_bytes = sizeof(image.copies[rank]);
            auto &shell = shells[shell_id(rank)];
            shell.slot.task_kind = TaskKind::GRAPH;
            shell.task.graph_image_offset = graph.image_offset();
            shell.task.packed_buffer_base = shell.task.packed_buffer_end = &scalars[rank];
            shell.payload.scalar_count = 1;
            scalars[rank] = 11 * (rank + 1);
            shell.payload.bind_regions(nullptr, &scalars[rank], nullptr);
            storage[rank] = std::make_unique<AlignedStorage>(execution_layout.total_bytes);
            shell.task.graph_execution_address = reinterpret_cast<uint64_t>(storage[rank]->data());
            shell.task.graph_execution_bytes = execution_layout.total_bytes;
        }
    }
};

TEST_F(CalendarInvocation, StartupClaimBindsWholeFirstGraphAndLeavesLaterInvocationsForRun) {
    image.calendar.initial_graph_invocation = image.order[0] + 1;
    uint64_t tasks = 0;
    EXPECT_FALSE(
        calendar_graph_prepare_step(&runtime, &image.control, 1, &tasks, nullptr, CalendarPreparePhase::STARTUP)
    );
    ASSERT_EQ(image.prepare.error, 0U);
    ASSERT_EQ(tasks, kBodySize);
    EXPECT_TRUE(calendar_start_ready(&image.control, image.calendar, image.prepare));
    EXPECT_FALSE(
        calendar_graph_prepare_step(&runtime, &image.control, 0, &tasks, nullptr, CalendarPreparePhase::STARTUP)
    );
    EXPECT_EQ(tasks, kBodySize);
    EXPECT_EQ(shells[shell_id(0)].slot.graph_context.load(), nullptr);
    EXPECT_EQ(profiles[2].materializer_thread_id, 1U);
    for (uint32_t r = 0; r < CALENDAR_DISPATCH_REPLICAS; ++r) {
        const auto &dispatch = image.dispatches[2][r];
        EXPECT_EQ(dispatch.profile_task_id, image.invocations[2].body_base + kBodySize - 1);
        if (r) {
            EXPECT_EQ(
                dispatch.args_address,
                reinterpret_cast<uint64_t>(image.copies[2][kBodySize - 1]) + (r - 1) * CALENDAR_PREFETCH_LINE_BYTES
            );
        }
        EXPECT_EQ(dispatch.kernel_entry, kLastEntry);
        EXPECT_EQ(dispatch.kernel_id, kLastKernelId);
        ASSERT_NE(dispatch.args_address, 0U);
        EXPECT_EQ(*reinterpret_cast<uint64_t *>(dispatch.args_address), 33U);
    }
    EXPECT_TRUE(calendar_graph_prepare_step(&runtime, &image.control, 0, &tasks));
    EXPECT_EQ(tasks, 2 * kBodySize);
    EXPECT_EQ(image.prepare.published_step, 2U);
    for (uint32_t r = 0; r < CALENDAR_DISPATCH_REPLICAS; ++r) {
        const auto &first = image.dispatches[2][r];
        const auto &second = image.dispatches[0][r];
        EXPECT_EQ(second.kernel_entry, kLastEntry);
        EXPECT_EQ(second.kernel_id, kLastKernelId);
        ASSERT_NE(second.args_address, 0U);
        EXPECT_NE(second.args_address, first.args_address);
        EXPECT_EQ(*reinterpret_cast<const uint64_t *>(second.args_address), 11U);
        EXPECT_EQ(*reinterpret_cast<const uint64_t *>(first.args_address), 33U);
    }
}

TEST_F(CalendarInvocation, OrderWorkerCanExpandFirstGraphBeforeLanesFinishButMustWaitForCounters) {
    uint32_t lifecycle{};
    runtime.set_worker_count(image.calendar.worker_count);
    runtime.publish_scheduler_bootstrap(
        SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&image.control),
        reinterpret_cast<uint64_t>(&lifecycle)
    );
    auto &calendar = image.calendar;
    calendar.initial_graph_invocation = image.order[0] + 1;
    calendar.boundary_count = 1;
    image.invocations[image.order[1]].entry_boundary = 1;
    calendar.bootstrap_lane_cut = 2;
    begin_calendar_graph_bootstrap(image.prepare, calendar);

    AicpuExecutor executor{};
    constexpr int32_t participants = 5;
    constexpr int32_t owner = participants - 1;
    executor.early_graph_state_.store(AicpuExecutor::kEarlyGraph);
    executor.early_graph_threads_[owner].partition_done = true;
    executor.early_orders_ready_.store(true);
    executor.counter_init_.store(AicpuExecutor::CounterInit::Running);
    EXPECT_FALSE(executor.early_graph_idle_step(&runtime, owner, participants));
    EXPECT_EQ(image.prepare.next_graph_step, 0u);

    executor.counter_init_.store(AicpuExecutor::CounterInit::Idle);
    (void)executor.early_graph_idle_step(&runtime, owner, participants);
    ASSERT_EQ(image.prepare.error, 0u);
    EXPECT_EQ(executor.early_graph_threads_[owner].tasks_prepared, kBodySize);
    EXPECT_EQ(image.prepare.next_graph_step, 1u);
    EXPECT_EQ(image.prepare.published_step, 0u);
    EXPECT_FALSE(calendar_start_ready(&image.control, calendar, image.prepare));

    image.prepare.assembled_lane_cut = calendar.bootstrap_lane_cut;
    advance_published_calendar_graphs(&image.control, image.prepare, image.invocations, image.order, kCount);
    EXPECT_TRUE(calendar_start_ready(&image.control, calendar, image.prepare));
    EXPECT_EQ(image.prepare.published_step, 1u);
}

TEST_F(CalendarInvocation, MatchingTotalsCannotHideAnIncompatibleGraphTask) {
    image.tasks[kBodySize - 1].mask = 2;
    uint64_t tasks = 0;
    EXPECT_FALSE(calendar_graph_prepare_step(&runtime, &image.control, 0, &tasks));
    EXPECT_EQ(image.prepare.error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_ARGUMENTS));
    EXPECT_EQ(image.prepare.published_step, 0U);
    EXPECT_EQ(image.invocations[2].prep_state, PERCOUNTER_GRAPH_PREP_PENDING);
    EXPECT_EQ(image.dispatches[2][0].kernel_entry, 0U);
}

TEST_F(CalendarInvocation, InvalidLocalBindingCannotPublishOrWriteTheNextInstance) {
    image.tasks[kBodySize - 1].bindings[2] = image.bindings[2].binding_count;
    uint64_t tasks = 0;
    EXPECT_FALSE(calendar_graph_prepare_step(&runtime, &image.control, 0, &tasks));
    EXPECT_EQ(image.prepare.error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_ARGUMENTS));
    EXPECT_EQ(image.prepare.published_step, 0U);
    EXPECT_EQ(tasks, 0U);
    EXPECT_EQ(image.invocations[2].prep_state, PERCOUNTER_GRAPH_PREP_PENDING);
    EXPECT_EQ(image.dispatches[2][1].kernel_entry, 0u);
}

TEST_F(CalendarInvocation, ActiveRoleWithoutADispatchStillRequiresAnEntry) {
    image.entries[0] = 0;
    uint64_t tasks = 0;
    EXPECT_FALSE(calendar_graph_prepare_step(&runtime, &image.control, 0, &tasks));
    EXPECT_EQ(image.prepare.error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_CALLABLE));
    EXPECT_EQ(image.prepare.published_step, 0U);
    EXPECT_EQ(tasks, 0U);
    EXPECT_EQ(image.dispatches[2][0].kernel_entry, 0U);
}

TEST_F(CalendarInvocation, TemplateCannotReadAnEntryPastItsDeclaredRegion) {
    image.control.graph_templates_bytes -= sizeof(uint64_t);
    uint64_t tasks = 0;
    EXPECT_FALSE(calendar_graph_prepare_step(&runtime, &image.control, 0, &tasks));
    EXPECT_EQ(image.prepare.error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_ARGUMENTS));
    EXPECT_EQ(image.prepare.published_step, 0U);
    EXPECT_EQ(tasks, 0U);
    EXPECT_EQ(image.dispatches[2][0].kernel_entry, 0U);
}

TEST_F(CalendarInvocation, ArgumentIntervalMustCoverEveryTaskExactly) {
    image.bindings[2].argument_bytes -= CALENDAR_PREFETCH_LINE_BYTES;
    uint64_t tasks = 0;
    EXPECT_FALSE(calendar_graph_prepare_step(&runtime, &image.control, 0, &tasks));
    EXPECT_EQ(image.prepare.error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_ARGUMENTS));
    EXPECT_EQ(image.prepare.published_step, 0U);
    EXPECT_EQ(tasks, 0U);
    EXPECT_EQ(image.dispatches[2][0].kernel_entry, 0u);
}

TEST_F(CalendarInvocation, OrdinaryPrefixHoldsNinthClaimUntilFirstInvocationPublishes) {
    uint64_t tasks = 0;
    EXPECT_FALSE(
        calendar_graph_prepare_step(&runtime, &image.control, 0, &tasks, nullptr, CalendarPreparePhase::STARTUP)
    );
    ASSERT_TRUE(calendar_start_ready(&image.control, image.calendar, image.prepare));
    ASSERT_EQ(tasks, 0U);

    std::promise<void> claimed, resume;
    auto released = resume.get_future();
    uint64_t first_tasks = 0;
    std::thread first([&] {
        // The first timestamp follows the claim and precedes the first body write.
        g_run_clock = [&, tick = uint64_t{0}]() mutable {
            if (++tick == 1) {
                claimed.set_value();
                released.wait();
            }
            return tick;
        };
        calendar_graph_prepare_step(&runtime, &image.control, 0, &first_tasks);
    });
    claimed.get_future().wait();
    for (uint32_t step = 1; step < kWindow; ++step) {
        SCOPED_TRACE(step);
        EXPECT_TRUE(calendar_graph_prepare_step(&runtime, &image.control, 1, &tasks));
        EXPECT_EQ(tasks, step * kBodySize);
        EXPECT_EQ(image.invocations[image.order[step]].prep_state, PERCOUNTER_GRAPH_PREP_MATERIALIZED);
    }
    const uint32_t ninth = image.order[kWindow];
    EXPECT_TRUE(calendar_graph_prepare_step(&runtime, &image.control, 1, &tasks));
    EXPECT_EQ(tasks, (kWindow - 1) * kBodySize);
    EXPECT_EQ(image.prepare.next_graph_step, kWindow);
    EXPECT_EQ(shells[shell_id(ninth)].slot.graph_context.load(), nullptr);
    EXPECT_EQ(image.prepare.published_step, 0U);
    EXPECT_EQ(image.prepare.cluster_ready[0].state, 0U);
    EXPECT_EQ(image.prepare.cluster_ready[1].state, 0U);
    resume.set_value();
    first.join();

    EXPECT_EQ(first_tasks, kBodySize);
    EXPECT_EQ(profiles[2].prefix_ticks, 0U);
    EXPECT_EQ(profiles[2].completion_relocate_ticks, 0U);
    EXPECT_EQ(profiles[2].task_bind_ticks, 1U);
    ASSERT_EQ(image.prepare.published_step, kWindow);
    EXPECT_FALSE(calendar_graph_prepare_step(&runtime, &image.control, 1, &tasks));
    EXPECT_EQ(tasks, kWindow * kBodySize);
    EXPECT_EQ(image.prepare.next_graph_step, kCount);
    EXPECT_EQ(image.prepare.published_step, kCount);
    for (int cluster = 0; cluster < 2; ++cluster)
        EXPECT_EQ(image.prepare.cluster_ready[cluster].state, uint64_t{kCount} << PERCOUNTER_GRAPH_READY_STEP_SHIFT);
    for (uint32_t rank = 0; rank < kCount; ++rank) {
        EXPECT_EQ(profiles[rank].materializer_thread_id, rank == 2 ? 0U : 1U);
        const auto *execution = graph_execution_from_outer_slot(shells[shell_id(rank)].slot);
        ASSERT_NE(execution, nullptr);
        ASSERT_EQ(graph_execution_phase(*execution), GraphExecutionPhase::MATERIALIZED);
        for (uint32_t local = 0; local < kBodySize; ++local)
            EXPECT_EQ(execution->kernel_arguments(local)[0], scalars[rank]);
    }
}

TEST_F(CalendarInvocation, LastDispatchFailurePreservesReadyPrefixAndStopsFurtherClaims) {
    uint64_t tasks = 0;
    ASSERT_TRUE(calendar_graph_prepare_step(&runtime, &image.control, 0, &tasks));
    ASSERT_EQ(image.prepare.published_step, 1U);
    image.entries[kEntryCount - 1] = 0;
    EXPECT_FALSE(calendar_graph_prepare_step(&runtime, &image.control, 1, &tasks));
    EXPECT_EQ(image.prepare.error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_CALLABLE));
    EXPECT_EQ(image.prepare.error_invocation, 1U);
    EXPECT_EQ(image.prepare.aborted, 1U);
    EXPECT_EQ(image.invocations[0].prep_state, PERCOUNTER_GRAPH_PREP_PENDING);
    const auto *failed = graph_execution_from_outer_slot(shells[shell_id(0)].slot);
    ASSERT_NE(failed, nullptr);
    EXPECT_EQ(graph_execution_phase(*failed), GraphExecutionPhase::SUBMITTED);
    EXPECT_FALSE(calendar_graph_prepare_step(&runtime, &image.control, 0, &tasks));
    EXPECT_EQ(shells[shell_id(1)].slot.graph_context.load(), nullptr);
    EXPECT_EQ(tasks, kBodySize);
    EXPECT_EQ(image.prepare.published_step, 1U);
    for (int cluster = 0; cluster < 2; ++cluster)
        EXPECT_EQ(
            image.prepare.cluster_ready[cluster].state,
            (uint64_t{1} << PERCOUNTER_GRAPH_READY_STEP_SHIFT) | PERCOUNTER_GRAPH_READY_FAILED
        );
}

TEST_F(CalendarInvocation, GraphTensorCopiesUsePacketRelativeVectorAddresses) {
    const auto recorded = make_test_graph_image(0x1234, 0x1000);
    const TestGraphImageObject object(recorded);
    OuterHeap heap(recorded, 0, GraphArgumentStorage::KERNEL_ARGUMENTS);
    auto *execution = heap.initialize_execution(object, 0x2000, 17);
    ASSERT_NE(execution, nullptr);
    ASSERT_TRUE(graph_execution_materialize_body(*execution, heap.image()));
    graph_execution_publish_materialized(*execution);

    // Each child has one Tensor and one Scalar. Only the second has a dispatch,
    // but its copies must follow all three descriptor/vector pairs of the first.
    auto &binding = image.bindings[0];
    binding.task_count = 2;
    binding.argument_bytes = 2 * 3 * 192;
    image.tasks[1].bindings[0] = 0;
    CalendarGraphWriter writer{
        image.calendar, binding, calendar_execution_at(&image.control), image.counters + kTaskCount,
        kTaskCount,     nullptr
    };
    const auto base = reinterpret_cast<uint64_t>(shells);
    const uint64_t *entry = image.entries;
    for (uint32_t local = 0; local < 2; ++local)
        ASSERT_EQ(
            bind_calendar_graph_task(&image.control, writer, *execution, local, base, entry, image.entries + 2),
            SchedulerGraphResult::OK
        );
    ASSERT_TRUE(writer.write_exits());
    const auto primary = reinterpret_cast<uint64_t>(execution->task_argument_pool) + 64;
    const auto copies = reinterpret_cast<uint64_t>(image.copies[0]) + 3 * 192;
    for (uint32_t r = 0; r < 4; ++r) {
        const auto &dispatch = image.dispatches[0][r];
        const auto address = r ? copies + (r - 1) * 192 + 128 : primary;
        ASSERT_EQ(dispatch.args_address, address - base);
        const auto prefetch = calendar_decode_argument_prefetch(dispatch.prefetch_word);
        EXPECT_EQ(prefetch.tensor_distance, r ? 128U : 192U);
        EXPECT_EQ(prefetch.tensor_count, 1U);
        EXPECT_EQ(prefetch.argument_count, 2U);
        const auto *args = reinterpret_cast<const uint64_t *>(base + dispatch.args_address);
        ASSERT_EQ(args[0], address - (r ? 128 : 192));
        EXPECT_EQ(std::memcmp(reinterpret_cast<const void *>(args[0]), execution->task_tensor_pool + 1, 128), 0);
        EXPECT_EQ(args[1], 18U);
    }
}

TEST_F(CalendarInvocation, WideGraphBindsAllReplicasInEachInvocation) {
    auto recorded = make_test_graph_image(0x1234, 0x1000);
    Graph header = *reinterpret_cast<const Graph *>(recorded.data());
    auto *tasks = reinterpret_cast<GraphSubTask *>(recorded.data() + header.off_sub_tasks);
    tasks[0].tensor_count = tasks[1].tensor_offset = 33;
    tasks[0].scalar_count = tasks[1].scalar_offset = 5;
    tasks[1].tensor_count = 48;
    tasks[1].scalar_count = 17;
    header.tensor_arg_count = 81;
    header.scalar_arg_count = 22;
    header.kernel_argument_words = 40 + 72;
    header.off_tensors =
        append_section(recorded, std::vector<simpler::hbg::TensorData>(81, make_test_tensor(0, TaskId::make_param(0))));
    std::vector<uint64_t> values(22);
    for (uint32_t i = 0; i < 22; ++i)
        values[i] = UINT64_MAX - i;
    header.off_scalars = append_section(recorded, values);
    std::vector<GraphScalarInheritance> inheritance(22, GraphScalarInheritance::self_value());
    inheritance.back() = GraphScalarInheritance::from_boundary(0);
    header.off_scalar_inheritance = append_section(recorded, inheritance);
    size_t bytes = 0;
    ASSERT_TRUE(graph_execution_storage_bytes(2, 81, 22, 1, &bytes));
    header.execution_storage_bytes = bytes;
    header.total_bytes = recorded.size();
    std::memcpy(recorded.data(), &header, sizeof(header));
    const TestGraphImageObject object(recorded);
    GraphImageValue decoded{};
    ASSERT_TRUE(graph_image_decode_framed(object.view(), object.image_offset(), &decoded));
    HostGraphTemplate body{};
    ASSERT_EQ(read_graph_tasks(object.view(), decoded, 3, &body).status, TemplateStatus::OK);
    ASSERT_EQ(body.argument_bytes, 3 * (4544 + 6720));
    std::unique_ptr<OuterHeap> heaps[2];
    alignas(128) uint8_t copies[2][3 * (4544 + 6720)]{};
    image.tasks[1].bindings[0] = 0;
    const auto base = reinterpret_cast<uint64_t>(shells);
    for (uint32_t rank = 0; rank < 2; ++rank) {
        heaps[rank] = std::make_unique<OuterHeap>(recorded, 0, GraphArgumentStorage::KERNEL_ARGUMENTS);
        auto *execution = heaps[rank]->initialize_execution(object, 0x2000 + rank * 64, 17 + rank);
        ASSERT_NE(execution, nullptr);
        ASSERT_TRUE(graph_execution_materialize_body(*execution, heaps[rank]->image()));
        auto &binding = image.bindings[rank];
        binding.task_count = 2;
        binding.argument_bytes = body.argument_bytes;
        binding.argument_base = reinterpret_cast<uint64_t>(copies[rank]);
        CalendarGraphWriter writer{
            image.calendar, binding, calendar_execution_at(&image.control), image.counters + kTaskCount,
            kTaskCount,     nullptr
        };
        const uint64_t *entry = image.entries;
        for (uint32_t local = 0; local < 2; ++local)
            ASSERT_EQ(
                bind_calendar_graph_task(&image.control, writer, *execution, local, base, entry, image.entries + 2),
                SchedulerGraphResult::OK
            );
        ASSERT_TRUE(writer.write_exits());
        graph_execution_publish_materialized(*execution);
    }
    for (uint32_t rank = 0; rank < 2; ++rank) {
        const auto copy_base = image.bindings[rank].argument_base + 3 * 4544;
        for (uint32_t r = 0; r < 4; ++r) {
            const auto &dispatch = image.dispatches[rank][r];
            const auto address = base + dispatch.args_address;
            if (r) ASSERT_EQ(address, copy_base + (r - 1) * 6720 + 48 * 128);
            const auto *args = reinterpret_cast<const uint64_t *>(address);
            const auto hint = calendar_decode_argument_prefetch(dispatch.prefetch_word);
            EXPECT_EQ(hint.argument_count, 65U);
            EXPECT_EQ(hint.tensor_count, 48U);
            EXPECT_EQ(hint.tensor_distance, r ? 48 * 128 : 48 * 128 + 320);
            for (uint32_t i = 0; i < 48; ++i) {
                ASSERT_EQ(args[i], address - hint.tensor_distance + i * 128);
                EXPECT_EQ(reinterpret_cast<const simpler::hbg::Tensor *>(args[i])->buffer.addr, 0x2000 + rank * 64);
            }
            for (uint32_t i = 0; i < 16; ++i)
                EXPECT_EQ(args[48 + i], values[5 + i]);
            EXPECT_EQ(args[64], 17 + rank);
        }
    }
}

TEST_F(CalendarInvocation, RelocatedOwnerBindsGraphShellFromPacketAndRejectsInvalidShell) {
    struct alignas(ChipTaskStorage) Packet {
        SharedMemoryHeader header{};
        alignas(ChipTaskStorage) ChipTaskStorage tasks[kTaskCount]{};
        uint64_t scalars[kCount]{};
        simpler::hbg::Tensor tensors[kCount]{};
    } packet{};
    TestGraphImageObject with_tensor{scalar_graph(/*boundary_tensors=*/1)};
    runtime.publish_graph_section(GraphSectionSource::HostSnapshot, with_tensor.address(), with_tensor.section_bytes());
    ChipTaskStorage bindings[kCount]{};
    std::memset(bindings, 0xcc, sizeof(bindings));
    packet.header.tasks.initial_storage = packet.tasks;
    packet.header.tasks.total_tasks = kTaskCount;
    for (uint32_t rank = 0; rank < kCount; ++rank) {
        auto &source = packet.tasks[shell_id(rank)];
        source.bind_initial_task(shells[shell_id(rank)]);
        packet.scalars[rank] = scalars[rank];
        packet.tensors[rank] = make_test_boundary(0x1000 + 64 * rank);
        source.payload.tensor_count = 1;
        source.payload.bind_regions(&packet.tensors[rank], &packet.scalars[rank], nullptr);
    }
    runtime.set_gm_sm_ptr(&packet.header);
    runtime.dev.host_total_tasks = kTaskCount;
    runtime.dev.sm_image_bytes = sizeof(packet);
    alignas(128) std::array<std::byte, offsetof(Image, counters)> inputs;
    std::memcpy(inputs.data(), &image, inputs.size());
    image.control.packet_graph_inputs = reinterpret_cast<uint64_t>(inputs.data());
    std::fill_n(image.entries, kEntryCount, 0);
    image.control.argument_base_field = reinterpret_cast<uint64_t>(&packet.header.tasks.initial_storage);
    image.control.graph_storage_address = reinterpret_cast<uint64_t>(bindings);
    ASSERT_EQ(image.control.graph_storage_count, kTaskCount);

    uint64_t tasks = 0;
    const uint32_t first = image.order[0];
    const uint32_t second = image.order[1];
    ASSERT_TRUE(calendar_graph_prepare_step(&runtime, &image.control, 0, &tasks));
    ASSERT_EQ(image.prepare.error, 0U);
    EXPECT_EQ(tasks, kBodySize);
    ASSERT_EQ(bindings[first].slot.task_kind, TaskKind::GRAPH);
    EXPECT_EQ(bindings[first].payload.image_arguments, &packet.tasks[shell_id(first)].payload);
    const auto *execution = graph_execution_from_outer_slot(bindings[first].slot);
    ASSERT_NE(execution, nullptr);
    EXPECT_EQ(graph_execution_phase(*execution), GraphExecutionPhase::MATERIALIZED);
    ASSERT_EQ(execution->boundary_tensor_count, 1);
    ASSERT_EQ(execution->boundary_tensors, &packet.tensors[first]);
    EXPECT_EQ(execution->boundary_tensors[0].buffer.addr, 0x1000 + 64 * first);
    for (uint32_t local = 0; local < kBodySize; ++local)
        EXPECT_EQ(execution->kernel_arguments(local)[0], packet.scalars[first]);
    const auto base = reinterpret_cast<uint64_t>(packet.tasks);
    const auto original = reinterpret_cast<uint64_t>(execution->kernel_arguments(kBodySize - 1));
    const auto copies = reinterpret_cast<uint64_t>(image.copies[first][kBodySize - 1]);
    for (uint32_t r = 0; r < CALENDAR_DISPATCH_REPLICAS; ++r) {
        const auto &dispatch = image.dispatches[first][r];
        const auto expected = r == 0 ? original : copies + (r - 1) * CALENDAR_PREFETCH_LINE_BYTES;
        EXPECT_EQ(dispatch.kernel_entry, kLastEntry);
        EXPECT_EQ(dispatch.kernel_id, kLastKernelId);
        ASSERT_EQ(dispatch.args_address, expected - base) << "replica " << r;
        EXPECT_EQ(*reinterpret_cast<const uint64_t *>(base + dispatch.args_address), packet.scalars[first]);
    }
    EXPECT_EQ(reinterpret_cast<const uint8_t *>(&bindings[second])[0], 0xccU);

    auto &source = packet.tasks[shell_id(second)];
    const auto expect_rejected = [&](const char *reason) {
        SCOPED_TRACE(reason);
        reset_calendar_graph_prepare_counters(image.prepare, calendar_full_lane_cut(image.calendar));
        image.prepare.next_graph_step = 1;
        EXPECT_FALSE(calendar_graph_prepare_step(&runtime, &image.control, 1, &tasks));
        EXPECT_EQ(image.prepare.error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_ARGUMENTS));
        EXPECT_EQ(image.prepare.error_invocation, second + 1);
        EXPECT_EQ(reinterpret_cast<const uint8_t *>(&bindings[second])[0], 0xccU);
    };

    source.slot.task_kind = TaskKind::KERNEL;
    expect_rejected("ordinary task");
    source.slot.task_kind = TaskKind::GRAPH;
    source.payload.image_arguments = &packet.tasks[shell_id(first)].payload;
    expect_rejected("indirect packet arguments");

    source.payload.bind_regions(&packet.tensors[second], reinterpret_cast<uint64_t *>(packet.tasks), nullptr);
    expect_rejected("scalar inside task table");
    source.payload.bind_regions(&packet.tensors[second], reinterpret_cast<uint64_t *>(&packet + 1), nullptr);
    expect_rejected("scalar past packet");

    source.payload.bind_regions(&packet.tensors[second], &packet.scalars[second], nullptr);
    runtime.dev.sm_image_bytes = offsetof(Packet, tensors) + (second + 1) * sizeof(simpler::hbg::Tensor) - 1;
    expect_rejected("truncated tensor descriptor");

    runtime.dev.sm_image_bytes = sizeof(packet);
    runtime.dev.scheduler_bootstrap.packet_calendar_offset = offsetof(Packet, tensors);
    expect_rejected("tensor points into appended Calendar");
}

}  // namespace graph_prepare_tests

TEST_F(CalendarFinalizer, GraphPrepareErrorSettlesOnlyWhenInitialized) {
    for (const bool initialized : {false, true}) {
        header().store(SIMPLER_ERROR_NONE);
        executor.reset_entry_state();
        begin_run(1, reinterpret_cast<uint64_t>(&result_storage));
        CalendarGraphMockImage image{};
        uint32_t progress_word = 0;
        image.init(3, 1, &progress_word);
        if (initialized) {
            simpler::percounter::reset_calendar_graph_prepare_counters(image.prepare, 0);
            simpler::percounter::calendar_prepare_fail(
                &image.control, image.prepare, 2, SchedulerGraphResult::ASYNC_COMPLETION_INVALID
            );
        } else {
            image.prepare.error = static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT);
            image.prepare.error_claim = 1;
        }
        runtime.publish_scheduler_bootstrap(
            SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&image.control),
            reinterpret_cast<uint64_t>(&lifecycle)
        );
        executor.graph_prepare_initialized_.store(initialized, std::memory_order_release);
        const int32_t expected = initialized ? SIMPLER_ERROR_ASYNC_COMPLETION_INVALID : SIMPLER_ERROR_INVALID_ARGS;
        EXPECT_EQ(executor.finish_failed_init(&runtime, /*shutdown_rc=*/0), -expected);
        aicpu_finish_native_invocation(0, 0);
        EXPECT_EQ(header().load(), expected);
        EXPECT_EQ(device_run_result_terminal(region).code, -expected);
    }
}

TEST_F(CalendarFinalizer, SupervisorLaneErrorAbortsPendingGraphGatesAndPreservesLaneError) {
    CalendarGraphMockImage sup{};
    uint32_t progress_word = 0;
    sup.init(6, 2, &progress_word);
    sup.control.lane_error = static_cast<uint64_t>(SchedulerGraphResult::ASYNC_COMPLETION_INVALID);
    simpler::percounter::reset_calendar_graph_prepare_counters(
        sup.prepare, simpler::percounter::calendar_full_lane_cut(sup.calendar)
    );
    sup.invocations[0].prep_state = simpler::percounter::PERCOUNTER_GRAPH_PREP_MATERIALIZED;
    sup.prepare.published_step = 1;
    sup.prepare.next_graph_step = 2;
    runtime.set_worker_count(6);
    runtime.publish_scheduler_bootstrap(
        SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&sup.control),
        reinterpret_cast<uint64_t>(&lifecycle)
    );
    executor.graph_prepare_initialized_.store(true, std::memory_order_release);
    EXPECT_EQ(
        simpler::percounter::percounter_supervise(
            &runtime, SCHEDULER_TIMEOUT_CYCLES, 2, 1,
            [] {
                return false;
            }
        ),
        -SIMPLER_ERROR_ASYNC_COMPLETION_INVALID
    );
    EXPECT_EQ(sup.prepare.aborted, 1u);
    EXPECT_EQ(header().load(), SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    for (uint32_t c = 0; c < SCHEDULER_CLUSTER_CAPACITY; ++c)
        EXPECT_EQ(
            sup.prepare.cluster_ready[c].state,
            (uint64_t{1} << simpler::percounter::PERCOUNTER_GRAPH_READY_STEP_SHIFT) |
                simpler::percounter::PERCOUNTER_GRAPH_READY_FAILED
        );
}

TEST_F(CalendarFinalizer, DelayedNonLeaderPastEarlyBootstrapTimeoutExitsWithoutPublishingStart) {
    constexpr int32_t kWorkers = 3;
    CalendarGraphMockImage image{};
    uint32_t progress_word = 0;
    image.init(kWorkers, 1, &progress_word);
    CalendarSample sample{};
    sample.header.complete = 1;
    image.control.calendar_sample_base = reinterpret_cast<uint64_t>(&sample);
    image.calendar.sample_bytes = sizeof(sample);

    alignas(64) std::array<std::array<uint8_t, SIM_REG_TOTAL_SIZE>, kWorkers> core_regs{};
    std::array<uint64_t, PLATFORM_MAX_CORES> reg_ptrs{};
    for (int32_t w = 0; w < kWorkers; ++w)
        reg_ptrs[w] = reinterpret_cast<uint64_t>(core_regs[w].data());
    set_platform_regs(reinterpret_cast<uint64_t>(reg_ptrs.data()));

    begin_run(/*participants=*/2, reinterpret_cast<uint64_t>(&result_storage));
    runtime.set_worker_count(kWorkers);
    runtime.dev.aicpu_thread_num = 2;
    lifecycle = 0;
    runtime.publish_scheduler_bootstrap(
        SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&image.control),
        reinterpret_cast<uint64_t>(&lifecycle), reinterpret_cast<uint64_t>(image.control.rejected_exit)
    );
    for (int32_t w = 0; w < kWorkers; ++w) {
        auto &hs = runtime.get_workers()[w];
        hs = {};
        hs.physical_core_id = static_cast<uint32_t>(w);
        hs.core_type = w == 0 ? CoreType::AIC : CoreType::AIV;
        hs.task = SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL;
        hs.aicore_done = 1;
    }

    std::atomic<bool> stop_ack{false};
    std::atomic<bool> saw_start{false};
    std::thread responder([&] {
        while (!stop_ack.load(std::memory_order_acquire)) {
            const uint32_t word = __atomic_load_n(&lifecycle, __ATOMIC_ACQUIRE);
            if (word != 0 && (word & AICORE_LIFECYCLE_EXIT_BIT) == 0) saw_start.store(true, std::memory_order_release);
            for (int32_t w = 0; w < kWorkers; ++w) {
                const uint32_t req = __atomic_load_n(&runtime.get_teardown_gates()[w].exit_request, __ATOMIC_ACQUIRE);
                if (req != 0 && read_reg(reg_ptrs[w], RegId::COND) != req) write_reg(reg_ptrs[w], RegId::COND, req);
            }
            std::this_thread::yield();
        }
    });
    {
        std::lock_guard<std::mutex> lk(g_clock_hook.mu);
        g_clock_hook.executor = &executor;
        g_clock_hook.leader_wait_samples = 0;
        g_clock_hook.paused_once = g_clock_hook.non_leader_paused = g_clock_hook.release_non_leader = false;
        g_clock_hook.extra_ticks.store(0, std::memory_order_release);
        g_clock_hook.enabled.store(true, std::memory_order_release);
    }

    int32_t leader_rc = 0, peer_rc = 0;
    std::thread leader, peer;
    struct Guard {
        std::atomic<bool> &stop_flag;
        std::thread &t0, &t1, &tr;
        ~Guard() {
            {
                std::lock_guard<std::mutex> lk(g_clock_hook.mu);
                g_clock_hook.release_non_leader = true;
            }
            g_clock_hook.cv.notify_all();
            g_clock_hook.extra_ticks.fetch_add(SCHEDULER_TIMEOUT_CYCLES * 4ULL, std::memory_order_acq_rel);
            if (t0.joinable()) t0.join();
            if (t1.joinable()) t1.join();
            stop_flag.store(true, std::memory_order_release);
            if (tr.joinable()) tr.join();
            g_clock_hook.enabled.store(false, std::memory_order_release);
            g_clock_hook.extra_ticks.store(0, std::memory_order_release);
            set_platform_regs(0);
        }
    } guard{stop_ack, leader, peer, responder};

    leader = std::thread([&] {
        leader_rc = executor.init(&runtime);
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!executor.hs_setup_done_.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    ASSERT_TRUE(executor.hs_setup_done_.load(std::memory_order_acquire));

    peer = std::thread([&] {
        g_is_non_leader_peer = true;
        peer_rc = executor.init(&runtime);
        g_is_non_leader_peer = false;
    });
    {
        std::unique_lock<std::mutex> lk(g_clock_hook.mu);
        ASSERT_TRUE(g_clock_hook.cv.wait_for(lk, std::chrono::seconds(3), [] {
            return g_clock_hook.non_leader_paused && g_clock_hook.leader_wait_samples >= 3;
        }));
    }
    g_clock_hook.extra_ticks.fetch_add(SCHEDULER_TIMEOUT_CYCLES + 1024ULL, std::memory_order_acq_rel);
    while (!executor.init_failed_.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    ASSERT_TRUE(executor.init_failed_.load(std::memory_order_acquire));

    {
        std::lock_guard<std::mutex> lk(g_clock_hook.mu);
        g_clock_hook.release_non_leader = true;
    }
    g_clock_hook.cv.notify_all();
    leader.join();
    peer.join();

    EXPECT_EQ(sample.header.complete, 0u);
    EXPECT_EQ(leader_rc, -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(peer_rc, -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(header().load(), SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_FALSE(saw_start.load(std::memory_order_acquire));
}

class FailedInitBarrier : public CalendarFinalizer {
protected:
    void SetUp() override {
        set_scheduler_timeout_ms(1);
        g_clock_hook.failed_init_clock = {};
    }

    void TearDown() override {
        g_clock_hook.failed_init_clock = {};
        set_scheduler_timeout_ms(0);
    }

    void run_non_last_timeout_case(bool with_urma) {
        HbgUrmaShutdownQueueFixture urma_queue;

        begin_run(2, reinterpret_cast<uint64_t>(&result_storage));
        if (with_urma) {
            urma_queue.init();
            urma_queue.post();
            runtime.publish_scheduler_bootstrap(
                SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, HbgUrmaShutdownQueueFixture::address(&urma_queue.image.control),
                HbgUrmaShutdownQueueFixture::address(&lifecycle)
            );
            AicoreLifecycleTestPeer::seed_retired(executor.aicore_lifecycle_, 1);
        }
        executor.init_failed_.store(true, std::memory_order_release);

        constexpr uint64_t kStartTicks = 1000;
        const uint64_t timeout_ticks = PLATFORM_PROF_SYS_CNT_FREQ / 1000;
        std::atomic<int> clock_calls{0};
        std::promise<void> entered_wait;
        std::shared_future<void> entered_wait_future = entered_wait.get_future().share();
        std::promise<void> release_timeout;
        std::shared_future<void> release_timeout_future = release_timeout.get_future().share();
        bool timeout_released = false;
        const auto release_waiter = [&] {
            if (!timeout_released) {
                timeout_released = true;
                release_timeout.set_value();
            }
        };

        g_clock_hook.failed_init_clock = [&]() -> uint64_t {
            const int call = clock_calls.fetch_add(1, std::memory_order_acq_rel);
            if (call == 0) return kStartTicks;
            if (call == 1) {
                entered_wait.set_value();
                release_timeout_future.wait();
            }
            return kStartTicks + timeout_ticks;
        };

        auto non_last = std::async(std::launch::async, [&] {
            return executor.finish_failed_init(&runtime, 0);
        });

        entered_wait_future.wait();
        EXPECT_EQ(region.verdict, static_cast<uint32_t>(DeviceRunVerdict::None));
        EXPECT_EQ(device_run_result_terminal(region).state, DeviceRunTerminalState::Undecided);
        EXPECT_TRUE(executor.init_failed_.load(std::memory_order_acquire));
        EXPECT_EQ(executor.aicpu_thread_num_, 2);
        EXPECT_EQ(executor.init_failure_arrived_.load(std::memory_order_acquire), 1);
        if (with_urma) {
            EXPECT_EQ(urma_queue.report.published, 0u);
            EXPECT_EQ(urma_queue.report.state, UrmaDrainState::UNPROVEN);
            EXPECT_EQ(urma_queue.sq_tail, 0u);
            EXPECT_EQ(urma_queue.cq_tail, 0u);
            EXPECT_EQ(urma_queue.cq_db, 0u);
        }

        release_waiter();
        const int32_t rc0 = non_last.get();
        EXPECT_EQ(rc0, -SIMPLER_ERROR_INVALID_ARGS);
        EXPECT_EQ(aicpu_finish_native_invocation(0, rc0), 0);

        EXPECT_EQ(region.verdict, static_cast<uint32_t>(DeviceRunVerdict::None));
        EXPECT_EQ(device_run_result_terminal(region).state, DeviceRunTerminalState::Undecided);
        EXPECT_TRUE(executor.init_failed_.load(std::memory_order_acquire));
        EXPECT_EQ(executor.aicpu_thread_num_, 2);
        EXPECT_EQ(executor.init_failure_arrived_.load(std::memory_order_acquire), 1);
        if (with_urma) {
            EXPECT_EQ(urma_queue.report.published, 0u);
            EXPECT_EQ(urma_queue.report.state, UrmaDrainState::UNPROVEN);
            EXPECT_EQ(urma_queue.sq_tail, 0u);
            EXPECT_EQ(urma_queue.cq_tail, 0u);
            EXPECT_EQ(urma_queue.cq_db, 0u);
        }

        const int32_t rc1 = executor.finish_failed_init(&runtime, 0);
        EXPECT_EQ(rc1, -SIMPLER_ERROR_INVALID_ARGS);
        EXPECT_EQ(aicpu_finish_native_invocation(1, rc1), rc1);

        EXPECT_FALSE(executor.init_failed_.load(std::memory_order_acquire));
        EXPECT_EQ(executor.aicpu_thread_num_, 0);
        EXPECT_EQ(executor.init_failure_arrived_.load(std::memory_order_acquire), 0);
        const DeviceRunTerminal terminal = device_run_result_terminal(region);
        EXPECT_EQ(terminal.state, DeviceRunTerminalState::Failed);
        EXPECT_EQ(terminal.code, -SIMPLER_ERROR_INVALID_ARGS);
        EXPECT_EQ(terminal.source, DeviceRunCodeSource::Header);
        if (with_urma) {
            EXPECT_EQ(urma_queue.report.state, UrmaDrainState::READY);
            EXPECT_EQ(urma_queue.report.published, 1u);
            EXPECT_EQ(urma_queue.sq_tail, 1u);
            EXPECT_EQ(urma_queue.cq_tail, 1u);
            EXPECT_EQ(urma_queue.cq_db, 1u);
        }
    }
};

TEST_F(FailedInitBarrier, RetirementBarrierPreservesEarlierErrorsAndCountsEachArrivalOnce) {
    uint64_t ticks = 0;
    g_clock_hook.failed_init_clock = [&] {
        return ticks += PLATFORM_PROF_SYS_CNT_FREQ / 1000;
    };
    runtime.set_gm_sm_ptr(&header_storage);
    std::atomic<int32_t> arrivals{0};
    EXPECT_EQ(join_retirement_barrier(&runtime, arrivals, 2, 0), -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(header().load(), SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(arrivals.load(), 1);

    header().store(SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_EQ(join_retirement_barrier(&runtime, arrivals, 2, 0), 0);
    EXPECT_EQ(arrivals.load(), 2);
    std::atomic<int32_t> retired{0};
    EXPECT_EQ(join_retirement_barrier(&runtime, retired, 2, -SIMPLER_ERROR_INVALID_ARGS), -SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_EQ(header().load(), SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_EQ(retired.load(), 1);
}

TEST_F(FailedInitBarrier, NonLastParticipantExitsBoundedlyWithoutUrmaBeforeLastArrival) {
    run_non_last_timeout_case(false);
}

TEST_F(FailedInitBarrier, NonLastParticipantExitsBoundedlyWithUrmaBeforeLastArrival) {
    run_non_last_timeout_case(true);
}

struct CalendarLaunchWorkspace {
    simpler::percounter::PercounterControl control;
    pto2::resident::AsyncGroupData groups[PLATFORM_CORES_PER_BLOCKDIM];
    DeferredCompletionEntry entries[PLATFORM_CORES_PER_BLOCKDIM * simpler::percounter::PERCOUNTER_ASYNC_CAPACITY];
};

struct alignas(128) PacketCalendar {
    simpler::percounter::CalendarLaunch launch;
    simpler::percounter::CalendarSink sink;
    alignas(64) simpler::percounter::CalendarHeader calendar;
    simpler::percounter::CalendarLane lanes[PLATFORM_CORES_PER_BLOCKDIM];
    uint64_t notify_slot;

    void init(uint64_t argument_base_field, uint32_t &done, uint64_t target) {
        launch.workspace_bytes = sizeof(CalendarLaunchWorkspace);
        launch.async_groups_offset = offsetof(CalendarLaunchWorkspace, groups);
        launch.async_entries_offset = offsetof(CalendarLaunchWorkspace, entries);
        launch.argument_base_field = argument_base_field;
        launch.sink_count = 1;
        notify_slot = reinterpret_cast<uint64_t>(&done);
        sink = {notify_slot, target};
        calendar.worker_count = PLATFORM_CORES_PER_BLOCKDIM;
        calendar.lanes_offset = offsetof(PacketCalendar, lanes) - offsetof(PacketCalendar, calendar);
        calendar.notify_slots_offset = offsetof(PacketCalendar, notify_slot) - offsetof(PacketCalendar, calendar);
        calendar.notify_slots_count = 1;
        launch.calendar_bytes = sizeof(PacketCalendar) - offsetof(PacketCalendar, calendar);
        calendar.source_bytes = calendar.execution_bytes = launch.calendar_bytes;
    }
};
static_assert(offsetof(PacketCalendar, calendar) == simpler::percounter::CalendarLaunch::rows_offset(1));

struct CalendarGraphSeed {
    simpler::percounter::PercounterControl control;
    simpler::percounter::PercounterGraphInvocation invocation;
    simpler::percounter::PercounterGraphTemplate definition{1, 1};
    uint64_t entry{0x1000};

    void init(uint32_t table_tasks, uint32_t shell_id) {
        control.task_count = table_tasks + 1;
        control.table_task_count = control.graph_storage_count = table_tasks;
        control.graph_invocation_count = 1;
        control.graph_invocations_offset = offsetof(CalendarGraphSeed, invocation);
        control.graph_templates_offset = offsetof(CalendarGraphSeed, definition);
        control.graph_templates_bytes = sizeof(definition) + sizeof(entry);
        invocation = {control.graph_templates_offset, shell_id, table_tasks, 1, 0, 0};
    }
};

TEST(CalendarLaunchBinding, RebindsGraphStateWithoutOverwritingSourceOrCopyingReadOnlyTables) {
    using namespace simpler::percounter;
    struct Source {
        CalendarHeader header;
        CalendarSpanRecord span;
        uint32_t order;
        uint64_t wait;
        CalendarPmuCell pmu;
    };
    struct Packet {
        CalendarLaunch launch;
        Source source;
        CalendarGraphSeed seed;
        CalendarCounterInput inputs[2];
    } packet{};
    static_assert(offsetof(Packet, source) == sizeof(CalendarLaunch));
    static_assert(offsetof(Packet, seed) == CalendarLaunch::state_offset(sizeof(Source)));
    struct Workspace {
        CalendarGraphSeed state;
        TaskTimingRecord slots[NUM_TASK_TIMING_SLOTS];
        PercounterCounter counters[3];
        PercounterGraphPrepare prepare;
        Source output;
    } workspace{};
    auto &launch = packet.launch;
    launch.workspace_bytes = sizeof(workspace);
    launch.state_bytes = sizeof(packet.seed) + sizeof(packet.inputs);
    launch.calendar_bytes = sizeof(Source);
    launch.auxiliary_offset = offsetof(Source, wait);
    launch.auxiliary_bytes = sizeof(uint64_t);
    launch.has_pmu = 1;
    auto &source = packet.source;
    source.header.source_bytes = source.header.execution_bytes = sizeof(Source);
    CalendarSample sample{};
    sample.timing.start = 17;
    sample.header.complete = 1;
    source.header.sample_bytes = sizeof(sample);
    source.header.span_count = 1;
    source.header.span_offset = offsetof(Source, span);
    source.span.row_count = 1;
    source.span.sample_offset = offsetof(CalendarSample, timing);
    source.span.pmu_offset = offsetof(Source, pmu);
    source.header.worker_count = 1;
    source.header.graph_order_offset = offsetof(Source, order);
    source.wait = 37;
    source.pmu.kernel_id = 11;
    packet.seed.init(2, 1);
    auto &seed = packet.seed.control;
    seed.calendar_sample_base = reinterpret_cast<uint64_t>(&sample);
    seed.image_bytes = sizeof(workspace);
    seed.task_timing_offset = offsetof(Workspace, slots);
    seed.counters_offset = offsetof(Workspace, counters);
    seed.graph_prepare_offset = offsetof(Workspace, prepare);
    packet.seed.invocation.prep_state = 7;
    packet.seed.invocation.entry_boundary = 9;
    packet.inputs[0] = {0x1000, 3, 1U << 24, 2};
    seed.calendar_offset = offsetof(Workspace, output);
    std::array<uint8_t, sizeof(packet)> original{};
    std::memcpy(original.data(), &packet, sizeof(packet));
    auto *control = &workspace.state.control;
    Runtime runtime{};
    AicpuExecutor executor{};
    alignas(32) uint32_t lifecycle{};
    runtime.set_worker_count(1);
    runtime.publish_scheduler_bootstrap(
        SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(control),
        reinterpret_cast<uint64_t>(&lifecycle)
    );
    ASSERT_EQ(percounter_control(&runtime), control);
    for (int slot = 0; slot < 2; ++slot) {
        std::memset(static_cast<void *>(&workspace), 0xa5, sizeof(workspace));
        ASSERT_TRUE(bind_graph_calendar_launch(launch, sizeof(packet), 2, control));
        EXPECT_EQ(calendar_header_at(control), &source.header);
        EXPECT_EQ(workspace.output.header.source_bytes, 0xa5a5a5a5u);
        EXPECT_EQ(control->lane_error, 0u);
        constexpr uint64_t untouched = 0xa5a5a5a5a5a5a5a5ULL;
        EXPECT_EQ(workspace.counters[0].completion_notify_address, untouched);
        executor.counter_init_.store(AicpuExecutor::CounterInit::Pending, std::memory_order_release);
        if (slot == 0) {
            std::thread helper([&] {
                executor.try_initialize_counters(&runtime);
            });
            helper.join();
        } else {
            executor.try_initialize_counters(&runtime);
        }
        ASSERT_EQ(executor.counter_init_.load(std::memory_order_acquire), AicpuExecutor::CounterInit::Idle);
        EXPECT_EQ(workspace.counters[0].completion_notify_address, 0x1000u);
        EXPECT_EQ(workspace.counters[0].completion_notify_target, 3u);
        EXPECT_EQ(workspace.counters[0].calendar_defer_bit, 1U << 24);
        EXPECT_EQ(workspace.counters[0].calendar_slot_base, untouched);
        EXPECT_EQ(workspace.counters[0].function_addresses[0], untouched);
        EXPECT_EQ(workspace.counters[1].calendar_defer_head, 0u);
        EXPECT_EQ(workspace.counters[1].calendar_barrier_defer_pending, 0u);
        EXPECT_EQ(workspace.counters[1].calendar_predicate_decision, 0u);
        EXPECT_EQ(workspace.counters[2].completion_notify_address, untouched);
        workspace.counters[0].completion_notify_target = 17;
        executor.try_initialize_counters(&runtime);
        EXPECT_EQ(workspace.counters[0].completion_notify_target, 17u);
        EXPECT_EQ(workspace.slots[0].dispatch_cycle, kPhaseUnset);
        EXPECT_EQ(workspace.slots[NUM_TASK_TIMING_SLOTS - 1].finish_cycle, 0u);
        ASSERT_TRUE(validate_calendar_invocations_and_order(control, source.header, &workspace.prepare));
        EXPECT_EQ(workspace.state.invocation.body_base, untouched);
        EXPECT_EQ(workspace.state.invocation.prep_state, PERCOUNTER_GRAPH_PREP_PENDING);
        EXPECT_EQ(workspace.state.invocation.entry_boundary, 0u);
        EXPECT_EQ(workspace.state.definition.task_count, static_cast<uint32_t>(untouched));
        EXPECT_EQ(workspace.state.definition.entry_count, static_cast<uint32_t>(untouched));
        EXPECT_EQ(workspace.state.entry, untouched);
        EXPECT_EQ(workspace.output.wait, 37u);
        EXPECT_EQ(control->calendar_sample_base, reinterpret_cast<uint64_t>(&sample));
        EXPECT_EQ(sample.header.complete, 1u);
        EXPECT_EQ(sample.timing.start, 17u);
        EXPECT_EQ(workspace.output.pmu.kernel_id, 11u);
        EXPECT_EQ(workspace.output.pmu.publication, CalendarPmuPublication::Empty);
        EXPECT_EQ(std::memcmp(&packet, original.data(), sizeof(packet)), 0);
    }
    const uint64_t end = offsetof(Packet, seed) + launch.state_bytes;
    EXPECT_FALSE(bind_graph_calendar_launch(launch, end - 1, 2, control));
    --launch.state_bytes;
    EXPECT_FALSE(bind_graph_calendar_launch(launch, end, 2, control));
    ++launch.state_bytes;
    seed.graph_prepare_offset = seed.counters_offset;
    EXPECT_FALSE(bind_graph_calendar_launch(launch, end, 2, control));
    seed.graph_prepare_offset = offsetof(Workspace, prepare);
    ASSERT_TRUE(bind_graph_calendar_launch(launch, end, 2, control));
    packet.seed.invocation.template_offset = seed.task_timing_offset;
    EXPECT_FALSE(validate_calendar_invocations_and_order(control, source.header, &workspace.prepare));
    packet.seed.invocation.template_offset = seed.graph_templates_offset;
    source.span.pmu_offset = sizeof(Source);
    EXPECT_FALSE(bind_graph_calendar_launch(launch, sizeof(packet), 2, control));
    source.span.pmu_offset = offsetof(Source, pmu);
    launch.auxiliary_bytes = sizeof(Source);
    EXPECT_FALSE(bind_graph_calendar_launch(launch, sizeof(packet), 2, control));
}

TEST(CalendarLaunchBinding, RestoresWorkspaceAndBorrowsCalendarAndSinks) {
    using namespace simpler::percounter;
    CalendarLaunchWorkspace workspace{};
    struct Packet {
        ChipTaskStorage task;
        PacketCalendar data;
    } packet{};
    SharedMemoryHeader header{};
    header.tasks.initial_storage = &packet.task;
    Runtime runtime;
    runtime.set_gm_sm_ptr(&header);
    runtime.set_worker_count(PLATFORM_CORES_PER_BLOCKDIM);
    runtime.dev.host_total_tasks = 1;
    runtime.dev.sm_image_bytes = sizeof(header) + sizeof(packet);
    runtime.dev.image_section.bytes =
        sizeof(HbgExecutionImage) + runtime.dev.sm_image_bytes + sizeof(HbgImageReference);
    auto &bootstrap = runtime.dev.scheduler_bootstrap;
    bootstrap.packet_calendar_offset = sizeof(header) + offsetof(Packet, data);
    bootstrap.packet_working_bytes = sizeof(header);
    bootstrap.packet_requires_mix_init = 1;
    uint32_t done = 0;
    packet.data.init(reinterpret_cast<uint64_t>(&header.tasks.initial_storage), done, 1);
    auto &launch = packet.data.launch;
    std::array<uint8_t, sizeof(packet)> original{};
    std::memcpy(original.data(), &packet, sizeof(packet));

    std::memset(static_cast<void *>(&workspace), 0xa5, sizeof(workspace));
    auto *control = &workspace.control;
    ASSERT_TRUE(bind_calendar_launch(&runtime, control));
    EXPECT_EQ(control->lane_error, 0U);
    EXPECT_EQ(control->async_groups_offset, offsetof(CalendarLaunchWorkspace, groups));
    EXPECT_EQ(control->requires_mix_init, 1U);
    EXPECT_EQ(control->argument_base_field, launch.argument_base_field);
    ASSERT_EQ(calendar_header_at(control), &packet.data.calendar);
    EXPECT_TRUE(validate_calendar_static_header(&runtime, control));
    ASSERT_EQ(control->sink_count, 1U);
    ASSERT_EQ(control->packet_sinks, reinterpret_cast<uint64_t>(&packet.data.sink));
    const CalendarSinks sinks(control);
    EXPECT_FALSE(percounter_task_published(sinks[0]));
    done = 1;
    EXPECT_TRUE(percounter_task_published(sinks[0]));
    EXPECT_EQ(std::memcmp(original.data(), &packet, sizeof(packet)), 0);

    --runtime.dev.sm_image_bytes;
    EXPECT_FALSE(bind_calendar_launch(&runtime, control));
    ++runtime.dev.sm_image_bytes;
    --bootstrap.packet_calendar_offset;
    EXPECT_FALSE(bind_calendar_launch(&runtime, control));
    ++bootstrap.packet_calendar_offset;
    launch.async_groups_offset = sizeof(*control) - alignof(pto2::resident::AsyncGroupData);
    EXPECT_FALSE(bind_calendar_launch(&runtime, control));
}

struct alignas(128) OneshotMockImage {
    static constexpr int32_t kWorkers = 3;
    simpler::percounter::PercounterControl control{};
    UrmaRunBinding binding{};
    uint64_t sink_indices[2]{0, 1};
    simpler::percounter::PercounterCounter counters[2]{};
    simpler::percounter::PercounterGraphInvocation invocations[1]{};
    simpler::percounter::PercounterGraphTemplate graph_template{1, 1};
    uint64_t graph_entry{0x1000};
    simpler::percounter::PercounterGraphPrepare prepare{};
    alignas(128) simpler::percounter::CalendarHeader calendar{};
    simpler::percounter::CalendarLane lanes[kWorkers]{};
    simpler::percounter::CalendarSpanRecord span{};
    uint32_t graph_order[1]{0};
    uint64_t notify_slots[2]{};
    alignas(64) simpler::percounter::CalendarExecutionRow rows[kWorkers]{};
    alignas(ChipTaskStorage) uint64_t dummy_storage{0};

    void init(uint32_t graphs, uint32_t *progress_word) {
        const uint64_t cal = offsetof(OneshotMockImage, calendar);
        notify_slots[0] = reinterpret_cast<uint64_t>(progress_word);
        calendar.progress_notify = graphs != 0 ? notify_slots[0] : 0;
        counters[0].completion_notify_address = reinterpret_cast<uint64_t>(progress_word);
        counters[0].completion_notify_target = 1;
        calendar.worker_count = kWorkers;
        calendar.lanes_offset = static_cast<uint32_t>(offsetof(OneshotMockImage, lanes) - cal);
        calendar.span_offset = offsetof(OneshotMockImage, span) - cal;
        calendar.span_count = graphs ? 1 : 0;
        calendar.graph_order_offset =
            graphs != 0 ? static_cast<uint32_t>(offsetof(OneshotMockImage, graph_order) - cal) : 0;
        calendar.notify_slots_offset = static_cast<uint32_t>(offsetof(OneshotMockImage, notify_slots) - cal);
        calendar.notify_slots_count = 1;
        calendar.execution_bytes = static_cast<uint32_t>(sizeof(OneshotMockImage) - cal);
        calendar.source_bytes =
            graphs != 0 ? static_cast<uint32_t>(offsetof(OneshotMockImage, rows) - cal) : calendar.execution_bytes;
        for (uint32_t w = 0; w < kWorkers; ++w)
            lanes[w].rows_offset = static_cast<uint32_t>(offsetof(OneshotMockImage, rows) + w * sizeof(rows[0]) - cal);
        if (graphs != 0) invocations[0] = {offsetof(OneshotMockImage, graph_template), 0, 1, 1, 0, 0};
        control.task_count = 2 + graphs;
        control.table_task_count = 2;
        control.sink_count = 1;
        control.sinks_offset = offsetof(OneshotMockImage, sink_indices);
        control.counters_offset = offsetof(OneshotMockImage, counters);
        control.graph_invocation_count = graphs;
        control.graph_invocations_offset = offsetof(OneshotMockImage, invocations);
        control.graph_templates_offset = graphs ? offsetof(OneshotMockImage, graph_template) : 0;
        control.graph_templates_bytes = graphs ? sizeof(graph_template) + sizeof(graph_entry) : 0;
        control.graph_prepare_offset = offsetof(OneshotMockImage, prepare);
        control.calendar_offset = cal;
        control.image_bytes = sizeof(OneshotMockImage);
        control.graph_storage_address = reinterpret_cast<uint64_t>(&dummy_storage);
        control.graph_storage_count = control.table_task_count;
    }
};

class OneshotRun : public CalendarFinalizer {
protected:
    static constexpr uint64_t kBudget = SCHEDULER_TIMEOUT_CYCLES;
    static constexpr int kWorkers = OneshotMockImage::kWorkers;

    void prepare(int participants, bool with_urma = false) {
        executor.reset_entry_state();
        image.init(0, &progress_word);
        if (with_urma) {
            queue.init();
            queue.post();
            image.binding = queue.image.binding;
            image.control.urma = {offsetof(OneshotMockImage, binding), 1, 0};
            image.control.urma_report_address = queue.image.control.urma_report_address;
        }
        for (int w = 0; w < kWorkers; ++w)
            reg_ptrs[w] = reinterpret_cast<uint64_t>(core_regs[w].data());
        set_platform_regs(reinterpret_cast<uint64_t>(reg_ptrs.data()));
        runtime.set_worker_count(kWorkers);
        runtime.dev.aicpu_thread_num = participants;
        runtime.publish_scheduler_bootstrap(
            SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&image.control),
            reinterpret_cast<uint64_t>(&lifecycle), reinterpret_cast<uint64_t>(image.control.rejected_exit)
        );
        for (int w = 0; w < kWorkers; ++w) {
            auto &hs = runtime.get_workers()[w];
            hs.physical_core_id = static_cast<uint32_t>(w);
            hs.core_type = w == 0 ? CoreType::AIC : CoreType::AIV;
            hs.task = SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL;
            hs.aicore_done = static_cast<uint32_t>(w + 1);
        }
    }

    void start(int participants, bool with_urma = false) {
        prepare(participants, with_urma);
        start_prepared();
    }

    void start_prepared() {
        const int participants = runtime.dev.aicpu_thread_num;
        ASSERT_EQ(aicpu_begin_native_invocation(participants, reinterpret_cast<uint64_t>(&result_storage)), 0);
        std::future<int> peer;
        if (participants == 2)
            peer = std::async(std::launch::async, [&] {
                return executor.init(&runtime);
            });
        const int rc = executor.init(&runtime);
        if (peer.valid()) ASSERT_EQ(peer.get(), 0);
        ASSERT_EQ(rc, 0);
        ASSERT_NE(lifecycle, 0u);
        ASSERT_FALSE(exited());
    }

    void use_prepared_graph(uint32_t boundaries = 0) {
        image.init(1, &progress_word);
        image.calendar.boundary_count = boundaries;
        image.prepare.published_step = 1;
        image.prepare.assembled_lane_cut = simpler::percounter::calendar_full_lane_cut(image.calendar);
        executor.prepare_graphs_ = true;
        executor.graph_prepare_initialized_.store(true);
    }

    bool exited() const { return (__atomic_load_n(&lifecycle, __ATOMIC_ACQUIRE) & AICORE_LIFECYCLE_EXIT_BIT) != 0; }

    void ack(int w) {
        auto &hs = runtime.get_workers()[w];
        hs.work_start_cycle = 100 + w;
        hs.work_end_cycle = 250 + w;
        hs.aicpu_ready = 0;
        hs.aicore_done = 0;
        const uint32_t word = __atomic_load_n(&lifecycle, __ATOMIC_ACQUIRE);
        __atomic_store_n(&hs.retired_lifecycle, word | AICORE_LIFECYCLE_EXIT_BIT, __ATOMIC_RELEASE);
    }

    void ack_all() {
        for (int w = 0; w < kWorkers; ++w)
            ack(w);
    }

    DeviceRunTerminal finish(int rc, int peer_rc = 0) {
        const int participants = executor.aicpu_thread_num_;
        EXPECT_TRUE(executor.completion_gate_.claim_cleanup());
        executor.deinit(&runtime);
        executor.handoff_run_terminal();
        aicpu_finish_native_invocation(0, rc);
        if (participants == 2) aicpu_finish_native_invocation(1, peer_rc);
        return device_run_result_terminal(region);
    }

    void TearDown() override {
        g_run_clock = {};
        g_phase_base = 0;
        set_platform_regs(0);
    }

    OneshotMockImage image{};
    uint32_t progress_word{0};
    HbgUrmaShutdownQueueFixture queue;
    alignas(64) std::array<std::array<uint8_t, SIM_REG_TOTAL_SIZE>, kWorkers> core_regs{};
    std::array<uint64_t, PLATFORM_MAX_CORES> reg_ptrs{};
};

TEST_F(OneshotRun, CancelledGraphPacketDrainsUrmaOnlyWithCurrentBinding) {
    using namespace simpler::percounter;
    struct Workspace {
        CalendarGraphSeed state;
        PercounterCounter counters[2];
        PercounterGraphPrepare graph;
        pto2::resident::AsyncGroupData groups[kWorkers];
        DeferredCompletionEntry entries[kWorkers * PERCOUNTER_ASYNC_CAPACITY];
        CalendarHeader calendar;
        UrmaRunBinding binding;
    } workspace{};
    struct Packet {
        ChipTaskStorage task;
        alignas(128) CalendarLaunch launch;
        CalendarHeader calendar;
        CalendarGraphSeed seed;
        CalendarCounterInput input;
    } packet{};
    auto &launch = packet.launch;
    packet.seed.init(1, 0);
    auto &seed = packet.seed.control;
    launch.workspace_bytes = seed.image_bytes = sizeof(workspace);
    launch.async_groups_offset = seed.async_groups_offset = offsetof(Workspace, groups);
    launch.async_entries_offset = seed.async_entries_offset = offsetof(Workspace, entries);
    launch.calendar_bytes = packet.calendar.source_bytes = packet.calendar.execution_bytes = sizeof(CalendarHeader);
    launch.state_bytes = sizeof(packet.seed) + sizeof(packet.input);
    seed.counters_offset = offsetof(Workspace, counters);
    seed.graph_prepare_offset = offsetof(Workspace, graph);
    seed.calendar_offset = offsetof(Workspace, calendar);
    queue.init();
    workspace.binding = queue.image.binding;
    seed.urma = {offsetof(Workspace, binding), 1, 0};
    seed.urma_report_address = queue.image.control.urma_report_address;

    // Reject the task arguments after the Calendar binds. On reuse reject the
    // packet itself while the workspace still points at the first run's queue.
    for (bool binds : {true, false}) {
        prepare(1);
        header().store(0);
        header_storage.tasks.initial_storage = &packet.task;
        header_storage.tasks.total_tasks = 0;
        runtime.dev.host_total_tasks = 1;
        runtime.dev.sm_image_bytes = sizeof(header_storage) + sizeof(packet);
        runtime.dev.image_section.bytes =
            sizeof(HbgExecutionImage) + runtime.dev.sm_image_bytes + sizeof(HbgImageReference);
        auto &bootstrap = runtime.dev.scheduler_bootstrap;
        bootstrap.worker_context_base = reinterpret_cast<uint64_t>(&workspace.state.control);
        bootstrap.packet_calendar_offset = sizeof(header_storage) + offsetof(Packet, launch);
        bootstrap.packet_working_bytes = sizeof(header_storage);
        if (!binds) launch.state_bytes = 1;
        queue.report = {};
        g_run_clock = [&, previous = lifecycle, ticks = uint64_t{0}]() mutable {
            if (lifecycle != previous && exited()) ack_all();
            return ++ticks;
        };
        ASSERT_EQ(aicpu_begin_native_invocation(1, reinterpret_cast<uint64_t>(&result_storage)), 0);
        const int rc = executor.init(&runtime);
        EXPECT_EQ(rc, -SIMPLER_ERROR_INVALID_ARGS);
        EXPECT_EQ(aicpu_finish_native_invocation(0, rc), rc);
        EXPECT_EQ(queue.report.published, binds ? 1u : 0u);
        EXPECT_EQ(queue.report.state, binds ? UrmaDrainState::READY : UrmaDrainState::UNPROVEN);
    }

    // Admission can fail after the first callback bound the packet. In this
    // case no executor enters init, and only the rejecting callback cleans up.
    for (bool retired : {true, false}) {
        for (bool binds : {true, false}) {
            aicpu_reset_execution_entry();
            queue.report = {};
            launch.state_bytes = binds ? sizeof(packet.seed) + sizeof(packet.input) : 1;
            aicpu_prepare_calendar_launch(&runtime);
            ASSERT_EQ(g_aicpu_executor.calendar_control_bound_, binds);
            aicpu_finish_rejected_calendar_launch(&runtime, retired);
            EXPECT_EQ(queue.report.published, binds ? 1u : 0u);
            const auto expected = retired ? UrmaDrainState::READY : UrmaDrainState::CORES_NOT_RETIRED;
            EXPECT_EQ(queue.report.state, binds ? expected : UrmaDrainState::UNPROVEN);
        }
    }
    aicpu_reset_execution_entry();
}

TEST_F(OneshotRun, RejectsExecutorArtifactsWithDifferentCalendarProtocols) {
    using simpler::percounter::percounter_mode_enabled;
    using simpler::percounter::percounter_post_handshake_init;

    prepare(2);
    runtime.dev.scheduler_bootstrap.runtime_mode = SCHEDULER_RUNTIME_MODE_CALENDAR;
    EXPECT_FALSE(percounter_mode_enabled(&runtime));
    runtime.dev.scheduler_bootstrap.runtime_mode = SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL;
    EXPECT_TRUE(percounter_mode_enabled(&runtime));

    const auto handshake_all = [&](AicoreLifecycle &lc) {
        ASSERT_EQ(lc.pre_handshake_init(&runtime, 2, reinterpret_cast<uint64_t>(reg_ptrs.data())), 0);
        lc.handshake_partition(&runtime, 0, 2);
        lc.handshake_partition(&runtime, 1, 2);
        ASSERT_EQ(lc.validate_discovery(), 0);
    };

    // Stale worker in a non-leader partition must be rejected on both the summary and fallback paths.
    for (uint64_t bad_protocol : {uint64_t{0}, uint64_t{SCHEDULER_RUNTIME_MODE_CALENDAR}}) {
        runtime.get_workers()[kWorkers - 1].task = bad_protocol;
        AicoreLifecycle lc;
        handshake_all(lc);
        for (int w = 0; w < kWorkers; ++w)
            EXPECT_TRUE(lc.core_reported(w));
        ASSERT_TRUE(lc.has_valid_topology_summary());
        EXPECT_NE(percounter_post_handshake_init(&runtime, lc, kBudget), 0);

        AicoreLifecycleTestPeer::clear_topology_summary(lc);
        ASSERT_FALSE(lc.has_valid_topology_summary());
        EXPECT_NE(percounter_post_handshake_init(&runtime, lc, kBudget), 0);
    }

    // Matching protocol succeeds on both the summary and fallback paths.
    runtime.get_workers()[kWorkers - 1].task = SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL;
    AicoreLifecycle matched;
    handshake_all(matched);
    ASSERT_TRUE(matched.has_valid_topology_summary());
    EXPECT_EQ(percounter_post_handshake_init(&runtime, matched, kBudget), 0);

    AicoreLifecycleTestPeer::clear_topology_summary(matched);
    ASSERT_FALSE(matched.has_valid_topology_summary());
    EXPECT_EQ(percounter_post_handshake_init(&runtime, matched, kBudget), 0);
}

TEST_F(OneshotRun, EntryOwnerValidatesOrderWithoutPublishingOrConsumingALane) {
    using namespace simpler::percounter;
    constexpr int32_t participants = 5;
    prepare(participants);
    struct alignas(ChipTaskStorage) Workspace {
        SharedMemoryHeader header{};
        ChipTaskStorage bindings[2]{};
    } workspace{};
    ChipTaskStorage tasks[2]{};
    workspace.header.tasks.total_tasks = 2;
    workspace.header.tasks.initial_storage = tasks;
    CalendarGraphMockImage graph_image{};
    graph_image.init(kWorkers, 1, &progress_word);
    auto &control = graph_image.control;
    control.graph_storage_address = reinterpret_cast<uint64_t>(workspace.bindings);
    control.graph_storage_count = 2;
    control.argument_base_field = reinterpret_cast<uint64_t>(&workspace.header.tasks.initial_storage);
    runtime.set_gm_sm_ptr(&workspace.header);
    runtime.dev.host_total_tasks = 2;
    runtime.dev.sm_image_bytes = sizeof(workspace.header) + sizeof(tasks);
    runtime.dev.image_section.bytes = runtime.dev.sm_image_bytes;
    runtime.publish_scheduler_bootstrap(
        SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&control),
        reinterpret_cast<uint64_t>(&lifecycle)
    );
    runtime.dev.scheduler_bootstrap.packet_working_bytes = sizeof(workspace);
    graph_image.invocations[0].prep_state = PERCOUNTER_GRAPH_PREP_MATERIALIZED;
    progress_word = 91;
    executor.prepare_calendar_launch(&runtime, true);
    ASSERT_EQ(executor.early_graph_state_.load(), AicpuExecutor::kEarlyGraph);
    EXPECT_EQ(graph_image.invocations[0].prep_state, PERCOUNTER_GRAPH_PREP_PENDING);
    EXPECT_EQ(graph_image.prepare.next_graph_step, 0u);
    EXPECT_EQ(graph_image.prepare.published_step, 0u);
    EXPECT_EQ(progress_word, 91u);
    EXPECT_EQ(lifecycle, 0u);
    EXPECT_TRUE(executor.early_graph_threads_[participants - 1].partition_done);
    EXPECT_EQ(executor.early_bootstrap_arrived_.load(), 1);
    for (int32_t role = 1; role < participants - 1; ++role)
        ASSERT_TRUE(executor.early_graph_idle_step(&runtime, role, participants));
    EXPECT_EQ(executor.early_bootstrap_arrived_.load(), participants - 1);

    executor.reset_entry_state();
    EXPECT_EQ(executor.early_bootstrap_arrived_.load(), 0);
    EXPECT_FALSE(executor.calendar_control_bound_);
    EXPECT_FALSE(executor.early_graph_threads_[participants - 1].partition_done);
    graph_image.graph_order[0] = 1;
    executor.prepare_calendar_launch(&runtime, true);
    EXPECT_EQ(executor.early_graph_state_.load(), AicpuExecutor::kEarlyInvalid);
    EXPECT_EQ(lifecycle, 0u);
}

TEST_F(OneshotRun, FallbackBindsOrdinaryVectorsAfterGraphShells) {
    using namespace simpler::percounter;
    constexpr uint32_t wide_tasks = 2000;
    constexpr uint32_t width = 33;
    constexpr uint32_t count = wide_tasks + 4;
    const auto offsets = sm_layout::segment_offsets(count);
    AlignedStorage mirror(offsets.end);
    auto *source = static_cast<char *>(mirror.data());
    auto *tasks = reinterpret_cast<ChipTaskStorage *>(source + offsets.storage);
    auto *tensors = reinterpret_cast<simpler::hbg::Tensor *>(source + offsets.tensor_pool);
    auto *scalars = reinterpret_cast<uint64_t *>(source + offsets.scalar_pool);
    auto *source_header = new (source) SharedMemoryHeader{};
    source_header->tasks.total_tasks = count;
    for (uint32_t i = 0; i < width; ++i)
        new (&tensors[i]) simpler::hbg::Tensor{};
    for (uint32_t i = 0; i < count; ++i) {
        auto &task = *new (&tasks[i]) ChipTaskStorage{};
        if (i == 1) task.slot.task_kind = TaskKind::GRAPH;
        if (i == 1 || i == 2) continue;
        task.slot.active_mask = LaneMask::aic();
        task.payload.tensor_count = i < 4 ? 1 : width;
        task.payload.scalar_count = i < 4 ? 0 : 24;
        task.payload.bind_regions(tensors, scalars + (i == 3 ? 8 : 0), nullptr);
    }
    tasks[0].slot.task_attrs.set_predicate();
    tasks[0].payload.predicate = {0x1000, 19, 4, PredicateOp::EQ};
    tasks[0].payload.scalar_count = 6;
    tasks[3].payload.scalar_count = 1;
    scalars[5] = 41;
    scalars[8] = 73;
    scalars[23] = UINT64_MAX;
    const sm_layout::BindUsage usage{count, 0, width, 24};
    const auto layout = task_image::layout(source, count, usage, true);
    ASSERT_FALSE(layout.relocatable());
    ASSERT_EQ(layout.graph_count, 1U);
    ASSERT_EQ(layout.tensor_slots, 66002U);
    ASSERT_EQ(layout.argument_words, 16 + 24 * wide_tasks);
    ASSERT_EQ(layout.fallback_argument_words, 16 + 8 + 64 * wide_tasks);
    const auto working_bytes = calendar_working_bytes(1, layout.fallback_argument_words);
    AlignedStorage workspace(working_bytes + 64, 0xcc);
    auto *header = static_cast<SharedMemoryHeader *>(workspace.data());
    auto *shell = reinterpret_cast<ChipTaskStorage *>(header + 1);
    const auto base = reinterpret_cast<uint64_t>(shell + 1);
    const auto packet_size = sizeof(HbgExecutionImage) + layout.end + sizeof(HbgImageReference);
    AlignedStorage first(hbg_execution_image_offset(0) + packet_size);
    AlignedStorage second(first.size());
    runtime.set_gm_sm_ptr(header);
    runtime.dev.host_total_tasks = count;
    runtime.dev.sm_image_bytes = runtime.dev.image_section.bytes = layout.end;
    PercounterControl control{};
    control.graph_storage_address = reinterpret_cast<uint64_t>(shell);
    control.graph_storage_count = count;
    control.graph_invocation_count = 1;
    for (auto *buffer : {first.bytes(), second.bytes()}) {
        auto *launch = buffer + hbg_execution_image_offset(0);
        auto *data = reinterpret_cast<char *>(launch + sizeof(HbgExecutionImage));
        new (launch) HbgExecutionImage{reinterpret_cast<uint64_t>(header), layout.end, sizeof(*header), 1};
        ASSERT_EQ(task_image::pack(source, count, usage, layout, {0, 0}, data, 0, true), layout.end);
        new (data + layout.end)
            HbgImageReference{reinterpret_cast<uint64_t>(&header->tasks.initial_storage), layout.storage};
        const auto maintain = [](const void *, size_t) {};
        ASSERT_EQ(restore_calendar_execution_image(launch, packet_size, maintain, maintain), 0);
        control.fallback_argument_words = layout.fallback_argument_words;
        runtime.dev.scheduler_bootstrap.packet_working_bytes = working_bytes - 1;
        EXPECT_FALSE(bind_packet_arguments(&runtime, &control));
        runtime.dev.scheduler_bootstrap.packet_working_bytes = working_bytes;
        ASSERT_TRUE(bind_packet_arguments(&runtime, &control));
        EXPECT_EQ(shell->payload.image_arguments, &header->tasks.initial_storage[1].payload);
        const auto *words = reinterpret_cast<const uint64_t *>(base);
        EXPECT_EQ(words[0], reinterpret_cast<uint64_t>(data + layout.tensor_pool));
        EXPECT_EQ(words[6], 41U);
        EXPECT_EQ(reinterpret_cast<const DispatchPredicate *>(base + 128 - sizeof(DispatchPredicate))->target, 19);
        EXPECT_EQ(words[16], reinterpret_cast<uint64_t>(data + layout.tensor_pool));
        EXPECT_EQ(words[17], 73U);
        EXPECT_EQ(
            words[24 + (wide_tasks - 1) * 64 + 32],
            reinterpret_cast<uint64_t>(data + layout.tensor_pool) + 32 * sizeof(simpler::hbg::Tensor)
        );
        EXPECT_EQ(words[24 + (wide_tasks - 1) * 64 + 56], UINT64_MAX);
        auto &last = reinterpret_cast<ChipTaskStorage *>(data + layout.storage)[count - 1].payload;
        auto *last_scalars = last.scalar_data();
        last.bind_regions(reinterpret_cast<simpler::hbg::Tensor *>(data + layout.end), last_scalars, nullptr);
        EXPECT_FALSE(bind_packet_arguments(&runtime, &control));
        last.bind_regions(reinterpret_cast<simpler::hbg::Tensor *>(data + layout.tensor_pool), last_scalars, nullptr);
        auto &boundary = reinterpret_cast<ChipTaskStorage *>(data + layout.storage)[1].payload;
        boundary.scalar_count = 1;
        boundary.bind_regions(nullptr, reinterpret_cast<uint64_t *>(data + layout.end), nullptr);
        EXPECT_FALSE(bind_packet_arguments(&runtime, &control));
        boundary.scalar_count = 0;
        boundary.bind_regions(nullptr, nullptr, nullptr);
        for (int delta : {-8, 8}) {
            control.fallback_argument_words = layout.fallback_argument_words + delta;
            EXPECT_FALSE(bind_packet_arguments(&runtime, &control));
        }
        EXPECT_EQ(workspace.bytes()[working_bytes], 0xcc);
    }
}

TEST_F(OneshotRun, RelocatedGraphInitSkipsPacketScanUntilOwnerPrepares) {
    struct alignas(ChipTaskStorage) Packet {
        SharedMemoryHeader header{};
        alignas(ChipTaskStorage) ChipTaskStorage tasks[2]{};
    } packet{};
    struct alignas(ChipTaskStorage) Workspace {
        SharedMemoryHeader header{};
        ChipTaskStorage bindings[2]{};
    } workspace{};
    std::memset(workspace.bindings, 0xaa, sizeof(workspace.bindings));
    packet.tasks[0].slot.task_kind = TaskKind::GRAPH;
    packet.tasks[0].task.packed_buffer_base = packet.tasks[0].task.packed_buffer_end = &progress_word;
    workspace.header.tasks.total_tasks = 2;
    workspace.header.tasks.initial_storage = packet.tasks;

    CalendarGraphMockImage graph_image{};
    graph_image.init(kWorkers, 1, &progress_word);
    graph_image.counters[0].completion_notify_address = graph_image.notify_slot;
    graph_image.counters[0].completion_notify_target = 1;
    graph_image.control.graph_storage_address = reinterpret_cast<uint64_t>(workspace.bindings);
    graph_image.control.graph_storage_count = workspace.header.tasks.total_tasks;
    graph_image.control.argument_base_field = reinterpret_cast<uint64_t>(&workspace.header.tasks.initial_storage);

    prepare(2);
    runtime.set_gm_sm_ptr(&workspace.header);
    runtime.dev.host_total_tasks = 2;
    runtime.dev.sm_image_bytes = sizeof(packet);
    runtime.dev.image_section.bytes = sizeof(packet);
    runtime.publish_scheduler_bootstrap(
        SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&graph_image.control),
        reinterpret_cast<uint64_t>(&lifecycle), reinterpret_cast<uint64_t>(graph_image.control.rejected_exit)
    );
    runtime.dev.scheduler_bootstrap.packet_working_bytes = sizeof(workspace);

    ASSERT_NO_FATAL_FAILURE(start_prepared());
    EXPECT_EQ(executor.early_graph_state_.load(), AicpuExecutor::kEarlyGraph);
    EXPECT_EQ(reinterpret_cast<const uint8_t *>(&workspace.bindings[0])[0], 0xaaU);
    EXPECT_EQ(reinterpret_cast<const uint8_t *>(&workspace.bindings[1])[0], 0xaaU);

    // The shell has no Graph image. Localization fails after the owner binds it.
    ack_all();
    auto peer = std::async(std::launch::async, [&] {
        return executor.run(&runtime);
    });
    const int leader_rc = executor.run(&runtime);
    const int peer_rc = peer.get();
    EXPECT_EQ(leader_rc, -SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_EQ(peer_rc, -SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_EQ(graph_image.prepare.error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_ARGUMENTS));
    EXPECT_EQ(graph_image.prepare.error_invocation, 1U);
    EXPECT_EQ(workspace.bindings[0].slot.task_kind, TaskKind::GRAPH);
    EXPECT_EQ(workspace.bindings[0].payload.image_arguments, &packet.tasks[0].payload);
    EXPECT_EQ(reinterpret_cast<const uint8_t *>(&workspace.bindings[1])[0], 0xaaU);
    ASSERT_TRUE(executor.completion_gate_.claim_cleanup());
    executor.deinit(&runtime);
    executor.handoff_run_terminal();
    EXPECT_EQ(aicpu_finish_native_invocation(0, leader_rc), 0);
    EXPECT_EQ(aicpu_finish_native_invocation(1, peer_rc), -SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_EQ(device_run_result_terminal(region).code, -SIMPLER_ERROR_INVALID_ARGS);
}

TEST_F(CalendarFinalizer, SupervisorDoesNotRenewAnAlreadyObservedCompletionAtFirstScan) {
    OneshotMockImage image{};
    uint32_t completed = 1;
    uint32_t pending = 0;
    image.init(0, &completed);
    image.control.sink_count = 2;
    image.calendar.notify_slots_count = 2;
    image.notify_slots[1] = reinterpret_cast<uint64_t>(&pending);
    image.counters[1].completion_notify_address = image.notify_slots[1];
    image.counters[1].completion_notify_target = 1;
    runtime.publish_scheduler_bootstrap(
        SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&image.control),
        reinterpret_cast<uint64_t>(&lifecycle)
    );
    constexpr uint64_t budget = SCHEDULER_TIMEOUT_CYCLES;
    uint64_t next = 0;
    g_run_clock = [&] {
        const uint64_t now = next;
        next += budget / 10;
        if (now >= 12 * budget / 10) pending = 1;
        return now;
    };
    const int rc = simpler::percounter::percounter_supervise(&runtime, budget, 1, 0, [] {
        return false;
    });
    g_run_clock = {};
    EXPECT_EQ(rc, -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(header().load(), SIMPLER_ERROR_SCHEDULER_TIMEOUT);
}

class SupervisorDelayedProbe : public CalendarFinalizer {
protected:
    uint64_t now{0};

    int supervise(bool completed_peer, bool partial_credit, uint64_t finish_at = 110) {
        OneshotMockImage image{};
        uint32_t completed = 2;
        uint32_t pending = 0;
        image.init(0, completed_peer ? &completed : &pending);
        image.counters[0].completion_notify_target = 2;
        if (completed_peer) {
            image.control.sink_count = 2;
            image.calendar.notify_slots_count = 2;
            image.notify_slots[1] = reinterpret_cast<uint64_t>(&pending);
            image.counters[1].completion_notify_address = image.notify_slots[1];
            image.counters[1].completion_notify_target = 2;
        }
        runtime.publish_scheduler_bootstrap(
            SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&image.control),
            reinterpret_cast<uint64_t>(&lifecycle)
        );

        // The supervisor resumes at 0.8T. One block alone cannot satisfy the two-credit sink.
        uint64_t next = 0;
        g_run_clock = [&] {
            now = next;
            next = now == 0 ? 80 : now + 10;
            if (now == 80 && partial_credit) pending = 1;
            if (now == finish_at) pending = 2;
            return now;
        };
        const int rc = simpler::percounter::percounter_supervise(&runtime, 100, 1, 0, [] {
            return false;
        });
        g_run_clock = {};
        return rc;
    }
};

TEST_F(SupervisorDelayedProbe, PartialSinkRenewsBudget) {
    EXPECT_EQ(supervise(/*completed_peer=*/false, /*partial_credit=*/true), 0);
}

TEST_F(SupervisorDelayedProbe, PartialSinkAfterCompletedPeerRenewsBudget) {
    EXPECT_EQ(supervise(/*completed_peer=*/true, /*partial_credit=*/true), 0);
}

TEST_F(SupervisorDelayedProbe, CompletedPeerAloneDoesNotRenewBudget) {
    EXPECT_EQ(supervise(/*completed_peer=*/true, /*partial_credit=*/false), -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(now, 100u);
}

TEST_F(SupervisorDelayedProbe, PartialSinkRenewsOnlyOnceOnStall) {
    EXPECT_EQ(supervise(/*completed_peer=*/false, /*partial_credit=*/true, 250), -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(now, 180u);
}

class SupervisorInterleavedProgress : public CalendarFinalizer {
protected:
    uint32_t a{0};
    uint32_t b{0};
    uint64_t now{0};

    template <typename NextTick>
    int supervise(NextTick next_tick) {
        OneshotMockImage image{};
        image.init(0, &a);
        image.control.sink_count = 2;
        image.calendar.notify_slots_count = 2;
        image.notify_slots[1] = reinterpret_cast<uint64_t>(&b);
        image.counters[0].completion_notify_target = 2;
        image.counters[1].completion_notify_address = image.notify_slots[1];
        image.counters[1].completion_notify_target = 2;
        runtime.publish_scheduler_bootstrap(
            SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&image.control),
            reinterpret_cast<uint64_t>(&lifecycle)
        );

        uint64_t next = 0;
        g_run_clock = [&] {
            now = next;
            next = next_tick();
            return now;
        };
        const int rc = simpler::percounter::percounter_supervise(&runtime, 160, 1, 0, [] {
            return false;
        });
        g_run_clock = {};
        return rc;
    }

    int poll_after_a_completes() {
        // The total is one at tick 20 and three at 102 in both peer cases.
        return supervise([&] {
            if (now == 21) a = 2;
            if (now == 102) b = 1;
            if (now == 222) b = 2;
            return now == 22 ? 102 : now + 1;
        });
    }
};

TEST_F(SupervisorInterleavedProgress, PreviouslySampledPeerDoesNotRenew) {
    b = 1;
    EXPECT_EQ(poll_after_a_completes(), -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(header().load(), SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(now, 182u);
}

TEST_F(SupervisorInterleavedProgress, NewPeerCreditRenews) {
    a = 1;
    EXPECT_EQ(poll_after_a_completes(), 0);
    EXPECT_EQ(header().load(), SIMPLER_ERROR_NONE);
}

TEST_F(SupervisorInterleavedProgress, DirectPollDoesNotRecountScannedSink) {
    const int rc = supervise([&] {
        // The scan sees A at 20, before the direct poll observes it at 100.
        if (now == 20) a = 2;
        if (now == 220) b = 2;
        return now == 20 ? 100 : now + 1;
    });
    EXPECT_EQ(rc, -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(now, 180u);
}

class SupervisorDeferredProgress : public CalendarFinalizer {
protected:
    static constexpr uint64_t kBudget = 160;
    OneshotMockImage image{};
    uint32_t notification{0};
    uint64_t now{0};

    template <typename Tick>
    int supervise(Tick tick) {
        image.init(0, &notification);
        image.calendar.has_deferred_tasks = 1;
        runtime.publish_scheduler_bootstrap(
            SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&image.control),
            reinterpret_cast<uint64_t>(&lifecycle)
        );
        uint64_t next = 0;
        g_run_clock = [&] {
            now = next++;
            tick();
            return now;
        };
        const int rc = simpler::percounter::percounter_supervise(&runtime, kBudget, 1, 0, [] {
            return false;
        });
        g_run_clock = {};
        return rc;
    }

    void register_before_deadline() {
        // The periodic counter reads bracket the deadline at ticks 127 and 191.
        if (now == kBudget - 1) {
            image.control.async_registered = 1;
            notification = 1U << 24;
        }
    }
};

TEST_F(SupervisorDeferredProgress, LateRegistrationAllowsCompletionAfterDeadline) {
    const int rc = supervise([&] {
        register_before_deadline();
        if (now == kBudget + 10) {
            image.control.async_settled = 1;
            notification |= 1;
        }
    });
    EXPECT_EQ(rc, 0);
    EXPECT_EQ(header().load(), SIMPLER_ERROR_NONE);
    EXPECT_EQ(image.control.async_settled, 1u);
}

TEST_F(SupervisorDeferredProgress, LateRegistrationRenewsExactlyOneBudget) {
    const int rc = supervise([&] {
        register_before_deadline();
    });
    EXPECT_EQ(rc, -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(header().load(), SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(now, 2 * kBudget);
}

TEST_F(SupervisorDeferredProgress, BarrierSettlementAloneRenewsBudget) {
    const int rc = supervise([&] {
        // A barrier-only task settles without publishing a notification credit.
        if (now == 0) image.control.async_registered = 1;
        if (now == 63 + kBudget - 1) image.control.async_settled = 1;
        if (now == 63 + kBudget + 10) notification = 1;
    });
    EXPECT_EQ(rc, 0);
    EXPECT_EQ(header().load(), SIMPLER_ERROR_NONE);
}

TEST_F(SupervisorDeferredProgress, NoRegistrationKeepsOriginalDeadline) {
    const int rc = supervise([] {});
    EXPECT_EQ(rc, -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_EQ(now, kBudget);
}

TEST_F(OneshotRun, SchedMeasuresEachMonitorUntilItsAckIndependentlyOfCoreWork) {
    DevicePhaseBufferStorage<PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH> buffer{};
    reset_device_phase_buffer(&buffer, PLATFORM_MAX_AICPU_THREADS_JUST_FOR_LAUNCH);
    g_phase_base = reinterpret_cast<uint64_t>(&buffer);
    ASSERT_NO_FATAL_FAILURE(start(2));
    constexpr auto sched = static_cast<int>(device_phase::Sched);
    ASSERT_EQ(buffer.phases[sched].start_cycle, kPhaseUnset);
    ack_all();
    for (int role = 0; role < 2; ++role) {
        const uint64_t entry = 1000 + 100 * role;
        g_run_clock = [&, first = true]() mutable {
            if (runtime.get_teardown_gates()[role].post_close_release != 0) return entry + 90;
            if (std::exchange(first, false)) return entry;
            return entry + 40;
        };
        ASSERT_EQ(executor.run(&runtime), 0);
        g_run_clock = {};
        const auto &window = buffer.phases[role * NUM_AICPU_PHASES + sched];
        EXPECT_EQ(window.start_cycle, entry);
        EXPECT_EQ(window.end_cycle, entry + 40);
    }
    EXPECT_EQ(buffer.header.aicore_work.start_cycle, 100u);
    EXPECT_EQ(buffer.header.aicore_work.end_cycle, 252u);
    EXPECT_EQ(finish(0).state, DeviceRunTerminalState::Succeeded);
}

TEST_F(OneshotRun, SupervisorAndHelpersReportSchedBeforeRetirement) {
    DevicePhaseBufferStorage<2> buffer{};
    reset_device_phase_buffer(&buffer, 2);
    g_phase_base = reinterpret_cast<uint64_t>(&buffer);
    prepare(2);
    executor.aicpu_thread_num_ = 2;
    image.control.sink_count = 0;
    uint64_t tick = 100;
    g_run_clock = [&] {
        return ++tick;
    };
    ASSERT_EQ(executor.supervise(&runtime, 1), 0);
    constexpr auto sched = static_cast<int>(device_phase::Sched);
    EXPECT_EQ(buffer.phases[NUM_AICPU_PHASES + sched].start_cycle, 101u);
    EXPECT_EQ(buffer.phases[NUM_AICPU_PHASES + sched].end_cycle, tick);
    executor.shutdown_ready_.store(true);
    const auto helper_start = tick + 1;
    executor.await_shutdown(&runtime, 0);
    EXPECT_EQ(buffer.phases[sched].start_cycle, helper_start);
    EXPECT_EQ(buffer.phases[sched].end_cycle, tick);
    EXPECT_GT(tick, helper_start);
}

TEST_F(OneshotRun, OneshotNormalRunRetiresWithoutBroadcastingExit) {
    ASSERT_NO_FATAL_FAILURE(start(2));
    ack_all();
    auto peer = std::async(std::launch::async, [&] {
        return executor.run(&runtime);
    });
    const int rc = executor.run(&runtime);
    const int peer_rc = peer.get();
    EXPECT_EQ(rc, 0);
    EXPECT_EQ(peer_rc, 0);
    EXPECT_FALSE(exited());
    const uint32_t expected_exit = __atomic_load_n(&lifecycle, __ATOMIC_ACQUIRE) | AICORE_LIFECYCLE_EXIT_BIT;
    for (int w = 0; w < kWorkers; ++w)
        EXPECT_EQ(runtime.get_teardown_gates()[w].post_close_release, expected_exit);
    EXPECT_EQ(finish(rc, peer_rc).state, DeviceRunTerminalState::Succeeded);
}

TEST_F(OneshotRun, OneshotLaneErrorBroadcastsExitToUnblockPeersAndIsolatesSilentCore) {
    ASSERT_NO_FATAL_FAILURE(start(2));
    image.control.lane_error = static_cast<uint64_t>(SchedulerGraphResult::ASYNC_COMPLETION_INVALID);
    ack(0);
    // Partition zero already has all its ACKs on entry. Only its final check can broadcast EXIT.
    const int rc = executor.run(&runtime);
    EXPECT_EQ(rc, -SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    ASSERT_TRUE(exited());
    ack(1);
    const uint64_t deadline = executor.aicore_lifecycle_.oneshot_teardown_deadline();
    ASSERT_NE(deadline, 0u);
    g_run_clock = [deadline] {
        return deadline + 1;
    };
    const int peer_rc = executor.run(&runtime);
    EXPECT_EQ(peer_rc, rc);
    EXPECT_FALSE(executor.aicore_lifecycle_.cores_retired());
    const uint32_t expected_exit = __atomic_load_n(&lifecycle, __ATOMIC_ACQUIRE) | AICORE_LIFECYCLE_EXIT_BIT;
    EXPECT_EQ(runtime.get_teardown_gates()[0].post_close_release, expected_exit);
    EXPECT_EQ(runtime.get_teardown_gates()[1].post_close_release, expected_exit);
    EXPECT_EQ(runtime.get_teardown_gates()[2].post_close_release, 0u);
    EXPECT_EQ(header().load(), SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    const auto terminal = finish(rc, peer_rc);
    EXPECT_EQ(terminal.state, DeviceRunTerminalState::Failed);
    EXPECT_EQ(terminal.code, -SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST_F(OneshotRun, AbortedLaunchRetainsPacketUntilLateAckThenReusesItForNextSubmission) {
    using namespace simpler::percounter;
    CalendarLaunchWorkspace workspace{};
    auto &control = workspace.control;
    struct Packet {
        std::array<uint8_t, HBG_IMAGE_ALIGNMENT - sizeof(HbgExecutionImage)> padding{};
        HbgExecutionImage section{};
        SharedMemoryHeader header{};
        ChipTaskStorage tasks[2]{};
        uint64_t arguments[HBG_SNAPSHOT_HEADER_BYTES / sizeof(uint64_t)]{};
        PacketCalendar data{};
        HbgImageReference ref{};
    } first, next;
    auto submit = [&](Packet &packet, int participants, uint64_t argument, uint32_t &done, uint64_t target) {
        prepare(participants);
        runtime.publish_scheduler_bootstrap(
            SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&control),
            reinterpret_cast<uint64_t>(&lifecycle), reinterpret_cast<uint64_t>(control.rejected_exit)
        );
        runtime.dev.scheduler_bootstrap.packet_calendar_offset = offsetof(Packet, data) - offsetof(Packet, header);
        runtime.dev.scheduler_bootstrap.packet_working_bytes = sizeof(header_storage);
        packet.header.tasks.total_tasks = 2;
        packet.arguments[0] = argument;
        packet.tasks[0].payload.scalar_count = 1;
        packet.tasks[0].payload.bind_regions(nullptr, packet.arguments, nullptr);
        packet.section = {
            reinterpret_cast<uint64_t>(&header_storage), offsetof(Packet, ref) - offsetof(Packet, header),
            sizeof(packet.header), 1
        };
        packet.ref = {reinterpret_cast<uint64_t>(&header_storage.tasks.initial_storage), sizeof(packet.header)};
        packet.data.init(packet.ref.device_field_address, done, target);
        runtime.dev.host_total_tasks = packet.header.tasks.total_tasks;
        runtime.dev.sm_image_bytes = packet.section.bytes;
        runtime.dev.image_section.bytes = sizeof(packet.section) + packet.section.bytes + sizeof(packet.ref);
        const auto maintain = [](const void *, size_t) {};
        ASSERT_EQ(
            restore_calendar_execution_image(&packet.section, runtime.dev.image_section.bytes, maintain, maintain), 0
        );
        ASSERT_EQ(header_storage.tasks.initial_storage, packet.tasks);
        ASSERT_EQ(header_storage.tasks.initial_storage[0].payload.scalar_data(), packet.arguments);
        ASSERT_NO_FATAL_FAILURE(start_prepared());
        ASSERT_EQ(done, 0u);
    };
    const auto check_reader = [&](const Packet &packet, uint32_t &done, uint64_t target) {
        const auto *calendar = calendar_header_at(&control);
        ASSERT_EQ(calendar, &packet.data.calendar);
        ASSERT_EQ(calendar->notify_slots_count, 1u);
        EXPECT_EQ(percounter_calendar_slots(*calendar)[0], reinterpret_cast<uint64_t>(&done));
        ASSERT_EQ(control.sink_count, 1u);
        ASSERT_EQ(control.packet_sinks, reinterpret_cast<uint64_t>(&packet.data.sink));
        const auto sink = CalendarSinks(&control)[0];
        ASSERT_EQ(sink.address, reinterpret_cast<uint64_t>(&done));
        EXPECT_EQ(sink.target, target);
        EXPECT_EQ(percounter_task_published(sink), done >= target);
    };

    DevicePhaseBufferStorage<2> buffer{};
    reset_device_phase_buffer(&buffer, 2);
    g_phase_base = reinterpret_cast<uint64_t>(&buffer);
    uint32_t first_done = 99;
    ASSERT_NO_FATAL_FAILURE(submit(first, 2, 17, first_done, 1));
    first_done = 1;
    control.lane_error = static_cast<uint64_t>(SchedulerGraphResult::ASYNC_COMPLETION_INVALID);
    ack(0);
    const int owner_rc = executor.run(&runtime);
    ASSERT_EQ(owner_rc, -SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    ASSERT_TRUE(exited());
    const uint32_t exit_word = lifecycle;
    const uint64_t deadline = executor.aicore_lifecycle_.oneshot_teardown_deadline();
    ASSERT_NE(deadline, 0u);
    ASSERT_EQ(aicpu_finish_native_invocation(0, owner_rc), 0);

    const auto release_word = [&](int worker) {
        return __atomic_load_n(&runtime.get_teardown_gates()[worker].post_close_release, __ATOMIC_ACQUIRE);
    };
    ack(1);
    auto reader = std::async(std::launch::async, [&] {
        // The first retirement pass releases worker 1 only after the shared deadline expires.
        while (release_word(1) != exit_word)
            std::this_thread::yield();
        EXPECT_EQ(release_word(2), 0u);
        EXPECT_EQ(
            __atomic_load_n(header_storage.tasks.initial_storage[0].payload.scalar_data(), __ATOMIC_ACQUIRE), 17u
        );
        check_reader(first, first_done, 1);
        ack(2);
    });
    auto peer = std::async(std::launch::async, [&] {
        g_run_clock = [&, first = true]() mutable {
            if (release_word(1) == exit_word) return deadline + 2;
            return std::exchange(first, false) ? deadline : deadline + 1;
        };
        const int rc = executor.run(&runtime);
        EXPECT_TRUE(executor.aicore_lifecycle_.cores_retired());
        EXPECT_TRUE(executor.completion_gate_.claim_cleanup());
        executor.deinit(&runtime);
        executor.handoff_run_terminal();
        return aicpu_finish_native_invocation(1, rc);
    });
    aicpu_wait_for_native_invocation_callbacks();
    EXPECT_EQ(release_word(2), exit_word);
    __atomic_store_n(first.arguments, 0, __ATOMIC_RELEASE);
    reader.get();
    EXPECT_EQ(peer.get(), owner_rc);
    const auto &sched = buffer.phases[NUM_AICPU_PHASES + static_cast<int>(device_phase::Sched)];
    EXPECT_EQ(sched.start_cycle, deadline);
    EXPECT_EQ(sched.end_cycle, deadline + 1);
    EXPECT_EQ(device_run_result_terminal(region).state, DeviceRunTerminalState::Failed);
    EXPECT_EQ(device_run_result_terminal(region).code, owner_rc);

    // A new packet borrows the same workspace. One credit now leaves the sink pending.
    uint32_t next_done = 99;
    ASSERT_NO_FATAL_FAILURE(submit(next, 1, 23, next_done, 2));
    EXPECT_EQ(lifecycle, aicore_lifecycle_next_start(exit_word));
    EXPECT_EQ(header_storage.tasks.initial_storage[0].payload.scalar_data()[0], 23u);
    EXPECT_EQ(first_done, 1u);
    next_done = 1;
    check_reader(next, next_done, 2);
    next_done = 2;
    check_reader(next, next_done, 2);
    ack_all();
    const int rc = executor.run(&runtime);
    EXPECT_EQ(rc, 0);
    EXPECT_EQ(finish(rc).state, DeviceRunTerminalState::Succeeded);
}

TEST_F(OneshotRun, OneshotPeerReturnsLaneErrorWhileAbortOwnerIsBlocked) {
    ASSERT_NO_FATAL_FAILURE(start(2));
    // Model a materialized Graph whose publisher still holds the publication lock.
    use_prepared_graph();
    image.control.lane_error = static_cast<uint64_t>(SchedulerGraphResult::ASYNC_COMPLETION_INVALID);
    ack_all();
    __atomic_store_n(&image.prepare.publish_lock, uint64_t{1}, __ATOMIC_RELEASE);
    testing::internal::CaptureStderr();
    auto owner = std::async(std::launch::async, [&] {
        return executor.run(&runtime);
    });

    // The abort owner sets aborted before taking publish_lock. Its peer has all local ACKs.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (__atomic_load_n(&image.prepare.aborted, __ATOMIC_ACQUIRE) == 0 &&
           std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    const bool claimed = __atomic_load_n(&image.prepare.aborted, __ATOMIC_ACQUIRE) != 0;
    const int32_t error_at_claim = header().load(std::memory_order_acquire);
    auto peer = std::async(std::launch::async, [&] {
        return executor.run(&runtime);
    });
    const auto status = peer.wait_for(std::chrono::seconds(3));
    const bool exit_before_unlock = exited();
    __atomic_store_n(&image.prepare.publish_lock, uint64_t{0}, __ATOMIC_RELEASE);
    const int peer_rc = peer.get();
    const int owner_rc = owner.get();
    const auto log = testing::internal::GetCapturedStderr();
    const auto first = log.find("lane reported error");
    EXPECT_NE(first, std::string::npos);
    EXPECT_EQ(first, log.rfind("lane reported error"));

    EXPECT_TRUE(claimed);
    EXPECT_EQ(error_at_claim, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(status, std::future_status::ready);
    EXPECT_FALSE(exit_before_unlock);
    EXPECT_EQ(peer_rc, -SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(owner_rc, peer_rc);
    EXPECT_TRUE(exited());
    EXPECT_EQ(finish(owner_rc, peer_rc).code, -SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
}

TEST_F(OneshotRun, OneshotEarlierHeaderErrorWinsOverLaneFailure) {
    ASSERT_NO_FATAL_FAILURE(start(1));
    header().store(SIMPLER_ERROR_INVALID_ARGS);
    image.control.lane_error = static_cast<uint64_t>(SchedulerGraphResult::ASYNC_COMPLETION_INVALID);
    ack_all();

    testing::internal::CaptureStderr();
    const int rc = executor.run(&runtime);
    const auto log = testing::internal::GetCapturedStderr();
    EXPECT_EQ(log.find("lane reported error"), std::string::npos);
    EXPECT_EQ(rc, -SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_TRUE(exited());
    EXPECT_EQ(header().load(), SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_EQ(finish(rc).code, rc);
}

TEST_F(OneshotRun, OneshotWatchdogStallBroadcastsExitAndTimesOut) {
    ASSERT_NO_FATAL_FAILURE(start(1));
    uint64_t now = 0;
    uint64_t exit_at = 0;
    g_run_clock = [&] {
        if (exited() && exit_at == 0) {
            exit_at = now;
            ack(0);
            ack(1);
        }
        now += kBudget / 10;
        return now;
    };
    const int rc = executor.run(&runtime);
    EXPECT_GE(exit_at, kBudget);
    EXPECT_LE(exit_at, kBudget + kBudget / 10);
    EXPECT_EQ(rc, -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_FALSE(executor.aicore_lifecycle_.cores_retired());
    const uint32_t expected_exit = __atomic_load_n(&lifecycle, __ATOMIC_ACQUIRE) | AICORE_LIFECYCLE_EXIT_BIT;
    EXPECT_EQ(runtime.get_teardown_gates()[0].post_close_release, expected_exit);
    EXPECT_EQ(runtime.get_teardown_gates()[1].post_close_release, expected_exit);
    EXPECT_EQ(runtime.get_teardown_gates()[2].post_close_release, 0u);
    EXPECT_EQ(header().load(), SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    const auto terminal = finish(rc);
    EXPECT_EQ(terminal.state, DeviceRunTerminalState::Failed);
    EXPECT_EQ(terminal.code, -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
}

TEST(CalendarProgressWatchdog, RenewsFromTheFirstProbeThatSeesProgress) {
    constexpr uint64_t budget = 160;
    constexpr uint64_t interval = budget / 16;
    OneshotMockImage image{};
    uint32_t credit = 0;
    image.init(0, &credit);
    for (uint64_t arrival = 1; arrival <= budget; ++arrival) {
        SCOPED_TRACE(arrival);
        simpler::percounter::CalendarProgressWatchdog watchdog(image.control, budget);
        const uint64_t observed = (arrival + interval - 1) / interval * interval;
        for (uint64_t now = 0; now <= observed + budget; ++now) {
            credit = now >= arrival;
            ASSERT_EQ(watchdog.stalled(image.calendar, now), now == observed + budget);
        }
    }
}

TEST(CalendarProgressWatchdog, ChecksForNewCreditsAtDeadlineBetweenProbes) {
    OneshotMockImage image{};
    uint32_t credit = 0;
    image.init(0, &credit);
    simpler::percounter::CalendarProgressWatchdog watchdog(image.control, 160);
    EXPECT_FALSE(watchdog.stalled(image.calendar, 0));
    EXPECT_FALSE(watchdog.stalled(image.calendar, 157));
    // The next regular probe is due at 167, but the original deadline is 160.
    credit = 1;
    EXPECT_FALSE(watchdog.stalled(image.calendar, 160));
    EXPECT_FALSE(watchdog.stalled(image.calendar, 319));
    EXPECT_TRUE(watchdog.stalled(image.calendar, 320));
}

TEST(CalendarProgressWatchdog, DistinguishesOneTickFromDisabledAcrossCounterWrap) {
    OneshotMockImage image{};
    uint32_t credit = 0;
    image.init(0, &credit);
    simpler::percounter::CalendarProgressWatchdog disabled(image.control, 0);
    simpler::percounter::CalendarProgressWatchdog one_tick(image.control, 1);
    EXPECT_FALSE(disabled.stalled(image.calendar, UINT64_MAX));
    EXPECT_FALSE(one_tick.stalled(image.calendar, UINT64_MAX));
    EXPECT_FALSE(disabled.stalled(image.calendar, 0));
    EXPECT_TRUE(one_tick.stalled(image.calendar, 0));
}

class OneshotEarlyProgress : public OneshotRun,
                             public ::testing::WithParamInterface<bool> {
protected:
    void run_case(uint64_t credit_at, uint64_t finish_at, bool expect_timeout) {
        ASSERT_NO_FATAL_FAILURE(start(1));
        const bool graph = GetParam();
        uint32_t second_sink = 0;
        if (graph) {
            use_prepared_graph(/*boundaries=*/1);
        } else {
            image.control.sink_count = 2;
            image.calendar.notify_slots_count = 2;
            image.notify_slots[1] = reinterpret_cast<uint64_t>(&second_sink);
            image.counters[1].completion_notify_address = image.notify_slots[1];
            image.counters[1].completion_notify_target = 1;
        }

        // A single credit, with no retirement or other progress until finish_at.
        uint64_t next = 0;
        uint64_t last_sample = 0;
        uint64_t exit_at = 0;
        bool credited = false;
        bool completed = false;
        g_run_clock = [&] {
            const auto sample = next;
            next += kBudget / 80;
            if (sample == credit_at) {
                progress_word = 1;
                credited = true;
            }
            if (exited() && exit_at == 0) {
                // EXIT precedes the clock read that sets the teardown deadline.
                exit_at = last_sample;
                ack_all();
            } else if (sample == finish_at) {
                if (graph) progress_word += kWorkers;
                else second_sink = 1;
                completed = true;
                ack_all();
            }
            last_sample = sample;
            return sample;
        };
        const int rc = executor.run(&runtime);
        g_run_clock = {};
        EXPECT_TRUE(credited);
        EXPECT_EQ(completed, !expect_timeout);
        EXPECT_EQ(exited(), expect_timeout);
        EXPECT_EQ(rc, expect_timeout ? -SIMPLER_ERROR_SCHEDULER_TIMEOUT : 0);
        if (expect_timeout) {
            EXPECT_GE(exit_at, credit_at + kBudget);
            EXPECT_LE(exit_at, credit_at + kBudget + kBudget / 16);
        }
        const auto terminal = finish(rc);
        EXPECT_EQ(terminal.state, expect_timeout ? DeviceRunTerminalState::Failed : DeviceRunTerminalState::Succeeded);
        EXPECT_EQ(terminal.code, rc);
    }
};

TEST_P(OneshotEarlyProgress, FinishesAfterOriginalDeadline) {
    run_case(4 * kBudget / 10, 11 * kBudget / 10, /*expect_timeout=*/false);
}

TEST_P(OneshotEarlyProgress, TimesOutAfterFullRenewedBudget) {
    run_case(4 * kBudget / 10, 2 * kBudget, /*expect_timeout=*/true);
}

// A peer can finish at launch while another worker holds the caller for 1.25 budgets.
TEST_P(OneshotEarlyProgress, StartupCreditDoesNotHideBoundedStall) {
    run_case(0, 5 * kBudget / 4, /*expect_timeout=*/true);
}

TEST_P(OneshotEarlyProgress, BoundedStallAfterFirstProbeStillTimesOut) {
    // Progress at 0.15T, then a 1.25T stall. A scan at 0.5T would report it too late.
    run_case(3 * kBudget / 20, 7 * kBudget / 5, /*expect_timeout=*/true);
}

INSTANTIATE_TEST_SUITE_P(Calendar, OneshotEarlyProgress, ::testing::Bool(), [](const auto &info) {
    return info.param ? "GraphBoundary" : "OrdinarySink";
});

TEST_F(OneshotRun, OneshotRegistrationRenewsTheFullProgressBudget) {
    image.calendar.has_deferred_tasks = 1;
    ASSERT_NO_FATAL_FAILURE(start(1));
    uint64_t now = 0;
    g_run_clock = [&] {
        const auto sample = now;
        now += kBudget / 10;
        if (sample == 4 * kBudget / 10) {
            image.control.async_registered = 1;
            progress_word = 1U << 24;
        }
        if (sample == 11 * kBudget / 10) {
            image.control.async_settled = 1;
            progress_word |= 1;
            ack_all();
        }
        return sample;
    };
    const int rc = executor.run(&runtime);
    EXPECT_EQ(image.control.async_settled, 1u);
    EXPECT_EQ(rc, 0);
    EXPECT_FALSE(exited());
    EXPECT_EQ(finish(rc).state, DeviceRunTerminalState::Succeeded);
}

class OneshotDeadlineProgress : public OneshotRun,
                                public ::testing::WithParamInterface<bool> {
protected:
    void run_case(bool stall) {
        image.calendar.has_deferred_tasks = 1;
        ASSERT_NO_FATAL_FAILURE(start(1));
        const bool settlement = GetParam();
        if (settlement) image.control.async_registered = 1;
        const uint64_t finish_at = stall ? 3 * kBudget : 11 * kBudget / 10;
        uint64_t next = 0;
        uint64_t last_sample = 0;
        uint64_t exit_at = 0;
        g_run_clock = [&] {
            const uint64_t sample = next;
            next += kBudget / 10;
            // The device publishes progress between the counter read and the clock sample.
            if (sample == kBudget) {
                if (settlement) {
                    image.control.async_settled = 1;
                } else {
                    image.control.async_registered = 1;
                    progress_word = 1U << 24;
                }
            }
            if (exited() && exit_at == 0) {
                exit_at = last_sample;
                ack_all();
            } else if (sample == finish_at) {
                image.control.async_settled = 1;
                progress_word |= 1;
                ack_all();
            }
            last_sample = sample;
            return sample;
        };
        const int rc = executor.run(&runtime);
        g_run_clock = {};
        EXPECT_EQ(exited(), stall);
        EXPECT_EQ(exit_at, stall ? 2 * kBudget : 0);
        EXPECT_EQ(rc, stall ? -SIMPLER_ERROR_SCHEDULER_TIMEOUT : 0);
        EXPECT_EQ(finish(rc).code, rc);
    }
};

TEST_P(OneshotDeadlineProgress, AllowsCompletionAfterDeadline) { run_case(false); }
TEST_P(OneshotDeadlineProgress, RenewsOnlyOnceOnStall) { run_case(true); }

INSTANTIATE_TEST_SUITE_P(Calendar, OneshotDeadlineProgress, ::testing::Bool(), [](const auto &info) {
    return info.param ? "BarrierSettlement" : "Registration";
});

TEST_F(OneshotRun, OneshotUnsettledRegistrationStillTimesOut) {
    image.calendar.has_deferred_tasks = 1;
    ASSERT_NO_FATAL_FAILURE(start(1));
    uint64_t now = 0;
    uint64_t exit_at = 0;
    const uint64_t registration = 7 * kBudget / 10;
    g_run_clock = [&] {
        const auto sample = now;
        now += kBudget / 10;
        if (sample == registration) {
            image.control.async_registered = 1;
            progress_word = 1U << 24;
        }
        if (exited() && exit_at == 0) {
            exit_at = sample;
            ack_all();
        }
        return sample;
    };
    const int rc = executor.run(&runtime);
    EXPECT_GE(exit_at, registration + kBudget);
    EXPECT_LE(exit_at, registration + kBudget + 2 * kBudget / 10);
    EXPECT_EQ(rc, -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_TRUE(executor.aicore_lifecycle_.cores_retired());
    EXPECT_EQ(finish(rc).code, rc);
}

TEST_F(OneshotRun, OneshotUrmaStallDoesNotDrainLiveQueues) {
    ASSERT_NO_FATAL_FAILURE(start(2, true));
    ack(0);
    uint64_t now = 0;
    g_run_clock = [&] {
        return now += kBudget / 10;
    };
    const int rc = executor.run(&runtime);
    EXPECT_EQ(rc, -SIMPLER_ERROR_SCHEDULER_TIMEOUT);
    EXPECT_TRUE(exited());
    const int peer_rc = executor.run(&runtime);
    EXPECT_EQ(peer_rc, rc);
    EXPECT_EQ(finish(rc, peer_rc).code, rc);
    EXPECT_EQ(queue.report.state, UrmaDrainState::CORES_NOT_RETIRED);
    EXPECT_EQ(queue.sq_tail, 0u);
    EXPECT_EQ(queue.cq_tail, 0u);
    EXPECT_EQ(queue.cq_db, 0u);
}

TEST_F(OneshotRun, OneshotUrmaWaitFollowsTheActivePartitionProgress) {
    ASSERT_NO_FATAL_FAILURE(start(2, true));
    image.counters[0].completion_notify_target = 6;
    ack(0);
    uint64_t now = 0;
    std::future<int> peer;
    // The first participant owns only worker zero. The other workers finish after six credits.
    g_run_clock = [&] {
        const auto sample = now;
        if (executor.retirement_arrived_.load() != 1 || peer.valid()) return sample;
        now += kBudget / 5;
        if (sample != 0) ++progress_word;
        if (progress_word == 6) {
            EXPECT_EQ(queue.sq_tail, 0u);
            ack(1);
            ack(2);
            peer = std::async(std::launch::async, [&] {
                return executor.run(&runtime);
            });
        }
        return sample;
    };
    const int rc = executor.run(&runtime);
    ASSERT_TRUE(peer.valid());
    const int peer_rc = peer.get();
    EXPECT_EQ(rc, 0);
    EXPECT_EQ(peer_rc, 0);
    EXPECT_FALSE(exited());
    EXPECT_EQ(header().load(), SIMPLER_ERROR_NONE);
    EXPECT_EQ(finish(rc, peer_rc).state, DeviceRunTerminalState::Succeeded);
    EXPECT_EQ(queue.report.state, UrmaDrainState::READY);
    EXPECT_EQ(queue.report.published, 1u);
    EXPECT_EQ(queue.sq_tail, 1u);
    EXPECT_EQ(queue.cq_tail, 1u);
    EXPECT_EQ(queue.cq_db, 1u);
}

struct alignas(128) StaticCalendarMockImage {
    static constexpr uint32_t kWorkers = 6;
    static constexpr uint32_t kBarriers = 6;
    static constexpr uint32_t kNotifySlots = 5;

    simpler::percounter::PercounterControl control{};
    uint64_t sink_index{0};
    simpler::percounter::PercounterCounter counter{};
    alignas(64) simpler::percounter::CalendarHeader calendar{};
    simpler::percounter::CalendarLane lanes[kWorkers]{};
    simpler::percounter::CalendarBarrierKind barrier_kinds[kBarriers]{};
    uint64_t notify_slot_addrs[kNotifySlots]{};
    alignas(64) std::array<uint32_t, kNotifySlots> notify_values{};
    std::atomic<uint32_t> completion_word{0};
    alignas(64) std::array<simpler::percounter::PercounterAicpuTiming, PLATFORM_MAX_AICPU_THREADS> aicpu_timing{};

    void init() {
        const size_t cal = offsetof(StaticCalendarMockImage, calendar);
        control = {};
        sink_index = 0;
        counter = {};
        completion_word.store(0, std::memory_order_relaxed);
        aicpu_timing = {};
        calendar = {};
        for (uint32_t i = 0; i < kBarriers; ++i)
            barrier_kinds[i] = simpler::percounter::CalendarBarrierKind::Vector;
        for (uint32_t i = 0; i < kNotifySlots; ++i) {
            notify_values[i] = 0x1111U + i;
            notify_slot_addrs[i] = reinterpret_cast<uint64_t>(&notify_values[i]);
        }
        calendar.worker_count = kWorkers;
        calendar.barrier_count = kBarriers;
        calendar.barrier_kinds_offset = static_cast<uint32_t>(offsetof(StaticCalendarMockImage, barrier_kinds) - cal);
        calendar.lanes_offset = static_cast<uint32_t>(offsetof(StaticCalendarMockImage, lanes) - cal);
        calendar.notify_slots_offset =
            static_cast<uint32_t>(offsetof(StaticCalendarMockImage, notify_slot_addrs) - cal);
        calendar.notify_slots_count = kNotifySlots;
        calendar.source_bytes = static_cast<uint32_t>(offsetof(StaticCalendarMockImage, notify_values) - cal);
        calendar.execution_bytes = calendar.source_bytes;

        control.calendar_offset = cal;
        control.image_bytes = static_cast<uint32_t>(offsetof(StaticCalendarMockImage, notify_values));
        control.sinks_offset = sizeof(simpler::percounter::PercounterControl);
        control.counters_offset = sizeof(simpler::percounter::PercounterControl);
        control.profiling_address = reinterpret_cast<uint64_t>(aicpu_timing.data());
        control.profiling_bytes = sizeof(aicpu_timing);
        control.aicpu_profile_offset = 0;
    }

    void enable_completion_gate() {
        completion_word.store(0, std::memory_order_relaxed);
        counter = {};
        counter.completion_notify_address = reinterpret_cast<uint64_t>(&completion_word);
        counter.completion_notify_target = 1;
        control.task_count = 1;
        control.table_task_count = 1;
        control.sink_count = 1;
        control.sinks_offset = static_cast<uint64_t>(offsetof(StaticCalendarMockImage, sink_index));
        control.counters_offset = static_cast<uint64_t>(offsetof(StaticCalendarMockImage, counter));
    }
};

struct ExecutorSingletonCleanupGuard {
    ~ExecutorSingletonCleanupGuard() {
        (void)aicpu_release_callables();
        aicpu_reset_execution_entry();
        set_platform_regs(0);
    }
};

template <typename Responder>
std::array<int32_t, 3>
run_production_aicpu_execute_three_threads(Runtime &runtime, uint64_t result_base, Responder &&on_lifecycle) {
    constexpr int32_t kThreads = 3;
    std::array<int32_t, kThreads> rcs{{-1, -1, -1}};
    std::atomic<bool> stop{false};
    std::thread responder([&] {
        while (!stop.load(std::memory_order_acquire)) {
            on_lifecycle();
            std::this_thread::yield();
        }
    });
    struct StopGuard {
        std::atomic<bool> &flag;
        std::thread &t;
        ~StopGuard() {
            flag.store(true, std::memory_order_release);
            if (t.joinable()) t.join();
        }
    } guard{stop, responder};

    EXPECT_EQ(aicpu_begin_native_invocation(kThreads, result_base), 0);
    aicpu_reset_execution_entry();
    std::array<std::thread, kThreads> workers;
    for (int32_t idx = 0; idx < kThreads; ++idx) {
        workers[idx] = std::thread([&, idx] {
            rcs[idx] = aicpu_execute(&runtime);
            (void)aicpu_finish_native_invocation(idx, rcs[idx]);
        });
    }
    for (auto &w : workers)
        w.join();
    return rcs;
}

TEST_F(CalendarFinalizer, NativeInvocationEntryPreservesMonotonicGatesAndResetsOnColdClose) {
    ExecutorSingletonCleanupGuard singleton_guard;
    constexpr uint32_t kWorkers = StaticCalendarMockImage::kWorkers;
    alignas(64) std::array<std::array<uint8_t, SIM_REG_TOTAL_SIZE>, kWorkers> core_regs{};
    std::array<uint64_t, DAV_3510::PLATFORM_MAX_PHYSICAL_CORES * PLATFORM_CORES_PER_BLOCKDIM> reg_ptrs{};
    for (uint32_t w = 0; w < kWorkers; ++w)
        reg_ptrs[w] = reinterpret_cast<uint64_t>(core_regs[w].data());
    set_platform_regs(reinterpret_cast<uint64_t>(reg_ptrs.data()));

    StaticCalendarMockImage image{};
    image.init();
    lifecycle = 0;

    auto reset_workers = [&] {
        for (uint32_t w = 0; w < kWorkers; ++w) {
            auto &hs = runtime.get_workers()[w];
            hs = {};
            hs.physical_core_id = w;
            hs.core_type = w < 2 ? CoreType::AIC : CoreType::AIV;
            hs.task = SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL;
            __atomic_store_n(&hs.aicore_done, w + 1U, __ATOMIC_RELEASE);
        }
    };
    runtime.set_worker_count(kWorkers);
    runtime.dev.aicpu_thread_num = 3;
    runtime.publish_scheduler_bootstrap(
        SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&image.control),
        reinterpret_cast<uint64_t>(&lifecycle)
    );

    auto run_with_start_check = [&](bool &saw_start, uint32_t &seen_start, bool &all_gates_zero,
                                    bool &sentinels_preserved, uint32_t expected_sentinel_base) {
        image.enable_completion_gate();
        saw_start = false;
        seen_start = 0;
        all_gates_zero = false;
        sentinels_preserved = false;
        const uint32_t prior_lifecycle = __atomic_load_n(&lifecycle, __ATOMIC_ACQUIRE);
        uint32_t acked_exit = 0;
        const auto rcs =
            run_production_aicpu_execute_three_threads(runtime, reinterpret_cast<uint64_t>(&result_storage), [&] {
                const uint32_t word = __atomic_load_n(&lifecycle, __ATOMIC_ACQUIRE);
                if (word != 0 && word != prior_lifecycle && (word & AICORE_LIFECYCLE_EXIT_BIT) == 0 && !saw_start) {
                    saw_start = true;
                    seen_start = word;
                    bool all_zero = true;
                    bool all_match = true;
                    for (uint32_t w = 0; w < kWorkers; ++w) {
                        const uint32_t gate =
                            __atomic_load_n(&runtime.get_teardown_gates()[w].post_close_release, __ATOMIC_RELAXED);
                        all_zero &= (gate == 0U);
                        all_match &= (gate == expected_sentinel_base + w);
                    }
                    all_gates_zero = all_zero;
                    sentinels_preserved = all_match;
                    image.completion_word.store(1U, std::memory_order_release);
                    const uint32_t self_exit = word | AICORE_LIFECYCLE_EXIT_BIT;
                    for (uint32_t w = 0; w < kWorkers; ++w) {
                        auto &hs = runtime.get_workers()[w];
                        __atomic_store_n(&hs.aicpu_ready, 0U, __ATOMIC_RELAXED);
                        __atomic_store_n(&hs.aicore_done, 0U, __ATOMIC_RELAXED);
                        __atomic_store_n(&hs.retired_lifecycle, self_exit, __ATOMIC_RELEASE);
                    }
                    acked_exit = self_exit;
                }
                if ((word & AICORE_LIFECYCLE_EXIT_BIT) != 0 && word != acked_exit) {
                    for (uint32_t w = 0; w < kWorkers; ++w)
                        __atomic_store_n(&runtime.get_workers()[w].retired_lifecycle, word, __ATOMIC_RELEASE);
                    acked_exit = word;
                }
            });
        for (int32_t rc : rcs)
            EXPECT_EQ(rc, 0);
        for (uint32_t w = 0; w < kWorkers; ++w) {
            EXPECT_EQ(
                __atomic_load_n(&runtime.get_teardown_gates()[w].post_close_release, __ATOMIC_RELAXED),
                seen_start | AICORE_LIFECYCLE_EXIT_BIT
            );
        }
    };

    // Run 1: initial launch clears every gate to 0 (0 != 0xA5A50000).
    for (uint32_t w = 0; w < kWorkers; ++w)
        runtime.get_teardown_gates()[w].post_close_release = 0xA5A50000U + w;
    reset_workers();
    bool saw_start = false, all_gates_zero = false, sentinels_preserved = false;
    uint32_t seen_start = 0;
    run_with_start_check(saw_start, seen_start, all_gates_zero, sentinels_preserved, 0xA5A50000U);
    EXPECT_TRUE(saw_start);
    EXPECT_EQ(seen_start, 2U);
    EXPECT_TRUE(all_gates_zero);
    EXPECT_FALSE(sentinels_preserved);
    EXPECT_EQ(lifecycle, 2U);

    // Run 2 through NativeInvocationEntry::reset path preserves monotonic gate sentinels across oneshot retire.
    image.init();
    reset_workers();
    for (uint32_t w = 0; w < kWorkers; ++w)
        runtime.get_teardown_gates()[w].post_close_release = 0xBEEF1000U + w;
    run_with_start_check(saw_start, seen_start, all_gates_zero, sentinels_preserved, 0xBEEF1000U);
    EXPECT_TRUE(saw_start);
    EXPECT_EQ(seen_start, 4U);
    EXPECT_FALSE(all_gates_zero);
    EXPECT_TRUE(sentinels_preserved);
    EXPECT_EQ(lifecycle, 4U);

    // Intervening rejected Run B sharing teardown_gates overwrites them with EXIT=7 via startup abort,
    // without touching Run A's lifecycle word (4). Run A's subsequent launch (next EXIT=7) MUST clear gates.
    {
        alignas(32) uint32_t lifecycle_b = 4U;
        image.init();
        reset_workers();
        runtime.publish_scheduler_bootstrap(
            SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&image.control),
            reinterpret_cast<uint64_t>(&lifecycle_b)
        );
        NativeInvocationEntry rejected_entry{
            1,
            reinterpret_cast<uint64_t>(&result_storage),
            aicpu_begin_native_invocation,
            aicpu_reset_execution_entry,
            aicpu_finish_native_invocation,
            nullptr,
            nullptr,
            0,
            -1
        };
        const int32_t init_rc = NativeInvocationEntry::initialize(&rejected_entry);
        EXPECT_EQ(init_rc, -1);
        std::atomic<bool> stop_b{false};
        std::thread responder_b([&] {
            while (!stop_b.load(std::memory_order_acquire)) {
                const uint32_t word = __atomic_load_n(&lifecycle_b, __ATOMIC_ACQUIRE);
                if ((word & AICORE_LIFECYCLE_EXIT_BIT) != 0) {
                    for (uint32_t w = 0; w < kWorkers; ++w)
                        __atomic_store_n(&runtime.get_workers()[w].retired_lifecycle, word, __ATOMIC_RELEASE);
                    break;
                }
                std::this_thread::yield();
            }
        });
        const AicpuEntryGateResult gate_b{0, init_rc, false};
        const int32_t complete_rc = rejected_entry.complete(
            gate_b,
            [] {
                return 0;
            },
            [&] {
                (void)abort_aicore_startup(&runtime, get_platform_regs());
            }
        );
        stop_b.store(true, std::memory_order_release);
        responder_b.join();
        EXPECT_EQ(complete_rc, -1);
        EXPECT_EQ(lifecycle_b, 7U);
        EXPECT_EQ(lifecycle, 4U);
        for (uint32_t w = 0; w < kWorkers; ++w)
            EXPECT_EQ(runtime.get_teardown_gates()[w].post_close_release, 7U);

        runtime.publish_scheduler_bootstrap(
            SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&image.control),
            reinterpret_cast<uint64_t>(&lifecycle)
        );
        image.init();
        reset_workers();
        run_with_start_check(saw_start, seen_start, all_gates_zero, sentinels_preserved, 7U);
        EXPECT_TRUE(saw_start);
        EXPECT_EQ(seen_start, 6U);
        EXPECT_TRUE(all_gates_zero);
        EXPECT_FALSE(sentinels_preserved);
        EXPECT_EQ(lifecycle, 6U);
    }

    // Run 4 resumes monotonic gate preservation across consecutive retired invocations.
    image.init();
    reset_workers();
    for (uint32_t w = 0; w < kWorkers; ++w)
        runtime.get_teardown_gates()[w].post_close_release = 0xBEEF4000U + w;
    run_with_start_check(saw_start, seen_start, all_gates_zero, sentinels_preserved, 0xBEEF4000U);
    EXPECT_TRUE(saw_start);
    EXPECT_EQ(seen_start, 8U);
    EXPECT_FALSE(all_gates_zero);
    EXPECT_TRUE(sentinels_preserved);
    EXPECT_EQ(lifecycle, 8U);

    // Cold close resets retained history so Run 5 clears every gate to 0 again.
    ASSERT_EQ(aicpu_release_callables(), 0);
    image.init();
    reset_workers();
    for (uint32_t w = 0; w < kWorkers; ++w)
        runtime.get_teardown_gates()[w].post_close_release = 0xCAFE2000U + w;
    run_with_start_check(saw_start, seen_start, all_gates_zero, sentinels_preserved, 0xCAFE2000U);
    EXPECT_TRUE(saw_start);
    EXPECT_EQ(seen_start, 10U);
    EXPECT_TRUE(all_gates_zero);
    EXPECT_FALSE(sentinels_preserved);
    EXPECT_EQ(lifecycle, 10U);
}

TEST_F(CalendarFinalizer, StaticCalendarPreparationExecutesEveryPartitionAndRejectsInvalidPartitions) {
    ExecutorSingletonCleanupGuard singleton_guard;
    constexpr uint32_t kWorkers = StaticCalendarMockImage::kWorkers;
    alignas(64) std::array<std::array<uint8_t, SIM_REG_TOTAL_SIZE>, kWorkers> core_regs{};
    std::array<uint64_t, DAV_3510::PLATFORM_MAX_PHYSICAL_CORES * PLATFORM_CORES_PER_BLOCKDIM> reg_ptrs{};
    for (uint32_t w = 0; w < kWorkers; ++w)
        reg_ptrs[w] = reinterpret_cast<uint64_t>(core_regs[w].data());
    set_platform_regs(reinterpret_cast<uint64_t>(reg_ptrs.data()));

    StaticCalendarMockImage image{};
    auto setup_workers = [&] {
        for (uint32_t w = 0; w < kWorkers; ++w) {
            auto &hs = runtime.get_workers()[w];
            hs = {};
            hs.physical_core_id = w;
            hs.core_type = w < 2 ? CoreType::AIC : CoreType::AIV;
            hs.task = SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL;
            __atomic_store_n(&hs.aicore_done, w + 1U, __ATOMIC_RELEASE);
        }
    };
    runtime.set_worker_count(kWorkers);
    runtime.dev.aicpu_thread_num = 3;

    // 1. Already-ready handshakes still clear all 5 notification slots across 3 threads before START.
    {
        image.init();
        image.enable_completion_gate();
        lifecycle = 0;
        header().store(SIMPLER_ERROR_NONE);
        runtime.publish_scheduler_bootstrap(
            SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&image.control),
            reinterpret_cast<uint64_t>(&lifecycle)
        );
        setup_workers();
        bool saw_start = false;
        bool all_slots_zero_at_start = false;
        const uint32_t prior_lifecycle = __atomic_load_n(&lifecycle, __ATOMIC_ACQUIRE);
        uint32_t acked_exit = 0;
        const auto rcs =
            run_production_aicpu_execute_three_threads(runtime, reinterpret_cast<uint64_t>(&result_storage), [&] {
                const uint32_t word = __atomic_load_n(&lifecycle, __ATOMIC_ACQUIRE);
                if (word != 0 && word != prior_lifecycle && (word & AICORE_LIFECYCLE_EXIT_BIT) == 0 && !saw_start) {
                    saw_start = true;
                    bool zeroed = true;
                    for (uint32_t i = 0; i < StaticCalendarMockImage::kNotifySlots; ++i)
                        zeroed &= (__atomic_load_n(&image.notify_values[i], __ATOMIC_ACQUIRE) == 0U);
                    all_slots_zero_at_start = zeroed;
                    image.completion_word.store(1U, std::memory_order_release);
                    const uint32_t self_exit = word | AICORE_LIFECYCLE_EXIT_BIT;
                    for (uint32_t w = 0; w < kWorkers; ++w) {
                        auto &hs = runtime.get_workers()[w];
                        __atomic_store_n(&hs.aicpu_ready, 0U, __ATOMIC_RELAXED);
                        __atomic_store_n(&hs.aicore_done, 0U, __ATOMIC_RELAXED);
                        __atomic_store_n(&hs.retired_lifecycle, self_exit, __ATOMIC_RELEASE);
                    }
                    acked_exit = self_exit;
                }
                if ((word & AICORE_LIFECYCLE_EXIT_BIT) != 0 && word != acked_exit) {
                    for (uint32_t w = 0; w < kWorkers; ++w)
                        __atomic_store_n(&runtime.get_workers()[w].retired_lifecycle, word, __ATOMIC_RELEASE);
                    acked_exit = word;
                }
            });
        for (int32_t rc : rcs)
            EXPECT_EQ(rc, 0);
        EXPECT_TRUE(saw_start);
        EXPECT_TRUE(all_slots_zero_at_start);
        EXPECT_NE(image.aicpu_timing[0].ready_publish_end_cycles, 0U);
        for (uint32_t i = 0; i < StaticCalendarMockImage::kNotifySlots; ++i)
            EXPECT_EQ(image.notify_values[i], 0U);
        for (uint32_t w = 0; w < kWorkers; ++w) {
            EXPECT_EQ(runtime.get_teardown_gates()[w].post_close_release, acked_exit);
            EXPECT_EQ(runtime.get_workers()[w].retired_lifecycle, acked_exit);
            EXPECT_EQ(runtime.get_workers()[w].aicore_done, 0U);
        }
    }

    // 2. Invalid barrier kind in a non-leader partition prevents START and retires cleanly.
    {
        image.init();
        image.enable_completion_gate();
        image.barrier_kinds[StaticCalendarMockImage::kBarriers - 1] =
            static_cast<simpler::percounter::CalendarBarrierKind>(99);
        lifecycle = 0;
        header().store(SIMPLER_ERROR_NONE);
        runtime.publish_scheduler_bootstrap(
            SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&image.control),
            reinterpret_cast<uint64_t>(&lifecycle)
        );
        setup_workers();
        bool saw_start = false;
        uint32_t acked_exit = 0;
        const auto rcs =
            run_production_aicpu_execute_three_threads(runtime, reinterpret_cast<uint64_t>(&result_storage), [&] {
                const uint32_t word = __atomic_load_n(&lifecycle, __ATOMIC_ACQUIRE);
                if (word != 0 && (word & AICORE_LIFECYCLE_EXIT_BIT) == 0) {
                    saw_start = true;
                    image.completion_word.store(1U, std::memory_order_release);
                }
                if ((word & AICORE_LIFECYCLE_EXIT_BIT) != 0 && word != acked_exit) {
                    for (uint32_t w = 0; w < kWorkers; ++w)
                        __atomic_store_n(&runtime.get_workers()[w].retired_lifecycle, word, __ATOMIC_RELEASE);
                    acked_exit = word;
                }
            });
        EXPECT_FALSE(saw_start);
        EXPECT_EQ(image.aicpu_timing[0].ready_publish_start_cycles, 0U);
        EXPECT_EQ(image.aicpu_timing[0].ready_publish_end_cycles, 0U);
        for (int32_t rc : rcs)
            EXPECT_EQ(rc, -SIMPLER_ERROR_INVALID_ARGS);
        EXPECT_NE(acked_exit, 0U);
        for (uint32_t w = 0; w < kWorkers; ++w) {
            EXPECT_EQ(runtime.get_teardown_gates()[w].post_close_release, acked_exit);
            EXPECT_EQ(runtime.get_workers()[w].retired_lifecycle, 0U);
            EXPECT_EQ(runtime.get_workers()[w].aicore_done, 0U);
        }
    }

    // 3. A zero notification address after a valid slot clears preceding slot, prevents START, and retires cleanly.
    {
        image.init();
        image.enable_completion_gate();
        image.notify_slot_addrs[StaticCalendarMockImage::kNotifySlots - 1] = 0;
        lifecycle = 0;
        header().store(SIMPLER_ERROR_NONE);
        runtime.publish_scheduler_bootstrap(
            SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&image.control),
            reinterpret_cast<uint64_t>(&lifecycle)
        );
        setup_workers();
        bool saw_start = false;
        uint32_t acked_exit = 0;
        const auto rcs =
            run_production_aicpu_execute_three_threads(runtime, reinterpret_cast<uint64_t>(&result_storage), [&] {
                const uint32_t word = __atomic_load_n(&lifecycle, __ATOMIC_ACQUIRE);
                if (word != 0 && (word & AICORE_LIFECYCLE_EXIT_BIT) == 0) {
                    saw_start = true;
                    image.completion_word.store(1U, std::memory_order_release);
                }
                if ((word & AICORE_LIFECYCLE_EXIT_BIT) != 0 && word != acked_exit) {
                    for (uint32_t w = 0; w < kWorkers; ++w)
                        __atomic_store_n(&runtime.get_workers()[w].retired_lifecycle, word, __ATOMIC_RELEASE);
                    acked_exit = word;
                }
            });
        EXPECT_FALSE(saw_start);
        EXPECT_EQ(image.aicpu_timing[0].ready_publish_start_cycles, 0U);
        EXPECT_EQ(image.aicpu_timing[0].ready_publish_end_cycles, 0U);
        EXPECT_EQ(image.notify_values[StaticCalendarMockImage::kNotifySlots - 2], 0U);
        for (int32_t rc : rcs)
            EXPECT_EQ(rc, -SIMPLER_ERROR_INVALID_ARGS);
        EXPECT_NE(acked_exit, 0U);
        for (uint32_t w = 0; w < kWorkers; ++w) {
            EXPECT_EQ(runtime.get_teardown_gates()[w].post_close_release, acked_exit);
            EXPECT_EQ(runtime.get_workers()[w].retired_lifecycle, 0U);
            EXPECT_EQ(runtime.get_workers()[w].aicore_done, 0U);
        }
    }

    // 4. An incompatible worker protocol in a non-leader partition prevents START and retires every reported worker.
    {
        image.init();
        image.enable_completion_gate();
        lifecycle = 0;
        header().store(SIMPLER_ERROR_NONE);
        runtime.publish_scheduler_bootstrap(
            SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL, reinterpret_cast<uint64_t>(&image.control),
            reinterpret_cast<uint64_t>(&lifecycle)
        );
        setup_workers();
        runtime.get_workers()[kWorkers - 1].task = 0;
        bool saw_start = false;
        uint32_t acked_exit = 0;
        const auto rcs =
            run_production_aicpu_execute_three_threads(runtime, reinterpret_cast<uint64_t>(&result_storage), [&] {
                const uint32_t word = __atomic_load_n(&lifecycle, __ATOMIC_ACQUIRE);
                if (word != 0 && (word & AICORE_LIFECYCLE_EXIT_BIT) == 0) {
                    saw_start = true;
                    image.completion_word.store(1U, std::memory_order_release);
                }
                if ((word & AICORE_LIFECYCLE_EXIT_BIT) != 0 && word != acked_exit) {
                    for (uint32_t w = 0; w < kWorkers; ++w)
                        __atomic_store_n(&runtime.get_workers()[w].retired_lifecycle, word, __ATOMIC_RELEASE);
                    acked_exit = word;
                }
            });
        EXPECT_FALSE(saw_start);
        EXPECT_EQ(image.aicpu_timing[0].ready_publish_start_cycles, 0U);
        EXPECT_EQ(image.aicpu_timing[0].ready_publish_end_cycles, 0U);
        for (int32_t rc : rcs)
            EXPECT_EQ(rc, -SIMPLER_ERROR_INVALID_ARGS);
        EXPECT_NE(acked_exit, 0U);
        for (uint32_t w = 0; w < kWorkers; ++w) {
            EXPECT_EQ(runtime.get_teardown_gates()[w].post_close_release, acked_exit);
            EXPECT_EQ(runtime.get_workers()[w].retired_lifecycle, 0U);
            EXPECT_EQ(runtime.get_workers()[w].aicore_done, 0U);
        }
    }
}

}  // namespace
