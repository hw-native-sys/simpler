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

#include "inner_kernel.h"
#include "runtime_types.h"

uint64_t get_aicore_report_epoch();
#include "lane_loop.h"
#include "backend/sdma/sdma_submission_guard.h"
#include "calendar_cache.h"
#include "calendar_plan.h"
#include "host/calendar_image.h"
#include "host/graph_template.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <memory>
#include <sstream>
#include <thread>
#include <vector>

namespace {
using namespace simpler::percounter;

constexpr auto execute_profiled_range = [](const auto &...args) {
    return percounter_calendar_execute_range<true, true>(args...);
};

alignas(64) std::array<uint8_t, 4096> registers{};
alignas(64) std::array<uint8_t, PLATFORM_SSBUF_SIZE> startup_ssbuf{};

TaskInput task(uint32_t mask, int blocks = 1, bool sync = false) {
    TaskInput result{};
    result.active_mask = mask;
    result.is_mix = __builtin_popcount(mask) > 1;
    result.core_type_index = mask == 1 ? 0 : 1;
    result.subtask_count = __builtin_popcount(mask);
    result.block_num = blocks;
    result.sync_start = sync;
    return result;
}

TEST(CalendarCompletionGuards, TwoIndividuallyReachableWaitsCanBlockBothLanes) {
    CalendarPhase phase;
    phase.tasks.assign(4, task(2));
    phase.fanins.resize(4);
    CalendarPlan plan;
    plan.indices = {0, 0, 2, 4};
    // Two AIVs can run 0 then 1, and 2 then 3, independently.
    for (int id : {0, 1, 2, 3}) plan.rows.push_back({percounter_order_entry(id, 0, 1), CALENDAR_NO_JOIN});
    EXPECT_TRUE(calendar_completion_guards_orderable(phase, plan, {{3, 0}}));
    EXPECT_TRUE(calendar_completion_guards_orderable(phase, plan, {{1, 2}}));
    EXPECT_FALSE(calendar_completion_guards_orderable(phase, plan, {{3, 0}, {1, 2}}));
    EXPECT_FALSE(calendar_completion_guards_orderable(phase, plan, {{1, 4}}));

    phase.fanins[2] = {0};
    EXPECT_FALSE(calendar_completion_guards_orderable(phase, plan, {{3, 0}}));
    EXPECT_TRUE(calendar_completion_guards_orderable(phase, plan, {{1, 2}}));
}

TEST(CalendarCompletionGuards, AnIndependentSuccessorCanRetireOneBlockOfASplitTask) {
    CalendarPhase phase;
    phase.tasks = {task(2, 2), task(2)};
    phase.fanins.resize(2);
    CalendarPlan plan;
    plan.indices = {0, 0, 3, 3};
    plan.rows = {{percounter_order_entry(0, 0, 2), CALENDAR_NO_JOIN},
                 {percounter_order_entry(1, 0, 1), CALENDAR_NO_JOIN},
                 {percounter_order_entry(0, 1, 2), CALENDAR_NO_JOIN}};
    EXPECT_FALSE(calendar_completion_guards_orderable(phase, plan, {{0, 1, CalendarGuardSource::TaskDone}}));
    EXPECT_TRUE(calendar_completion_guards_orderable(phase, plan, {{0, 1, CalendarGuardSource::RowDone}}));
    EXPECT_FALSE(calendar_completion_guards_orderable(phase, plan, {{2, 1, CalendarGuardSource::RowDone}}));

    phase.fanins[1] = {0};
    EXPECT_FALSE(calendar_completion_guards_orderable(phase, plan, {{0, 1, CalendarGuardSource::RowDone}}));
}

TEST(CalendarCompletionGuards, FixedJoinNeedsAllOfItsPhysicalParticipants) {
    CalendarPhase phase;
    phase.tasks = {task(3), task(1), task(2)};
    phase.fanins.resize(3);
    CalendarPlan plan;
    plan.indices = {0, 2, 4, 4};
    plan.joins.push_back({{1, 2, 0}, 0});
    plan.rows = {{percounter_order_entry(0, 0, 1), 0}, {percounter_order_entry(1, 0, 1), CALENDAR_NO_JOIN},
                 {percounter_order_entry(2, 0, 1), CALENDAR_NO_JOIN}, {percounter_order_entry(0, 0, 1), 0}};
    EXPECT_TRUE(calendar_completion_guards_orderable(phase, plan, {}));
    // Holding the leading AIV for the AIC's later work prevents the MIX rendezvous.
    EXPECT_FALSE(calendar_completion_guards_orderable(phase, plan, {{1, 2}}));
}

TEST(CalendarCompletionGuards, CohortArrivalRequiresTheLastParticipatingLane) {
    CalendarPhase phase;
    phase.tasks = {task(2, 2, true), task(2), task(2)};
    phase.fanins.resize(3);
    CalendarPlan plan;
    plan.indices = {0, 0, 2, 4};
    plan.rows = {{percounter_order_entry(0, 0, 2), CALENDAR_NO_JOIN},
                 {percounter_order_entry(1, 0, 1), CALENDAR_NO_JOIN},
                 {percounter_order_entry(2, 0, 1), CALENDAR_NO_JOIN},
                 {percounter_order_entry(0, 1, 2), CALENDAR_NO_JOIN}};
    EXPECT_TRUE(calendar_completion_guards_orderable(phase, plan, {}));
    EXPECT_FALSE(calendar_completion_guards_orderable(phase, plan, {{1, 2}}));
    phase.tasks[0].sync_start = false;
    EXPECT_TRUE(calendar_completion_guards_orderable(phase, plan, {{1, 2}}));
}

// Explore every reachable interleaving. An enabled transition retires one
// nonblocking row; success requires progress from every unfinished state.
bool all_guarded_interleavings_finish(
    const std::array<uint32_t, 4> &task_ids, const std::vector<CalendarCompletionGuard> &guards,
    uint32_t finished = 0
) {
    if (finished == 15) return true;
    bool advanced = false;
    for (uint32_t row = 0; row < task_ids.size(); ++row) {
        if (finished & (1U << row)) continue;
        if (row % 2 != 0 && !(finished & (1U << (row - 1)))) continue;
        const bool blocked = std::any_of(guards.begin(), guards.end(), [&](const auto &guard) {
            if (guard.before_row != row) return false;
            const auto producer = std::find(task_ids.begin(), task_ids.end(), guard.producer);
            return !(finished & (1U << std::distance(task_ids.begin(), producer)));
        });
        if (blocked) continue;
        advanced = true;
        if (!all_guarded_interleavings_finish(task_ids, guards, finished | (1U << row))) return false;
    }
    return advanced;
}

TEST(CalendarCompletionGuards, MatchesEveryTwoLaneInterleavingAfterRenumbering) {
    for (uint32_t mask : {1U, 2U}) {
        CalendarPhase phase;
        phase.tasks.assign(4, task(mask));
        phase.fanins.resize(4);
        CalendarPlan plan;
        plan.indices = mask == 1 ? std::vector<uint32_t>{0, 2, 4, 4, 4, 4, 4} : std::vector<uint32_t>{0, 0, 2, 4};
        const std::array<uint32_t, 4> ids{2, 0, 3, 1};
        for (auto id : ids) plan.rows.push_back({percounter_order_entry(id, 0, 1), CALENDAR_NO_JOIN});
        for (uint32_t a = 0; a < 16; ++a) {
            for (uint32_t b = a; b < 16; ++b) {
                const std::vector<CalendarCompletionGuard> guards{{ids[a / 4], a % 4}, {ids[b / 4], b % 4}};
                EXPECT_EQ(all_guarded_interleavings_finish(ids, guards),
                          calendar_completion_guards_orderable(phase, plan, guards));
            }
        }
    }
}

TEST(CalendarProfileLayout, EachWorkerReservesOnlyTheSelectedTimingRecordAtTheCapacityLimit) {
    constexpr uint64_t max_records = 65536;
    for (uint32_t level = 0; level <= 4; ++level) {
        for (uint64_t blocks : {uint64_t{3}, max_records, max_records + 1}) {
            SCOPED_TRACE(testing::Message() << "level " << level << ", blocks " << blocks);
            PercounterLayout layout{};
            ASSERT_TRUE(plan_layout(blocks, blocks, &layout, SCHEDULER_CLUSTER_CAPACITY, 0, {}, 0, level));
            if (level < 2) {
                EXPECT_EQ(layout.task_records_offset, 0U);
                EXPECT_EQ(layout.task_record_stride, 0U);
                continue;
            }
            const uint64_t count = std::min(blocks, max_records);
            const uint64_t bytes = count * (level == 2 ? 88U : 48U);
            EXPECT_EQ(layout.task_record_capacity, count);
            EXPECT_EQ(layout.task_records_offset % 64, 0U);
            EXPECT_EQ(layout.task_record_stride, (bytes + 63) / 64 * 64);
            EXPECT_EQ(
                layout.event_records_offset - layout.task_records_offset,
                SCHEDULER_WORKER_CAPACITY * layout.task_record_stride
            );
        }
    }
}

TEST(GraphCalendarCache, BucketKeysDistinguishGraphAndSchedulingShape) {
    HostGraphTemplate body{};
    body.tasks = {{1, 1, 1, false, false, false, {11, 0, 0}}, {2, 2, 2, true, true, false, {0, 12, 0}}};
    body.fanin_offsets = {0, 0, 1};
    body.fanin_indices = {0};
    const auto signature = make_graph_calendar_signature(body, 4);
    const auto reference = make_bucket_graph_calendar_key(5, 0, signature);

    EXPECT_EQ(reference, make_bucket_graph_calendar_key(5, 0, make_graph_calendar_signature(body, 4)));
    EXPECT_NE(reference, make_bucket_graph_calendar_key(6, 0, signature));
    EXPECT_NE(reference, make_bucket_graph_calendar_key(5, 1, signature));
    EXPECT_NE(reference, make_bucket_graph_calendar_key(5, 0, make_graph_calendar_signature(body, 3)));

    auto changed = body;
    changed.tasks[1].kernel_ids[1] = 13;
    EXPECT_NE(signature, make_graph_calendar_signature(changed, 4));
    changed = body;
    changed.tasks[1].block_num = 4;
    changed.tasks[1].subtask_total = 4;
    EXPECT_NE(signature, make_graph_calendar_signature(changed, 4));
    changed = body;
    changed.fanin_offsets = {0, 0, 0};
    changed.fanin_indices.clear();
    changed.tasks[0].sink = true;
    EXPECT_NE(signature, make_graph_calendar_signature(changed, 4));
}

TEST(GraphCalendarCache, InterruptedTrainingReleasesItsOwnKeyForRetry) {
    const auto cache = std::make_shared<CalendarCache>();
    const auto plan = std::make_shared<const CalendarPlan>();
    const auto key = make_bucket_graph_calendar_key(5, 0, {4, 1});
    const auto other_shape = make_bucket_graph_calendar_key(5, 0, {4, 2});
    cache->training.emplace(other_shape, plan);
    {
        CalendarTraining interrupted{};
        interrupted.cache = cache;
        interrupted.key = key;
        interrupted.baseline = plan;
        cache->training.emplace(key, plan);
        interrupted.owns_training = true;
    }
    EXPECT_EQ(cache->plans.count(key), 0U);
    EXPECT_EQ(cache->training.count(key), 0U);
    EXPECT_EQ(cache->training.count(other_shape), 1U);
    EXPECT_TRUE(cache->training.emplace(key, plan).second);
}

TEST(CalendarSdma, SharesOneFreshGuardPerChannelGroupAcrossLanes) {
    using namespace pto2::resident;
    constexpr uint32_t cluster_count = 2;
    PercounterLayout layout{};
    ASSERT_TRUE(plan_layout(0, 0, &layout, cluster_count));
    ASSERT_LE(layout.sdma_guards_offset + cluster_count * sizeof(AsyncSdmaSubmissionGuard), layout.upload_size);
    std::vector<uint8_t> storage(layout.total_size + alignof(PercounterControl) - 1, 0xff);
    void *image = storage.data();
    auto storage_size = storage.size();
    ASSERT_NE(std::align(alignof(PercounterControl), layout.total_size, image, storage_size), nullptr);
    ASSERT_TRUE(build_tables({}, layout, image, {}, {}));
    auto *control = region_at<PercounterControl>(image, layout.control_offset);
    control->cluster_count = cluster_count;
    const auto init_lane = [&](uint32_t lane) {
        const uint64_t group = layout.async_groups_offset + lane * sizeof(AsyncGroupData);
        const uint64_t entries =
            layout.async_entries_offset + lane * PERCOUNTER_ASYNC_CAPACITY * sizeof(DeferredCompletionEntry);
        percounter_init_async_record(control, lane, group, entries, control->async_run_epoch, cluster_count);
        return AsyncWriter{static_cast<uint8_t *>(image), layout.total_size, control->async_run_epoch, group, lane};
    };
    const auto v0 = init_lane(2);
    const auto v1 = init_lane(3);
    auto *first = sdma_submission_guard(v0, 0);
    auto *second = sdma_submission_guard(v1, 1);
    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);
    EXPECT_NE(first, second);
    auto *shared = sdma_submission_guard(v1, 0);
    ASSERT_EQ(first, shared);
    EXPECT_EQ(sdma_try_acquire(*first), SdmaGuardResult::ACQUIRED);
    EXPECT_EQ(sdma_try_acquire(*shared), SdmaGuardResult::BUSY);
    EXPECT_EQ(sdma_try_acquire(*second), SdmaGuardResult::ACQUIRED);
    EXPECT_TRUE(sdma_release(*first, false));
    EXPECT_TRUE(sdma_release(*second, true));
    EXPECT_EQ(sdma_try_acquire(*first), SdmaGuardResult::FAILED);
    EXPECT_FALSE(sdma_submission_guard(v0, cluster_count));
    EXPECT_TRUE(build_tables({}, layout, image, {}, {}));
    EXPECT_EQ(sdma_try_acquire(*first), SdmaGuardResult::ACQUIRED);
}

struct CalendarDeferTest : testing::Test {
    static constexpr uint32_t defer_bit = 1U << 24;
    alignas(32) uint32_t done{0};
    alignas(32) uint32_t shell_done{0};
    alignas(32) uint32_t lifecycle{0};
    uint32_t signal{0};
    CalendarTiming sample{100, 110, 0, 0};
    PercounterControl control{};
    PercounterCounter counter{};
    pto2::resident::AsyncGroupData scratch{};
    std::array<DeferredCompletionEntry, 1> entries{};
    std::array<PercounterAsyncCompletion, 2> groups{};
    LaneConfig producer{};
    CalendarExecutionExtra extra{};
    CalendarWait wait{};

    CalendarDeferTest() {
        const uint64_t set = reinterpret_cast<uint64_t>(&done);
        counter.completion_notify_address = set;
        counter.calendar_defer_bit = defer_bit;
        extra.shell_add_cmd = percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&shell_done));
        wait = {set | CALENDAR_WAIT_DEFER, (uint64_t{24} << 24) | 1};
        producer.lifecycle_notify = &lifecycle;
        producer.control = &control;
        producer.counters = &counter;
        producer.task_count = 1;
        producer.async_group = &scratch;
        producer.async_entries = entries.data();
        producer.async_completions = groups.data();
        producer.async_completion_capacity = groups.size();
        entries[0].addr = reinterpret_cast<uint64_t>(&signal);
        entries[0].expected_value = 1;
        entries[0].engine = COMPLETION_ENGINE_SDMA;
        entries[0].completion_type = COMPLETION_TYPE_COUNTER;
    }

    void seal(CalendarTiming &timing) {
        scratch.count = 1;
        bool deferred = false;
        ASSERT_TRUE(percounter_calendar_seal(producer, &extra, true, &timing, 0, false, &deferred));
        ASSERT_TRUE(deferred);
    }
};

TEST(CalendarLifecycle, EarlyAndLateWorkersAcknowledgeOnlyTheirOwnRejectedExitAcrossWrap) {
    PercounterControl control{};
    alignas(32) uint32_t signal = 1;
    const uint32_t previous_exit = AICORE_LIFECYCLE_GENERATION_MASK | AICORE_LIFECYCLE_EXIT_BIT;
    for (uint32_t first_sample : {previous_exit, signal}) {
        control.rejected_exit[1] = signal;
        EXPECT_EQ(
            percounter_wait_for_admission(&control, 1, &control.rejected_exit[1], signal, first_sample),
            PercounterAdmission::Rejected
        );
        EXPECT_EQ(control.rejected_exit[1], 0u);
    }
    // An accepted peer seeing the identical broadcast proceeds to COND retirement.
    EXPECT_EQ(
        percounter_wait_for_admission(&control, 0, &control.rejected_exit[0], signal, previous_exit),
        PercounterAdmission::Retire
    );
    // With only a retained EXIT the worker waits for this launch's START.
    const uint32_t retained = signal;
    signal = 2;
    EXPECT_EQ(
        percounter_wait_for_admission(&control, 1, &control.rejected_exit[1], signal, retained),
        PercounterAdmission::Start
    );
    EXPECT_EQ(control.lane_error, 0u);
}

TEST(CalendarLifecycle, LateWorkerAcknowledgesRejectionWithoutCalendarControl) {
    alignas(32) uint32_t signal = 5;
    uint32_t request = 5;
    EXPECT_EQ(percounter_wait_for_admission(nullptr, 0, &request, signal, signal), PercounterAdmission::Rejected);
    EXPECT_EQ(request, 0u);
}

TEST(CalendarLifecycle, WatchdogStillWaitsForThisLaunchToRejectTheWorker) {
    PercounterControl control{};
    control.scheduler_timeout_cycles = 1;
    alignas(32) uint32_t signal = 3;
    std::thread supervisor([&] {
        while (percounter_gm_read(control.lane_error) == 0)
            std::this_thread::yield();
        percounter_gm_store(control.rejected_exit[0], uint32_t{5});
        __atomic_store_n(&signal, 5u, __ATOMIC_RELEASE);
    });
    EXPECT_EQ(
        percounter_wait_for_admission(&control, 0, &control.rejected_exit[0], signal, 3), PercounterAdmission::Rejected
    );
    supervisor.join();
    EXPECT_EQ(control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT));
    EXPECT_EQ(control.rejected_exit[0], 0u);
}

TEST_F(CalendarDeferTest, DirectWaitOnlyBacksOffWhenItHasNoRegisteredDeferToService) {
    const auto many_credits = (uint64_t{24} << 24) | 24;
    uint64_t cursor = 0;
    uint32_t remaining = 0;
    EXPECT_EQ(
        percounter_calendar_poll_completion(producer, wait.read_cmd, many_credits, &cursor, &remaining),
        CompletionPollState::PENDING
    );
    EXPECT_EQ(remaining, 24U);
    EXPECT_EQ(percounter_calendar_retry_scale(remaining), 3U);

    seal(sample);
    EXPECT_EQ(
        percounter_calendar_poll_completion(producer, wait.read_cmd, many_credits, &cursor, &remaining),
        CompletionPollState::PENDING
    );
    EXPECT_EQ(remaining, 0U);
}

TEST_F(CalendarDeferTest, CounterReadyAtSealDoesNotRegisterADefer) {
    signal = 1;
    scratch.count = 1;
    bool deferred = true;
    ASSERT_TRUE(percounter_calendar_seal(producer, &extra, true, &sample, 0, false, &deferred));
    EXPECT_FALSE(deferred);
    EXPECT_EQ(scratch.count, 0U);
    EXPECT_EQ(lifecycle, 0U);
    EXPECT_EQ(counter.calendar_defer_head, 0U);
    EXPECT_EQ(control.async_registered, 0U);
    EXPECT_EQ(control.async_settled, 0U);
    EXPECT_EQ(sample.defer_register, 0U);
    EXPECT_EQ(sample.defer_completion, 0U);
    EXPECT_EQ(done, 0U);
    EXPECT_EQ(shell_done, 0U);
}

TEST_F(CalendarDeferTest, RegistrationSetsFlagWithoutReleasingTheTaskOrGraph) {
    seal(sample);
    EXPECT_EQ(lifecycle, 0U);
    EXPECT_EQ(done, defer_bit);
    EXPECT_EQ(shell_done, 0U);
    EXPECT_EQ(control.async_registered, 1U);
    EXPECT_NE(sample.defer_register, 0U);
    EXPECT_EQ(sample.defer_completion, 0U);

    LaneConfig successor = producer;
    successor.cluster_lane = 1;
    uint64_t cursor = 0;
    ASSERT_TRUE(percounter_calendar_service_defer(successor, 0, &cursor));
    EXPECT_EQ(done, defer_bit);
    EXPECT_EQ(shell_done, 0U);

    signal = 1;
    ASSERT_TRUE(percounter_calendar_wait_list(successor, &wait, 1));
    EXPECT_EQ(done, defer_bit | 1);
    EXPECT_EQ(shell_done, 1U);
    EXPECT_EQ(control.async_settled, 1U);
    EXPECT_GE(sample.defer_completion, sample.defer_register);
}

TEST_F(CalendarDeferTest, GraphPhaseWaitProtectsReusedPackedOutput) {
    BodyTaskShape shape{1, false, false, 1, 1};
    shape.may_defer = true;
    const int32_t fanin_offsets[]{0, 0};
    HostGraphTemplate body;
    ASSERT_EQ(
        build_graph_template(&shape, 1, fanin_offsets, nullptr, 0, PLATFORM_CORES_PER_BLOCKDIM, &body).status,
        TemplateStatus::OK
    );
    auto first_shell = task(1);
    auto second_shell = task(1);
    first_shell.graph_invocation = 0;
    second_shell.graph_invocation = 1;
    const GraphInvocationInput invocations[]{{0, 0}, {1, 0}};
    const GraphPlanInput graph{&body, 1, invocations, 2};
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases({first_shell, second_shell}, graph, &phases));
    ASSERT_EQ(phases.size(), 2U);
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, 1, {}, plan.get()));
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}, {&phases[1], plan, true}}, graph, 2, 1, &image));
    const auto header = image.load<CalendarRangeHeader>(0);

    struct Tables {
        PercounterControl control{};
        std::array<PercounterCounter, 4> counters{};
        std::array<PercounterGraphInvocation, 2> graphs{};
    } tables;
    tables.graphs[0].shell_task_id = 0;
    tables.graphs[1].shell_task_id = 1;
    tables.graphs[0].calendar_ready = tables.graphs[1].calendar_ready = 1;
    PercounterLayout layout{};
    layout.control_offset = offsetof(Tables, control);
    layout.counters_offset = offsetof(Tables, counters);
    layout.graph_invocations_offset = offsetof(Tables, graphs);
    layout.graph_invocation_count = tables.graphs.size();
    layout.task_count = tables.counters.size();
    struct alignas(32) Notification {
        uint32_t value{0};
    };
    std::vector<Notification> words(header.notify_slots_count);
    std::vector<uint64_t> notifications;
    for (auto &word : words)
        notifications.push_back(reinterpret_cast<uint64_t>(&word.value));
    ASSERT_TRUE(bind_range_calendar(image, reinterpret_cast<uint64_t>(&tables), layout, &tables, notifications));

    constexpr uint32_t first_sink = 2;
    constexpr uint32_t second_sink = 3;
    const auto dispatch_offset = [&](uint32_t id) {
        return image.load<CalendarDispatchPatch>(header.patch_offset + id * sizeof(CalendarDispatchPatch))
            .dispatch_offsets[0];
    };
    const uint32_t first_offset = dispatch_offset(first_sink);
    const auto first_dispatch = image.load<CalendarDispatch>(first_offset);
    ASSERT_NE(first_dispatch.extra_offset, 0U);
    EXPECT_EQ(first_dispatch.profile_task_id, first_sink);
    const auto first_extra = image.load<CalendarExecutionExtra>(first_offset + first_dispatch.extra_offset);
    ASSERT_EQ(header.range_count, 2U);
    const auto next_range = image.load<CalendarRange>(header.range_offset + sizeof(CalendarRange));
    ASSERT_EQ(next_range.graph_shell_id, 1U);
    ASSERT_EQ(next_range.entry_wait_count, 2U);
    const auto handoff = image.load<CalendarWait>(next_range.entry_wait_offset);

    int64_t packed_output = 17;
    DispatchPayload args{};
    args.args[0] = reinterpret_cast<int64_t>(&packed_output);
    const PercounterKernelFunc overwrite = [](int64_t *args) {
        *reinterpret_cast<int64_t *>(args[0]) = 23;
    };
    const uint32_t second_offset = dispatch_offset(second_sink);
    auto second_dispatch = image.load<CalendarDispatch>(second_offset);
    EXPECT_EQ(second_dispatch.profile_task_id, second_sink);
    second_dispatch.kernel_entry = reinterpret_cast<uint64_t>(overwrite);
    second_dispatch.args_address = reinterpret_cast<uint64_t>(&args);
    image.store(second_offset, second_dispatch);

    producer.control = &tables.control;
    producer.counters = tables.counters.data();
    producer.task_count = tables.counters.size();
    scratch.count = 1;
    bool deferred = false;
    ASSERT_TRUE(percounter_calendar_seal(
        producer, &first_extra, true, &sample, percounter_order_entry(first_sink, 0, 1), false, &deferred
    ));
    ASSERT_TRUE(deferred);
    uint64_t cursor = 0;
    ASSERT_TRUE(percounter_calendar_service_defer(producer, first_sink, &cursor));
    EXPECT_EQ(
        percounter_calendar_poll_completion(producer, handoff.read_cmd, handoff.target, &cursor),
        CompletionPollState::PENDING
    );
    EXPECT_EQ(tables.control.async_settled, 0U);

    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);
    const size_t bytes = image.bytes.size();
    std::vector<uint8_t> storage(bytes + alignof(CalendarDispatch) - 1);
    void *calendar = storage.data();
    size_t capacity = storage.size();
    ASSERT_NE(std::align(alignof(CalendarDispatch), bytes, calendar, capacity), nullptr);
    std::memcpy(calendar, image.bytes.data(), bytes);
    const auto execute_next = [&] {
        return execute_profiled_range(producer, static_cast<const uint8_t *>(calendar), bytes, next_range, 0, 1);
    };

    // Interrupt the simulated wait while the first Graph still owns the output.
    lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    EXPECT_FALSE(execute_next());
    EXPECT_EQ(packed_output, 17);
    lifecycle = 0;

    // The external signal releases the only remaining sink in the first Graph.
    signal = 1;
    ASSERT_TRUE(percounter_calendar_service_defer(producer, first_sink, &cursor));
    ASSERT_EQ(tables.control.async_settled, 1U);
    ASSERT_TRUE(execute_next()) << tables.control.lane_error;
    EXPECT_EQ(packed_output, 23);
}

TEST_F(CalendarDeferTest, TwoSuccessorsSettleEveryDeferredGroupOnce) {
    CalendarTiming second_sample{100, 110, 0, 0};
    seal(sample);
    seal(second_sample);
    wait.target = (uint64_t{24} << 24) | 2;
    signal = 1;
    auto consume = [&](uint32_t lane) {
        LaneConfig successor = producer;
        successor.cluster_lane = lane;
        EXPECT_TRUE(percounter_calendar_wait_list(successor, &wait, 1));
    };
    std::thread first(consume, 1);
    std::thread second(consume, 2);
    first.join();
    second.join();
    EXPECT_EQ(done, defer_bit | 2);
    EXPECT_EQ(shell_done, 2U);
    EXPECT_EQ(control.async_registered, 2U);
    EXPECT_EQ(control.async_settled, 2U);
    ASSERT_GT(sample.defer_register, 0U);
    ASSERT_GT(second_sample.defer_register, 0U);
    EXPECT_GE(sample.defer_completion, sample.defer_register);
    EXPECT_GE(second_sample.defer_completion, second_sample.defer_register);
}

TEST(CalendarCompletionGuards, ContractBindsExceptionsToOneCallable) {
    std::vector<bool> mask;
    std::istringstream good("abcdef 1 3");
    ASSERT_TRUE(read_calendar_claim_contract(good, 0xabcdef, 4, mask));
    EXPECT_EQ(mask, (std::vector<bool>{false, true, false, true}));
    for (const auto *invalid : {"", "abcdee", "abcdef 4", "abcdef -1", "abcdef 0 0", "abcdef 0 x"}) {
        std::istringstream stream(invalid);
        EXPECT_FALSE(read_calendar_claim_contract(stream, 0xabcdef, 4, mask));
    }
}

TEST(CalendarCompletionGuards, DynamicSuccessorAddsAReadableCounterAlongsideThePhysicalBarrier) {
    constexpr uint32_t clusters = 2;
    CalendarPhase phase;
    phase.tasks = {task(1, clusters, true), task(1, clusters), task(1, clusters)};
    phase.tasks[0].barrier_resources_available = true;
    phase.task_ids = {0, 1, 2};
    phase.fanins = {{}, {0}, {0}};
    calendar_phase_detail::bind_fanins(phase);
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, plan.get()));
    RangeCalendarImage original, dynamic;
    const std::vector<bool> movable{false, true, false};
    ASSERT_TRUE(build_range_calendar({{&phase, plan, false}}, {}, 3, clusters, &original));
    ASSERT_TRUE(build_range_calendar({{&phase, plan, false, &movable}}, {}, 3, clusters, &dynamic));
    ASSERT_GT(original.barrier_count, 0U);
    EXPECT_EQ(original.completion.tasks[0].slot, UINT32_MAX);
    EXPECT_EQ(dynamic.barrier_count, original.barrier_count);
    EXPECT_NE(dynamic.completion.tasks[0].slot, UINT32_MAX);
    EXPECT_EQ(dynamic.completion.tasks[0].target, clusters);
    ASSERT_EQ(dynamic.claims.size(), clusters);
    for (const auto &claim : dynamic.claims) {
        EXPECT_EQ(claim.task, 1U);
        EXPECT_EQ(dynamic.load<CalendarBlockClaim>(claim.offset).wait_count, 1U);
    }
}

TEST(CalendarCompletionGuards, PackedPoolsShareEachBlockAcrossAllSameRoleWorkers) {
    CalendarPhase phase;
    phase.tasks = {task(1, 2), task(2, 3), task(7, 2, true), task(2)};
    phase.task_ids = {0, 1, 2, 3};
    phase.fanins = {{}, {}, {0, 1}, {}};
    calendar_phase_detail::bind_fanins(phase);
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phase.tasks, 2, {}, plan.get()));
    std::vector<bool> movable{true, true, true, false};
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phase, plan, false, &movable}}, {}, 4, 2, &image));
    const auto header = image.load<CalendarRangeHeader>(0);
    std::array<std::vector<uint32_t>, 2> home, remote;
    std::array<uint32_t, 2> pool_offsets{};
    for (uint32_t worker = 0; worker < 6; ++worker) {
        const auto role = worker < 2 ? 0U : 1U;
        const auto first = image.load<uint32_t>(header.worker_index_offset + worker * sizeof(uint32_t));
        const auto range = image.load<CalendarRange>(header.range_offset + first * sizeof(CalendarRange));
        ASSERT_NE(range.helper_range_offset, 0U);
        if (pool_offsets[role]) EXPECT_EQ(pool_offsets[role], range.helper_range_offset);
        pool_offsets[role] = range.helper_range_offset;
        for (uint32_t i = 0; i < range.row_count; ++i) {
            const auto offset = image.load<uint32_t>(range.claim_offsets_offset + i * sizeof(uint32_t));
            if (offset) home[role].push_back(offset);
        }
    }
    for (uint32_t role = 0; role < 2; ++role) {
        const auto pool = image.load<CalendarRange>(pool_offsets[role]);
        EXPECT_EQ(pool.row_count, role == 0 ? 2U : 3U);
        for (uint32_t i = 0; i < pool.row_count; ++i) {
            const auto cell = image.load<uint32_t>(pool.claim_offsets_offset + i * sizeof(uint32_t));
            ASSERT_NE(cell, 0U);
            EXPECT_EQ(image.load<CalendarBlockClaim>(cell).state, 0U);
            remote[role].push_back(cell);
        }
        EXPECT_EQ(home[role], remote[role]);
        EXPECT_EQ(std::adjacent_find(remote[role].begin(), remote[role].end()), remote[role].end());
    }
}

TEST(CalendarCompletionGuards, IdleWorkersRunDifferentTasksAndPublishDoneBeforeHomeRows) {
    CalendarPhase phase;
    phase.tasks = {task(1), task(1), task(2), task(2)};
    phase.task_ids = {0, 1, 2, 3};
    phase.fanins.resize(4);
    calendar_phase_detail::bind_fanins(phase);
    auto plan = std::make_shared<CalendarPlan>();
    constexpr uint32_t clusters = 3;
    ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, plan.get()));
    const std::vector<bool> certified(4, true);
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phase, plan, false, &certified}}, {}, 4, clusters, &image));
    struct alignas(64) Tables {
        PercounterControl control{};
        PercounterCounter counters[4]{};
    } tables;
    DispatchPayload arguments[4]{};
    for (size_t i = 0; i < 4; ++i) {
        auto &counter = tables.counters[i];
        counter.arguments_address = reinterpret_cast<uint64_t>(&arguments[i]);
        counter.function_addresses[i < 2 ? 0 : 1] =
            reinterpret_cast<uint64_t>(+[](int64_t *args) { ++args[0]; });
    }
    const auto header = image.load<CalendarRangeHeader>(0);
    struct alignas(32) Notification { uint32_t value{}; };
    std::vector<Notification> words(header.notify_slots_count);
    std::vector<uint64_t> addresses;
    for (auto &word : words) addresses.push_back(reinterpret_cast<uint64_t>(&word.value));
    PercounterLayout layout{};
    layout.control_offset = offsetof(Tables, control);
    layout.counters_offset = offsetof(Tables, counters);
    layout.task_count = 4;
    ASSERT_TRUE(bind_range_calendar(image, reinterpret_cast<uint64_t>(&tables), layout, &tables, addresses));
    struct alignas(64) Line { std::byte data[64]; };
    const size_t bytes = sizeof(Tables) + image.bytes.size();
    std::vector<Line> backing((bytes + 63) / 64);
    auto *base = reinterpret_cast<uint8_t *>(backing.data());
    auto *storage = new (base) Tables(tables);
    std::memcpy(base + sizeof(Tables), image.bytes.data(), image.bytes.size());
    alignas(32) uint32_t lifecycle{};
    std::array<PercounterSsbufRegion, clusters> regions{};
    std::array<std::thread, clusters * 3> threads;
    const auto run = [&](uint32_t worker) {
        LaneConfig cfg{};
        cfg.cluster_count = clusters;
        cfg.aiv_per_cluster = 2;
        cfg.cluster_lane = calendar_detail::worker_lane(clusters, worker);
        cfg.cluster_index = calendar_detail::worker_cluster(clusters, worker);
        cfg.bind_ssbuf(&regions[cfg.cluster_index]);
        cfg.control = &storage->control;
        cfg.counters = storage->counters;
        cfg.lifecycle_notify = &lifecycle;
        cfg.task_count = 4;
        percounter_calendar_loop(cfg, sizeof(Tables), bytes);
    };
    std::array<bool, 2> helped{};
    for (uint32_t w = 0; w < threads.size(); ++w) {
        if (plan->indices[w] == plan->indices[w + 1] && !helped[w < clusters ? 0 : 1]) {
            run(w);
            helped[w < clusters ? 0 : 1] = true;
        }
    }
    ASSERT_TRUE(helped[0] && helped[1]);
    for (const auto &payload : arguments) ASSERT_EQ(payload.args[0], 1);
    for (const auto &c : storage->counters)
        ASSERT_EQ(*reinterpret_cast<uint32_t *>(c.completion_notify_address), c.completion_notify_target);
    for (uint32_t w = 0; w < threads.size(); ++w) threads[w] = std::thread(run, w);
    for (auto &thread : threads) thread.join();
    EXPECT_EQ(storage->control.lane_error, 0U);
    for (const auto &payload : arguments) EXPECT_EQ(payload.args[0], 1);
    for (const auto &c : storage->counters)
        EXPECT_EQ(*reinterpret_cast<uint32_t *>(c.completion_notify_address), c.completion_notify_target);
}

TEST_F(CalendarDeferTest, ClaimedBlockRetiresAtItsOriginalCalendarRow) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow row, helper_row;
        CalendarDispatch dispatch;
        CalendarExecutionExtra extra;
        CalendarBlockClaim claim;
        CalendarWait prerequisite;
        uint32_t claim_offset;
    } program{};
    DispatchPayload arguments{};
    program.dispatch.kernel_entry = reinterpret_cast<uint64_t>(+[](int64_t *args) { ++args[0]; });
    program.dispatch.args_address = reinterpret_cast<uint64_t>(&arguments);
    program.dispatch.extra_offset = offsetof(Program, extra) - offsetof(Program, dispatch);
    program.dispatch.done_add_cmd = percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&done));
    program.row.block_count = 1;
    program.row.flags = 1;  // ordinary vector kernel
    program.helper_row = program.row;
    program.row.flags |= CALENDAR_EXEC_COMPLETION_BARRIER;
    program.row.dispatch_and_barriers = 2U << CALENDAR_BARRIER_EXIT_SHIFT;  // Vector completion barrier.
    program.claim_offset = offsetof(Program, claim);
    program.claim.waits_offset = offsetof(Program, prerequisite);
    program.claim.wait_count = 1;
    program.prerequisite = {reinterpret_cast<uint64_t>(&shell_done) | CALENDAR_WAIT_NOTIFY, 1};
    CalendarRange range{};
    range.rows_offset = offsetof(Program, row);
    range.binding_offset = offsetof(Program, dispatch);
    range.row_count = 1;
    range.claim_offsets_offset = offsetof(Program, claim_offset);
    auto *image = reinterpret_cast<const uint8_t *>(&program);
    PercounterSsbufRegion local{}, remote{};
    producer.cluster_lane = 1;
    producer.bind_ssbuf(&local);
    LaneConfig helper = producer;
    helper.cluster_lane = 2;
    helper.bind_ssbuf(&remote);
    auto help_range = range;
    help_range.rows_offset = offsetof(Program, helper_row);
    const auto help = [&] { return percounter_calendar_help_range(helper, image, sizeof(program), help_range); };
    ASSERT_TRUE(help());
    EXPECT_EQ(arguments.args[0], 0);
    shell_done = 1;
    ASSERT_TRUE(help());
    ASSERT_TRUE(help());
    EXPECT_EQ(arguments.args[0], 1);
    EXPECT_EQ(done, 1u);
    EXPECT_EQ(counter.calendar_barrier_sim_arrived, 0U);
    ASSERT_TRUE((percounter_calendar_execute_range<false, false, true, true>(
        producer, image, sizeof(program), range, 0, 0
    )));
    EXPECT_EQ(done, 1u);
    EXPECT_EQ(counter.calendar_barrier_sim_arrived, 1U);
    EXPECT_EQ(arguments.args[0], 1);
    // Independent launch state; the original lane can also win.
    program.claim.state = 0;
    counter.calendar_barrier_sim_arrived = 0;
    ASSERT_TRUE((percounter_calendar_execute_range<false, false, true, true>(
        producer, image, sizeof(program), range, 0, 0
    )));
    ASSERT_TRUE(help());
    EXPECT_EQ(done, 2u);
    EXPECT_EQ(arguments.args[0], 2);
    struct Gate {
        std::atomic<bool> entered{false}, release{false};
        std::atomic<uint32_t> calls{0};
    } gate;
    arguments.args[1] = reinterpret_cast<uint64_t>(&gate);
    program.dispatch.kernel_entry = reinterpret_cast<uint64_t>(+[](int64_t *args) {
        auto &g = *reinterpret_cast<Gate *>(args[1]);
        ++g.calls;
        g.entered = true;
        while (!g.release.load()) std::this_thread::yield();
        ++args[0];
    });
    program.claim.state = 0;
    counter.calendar_barrier_sim_arrived = 0;
    std::thread winner([&] { EXPECT_TRUE(help()); });
    while (!gate.entered.load()) std::this_thread::yield();
    std::atomic<bool> home_started{false};
    std::thread home([&] {
        home_started = true;
        EXPECT_TRUE((percounter_calendar_execute_range<false, false, true, true>(
            producer, image, sizeof(program), range, 0, 0
        )));
    });
    while (!home_started.load()) std::this_thread::yield();
    EXPECT_EQ(__atomic_load_n(&done, __ATOMIC_ACQUIRE), 2U);
    gate.release = true;
    winner.join();
    home.join();
    EXPECT_EQ(counter.calendar_barrier_sim_arrived, 1U);
    EXPECT_EQ(done, 3U);
    EXPECT_EQ(arguments.args[0], 3);
    EXPECT_EQ(gate.calls.load(), 1U);
}

TEST_F(CalendarDeferTest, PacedWaitSeparatesExitCancellationFromInvalidMetadata) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow row;
        CalendarDispatch dispatch;
        CalendarWait waits[2];
        CalendarExecutionExtra extra;
    } program{};
    DispatchPayload arguments{};
    const PercounterKernelFunc kernel = [](int64_t *args) {
        ++args[0];
    };
    program.dispatch.kernel_entry = reinterpret_cast<uint64_t>(kernel);
    program.dispatch.args_address = reinterpret_cast<uint64_t>(&arguments);
    program.row.block_count = 1;
    program.row.flags = CALENDAR_EXEC_PACED_WAIT;
    program.row.wait_count = 2;
    program.dispatch.extra_offset = offsetof(Program, extra) - offsetof(Program, dispatch);
    program.dispatch.waits_offset = offsetof(Program, waits) - offsetof(Program, dispatch);
    program.waits[0] = wait;
    program.waits[1] = {reinterpret_cast<uint64_t>(&shell_done) | CALENDAR_WAIT_NOTIFY, 1};
    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);
    CalendarRange range{};
    range.rows_offset = offsetof(Program, row);
    range.row_count = 1;
    range.binding_offset = offsetof(Program, dispatch);
    const auto run = [&] {
        return execute_profiled_range(
            producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range, 0, 0
        );
    };

    lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    EXPECT_FALSE(run());
    EXPECT_EQ(control.lane_error, 0U);

    EXPECT_EQ(arguments.args[0], 0U);
    done = 1;
    EXPECT_FALSE(run());
    EXPECT_EQ(arguments.args[0], 0U);
    EXPECT_EQ(control.lane_error, 0U);

    lifecycle = 0;
    shell_done = 1;
    ASSERT_TRUE(run());
    EXPECT_EQ(arguments.args[0], 1U);
    EXPECT_EQ(control.lane_error, 0U);

    program.row.wait_count = 3;
    EXPECT_FALSE(run());
    EXPECT_EQ(arguments.args[0], 1U);
    EXPECT_EQ(control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_ARGUMENTS));
    EXPECT_EQ(control.lane_error_task, program.extra.task_id + 1U);
}

TEST_F(CalendarDeferTest, WaitAcceptsAnInputThatBecomesReadyBeforeTheNextExitPoll) {
    bool waiting = false;
    control.lane_error = static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT);
    EXPECT_TRUE(percounter_calendar_wait(producer, [&] {
        if (!waiting) {
            waiting = true;
            return false;
        }
        lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
        return true;
    }));
    EXPECT_EQ(control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT));
}

TEST_F(CalendarDeferTest, RunWideExitAbandonsDeferredCompletionWithoutPublishingCredits) {
    seal(sample);
    const auto address = reinterpret_cast<uint64_t>(&done);
    uint64_t cursor = 0;
    ASSERT_EQ(
        percounter_calendar_poll_completion(producer, address | CALENDAR_WAIT_DEFER, wait.target, &cursor),
        CompletionPollState::PENDING
    );
    const uint64_t owner = percounter_gm_read(groups[0].calendar_defer_owner);
    ASSERT_NE(owner, 0U);
    LaneConfig peer = producer;
    peer.cluster_lane = 1;

    lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    EXPECT_FALSE(percounter_calendar_wait_list(producer, &wait, 1));
    EXPECT_FALSE(percounter_calendar_wait_list(peer, &wait, 1));
    EXPECT_EQ(percounter_gm_read(groups[0].calendar_defer_owner), owner);
    EXPECT_EQ(control.async_settled, 0U);
    EXPECT_EQ(done, defer_bit);
    EXPECT_EQ(shell_done, 0U);
}

TEST_F(CalendarDeferTest, RejectsInvalidCallableBeforeCheckingItsInputWait) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow row;
        CalendarDispatch dispatch;
        CalendarExecutionExtra extra;
        CalendarWait wait;
    } program{};
    program.row.block_count = 1;
    program.row.wait_count = 1;
    program.dispatch.done_add_cmd = percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&done));
    program.dispatch.extra_offset = offsetof(Program, extra) - offsetof(Program, dispatch);
    program.dispatch.waits_offset = offsetof(Program, wait) - offsetof(Program, dispatch);
    program.wait.read_cmd = CALENDAR_WAIT_FUSED_FANIN;
    program.extra.task_id = 7;
    CalendarRange range{};
    range.rows_offset = offsetof(Program, row);
    range.row_count = 1;
    range.binding_offset = offsetof(Program, dispatch);
    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);

    EXPECT_FALSE(
        execute_profiled_range(producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range, 0, 0)
    );
    EXPECT_EQ(control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_CALLABLE));
    EXPECT_EQ(control.lane_error_task, 8U);
    EXPECT_EQ(done, 0U);
}

TEST_F(CalendarDeferTest, ReadyRowsCompleteWithoutSamplingExit) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow rows[65];
        CalendarDispatch dispatch;
        CalendarExecutionExtra extra;
    } program{};
    DispatchPayload arguments{};
    const PercounterKernelFunc kernel = [](int64_t *) {};
    for (auto &row : program.rows)
        row.block_count = 1;
    program.dispatch.kernel_entry = reinterpret_cast<uint64_t>(kernel);
    program.dispatch.args_address = reinterpret_cast<uint64_t>(&arguments);
    program.dispatch.done_add_cmd = percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&done));
    program.dispatch.extra_offset = offsetof(Program, extra) - offsetof(Program, dispatch);
    program.extra.shell_task_id = -1;
    CalendarRange range{};
    range.rows_offset = offsetof(Program, rows);
    range.row_count = std::size(program.rows);
    range.binding_offset = offsetof(Program, dispatch);
    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);
    control.lane_error = static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT);
    lifecycle = AICORE_LIFECYCLE_EXIT_BIT;

    EXPECT_TRUE(
        execute_profiled_range(producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range, 0, 0)
    );
    EXPECT_EQ(done, std::size(program.rows));
    EXPECT_EQ(control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT));

    done = 0;
    producer.work_window = {};
    bool observed_intermediate_end = false;
    uint64_t last_kernel_cycle = 0;
    arguments.args[0] = reinterpret_cast<int64_t>(&producer.work_window);
    arguments.args[1] = reinterpret_cast<int64_t>(&observed_intermediate_end);
    arguments.args[2] = reinterpret_cast<int64_t>(&last_kernel_cycle);
    const PercounterKernelFunc observe_window = [](int64_t *args) {
        const auto &window = *reinterpret_cast<const AicoreWorkWindow *>(args[0]);
        auto &observed = *reinterpret_cast<bool *>(args[1]);
        observed = observed || window.end_cycle != 0;
        *reinterpret_cast<uint64_t *>(args[2]) = get_sys_cnt_aicore();
    };
    program.dispatch.kernel_entry = reinterpret_cast<uint64_t>(observe_window);
    range.flags = CALENDAR_RANGE_PLAIN_CALLS;
    constexpr auto execute_plain_range = percounter_calendar_execute_range<false, false, true>;
    ASSERT_TRUE(
        execute_plain_range(producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range, 0, 0)
    );
    EXPECT_EQ(done, std::size(program.rows));
    EXPECT_FALSE(observed_intermediate_end);
    EXPECT_GT(producer.work_window.start_cycle, 0U);
    EXPECT_LE(producer.work_window.start_cycle, last_kernel_cycle);
    EXPECT_GE(producer.work_window.end_cycle, last_kernel_cycle);
    EXPECT_EQ(control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT));
}

TEST_F(CalendarDeferTest, ExitDuringOrdinaryKernelAllowsReadyRowsToPublishTiming) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow rows[2];
        CalendarDispatch dispatch;
        CalendarExecutionExtra extra;
    } program{};
    DispatchPayload arguments{};
    arguments.args[0] = reinterpret_cast<int64_t>(&lifecycle);
    const PercounterKernelFunc kernel = [](int64_t *args) {
        *reinterpret_cast<uint32_t *>(args[0]) = AICORE_LIFECYCLE_EXIT_BIT;
    };
    program.rows[0].block_count = 1;
    program.rows[1] = program.rows[0];
    program.dispatch.kernel_entry = reinterpret_cast<uint64_t>(kernel);
    program.dispatch.args_address = reinterpret_cast<uint64_t>(&arguments);
    program.dispatch.done_add_cmd = percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&done));
    program.dispatch.extra_offset = offsetof(Program, extra) - offsetof(Program, dispatch);
    program.extra.shell_task_id = -1;
    CalendarRange range{};
    range.rows_offset = offsetof(Program, rows);
    range.row_count = std::size(program.rows);
    range.binding_offset = offsetof(Program, dispatch);
    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);
    PercounterProfileBuffer profile{};
    std::array<PercounterTaskTiming, 2> records{};
    profile.task_capacity = records.size();
    uint32_t count = 0;
    producer.profile_buffer = &profile;
    producer.task_capacity = profile.task_capacity;
    producer.profile_task_count = &count;
    producer.task_records = records.data();

    EXPECT_TRUE(
        execute_profiled_range(producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range, 0, 0)
    );
    EXPECT_EQ(lifecycle, AICORE_LIFECYCLE_EXIT_BIT);
    EXPECT_EQ(control.lane_error, 0U);
    EXPECT_EQ(done, 2U);
    ASSERT_EQ(count, 2U);
    EXPECT_EQ(records.front().start, producer.work_window.start_cycle);
    EXPECT_EQ(records.back().finish, producer.work_window.end_cycle);
    EXPECT_GT(records.back().finish, records.front().start);
}

TEST_F(CalendarDeferTest, ExitDuringPmuCollectionAllowsTaskAndShellCredits) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow row;
        CalendarDispatch dispatch;
        CalendarExecutionExtra extra;
        CalendarPmuCell pmu;
    } program{};
    // The first PMU counter injects EXIT into the simulated lifecycle word during collection.
    std::array<uint32_t, REG_MMIO_PMU_CNT_TOTAL1_OFFSET / sizeof(uint32_t) + 1> pmu_regs{};
    pmu_regs[REG_MMIO_PMU_CNT0_OFFSET / sizeof(uint32_t)] = AICORE_LIFECYCLE_EXIT_BIT;
    producer.pmu_reg_base = reinterpret_cast<uint64_t>(pmu_regs.data());
    producer.lifecycle_notify = &program.pmu.counters[0];
    DispatchPayload arguments{};
    const PercounterKernelFunc kernel = [](int64_t *) {};
    program.row.block_count = 1;
    program.row.flags = CALENDAR_EXEC_SINK;
    program.dispatch.kernel_entry = reinterpret_cast<uint64_t>(kernel);
    program.dispatch.args_address = reinterpret_cast<uint64_t>(&arguments);
    program.dispatch.done_add_cmd = percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&done));
    program.dispatch.extra_offset = offsetof(Program, extra) - offsetof(Program, dispatch);
    program.extra.shell_add_cmd = extra.shell_add_cmd;
    CalendarRange range{};
    range.rows_offset = offsetof(Program, row);
    range.row_count = 1;
    range.binding_offset = offsetof(Program, dispatch);
    range.pmu_offset = offsetof(Program, pmu);
    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);
    EXPECT_TRUE(
        execute_profiled_range(producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range, 0, 0)
    );
    EXPECT_EQ(program.pmu.publication, CalendarPmuPublication::Executed);
    EXPECT_EQ(*producer.lifecycle_notify, AICORE_LIFECYCLE_EXIT_BIT);
    EXPECT_EQ(control.lane_error, 0U);
    EXPECT_EQ(done, 1U);
    EXPECT_EQ(shell_done, 1U);
}

TEST_F(CalendarDeferTest, PacedWaitRequiresItsBoundCompletion) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow row;
        CalendarDispatch dispatch;
        CalendarWait wait;
        CalendarExecutionExtra extra;
    } program{};
    program.row = {0, 0, 0, 1, 1, CALENDAR_EXEC_PACED_WAIT};
    DispatchPayload arguments{};
    const PercounterKernelFunc kernel = [](int64_t *args) {
        ++args[0];
    };
    program.dispatch = {
        reinterpret_cast<uint64_t>(kernel), reinterpret_cast<uint64_t>(&arguments), 0,
        offsetof(Program, wait) - offsetof(Program, dispatch), offsetof(Program, extra) - offsetof(Program, dispatch)
    };
    program.wait = {reinterpret_cast<uint64_t>(&done) | CALENDAR_WAIT_DEFER, (uint64_t{25} << 24) | 3};
    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);
    CalendarRange range{};
    range.rows_offset = offsetof(Program, row);
    range.row_count = 1;
    range.binding_offset = offsetof(Program, dispatch);
    const auto run = [&] {
        return execute_profiled_range(
            producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range, 0, 0
        );
    };

    done = defer_bit | 2;
    lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    EXPECT_FALSE(run());
    EXPECT_EQ(arguments.args[0], 0);
    EXPECT_EQ(control.lane_error, 0U);

    done = defer_bit | 3;
    EXPECT_TRUE(run());
    EXPECT_EQ(arguments.args[0], 1);
    EXPECT_EQ(control.lane_error, 0U);

    program.row.wait_count = 3;
    EXPECT_FALSE(run());
    EXPECT_EQ(arguments.args[0], 1);
    EXPECT_EQ(control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_ARGUMENTS));
}

TEST_F(CalendarDeferTest, WaveWaitRetainsSettlementForAnOutstandingCondition) {
    scratch.count = 1;
    bool deferred = false;
    ASSERT_TRUE(percounter_calendar_seal(producer, &extra, true, &sample, 0, true, &deferred));
    ASSERT_TRUE(deferred);
    counter.calendar_barrier_sim_arrived = 1;
    const CalendarWait wave_wait{CALENDAR_WAIT_GM_TARGET, 1};
    lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    bool pending = false;
    EXPECT_FALSE(percounter_calendar_wait_wave_defer(producer, &wave_wait, pending));
    EXPECT_TRUE(pending);
    EXPECT_EQ(counter.calendar_barrier_defer_pending, 1U);
    EXPECT_EQ(control.async_settled, 0U);

    lifecycle = 0;
    signal = 1;
    ASSERT_TRUE(percounter_calendar_wait_wave_defer(producer, &wave_wait, pending));
    EXPECT_EQ(counter.calendar_barrier_defer_pending, 0U);
    EXPECT_EQ(control.async_settled, 1U);
}

TEST_F(CalendarDeferTest, PacedWaitSettlesDeferredCompletion) {
    seal(sample);
    lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    EXPECT_FALSE((percounter_wait_paced_inputs<1>(producer, &wait, 0)));
    EXPECT_EQ(done, defer_bit);
    EXPECT_EQ(control.lane_error, 0U);

    lifecycle = 0;
    signal = 1;
    ASSERT_TRUE((percounter_wait_paced_inputs<1>(producer, &wait, 0)));
    EXPECT_EQ(done, defer_bit | 1U);
    EXPECT_EQ(control.async_settled, 1U);
}

TEST_F(CalendarDeferTest, SharesADeferredCompletionOnlyAfterTheOwnerHasObservedIt) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow rows[2];
        CalendarDispatch binding;
        CalendarWait wait;
        CalendarExecutionExtra extra;
    } program{};

    constexpr uint32_t phase_base = 8;
    constexpr uint32_t owner_ordinal = 1;
    constexpr uint32_t token = phase_base + owner_ordinal;
    program.rows[0] = {0, owner_ordinal, 0, 2, 1, 1 | CALENDAR_EXEC_INPUT_OWNER};
    program.rows[1] = {0, owner_ordinal, 1, 2, 0, 1 | CALENDAR_EXEC_INPUT_FOLLOWER};
    program.wait = wait;
    DispatchPayload arguments{};
    const PercounterKernelFunc kernel = [](int64_t *args) {
        __atomic_fetch_add(args, INT64_C(1), __ATOMIC_RELAXED);
    };
    program.binding = {
        reinterpret_cast<uint64_t>(kernel), reinterpret_cast<uint64_t>(&arguments), 0,
        offsetof(Program, wait) - offsetof(Program, binding), offsetof(Program, extra) - offsetof(Program, binding)
    };

    seal(sample);
    PercounterSsbufRegion cluster{};
    // A previous phase's publication cannot admit the follower.
    percounter_ssbuf_store_field(&cluster.mix.release[1], token - 1);
    LaneConfig owner = producer;
    owner.cluster_lane = 1;
    owner.bind_ssbuf(&cluster);
    LaneConfig follower = owner;
    follower.cluster_lane = 2;
    follower.bind_ssbuf(&cluster);
    const auto run = [&](const LaneConfig &lane, uint32_t row) {
        CalendarRange range{};
        range.rows_offset = offsetof(Program, rows) + row * sizeof(CalendarExecutionRow);
        range.row_count = 1;
        range.binding_offset = offsetof(Program, binding);
        range.sequence_base = phase_base;
        return execute_profiled_range(lane, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range, 0, 0);
    };
    // Only the owner may service the defer. It must be able to reach the
    // kernel even though the follower has not entered this phase.
    bool owner_ok = false;
    std::thread first([&] {
        owner_ok = run(owner, 0);
    });
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (percounter_gm_read(groups[0].calendar_defer_owner) == 0 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    EXPECT_EQ(percounter_gm_read(groups[0].calendar_defer_owner), 2U);
    EXPECT_EQ(percounter_ssbuf_load_field(&cluster.mix.release[1]), token - 1);
    EXPECT_EQ(percounter_gm_read(done), defer_bit);
    percounter_gm_store(signal, uint32_t{1});
    deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (percounter_ssbuf_load_field(&cluster.mix.release[1]) != token && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    if (percounter_ssbuf_load_field(&cluster.mix.release[1]) != token)
        percounter_gm_store(lifecycle, AICORE_LIFECYCLE_EXIT_BIT);
    first.join();
    EXPECT_TRUE(owner_ok);
    EXPECT_EQ(done, defer_bit | 1);
    EXPECT_EQ(control.async_settled, 1U);
    EXPECT_EQ(percounter_ssbuf_load_field(&cluster.mix.release[1]), token);
    EXPECT_EQ(arguments.args[0], 1U);

    ASSERT_TRUE(run(follower, 1));
    EXPECT_EQ(arguments.args[0], 2U);
    EXPECT_EQ(control.async_settled, 1U);
    EXPECT_EQ(percounter_ssbuf_load_field(&cluster.mix.release[2]), 0U);
}

TEST_F(CalendarDeferTest, FollowerCanProceedWhenDoneWasPublishedButTheOwnerIsDelayed) {
    done = 1;
    const CalendarWait direct{reinterpret_cast<uint64_t>(&done) | CALENDAR_WAIT_NOTIFY, 1};
    PercounterSsbufRegion cluster{};
    LaneConfig follower = producer;
    follower.cluster_lane = 2;
    follower.bind_ssbuf(&cluster);
    EXPECT_TRUE(percounter_calendar_wait_cluster_input(follower, direct, 1, 0));
    EXPECT_EQ(percounter_ssbuf_load_field(&cluster.mix.release[1]), 0U);
}

TEST_F(CalendarDeferTest, FollowerCanSettleItsOwnInputWhenTheOwnerCannotPublish) {
    seal(sample);
    signal = 1;
    PercounterSsbufRegion cluster{};
    LaneConfig follower = producer;
    follower.cluster_lane = 2;
    follower.bind_ssbuf(&cluster);
    ASSERT_TRUE(percounter_calendar_wait_cluster_input(follower, wait, 1, 0));
    EXPECT_EQ(done, defer_bit | 1);
    EXPECT_EQ(control.async_settled, 1U);
    EXPECT_EQ(percounter_ssbuf_load_field(&cluster.mix.release[1]), 0U);
}

TEST_F(CalendarDeferTest, SummaryFollowersCanUseTheCounterWithoutAnOwnerToken) {
    PercounterSsbufRegion cluster{};
    LaneConfig follower = producer;
    follower.cluster_lane = 2;
    follower.bind_ssbuf(&cluster);
    const auto address = reinterpret_cast<uint64_t>(&done);
    const CalendarWait summary{address | CALENDAR_WAIT_NOTIFY, 2};
    const CalendarWait fused{address | CALENDAR_WAIT_FUSED_FANIN, (uint64_t{2} << 32) | 2};

    for (const auto &header : {summary, fused}) {
        // A sticky defer bit and one credit never satisfy a two-credit input gate.
        done = defer_bit | 1;
        lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
        EXPECT_FALSE(percounter_calendar_wait_cluster_input<true>(follower, header, 1, 0));
        lifecycle = 0;
        done = defer_bit | 2;
        EXPECT_TRUE(percounter_calendar_wait_cluster_input<true>(follower, header, 1, 0));
        EXPECT_EQ(percounter_ssbuf_load_field(&cluster.mix.release[1]), 0U);
        EXPECT_EQ(control.async_settled, 0U);
    }
}

TEST_F(CalendarDeferTest, ASharedFusedOwnerKeepsItsOwnDeferredHelperAndRangeOrdinal) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow rows[2];
        CalendarDispatch binding;
        CalendarWait waits[3];
        CalendarExecutionExtra extra;
    } program{};
    constexpr uint32_t phase_base = 8;
    constexpr uint32_t owner_phase_offset = 4;
    constexpr uint32_t owner_ordinal = owner_phase_offset + 1;
    constexpr uint32_t token = phase_base + owner_ordinal;
    const auto address = reinterpret_cast<uint64_t>(&done);
    counter.completion_notify_target = 2;
    counter.calendar_defer_bit = 1U << 25;

    // Helper begin=1 must survive packing and must not become the release token.
    program.rows[0] = {0, 1, 0, 2, 1, 1 | CALENDAR_EXEC_FANIN | CALENDAR_EXEC_INPUT_OWNER};
    program.rows[1] = {0, owner_ordinal, 1, 2, 0, 1 | CALENDAR_EXEC_FANIN | CALENDAR_EXEC_INPUT_FOLLOWER};
    program.waits[0] = {address | CALENDAR_WAIT_FUSED_FANIN, (uint64_t{2} << 32) | 2};
    program.waits[2] = {address | CALENDAR_WAIT_DEFER, (uint64_t{25} << 24) | 2};
    DispatchPayload arguments{};
    const PercounterKernelFunc kernel = [](int64_t *args) {
        __atomic_fetch_add(args, INT64_C(1), __ATOMIC_RELAXED);
    };
    program.binding = {
        reinterpret_cast<uint64_t>(kernel), reinterpret_cast<uint64_t>(&arguments), 0,
        offsetof(Program, waits) - offsetof(Program, binding), offsetof(Program, extra) - offsetof(Program, binding)
    };
    // Writer zero is already done. The owner's writer still needs the real signal.
    done = 1;
    seal(sample);
    PercounterSsbufRegion cluster{};
    percounter_ssbuf_store_field(&cluster.mix.release[1], token - 1);
    LaneConfig owner = producer;
    owner.cluster_lane = 1;
    owner.bind_ssbuf(&cluster);
    LaneConfig follower = owner;
    follower.cluster_lane = 2;
    follower.bind_ssbuf(&cluster);

    const auto run = [&](const LaneConfig &lane, uint32_t row, uint32_t phase_offset) {
        CalendarRange range{};
        range.rows_offset = offsetof(Program, rows) + row * sizeof(CalendarExecutionRow);
        range.row_count = 1;
        range.binding_offset = offsetof(Program, binding);
        range.sequence_base = phase_base;
        range.phase_row_offset = phase_offset;
        return execute_profiled_range(lane, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range, 0, 0);
    };
    lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    EXPECT_FALSE(run(follower, 1, 2));
    EXPECT_EQ(arguments.args[0], 0U);
    lifecycle = 0;

    bool owner_ok = false;
    std::thread first([&] {
        owner_ok = run(owner, 0, owner_phase_offset);
    });
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (percounter_gm_read(groups[0].calendar_defer_owner) == 0 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    EXPECT_EQ(percounter_gm_read(groups[0].calendar_defer_owner), 2U);
    EXPECT_EQ(percounter_gm_read(done), (1U << 25) | 1);
    EXPECT_EQ(percounter_ssbuf_load_field(&cluster.mix.release[1]), token - 1);
    percounter_gm_store(signal, uint32_t{1});
    deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (percounter_ssbuf_load_field(&cluster.mix.release[1]) != token && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    if (percounter_ssbuf_load_field(&cluster.mix.release[1]) != token)
        percounter_gm_store(lifecycle, AICORE_LIFECYCLE_EXIT_BIT);
    first.join();

    EXPECT_TRUE(owner_ok);
    EXPECT_EQ(done, (1U << 25) | 2);
    EXPECT_EQ(control.async_settled, 1U);
    EXPECT_EQ(percounter_ssbuf_load_field(&cluster.mix.release[1]), token);
    EXPECT_EQ(arguments.args[0], 1U);
    EXPECT_TRUE(run(follower, 1, 2));
    EXPECT_EQ(arguments.args[0], 2U);
    EXPECT_EQ(control.async_settled, 1U);
}

TEST(PercounterCalendar, FusedFaninsWaitForAllIndependentDeferredProducersInEveryOrder) {
    constexpr uint32_t width = CALENDAR_FUSED_FANIN_MAX_PRODUCERS;
    for (uint32_t producers = 2; producers <= width; ++producers) {
        std::array<uint32_t, width> order{0, 1, 2, 3};
        do {
            alignas(32) uint32_t done = 0;
            const auto address = reinterpret_cast<uint64_t>(&done);
            PercounterControl control{};
            std::array<PercounterCounter, width> counters{};
            std::array<PercounterAsyncCompletion, width> groups{};
            std::array<CalendarTiming, width> samples{};
            std::array<uint32_t, width> signals{};
            std::array<CalendarWait, width + 1> waits{};
            waits[0] = {address | CALENDAR_WAIT_FUSED_FANIN, (uint64_t{producers} << 32) | producers};
            pto2::resident::AsyncGroupData scratch{};
            DeferredCompletionEntry registration{};
            registration.expected_value = 1;
            registration.engine = COMPLETION_ENGINE_SDMA;
            registration.completion_type = COMPLETION_TYPE_COUNTER;
            alignas(32) uint32_t lifecycle = 0;
            LaneConfig lane{};
            lane.lifecycle_notify = &lifecycle;
            lane.control = &control;
            lane.counters = counters.data();
            lane.task_count = producers;
            lane.async_group = &scratch;
            lane.async_entries = &registration;
            lane.async_completions = groups.data();
            lane.async_completion_capacity = groups.size();
            for (uint32_t task = 0; task < producers; ++task) {
                counters[task].completion_notify_address = address;
                counters[task].calendar_defer_bit = 1U << (24 + task);
                counters[task].completion_notify_target = producers;
                waits[1 + task] = {
                    address | CALENDAR_WAIT_DEFER, (uint64_t{task} << 32) | (uint64_t{24 + task} << 24) | producers
                };
                registration.addr = reinterpret_cast<uint64_t>(&signals[task]);
                scratch.count = 1;
                CalendarExecutionExtra extra{};
                extra.task_id = task;
                bool deferred = false;
                ASSERT_TRUE(percounter_calendar_seal(lane, &extra, false, &samples[task], 0, false, &deferred));
                ASSERT_TRUE(deferred);
            }
            const uint32_t sticky_bits = ((1U << producers) - 1) << 24;
            EXPECT_EQ(done, sticky_bits);
            EXPECT_EQ(control.async_registered, producers);
            std::array<uint64_t, width> cursors{};
            const auto poll = [&](uint32_t task) {
                lane.cluster_index = task / PLATFORM_CORES_PER_BLOCKDIM;
                lane.cluster_lane = task % PLATFORM_CORES_PER_BLOCKDIM;
                return percounter_calendar_poll_deferred_count(
                    lane, address, producers, task, counters[task].calendar_defer_bit, &cursors[task]
                );
            };
            for (uint32_t task = 0; task < producers; ++task)
                EXPECT_EQ(poll(task), CompletionPollState::PENDING);
            for (uint32_t settled = 0; settled < producers; ++settled) {
                const uint32_t task = order[settled];
                signals[task] = 1;
                EXPECT_EQ(poll(task), CompletionPollState::PENDING);
                EXPECT_EQ(done, sticky_bits | (settled + 1));
                EXPECT_EQ(control.async_settled, settled + 1);
                const auto expected =
                    settled + 1 == producers ? CompletionPollState::READY : CompletionPollState::PENDING;
                EXPECT_EQ(percounter_calendar_poll_deferred_count(lane, address, producers, 0, 0, nullptr), expected);
            }
            EXPECT_TRUE(percounter_calendar_wait_fanin(lane, waits.data(), 0, 0, 0));
            for (uint32_t task = 0; task < producers; ++task)
                EXPECT_TRUE(percounter_calendar_wait_fanin(lane, waits.data(), task, 1, 0));
            EXPECT_EQ(control.async_settled, producers);
        } while (std::next_permutation(order.begin(), order.begin() + producers));
    }
}

TEST(PercounterCalendar, SeparatesCoreOccupancyFromDeferredTail) {
    const auto ordinary = calendar_sample_cost({100, 104, 0, 0}, 0);
    ASSERT_TRUE(ordinary.has_value());
    EXPECT_EQ(ordinary->occupancy_cycles, 4U);
    EXPECT_EQ(ordinary->defer_tail_cycles, 0U);

    const auto deferred = calendar_sample_cost({100, 104, 108, 119}, 0);
    ASSERT_TRUE(deferred.has_value());
    EXPECT_EQ(deferred->occupancy_cycles, 8U);
    EXPECT_EQ(deferred->defer_tail_cycles, 11U);
    EXPECT_FALSE(calendar_sample_cost({100, 104, 108, 0}, 0).has_value());
    EXPECT_FALSE(calendar_sample_cost({100, 104, 108, 105}, 0).has_value());
}

TEST(PercounterCalendar, SyncMixReservesDistinctClustersAndWaitsForWholePredecessor) {
    std::vector<TaskInput> inputs{task(1), task(5, 2, true), task(2)};
    const int32_t first[] = {0};
    const int32_t second[] = {1};
    inputs[1].fanin_count = inputs[2].fanin_count = 1;
    inputs[1].fanin_ids = first;
    inputs[2].fanin_ids = second;

    CalendarPlan plan;
    const std::vector<CalendarRowCost> durations{{5, 0}, {2, 0}, {3, 0}, {4, 0}, {7, 0}, {2, 0}};
    ASSERT_TRUE(build_static_calendar(inputs, 2, durations, &plan));

    const auto &indices = plan.indices;
    const auto &rows = plan.rows;
    ASSERT_EQ(indices.size(), 7U);
    ASSERT_EQ(rows.size(), 6U);
    EXPECT_EQ(plan.joins.size(), 2U);
    ASSERT_TRUE(std::is_sorted(indices.begin(), indices.end()));
    ASSERT_EQ(indices.back(), rows.size());
    std::array<int32_t, 2> cubes{-1, -1}, vectors{-1, -1};
    for (uint32_t worker = 0; worker + 1 < indices.size(); ++worker) {
        for (uint32_t i = indices[worker]; i < indices[worker + 1]; ++i) {
            const auto entry = rows[i].entry;
            if (percounter_order_task_id(entry) != 1) continue;
            const auto block = percounter_order_block_idx(entry);
            ASSERT_GE(block, 0);
            ASSERT_LT(block, 2);
            if (worker < 2) {
                EXPECT_EQ(cubes[block], -1);
                cubes[block] = static_cast<int32_t>(worker);
            } else {
                EXPECT_EQ((worker - 2) % 2, 1);  // This MIX uses V1.
                EXPECT_EQ(vectors[block], -1);
                vectors[block] = static_cast<int32_t>((worker - 2) / 2);
            }
        }
    }
    EXPECT_GE(cubes[0], 0);
    EXPECT_GE(cubes[1], 0);
    EXPECT_NE(cubes[0], cubes[1]);
    EXPECT_EQ(cubes, vectors);

    const auto replay = evaluate_static_calendar(inputs, 2, plan, durations);
    ASSERT_TRUE(replay);
    EXPECT_EQ(replay->zero_cycles, 14);  // Predecessor 5, slowest co-starting role 7, successor 2.
}

TEST(PercounterCalendar, PriorityWindowReservesCubeForAReadyChain) {
    std::vector<TaskInput> inputs{task(2), task(1), task(1), task(2)};
    const int32_t vector_producer[] = {0};
    const int32_t cube_producer[] = {1};
    inputs[1].fanin_count = inputs[3].fanin_count = 1;
    inputs[1].fanin_ids = vector_producer;
    inputs[3].fanin_ids = cube_producer;
    const std::vector<CalendarRowCost> costs{{2}, {2}, {5}, {5}};
    CalendarPlan earliest;
    CalendarPlan windowed;
    ASSERT_TRUE(build_static_calendar(inputs, 1, costs, &earliest));
    ASSERT_TRUE(build_static_calendar(inputs, 1, costs, &windowed, {.priority_window_cycles = 3}));

    const auto earliest_replay = evaluate_static_calendar(inputs, 1, earliest, costs);
    const auto windowed_replay = evaluate_static_calendar(inputs, 1, windowed, costs);
    ASSERT_TRUE(earliest_replay);
    ASSERT_TRUE(windowed_replay);
    EXPECT_EQ(earliest_replay->zero_cycles, 12U);
    EXPECT_EQ(windowed_replay->zero_cycles, 9U);
}

TEST(PercounterCalendar, BackfillsTheGapBeforeACubeInputBecomesReady) {
    std::vector<TaskInput> inputs{task(2), task(1), task(1), task(2), task(1)};
    const int32_t vector_producer[] = {0};
    const int32_t cube_producer[] = {1};
    inputs[1].fanin_count = inputs[3].fanin_count = 1;
    inputs[1].fanin_ids = vector_producer;
    inputs[3].fanin_ids = cube_producer;
    const std::vector<CalendarRowCost> costs{{2}, {2}, {5}, {5}, {1}};
    CalendarPlan windowed;
    CalendarPlan filled;
    ASSERT_TRUE(build_static_calendar(inputs, 1, costs, &windowed, {.priority_window_cycles = 3}));
    ASSERT_TRUE(
        build_static_calendar(inputs, 1, costs, &filled, {.priority_window_cycles = 3, .fill_wait_gaps = true})
    );

    const auto windowed_replay = evaluate_static_calendar(inputs, 1, windowed, costs);
    const auto filled_replay = evaluate_static_calendar(inputs, 1, filled, costs);
    ASSERT_TRUE(windowed_replay);
    ASSERT_TRUE(filled_replay);
    EXPECT_EQ(windowed_replay->zero_cycles, 10U);
    EXPECT_EQ(filled_replay->zero_cycles, 9U);
}

TEST(PercounterCalendar, WholeTaskWorkMovesBlocksAheadOfIndependentCube) {
    std::vector<TaskInput> inputs{task(1), task(1, 2), task(2)};
    const int32_t predecessor[] = {1};
    inputs[2].fanin_count = 1;
    inputs[2].fanin_ids = predecessor;
    const std::vector<CalendarRowCost> costs{{6}, {4}, {4}, {1}};
    CalendarPlan longest_row;
    CalendarPlan whole_task;
    ASSERT_TRUE(build_static_calendar(inputs, 1, costs, &longest_row));
    ASSERT_TRUE(build_static_calendar(inputs, 1, costs, &whole_task, {.ranking = CalendarPriority::WORK_AND_WAIT}));

    const auto longest_row_replay = evaluate_static_calendar(inputs, 1, longest_row, costs);
    const auto whole_task_replay = evaluate_static_calendar(inputs, 1, whole_task, costs);
    ASSERT_TRUE(longest_row_replay);
    ASSERT_TRUE(whole_task_replay);
    EXPECT_EQ(longest_row_replay->zero_cycles, 15U);
    EXPECT_EQ(whole_task_replay->zero_cycles, 14U);
}

TEST(PercounterCalendar, RejectsSyncMixWiderThanAvailableClusters) {
    CalendarPlan plan;
    EXPECT_FALSE(build_static_calendar({task(5, 2, true)}, 1, {}, &plan));
}

TEST(PercounterCalendar, MeasuredPriorityAdvancesCubeThatUnblocksVector) {
    std::vector<TaskInput> inputs{task(1), task(1), task(2)};
    const int32_t predecessor[] = {1};
    inputs[2].fanin_count = 1;
    inputs[2].fanin_ids = predecessor;

    CalendarPlan cold;
    const std::vector<CalendarRowCost> durations{{5, 0}, {7, 0}, {10, 0}};
    ASSERT_TRUE(build_static_calendar(inputs, 1, {}, &cold));
    CalendarPlan measured;
    ASSERT_TRUE(build_static_calendar(inputs, 1, durations, &measured));
    EXPECT_EQ(measured.logical_row_by_packed.front(), 1);

    constexpr uint64_t one_us_cycles = 1000;
    const auto cold_replay = evaluate_static_calendar(inputs, 1, cold, durations, one_us_cycles);
    const auto measured_replay = evaluate_static_calendar(inputs, 1, measured, durations, one_us_cycles);
    ASSERT_TRUE(cold_replay);
    ASSERT_TRUE(measured_replay);
    EXPECT_EQ(cold_replay->zero_cycles, 22U);
    EXPECT_EQ(measured_replay->zero_cycles, 17U);
    EXPECT_EQ(cold_replay->gap_cycles, 2022U);      // Cube handoff followed by the Vector dependency.
    EXPECT_EQ(measured_replay->gap_cycles, 1017U);  // The Cube and Vector successors can overlap.
}

}  // namespace

volatile uint8_t *sim_get_reg_base() { return registers.data(); }
uint32_t sim_get_physical_core_id() { return 0; }
uint64_t platform_ssbuf_hardware_base_address() { return reinterpret_cast<uint64_t>(startup_ssbuf.data()); }
uint32_t get_aicore_profiling_flag() { return 0; }
uint64_t get_aicore_pmu_reg_base() { return 0; }
ChipSwimlaneActiveHead *get_chip_swimlane_aicore_head() { return nullptr; }

TEST(PercounterScalarStorage, PreservesMixedIntervalsWithoutLogicalCount) {
    std::array<uint64_t, 8> slots{};
    PercounterScalarTrace trace{};
    trace.records = slots.data();
    trace.depth = 2;
    trace.append_memory(ProfilePhase::SsbufLoad, 100, 117);
    trace.write({200, uint64_t{UINT32_MAX} + 300, 42, static_cast<uint32_t>(ProfilePhase::LoadBinding), 7});
    trace.append_memory(ProfilePhase::DsbAll, 500, 500);

    uint32_t cursor = 0;
    SchedulerScalarRecord record{};
    ASSERT_TRUE(
        percounter_decode_scalar_storage(slots.data(), trace.storage_words, cursor, trace.window_start, record)
    );
    EXPECT_EQ(record.start_time, 100);
    EXPECT_EQ(record.end_time, 117);
    EXPECT_EQ(record.task_ref, -1);
    EXPECT_EQ(record.count, 1);
    EXPECT_EQ(record.kind, static_cast<uint32_t>(ProfilePhase::SsbufLoad) | (3U << 16));
    ASSERT_TRUE(
        percounter_decode_scalar_storage(slots.data(), trace.storage_words, cursor, trace.window_start, record)
    );
    EXPECT_EQ(record.start_time, 200);
    EXPECT_EQ(record.end_time, uint64_t{UINT32_MAX} + 300);
    EXPECT_EQ(record.task_ref, 42);
    EXPECT_EQ(record.count, 7);
    ASSERT_TRUE(
        percounter_decode_scalar_storage(slots.data(), trace.storage_words, cursor, trace.window_start, record)
    );
    EXPECT_EQ(record.start_time, 500);
    EXPECT_EQ(record.end_time, 500);
    EXPECT_EQ(cursor, trace.storage_words);
    EXPECT_EQ(trace.dropped, 0);
}

TEST(PercounterScalarStorage, RejectsWholeExtendedRecordAtCapacityBoundary) {
    constexpr uint32_t capacity = PERCOUNTER_SCALAR_WORD_CAPACITY;
    std::vector<uint64_t> slots(capacity + 1);
    slots.back() = 0xfeed;
    PercounterScalarTrace trace{};
    trace.records = slots.data();
    trace.storage_words = capacity - 1;
    trace.write({100, 200, 42, static_cast<uint32_t>(ProfilePhase::LoadBinding), 1});
    EXPECT_EQ(trace.storage_words, capacity - 1);
    EXPECT_EQ(trace.dropped, 1);
    EXPECT_EQ(static_cast<uint32_t>(slots[capacity - 1]), 0);
    trace.append_memory(ProfilePhase::SsbufLoad, 300, 400);
    EXPECT_EQ(trace.storage_words, capacity);
    EXPECT_EQ(static_cast<uint32_t>(slots[capacity - 1]), 300);
    trace.append_memory(ProfilePhase::SsbufLoad, 500, 600);
    EXPECT_EQ(trace.storage_words, capacity);
    EXPECT_EQ(trace.dropped, 2);
    EXPECT_EQ(static_cast<uint32_t>(slots[capacity - 1]), 300);
    EXPECT_EQ(slots.back(), 0xfeed);
}

TEST(PercounterScalarStorage, InvalidIntervalsNeverConsumeStorage) {
    std::array<uint64_t, 4> slots{};
    PercounterScalarTrace trace{};
    trace.records = slots.data();
    trace.append_memory(ProfilePhase::SsbufLoad, 200, 100);
    EXPECT_EQ(trace.storage_words, 0);
    EXPECT_EQ(trace.dropped, 1);
    trace.dropped = UINT32_MAX;
    trace.append_memory(ProfilePhase::SsbufLoad, 200, 100);
    EXPECT_EQ(trace.dropped, UINT32_MAX);
}

TEST(PercounterScalarStorage, CompactWordsPreserveTicksAndUseFullWidthForLongIntervals) {
    std::array<uint64_t, 24> words{};
    PercounterScalarTrace trace{};
    trace.records = words.data();
    trace.window_start = 1000;
    trace.depth = 2;
    trace.append_memory(ProfilePhase::SsbufLoad, 1007, 1012);
    EXPECT_EQ(words[0], UINT64_C(0x031b000500000007));
    trace.append_memory(ProfilePhase::SsbufLoad, 2000, 2000 + uint64_t{UINT16_MAX} + 1);
    trace.append_memory(ProfilePhase::SsbufLoad, uint64_t{UINT32_MAX} + 1001, uint64_t{UINT32_MAX} + 1002);
    trace.depth = 127;
    trace.append_memory(ProfilePhase::SsbufLoad, 3000, 3010);
    EXPECT_EQ(trace.storage_words, 16);
    uint32_t cursor = 0;
    SchedulerScalarRecord record{};
    ASSERT_TRUE(percounter_decode_scalar_storage(words.data(), trace.storage_words, cursor, 1000, record));
    EXPECT_EQ(record.start_time, 1007);
    EXPECT_EQ(record.end_time, 1012);
    EXPECT_EQ(record.kind >> 16, 3);
    ASSERT_TRUE(percounter_decode_scalar_storage(words.data(), trace.storage_words, cursor, 1000, record));
    EXPECT_EQ(record.end_time, 2000 + uint64_t{UINT16_MAX} + 1);
    ASSERT_TRUE(percounter_decode_scalar_storage(words.data(), trace.storage_words, cursor, 1000, record));
    EXPECT_EQ(record.start_time, uint64_t{UINT32_MAX} + 1001);
    ASSERT_TRUE(percounter_decode_scalar_storage(words.data(), trace.storage_words, cursor, 1000, record));
    EXPECT_EQ(record.kind >> 16, 128);
    EXPECT_EQ(cursor, trace.storage_words);
}

TEST(PercounterScalarStorage, RejectsPartialExtendedRowsAndOverflowingAbsoluteTime) {
    const std::array<uint64_t, 4> partial{PERCOUNTER_SCALAR_EXTENDED, 1, 2, 3};
    uint32_t cursor = 0;
    SchedulerScalarRecord record{};
    EXPECT_FALSE(percounter_decode_scalar_storage(partial.data(), partial.size(), cursor, 0, record));
    const uint64_t offset = 1;
    cursor = 0;
    EXPECT_FALSE(percounter_decode_scalar_storage(&offset, 1, cursor, UINT64_MAX, record));
    const uint64_t duration = UINT64_C(1) << 32;
    cursor = 0;
    EXPECT_FALSE(percounter_decode_scalar_storage(&duration, 1, cursor, UINT64_MAX, record));
}
