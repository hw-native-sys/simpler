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
#include "scheduler/profiling_record.h"

namespace simpler::percounter {
namespace {
template <>
struct TaskProfileCompilation<> {
    static constexpr bool enabled = true;
};
}  // namespace
}  // namespace simpler::percounter

uint64_t get_aicore_report_epoch();
#include "lane_loop.h"
#include "backend/sdma/sdma_submission_guard.h"
#include "calendar_cache.h"
#include "calendar_plan.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

namespace {
using namespace simpler::percounter;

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
        ASSERT_TRUE(percounter_calendar_seal(producer, &extra, true, &timing, 0, &deferred));
        ASSERT_TRUE(deferred);
    }

    void run_collective_notifier(bool mixed);
    void run_competing_collectives(bool partial_overlap);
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
    ASSERT_TRUE(percounter_calendar_seal(producer, &extra, true, &sample, 0, &deferred));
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

TEST_F(CalendarDeferTest, SecondCollectiveCanFollowAnInOrderRetirement) {
    struct Program {
        CalendarRangeHeader header{};
        uint64_t choice{};
        uint64_t lock{};
        CalendarCollective collective{};
        CalendarCollectiveMember member{};
        CalendarDispatch binding{};
        CalendarExecutionRow rows[3]{};
        CalendarRowProgress progress[3]{};
    } program;
    control.async_registered = 1;
    program.collective = {1, CALENDAR_COLLECTIVE_OPEN, offsetof(Program, member), 1};
    program.member = {offsetof(Program, choice), 2};
    program.progress[0].state = CalendarRowState::InputsReady;
    program.progress[1].collective_offset = offsetof(Program, collective);
    // Row 0 retired in order. Row 2 is also ready and makes a missed row 1 observable.
    uint32_t next = 0, selected = 0;
    ASSERT_TRUE(percounter_calendar_next_ready_row(
        producer, program.rows, reinterpret_cast<const uint8_t *>(&program.binding),
        reinterpret_cast<const uint8_t *>(&program), sizeof(program), program.progress, 1, 3, next, selected,
        &program.choice, &program.lock
    ));
    EXPECT_EQ(selected, 1u);
    EXPECT_EQ(program.collective.inputs_remaining, 0u);
    EXPECT_EQ(program.choice, 2u);
}

void CalendarDeferTest::run_collective_notifier(bool mixed) {
    struct Program {
        CalendarRangeHeader header{};
        uint64_t lock{};
        uint64_t choices[2]{};
        CalendarCollective collectives[2]{};
        CalendarCollectiveMember members[2][2]{};
        CalendarDispatch bindings[2]{};
        CalendarExecutionExtra extras[2]{};
        CalendarWait waits[2]{};
        CalendarExecutionRow rows[2][2]{};
        CalendarLocalJoin joins[2]{};
        alignas(64) CalendarRowProgress progress[2][2]{};
    } program;
    alignas(32) uint32_t cube_done = 1, consumed = 0, notified = 0;
    constexpr uint32_t binding = offsetof(Program, bindings);
    constexpr uint32_t waits = offsetof(Program, waits) - binding;
    constexpr uint32_t extras = offsetof(Program, extras) - binding;
    program.waits[0] = wait;
    program.waits[1] = {reinterpret_cast<uint64_t>(&cube_done) | CALENDAR_WAIT_NOTIFY, 1};
    program.bindings[0] = {0, 0, percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&consumed)), waits, extras};
    DispatchPayload args{};
    args.args[0] = reinterpret_cast<uint64_t>(&signal);
    const PercounterKernelFunc notify = [](int64_t *args) {
        percounter_gm_store(*reinterpret_cast<uint32_t *>(args[0]), uint32_t{1});
    };
    program.bindings[1] = {
        reinterpret_cast<uint64_t>(notify), reinterpret_cast<uint64_t>(&args),
        percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&notified)), waits + sizeof(CalendarWait),
        extras + sizeof(CalendarExecutionExtra)
    };
    seal(sample);
    PercounterSsbufRegion cluster{};
    cluster.mix.arrive[2] = 37;
    cluster.mix.release[1] = 38;
    std::array<LaneConfig, 2> lanes{producer, producer};
    std::array<bool, 2> ok{};
    std::array<uint32_t, 2> exited{};
    const auto run = [&](uint32_t i) {
        auto &lane = lanes[i];
        lane.cluster_lane = i + 1;
        lane.bind_ssbuf(&cluster);
        CalendarRange range{};
        range.rows_offset = offsetof(Program, rows) + i * sizeof(program.rows[0]);
        range.row_count = 2;
        range.binding_offset = binding;
        range.progress_offset = offsetof(Program, progress) + i * sizeof(program.progress[0]);
        range.collective_lock_offset = offsetof(Program, lock);
        range.collective_choice_offset = offsetof(Program, choices) + i * sizeof(uint64_t);
        ok[i] = percounter_calendar_execute_range(
            lane, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range, 0, 0, 0, i + 1
        );
        percounter_gm_store(exited[i], uint32_t{1});
    };
    for (uint16_t i = 0; i < 2; ++i) {
        const auto dispatch = static_cast<uint32_t>(i * sizeof(CalendarDispatch));
        auto &join = program.joins[i];
        join.leader_lane = 1;
        join.arrive[1] = join.arrive[2] = i + 1U;
        for (uint16_t lane = 0; lane < 2; ++lane) {
            auto &row = program.rows[lane][i];
            row = {
                dispatch,
                0,
                mixed ? uint16_t{0} : lane,
                mixed ? uint16_t{1} : uint16_t{2},
                1,
                static_cast<uint16_t>(
                    (lane + 1) | (mixed ? 0 : CALENDAR_EXEC_SYNC_START) | (i == 0 ? CALENDAR_EXEC_CONTROL : 0)
                )
            };
            if (mixed)
                row.mix_delta = reinterpret_cast<const uint8_t *>(&join) - reinterpret_cast<const uint8_t *>(&row);
        }
        program.collectives[i] = {
            2, CALENDAR_COLLECTIVE_OPEN,
            static_cast<uint32_t>(offsetof(Program, members) + i * sizeof(program.members[0])), 2
        };
        for (uint32_t lane = 0; lane < 2; ++lane) {
            program.members[i][lane] = {
                static_cast<uint32_t>(offsetof(Program, choices) + lane * sizeof(uint64_t)), i + 1U
            };
            program.progress[lane][i].collective_offset =
                offsetof(Program, collectives) + i * sizeof(CalendarCollective);
        }
    }
    std::thread first(run, 0), second(run, 1);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while ((percounter_gm_read(exited[0]) == 0 || percounter_gm_read(exited[1]) == 0) &&
           std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    if (percounter_gm_read(exited[0]) == 0 || percounter_gm_read(exited[1]) == 0)
        percounter_gm_store(control.lane_error, uint64_t{1});
    first.join();
    second.join();
    EXPECT_EQ(ok, (std::array<bool, 2>{true, true}));
    EXPECT_EQ(notified, 2U);
    EXPECT_EQ(consumed, 2U);
    EXPECT_EQ(control.async_settled, 1U);
    for (const auto &cohort : program.collectives) {
        EXPECT_EQ(cohort.inputs_remaining, 0U);
        EXPECT_EQ(cohort.stage, CALENDAR_COLLECTIVE_RELEASED);
    }
    EXPECT_EQ(program.choices[0], 0U);
    EXPECT_EQ(program.choices[1], 0U);
    EXPECT_EQ(cluster.mix.arrive[2], 37U);
    EXPECT_EQ(cluster.mix.release[1], 38U);
}

TEST_F(CalendarDeferTest, SharedAivsRunReadyNotifierBeforeBlockedConsumerCollective) { run_collective_notifier(false); }

TEST_F(CalendarDeferTest, MixedCollectiveUsesOwnArrivalsWhenReversingCalendarOrder) { run_collective_notifier(true); }

void CalendarDeferTest::run_competing_collectives(bool partial_overlap) {
    struct Program {
        CalendarRangeHeader header{};
        uint64_t lock{};
        uint64_t choices[3]{};
        CalendarCollective collectives[2]{};
        CalendarCollectiveMember members[2][2]{};
        CalendarDispatch binding{};
        CalendarWait gate{};
        CalendarExecutionRow rows[3]{};
        alignas(64) CalendarRowProgress progress[3][3]{};
    } program;
    alignas(32) uint32_t blocked = 0;
    program.rows[0].wait_count = 1;
    program.gate = {reinterpret_cast<uint64_t>(&blocked) | CALENDAR_WAIT_NOTIFY, 1};
    program.binding.waits_offset = offsetof(Program, gate) - offsetof(Program, binding);
    control.async_registered = 1;
    const uint32_t lane_count = partial_overlap ? 3 : 2;
    for (uint32_t lane = 0; lane < lane_count; ++lane)
        for (uint32_t row : {1U, 2U})
            program.progress[lane][row].state = CalendarRowState::Retired;
    for (uint32_t group = 0; group < 2; ++group) {
        program.collectives[group] = {
            2, CALENDAR_COLLECTIVE_OPEN,
            static_cast<uint32_t>(offsetof(Program, members) + group * sizeof(program.members[0])), 2
        };
        const uint32_t start = partial_overlap ? group : 0;
        for (uint32_t lane = start; lane < start + 2; ++lane) {
            program.members[group][lane - start] = {
                static_cast<uint32_t>(offsetof(Program, choices) + lane * sizeof(uint64_t)), group + 2
            };
            program.progress[lane][group + 1].collective_offset =
                offsetof(Program, collectives) + group * sizeof(CalendarCollective);
            program.progress[lane][group + 1].state = CalendarRowState::Waiting;
        }
    }
    std::array<std::array<uint32_t, 2>, 3> selections{};
    std::array<uint32_t, 3> exited{};
    std::array<LaneConfig, 3> lanes{producer, producer, producer};
    const auto run = [&](uint32_t lane) {
        uint32_t next = lane % 2 + 1;
        const uint32_t selections_count = partial_overlap && lane != 1 ? 1 : 2;
        for (uint32_t i = 0; i < selections_count; ++i) {
            auto &selected = selections[lane][i];
            auto *image = reinterpret_cast<const uint8_t *>(&program);
            auto *binding = reinterpret_cast<const uint8_t *>(&program.binding);
            if (!percounter_calendar_next_ready_row(
                    lanes[lane], program.rows, binding, image, sizeof(program), program.progress[lane], 0, 3, next,
                    selected, &program.choices[lane], &program.lock
                ))
                break;
            auto &row = program.progress[lane][selected];
            if (!percounter_calendar_wait_collective(
                    lanes[lane], image, sizeof(program), row.collective_offset, program.choices[lane], selected + 1
                ))
                break;
            row.state = CalendarRowState::Retired;
            percounter_gm_store(program.choices[lane], uint64_t{0});
        }
        percounter_gm_store(exited[lane], uint32_t{1});
    };
    std::vector<std::thread> workers;
    for (uint32_t lane = 0; lane < lane_count; ++lane)
        workers.emplace_back(run, lane);
    const auto all_exited = [&] {
        for (uint32_t lane = 0; lane < lane_count; ++lane)
            if (percounter_gm_read(exited[lane]) == 0) return false;
        return true;
    };
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (!all_exited() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    if (!all_exited()) percounter_gm_store(control.lane_error, uint64_t{1});
    for (auto &worker : workers)
        worker.join();
    EXPECT_EQ(control.lane_error, 0U);
    if (partial_overlap) {
        EXPECT_EQ(selections[0][0], 1U);
        EXPECT_EQ(selections[2][0], 2U);
    } else {
        EXPECT_EQ(selections[0], selections[1]);
    }
    auto chosen = selections[1];
    std::sort(chosen.begin(), chosen.end());
    EXPECT_EQ(chosen, (std::array<uint32_t, 2>{1, 2}));
    for (const auto &cohort : program.collectives) {
        EXPECT_EQ(cohort.inputs_remaining, 0U);
        EXPECT_EQ(cohort.stage, CALENDAR_COLLECTIVE_RELEASED);
    }
}

TEST_F(CalendarDeferTest, CompetingCollectivesChooseTheSameRowFromDifferentScanPositions) {
    run_competing_collectives(false);
}

TEST_F(CalendarDeferTest, PartiallyOverlappingCollectivesUseOnlyTheirOwnLanes) { run_competing_collectives(true); }

TEST_F(CalendarDeferTest, ReservedChoiceIsNotSelectedBeforeGrant) {
    struct Program {
        CalendarRangeHeader header{};
        uint64_t lock{1};
        uint64_t choices[2]{calendar_collective_choice(1, CalendarChoiceStage::Reserved), 0};
        CalendarCollective group{};
        CalendarCollectiveMember members[2]{};
        CalendarDispatch binding{};
        CalendarExecutionRow row{0, 0, 0, 2, 0, 1 | CALENDAR_EXEC_SYNC_START};
        alignas(64) CalendarRowProgress progress{};
    } program;
    program.group = {0, CALENDAR_COLLECTIVE_RESERVED, offsetof(Program, members), 2};
    program.members[0] = {offsetof(Program, choices), 1};
    program.members[1] = {offsetof(Program, choices) + sizeof(uint64_t), 1};
    program.progress.state = CalendarRowState::InputsReady;
    program.progress.collective_offset = offsetof(Program, group);
    const auto *image = reinterpret_cast<const uint8_t *>(&program);
    const auto *binding = reinterpret_cast<const uint8_t *>(&program.binding);
    const auto select = [&](uint32_t &selected) {
        uint32_t next = 0;
        return percounter_calendar_next_ready_row(
            producer, &program.row, binding, image, sizeof(program), &program.progress, 0, 1, next, selected,
            &program.choices[0], &program.lock
        );
    };

    // An exit proves that selection parked. It must not mistake the reservation for a malformed row.
    lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    uint32_t selected = UINT32_MAX;
    EXPECT_FALSE(select(selected));
    EXPECT_EQ(selected, UINT32_MAX);
    EXPECT_EQ(control.lane_error, 0u);
    EXPECT_EQ(program.choices[1], 0u);

    program.choices[1] = calendar_collective_choice(1, CalendarChoiceStage::Reserved);
    program.lock = 0;
    EXPECT_FALSE(select(selected));
    EXPECT_EQ(selected, UINT32_MAX);
    EXPECT_EQ(control.lane_error, 0u);
    EXPECT_EQ(program.choices[0], calendar_collective_choice(1, CalendarChoiceStage::Reserved));
    EXPECT_EQ(program.choices[1], calendar_collective_choice(1, CalendarChoiceStage::Reserved));

    lifecycle = 0;
    program.choices[0] = calendar_collective_choice(1, CalendarChoiceStage::Granted);
    EXPECT_TRUE(select(selected));
    EXPECT_EQ(selected, 0u);
}

TEST_F(CalendarDeferTest, FullWidthCollectiveReleasesEachLaneOnlyAfterTheLastArrival) {
    constexpr uint32_t width = 64;
    struct Program {
        CalendarRangeHeader header{};
        CalendarCollective group{};
        CalendarCollectiveMember members[width]{};
        uint64_t choices[width]{};
    } program;
    constexpr uint32_t group_offset = offsetof(Program, group);
    program.group = {0, CALENDAR_COLLECTIVE_RESERVED, offsetof(Program, members), width};
    for (uint32_t lane = 0; lane < width; ++lane) {
        const auto offset = static_cast<uint32_t>(offsetof(Program, choices) + lane * sizeof(uint64_t));
        program.members[lane] = {offset, lane + 1};
        program.choices[lane] = calendar_collective_choice(lane + 1, CalendarChoiceStage::Granted);
    }

    const auto *image = reinterpret_cast<const uint8_t *>(&program);
    std::array<uint32_t, width> joined{};
    uint64_t exited = 0;
    const auto run = [&](uint32_t lane) {
        LaneConfig cfg = producer;
        cfg.cluster_index = lane / 2;
        cfg.cluster_lane = 1 + lane % 2;
        if (percounter_calendar_wait_collective(
                cfg, image, sizeof(program), group_offset, program.choices[lane], lane + 1
            ))
            ++joined[lane];
        percounter_gm_fetch_add(exited, uint64_t{1});
    };
    std::vector<std::thread> workers;
    workers.reserve(width);
    for (uint32_t lane = 0; lane + 1 < width; ++lane)
        workers.emplace_back(run, lane);

    const auto first_members_arrived = [&] {
        for (uint32_t lane = 0; lane + 1 < width; ++lane)
            if (percounter_gm_read(program.choices[lane]) !=
                calendar_collective_choice(lane + 1, CalendarChoiceStage::Arrived))
                return false;
        return true;
    };
    const auto arrive_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!first_members_arrived() && percounter_gm_read(exited) == 0 &&
           std::chrono::steady_clock::now() < arrive_deadline)
        std::this_thread::yield();
    EXPECT_TRUE(first_members_arrived());
    EXPECT_EQ(percounter_gm_read(program.group.stage), CALENDAR_COLLECTIVE_RESERVED);
    EXPECT_EQ(percounter_gm_read(exited), 0u);
    EXPECT_EQ(
        percounter_gm_read(program.choices[width - 1]), calendar_collective_choice(width, CalendarChoiceStage::Granted)
    );

    workers.emplace_back(run, width - 1);
    const auto release_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (percounter_gm_read(exited) != width && std::chrono::steady_clock::now() < release_deadline)
        std::this_thread::yield();
    if (percounter_gm_read(exited) != width) percounter_gm_store(control.lane_error, uint64_t{1});
    for (auto &worker : workers)
        worker.join();
    EXPECT_EQ(control.lane_error, 0u);
    EXPECT_EQ(program.group.stage, CALENDAR_COLLECTIVE_RELEASED);
    for (uint32_t lane = 0; lane < width; ++lane) {
        EXPECT_EQ(joined[lane], 1u);
        EXPECT_EQ(program.choices[lane], calendar_collective_choice(lane + 1, CalendarChoiceStage::Released));
    }
}

TEST_F(CalendarDeferTest, LateNotifierWaitsForItsOwnInputAndUnblocksTheOriginalLaneOnce) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow rows[4];
        CalendarDispatch bindings[3];
        CalendarWait waits[4];
        CalendarExecutionExtra extra;
        alignas(64) CalendarRowProgress progress[4];
    } program{};
    alignas(32) uint32_t prerequisite = 1, independent = 0, consumed = 0, entered = 1, exit_gate = 0, exited = 0;
    const auto direct = [](uint32_t &word) {
        return CalendarWait{reinterpret_cast<uint64_t>(&word) | CALENDAR_WAIT_NOTIFY, 1};
    };
    program.waits[0] = wait;
    program.waits[1] = direct(prerequisite);
    program.waits[2] = direct(entered);
    program.waits[3] = direct(exit_gate);
    const uint32_t waits_offset = offsetof(Program, waits) - offsetof(Program, bindings);
    const uint32_t extra_offset = offsetof(Program, extra) - offsetof(Program, bindings);
    program.rows[0] = program.rows[1] = {0, 0, 0, 1, 1, 1 | CALENDAR_EXEC_CONTROL};
    program.rows[2] = {sizeof(CalendarDispatch), 0, 0, 1, 1, 1};
    program.rows[3] = {2 * sizeof(CalendarDispatch), 0, 0, 1, 0, 1 | CALENDAR_EXEC_CONTROL};
    program.bindings[0] = {
        0, 0, percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&consumed)), waits_offset, extra_offset
    };
    DispatchPayload args{};
    args.args[1] = reinterpret_cast<uint64_t>(&signal);
    const PercounterKernelFunc notify = [](int64_t *args) {
        args[2] = get_sys_cnt_aicore();
        __atomic_fetch_add(args, INT64_C(1), __ATOMIC_RELAXED);
        percounter_gm_store(*reinterpret_cast<uint32_t *>(args[1]), uint32_t{1});
        args[3] = get_sys_cnt_aicore();
    };
    program.bindings[1] = {
        reinterpret_cast<uint64_t>(notify), reinterpret_cast<uint64_t>(&args), 0, waits_offset + sizeof(CalendarWait),
        extra_offset
    };
    program.bindings[2] = {
        0, 0, percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&independent)), 0, extra_offset
    };
    CalendarRange range{};
    range.rows_offset = offsetof(Program, rows);
    range.row_count = 4;
    range.binding_offset = offsetof(Program, bindings);
    range.entry_wait_offset = offsetof(Program, waits) + 2 * sizeof(CalendarWait);
    range.exit_wait_offset = offsetof(Program, waits) + 3 * sizeof(CalendarWait);
    range.entry_wait_count = range.exit_wait_count = 1;
    range.tail_add_cmd = percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&exited));

    seal(sample);
    PercounterSsbufRegion cluster{};
    LaneConfig lane = producer;
    lane.cluster_lane = 1;
    lane.bind_ssbuf(&cluster);
    bool ok = false;
    const auto run = [&] {
        ok = percounter_calendar_execute_range(
            lane, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range, 0, 0, 0, lane.cluster_lane
        );
    };
    const auto reached = [](auto &word, uint64_t target) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (percounter_gm_read(word) != target && std::chrono::steady_clock::now() < deadline)
            std::this_thread::yield();
        return percounter_gm_read(word) == target;
    };

    // The fixed calendar can only poll its first consumer even though the notifier is ready.
    std::thread fixed(run);
    EXPECT_TRUE(reached(groups[0].calendar_defer_owner, 2));
    EXPECT_EQ(percounter_gm_read(consumed), 0U);
    EXPECT_EQ(percounter_gm_read(independent), 0U);
    EXPECT_EQ(percounter_gm_read(signal), 0U);
    percounter_gm_store(control.lane_error, uint64_t{1});
    fixed.join();
    EXPECT_FALSE(ok);

    percounter_gm_store(control.lane_error, uint64_t{0});
    range.progress_offset = offsetof(Program, progress);
    std::array<PercounterTaskEvent, 96> events{};
    lane.task_events = events.data();
    lane.task_event_capacity = events.size();
    prerequisite = 0;
    entered = 0;
    std::thread flexible(run);
    percounter_gm_store(entered, uint32_t{1});
    EXPECT_TRUE(reached(independent, 1));
    EXPECT_EQ(percounter_gm_read(signal), 0U);
    EXPECT_EQ(percounter_gm_read(consumed), 0U);
    percounter_gm_store(prerequisite, uint32_t{1});
    EXPECT_TRUE(reached(consumed, 2));
    EXPECT_EQ(percounter_gm_read(exited), 0U);
    percounter_gm_store(exit_gate, uint32_t{1});
    if (!reached(exited, 1)) percounter_gm_store(control.lane_error, uint64_t{1});
    flexible.join();
    EXPECT_TRUE(ok);
    EXPECT_EQ(args.args[0], 1U);
    EXPECT_EQ(independent, 1U);
    EXPECT_EQ(consumed, 2U);
    ASSERT_EQ(lane.task_event_dropped, 0U);
    std::vector<PercounterTaskEvent> scans;
    std::vector<PercounterTaskEvent> rows;
    for (uint32_t i = 0; i < lane.task_event_count; ++i) {
        if (events[i].kind == PercounterTaskEventKind::ReadyRowScan) scans.push_back(events[i]);
        if (events[i].kind == PercounterTaskEventKind::RowBegin) rows.push_back(events[i]);
    }
    ASSERT_EQ(scans.size(), 4U);
    ASSERT_EQ(rows.size(), scans.size());
    for (size_t i = 0; i < scans.size(); ++i) {
        EXPECT_GT(scans[i].detail, 0U);
        EXPECT_LE(scans[i].detail, scans[i].cycles);
        EXPECT_LE(scans[i].cycles, rows[i].cycles);
        EXPECT_LE(rows[i].cycles, rows[i].detail);
        if (i != 0) EXPECT_LE(scans[i - 1].cycles, scans[i].detail);
    }
    EXPECT_LE(scans[1].cycles, static_cast<uint64_t>(args.args[2]));
    EXPECT_GE(scans[2].detail, static_cast<uint64_t>(args.args[3]));
    EXPECT_EQ(control.async_settled, 1U);
    EXPECT_EQ(shell_done, 1U);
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

TEST_F(CalendarDeferTest, PeerWaitSeparatesExitCancellationFromInvalidMetadata) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow row;
        CalendarDispatch dispatch;
        CalendarWait waits[2];
        CalendarPeerExtra peer;
    } program{};
    DispatchPayload arguments{};
    const PercounterKernelFunc unexpected_kernel = [](int64_t *) {
        ADD_FAILURE() << "wait must prevent entry";
    };
    program.dispatch.kernel_entry = reinterpret_cast<uint64_t>(unexpected_kernel);
    program.dispatch.args_address = reinterpret_cast<uint64_t>(&arguments);
    program.row.block_count = 1;
    program.row.flags = CALENDAR_EXEC_PEER;
    program.row.wait_count = 2;
    program.dispatch.extra_offset = offsetof(Program, peer) - offsetof(Program, dispatch);
    program.peer.input_count = 2;
    program.dispatch.waits_offset = offsetof(Program, waits) - offsetof(Program, dispatch);
    program.waits[0] = wait;
    program.waits[1] = {reinterpret_cast<uint64_t>(&shell_done) | CALENDAR_WAIT_NOTIFY, 1};
    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);
    CalendarPeerEndpoint endpoint{};
    endpoint.input_count = 2;
    producer.peer_endpoints = &endpoint;
    CalendarRange range{};
    range.rows_offset = offsetof(Program, row);
    range.row_count = 1;
    range.binding_offset = offsetof(Program, dispatch);
    const auto run = [&] {
        // Offset 1 leaves EXIT detection to the pending input wait.
        return percounter_calendar_execute_range(
            producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range, 0, 1, 0, 0
        );
    };

    lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    EXPECT_FALSE(run());
    EXPECT_GT(producer.last_exit_poll, 0U);
    EXPECT_EQ(control.lane_error, 0U);

    endpoint.input_count = 1;
    EXPECT_FALSE(run());
    EXPECT_EQ(control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_ARGUMENTS));
    EXPECT_EQ(control.lane_error_task, program.peer.execution.task_id + 1U);
}

TEST_F(CalendarDeferTest, WaitDetectsExitWhenAnInputBecomesReadyBetweenPolls) {
    producer.last_exit_poll = 0;
    bool waiting = false;
    EXPECT_FALSE(percounter_calendar_wait(producer, [&] {
        if (!waiting) {
            waiting = true;
            return false;
        }
        lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
        return true;
    }));
    EXPECT_EQ(control.lane_error, 0U);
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

    EXPECT_FALSE(percounter_calendar_execute_range(
        producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range, 0, 0, 0, 0
    ));
    EXPECT_EQ(control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_CALLABLE));
    EXPECT_EQ(control.lane_error_task, 8U);
    EXPECT_EQ(done, 0U);
}

TEST_F(CalendarDeferTest, PrefailedLaneRunsReadyRowsUntilItsNextCheckpoint) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow rows[PERCOUNTER_SPIN_CHECK_INTERVAL + 1];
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

    EXPECT_FALSE(percounter_calendar_execute_range(
        producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range, 0, 0, 0, 0
    ));
    EXPECT_EQ(done, PERCOUNTER_SPIN_CHECK_INTERVAL);
    EXPECT_EQ(control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT));
}

TEST_F(CalendarDeferTest, ExitDuringOrdinaryKernelStopsAtTheNextRowCheckpoint) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow rows[2];
        CalendarDispatch dispatch;
        CalendarExecutionExtra extra;
    } program{};
    DispatchPayload arguments{};
    arguments.args[0] = reinterpret_cast<int64_t>(&lifecycle);
    arguments.args[1] = reinterpret_cast<int64_t>(&producer.last_exit_poll);
    const PercounterKernelFunc kernel = [](int64_t *args) {
        *reinterpret_cast<uint32_t *>(args[0]) = AICORE_LIFECYCLE_EXIT_BIT;
        *reinterpret_cast<uint64_t *>(args[1]) = 0;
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
    producer.profile_task_count = &count;
    producer.task_records = records.data();

    EXPECT_FALSE(percounter_calendar_execute_range(
        producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range, 0,
        PERCOUNTER_SPIN_CHECK_INTERVAL - 1, 0, 0
    ));
    EXPECT_EQ(lifecycle, AICORE_LIFECYCLE_EXIT_BIT);
    EXPECT_EQ(control.lane_error, 0U);
    EXPECT_EQ(done, 1U);
    ASSERT_EQ(count, 1U);
    EXPECT_EQ(records[0].start, producer.work_window.start_cycle);
    EXPECT_EQ(records[0].finish, producer.work_window.end_cycle);
    EXPECT_GT(records[0].finish, records[0].start);
}

TEST_F(CalendarDeferTest, ExitDuringPmuCollectionSuppressesTaskAndShellCredits) {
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
    arguments.args[0] = reinterpret_cast<int64_t>(&producer.last_exit_poll);
    const PercounterKernelFunc kernel = [](int64_t *args) {
        // A poll is due on kernel return, independently of the host clock speed.
        *reinterpret_cast<uint64_t *>(args[0]) = 0;
    };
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
    EXPECT_FALSE(percounter_calendar_execute_range(
        producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range, 0, 0, 0, 0
    ));
    EXPECT_EQ(program.pmu.publication, CalendarPmuPublication::Executed);
    EXPECT_EQ(*producer.lifecycle_notify, AICORE_LIFECYCLE_EXIT_BIT);
    EXPECT_EQ(control.lane_error, 0U);
    EXPECT_EQ(done, 0U);
    EXPECT_EQ(shell_done, 0U);
}

TEST_F(CalendarDeferTest, SinglePeerWaitRequiresItsBoundCompletionEvenWithAMatchingOldToken) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow row;
        CalendarDispatch dispatch;
        CalendarWait wait;
        CalendarPeerExtra peer;
    } program{};
    program.row = {0, 0, 0, 1, 1, CALENDAR_EXEC_PEER};
    DispatchPayload arguments{};
    const PercounterKernelFunc kernel = [](int64_t *args) {
        ++args[0];
    };
    program.dispatch = {
        reinterpret_cast<uint64_t>(kernel), reinterpret_cast<uint64_t>(&arguments), 0,
        offsetof(Program, wait) - offsetof(Program, dispatch), offsetof(Program, peer) - offsetof(Program, dispatch)
    };
    program.peer.input_count = 1;
    program.wait = {reinterpret_cast<uint64_t>(&done) | CALENDAR_WAIT_DEFER, (uint64_t{25} << 24) | 3};
    CalendarPeerEndpoint endpoint{0, 2, 1};
    producer.peer_endpoints = &endpoint;
    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);
    CalendarRange range{};
    range.rows_offset = offsetof(Program, row);
    range.row_count = 1;
    range.binding_offset = offsetof(Program, dispatch);
    const auto run = [&] {
        return percounter_calendar_execute_range(
            producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range, 0, 1, 0, 0
        );
    };

    // The previous launch's write lands after startup sampled zero and selected token two.
    write_reg(RegId::DATA_MAIN_BASE, endpoint.token_base);
    done = defer_bit | 2;
    lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    EXPECT_FALSE(run());
    EXPECT_EQ(arguments.args[0], 0);
    EXPECT_EQ(control.lane_error, 0U);

    // The current launch's third credit suffices even if its DMB write has yet to arrive.
    write_reg(RegId::DATA_MAIN_BASE, 0);
    done = defer_bit | 3;
    EXPECT_TRUE(run());
    EXPECT_EQ(arguments.args[0], 1);
    EXPECT_EQ(control.lane_error, 0U);

    program.row.wait_count = 0;
    EXPECT_FALSE(run());
    EXPECT_EQ(arguments.args[0], 1);
    EXPECT_EQ(control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_ARGUMENTS));
}

TEST_F(CalendarDeferTest, PeerReturnHintDoesNotReplaceDeferredCompletion) {
    seal(sample);
    write_reg(RegId::DATA_MAIN_BASE, 2);
    lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    EXPECT_FALSE((percounter_wait_paced_inputs<1, true>(producer, &wait, 2, 0)));
    EXPECT_EQ(done, defer_bit);
    EXPECT_EQ(control.lane_error, 0U);

    lifecycle = 0;
    signal = 1;
    write_reg(RegId::DATA_MAIN_BASE, 0);
    ASSERT_TRUE((percounter_wait_paced_inputs<1, true>(producer, &wait, 2, 0)));
    EXPECT_EQ(done, defer_bit | 1U);
    EXPECT_EQ(control.async_settled, 1U);
}

TEST_F(CalendarDeferTest, PrunedSingleTargetHintsKeepOrdinaryReturnsBehindDone) {
    uint32_t dmb = 0;
    CalendarPeerEndpoint endpoint{reinterpret_cast<uint64_t>(&dmb), 0, CALENDAR_PEER_SPMD_ENDPOINT};
    producer.cluster_count = 1;
    producer.peer_endpoints = &endpoint;
    CalendarSpmdPeerExtra peer{};
    peer.target_count = 1;
    peer.token_begin = 1;
    peer.completion = {wait.read_cmd, 8};
    for (done = 1; done <= 8; ++done) {
        ASSERT_TRUE(percounter_send_spmd_return_hint(producer, nullptr, 0, peer, done - 1, 1, 0, false));
        EXPECT_EQ(dmb, done < 8 ? 0U : 23U);
    }
    done = 1;
    ASSERT_TRUE(percounter_send_spmd_return_hint(producer, nullptr, 0, peer, 0, 1, 0, true));
    EXPECT_EQ(dmb, 2U);
    peer.completion = {};
    ASSERT_TRUE(percounter_send_spmd_return_hint(producer, nullptr, 0, peer, 1, 1, 0, false));
    EXPECT_EQ(dmb, 5U);
}

TEST_F(CalendarDeferTest, SpmdCompletionWaitKeepsLocalGateAndDmbFallback) {
    CalendarPeerEndpoint endpoint{0, 2, CALENDAR_PEER_SPMD_ENDPOINT};
    producer.peer_endpoints = &endpoint;
    const auto local_ready = [] {
        return true;
    };
    const auto local_stopped = [] {
        return false;
    };

    done = defer_bit | 1;
    write_reg(RegId::DATA_MAIN_BASE, 0);
    EXPECT_FALSE(percounter_wait_spmd_input<true>(producer, &wait, 1, 0, 0, local_stopped));
    EXPECT_TRUE(percounter_wait_spmd_input<true>(producer, &wait, 1, 0, 0, local_ready));

    done = 0;
    write_reg(RegId::DATA_MAIN_BASE, endpoint.token_base);
    lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    producer.last_exit_poll = 0;
    EXPECT_FALSE(percounter_wait_spmd_input<true>(producer, &wait, 1, 0, 0, local_ready));
    EXPECT_EQ(control.lane_error, 0U);
}

TEST_F(CalendarDeferTest, LastOf64ConditionsGatesItsTaskAndShellWhileASecondGroupSettles) {
    std::array<DeferredCompletionEntry, MAX_COMPLETIONS_PER_TASK> conditions;
    conditions.fill(entries[0]);
    conditions.back().expected_value = 2;
    producer.async_entries = conditions.data();
    bool deferred = false;
    scratch.count = conditions.size();
    ASSERT_TRUE(percounter_calendar_seal(producer, &extra, true, &sample, 0, &deferred));
    ASSERT_TRUE(deferred);
    ASSERT_EQ(groups[0].pending_mask, UINT64_MAX);

    CalendarTiming second_sample{};
    scratch.count = 5;
    ASSERT_TRUE(percounter_calendar_seal(producer, &extra, true, &second_sample, 1, &deferred));
    conditions.fill({});  // The lane can reuse the scratch immediately after return.
    signal = 1;
    uint64_t cursor = 0;
    ASSERT_TRUE(percounter_calendar_service_defer(producer, 0, &cursor));
    ASSERT_TRUE(percounter_calendar_service_defer(producer, 0, &cursor));
    EXPECT_EQ(groups[0].pending_mask, uint64_t{1} << 63);
    EXPECT_EQ(groups[1].pending_mask, 0U);
    EXPECT_EQ(done, defer_bit | 1);
    EXPECT_EQ(shell_done, 1U);
    signal = 2;
    wait.target = (uint64_t{24} << 24) | 2;
    ASSERT_TRUE(percounter_calendar_wait_list(producer, &wait, 1));
    EXPECT_EQ(done, defer_bit | 2);
    EXPECT_EQ(shell_done, 2U);
    EXPECT_EQ(control.async_settled, 2U);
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
        return percounter_calendar_execute_range(
            lane, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range, 0, 1, 0, lane.cluster_lane
        );
    };
    percounter_gm_store(control.lane_error, uint64_t{1});
    EXPECT_FALSE(run(follower, 1));
    EXPECT_EQ(arguments.args[0], 0U);
    percounter_gm_store(control.lane_error, uint64_t{0});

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
        percounter_gm_store(control.lane_error, uint64_t{1});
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
        control.lane_error = 1;
        EXPECT_FALSE(percounter_calendar_wait_cluster_input<true>(follower, header, 1, 0));
        control.lane_error = 0;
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
        return percounter_calendar_execute_range(
            lane, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range, 0, 1, 0, lane.cluster_lane
        );
    };
    percounter_gm_store(control.lane_error, uint64_t{1});
    EXPECT_FALSE(run(follower, 1, 2));
    EXPECT_EQ(arguments.args[0], 0U);
    percounter_gm_store(control.lane_error, uint64_t{0});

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
        percounter_gm_store(control.lane_error, uint64_t{1});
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
                ASSERT_TRUE(percounter_calendar_seal(lane, &extra, false, &samples[task], 0, &deferred));
                ASSERT_TRUE(deferred);
            }
            const uint32_t sticky_bits = ((1U << producers) - 1) << 24;
            EXPECT_EQ(done, sticky_bits);
            EXPECT_EQ(control.async_registered, producers);
            std::array<uint64_t, width> cursors{};
            const auto poll = [&](uint32_t task) {
                lane.cluster_index = task / PLATFORM_CORES_PER_BLOCKDIM;
                lane.cluster_lane = task % PLATFORM_CORES_PER_BLOCKDIM;
                return percounter_calendar_poll_fused_fanin(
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
                EXPECT_EQ(percounter_calendar_poll_fused_fanin(lane, address, producers, 0, 0, nullptr), expected);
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

    CalendarHeader header{};
    std::memcpy(&header, plan.bytes.data(), sizeof(header));
    ASSERT_EQ(header.worker_count, 6);
    ASSERT_EQ(header.row_count, 6);
    EXPECT_EQ(header.join_count, 2);
    std::array<uint32_t, 7> indices{};
    std::array<CalendarRow, 6> rows{};
    ASSERT_LE(header.index_offset + sizeof(indices), plan.bytes.size());
    ASSERT_LE(header.row_offset + sizeof(rows), plan.bytes.size());
    std::memcpy(indices.data(), plan.bytes.data() + header.index_offset, sizeof(indices));
    std::memcpy(rows.data(), plan.bytes.data() + header.row_offset, sizeof(rows));
    ASSERT_TRUE(std::is_sorted(indices.begin(), indices.end()));
    ASSERT_EQ(indices.back(), rows.size());
    std::array<int32_t, 2> cubes{-1, -1}, vectors{-1, -1};
    for (uint32_t worker = 0; worker < header.worker_count; ++worker) {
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

    uint64_t replay = 0;
    ASSERT_TRUE(evaluate_static_calendar(inputs, 2, plan, durations, &replay));
    EXPECT_EQ(replay, 14);  // Predecessor 5, slowest co-starting role 7, successor 2.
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
    ASSERT_TRUE(build_static_calendar(inputs, 1, costs, &windowed, CalendarBlockOrder::SUBMISSION, 3));

    uint64_t earliest_cycles = 0;
    uint64_t windowed_cycles = 0;
    ASSERT_TRUE(evaluate_static_calendar(inputs, 1, earliest, costs, &earliest_cycles));
    ASSERT_TRUE(evaluate_static_calendar(inputs, 1, windowed, costs, &windowed_cycles));
    EXPECT_EQ(earliest_cycles, 12U);
    EXPECT_EQ(windowed_cycles, 9U);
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
    ASSERT_TRUE(build_static_calendar(inputs, 1, costs, &windowed, CalendarBlockOrder::SUBMISSION, 3));
    ASSERT_TRUE(build_static_calendar(
        inputs, 1, costs, &filled, CalendarBlockOrder::SUBMISSION, 3, CalendarPriority::LONGEST_ROW, true
    ));

    uint64_t windowed_cycles = 0;
    uint64_t filled_cycles = 0;
    ASSERT_TRUE(evaluate_static_calendar(inputs, 1, windowed, costs, &windowed_cycles));
    ASSERT_TRUE(evaluate_static_calendar(inputs, 1, filled, costs, &filled_cycles));
    EXPECT_EQ(windowed_cycles, 10U);
    EXPECT_EQ(filled_cycles, 9U);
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
    ASSERT_TRUE(build_static_calendar(
        inputs, 1, costs, &whole_task, CalendarBlockOrder::SUBMISSION, 0, CalendarPriority::WORK_AND_WAIT
    ));

    uint64_t longest_row_cycles = 0;
    uint64_t whole_task_cycles = 0;
    ASSERT_TRUE(evaluate_static_calendar(inputs, 1, longest_row, costs, &longest_row_cycles));
    ASSERT_TRUE(evaluate_static_calendar(inputs, 1, whole_task, costs, &whole_task_cycles));
    EXPECT_EQ(longest_row_cycles, 15U);
    EXPECT_EQ(whole_task_cycles, 14U);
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
    uint64_t cold_cycles = 0;
    ASSERT_TRUE(evaluate_static_calendar(inputs, 1, cold, durations, &cold_cycles));
    EXPECT_EQ(cold_cycles, 22);  // Cold Cube order runs both tasks before Vector can start.

    CalendarPlan measured;
    ASSERT_TRUE(build_static_calendar(inputs, 1, durations, &measured));
    uint64_t measured_cycles = 0;
    ASSERT_TRUE(evaluate_static_calendar(inputs, 1, measured, durations, &measured_cycles));
    EXPECT_EQ(measured_cycles, 17);  // Vector overlaps the shorter Cube task.
    EXPECT_EQ(measured.logical_row_by_packed.front(), 1);
    EXPECT_EQ(measured.predicted_cycles, measured_cycles);

    constexpr uint64_t one_us_cycles = 1000;
    ASSERT_TRUE(evaluate_static_calendar(inputs, 1, cold, durations, &cold_cycles, one_us_cycles));
    ASSERT_TRUE(evaluate_static_calendar(inputs, 1, measured, durations, &measured_cycles, one_us_cycles));
    EXPECT_EQ(cold_cycles, 2022U);      // Cube handoff followed by the Vector dependency.
    EXPECT_EQ(measured_cycles, 1017U);  // The Cube and Vector successors can overlap.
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
    trace.write({200, uint64_t{UINT32_MAX} + 300, 42, static_cast<uint32_t>(ProfilePhase::BindContext), 7});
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
    trace.write({100, 200, 42, static_cast<uint32_t>(ProfilePhase::BindContext), 1});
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
