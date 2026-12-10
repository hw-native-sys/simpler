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

// Use the same translation-unit policy as the device's task_profiled.cpp.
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

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <memory>
#include <thread>
#include <vector>

namespace {
using namespace simpler::percounter;
using Kind = PercounterTaskEventKind;

struct ProfiledLane {
    PercounterProfileBuffer profile{};
    std::vector<PercounterL2TaskTiming> records;
    std::vector<PercounterTaskEvent> events;
    uint32_t task_count{0};
    uint32_t dropped{0};
    alignas(32) uint32_t lifecycle{0};
    alignas(32) uint32_t done{0};
    DispatchPayload arguments{};
    LaneConfig cfg{};

    ProfiledLane(
        PercounterControl &control, PercounterSsbufRegion &cluster, uint32_t lane, uint32_t rows, uint32_t slots
    ) :
        records(rows),
        events(slots) {
        cfg.control = &control;
        cfg.lifecycle_notify = &lifecycle;
        cfg.cluster_lane = static_cast<int32_t>(lane);
        cfg.cluster_count = 1;
        cfg.aiv_per_cluster = 2;
        cfg.bind_ssbuf(&cluster);
        profile.task_capacity = rows;
        cfg.profile_buffer = &profile;
        cfg.profile_level = 2;
        cfg.profile_task_count = &task_count;
        cfg.task_dropped = &dropped;
        cfg.task_records = reinterpret_cast<PercounterTaskTiming *>(records.data());
        cfg.task_events = events.data();
        cfg.task_event_capacity = slots;
    }

    const PercounterTaskEvent *event(Kind kind) const {
        const auto end = events.begin() + cfg.task_event_count;
        const auto it = std::find_if(events.begin(), end, [&](const auto &value) {
            return value.kind == kind;
        });
        return it == end ? nullptr : &*it;
    }
};

template <uint32_t Rows>
struct Program {
    CalendarRangeHeader header{};
    std::array<CalendarExecutionRow, Rows> rows{};
    CalendarDispatch dispatch{};
    CalendarExecutionExtra extra{};
    CalendarLocalJoin join{};
    CalendarWait wait{};
    CalendarLane lane{offsetof(Program, rows), Rows, Rows, 0, 0, 0, 0};

    explicit Program(ProfiledLane &worker, uint32_t task_id = 0) {
        dispatch.kernel_entry = reinterpret_cast<uint64_t>(+[](int64_t *args) {
            ++args[0];
        });
        dispatch.args_address = reinterpret_cast<uint64_t>(&worker.arguments);
        dispatch.done_add_cmd = percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&worker.done));
        dispatch.extra_offset = offsetof(Program, extra);
        dispatch.profile_task_id = task_id;
        extra.task_id = task_id;
        for (uint32_t i = 0; i < Rows; ++i)
            rows[i] = {offsetof(Program, dispatch), 0, static_cast<uint16_t>(i), static_cast<uint16_t>(Rows), 0, 0};
    }

    template <bool CheckDefer = false>
    bool run(ProfiledLane &worker, CalendarSyncState &boundaries) {
        return percounter_calendar_execute_lane<CheckDefer, true>(
            worker.cfg, reinterpret_cast<const uint8_t *>(this), sizeof(*this), lane, boundaries
        );
    }
};

TEST(CalendarProfileEvents, LongLaneUsesCompactCompletionAndDoesNotSpendSlotsOnFilteredEvents) {
    constexpr uint32_t rows = 7000;
    constexpr uint32_t event_capacity = 2048 * 12;
    PercounterControl control{};
    PercounterSsbufRegion cluster{};
    ProfiledLane worker(control, cluster, 0, rows, event_capacity);
    auto program = std::make_unique<Program<rows>>(worker, 6);
    CalendarSyncState boundaries{};
    ASSERT_TRUE(program->run(worker, boundaries));
    EXPECT_EQ(control.lane_error, 0U);
    EXPECT_EQ(worker.arguments.args[0], rows);
    EXPECT_EQ(worker.done, rows);
    EXPECT_EQ(worker.task_count, rows);
    EXPECT_EQ(worker.dropped, 0U);
    EXPECT_EQ(worker.cfg.task_event_dropped, 0U);
    for (auto kind :
         {Kind::RowBegin, Kind::InputsReady, Kind::MixReleaseObserved, Kind::Ready, Kind::LocalRetired,
          Kind::CompletionIssue})
        EXPECT_EQ(worker.event(kind), nullptr);
    for (uint32_t i = 0; i < rows; ++i) {
        const auto &row = worker.records[i];
        EXPECT_EQ(row.timing.l2_row_index, i);
        EXPECT_EQ(percounter_order_task_id(row.timing.entry), 6);
        EXPECT_EQ(percounter_order_block_idx(row.timing.entry), i);
        EXPECT_GT(row.l2_row_begin, 0U);
        EXPECT_LE(row.l2_row_begin, row.timing.dispatch);
        // The kernel-return issue encodes its timestamp, call site and DONE contribution.
        EXPECT_EQ(row.completion_event & 3U, 3U);
        EXPECT_GE(row.completion_event >> 2, row.timing.kernel_end);
    }
}

TEST(CalendarProfileEvents, MixMemberWaitsRetainLeaderPeerMaskAndFollowerReleaseObservation) {
    PercounterControl control{};
    PercounterSsbufRegion cluster{};
    ProfiledLane cube(control, cluster, 0, 1, 16);
    ProfiledLane vector0(control, cluster, 1, 1, 16);
    ProfiledLane vector1(control, cluster, 2, 1, 16);
    Program<1> programs[]{Program<1>(cube, 4), Program<1>(vector0, 4), Program<1>(vector1, 4)};
    ProfiledLane *workers[]{&cube, &vector0, &vector1};
    std::array<bool, 3> succeeded{};
    std::array<std::thread, 3> threads;
    for (uint32_t lane = 0; lane < 3; ++lane) {
        auto &program = programs[lane];
        program.join = {{1, 1, 1}, 0};
        program.rows[0].mix_delta = offsetof(Program<1>, join);
        program.rows[0].flags = static_cast<uint16_t>(lane);
        threads[lane] = std::thread([&, lane] {
            CalendarSyncState boundaries{};
            succeeded[lane] = programs[lane].run(*workers[lane], boundaries);
        });
    }
    for (auto &thread : threads)
        thread.join();
    ASSERT_TRUE(std::all_of(succeeded.begin(), succeeded.end(), [](bool ok) {
        return ok;
    }));
    EXPECT_EQ(control.lane_error, 0U);
    const auto *arrival = cube.event(Kind::HandoffMixArrival);
    ASSERT_NE(arrival, nullptr);
    EXPECT_EQ(arrival->wait_detail, 0b110U);
    EXPECT_EQ(percounter_order_task_id(arrival->entry), 4);
    EXPECT_GT(arrival->cycles, 0U);
    EXPECT_GE(arrival->detail, arrival->cycles);
    for (auto *follower : {&vector0, &vector1}) {
        ASSERT_EQ(follower->task_count, 1U);
        const auto &timing = follower->records[0];
        EXPECT_EQ(timing.wait.detail & WAIT_SOURCE_MASK, static_cast<uint32_t>(PercounterWaitSource::MixRelease));
        EXPECT_GT(timing.wait.begin, 0U);
        EXPECT_GE(timing.wait.ready, timing.wait.begin);
        EXPECT_LE(timing.wait.ready, timing.timing.dispatch);
        EXPECT_EQ(follower->event(Kind::MixReleaseObserved), nullptr);
    }
}

TEST(CalendarProfileEvents, PredicatedSkipPublishesItsInputWaitWithoutKernelTiming) {
    PercounterControl control{};
    PercounterSsbufRegion cluster{};
    ProfiledLane worker(control, cluster, 0, 1, 16);
    Program<1> program(worker, 5);
    alignas(32) uint32_t input = 1;
    int32_t operand = 0;
    SchedulerDispatchPredicate predicate{reinterpret_cast<uint64_t>(&operand), 1, sizeof(operand), 1};
    program.extra.predicate_address = reinterpret_cast<uint64_t>(&predicate);
    program.rows[0].flags = CALENDAR_EXEC_PREDICATE;
    program.rows[0].wait_count = 1;
    program.wait = {reinterpret_cast<uint64_t>(&input) | CALENDAR_WAIT_NOTIFY, 1};
    program.dispatch.waits_offset = offsetof(Program<1>, wait);
    CalendarSyncState boundaries{};
    ASSERT_TRUE(program.run(worker, boundaries));
    EXPECT_EQ(control.lane_error, 0U);
    EXPECT_EQ(worker.arguments.args[0], 0);
    EXPECT_EQ(worker.done, 1U);
    EXPECT_EQ(worker.task_count, 0U);
    const auto *wait = worker.event(Kind::SkippedRowWait);
    const auto *completion = worker.event(Kind::CompletionIssue);
    ASSERT_NE(wait, nullptr);
    ASSERT_NE(completion, nullptr);
    EXPECT_EQ(wait + 1, completion);
    EXPECT_EQ(wait->entry, completion->entry);
    EXPECT_EQ(percounter_order_task_id(wait->entry), 5);
    EXPECT_EQ(wait->wait_detail & WAIT_SOURCE_MASK, static_cast<uint32_t>(PercounterWaitSource::DirectCounter));
    EXPECT_GT(wait->cycles, 0U);
    EXPECT_GE(wait->detail, wait->cycles);
    EXPECT_GE(completion->cycles, wait->detail);
}

TEST(CalendarProfileEvents, DeferredExitWaitIsAttributedToTheFollowingBoundary) {
    PercounterControl control{};
    PercounterSsbufRegion cluster{};
    ProfiledLane worker(control, cluster, 0, 1, 32);
    uint32_t signal = 0;
    PercounterCounter counter{};
    pto2::resident::AsyncGroupData scratch{};
    DeferredCompletionEntry registration{};
    std::array<PercounterAsyncCompletion, 1> groups{};
    worker.cfg.counters = &counter;
    worker.cfg.task_count = 1;
    worker.cfg.async_group = &scratch;
    worker.cfg.async_entries = &registration;
    worker.cfg.async_completions = groups.data();
    worker.cfg.async_completion_capacity = groups.size();
    const uint64_t completion_address = reinterpret_cast<uint64_t>(&worker.done);
    counter.completion_notify_address = completion_address;
    counter.calendar_defer_bit = 1U << 24;
    counter.completion_notify_target = 1;
    scratch.count = 1;
    registration.addr = reinterpret_cast<uint64_t>(&signal);
    registration.expected_value = 1;
    registration.engine = COMPLETION_ENGINE_SDMA;
    registration.completion_type = COMPLETION_TYPE_COUNTER;

    Program<1> program(worker);
    bool deferred = false;
    ASSERT_TRUE(percounter_calendar_seal(worker.cfg, &program.extra, nullptr, 0, false, &deferred));
    ASSERT_TRUE(deferred);
    program.rows[0] = {offsetof(Program<1>, wait), 1, 0, 0, 1, CALENDAR_EXEC_SYNC_ALL};
    program.wait = {completion_address | CALENDAR_WAIT_DEFER, (uint64_t{24} << 24) | 1};
    program.lane.business_end = 0;
    uint64_t arrivals = 2;
    CalendarSyncState boundaries{1};
    boundaries.participants = 3;
    boundaries.arrivals = &arrivals;
    bool waited = false;
    auto settle = std::thread([&] {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
        while (percounter_gm_read(groups[0].calendar_defer_owner) == 0 && std::chrono::steady_clock::now() < deadline)
            std::this_thread::yield();
        waited = percounter_gm_read(groups[0].calendar_defer_owner) != 0;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        percounter_gm_store(signal, uint32_t{1});
    });
    const bool ran = program.run<true>(worker, boundaries);
    settle.join();
    ASSERT_TRUE(ran);
    ASSERT_TRUE(waited);
    EXPECT_EQ(control.async_settled, 1U);
    EXPECT_EQ(arrivals, 3U);
    const auto *wait = worker.event(Kind::CalendarExitWait);
    const auto *issued = worker.event(Kind::SyncAllIssued);
    ASSERT_NE(wait, nullptr);
    ASSERT_NE(issued, nullptr);
    EXPECT_EQ(wait->entry, 1U);
    EXPECT_EQ(issued->entry, wait->entry);
    EXPECT_GT(wait->detail, wait->cycles);
    EXPECT_GE(issued->cycles, wait->detail);
}

}  // namespace
