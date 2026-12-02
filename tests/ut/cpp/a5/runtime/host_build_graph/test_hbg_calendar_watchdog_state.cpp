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

#include "calendar_watchdog_state.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace {
using namespace simpler::percounter;

struct CalendarWatchdogStateTest : testing::Test {
    struct Calendar {
        CalendarRangeHeader header{};
        uint32_t worker_ranges[4]{0, 1, 2, 3};
        CalendarRange ranges[3]{};
        CalendarExecutionRow rows[2]{};
        CalendarDispatch dispatch[2]{};
        CalendarExecutionExtra extras[2]{};
        CalendarWait waits[1]{};
        uint64_t notify_slots[2]{};
        CalendarRowProgress progress[4]{};
        uint64_t phase_lock{1};
        uint64_t choices[3]{0, calendar_collective_choice(1, CalendarChoiceStage::Arrived), 2};
        CalendarCollective collective{};
        CalendarCollectiveMember members[3]{};
    };

    struct Image {
        PercounterControl control{};
        PercounterCounter counters[513]{};
        UrmaRunBinding binding{};
        PercounterAsyncCompletion group{};
        Calendar calendar{};
    } image;
    alignas(32) uint32_t notification_a{4};
    alignas(32) uint32_t notification_b{2};
    uint32_t reads{0};

    static uint64_t addr(const void *p) { return reinterpret_cast<uintptr_t>(p); }

    void SetUp() override {
        auto &control = image.control;
        control.image_bytes = sizeof(Image);
        control.calendar_offset = offsetof(Image, calendar);
        control.counters_offset = offsetof(Image, counters);
        control.table_task_count = 3;
        control.urma = {offsetof(Image, binding), 1};
        control.async_completions_offset = offsetof(Image, group);
        control.async_completion_capacity = 1;

        auto &calendar = image.calendar;
        calendar.header.worker_count = 3;
        calendar.header.worker_index_offset = offsetof(Calendar, worker_ranges);
        calendar.header.range_offset = offsetof(Calendar, ranges);
        calendar.header.range_count = 3;
        calendar.header.notify_slots_offset = offsetof(Calendar, notify_slots);
        calendar.header.notify_slots_count = 2;
        calendar.notify_slots[0] = addr(&notification_a);
        calendar.notify_slots[1] = addr(&notification_b);
        image.counters[0].completion_notify_address = calendar.notify_slots[0];
        image.counters[0].completion_notify_target = 4;
        image.counters[1].completion_notify_address = calendar.notify_slots[0];
        image.counters[1].completion_notify_target = 5;

        calendar.rows[0].wait_count = 1;
        calendar.rows[1].dispatch_offset = sizeof(CalendarDispatch);
        calendar.dispatch[0].waits_offset = offsetof(Calendar, waits) - offsetof(Calendar, dispatch);
        calendar.dispatch[0].extra_offset = offsetof(Calendar, extras) - offsetof(Calendar, dispatch);
        calendar.dispatch[1].extra_offset = calendar.dispatch[0].extra_offset + sizeof(CalendarExecutionExtra);
        calendar.extras[0].task_id = 1;
        calendar.extras[1].task_id = 2;
        calendar.waits[0] = {calendar.notify_slots[1] | CALENDAR_WAIT_NOTIFY, 3};
        calendar.collective = {0, CALENDAR_COLLECTIVE_RESERVED, offsetof(Calendar, members), 3};
        for (uint32_t worker = 0; worker < 3; ++worker) {
            auto &range = calendar.ranges[worker];
            range.rows_offset = offsetof(Calendar, rows) + (worker == 1 ? sizeof(CalendarExecutionRow) : 0);
            range.row_count = worker == 1 ? 1 : 2;
            range.binding_offset = offsetof(Calendar, dispatch);
            range.progress_offset = offsetof(Calendar, progress);
            range.collective_lock_offset = offsetof(Calendar, phase_lock);
            range.collective_choice_offset = offsetof(Calendar, choices) + worker * sizeof(uint64_t);
            calendar.members[worker] = {range.collective_choice_offset, worker == 1 ? 1U : 2U};
        }
        calendar.progress[1].collective_offset = offsetof(Calendar, collective);
    }

    UrmaWatchdogSnapshot capture() {
        auto snapshot = capture_urma_watchdog_snapshot(image.control);
        capture_stalled_calendar(image.control, snapshot, [&](uint64_t address) {
            ++reads;
            EXPECT_TRUE(address == addr(&notification_a) || address == addr(&notification_b));
            return address == addr(&notification_a) ? notification_a : notification_b;
        });
        return snapshot;
    }

    CalendarWatchdogState decode(const UrmaWatchdogSnapshot &snapshot) {
        EXPECT_TRUE(snapshot.header.flags & URMA_WATCHDOG_CALENDAR);
        CalendarWatchdogState state{};
        std::memcpy(&state, snapshot.body, sizeof(state));
        return state;
    }
};

TEST_F(CalendarWatchdogStateTest, SamplesCounterActualWaitAndNextScheduledCollective) {
    const auto snapshot = capture();
    const auto state = decode(snapshot);
    EXPECT_EQ(
        state.flags, CALENDAR_WATCHDOG_TASK | CALENDAR_WATCHDOG_ROW | CALENDAR_WATCHDOG_WAIT |
                         CALENDAR_WATCHDOG_COLLECTIVE | CALENDAR_WATCHDOG_NEXT_ROW
    );
    EXPECT_EQ(state.counters_examined, 2u);
    EXPECT_EQ(state.task, 1u);
    EXPECT_EQ(state.observed, 4u);
    EXPECT_EQ(state.target, 5u);
    EXPECT_EQ(state.worker, 0u);
    EXPECT_EQ(state.row, 0u);
    EXPECT_EQ(state.wait_observed, 2u);
    EXPECT_EQ(state.wait_target, 3u);
    EXPECT_EQ(state.wait_task, UINT32_MAX);
    EXPECT_EQ(state.collective_task, 2u);
    EXPECT_EQ(state.collective_row, 1u);
    EXPECT_EQ(state.inputs_remaining, 0u);
    EXPECT_EQ(state.collective_stage, CALENDAR_COLLECTIVE_RESERVED);
    EXPECT_EQ(state.phase_lock, 1u);
    EXPECT_EQ(state.choices_empty, 1u);
    EXPECT_EQ(state.choices_this, 2u);
    EXPECT_EQ(state.choices_other, 0u);
    EXPECT_EQ(state.choices_arrived, 1u);
    EXPECT_EQ(state.choices_granted, 1u);
    EXPECT_EQ(state.unarrived_worker, 2u);
    EXPECT_EQ(state.unarrived_row, 1u);
    EXPECT_EQ(reads, 2u);

    testing::internal::CaptureStderr();
    EXPECT_TRUE(log_urma_watchdog_payload(&snapshot, sizeof(snapshot)));
    const auto log = testing::internal::GetCapturedStderr();
    EXPECT_NE(log.find("collective=next-scheduled-row task=2"), std::string::npos);
}

TEST_F(CalendarWatchdogStateTest, ClassifiesChoiceForAnotherRow) {
    image.calendar.choices[2] = 1;
    const auto state = decode(capture());
    EXPECT_EQ(state.choices_empty, 1u);
    EXPECT_EQ(state.choices_this, 1u);
    EXPECT_EQ(state.choices_other, 1u);
    EXPECT_EQ(state.unarrived_choice_offset, 0u);
}

TEST_F(CalendarWatchdogStateTest, DistinguishesTheUnarrivedMemberFromTheLocatedRow) {
    auto &calendar = image.calendar;
    calendar.choices[0] = calendar_collective_choice(2, CalendarChoiceStage::Arrived);
    calendar.choices[1] = calendar_collective_choice(1, CalendarChoiceStage::Reserved);
    calendar.choices[2] = calendar_collective_choice(2, CalendarChoiceStage::Arrived);
    const auto waiting = decode(capture());
    EXPECT_EQ(waiting.worker, 0u);
    EXPECT_EQ(waiting.choices_this, 3u);
    EXPECT_EQ(waiting.choices_arrived, 2u);
    EXPECT_EQ(waiting.choices_reserved, 1u);
    EXPECT_EQ(waiting.unarrived_worker, 1u);
    EXPECT_EQ(waiting.unarrived_row, 0u);
    EXPECT_EQ(waiting.unarrived_choice_offset, calendar.members[1].choice_offset);

    calendar.collective.stage = CALENDAR_COLLECTIVE_RELEASED;
    for (uint32_t i = 0; i < 3; ++i)
        calendar.choices[i] = calendar_collective_choice(calendar.members[i].row, CalendarChoiceStage::Released);
    const auto released = decode(capture());
    EXPECT_EQ(released.collective_stage, CALENDAR_COLLECTIVE_RELEASED);
    EXPECT_EQ(released.choices_released, 3u);
    EXPECT_EQ(released.unarrived_choice_offset, 0u);
}

TEST_F(CalendarWatchdogStateTest, RunsOnlyForSettledUrma) {
    image.control.urma.count = 0;
    EXPECT_EQ(capture().header.flags, URMA_WATCHDOG_SAMPLED);
    image.control.urma.count = 1;
    image.control.async_registered = 1;
    EXPECT_EQ(capture().header.flags, URMA_WATCHDOG_SAMPLED);
    EXPECT_EQ(reads, 0u);
}

TEST_F(CalendarWatchdogStateTest, RefusesOutOfImageMetadata) {
    image.control.counters_offset = image.control.image_bytes;
    const auto state = decode(capture());
    EXPECT_EQ(state.flags, CALENDAR_WATCHDOG_INVALID);
    EXPECT_EQ(reads, 0u);
}

TEST_F(CalendarWatchdogStateTest, LeavesTaskUnknownWhenNoNotificationTableExists) {
    image.calendar.header.notify_slots_count = 0;
    image.calendar.header.notify_slots_offset = 0;
    const auto state = decode(capture());
    EXPECT_EQ(state.flags, 0u);
    EXPECT_EQ(state.counters_examined, 0u);
    EXPECT_EQ(reads, 0u);
}

TEST_F(CalendarWatchdogStateTest, ReadsOnlyVerifiedSetSlots) {
    image.counters[0].completion_notify_address = 0x100;
    image.counters[1].completion_notify_address = addr(&notification_a) + 8;
    const auto state = decode(capture());
    EXPECT_EQ(state.flags, CALENDAR_WATCHDOG_INVALID);
    EXPECT_EQ(reads, 0u);
}

TEST_F(CalendarWatchdogStateTest, ReportsScanCapAndDoesNotClaimCounterBeyondIt) {
    image.control.table_task_count = 513;
    image.counters[1].completion_notify_target = 4;
    image.counters[512] = {addr(&notification_b), 0, 3, 0, {}, 0, 0};
    const auto state = decode(capture());
    EXPECT_EQ(state.flags, CALENDAR_WATCHDOG_COUNTERS_CAPPED);
    EXPECT_EQ(state.counters_examined, 512u);
    EXPECT_EQ(reads, 1u);
}

TEST_F(CalendarWatchdogStateTest, KeepsTaskWhenRowsOrMembersAreInvalid) {
    image.calendar.ranges[0].rows_offset = image.calendar.ranges[2].rows_offset = UINT32_MAX;
    auto state = decode(capture());
    EXPECT_EQ(state.flags, CALENDAR_WATCHDOG_INVALID | CALENDAR_WATCHDOG_TASK);
    EXPECT_EQ(state.task, 1u);

    image.calendar.ranges[0].rows_offset = image.calendar.ranges[2].rows_offset = offsetof(Calendar, rows);
    image.calendar.members[1].choice_offset = UINT32_MAX;
    state = decode(capture());
    EXPECT_TRUE(state.flags & CALENDAR_WATCHDOG_TASK);
    EXPECT_TRUE(state.flags & CALENDAR_WATCHDOG_ROW);
    EXPECT_TRUE(state.flags & CALENDAR_WATCHDOG_INVALID);
    EXPECT_FALSE(state.flags & CALENDAR_WATCHDOG_COLLECTIVE);
}

TEST_F(CalendarWatchdogStateTest, RefusesAnExtraThatAliasesTheDispatchTable) {
    notification_a = 2;
    image.calendar.dispatch[0].extra_offset = 0;
    const auto state = decode(capture());
    EXPECT_EQ(state.task, 0u);
    EXPECT_EQ(state.flags, CALENDAR_WATCHDOG_TASK | CALENDAR_WATCHDOG_INVALID);
}

TEST(CalendarWatchdogRowSearch, FindsTheLateWorkerPrefixWithinTheSharedRowBudget) {
    struct Calendar {
        CalendarRangeHeader header{};
        uint32_t worker_ranges[10]{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        CalendarRange ranges[9]{};
        CalendarExecutionRow early_rows[514]{};
        CalendarExecutionRow late_rows[514]{};
        CalendarDispatch dispatch[2]{};
        CalendarExecutionExtra extras[2]{};
        uint64_t slot{};
    };
    struct Image {
        PercounterControl control{};
        PercounterCounter counter{};
        UrmaRunBinding binding{};
        Calendar calendar{};
    } image;
    auto &control = image.control;
    control.image_bytes = sizeof(Image);
    control.calendar_offset = offsetof(Image, calendar);
    control.counters_offset = offsetof(Image, counter);
    control.table_task_count = 1;
    control.urma = {offsetof(Image, binding), 1};
    auto &calendar = image.calendar;
    calendar.header.worker_count = 9;
    calendar.header.worker_index_offset = offsetof(Calendar, worker_ranges);
    calendar.header.range_count = 9;
    calendar.header.range_offset = offsetof(Calendar, ranges);
    calendar.header.notify_slots_count = 1;
    calendar.header.notify_slots_offset = offsetof(Calendar, slot);
    calendar.slot = 0x1000;
    image.counter.completion_notify_address = calendar.slot;
    image.counter.completion_notify_target = 1;
    for (uint32_t worker = 0; worker < 9; ++worker) {
        auto &range = calendar.ranges[worker];
        range.rows_offset = worker == 8 ? offsetof(Calendar, late_rows) : offsetof(Calendar, early_rows);
        range.row_count = 514;
        range.binding_offset = offsetof(Calendar, dispatch);
    }
    calendar.dispatch[0].extra_offset = offsetof(Calendar, extras) - offsetof(Calendar, dispatch);
    calendar.dispatch[1].extra_offset = calendar.dispatch[0].extra_offset + sizeof(CalendarExecutionExtra);
    calendar.extras[0].task_id = 1;
    calendar.late_rows[20].dispatch_offset = sizeof(CalendarDispatch);
    const auto capture = [&] {
        auto snapshot = capture_urma_watchdog_snapshot(control);
        capture_stalled_calendar(control, snapshot, [&](uint64_t address) {
            EXPECT_EQ(address, calendar.slot);
            return 0u;
        });
        EXPECT_TRUE(snapshot.header.flags & URMA_WATCHDOG_CALENDAR);
        CalendarWatchdogState state{};
        std::memcpy(&state, snapshot.body, sizeof(state));
        return state;
    };

    const auto prefix = capture();
    EXPECT_EQ(prefix.flags, CALENDAR_WATCHDOG_TASK | CALENDAR_WATCHDOG_ROW);
    EXPECT_EQ(prefix.worker, 8u);
    EXPECT_EQ(prefix.row, 20u);

    // Even the balanced search stops after 4096 rows.
    calendar.late_rows[20].dispatch_offset = 0;
    calendar.late_rows[500].dispatch_offset = sizeof(CalendarDispatch);
    const auto outside_budget = capture();
    EXPECT_EQ(outside_budget.flags, CALENDAR_WATCHDOG_TASK | CALENDAR_WATCHDOG_ROWS_CAPPED);
}

TEST(CalendarWatchdogRowSearch, FindsUnarrivedWorkerAfterRangeCompaction) {
    constexpr uint32_t workers = 64;
    constexpr uint32_t ranges_per_worker = 3;
    constexpr uint32_t absent = workers - 1;
    static_assert(absent * ranges_per_worker >= calendar_watchdog_detail::RANGE_LIMIT);

    struct Calendar {
        CalendarRangeHeader header{};
        uint32_t worker_ranges[workers + 1]{};
        CalendarRange ranges[workers * ranges_per_worker]{};
        CalendarExecutionRow filler{};
        CalendarExecutionRow waiting_lane[3]{};
        CalendarExecutionRow collective_row{};
        CalendarDispatch dispatch[3]{};
        CalendarExecutionExtra extras[3]{};
        CalendarRowProgress progress[workers][3]{};
        CalendarCollective collective{};
        CalendarCollectiveMember members[workers]{};
        uint64_t choices[workers]{};
        uint64_t phase_lock{};
        uint64_t slot{0x1000};
    };
    struct Image {
        PercounterControl control{};
        PercounterCounter counter{};
        UrmaRunBinding binding{};
        Calendar calendar{};
    } image;
    auto &control = image.control;
    control.image_bytes = sizeof(Image);
    control.calendar_offset = offsetof(Image, calendar);
    control.counters_offset = offsetof(Image, counter);
    control.table_task_count = 1;
    control.urma = {offsetof(Image, binding), 1};
    auto &calendar = image.calendar;
    calendar.header.worker_count = workers;
    calendar.header.worker_index_offset = offsetof(Calendar, worker_ranges);
    calendar.header.range_count = workers * ranges_per_worker;
    calendar.header.range_offset = offsetof(Calendar, ranges);
    calendar.header.notify_slots_count = 1;
    calendar.header.notify_slots_offset = offsetof(Calendar, slot);
    image.counter.completion_notify_address = calendar.slot;
    image.counter.completion_notify_target = 1;
    for (uint32_t kind = 0; kind < 3; ++kind) {
        calendar.dispatch[kind].extra_offset =
            offsetof(Calendar, extras) - offsetof(Calendar, dispatch) + kind * sizeof(CalendarExecutionExtra);
    }
    calendar.extras[0].task_id = 1;
    calendar.extras[2].task_id = 2;
    calendar.waiting_lane[1].dispatch_offset = sizeof(CalendarDispatch);
    calendar.waiting_lane[2].dispatch_offset = calendar.collective_row.dispatch_offset = 2 * sizeof(CalendarDispatch);
    calendar.collective = {0, CALENDAR_COLLECTIVE_RESERVED, offsetof(Calendar, members), workers};
    for (uint32_t worker = 0; worker < workers; ++worker) {
        const uint32_t first_range = worker * ranges_per_worker;
        calendar.worker_ranges[worker] = first_range;
        for (uint32_t ordinal = 0; ordinal < ranges_per_worker; ++ordinal) {
            auto &range = calendar.ranges[first_range + ordinal];
            range.rows_offset = offsetof(Calendar, filler);
            range.row_count = 1;
            range.binding_offset = offsetof(Calendar, dispatch);
        }
        auto &range = calendar.ranges[first_range];
        const uint32_t member_row = worker == 0 ? 3 : 1;
        range.rows_offset = worker == 0 ? offsetof(Calendar, waiting_lane) : offsetof(Calendar, collective_row);
        range.row_count = member_row;
        range.progress_offset = offsetof(Calendar, progress) + worker * sizeof(calendar.progress[worker]);
        range.collective_lock_offset = offsetof(Calendar, phase_lock);
        range.collective_choice_offset = offsetof(Calendar, choices) + worker * sizeof(uint64_t);
        calendar.progress[worker][member_row - 1].collective_offset = offsetof(Calendar, collective);
        calendar.members[worker] = {range.collective_choice_offset, member_row};
        calendar.choices[worker] = calendar_collective_choice(
            member_row, worker == absent ? CalendarChoiceStage::Granted : CalendarChoiceStage::Arrived
        );
    }
    calendar.worker_ranges[workers] = calendar.header.range_count;

    auto snapshot = capture_urma_watchdog_snapshot(control);
    capture_stalled_calendar(control, snapshot, [&](uint64_t address) {
        EXPECT_EQ(address, calendar.slot);
        return 0u;
    });
    ASSERT_TRUE(snapshot.header.flags & URMA_WATCHDOG_CALENDAR);
    CalendarWatchdogState state{};
    std::memcpy(&state, snapshot.body, sizeof(state));
    EXPECT_EQ(
        state.flags, CALENDAR_WATCHDOG_TASK | CALENDAR_WATCHDOG_ROW | CALENDAR_WATCHDOG_COLLECTIVE |
                         CALENDAR_WATCHDOG_NEXT_ROW | CALENDAR_WATCHDOG_ROWS_CAPPED
    );
    EXPECT_EQ(state.worker, 0u);
    EXPECT_EQ(state.row, 1u);
    EXPECT_EQ(state.choices_arrived, workers - 1);
    EXPECT_EQ(state.choices_granted, 1u);
    EXPECT_EQ(state.unarrived_choice_offset, calendar.members[absent].choice_offset);
    EXPECT_EQ(state.unarrived_row, 0u);
    EXPECT_EQ(state.unarrived_worker, absent);
}

TEST_F(CalendarWatchdogStateTest, ReadsQueueStateFromTheFirstTokenOfASettledGroup) {
    struct QueueTables {
        pto::comm::urma::UrmaInfo info{};
        pto::comm::urma::UrmaWQCtx sq[2]{};
        pto::comm::urma::UrmaCqCtx cq[2]{};
    } queue;
    uint32_t head = 8, sq_tail = 7, cq_tail = 7;
    queue.info.layout = pto::comm::urma::UrmaLayout::PER_PEER;
    queue.info.rankCount = queue.info.jettyCount = 2;
    queue.info.rowsPerPeer = queue.info.jettiesPerCore = 1;
    queue.info.sqPtr = addr(queue.sq);
    queue.info.scqPtr = addr(queue.cq);
    queue.sq[1].depth = queue.cq[1].depth = 8;
    queue.sq[1].headAddr = addr(&head);
    queue.sq[1].tailAddr = addr(&sq_tail);
    queue.sq[1].submittedWqeCount = 8;
    queue.cq[1].tailAddr = addr(&cq_tail);
    queue.cq[1].cqeShiftSize = 6;
    // These are deliberately unusable. Queue position sampling does not read CQEs or doorbells.
    queue.cq[1].bufAddr = 64;
    queue.cq[1].dbAddr = queue.sq[1].dbAddr = 1;
    image.binding = {addr(&queue), sizeof(queue), 0, 0, 1, 2, 1};
    image.control.async_registered = image.control.async_settled = 1;
    image.group.calendar_defer_owner = UINT64_MAX;
    image.group.completion_add_cmd = 1;
    image.group.urma_sender_plus_one = 1;
    image.group.entries[0] = {
        (uint64_t{1} << 32) | 7, addr(&queue), 7, COMPLETION_ENGINE_URMA, COMPLETION_TYPE_URMA_EVENT_HANDLE, 0
    };

    const auto state = decode(capture());
    EXPECT_TRUE(state.flags & CALENDAR_WATCHDOG_SETTLED_TOKEN);
    EXPECT_TRUE(state.flags & CALENDAR_WATCHDOG_SETTLED_QUEUE);
    EXPECT_EQ(state.settled_group, 1u);
    EXPECT_EQ(state.settled_row, 1u);
    EXPECT_EQ(state.settled_target_bb, 7u);
    EXPECT_EQ(state.settled_target_cqe, 7u);
    EXPECT_EQ(state.sq_head, 8u);
    EXPECT_EQ(state.sq_tail, 7u);
    EXPECT_EQ(state.submitted_cqe, 8u);
    EXPECT_EQ(state.cq_tail, 7u);
    EXPECT_EQ(head, 8u);
    EXPECT_EQ(sq_tail, 7u);
    EXPECT_EQ(cq_tail, 7u);
    EXPECT_EQ(queue.cq[1].dbAddr, 1u);
    EXPECT_EQ(queue.sq[1].dbAddr, 1u);
}

}  // namespace
