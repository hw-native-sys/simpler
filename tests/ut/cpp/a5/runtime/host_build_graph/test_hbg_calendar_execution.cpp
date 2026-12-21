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

#include "lane_loop.h"
#include "kernel_error_api.h"
#include "backend/sdma/sdma_submission_guard.h"
#include "calendar_cache.h"
#include "calendar_plan.h"
#include "calendar_direct_run.h"
#include "host/calendar_image.h"
#include "host/graph_template.h"
#include "scheduler/calendar_lane_assembly.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "../urma_queue_fixture.h"

namespace {
using namespace simpler::percounter;

bool execute_profiled_lane(const LaneConfig &cfg, const uint8_t *image, size_t bytes, const CalendarLane &lane) {
    CalendarSyncState boundaries{};
    return percounter_calendar_execute_lane<true, true>(cfg, image, bytes, lane, boundaries);
}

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

TEST(CalendarProfileLayout, PlainWriterRequiresCapacityAndPreservesWaitObservation) {
    PercounterProfileBuffer header{};
    header.task_capacity = 1;
    PercounterWindowTiming record{};
    auto &row = record.row;
    PercounterTaskEvent events[32]{};
    uint32_t count = 0;
    LaneConfig cfg{};
    cfg.profile_level = 2;
    cfg.profile_buffer = &header;
    cfg.profile_task_count = &count;
    cfg.task_records = &row.timing;
    cfg.task_events = events;
    cfg.task_event_capacity = 20;
    EXPECT_FALSE(percounter_can_write_plain_l2(cfg, 1, 0));
    header.task_capacity = 2;
    cfg.task_event_capacity = 32;
    EXPECT_FALSE(percounter_can_write_plain_l2(cfg, 2, 0));
    cfg.task_event_capacity = 20;
    ASSERT_TRUE(percounter_can_write_plain_l2(cfg, 1, 0));
    EXPECT_FALSE(percounter_can_write_plain_l2(cfg, 1, SIMPLER_DFX_FLAG_SWIMLANE_RECORDED_WINDOW));
    cfg.task_event_capacity = 19;
    EXPECT_FALSE(percounter_can_write_plain_l2(cfg, 1, 0));
    cfg.task_event_capacity = 20;
    const auto entry = percounter_order_entry(17, 2, 3);
    cfg.profile_row_begin = 10;
    cfg.profile_wait = {
        12, 18, static_cast<uint32_t>(PercounterWaitSource::PeriodicCounter) | (3U << WAIT_ROUNDS_SHIFT)
    };
    cfg.profile_completion_event = (42ULL << 2) | 3;
    percounter_commit_plain_l2(cfg, entry, 21, 25, 40);
    EXPECT_EQ(row.timing.entry, entry);
    EXPECT_EQ(row.l2_row_begin, 10U);
    EXPECT_EQ(row.wait.begin, 12U);
    EXPECT_EQ(row.wait.ready, 18U);
    EXPECT_EQ(row.wait.detail, cfg.profile_wait.detail);
    EXPECT_EQ(row.completion_event, cfg.profile_completion_event);
    EXPECT_EQ(count, 1U);
    EXPECT_FALSE(percounter_can_write_plain_l2(cfg, 1, 0));
}

TEST(GraphCalendarCache, BucketKeysDistinguishConfigIdAndCalendarHashWithoutCollisions) {
    const GraphBucketKey reference{5, 0};
    EXPECT_EQ(reference, (GraphBucketKey{5, 0}));
    EXPECT_NE(reference, (GraphBucketKey{6, 0}));
    EXPECT_NE(reference, (GraphBucketKey{5, 1}));
    EXPECT_NE(reference, (GraphBucketKey{5, UINT64_MAX}));
    EXPECT_LT(reference, (GraphBucketKey{5, 1}));
    EXPECT_LT(reference, (GraphBucketKey{6, 0}));
}

TEST(GraphCalendarCache, InterruptedTrainingReleasesItsOwnKeyForRetry) {
    const auto cache = std::make_shared<CalendarCache>();
    const auto plan = std::make_shared<const CalendarPlan>();
    const GraphBucketKey key{5, 0};
    const GraphBucketKey other_bucket{5, 1};
    cache->graph_training.emplace(other_bucket, GraphTrainingSeed{plan, {}});
    {
        GraphCalendarTraining interrupted{};
        interrupted.cache = cache;
        interrupted.key = key;
        interrupted.baseline = plan;
        cache->graph_training.emplace(key, GraphTrainingSeed{plan, {}});
        interrupted.owns_training = true;
    }
    EXPECT_EQ(cache->graph_plans.count(key), 0U);
    EXPECT_EQ(cache->graph_training.count(key), 0U);
    EXPECT_EQ(cache->graph_training.count(other_bucket), 1U);
    EXPECT_TRUE(cache->graph_training.emplace(key, GraphTrainingSeed{plan, {}}).second);
}

TEST(GraphCalendarCache, BoundsOuterCalendarsAndPreservesRecentlyUsedPlans) {
    CalendarCache cache;
    cache.outer_calendars.set_max_entries(4);
    for (uint64_t i = 0; i < 4; ++i) {
        auto outer_plan = std::make_shared<OuterCalendarPlan>();
        outer_plan->placed_phase_count = 1;
        cache.outer_calendars.try_emplace(i, OuterCalendarEntry{outer_plan});
    }
    // Touch key 0 so key 1 becomes the least recently used entry.
    ASSERT_NE(cache.outer_calendars.find_and_touch(0), nullptr);
    ASSERT_TRUE(cache.publish_outer(4, OuterCalendarEntry{std::make_shared<OuterCalendarPlan>()}));
    EXPECT_EQ(cache.outer_calendars.size(), 4U);
    EXPECT_EQ(cache.outer_calendars.count(0), 1U);
    EXPECT_EQ(cache.outer_calendars.count(1), 0U);
}

TEST(GraphCalendarCache, TwoLevelCachesIsolateGraphBucketsFromOuterChurn) {
    CalendarCache cache;
    const auto plan = std::make_shared<const CalendarPlan>();
    const GraphBucketKey bucket_key{7, 99};
    ASSERT_TRUE(cache.graph_plans.try_emplace(bucket_key, GraphCalendarEntry{plan, {}}).second);

    constexpr uint64_t pinned_outer = 0;
    auto pinned_plan = std::make_shared<OuterCalendarPlan>();
    pinned_plan->ordinary_plans = {plan};
    ASSERT_TRUE(cache.outer_calendars.try_emplace(pinned_outer, OuterCalendarEntry{pinned_plan}).second);
    for (uint64_t i = 1; i <= CalendarCache::DEFAULT_MAX_OUTER * 4; ++i) {
        ASSERT_NE(cache.outer_calendars.find_and_touch(pinned_outer), nullptr);
        auto entry_plan = std::make_shared<OuterCalendarPlan>();
        ASSERT_TRUE(cache.outer_calendars.try_emplace(i, OuterCalendarEntry{entry_plan}).second);
    }
    EXPECT_EQ(cache.outer_calendars.size(), CalendarCache::DEFAULT_MAX_OUTER);
    EXPECT_EQ(cache.outer_calendars.count(pinned_outer), 1U);
    EXPECT_EQ(cache.graph_plans.count(bucket_key), 1U);
    EXPECT_EQ(cache.graph_plans.size(), 1U);
}

TEST(GraphCalendarCache, BoundedLruMapRollsBackListNodeOnIndexAllocationFailure) {
    struct FaultState {
        size_t calls{0};
        size_t fail_on_call{0};
    };
    static FaultState *active_fault = nullptr;
    struct FaultyHash {
        size_t operator()(uint64_t key) const {
            if (active_fault != nullptr && active_fault->fail_on_call != 0 &&
                ++active_fault->calls == active_fault->fail_on_call) {
                throw std::bad_alloc();
            }
            return std::hash<uint64_t>{}(key);
        }
    };

    BoundedLruMap<uint64_t, int, FaultyHash> map(4);
    ASSERT_TRUE(map.try_emplace(1, 10).second);
    ASSERT_EQ(map.size(), 1U);

    // Call 1 happens in find_and_touch(key); call 2 happens in index_.emplace(...)
    // after entries_.emplace_front(...) has already inserted a list node.
    FaultState fault{0, 2};
    active_fault = &fault;
    EXPECT_THROW((void)map.try_emplace(2, 20), std::bad_alloc);
    active_fault = nullptr;

    EXPECT_EQ(map.size(), 1U);
    EXPECT_EQ(map.find(2), nullptr);
    ASSERT_NE(map.find(1), nullptr);
    EXPECT_EQ(*map.find(1), 10);

    // Retrying after the transient failure succeeds without creating a duplicate node.
    const auto [value, inserted] = map.try_emplace(2, 20);
    EXPECT_TRUE(inserted);
    ASSERT_NE(value, nullptr);
    EXPECT_EQ(*value, 20);
    EXPECT_EQ(map.size(), 2U);
    EXPECT_FALSE(map.try_emplace(2, 99).second);
    EXPECT_EQ(map.size(), 2U);
    EXPECT_EQ(*map.find(2), 20);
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
        const auto binding = percounter_prepare_lane_binding(control, lane, cluster_count, 0);
        return AsyncWriter{
            static_cast<uint8_t *>(image), layout.total_size, binding.generation, binding.group_offset, lane
        };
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

TEST(CalendarAsync, ReplayRebindsRetainedScratchAcrossStartWrapAndFailedRegistration) {
    using namespace pto2::resident;
    struct Image {
        PercounterControl control;
        AsyncGroupData group;
        alignas(ASYNC_RECORD_ALIGNMENT) DeferredCompletionEntry entries[PERCOUNTER_ASYNC_CAPACITY];
    } image{};
    PercounterControl captured{};
    captured.image_bytes = sizeof(image);
    captured.async_groups_offset = offsetof(Image, group);
    captured.async_entries_offset = offsetof(Image, entries);
    const auto replay = [&](uint32_t previous) {
        // Replay the same control prefix over the retained lane scratch and SSBUF.
        image.control = captured;
        const auto binding = percounter_prepare_lane_binding(&image.control, 0, 1, previous);
        LaneConfig cfg{};
        percounter_prepare_lane_context(cfg, &image.control, 0, binding, {0, 0}, 1, PLATFORM_AIV_CORES_PER_BLOCKDIM);
        const auto &global = cfg.lane_context->global;
        return AsyncWriter{
            reinterpret_cast<uint8_t *>(global.async_image_address), global.async_image_bytes, global.async_generation,
            global.async_group_offset, global.async_group_index
        };
    };

    const auto stale = replay((AICORE_LIFECYCLE_GENERATION_MASK - 2U) | AICORE_LIFECYCLE_EXIT_BIT);
    const auto abandoned = reserve_conditions(stale, 1);
    ASSERT_NE(abandoned.serial, 0U);
    const auto wrapped = replay(AICORE_LIFECYCLE_GENERATION_MASK | AICORE_LIFECYCLE_EXIT_BIT);
    EXPECT_NE(wrapped.generation, 0U);
    EXPECT_NE(wrapped.generation, stale.generation);
    EXPECT_EQ(reserve_conditions(stale, 1).serial, 0U);
    EXPECT_FALSE(seal_conditions(stale));
    const auto current = reserve_conditions(wrapped, 1);
    ASSERT_EQ(current.serial, abandoned.serial);
    EXPECT_FALSE(finish_reservation(wrapped, abandoned, 0));
    EXPECT_FALSE(seal_conditions(wrapped));
    EXPECT_EQ(image.group.error_code, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);

    uint32_t signal = 0;
    const CompletionToken token{
        reinterpret_cast<uint64_t>(&signal), 1, COMPLETION_ENGINE_SDMA, COMPLETION_TYPE_COUNTER, 0
    };
    auto prior = wrapped;
    // Successful retirement can leave START in the slot when AICPU omits the EXIT broadcast.
    for (uint32_t previous : {0U, 2U, 5U, 6U}) {
        const auto fresh = replay(previous);
        EXPECT_EQ(fresh.generation, aicore_lifecycle_next_start(previous) + 1U);
        EXPECT_FALSE(seal_conditions(prior));
        ASSERT_TRUE(register_completion_condition(fresh, token));
        ASSERT_TRUE(seal_conditions(fresh));
        EXPECT_EQ(image.group.count, 1U);
        prior = fresh;
    }
}

struct CalendarDeferTest : testing::Test {
    static constexpr uint32_t defer_bit = 1U << 24;
    alignas(32) uint32_t done{0};
    alignas(32) uint32_t second_input{0};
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
        ASSERT_TRUE(percounter_calendar_seal(producer, &extra, &timing, 0, false, &deferred));
        ASSERT_TRUE(deferred);
    }
};

struct CalendarUrmaPollTest : CalendarDeferTest {
    struct RunImage {
        PercounterControl control{};
        UrmaRunBinding binding{};
    } image;
    simpler::test::UrmaQueueFixture queues;
    std::array<UrmaRowOwner, simpler::test::kRows> owners{};
    std::array<PercounterAsyncCompletion, 7> registrations{};
    std::array<DeferredCompletionEntry, 2> conditions{};
    PercounterSsbufRegion cluster{};
    LaneConfig follower{};
    CalendarFollowerPoll<false, true> poll{};

    CalendarUrmaPollTest() {
        image.binding = {queues.addr(), queues.workspace_size(), reinterpret_cast<uint64_t>(owners.data()), 0, 4, 2, 2};
        image.control.urma.offset = offsetof(RunImage, binding);
        image.control.urma.count = 1;
        image.control.image_bytes = sizeof(image);
        producer.control = &image.control;
        producer.async_entries = conditions.data();
        producer.async_completions = registrations.data();
        producer.async_completion_capacity = registrations.size();
        producer.urma_sender_plus_one = 1;
        follower = producer;
        follower.cluster_lane = 2;
        follower.bind_ssbuf(&cluster);
    }

    void register_urma(uint32_t row, bool with_counter = false) {
        auto &entry = conditions[0];
        entry.addr = (uint64_t{row} << 32) | 1U;
        entry.expected_value = 1;
        entry.engine = COMPLETION_ENGINE_URMA;
        entry.completion_type = COMPLETION_TYPE_URMA_EVENT_HANDLE;
        entry.backend_cookie = queues.addr();
        conditions[1] = entries[0];
        scratch.count = with_counter ? 2 : 1;
        bool deferred = false;
        ASSERT_TRUE(percounter_calendar_seal(producer, &extra, &sample, 0, false, &deferred));
        ASSERT_TRUE(deferred);
    }

    CompletionPollState step() { return poll.step(follower, wait.read_cmd, wait.target, 1); }

    void pending(uint32_t rounds) {
        for (uint32_t i = 0; i < rounds; ++i)
            ASSERT_EQ(step(), CompletionPollState::PENDING) << i;
    }
};

TEST_F(CalendarUrmaPollTest, FollowerProbesItsClaimAheadOfSixForeignRecordsAndPublishesOnce) {
    wait.target += 6;
    for (uint32_t i = 0; i < 6; ++i) {
        conditions[0] = entries[0];
        seal(sample);
        percounter_gm_store(registrations[i].calendar_defer_owner, uint64_t{2});
    }
    register_urma(4);
    pending(CALENDAR_FOLLOWER_DONE_INTERVAL - 1);
    EXPECT_EQ(registrations[6].calendar_defer_owner, 0U);
    pending(1);
    ASSERT_EQ(poll.fast.ref, 7U);
    ASSERT_EQ(poll.cursor, 6U);
    pending(CALENDAR_URMA_PROBE_INTERVAL - 1);
    EXPECT_EQ(poll.cursor, 6U);
    pending(1);
    EXPECT_EQ(poll.cursor, 5U);
    ASSERT_EQ(poll.fast.ref, 7U);
    LaneConfig other = producer;
    other.cluster_lane = 1;
    signal = 1;
    uint64_t other_cursor = 6;
    for (uint32_t i = 0; i < 6; ++i)
        ASSERT_TRUE(percounter_calendar_service_defer(other, 0, &other_cursor));
    ASSERT_EQ(done, defer_bit | 6U);
    queues.set_cqe(4, 0, true);
    ASSERT_EQ(step(), CompletionPollState::READY);
    EXPECT_EQ(registrations[6].pending_mask, 0U);
    EXPECT_EQ(registrations[6].calendar_defer_owner, UINT64_MAX);
    EXPECT_EQ(done, defer_bit | 7U);
    EXPECT_EQ(image.control.async_settled, 7U);
    ASSERT_TRUE(percounter_calendar_wait_list(follower, &wait, 1));
    EXPECT_EQ(image.control.async_settled, 7U);
}

TEST_F(CalendarUrmaPollTest, BusyClaimDoesNotStarveALateGroupOrDisplaceTheRescanCursor) {
    wait.target += 1;
    register_urma(4);
    pending(CALENDAR_FOLLOWER_DONE_INTERVAL);
    ASSERT_EQ(poll.fast.ref, 1U);
    ASSERT_EQ(poll.cursor, 0U);
    queues.set_cqe(4, 0, true);
    owners[4].value = UrmaRowOwner::inspecting;
    register_urma(5);
    pending(CALENDAR_URMA_PROBE_INTERVAL - 1);
    EXPECT_EQ(registrations[1].calendar_defer_owner, 0U);
    EXPECT_EQ(poll.fast.ref, 1U);
    pending(1);
    EXPECT_EQ(poll.cursor, 1U);
    ASSERT_EQ(poll.fast.ref, 2U);
    EXPECT_EQ(owners[4].value, UrmaRowOwner::inspecting);
    EXPECT_EQ(done, defer_bit);
    queues.set_cqe(5, 0, true);
    pending(1);
    EXPECT_EQ(done, defer_bit | 1U);
    EXPECT_EQ(registrations[1].calendar_defer_owner, UINT64_MAX);
    owners[4].value = 0;
    for (uint32_t i = 0; i <= 2 * CALENDAR_FOLLOWER_DONE_INTERVAL && !(done & 2U); ++i)
        ASSERT_NE(step(), CompletionPollState::FAILED);
    EXPECT_EQ(done, defer_bit | 2U);
    EXPECT_EQ(image.control.async_settled, 2U);
}

TEST_F(CalendarUrmaPollTest, TailDetectsAnOlderCompletionAfterTheCqeHasWrapped) {
    register_urma(4);
    pending(CALENDAR_FOLLOWER_DONE_INTERVAL);
    ASSERT_EQ(poll.fast.ref, 1U);
    queues.set_cqe(4, simpler::test::kDepth, true);
    const auto tail = simpler::test::kDepth + 1;
    queues.cq_tail[4] = queues.sq_tail[4] = queues.cq_doorbell[4] = tail;
    pending(CALENDAR_URMA_PROBE_INTERVAL - 1);
    EXPECT_EQ(done, defer_bit);
    ASSERT_EQ(step(), CompletionPollState::READY);
    EXPECT_EQ(queues.cq_tail[4], tail);
    EXPECT_EQ(queues.sq_tail[4], tail);
    EXPECT_EQ(queues.cq_doorbell[4], tail);
    EXPECT_EQ(image.control.async_settled, 1U);
}

TEST_F(CalendarUrmaPollTest, ArmsOnlyTheRemainingUrmaConditionAndPropagatesItsError) {
    register_urma(4, true);
    pending(CALENDAR_FOLLOWER_DONE_INTERVAL);
    EXPECT_EQ(poll.fast.ref, 0U);
    EXPECT_EQ(registrations[0].pending_mask, 3U);
    signal = 1;
    pending(CALENDAR_FOLLOWER_DONE_INTERVAL);
    ASSERT_EQ(poll.fast.ref, 1U);
    EXPECT_EQ(registrations[0].pending_mask, 1U);
    queues.set_cqe(4, 0, true, 1);
    EXPECT_EQ(step(), CompletionPollState::FAILED);
    EXPECT_EQ(poll.fast.ref, 0U);
    EXPECT_EQ(image.control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::ASYNC_COMPLETION_INVALID));
    EXPECT_EQ(owners[4].value, 0U);
    EXPECT_EQ(queues.cq_tail[4], 0U);
    EXPECT_EQ(done, defer_bit);
    EXPECT_EQ(image.control.async_settled, 0U);
}

TEST_F(CalendarUrmaPollTest, PeerReleasePrecedesAnActiveProbe) {
    register_urma(4);
    pending(CALENDAR_FOLLOWER_DONE_INTERVAL);
    ASSERT_NE(poll.fast.ref, 0U);
    queues.set_cqe(4, 0, true, 1);
    percounter_ssbuf_store_release(&cluster.mix.release[1], 1);
    EXPECT_EQ(step(), CompletionPollState::READY);
    EXPECT_EQ(image.control.lane_error, 0U);
    EXPECT_EQ(image.control.async_settled, 0U);
}

#if defined(__linux__)
// Step the simulated wait at SPIN_WAIT_HINT without racing the polling thread.
static thread_local std::function<void()> on_calendar_yield;
extern "C" int __real_sched_yield();
extern "C" int __wrap_sched_yield() {
    if (!on_calendar_yield) return __real_sched_yield();
    on_calendar_yield();
    return 0;
}

struct CalendarUrmaWaitTest : CalendarUrmaPollTest {
    void TearDown() override { on_calendar_yield = {}; }

    void complete_on_first_retry() {
        wait.target += 6;
        for (uint32_t i = 0; i < 6; ++i) {
            conditions[0] = entries[0];
            seal(sample);
        }
        signal = 1;
        uint64_t cursor = 0;
        for (uint32_t i = 0; i < 6; ++i)
            ASSERT_TRUE(percounter_calendar_service_defer(producer, 0, &cursor));
        ASSERT_EQ(done, defer_bit | 6U);
        register_urma(4);
        on_calendar_yield = [&] {
            if (++retries == 1) queues.set_cqe(4, 0, true);
            if (retries > 8) lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
        };
    }

    uint32_t retries{0};
};

TEST_F(CalendarUrmaWaitTest, ActiveProbeReturnsToTheLifecycleCheckWithoutPublishing) {
    register_urma(4);
    on_calendar_yield = [&] {
        if (++retries == CALENDAR_FOLLOWER_DONE_INTERVAL) lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    };
    EXPECT_FALSE(percounter_calendar_wait_cluster_input(
        follower,
        [&] {
            return &wait;
        },
        1, 0
    ));
    EXPECT_EQ(registrations[0].calendar_defer_owner, percounter_calendar_owner_id(follower));
    EXPECT_EQ(image.control.lane_error, 0U);
    EXPECT_EQ(image.control.async_settled, 0U);
    EXPECT_EQ(done, defer_bit);
    EXPECT_EQ(owners[4].value, 0U);
}

TEST_F(CalendarUrmaWaitTest, DirectInputProbesBeforeRevisitingSixSettledRecords) {
    ASSERT_NO_FATAL_FAILURE(complete_on_first_retry());
    ASSERT_TRUE(percounter_calendar_wait_list(follower, &wait, 1));
    EXPECT_EQ(retries, 1U);
    EXPECT_EQ(image.control.async_settled, 7U);
}

TEST_F(CalendarUrmaWaitTest, ExitWaitProbesTheSecondInputIndependently) {
    ASSERT_NO_FATAL_FAILURE(complete_on_first_retry());
    second_input = 1;
    struct Program {
        CalendarRangeHeader header{};
        CalendarWait inputs[2]{};
    } program;
    program.inputs[0] = {reinterpret_cast<uint64_t>(&second_input) | CALENDAR_WAIT_NOTIFY, 1};
    program.inputs[1] = wait;
    ASSERT_TRUE(percounter_calendar_wait_exit(
        follower, reinterpret_cast<const uint8_t *>(&program), sizeof(program), offsetof(Program, inputs), 2
    ));
    EXPECT_EQ(retries, 1U);
    EXPECT_EQ(image.control.async_settled, 7U);
}

TEST_F(CalendarUrmaWaitTest, WaveWaitProbesAfterThePhysicalBarrier) {
    ASSERT_NO_FATAL_FAILURE(complete_on_first_retry());
    bool saw_pending = false;
    ASSERT_TRUE(percounter_calendar_wait_wave_defer(follower, &wait, saw_pending));
    EXPECT_TRUE(saw_pending);
    EXPECT_EQ(retries, 1U);
    EXPECT_EQ(image.control.async_settled, 7U);
}

TEST_F(CalendarUrmaWaitTest, FusedHelperKeepsCheckingTheSharedThreshold) {
    register_urma(4);
    const uint64_t address = reinterpret_cast<uint64_t>(&done);
    const uint64_t target = (uint64_t{2} << 32) | 2;
    const CalendarWait inputs[]{{address | CALENDAR_WAIT_FUSED_FANIN, target}, {wait.read_cmd, wait.target + 1}};
    on_calendar_yield = [&] {
        if (++retries == 1) queues.set_cqe(4, 0, true);
        if (retries == 2) {
            EXPECT_EQ(done, defer_bit | 1U);
            done += 1;
        }
        if (retries > 2) lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    };
    ASSERT_TRUE(percounter_calendar_wait_fused_fanin(follower, inputs, address, target, 0, 1, 0, 0));
    EXPECT_EQ(retries, 2U);
    EXPECT_EQ(image.control.async_settled, 1U);
}
#endif

TEST_F(CalendarUrmaPollTest, MultiConditionScanKeepsTheActiveProbe) {
    wait.target += 1;
    register_urma(4);
    pending(CALENDAR_FOLLOWER_DONE_INTERVAL);
    ASSERT_EQ(poll.fast.ref, 1U);
    const auto address = poll.fast.urma.probe_address;
    register_urma(5, true);
    pending(CALENDAR_URMA_PROBE_INTERVAL);
    ASSERT_EQ(registrations[1].pending_mask, 3U);
    ASSERT_EQ(poll.fast.ref, 1U);
    EXPECT_EQ(poll.fast.urma.probe_address, address);
    queues.set_cqe(4, 0, true);
    pending(1);
    EXPECT_EQ(done, defer_bit | 1U);
    EXPECT_EQ(queues.cq_tail[4], 1U);
    EXPECT_EQ(queues.cq_tail[5], 0U);
}

TEST_F(CalendarUrmaPollTest, BusyProbeRetriesAsSoonAsTheRowIsFree) {
    register_urma(4);
    pending(CALENDAR_FOLLOWER_DONE_INTERVAL);
    queues.set_cqe(4, 0, true);
    owners[4].value = UrmaRowOwner::inspecting;
    pending(1);
    ASSERT_TRUE(poll.fast.row_busy);
    pending(2);
    EXPECT_TRUE(poll.fast.row_busy);
    EXPECT_EQ(done, defer_bit);
    owners[4].value = 0;
    EXPECT_EQ(step(), CompletionPollState::READY);
    EXPECT_FALSE(poll.fast.row_busy);
    EXPECT_EQ(image.control.async_settled, 1U);
}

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
    uint32_t observed = retained;
    EXPECT_EQ(
        percounter_wait_for_admission(&control, 1, &control.rejected_exit[1], signal, retained, &observed),
        PercounterAdmission::Start
    );
    EXPECT_EQ(observed, signal);
    EXPECT_EQ(control.lane_error, 0u);
}

TEST(CalendarLifecycle, RelayedStartRequiresALiveGlobalStart) {
    PercounterControl control{};
    constexpr uint32_t previous = 1;
    const uint32_t inbox = 2;
    alignas(32) uint32_t lifecycle = 3;
    uint32_t admitted = 0;
    auto poll = [&] {
        return percounter_wait_for_admission(
            &control, 1, &control.rejected_exit[1], lifecycle, previous, &admitted, &inbox
        );
    };
    EXPECT_EQ(poll(), PercounterAdmission::Retire);
    EXPECT_EQ(admitted, 0U);
    EXPECT_EQ(control.rejected_exit[1], 0U);

    lifecycle = inbox;
    EXPECT_EQ(poll(), PercounterAdmission::Start);
    EXPECT_EQ(admitted, inbox);
    EXPECT_EQ(control.lane_error, 0U);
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
    ASSERT_TRUE(percounter_calendar_seal(producer, &extra, &sample, 0, false, &deferred));
    EXPECT_FALSE(deferred);
    EXPECT_EQ(scratch.count, 0U);
    EXPECT_EQ(lifecycle, 0U);
    EXPECT_EQ(counter.calendar_defer_head, 0U);
    EXPECT_EQ(control.async_registered, 0U);
    EXPECT_EQ(control.async_settled, 0U);
    EXPECT_EQ(sample.defer_register, 0U);
    EXPECT_EQ(sample.defer_completion, 0U);
    EXPECT_EQ(done, 0U);
}

TEST_F(CalendarDeferTest, RegistrationSetsFlagWithoutReleasingTheTask) {
    seal(sample);
    EXPECT_EQ(lifecycle, 0U);
    EXPECT_EQ(done, defer_bit);
    EXPECT_EQ(control.async_registered, 1U);
    EXPECT_NE(sample.defer_register, 0U);
    EXPECT_EQ(sample.defer_completion, 0U);

    LaneConfig successor = producer;
    successor.cluster_lane = 1;
    uint64_t cursor = 0;
    ASSERT_TRUE(percounter_calendar_service_defer(successor, 0, &cursor));
    EXPECT_EQ(done, defer_bit);

    signal = 1;
    ASSERT_TRUE(percounter_calendar_wait_list(successor, &wait, 1));
    EXPECT_EQ(done, defer_bit | 1);
    EXPECT_EQ(control.async_settled, 1U);
    EXPECT_GE(sample.defer_completion, sample.defer_register);
}

TEST(CalendarSync, WindowOnlySignalsTheNextWaitFreeBoundary) {
    CalendarSyncState sync{2};
    CalendarExecutionRow next{0, 1, 0, 0, 0, CALENDAR_EXEC_SYNC_ALL};
    EXPECT_TRUE(sync.can_preissue(next));
    next.flags = CALENDAR_EXEC_SYNC_ALL | CALENDAR_EXEC_SYNC_GRAPH_ENTRY;
    EXPECT_FALSE(sync.can_preissue(next));
    next.flags = CALENDAR_EXEC_SYNC_ALL;
    next.wait_count = 1;
    EXPECT_FALSE(sync.can_preissue(next));
    next.wait_count = 0;
    for (uint16_t flags : {CALENDAR_EXEC_CONTROL, CALENDAR_EXEC_PREDICATE, CALENDAR_EXEC_NEXT_SYNC_ALL}) {
        next.flags = flags;
        EXPECT_FALSE(sync.can_preissue(next));
    }
    next.flags = CALENDAR_EXEC_SYNC_ALL;
    next.mix_delta = 2;
    EXPECT_FALSE(sync.can_preissue(next));
    sync.received = 1;
    EXPECT_TRUE(sync.can_preissue(next));
    next.mix_delta = 1;
    EXPECT_FALSE(sync.can_preissue(next));
    sync.received = 2;
    next.mix_delta = 3;
    EXPECT_FALSE(sync.can_preissue(next));
}

TEST(CalendarSync, SingleGraphCreditsAnIdleLaneWithoutAnyBoundaries) {
    struct Image {
        PercounterControl control;
        CalendarRangeHeader calendar;
        CalendarLane lanes[PLATFORM_CORES_PER_BLOCKDIM];
        uint32_t graph_order;
    } image{};
    alignas(32) uint32_t progress = 0;
    image.control.graph_invocation_count = 1;
    constexpr auto offset = offsetof(Image, calendar);
    image.calendar.worker_count = PLATFORM_CORES_PER_BLOCKDIM;
    image.calendar.execution_bytes = sizeof(image) - offset;
    image.calendar.lanes_offset = offsetof(Image, lanes) - offset;
    image.calendar.graph_order_offset = offsetof(Image, graph_order) - offset;
    image.calendar.initial_graph_invocation = 1;
    image.calendar.progress_notify = reinterpret_cast<uint64_t>(&progress);
    PercounterSsbufRegion cluster{};
    LaneConfig cfg{};
    cfg.control = &image.control;
    cfg.cluster_count = 1;
    cfg.aiv_per_cluster = PLATFORM_AIV_CORES_PER_BLOCKDIM;
    cfg.bind_ssbuf(&cluster);
    percounter_calendar_loop(cfg, offset, sizeof(image));
    EXPECT_EQ(image.control.lane_error, 0U);
    EXPECT_EQ(progress, 1U);
}

TEST_F(CalendarDeferTest, ControlRowConsumesPreissuedBoundaryWithoutAnotherCredit) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow rows[2];
    } program{};
    program.rows[0] = {0, 1, 0, 0, 0, CALENDAR_EXEC_SYNC_ALL | CALENDAR_EXEC_NEXT_SYNC_ALL};
    program.rows[1] = {0, 2, 0, 0, 0, CALENDAR_EXEC_SYNC_ALL};
    const CalendarLane lane{offsetof(Program, rows), 2, 0};
    uint64_t arrivals[2]{};
    CalendarSyncState sync{2};
    sync.participants = 1;
    sync.arrivals = arrivals;
    sync.boundary_credit = percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&done));
    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);
    lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    ASSERT_TRUE(sync.can_preissue(program.rows[0]));
    sync.issue(producer);
    ASSERT_EQ(done, 1U);
    ASSERT_TRUE((percounter_calendar_execute_lane<false, false, true>(
        producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), lane, sync
    )));
    EXPECT_EQ(arrivals[0], 1U);
    EXPECT_EQ(arrivals[1], 1U);
    EXPECT_EQ(done, 2U);
    EXPECT_EQ(sync.received, 2U);
    EXPECT_FALSE(sync.issued);
}

TEST_F(CalendarDeferTest, SyncAllPublishesOnlyAfterDeferredCompletion) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow rows[2];
        CalendarDispatch dispatch;
        CalendarExecutionExtra extra;
        CalendarWait wait;
    } program{};
    program.wait = wait;
    program.rows[0] = {offsetof(Program, wait), 1, 0, 0, 1, CALENDAR_EXEC_SYNC_ALL};
    program.rows[1] = {offsetof(Program, dispatch), 0, 0, 1, 0, 0};
    const auto overwrite = +[](int64_t *args) {
        *reinterpret_cast<int64_t *>(args[0]) = 23;
    };
    int64_t output = 17;
    DispatchPayload args{};
    args.args[0] = reinterpret_cast<int64_t>(&output);
    program.dispatch = {
        reinterpret_cast<uint64_t>(overwrite), reinterpret_cast<uint64_t>(&args), 0, 0, offsetof(Program, extra)
    };

    uint64_t arrivals = 2;  // The other participants have reached their control row.
    CalendarSyncState boundaries{1};
    boundaries.participants = 3;
    boundaries.arrivals = &arrivals;
    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);
    const CalendarLane lane{offsetof(Program, rows), 2, 2, 0, 0, 0, 0};
    const auto run = [&] {
        return percounter_calendar_execute_lane<true, true>(
            producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), lane, boundaries
        );
    };
    seal(sample);
    lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    EXPECT_FALSE(run());
    EXPECT_EQ(output, 17);
    EXPECT_EQ(arrivals, 2U);
    EXPECT_EQ(control.async_settled, 0U);

    lifecycle = 0;
    signal = 1;
    ASSERT_TRUE(run());
    EXPECT_EQ(control.async_settled, 1U);
    EXPECT_EQ(boundaries.received, 1U);
    EXPECT_EQ(arrivals, 3U);
    EXPECT_EQ(output, 23);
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
    EXPECT_EQ(control.async_registered, 2U);
    EXPECT_EQ(control.async_settled, 2U);
    ASSERT_GT(sample.defer_register, 0U);
    ASSERT_GT(second_sample.defer_register, 0U);
    EXPECT_GE(sample.defer_completion, sample.defer_register);
    EXPECT_GE(second_sample.defer_completion, second_sample.defer_register);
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
    program.dispatch.extra_offset = offsetof(Program, extra);
    program.dispatch.waits_offset = offsetof(Program, waits);
    program.waits[0] = wait;
    program.waits[1] = {reinterpret_cast<uint64_t>(&second_input) | CALENDAR_WAIT_NOTIFY, 1};
    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);
    CalendarLane range{};
    range.rows_offset = offsetof(Program, row);
    range.row_count = 1;
    program.row.dispatch_and_barriers = offsetof(Program, dispatch);
    range.business_end = range.row_count;
    const auto run = [&] {
        return execute_profiled_lane(producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range);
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
    second_input = 1;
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
    program.dispatch.extra_offset = offsetof(Program, extra);
    program.dispatch.waits_offset = offsetof(Program, wait);
    program.wait.read_cmd = CALENDAR_WAIT_FUSED_FANIN;
    program.extra.task_id = 7;
    CalendarLane range{};
    range.rows_offset = offsetof(Program, row);
    range.row_count = 1;
    program.row.dispatch_and_barriers = offsetof(Program, dispatch);
    range.business_end = range.row_count;
    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);

    EXPECT_FALSE(execute_profiled_lane(producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range));
    EXPECT_EQ(control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_CALLABLE));
    EXPECT_EQ(control.lane_error_task, 8U);
    EXPECT_EQ(done, 0U);

    // A plain L0 row can report the same failure using only its dispatch.
    PercounterControl plain_control{};
    producer.control = &plain_control;
    program.dispatch.profile_task_id = program.extra.task_id;
    program.dispatch.extra_offset = 0;
    CalendarSyncState boundaries{0};
    EXPECT_FALSE((percounter_calendar_execute_lane<false, false, true>(
        producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range, boundaries
    )));
    EXPECT_EQ(plain_control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_CALLABLE));
    EXPECT_EQ(plain_control.lane_error_task, 8U);
    EXPECT_EQ(done, 0U);
}

TEST_F(CalendarDeferTest, KernelValidationStopsTheLaneBeforeCompletionAndTheConsumer) {
    struct Run {
        PercounterControl control;
        pto2::resident::AsyncGroupData group;
        DeferredCompletionEntry entries[PERCOUNTER_ASYNC_CAPACITY];
    } run{};
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow rows[2];
        CalendarDispatch dispatches[2];
        CalendarExecutionExtra extra[2];
    } program{};
    const PercounterKernelFunc validate = [](int64_t *args) {
        if (!args[0]) return;
        auto ctx = get_kernel_error_ctx(args);
        const auto code = static_cast<KernelErrorCode>(args[0]);
        args[1] = report_kernel_error(ctx, static_cast<KernelErrorCode>(0));
        args[2] = code == KernelErrorCode::INDEX_OUT_OF_RANGE ?
                      report_kernel_error(ctx, code, {1073741824, 0, 129280, 3}) :
                      report_kernel_error(ctx, code);
        args[3] = report_kernel_error(ctx, KernelErrorCode::INVALID_OUTPUT, {999, 0, 1, 2});
    };
    const PercounterKernelFunc consume = [](int64_t *args) {
        ++args[4];
    };
    DispatchPayload payload{};
    for (uint32_t i = 0; i < 2; ++i) {
        auto &dispatch = program.dispatches[i];
        program.rows[i].dispatch_and_barriers = offsetof(Program, dispatches) + i * sizeof(CalendarDispatch);
        program.rows[i].block_count = 1;
        dispatch.kernel_entry = reinterpret_cast<uint64_t>(i == 0 ? validate : consume);
        dispatch.kernel_id = i == 0 ? 219 : 112;
        dispatch.args_address = reinterpret_cast<uint64_t>(&payload);
        dispatch.done_add_cmd = percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&done));
        dispatch.profile_task_id = program.extra[i].task_id = i;
        dispatch.extra_offset = offsetof(Program, extra) + i * sizeof(CalendarExecutionExtra);
    }
    const CalendarLane lane{offsetof(Program, rows), 2, 2};
    const auto *image = reinterpret_cast<const uint8_t *>(&program);
    const auto saved_get = sim_context_get;
    sim_context_get = []() -> void * {
        return &percounter_ssbuf_region(platform_ssbuf_hardware_base_address())->contexts[0].value;
    };
    for (bool plain : {true, false}) {
        for (int code : {105, 106, 107, 0}) {
            SCOPED_TRACE(testing::Message() << "plain=" << plain << " code=" << code);
            run.control = {};
            run.control.image_bytes = sizeof(run);
            run.control.task_count = 2;
            run.control.async_groups_offset = offsetof(Run, group);
            run.control.async_entries_offset = offsetof(Run, entries);
            const auto binding = percounter_prepare_lane_binding(&run.control, 0, 1, 0);
            percounter_prepare_lane_context(
                producer, &run.control, 0, binding, {0, 0}, 1, PLATFORM_AIV_CORES_PER_BLOCKDIM
            );
            producer.lane_context->global.async_present = 0;
            done = 0;
            payload.args[0] = code;
            payload.args[4] = 0;
            CalendarSyncState boundaries{};
            const bool ok =
                plain ?
                    percounter_calendar_execute_lane<false, false, true>(
                        producer, image, sizeof(program), lane, boundaries
                    ) :
                    percounter_calendar_execute_lane<true, false>(producer, image, sizeof(program), lane, boundaries);
            EXPECT_EQ(ok, code == 0);
            EXPECT_EQ(done, code ? 0U : 2U);
            EXPECT_EQ(payload.args[4], code ? 0 : 1);
            EXPECT_EQ(run.control.lane_error, static_cast<uint64_t>(code));
            if (!code) continue;
            EXPECT_EQ(payload.args[1], 0);
            EXPECT_EQ(payload.args[2], 1);
            EXPECT_EQ(payload.args[3], 0);
            EXPECT_EQ(run.control.lane_error_task, 1U);
            EXPECT_EQ(run.control.kernel_failure.func, 219);
            EXPECT_EQ(run.control.kernel_failure.code, code);
            EXPECT_EQ(run.control.kernel_failure.arg_index, code == 106 ? 3 : -1);
            EXPECT_EQ(run.control.kernel_failure.value, code == 106 ? 1073741824 : 0);
            EXPECT_EQ(run.group.kernel_error_detail.arg_index, code == 106 ? 3 : -1);
            if (code == 106) EXPECT_EQ(run.group.kernel_error_detail.value, 1073741824);
            percounter_fail_kernel(producer, program.dispatches[1], code == 107 ? 105 : 107);
            percounter_fail(producer, SchedulerGraphResult::TIMEOUT, 1);
            EXPECT_EQ(run.control.lane_error, static_cast<uint64_t>(code));
            EXPECT_EQ(run.control.kernel_failure.func, 219);
            EXPECT_EQ(run.control.kernel_failure.code, code);
        }
    }
    sim_context_get = saved_get;
}

TEST_F(CalendarDeferTest, PlainRowWaitsForTheCounterSelectedByItsInlineHint) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow row;
        CalendarDispatchLine replicas[CALENDAR_DISPATCH_REPLICAS];
        CalendarWait external;
    } program{};
    DispatchPayload args{};
    const PercounterKernelFunc increment = [](int64_t *args) {
        ++args[0];
    };
    producer.dispatch_replica = CALENDAR_DISPATCH_REPLICAS - 1;
    auto &dispatch = program.replicas[producer.dispatch_replica].records[0];
    dispatch.kernel_entry = reinterpret_cast<uint64_t>(increment);
    dispatch.args_address = reinterpret_cast<uint64_t>(&args);
    dispatch.waits_offset = offsetof(Program, external);
    dispatch.inline_wait = {reinterpret_cast<uint64_t>(&done) | CALENDAR_WAIT_NOTIFY, 1};
    alignas(8) uint32_t external_done = 0;
    program.external = {reinterpret_cast<uint64_t>(&external_done) | CALENDAR_WAIT_NOTIFY, 1};
    program.row.block_count = program.row.wait_count = 1;
    program.row.dispatch_and_barriers = offsetof(Program, replicas);
    const CalendarLane lane{offsetof(Program, row), 1, 1, 0, 0, 0, 0, sizeof(CalendarDispatchLine)};
    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);
    lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    const auto run = [&] {
        CalendarSyncState boundaries{};
        return percounter_calendar_execute_lane<false, false, true>(
            producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), lane, boundaries
        );
    };
    for (bool use_inline : {false, true}) {
        SCOPED_TRACE(use_inline);
        program.row.flags = use_inline ? CALENDAR_EXEC_INLINE_WAIT : 0;
        done = use_inline ? 0 : 1;
        external_done = use_inline ? 1 : 0;
        args.args[0] = 0;
        EXPECT_FALSE(run());
        EXPECT_EQ(args.args[0], 0);
        std::swap(done, external_done);
        ASSERT_TRUE(run());
        EXPECT_EQ(args.args[0], 1);
    }
}

TEST_F(CalendarDeferTest, SharedPredicateRetiresEveryRoleOnRunAndSkip) {
    producer.run_generation = aicore_lifecycle_next_start(0U) + 1U;
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow row;
        CalendarDispatch dispatch;
        CalendarExecutionExtra extra;
    } program{};
    alignas(32) int32_t count = 2;
    SchedulerDispatchPredicate predicate{};
    predicate.addr = reinterpret_cast<uint64_t>(&count);
    predicate.elem_size = sizeof(count);
    predicate.op = 3;  // GT
    program.extra.predicate_address = reinterpret_cast<uint64_t>(&predicate);
    program.extra.shared_predicate = 1;

    DispatchPayload args{};
    const PercounterKernelFunc increment = [](int64_t *arguments) {
        ++arguments[0];
    };
    program.dispatch.kernel_entry = reinterpret_cast<uint64_t>(increment);
    program.dispatch.args_address = reinterpret_cast<uint64_t>(&args);
    program.dispatch.extra_offset = offsetof(Program, extra);
    program.dispatch.done_add_cmd = percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&done));
    program.row.dispatch_and_barriers = offsetof(Program, dispatch);
    program.row.block_count = 2;
    const CalendarLane lane{offsetof(Program, row), 1, 1, 0, 0, 0, 0, sizeof(CalendarDispatch)};
    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);
    const auto run = [&](uint32_t subtask) {
        program.row.block_index = subtask / 3;
        program.row.flags = (subtask % 3) | CALENDAR_EXEC_PREDICATE | CALENDAR_EXEC_SYNC_START;
        CalendarSyncState boundaries{};
        return percounter_calendar_execute_lane<false, false>(
            producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), lane, boundaries
        );
    };

    // The first ready row is neither block zero nor the Cube role.
    ASSERT_TRUE(run(5));
    count = 0;
    for (uint32_t subtask = 0; subtask < 5; ++subtask)
        ASSERT_TRUE(run(subtask));
    EXPECT_EQ(args.args[0], 6);
    EXPECT_EQ(done, 6U);

    // A later run must ignore the previous PASS. Once this round latches
    // FAIL, changing the operand cannot launch any of the remaining roles.
    producer.run_generation =
        aicore_lifecycle_next_start((AICORE_LIFECYCLE_GENERATION_MASK - 2U) | AICORE_LIFECYCLE_EXIT_BIT) + 1U;
    ASSERT_TRUE(run(2));
    count = 2;
    for (uint32_t subtask : {0U, 1U, 3U, 4U, 5U})
        ASSERT_TRUE(run(subtask));
    EXPECT_EQ(args.args[0], 6);
    EXPECT_EQ(done, 12U);

    // A new run can reuse the bound image and the predicate slot even when the
    // 31-bit START generation wraps back to 1 (numerically below the stale word).
    const uint64_t wrapped_generation =
        aicore_lifecycle_next_start(AICORE_LIFECYCLE_GENERATION_MASK | AICORE_LIFECYCLE_EXIT_BIT) + 1U;
    ASSERT_EQ(wrapped_generation, 1U);
    ASSERT_LT(wrapped_generation, producer.run_generation);
    producer.run_generation = wrapped_generation;
    for (uint32_t subtask = 0; subtask < 6; ++subtask)
        ASSERT_TRUE(run(subtask));
    EXPECT_EQ(args.args[0], 12);
    EXPECT_EQ(done, 18U);
    EXPECT_EQ(control.async_registered, 0U);
    EXPECT_EQ(control.async_settled, 0U);
}

TEST_F(CalendarDeferTest, SharedMalformedPredicateDoesNotLaunchOrRetire) {
    producer.run_generation = aicore_lifecycle_next_start(0U) + 1U;
    extra.shared_predicate = 1;
    extra.predicate_address = 0;
    EXPECT_EQ(percounter_decide_special_dispatch(producer, extra, false, true, false), CalendarDispatchDecision::Stop);
    EXPECT_EQ(control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_ARGUMENTS));
    EXPECT_EQ(done, 0U);
    alignas(32) int32_t count = 1;
    SchedulerDispatchPredicate predicate{};
    predicate.addr = reinterpret_cast<uint64_t>(&count);
    predicate.elem_size = sizeof(count);
    predicate.op = 3;
    extra.predicate_address = reinterpret_cast<uint64_t>(&predicate);
    SchedulerPredicateResult verdict;
    ASSERT_TRUE(percounter_calendar_predicate(producer, extra, verdict));
    EXPECT_EQ(verdict, SchedulerPredicateResult::MALFORMED);
}

TEST_F(CalendarDeferTest, SharedPredicateFollowerWaitsForTheVerdict) {
    producer.run_generation = 1U;
    extra.shared_predicate = 1;
    // The elected row has claimed this generation without publishing a verdict.
    counter.calendar_predicate_decision = 4;
    lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    SchedulerPredicateResult verdict = SchedulerPredicateResult::PASS;
    EXPECT_FALSE(percounter_calendar_predicate(producer, extra, verdict));
    EXPECT_EQ(counter.calendar_predicate_decision, 4U);
    EXPECT_EQ(done, 0U);
    EXPECT_EQ(control.lane_error, 0U);
}

TEST_F(CalendarDeferTest, SharedPredicateRejectsInvalidGenerationWithoutSpinning) {
    extra.shared_predicate = 1;
    for (const uint64_t bad_generation : {uint64_t{0}, (UINT64_MAX >> 2) + 1U}) {
        producer.run_generation = bad_generation;
        SchedulerPredicateResult verdict = SchedulerPredicateResult::PASS;
        ASSERT_TRUE(percounter_calendar_predicate(producer, extra, verdict));
        EXPECT_EQ(verdict, SchedulerPredicateResult::MALFORMED);
        EXPECT_EQ(counter.calendar_predicate_decision, 0U);
    }
}

#if defined(__linux__)
TEST_F(CalendarDeferTest, SharedPredicateFollowerWakesOnPublishedPassAndFail) {
    struct YieldGuard {
        ~YieldGuard() { on_calendar_yield = {}; }
    } yield_guard;

    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow row;
        CalendarDispatch dispatch;
        CalendarExecutionExtra extra;
    } program{};
    alignas(32) int32_t operand = 0;
    SchedulerDispatchPredicate predicate{};
    predicate.addr = reinterpret_cast<uint64_t>(&operand);
    predicate.elem_size = sizeof(operand);
    predicate.op = 3;  // GT 0
    program.extra.predicate_address = reinterpret_cast<uint64_t>(&predicate);
    program.extra.shared_predicate = 1;

    DispatchPayload args{};
    const PercounterKernelFunc increment = [](int64_t *arguments) {
        ++arguments[0];
    };
    program.dispatch.kernel_entry = reinterpret_cast<uint64_t>(increment);
    program.dispatch.args_address = reinterpret_cast<uint64_t>(&args);
    program.dispatch.extra_offset = offsetof(Program, extra);
    program.dispatch.done_add_cmd = percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&done));
    program.row.dispatch_and_barriers = offsetof(Program, dispatch);
    program.row.block_count = 2;
    program.row.block_index = 1;
    program.row.flags = 1U | CALENDAR_EXEC_PREDICATE | CALENDAR_EXEC_SYNC_START;
    const CalendarLane lane{offsetof(Program, row), 1, 1, 0, 0, 0, 0, sizeof(CalendarDispatch)};
    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);

    for (const auto published : {SchedulerPredicateResult::PASS, SchedulerPredicateResult::FAIL}) {
        const uint64_t generation = published == SchedulerPredicateResult::PASS ? 1U : 3U;
        const uint64_t claim = generation << 2;
        producer.run_generation = generation;
        // Keep the live operand opposite to the published verdict so re-evaluation fails the test.
        operand = published == SchedulerPredicateResult::PASS ? 0 : 5;
        counter.calendar_predicate_decision = claim;
        lifecycle = 0;
        const int64_t runs_before = args.args[0];
        const uint32_t done_before = done;
        uint32_t retries = 0;
        on_calendar_yield = [&] {
            if (++retries == 1) {
                percounter_gm_store(counter.calendar_predicate_decision, claim + 1U + static_cast<uint64_t>(published));
            } else if (retries > 4) {
                lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
            }
        };
        CalendarSyncState boundaries{};
        ASSERT_TRUE((percounter_calendar_execute_lane<false, false>(
            producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), lane, boundaries
        )));
        EXPECT_EQ(retries, 1U);
        EXPECT_EQ(args.args[0], runs_before + (published == SchedulerPredicateResult::PASS ? 1 : 0));
        EXPECT_EQ(done, done_before + 1U);
        EXPECT_EQ(control.lane_error, 0U);
    }
}

TEST_F(CalendarDeferTest, SharedPredicateDownstreamWaitsForLastParticipantOnRunAndSkip) {
    struct YieldGuard {
        ~YieldGuard() { on_calendar_yield = {}; }
    } yield_guard;

    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow producer_row;
        CalendarExecutionRow consumer_row;
        CalendarDispatch producer_dispatch;
        CalendarDispatch consumer_dispatch;
        CalendarExecutionExtra producer_extra;
        CalendarExecutionExtra consumer_extra;
        CalendarWait consumer_wait;
    } program{};

    alignas(32) int32_t gate = 2;
    SchedulerDispatchPredicate predicate{};
    predicate.addr = reinterpret_cast<uint64_t>(&gate);
    predicate.elem_size = sizeof(gate);
    predicate.op = 3;  // GT 0
    program.producer_extra.task_id = 0;
    program.producer_extra.predicate_address = reinterpret_cast<uint64_t>(&predicate);
    program.producer_extra.shared_predicate = 1;
    program.consumer_extra.task_id = 0;

    DispatchPayload producer_args{}, consumer_args{};
    const PercounterKernelFunc increment = [](int64_t *arguments) {
        ++arguments[0];
    };
    program.producer_dispatch.kernel_entry = reinterpret_cast<uint64_t>(increment);
    program.producer_dispatch.args_address = reinterpret_cast<uint64_t>(&producer_args);
    program.producer_dispatch.extra_offset = offsetof(Program, producer_extra);
    program.producer_dispatch.done_add_cmd = percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&done));
    program.producer_row.dispatch_and_barriers = offsetof(Program, producer_dispatch);
    program.producer_row.block_count = 2;

    program.consumer_dispatch.kernel_entry = reinterpret_cast<uint64_t>(increment);
    program.consumer_dispatch.args_address = reinterpret_cast<uint64_t>(&consumer_args);
    program.consumer_dispatch.extra_offset = offsetof(Program, consumer_extra);
    program.consumer_dispatch.waits_offset = offsetof(Program, consumer_wait);
    program.consumer_row.dispatch_and_barriers = offsetof(Program, consumer_dispatch);
    program.consumer_row.wait_count = 1;
    program.consumer_row.block_count = 1;
    program.consumer_wait = {reinterpret_cast<uint64_t>(&done) | CALENDAR_WAIT_NOTIFY, 6U};

    const CalendarLane producer_lane{offsetof(Program, producer_row), 1, 1, 0, 0, 0, 0, sizeof(CalendarDispatch)};
    const CalendarLane consumer_lane{offsetof(Program, consumer_row), 1, 1, 0, 0, 0, 0, sizeof(CalendarDispatch)};
    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);

    const auto run_participant = [&](uint32_t subtask) {
        program.producer_row.block_index = subtask / 3U;
        program.producer_row.flags = (subtask % 3U) | CALENDAR_EXEC_PREDICATE | CALENDAR_EXEC_SYNC_START;
        CalendarSyncState boundaries{};
        return percounter_calendar_execute_lane<false, false>(
            producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), producer_lane, boundaries
        );
    };
    const auto run_consumer = [&] {
        CalendarSyncState boundaries{};
        return percounter_calendar_execute_lane<false, false>(
            producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), consumer_lane, boundaries
        );
    };

    for (const bool should_run : {true, false}) {
        producer.run_generation = should_run ? 3U : 5U;
        gate = should_run ? 2 : 0;
        done = 0;
        producer_args.args[0] = 0;
        consumer_args.args[0] = 0;
        lifecycle = 0;

        // Complete 5 of 6 participants and withhold the final participant's credit.
        for (uint32_t subtask = 0; subtask < 5; ++subtask)
            ASSERT_TRUE(run_participant(subtask));
        EXPECT_EQ(done, 5U);

        uint32_t consumer_waits = 0;
        on_calendar_yield = [&] {
            ++consumer_waits;
            lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
        };
        EXPECT_FALSE(run_consumer());
        EXPECT_GE(consumer_waits, 1U);
        EXPECT_EQ(consumer_args.args[0], 0);

        // Release the final participant and confirm downstream runs exactly once.
        on_calendar_yield = {};
        lifecycle = 0;
        ASSERT_TRUE(run_participant(5));
        EXPECT_EQ(done, 6U);
        EXPECT_EQ(producer_args.args[0], should_run ? 6 : 0);

        uint32_t post_release_waits = 0;
        on_calendar_yield = [&] {
            ++post_release_waits;
            lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
        };
        ASSERT_TRUE(run_consumer());
        EXPECT_EQ(post_release_waits, 0U);
        EXPECT_EQ(consumer_args.args[0], 1);
    }
}
#endif

struct alignas(32) CalendarTestNotifySlot {
    uint32_t value{0};
};

SchedulerDispatchPredicate make_gt_zero_predicate(int32_t &value) {
    SchedulerDispatchPredicate pred{};
    pred.addr = reinterpret_cast<uint64_t>(&value);
    pred.target = 0;
    pred.elem_size = sizeof(int32_t);
    pred.op = 3;  // GT
    return pred;
}

uint8_t *make_aligned_calendar_image_copy(const RangeCalendarImage &image, std::vector<uint8_t> &storage) {
    constexpr size_t kAlignment = 128;
    const auto header = image.load<CalendarRangeHeader>(0);
    const size_t copy_bytes = header.source_bytes != 0U ? header.source_bytes : image.bytes.size();
    const size_t exec_bytes = std::max<size_t>(header.execution_bytes, copy_bytes);
    storage.assign(exec_bytes + (kAlignment - 1U), 0);
    void *aligned = storage.data();
    size_t capacity = storage.size();
    if (std::align(kAlignment, exec_bytes, aligned, capacity) == nullptr) {
        ADD_FAILURE() << "failed to align calendar image storage";
        return nullptr;
    }
    auto *ptr = static_cast<uint8_t *>(aligned);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(ptr) % kAlignment, 0U);
    std::memcpy(ptr, image.bytes.data(), copy_bytes);
    return ptr;
}

TEST_F(CalendarDeferTest, SharedPredicateHostImageEmitsFlagAndExecutesAlignedOuterTask) {
    // Real Host image construction for single-row, 2-block, and 1-block MIX outer tasks.
    constexpr uint32_t kClusters = 2;
    std::vector<TaskInput> outer(3);
    outer[0].active_mask = 1;
    outer[0].block_num = 1;
    outer[0].subtask_count = 1;
    outer[0].has_predicate = true;

    outer[1].active_mask = 1;
    outer[1].block_num = 2;
    outer[1].subtask_count = 1;
    outer[1].sync_start = true;
    outer[1].has_predicate = true;

    outer[2].is_mix = true;
    outer[2].active_mask = 7;
    outer[2].block_num = 1;
    outer[2].subtask_count = 3;
    outer[2].has_predicate = true;

    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, {}, &phases));
    ASSERT_EQ(phases.size(), 1U);
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[0].tasks, kClusters, {}, plan.get()));
    std::vector<RangeCalendarInput> inputs{{&phases[0], plan, false}};
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar(inputs, {}, static_cast<uint32_t>(outer.size()), kClusters, &image));

    std::array<uint32_t, 3> extra_offsets{};
    std::array<uint32_t, 3> role_counts{};
    for (const auto &patch : image.dispatches) {
        ASSERT_LT(patch.global_task, 3U);
        const auto dispatch = image.load<CalendarDispatch>(patch.offset);
        ASSERT_NE(dispatch.extra_offset, 0U);
        const auto emitted = image.load<CalendarExecutionExtra>(dispatch.extra_offset);
        EXPECT_EQ(emitted.task_id, patch.global_task);
        EXPECT_EQ(emitted.shared_predicate, patch.global_task == 0U ? 0U : 1U);
        if (extra_offsets[patch.global_task] == 0U) {
            extra_offsets[patch.global_task] = dispatch.extra_offset;
        } else {
            EXPECT_EQ(extra_offsets[patch.global_task], dispatch.extra_offset);
        }
        ++role_counts[patch.global_task];
    }
    EXPECT_EQ(role_counts[0], 1U);
    EXPECT_EQ(role_counts[1], 1U);
    EXPECT_EQ(role_counts[2], 3U);

    // Execute the Host-built 2-block outer task directly: flipping the live gate after block 1
    // must not change block 0's outcome (fails immediately if shared_predicate was not emitted).
    struct HostTables {
        PercounterControl control{};
        std::array<PercounterCounter, 3> counters{};
    } tables{};
    const uint64_t part_a_generation = aicore_lifecycle_next_start(0U) + 1U;
    const auto header = image.load<CalendarRangeHeader>(0);
    std::vector<CalendarTestNotifySlot> notify_slots(header.notify_slots_count);
    std::vector<uint64_t> notify_addrs(header.notify_slots_count);
    for (size_t i = 0; i < notify_slots.size(); ++i)
        notify_addrs[i] = reinterpret_cast<uint64_t>(&notify_slots[i].value);

    alignas(32) int32_t gate0 = 0;
    alignas(32) int32_t gate1 = 1;
    alignas(32) int32_t gate2 = 0;
    SchedulerDispatchPredicate pred0 = make_gt_zero_predicate(gate0);
    SchedulerDispatchPredicate pred1 = make_gt_zero_predicate(gate1);
    SchedulerDispatchPredicate pred2 = make_gt_zero_predicate(gate2);
    DispatchPayload payload0{}, payload1{}, payload2{};
    const PercounterKernelFunc count_launch = [](int64_t *arguments) {
        __atomic_fetch_add(&arguments[0], INT64_C(1), __ATOMIC_ACQ_REL);
    };
    const std::array<uint64_t, 3> preds{
        reinterpret_cast<uint64_t>(&pred0), reinterpret_cast<uint64_t>(&pred1), reinterpret_cast<uint64_t>(&pred2)
    };
    const std::array<DispatchPayload *, 3> payloads{&payload0, &payload1, &payload2};
    for (uint32_t t = 0; t < 3; ++t) {
        tables.counters[t].predicate_address = preds[t];
        tables.counters[t].arguments_address = reinterpret_cast<uint64_t>(payloads[t]);
        for (uint32_t role = 0; role < PLATFORM_CORES_PER_BLOCKDIM; ++role)
            tables.counters[t].function_addresses[role] = reinterpret_cast<uint64_t>(count_launch);
    }
    PercounterLayout layout{};
    layout.task_count = tables.counters.size();
    layout.control_offset = offsetof(HostTables, control);
    layout.counters_offset = offsetof(HostTables, counters);
    ASSERT_TRUE(bind_range_calendar(image, layout, &tables, notify_addrs));

    std::vector<uint8_t> exec_storage;
    const uint8_t *exec_base = make_aligned_calendar_image_copy(image, exec_storage);
    ASSERT_NE(exec_base, nullptr);
    ASSERT_EQ(reinterpret_cast<uintptr_t>(exec_base) % 128U, 0U);
    ASSERT_EQ(reinterpret_cast<uintptr_t>(exec_base) % alignof(CalendarDispatch), 0U);
    const auto &exec_header = *reinterpret_cast<const CalendarRangeHeader *>(exec_base);
    ASSERT_EQ(exec_header.execution_bytes, image.bytes.size());

    const auto *lanes = reinterpret_cast<const CalendarLane *>(exec_base + exec_header.lanes_offset);
    std::vector<std::pair<uint32_t, uint32_t>> task1_rows;
    for (uint32_t w = 0; w < exec_header.worker_count; ++w) {
        const auto *rows = reinterpret_cast<const CalendarExecutionRow *>(exec_base + lanes[w].rows_offset);
        for (uint32_t r = 0; r < lanes[w].row_count; ++r) {
            const uint32_t dispatch_off = calendar_dispatch_offset(rows[r].dispatch_and_barriers);
            const auto *dispatch = reinterpret_cast<const CalendarDispatch *>(exec_base + dispatch_off);
            ASSERT_EQ(reinterpret_cast<uintptr_t>(dispatch) % alignof(CalendarDispatch), 0U);
            ASSERT_NE(dispatch->extra_offset, 0U);
            const auto *emitted = reinterpret_cast<const CalendarExecutionExtra *>(exec_base + dispatch->extra_offset);
            if (emitted->task_id == 1U) {
                EXPECT_NE(rows[r].flags & CALENDAR_EXEC_PREDICATE, 0U);
                task1_rows.emplace_back(w, r);
            }
        }
    }
    ASSERT_EQ(task1_rows.size(), 2U);
    std::array<PercounterSsbufRegion, kClusters> ssbufs{};
    const auto run_single_row = [&](uint32_t worker_id, uint32_t row_idx) {
        LaneConfig cfg = producer;
        cfg.control = &tables.control;
        cfg.counters = tables.counters.data();
        cfg.task_count = static_cast<uint32_t>(tables.counters.size());
        cfg.run_generation = part_a_generation;
        cfg.cluster_index = static_cast<int32_t>(worker_id % kClusters);
        cfg.cluster_lane = 0;
        cfg.bind_ssbuf(&ssbufs[cfg.cluster_index]);
        CalendarLane single = lanes[worker_id];
        single.rows_offset += row_idx * sizeof(CalendarExecutionRow);
        single.row_count = 1;
        single.business_end = 1;
        single.exit_wait_offset = 0;
        single.exit_wait_count = 0;
        CalendarSyncState boundaries{};
        return percounter_calendar_execute_lane<false, false>(
            cfg, exec_base, exec_header.execution_bytes, single, boundaries
        );
    };
    // Execute the second row first, then flip gate1 to 0 before the remaining row runs.
    ASSERT_TRUE(run_single_row(task1_rows[1].first, task1_rows[1].second));
    gate1 = 0;
    ASSERT_TRUE(run_single_row(task1_rows[0].first, task1_rows[0].second));
    EXPECT_EQ(payload1.args[0], 2);
    const uint32_t task1_slot = image.completion.tasks[1].slot;
    ASSERT_LT(task1_slot, notify_slots.size());
    EXPECT_EQ(notify_slots[task1_slot].value, 2U);
}

TEST_F(CalendarDeferTest, SharedPredicateGraphInstancesIsolateAndReplaySnapshot) {
    // Two instances of the same cooperative MIX Graph template with opposite gates,
    // each feeding a Graph-body downstream consumer, followed by same-capture replays across
    // both START generation wraparound (without resetting counters) and counters snapshot reset.
    constexpr uint32_t kClusters = 2;
    constexpr uint32_t kWorkers = kClusters * PLATFORM_CORES_PER_BLOCKDIM;
    const BodyTaskShape body_shapes[] = {
        {7, true, true, 2, 6},    // body 0: 2-block 3-role predicated MIX
        {1, false, false, 1, 1},  // body 1: downstream consumer waiting on body 0
    };
    const int32_t offsets[] = {0, 0, 1};
    const int32_t fanins[] = {0};
    HostGraphTemplate body;
    ASSERT_EQ(build_graph_template(body_shapes, 2, offsets, fanins, 1, kWorkers, &body).status, TemplateStatus::OK);

    const std::vector<GraphInvocationInput> invocations{{0, 0}, {1, 0}};
    const GraphPlanInput graphs{&body, 1, invocations.data(), invocations.size()};
    std::vector<TaskInput> outer(2);
    outer[0].active_mask = 1;
    outer[0].graph_invocation = 0;
    outer[1].active_mask = 1;
    outer[1].graph_invocation = 1;

    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(outer, graphs, &phases));
    std::vector<std::shared_ptr<CalendarPlan>> plans(phases.size());
    std::vector<RangeCalendarInput> inputs;
    for (size_t p = 0; p < phases.size(); ++p) {
        plans[p] = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phases[p].tasks, kClusters, {}, plans[p].get()));
        inputs.push_back({&phases[p], plans[p], false});
    }
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar(inputs, graphs, static_cast<uint32_t>(outer.size()), kClusters, &image));

    const auto header = image.load<CalendarRangeHeader>(0);
    ASSERT_EQ(image.completion.tasks.size(), 6U);
    const uint32_t inst0_mix = 2;
    const uint32_t inst0_consumer = 3;
    const uint32_t inst1_mix = 4;
    const uint32_t inst1_consumer = 5;
    const auto patch0 =
        image.load<CalendarDispatchPatch>(header.patch_offset + inst0_mix * sizeof(CalendarDispatchPatch));
    const auto patch0_cons =
        image.load<CalendarDispatchPatch>(header.patch_offset + inst0_consumer * sizeof(CalendarDispatchPatch));
    const auto patch1 =
        image.load<CalendarDispatchPatch>(header.patch_offset + inst1_mix * sizeof(CalendarDispatchPatch));
    const auto patch1_cons =
        image.load<CalendarDispatchPatch>(header.patch_offset + inst1_consumer * sizeof(CalendarDispatchPatch));
    ASSERT_NE(patch0.predicate_extra_offset, 0U);
    ASSERT_NE(patch1.predicate_extra_offset, 0U);
    EXPECT_NE(patch0.predicate_extra_offset, patch1.predicate_extra_offset);
    const auto extra0 = image.load<CalendarExecutionExtra>(patch0.predicate_extra_offset);
    const auto extra1 = image.load<CalendarExecutionExtra>(patch1.predicate_extra_offset);
    EXPECT_EQ(extra0.task_id, inst0_mix);
    EXPECT_EQ(extra1.task_id, inst1_mix);
    EXPECT_EQ(extra0.shared_predicate, 1U);
    EXPECT_EQ(extra1.shared_predicate, 1U);

    struct GraphHostTables {
        PercounterControl control{};
        PercounterGraphPrepare prepare{};
        std::array<PercounterCounter, 6> counters{};
    } tables{};
    tables.control.cluster_count = kClusters;
    tables.control.aiv_per_cluster = PLATFORM_AIV_CORES_PER_BLOCKDIM;
    tables.control.graph_invocation_count = invocations.size();
    tables.control.graph_prepare_offset = offsetof(GraphHostTables, prepare);
    tables.control.counters_offset = offsetof(GraphHostTables, counters);
    tables.control.task_count = tables.counters.size();
    tables.control.table_task_count = tables.counters.size();
    tables.control.image_bytes = sizeof(GraphHostTables);
    for (uint32_t c = 0; c < kClusters; ++c)
        tables.prepare.cluster_ready[c].state = uint64_t{2} << PERCOUNTER_GRAPH_READY_STEP_SHIFT;

    std::vector<CalendarTestNotifySlot> notify_slots(header.notify_slots_count);
    std::vector<uint64_t> notify_addrs(header.notify_slots_count);
    for (size_t i = 0; i < notify_slots.size(); ++i)
        notify_addrs[i] = reinterpret_cast<uint64_t>(&notify_slots[i].value);
    PercounterLayout layout{};
    layout.task_count = tables.counters.size();
    layout.control_offset = offsetof(GraphHostTables, control);
    layout.counters_offset = offsetof(GraphHostTables, counters);
    ASSERT_TRUE(bind_range_calendar(image, layout, &tables, notify_addrs));

    std::vector<uint8_t> exec_storage;
    uint8_t *exec_base = make_aligned_calendar_image_copy(image, exec_storage);
    ASSERT_NE(exec_base, nullptr);
    ASSERT_EQ(reinterpret_cast<uintptr_t>(exec_base) % 128U, 0U);
    ASSERT_EQ(reinterpret_cast<uintptr_t>(exec_base) % alignof(CalendarDispatch), 0U);
    auto &exec_header = *reinterpret_cast<CalendarRangeHeader *>(exec_base);
    for (uint32_t w = 0; w < kWorkers; ++w)
        ASSERT_TRUE(assemble_calendar_lane(exec_base, exec_header, w));

    alignas(32) int32_t gate0 = 1;
    alignas(32) int32_t gate1 = 0;
    SchedulerDispatchPredicate pred0 = make_gt_zero_predicate(gate0);
    SchedulerDispatchPredicate pred1 = make_gt_zero_predicate(gate1);
    DispatchPayload payload0{}, payload0_cons{}, payload1{}, payload1_cons{};
    const PercounterKernelFunc count_launch = [](int64_t *arguments) {
        __atomic_fetch_add(&arguments[0], INT64_C(1), __ATOMIC_ACQ_REL);
    };
    const auto patch_task = [&](const CalendarDispatchPatch &patch, SchedulerDispatchPredicate *pred,
                                DispatchPayload &payload, uint32_t expected_roles) {
        if (pred != nullptr) {
            auto *emitted_extra = reinterpret_cast<CalendarExecutionExtra *>(exec_base + patch.predicate_extra_offset);
            emitted_extra->predicate_address = reinterpret_cast<uint64_t>(pred);
        }
        uint32_t patched_roles = 0;
        for (uint32_t role = 0; role < PLATFORM_CORES_PER_BLOCKDIM; ++role) {
            if (patch.dispatch_offsets[role] == 0U) continue;
            ++patched_roles;
            for (uint32_t replica = 0; replica < CALENDAR_DISPATCH_REPLICAS; ++replica) {
                auto *dispatch = reinterpret_cast<CalendarDispatch *>(
                    exec_base + patch.dispatch_offsets[role] + replica * patch.dispatch_replica_stride
                );
                ASSERT_EQ(reinterpret_cast<uintptr_t>(dispatch) % alignof(CalendarDispatch), 0U);
                dispatch->kernel_entry = reinterpret_cast<uint64_t>(count_launch);
                dispatch->args_address = reinterpret_cast<uint64_t>(&payload);
            }
        }
        EXPECT_EQ(patched_roles, expected_roles);
    };
    patch_task(patch0, &pred0, payload0, 3U);
    patch_task(patch0_cons, nullptr, payload0_cons, 1U);
    patch_task(patch1, &pred1, payload1, 3U);
    patch_task(patch1_cons, nullptr, payload1_cons, 1U);

    // Save the initial zeroed counter table snapshot (models RTS capture-replay snapshot reset).
    const auto counters_snapshot = tables.counters;
    const auto *lanes = reinterpret_cast<const CalendarLane *>(exec_base + exec_header.lanes_offset);
    const auto run_all_workers = [&](uint32_t previous_lifecycle) {
        std::array<PercounterSsbufRegion, kClusters> ssbufs{};
        std::vector<uint64_t> arrivals(exec_header.boundary_count, 0);
        std::array<bool, kWorkers> ok{};
        std::vector<std::thread> threads;
        threads.reserve(kWorkers);
        for (uint32_t w = 0; w < kWorkers; ++w) {
            threads.emplace_back([&, w] {
                const auto binding = percounter_prepare_lane_binding(
                    &tables.control, static_cast<int>(w), kClusters, previous_lifecycle
                );
                LaneConfig cfg = producer;
                cfg.control = &tables.control;
                cfg.counters = binding.counters;
                cfg.task_count = binding.task_count;
                cfg.run_generation = binding.generation;
                const bool is_cube = w < kClusters;
                cfg.cluster_index = static_cast<int32_t>(is_cube ? w : (w - kClusters) / 2U);
                cfg.cluster_lane = is_cube ? 0U : 1U + ((w - kClusters) % 2U);
                cfg.graph_ready_state = &tables.prepare.cluster_ready[cfg.cluster_index].state;
                cfg.bind_ssbuf(&ssbufs[cfg.cluster_index]);
                CalendarSyncState boundaries{exec_header.boundary_count};
                boundaries.graphs_entered = exec_header.initial_graph_invocation != 0 ? 1U : 0U;
                boundaries.participants = kWorkers;
                boundaries.arrivals = arrivals.empty() ? nullptr : arrivals.data();
                ok[w] = percounter_calendar_execute_lane<false, false>(
                    cfg, exec_base, exec_header.execution_bytes, lanes[w], boundaries
                );
            });
        }
        for (auto &t : threads)
            t.join();
        for (uint32_t w = 0; w < kWorkers; ++w)
            EXPECT_TRUE(ok[w]) << "worker=" << w;
    };

    const uint32_t inst0_slot = image.completion.tasks[inst0_mix].slot;
    const uint32_t inst1_slot = image.completion.tasks[inst1_mix].slot;
    ASSERT_LT(inst0_slot, notify_slots.size());
    ASSERT_LT(inst1_slot, notify_slots.size());
    const uint32_t inst0_expected_final =
        inst0_slot == inst1_slot ? image.completion.tasks[inst1_mix].target : image.completion.tasks[inst0_mix].target;
    EXPECT_EQ(image.completion.tasks[inst0_mix].target, 6U);
    EXPECT_EQ(image.completion.tasks[inst1_mix].target, inst0_slot == inst1_slot ? 12U : 6U);

    // Verify percounter_prepare_lane_context wires binding.generation into cfg.run_generation.
    {
        const uint32_t prev = (AICORE_LIFECYCLE_GENERATION_MASK - 2U) | AICORE_LIFECYCLE_EXIT_BIT;
        const auto binding = percounter_prepare_lane_binding(&tables.control, 0, kClusters, prev);
        LaneConfig bound_cfg{};
        percounter_prepare_lane_context(
            bound_cfg, &tables.control, 0, binding, {0, 0}, kClusters, PLATFORM_AIV_CORES_PER_BLOCKDIM
        );
        EXPECT_EQ(bound_cfg.run_generation, aicore_lifecycle_next_start(prev) + 1U);
        EXPECT_EQ(bound_cfg.run_generation, binding.generation);
    }

    // Round 1: highest 31-bit START generation (0x7fffffff); inst0 hits, inst1 skips.
    const uint32_t prev_round1 = (AICORE_LIFECYCLE_GENERATION_MASK - 2U) | AICORE_LIFECYCLE_EXIT_BIT;
    const uint64_t gen_round1 = aicore_lifecycle_next_start(prev_round1) + 1U;
    run_all_workers(prev_round1);
    EXPECT_EQ(payload0.args[0], 6);
    EXPECT_EQ(payload0_cons.args[0], 1);
    EXPECT_EQ(payload1.args[0], 0);
    EXPECT_EQ(payload1_cons.args[0], 1);
    EXPECT_EQ(notify_slots[inst0_slot].value, inst0_expected_final);
    EXPECT_EQ(notify_slots[inst1_slot].value, image.completion.tasks[inst1_mix].target);
    EXPECT_EQ(tables.counters[inst0_mix].calendar_predicate_decision, (gen_round1 << 2) + 1U);
    EXPECT_EQ(tables.counters[inst1_mix].calendar_predicate_decision, (gen_round1 << 2) + 2U);

    // Round 2 (same-capture replay across START wrap without resetting counters):
    // generation wraps to 1 (< gen_round1), flip both gates, verify opposite outcomes.
    const uint32_t prev_round2 = AICORE_LIFECYCLE_GENERATION_MASK | AICORE_LIFECYCLE_EXIT_BIT;
    const uint64_t gen_round2 = aicore_lifecycle_next_start(prev_round2) + 1U;
    ASSERT_EQ(gen_round2, 1U);
    for (auto &slot : notify_slots)
        slot.value = 0;
    payload0.args[0] = 0;
    payload0_cons.args[0] = 0;
    payload1.args[0] = 0;
    payload1_cons.args[0] = 0;
    gate0 = 0;
    gate1 = 1;
    run_all_workers(prev_round2);
    EXPECT_EQ(payload0.args[0], 0);
    EXPECT_EQ(payload0_cons.args[0], 1);
    EXPECT_EQ(payload1.args[0], 6);
    EXPECT_EQ(payload1_cons.args[0], 1);
    EXPECT_EQ(notify_slots[inst0_slot].value, inst0_expected_final);
    EXPECT_EQ(notify_slots[inst1_slot].value, image.completion.tasks[inst1_mix].target);
    EXPECT_EQ(tables.counters[inst0_mix].calendar_predicate_decision, (gen_round2 << 2) + 2U);
    EXPECT_EQ(tables.counters[inst1_mix].calendar_predicate_decision, (gen_round2 << 2) + 1U);

    // Round 3 (same-capture snapshot reset at the same generation): restore zeroed counters,
    // flip gates back, and confirm opposite outcomes again on the identical image.
    tables.counters = counters_snapshot;
    for (auto &slot : notify_slots)
        slot.value = 0;
    payload0.args[0] = 0;
    payload0_cons.args[0] = 0;
    payload1.args[0] = 0;
    payload1_cons.args[0] = 0;
    gate0 = 1;
    gate1 = 0;
    run_all_workers(prev_round2);
    EXPECT_EQ(payload0.args[0], 6);
    EXPECT_EQ(payload0_cons.args[0], 1);
    EXPECT_EQ(payload1.args[0], 0);
    EXPECT_EQ(payload1_cons.args[0], 1);
    EXPECT_EQ(notify_slots[inst0_slot].value, inst0_expected_final);
    EXPECT_EQ(notify_slots[inst1_slot].value, image.completion.tasks[inst1_mix].target);
    EXPECT_EQ(tables.counters[inst0_mix].calendar_predicate_decision, (gen_round2 << 2) + 1U);
    EXPECT_EQ(tables.counters[inst1_mix].calendar_predicate_decision, (gen_round2 << 2) + 2U);
}

TEST_F(CalendarDeferTest, SuccessorHintsPreserveContinuousLaneOrderAcrossSyncAll) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow rows[4];
        CalendarDispatch dispatches[3];
        CalendarExecutionExtra extra;
        CalendarWait boundary_wait;
    } program{};
    DispatchPayload args{};
    const PercounterKernelFunc first = [](int64_t *args) {
        args[0] = args[0] * 10 + 1;
    };
    const PercounterKernelFunc second = [](int64_t *args) {
        args[0] = args[0] * 10 + 2;
    };
    const auto *base = reinterpret_cast<const uint8_t *>(&program);
    for (uint32_t i = 0; i < 3; ++i) {
        auto &row = program.rows[i == 2 ? 3 : i];
        row.dispatch_and_barriers = offsetof(Program, dispatches) + i * sizeof(CalendarDispatch);
        row.block_count = 1;
        if (i != 0) row.flags |= CALENDAR_EXEC_SYNC_START;
        if (i < 2) row.flags |= CALENDAR_EXEC_PREFETCH_SUCCESSOR;
        auto &dispatch = program.dispatches[i];
        dispatch.extra_offset = offsetof(Program, extra);
        dispatch.args_address = reinterpret_cast<uint64_t>(&args);
    }
    program.rows[1].flags |= CALENDAR_EXEC_NEXT_SYNC_ALL;
    program.rows[2] = {offsetof(Program, boundary_wait), 1, 0, 0, 1, CALENDAR_EXEC_SYNC_ALL};
    program.dispatches[0].kernel_entry = reinterpret_cast<uint64_t>(first);
    program.dispatches[1].kernel_entry = reinterpret_cast<uint64_t>(second);
    program.dispatches[2].kernel_entry = reinterpret_cast<uint64_t>(first);
    alignas(8) uint32_t ready = 2;
    program.boundary_wait = {reinterpret_cast<uint64_t>(&ready) | CALENDAR_WAIT_NOTIFY, 3};
    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);
    const CalendarLane lane{offsetof(Program, rows), 4, 4, 0, 0, 0, 0};
    uint64_t arrivals = 2;
    const auto run = [&] {
        CalendarSyncState boundaries{1};
        boundaries.participants = 3;
        boundaries.arrivals = &arrivals;
        return percounter_calendar_execute_lane<true, true>(producer, base, sizeof(program), lane, boundaries);
    };
    lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    EXPECT_FALSE(run());
    EXPECT_EQ(control.lane_error, 0U);
    EXPECT_EQ(args.args[0], 12);
    EXPECT_EQ(arrivals, 2U);
    args.args[0] = 0;
    percounter_gm_store(ready, uint32_t{3});
    lifecycle = 0;
    ASSERT_TRUE(run());
    EXPECT_EQ(args.args[0], 121);
}

TEST_F(CalendarDeferTest, PlainMixUsesPerLaneOrdinalsForArrivalsAndRelease) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow rows[4];
        CalendarLocalJoin join;
        CalendarDispatch dispatch;
    } program{};
    DispatchPayload arguments{};
    const PercounterKernelFunc kernel = [](int64_t *) {};
    program.dispatch.kernel_entry = reinterpret_cast<uint64_t>(kernel);
    program.dispatch.args_address = reinterpret_cast<uint64_t>(&arguments);
    program.join = {{2, 1, 3}, 0};
    constexpr uint32_t base = 8;
    PercounterSsbufRegion cluster{};
    const auto run = [&](uint32_t lane) {
        auto cfg = producer;
        cfg.cluster_lane = lane;
        cfg.bind_ssbuf(&cluster);
        CalendarLane calendar{};
        calendar.rows_offset = offsetof(Program, rows);
        calendar.row_count = program.join.arrive[lane] + 1;
        calendar.business_end = calendar.row_count;
        for (auto &row : program.rows)
            row = {offsetof(Program, dispatch), 0, 0, 1, 0, static_cast<uint16_t>(lane)};
        program.rows[0] = {0, 1, static_cast<uint16_t>(base), 0, 0, CALENDAR_EXEC_SYNC_ALL};
        program.rows[calendar.row_count - 1].mix_delta = offsetof(Program, join);
        uint64_t arrivals = 2;
        CalendarSyncState boundaries{1};
        boundaries.participants = 3;
        boundaries.arrivals = &arrivals;
        return percounter_calendar_execute_lane<false, false, true>(
            cfg, reinterpret_cast<const uint8_t *>(&program), sizeof(program), calendar, boundaries
        );
    };

    // EXIT makes a missing peer token fail deterministically at its first slow poll.
    lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    percounter_ssbuf_store_field(&cluster.mix.release[0], base + 1);
    EXPECT_FALSE(run(1));
    EXPECT_EQ(percounter_ssbuf_load_field(&cluster.mix.arrive[1]), base + 1);
    percounter_ssbuf_store_field(&cluster.mix.arrive[2], base + 2);
    EXPECT_FALSE(run(0));
    EXPECT_EQ(percounter_ssbuf_load_field(&cluster.mix.release[0]), base + 1);
    EXPECT_FALSE(run(2));
    EXPECT_EQ(percounter_ssbuf_load_field(&cluster.mix.arrive[2]), base + 3);
    ASSERT_TRUE(run(0));
    EXPECT_EQ(percounter_ssbuf_load_field(&cluster.mix.release[0]), base + 2);
    EXPECT_TRUE(run(1));
    EXPECT_TRUE(run(2));
}

struct GraphGateWorkerGuard {
    uint64_t *ready_state;
    uint32_t *lifecycle_word;
    std::thread &thread;
    ~GraphGateWorkerGuard() {
        if (thread.joinable()) {
            percounter_gm_store(*ready_state, PERCOUNTER_GRAPH_READY_FAILED);
            __atomic_store_n(lifecycle_word, AICORE_LIFECYCLE_EXIT_BIT, __ATOMIC_RELEASE);
            thread.join();
        }
    }
};

struct GraphGateStateImage {
    PercounterControl control{};
    PercounterGraphPrepare prepare{};
    explicit GraphGateStateImage(uint64_t invocations) {
        control.graph_invocation_count = invocations;
        control.graph_prepare_offset = offsetof(GraphGateStateImage, prepare);
        control.image_bytes = sizeof(GraphGateStateImage);
    }
    LaneConfig bind_lane(const LaneConfig &base, PercounterSsbufRegion &ssbuf, int32_t cluster, uint32_t replica = 0) {
        LaneConfig cfg = base;
        cfg.control = &control;
        cfg.cluster_index = cluster;
        cfg.dispatch_replica = replica;
        cfg.graph_ready_state = &prepare.cluster_ready[cluster].state;
        cfg.bind_ssbuf(&ssbuf);
        return cfg;
    }
};

inline bool wait_for_unready_gate(uint64_t &waits) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (percounter_gm_read(waits) == 0U && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    return percounter_gm_read(waits) >= 1U;
}

TEST_F(CalendarDeferTest, GraphEntrySyncAllWaitsForLocalClusterSectorAndLateReplica) {
    for (const bool second_graph_replica : {false, true}) {
        GraphGateStateImage state{second_graph_replica ? 2U : 1U};
        struct Program {
            CalendarRangeHeader header;
            alignas(128) CalendarExecutionRow rows[3];
            alignas(128) CalendarDispatchLine replicas[CALENDAR_DISPATCH_REPLICAS];
            CalendarExecutionExtra extra;
        } program{};

        DispatchPayload first_args{}, second_args{};
        second_args.args[0] = 41;
        const PercounterKernelFunc add_one = [](int64_t *values) {
            values[0] += 1;
        };
        const uint32_t replica = second_graph_replica ? 2U : 0U;
        const int32_t cluster = second_graph_replica ? 0 : 2;
        const uint64_t target_step = second_graph_replica ? 2U : 1U;
        constexpr uint32_t first_off = offsetof(Program, replicas);
        program.replicas[replica].records[0].kernel_entry = reinterpret_cast<uint64_t>(add_one);
        program.replicas[replica].records[0].args_address = reinterpret_cast<uint64_t>(&first_args);
        program.replicas[replica].records[0].extra_offset = program.replicas[replica].records[1].extra_offset =
            offsetof(Program, extra);
        program.rows[0] = {first_off, 0, 0, 1, 0, CALENDAR_EXEC_NEXT_SYNC_ALL};
        program.rows[1] = {0, 1, 0,
                           0, 0, static_cast<uint16_t>(CALENDAR_EXEC_SYNC_ALL | CALENDAR_EXEC_SYNC_GRAPH_ENTRY)};
        program.rows[2] = {
            first_off + static_cast<uint32_t>(sizeof(CalendarDispatch)),
            0,
            0,
            1,
            0,
            static_cast<uint16_t>(second_graph_replica ? 0U : CALENDAR_EXEC_SYNC_START)
        };
        state.prepare.cluster_ready[1].state = uint64_t{1} << PERCOUNTER_GRAPH_READY_STEP_SHIFT;
        if (second_graph_replica) {
            state.prepare.cluster_ready[0].state = uint64_t{1} << PERCOUNTER_GRAPH_READY_STEP_SHIFT;
        }

        lifecycle = 0;
        PercounterSsbufRegion ssbuf{};
        const auto cfg = state.bind_lane(producer, ssbuf, cluster, replica);
        CalendarLane lane{};
        lane.rows_offset = offsetof(Program, rows);
        lane.row_count = lane.business_end = 3;
        if (second_graph_replica) {
            lane.flags = CALENDAR_LANE_PLAIN_CALLS;
            lane.dispatch_replica_stride = sizeof(CalendarDispatchLine);
        }
        uint64_t arrivals = 2;
        uint64_t waits = 0;
        bool finished = false;
        std::thread worker([&] {
            CalendarSyncState boundaries{1};
            boundaries.graphs_entered = second_graph_replica ? 1U : 0U;
            boundaries.participants = 3;
            boundaries.arrivals = &arrivals;
            boundaries.graph_ready_waits = &waits;
            finished = percounter_calendar_execute_lane<false, false, true>(
                cfg, reinterpret_cast<const uint8_t *>(&program), sizeof(program), lane, boundaries
            );
        });
        GraphGateWorkerGuard cleanup{&state.prepare.cluster_ready[cluster].state, &lifecycle, worker};

        ASSERT_TRUE(wait_for_unready_gate(waits));
        EXPECT_EQ(first_args.args[0], 1);
        EXPECT_EQ(percounter_gm_read(arrivals), 2U);
        EXPECT_EQ(second_args.args[0], 41);

        program.replicas[replica].records[1].kernel_entry = reinterpret_cast<uint64_t>(add_one);
        program.replicas[replica].records[1].args_address = reinterpret_cast<uint64_t>(&second_args);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        percounter_gm_store(
            state.prepare.cluster_ready[cluster].state, target_step << PERCOUNTER_GRAPH_READY_STEP_SHIFT
        );

        worker.join();
        EXPECT_TRUE(finished);
        EXPECT_EQ(state.control.lane_error, 0U);
        EXPECT_EQ(percounter_gm_read(arrivals), 3U);
        EXPECT_EQ(second_args.args[0], 42);
    }
}

TEST_F(CalendarDeferTest, GraphPrepareFailureAndPredecessorAbortStopWaitingLanesWithoutSyncAll) {
    for (const bool wait_then_abort : {false, true}) {
        GraphGateStateImage state{2};
        struct Program {
            CalendarRangeHeader header;
            CalendarExecutionRow rows[2];
            CalendarDispatch dispatch;
            CalendarExecutionExtra extra;
        } program{};

        DispatchPayload args{};
        const PercounterKernelFunc kernel = [](int64_t *values) {
            values[0] += 7;
        };
        program.dispatch.kernel_entry = reinterpret_cast<uint64_t>(kernel);
        program.dispatch.args_address = reinterpret_cast<uint64_t>(&args);
        program.dispatch.extra_offset = offsetof(Program, extra);
        program.rows[0] = {offsetof(Program, dispatch), 0, 0, 1, 0, CALENDAR_EXEC_NEXT_SYNC_ALL};
        program.rows[1] = {0, 1, 0,
                           0, 0, static_cast<uint16_t>(CALENDAR_EXEC_SYNC_ALL | CALENDAR_EXEC_SYNC_GRAPH_ENTRY)};

        const uint64_t ready_step1 = uint64_t{1} << PERCOUNTER_GRAPH_READY_STEP_SHIFT;
        state.prepare.cluster_ready[0].state =
            wait_then_abort ? ready_step1 : (ready_step1 | PERCOUNTER_GRAPH_READY_FAILED);

        PercounterSsbufRegion cluster{};
        const auto cfg = state.bind_lane(producer, cluster, /*cluster=*/0);
        const CalendarLane lane{offsetof(Program, rows), 2, 2, 0, 0, 0, 0};
        uint64_t arrival = 2;
        uint64_t waits = 0;
        done = 0;
        bool finished = true;
        std::thread worker([&] {
            CalendarSyncState boundaries{1};
            boundaries.graphs_entered = 1;
            boundaries.boundary_credit = percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&done));
            boundaries.participants = 3;
            boundaries.arrivals = &arrival;
            boundaries.graph_ready_waits = &waits;
            finished = percounter_calendar_execute_lane<false, false, true>(
                cfg, reinterpret_cast<const uint8_t *>(&program), sizeof(program), lane, boundaries
            );
        });
        GraphGateWorkerGuard cleanup{&state.prepare.cluster_ready[0].state, &lifecycle, worker};

        if (wait_then_abort) {
            ASSERT_TRUE(wait_for_unready_gate(waits));
            ASSERT_EQ(lifecycle, 0U);
            percounter_gm_store(state.prepare.cluster_ready[0].state, ready_step1 | PERCOUNTER_GRAPH_READY_FAILED);
        }
        worker.join();
        EXPECT_FALSE(finished);
        EXPECT_EQ(lifecycle, 0U);
        EXPECT_EQ(state.control.lane_error, 0U);
        EXPECT_EQ(args.args[0], 7);
        EXPECT_EQ(done, 0U);
        EXPECT_EQ(percounter_gm_read(arrival), 2U);
    }
}

TEST_F(CalendarDeferTest, SharedInputUsesTheOwnerOrdinalInContinuousPhases) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow rows[8];
        CalendarDispatch dispatch;
        CalendarWait wait;
        CalendarExecutionExtra extra;
    } program{};
    const PercounterKernelFunc kernel = [](int64_t *) {};
    DispatchPayload arguments{};
    program.dispatch.kernel_entry = reinterpret_cast<uint64_t>(kernel);
    program.dispatch.args_address = reinterpret_cast<uint64_t>(&arguments);
    program.dispatch.waits_offset = offsetof(Program, wait);
    program.dispatch.extra_offset = offsetof(Program, extra);
    program.wait = {reinterpret_cast<uint64_t>(&done) | CALENDAR_WAIT_NOTIFY, 1};
    constexpr uint32_t base = 8;
    for (const bool plain : {true, false}) {
        SCOPED_TRACE(plain);
        const uint32_t owner_ordinal = plain ? 2 : 6;
        PercounterSsbufRegion cluster{};
        const auto run = [&](uint32_t lane) {
            auto cfg = producer;
            cfg.cluster_lane = lane;
            cfg.bind_ssbuf(&cluster);
            CalendarLane calendar{};
            calendar.rows_offset = offsetof(Program, rows);
            calendar.row_count = lane == 1 ? owner_ordinal + 2 : 3;
            calendar.business_end = calendar.row_count;
            const auto execute = plain ? percounter_calendar_execute_lane<false, false, true> :
                                         percounter_calendar_execute_lane<false, false>;
            uint64_t arrivals = 2;
            CalendarSyncState boundaries{1};
            boundaries.participants = 3;
            boundaries.arrivals = &arrivals;
            return execute(cfg, reinterpret_cast<const uint8_t *>(&program), sizeof(program), calendar, boundaries);
        };
        // A preceding phase has one business row. It is not part of the next phase's ordinal.
        for (auto &row : program.rows)
            row = {offsetof(Program, dispatch), 0, 0, 1, 0, 1};
        program.rows[0].flags |= CALENDAR_EXEC_NEXT_SYNC_ALL;
        program.rows[1] = {0, 1, static_cast<uint16_t>(base), 0, 0, CALENDAR_EXEC_SYNC_ALL};
        program.rows[owner_ordinal + 1] = {offsetof(Program, dispatch), 0, 0, 2, 1, 1 | CALENDAR_EXEC_INPUT_OWNER};
        lifecycle = 0;
        done = 1;
        ASSERT_TRUE(run(1));
        EXPECT_EQ(percounter_ssbuf_load_field(&cluster.mix.release[1]), base + owner_ordinal);
        program.rows[2] = {offsetof(Program, dispatch), owner_ordinal, 1, 2, 0, 2 | CALENDAR_EXEC_INPUT_FOLLOWER};
        done = 0;
        lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
        EXPECT_TRUE(run(2));
        percounter_ssbuf_store_field(&cluster.mix.release[1], base + owner_ordinal - 1);
        EXPECT_FALSE(run(2));
    }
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
    program.dispatch.extra_offset = offsetof(Program, extra);
    CalendarLane range{};
    range.rows_offset = offsetof(Program, rows);
    range.row_count = std::size(program.rows);
    for (auto &row : program.rows)
        row.dispatch_and_barriers = offsetof(Program, dispatch);
    range.business_end = range.row_count;
    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);
    control.lane_error = static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT);
    lifecycle = AICORE_LIFECYCLE_EXIT_BIT;

    EXPECT_TRUE(execute_profiled_lane(producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range));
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
    range.flags = CALENDAR_LANE_PLAIN_CALLS;
    CalendarSyncState boundaries{};
    const bool completed = percounter_calendar_execute_lane<false, false, true>(
        producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range, boundaries
    );
    ASSERT_TRUE(completed);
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
    program.dispatch.extra_offset = offsetof(Program, extra);
    CalendarLane range{};
    range.rows_offset = offsetof(Program, rows);
    range.row_count = std::size(program.rows);
    for (auto &row : program.rows)
        row.dispatch_and_barriers = offsetof(Program, dispatch);
    range.business_end = range.row_count;
    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);
    PercounterProfileBuffer profile{};
    std::array<PercounterTaskTiming, 2> records{};
    profile.task_capacity = records.size();
    uint32_t count = 0;
    producer.profile_buffer = &profile;
    producer.profile_task_count = &count;
    producer.task_records = records.data();

    EXPECT_TRUE(execute_profiled_lane(producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range));
    EXPECT_EQ(lifecycle, AICORE_LIFECYCLE_EXIT_BIT);
    EXPECT_EQ(control.lane_error, 0U);
    EXPECT_EQ(done, 2U);
    ASSERT_EQ(count, 2U);
    EXPECT_EQ(records.front().start, producer.work_window.start_cycle);
    EXPECT_EQ(records.back().finish, producer.work_window.end_cycle);
    EXPECT_GT(records.back().finish, records.front().start);
}

TEST_F(CalendarDeferTest, ExitDuringPmuCollectionAllowsTaskCredit) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow row;
        CalendarDispatch dispatch;
        CalendarExecutionExtra extra;
        CalendarPmuCell pmu;
        CalendarRowDiagnostics diagnostic;
    } program{};
    // The first PMU counter injects EXIT into the simulated lifecycle word during collection.
    std::array<uint32_t, REG_MMIO_PMU_CNT_TOTAL1_OFFSET / sizeof(uint32_t) + 1> pmu_regs{};
    pmu_regs[REG_MMIO_PMU_CNT0_OFFSET / sizeof(uint32_t)] = AICORE_LIFECYCLE_EXIT_BIT;
    producer.pmu_reg_base = reinterpret_cast<uint64_t>(pmu_regs.data());
    producer.lifecycle_notify = &program.pmu.counters[0];
    DispatchPayload arguments{};
    const PercounterKernelFunc kernel = [](int64_t *) {};
    program.row.block_count = 1;
    program.dispatch.kernel_entry = reinterpret_cast<uint64_t>(kernel);
    program.dispatch.args_address = reinterpret_cast<uint64_t>(&arguments);
    program.dispatch.done_add_cmd = percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&done));
    program.dispatch.extra_offset = offsetof(Program, extra);
    CalendarLane range{};
    range.rows_offset = offsetof(Program, row);
    range.row_count = 1;
    program.row.dispatch_and_barriers = offsetof(Program, dispatch);
    range.business_end = range.row_count;
    program.diagnostic.pmu_offset = offsetof(Program, pmu);
    range.diagnostics_offset = offsetof(Program, diagnostic);
    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);
    EXPECT_TRUE(execute_profiled_lane(producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range));
    EXPECT_EQ(program.pmu.publication, CalendarPmuPublication::Executed);
    EXPECT_EQ(*producer.lifecycle_notify, AICORE_LIFECYCLE_EXIT_BIT);
    EXPECT_EQ(control.lane_error, 0U);
    EXPECT_EQ(done, 1U);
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
        reinterpret_cast<uint64_t>(kernel), reinterpret_cast<uint64_t>(&arguments), 0, offsetof(Program, wait),
        offsetof(Program, extra)
    };
    program.wait = {reinterpret_cast<uint64_t>(&done) | CALENDAR_WAIT_DEFER, (uint64_t{25} << 24) | 3};
    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);
    CalendarLane range{};
    range.rows_offset = offsetof(Program, row);
    range.row_count = 1;
    program.row.dispatch_and_barriers = offsetof(Program, dispatch);
    range.business_end = range.row_count;
    const auto run = [&] {
        return execute_profiled_lane(producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range);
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
    ASSERT_TRUE(percounter_calendar_seal(producer, &extra, &sample, 0, true, &deferred));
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
        CalendarExecutionRow rows[2][2];
        uint64_t arrivals;
        CalendarDispatch binding;
        CalendarWait wait;
        CalendarExecutionExtra extra;
    } program{};

    constexpr uint32_t phase_base = 8;
    constexpr uint32_t owner_ordinal = 1;
    constexpr uint32_t token = phase_base + owner_ordinal;
    program.rows[0][1] = {offsetof(Program, binding), owner_ordinal, 0, 2, 1, 1 | CALENDAR_EXEC_INPUT_OWNER};
    program.rows[1][1] = {offsetof(Program, binding), owner_ordinal, 1, 2, 0, 1 | CALENDAR_EXEC_INPUT_FOLLOWER};
    program.wait = wait;
    DispatchPayload arguments{};
    const PercounterKernelFunc kernel = [](int64_t *args) {
        __atomic_fetch_add(args, INT64_C(1), __ATOMIC_RELAXED);
    };
    program.binding = {
        reinterpret_cast<uint64_t>(kernel), reinterpret_cast<uint64_t>(&arguments), 0, offsetof(Program, wait),
        offsetof(Program, extra)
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
        const uint32_t sequence = phase_base;
        program.rows[row][0] = {0, 1, static_cast<uint16_t>(sequence), 0, 0, CALENDAR_EXEC_SYNC_ALL};
        program.arrivals = 0;
        const CalendarLane range{
            static_cast<uint32_t>(offsetof(Program, rows) + row * sizeof(program.rows[0])), 2, 2, 0, 0, 0, 0
        };
        CalendarSyncState boundaries{1};
        boundaries.participants = 1;
        boundaries.arrivals = &program.arrivals;
        return percounter_calendar_execute_lane<true, true>(
            lane, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range, boundaries
        );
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
    EXPECT_TRUE(percounter_calendar_wait_cluster_input(
        follower,
        [&] {
            return &direct;
        },
        1, 0
    ));
    EXPECT_EQ(percounter_ssbuf_load_field(&cluster.mix.release[1]), 0U);
}

TEST_F(CalendarDeferTest, ReleasedFollowerBindsTheFallbackWaitOnce) {
    PercounterSsbufRegion cluster{};
    LaneConfig follower = producer;
    follower.cluster_lane = 2;
    follower.bind_ssbuf(&cluster);
    percounter_ssbuf_store_release(&cluster.mix.release[1], 1);
    uint32_t reads = 0;
    const auto table = [&] {
        ++reads;
        return &wait;
    };
    EXPECT_TRUE(percounter_calendar_wait_cluster_input(follower, table, 1, 0));
    EXPECT_EQ(reads, 1U);
}

TEST_F(CalendarDeferTest, FollowerCanSettleItsOwnInputWhenTheOwnerCannotPublish) {
    seal(sample);
    signal = 1;
    PercounterSsbufRegion cluster{};
    LaneConfig follower = producer;
    follower.cluster_lane = 2;
    follower.bind_ssbuf(&cluster);
    uint32_t reads = 0;
    const auto table = [&] {
        ++reads;
        return &wait;
    };
    ASSERT_TRUE(percounter_calendar_wait_cluster_input(follower, table, 1, 0));
    EXPECT_EQ(reads, 1U);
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
        EXPECT_FALSE(
            percounter_calendar_wait_cluster_input<true>(
                follower,
                [&] {
                    return &header;
                },
                1, 0
            )
        );
        lifecycle = 0;
        done = defer_bit | 2;
        EXPECT_TRUE(
            percounter_calendar_wait_cluster_input<true>(
                follower,
                [&] {
                    return &header;
                },
                1, 0
            )
        );
        EXPECT_EQ(percounter_ssbuf_load_field(&cluster.mix.release[1]), 0U);
        EXPECT_EQ(control.async_settled, 0U);
    }
}

TEST_F(CalendarDeferTest, ASharedFusedOwnerKeepsItsOwnDeferredHelperAndRangeOrdinal) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow rows[2][2];
        uint64_t arrivals;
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
    program.rows[0][1] = {offsetof(Program, binding), 1, 0, 2, 1, 1 | CALENDAR_EXEC_FANIN | CALENDAR_EXEC_INPUT_OWNER};
    program.rows[1][1] = {
        offsetof(Program, binding), owner_ordinal, 1, 2, 0, 1 | CALENDAR_EXEC_FANIN | CALENDAR_EXEC_INPUT_FOLLOWER
    };
    program.waits[0] = {address | CALENDAR_WAIT_FUSED_FANIN, (uint64_t{2} << 32) | 2};
    program.waits[2] = {address | CALENDAR_WAIT_DEFER, (uint64_t{25} << 24) | 2};
    DispatchPayload arguments{};
    const PercounterKernelFunc kernel = [](int64_t *args) {
        __atomic_fetch_add(args, INT64_C(1), __ATOMIC_RELAXED);
    };
    program.binding = {
        reinterpret_cast<uint64_t>(kernel), reinterpret_cast<uint64_t>(&arguments), 0, offsetof(Program, waits),
        offsetof(Program, extra)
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
        const uint32_t sequence = phase_base + phase_offset;
        program.rows[row][0] = {0, 1, static_cast<uint16_t>(sequence), 0, 0, CALENDAR_EXEC_SYNC_ALL};
        program.arrivals = 0;
        const CalendarLane range{
            static_cast<uint32_t>(offsetof(Program, rows) + row * sizeof(program.rows[0])), 2, 2, 0, 0, 0, 0
        };
        CalendarSyncState boundaries{1};
        boundaries.participants = 1;
        boundaries.arrivals = &program.arrivals;
        return percounter_calendar_execute_lane<true, true>(
            lane, reinterpret_cast<const uint8_t *>(&program), sizeof(program), range, boundaries
        );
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
                ASSERT_TRUE(percounter_calendar_seal(lane, &extra, &samples[task], 0, false, &deferred));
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

// =============================================================================
// Direct-Call Run Side-Table Verification Suite (RUN_ABI v1)
// =============================================================================
namespace {
using namespace simpler::percounter;

struct DirectRunTestState {
    uint32_t single_callr_invocations{0};
    uint32_t phases_executed{0};
    uint32_t last_generation{0};
    std::vector<uint32_t> executed_task_ids;
    std::vector<std::pair<uint16_t, uint16_t>> executed_block_widths;
    std::vector<uint64_t> executed_args;
};
DirectRunTestState *g_direct_test_state = nullptr;

void direct_chain_entry_stub(
    const uint8_t *side_base, const CalendarDirectRun *run, uint64_t ssbuf_base, uint32_t worker, uint32_t generation
) {
    ASSERT_NE(side_base, nullptr);
    ASSERT_NE(run, nullptr);
    const auto inv = calendar_direct_unpack_invocation(side_base, run, ssbuf_base, worker, generation);
    ASSERT_NE(inv.phases, nullptr);
    ASSERT_NE(inv.phase_args, nullptr);
    ASSERT_NE(inv.lease, nullptr);
    ++g_direct_test_state->single_callr_invocations;
    g_direct_test_state->last_generation = inv.generation;
    for (uint16_t p = 0; p < inv.run->count; ++p) {
        ++g_direct_test_state->phases_executed;
        g_direct_test_state->executed_task_ids.push_back(inv.phases[p].task_id);
        g_direct_test_state->executed_block_widths.emplace_back(inv.phases[p].block, inv.phases[p].width);
        g_direct_test_state->executed_args.push_back(inv.phase_args[p]);
    }
}

uint64_t direct_chain_status_ok_stub(const uint8_t *, const CalendarDirectRun *run, uint64_t, uint32_t, uint32_t) {
    if (g_direct_test_state != nullptr) {
        ++g_direct_test_state->single_callr_invocations;
        g_direct_test_state->phases_executed += run->count;
    }
    return 0ULL;
}

uint64_t
direct_chain_status_fail_timeout_stub(const uint8_t *, const CalendarDirectRun *, uint64_t, uint32_t, uint32_t) {
    // task_id=17, post=0, edge_ordinal=2 (timeout)
    return (uint64_t{17U} << 32) | 2U;
}

uint64_t direct_chain_status_fail_shape_stub(const uint8_t *, const CalendarDirectRun *, uint64_t, uint32_t, uint32_t) {
    // task_id=19, format/shape error 0xffff
    return (uint64_t{19U} << 32) | 0xFFFFU;
}
}  // namespace

TEST(CalendarDirectRun, SideTableByteLayoutMatchesRunAbiV1) {
    CalendarDirectRun r{};
    r.entry_id = 7;
    r.arg_off = 64;
    r.phase_off = 128;
    r.edge_off = 192;
    r.count = 2;
    r.role = 0;
    r.block = 3;
    r.width = 28;
    r.lease_off = 224;
    r.flags = 0;
    uint8_t bytes[32];
    std::memcpy(bytes, &r, sizeof(bytes));
    const uint8_t expected[32] = {
        0x07, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0xc0, 0x00, 0x00, 0x00,
        0x02, 0x00, 0x00, 0x00, 0x03, 0x00, 0x1c, 0x00, 0xe0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    };
    EXPECT_EQ(std::memcmp(bytes, expected, 32), 0);
}

TEST(CalendarDirectRun, WidthTransitionsRelocationAndDualPassLp) {
    constexpr uint32_t kClusters = 32;
    std::vector<std::vector<int32_t>> deps = {{}, {0}, {1}, {2}, {3}};
    auto mk = [&](uint8_t core, uint32_t mask, int32_t blocks, size_t idx) {
        TaskInput t{};
        t.core_type_index = core;
        t.active_mask = mask;
        t.block_num = blocks;
        t.subtask_count = 1;
        t.fixed_cluster = true;
        t.cluster_base = 0;
        t.barrier_resources_available = true;
        t.fanin_count = static_cast<int32_t>(deps[idx].size());
        t.fanin_ids = deps[idx].empty() ? nullptr : deps[idx].data();
        return t;
    };
    std::vector<TaskInput> tasks = {
        mk(0, 1, 28, 0), mk(0, 1, 10, 1), mk(0, 1, 32, 2), mk(1, 2, 32, 3), mk(1, 2, 60, 4),
    };
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    CalendarPlan plan;
    ASSERT_TRUE(build_static_calendar(tasks, kClusters, {}, &plan));

    std::vector<CalendarDirectEntrySpec> entries = {
        {100, reinterpret_cast<uint64_t>(&direct_chain_entry_stub), CALENDAR_DIRECT_ROLE_AIC, 3},
        {101, reinterpret_cast<uint64_t>(&direct_chain_entry_stub), CALENDAR_DIRECT_ROLE_AIV_PURE, 3},
    };
    std::vector<uint64_t> sram_slots = {0x90001000ULL, 0x90001040ULL};
    std::vector<CalendarDirectChainCandidate> cands;
    for (uint32_t c = 0; c < 10; ++c) {
        CalendarDirectChainCandidate cand{};
        cand.entry_id = 0;
        cand.worker = c;
        cand.role = CALENDAR_DIRECT_ROLE_AIC;
        cand.layout_hash = 0x1111ULL + c;
        cand.event_bank_mask = (1U << 12);
        cand.sram_slot_indices = {0};
        CalendarDirectPhaseSpec p0{
            0,
            CALENDAR_REG_ALL_AIC,
            CALENDAR_REG_CTRL_HF32,
            CALENDAR_PHASE_EXT_CONSUMER | CALENDAR_PHASE_PUBLISH_GM,
            10,
            1,
            {},
            {{CALENDAR_EDGE_DDR_STORE_FENCE, CALENDAR_EDGE_DIR_POST, 0, 0, 0},
             {CALENDAR_EDGE_FFTS_SAME_TYPE, CALENDAR_EDGE_DIR_POST, CALENDAR_DIRECT_EV_CUBE_BARRIER, 0, 0}}
        };
        CalendarDirectPhaseSpec p1{
            1,
            CALENDAR_REG_CTRL_HF32,
            CALENDAR_REG_CTRL_HF32,
            CALENDAR_PHASE_EXT_CONSUMER | CALENDAR_PHASE_PUBLISH_GM,
            11,
            1,
            {},
            {{CALENDAR_EDGE_DDR_STORE_FENCE, CALENDAR_EDGE_DIR_POST, 0, 0, 0},
             {CALENDAR_EDGE_FFTS_SAME_TYPE, CALENDAR_EDGE_DIR_POST, CALENDAR_DIRECT_EV_CUBE_BARRIER, 0, 0}}
        };
        CalendarDirectPhaseSpec p2{
            2, CALENDAR_REG_CTRL_HF32, CALENDAR_REG_CTRL_HF32, CALENDAR_PHASE_PUBLISH_GM, 12, 1, {}, {}
        };
        cand.phases = {p0, p1, p2};
        cands.push_back(std::move(cand));
    }
    for (uint32_t aiv = 0; aiv < 32; ++aiv) {
        CalendarDirectChainCandidate cand{};
        cand.entry_id = 1;
        cand.worker = kClusters + aiv;
        cand.role = CALENDAR_DIRECT_ROLE_AIV_PURE;
        cand.layout_hash = 0x2222ULL + aiv;
        cand.sram_slot_indices = {1};
        CalendarDirectPhaseSpec p0{
            3,
            CALENDAR_REG_ALL_AIV,
            CALENDAR_REG_VECTOR_MASK,
            CALENDAR_PHASE_PURE_VECTOR_AXIS | CALENDAR_PHASE_EXT_CONSUMER | CALENDAR_PHASE_PUBLISH_GM,
            13,
            1,
            {},
            {{CALENDAR_EDGE_DDR_STORE_FENCE, CALENDAR_EDGE_DIR_POST, 0, 0, 0},
             {CALENDAR_EDGE_FFTS_SAME_TYPE, CALENDAR_EDGE_DIR_POST, CALENDAR_DIRECT_EV_VEC_BARRIER, 0, 0}}
        };
        CalendarDirectPhaseSpec p1{
            4,
            CALENDAR_REG_VECTOR_MASK,
            CALENDAR_REG_VECTOR_MASK,
            CALENDAR_PHASE_PURE_VECTOR_AXIS | CALENDAR_PHASE_PUBLISH_GM,
            14,
            1,
            {},
            {}
        };
        cand.phases = {p0, p1};
        cands.push_back(std::move(cand));
    }

    CalendarDirectBuildResult built;
    ASSERT_TRUE(build_calendar_direct_side_table(
        phases.front(), plan, kClusters, entries, sram_slots, cands, 0xAB1145ULL, built
    ));
    EXPECT_EQ(built.accepted_chains, 42U);
    EXPECT_EQ(built.fallback_chains, 0U);
    EXPECT_EQ(built.covered_rows, 10U * 3U + 32U * 2U);

    // Verify relocation offset binding, arg_sec deduplication, and generation update.
    std::vector<uint64_t> bound_entries = {0x100000ULL, 0x200000ULL};
    EXPECT_LT(built.arg_slot_local_tasks.size(), built.covered_rows);
    std::vector<uint64_t> bound_args(built.arg_slot_local_tasks.size(), 0x70000000ULL);
    ASSERT_TRUE(bind_calendar_direct_side_table(
        built.side_table_bytes, kClusters, bound_entries, 0x240000ULL, bound_args, sram_slots, 1
    ));
    const auto &hdr = *reinterpret_cast<const CalendarDirectSideTableHeader *>(built.side_table_bytes.data());
    const auto *ent_tbl =
        reinterpret_cast<const CalendarDirectEntry *>(built.side_table_bytes.data() + hdr.entry_table_off);
    EXPECT_EQ(ent_tbl[0].kernel_entry, 0x340000ULL);
    EXPECT_EQ(ent_tbl[1].kernel_entry, 0x440000ULL);

    // Consecutive generation gen=2 and exact dual-pass LP reduction proof on same frozen plan.
    ASSERT_TRUE(
        bind_calendar_direct_side_table(built.side_table_bytes, kClusters, bound_entries, 0, bound_args, sram_slots, 2)
    );
    std::vector<CalendarRowCost> costs(plan.rows.size(), CalendarRowCost{2000, 0});
    CalendarDualPassLpMetrics base_m{}, direct_m{};
    ASSERT_TRUE(evaluate_direct_run_dual_pass_lp(
        phases.front(), kClusters, plan, costs, calendar_event_costs, built.side_table_bytes, base_m, direct_m
    ));
    EXPECT_LT(direct_m.critical.critical_calls, base_m.critical.critical_calls);
    EXPECT_LT(direct_m.full_cycles, base_m.full_cycles);
    EXPECT_EQ(direct_m.zero_runtime_cycles, base_m.zero_runtime_cycles);
}

TEST(CalendarDirectRun, BranchSkipAndBystanderFallbackToOriginalRows) {
    constexpr uint32_t kClusters = 2;
    std::vector<std::vector<int32_t>> deps = {{}, {}, {1}, {1}};
    auto mk = [&](size_t idx, bool pred) {
        TaskInput t{};
        t.core_type_index = 0;
        t.active_mask = 1;
        t.block_num = 1;
        t.subtask_count = 1;
        t.fixed_cluster = true;
        t.cluster_base = 0;
        t.has_predicate = pred;
        t.barrier_resources_available = true;
        t.fanin_count = static_cast<int32_t>(deps[idx].size());
        t.fanin_ids = deps[idx].empty() ? nullptr : deps[idx].data();
        return t;
    };
    std::vector<TaskInput> tasks = {mk(0, true), mk(1, false), mk(2, false), mk(3, false)};
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    CalendarPlan plan;
    ASSERT_TRUE(build_static_calendar(tasks, kClusters, {}, &plan));

    std::vector<CalendarDirectEntrySpec> entries = {
        {200, reinterpret_cast<uint64_t>(&direct_chain_entry_stub), CALENDAR_DIRECT_ROLE_AIC, 3},
    };
    CalendarDirectChainCandidate c_pred{};
    c_pred.entry_id = 0;
    c_pred.worker = 0;
    c_pred.role = CALENDAR_DIRECT_ROLE_AIC;
    c_pred.phases = {{0, 0, 0, 0, 1, 0, {}, {}}, {1, 0, 0, 0, 2, 0, {}, {}}};
    CalendarDirectChainCandidate c_bystander{};
    c_bystander.entry_id = 0;
    c_bystander.worker = 0;
    c_bystander.role = CALENDAR_DIRECT_ROLE_AIC;
    c_bystander.phases = {{1, 0, 0, 0, 2, 0, {}, {}}, {2, 0, 0, 0, 3, 0, {}, {}}};

    CalendarDirectBuildResult built;
    ASSERT_TRUE(build_calendar_direct_side_table(
        phases.front(), plan, kClusters, entries, {}, {c_pred, c_bystander}, 0x1ULL, built
    ));
    EXPECT_EQ(built.accepted_chains, 0U);
    EXPECT_EQ(built.fallback_chains, 2U);
}

TEST(CalendarDirectRun, SingleCallExecutionAcrossGenerationsAndNegativeChecks) {
    constexpr uint32_t kClusters = 1;
    std::vector<std::vector<int32_t>> deps = {{}, {0}, {1}};
    auto mk = [&](size_t idx) {
        TaskInput t{};
        t.core_type_index = 0;
        t.active_mask = 1;
        t.block_num = 1;
        t.subtask_count = 1;
        t.fixed_cluster = true;
        t.cluster_base = 0;
        t.barrier_resources_available = true;
        t.fanin_count = static_cast<int32_t>(deps[idx].size());
        t.fanin_ids = deps[idx].empty() ? nullptr : deps[idx].data();
        return t;
    };
    std::vector<TaskInput> tasks = {mk(0), mk(1), mk(2)};
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    CalendarPlan plan;
    ASSERT_TRUE(build_static_calendar(tasks, kClusters, {}, &plan));

    std::vector<CalendarDirectEntrySpec> entries = {
        {300, reinterpret_cast<uint64_t>(&direct_chain_entry_stub), CALENDAR_DIRECT_ROLE_AIC, 3},
    };
    uint32_t fake_sram_slot = 0xDEADBEEFU;
    std::vector<uint64_t> sram_slots = {reinterpret_cast<uint64_t>(&fake_sram_slot)};
    CalendarDirectChainCandidate cand{};
    cand.entry_id = 0;
    cand.worker = 0;
    cand.role = CALENDAR_DIRECT_ROLE_AIC;
    cand.event_bank_mask = (1U << 12);
    cand.sram_slot_indices = {0};
    cand.phases = {
        {0, CALENDAR_REG_ALL_AIC, 0, 0, 10, 1, {}, {}},
        {1, 0, 0, 0, 11, 1, {{CALENDAR_EDGE_INTRA_WAIT, CALENDAR_EDGE_DIR_PRE, 12, 0, 0}}, {}},
        {2,
         0,
         0,
         CALENDAR_PHASE_PUBLISH_GM,
         12,
         1,
         {},
         {{CALENDAR_EDGE_SRAM_ADD, CALENDAR_EDGE_DIR_POST, 0, 1, sram_slots[0]}}},
    };
    CalendarDirectBuildResult built;
    ASSERT_TRUE(
        build_calendar_direct_side_table(phases.front(), plan, kClusters, entries, sram_slots, {cand}, 0x55AAULL, built)
    );
    ASSERT_EQ(built.accepted_chains, 1U);
    ASSERT_TRUE(bind_calendar_direct_side_table(
        built.side_table_bytes, kClusters, {reinterpret_cast<uint64_t>(&direct_chain_entry_stub)}, 0,
        {0x1000ULL, 0x2000ULL, 0x3000ULL}, sram_slots, 1
    ));

    const auto &side_hdr = *reinterpret_cast<const CalendarDirectSideTableHeader *>(built.side_table_bytes.data());
    EXPECT_TRUE(validate_calendar_direct_side_table(built.side_table_bytes.data(), side_hdr.total_bytes, 3, 1, true));

    DirectRunTestState state{};
    g_direct_test_state = &state;
    PercounterControl ctrl{};
    simpler::percounter::LaneConfig cfg{};
    cfg.control = &ctrl;
    cfg.cluster_index = 0;
    cfg.cluster_lane = 0;
    cfg.cluster_count = 1;
    cfg.aiv_per_cluster = 2;
    const auto *spans =
        reinterpret_cast<const CalendarDirectLaneSpan *>(built.side_table_bytes.data() + side_hdr.span_table_off);
    bool ok = false;
    EXPECT_EQ(percounter_execute_direct_run_span(cfg, built.side_table_bytes.data(), &side_hdr, spans[0], 1, &ok), 3U);
    EXPECT_TRUE(ok);
    EXPECT_EQ(state.single_callr_invocations, 1U);
    EXPECT_EQ(state.phases_executed, 3U);
    EXPECT_EQ(state.last_generation, 1U);

    // Consecutive generation 2
    ASSERT_TRUE(bind_calendar_direct_side_table(
        built.side_table_bytes, kClusters, {reinterpret_cast<uint64_t>(&direct_chain_entry_stub)}, 0,
        {0x4000ULL, 0x5000ULL, 0x6000ULL}, sram_slots, 2
    ));
    EXPECT_EQ(percounter_execute_direct_run_span(cfg, built.side_table_bytes.data(), &side_hdr, spans[0], 2, &ok), 3U);
    EXPECT_TRUE(ok);
    EXPECT_EQ(state.single_callr_invocations, 2U);
    EXPECT_EQ(state.phases_executed, 6U);
    EXPECT_EQ(state.last_generation, 2U);

    // Negative 1: Unknown Run flag rejected.
    {
        auto bad = built.side_table_bytes;
        reinterpret_cast<CalendarDirectRun *>(bad.data() + side_hdr.run_table_off)->flags |= (1U << 31);
        EXPECT_FALSE(validate_calendar_direct_side_table(bad.data(), side_hdr.total_bytes, 3, 1, true));
    }
    // Negative 2: Illegal intra-block event outside bank rejected.
    {
        auto bad = built.side_table_bytes;
        reinterpret_cast<CalendarDirectEdge *>(bad.data() + side_hdr.edge_sec_off)->event_id = 13;
        EXPECT_FALSE(validate_calendar_direct_side_table(bad.data(), side_hdr.total_bytes, 3, 1, true));
    }
    // Negative 3: Unleased SRAM address rejected.
    {
        auto bad = built.side_table_bytes;
        reinterpret_cast<CalendarDirectEdge *>(bad.data() + side_hdr.edge_sec_off)[1].addr_or_offset = 0xBAD00000ULL;
        EXPECT_FALSE(validate_calendar_direct_side_table(bad.data(), side_hdr.total_bytes, 3, 1, true));
    }
    // Negative 4: >24-bit SRAM target rejected.
    {
        auto bad = built.side_table_bytes;
        reinterpret_cast<CalendarDirectEdge *>(bad.data() + side_hdr.edge_sec_off)[1].target_value = 0x01000001U;
        EXPECT_FALSE(validate_calendar_direct_side_table(bad.data(), side_hdr.total_bytes, 3, 1, true));
    }
    // Negative 5: Bad magic rejected.
    {
        auto bad = built.side_table_bytes;
        reinterpret_cast<CalendarDirectSideTableHeader *>(bad.data())->magic = 0x12345678U;
        EXPECT_FALSE(validate_calendar_direct_side_table(bad.data(), side_hdr.total_bytes, 3, 1, true));
    }
    // Negative 6: Generation mismatch with ALLOW_FALLBACK=0 fails closed.
    {
        auto bad = built.side_table_bytes;
        reinterpret_cast<CalendarDirectRun *>(bad.data() + side_hdr.run_table_off)->flags &=
            ~CALENDAR_DIRECT_RUN_ALLOW_FALLBACK;
        const auto *bad_hdr = reinterpret_cast<const CalendarDirectSideTableHeader *>(bad.data());
        const auto *bad_sp = reinterpret_cast<const CalendarDirectLaneSpan *>(bad.data() + bad_hdr->span_table_off);
        bool ok_neg = true;
        EXPECT_EQ(percounter_execute_direct_run_span(cfg, bad.data(), bad_hdr, bad_sp[0], 99, &ok_neg), 0U);
        EXPECT_FALSE(ok_neg);
        EXPECT_EQ(state.single_callr_invocations, 2U);
    }
    g_direct_test_state = nullptr;
}

TEST(CalendarDirectRun, InteriorEdgeBinderAndDependentGroupFailClosed) {
    constexpr uint32_t kClusters = 4;

    // 1) LOCAL_DEP barrier pruning: 3-stage full-width Cube chain with LOCAL_DEP emits 0 interior barriers.
    {
        std::vector<std::vector<int32_t>> deps = {{}, {0}, {1}};
        std::vector<TaskInput> tasks;
        for (int32_t idx = 0; idx < 3; ++idx) {
            TaskInput t{};
            t.core_type_index = 0;
            t.active_mask = 1;
            t.block_num = kClusters;
            t.subtask_count = 1;
            t.fixed_cluster = true;
            t.cluster_base = 0;
            t.barrier_resources_available = true;
            t.fanin_count = static_cast<int32_t>(deps[idx].size());
            t.fanin_ids = deps[idx].empty() ? nullptr : deps[idx].data();
            if (idx > 0) {
                t.lease_producer = idx - 1;
                t.lease_space_mask = SIMPLER_CLUSTER_LEASE_L1 | SIMPLER_CLUSTER_LEASE_LOCAL_DEP;
            }
            tasks.push_back(t);
        }
        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
        ASSERT_EQ(phases.size(), 1U);
        auto plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(tasks, kClusters, {}, plan.get()));
        RangeCalendarImage cal;
        std::vector<RangeCalendarInput> rinputs = {{&phases[0], plan, false}};
        ASSERT_TRUE(build_range_calendar(rinputs, {}, 3, kClusters, &cal));
        EXPECT_EQ(cal.barrier_count, 0U);

        std::vector<CalendarDirectRegistrationInput> regs = {
            {700, CALENDAR_DIRECT_ROLE_AIC, 0, {0, 1, 2}},
        };
        CalendarDirectDerivedSet derived;
        ASSERT_TRUE(derive_calendar_direct_chains_from_image(cal, phases[0], *plan, kClusters, regs, derived));
        EXPECT_EQ(derived.candidates.size(), kClusters);
        EXPECT_EQ(derived.interior_edges, 0U);
        EXPECT_EQ(derived.sram_notify_slots.size(), 0U);
        EXPECT_EQ(derived.rejected_registrations, 0U);

        // Regression test for source_bytes == execution_bytes in validate_calendar_assembly.
        CalendarDirectBuildResult built;
        ASSERT_TRUE(build_calendar_direct_side_table(
            phases[0], *plan, kClusters, derived.entries, {}, derived.candidates, 0xA5C1ULL, built
        ));
        const size_t aligned_off = (cal.bytes.size() + 15U) & ~size_t{15U};
        cal.bytes.resize(aligned_off + built.side_table_bytes.size(), std::byte{0});
        std::memcpy(cal.bytes.data() + aligned_off, built.side_table_bytes.data(), built.side_table_bytes.size());
        auto hdr = cal.load<CalendarRangeHeader>(0);
        hdr.direct_side_table_offset = static_cast<uint32_t>(aligned_off);
        hdr.direct_side_table_bytes = static_cast<uint32_t>(built.side_table_bytes.size());
        hdr.direct_side_table_version = CALENDAR_DIRECT_ABI_VERSION;
        hdr.direct_side_table_generation = 0;
        hdr.source_bytes = static_cast<uint32_t>(cal.bytes.size());
        hdr.execution_bytes = hdr.source_bytes;
        cal.store(0, hdr);

        const auto &cal_hdr = *reinterpret_cast<const CalendarRangeHeader *>(cal.bytes.data());
        EXPECT_EQ(cal_hdr.source_bytes, cal_hdr.execution_bytes);
        EXPECT_EQ(cal_hdr.direct_side_table_offset + cal_hdr.direct_side_table_bytes, cal_hdr.execution_bytes);
    }

    // 2) Full interior edge derivation:
    //    - Full-width Cube chain (0 -> 1, no LOCAL_DEP, 1 has sync_start) -> interior FFTS 0x01 (ev=8) + SYNC_START.
    //    - Partial-width Cube chain (2[w=3] -> 3[w=2]) -> interior SRAM_ADD (slot bound) + SRAM_WAIT (target=3).
    //    - Cross-role AIV chain (4[w=6] waits on 2, 5[w=8] waits on 4) -> interior SRAM_ADD + SRAM_WAIT.
    {
        std::vector<std::vector<int32_t>> deps = {{}, {0}, {1}, {2}, {2}, {4}};
        const uint32_t widths[6] = {kClusters, kClusters, 3, 2, 6, 8};
        const bool is_aiv[6] = {false, false, false, false, true, true};
        std::vector<TaskInput> tasks;
        for (int32_t idx = 0; idx < 6; ++idx) {
            TaskInput t{};
            t.core_type_index = is_aiv[idx] ? 1 : 0;
            t.active_mask = is_aiv[idx] ? 2 : 1;
            t.block_num = widths[idx];
            t.subtask_count = 1;
            t.fixed_cluster = true;
            t.cluster_base = 0;
            t.barrier_resources_available = true;
            t.sync_start = (idx == 1);
            t.fanin_count = static_cast<int32_t>(deps[idx].size());
            t.fanin_ids = deps[idx].empty() ? nullptr : deps[idx].data();
            tasks.push_back(t);
        }
        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
        ASSERT_EQ(phases.size(), 1U);
        auto plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(tasks, kClusters, {}, plan.get()));
        RangeCalendarImage cal;
        std::vector<RangeCalendarInput> rinputs = {{&phases[0], plan, false}};
        ASSERT_TRUE(build_range_calendar(rinputs, {}, 6, kClusters, &cal));
        const auto hdr0 = cal.load<CalendarRangeHeader>(0);

        std::vector<CalendarDirectRegistrationInput> regs = {
            {800, CALENDAR_DIRECT_ROLE_AIC, 0, {0, 1}},
            {801, CALENDAR_DIRECT_ROLE_AIC, 0, {2, 3}},
            {802, CALENDAR_DIRECT_ROLE_AIV_PURE, 0, {4, 5}},
        };
        CalendarDirectDerivedSet derived;
        ASSERT_TRUE(derive_calendar_direct_chains_from_image(cal, phases[0], *plan, kClusters, regs, derived));
        EXPECT_EQ(derived.rejected_registrations, 0U)
            << "codes=" << derived.reg_reject_code[0] << "," << derived.reg_reject_code[1] << ","
            << derived.reg_reject_code[2];
        EXPECT_GT(derived.interior_edges, 0U);
        EXPECT_GT(derived.sram_notify_slots.size(), 0U);

        bool saw_ffts_cube = false;
        bool saw_sync_start = false;
        bool saw_sram_add = false;
        bool saw_sram_wait = false;
        for (const auto &c : derived.candidates) {
            for (const auto &ps : c.phases) {
                if ((ps.phase_flags & CALENDAR_PHASE_SYNC_START) != 0) saw_sync_start = true;
                for (const auto &ed : ps.pre_edges) {
                    if (ed.kind == CALENDAR_EDGE_FFTS_SAME_TYPE && ed.event_id == CALENDAR_DIRECT_EV_CUBE_BARRIER)
                        saw_ffts_cube = true;
                    if (ed.kind == CALENDAR_EDGE_SRAM_WAIT) saw_sram_wait = true;
                }
                for (const auto &ed : ps.post_edges) {
                    if (ed.kind == CALENDAR_EDGE_FFTS_SAME_TYPE && ed.event_id == CALENDAR_DIRECT_EV_CUBE_BARRIER)
                        saw_ffts_cube = true;
                    if (ed.kind == CALENDAR_EDGE_SRAM_ADD) saw_sram_add = true;
                }
            }
        }
        EXPECT_TRUE(saw_ffts_cube);
        EXPECT_TRUE(saw_sync_start);
        EXPECT_TRUE(saw_sram_add);
        EXPECT_TRUE(saw_sram_wait);

        // Build, bind with leased SRAM addresses, and verify AICPU validator passes.
        std::vector<uint64_t> placeholder_sram(derived.sram_notify_slots.size(), 0);
        CalendarDirectBuildResult built;
        ASSERT_TRUE(build_calendar_direct_side_table(
            phases[0], *plan, kClusters, derived.entries, placeholder_sram, derived.candidates, 0xA5C1ULL, built
        ));
        std::vector<uint64_t> fake_notifs(hdr0.notify_slots_count);
        for (uint32_t i = 0; i < hdr0.notify_slots_count; ++i)
            fake_notifs[i] = 0x20000000ULL + i * 64ULL;
        std::vector<uint64_t> bound_sram(derived.sram_notify_slots.size());
        for (size_t i = 0; i < derived.sram_notify_slots.size(); ++i)
            bound_sram[i] = fake_notifs[derived.sram_notify_slots[i]];
        std::vector<uint64_t> bound_entries(derived.entries.size(), 0x1000000ULL);
        const auto *sh = reinterpret_cast<const CalendarDirectSideTableHeader *>(built.side_table_bytes.data());
        std::vector<uint64_t> bound_args(sh->arg_sec_bytes / sizeof(uint64_t), 0x3000000ULL);
        ASSERT_TRUE(bind_calendar_direct_side_table(
            built.side_table_bytes, kClusters, bound_entries, 0, bound_args, bound_sram, 7
        ));
        EXPECT_TRUE(validate_calendar_direct_side_table(
            built.side_table_bytes.data(), static_cast<uint32_t>(built.side_table_bytes.size()),
            kClusters * PLATFORM_CORES_PER_BLOCKDIM, kClusters, true
        ));

        // 3) Invalid unknown run_flags cleanly rejects only the bad registration.
        std::vector<CalendarDirectRegistrationInput> regs_bad = {
            {800, CALENDAR_DIRECT_ROLE_AIC, 0, {0, 1}},
            {801, CALENDAR_DIRECT_ROLE_AIC, 0x80000000U, {2, 3}},
            {802, CALENDAR_DIRECT_ROLE_AIV_PURE, 0, {4, 5}},
        };
        CalendarDirectDerivedSet derived_bad;
        ASSERT_TRUE(derive_calendar_direct_chains_from_image(cal, phases[0], *plan, kClusters, regs_bad, derived_bad));
        EXPECT_GE(derived_bad.rejected_registrations, 1U);
        for (const auto &c : derived_bad.candidates) {
            EXPECT_NE(derived_bad.entry_func_ids[c.entry_id], 801U);
        }

        // 4) Explicit cross-registration interior SRAM_ADD -> interior SRAM_WAIT dependent-group fail-closed:
        //    Task 5 depends on task 2 (so 4->5 has interior SRAM_WAIT on task 2 slot, while 2->3 has interior
        //    SRAM_ADD).
        std::vector<std::vector<int32_t>> deps_coupled = {{}, {0}, {1}, {2}, {1}, {4, 2}};
        std::vector<TaskInput> tasks_c = tasks;
        for (int32_t idx = 0; idx < 6; ++idx) {
            tasks_c[idx].fanin_count = static_cast<int32_t>(deps_coupled[idx].size());
            tasks_c[idx].fanin_ids = deps_coupled[idx].empty() ? nullptr : deps_coupled[idx].data();
        }
        std::vector<CalendarPhase> phases_c;
        ASSERT_TRUE(plan_calendar_phases(tasks_c, {}, &phases_c));
        auto plan_c = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(tasks_c, kClusters, {}, plan_c.get()));
        RangeCalendarImage cal_c;
        std::vector<RangeCalendarInput> rinputs_c = {{&phases_c[0], plan_c, false}};
        ASSERT_TRUE(build_range_calendar(rinputs_c, {}, 6, kClusters, &cal_c));

        // Corrupt {2,3} via PREDICATE flag on task 3 -> BOTH {2,3} AND dependent {4,5} fail closed together.
        auto cal_corrupt = cal_c;
        const auto ch = cal_corrupt.load<CalendarRangeHeader>(0);
        const auto *clanes = reinterpret_cast<const CalendarLane *>(cal_corrupt.bytes.data() + ch.lanes_offset);
        auto *crows0 = reinterpret_cast<CalendarExecutionRow *>(cal_corrupt.bytes.data() + clanes[0].rows_offset);
        for (uint32_t r = 0; r < clanes[0].row_count; ++r) {
            if (percounter_order_task_id(plan_c->rows[plan_c->indices[0] + r].entry) == 3) {
                crows0[r].flags |= CALENDAR_EXEC_PREDICATE;
            }
        }
        std::vector<CalendarDirectRegistrationInput> regs_coupled = {
            {801, CALENDAR_DIRECT_ROLE_AIC, 0, {2, 3}},
            {802, CALENDAR_DIRECT_ROLE_AIV_PURE, 0, {4, 5}},
        };
        CalendarDirectDerivedSet derived_coupled;
        EXPECT_FALSE(derive_calendar_direct_chains_from_image(
            cal_corrupt, phases_c[0], *plan_c, kClusters, regs_coupled, derived_coupled
        ));
        EXPECT_EQ(derived_coupled.rejected_registrations, 2U);
        EXPECT_TRUE(derived_coupled.candidates.empty());
    }
}

TEST(CalendarDirectRun, RoleStatusValidationRoleShapeAndMixLocalJoin) {
    constexpr uint32_t kClusters = 1;
    std::vector<std::vector<int32_t>> deps = {{}, {0}, {1}};
    auto mk = [&](size_t idx) {
        TaskInput t{};
        t.core_type_index = 0;
        t.active_mask = 1;
        t.block_num = 1;
        t.subtask_count = 1;
        t.fixed_cluster = true;
        t.cluster_base = 0;
        t.barrier_resources_available = true;
        t.fanin_count = static_cast<int32_t>(deps[idx].size());
        t.fanin_ids = deps[idx].empty() ? nullptr : deps[idx].data();
        return t;
    };
    std::vector<TaskInput> tasks = {mk(0), mk(1), mk(2)};
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    CalendarPlan plan;
    ASSERT_TRUE(build_static_calendar(tasks, kClusters, {}, &plan));

    // 1) Bit-5 CALENDAR_DIRECT_RUN_ROLE_STATUS: return 0 -> ok; nonzero -> percounter_fail before DONE.
    std::vector<CalendarDirectEntrySpec> entries = {
        {400, reinterpret_cast<uint64_t>(&direct_chain_status_ok_stub), CALENDAR_DIRECT_ROLE_AIC, 3},
    };
    CalendarDirectChainCandidate cand{};
    cand.entry_id = 0;
    cand.worker = 0;
    cand.role = CALENDAR_DIRECT_ROLE_AIC;
    cand.run_flags = CALENDAR_DIRECT_RUN_RELOC_SAFE | CALENDAR_DIRECT_RUN_ROLE_STATUS;
    cand.phases = {
        {0, CALENDAR_REG_ALL_AIC, 0, 0, 10, 1, {}, {}},
        {1, 0, 0, 0, 11, 1, {}, {}},
        {2, 0, 0, CALENDAR_PHASE_PUBLISH_GM, 12, 1, {}, {}},
    };
    CalendarDirectBuildResult built;
    ASSERT_TRUE(build_calendar_direct_side_table(phases.front(), plan, kClusters, entries, {}, {cand}, 0x14ULL, built));
    ASSERT_TRUE(bind_calendar_direct_side_table(
        built.side_table_bytes, kClusters, {reinterpret_cast<uint64_t>(&direct_chain_status_ok_stub)}, 0,
        {0x1000ULL, 0x2000ULL, 0x3000ULL}, {}, 1
    ));
    const auto &sh = *reinterpret_cast<const CalendarDirectSideTableHeader *>(built.side_table_bytes.data());
    const auto *spans =
        reinterpret_cast<const CalendarDirectLaneSpan *>(built.side_table_bytes.data() + sh.span_table_off);

    DirectRunTestState st{};
    g_direct_test_state = &st;
    PercounterControl ctrl{};
    PercounterSsbufRegion ssbuf{};
    simpler::percounter::LaneConfig cfg{};
    cfg.control = &ctrl;
    cfg.ssbuf = &ssbuf;
    cfg.cluster_index = 0;
    cfg.cluster_lane = 0;
    cfg.cluster_count = 1;
    cfg.aiv_per_cluster = 2;
    bool ok = false;
    EXPECT_EQ(percounter_execute_direct_run_span(cfg, built.side_table_bytes.data(), &sh, spans[0], 1, &ok), 3U);
    EXPECT_TRUE(ok);
    EXPECT_EQ(st.single_callr_invocations, 1U);
    EXPECT_EQ(ctrl.lane_error, 0U);

    // Timeout status return -> stops BEFORE DONE and reports TIMEOUT with task_id=17.
    ASSERT_TRUE(bind_calendar_direct_side_table(
        built.side_table_bytes, kClusters, {reinterpret_cast<uint64_t>(&direct_chain_status_fail_timeout_stub)}, 0,
        {0x1000ULL, 0x2000ULL, 0x3000ULL}, {}, 1
    ));
    ctrl = {};
    EXPECT_EQ(percounter_execute_direct_run_span(cfg, built.side_table_bytes.data(), &sh, spans[0], 1, &ok), 0U);
    EXPECT_FALSE(ok);
    EXPECT_EQ(ctrl.lane_error, static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT));
    EXPECT_EQ(ctrl.lane_error_task, 18U);

    // Format/shape 0xffff return -> reports INVALID_ARGUMENTS with task_id=19.
    ASSERT_TRUE(bind_calendar_direct_side_table(
        built.side_table_bytes, kClusters, {reinterpret_cast<uint64_t>(&direct_chain_status_fail_shape_stub)}, 0,
        {0x1000ULL, 0x2000ULL, 0x3000ULL}, {}, 1
    ));
    ctrl = {};
    EXPECT_EQ(percounter_execute_direct_run_span(cfg, built.side_table_bytes.data(), &sh, spans[0], 1, &ok), 0U);
    EXPECT_FALSE(ok);
    EXPECT_EQ(ctrl.lane_error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_ARGUMENTS));
    EXPECT_EQ(ctrl.lane_error_task, 20U);
    g_direct_test_state = nullptr;

    // 2) validate_direct_run_role_shape_v1: good widths/edges/prefetch passes; mismatch or >512KiB fails closed.
    CalendarDirectChainCandidate shape_cand = cand;
    shape_cand.phases[1].pre_edges.push_back({CALENDAR_EDGE_FFTS_SAME_TYPE, CALENDAR_EDGE_DIR_PRE, 8, 0, 0});
    shape_cand.phases[1].pre_edges.push_back({CALENDAR_EDGE_SRAM_WAIT, CALENDAR_EDGE_DIR_PRE, 0, 1, 0});
    const std::vector<uint16_t> w_ok = {28, 32, 32};
    const std::string json_ok =
        "{\"role\":0,\"phase_widths\":[28,32,32],\"edge_kinds\":{\"0\":[[[9],[]],[[1,9],[]],[[],[8]]]},"
        "\"cube_prefetches\":[{\"phase\":1,\"l1\":[176128,440320],\"pre_release_edges\":1}]}";
    EXPECT_TRUE(direct_run_detail::validate_direct_run_role_shape_v1(json_ok, shape_cand, w_ok));
    // Wrong width rejected
    EXPECT_FALSE(direct_run_detail::validate_direct_run_role_shape_v1(json_ok, shape_cand, {28, 16, 32}));
    // Wrong edge kind rejected
    const std::string json_bad_edge =
        "{\"role\":0,\"phase_widths\":[28,32,32],\"edge_kinds\":{\"0\":[[[],[]],[[2,9],[]],[[],[]]]}}";
    EXPECT_FALSE(direct_run_detail::validate_direct_run_role_shape_v1(json_bad_edge, shape_cand, w_ok));
    // Out-of-bounds L1 (>524288) rejected
    const std::string json_bad_l1 = "{\"role\":0,\"phase_widths\":[28,32,32],\"cube_prefetches\":[{\"phase\":1,\"l1\":["
                                    "400000,540000],\"pre_release_"
                                    "edges\":1}]}";
    EXPECT_FALSE(direct_run_detail::validate_direct_run_role_shape_v1(json_bad_l1, shape_cand, w_ok));
    // Trailing garbage, integer overflow, and excessive JSON nesting are rejected.
    EXPECT_FALSE(direct_run_detail::validate_direct_run_role_shape_v1(json_ok + " trailing", shape_cand, w_ok));
    EXPECT_FALSE(
        direct_run_detail::validate_direct_run_role_shape_v1(
            "{\"role\":999999999999999999999999999999}", shape_cand, w_ok
        )
    );
    std::string deep_json = "{\"extra\":";
    for (int i = 0; i < 40; ++i)
        deep_json.push_back('[');
    for (int i = 0; i < 40; ++i)
        deep_json.push_back(']');
    deep_json.push_back('}');
    EXPECT_FALSE(direct_run_detail::validate_direct_run_role_shape_v1(deep_json, shape_cand, w_ok));

    // Side-table validator rejects mismatched lease coordinates, out-of-range SSBUF offsets, and corrupted bind
    // buffers.
    {
        auto bad_lease = built.side_table_bytes;
        const auto &bh = *reinterpret_cast<const CalendarDirectSideTableHeader *>(bad_lease.data());
        const auto &br = *reinterpret_cast<const CalendarDirectRun *>(bad_lease.data() + bh.run_table_off);
        reinterpret_cast<CalendarDirectLease *>(bad_lease.data() + br.lease_off)->subblock = 1;
        EXPECT_FALSE(validate_calendar_direct_side_table(bad_lease.data(), bh.total_bytes, 3, 1, true));
    }
    {
        auto bad_hdr = built.side_table_bytes;
        reinterpret_cast<CalendarDirectSideTableHeader *>(bad_hdr.data())->entry_table_off = 0xFFFFFF00U;
        EXPECT_FALSE(bind_calendar_direct_side_table(
            bad_hdr, kClusters, {reinterpret_cast<uint64_t>(&direct_chain_status_ok_stub)}, 0,
            {0x1000ULL, 0x2000ULL, 0x3000ULL}, {}, 2
        ));
    }
    {
        CalendarDirectChainCandidate bad_ssbuf_cand = cand;
        bad_ssbuf_cand.phases[1].pre_edges.push_back(
            {CALENDAR_EDGE_SSBUF_SEQ_WAIT, CALENDAR_EDGE_DIR_PRE, 0, 1U, PLATFORM_SSBUF_SIZE}
        );
        CalendarDirectBuildResult bad_ssbuf_built;
        EXPECT_FALSE(build_calendar_direct_side_table(
            phases.front(), plan, kClusters, entries, {}, {bad_ssbuf_cand}, 0x14ULL, bad_ssbuf_built
        ));
    }
}

TEST(CalendarDirectRun, AnchoredCrossPhaseCubePrefetchValidator) {
#if !defined(SIMPLER_DIRECT_RUN_ROLE_PREFETCH_ANCHOR_V1)
    FAIL() << "SIMPLER_DIRECT_RUN_ROLE_PREFETCH_ANCHOR_V1 capability macro must be defined";
#endif
    constexpr uint32_t kClusters = 32;

    // Build a 32-cluster CalendarPhase + RangeCalendarImage covering:
    //   task 0: producer Cube (32 AIC, active_mask=1)
    //   task 1: first consumer Cube (14 AIC, active_mask=1)
    //   task 2: second consumer Cube (14 AIC, active_mask=1)
    //   task 3: final AIV writer (32 blocks x 2 AIV roles = 64 AIV writers, active_mask=6)
    //   task 4: Cube-only writer (64 blocks x 1 AIC = 64 AIC, 0 AIV writers, active_mask=1)
    //   task 5: under-width AIV writer (16 blocks x 2 AIV = 32 AIV writers < 64, active_mask=6)
    //   task 6: downstream consumer Cube (20 AIC, active_mask=1)
    CalendarPhase phase{};
    phase.task_ids = {0, 1, 2, 3, 4, 5, 6};
    phase.tasks.resize(7);
    phase.fanins.resize(7);
    auto set_t = [&](size_t idx, uint8_t core_type, uint32_t mask, int32_t blk, int32_t sub) {
        auto &t = phase.tasks[idx];
        t.core_type_index = core_type;
        t.active_mask = mask;
        t.block_num = blk;
        t.subtask_count = sub;
        t.is_mix = ((mask & 1U) != 0 && (mask & 6U) != 0);
    };
    set_t(0, 0, 1U, 32, 1);
    set_t(1, 0, 1U, 14, 1);
    set_t(2, 0, 1U, 14, 1);
    set_t(3, 1, 6U, 32, 2);
    set_t(4, 0, 1U, 64, 1);
    set_t(5, 1, 6U, 16, 2);
    set_t(6, 0, 1U, 20, 1);

    RangeCalendarImage cal{};
    cal.completion.tasks.resize(7);
    cal.completion.tasks[3] = {0U, 64U, 0U};  // notif slot 0, target 64 -> 64-AIV writer
    cal.completion.tasks[4] = {1U, 64U, 0U};  // notif slot 1, target 64 -> Cube-only writer
    cal.completion.tasks[5] = {2U, 32U, 0U};  // notif slot 2, target 32 -> 32-AIV under-width writer
    cal.completion.slot_count = 3;
    const std::vector<uint32_t> notif_slots = {0U, 1U, 2U};

    // 1) Positive: dual consumer anchored post-cut on Cluster 4 (in [4,18))
    CalendarDirectChainCandidate post_cand{};
    post_cand.worker = 4;  // AIC cluster 4
    post_cand.role = CALENDAR_DIRECT_ROLE_AIC;
    post_cand.phases.resize(3);
    post_cand.phases[0].task_id = 0;
    post_cand.phases[0].post_edges = {
        {CALENDAR_EDGE_DDR_STORE_FENCE, CALENDAR_EDGE_DIR_POST, 0, 0, 0},
        {CALENDAR_EDGE_FFTS_SAME_TYPE, CALENDAR_EDGE_DIR_POST, CALENDAR_DIRECT_EV_CUBE_BARRIER, 0, 0},
        {CALENDAR_EDGE_FFTS_CLUSTER, CALENDAR_EDGE_DIR_POST, CALENDAR_DIRECT_EV_CUBE_HANDOFF, 0, 0},
    };
    post_cand.phases[1].task_id = 1;
    post_cand.phases[1].pre_edges = {{CALENDAR_EDGE_SRAM_WAIT, CALENDAR_EDGE_DIR_PRE, 0, 1, 0}};
    post_cand.phases[2].task_id = 2;
    post_cand.phases[2].pre_edges = {{CALENDAR_EDGE_SRAM_WAIT, CALENDAR_EDGE_DIR_PRE, 0, 1, 0}};
    const std::vector<uint16_t> post_widths = {32, 14, 14};

    const std::string post_ok =
        "{\"role\":0,\"phase_widths\":[32,14,14],\"edge_shape\":[[[],[10,1,2]],[[9],[]],[[9],[]]],"
        "\"cube_prefetches\":["
        "{\"phase\":1,\"l1\":[0,163840],\"l1_ranges\":[[0,163840]],\"read_only_args\":[0],\"mte2_mte1_event\":6,"
        "\"pre_release_edges\":3,\"resolved_anchor\":{\"phase\":0,\"edge_side\":1,\"after_edges\":3},"
        "\"release\":{\"writer\":\"Cube\",\"prefetch_clusters\":[4,18],\"local_release_events\":[10,26]}},"
        "{\"phase\":2,\"l1\":[163840,332800],\"l1_ranges\":[[163840,327680],[327680,332800]],\"read_only_args\":[0,1,"
        "2,3],"
        "\"mte2_mte1_event\":7,\"pre_release_edges\":3,\"resolved_anchor\":{\"phase\":0,\"edge_side\":\"post\",\"after_"
        "edges\":3},"
        "\"release\":{\"writer\":\"Cube\",\"prefetch_clusters\":[4,18],\"local_release_events\":[10,26]}}"
        "]}";
    EXPECT_TRUE(
        direct_run_detail::validate_direct_run_role_shape_v1(
            post_ok, post_cand, post_widths, &phase, &cal, &notif_slots, kClusters
        )
    );

    // Negative 1a: Out-of-range cluster (worker=20 outside [4,18)) must fail closed.
    auto post_bad_cl = post_cand;
    post_bad_cl.worker = 20;
    EXPECT_FALSE(
        direct_run_detail::validate_direct_run_role_shape_v1(
            post_ok, post_bad_cl, post_widths, &phase, &cal, &notif_slots, kClusters
        )
    );

    // Negative 1b: Overlapping L1 ranges across concurrent live prefetches must fail closed.
    const std::string post_overlap_l1 =
        "{\"role\":0,\"phase_widths\":[32,14,14],\"cube_prefetches\":["
        "{\"phase\":1,\"l1\":[0,200000],\"l1_ranges\":[[0,200000]],\"mte2_mte1_event\":6,"
        "\"resolved_anchor\":{\"phase\":0,\"edge_side\":1,\"after_edges\":3},"
        "\"release\":{\"writer\":\"Cube\",\"prefetch_clusters\":[4,18]}},"
        "{\"phase\":2,\"l1\":[163840,332800],\"l1_ranges\":[[163840,332800]],\"mte2_mte1_event\":7,"
        "\"resolved_anchor\":{\"phase\":0,\"edge_side\":1,\"after_edges\":3},"
        "\"release\":{\"writer\":\"Cube\",\"prefetch_clusters\":[4,18]}}"
        "]}";
    EXPECT_FALSE(
        direct_run_detail::validate_direct_run_role_shape_v1(
            post_overlap_l1, post_cand, post_widths, &phase, &cal, &notif_slots, kClusters
        )
    );

    // Negative 1c: Duplicate MTE2->MTE1 event (both event 6) must fail closed.
    const std::string post_dup_ev =
        "{\"role\":0,\"phase_widths\":[32,14,14],\"cube_prefetches\":["
        "{\"phase\":1,\"l1\":[0,163840],\"l1_ranges\":[[0,163840]],\"mte2_mte1_event\":6,"
        "\"resolved_anchor\":{\"phase\":0,\"edge_side\":1,\"after_edges\":3},"
        "\"release\":{\"writer\":\"Cube\",\"prefetch_clusters\":[4,18]}},"
        "{\"phase\":2,\"l1\":[163840,332800],\"l1_ranges\":[[163840,332800]],\"mte2_mte1_event\":6,"
        "\"resolved_anchor\":{\"phase\":0,\"edge_side\":1,\"after_edges\":3},"
        "\"release\":{\"writer\":\"Cube\",\"prefetch_clusters\":[4,18]}}"
        "]}";
    EXPECT_FALSE(
        direct_run_detail::validate_direct_run_role_shape_v1(
            post_dup_ev, post_cand, post_widths, &phase, &cal, &notif_slots, kClusters
        )
    );

    // Negative 1d: Unverified intervening Cube phase (phase 1 missing from cube_prefetches) must fail closed.
    const std::string post_intervening =
        "{\"role\":0,\"phase_widths\":[32,14,14],\"cube_prefetches\":["
        "{\"phase\":2,\"l1\":[163840,332800],\"l1_ranges\":[[163840,332800]],\"mte2_mte1_event\":7,"
        "\"resolved_anchor\":{\"phase\":0,\"edge_side\":1,\"after_edges\":3},"
        "\"release\":{\"writer\":\"Cube\",\"prefetch_clusters\":[4,18]}}"
        "]}";
    EXPECT_FALSE(
        direct_run_detail::validate_direct_run_role_shape_v1(
            post_intervening, post_cand, post_widths, &phase, &cal, &notif_slots, kClusters
        )
    );

    // Negative 1e: Post-cut without GM publication (DDR_STORE_FENCE / SRAM_ADD missing) must fail closed.
    auto post_no_pub = post_cand;
    post_no_pub.phases[0].post_edges = {
        {CALENDAR_EDGE_FFTS_SAME_TYPE, CALENDAR_EDGE_DIR_POST, CALENDAR_DIRECT_EV_CUBE_BARRIER, 0, 0},
        {CALENDAR_EDGE_FFTS_CLUSTER, CALENDAR_EDGE_DIR_POST, CALENDAR_DIRECT_EV_CUBE_HANDOFF, 0, 0},
    };
    const std::string post_no_pub_json =
        "{\"role\":0,\"phase_widths\":[32,14,14],\"cube_prefetches\":["
        "{\"phase\":1,\"l1\":[0,163840],\"l1_ranges\":[[0,163840]],\"mte2_mte1_event\":6,"
        "\"resolved_anchor\":{\"phase\":0,\"edge_side\":1,\"after_edges\":2},"
        "\"release\":{\"writer\":\"Cube\",\"prefetch_clusters\":[4,18]}}"
        "]}";
    EXPECT_FALSE(
        direct_run_detail::validate_direct_run_role_shape_v1(
            post_no_pub_json, post_no_pub, post_widths, &phase, &cal, &notif_slots, kClusters
        )
    );

    // Negative 1f: Missing activation acquire edge on consumer phase must fail closed.
    auto post_no_act = post_cand;
    post_no_act.phases[1].pre_edges.clear();
    EXPECT_FALSE(
        direct_run_detail::validate_direct_run_role_shape_v1(
            post_ok, post_no_act, post_widths, &phase, &cal, &notif_slots, kClusters
        )
    );

    // 2) Positive: 3-range pre-cut prefetch on Cluster 0 (in [0,20)) with 64-AIV final writer (slot 0)
    CalendarDirectChainCandidate pre_cand{};
    pre_cand.worker = 0;  // AIC cluster 0
    pre_cand.role = CALENDAR_DIRECT_ROLE_AIC;
    pre_cand.phases.resize(2);
    pre_cand.phases[0].task_id = 0;
    pre_cand.phases[1].task_id = 6;
    pre_cand.phases[1].pre_edges = {
        {CALENDAR_EDGE_SRAM_WAIT, CALENDAR_EDGE_DIR_PRE, 0, 64, 0},  // local slot 0 -> notif 0 -> task 3 (64 AIV)
        {CALENDAR_EDGE_SRAM_WAIT, CALENDAR_EDGE_DIR_PRE, 0, 20, 0},  // later activation wait after cut
    };
    const std::vector<uint16_t> pre_widths = {32, 20};
    const std::string pre_ok =
        "{\"role\":0,\"phase_widths\":[32,20],\"cube_prefetches\":[{"
        "\"phase\":1,\"l1\":[33792,432640],"
        "\"l1_ranges\":[[33792,168960],[207872,343040],[365056,432640]],"
        "\"read_only_args\":[0,1],\"mte2_mte1_event\":6,\"pre_release_edges\":1,"
        "\"resolved_anchor\":{\"phase\":1,\"edge_side\":0,\"after_edges\":1},"
        "\"release\":{\"writer\":\"final AIV\",\"prefetch_clusters\":[0,20],\"required_writer_count\":64}"
        "}]}";
    EXPECT_TRUE(
        direct_run_detail::validate_direct_run_role_shape_v1(
            pre_ok, pre_cand, pre_widths, &phase, &cal, &notif_slots, kClusters
        )
    );

    // Negative 2a: Cube-only writer (task 4, active_mask=1, slot 1) masquerading as 64-AIV writer must fail closed.
    auto pre_cube_fake = pre_cand;
    pre_cube_fake.phases[1].pre_edges[0].addr_or_offset = 1;
    EXPECT_FALSE(
        direct_run_detail::validate_direct_run_role_shape_v1(
            pre_ok, pre_cube_fake, pre_widths, &phase, &cal, &notif_slots, kClusters
        )
    );

    // Negative 2b: Under-width 32-AIV writer (task 5, slot 2, target 32 < 64) must fail closed.
    auto pre_under_aiv = pre_cand;
    pre_under_aiv.phases[1].pre_edges[0].target_value = 32;
    pre_under_aiv.phases[1].pre_edges[0].addr_or_offset = 2;
    EXPECT_FALSE(
        direct_run_detail::validate_direct_run_role_shape_v1(
            pre_ok, pre_under_aiv, pre_widths, &phase, &cal, &notif_slots, kClusters
        )
    );

    // Negative 2c: Cut consumes all pre_edges (no remaining activation wait after cut) must fail closed.
    auto pre_no_post_act = pre_cand;
    pre_no_post_act.phases[1].pre_edges.pop_back();
    EXPECT_FALSE(
        direct_run_detail::validate_direct_run_role_shape_v1(
            pre_ok, pre_no_post_act, pre_widths, &phase, &cal, &notif_slots, kClusters
        )
    );

    // Negative 2d: Out-of-bounds L1 (>524288) in l1_ranges must fail closed.
    const std::string pre_oob_l1 =
        "{\"role\":0,\"phase_widths\":[32,20],\"cube_prefetches\":[{"
        "\"phase\":1,\"l1\":[33792,530000],"
        "\"l1_ranges\":[[33792,168960],[365056,530000]],"
        "\"mte2_mte1_event\":6,\"resolved_anchor\":{\"phase\":1,\"edge_side\":0,\"after_edges\":1},"
        "\"release\":{\"writer\":\"final AIV\",\"prefetch_clusters\":[0,20],\"required_writer_count\":64}"
        "}]}";
    EXPECT_FALSE(
        direct_run_detail::validate_direct_run_role_shape_v1(
            pre_oob_l1, pre_cand, pre_widths, &phase, &cal, &notif_slots, kClusters
        )
    );

    // Negative 2e / Positive 2f: SSBUF_SEQ_WAIT for global AIV release must reference vector_progress[],
    // not cluster-local mix.arrive[].
    phase.fanins[6] = {3};
    auto pre_ssbuf_local = pre_cand;
    pre_ssbuf_local.phases[1].pre_edges[0] = {
        CALENDAR_EDGE_SSBUF_SEQ_WAIT, CALENDAR_EDGE_DIR_PRE, 0, 1U,
        PERCOUNTER_SSBUF_REGION_OFFSET + offsetof(PercounterSsbufRegion, mix) + offsetof(PercounterMixSignal, arrive) +
            sizeof(uint32_t)
    };
    EXPECT_FALSE(
        direct_run_detail::validate_direct_run_role_shape_v1(
            pre_ok, pre_ssbuf_local, pre_widths, &phase, &cal, &notif_slots, kClusters
        )
    );
    auto pre_ssbuf_relay = pre_cand;
    pre_ssbuf_relay.phases[1].pre_edges[0] = {
        CALENDAR_EDGE_SSBUF_SEQ_WAIT, CALENDAR_EDGE_DIR_PRE, 0, 1U,
        PERCOUNTER_SSBUF_REGION_OFFSET + offsetof(PercounterSsbufRegion, vector_progress)
    };
    EXPECT_TRUE(
        direct_run_detail::validate_direct_run_role_shape_v1(
            pre_ok, pre_ssbuf_relay, pre_widths, &phase, &cal, &notif_slots, kClusters
        )
    );
}

TEST(CalendarDirectRun, PrunesDeadBarrierRelaySsbufPubEdges) {
    constexpr uint32_t kClusters = 4;
    // Two full-width Cube tasks (0 -> 1) without LOCAL_DEP emit a Cube completion barrier.
    // Even if uses_cluster_input_share is enabled, when no lane waits on cube_exit relay,
    // DirectRun derivation must prune dead SSBUF_SEQ_PUB(cube_exit) edges.
    std::vector<std::vector<int32_t>> deps = {{}, {0}};
    std::vector<TaskInput> tasks;
    for (int32_t idx = 0; idx < 2; ++idx) {
        TaskInput t{};
        t.core_type_index = 0;
        t.active_mask = 1;
        t.block_num = kClusters;
        t.subtask_count = 1;
        t.fixed_cluster = true;
        t.cluster_base = 0;
        t.barrier_resources_available = true;
        t.fanin_count = static_cast<int32_t>(deps[idx].size());
        t.fanin_ids = deps[idx].empty() ? nullptr : deps[idx].data();
        tasks.push_back(t);
    }
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(tasks, kClusters, {}, plan.get()));
    RangeCalendarImage cal;
    ASSERT_TRUE(build_range_calendar({{&phases[0], plan, false}}, {}, 2, kClusters, &cal));
    cal.uses_cluster_input_share = true;

    std::vector<CalendarDirectRegistrationInput> regs = {
        {900, CALENDAR_DIRECT_ROLE_AIC, 0, {0, 1}},
    };
    CalendarDirectDerivedSet derived;
    ASSERT_TRUE(derive_calendar_direct_chains_from_image(cal, phases[0], *plan, kClusters, regs, derived));
    ASSERT_EQ(derived.candidates.size(), kClusters);
    bool saw_cube_barrier = false;
    bool saw_ssbuf_pub = false;
    for (const auto &c : derived.candidates) {
        for (const auto &ps : c.phases) {
            for (const auto &ed : ps.post_edges) {
                if (ed.kind == CALENDAR_EDGE_FFTS_SAME_TYPE && ed.event_id == CALENDAR_DIRECT_EV_CUBE_BARRIER)
                    saw_cube_barrier = true;
                if (ed.kind == CALENDAR_EDGE_SSBUF_SEQ_PUB) saw_ssbuf_pub = true;
            }
        }
    }
    EXPECT_TRUE(saw_cube_barrier);
    EXPECT_FALSE(saw_ssbuf_pub);

    // Converse: when an AIV lane waits on cube_exit relay for row ordinal 1, SSBUF_SEQ_PUB(cube_exit) is retained.
    {
        std::vector<std::vector<int32_t>> relay_deps = {{}, {0}, {0}};
        std::vector<TaskInput> relay_tasks(3);
        for (int32_t idx = 0; idx < 3; ++idx) {
            auto &t = relay_tasks[idx];
            t.core_type_index = (idx == 2) ? 1 : 0;
            t.active_mask = (idx == 2) ? 2 : 1;
            t.block_num = (idx == 2) ? static_cast<int32_t>(2 * kClusters) : static_cast<int32_t>(kClusters);
            t.subtask_count = 1;
            t.fixed_cluster = true;
            t.cluster_base = 0;
            t.barrier_resources_available = true;
            t.fanin_count = static_cast<int32_t>(relay_deps[idx].size());
            t.fanin_ids = relay_deps[idx].empty() ? nullptr : relay_deps[idx].data();
        }
        std::vector<CalendarPhase> rphases;
        ASSERT_TRUE(plan_calendar_phases(relay_tasks, {}, &rphases));
        auto rplan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(relay_tasks, kClusters, {}, rplan.get()));
        RangeCalendarImage rcal;
        ASSERT_TRUE(build_range_calendar({{&rphases[0], rplan, false}}, {}, 3, kClusters, &rcal));
        rcal.uses_cluster_input_share = true;
        // Inject a live cube_exit relay follower on AIV worker kClusters (cluster 0) waiting on row ordinal 1.
        const auto rhdr = rcal.load<CalendarRangeHeader>(0);
        const auto *rlanes = reinterpret_cast<const CalendarLane *>(rcal.bytes.data() + rhdr.lanes_offset);
        ASSERT_GE(rlanes[kClusters].row_count, 1U);
        auto *aiv_row0 = reinterpret_cast<CalendarExecutionRow *>(rcal.bytes.data() + rlanes[kClusters].rows_offset);
        aiv_row0->flags =
            static_cast<uint16_t>((aiv_row0->flags & ~CALENDAR_EXEC_ZERO_MIX_DELTA) | CALENDAR_EXEC_INPUT_FOLLOWER);
        aiv_row0->mix_delta = CALENDAR_CUBE_EXIT_TOKEN | 1U;

        CalendarDirectDerivedSet rderived;
        ASSERT_TRUE(derive_calendar_direct_chains_from_image(rcal, rphases[0], *rplan, kClusters, regs, rderived));
        bool cl0_pub = false;
        bool cl1_pub = false;
        for (const auto &c : rderived.candidates) {
            for (const auto &ps : c.phases) {
                for (const auto &ed : ps.post_edges) {
                    if (ed.kind == CALENDAR_EDGE_SSBUF_SEQ_PUB &&
                        ed.addr_or_offset ==
                            PERCOUNTER_SSBUF_REGION_OFFSET + offsetof(PercounterSsbufRegion, cube_exit)) {
                        if (c.worker == 0) cl0_pub = true;
                        if (c.worker == 1) cl1_pub = true;
                    }
                }
            }
        }
        EXPECT_TRUE(cl0_pub);
        EXPECT_FALSE(cl1_pub);
    }
}

TEST(CalendarDirectRun, FollowerKeepsTheOriginalCompletionEscape) {
    const auto check = [](bool compact) {
        constexpr unsigned clusters = 32;
        CalendarPhase phase;
        phase.invocation = -1;
        phase.allow_cross_group_handoffs = compact;
        phase.tasks.resize(4);
        phase.task_ids = {0, 1, 2, 3};
        phase.fanins = {{}, {0}, {1}, {2}};
        for (size_t i = 0; i < phase.tasks.size(); ++i) {
            auto &task = phase.tasks[i];
            task.core_type_index = i == 1 || i == 2;
            task.active_mask = task.core_type_index ? 2 : 1;
            task.block_num = i == 1 ? 6 : i == 2 ? 20 : 1;
            task.fixed_cluster = true;
            task.barrier_resources_available = true;
        }
        calendar_phase_detail::bind_fanins(phase);
        std::vector<CalendarRowCost> costs(28);
        for (auto &cost : costs)
            cost.occupancy_cycles = 1000;
        CalendarPlacementOptions opts;
        opts.stable_mix_blocks = true;
        auto plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, costs, plan.get(), opts));
        RangeCalendarImage image;
        ASSERT_TRUE(build_range_calendar({{&phase, plan, false}}, {}, 4, clusters, &image));
        constexpr auto flags = CALENDAR_DIRECT_RUN_ROLE_STATUS | CALENDAR_DIRECT_RUN_RELOC_SAFE |
                               CALENDAR_DIRECT_RUN_ALLOW_FALLBACK | CALENDAR_DIRECT_RUN_SSA_BLOCK_WIDTH |
                               CALENDAR_DIRECT_RUN_EXT_PUBLISH;
        CalendarDirectRegistrationInput owner{
            218,
            CALENDAR_DIRECT_ROLE_AIV0,
            flags,
            {1, 2},
            R"({"role":1,"phase_widths":[6,20],"edge_shape":[[[],[8]],[[9,6],[]]]})",
        };
        CalendarDirectRegistrationInput follower{
            220,
            CALENDAR_DIRECT_ROLE_AIV1,
            flags | CALENDAR_DIRECT_RUN_FOLLOWER_COUNTER,
            {1, 2},
            R"({"role":2,"phase_widths":[6,20],"edge_shape":[[[],[8]],[[11,9],[]]]})",
        };
        CalendarDirectDerivedSet derived;
        if (compact) {
            // The ordinary compact release-only join has no DONE escape.
            // A program asking for the OR wait must fail to bind to it.
            (void)derive_calendar_direct_chains_from_image(image, phase, *plan, clusters, {owner, follower}, derived);
            EXPECT_NE(derived.reg_reject_code[1], 0U);
            follower.run_flags = flags;
            follower.role_shape_json = R"({"role":2,"phase_widths":[6,20],"edge_shape":[[[],[8]],[[7],[]]]})";
            ASSERT_TRUE(
                derive_calendar_direct_chains_from_image(image, phase, *plan, clusters, {owner, follower}, derived)
            );
            ASSERT_EQ(derived.candidates.size(), 6U);
            for (const auto &chain : derived.candidates) {
                if (chain.role != CALENDAR_DIRECT_ROLE_AIV1) continue;
                const auto &edges = chain.phases[1].pre_edges;
                ASSERT_EQ(edges.size(), 1U);
                EXPECT_EQ(edges[0].kind, CALENDAR_EDGE_SSBUF_SEQ_WAIT);
                EXPECT_EQ(edges[0].target_value, 2U);
            }
            return;
        }
        ASSERT_TRUE(
            derive_calendar_direct_chains_from_image(image, phase, *plan, clusters, {owner, follower}, derived)
        );
        ASSERT_EQ(derived.candidates.size(), 6U);
        ASSERT_EQ(derived.rejected_registrations, 0U);
        unsigned followers = 0;
        for (const auto &chain : derived.candidates) {
            if (chain.role != CALENDAR_DIRECT_ROLE_AIV1) continue;
            ++followers;
            const auto &edges = chain.phases[1].pre_edges;
            ASSERT_EQ(edges.size(), 2U);
            EXPECT_EQ(edges[0].kind, CALENDAR_EDGE_FOLLOWER_OR);
            EXPECT_EQ(edges[1].kind, CALENDAR_EDGE_SRAM_WAIT);
            ASSERT_LT(edges[1].addr_or_offset, derived.sram_notify_slots.size());
            EXPECT_EQ(derived.sram_notify_slots[edges[1].addr_or_offset], image.completion.tasks[1].slot);
            EXPECT_EQ(edges[1].target_value, image.completion.tasks[1].target);
        }
        EXPECT_EQ(followers, 3U);
        auto legacy = follower;
        legacy.run_flags = flags;
        legacy.role_shape_json = R"({"role":2,"phase_widths":[6,20],"edge_shape":[[[],[8]],[[7],[]]]})";
        (void)derive_calendar_direct_chains_from_image(image, phase, *plan, clusters, {owner, legacy}, derived);
        EXPECT_NE(derived.reg_reject_code[1], 0U);
    };
    check(false);
    check(true);
}

TEST(CalendarDirectRun, FollowerWindowLengthIsNotPartOfTheReleaseOrdinal) {
    CalendarExecutionRow follower{};
    follower.flags = CALENDAR_EXEC_WINDOW | 1;
    constexpr uint32_t original = (2U << CALENDAR_JOIN_PAYLOAD_SHIFT) | CALENDAR_JOIN_RELEASE | 2U;
    follower.mix_delta = original | (3U << CALENDAR_WINDOW_SHIFT);
    ASSERT_TRUE(percounter_window_row(follower));
    EXPECT_EQ(follower.mix_delta >> CALENDAR_JOIN_PAYLOAD_SHIFT, 24578U);
    EXPECT_EQ(calendar_mix_payload(follower, follower.flags) >> CALENDAR_JOIN_PAYLOAD_SHIFT, 2U);
    EXPECT_EQ(calendar_mix_payload(follower, follower.flags) & CALENDAR_JOIN_TAG, 2U);
}

TEST(CalendarDirectRun, BoundedFrameRequiresCubeRoleAndStatusFlag) {
#if !defined(SIMPLER_DIRECT_RUN_BOUNDED_STACK_V1) || !defined(SIMPLER_DIRECT_RUN_FOLLOWER_OR_V1)
    FAIL() << "DirectRun bounded stack and follower OR capability macros must be defined";
#endif
    constexpr uint32_t kClusters = 1;
    std::vector<std::vector<int32_t>> deps = {{}, {0}};
    std::vector<TaskInput> tasks;
    for (int32_t idx = 0; idx < 2; ++idx) {
        TaskInput t{};
        t.core_type_index = 0;
        t.active_mask = 1;
        t.block_num = 1;
        t.subtask_count = 1;
        t.fixed_cluster = true;
        t.cluster_base = 0;
        t.barrier_resources_available = true;
        t.fanin_count = static_cast<int32_t>(deps[idx].size());
        t.fanin_ids = deps[idx].empty() ? nullptr : deps[idx].data();
        tasks.push_back(t);
    }
    std::vector<CalendarPhase> phases;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
    CalendarPlan plan;
    ASSERT_TRUE(build_static_calendar(tasks, kClusters, {}, &plan));

    std::vector<CalendarDirectEntrySpec> entries = {
        {500, 0x100000ULL, CALENDAR_DIRECT_ROLE_AIC, 3},
    };
    CalendarDirectChainCandidate cand{};
    cand.entry_id = 0;
    cand.worker = 0;
    cand.role = CALENDAR_DIRECT_ROLE_AIC;
    cand.run_flags =
        CALENDAR_DIRECT_RUN_RELOC_SAFE | CALENDAR_DIRECT_RUN_ROLE_STATUS | CALENDAR_DIRECT_RUN_BOUNDED_FRAME;
    cand.phases = {
        {0, CALENDAR_REG_ALL_AIC, 0, 0, 10, 1, {}, {}},
        {1, 0, 0, CALENDAR_PHASE_PUBLISH_GM, 11, 1, {}, {}},
    };
    CalendarDirectBuildResult built;
    ASSERT_TRUE(build_calendar_direct_side_table(phases.front(), plan, kClusters, entries, {}, {cand}, 0x5BU, built));
    ASSERT_TRUE(bind_calendar_direct_side_table(
        built.side_table_bytes, kClusters, {0x100000ULL}, 0, {0x1000ULL, 0x2000ULL}, {}, 1
    ));
    EXPECT_TRUE(validate_calendar_direct_side_table(
        built.side_table_bytes.data(), static_cast<uint32_t>(built.side_table_bytes.size()), 3, 1, true
    ));

    // Clearing ROLE_STATUS while BOUNDED_FRAME stays set must fail closed.
    auto bad = built.side_table_bytes;
    const auto &hdr = *reinterpret_cast<const CalendarDirectSideTableHeader *>(bad.data());
    reinterpret_cast<CalendarDirectRun *>(bad.data() + hdr.run_table_off)->flags &= ~CALENDAR_DIRECT_RUN_ROLE_STATUS;
    EXPECT_FALSE(validate_calendar_direct_side_table(bad.data(), static_cast<uint32_t>(bad.size()), 3, 1, true));

    // AIV role with BOUNDED_FRAME or unpaired FOLLOWER_OR edge must fail closed.
    std::vector<TaskInput> aiv_tasks = tasks;
    for (auto &t : aiv_tasks) {
        t.core_type_index = 1;
        t.active_mask = 2;
    }
    std::vector<CalendarPhase> aiv_phases;
    ASSERT_TRUE(plan_calendar_phases(aiv_tasks, {}, &aiv_phases));
    CalendarPlan aiv_plan;
    ASSERT_TRUE(build_static_calendar(aiv_tasks, kClusters, {}, &aiv_plan));
    std::vector<CalendarDirectEntrySpec> aiv_entries = {
        {501, 0x200000ULL, CALENDAR_DIRECT_ROLE_AIV0, 3},
    };
    CalendarDirectChainCandidate aiv_bounded{};
    aiv_bounded.entry_id = 0;
    aiv_bounded.worker = 1;
    aiv_bounded.role = CALENDAR_DIRECT_ROLE_AIV0;
    aiv_bounded.run_flags =
        CALENDAR_DIRECT_RUN_RELOC_SAFE | CALENDAR_DIRECT_RUN_ROLE_STATUS | CALENDAR_DIRECT_RUN_BOUNDED_FRAME;
    aiv_bounded.phases = {
        {0, CALENDAR_REG_ALL_AIV, 0, 0, 10, 1, {}, {}},
        {1, 0, 0, CALENDAR_PHASE_PUBLISH_GM, 11, 1, {}, {}},
    };
    CalendarDirectBuildResult aiv_built;
    EXPECT_FALSE(build_calendar_direct_side_table(
        aiv_phases.front(), aiv_plan, kClusters, aiv_entries, {}, {aiv_bounded}, 0x5CU, aiv_built
    ));

    CalendarDirectChainCandidate aiv_unpaired_or = aiv_bounded;
    aiv_unpaired_or.run_flags =
        CALENDAR_DIRECT_RUN_RELOC_SAFE | CALENDAR_DIRECT_RUN_ROLE_STATUS | CALENDAR_DIRECT_RUN_FOLLOWER_COUNTER;
    const uint64_t rel_off = PERCOUNTER_SSBUF_REGION_OFFSET + offsetof(PercounterSsbufRegion, mix) +
                             offsetof(PercounterMixSignal, release) + sizeof(uint32_t);
    aiv_unpaired_or.phases[1].pre_edges = {{CALENDAR_EDGE_FOLLOWER_OR, CALENDAR_EDGE_DIR_PRE, 0, 1U, rel_off}};
    EXPECT_FALSE(build_calendar_direct_side_table(
        aiv_phases.front(), aiv_plan, kClusters, aiv_entries, {}, {aiv_unpaired_or}, 0x5DU, aiv_built
    ));
}
