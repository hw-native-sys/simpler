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
#include "aicpu/urma_shutdown_drain.h"
#include "async_condition_writer.h"
#include "calendar_cache.h"
#include "calendar_plan.h"
#include "calendar_test_builder.h"
#include "host/calendar_image.h"
#include "aicpu/calendar_relocate.h"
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

struct alignas(64) TestKernelArgs {
    uint64_t args[5];
};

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
    const auto plan = std::make_shared<const GraphCalendarPlan>();
    const GraphBucketKey key{5, 0};
    const GraphBucketKey other_bucket{5, 1};
    cache->graph_training.emplace(other_bucket, GraphTrainingSeed{plan, {}});
    {
        GraphCalendarTraining interrupted{};
        interrupted.registration = cache;
        interrupted.key = key;
        interrupted.cold = plan;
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
        cache.outer_calendars.try_emplace(i, OuterCalendarEntry{outer_plan});
    }
    // Touch key 0 so key 1 becomes the least recently used entry.
    ASSERT_NE(cache.outer_calendars.find_and_touch(0), nullptr);
    ASSERT_TRUE(cache.publish_outer(4, OuterCalendarEntry{std::make_shared<OuterCalendarPlan>()}));
    EXPECT_EQ(cache.outer_calendars.size(), 4U);
    EXPECT_EQ(cache.outer_calendars.count(0), 1U);
    EXPECT_EQ(cache.outer_calendars.count(1), 0U);
}

TEST(GraphCalendarCache, CollidingOuterBucketsKeepDistinctPlansAndRecency) {
    struct ConstantHash {
        size_t operator()(uint64_t) const { return 0; }
    };
    BoundedLruMap<uint64_t, OuterCalendarEntry, ConstantHash> buckets(2);
    constexpr uint64_t low = 7;
    constexpr uint64_t high = low | (uint64_t{1} << 63);
    const auto first = std::make_shared<OuterCalendarPlan>();
    const auto second = std::make_shared<OuterCalendarPlan>();
    ASSERT_TRUE(buckets.try_emplace(low, OuterCalendarEntry{first}).second);
    ASSERT_TRUE(buckets.try_emplace(high, OuterCalendarEntry{second}).second);
    EXPECT_EQ(buckets.at(high).plan, second);
    ASSERT_NE(buckets.find_and_touch(low), nullptr);
    EXPECT_EQ(buckets.at(low).plan, first);

    ASSERT_TRUE(buckets.try_emplace(0, OuterCalendarEntry{std::make_shared<OuterCalendarPlan>()}).second);
    EXPECT_EQ(buckets.at(low).plan, first);
    EXPECT_EQ(buckets.find(high), nullptr);
    EXPECT_NE(buckets.find(0), nullptr);
}

TEST(GraphCalendarCache, TwoLevelCachesIsolateGraphBucketsFromOuterChurn) {
    CalendarCache cache;
    const auto plan = std::make_shared<const GraphCalendarPlan>();
    const GraphBucketKey bucket_key{7, 99};
    ASSERT_TRUE(cache.graph_plans.try_emplace(bucket_key, GraphCalendarEntry{plan, {}}).second);

    constexpr uint64_t pinned_outer = 0;
    auto pinned_plan = std::make_shared<OuterCalendarPlan>();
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

TEST(CalendarSdma, SiblingLanesRegisterIndependentPostRecordsAndRetainFirstError) {
    using namespace pto2::resident;
    constexpr uint32_t cluster_count = 2;
    PercounterLayout layout{};
    ASSERT_TRUE(plan_layout(0, 0, &layout, cluster_count));
    EXPECT_EQ(layout.upload_size, sizeof(PercounterControl));
    std::vector<uint8_t> storage(layout.total_size + alignof(PercounterControl) - 1, 0xff);
    void *image = storage.data();
    auto storage_size = storage.size();
    ASSERT_NE(std::align(alignof(PercounterControl), layout.total_size, image, storage_size), nullptr);
    ASSERT_TRUE(build_tables({}, layout, image, {}, {}, [](int32_t) {
        return 0;
    }));
    auto *control = region_at<PercounterControl>(image, layout.control_offset);
    control->cluster_count = cluster_count;
    const auto init_lane = [&](uint32_t lane) {
        const auto binding = percounter_prepare_lane_binding(control, lane, 0);
        return AsyncWriter{
            static_cast<uint8_t *>(image), layout.total_size, binding.generation, binding.group_offset, lane
        };
    };
    const auto v0 = init_lane(2);
    const auto v1 = init_lane(3);
    uint64_t done[2]{};
    const auto post = [&](uint32_t lane, uint64_t id) {
        return CompletionToken{
            reinterpret_cast<uint64_t>(&done[lane]), 0, COMPLETION_ENGINE_SDMA, COMPLETION_TYPE_SDMA_EVENT_RECORD, id
        };
    };
    ASSERT_TRUE(register_completion_condition(v0, post(0, 1)));
    EXPECT_FALSE(register_completion_condition(v0, post(0, 0)));
    EXPECT_FALSE(register_completion_condition(v0, post(0, 2)));
    ASSERT_TRUE(register_completion_condition(v1, post(1, 1)));
    EXPECT_FALSE(seal_conditions(v0));
    EXPECT_TRUE(seal_conditions(v1));
    const auto *first = region_at<AsyncGroupData>(image, v0.group_offset);
    const auto *second = region_at<AsyncGroupData>(image, v1.group_offset);
    EXPECT_EQ(first->error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(second->error_code, SIMPLER_ERROR_NONE);
    EXPECT_EQ(first->count, 1U);
    EXPECT_EQ(second->count, 1U);
    EXPECT_EQ(region_at<DeferredCompletionEntry>(image, first->entries_offset)->addr, post(0, 1).addr);
    EXPECT_EQ(region_at<DeferredCompletionEntry>(image, second->entries_offset)->addr, post(1, 1).addr);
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
        const auto binding = percounter_prepare_lane_binding(&image.control, 0, previous);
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

    void
    register_urma(uint32_t row, bool with_counter = false, bool barrier_only = false, UrmaPollCache *idle = nullptr) {
        auto &entry = conditions[0];
        entry.addr = (uint64_t{row} << 32) | 1U;
        entry.expected_value = 1;
        entry.engine = COMPLETION_ENGINE_URMA;
        entry.completion_type = COMPLETION_TYPE_URMA_EVENT_HANDLE;
        entry.backend_cookie = queues.addr();
        conditions[1] = entries[0];
        scratch.count = with_counter ? 2 : 1;
        bool deferred = false;
        ASSERT_TRUE(percounter_calendar_seal(producer, &extra, &sample, 0, barrier_only, &deferred, idle));
        ASSERT_TRUE(deferred);
    }

    bool service_idle(const UrmaPollCache &idle) {
        return percounter_calendar_service_idle(
            producer, idle, &extra, &sample, 0, percounter_soc_sram_add_address(counter.completion_notify_address)
        );
    }

    CompletionPollState step() { return poll.step(follower, wait.read_cmd, wait.target, 1); }

    void pending(uint32_t rounds) {
        for (uint32_t i = 0; i < rounds; ++i)
            ASSERT_EQ(step(), CompletionPollState::PENDING) << i;
    }
};

TEST_F(CalendarDeferTest, BitmapAndListUseDisjointSlotsAcrossFreshPublications) {
    OuterTaskLayout layout;
    layout.shapes.resize(6);
    const auto add = [&](unsigned id, uint32_t mask, int blocks, bool defer) {
        auto input = task(mask, blocks);
        input.may_defer = defer;
        layout.add(id, input);
    };
    add(0, 2, 64, true);
    add(1, 6, 1, true);
    add(2, 4, 1, true);
    add(3, 2, 65, true);
    add(4, 1, 1, true);
    add(5, 2, 1, false);
    ASSERT_EQ(layout.defer_rows, 133U);
    PercounterLayout plan{};
    ASSERT_TRUE(plan_layout(layout.shapes.size(), layout.blocks, &plan, 2, 1, {}, layout.defer_rows));
    std::vector<uint8_t> storage(plan.total_size + alignof(PercounterControl), 0xff);
    void *base = storage.data();
    auto size = storage.size();
    ASSERT_NE(std::align(alignof(PercounterControl), plan.total_size, base, size), nullptr);
    auto *run = region_at<PercounterControl>(base, plan.control_offset);
    auto *counters = region_at<PercounterCounter>(base, plan.counters_offset);
    auto *records = region_at<PercounterAsyncCompletion>(base, plan.async_completions_offset);
    producer.task_count = layout.shapes.size();
    producer.control = run;
    producer.counters = counters;
    producer.async_completions = records;
    producer.async_completion_capacity = layout.defer_rows;
    producer.cluster_lane = 1;
    producer.aiv_per_cluster = 2;
    const auto publish = [&](uint32_t id, uint32_t block) {
        extra.task_id = id;
        scratch.count = 1;
        bool deferred = false;
        const auto entry = percounter_order_entry(id, block, id == 0 ? 64 : 1);
        ASSERT_TRUE(percounter_calendar_seal(producer, &extra, nullptr, entry, false, &deferred));
        ASSERT_TRUE(deferred);
    };

    for (int replay = 0; replay < 2; ++replay) {
        ASSERT_TRUE(build_tables({}, plan, base, {}, {}, [](int32_t) {
            return 0;
        }));
        ASSERT_EQ(run->async_list_cursor, 0U);
        ASSERT_EQ(run->async_slot_rows, 0U);
        for (auto id : layout.kernel_tasks) {
            EXPECT_EQ(counters[id].calendar_defer_head, 0U);
            layout.shapes[id].bind_defer_slots(*run, counters[id]);
        }
        ASSERT_EQ(run->async_slot_rows, 65U);
        ASSERT_EQ(counters[0].calendar_slot_base, 70U);
        ASSERT_EQ(counters[2].calendar_slot_base, 69U);
        for (auto id : {1, 3, 4, 5})
            EXPECT_EQ(counters[id].calendar_slot_base, 0U);
        counters[0].completion_notify_address = reinterpret_cast<uint64_t>(&done);
        counters[1].completion_notify_address = reinterpret_cast<uint64_t>(&second_input);
        counters[0].calendar_defer_bit = counters[1].calendar_defer_bit = defer_bit;
        signal = done = second_input = 0;
        publish(0, 63);
        publish(0, 2);
        publish(1, 0);
        ASSERT_EQ(counters[0].calendar_defer_head, (uint64_t{1} << 63) | 4);
        ASSERT_EQ(counters[1].calendar_defer_head, 1U);
        ASSERT_EQ(run->async_registered, 3U);
        uint64_t cursor = 0;
        ASSERT_TRUE(percounter_calendar_service_defer(producer, 0, &cursor));
        ASSERT_EQ(cursor, uint64_t{1} << 63);
        publish(0, 0);
        signal = 1;
        // Complete the old snapshot, then drain all three bits in the next one.
        for (unsigned visit = 0; visit < 4; ++visit)
            ASSERT_TRUE(percounter_calendar_service_defer(producer, 0, &cursor));
        EXPECT_EQ(cursor, 0U);
        EXPECT_EQ(done, defer_bit | 3U);
        ASSERT_EQ(run->async_settled, 3U);
        ASSERT_TRUE(percounter_calendar_service_defer(producer, 1, &cursor));
        EXPECT_EQ(run->async_settled, 4U);
        EXPECT_EQ(run->async_registered, 4U);
        EXPECT_EQ(second_input, defer_bit | 1U);
        for (auto index : {0, 69, 71, 132})
            EXPECT_EQ(records[index].calendar_defer_owner, UINT64_MAX);
    }
}

TEST_F(CalendarDeferTest, BitmapBarrierOnlyPublishesOneCreditAndRejectsOutOfRangeSlot) {
    control.async_slot_rows = 2;
    counter.calendar_slot_base = 1;
    scratch.count = 1;
    bool deferred = false;
    ASSERT_TRUE(percounter_calendar_seal(producer, &extra, nullptr, percounter_order_entry(0, 1, 2), true, &deferred));
    ASSERT_TRUE(deferred);
    ASSERT_EQ(counter.calendar_barrier_defer_pending, 1U);
    uint64_t cursor = 0;
    signal = 1;
    ASSERT_TRUE(percounter_calendar_service_defer(producer, 0, &cursor));
    EXPECT_EQ(counter.calendar_barrier_defer_pending, 0U);
    EXPECT_EQ(control.async_settled, 1U);
    EXPECT_EQ(done, 0U);
    signal = 0;
    scratch.count = 1;
    EXPECT_FALSE(percounter_calendar_seal(producer, &extra, nullptr, percounter_order_entry(0, 2, 3), true, &deferred));
    EXPECT_EQ(control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::ASYNC_REGISTRATION_FAILED));
    EXPECT_EQ(control.async_registered, 1U);
    EXPECT_EQ(counter.calendar_defer_head, 2U);
}

struct CalendarBitmapClaimTest : CalendarUrmaPollTest {
    void publish_block(uint32_t block, uint32_t blocks, uint32_t row, bool with_counter = false) {
        queues.sq_head[row] = queues.sq[row].submittedWqeCount = 1;
        producer.urma_sender_plus_one = row % queues.info.rowsPerPeer + 1;
        conditions[0] = {
            (uint64_t{row} << 32) | 1, queues.addr(), 1, COMPLETION_ENGINE_URMA, COMPLETION_TYPE_URMA_EVENT_HANDLE, 0
        };
        conditions[1] = entries[0];
        scratch.count = with_counter ? 2 : 1;
        bool deferred = false;
        ASSERT_TRUE(percounter_calendar_seal(
            producer, &extra, nullptr, percounter_order_entry(0, block, blocks), false, &deferred
        ));
        ASSERT_TRUE(deferred);
    }

    void publish_pair(uint32_t blocks = 2, bool with_counter = false) {
        queues.info.jettiesPerCore = 1;
        image.binding.jetties_per_core = 1;
        image.control.urma.flags = URMA_RUN_BINDING_EXCLUSIVE_ROWS;
        image.control.async_slot_rows = blocks;
        counter.calendar_slot_base = 1;
        extra.may_defer = CALENDAR_MAY_DEFER | CALENDAR_MAY_DEFER_EXCLUSIVE_URMA_ROW;
        wait.target += blocks - 1;
        ASSERT_NO_FATAL_FAILURE(publish_block(0, blocks, 4, with_counter));
        ASSERT_NO_FATAL_FAILURE(publish_block(1, blocks, 6));
        ASSERT_EQ(counter.calendar_defer_head, 3U);
        ASSERT_TRUE(percounter_calendar_service_defer(follower, 0, &poll.cursor, &poll.fast));
        ASSERT_EQ(poll.fast.exclusive, !with_counter);
        ASSERT_EQ(poll.fast.ref, 1U);
        ASSERT_EQ(poll.cursor, 2U);
    }
};

TEST_F(CalendarBitmapClaimTest, BusyOwnerLeavesTheNextRequestForAnIdleLane) {
    ASSERT_NO_FATAL_FAILURE(publish_pair());
    pending(CALENDAR_URMA_PROBE_INTERVAL);
    ASSERT_EQ(registrations[1].calendar_defer_owner, 0U);
    ASSERT_EQ(poll.fast.ref, 1U);
    ASSERT_EQ(owners[4].exclusive_span, 1U);
    auto idle = follower;
    idle.cluster_lane = 1;
    CalendarUrmaFastPoll second{};
    uint64_t cursor = 0;
    ASSERT_TRUE(percounter_calendar_service_defer(idle, 0, &cursor, &second));
    ASSERT_EQ(second.ref, 2U);
    EXPECT_NE(registrations[0].calendar_defer_owner, registrations[1].calendar_defer_owner);
    queues.set_cqe(4, 0, true);
    queues.set_cqe(6, 0, true);
    EXPECT_EQ(percounter_calendar_probe_urma(idle, 0, second), CalendarUrmaStep::Scan);
    EXPECT_EQ(step(), CompletionPollState::READY);
    EXPECT_EQ(done, defer_bit | 2U);
    EXPECT_EQ(image.control.async_settled, 2U);
}

TEST_F(CalendarBitmapClaimTest, LoneObserverClaimsPendingPeerWithinBoundAndRevisitsFirst) {
    ASSERT_NO_FATAL_FAILURE(publish_pair());
    pending(CALENDAR_URMA_PROBE_INTERVAL);
    EXPECT_EQ(registrations[1].calendar_defer_owner, 0U);
    pending(4 * CALENDAR_URMA_PROBE_INTERVAL);
    ASSERT_EQ(registrations[1].calendar_defer_owner, percounter_calendar_owner_id(follower));
    ASSERT_EQ(poll.fast.ref, 2U);
    ASSERT_EQ(owners[4].exclusive_span, 0U);
    queues.set_cqe(6, 0, true);
    queues.set_cqe(4, 0, true);
    for (uint32_t i = 0; i < 256 && image.control.async_settled < 2; ++i)
        ASSERT_NE(step(), CompletionPollState::FAILED);
    ASSERT_EQ(image.control.async_settled, 2U);
    EXPECT_EQ(done, defer_bit | 2U);
    // The follower samples the completed counter periodically after its probe goes idle.
    auto state = CompletionPollState::PENDING;
    for (uint32_t i = 0; i < CALENDAR_FOLLOWER_DONE_INTERVAL && state == CompletionPollState::PENDING; ++i)
        state = step();
    EXPECT_EQ(state, CompletionPollState::READY);
    EXPECT_EQ(queues.cq_tail[4], 1U);
    EXPECT_EQ(queues.cq_tail[6], 1U);
}

TEST_F(CalendarBitmapClaimTest, FirstCompletionCancelsIdlePreference) {
    ASSERT_NO_FATAL_FAILURE(publish_pair());
    pending(CALENDAR_URMA_PROBE_INTERVAL);
    ASSERT_EQ(registrations[1].calendar_defer_owner, 0U);
    queues.set_cqe(4, 0, true);
    ASSERT_EQ(step(), CompletionPollState::PENDING);
    ASSERT_EQ(image.control.async_settled, 1U);
    queues.set_cqe(6, 0, true);
    for (uint32_t i = 0; i < 2 * CALENDAR_FOLLOWER_DONE_INTERVAL && image.control.async_settled != 2; ++i)
        ASSERT_NE(step(), CompletionPollState::FAILED);
    EXPECT_EQ(image.control.async_settled, 2U);
    EXPECT_EQ(done, defer_bit | 2U);
}

TEST_F(CalendarBitmapClaimTest, LockedProbeGivesAnIdleLanePriorityAfterSwitchingToExclusive) {
    signal = 1;
    follower.aiv_per_cluster = 2;
    ASSERT_NO_FATAL_FAILURE(publish_pair(3, true));
    ASSERT_EQ(registrations[0].pending_mask, 1U);
    pending(CALENDAR_URMA_PROBE_INTERVAL);
    ASSERT_TRUE(poll.fast.exclusive);
    ASSERT_EQ(poll.fast.ref, 2U);
    ASSERT_NO_FATAL_FAILURE(publish_block(2, 3, 5));
    pending(CALENDAR_URMA_PROBE_INTERVAL);
    ASSERT_EQ(registrations[2].calendar_defer_owner, 0U);
    auto idle = follower;
    idle.cluster_index = 3;
    CalendarUrmaFastPoll third{};
    uint64_t cursor = 0;
    ASSERT_TRUE(percounter_calendar_service_defer(idle, 0, &cursor, &third));
    ASSERT_EQ(third.ref, 3U);
    for (auto row : {4, 5, 6})
        queues.set_cqe(row, 0, true);
    EXPECT_EQ(percounter_calendar_probe_urma(idle, 0, third), CalendarUrmaStep::Scan);
    for (uint32_t i = 0; i < 512 && image.control.async_settled < 3; ++i)
        ASSERT_NE(step(), CompletionPollState::FAILED);
    ASSERT_EQ(image.control.async_settled, 3U);
    EXPECT_EQ(done, defer_bit | 3U);
}

TEST_F(CalendarBitmapClaimTest, ReplacingHeldProbesDoesNotStarveAThirdRecord) {
    ASSERT_NO_FATAL_FAILURE(publish_pair(3));
    ASSERT_NO_FATAL_FAILURE(publish_block(2, 3, 5));
    pending(12 * CALENDAR_URMA_PROBE_INTERVAL);
    for (unsigned i = 0; i < 3; ++i)
        EXPECT_EQ(registrations[i].calendar_defer_owner, percounter_calendar_owner_id(follower));
    for (auto row : {4, 5, 6})
        queues.set_cqe(row, 0, true);
    for (uint32_t i = 0; i < 512 && image.control.async_settled < 3; ++i)
        ASSERT_NE(step(), CompletionPollState::FAILED);
    ASSERT_EQ(image.control.async_settled, 3U);
    EXPECT_EQ(done, defer_bit | 3U);
}

TEST_F(CalendarBitmapClaimTest, BadCqeOnHeldRowDoesNotIssueCredit) {
    ASSERT_NO_FATAL_FAILURE(publish_pair());
    pending(CALENDAR_URMA_PROBE_INTERVAL);
    queues.set_cqe(4, 0, true, 1);
    EXPECT_EQ(step(), CompletionPollState::FAILED);
    EXPECT_EQ(image.control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::ASYNC_COMPLETION_INVALID));
    EXPECT_EQ(image.control.async_settled, 0U);
    EXPECT_EQ(done, defer_bit);
    EXPECT_EQ(queues.cq_tail[4], 0U);
    EXPECT_EQ(registrations[1].calendar_defer_owner, 0U);
}

struct RetiredQueueReader {
    template <typename T>
    bool read(uint64_t address, T &value) const {
        std::memcpy(&value, reinterpret_cast<const void *>(address), sizeof(value));
        return true;
    }

    template <typename T>
    bool write(uint64_t, T) const {
        ADD_FAILURE() << "A fully retired row needs no repair";
        return false;
    }
};

TEST_F(CalendarUrmaPollTest, DisplacedExclusiveProbeCanRetireThroughLockedFallback) {
    image.control.urma.flags = URMA_RUN_BINDING_EXCLUSIVE_ROWS;
    extra.may_defer = CALENDAR_MAY_DEFER | CALENDAR_MAY_DEFER_EXCLUSIVE_URMA_ROW;
    ++wait.target;
    queues.sq_head[6] = queues.sq[6].submittedWqeCount = 1;
    producer.urma_sender_plus_one = 2;
    register_urma(6);
    queues.sq_head[4] = queues.sq[4].submittedWqeCount = 1;
    producer.urma_sender_plus_one = 1;
    register_urma(4);
    pending(CALENDAR_FOLLOWER_DONE_INTERVAL);
    ASSERT_EQ(poll.fast.ref, 2U);
    ASSERT_EQ(owners[4].exclusive_span, 1U);
    pending(CALENDAR_URMA_PROBE_INTERVAL);
    ASSERT_EQ(poll.fast.ref, 1U);
    ASSERT_EQ(owners[6].exclusive_span, 1U);
    EXPECT_EQ(owners[4].exclusive_span, 0U);

    // Another post advances the producer without consuming either CQE.
    queues.sq_head[4] = queues.sq[4].submittedWqeCount = 2;
    queues.set_cqe(4, 0, true);
    pending(CALENDAR_URMA_PROBE_INTERVAL);
    EXPECT_EQ(owners[4].verified_targets, (uint64_t{1} << 32) | 1);
    EXPECT_EQ(queues.cq_tail[4], 1U);
    EXPECT_EQ(owners[4].exclusive_span, 0U);
    EXPECT_EQ(done, defer_bit | 1U);
    queues.set_cqe(6, 0, true);
    ASSERT_EQ(step(), CompletionPollState::READY);
    EXPECT_EQ(image.control.async_settled, 2U);
    EXPECT_EQ(done, defer_bit | 2U);

    // The native waiter consumes the second entry only after the deferred credit.
    queues.set_cqe(4, 1, true);
    queues.cq_tail[4] = queues.cq_doorbell[4] = queues.sq_tail[4] = 2;
    const RetiredQueueReader memory;
    EXPECT_TRUE(simpler::comm::async::urma::stopped_queues_empty(memory, image.binding));
    const auto result = inspect_shutdown_urma(image.control, true, memory, [] {
        return false;
    });
    EXPECT_EQ(result.state, UrmaDrainState::READY);
}

TEST_F(CalendarUrmaPollTest, BarrierOnlyWaitRetiresAnEligibleRowThroughTheLockedPath) {
    extra.may_defer = CALENDAR_MAY_DEFER | CALENDAR_MAY_DEFER_EXCLUSIVE_URMA_ROW;
    counter.completion_notify_address = 0;
    counter.calendar_defer_bit = 0;
    queues.sq_head[4] = queues.sq[4].submittedWqeCount = 1;
    register_urma(4, false, true);
    ASSERT_EQ(registrations[0].completion_add_cmd, 0U);
    ASSERT_EQ(counter.calendar_barrier_defer_pending, 1U);
    counter.calendar_barrier_sim_arrived = 1;
    queues.set_cqe(4, 0, true);
    const CalendarWait wave_wait{CALENDAR_WAIT_GM_TARGET, 1};
    bool pending = false;
    ASSERT_TRUE(percounter_calendar_wait_wave_defer(producer, &wave_wait, pending));
    EXPECT_TRUE(pending);
    EXPECT_EQ(owners[4].verified_targets, (uint64_t{1} << 32) | 1);
    EXPECT_EQ(owners[4].exclusive_targets, 0U);
    EXPECT_EQ(counter.calendar_barrier_defer_pending, 0U);
    EXPECT_EQ(image.control.async_settled, 1U);
    EXPECT_EQ(done, 0U);
}

struct CalendarIdleLaneTest : CalendarUrmaPollTest {
    struct Program {
        CalendarHeader header;
        CalendarExecutionRow rows[2];
        CalendarDispatch dispatches[2];
        CalendarExecutionExtra extra[2];
        CalendarWait exit;
    } program{};
    TestKernelArgs args{};
    alignas(32) uint32_t computed{0};
    PercounterCounter counters[2]{};

    CalendarIdleLaneTest() {
        producer.cluster_lane = 1;
        producer.bind_ssbuf(&cluster);
        producer.task_count = 2;
        counters[0] = counter;
        producer.counters = counters;
        follower.counters = counters;
        queues.sq_head[4] = queues.sq[4].submittedWqeCount = 1;
        program.extra[0].may_defer = CALENDAR_MAY_DEFER | CALENDAR_MAY_DEFER_EXCLUSIVE_URMA_ROW;
        args.args[0] = reinterpret_cast<int64_t>(this);
        const PercounterKernelFunc send = [](int64_t *args) {
            auto &test = *reinterpret_cast<CalendarIdleLaneTest *>(args[0]);
            test.conditions[0] = {(uint64_t{4} << 32) | 1,
                                  test.queues.addr(),
                                  1,
                                  COMPLETION_ENGINE_URMA,
                                  COMPLETION_TYPE_URMA_EVENT_HANDLE,
                                  0};
            test.scratch.count = 1;
            percounter_ssbuf_store_field(&test.producer.lane_context->async_touched, uint32_t{1});
        };
        const PercounterKernelFunc compute = [](int64_t *args) {
            auto &test = *reinterpret_cast<CalendarIdleLaneTest *>(args[0]);
            EXPECT_EQ(test.image.control.async_registered, 1U);
            EXPECT_EQ(test.image.control.async_settled, 0U);
            EXPECT_EQ(test.owners[4].exclusive_span, 0U);
            EXPECT_EQ(test.done, defer_bit);
            EXPECT_EQ(test.scratch.count, 0U);
            test.queues.set_cqe(4, 0, true);
        };
        for (uint32_t i = 0; i < 2; ++i) {
            program.rows[i].block_count = 1;
            program.rows[i].dispatch_and_barriers = offsetof(Program, dispatches) + i * sizeof(CalendarDispatch);
            auto &dispatch = program.dispatches[i];
            dispatch.kernel_entry = reinterpret_cast<uint64_t>(i ? compute : send);
            dispatch.args_address = reinterpret_cast<uint64_t>(&args);
            dispatch.done_add_cmd = percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(i ? &computed : &done));
            dispatch.extra_offset = offsetof(Program, extra) + i * sizeof(CalendarExecutionExtra);
            dispatch.profile_task_id = program.extra[i].task_id = i;
        }
    }

    bool execute(uint32_t count, bool exit_wait = false) {
        CalendarLane lane{};
        lane.rows_offset = offsetof(Program, rows);
        lane.row_count = lane.business_end = count;
        if (exit_wait) {
            program.exit = wait;
            lane.exit_wait_offset = offsetof(Program, exit);
            lane.exit_wait_count = 1;
        }
        CalendarSyncState boundaries{};
        return percounter_calendar_execute_lane<true, false>(
            producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), lane, boundaries
        );
    }
};

TEST_F(CalendarIdleLaneTest, FollowingComputationRunsBeforeTheTransferCanFinish) {
    ASSERT_TRUE(execute(2));
    ASSERT_EQ(computed, 1U);
    ASSERT_EQ(done, defer_bit);
    EXPECT_TRUE(percounter_calendar_wait_list(follower, &wait, 1));
    EXPECT_EQ(done, defer_bit | 1U);
    EXPECT_EQ(image.control.async_settled, 1U);
}

TEST_F(CalendarIdleLaneTest, FinalRowSettlesLocallyWithoutDiagnostics) {
    counters[0].calendar_slot_base = registrations.size();
    image.control.async_slot_rows = 1;
    queues.set_cqe(4, 0, true);
    ASSERT_TRUE(execute(1));
    EXPECT_EQ(counters[0].calendar_defer_head, 0U);
    EXPECT_EQ(done, 1U);
    EXPECT_EQ(image.control.async_registered, 1U);
    EXPECT_EQ(image.control.async_settled, 1U);
    EXPECT_EQ(queues.cq_tail[4], 1U);
}

TEST_F(CalendarIdleLaneTest, PartialDumpOfAnotherTaskKeepsLocalCompletion) {
    struct DumpRun {
        RunImage run;
        SchedulerArgsDumpHeader dump;
        uint32_t indices[2];
        SchedulerArgsDumpTask selected;
    } view{};
    view.run.binding = image.binding;
    view.run.control.urma = image.control.urma;
    view.run.control.image_bytes = sizeof(view);
    view.run.control.args_dump_offset = offsetof(DumpRun, dump);
    view.dump.task_count = 2;
    view.dump.selected_count = 1;
    view.dump.task_indices_offset = offsetof(DumpRun, indices) - offsetof(DumpRun, dump);
    view.dump.tasks_offset = offsetof(DumpRun, selected) - offsetof(DumpRun, dump);
    view.indices[0] = UINT32_MAX;
    view.selected.task_ref = 1;
    producer.control = &view.run.control;
    producer.args_dump_enabled = true;
    queues.set_cqe(4, 0, true);

    CalendarLane lane{};
    lane.rows_offset = offsetof(Program, rows);
    lane.row_count = lane.business_end = 1;
    ASSERT_TRUE(execute_profiled_lane(producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), lane));
    EXPECT_EQ(done, 1U);
    EXPECT_EQ(view.run.control.async_registered, 1U);
    EXPECT_EQ(view.run.control.async_settled, 1U);
    EXPECT_EQ(view.selected.returned_participants, 0U);
    EXPECT_EQ(queues.cq_tail[4], 1U);
}

TEST_F(CalendarIdleLaneTest, HighOutputRefusesDeferredCompletionAndEveryParticipantChecksItsView) {
    struct DumpRun {
        PercounterControl control;
        alignas(64) uint8_t dump[2048];
    } run{};
    const auto bytes = scheduler_args_dump_metadata_bytes(65, 0, 65);
    SchedulerArgsDumpLayout layout{};
    ASSERT_TRUE(scheduler_args_dump_plan_layout(1, 1, 3, true, &layout, bytes));
    ASSERT_TRUE(scheduler_args_dump_init_image(run.dump, sizeof(run.dump), layout, DumpArgsLevel::PARTIAL));
    std::array<simpler::hbg::Tensor, 65> tensors{};
    tensors[64].buffer.addr = reinterpret_cast<uint64_t>(&done);
    tensors[64].buffer.size = sizeof(done);
    tensors[64].dtype = DataType::UINT32;
    tensors[64].ndims = tensors[64].shapes[0] = tensors[64].strides[0] = 1;
    tensors[64].is_contiguous = true;
    SchedulerArgsDumpTask selected{};
    selected.active_mask = 2;
    selected.expected_participants = 3;
    selected.before_state = 2;
    selected.tensor_count = selected.signature.count = 65;
    selected.argument_region_base = selected.tensors_address = reinterpret_cast<uint64_t>(tensors.data());
    selected.argument_region_bytes = sizeof(tensors);
    selected.metadata_offset = layout.metadata_offset;
    ASSERT_TRUE(scheduler_args_dump_select_task(run.dump, selected));
    auto *task = scheduler_args_dump_task(run.dump, 0);
    auto *outputs = reinterpret_cast<uint64_t *>(run.dump + layout.metadata_offset);
    outputs[1] = 1;
    run.control.image_bytes = sizeof(run);
    run.control.args_dump_offset = offsetof(DumpRun, dump);
    producer.control = &run.control;
    producer.cluster_count = 1;
    ASSERT_TRUE(calendar_args_dump_boundary(producer, 0, ArgsDumpStage::BEFORE_DISPATCH));
    EXPECT_EQ(
        cluster.contexts[producer.cluster_lane].value.global.async_output_capture_refused,
        SCHEDULER_ARGS_DUMP_ASYNC_OUTPUT_REFUSED
    );
    ASSERT_TRUE(calendar_args_dump_boundary(producer, 0, ArgsDumpStage::AFTER_COMPLETION));
    EXPECT_EQ(task->returned_participants, 1u);
    tensors[64].buffer.size = 0;
    EXPECT_FALSE(calendar_args_dump_boundary(producer, 0, ArgsDumpStage::AFTER_COMPLETION));
    EXPECT_EQ(task->returned_participants, 1u);
    EXPECT_EQ(task->aborted, 1u);
}

TEST_F(CalendarIdleLaneTest, PhaseExitStillObservesItsOwnDeferredRecord) {
    queues.set_cqe(4, 0, true);
    ASSERT_TRUE(execute(1, true));
    EXPECT_EQ(done, defer_bit | 1U);
    EXPECT_EQ(image.control.async_registered, 1U);
    EXPECT_EQ(image.control.async_settled, 1U);
}

TEST_F(CalendarIdleLaneTest, GraphRetirementLeavesPendingWorkVisible) {
    image.control.graph_invocation_count = 1;
    queues.set_cqe(4, 0, true);
    ASSERT_TRUE(execute(1));
    ASSERT_EQ(image.control.async_registered, 1U);
    EXPECT_EQ(done, defer_bit);
    EXPECT_TRUE(percounter_calendar_wait_list(follower, &wait, 1));
    EXPECT_EQ(image.control.async_settled, 1U);
}

TEST_F(CalendarUrmaPollTest, IdleIssuerCompletesWithoutSharedRegistration) {
    extra.may_defer = CALENDAR_MAY_DEFER | CALENDAR_MAY_DEFER_EXCLUSIVE_URMA_ROW;
    queues.sq_head[4] = queues.sq[4].submittedWqeCount = 1;
    UrmaPollCache idle;
    register_urma(4, false, false, &idle);
    ASSERT_TRUE(idle.valid());
    EXPECT_EQ(scratch.count, 0U);
    EXPECT_EQ(counter.calendar_defer_head, 0U);
    EXPECT_EQ(owners[4].exclusive_span, 1U);
    EXPECT_EQ(image.control.async_registered, 1U);
    EXPECT_EQ(image.control.async_settled, 0U);
    queues.set_cqe(4, 0, true);
    uint64_t cursor = 0;
    ASSERT_TRUE(percounter_calendar_service_defer(follower, 0, &cursor));
    EXPECT_EQ(done, 0U);
    ASSERT_TRUE(service_idle(idle));
    EXPECT_EQ(done, 1U);
    EXPECT_EQ(sample.end, 110U);
    EXPECT_GE(sample.defer_register, sample.end);
    EXPECT_GE(sample.defer_completion, sample.defer_register);
    EXPECT_EQ(owners[4].exclusive_span, 0U);
    EXPECT_EQ(queues.cq_tail[4], 1U);
    EXPECT_EQ(queues.sq_tail[4], 1U);
    EXPECT_EQ(image.control.async_registered, 1U);
    EXPECT_EQ(image.control.async_settled, 1U);
    cursor = 0;
    ASSERT_TRUE(percounter_calendar_service_defer(follower, 0, &cursor));
    EXPECT_EQ(done, 1U);
}

TEST_F(CalendarUrmaPollTest, IdleProgressDoesNotPublishAnEmptyListRecord) {
    extra.may_defer = CALENDAR_MAY_DEFER | CALENDAR_MAY_DEFER_EXCLUSIVE_URMA_ROW;
    queues.sq_head[4] = queues.sq[4].submittedWqeCount = 1;
    UrmaPollCache idle;
    register_urma(4, false, false, &idle);
    ASSERT_TRUE(idle.valid());
    // Without fixed slots the shared count also allocates list indices.
    producer.urma_sender_plus_one = 2;
    queues.sq_head[6] = queues.sq[6].submittedWqeCount = 1;
    register_urma(6);
    ASSERT_EQ(image.control.async_registered, 2U);
    EXPECT_EQ(counter.calendar_defer_head, 2U);
    EXPECT_EQ(registrations[1].next, 0U);
    EXPECT_EQ(registrations[0].pending_mask, 0U);
    queues.set_cqe(6, 0, true);
    ASSERT_TRUE(percounter_calendar_wait_list(follower, &wait, 1));
    EXPECT_EQ(image.control.async_settled, 1U);
    EXPECT_EQ(done, defer_bit | 1U);
    producer.urma_sender_plus_one = 1;
    queues.set_cqe(4, 0, true);
    ASSERT_TRUE(service_idle(idle));
    EXPECT_EQ(image.control.async_settled, 2U);
    EXPECT_EQ(done, defer_bit | 2U);
}

TEST_F(CalendarUrmaPollTest, IdleIssuerDoesNotConsumeMultipleOutstandingEntriesAtSeal) {
    extra.may_defer = CALENDAR_MAY_DEFER | CALENDAR_MAY_DEFER_EXCLUSIVE_URMA_ROW;
    queues.sq_head[4] = queues.sq[4].submittedWqeCount = 2;
    queues.set_cqe(4, 0, true);
    UrmaPollCache idle;
    register_urma(4, false, false, &idle);
    EXPECT_FALSE(idle.valid());
    EXPECT_EQ(queues.cq_tail[4], 0U);
    EXPECT_EQ(owners[4].exclusive_span, 0U);
    EXPECT_EQ(done, defer_bit);
    EXPECT_EQ(image.control.async_registered, 1U);
    uint64_t cursor = 0;
    ASSERT_TRUE(percounter_calendar_service_defer(follower, 0, &cursor));
    EXPECT_EQ(queues.cq_tail[4], 1U);
    EXPECT_EQ(done, defer_bit | 1U);
}

TEST_F(CalendarUrmaPollTest, IdleFailurePreservesRecoveryAndDoesNotCredit) {
    extra.may_defer = CALENDAR_MAY_DEFER | CALENDAR_MAY_DEFER_EXCLUSIVE_URMA_ROW;
    queues.sq_head[4] = queues.sq[4].submittedWqeCount = 1;
    UrmaPollCache idle;
    register_urma(4, false, false, &idle);
    ASSERT_TRUE(idle.valid());
    queues.set_cqe(4, 0, true, 1);
    EXPECT_FALSE(service_idle(idle));
    EXPECT_EQ(queues.cq_tail[4], 0U);
    EXPECT_EQ(queues.sq_tail[4], 0U);
    EXPECT_EQ(owners[4].exclusive_span, 1U);
    EXPECT_EQ(image.control.async_settled, 0U);
    EXPECT_EQ(sample.defer_completion, 0U);
    EXPECT_EQ(done, 0U);
    EXPECT_EQ(image.control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::ASYNC_COMPLETION_INVALID));
}

TEST_F(CalendarUrmaPollTest, IdleObserverLeavesSharedAndMultipleConditionsForFollowers) {
    UrmaPollCache idle;
    extra.may_defer = CALENDAR_MAY_DEFER;
    queues.sq_head[4] = queues.sq[4].submittedWqeCount = 1;
    register_urma(4, false, false, &idle);
    ASSERT_FALSE(idle.valid());
    ASSERT_EQ(counter.calendar_defer_head, 1U);
    EXPECT_EQ(registrations[0].pending_mask, 1U);
    EXPECT_EQ(registrations[0].calendar_defer_owner, 0U);

    extra.may_defer |= CALENDAR_MAY_DEFER_EXCLUSIVE_URMA_ROW;
    queues.sq_head[5] = queues.sq[5].submittedWqeCount = 1;
    register_urma(5, true, false, &idle);
    ASSERT_FALSE(idle.valid());
    ASSERT_EQ(counter.calendar_defer_head, 2U);
    EXPECT_EQ(registrations[1].pending_mask, 3U);
    EXPECT_EQ(registrations[1].calendar_defer_owner, 0U);

    uint64_t cursor = 0;
    queues.set_cqe(5, 0, true);
    ASSERT_TRUE(percounter_calendar_service_defer(follower, 0, &cursor));
    EXPECT_EQ(registrations[1].pending_mask, 2U);
    EXPECT_EQ(done, defer_bit);

    queues.set_cqe(4, 0, true);
    ASSERT_TRUE(percounter_calendar_service_defer(follower, 0, &cursor));
    EXPECT_EQ(done, defer_bit | 1U);

    signal = 1;
    ASSERT_TRUE(percounter_calendar_service_defer(follower, 0, &cursor));
    EXPECT_EQ(registrations[1].pending_mask, 0U);
    EXPECT_EQ(done, defer_bit | 2U);
}

TEST_F(CalendarUrmaPollTest, IdleIssuerRetiresWrappedTargetsExactlyOnce) {
    extra.may_defer = CALENDAR_MAY_DEFER | CALENDAR_MAY_DEFER_EXCLUSIVE_URMA_ROW;
    queues.cq_tail[4] = queues.sq_tail[4] = UINT32_MAX;
    queues.sq_head[4] = queues.sq[4].submittedWqeCount = 0;
    queues.set_cqe(4, UINT32_MAX, true);
    conditions[0] = {uint64_t{4} << 32, queues.addr(), 0, COMPLETION_ENGINE_URMA, COMPLETION_TYPE_URMA_EVENT_HANDLE, 0};
    scratch.count = 1;
    bool deferred = false;
    UrmaPollCache idle;
    ASSERT_TRUE(percounter_calendar_seal(producer, &extra, &sample, 0, false, &deferred, &idle));
    ASSERT_TRUE(deferred);
    ASSERT_TRUE(idle.valid());
    EXPECT_EQ(owners[4].exclusive_span, 1U);
    ASSERT_TRUE(service_idle(idle));
    EXPECT_EQ(queues.cq_tail[4], 0U);
    EXPECT_EQ(queues.sq_tail[4], 0U);
    EXPECT_EQ(queues.cq_doorbell[4], 0U);
    EXPECT_EQ(owners[4].exclusive_span, 0U);
    EXPECT_EQ(done, 1U);
    EXPECT_EQ(scratch.count, 0U);
}

TEST_F(CalendarUrmaPollTest, FollowerSettlesSingleUseExclusiveRowAndRechecksDoneImmediately) {
    extra.may_defer = CALENDAR_MAY_DEFER | CALENDAR_MAY_DEFER_EXCLUSIVE_URMA_ROW;
    queues.sq_head[4] = queues.sq[4].submittedWqeCount = 1;
    register_urma(4);
    pending(CALENDAR_FOLLOWER_DONE_INTERVAL);
    ASSERT_TRUE(poll.fast.exclusive);
    ASSERT_EQ(owners[4].exclusive_span, 1U);
    pending(CALENDAR_URMA_PROBE_INTERVAL);
    queues.set_cqe(4, 0, true);
    EXPECT_EQ(step(), CompletionPollState::READY);
    EXPECT_EQ(owners[4].exclusive_span, 0U);
    EXPECT_EQ(owners[4].verified_targets, 0U);
    EXPECT_EQ(done, defer_bit | 1U);
    EXPECT_EQ(image.control.async_settled, 1U);
}

struct LateCqes : CoreCqAccess {
    simpler::test::UrmaQueueFixture &queues;
    uint32_t sequence;
    mutable bool published{false};
    mutable std::vector<uint64_t> writes{};

    uint64_t load64(uint64_t address) const {
        const auto head = CoreCqAccess::load64(address);
        if (!published && address == queues.cq[4].bufAddr + sequence * sizeof(simpler::test::TestCqe)) {
            EXPECT_TRUE(
                simpler::comm::async::urma::cqe_owner_pending(static_cast<uint32_t>(head), sequence, queues.cq[4].depth)
            );
            queues.set_cqe(4, sequence, true);
            queues.set_cqe(4, sequence + 1, true, 0, 0, sequence + 2);
            published = true;
        }
        return head;
    }

    void store(uint64_t address, uint32_t value) const {
        writes.push_back(address);
        CoreCqAccess::store(address, value);
    }
};

struct RepeatedRowTest : CalendarUrmaPollTest {
    std::array<DeferredCompletionEntry, 64> tokens{};
    uint64_t cursor = 0;
    CalendarUrmaFastPoll fast{};

    void set(unsigned i, uint32_t row, uint32_t bb, uint32_t cqe) {
        tokens[i] = {(uint64_t{row} << 32) | bb,
                     queues.addr(),
                     cqe,
                     COMPLETION_ENGINE_URMA,
                     COMPLETION_TYPE_URMA_EVENT_HANDLE,
                     0};
    }

    void publish(uint32_t count) {
        scratch.count = count;
        producer.async_entries = tokens.data();
        bool deferred = false;
        ASSERT_TRUE(percounter_calendar_seal(producer, &extra, &sample, 0, false, &deferred));
        ASSERT_TRUE(deferred);
    }

    bool visit() { return percounter_calendar_service_defer(follower, 0, &cursor, &fast); }

    void poll_with_arrival(const LateCqes &arrival) {
        auto &group = registrations[0];
        const auto &first = group.entries[0];
        const CompletionToken token{
            first.addr, first.expected_value, first.engine, first.completion_type, first.backend_cookie
        };
        uint64_t remaining = group.pending_mask;
        const auto result =
            poll_urma_prefix(token, image.control, group, group.pending_mask, remaining, nullptr, arrival);
        ASSERT_TRUE(arrival.published);
        ASSERT_EQ(result.state, CompletionPollState::PENDING);
        group.pending_mask = remaining;
    }
};

TEST_F(RepeatedRowTest, RetiresPrefixBeforePendingAndOnlyNotifiesOnce) {
    for (unsigned i = 0; i < 4; ++i) {
        set(i, 4, i + 1, i + 1);
        queues.set_cqe(4, i, i < 2);
    }
    publish(4);
    ASSERT_TRUE(visit());
    EXPECT_EQ(queues.cq_tail[4], 2u);
    EXPECT_EQ(queues.sq_tail[4], 2u);
    EXPECT_EQ(queues.cq_doorbell[4], 2u);
    EXPECT_EQ(registrations[0].pending_mask, 12u);
    EXPECT_EQ(done, defer_bit);
    for (unsigned i = 2; i < 4; ++i)
        queues.set_cqe(4, i, true);
    ASSERT_TRUE(visit());
    ASSERT_TRUE(visit());
    EXPECT_EQ(done, defer_bit | 1u);
    EXPECT_EQ(image.control.async_settled, 1u);
    EXPECT_EQ(queues.cq_tail[4], 4u);
    EXPECT_EQ(owners[4].value, 0u);
}

TEST_F(RepeatedRowTest, InvalidIntermediateTargetCannotHideBehindCorrectLastPair) {
    set(0, 4, 2, 1);
    set(1, 4, 3, 2);
    queues.set_cqe(4, 0, true, 0, 0, 0);
    queues.set_cqe(4, 1, true, 0, 0, 2);
    publish(2);
    EXPECT_FALSE(visit());
    EXPECT_EQ(done, defer_bit);
    EXPECT_EQ(queues.cq_tail[4], 0u);
    EXPECT_EQ(queues.sq_tail[4], 0u);
    EXPECT_EQ(image.control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::ASYNC_COMPLETION_INVALID));
}

TEST_F(RepeatedRowTest, LateCqesCannotHideAnInvalidFirstBoundary) {
    set(0, 4, 2, 1);
    set(1, 4, 3, 2);
    queues.set_cqe(4, 0, false);
    publish(2);
    LateCqes arrival{{}, queues, 0};
    poll_with_arrival(arrival);
    EXPECT_TRUE(arrival.writes.empty());
    EXPECT_EQ(registrations[0].pending_mask, 3U);
    EXPECT_FALSE(visit());
    EXPECT_EQ(image.control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::ASYNC_COMPLETION_INVALID));
    EXPECT_EQ(queues.sq_tail[4], 0U);
    EXPECT_EQ(queues.cq_tail[4], 0U);
    EXPECT_EQ(owners[4].verified_targets, 0U);
    EXPECT_EQ(image.control.async_settled, 0U);
    EXPECT_EQ(done, defer_bit);
}

TEST_F(RepeatedRowTest, LateCqesPreserveTheVerifiedPrefixAndNotifyOnce) {
    set(0, 4, 1, 1);
    set(1, 4, 2, 2);
    set(2, 4, 4, 3);
    queues.set_cqe(4, 0, true);
    queues.set_cqe(4, 1, false);
    publish(3);
    LateCqes arrival{{}, queues, 1};
    poll_with_arrival(arrival);
    const std::vector<uint64_t> order{queues.cq[4].dbAddr, queues.sq[4].tailAddr, queues.cq[4].tailAddr};
    EXPECT_EQ(arrival.writes, order);
    EXPECT_EQ(owners[4].verified_targets, (uint64_t{1} << 32) | 1U);
    EXPECT_EQ(queues.sq_tail[4], 1U);
    EXPECT_EQ(queues.cq_tail[4], 1U);
    EXPECT_EQ(registrations[0].pending_mask, 6U);
    EXPECT_EQ(done, defer_bit);
    ASSERT_TRUE(visit());
    ASSERT_TRUE(visit());
    EXPECT_EQ(queues.sq_tail[4], 4U);
    EXPECT_EQ(queues.cq_tail[4], 3U);
    EXPECT_EQ(image.control.async_settled, 1U);
    EXPECT_EQ(done, defer_bit | 1U);
}

TEST_F(RepeatedRowTest, ErrorAfterGoodPrefixPreservesReceipt) {
    for (unsigned i = 0; i < 3; ++i) {
        set(i, 4, i + 1, i + 1);
        queues.set_cqe(4, i, true, i == 1);
    }
    publish(3);
    EXPECT_FALSE(visit());
    EXPECT_EQ(queues.cq_tail[4], 1u);
    EXPECT_EQ(owners[4].verified_targets, (uint64_t{1} << 32) | 1u);
    EXPECT_EQ(owners[4].value, 0u);
    EXPECT_EQ(image.control.async_settled, 0u);
    EXPECT_EQ(done, defer_bit);
}

TEST_F(RepeatedRowTest, RetiredAndLiveAcrossUint32Wrap) {
    queues.sq_tail[4] = queues.cq_tail[4] = UINT32_MAX;
    set(0, 4, UINT32_MAX, UINT32_MAX);
    set(1, 4, 0, 0);
    set(2, 4, 1, 1);
    queues.set_cqe(4, UINT32_MAX, true);
    queues.set_cqe(4, 0, true);
    publish(3);
    ASSERT_TRUE(visit());
    EXPECT_EQ(queues.sq_tail[4], 1u);
    EXPECT_EQ(queues.cq_doorbell[4], 1u);
    EXPECT_EQ(done, defer_bit | 1u);
}

TEST_F(RepeatedRowTest, BusyRowDoesNotBlockAnotherJettyAndCounter) {
    owners[4].value = UrmaRowOwner::inspecting;
    for (unsigned i = 0; i < 4; ++i) {
        set(i, 4 + i / 2, 1 + i % 2, 1 + i % 2);
        queues.set_cqe(4 + i / 2, i % 2, true);
    }
    tokens[4] = entries[0];
    signal = 1;
    publish(5);
    ASSERT_TRUE(visit());
    EXPECT_EQ(queues.cq_tail[4], 0u);
    EXPECT_EQ(queues.cq_tail[5], 2u);
    EXPECT_EQ(registrations[0].pending_mask, 3u);
    EXPECT_EQ(done, defer_bit);
    owners[4].value = 0;
    ASSERT_TRUE(visit());
    EXPECT_EQ(done, defer_bit | 1u);
}

TEST_F(RepeatedRowTest, EqualRowNumbersInDifferentWorkspacesHaveIndependentTails) {
    simpler::test::UrmaQueueFixture peer;
    std::array<UrmaRowOwner, simpler::test::kRows> peer_owners{};
    struct TwoDomains {
        PercounterControl control;
        UrmaRunBinding bindings[2];
    } domains{};
    domains.control.urma = {offsetof(TwoDomains, bindings), 2, 0};
    domains.control.image_bytes = sizeof(domains);
    domains.bindings[0] = image.binding;
    domains.bindings[1] = {
        peer.addr(), peer.workspace_size(), reinterpret_cast<uint64_t>(peer_owners.data()), 0, 4, 2, 2
    };
    producer.control = follower.control = &domains.control;
    for (uint32_t i = 0; i < 2; ++i) {
        set(i, 4, i + 1, i + 1);
        queues.set_cqe(4, i, true);
        set(i + 2, 4, i + 1, i + 1);
        tokens[i + 2].backend_cookie = peer.addr();
        peer.set_cqe(4, i, i == 0);
    }
    publish(4);
    ASSERT_TRUE(visit());
    EXPECT_EQ(queues.cq_tail[4], 2U);
    EXPECT_EQ(peer.cq_tail[4], 1U);
    EXPECT_EQ(registrations[0].pending_mask, 8U);
    EXPECT_EQ(done, defer_bit);
    ASSERT_EQ(fast.ref, 1U);
    EXPECT_EQ(fast.urma.owner, &peer_owners[4]);
    peer.set_cqe(4, 1, true);
    ASSERT_TRUE(visit());
    EXPECT_EQ(peer.cq_tail[4], 2U);
    EXPECT_EQ(done, defer_bit | 1U);
}

TEST_F(RepeatedRowTest, SparseTargetsKeepTheProbeForAnEarlierPendingRequest) {
    set(0, 4, 3, 3);
    tokens[1] = entries[0];
    set(2, 4, 1, 1);
    signal = 1;
    owners[4].value = UrmaRowOwner::inspecting;
    publish(3);
    ASSERT_TRUE(visit());
    EXPECT_EQ(registrations[0].pending_mask, 5U);
    owners[4].value = 0;
    queues.set_cqe(4, 0, true);
    ASSERT_TRUE(visit());
    EXPECT_EQ(queues.cq_tail[4], 1U);
    ASSERT_EQ(fast.ref, 1U);
    EXPECT_EQ(fast.urma.target_cqe, 3U);
    EXPECT_EQ(registrations[0].pending_mask, 1U);
    queues.set_cqe(4, 1, true);
    queues.set_cqe(4, 2, true);
    ASSERT_TRUE(visit());
    EXPECT_EQ(queues.cq_tail[4], 3U);
    EXPECT_EQ(done, defer_bit | 1U);
}

TEST_F(RepeatedRowTest, FullGroupWithRetiredDuplicates) {
    for (unsigned i = 0; i < 64; ++i)
        set(i, 4, 1, 1);
    queues.set_cqe(4, 0, true);
    publish(64);
    ASSERT_TRUE(visit());
    EXPECT_EQ(queues.cq_tail[4], 1u);
    EXPECT_EQ(done, defer_bit | 1u);
    EXPECT_EQ(image.control.async_settled, 1u);
}

TEST_F(RepeatedRowTest, RejectsInvalidSecondTargetEvenWhenFirstPending) {
    set(0, 4, 1, 1);
    set(1, 4, 1, 2);
    queues.set_cqe(4, 0, false);
    publish(2);
    EXPECT_FALSE(visit());
    EXPECT_EQ(image.control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::ASYNC_COMPLETION_INVALID));
    EXPECT_EQ(queues.cq_tail[4], 0u);
    EXPECT_EQ(owners[4].value, 0u);
    EXPECT_EQ(done, defer_bit);
}

TEST_F(RepeatedRowTest, OtherQueueErrorAfterBlockedTarget) {
    set(0, 4, 1, 1);
    set(1, 4, 2, 2);
    set(2, 5, 1, 1);
    set(3, 5, 2, 2);
    queues.set_cqe(4, 0, false);
    queues.set_cqe(5, 0, true, 0, 1);
    publish(4);
    EXPECT_FALSE(visit());
    EXPECT_EQ(image.control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::ASYNC_COMPLETION_INVALID));
    EXPECT_EQ(owners[4].value, 0u);
    EXPECT_EQ(owners[5].value, 0u);
    EXPECT_EQ(done, defer_bit);
}

TEST_F(CalendarUrmaPollTest, InvalidExclusiveCompletionLeavesCreditAndSampleUnpublished) {
    extra.may_defer = CALENDAR_MAY_DEFER | CALENDAR_MAY_DEFER_EXCLUSIVE_URMA_ROW;
    queues.sq_head[4] = queues.sq[4].submittedWqeCount = 1;
    register_urma(4);
    pending(CALENDAR_FOLLOWER_DONE_INTERVAL);
    ASSERT_TRUE(poll.fast.exclusive);
    queues.set_cqe(4, 0, true, 1);
    EXPECT_EQ(step(), CompletionPollState::FAILED);
    EXPECT_EQ(image.control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::ASYNC_COMPLETION_INVALID));
    EXPECT_EQ(done, defer_bit);
    EXPECT_EQ(image.control.async_settled, 0U);
    EXPECT_EQ(sample.defer_completion, 0U);
    EXPECT_EQ(queues.cq_tail[4], 0U);
    EXPECT_EQ(queues.sq_tail[4], 0U);
}

TEST_F(CalendarUrmaPollTest, MultipleEntriesNeverArmAnExclusiveProbe) {
    extra.may_defer = CALENDAR_MAY_DEFER | CALENDAR_MAY_DEFER_EXCLUSIVE_URMA_ROW;
    register_urma(4, true);
    EXPECT_EQ(registrations[0].flags, 0U);
    signal = 1;
    pending(CALENDAR_FOLLOWER_DONE_INTERVAL);
    ASSERT_FALSE(poll.fast.exclusive);
    queues.set_cqe(4, 0, true);
    EXPECT_EQ(step(), CompletionPollState::READY);
    EXPECT_NE(owners[4].verified_targets, 0U);
}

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

    void fail_other_row(bool cluster_wait) {
        image.control.urma.flags = URMA_RUN_BINDING_EXCLUSIVE_ROWS;
        extra.may_defer = CALENDAR_MAY_DEFER | CALENDAR_MAY_DEFER_EXCLUSIVE_URMA_ROW;
        ++wait.target;
        queues.sq_head[6] = queues.sq[6].submittedWqeCount = 1;
        producer.urma_sender_plus_one = 2;
        register_urma(6, /*with_counter=*/cluster_wait);
        queues.set_cqe(6, 0, true, 7);
        queues.sq_head[4] = queues.sq[4].submittedWqeCount = 1;
        producer.urma_sender_plus_one = 1;
        register_urma(4);
        on_calendar_yield = [&] {
            // Post without consuming the CQ while the first observer is still polling.
            if (owners[4].exclusive_span != 0 && queues.sq_head[4] == 1)
                queues.sq_head[4] = queues.sq[4].submittedWqeCount = 2;
        };
        if (cluster_wait) {
            EXPECT_FALSE(percounter_calendar_wait_cluster_input(
                follower,
                [&] {
                    return &wait;
                },
                1, 0
            ));
        } else {
            EXPECT_FALSE(percounter_calendar_wait_list(follower, &wait, 1));
        }
        ASSERT_EQ(queues.sq_head[4], 2U);
        EXPECT_EQ(image.control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::ASYNC_COMPLETION_INVALID));
        EXPECT_EQ(image.control.async_settled, 0U);
        EXPECT_EQ(done, defer_bit);
        EXPECT_EQ(owners[4].exclusive_span, 0U);
        EXPECT_EQ(queues.cq_tail[4], 0U);
        EXPECT_EQ(queues.sq_tail[4], 0U);

        queues.set_cqe(4, 0, true);
        queues.set_cqe(4, 1, true);
        const auto report = inspect_shutdown_urma(image.control, true, DrainMemory{}, [] {
            return false;
        });
        EXPECT_EQ(report.state, UrmaDrainState::FAILED);
        EXPECT_EQ(report.row, 6U);
        EXPECT_EQ(report.reason, UrmaDrainReason::CQE_ERROR);
        EXPECT_NE(report.cqe_error, 0);
        EXPECT_EQ(queues.cq_tail[4], 2U);
        EXPECT_EQ(queues.cq_doorbell[4], 2U);
        EXPECT_EQ(queues.sq_tail[4], 2U);
    }

    struct DrainMemory : RetiredQueueReader {
        template <typename T>
        bool write(uint64_t address, T value) const {
            std::memcpy(reinterpret_cast<void *>(address), &value, sizeof(value));
            return true;
        }
    };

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

TEST_F(CalendarUrmaWaitTest, IdleIssuerRetiresLateCompletionWithoutPublishingARecord) {
    extra.may_defer = CALENDAR_MAY_DEFER | CALENDAR_MAY_DEFER_EXCLUSIVE_URMA_ROW;
    queues.sq_head[4] = queues.sq[4].submittedWqeCount = 1;
    UrmaPollCache idle;
    register_urma(4, false, false, &idle);
    ASSERT_TRUE(idle.valid());
    on_calendar_yield = [&] {
        if (++retries == CALENDAR_EXIT_POLL_INTERVAL + 1) {
            EXPECT_EQ(scratch.count, 0U);
            EXPECT_EQ(done, 0U);
            EXPECT_EQ(owners[4].exclusive_span, 1U);
            EXPECT_EQ(image.control.async_registered, 1U);
            EXPECT_EQ(image.control.async_settled, 0U);
            queues.set_cqe(4, 0, true);
        }
    };
    ASSERT_TRUE(service_idle(idle));
    EXPECT_EQ(retries, CALENDAR_EXIT_POLL_INTERVAL + 1);
    EXPECT_EQ(done, 1U);
    EXPECT_EQ(counter.calendar_defer_head, 0U);
    EXPECT_EQ(image.control.async_registered, 1U);
    EXPECT_EQ(image.control.async_settled, 1U);
    EXPECT_EQ(queues.cq_tail[4], 1U);
    EXPECT_EQ(queues.sq_tail[4], 1U);
    EXPECT_EQ(owners[4].exclusive_span, 0U);
}

TEST_F(CalendarUrmaWaitTest, IdleIssuerLeavesPendingRowForShutdownOnExit) {
    image.control.urma.flags = URMA_RUN_BINDING_EXCLUSIVE_ROWS;
    extra.may_defer = CALENDAR_MAY_DEFER | CALENDAR_MAY_DEFER_EXCLUSIVE_URMA_ROW;
    queues.sq_head[4] = queues.sq[4].submittedWqeCount = 1;
    UrmaPollCache idle;
    register_urma(4, false, false, &idle);
    ASSERT_TRUE(idle.valid());
    on_calendar_yield = [&] {
        lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    };
    ASSERT_FALSE(service_idle(idle));
    EXPECT_EQ(scratch.count, 0U);
    EXPECT_EQ(done, 0U);
    EXPECT_EQ(image.control.lane_error, 0U);
    EXPECT_EQ(image.control.async_registered, 1U);
    EXPECT_EQ(image.control.async_settled, 0U);
    EXPECT_EQ(owners[4].exclusive_span, 0U);
    EXPECT_EQ(queues.cq_tail[4], 0U);
    EXPECT_EQ(queues.sq_tail[4], 0U);
    EXPECT_EQ(queues.cq_doorbell[4], 0U);
    queues.set_cqe(4, 0, true);
    const auto report = inspect_shutdown_urma(image.control, true, DrainMemory{}, [] {
        return false;
    });
    EXPECT_EQ(report.state, UrmaDrainState::READY);
    EXPECT_EQ(queues.cq_tail[4], 1U);
    EXPECT_EQ(queues.sq_tail[4], 1U);
    EXPECT_EQ(owners[4].verified_targets, (uint64_t{1} << 32) | 1);
    EXPECT_EQ(done, 0U);
}

TEST_F(CalendarUrmaWaitTest, DirectWaitDisarmsPendingProbeOnPeerError) { fail_other_row(false); }

TEST_F(CalendarUrmaWaitTest, FollowerDisarmsPendingProbeOnMultiConditionError) { fail_other_row(true); }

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

TEST_F(CalendarUrmaWaitTest, CancellationDisarmsPendingExclusiveProbeWithoutPublishing) {
    extra.may_defer = CALENDAR_MAY_DEFER | CALENDAR_MAY_DEFER_EXCLUSIVE_URMA_ROW;
    queues.sq_head[4] = queues.sq[4].submittedWqeCount = 1;
    register_urma(4);
    on_calendar_yield = [&] {
        if (++retries == CALENDAR_FOLLOWER_DONE_INTERVAL) {
            EXPECT_EQ(owners[4].exclusive_span, 1U);
            lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
        }
    };
    EXPECT_FALSE(percounter_calendar_wait_cluster_input(
        follower,
        [&] {
            return &wait;
        },
        1, 0
    ));
    EXPECT_EQ(registrations[0].calendar_defer_owner, percounter_calendar_owner_id(follower));
    EXPECT_EQ(owners[4].exclusive_span, 0U);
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
        CalendarHeader header{};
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

struct PacketAdmissionTestClock {
    static inline thread_local std::function<uint64_t()> now;
};

TEST(CalendarLifecycle, PacketAdmissionUsesTheConfiguredTimeoutWhileWaitingForStart) {
    const auto check = [](int32_t timeout_ms, int32_t start_ms, PercounterAdmission expected) {
        SCOPED_TRACE(testing::Message() << "timeout_ms=" << timeout_ms << " start_ms=" << start_ms);
        PercounterControl control{};
        control.scheduler_timeout_cycles = 1;  // The packet workspace can still hold a prior run's timeout.
        alignas(32) uint32_t signal = 1;
        uint32_t start = 0, exit = 0;
        int32_t elapsed_ms = 0;
        PacketAdmissionTestClock::now = [&] {
            if (elapsed_ms == start_ms) {
                EXPECT_EQ(control.lane_error, 0U);
                signal = 2;
            } else if (elapsed_ms == 2 * start_ms) {
                EXPECT_EQ(control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT));
                signal = 3;
            }
            return static_cast<uint64_t>(elapsed_ms++) * (PLATFORM_PROF_SYS_CNT_FREQ / 1000);
        };
        const auto result = percounter_wait_for_admission<PacketAdmissionTestClock>(
            &control, 0, nullptr, signal, 1, &start, nullptr, &exit, scheduler_timeout_cycles_from_ms(timeout_ms)
        );
        PacketAdmissionTestClock::now = {};
        EXPECT_EQ(result, expected);
        const bool admitted = expected == PercounterAdmission::Start;
        EXPECT_EQ(start, admitted ? 2U : 0U);
        EXPECT_EQ(exit, admitted ? 0U : 3U);
        EXPECT_EQ(control.lane_error, admitted ? 0U : static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT));
    };
    constexpr int32_t delayed_start = SCHEDULER_TIMEOUT_MS * 3 / 2;
    check(SCHEDULER_TIMEOUT_MS * 2, delayed_start, PercounterAdmission::Start);
    check(0, delayed_start, PercounterAdmission::Retire);
    check(0, SCHEDULER_TIMEOUT_MS / 2, PercounterAdmission::Start);
    check(SCHEDULER_TIMEOUT_MS / 4, SCHEDULER_TIMEOUT_MS / 2, PercounterAdmission::Retire);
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
    EXPECT_EQ(groups[0].calendar_sample, reinterpret_cast<uint64_t>(&sample));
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
        CalendarHeader calendar;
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
    percounter_calendar_loop(cfg, &image.calendar, sizeof(image) - offset);
    EXPECT_EQ(image.control.lane_error, 0U);
    EXPECT_EQ(progress, 1U);
}

TEST_F(CalendarDeferTest, PacketGraphReadsLaneDescriptorsFromSourceAndExecutesInWorkspace) {
    struct Source {
        CalendarHeader header;
        CalendarLane lanes[PLATFORM_CORES_PER_BLOCKDIM];
        uint32_t graph_order;
        uint64_t arrivals;
    } packet{};
    struct Sample {
        CalendarSampleHeader header;
        CalendarTiming timing;
    } feedback{};
    struct Execution {
        Source prefix;
        CalendarDispatchLine replicas[CALENDAR_DISPATCH_REPLICAS];
        CalendarExecutionExtra extra;
        CalendarExecutionRow rows[2];
        CalendarRowDiagnostics diagnostics[2];
    };
    struct Workspace {
        PercounterControl control;
        Execution image;
    } workspace{};
    auto &state = workspace.control;
    auto &image = workspace.image;
    state.graph_invocation_count = 1;
    state.packet_calendar = reinterpret_cast<uint64_t>(&packet);
    state.packet_calendar_bytes = sizeof(packet);
    state.calendar_offset = offsetof(Workspace, image);
    state.image_bytes = sizeof(workspace);

    auto &header = packet.header;
    header.source_bytes = sizeof(packet);
    header.execution_bytes = sizeof(image);
    header.worker_count = PLATFORM_CORES_PER_BLOCKDIM;
    header.lanes_offset = offsetof(Source, lanes);
    header.graph_order_offset = offsetof(Source, graph_order);
    header.initial_graph_invocation = 1;
    header.progress_notify = reinterpret_cast<uint64_t>(&done);
    header.boundary_count = 1;
    header.boundary_arrivals_offset = offsetof(Source, arrivals);
    header.sample_bytes = sizeof(feedback);
    state.calendar_sample_base = reinterpret_cast<uint64_t>(&feedback);
    packet.lanes[0] = {offsetof(Execution, rows),   2, 2, offsetof(Execution, diagnostics), 0, 0, 0,
                       sizeof(CalendarDispatchLine)};
    std::array<uint8_t, sizeof(packet)> original{};
    std::memcpy(original.data(), &packet, sizeof(packet));

    // Only the arrival count in this prefix is live in GM.
    std::array<uint8_t, offsetof(Source, arrivals)> poison{};
    poison.fill(0xa5);
    std::memcpy(static_cast<void *>(&image.prefix), poison.data(), poison.size());
    image.prefix.arrivals = header.worker_count - 1;
    image.rows[0] = {0, 1, 0, 0, 0, CALENDAR_EXEC_SYNC_ALL};
    image.rows[1] = {offsetof(Execution, replicas), 0, 0, 1, 0, 0};
    image.diagnostics[1].sample_offset = offsetof(Sample, timing);
    TestKernelArgs args{};
    const PercounterKernelFunc increment = [](int64_t *words) {
        ++words[0];
    };
    producer.dispatch_replica = CALENDAR_DISPATCH_REPLICAS - 1;
    auto &dispatch = image.replicas[producer.dispatch_replica].records[0];
    dispatch.kernel_entry = reinterpret_cast<uint64_t>(increment);
    dispatch.args_address = reinterpret_cast<uint64_t>(&args);
    dispatch.extra_offset = offsetof(Execution, extra);

    PercounterSsbufRegion cluster{};
    producer.control = &state;
    producer.cluster_count = 1;
    producer.aiv_per_cluster = PLATFORM_AIV_CORES_PER_BLOCKDIM;
    producer.bind_ssbuf(&cluster);
    lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    PercounterLaneBinding binding{};
    percounter_warm_calendar_metadata(&state, 0, binding);
    ASSERT_EQ(binding.calendar, &packet.header);
    ASSERT_EQ(binding.calendar_bytes, sizeof(image));
    percounter_calendar_loop(producer, binding.calendar, binding.calendar_bytes);
    EXPECT_EQ(state.lane_error, 0U);
    EXPECT_EQ(args.args[0], 1);
    EXPECT_EQ(done, 1U);
    EXPECT_EQ(image.prefix.arrivals, header.worker_count);
    EXPECT_EQ(std::memcmp(&image.prefix, poison.data(), poison.size()), 0);
    EXPECT_EQ(std::memcmp(&packet, original.data(), sizeof(packet)), 0);
    std::memset(static_cast<void *>(&workspace), 0xa5, sizeof(workspace));
    EXPECT_GT(feedback.timing.start, 0U);
    EXPECT_EQ(feedback.timing.start, producer.work_window.start_cycle);
    EXPECT_EQ(feedback.timing.end, producer.work_window.end_cycle);
    EXPECT_EQ(feedback.timing.defer_register, 0U);
    EXPECT_EQ(feedback.timing.defer_completion, 0U);
}

TEST(PercounterCalendar, GraphAssemblyBoundsSamplesByTheIndependentRegion) {
    struct Source {
        CalendarHeader header;
        CalendarSpanRecord span;
        CalendarLaneSlice slice;
        CalendarExecutionRow rows[2];
    } packet{};
    packet.header.worker_count = packet.header.span_count = 1;
    packet.header.span_offset = offsetof(Source, span);
    packet.header.source_bytes = sizeof(packet);
    packet.header.sample_bytes = sizeof(CalendarSampleHeader) + 3 * sizeof(CalendarTiming);
    packet.span.rows_offset = offsetof(Source, rows);
    packet.span.row_count = 2;
    packet.span.slices_offset = offsetof(Source, slice);
    packet.slice = {1, 1};
    CalendarLaneRange range{};
    const auto resolve = [&](uint32_t offset) {
        packet.span.sample_offset = offset;
        return calendar_lane_range(reinterpret_cast<const uint8_t *>(&packet), packet.header, 0, 0, range);
    };
    ASSERT_TRUE(resolve(192));
    EXPECT_EQ(range.sample_offset, 320u);
    EXPECT_FALSE(resolve(8));
    EXPECT_FALSE(resolve(128));
    EXPECT_FALSE(resolve(320));
    EXPECT_FALSE(resolve(UINT32_MAX));
    packet.header.sample_bytes = 0;
    EXPECT_FALSE(resolve(64));
    ASSERT_TRUE(resolve(0));
    EXPECT_EQ(range.sample_offset, 0u);
}

TEST_F(CalendarDeferTest, ControlRowConsumesPreissuedBoundaryWithoutAnotherCredit) {
    struct Program {
        CalendarHeader header;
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
        CalendarHeader header;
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
    TestKernelArgs args{};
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
        CalendarHeader header;
        CalendarExecutionRow row;
        CalendarDispatch dispatch;
        CalendarWait waits[2];
        CalendarExecutionExtra extra;
    } program{};
    TestKernelArgs arguments{};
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
    uint32_t polls = 0;
    lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    control.lane_error = static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT);
    EXPECT_TRUE(percounter_calendar_wait(producer, [&] {
        return ++polls == CALENDAR_EXIT_POLL_INTERVAL;
    }));
    EXPECT_EQ(polls, CALENDAR_EXIT_POLL_INTERVAL);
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
        CalendarHeader header;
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
        CalendarHeader header;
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
    TestKernelArgs payload{};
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
            const auto binding = percounter_prepare_lane_binding(&run.control, 0, 0);
            percounter_prepare_lane_context(
                producer, &run.control, 0, binding, {0, 0}, 1, PLATFORM_AIV_CORES_PER_BLOCKDIM
            );
            producer.lane_context->global.async_present = 0;
            lifecycle = aicore_lifecycle_next_start(0U);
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
            // A peer waiting for 219's missing DONE sees EXIT after its first poll.
            // Bound the predicate so a missed EXIT fails instead of hanging the test.
            LaneConfig peer = producer;
            peer.cluster_lane = 1;
            uint32_t polls = 0;
            EXPECT_FALSE(percounter_calendar_wait(peer, [&] {
                if (++polls == CALENDAR_EXIT_POLL_INTERVAL + 1) lifecycle |= AICORE_LIFECYCLE_EXIT_BIT;
                return done != 0 || polls > 2 * CALENDAR_EXIT_POLL_INTERVAL;
            }));
            EXPECT_EQ(polls, 2 * CALENDAR_EXIT_POLL_INTERVAL);
            EXPECT_EQ(done, 0U);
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
        CalendarHeader header;
        CalendarExecutionRow row;
        CalendarDispatchLine replicas[CALENDAR_DISPATCH_REPLICAS];
        CalendarWait external;
    } program{};
    TestKernelArgs args{};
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
        CalendarHeader header;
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

    TestKernelArgs args{};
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
        CalendarHeader header;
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

    TestKernelArgs args{};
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
        CalendarHeader header;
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

    TestKernelArgs producer_args{}, consumer_args{};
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

TEST_F(CalendarDeferTest, SkippedRowUsesItsLeasedSampleAndRejectsMisplacedOffsets) {
    struct Program {
        PercounterControl control;
        CalendarHeader header;
        CalendarExecutionRow row;
        CalendarDispatch dispatch;
        CalendarExecutionExtra extra;
        CalendarRowDiagnostics diagnostics;
    } program{};
    struct Sample {
        CalendarSampleHeader header;
        CalendarTiming timings[2];
    } feedback{};
    constexpr auto start = offsetof(Program, header);
    const auto *base = reinterpret_cast<const uint8_t *>(&program.header);
    alignas(32) int32_t gate = 0;
    auto predicate = make_gt_zero_predicate(gate);
    program.control.calendar_offset = start;
    program.control.image_bytes = sizeof(program);
    program.control.calendar_sample_base = reinterpret_cast<uint64_t>(&feedback);
    program.header.sample_bytes = sizeof(feedback);
    program.row = {offsetof(Program, dispatch) - start, 0, 0, 1, 0, CALENDAR_EXEC_PREDICATE};
    program.dispatch.extra_offset = offsetof(Program, extra) - start;
    program.extra.predicate_address = reinterpret_cast<uint64_t>(&predicate);
    const CalendarLane lane{offsetof(Program, row) - start, 1, 1, offsetof(Program, diagnostics) - start};
    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);
    producer.control = &program.control;
    const auto run = [&](uint32_t offset) {
        program.diagnostics.sample_offset = offset;
        return execute_profiled_lane(producer, base, sizeof(program) - start, lane);
    };
    ASSERT_TRUE(run(offsetof(Sample, timings) + sizeof(CalendarTiming)));
    EXPECT_EQ(feedback.timings[0].start, 0u);
    EXPECT_GT(feedback.timings[1].start, 0u);
    EXPECT_EQ(feedback.timings[1].end, feedback.timings[1].start);
    EXPECT_EQ(feedback.timings[1].defer_register, 0u);
    EXPECT_EQ(feedback.timings[1].defer_completion, 0u);

    for (const uint32_t offset : {4U, 65U, 128U, 320U, UINT32_MAX}) {
        program.control.lane_error_claim = program.control.lane_error = 0;
        EXPECT_FALSE(run(offset));
        EXPECT_EQ(program.control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_ARGUMENTS));
    }
    EXPECT_EQ(feedback.header.complete, 0u);
    EXPECT_EQ(feedback.timings[0].start, 0u);
}

TEST_F(CalendarDeferTest, PacketReplayResolvesCompactArgumentsAndPredicateFromOneBase) {
    struct Packet {
        uint64_t prefix[8];
        SchedulerDispatchPredicate predicate;
        alignas(64) uint64_t args[8];
    } a{}, b{};
    struct Program {
        CalendarHeader header;
        CalendarExecutionRow row;
        CalendarDispatch dispatch;
        CalendarExecutionExtra extra;
    } program{};
    alignas(32) int32_t first_gate = 1, second_gate = 0;
    a.predicate = make_gt_zero_predicate(first_gate);
    b.predicate = make_gt_zero_predicate(second_gate);
    int64_t result = 0;
    a.args[0] = b.args[0] = reinterpret_cast<uint64_t>(&result);
    a.args[1] = 17;
    b.args[1] = 33;
    const PercounterKernelFunc read_scalar = [](int64_t *args) {
        *reinterpret_cast<int64_t *>(args[0]) = args[1];
    };
    program.row = {offsetof(Program, dispatch), 0, 0, 1, 0, CALENDAR_EXEC_PREDICATE};
    program.dispatch.kernel_entry = reinterpret_cast<uint64_t>(read_scalar);
    program.dispatch.args_address = offsetof(Packet, args);
    program.dispatch.extra_offset = offsetof(Program, extra);
    program.extra.predicate_address = offsetof(Packet, predicate);
    const CalendarLane lane{offsetof(Program, row), 1, 1, 0, 0, 0, 0};
    PercounterSsbufRegion cluster{};
    producer.bind_ssbuf(&cluster);
    uint64_t initial_storage = 0;
    control.argument_base_field = reinterpret_cast<uint64_t>(&initial_storage);
    const auto replay = [&](const Packet &packet) {
        result = 0;
        initial_storage = reinterpret_cast<uint64_t>(&packet);
        producer.argument_base = percounter_launch_argument_base(control);
        return execute_profiled_lane(producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), lane);
    };
    ASSERT_TRUE(replay(a));
    EXPECT_EQ(result, 17);
    ASSERT_TRUE(replay(b));
    EXPECT_EQ(result, 0);
    second_gate = 1;
    ASSERT_TRUE(replay(b));
    EXPECT_EQ(result, 33);
    ASSERT_TRUE(replay(a));
    EXPECT_EQ(result, 17);

    // The zero sentinel must not resolve to the beginning of the packet.
    program.extra.predicate_address = 0;
    SchedulerPredicateResult verdict{};
    ASSERT_TRUE(percounter_calendar_predicate(producer, program.extra, verdict));
    EXPECT_EQ(verdict, SchedulerPredicateResult::MALFORMED);
    program.extra.predicate_address = offsetof(Packet, predicate);
    program.dispatch.args_address = 0;
    EXPECT_FALSE(replay(a));
    EXPECT_EQ(control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_CALLABLE));
}

uint8_t *make_aligned_calendar_image_copy(const CalendarImage &image, std::vector<uint8_t> &storage) {
    constexpr size_t kAlignment = 128;
    const auto header = image.load<CalendarHeader>(0);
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
    CalendarImage image;
    ASSERT_TRUE(build_calendar(inputs, {}, static_cast<uint32_t>(outer.size()), kClusters, &image));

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
    const auto header = image.load<CalendarHeader>(0);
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
    TestKernelArgs payload0{}, payload1{}, payload2{};
    const PercounterKernelFunc count_launch = [](int64_t *arguments) {
        __atomic_fetch_add(&arguments[0], INT64_C(1), __ATOMIC_ACQ_REL);
    };
    const std::array<uint64_t, 3> preds{
        reinterpret_cast<uint64_t>(&pred0), reinterpret_cast<uint64_t>(&pred1), reinterpret_cast<uint64_t>(&pred2)
    };
    const std::array<TestKernelArgs *, 3> payloads{&payload0, &payload1, &payload2};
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
    ASSERT_TRUE(bind_calendar(image, layout, &tables, notify_addrs));

    std::vector<uint8_t> exec_storage;
    const uint8_t *exec_base = make_aligned_calendar_image_copy(image, exec_storage);
    ASSERT_NE(exec_base, nullptr);
    ASSERT_EQ(reinterpret_cast<uintptr_t>(exec_base) % 128U, 0U);
    ASSERT_EQ(reinterpret_cast<uintptr_t>(exec_base) % alignof(CalendarDispatch), 0U);
    const auto &exec_header = *reinterpret_cast<const CalendarHeader *>(exec_base);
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
    ASSERT_TRUE(plan_test_calendar(outer, graphs, &phases));
    std::vector<std::shared_ptr<CalendarPlan>> plans(phases.size());
    std::vector<RangeCalendarInput> inputs;
    for (size_t p = 0; p < phases.size(); ++p) {
        plans[p] = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phases[p].tasks, kClusters, {}, plans[p].get()));
        inputs.push_back({&phases[p], plans[p], false});
    }
    CalendarImage image;
    ASSERT_TRUE(build_calendar(inputs, graphs, static_cast<uint32_t>(outer.size()), kClusters, &image));

    const auto header = image.load<CalendarHeader>(0);
    ASSERT_EQ(image.task_count, 6U);
    ASSERT_EQ(image.completion.tasks.size(), 2u);
    const uint32_t inst0_mix = 2;
    const uint32_t inst1_mix = 4;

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
    ASSERT_TRUE(bind_calendar(image, layout, &tables, notify_addrs));

    std::vector<uint8_t> exec_storage;
    uint8_t *exec_base = make_aligned_calendar_image_copy(image, exec_storage);
    ASSERT_NE(exec_base, nullptr);
    ASSERT_EQ(reinterpret_cast<uintptr_t>(exec_base) % 128U, 0U);
    ASSERT_EQ(reinterpret_cast<uintptr_t>(exec_base) % alignof(CalendarDispatch), 0U);
    auto &exec_header = *reinterpret_cast<CalendarHeader *>(exec_base);
    for (uint32_t w = 0; w < kWorkers; ++w)
        ASSERT_TRUE(assemble_calendar_lane(exec_base, exec_header, w));

    alignas(32) int32_t gate0 = 1;
    alignas(32) int32_t gate1 = 0;
    SchedulerDispatchPredicate pred0 = make_gt_zero_predicate(gate0);
    SchedulerDispatchPredicate pred1 = make_gt_zero_predicate(gate1);
    TestKernelArgs payload0{}, payload0_cons{}, payload1{}, payload1_cons{};
    const PercounterKernelFunc count_launch = [](int64_t *arguments) {
        __atomic_fetch_add(&arguments[0], INT64_C(1), __ATOMIC_ACQ_REL);
    };
    uint32_t cursor = 0;
    const auto write_body = [&](uint32_t rank, uint32_t start, SchedulerDispatchPredicate &predicate,
                                TestKernelArgs &mix, TestKernelArgs &consumer) {
        ASSERT_TRUE(relocate_calendar_completion(
            exec_header, tables.counters.data(), tables.counters.size(), 0, cursor, rank, rank + 1
        ));
        auto writer = test_graph_writer(exec_base, rank, tables.counters.data(), start);
        for (uint32_t i = 0; i < 2; ++i) {
            uint32_t roles = 0;
            const auto resolve = [&](uint32_t, uint32_t &, uint64_t &entry) {
                ++roles;
                entry = reinterpret_cast<uint64_t>(count_launch);
                return true;
            };
            ASSERT_TRUE(writer.write_task(
                i, reinterpret_cast<uint64_t>(&predicate), reinterpret_cast<uint64_t>(i ? &consumer : &mix), 0, 0, {},
                resolve
            ));
            EXPECT_EQ(roles, i ? 1U : 3U);
        }
        ASSERT_TRUE(writer.write_exits());
        const auto &extra = *reinterpret_cast<const CalendarExecutionExtra *>(
            exec_base + writer.graph.auxiliary + writer.task(0).extra
        );
        EXPECT_EQ(extra.task_id, start);
        EXPECT_EQ(extra.shared_predicate, 1u);
        EXPECT_EQ(extra.predicate_address, reinterpret_cast<uint64_t>(&predicate));
    };
    ASSERT_NO_FATAL_FAILURE(write_body(0, inst0_mix, pred0, payload0, payload0_cons));
    ASSERT_NO_FATAL_FAILURE(write_body(1, inst1_mix, pred1, payload1, payload1_cons));
    EXPECT_EQ(cursor, 2u);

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
                const auto binding =
                    percounter_prepare_lane_binding(&tables.control, static_cast<int>(w), previous_lifecycle);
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

    const auto inst0_slot = test_graph_writer(exec_base, 0, tables.counters.data(), inst0_mix).task(0).slot;
    const auto inst1_slot = test_graph_writer(exec_base, 1, tables.counters.data(), inst1_mix).task(0).slot;
    ASSERT_LT(inst0_slot, notify_slots.size());
    ASSERT_LT(inst1_slot, notify_slots.size());
    const uint32_t inst0_expected_final = inst0_slot == inst1_slot ?
                                              tables.counters[inst1_mix].completion_notify_target :
                                              tables.counters[inst0_mix].completion_notify_target;
    EXPECT_EQ(tables.counters[inst0_mix].completion_notify_target, 6U);
    EXPECT_EQ(tables.counters[inst1_mix].completion_notify_target, inst0_slot == inst1_slot ? 12U : 6U);

    // Verify percounter_prepare_lane_context wires binding.generation into cfg.run_generation.
    {
        const uint32_t prev = (AICORE_LIFECYCLE_GENERATION_MASK - 2U) | AICORE_LIFECYCLE_EXIT_BIT;
        const auto binding = percounter_prepare_lane_binding(&tables.control, 0, prev);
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
    EXPECT_EQ(notify_slots[inst1_slot].value, tables.counters[inst1_mix].completion_notify_target);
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
    EXPECT_EQ(notify_slots[inst1_slot].value, tables.counters[inst1_mix].completion_notify_target);
    EXPECT_EQ(tables.counters[inst0_mix].calendar_predicate_decision, (gen_round2 << 2) + 2U);
    EXPECT_EQ(tables.counters[inst1_mix].calendar_predicate_decision, (gen_round2 << 2) + 1U);

    // Round 3 (same-capture snapshot reset at the same generation): restore zeroed counters,
    // flip gates back, and confirm opposite outcomes again on the identical image.
    tables.counters = counters_snapshot;
    cursor = 0;
    ASSERT_TRUE(
        relocate_calendar_completion(exec_header, tables.counters.data(), tables.counters.size(), 1, cursor, 1, 2)
    );
    EXPECT_EQ(cursor, 2u);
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
    EXPECT_EQ(notify_slots[inst1_slot].value, tables.counters[inst1_mix].completion_notify_target);
    EXPECT_EQ(tables.counters[inst0_mix].calendar_predicate_decision, (gen_round2 << 2) + 1U);
    EXPECT_EQ(tables.counters[inst1_mix].calendar_predicate_decision, (gen_round2 << 2) + 2U);
}

TEST_F(CalendarDeferTest, SuccessorHintsPreserveContinuousLaneOrderAcrossSyncAll) {
    struct Program {
        CalendarHeader header;
        CalendarExecutionRow rows[4];
        CalendarDispatch dispatches[3];
        CalendarExecutionExtra extra;
        CalendarWait boundary_wait;
    } program{};
    TestKernelArgs args{};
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
        CalendarHeader header;
        CalendarExecutionRow rows[4];
        CalendarLocalJoin join;
        CalendarDispatch dispatch;
    } program{};
    TestKernelArgs arguments{};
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

TEST_F(CalendarDeferTest, GraphReadyAcquiresOnlyThePublishedPrefixForThisLane) {
    GraphGateStateImage state{4};
    PercounterSsbufRegion ssbuf{};
    auto cfg = state.bind_lane(producer, ssbuf, 0);
    CalendarSyncState boundaries{4};
    auto &ready = state.prepare.cluster_ready[0].state;
    ready = uint64_t{3} << PERCOUNTER_GRAPH_READY_STEP_SHIFT;
    ASSERT_TRUE(percounter_calendar_wait_graph_ready(cfg, 1, boundaries));
    EXPECT_EQ(boundaries.graphs_visible, 3U);
    ready |= PERCOUNTER_GRAPH_READY_FAILED;
    EXPECT_TRUE(percounter_calendar_wait_graph_ready(cfg, 2, boundaries));
    EXPECT_TRUE(percounter_calendar_wait_graph_ready(cfg, 3, boundaries));
    EXPECT_FALSE(percounter_calendar_wait_graph_ready(cfg, 4, boundaries));
    EXPECT_EQ(boundaries.graphs_visible, 3U);
    CalendarSyncState next_run{4};
    ready = PERCOUNTER_GRAPH_READY_FAILED;
    EXPECT_FALSE(percounter_calendar_wait_graph_ready(cfg, 1, next_run));
    EXPECT_EQ(next_run.graphs_visible, 0U);
}

TEST_F(CalendarDeferTest, GraphEntrySyncAllWaitsForLocalClusterSectorAndLateReplica) {
    for (const bool second_graph_replica : {false, true}) {
        GraphGateStateImage state{second_graph_replica ? 2U : 1U};
        struct Program {
            CalendarHeader header;
            alignas(128) CalendarExecutionRow rows[3];
            alignas(128) CalendarDispatchLine replicas[CALENDAR_DISPATCH_REPLICAS];
            CalendarExecutionExtra extra;
        } program{};

        TestKernelArgs first_args{}, second_args{};
        second_args.args[0] = 41;
        const PercounterKernelFunc add_one = [](int64_t *values) {
            values[0] += 1;
        };
        const uint32_t replica = second_graph_replica ? 2U : 0U;
        const int32_t cluster = second_graph_replica ? 0 : 2;
        const uint64_t target_step = second_graph_replica ? 2U : 1U;
        // Graph replicas can lie more than 4 GiB below the packet. Also exercise an absolute launch.
        const uint64_t initial_storage = reinterpret_cast<uint64_t>(&second_args) + (uint64_t{1} << 33);
        if (second_graph_replica) state.control.argument_base_field = reinterpret_cast<uint64_t>(&initial_storage);
        const uint64_t base = second_graph_replica ? initial_storage : 0;
        constexpr uint32_t first_off = offsetof(Program, replicas);
        program.replicas[replica].records[0].kernel_entry = reinterpret_cast<uint64_t>(add_one);
        program.replicas[replica].records[0].args_address = reinterpret_cast<uint64_t>(&first_args) - base;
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
        auto cfg = state.bind_lane(producer, ssbuf, cluster, replica);
        cfg.argument_base = percounter_launch_argument_base(state.control);
        ASSERT_EQ(cfg.argument_base, base);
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
        program.replicas[replica].records[1].args_address = reinterpret_cast<uint64_t>(&second_args) - base;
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
            CalendarHeader header;
            CalendarExecutionRow rows[2];
            CalendarDispatch dispatch;
            CalendarExecutionExtra extra;
        } program{};

        TestKernelArgs args{};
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
        CalendarHeader header;
        CalendarExecutionRow rows[8];
        CalendarDispatch dispatch;
        CalendarWait wait;
        CalendarExecutionExtra extra;
    } program{};
    const PercounterKernelFunc kernel = [](int64_t *) {};
    TestKernelArgs arguments{};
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
        CalendarHeader header;
        CalendarExecutionRow rows[65];
        CalendarDispatch dispatch;
        CalendarExecutionExtra extra;
    } program{};
    TestKernelArgs arguments{};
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
        CalendarHeader header;
        CalendarExecutionRow rows[2];
        CalendarDispatch dispatch;
        CalendarExecutionExtra extra;
    } program{};
    TestKernelArgs arguments{};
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
        CalendarHeader header;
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
    TestKernelArgs arguments{};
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
        CalendarHeader header;
        CalendarExecutionRow row;
        CalendarDispatch dispatch;
        CalendarWait wait;
        CalendarExecutionExtra extra;
    } program{};
    program.row = {0, 0, 0, 1, 1, CALENDAR_EXEC_PACED_WAIT};
    TestKernelArgs arguments{};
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
        CalendarHeader header;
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
    TestKernelArgs arguments{};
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
        CalendarHeader header;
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
    TestKernelArgs arguments{};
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
