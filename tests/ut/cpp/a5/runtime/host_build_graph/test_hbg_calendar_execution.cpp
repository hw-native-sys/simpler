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
#include "backend/sdma/sdma_submission_guard.h"
#include "calendar_cache.h"
#include "calendar_plan.h"
#include "host/calendar_image.h"
#include "host/graph_template.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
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
    changed.tasks[1].phase_anchor = true;
    EXPECT_NE(signature, make_graph_calendar_signature(changed, 4));
    changed = body;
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

TEST(GraphCalendarCache, BoundsOuterSignaturesWithMonotonicIdsAndEvictsPlacements) {
    CalendarCache cache;
    cache.outer_signatures.set_max_entries(4);
    std::vector<uint64_t> ids;
    for (uint64_t i = 0; i < 4; ++i) {
        const uint64_t id = cache.intern_outer_signature({i});
        ids.push_back(id);
        cache.ordinary_phase_placements.insert_or_assign(id, {static_cast<uint32_t>(i)});
    }
    EXPECT_EQ(ids, (std::vector<uint64_t>{0, 1, 2, 3}));
    // Touch key {0} so key {1} becomes the least recently used entry.
    EXPECT_EQ(cache.intern_outer_signature({0}), 0U);
    const uint64_t fifth = cache.intern_outer_signature({4});
    EXPECT_EQ(fifth, 4U);
    EXPECT_EQ(cache.outer_signatures.size(), 4U);
    EXPECT_EQ(cache.outer_signatures.count({0}), 1U);
    EXPECT_EQ(cache.outer_signatures.count({1}), 0U);
    EXPECT_EQ(cache.ordinary_phase_placements.count(1), 0U);
    EXPECT_EQ(cache.ordinary_phase_placements.count(0), 1U);
    // Re-interning an evicted signature allocates a fresh ID rather than reusing an older one.
    const uint64_t reinterned = cache.intern_outer_signature({1});
    EXPECT_EQ(reinterned, 5U);
    EXPECT_EQ(cache.outer_signatures.size(), 4U);
    for (uint64_t i = 6; i < 500; ++i) {
        const uint64_t id = cache.intern_outer_signature({i});
        EXPECT_EQ(id, i);
    }
    EXPECT_EQ(cache.outer_signatures.size(), 4U);
    EXPECT_LE(cache.ordinary_phase_placements.size(), CalendarCache::DEFAULT_MAX_ORDINARY_PLACEMENTS);
}

TEST(GraphCalendarCache, PartitionedPlanCacheIsolatesGraphBucketsFromOuterChurn) {
    CalendarCache cache;
    const auto plan = std::make_shared<const CalendarPlan>();
    const CalendarKey bucket_key = make_bucket_graph_calendar_key(7, 99, {4, 1});
    const CalendarKey graph_args_key{static_cast<uint64_t>(CalendarKeyKind::GRAPH_ARGS), 1, 2};
    ASSERT_TRUE(cache.plans.try_emplace(bucket_key, SampledCalendar{plan, {}}).second);
    ASSERT_TRUE(cache.plans.try_emplace(graph_args_key, SampledCalendar{plan, {}}).second);

    const CalendarKey pinned_outer{static_cast<uint64_t>(CalendarKeyKind::OUTER), 0};
    ASSERT_TRUE(cache.plans.try_emplace(pinned_outer, SampledCalendar{plan, {}}).second);
    for (uint64_t i = 1; i <= CalendarPlanCache::DEFAULT_MAX_OUTER * 4; ++i) {
        ASSERT_NE(cache.plans.find_and_touch(pinned_outer), nullptr);
        const CalendarKey outer_key{static_cast<uint64_t>(CalendarKeyKind::OUTER), i};
        ASSERT_TRUE(cache.plans.try_emplace(outer_key, SampledCalendar{plan, {}}).second);
    }
    EXPECT_EQ(cache.plans.size(CalendarKeyKind::OUTER), CalendarPlanCache::DEFAULT_MAX_OUTER);
    EXPECT_EQ(cache.plans.count(pinned_outer), 1U);
    EXPECT_EQ(cache.plans.count(bucket_key), 1U);
    EXPECT_EQ(cache.plans.count(graph_args_key), 1U);
    EXPECT_EQ(cache.plans.size(CalendarKeyKind::GRAPH_BUCKET), 1U);
    EXPECT_EQ(cache.plans.size(CalendarKeyKind::GRAPH_ARGS), 1U);
}

TEST(GraphCalendarCache, BoundsCohortSamplesAndCollectivePlacementsUnderChurn) {
    CalendarCache cache;
    for (uint64_t i = 0; i < 300; ++i) {
        const CalendarKey key{static_cast<uint64_t>(CalendarKeyKind::OUTER), i};
        cache.cohort_samples.get_or_emplace(key).add(1, 1, {{10, 0}});
        cache.ordinary_phase_placements.insert_or_assign(i, {1});
        cache.collective_phase_placements.insert_or_assign({i, 1}, {1});
    }
    EXPECT_EQ(cache.cohort_samples.size(CalendarKeyKind::OUTER), CalendarCohortSampleCache::DEFAULT_MAX_OUTER);
    EXPECT_EQ(cache.ordinary_phase_placements.size(), CalendarCache::DEFAULT_MAX_ORDINARY_PLACEMENTS);
    EXPECT_EQ(cache.collective_phase_placements.size(), CalendarCache::DEFAULT_MAX_COLLECTIVE_PLACEMENTS);
}

TEST(GraphCalendarCache, ReadOnlySignatureLookupPreservesHotSignatureAndEvictionCleansOuterPlans) {
    CalendarCache cache;
    const auto plan = std::make_shared<const CalendarPlan>();
    const CalendarKey hot_sig{100, 200};
    const uint64_t hot_id = cache.intern_outer_signature(hot_sig);
    const CalendarKey hot_plan_key{static_cast<uint64_t>(CalendarKeyKind::OUTER), hot_id, 1};
    ASSERT_TRUE(cache.plans.try_emplace(hot_plan_key, SampledCalendar{plan, {}}).second);
    cache.ordinary_phase_placements.insert_or_assign(hot_id, {0});
    cache.collective_phase_placements.insert_or_assign({hot_id, 7}, {0});

    // 256 one-shot read-only lookups (standalone prepare) must never evict hot_sig.
    for (uint64_t i = 0; i < CalendarCache::DEFAULT_MAX_OUTER_SIGNATURES * 2; ++i) {
        EXPECT_FALSE(cache.find_outer_signature({9000 + i}).has_value());
    }
    EXPECT_EQ(cache.outer_signatures.size(), 1U);
    const auto found = cache.find_outer_signature(hot_sig);
    ASSERT_TRUE(found.has_value());
    EXPECT_EQ(*found, hot_id);
    EXPECT_EQ(cache.plans.count(hot_plan_key), 1U);

    // Feedback-enabled interning that evicts hot_sig must also reclaim its OUTER
    // plan, ordinary placement, and collective placement so no orphaned plan remains.
    for (uint64_t i = 0; i < CalendarCache::DEFAULT_MAX_OUTER_SIGNATURES; ++i) {
        (void)cache.intern_outer_signature({5000 + i});
    }
    EXPECT_EQ(cache.outer_signatures.count(hot_sig), 0U);
    EXPECT_EQ(cache.plans.count(hot_plan_key), 0U);
    EXPECT_EQ(cache.ordinary_phase_placements.count(hot_id), 0U);
    EXPECT_EQ(cache.collective_phase_placements.count({hot_id, 7}), 0U);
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

TEST(CalendarLaunchStaging, PreparesGraphReadyStateBeforeStartWhenControlAndClusterFit) {
    struct Image {
        PercounterControl control;
        alignas(128) PercounterGraphPrepare prepare;
        alignas(64) CalendarRangeHeader calendar;
    } image{};
    image.control.graph_invocation_count = 2;
    image.control.graph_prepare_offset = offsetof(Image, prepare);
    image.control.calendar_offset = offsetof(Image, calendar);
    image.control.image_bytes = sizeof(image);
    image.control.cluster_count = 4;
    image.control.aiv_per_cluster = PLATFORM_AIV_CORES_PER_BLOCKDIM;
    image.control.task_count = 1;
    image.control.table_task_count = 1;
    image.calendar.barrier_count = 3;
    image.calendar.barrier_kinds_offset = sizeof(CalendarRangeHeader);

    PercounterLaneBinding binding{};
    binding.image_bytes = sizeof(image);
    binding.calendar_offset = offsetof(Image, calendar);
    percounter_warm_calendar_metadata(&image.control, 0, binding);
    EXPECT_TRUE(binding.calendar_valid);
    EXPECT_EQ(binding.barrier_count, 3U);

    PercounterLaneBinding bad_binding{};
    bad_binding.image_bytes = sizeof(PercounterControl) + sizeof(CalendarRangeHeader) - 1U;
    bad_binding.calendar_offset = sizeof(PercounterControl);
    percounter_warm_calendar_metadata(&image.control, 0, bad_binding);
    EXPECT_FALSE(bad_binding.calendar_valid);

    bad_binding = {};
    bad_binding.image_bytes = sizeof(image);
    bad_binding.calendar_offset = offsetof(Image, calendar) + 4U;
    percounter_warm_calendar_metadata(&image.control, 0, bad_binding);
    EXPECT_FALSE(bad_binding.calendar_valid);

    bad_binding = {};
    bad_binding.image_bytes = sizeof(image);
    bad_binding.calendar_offset = sizeof(PercounterControl) - 8U;
    percounter_warm_calendar_metadata(&image.control, 0, bad_binding);
    EXPECT_FALSE(bad_binding.calendar_valid);

    bad_binding = {};
    bad_binding.image_bytes = sizeof(image);
    bad_binding.calendar_offset = offsetof(Image, calendar);
    percounter_warm_calendar_metadata(&image.control, -1, bad_binding);
    EXPECT_FALSE(bad_binding.calendar_valid);

    registers.fill(0);
    startup_ssbuf.fill(0);
    PercounterLaneBinding valid_binding = percounter_prepare_lane_binding(&image.control, 0, 4);
    valid_binding.image_bytes = sizeof(image);
    valid_binding.calendar_offset = offsetof(Image, calendar);
    percounter_warm_calendar_metadata(&image.control, 0, valid_binding);
    EXPECT_TRUE(valid_binding.calendar_valid);

    LaneConfig cfg{};
    percounter_prepare_lane_context(
        cfg, &image.control, 0, valid_binding, SchedulerClusterCoordinate{2, 0}, 4, PLATFORM_AIV_CORES_PER_BLOCKDIM
    );
    EXPECT_EQ(cfg.graph_ready_state, &image.prepare.cluster_ready[2].state);

    LaneConfig zero_graph_cfg{};
    image.control.graph_invocation_count = 0;
    percounter_prepare_lane_context(
        zero_graph_cfg, &image.control, 0, valid_binding, SchedulerClusterCoordinate{2, 0}, 4,
        PLATFORM_AIV_CORES_PER_BLOCKDIM
    );
    EXPECT_EQ(zero_graph_cfg.graph_ready_state, nullptr);

    LaneConfig misaligned_cfg{};
    image.control.graph_invocation_count = 2;
    image.control.graph_prepare_offset = offsetof(Image, prepare) + 8;
    percounter_prepare_lane_context(
        misaligned_cfg, &image.control, 0, valid_binding, SchedulerClusterCoordinate{2, 0}, 4,
        PLATFORM_AIV_CORES_PER_BLOCKDIM
    );
    EXPECT_EQ(misaligned_cfg.graph_ready_state, nullptr);

    LaneConfig oob_cluster_cfg{};
    image.control.graph_prepare_offset = offsetof(Image, prepare);
    percounter_prepare_lane_context(
        oob_cluster_cfg, &image.control, 0, valid_binding,
        SchedulerClusterCoordinate{static_cast<int32_t>(SCHEDULER_CLUSTER_CAPACITY), 0}, 4,
        PLATFORM_AIV_CORES_PER_BLOCKDIM
    );
    EXPECT_EQ(oob_cluster_cfg.graph_ready_state, nullptr);

    LaneConfig truncated_cfg{};
    valid_binding.image_bytes = offsetof(Image, prepare) + sizeof(PercounterGraphPrepare) - 1U;
    percounter_prepare_lane_context(
        truncated_cfg, &image.control, 0, valid_binding, SchedulerClusterCoordinate{2, 0}, 4,
        PLATFORM_AIV_CORES_PER_BLOCKDIM
    );
    EXPECT_EQ(truncated_cfg.graph_ready_state, nullptr);
}

TEST(CalendarLaunchStaging, EstimatesDieLocalDispatchReplicaAcrossFullAndPartialTopologies) {
    constexpr uint32_t lanes_per_die = PLATFORM_AICORE_PER_DIE * PLATFORM_CORES_PER_BLOCKDIM;
    const auto aiv_phys = [&](uint32_t die, uint32_t local_cluster, uint32_t sub = 0) {
        return die * lanes_per_die + PLATFORM_AICORE_PER_DIE + local_cluster * PLATFORM_AIV_CORES_PER_BLOCKDIM + sub;
    };

    uint32_t replica = UINT32_MAX;
    // 32-cluster (16 per die): matching die logical clusters follow per-die half-split even with fused-off physical
    // gaps.
    ASSERT_TRUE(percounter_estimate_dispatch_replica(0, 0U, 32U, replica));
    EXPECT_EQ(replica, 0U);
    ASSERT_TRUE(percounter_estimate_dispatch_replica(7, 7U, 32U, replica));
    EXPECT_EQ(replica, 0U);
    ASSERT_TRUE(percounter_estimate_dispatch_replica(7, 9U, 32U, replica));
    EXPECT_EQ(replica, 0U);
    ASSERT_TRUE(percounter_estimate_dispatch_replica(7, aiv_phys(0, 9, 1), 32U, replica));
    EXPECT_EQ(replica, 0U);
    ASSERT_TRUE(percounter_estimate_dispatch_replica(8, 10U, 32U, replica));
    EXPECT_EQ(replica, 1U);
    ASSERT_TRUE(percounter_estimate_dispatch_replica(8, aiv_phys(0, 10, 0), 32U, replica));
    EXPECT_EQ(replica, 1U);
    ASSERT_TRUE(percounter_estimate_dispatch_replica(15, 17U, 32U, replica));
    EXPECT_EQ(replica, 1U);

    ASSERT_TRUE(percounter_estimate_dispatch_replica(23, lanes_per_die + 9U, 32U, replica));
    EXPECT_EQ(replica, 2U);
    ASSERT_TRUE(percounter_estimate_dispatch_replica(23, aiv_phys(1, 9, 1), 32U, replica));
    EXPECT_EQ(replica, 2U);
    ASSERT_TRUE(percounter_estimate_dispatch_replica(24, lanes_per_die + 10U, 32U, replica));
    EXPECT_EQ(replica, 3U);
    ASSERT_TRUE(percounter_estimate_dispatch_replica(31, aiv_phys(1, 17, 0), 32U, replica));
    EXPECT_EQ(replica, 3U);

    // Asymmetric cluster_index crossing dies falls back to the physical per-die half-split.
    ASSERT_TRUE(percounter_estimate_dispatch_replica(16, 7U, 32U, replica));
    EXPECT_EQ(replica, 0U);
    ASSERT_TRUE(percounter_estimate_dispatch_replica(16, 8U, 32U, replica));
    EXPECT_EQ(replica, 1U);
    ASSERT_TRUE(percounter_estimate_dispatch_replica(15, lanes_per_die + 8U, 32U, replica));
    EXPECT_EQ(replica, 3U);

    // Full 36-cluster chip (18 per die, split at 9).
    ASSERT_TRUE(percounter_estimate_dispatch_replica(8, 8U, 36U, replica));
    EXPECT_EQ(replica, 0U);
    ASSERT_TRUE(percounter_estimate_dispatch_replica(9, 9U, 36U, replica));
    EXPECT_EQ(replica, 1U);
    ASSERT_TRUE(percounter_estimate_dispatch_replica(26, aiv_phys(1, 8, 1), 36U, replica));
    EXPECT_EQ(replica, 2U);
    ASSERT_TRUE(percounter_estimate_dispatch_replica(27, aiv_phys(1, 9, 0), 36U, replica));
    EXPECT_EQ(replica, 3U);

    // Single-cluster and partial 2-cluster topologies use per-die physical half-split.
    ASSERT_TRUE(percounter_estimate_dispatch_replica(0, 0U, 1U, replica));
    EXPECT_EQ(replica, 0U);
    ASSERT_TRUE(percounter_estimate_dispatch_replica(0, aiv_phys(0, 0, 1), 1U, replica));
    EXPECT_EQ(replica, 0U);
    ASSERT_TRUE(percounter_estimate_dispatch_replica(0, 0U, 2U, replica));
    EXPECT_EQ(replica, 0U);
    ASSERT_TRUE(percounter_estimate_dispatch_replica(0, 2U, 2U, replica));
    EXPECT_EQ(replica, 1U);

    // Reject out-of-range physical core IDs, invalid cluster_index, and zero cluster count.
    EXPECT_FALSE(percounter_estimate_dispatch_replica(0, PLATFORM_NUM_DIES * lanes_per_die, 32U, replica));
    EXPECT_FALSE(percounter_estimate_dispatch_replica(-1, 0U, 32U, replica));
    EXPECT_FALSE(percounter_estimate_dispatch_replica(32, 0U, 32U, replica));
    EXPECT_FALSE(percounter_estimate_dispatch_replica(0, 0U, 0U, replica));
}

TEST(CalendarLaunchStaging, ClassifiesZeroGraphFullAndFirstRowWarming) {
    constexpr uint32_t clusters = 2;
    constexpr uint32_t workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    constexpr uint32_t kMaxRows = CALENDAR_WINDOW_SIZE + 2;
    constexpr uint32_t kLanesPerDie = PLATFORM_AICORE_PER_DIE * PLATFORM_CORES_PER_BLOCKDIM;
    struct Calendar {
        CalendarRangeHeader header;
        CalendarLane lanes[workers];
        CalendarExecutionRow rows[kMaxRows];
        CalendarDispatch dispatches[CALENDAR_DISPATCH_REPLICAS][kMaxRows];
    };
    struct Image {
        PercounterControl control;
        Calendar calendar;
    } image{};
    image.control.cluster_count = clusters;
    image.control.aiv_per_cluster = PLATFORM_AIV_CORES_PER_BLOCKDIM;
    image.control.calendar_offset = offsetof(Image, calendar);
    image.control.image_bytes = sizeof(image);
    image.control.task_count = 1;
    image.control.table_task_count = 1;

    auto &cal = image.calendar;
    cal.header.worker_count = workers;
    cal.header.lanes_offset = offsetof(Calendar, lanes);
    cal.header.source_bytes = sizeof(Calendar);
    cal.header.execution_bytes = sizeof(Calendar);
    cal.lanes[0].rows_offset = offsetof(Calendar, rows);
    cal.lanes[0].row_count = 2;
    cal.lanes[0].business_end = 2;
    cal.lanes[0].flags = CALENDAR_LANE_PLAIN_CALLS;
    cal.lanes[0].dispatch_replica_stride = sizeof(CalendarDispatch) * kMaxRows;
    for (uint32_t i = 0; i < kMaxRows; ++i) {
        const uint32_t rem = i == 0 ? 1U : 0U;
        cal.rows[i] = {
            static_cast<uint32_t>(offsetof(Calendar, dispatches) + i * sizeof(CalendarDispatch)),
            rem << CALENDAR_WINDOW_SHIFT,
            0,
            1,
            0,
            CALENDAR_EXEC_WINDOW
        };
    }

    PercounterLaneBinding binding{};
    binding.image_bytes = sizeof(image);
    binding.calendar_offset = offsetof(Image, calendar);
    binding.valid_task_count = true;
    percounter_warm_calendar_metadata(&image.control, 0, binding);
    ASSERT_TRUE(binding.calendar_valid);

    LaneConfig cfg{};
    cfg.control = &image.control;
    cfg.cluster_index = 0;
    cfg.cluster_lane = 0;
    cfg.cluster_count = clusters;
    cfg.aiv_per_cluster = PLATFORM_AIV_CORES_PER_BLOCKDIM;

    // 0-Graph single-window lanes stage as Full across all four die-local replicas with or without barriers.
    const std::array<std::pair<uint32_t, uint32_t>, 4> core_replicas{
        std::pair<uint32_t, uint32_t>{0U, 0U},
        std::pair<uint32_t, uint32_t>{1U, 1U},
        std::pair<uint32_t, uint32_t>{kLanesPerDie, 2U},
        std::pair<uint32_t, uint32_t>{kLanesPerDie + 1U, 3U},
    };
    for (const uint32_t barriers : {0U, 4U}) {
        binding.barrier_count = barriers;
        for (const auto [phys_core, expected_rep] : core_replicas) {
            const auto plan = percounter_plan_launch_window(cfg, binding, 0, phys_core);
            EXPECT_EQ(plan.stage, CalendarLaunchStage::Full);
            EXPECT_EQ(plan.count, 2U);
            EXPECT_EQ(plan.replica, expected_rep);
            EXPECT_EQ(plan.rows, cal.rows);
            EXPECT_FALSE(plan.warm_first_row);
            EXPECT_FALSE(plan.preload_single_callable);
            EXPECT_EQ(plan.prefetch_arguments, expected_rep != 0U);
        }
    }
    binding.barrier_count = 0;

    // Fallback to warm_first_row when progress_notify != 0, window length < total, row_count > window size, or
    // non-window row exists.
    cal.header.progress_notify = 1;
    auto notify_plan = percounter_plan_launch_window(cfg, binding, 0, 1U);
    EXPECT_EQ(notify_plan.stage, CalendarLaunchStage::None);
    EXPECT_TRUE(notify_plan.warm_first_row);
    EXPECT_EQ(notify_plan.replica, 1U);
    EXPECT_TRUE(notify_plan.prefetch_arguments);
    cal.header.progress_notify = 0;

    cal.rows[0].mix_delta = 0;
    auto split_window_plan = percounter_plan_launch_window(cfg, binding, 0, 1U);
    EXPECT_EQ(split_window_plan.stage, CalendarLaunchStage::None);
    EXPECT_TRUE(split_window_plan.warm_first_row);
    EXPECT_EQ(split_window_plan.replica, 1U);
    EXPECT_TRUE(split_window_plan.prefetch_arguments);
    cal.rows[0].mix_delta = 1U << CALENDAR_WINDOW_SHIFT;

    const uint32_t saved_row0_tag = cal.rows[0].dispatch_and_barriers;
    cal.rows[0].dispatch_and_barriers = 0;
    auto zero_offset_plan = percounter_plan_launch_window(cfg, binding, 0, 0U);
    EXPECT_EQ(zero_offset_plan.stage, CalendarLaunchStage::None);
    EXPECT_FALSE(zero_offset_plan.warm_first_row);
    cal.rows[0].dispatch_and_barriers = saved_row0_tag;

    cal.lanes[0].row_count = 3;
    cal.lanes[0].business_end = 2;
    auto tail_plan = percounter_plan_launch_window(cfg, binding, 0, 0U);
    EXPECT_EQ(tail_plan.stage, CalendarLaunchStage::None);
    EXPECT_TRUE(tail_plan.warm_first_row);
    EXPECT_FALSE(tail_plan.prefetch_arguments);

    cal.lanes[0].business_end = 3;
    cal.rows[2].flags = 0;
    cal.rows[2].wait_count = 1;
    auto mixed_plan = percounter_plan_launch_window(cfg, binding, 0, 0U);
    EXPECT_EQ(mixed_plan.stage, CalendarLaunchStage::None);
    EXPECT_TRUE(mixed_plan.warm_first_row);
    EXPECT_FALSE(mixed_plan.prefetch_arguments);
    cal.rows[2].flags = CALENDAR_EXEC_WINDOW;
    cal.rows[2].wait_count = 0;

    cal.lanes[0].row_count = kMaxRows;
    cal.lanes[0].business_end = kMaxRows;
    auto long_plan = percounter_plan_launch_window(cfg, binding, 0, kLanesPerDie);
    EXPECT_EQ(long_plan.stage, CalendarLaunchStage::None);
    EXPECT_TRUE(long_plan.warm_first_row);
    EXPECT_EQ(long_plan.replica, 2U);
    EXPECT_TRUE(long_plan.prefetch_arguments);

    // Non-window call row warms row 0, while SyncAll, control, and predicate rows never warm.
    cal.rows[0].flags = 0;
    cal.rows[0].wait_count = 1;
    auto warm_plan = percounter_plan_launch_window(cfg, binding, 0, 0U);
    EXPECT_EQ(warm_plan.stage, CalendarLaunchStage::None);
    EXPECT_TRUE(warm_plan.warm_first_row);
    EXPECT_FALSE(warm_plan.prefetch_arguments);

    cal.rows[0].flags = CALENDAR_EXEC_SYNC_ALL;
    EXPECT_FALSE(percounter_plan_launch_window(cfg, binding, 0, 0U).warm_first_row);
    cal.rows[0].flags = CALENDAR_EXEC_CONTROL;
    EXPECT_FALSE(percounter_plan_launch_window(cfg, binding, 0, 0U).warm_first_row);
    cal.rows[0].flags = CALENDAR_EXEC_PREDICATE;
    EXPECT_FALSE(percounter_plan_launch_window(cfg, binding, 0, 0U).warm_first_row);
    cal.rows[0].flags = CALENDAR_EXEC_WINDOW;
    cal.rows[0].wait_count = 0;
    cal.lanes[0].row_count = 2;
    cal.lanes[0].business_end = 2;

    // Reject out-of-bounds stride displacement, out-of-bounds dispatch offset, misaligned dispatch, and invalid gates.
    cal.lanes[0].dispatch_replica_stride = UINT32_MAX;
    auto overflow_plan = percounter_plan_launch_window(cfg, binding, 0, 1U);
    EXPECT_EQ(overflow_plan.stage, CalendarLaunchStage::None);
    EXPECT_FALSE(overflow_plan.warm_first_row);
    EXPECT_EQ(percounter_plan_launch_window(cfg, binding, 0, kLanesPerDie).stage, CalendarLaunchStage::None);

    cal.lanes[0].dispatch_replica_stride = sizeof(CalendarDispatch) * kMaxRows;
    cal.header.source_bytes = offsetof(Calendar, dispatches[0][0]) + sizeof(CalendarDispatch) - 1U;
    auto oob_plan = percounter_plan_launch_window(cfg, binding, 0, 0U);
    EXPECT_EQ(oob_plan.stage, CalendarLaunchStage::None);
    EXPECT_FALSE(oob_plan.warm_first_row);
    cal.header.source_bytes = sizeof(Calendar);

    cal.lanes[0].dispatch_replica_stride = sizeof(CalendarDispatch) * kMaxRows + 8U;
    auto misalign_plan = percounter_plan_launch_window(cfg, binding, 0, 1U);
    EXPECT_EQ(misalign_plan.stage, CalendarLaunchStage::None);
    EXPECT_FALSE(misalign_plan.warm_first_row);
    cal.lanes[0].dispatch_replica_stride = sizeof(CalendarDispatch) * kMaxRows;

    cal.lanes[0].diagnostics_offset = offsetof(Calendar, rows);
    EXPECT_EQ(percounter_plan_launch_window(cfg, binding, 0, 0U).stage, CalendarLaunchStage::None);
    cal.lanes[0].diagnostics_offset = 0;

    cal.header.boundary_count = 1;
    EXPECT_EQ(percounter_plan_launch_window(cfg, binding, 0, 0U).stage, CalendarLaunchStage::None);
    cal.header.boundary_count = 0;

    cal.header.patch_offset = 1;
    EXPECT_EQ(percounter_plan_launch_window(cfg, binding, 0, 0U).stage, CalendarLaunchStage::None);
    cal.header.patch_offset = 0;

    cal.header.has_deferred_tasks = 1;
    EXPECT_EQ(percounter_plan_launch_window(cfg, binding, 0, 0U).stage, CalendarLaunchStage::None);
    cal.header.has_deferred_tasks = 0;

    binding.profiling_level = 2;
    EXPECT_EQ(percounter_plan_launch_window(cfg, binding, 0, 0U).stage, CalendarLaunchStage::None);
    binding.profiling_level = 0;

    binding.calendar_valid = false;
    EXPECT_EQ(percounter_plan_launch_window(cfg, binding, 0, 0U).stage, CalendarLaunchStage::None);
}

TEST(CalendarLaunchStaging, ClassifiesMultiGraphPhaseZeroWarmingWithoutReadingExecutionRows) {
    constexpr uint32_t clusters = 2;
    constexpr uint32_t workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    constexpr uint32_t kLanesPerDie = PLATFORM_AICORE_PER_DIE * PLATFORM_CORES_PER_BLOCKDIM;
    struct Calendar {
        CalendarRangeHeader header;
        CalendarLane lanes[workers];
        CalendarLaneBootstrap boot_lanes[workers];
        CalendarExecutionRow boot_rows[3];
        CalendarDispatch dispatches[CALENDAR_DISPATCH_REPLICAS][2];
        CalendarExecutionRow exec_rows[4];
    };
    struct Image {
        PercounterControl control;
        Calendar calendar;
    } image{};
    image.control.cluster_count = clusters;
    image.control.aiv_per_cluster = PLATFORM_AIV_CORES_PER_BLOCKDIM;
    image.control.graph_invocation_count = 2;
    image.control.calendar_offset = offsetof(Image, calendar);
    image.control.image_bytes = sizeof(image);
    image.control.task_count = 4;
    image.control.table_task_count = 2;

    auto &cal = image.calendar;
    cal.header.worker_count = workers;
    cal.header.lanes_offset = offsetof(Calendar, lanes);
    cal.header.boundary_count = 1;
    cal.header.bootstrap_lane_cut = 2;
    cal.header.initial_graph_invocation = 0;
    cal.header.source_bytes = offsetof(Calendar, exec_rows);
    cal.header.execution_bytes = sizeof(Calendar);
    cal.lanes[0].rows_offset = offsetof(Calendar, exec_rows);
    cal.lanes[0].row_count = 4;
    cal.lanes[0].business_end = 4;
    cal.lanes[0].flags = CALENDAR_LANE_PLAIN_CALLS;
    cal.lanes[0].dispatch_replica_stride = sizeof(CalendarDispatch) * 2;
    cal.boot_lanes[0].rows_offset = offsetof(Calendar, boot_rows);
    cal.boot_lanes[0].row_count = 3;
    // Leave exec_rows zeroed to ensure pre-START planning never reads >= source_bytes.
    cal.boot_rows[0] = {
        static_cast<uint32_t>(offsetof(Calendar, dispatches[0][0])),
        1U << CALENDAR_WINDOW_SHIFT,
        0,
        1,
        0,
        CALENDAR_EXEC_WINDOW
    };
    cal.boot_rows[1] = {static_cast<uint32_t>(offsetof(Calendar, dispatches[0][1])), 0, 0, 1, 0, CALENDAR_EXEC_WINDOW};
    cal.boot_rows[2] = {0, 1, 0, 0, 0, CALENDAR_EXEC_SYNC_ALL | CALENDAR_EXEC_SYNC_GRAPH_ENTRY};

    PercounterLaneBinding binding{};
    binding.image_bytes = sizeof(image);
    binding.calendar_offset = offsetof(Image, calendar);
    binding.valid_task_count = true;
    percounter_warm_calendar_metadata(&image.control, 0, binding);
    ASSERT_TRUE(binding.calendar_valid);

    LaneConfig cfg{};
    cfg.control = &image.control;
    cfg.cluster_index = 1;
    cfg.cluster_lane = 0;
    cfg.cluster_count = clusters;
    cfg.aiv_per_cluster = PLATFORM_AIV_CORES_PER_BLOCKDIM;

    // Ordinary Multi-Graph Phase 0 (initial_graph_invocation == 0) warms row 0 via boot_lanes.
    for (const uint32_t barriers : {0U, 3U}) {
        binding.barrier_count = barriers;
        const auto plan = percounter_plan_launch_window(cfg, binding, 0, kLanesPerDie);
        EXPECT_EQ(plan.stage, CalendarLaunchStage::None);
        EXPECT_TRUE(plan.warm_first_row);
        EXPECT_FALSE(plan.preload_single_callable);
        EXPECT_EQ(plan.rows, cal.boot_rows);
        EXPECT_EQ(plan.replica, 2U);
        EXPECT_TRUE(plan.prefetch_arguments);

        const auto rep0_plan = percounter_plan_launch_window(cfg, binding, 0, 0U);
        EXPECT_EQ(rep0_plan.stage, CalendarLaunchStage::None);
        EXPECT_TRUE(rep0_plan.warm_first_row);
        EXPECT_FALSE(rep0_plan.preload_single_callable);
        EXPECT_EQ(rep0_plan.replica, 0U);
        EXPECT_FALSE(rep0_plan.prefetch_arguments);
    }
    binding.barrier_count = 0;

    // Initial Graph invocation requests single-callable preload without reading dispatches or prefetching arguments.
    cal.header.initial_graph_invocation = 1;
    const auto graph_first_plan = percounter_plan_launch_window(cfg, binding, 0, 0U);
    EXPECT_EQ(graph_first_plan.stage, CalendarLaunchStage::None);
    EXPECT_FALSE(graph_first_plan.warm_first_row);
    EXPECT_TRUE(graph_first_plan.preload_single_callable);
    EXPECT_FALSE(graph_first_plan.prefetch_arguments);
    EXPECT_EQ(graph_first_plan.rows, cal.boot_rows);
    cal.header.initial_graph_invocation = 0;

    // SyncAll boot_rows[0] disables ordinary first-row warming.
    cal.boot_rows[0] = {0, 1, 0, 0, 0, CALENDAR_EXEC_SYNC_ALL | CALENDAR_EXEC_SYNC_GRAPH_ENTRY};
    const auto idle_plan = percounter_plan_launch_window(cfg, binding, 0, kLanesPerDie);
    EXPECT_EQ(idle_plan.stage, CalendarLaunchStage::None);
    EXPECT_FALSE(idle_plan.warm_first_row);
    EXPECT_FALSE(idle_plan.preload_single_callable);

    // Reject missing bootstrap cut, zero or overflowing boot_rows, and bootstrap diagnostics.
    cal.boot_rows[0] = {
        static_cast<uint32_t>(offsetof(Calendar, dispatches[0][0])),
        1U << CALENDAR_WINDOW_SHIFT,
        0,
        1,
        0,
        CALENDAR_EXEC_WINDOW
    };
    cal.header.bootstrap_lane_cut = 0;
    EXPECT_FALSE(percounter_plan_launch_window(cfg, binding, 0, 0U).warm_first_row);
    cal.header.bootstrap_lane_cut = 2;

    cal.boot_lanes[0].row_count = 0;
    EXPECT_FALSE(percounter_plan_launch_window(cfg, binding, 0, 0U).warm_first_row);
    cal.boot_lanes[0].row_count = cal.lanes[0].row_count + 1U;
    EXPECT_FALSE(percounter_plan_launch_window(cfg, binding, 0, 0U).warm_first_row);

    const uint32_t overflow_rows = static_cast<uint32_t>(
        (cal.header.source_bytes - cal.boot_lanes[0].rows_offset) / sizeof(CalendarExecutionRow) + 1U
    );
    cal.lanes[0].row_count = overflow_rows;
    cal.lanes[0].business_end = overflow_rows;
    cal.boot_lanes[0].row_count = overflow_rows;
    EXPECT_FALSE(percounter_plan_launch_window(cfg, binding, 0, 0U).warm_first_row);
    cal.lanes[0].row_count = 4;
    cal.lanes[0].business_end = 4;
    cal.boot_lanes[0].row_count = 3;

    cal.boot_lanes[0].diagnostics_offset = 64U;
    EXPECT_FALSE(percounter_plan_launch_window(cfg, binding, 0, 0U).warm_first_row);
    cal.boot_lanes[0].diagnostics_offset = 0;

    cal.boot_rows[0].dispatch_and_barriers = 0;
    EXPECT_FALSE(percounter_plan_launch_window(cfg, binding, 0, 0U).warm_first_row);
    EXPECT_FALSE(percounter_plan_launch_window(cfg, binding, 0, kLanesPerDie).warm_first_row);
}

TEST(CalendarLaunchStaging, StagesReplicaPrefetchSafelyAndDispatchesOrFallsBackThroughProductionPath) {
    constexpr uint32_t clusters = 2;
    constexpr uint32_t workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    constexpr uint32_t kWorker = 0;
    struct Calendar {
        CalendarRangeHeader header;
        CalendarLane lanes[workers];
        CalendarLaneBootstrap boot_lanes[workers];
        CalendarExecutionRow rows[2];
        CalendarExecutionRow boot_rows[2];
        CalendarExecutionExtra extra;
        CalendarDispatch dispatches[CALENDAR_DISPATCH_REPLICAS][2];
    };
    struct Image {
        PercounterControl control;
        Calendar calendar;
    } image{};

    struct StageRecord {
        std::vector<const void *> dispatch_preloads;
        std::vector<uint64_t> entry_preloads;
        std::vector<std::pair<const DispatchPayload *, uint64_t>> arg_prefetches;
    };
    struct RecordingStageOps {
        StageRecord *record{nullptr};

        void preload_dispatch(const uint8_t *base, uint64_t offset) const {
            record->dispatch_preloads.push_back(base + offset);
        }

        void preload_entry(uint64_t function) const { record->entry_preloads.push_back(function); }

        void prefetch_arguments(DispatchPayload *payload, uint64_t prefetch_word) const {
            record->arg_prefetches.emplace_back(payload, prefetch_word);
        }
    };

    alignas(32) uint32_t lifecycle = 2U;
    uint64_t rep_state[CALENDAR_DISPATCH_REPLICAS][2]{};
    DispatchPayload payloads[CALENDAR_DISPATCH_REPLICAS][2]{};
    for (uint32_t rep = 0; rep < CALENDAR_DISPATCH_REPLICAS; ++rep) {
        for (uint32_t row = 0; row < 2; ++row) {
            payloads[rep][row].args[0] = reinterpret_cast<int64_t>(rep_state[rep]);
            payloads[rep][row].args[1] = static_cast<int64_t>(row);
        }
    }
    auto kernel = +[](int64_t *args) {
        auto *state = reinterpret_cast<uint64_t *>(args[0]);
        __atomic_fetch_add(&state[0], UINT64_C(1), __ATOMIC_RELEASE);
        state[1] |= UINT64_C(1) << static_cast<uint32_t>(args[1]);
    };
    uint64_t single_callable = reinterpret_cast<uint64_t>(kernel);

    const auto offset = offsetof(Image, calendar);
    image.control.cluster_count = clusters;
    image.control.aiv_per_cluster = PLATFORM_AIV_CORES_PER_BLOCKDIM;
    image.control.calendar_offset = offset;
    image.control.image_bytes = sizeof(image);
    image.control.task_count = 2;
    image.control.table_task_count = 2;

    auto &cal = image.calendar;
    cal.header.worker_count = workers;
    cal.header.lanes_offset = offsetof(Calendar, lanes) - offsetof(Calendar, header);
    cal.header.source_bytes = sizeof(Calendar);
    cal.header.execution_bytes = sizeof(Calendar);
    cal.lanes[kWorker].rows_offset = offsetof(Calendar, rows) - offsetof(Calendar, header);
    cal.lanes[kWorker].row_count = 2;
    cal.lanes[kWorker].business_end = 2;
    cal.lanes[kWorker].flags = CALENDAR_LANE_PLAIN_CALLS;
    cal.lanes[kWorker].dispatch_replica_stride = sizeof(CalendarDispatch) * 2;
    cal.boot_lanes[kWorker].rows_offset = offsetof(Calendar, boot_rows) - offsetof(Calendar, header);
    cal.boot_lanes[kWorker].row_count = 2;
    for (uint32_t rep = 0; rep < CALENDAR_DISPATCH_REPLICAS; ++rep) {
        for (uint32_t row = 0; row < 2; ++row) {
            cal.dispatches[rep][row].kernel_entry = reinterpret_cast<uint64_t>(kernel);
            cal.dispatches[rep][row].args_address = reinterpret_cast<uint64_t>(&payloads[rep][row]);
            cal.dispatches[rep][row].extra_offset = offsetof(Calendar, extra) - offsetof(Calendar, header);
            cal.dispatches[rep][row].prefetch_word = 100U + rep * 10U + row;
        }
    }
    const auto row_tag = [&](uint32_t row) {
        return static_cast<uint32_t>(
            offsetof(Calendar, dispatches[0][0]) - offsetof(Calendar, header) + row * sizeof(CalendarDispatch)
        );
    };
    cal.rows[0] = {row_tag(0), 1U << CALENDAR_WINDOW_SHIFT, 0, 1, 0, CALENDAR_EXEC_WINDOW};
    cal.rows[1] = {row_tag(1), 0, 0, 1, 0, CALENDAR_EXEC_WINDOW};
    cal.boot_rows[0] = {row_tag(0), 1U << CALENDAR_WINDOW_SHIFT, 0, 1, 0, CALENDAR_EXEC_WINDOW};
    cal.boot_rows[1] = {row_tag(1), 0, 0, 1, 0, CALENDAR_EXEC_WINDOW};

    PercounterLaneBinding binding{};
    binding.image_bytes = sizeof(image);
    binding.calendar_offset = offset;
    binding.valid_task_count = true;
    percounter_warm_calendar_metadata(&image.control, kWorker, binding);
    ASSERT_TRUE(binding.calendar_valid);

    PercounterSsbufRegion cluster{};
    LaneConfig cfg{};
    cfg.control = &image.control;
    cfg.lifecycle_notify = &lifecycle;
    cfg.cluster_index = 0;
    cfg.cluster_lane = 0;
    cfg.cluster_count = clusters;
    cfg.aiv_per_cluster = PLATFORM_AIV_CORES_PER_BLOCKDIM;
    cfg.bind_ssbuf(&cluster);

    // Replica 0 Full staging never prefetches any row arguments before START.
    CalendarLaunchWindow rep0_window{};
    StageRecord rep0_rec{};
    ASSERT_TRUE(
        percounter_stage_launch_window_with_ops(cfg, binding, kWorker, 0U, rep0_window, RecordingStageOps{&rep0_rec})
    );
    EXPECT_EQ(rep0_window.replica, 0U);
    EXPECT_EQ(rep0_window.count, 2U);
    EXPECT_EQ(rep0_window.first_prefetch, 100U);
    EXPECT_EQ(rep0_rec.dispatch_preloads.size(), 2U);
    EXPECT_EQ(rep0_rec.entry_preloads.size(), 1U);
    EXPECT_TRUE(rep0_rec.arg_prefetches.empty());

    // Replica 1 Full staging prefetches Replica-1 row 1 in percounter_bind_window and row 0 before START.
    CalendarLaunchWindow rep1_window{};
    StageRecord rep1_rec{};
    ASSERT_TRUE(
        percounter_stage_launch_window_with_ops(cfg, binding, kWorker, 2U, rep1_window, RecordingStageOps{&rep1_rec})
    );
    EXPECT_EQ(rep1_window.replica, 1U);
    EXPECT_EQ(rep1_window.count, 2U);
    EXPECT_EQ(rep1_window.first_prefetch, 110U);
    EXPECT_EQ(rep1_rec.dispatch_preloads.size(), 2U);
    EXPECT_EQ(rep1_rec.entry_preloads.size(), 1U);
    ASSERT_EQ(rep1_rec.arg_prefetches.size(), 2U);
    EXPECT_EQ(rep1_rec.arg_prefetches[0].first, &payloads[1][1]);
    EXPECT_EQ(rep1_rec.arg_prefetches[0].second, 111U);
    EXPECT_EQ(rep1_rec.arg_prefetches[1].first, &payloads[1][0]);
    EXPECT_EQ(rep1_rec.arg_prefetches[1].second, 110U);

    // First-row warming respects the same Replica 0 vs Replica 1..3 argument prefetch gate.
    cal.header.progress_notify = 1;
    CalendarLaunchWindow warm_window{};
    StageRecord warm_rep0_rec{};
    EXPECT_FALSE(percounter_stage_launch_window_with_ops(
        cfg, binding, kWorker, 0U, warm_window, RecordingStageOps{&warm_rep0_rec}
    ));
    EXPECT_EQ(warm_rep0_rec.dispatch_preloads.size(), 1U);
    EXPECT_EQ(warm_rep0_rec.entry_preloads.size(), 1U);
    EXPECT_TRUE(warm_rep0_rec.arg_prefetches.empty());

    StageRecord warm_rep1_rec{};
    EXPECT_FALSE(percounter_stage_launch_window_with_ops(
        cfg, binding, kWorker, 2U, warm_window, RecordingStageOps{&warm_rep1_rec}
    ));
    EXPECT_EQ(warm_rep1_rec.dispatch_preloads.size(), 1U);
    EXPECT_EQ(warm_rep1_rec.entry_preloads.size(), 1U);
    ASSERT_EQ(warm_rep1_rec.arg_prefetches.size(), 1U);
    EXPECT_EQ(warm_rep1_rec.arg_prefetches[0].first, &payloads[1][0]);
    EXPECT_EQ(warm_rep1_rec.arg_prefetches[0].second, 110U);
    cal.header.progress_notify = 0;

    // Initial-Graph single-callable preload touches only the callable entry without preloading dispatches or arguments.
    image.control.graph_invocation_count = 2;
    image.control.callable_addresses_address = reinterpret_cast<uint64_t>(&single_callable);
    image.control.callable_addresses_count = 1;
    cal.header.bootstrap_lane_cut = 2;
    cal.header.initial_graph_invocation = 1;
    StageRecord graph_rec{};
    EXPECT_FALSE(
        percounter_stage_launch_window_with_ops(cfg, binding, kWorker, 0U, warm_window, RecordingStageOps{&graph_rec})
    );
    EXPECT_TRUE(graph_rec.dispatch_preloads.empty());
    EXPECT_TRUE(graph_rec.arg_prefetches.empty());
    ASSERT_EQ(graph_rec.entry_preloads.size(), 1U);
    EXPECT_EQ(graph_rec.entry_preloads[0], single_callable);
    cal.header.initial_graph_invocation = 0;
    cal.header.bootstrap_lane_cut = 0;
    image.control.callable_addresses_address = 0;
    image.control.callable_addresses_count = 0;
    image.control.graph_invocation_count = 0;

    // Drive the production admission/dispatch helper on match (Replica 0 and Replica 1) and mismatch.
    uint32_t issue_calls = 0;
    uint32_t fallback_calls = 0;
    std::vector<std::pair<const DispatchPayload *, uint64_t>> post_start_prefetches;
    const auto dispatch_after_start = [&](bool is_staged, const CalendarLaunchWindow &win, uint32_t actual_replica) {
        std::memset(rep_state, 0, sizeof(rep_state));
        image.control.lane_error = 0;
        image.control.lane_error_claim = 0;
        cfg.work_window = {};
        cfg.dispatch_replica = UINT32_MAX;
        issue_calls = 0;
        fallback_calls = 0;
        post_start_prefetches.clear();
        return percounter_dispatch_staged_window(
            is_staged, win, actual_replica, cfg, &lifecycle,
            [&](DispatchPayload *payload, uint64_t prefetch_word) {
                post_start_prefetches.emplace_back(payload, prefetch_word);
            },
            [&]() {
                ++issue_calls;
                for (uint32_t i = 0; i < win.count; ++i) {
                    win.calls[i].kernel(win.calls[i].arguments);
                }
                return AicoreWorkWindow{10U, 20U};
            },
            [&]() {
                ++fallback_calls;
                cfg.dispatch_replica = actual_replica;
                percounter_calendar_loop(cfg, offset, sizeof(image));
                return cfg.work_window;
            }
        );
    };

    // Matched Replica 0 prefetches row 0 after START and issues the staged calls directly.
    const auto rep0_win = dispatch_after_start(true, rep0_window, 0U);
    EXPECT_EQ(rep0_win.start_cycle, 10U);
    EXPECT_EQ(cfg.dispatch_replica, 0U);
    EXPECT_EQ(issue_calls, 1U);
    EXPECT_EQ(fallback_calls, 0U);
    ASSERT_EQ(post_start_prefetches.size(), 1U);
    EXPECT_EQ(post_start_prefetches[0].first, &payloads[0][0]);
    EXPECT_EQ(post_start_prefetches[0].second, 100U);
    EXPECT_EQ(rep_state[0][0], 2U);
    EXPECT_EQ(rep_state[0][1], UINT64_C(0b11));

    // Matched Replica 1 skips post-START row-0 prefetch and issues Replica-1 calls directly.
    const auto rep1_win = dispatch_after_start(true, rep1_window, 1U);
    EXPECT_EQ(rep1_win.start_cycle, 10U);
    EXPECT_EQ(cfg.dispatch_replica, 1U);
    EXPECT_EQ(issue_calls, 1U);
    EXPECT_EQ(fallback_calls, 0U);
    EXPECT_TRUE(post_start_prefetches.empty());
    EXPECT_EQ(rep_state[1][0], 2U);
    EXPECT_EQ(rep_state[1][1], UINT64_C(0b11));

    // Mismatched Replica (staged 1 vs actual 0) falls back to the normal runner from row 0 on actual replica 0.
    dispatch_after_start(true, rep1_window, 0U);
    EXPECT_EQ(image.control.lane_error, 0U);
    EXPECT_EQ(issue_calls, 0U);
    EXPECT_EQ(fallback_calls, 1U);
    EXPECT_TRUE(post_start_prefetches.empty());
    EXPECT_EQ(rep_state[0][0], 2U);
    EXPECT_EQ(rep_state[0][1], UINT64_C(0b11));
    EXPECT_EQ(rep_state[1][0], 0U);

    // Unstaged invocation ignores matching window.replica and enters the normal runner.
    dispatch_after_start(false, rep1_window, 1U);
    EXPECT_EQ(image.control.lane_error, 0U);
    EXPECT_EQ(issue_calls, 0U);
    EXPECT_EQ(fallback_calls, 1U);
    EXPECT_TRUE(post_start_prefetches.empty());
    EXPECT_EQ(rep_state[1][0], 2U);
    EXPECT_EQ(rep_state[1][1], UINT64_C(0b11));
    EXPECT_EQ(rep_state[0][0], 0U);

    // Out-of-range actual replica also falls back cleanly without issuing staged calls.
    image.control.lane_error = 0;
    dispatch_after_start(true, rep1_window, CALENDAR_DISPATCH_REPLICAS);
    EXPECT_EQ(issue_calls, 0U);
    EXPECT_EQ(fallback_calls, 1U);
    EXPECT_EQ(image.control.lane_error, static_cast<uint64_t>(SchedulerGraphResult::INVALID_ARGUMENTS));
}
