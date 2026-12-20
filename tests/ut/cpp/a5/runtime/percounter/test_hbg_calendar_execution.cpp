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
#include "calendar_completion_guards.h"
#include "calendar_plan.h"
#include "host/calendar_image.h"
#include "host/graph_template.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#include "../urma_queue_fixture.h"

namespace {
using namespace simpler::percounter;
using simpler::percounter::test::CalendarCompletionGuard;
using simpler::percounter::test::CalendarGuardSource;
using simpler::percounter::test::calendar_completion_guards_orderable;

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

TEST(CalendarCompletionGuards, TwoIndividuallyReachableWaitsCanBlockBothLanes) {
    CalendarPhase phase;
    phase.tasks.assign(4, task(2));
    phase.fanins.resize(4);
    CalendarPlan plan;
    plan.indices = {0, 0, 2, 4};
    // Two AIVs can run 0 then 1, and 2 then 3, independently.
    for (int id : {0, 1, 2, 3})
        plan.rows.push_back({percounter_order_entry(id, 0, 1), CALENDAR_NO_JOIN});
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
    plan.rows = {
        {percounter_order_entry(0, 0, 2), CALENDAR_NO_JOIN},
        {percounter_order_entry(1, 0, 1), CALENDAR_NO_JOIN},
        {percounter_order_entry(0, 1, 2), CALENDAR_NO_JOIN}
    };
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
    plan.rows = {
        {percounter_order_entry(0, 0, 1), 0},
        {percounter_order_entry(1, 0, 1), CALENDAR_NO_JOIN},
        {percounter_order_entry(2, 0, 1), CALENDAR_NO_JOIN},
        {percounter_order_entry(0, 0, 1), 0}
    };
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
    plan.rows = {
        {percounter_order_entry(0, 0, 2), CALENDAR_NO_JOIN},
        {percounter_order_entry(1, 0, 1), CALENDAR_NO_JOIN},
        {percounter_order_entry(2, 0, 1), CALENDAR_NO_JOIN},
        {percounter_order_entry(0, 1, 2), CALENDAR_NO_JOIN}
    };
    EXPECT_TRUE(calendar_completion_guards_orderable(phase, plan, {}));
    EXPECT_FALSE(calendar_completion_guards_orderable(phase, plan, {{1, 2}}));
    phase.tasks[0].sync_start = false;
    EXPECT_TRUE(calendar_completion_guards_orderable(phase, plan, {{1, 2}}));
}

// Explore every reachable interleaving. An enabled transition retires one
// nonblocking row; success requires progress from every unfinished state.
bool all_guarded_interleavings_finish(
    const std::array<uint32_t, 4> &task_ids, const std::vector<CalendarCompletionGuard> &guards, uint32_t finished = 0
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
        for (auto id : ids)
            plan.rows.push_back({percounter_order_entry(id, 0, 1), CALENDAR_NO_JOIN});
        for (uint32_t a = 0; a < 16; ++a) {
            for (uint32_t b = a; b < 16; ++b) {
                const std::vector<CalendarCompletionGuard> guards{{ids[a / 4], a % 4}, {ids[b / 4], b % 4}};
                EXPECT_EQ(
                    all_guarded_interleavings_finish(ids, guards),
                    calendar_completion_guards_orderable(phase, plan, guards)
                );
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

TEST(CalendarCompletionGuards, AdmissionUsesOnlyTheCurrentLaunch) {
    for (uint8_t mask : {1, 2, 3, 5, 6, 7}) {
        EXPECT_TRUE(calendar_call_is_movable(task(mask, 4), false));
        EXPECT_FALSE(calendar_call_is_movable(task(mask, 4), true));
    }
    auto candidate = task(2, 4);
    for (auto field : {&TaskInput::phase_anchor, &TaskInput::may_defer, &TaskInput::has_predicate,
                       &TaskInput::inline_completed}) {
        candidate.*field = true;
        EXPECT_FALSE(calendar_call_is_movable(candidate, false));
        candidate.*field = false;
    }
    candidate.active_mask = 0;
    EXPECT_FALSE(calendar_call_is_movable(candidate, false));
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
    ASSERT_TRUE(build_range_calendar({{&phase, plan, false, true, &movable}}, {}, 3, clusters, &dynamic));
    ASSERT_GT(original.barrier_count, 0U);
    EXPECT_EQ(original.completion.tasks[0].slot, UINT32_MAX);
    EXPECT_EQ(dynamic.barrier_count, original.barrier_count);
    EXPECT_NE(dynamic.completion.tasks[0].slot, UINT32_MAX);
    EXPECT_EQ(dynamic.completion.tasks[0].target, clusters);
    const auto header = dynamic.load<CalendarRangeHeader>(0);
    for (size_t worker = 0; worker + 1 < plan->indices.size(); ++worker) {
        const auto lane = dynamic.load<CalendarLane>(header.lanes_offset + worker * sizeof(CalendarLane));
        for (size_t i = plan->indices[worker]; i < plan->indices[worker + 1]; ++i) {
            if (percounter_order_task_id(plan->rows[i].entry) != 0) continue;
            const auto row = dynamic.load<CalendarExecutionRow>(
                lane.rows_offset + (i - plan->indices[worker]) * sizeof(CalendarExecutionRow)
            );
            EXPECT_EQ(row.flags & CALENDAR_EXEC_BARRIER_ONLY_COMPLETION, 0U);
        }
    }
    ASSERT_EQ(dynamic.claims.size(), clusters);
    for (const auto &claim : dynamic.claims) {
        EXPECT_EQ(claim.task, 1U);
        EXPECT_EQ(dynamic.load<CalendarBlockClaim>(claim.offset).wait_count, 1U);
    }
}

TEST(CalendarCompletionGuards, PackedPoolsShareRemainingBlocksAcrossAllSameRoleWorkers) {
    CalendarPhase phase;
    phase.tasks = {task(1, 4), task(2, 7), task(7, 2, true), task(2)};
    phase.task_ids = {0, 1, 2, 3};
    phase.fanins = {{}, {}, {0, 1}, {}};
    calendar_phase_detail::bind_fanins(phase);
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phase.tasks, 2, {}, plan.get()));
    std::vector<bool> movable{true, true, true, false};
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phase, plan, false, true, &movable}}, {}, 4, 2, &image));
    RangeCalendarImage fixed;
    ASSERT_TRUE(build_range_calendar({{&phase, plan, false}}, {}, 4, 2, &fixed));
    const auto fixed_header = fixed.load<CalendarRangeHeader>(0);
    range_calendar_detail::PreparedOrdinaryCalendar prepared;
    ASSERT_TRUE(range_calendar_detail::prepare_ordinary_calendar(phase, *plan, 2, prepared));
    size_t previously_batchable = 0;
    size_t eligible_windows = 0, emitted_windows = 0;
    const auto header = image.load<CalendarRangeHeader>(0);
    std::array<std::vector<uint32_t>, 2> home, remote;
    std::array<uint32_t, 2> pool_offsets{};
    for (uint32_t worker = 0; worker < 6; ++worker) {
        const auto role = worker < 2 ? 0U : 1U;
        const auto range = image.load<CalendarLane>(header.lanes_offset + worker * sizeof(CalendarLane));
        ASSERT_NE(range.helper_range_offset, 0U);
        if (pool_offsets[role]) EXPECT_EQ(pool_offsets[role], range.helper_range_offset);
        pool_offsets[role] = range.helper_range_offset;
        const auto fixed_lane = fixed.load<CalendarLane>(fixed_header.lanes_offset + worker * sizeof(CalendarLane));
        ASSERT_EQ(fixed_lane.row_count, range.row_count);
        for (uint32_t i = 0; i < range.row_count; ++i) {
            const auto fixed_row =
                fixed.load<CalendarExecutionRow>(fixed_lane.rows_offset + i * sizeof(CalendarExecutionRow));
            const auto before = prepared.row(plan->indices[worker] + i);
            const auto fixed_count = calendar_window_length(fixed_row);
            eligible_windows += percounter_window_row(before);
            emitted_windows += percounter_window_row(fixed_row);
            if (fixed_count) EXPECT_EQ(fixed_count, calendar_window_length(before));
            const auto offset = image.load<uint32_t>(range.claim_offsets_offset + i * sizeof(uint32_t));
            const auto row = image.load<CalendarExecutionRow>(range.rows_offset + i * sizeof(CalendarExecutionRow));
            const auto count = calendar_window_length(row);
            EXPECT_LE(count, fixed_count);
            ASSERT_LE(i + count, range.row_count);
            for (uint32_t j = i; j < i + count; ++j)
                EXPECT_EQ(image.load<uint32_t>(range.claim_offsets_offset + j * sizeof(uint32_t)), 0U);
            if (offset) {
                previously_batchable += percounter_window_row(before);
                EXPECT_EQ(count, 0U);
            }
            const auto task_id = percounter_order_task_id(plan->rows[plan->indices[worker] + i].entry);
            if (i == 0 || task_id >= 2) {
                EXPECT_EQ(offset, 0U);
            } else {
                ASSERT_NE(offset, 0U);
                home[role].push_back(offset);
            }
        }
    }
    EXPECT_GT(previously_batchable, 0U);
    EXPECT_TRUE(emitted_windows == 0 || emitted_windows == eligible_windows);
    RecordProperty("fixed_batch_windows", static_cast<int>(emitted_windows));
    for (uint32_t role = 0; role < 2; ++role) {
        const auto pool = image.load<CalendarLane>(pool_offsets[role]);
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
    // Give one worker per role two rows and leave the others free to help.
    calendar_detail::PlacementState placement;
    placement.workers.resize(clusters * 3);
    for (uint32_t id = 0; id < phase.tasks.size(); ++id) {
        auto &rows = placement.workers[id < 2 ? 0 : clusters];
        rows.push_back({{percounter_order_entry(id, 0, 1), CALENDAR_NO_JOIN}, id});
    }
    ASSERT_TRUE(calendar_detail::pack(placement, phase.tasks, 4, plan.get()));
    const std::vector<bool> certified(4, true);
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phase, plan, false, true, &certified}}, {}, 4, clusters, &image));
    struct alignas(128) Tables {
        PercounterControl control{};
        PercounterCounter counters[4]{};
    } tables;
    DispatchPayload arguments[4]{};
    for (size_t i = 0; i < 4; ++i) {
        auto &counter = tables.counters[i];
        counter.arguments_address = reinterpret_cast<uint64_t>(&arguments[i]);
        counter.function_addresses[i < 2 ? 0 : 1] = reinterpret_cast<uint64_t>(+[](int64_t *args) {
            ++args[0];
        });
    }
    const auto header = image.load<CalendarRangeHeader>(0);
    struct alignas(32) Notification {
        uint32_t value{};
    };
    std::vector<Notification> words(header.notify_slots_count);
    std::vector<uint64_t> addresses;
    for (auto &word : words)
        addresses.push_back(reinterpret_cast<uint64_t>(&word.value));
    PercounterLayout layout{};
    layout.control_offset = offsetof(Tables, control);
    layout.counters_offset = offsetof(Tables, counters);
    layout.task_count = 4;
    ASSERT_TRUE(bind_range_calendar(image, layout, &tables, addresses));
    struct alignas(128) Line {
        std::byte data[128];
    };
    const size_t bytes = sizeof(Tables) + image.bytes.size();
    std::vector<Line> backing((bytes + sizeof(Line) - 1) / sizeof(Line));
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
    // The idle workers can only take the second row of each occupied worker.
    for (size_t i = 0; i < 4; ++i) {
        const bool shared = i == 1 || i == 3;
        EXPECT_EQ(arguments[i].args[0], shared ? 1 : 0);
        const auto &counter = storage->counters[i];
        const auto observed = *reinterpret_cast<uint32_t *>(counter.completion_notify_address);
        EXPECT_EQ(observed == counter.completion_notify_target, shared);
    }
    for (uint32_t w = 0; w < threads.size(); ++w)
        threads[w] = std::thread(run, w);
    for (auto &thread : threads)
        thread.join();
    EXPECT_EQ(storage->control.lane_error, 0U);
    for (const auto &payload : arguments)
        EXPECT_EQ(payload.args[0], 1);
    for (const auto &c : storage->counters)
        EXPECT_EQ(*reinterpret_cast<uint32_t *>(c.completion_notify_address), c.completion_notify_target);
}

TEST_F(CalendarDeferTest, WaitingCalendarRolesCanJointlyClaimAReadyMixFromAnotherCluster) {
    struct Program {
        CalendarRangeHeader header{};
        CalendarExecutionRow rows[3]{};
        CalendarDispatch home{}, mixed{};
        CalendarMixTicket ticket{};
        CalendarMixPool pool{};
        uint64_t initialized[6]{};
        uint32_t fixed{};
    } p;
    p.pool = {offsetof(Program, ticket), 1, offsetof(Program, initialized)};
    p.ticket = {};
    p.ticket.mask = p.ticket.credit_mask = 7;
    p.ticket.blocks = 1;
    DispatchPayload inputs[2]{};
    std::atomic<uint32_t> counts[2]{};
    for (size_t i = 0; i < 2; ++i)
        inputs[i].args[0] = reinterpret_cast<uint64_t>(&counts[i]);
    p.mixed.args_address = reinterpret_cast<uint64_t>(&inputs[0]);
    p.home.args_address = reinterpret_cast<uint64_t>(&inputs[1]);
    p.home.kernel_entry = p.mixed.kernel_entry = reinterpret_cast<uint64_t>(+[](int64_t *args) {
        ++*reinterpret_cast<std::atomic<uint32_t> *>(args[0]);
    });
    p.mixed.done_add_cmd = percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&done));
    p.home.inline_wait = {reinterpret_cast<uint64_t>(&done) | CALENDAR_WAIT_NOTIFY, 3};
    PercounterSsbufRegion ssbuf{};
    std::array<std::thread, 3> workers;
    for (uint32_t i = 0; i < 3; ++i) {
        p.ticket.dispatch[i] = offsetof(Program, mixed);
        p.rows[i] = {offsetof(Program, home), 0, 0, 1, 1, uint16_t(CALENDAR_EXEC_INLINE_WAIT | (i == 0 ? 0 : 1))};
    }
    for (uint32_t i = 0; i < 3; ++i)
        workers[i] = std::thread([&, i] {
            auto cfg = producer;
            cfg.cluster_count = cfg.aiv_per_cluster = 2;
            cfg.cluster_index = 1;
            cfg.cluster_lane = i;
            cfg.bind_ssbuf(&ssbuf);
            CalendarLane lane{};
            lane.row_count = lane.business_end = 1;
            lane.rows_offset = offsetof(Program, rows) + i * sizeof(CalendarExecutionRow);
            lane.mix_pool_offset = offsetof(Program, pool);
            lane.claim_offsets_offset = offsetof(Program, fixed);
            CalendarSyncState boundaries{};
            EXPECT_TRUE((percounter_calendar_execute_lane<false, false, true, true>(
                cfg, reinterpret_cast<const uint8_t *>(&p), sizeof(p), lane, boundaries
            )));
        });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (counts[1] < 3 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    if (counts[1] < 3) percounter_gm_store(lifecycle, AICORE_LIFECYCLE_EXIT_BIT);
    for (auto &worker : workers)
        worker.join();
    EXPECT_EQ(p.ticket.owner, 2U);
    EXPECT_EQ(done, 3U);
    EXPECT_EQ(counts[0].load(), 3U);
    EXPECT_EQ(counts[1].load(), 3U);
}

TEST_F(CalendarDeferTest, AbortedVolunteerRoundReleasesAnAcknowledgedVector) {
    struct Program {
        CalendarRangeHeader header{};
        CalendarMixPool pool{};
        CalendarMixTicket ticket{};
        uint64_t init[6]{};
    } p;
    p.pool = {offsetof(Program, ticket), 1, offsetof(Program, init)};
    p.ticket.mask = 7;
    auto *image = reinterpret_cast<const uint8_t *>(&p);
    PercounterSsbufRegion region{};
    producer.cluster_count = 2;
    producer.cluster_index = 1;
    producer.cluster_lane = 1;
    producer.bind_ssbuf(&region);
    CalendarMixVolunteer volunteer{};
    ASSERT_TRUE(volunteer.open(producer, image, sizeof(p), offsetof(Program, pool)));
    auto *signal = &volunteer.channels[0];
    percounter_ssbuf_store_field(&signal->index, 0U);
    percounter_ssbuf_store_release(&signal->proposal, 4U);
    percounter_gm_store(p.init[3], uint64_t{1});
    auto vector = std::async(std::launch::async, [&] {
        return volunteer.probe(producer, image, sizeof(p), 0);
    });
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (percounter_ssbuf_load_acquire(&signal->ack[1]) != 4 && std::chrono::steady_clock::now() < until)
        std::this_thread::yield();
    EXPECT_EQ(percounter_ssbuf_load_acquire(&signal->ack[1]), 4U);
    percounter_ssbuf_store_release(&signal->proposal, 6U);  // V1 never joined; representative aborts.
    if (vector.wait_for(std::chrono::seconds(2)) != std::future_status::ready)
        percounter_gm_store(lifecycle, AICORE_LIFECYCLE_EXIT_BIT);
    EXPECT_TRUE(vector.get());
    EXPECT_EQ(p.ticket.owner, 0U);
    producer.cluster_lane = 0;
    producer.bind_ssbuf(&region);
    CalendarMixVolunteer leader{};
    ASSERT_TRUE(leader.open(producer, image, sizeof(p), offsetof(Program, pool)));
    percounter_gm_store(p.init[5], uint64_t{1});
    leader.generation = 1;
    ASSERT_TRUE(leader.probe(producer, image, sizeof(p), 0));
    EXPECT_EQ(percounter_ssbuf_load_acquire(&signal->proposal), 10U);
    EXPECT_EQ(p.ticket.owner, 0U);  // Old ACK cannot satisfy the new round.
}

// Model two independent ordering hazards. A release-store drains earlier stores but
// its own clear may still be pending. A reader can retain a pre-init sample
// until it orders its SSBUF reads after observing the new GM flag.
struct DelayedMixStartup {
    uint32_t *pending_clear{};
    uint32_t *stale_sample{};
    uint64_t *publication{};
    bool published_before_clear{};
    bool observed_init{};
    unsigned acquire_count{};

    void clear(uint32_t *word) {
        if (pending_clear) percounter_ssbuf_store_field(pending_clear, 0U);
        pending_clear = word;
    }

    bool is_initialized(uint64_t &word) {
        observed_init = percounter_gm_read(word) != 0;
        if (observed_init && stale_sample) percounter_ssbuf_store_field(stale_sample, 4U);
        return observed_init;
    }

    void fence() {
        if (pending_clear && publication) published_before_clear = percounter_gm_read(*publication) != 0;
        if (pending_clear) percounter_ssbuf_store_field(pending_clear, 0U);
        pending_clear = nullptr;
        if (observed_init) {
            ++acquire_count;
            if (stale_sample) percounter_ssbuf_store_field(stale_sample, 0U);
            observed_init = false;
        }
    }
};

TEST_F(CalendarDeferTest, FirstOfferCannotUseLastLaunchAckFromABusyPeer) {
    struct Program {
        CalendarRangeHeader header{};
        CalendarMixPool pool{};
        CalendarMixTicket ticket{};
        CalendarDispatch dispatch{};
        uint64_t init[6]{};
    } p;
    p.pool = {offsetof(Program, ticket), 1, offsetof(Program, init)};
    p.ticket.mask = 6;  // V0 represents the ticket and V1 is its only follower.
    p.ticket.blocks = 1;
    p.ticket.dispatch[1] = offsetof(Program, dispatch);
    DispatchPayload payload{};
    std::atomic<unsigned> executions{0};
    payload.args[0] = reinterpret_cast<int64_t>(&executions);
    p.dispatch.args_address = reinterpret_cast<uint64_t>(&payload);
    p.dispatch.kernel_entry = reinterpret_cast<uint64_t>(+[](int64_t *args) {
        ++*reinterpret_cast<std::atomic<unsigned> *>(args[0]);
    });
    producer.cluster_count = 2;
    producer.cluster_index = 1;
    producer.cluster_lane = 1;
    const auto *image = reinterpret_cast<const uint8_t *>(&p);
    for (bool model_stale_read : {false, true}) {
        SCOPED_TRACE(model_stale_read);
        PercounterSsbufRegion region{};
        producer.bind_ssbuf(&region);
        CalendarMixVolunteerImpl<DelayedMixStartup> leader{}, follower{};
        ASSERT_TRUE(leader.open(producer, image, sizeof(p), offsetof(Program, pool)));
        auto &ack = leader.channels[1].ack[2];
        percounter_ssbuf_store_field(&ack, 4U);  // Previous launch, same first token.
        auto busy = producer;
        busy.cluster_lane = 2;
        follower.publication = &p.init[5];
        ASSERT_TRUE(follower.open(busy, image, sizeof(p), offsetof(Program, pool)));
        EXPECT_FALSE(follower.published_before_clear);
        ASSERT_EQ(percounter_gm_read(p.init[5]), 1U);
        EXPECT_EQ(percounter_ssbuf_load_acquire(&ack), 0U);
        leader.stale_sample = model_stale_read ? &ack : nullptr;
        // V1 never calls probe. The leader must abort without relying on EXIT.
        const auto probe_before_deadline = [&] {
            auto result = std::async(std::launch::async, [&] {
                return leader.probe(producer, image, sizeof(p), 0);
            });
            const bool returned = result.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
            if (!returned) percounter_gm_store(lifecycle, AICORE_LIFECYCLE_EXIT_BIT);
            return result.get() && returned;
        };
        const bool returned = probe_before_deadline();
        EXPECT_TRUE(returned);
        EXPECT_EQ(p.ticket.owner, 0U);
        EXPECT_EQ(executions.load(), 0U);
        EXPECT_EQ(p.ticket.finished[1], 0U);
        EXPECT_EQ(p.ticket.finished[2], 0U);
        EXPECT_EQ(percounter_ssbuf_load_acquire(&leader.channels[1].proposal), 6U);
        EXPECT_EQ(leader.acquire_count, 1U);
        ASSERT_TRUE(returned);
        // The follower sampled offer 4 before cancellation, but its ACK arrives
        // after the leader published ABORT. It cannot satisfy the next offer (8).
        percounter_ssbuf_store_release(&ack, 4U);
        ASSERT_TRUE(probe_before_deadline());
        EXPECT_EQ(p.ticket.owner, 0U);
        EXPECT_EQ(executions.load(), 0U);
        EXPECT_EQ(leader.acquire_count, 1U);  // Once per peer and launch.
        EXPECT_EQ(percounter_ssbuf_load_acquire(&leader.channels[1].proposal), 10U);
        percounter_gm_store(p.init[5], uint64_t{0});
    }
}

TEST_F(CalendarDeferTest, FollowerOrdersItsFirstInvitationReadAfterTheRepresentativeInitializes) {
    struct Program {
        CalendarRangeHeader header{};
        CalendarMixPool pool{};
        CalendarMixTicket ticket{};
        uint64_t init[6]{};
    } p;
    p.pool = {offsetof(Program, ticket), 1, offsetof(Program, init)};
    p.ticket.mask = 6;
    PercounterSsbufRegion region{};
    producer.bind_ssbuf(&region);
    producer.cluster_count = 2;
    producer.cluster_index = 1;
    producer.cluster_lane = 2;
    const auto *image = reinterpret_cast<const uint8_t *>(&p);
    CalendarMixVolunteerImpl<DelayedMixStartup> follower{};
    for (unsigned launch = 0; launch < 2; ++launch) {
        percounter_gm_store(p.init[4], uint64_t{0});
        ASSERT_TRUE(follower.open(producer, image, sizeof(p), offsetof(Program, pool)));
        auto &old = follower.channels[1];
        percounter_ssbuf_store_field(&old.index, UINT32_MAX);  // Invalid in this launch.
        percounter_ssbuf_store_release(&old.proposal, 4U);
        follower.stale_sample = &old.proposal;
        ASSERT_TRUE(follower.probe(producer, image, sizeof(p), 0));
        EXPECT_EQ(follower.acquire_count, launch);
        // The representative's clear is now published, but the simulated reader
        // can still sample the old invitation until it orders its next read.
        percounter_gm_store(p.init[4], uint64_t{1});
        ASSERT_TRUE(follower.probe(producer, image, sizeof(p), 0));
        EXPECT_EQ(follower.acquire_count, launch + 1);
        EXPECT_EQ(percounter_ssbuf_load_acquire(&old.ack[2]), 0U);
    }
}

TEST_F(CalendarDeferTest, VolunteerDoesNotInviteBeforeInputsOrRecycleAnExhaustedOfferNumber) {
    struct Program {
        CalendarRangeHeader header{};
        CalendarMixPool pool{};
        CalendarMixTicket ticket{};
        CalendarWait input{};
        uint64_t init[6]{};
    } p;
    p.pool = {offsetof(Program, ticket), 1, offsetof(Program, init)};
    p.ticket.mask = 6;
    p.ticket.waits_offset = offsetof(Program, input);
    p.ticket.wait_count = 1;
    p.input = {reinterpret_cast<uint64_t>(&done) | CALENDAR_WAIT_NOTIFY, 1};
    PercounterSsbufRegion region{};
    producer.bind_ssbuf(&region);
    producer.cluster_count = 2;
    producer.cluster_index = 1;
    producer.cluster_lane = 1;
    const auto *image = reinterpret_cast<const uint8_t *>(&p);
    CalendarMixVolunteer leader{};
    ASSERT_TRUE(leader.open(producer, image, sizeof(p), offsetof(Program, pool)));
    percounter_gm_store(p.init[5], uint64_t{1});
    leader.generation = UINT32_MAX / 4 - 1;
    auto &channel = leader.channels[1];
    ASSERT_TRUE(leader.probe(producer, image, sizeof(p), 0));
    EXPECT_EQ(percounter_ssbuf_load_acquire(&channel.proposal), 0U);
    percounter_gm_store(done, 1U);
    ASSERT_TRUE(leader.probe(producer, image, sizeof(p), 0));
    const uint32_t last_abort = UINT32_MAX - 1;
    ASSERT_EQ(percounter_ssbuf_load_acquire(&channel.proposal), last_abort);
    percounter_ssbuf_store_release(&channel.ack[2], 4U);
    ASSERT_TRUE(leader.probe(producer, image, sizeof(p), 0));
    EXPECT_EQ(percounter_ssbuf_load_acquire(&channel.proposal), last_abort);
    EXPECT_EQ(leader.generation, UINT32_MAX / 4);
    EXPECT_EQ(p.ticket.owner, 0U);  // The original calendar can still claim it.
}

TEST_F(CalendarDeferTest, MixCohortFollowerUsesBlockPublishedWithThisCommit) {
    struct Program {
        CalendarRangeHeader header{};
        CalendarMixPool pool{};
        CalendarMixTicket tickets[2]{};
        CalendarDispatch dispatch{};
        CalendarCohort group{};
        uint64_t init[9]{};
    } p;
    p.pool = {offsetof(Program, tickets), 2, offsetof(Program, init)};
    std::atomic<uint32_t> calls{0};
    DispatchPayload payload{};
    payload.args[0] = reinterpret_cast<uint64_t>(&calls);
    p.dispatch.args_address = reinterpret_cast<uint64_t>(&payload);
    p.dispatch.kernel_entry = reinterpret_cast<uint64_t>(+[](int64_t *args) {
        ++*reinterpret_cast<std::atomic<uint32_t> *>(args[0]);
    });
    for (unsigned b = 0; b < 2; ++b) {
        auto &ticket = p.tickets[b];
        ticket.mask = 7;
        ticket.block = b;
        ticket.blocks = 2;
        ticket.cohort = offsetof(Program, group);
        ticket.dispatch[2] = offsetof(Program, dispatch);
    }
    PercounterSsbufRegion region{};
    producer.cluster_count = 3;
    producer.cluster_index = 0;
    producer.cluster_lane = 2;
    producer.bind_ssbuf(&region);
    const auto *image = reinterpret_cast<const uint8_t *>(&p);
    CalendarMixVolunteer follower{};
    ASSERT_TRUE(follower.open(producer, image, sizeof(p), offsetof(Program, pool)));
    percounter_gm_store(p.init[0], uint64_t{1});
    auto &signal = follower.channels[0];
    for (const uint32_t offer : {4U, 8U}) {
        percounter_ssbuf_store_field(&signal.index, 0U);
        percounter_ssbuf_store_release(&signal.proposal, offer);
        auto result = std::async(std::launch::async, [&] {
            return follower.probe<true>(producer, image, sizeof(p), 0);
        });
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (percounter_ssbuf_load_acquire(&signal.ack[2]) != offer && std::chrono::steady_clock::now() < end)
            std::this_thread::yield();
        EXPECT_EQ(percounter_ssbuf_load_acquire(&signal.ack[2]), offer);
        const bool commit = offer == 8;
        if (commit) percounter_ssbuf_store_field(&signal.index, 1U);
        percounter_ssbuf_store_release(&signal.proposal, offer + (commit ? 1 : 2));
        EXPECT_TRUE(result.get());
        EXPECT_EQ(p.tickets[0].finished[2], 0U);
        EXPECT_EQ(p.tickets[1].finished[2], uint64_t(commit));
        EXPECT_EQ(calls.load(), unsigned(commit));
    }
}

TEST_F(CalendarDeferTest, SharedVectorCannotMistakeOneLeadersAbortForTheOtherLeadersCommit) {
    struct Program {
        CalendarRangeHeader header{};
        CalendarMixPool pool{};
        CalendarMixTicket tickets[2]{};
        CalendarDispatch dispatch[2]{};
        uint64_t init[6]{};
    } p;
    p.pool = {offsetof(Program, tickets), 2, offsetof(Program, init)};
    p.tickets[0].mask = 5;  // T needs AIC + V1.
    p.tickets[1].mask = 6;  // U needs V0 + the same V1.
    unsigned calls[2]{};
    DispatchPayload payload[2]{};
    for (unsigned t = 0; t < 2; ++t) {
        p.tickets[t].blocks = 1;
        p.tickets[t].dispatch[2] = offsetof(Program, dispatch) + t * sizeof(CalendarDispatch);
        p.dispatch[t].kernel_entry = reinterpret_cast<uint64_t>(+[](int64_t *args) {
            ++*reinterpret_cast<unsigned *>(args[0]);
        });
        payload[t].args[0] = reinterpret_cast<int64_t>(&calls[t]);
        p.dispatch[t].args_address = reinterpret_cast<uint64_t>(&payload[t]);
    }
    const auto *image = reinterpret_cast<const uint8_t *>(&p);
    PercounterSsbufRegion region{};
    producer.cluster_count = 2;
    producer.cluster_index = 1;
    producer.cluster_lane = 2;
    producer.bind_ssbuf(&region);
    CalendarMixVolunteer follower{};
    ASSERT_TRUE(follower.open(producer, image, sizeof(p), offsetof(Program, pool)));
    for (uint32_t lead = 0; lead < 2; ++lead) {
        percounter_gm_store(p.init[3 + lead], uint64_t{1});
        percounter_ssbuf_store_field(&follower.channels[lead].index, lead);
        percounter_ssbuf_store_release(&follower.channels[lead].proposal, 4U);
    }
    // Both representatives used generation 1. Drive their decisions after
    // observing V1's real ACK, first aborting T, then committing U.
    for (uint32_t lead = 0; lead < 2; ++lead) {
        auto outcome = std::async(std::launch::async, [&] {
            return follower.probe(producer, image, sizeof(p), 0);
        });
        auto &signal = follower.channels[lead];
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (percounter_ssbuf_load_acquire(&signal.ack[2]) != 4 && std::chrono::steady_clock::now() < deadline)
            std::this_thread::yield();
        EXPECT_EQ(percounter_ssbuf_load_acquire(&signal.ack[2]), 4U);
        if (!lead) EXPECT_EQ(percounter_ssbuf_load_acquire(&follower.channels[1].ack[2]), 0U);
        if (lead) EXPECT_EQ(percounter_gm_compare_exchange(p.tickets[1].owner, uint64_t{0}, uint64_t{2}), 0U);
        percounter_ssbuf_store_release(&signal.proposal, lead ? 5U : 6U);
        if (outcome.wait_for(std::chrono::seconds(2)) != std::future_status::ready)
            percounter_gm_store(lifecycle, AICORE_LIFECYCLE_EXIT_BIT);
        EXPECT_TRUE(outcome.get());
    }
    EXPECT_EQ(calls[0], 0U);
    EXPECT_EQ(calls[1], 1U);
    EXPECT_EQ(p.tickets[0].finished[2], 0U);
    EXPECT_EQ(p.tickets[1].finished[2], 1U);
}

// Capture the actual worker that invoked each test kernel, independently of the owner record.
thread_local uint32_t executing_mix_cluster;
thread_local uint32_t executing_mix_lane;

TEST(CalendarCompletionGuards, WholeMixBlockHasOneOwnerAndPublishesEveryRoleOnce) {
    constexpr uint32_t clusters = 2;
    for (unsigned mask : {3U, 5U, 6U, 7U}) {
        for (bool delay_home : {false, true}) {
            SCOPED_TRACE(testing::Message() << "mask=" << mask << " delay_home=" << delay_home);
            CalendarPhase phase;
            phase.tasks = {task(mask), task(1)};
            phase.task_ids = {0, 1};
            phase.fanins = {{}, {0}};
            calendar_phase_detail::bind_fanins(phase);
            auto plan = std::make_shared<CalendarPlan>();
            ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, plan.get()));
            const std::vector<bool> movable{true, false};
            RangeCalendarImage image;
            ASSERT_TRUE(build_range_calendar({{&phase, plan, false, true, &movable}}, {}, 2, clusters, &image));
            ASSERT_EQ(image.claims.size(), 1U);
            const auto claim = image.claims.front();
            ASSERT_TRUE(claim.mix);
            const auto header = image.load<CalendarRangeHeader>(0);
            for (uint32_t w = 0; w < clusters * 3; ++w) {
                auto lane = image.load<CalendarLane>(header.lanes_offset + w * sizeof(CalendarLane));
                ASSERT_NE(lane.mix_pool_offset, 0U);
                for (auto r = plan->indices[w]; r < plan->indices[w + 1]; ++r) {
                    if (percounter_order_task_id(plan->rows[r].entry) == 0)
                        ASSERT_EQ(
                            image.load<uint32_t>(lane.claim_offsets_offset + (r - plan->indices[w]) * 4),
                            claim.offset | CALENDAR_MIX_CLAIM
                        );
                }
            }
            struct alignas(128) Tables {
                PercounterControl control{};
                PercounterCounter counters[2]{};
            } tables;
            struct Observed {
                std::atomic<uint32_t> calls[3]{}, placement[3]{}, finished{0}, successor{0};
                std::atomic<bool> release{false};
            } seen;
            DispatchPayload payload{};
            payload.args[0] = reinterpret_cast<uint64_t>(&seen);
            for (auto &c : tables.counters)
                c.arguments_address = reinterpret_cast<uint64_t>(&payload);
            for (auto &f : tables.counters[0].function_addresses)
                f = reinterpret_cast<uint64_t>(+[](int64_t *args) {
                    auto &s = *reinterpret_cast<Observed *>(args[0]);
                    ++s.calls[executing_mix_lane];
                    s.placement[executing_mix_lane] = executing_mix_cluster;
                    while (!s.release.load())
                        std::this_thread::yield();
                    ++s.finished;
                });
            tables.counters[1].function_addresses[0] = reinterpret_cast<uint64_t>(+[](int64_t *args) {
                auto &s = *reinterpret_cast<Observed *>(args[0]);
                s.successor = s.finished.load();
            });
            struct alignas(32) Word {
                uint32_t value{};
            };
            std::vector<Word> words(header.notify_slots_count);
            std::vector<uint64_t> addresses;
            for (auto &word : words)
                addresses.push_back(reinterpret_cast<uint64_t>(&word.value));
            PercounterLayout layout{};
            layout.counters_offset = offsetof(Tables, counters);
            layout.task_count = 2;
            ASSERT_TRUE(bind_range_calendar(image, layout, &tables, addresses));
            struct alignas(128) Line {
                uint8_t data[128];
            };
            const size_t bytes = sizeof(Tables) + image.bytes.size();
            std::vector<Line> backing((bytes + 127) / 128);
            auto *base = reinterpret_cast<uint8_t *>(backing.data());
            auto *bound = new (base) Tables(tables);
            std::memcpy(base + sizeof(Tables), image.bytes.data(), image.bytes.size());
            auto *ticket = reinterpret_cast<CalendarMixTicket *>(base + sizeof(Tables) + claim.offset);
            alignas(32) uint32_t lifecycle{};
            std::array<PercounterSsbufRegion, clusters> regions{};
            for (auto &region : regions)
                std::memset(region.reserved, 4, sizeof(region.reserved));
            std::array<std::thread, 6> threads;
            const auto start = [&](uint32_t c, uint32_t lane) {
                threads[3 * c + lane] = std::thread([&, c, lane] {
                    LaneConfig cfg{};
                    cfg.cluster_count = clusters;
                    cfg.aiv_per_cluster = 2;
                    cfg.cluster_lane = executing_mix_lane = lane;
                    cfg.cluster_index = executing_mix_cluster = c;
                    cfg.bind_ssbuf(&regions[c]);
                    cfg.control = &bound->control;
                    cfg.counters = bound->counters;
                    cfg.lifecycle_notify = &lifecycle;
                    cfg.task_count = 2;
                    percounter_calendar_loop(cfg, sizeof(Tables), bytes);
                });
            };
            const unsigned peer = 1 - claim.worker;
            const unsigned missing = (mask & 4) ? 2 : 1;
            for (unsigned lane = 0; lane < 3; ++lane)
                if (lane != missing) start(peer, lane);
            EXPECT_EQ(percounter_gm_read(ticket->owner), 0U);
            if (delay_home) start(peer, missing);
            else
                for (unsigned lane = 0; lane < 3; ++lane)
                    start(claim.worker, lane);
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!percounter_gm_read(ticket->owner) && std::chrono::steady_clock::now() < until)
                std::this_thread::yield();
            const unsigned expected = delay_home ? peer : claim.worker;
            EXPECT_EQ(percounter_gm_read(ticket->owner), expected + 1);
            if (delay_home)
                for (unsigned lane = 0; lane < 3; ++lane)
                    start(claim.worker, lane);
            else start(peer, missing);
            seen.release = true;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!seen.successor && std::chrono::steady_clock::now() < deadline)
                std::this_thread::yield();
            if (!seen.successor) percounter_gm_store(lifecycle, AICORE_LIFECYCLE_EXIT_BIT);
            for (auto &thread : threads)
                thread.join();
            EXPECT_EQ(bound->control.lane_error, 0U);
            EXPECT_EQ(seen.successor.load(), __builtin_popcount(mask));
            for (unsigned role = 0; role < 3; ++role) {
                EXPECT_EQ(seen.calls[role].load(), (mask >> role) & 1U);
                EXPECT_EQ(ticket->finished[role], (mask >> role) & 1U);
                if (mask & (1U << role)) EXPECT_EQ(seen.placement[role].load(), expected);
            }
        }
    }
}

TEST(CalendarCompletionGuards, WithdrawnCohortCannotConsumeLaterCommit) {
    alignas(64) uint64_t word = 1;  // The first lane holds block zero in attempt zero.
    EXPECT_FALSE(calendar_cohort_wait_decision(word, 1, 0));
    constexpr uint64_t next = uint64_t{1} << 32;
    ASSERT_EQ(word, next);
    // An old CAS cannot join the new group, even with the same participant count.
    ASSERT_EQ(percounter_gm_compare_exchange(word, next, next + 1), next);
    EXPECT_EQ(percounter_gm_compare_exchange(word, uint64_t{1}, uint64_t{2}), next + 1);
    const uint64_t release = next | CALENDAR_COHORT_DYNAMIC;
    ASSERT_EQ(percounter_gm_compare_exchange(word, next + 1, release), next + 1);
    EXPECT_FALSE(calendar_cohort_wait_decision(word, 1, 0));
    EXPECT_TRUE(calendar_cohort_wait_decision(word, next + 1, next));
    EXPECT_EQ(calendar_cohort_home(word), release);
    word = next + 1;
    EXPECT_EQ(calendar_cohort_home(word), next | CALENDAR_COHORT_HOME);
    EXPECT_FALSE(calendar_cohort_wait_decision(word, next + 1, next));
    word = 0xffffffff00000001ULL;
    EXPECT_FALSE(calendar_cohort_wait_decision(word, word, word - 1));
    EXPECT_EQ(word, UINT64_MAX);
}

TEST(CalendarCompletionGuards, PureCohortAdmissionRequiresPartialWidthAndCertificate) {
    constexpr uint32_t clusters = 4;
    CalendarPhase phase;
    phase.tasks = {task(1, 2, true), task(2, 2, true), task(1, 4, true),
                   task(2, 8, true), task(3, 2, true), task(2, 2, true)};
    phase.fanins.resize(phase.tasks.size());
    phase.task_ids = {0, 1, 2, 3, 4, 5};
    calendar_phase_detail::bind_fanins(phase);
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, plan.get()));
    const std::vector<bool> certified{true, true, true, true, true, false};
    RangeCalendarImage image;
    ASSERT_TRUE(build_range_calendar({{&phase, plan, false, true, &certified}}, {}, 6, clusters, &image));
    ASSERT_EQ(image.claims.size(), 6U);
    for (const auto &claim : image.claims) {
        EXPECT_NE(claim.cohort, 0U);
        EXPECT_TRUE(claim.task < 2U || (claim.task == 4 && claim.mix));
    }
}

TEST(CalendarCompletionGuards, CompetingMixCohortsWithdrawAndRejectLateClusters) {
    CalendarCohort groups[2]{};
    for (auto &group : groups) {
        group.width = 4;
        // Two different groups have each pinned two of the four available clusters.
        uint64_t next = 0;
        for (uint32_t cluster = 0; cluster < 2; ++cluster) {
            uint32_t block = UINT32_MAX;
            ASSERT_TRUE(calendar_mix_cohort_reserve(group, 0, block, next));
            ASSERT_EQ(block, cluster);
        }
        ASSERT_EQ(next, 2U);
    }
    for (auto &group : groups) {
        EXPECT_FALSE(calendar_cohort_wait_decision(group.enrollment, 2, 0));
        const uint64_t retry = uint64_t{1} << 32;
        ASSERT_EQ(group.enrollment, retry);
        uint32_t block = UINT32_MAX;
        uint64_t next = 0;
        EXPECT_FALSE(calendar_mix_cohort_reserve(group, 2, block, next));
        ASSERT_EQ(group.enrollment, retry);
        group.enrollment = retry + 3;
        ASSERT_TRUE(calendar_mix_cohort_reserve(group, retry + 3, block, next));
        EXPECT_TRUE(calendar_cohort_wait_decision(group.enrollment, next, retry));
        EXPECT_EQ(block, 3U);
        EXPECT_FALSE(calendar_cohort_wait_decision(group.enrollment, 2, 0));
        EXPECT_EQ(calendar_cohort_home(group.enrollment), retry | CALENDAR_COHORT_DYNAMIC);
    }
}

TEST(CalendarCompletionGuards, FinalMixClusterRacesCalendarTakeover) {
    for (unsigned iteration = 0; iteration < 64; ++iteration) {
        CalendarCohort group{};
        group.width = 4;
        group.enrollment = 3;
        uint32_t block = UINT32_MAX;
        std::atomic<bool> start{false};
        bool committed = false;
        std::thread last([&] {
            while (!start.load())
                std::this_thread::yield();
            uint64_t next = 0;
            committed = calendar_mix_cohort_reserve(group, 3, block, next) &&
                        calendar_cohort_wait_decision(group.enrollment, next, 0);
        });
        start.store(true);
        const auto result = calendar_cohort_home(group.enrollment);
        last.join();
        EXPECT_EQ(result, committed ? CALENDAR_COHORT_DYNAMIC : CALENDAR_COHORT_HOME);
        EXPECT_EQ(group.enrollment, result);
        if (committed) EXPECT_EQ(block, 3U);
    }
}

TEST(CalendarCompletionGuards, FinalMixClusterAndWithdrawHaveOneDecision) {
    for (int i = 0; i < 64; ++i) {
        CalendarCohort group{};
        group.width = 4;
        group.enrollment = 3;
        uint32_t block = UINT32_MAX;
        std::atomic<bool> start{false};
        bool won = false;
        std::thread last([&] {
            while (!start.load())
                std::this_thread::yield();
            uint64_t next = 0;
            won = calendar_mix_cohort_reserve(group, 3, block, next) &&
                  calendar_cohort_wait_decision(group.enrollment, next, 0);
        });
        start.store(true);
        const bool run = calendar_cohort_wait_decision(group.enrollment, 3, 0);
        last.join();
        EXPECT_EQ(run, won);
        EXPECT_EQ(group.enrollment, won ? uint64_t{CALENDAR_COHORT_DYNAMIC} : uint64_t{1} << 32);
    }
}

TEST(CalendarCompletionGuards, MixedCohortPoolOnlyContainsCertifiedPartialGroups) {
    constexpr uint32_t clusters = 8;
    for (uint32_t mask : {3U, 5U, 6U, 7U}) {
        for (bool certify : {false, true}) {
            CalendarPhase phase;
            phase.tasks = {task(mask, 4, true), task(mask, clusters, true), task(mask, 2, true)};
            phase.task_ids = {0, 1, 2};
            phase.fanins.resize(3);
            calendar_phase_detail::bind_fanins(phase);
            auto plan = std::make_shared<CalendarPlan>();
            ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, plan.get()));
            const std::vector<bool> movable{certify, true, false};
            RangeCalendarImage image;
            ASSERT_TRUE(build_range_calendar({{&phase, plan, false, true, &movable}}, {}, 3, clusters, &image));
            ASSERT_EQ(image.claims.size(), certify ? 4U : 0U);
            const auto header = image.load<CalendarRangeHeader>(0);
            for (uint32_t worker = 0; worker < clusters * 3; ++worker) {
                const auto lane = image.load<CalendarLane>(header.lanes_offset + worker * sizeof(CalendarLane));
                EXPECT_EQ(bool(lane.flags & CALENDAR_LANE_MIX_COHORT), certify);
            }
            for (const auto &claim : image.claims) {
                ASSERT_EQ(claim.task, 0U);
                ASSERT_TRUE(claim.mix && claim.cohort);
                const auto ticket = image.load<CalendarMixTicket>(claim.offset);
                EXPECT_EQ(ticket.cohort, claim.cohort);
                EXPECT_EQ(ticket.mask, mask);
                for (uint32_t role = 0; role < 3; ++role)
                    EXPECT_EQ(ticket.dispatch[role] != 0, bool(mask & (1U << role)));
            }
        }
    }
}

TEST_F(CalendarDeferTest, CohortDoesNotEnrollWhileAnyCertifiedInputIsMissing) {
    struct Image {
        CalendarRangeHeader header;
        CalendarCohortPool pool;
        uint32_t offset;
        CalendarCohort group;
        CalendarCohortBlock blocks[2];
        CalendarDispatch dispatch;
        CalendarWait waits[2];
    } p{};
    p.pool = {offsetof(Image, offset), 1};
    p.offset = offsetof(Image, group);
    p.group = {0, 2, offsetof(Image, blocks), offsetof(Image, waits), 2};
    p.blocks[0] = {0, p.offset, offsetof(Image, dispatch), 0};
    alignas(32) uint32_t first = 1;
    alignas(32) uint32_t last = 0;
    p.waits[0] = {reinterpret_cast<uint64_t>(&first) | CALENDAR_WAIT_NOTIFY, 1};
    p.waits[1] = {reinterpret_cast<uint64_t>(&last) | CALENDAR_WAIT_NOTIFY, 2};
    const auto *image = reinterpret_cast<const uint8_t *>(&p);
    CalendarCohortVolunteer volunteer{};
    ASSERT_TRUE(volunteer.open(image, sizeof(p), offsetof(Image, pool)));
    producer.cluster_count = 4;
    ASSERT_TRUE(volunteer.probe(producer, image, sizeof(p), 0));
    EXPECT_EQ(p.group.enrollment, 0U);
    last = 1;
    ASSERT_TRUE(volunteer.probe(producer, image, sizeof(p), 0));
    EXPECT_EQ(p.group.enrollment, 0U);
    last = 2;
    ASSERT_TRUE(volunteer.probe(producer, image, sizeof(p), 0));
    EXPECT_EQ(p.group.enrollment, uint64_t{1} << 32);
    EXPECT_EQ(p.group.completed, 0U);
}

// Start workers in controlled order. The kernels themselves record the executing
// worker and block, independently of the runtime's ownership/audit tables.
thread_local const LaneConfig *cohort_executor;

TEST(CalendarCompletionGuards, PartialPureCohortWithdrawsOrExecutesWholeGroup) {
    constexpr uint32_t clusters = 8, workers = clusters * 3, width = 2;
    for (const auto mask : {1U, 2U})
        for (const bool delay_home : {false, true}) {
            SCOPED_TRACE(testing::Message() << "mask=" << mask << " delay_home=" << delay_home);
            CalendarPhase phase;
            phase.tasks = {task(mask, width, true), task(mask, width, true), task(mask)};
            phase.task_ids = {0, 1, 2};
            phase.fanins = {{}, {}, {0, 1}};
            calendar_phase_detail::bind_fanins(phase);
            auto plan = std::make_shared<CalendarPlan>();
            ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, plan.get()));
            const std::vector<bool> movable{true, true, false};
            RangeCalendarImage image;
            ASSERT_TRUE(build_range_calendar({{&phase, plan, false, true, &movable}}, {}, 3, clusters, &image));
            ASSERT_EQ(image.claims.size(), 4U);
            const auto header = image.load<CalendarRangeHeader>(0);
            struct alignas(128) Tables {
                PercounterControl control{};
                PercounterCounter counters[3]{};
            } tables;
            struct Seen {
                std::atomic<unsigned> calls[2][width]{}, arrived[2]{}, finished[2]{}, successor{}, errors{};
                std::atomic<unsigned> physical[2][width]{};
            } seen;
            DispatchPayload payloads[3]{};
            for (unsigned t = 0; t < 3; ++t) {
                payloads[t].args[0] = reinterpret_cast<uint64_t>(&seen);
                payloads[t].args[1] = t;
                tables.counters[t].arguments_address = reinterpret_cast<uint64_t>(&payloads[t]);
                tables.counters[t].function_addresses[mask == 1 ? 0 : 1] =
                    reinterpret_cast<uint64_t>(+[](int64_t *args) {
                        auto &s = *reinterpret_cast<Seen *>(args[0]);
                        unsigned t = args[1];
                        if (t == 2) {
                            s.successor = s.finished[0] + s.finished[1];
                            return;
                        }
                        const auto &cfg = *cohort_executor;
                        unsigned b = cfg.lane_context->local.block_idx;
                        if (b >= 2 || cfg.lane_context->local.block_num != 2) {
                            ++s.errors;
                            return;
                        }
                        ++s.calls[t][b];
                        s.physical[t][b] = calendar_claim_finished(cfg) - 2;
                        ++s.arrived[t];
                        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
                        while (s.arrived[t] < 2 && std::chrono::steady_clock::now() < until)
                            std::this_thread::yield();
                        if (s.arrived[t] != 2) ++s.errors;
                        ++s.finished[t];
                    });
            }
            struct alignas(32) Word {
                uint32_t value{};
            };
            std::vector<Word> words(header.notify_slots_count);
            std::vector<uint64_t> addresses;
            for (auto &w : words)
                addresses.push_back(reinterpret_cast<uint64_t>(&w.value));
            PercounterLayout layout{};
            layout.counters_offset = offsetof(Tables, counters);
            layout.task_count = 3;
            ASSERT_TRUE(bind_range_calendar(image, layout, &tables, addresses));
            struct alignas(128) Line {
                uint8_t data[128];
            };
            const size_t bytes = sizeof(Tables) + image.bytes.size();
            std::vector<Line> backing((bytes + 127) / 128);
            auto *base = reinterpret_cast<uint8_t *>(backing.data());
            auto *bound = new (base) Tables(tables);
            auto *wire = base + sizeof(Tables);
            std::memcpy(wire, image.bytes.data(), image.bytes.size());
            unsigned home = 0;
            CalendarCohort *group = nullptr;
            for (auto claim : image.claims)
                if (!claim.task) {
                    ASSERT_NE(claim.cohort, 0U);
                    group = reinterpret_cast<CalendarCohort *>(wire + claim.cohort);
                    home |= 1U << claim.worker;
                }
            ASSERT_EQ(__builtin_popcount(home), 2);
            unsigned peers = 0;
            for (unsigned w = 0; w < workers; ++w) {
                if ((w < clusters) == (mask == 1) && plan->indices[w] == plan->indices[w + 1]) peers |= 1U << w;
            }
            ASSERT_GE(__builtin_popcount(peers), 2);
            const unsigned first = __builtin_ctz(peers);
            alignas(32) uint32_t lifecycle{};
            std::array<PercounterSsbufRegion, clusters> regions{};
            std::array<std::thread, workers> threads;
            auto start = [&](unsigned w) {
                threads[w] = std::thread([&, w] {
                    LaneConfig cfg{};
                    cfg.cluster_count = clusters;
                    cfg.aiv_per_cluster = 2;
                    cfg.cluster_lane = w < clusters ? 0 : 1 + (w - clusters) % 2;
                    cfg.cluster_index = w < clusters ? w : (w - clusters) / 2;
                    cfg.bind_ssbuf(&regions[cfg.cluster_index]);
                    cfg.control = &bound->control;
                    cfg.counters = bound->counters;
                    cfg.lifecycle_notify = &lifecycle;
                    cfg.task_count = 3;
                    cohort_executor = &cfg;
                    percounter_calendar_loop(cfg, sizeof(Tables), bytes);
                });
            };
            auto until = [](auto predicate) {
                auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(2);
                while (!predicate() && std::chrono::steady_clock::now() < limit)
                    std::this_thread::yield();
                return predicate();
            };
            if (delay_home) {
                // One helper alone can never commit. Drive an actual expired enrollment before racing a second helper.
                start(first);
                EXPECT_TRUE(until([&] {
                    return percounter_gm_read(group->enrollment) >> 32;
                }));
                EXPECT_EQ(seen.arrived[0], 0U);
                for (unsigned w = 0; w < workers; ++w)
                    if ((peers & (1U << w)) && w != first) start(w);
                EXPECT_TRUE(until([&] {
                    return uint32_t(percounter_gm_read(group->enrollment)) == CALENDAR_COHORT_DYNAMIC;
                }));
            } else {
                start(__builtin_ctz(home));
            }
            if (!delay_home) {
                EXPECT_TRUE(until([&] {
                    return uint32_t(percounter_gm_read(group->enrollment)) == CALENDAR_COHORT_HOME;
                }));
                // A ready original lane takes ownership without first attempting a speculative enrollment.
                EXPECT_EQ(percounter_gm_read(group->enrollment) >> 32, 0U);
            }
            for (unsigned w = 0; w < workers; ++w)
                if (!threads[w].joinable()) start(w);
            bool complete = until([&] {
                return seen.successor.load() == 4;
            });
            if (!complete) percounter_gm_store(lifecycle, AICORE_LIFECYCLE_EXIT_BIT);
            for (auto &thread : threads)
                thread.join();
            EXPECT_TRUE(complete);
            EXPECT_EQ(bound->control.lane_error, 0U);
            EXPECT_EQ(seen.errors, 0U);
            for (const auto claim : image.claims) {
                const auto &record = *reinterpret_cast<CalendarCohortBlock *>(wire + claim.offset);
                const auto &g = *reinterpret_cast<CalendarCohort *>(wire + claim.cohort);
                const auto b = (claim.offset - g.blocks_offset) / sizeof(record);
                EXPECT_EQ(seen.calls[claim.task][b], 1U);
                EXPECT_EQ(record.finished, 2 + seen.physical[claim.task][b]);
                EXPECT_NE(seen.physical[claim.task][0], seen.physical[claim.task][1]);
            }
        }
}

TEST_F(CalendarDeferTest, WaitingCalendarLaneOffersToCohortUntilItsInputIsReady) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow row;
        CalendarDispatch dispatch;
        CalendarWait wait;
        CalendarCohortPool pool;
        CalendarCohort group;
        CalendarCohortBlock blocks[2];
        uint32_t group_offset, home_claim;
    } p{};
    DispatchPayload args{};
    alignas(32) uint32_t ready = 0;
    p.dispatch.kernel_entry = reinterpret_cast<uint64_t>(+[](int64_t *argv) {
        ++argv[0];
    });
    p.dispatch.args_address = reinterpret_cast<uint64_t>(&args);
    p.dispatch.waits_offset = offsetof(Program, wait);
    p.wait = {reinterpret_cast<uint64_t>(&ready) | CALENDAR_WAIT_NOTIFY, 1};
    p.row.block_count = 1;
    p.row.flags = 1;
    p.row.dispatch_and_barriers = offsetof(Program, dispatch);
    p.row.wait_count = 1;
    p.group_offset = offsetof(Program, group);
    p.pool = {offsetof(Program, group_offset), 1};
    p.group = {0, 2, offsetof(Program, blocks), 0, 0};
    p.blocks[0] = {0, p.group_offset, offsetof(Program, dispatch), 0};
    CalendarLane lane{};
    lane.rows_offset = offsetof(Program, row);
    lane.row_count = lane.business_end = 1;
    lane.claim_offsets_offset = offsetof(Program, home_claim);
    lane.cohort_pool_offset = offsetof(Program, pool);
    CalendarSyncState boundaries{};
    PercounterSsbufRegion local{};
    producer.cluster_count = 4;
    producer.cluster_lane = 1;
    producer.bind_ssbuf(&local);
    std::thread worker([&] {
        EXPECT_TRUE((percounter_calendar_execute_lane<false, false, true, true>(
            producer, reinterpret_cast<const uint8_t *>(&p), sizeof(p), lane, boundaries
        )));
    });
    // Two withdrawn attempts prove this lane can offer repeatedly while its own input is missing.
    const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while ((percounter_gm_read(p.group.enrollment) >> 32) < 2 && std::chrono::steady_clock::now() < limit)
        std::this_thread::yield();
    EXPECT_GE(percounter_gm_read(p.group.enrollment) >> 32, 2U);
    calendar_cohort_home(p.group.enrollment);
    __atomic_store_n(&ready, 1U, __ATOMIC_RELEASE);
    worker.join();
    EXPECT_EQ(args.args[0], 1);
    EXPECT_EQ(p.group.completed, 0U);
}

TEST_F(CalendarDeferTest, RemoteCubeCompletionAdvancesHomeClusterProgressExactlyOnce) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow home_row, helper_row;
        CalendarDispatch dispatch;
        CalendarBlockClaim claim;
        uint32_t claim_offset;
    } program{};
    DispatchPayload arguments{};
    program.dispatch.kernel_entry = reinterpret_cast<uint64_t>(+[](int64_t *args) { ++args[0]; });
    program.dispatch.args_address = reinterpret_cast<uint64_t>(&arguments);
    program.dispatch.done_add_cmd = percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&done));
    program.helper_row.block_count = 1;
    program.helper_row.dispatch_and_barriers = offsetof(Program, dispatch);
    program.home_row = program.helper_row;
    program.home_row.dispatch_and_barriers |= CALENDAR_CUBE_PROGRESS;
    program.claim_offset = offsetof(Program, claim);

    CalendarLane home_range{};
    home_range.rows_offset = offsetof(Program, home_row);
    home_range.business_end = home_range.row_count = 1;
    home_range.claim_offsets_offset = offsetof(Program, claim_offset);
    auto helper_range = home_range;
    helper_range.rows_offset = offsetof(Program, helper_row);
    const auto *image = reinterpret_cast<const uint8_t *>(&program);
    PercounterSsbufRegion home_ssbuf{}, helper_ssbuf{};
    producer.cluster_lane = 0;
    producer.cluster_count = 2;
    producer.bind_ssbuf(&home_ssbuf);
    LaneConfig helper = producer;
    helper.cluster_index = 1;
    helper.bind_ssbuf(&helper_ssbuf);

    ASSERT_TRUE(percounter_calendar_help_range(helper, image, sizeof(program), helper_range));
    EXPECT_EQ(done, 1U);
    EXPECT_EQ(static_cast<uint32_t>(home_ssbuf.cube_progress), 0U);
    CalendarSyncState boundaries{};
    ASSERT_TRUE((percounter_calendar_execute_lane<false, false, true, true>(
        producer, image, sizeof(program), home_range, boundaries
    )));
    EXPECT_EQ(static_cast<uint32_t>(home_ssbuf.cube_progress), 1U);
    EXPECT_EQ(static_cast<uint32_t>(helper_ssbuf.cube_progress), 0U);
    EXPECT_EQ(arguments.args[0], 1);
    EXPECT_EQ(done, 1U);
}

TEST_F(CalendarDeferTest, RemoteLastBlockMustReturnBeforeConsumerCanClaim) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow rows[3];
        CalendarDispatch dispatch[3];
        CalendarBlockClaim claims[3];
        uint32_t offsets[3];
        CalendarWait consumer_wait;
    } program{};
    struct Observed {
        std::atomic<bool> entered{false}, release{false};
        unsigned writes[2]{}, consumer_runs{};
    } seen;
    DispatchPayload arguments{};
    arguments.args[0] = reinterpret_cast<uint64_t>(&seen);
    auto *image = reinterpret_cast<const uint8_t *>(&program);
    for (unsigned i = 0; i < 3; ++i) {
        program.rows[i].flags = 1;
        program.rows[i].block_index = i == 1 ? 1 : 0;
        program.rows[i].block_count = i == 2 ? 1 : 2;
        program.rows[i].dispatch_and_barriers = offsetof(Program, dispatch) + i * sizeof(CalendarDispatch);
        program.dispatch[i].args_address = reinterpret_cast<uint64_t>(&arguments);
        program.offsets[i] = offsetof(Program, claims) + i * sizeof(CalendarBlockClaim);
    }
    program.dispatch[0].done_add_cmd = program.dispatch[1].done_add_cmd =
        percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&done));
    static thread_local const LaneConfig *executing_lane;
    program.dispatch[0].kernel_entry = program.dispatch[1].kernel_entry = reinterpret_cast<uint64_t>(+[](int64_t *args) {
        auto &s = *reinterpret_cast<Observed *>(args[0]);
        const auto block = executing_lane->lane_context->local.block_idx;
        ASSERT_EQ(executing_lane->lane_context->local.block_num, 2U);
        ASSERT_LT(block, 2U);
        if (block == 1) {
            s.entered = true;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (!s.release.load() && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
            ASSERT_TRUE(s.release.load());
        }
        ++s.writes[block];
    });
    program.dispatch[2].kernel_entry = reinterpret_cast<uint64_t>(+[](int64_t *args) {
        ++reinterpret_cast<Observed *>(args[0])->consumer_runs;
    });
    program.claims[2].wait_count = 1;
    program.claims[2].waits_offset = offsetof(Program, consumer_wait);
    program.consumer_wait = {reinterpret_cast<uint64_t>(&done) | CALENDAR_WAIT_NOTIFY, 2};
    CalendarLane pool{};
    pool.rows_offset = offsetof(Program, rows);
    pool.claim_offsets_offset = offsetof(Program, offsets);
    pool.row_count = 3;
    PercounterSsbufRegion local{}, remote{};
    producer.cluster_count = 2;
    producer.aiv_per_cluster = 2;
    producer.cluster_lane = 1;
    producer.bind_ssbuf(&local);
    LaneConfig helper = producer;
    helper.cluster_index = 1;
    helper.bind_ssbuf(&remote);
    auto probe = [&](const LaneConfig &cfg, unsigned row) {
        executing_lane = &cfg;
        return percounter_calendar_help_range(cfg, image, sizeof(program), pool, row, 1);
    };

    ASSERT_TRUE(probe(producer, 0));
    ASSERT_EQ(done, 1U);
    std::thread worker([&] { EXPECT_TRUE(probe(helper, 1)); });
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!seen.entered && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
    if (!seen.entered) {
        seen.release = true;
        worker.join();
        FAIL() << "Remote worker did not enter the last block";
    }
    EXPECT_TRUE(probe(producer, 1));  // The helper owns the running block.
    EXPECT_TRUE(probe(producer, 2));
    EXPECT_EQ(seen.consumer_runs, 0U);
    EXPECT_EQ(done, 1U);
    seen.release = true;
    worker.join();
    EXPECT_EQ(program.claims[1].state, calendar_claim_finished(helper));
    EXPECT_EQ(done, 2U);
    ASSERT_TRUE(probe(producer, 2));
    ASSERT_TRUE(probe(helper, 2));
    EXPECT_EQ(seen.writes[0], 1U);
    EXPECT_EQ(seen.writes[1], 1U);
    EXPECT_EQ(seen.consumer_runs, 1U);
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
    program.dispatch.kernel_entry = reinterpret_cast<uint64_t>(+[](int64_t *args) {
        ++args[0];
    });
    program.dispatch.args_address = reinterpret_cast<uint64_t>(&arguments);
    program.dispatch.extra_offset = offsetof(Program, extra);
    program.dispatch.done_add_cmd = percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&done));
    program.row.block_count = 1;
    program.row.flags = 1;  // ordinary vector kernel
    program.row.dispatch_and_barriers = offsetof(Program, dispatch);
    program.helper_row = program.row;
    program.row.flags |= CALENDAR_EXEC_COMPLETION_BARRIER;
    program.row.dispatch_and_barriers |= 2U << CALENDAR_BARRIER_EXIT_SHIFT;  // Vector completion barrier.
    program.claim_offset = offsetof(Program, claim);
    program.claim.waits_offset = offsetof(Program, prerequisite);
    program.claim.wait_count = 1;
    alignas(32) uint32_t shell_done = 0;
    program.prerequisite = {reinterpret_cast<uint64_t>(&shell_done) | CALENDAR_WAIT_NOTIFY, 1};
    CalendarSyncState boundaries{};
    CalendarLane range{};
    range.rows_offset = offsetof(Program, row);
    range.business_end = 1;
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
    const auto help = [&] {
        return percounter_calendar_help_range(helper, image, sizeof(program), help_range);
    };
    ASSERT_TRUE(help());
    EXPECT_EQ(arguments.args[0], 0);
    shell_done = 1;
    ASSERT_TRUE(help());
    ASSERT_TRUE(help());
    EXPECT_EQ(arguments.args[0], 1);
    EXPECT_EQ(done, 1u);
    EXPECT_EQ(counter.calendar_barrier_sim_arrived, 0U);
    ASSERT_TRUE((
        percounter_calendar_execute_lane<false, false, true, true>(producer, image, sizeof(program), range, boundaries)
    ));
    EXPECT_EQ(done, 1u);
    EXPECT_EQ(counter.calendar_barrier_sim_arrived, 1U);
    EXPECT_EQ(arguments.args[0], 1);
    // Independent launch state; the original lane can also win.
    program.claim.state = 0;
    counter.calendar_barrier_sim_arrived = 0;
    ASSERT_TRUE((
        percounter_calendar_execute_lane<false, false, true, true>(producer, image, sizeof(program), range, boundaries)
    ));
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
        while (!g.release.load())
            std::this_thread::yield();
        ++args[0];
    });
    program.claim.state = 0;
    counter.calendar_barrier_sim_arrived = 0;
    std::thread winner([&] {
        EXPECT_TRUE(help());
    });
    while (!gate.entered.load())
        std::this_thread::yield();
    std::atomic<bool> home_started{false};
    std::thread home([&] {
        home_started = true;
        EXPECT_TRUE((percounter_calendar_execute_lane<false, false, true, true>(
            producer, image, sizeof(program), range, boundaries
        )));
    });
    while (!home_started.load())
        std::this_thread::yield();
    EXPECT_EQ(__atomic_load_n(&done, __ATOMIC_ACQUIRE), 2U);
    gate.release = true;
    winner.join();
    home.join();
    EXPECT_EQ(counter.calendar_barrier_sim_arrived, 1U);
    EXPECT_EQ(done, 3U);
    EXPECT_EQ(arguments.args[0], 3);
    EXPECT_EQ(gate.calls.load(), 1U);
}

TEST_F(CalendarDeferTest, RetiredVectorsHelpAfterCooperativeHandoff) {
    for (bool mixed : {false, true}) {
        SCOPED_TRACE(mixed);
        struct Program {
            CalendarRangeHeader header;
            CalendarExecutionRow home, ticket;
            CalendarDispatch local, cooperative, ordinary;
            CalendarLane pool;
            CalendarBlockClaim claim;
            CalendarMixPool mix;
            CalendarMixTicket mix_ticket;
            uint64_t initialized[6];
            CalendarCohortPool cohort;
            CalendarCohort group;
            CalendarCohortBlock blocks[2];
            uint32_t home_claim, ticket_offset, group_offset;
        } p{};
        struct Seen {
            std::atomic<unsigned> roles{0}, calls{0};
            std::atomic<bool> release{false};
        } seen;
        DispatchPayload args{};
        args.args[0] = reinterpret_cast<uint64_t>(&seen);
        p.local.args_address = p.cooperative.args_address = p.ordinary.args_address =
            reinterpret_cast<uint64_t>(&args);
        p.local.kernel_entry = reinterpret_cast<uint64_t>(+[](int64_t *) {});
        p.cooperative.kernel_entry = reinterpret_cast<uint64_t>(+[](int64_t *argv) {
            auto &s = *reinterpret_cast<Seen *>(argv[0]);
            const auto role = cohort_executor->cluster_lane;
            s.roles.fetch_or(1U << role);
            if (role == 1) {
                while (!s.release.load())
                    std::this_thread::yield();
            }
        });
        p.ordinary.kernel_entry = reinterpret_cast<uint64_t>(+[](int64_t *argv) {
            auto &s = *reinterpret_cast<Seen *>(argv[0]);
            EXPECT_EQ(cohort_executor->cluster_lane, 2);
            EXPECT_NE(s.roles.load() & (1U << 2), 0U);
            ++s.calls;
        });
        p.home = {offsetof(Program, local), 0, 0, 1, 0, 1};
        p.ticket = {offsetof(Program, ordinary), 0, 0, 1, 0, 1};
        p.ticket_offset = offsetof(Program, claim);
        p.pool.row_count = 1;
        p.pool.rows_offset = offsetof(Program, ticket);
        p.pool.claim_offsets_offset = offsetof(Program, ticket_offset);
        p.mix = {offsetof(Program, mix_ticket), 1, offsetof(Program, initialized)};
        p.mix_ticket.mask = 6;
        p.mix_ticket.blocks = 1;
        p.mix_ticket.dispatch[1] = p.mix_ticket.dispatch[2] = offsetof(Program, cooperative);
        p.group_offset = offsetof(Program, group);
        p.cohort = {offsetof(Program, group_offset), 1};
        p.group.width = 2;
        p.group.blocks_offset = offsetof(Program, blocks);
        for (auto &block : p.blocks)
            block = {0, p.group_offset, offsetof(Program, cooperative), 0};

        CalendarLane lane{};
        lane.rows_offset = offsetof(Program, home);
        lane.row_count = lane.business_end = 1;
        lane.claim_offsets_offset = offsetof(Program, home_claim);
        lane.helper_range_offset = offsetof(Program, pool);
        if (mixed)
            lane.mix_pool_offset = offsetof(Program, mix);
        else
            lane.cohort_pool_offset = offsetof(Program, cohort);
        PercounterSsbufRegion region{};
        std::thread workers[2];
        for (uint32_t role = 1; role <= 2; ++role) {
            workers[role - 1] = std::thread([&, role] {
                auto cfg = producer;
                cfg.cluster_index = 1;
                cfg.cluster_count = cfg.aiv_per_cluster = 2;
                cfg.cluster_lane = role;
                cfg.bind_ssbuf(&region);
                cohort_executor = &cfg;
                CalendarSyncState boundaries{};
                EXPECT_TRUE((percounter_calendar_execute_lane<false, false, true, true>(
                    cfg, reinterpret_cast<const uint8_t *>(&p), sizeof(p), lane, boundaries
                )));
            });
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while ((!seen.calls.load() || seen.roles.load() != 6) && std::chrono::steady_clock::now() < deadline)
            std::this_thread::yield();
        EXPECT_EQ(seen.calls.load(), 1U);
        EXPECT_EQ(seen.roles.load(), 6U);
        if (!seen.calls.load() || seen.roles.load() != 6)
            percounter_gm_store(lifecycle, AICORE_LIFECYCLE_EXIT_BIT);
        seen.release = true;
        for (auto &worker : workers)
            worker.join();
        EXPECT_EQ(seen.calls.load(), 1U);
        EXPECT_EQ(p.claim.state, 7U);  // Worker 5 (cluster 1, AIV1) completed the ticket.
        if (mixed)
            EXPECT_EQ(p.mix_ticket.owner, 2U);
        else
            EXPECT_EQ(p.group.completed, 2U);
    }
}

TEST_F(CalendarDeferTest, ChecksCalendarBetweenBoundedPoolBatches) {
    struct Program {
        CalendarRangeHeader header;
        CalendarExecutionRow home[2], tickets[7];
        CalendarDispatch home_call, ticket_call;
        CalendarExecutionExtra extra;
        CalendarLane pool;
        CalendarBlockClaim claims[7];
        CalendarWait blocked;
        uint32_t offsets[7], home_claim[2];
        CalendarLocalJoin join;
    } program{};
    DispatchPayload home_args{}, ticket_args{};
    const auto increment = +[](int64_t *args) {
        ++args[0];
    };
    program.ticket_call.kernel_entry = reinterpret_cast<uint64_t>(increment);
    program.home_call.kernel_entry = reinterpret_cast<uint64_t>(+[](int64_t *args) {
        auto &lane = *reinterpret_cast<LaneConfig *>(args[1]);
        args[0] += 1;
        args[2] = lane.lane_context->local.block_idx;
        args[3] = lane.lane_context->local.block_num;
        args[4] = *reinterpret_cast<uint32_t *>(args[5]);
    });
    home_args.args[1] = reinterpret_cast<int64_t>(&producer);
    home_args.args[5] = reinterpret_cast<int64_t>(&done);
    program.home_call.args_address = reinterpret_cast<uint64_t>(&home_args);
    program.ticket_call.args_address = reinterpret_cast<uint64_t>(&ticket_args);
    program.home_call.extra_offset = program.ticket_call.extra_offset = offsetof(Program, extra);
    program.ticket_call.done_add_cmd = percounter_soc_sram_add_address(reinterpret_cast<uint64_t>(&done));
    program.home_call.inline_wait = {reinterpret_cast<uint64_t>(&done) | CALENDAR_WAIT_NOTIFY, 1};
    program.blocked = {reinterpret_cast<uint64_t>(&second_input) | CALENDAR_WAIT_NOTIFY, 1};
    program.home[0] = {offsetof(Program, home_call), 0, 0, 1, 1, CALENDAR_EXEC_INLINE_WAIT};
    program.claims[0].wait_count = 1;
    program.claims[0].waits_offset = offsetof(Program, blocked);
    for (uint32_t i = 0; i < 7; ++i) {
        program.tickets[i] = {offsetof(Program, ticket_call), 0, static_cast<uint16_t>(i), 7, 0, 0};
        program.offsets[i] = offsetof(Program, claims) + i * sizeof(CalendarBlockClaim);
    }
    program.pool.rows_offset = offsetof(Program, tickets);
    program.pool.row_count = 3;
    program.pool.claim_offsets_offset = offsetof(Program, offsets);
    CalendarLane lane{};
    lane.rows_offset = offsetof(Program, home);
    lane.row_count = lane.business_end = 1;
    lane.claim_offsets_offset = offsetof(Program, home_claim);
    lane.helper_range_offset = offsetof(Program, pool);
    CalendarSyncState boundaries{};
    PercounterSsbufRegion region{};
    producer.bind_ssbuf(&region);
    const auto run = [&](auto budget) {
        return percounter_calendar_execute_lane<false, false, true, true, decltype(budget)::value>(
            producer, reinterpret_cast<const uint8_t *>(&program), sizeof(program), lane, boundaries
        );
    };
    constexpr std::integral_constant<int, 1> one{};
    constexpr std::integral_constant<int, 4> four{};
    const auto run_bounded = [&](auto budget) {
        auto result = std::async(std::launch::async, run, budget);
        if (result.wait_for(std::chrono::seconds(2)) != std::future_status::ready)
            percounter_gm_store(lifecycle, AICORE_LIFECYCLE_EXIT_BIT);
        return result.get();
    };
    // Ticket zero is blocked. Ticket one releases the Calendar row. Ticket two is also ready.
    ASSERT_TRUE(run_bounded(one));
    EXPECT_EQ(home_args.args[0], 1);
    EXPECT_EQ(home_args.args[2], 0);
    EXPECT_EQ(home_args.args[3], 1);
    EXPECT_EQ(home_args.args[4], 1);
    EXPECT_EQ(ticket_args.args[0], 2);
    EXPECT_EQ(program.claims[0].state, 0U);
    EXPECT_GE(program.claims[1].state, 2U);
    EXPECT_GE(program.claims[2].state, 2U);

    // This time the lane has reported to a MIX leader. No further ticket can be taken.
    program.home[0].mix_delta = offsetof(Program, join);
    program.join.leader_lane = 1;
    program.join.arrive[0] = program.join.arrive[1] = 1;
    program.claims[1].state = 0;
    lifecycle = AICORE_LIFECYCLE_EXIT_BIT;
    EXPECT_FALSE(run(one));
    EXPECT_EQ(region.mix.arrive[0], 1U);
    EXPECT_EQ(program.claims[1].state, 0U);
    EXPECT_EQ(ticket_args.args[0], 2);

    // Four initial misses count as four probes. The next batch takes 4, 5, 6, then wraps to 0.
    lifecycle = done = 0;
    program.home[0].mix_delta = 0;
    program.pool.row_count = 7;
    program.claims[0].waits_offset = offsetof(Program, home_call) + offsetof(CalendarDispatch, inline_wait);
    for (uint32_t i = 1; i < 4; ++i) {
        program.claims[i].state = 0;
        program.claims[i].waits_offset = offsetof(Program, blocked);
        program.claims[i].wait_count = 1;
    }
    ASSERT_TRUE(run_bounded(four));
    EXPECT_EQ(done, 4U);
    EXPECT_EQ(home_args.args[0], 2);
    EXPECT_GE(program.claims[0].state, 2U);
    for (uint32_t i = 1; i < 4; ++i)
        EXPECT_EQ(program.claims[i].state, 0U);

    // Ticket 0 becomes ready during the batch. The retirement pass picks it up after the home row.
    program.pool.row_count = 3;
    done = 0;
    for (uint32_t i = 0; i < 3; ++i)
        program.claims[i].state = 0;
    program.claims[1].wait_count = program.claims[2].wait_count = 0;
    ASSERT_TRUE(run_bounded(four));
    EXPECT_EQ(done, 3U);
    EXPECT_EQ(home_args.args[4], 2);
    EXPECT_GE(program.claims[0].state, 2U);
    EXPECT_EQ(home_args.args[0], 3);

    // Both home rows are ready. Record the number of tickets completed when each starts.
    producer.cluster_lane = 1;
    producer.cluster_count = 7;  // First vector worker starts at pool index zero.
    producer.bind_ssbuf(&region);
    program.home[0].flags |= 1;
    program.home[1] = program.home[0];
    lane.row_count = lane.business_end = 2;
    home_args.args[0] = ticket_args.args[0] = 0;
    home_args.args[1] = reinterpret_cast<int64_t>(&ticket_args);
    program.home_call.kernel_entry = reinterpret_cast<uint64_t>(+[](int64_t *args) {
        const auto &tickets = *reinterpret_cast<const DispatchPayload *>(args[1]);
        args[2 + args[0]++] = tickets.args[0];
    });
    program.pool.row_count = 7;
    for (uint32_t i = 0; i < 7; ++i) {
        program.tickets[i].flags = 1;
        program.claims[i] = {};
    }
    ASSERT_TRUE(run_bounded(four));
    EXPECT_EQ(home_args.args[0], 2);
    EXPECT_EQ(home_args.args[2], 0);
    EXPECT_EQ(home_args.args[3], 4);
    EXPECT_EQ(done, 10U);
    EXPECT_EQ(ticket_args.args[0], 7);
    for (const auto &claim : program.claims)
        EXPECT_GE(claim.state, 2U);

    // Worker 7 starts at ticket 1 in a three-ticket pool. Ticket 2 unlocks
    // ticket 1, but the one retirement lap visits only 1, 2, 0.
    lane.row_count = lane.business_end = 1;
    program.home[0].wait_count = 0;
    program.pool.row_count = 3;
    for (auto &claim : program.claims)
        claim = {};
    program.claims[1].wait_count = 1;
    program.claims[1].waits_offset = offsetof(Program, home_call) + offsetof(CalendarDispatch, inline_wait);
    done = 0;
    home_args.args[0] = ticket_args.args[0] = 0;
    ASSERT_TRUE(run_bounded(one));
    EXPECT_EQ(home_args.args[2], 0);
    EXPECT_EQ(ticket_args.args[0], 2);
    EXPECT_GE(program.claims[0].state, 2U);
    EXPECT_EQ(program.claims[1].state, 0U);
    EXPECT_GE(program.claims[2].state, 2U);
    // The ready home row publishes EXIT before an otherwise useful retirement lap.
    program.home_call.kernel_entry = reinterpret_cast<uint64_t>(+[](int64_t *args) {
        *reinterpret_cast<uint32_t *>(args[1]) = AICORE_LIFECYCLE_EXIT_BIT;
    });
    home_args.args[1] = reinterpret_cast<int64_t>(&lifecycle);
    for (auto &claim : program.claims) claim = {};
    lifecycle = done = 0;
    ticket_args.args[0] = 0;
    ASSERT_TRUE(run(one));
    EXPECT_EQ(ticket_args.args[0], 0);
    for (const auto &claim : program.claims) EXPECT_EQ(claim.state, 0U);

    // EXIT arriving during the first chunk suppresses the wrapped chunk.
    program.home_call.kernel_entry = reinterpret_cast<uint64_t>(increment);
    ticket_args.args[1] = reinterpret_cast<int64_t>(&lifecycle);
    program.ticket_call.kernel_entry = reinterpret_cast<uint64_t>(+[](int64_t *args) {
        ++args[0];
        *reinterpret_cast<uint32_t *>(args[1]) = AICORE_LIFECYCLE_EXIT_BIT;
        const auto start = get_sys_cnt_aicore();
        while (get_sys_cnt_aicore() - start < PERCOUNTER_EXIT_POLL_CYCLES) {}
    });
    lifecycle = 0;
    ASSERT_TRUE(run(one));
    EXPECT_EQ(ticket_args.args[0], 2);
    EXPECT_EQ(program.claims[0].state, 0U);
    EXPECT_GE(program.claims[1].state, 2U);
    EXPECT_GE(program.claims[2].state, 2U);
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
