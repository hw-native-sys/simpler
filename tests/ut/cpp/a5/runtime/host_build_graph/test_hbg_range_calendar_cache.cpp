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

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <tuple>
#include <vector>

#include "host/calendar_cache.h"
#include "host/calendar_image.h"
#include "scheduler/argument_replicas.h"
#include "host/graph_template.h"

namespace simpler::percounter {
namespace {

template <typename Record, typename Fields>
void expect_same_records(const std::vector<Record> &expected, const std::vector<Record> &actual, Fields fields) {
    ASSERT_EQ(expected.size(), actual.size());
    for (size_t i = 0; i < expected.size(); ++i)
        EXPECT_EQ(fields(expected[i]), fields(actual[i])) << "record " << i;
}

void expect_same_image(const RangeCalendarImage &expected, const RangeCalendarImage &actual) {
    ASSERT_EQ(expected.bytes.size(), actual.bytes.size());
    const auto mismatch = std::mismatch(expected.bytes.begin(), expected.bytes.end(), actual.bytes.begin());
    EXPECT_EQ(mismatch.first, expected.bytes.end()) << "source byte " << mismatch.first - expected.bytes.begin();
    EXPECT_EQ(expected.sample_offsets, actual.sample_offsets);
    EXPECT_EQ(expected.barrier_only_completion, actual.barrier_only_completion);
    EXPECT_EQ(expected.barrier_kinds_offset, actual.barrier_kinds_offset);
    EXPECT_EQ(expected.barrier_count, actual.barrier_count);
    EXPECT_EQ(expected.sync_widths, actual.sync_widths);
    EXPECT_EQ(expected.fanin_slot_count, actual.fanin_slot_count);
    EXPECT_EQ(expected.uses_cluster_input_share, actual.uses_cluster_input_share);
    EXPECT_EQ(expected.has_task_timing, actual.has_task_timing);
    EXPECT_EQ(expected.range_worker_end, actual.range_worker_end);
    EXPECT_EQ(expected.completion.slot_count, actual.completion.slot_count);
    expect_same_records(expected.completion.tasks, actual.completion.tasks, [](const auto &task) {
        return std::tie(task.slot, task.target, task.defer_bit);
    });
    expect_same_records(expected.waits, actual.waits, [](const auto &patch) {
        return std::tie(patch.offset, patch.kind, patch.index, patch.target);
    });
    expect_same_records(expected.dispatches, actual.dispatches, [](const auto &patch) {
        return std::tie(patch.offset, patch.global_task, patch.graph_body, patch.role, patch.replica_stride);
    });
    expect_same_records(expected.extras, actual.extras, [](const auto &patch) {
        return std::tie(patch.offset, patch.global_task, patch.graph_body);
    });
    expect_same_records(expected.fused_fanins, actual.fused_fanins, [](const auto &fanin) {
        return std::tie(fanin.producers, fanin.producer_count, fanin.slot, fanin.credits, fanin.defer_mask);
    });
}

class RangeCalendarCacheTest : public ::testing::Test {
protected:
    uint32_t clusters = 2;
    uint32_t outer_count = 8;
    std::array<std::vector<int32_t>, 8> outer_fanins{{{}, {}, {0, 1}, {2}, {3}, {3}, {4, 5}, {6}}};
    std::vector<TaskInput> outer;
    std::array<HostGraphTemplate, 2> bodies;
    std::array<GraphInvocationInput, 2> invocations{{{4, 0}, {6, 0}}};
    std::vector<CalendarPhase> phases;
    std::vector<RangeCalendarInput> inputs;
    std::array<SchedulerTaskMetadata, 8> metadata{};
    const SchedulerTaskMetadata *pmu = nullptr;
    CalendarCache cache;

    GraphPlanInput graphs() const { return {bodies.data(), bodies.size(), invocations.data(), invocations.size()}; }

    void SetUp() override {
        // The first ordinary phase has an exclusive fan-in. The repeated body
        // has a MIX barrier and a deferred sink. The ordinary tail is predicated.
        BodyTaskShape mix{7, true, false, 2, 6};
        BodyTaskShape deferred{1, false, false, 1, 1};
        deferred.may_defer = true;
        const BodyTaskShape shape[]{mix, mix, deferred};
        const int32_t offsets[]{0, 0, 1, 2};
        const int32_t fanins[]{0, 1};
        ASSERT_EQ(build_graph_template(shape, 3, offsets, fanins, 2, 6, &bodies[0]).status, TemplateStatus::OK);
        bodies[1] = bodies[0];
        rebuild_phases();
        ASSERT_EQ(phases.size(), 4U);
        for (auto &phase : phases) {
            auto plan = std::make_shared<CalendarPlan>();
            ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, plan.get(), {.stable_mix_blocks = true}));
            inputs.push_back({&phase, plan, false});
        }
        inputs[2].plan = inputs[1].plan;
    }

    void rebuild_phases() {
        outer.assign(outer_fanins.size(), TaskInput{});
        for (size_t i = 0; i < outer.size(); ++i) {
            outer[i].active_mask = 1;
            outer[i].fanin_count = static_cast<int32_t>(outer_fanins[i].size());
            outer[i].fanin_ids = outer_fanins[i].data();
        }
        outer[0].barrier_resources_available = true;
        outer[2].block_num = 2;
        outer[3].phase_anchor = true;
        outer[7].has_predicate = true;
        outer[invocations[0].shell_task_id == 4 ? 5 : 4].inline_completed = true;
        for (size_t i = 0; i < invocations.size(); ++i)
            outer[invocations[i].shell_task_id].graph_invocation = static_cast<int32_t>(i);
        ASSERT_TRUE(plan_calendar_phases(outer, graphs(), &phases));
        for (size_t i = 0; i < inputs.size(); ++i)
            inputs[i].phase = &phases.at(i);
    }

    void check_build(RangeCalendarImage &image) {
        RangeCalendarImage reference;
        ASSERT_TRUE(build_range_calendar(inputs, graphs(), outer_count, clusters, &reference, pmu));
        ASSERT_TRUE(build_cached_range_calendar(inputs, graphs(), outer_count, clusters, &image, pmu, &cache));
        expect_same_image(reference, image);
    }

    void check_miss() {
        ASSERT_FALSE(cache.range_images.empty());
        const auto previous = cache.range_images.front();
        RangeCalendarImage image;
        ASSERT_NO_FATAL_FAILURE(check_build(image));
        EXPECT_NE(previous, cache.range_images.front());
    }

    static std::vector<std::shared_ptr<const CachedRangeCalendar::PhaseTemplate>>
    templates_for_plan(const CachedRangeCalendar &entry, const CalendarPlan *plan) {
        std::vector<std::shared_ptr<const CachedRangeCalendar::PhaseTemplate>> matches;
        for (const auto &[key, value] : entry.templates) {
            if (key.plan == plan) matches.push_back(value);
        }
        return matches;
    }

    static std::shared_ptr<const CachedRangeCalendar::PhaseTemplate>
    unique_template_for_plan(const CachedRangeCalendar &entry, const CalendarPlan *plan) {
        auto matches = templates_for_plan(entry, plan);
        EXPECT_EQ(matches.size(), 1U);
        return matches.empty() ? nullptr : matches.front();
    }
};

struct BindTables {
    PercounterControl control{};
    std::array<PercounterCounter, 20> counters{};
};

void check_bind(RangeCalendarImage &reference, RangeCalendarImage &cached, uint32_t run) {
    BindTables reference_host{}, cached_host{};
    PercounterLayout layout{};
    layout.task_count = reference.completion.tasks.size();
    const uint32_t first = run % 2;
    ASSERT_LE(first + layout.task_count, reference_host.counters.size());
    layout.control_offset = offsetof(BindTables, control);
    layout.counters_offset = offsetof(BindTables, counters) + first * sizeof(PercounterCounter);
    const uint64_t base = 0x1000 + run * 0x1000;
    reference_host.control.args_dump_offset = first * 0x80;
    for (size_t id = 0; id < layout.task_count; ++id) {
        auto &counter = reference_host.counters[first + id];
        for (size_t role = 0; role < 3; ++role)
            counter.function_addresses[role] = base + 4 * id + role;
        counter.arguments_address = base + 8 * id;
        counter.predicate_address = base + 16 * id;
        counter.prefetch = {64 * run, 64, 128};
    }
    cached_host = reference_host;
    std::vector<uint64_t> notifications(reference.load<CalendarRangeHeader>(0).notify_slots_count);
    for (size_t i = 0; i < notifications.size(); ++i)
        notifications[i] = base + i * 32;
    ASSERT_TRUE(bind_range_calendar(reference, layout, &reference_host, notifications));
    ASSERT_TRUE(bind_range_calendar(cached, layout, &cached_host, notifications));
    expect_same_image(reference, cached);
    EXPECT_EQ(cached_host.control.args_dump_offset, first * 0x80U);
    for (size_t role = 0; role < 3; ++role)
        EXPECT_EQ(reference_host.control.max_sync_blocks[role], cached_host.control.max_sync_blocks[role]);
    for (size_t id = 0; id < layout.task_count; ++id) {
        const auto &a = reference_host.counters[first + id];
        const auto &b = cached_host.counters[first + id];
        EXPECT_EQ(a.completion_notify_address, b.completion_notify_address);
        EXPECT_EQ(a.completion_notify_target, b.completion_notify_target);
        EXPECT_EQ(a.calendar_defer_bit, b.calendar_defer_bit);
    }
}

TEST_F(RangeCalendarCacheTest, RebindsImmutableImagesWithCurrentNotificationsAndAddresses) {
    inputs[2].sample = true;
    pmu = metadata.data();
    phases.back().tasks.front().timing_slot = 1;
    RangeCalendarImage image;
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    ASSERT_FALSE(image.waits.empty());
    ASSERT_FALSE(image.fused_fanins.empty());
    ASSERT_GT(image.barrier_count, 0U);
    ASSERT_EQ(cache.range_images.size(), 1U);
    const auto retained = cache.range_images.front()->image;
    auto reference = image;
    check_bind(reference, image, 0);
    const auto first_bytes = image.bytes;

    rebuild_phases();
    phases.back().tasks.front().timing_slot = 1;
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    ASSERT_EQ(cache.range_images.size(), 1U);
    EXPECT_EQ(cache.range_images.front()->image, retained);
    ASSERT_TRUE(build_range_calendar(inputs, graphs(), outer_count, clusters, &reference, pmu));
    check_bind(reference, image, 1);
    EXPECT_NE(first_bytes, image.bytes);
    EXPECT_NE(retained->bytes, image.bytes);
}

TEST_F(RangeCalendarCacheTest, PlanSwitchRetainsUnchangedEmittedTemplates) {
    RangeCalendarImage image;
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    const auto initial = cache.range_images.front();
    // The first block of the second MIX kernel holds its cluster longer.
    auto replacement = std::make_shared<CalendarPlan>();
    std::vector<CalendarRowCost> costs(inputs[2].plan->rows.size());
    costs[6].occupancy_cycles = 100;
    ASSERT_TRUE(
        build_static_calendar(phases[2].tasks, clusters, costs, replacement.get(), {.stable_mix_blocks = true})
    );
    inputs[2].plan = replacement;
    ASSERT_NO_FATAL_FAILURE(check_miss());
    const auto current = cache.range_images.front();
    EXPECT_NE(initial->image->bytes, current->image->bytes);
    for (size_t i : {0U, 1U, 3U}) {
        auto plan = inputs[i].plan.get();
        EXPECT_EQ(unique_template_for_plan(*initial, plan), unique_template_for_plan(*current, plan));
    }
    EXPECT_NE(
        unique_template_for_plan(*current, replacement.get()), unique_template_for_plan(*current, inputs[1].plan.get())
    );
    inputs[2].plan = inputs[1].plan;
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    EXPECT_EQ(cache.range_images.front(), initial);
}

TEST_F(RangeCalendarCacheTest, SamplingPmuAndTaskTimingSelectMatchingImages) {
    RangeCalendarImage image;
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    const auto uninstrumented = cache.range_images.front();
    inputs[1].sample = true;
    check_miss();
    EXPECT_NE(cache.range_images.front()->image->sample_offsets[1], 0U);
    inputs[1].sample = false;
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    EXPECT_EQ(cache.range_images.front(), uninstrumented);

    pmu = metadata.data();
    check_miss();
    metadata[0].active_mask = lane_mask_from_active_mask(1);
    check_miss();
    metadata[0].kernel_ids[0] = 171;
    check_miss();
    bodies[0].tasks[0].kernel_ids[2] = 63;
    check_miss();
    metadata[0].kernel_ids[0] = UINT16_MAX;
    EXPECT_FALSE(build_cached_range_calendar(inputs, graphs(), outer_count, clusters, &image, pmu, &cache));
    metadata[0].kernel_ids[0] = 171;
    phases[0].tasks[0].timing_slot = 3;
    check_miss();
    EXPECT_TRUE(cache.range_images.front()->image->has_task_timing);
}

TEST_F(RangeCalendarCacheTest, RedundantOuterDependencyHitsWhileIntraPhaseChangeReusesOtherTemplates) {
    RangeCalendarImage image;
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    const auto initial = cache.range_images.front();
    // A redundant inter-phase edge on the tail leaves every phase input and the assembled image unchanged.
    outer_fanins.back() = {4, 6};
    rebuild_phases();
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    EXPECT_EQ(initial, cache.range_images.front());

    // Changing an intra-phase dependency in phase 0 misses the full image while reusing unchanged phase templates.
    outer_fanins[3] = {0, 2};
    rebuild_phases();
    ASSERT_NO_FATAL_FAILURE(check_miss());
    const auto current = cache.range_images.front();
    for (size_t i : {1U, 3U}) {
        auto plan = inputs[i].plan.get();
        EXPECT_EQ(unique_template_for_plan(*initial, plan), unique_template_for_plan(*current, plan));
    }
    EXPECT_NE(
        unique_template_for_plan(*initial, inputs[0].plan.get()),
        unique_template_for_plan(*current, inputs[0].plan.get())
    );
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    EXPECT_EQ(current, cache.range_images.front());
}

TEST_F(RangeCalendarCacheTest, InvocationMappingAndPhysicalTaskNumberingSelectMatchingImages) {
    RangeCalendarImage image;
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    invocations[0].shell_task_id = 5;
    rebuild_phases();
    check_miss();
    invocations[1].template_index = 1;
    check_miss();
    bodies[1].tasks[1].prefetch = {512, 256, 192};
    check_miss();
    ++outer_count;
    check_miss();
    // A different cluster count also invalidates the old placement.
    EXPECT_FALSE(build_cached_range_calendar(inputs, graphs(), outer_count, clusters + 1, &image, pmu, &cache));
    ++clusters;
    for (auto &input : inputs) {
        auto plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(input.phase->tasks, clusters, {}, plan.get()));
        input.plan = plan;
    }
    check_miss();
}

TEST_F(RangeCalendarCacheTest, ChangingBodySizeMovesLaterInvocationWithoutReplacingItsTemplate) {
    invocations[1].template_index = 1;
    RangeCalendarImage image;
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    auto second_template = unique_template_for_plan(*cache.range_images.front(), inputs[2].plan.get());
    const auto old_body_size = bodies[0].tasks.size();
    // Appending a consumer turns the deferred sink into an internal task.
    auto &first = bodies[0];
    first.tasks.back().sink = false;
    auto last = first.tasks.back();
    last.may_defer = false;
    last.sink = true;
    first.tasks.push_back(last);
    first.fanin_indices.push_back(static_cast<int32_t>(old_body_size - 1));
    first.fanin_offsets.push_back(static_cast<int32_t>(first.fanin_indices.size()));
    ++first.executable_blocks;
    rebuild_phases();
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[1].tasks, clusters, {}, plan.get(), {.stable_mix_blocks = true}));
    inputs[1].plan = plan;
    ASSERT_NO_FATAL_FAILURE(check_miss());
    const auto current = cache.range_images.front();
    EXPECT_EQ(unique_template_for_plan(*current, inputs[2].plan.get()), second_template);
    const size_t second_phase = phases.front().tasks.size() + first.tasks.size();
    EXPECT_EQ(current->image->extras.at(second_phase).global_task, outer_count + old_body_size + 1);
}

TEST_F(RangeCalendarCacheTest, SingleGraphKeepsLeadingAndTrailingPhaseBoundaries) {
    const GraphInvocationInput invocation{0, 0};
    const GraphPlanInput single{bodies.data(), 1, &invocation, 1};
    const std::vector<RangeCalendarInput> selected{inputs[1]};
    RangeCalendarImage reference;
    ASSERT_TRUE(build_range_calendar(selected, single, 1, clusters, &reference));
    ASSERT_EQ(reference.load<CalendarRangeHeader>(0).boundary_count, 2U);
    for (uint32_t run = 0; run < 2; ++run) {
        RangeCalendarImage actual;
        ASSERT_TRUE(build_cached_range_calendar(selected, single, 1, clusters, &actual, nullptr, &cache));
        expect_same_image(reference, actual);
        auto bound = reference;
        check_bind(bound, actual, run);
    }
    EXPECT_EQ(cache.range_images.size(), 1U);
}

TEST_F(RangeCalendarCacheTest, FlatPreparedCalendarRebindsEachLease) {
    auto plan = std::make_shared<CalendarPlan>(*inputs[0].plan);
    auto prefix = std::make_shared<range_calendar_detail::PreparedOrdinaryCalendar>();
    ASSERT_TRUE(range_calendar_detail::prepare_ordinary_calendar(phases[0], *plan, clusters, *prefix));
    plan->prepared = prefix;
    const uint32_t count = phases[0].tasks.size();
    for (uint32_t run = 0; run < 2; ++run) {
        RangeCalendarImage reference, actual;
        const bool sample = run != 0;
        const auto *pmu_tasks = sample ? metadata.data() : nullptr;
        ASSERT_TRUE(
            build_range_calendar({{&phases[0], inputs[0].plan, sample}}, {}, count, clusters, &reference, pmu_tasks)
        );
        ASSERT_TRUE(
            build_cached_range_calendar({{&phases[0], plan, sample}}, {}, count, clusters, &actual, pmu_tasks, &cache)
        );
        expect_same_image(reference, actual);
        check_bind(reference, actual, run);
    }
    EXPECT_TRUE(cache.range_images.empty());
}

TEST_F(RangeCalendarCacheTest, ChangedPhaseExitAndMembershipSelectMatchingImages) {
    RangeCalendarImage image;
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    phases.back().tasks.front().may_defer = true;
    check_miss();
    phases[0].allow_cross_group_handoffs = false;
    check_miss();
    // Two independent ordinary producers exchange physical task IDs under
    // another phase placement, with the same local plan and dependency table.
    std::swap(phases[0].task_ids[0], phases[0].task_ids[1]);
    check_miss();
    phases[0].fanins[3].clear();
    calendar_phase_detail::bind_fanins(phases[0]);
    check_miss();
}

TEST_F(RangeCalendarCacheTest, EvictsLeastRecentlyUsedImages) {
    RangeCalendarImage image;
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    const std::weak_ptr<const RangeCalendarImage> first = cache.range_images.front()->image;
    const uint32_t initial_count = outer_count;
    for (size_t i = 1; i < CalendarCache::max_range_images; ++i) {
        ++outer_count;
        ASSERT_NO_FATAL_FAILURE(check_build(image));
    }
    ASSERT_EQ(cache.range_images.size(), CalendarCache::max_range_images);
    EXPECT_EQ(first.lock(), cache.range_images.back()->image);
    outer_count = initial_count;
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    ASSERT_EQ(first.lock(), cache.range_images.front()->image);
    const std::weak_ptr<const RangeCalendarImage> oldest = cache.range_images.back()->image;
    for (size_t i = CalendarCache::max_range_images; i < CalendarCache::max_range_images * 3; ++i) {
        outer_count = initial_count + i;
        ASSERT_NO_FATAL_FAILURE(check_build(image));
        ASSERT_EQ(cache.range_images.size(), CalendarCache::max_range_images);
        EXPECT_TRUE(oldest.expired());
    }
    EXPECT_TRUE(first.expired());
}

TEST_F(RangeCalendarCacheTest, ConcurrentBuildersAndBindersShareImmutableSources) {
    constexpr unsigned workers = 4;
    std::atomic<unsigned> ready{0};
    std::array<std::thread, workers> threads;
    for (unsigned i = 0; i < workers; ++i) {
        threads[i] = std::thread([&, i] {
            ++ready;
            while (ready.load() < workers)
                std::this_thread::yield();
            for (uint32_t round = 0; round < 8; ++round) {
                auto selected = inputs;
                selected[1].sample = round % 2 == 1;
                RangeCalendarImage reference, cached;
                ASSERT_TRUE(build_range_calendar(selected, graphs(), outer_count, clusters, &reference));
                ASSERT_TRUE(
                    build_cached_range_calendar(selected, graphs(), outer_count, clusters, &cached, nullptr, &cache)
                );
                check_bind(reference, cached, i * 8 + round);
            }
        });
    }
    for (auto &thread : threads)
        thread.join();
    EXPECT_EQ(cache.range_images.size(), 2U);
}

TEST_F(RangeCalendarCacheTest, SamePlanWithDifferentPhaseShapesEmitsDistinctBarrierTemplates) {
    // Two untimed phases sharing the same CalendarPlan but differing in MIX
    // entry-barrier eligibility (barrier_resources_available) must emit distinct
    // templates in both uncached and cached assembly.
    BodyTaskShape cube{1, false, false, 2, 2};
    BodyTaskShape vec{2, true, false, 4, 4};
    BodyTaskShape mix{7, true, false, 2, 6};
    const BodyTaskShape body_shape[]{cube, vec, mix};
    const int32_t body_offsets[]{0, 0, 1, 3};
    const int32_t body_fanins[]{0, 0, 1};
    ASSERT_EQ(
        build_graph_template(body_shape, 3, body_offsets, body_fanins, 3, 6, &bodies[0]).status, TemplateStatus::OK
    );
    bodies[1] = bodies[0];
    invocations[1].template_index = 1;

    rebuild_phases();
    ASSERT_EQ(phases.size(), 4U);
    phases[1].tasks[1].barrier_resources_available = true;
    phases[1].tasks[2].barrier_resources_available = true;
    phases[2].tasks[1].barrier_resources_available = false;
    phases[2].tasks[2].barrier_resources_available = false;

    auto shared_body_plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(
        build_static_calendar(phases[1].tasks, clusters, {}, shared_body_plan.get(), {.stable_mix_blocks = true})
    );
    inputs[1].plan = shared_body_plan;
    inputs[2].plan = shared_body_plan;

    RangeCalendarImage uncached, cached;
    ASSERT_TRUE(build_range_calendar(inputs, graphs(), outer_count, clusters, &uncached, pmu));
    ASSERT_TRUE(build_cached_range_calendar(inputs, graphs(), outer_count, clusters, &cached, pmu, &cache));
    expect_same_image(uncached, cached);

    ASSERT_EQ(cache.range_images.size(), 1U);
    const auto plan_templates = templates_for_plan(*cache.range_images.front(), shared_body_plan.get());
    ASSERT_EQ(plan_templates.size(), 2U);
    EXPECT_NE(plan_templates[0], plan_templates[1]);

    const uint32_t phase1_mix_global = outer_count + 2;
    const uint32_t phase2_mix_global = outer_count + static_cast<uint32_t>(bodies[0].tasks.size()) + 2;
    for (const RangeCalendarImage *img : {&uncached, &cached}) {
        const auto header = img->load<CalendarRangeHeader>(0);
        uint32_t phase1_rows_offset = 0;
        uint32_t phase2_rows_offset = 0;
        size_t phase1_checked = 0;
        size_t phase2_checked = 0;
        size_t phase2_waits = 0;
        for (uint32_t r = 0; r < header.range_count; ++r) {
            const auto range = img->load<CalendarRange>(header.range_offset + r * sizeof(CalendarRange));
            for (uint32_t i = 0; i < range.row_count; ++i) {
                const auto row = img->load<CalendarExecutionRow>(range.rows_offset + i * sizeof(CalendarExecutionRow));
                if ((row.flags & CALENDAR_EXEC_CONTROL) != 0) continue;
                const auto dispatch = img->load<CalendarDispatch>(
                    range.binding_offset + calendar_dispatch_offset(row.dispatch_and_barriers)
                );
                if (dispatch.profile_task_id == phase1_mix_global) {
                    phase1_rows_offset = range.rows_offset;
                    EXPECT_NE(row.flags & CALENDAR_EXEC_BARRIER_RECEIVE, 0U);
                    EXPECT_EQ(row.mix_delta, 0U);
                    EXPECT_EQ(row.wait_count, 0U);
                    ++phase1_checked;
                } else if (dispatch.profile_task_id == phase2_mix_global) {
                    phase2_rows_offset = range.rows_offset;
                    EXPECT_EQ(row.flags & CALENDAR_EXEC_BARRIER_RECEIVE, 0U);
                    EXPECT_NE(row.mix_delta, 0U);
                    if (row.wait_count != 0) ++phase2_waits;
                    ++phase2_checked;
                }
            }
        }
        EXPECT_EQ(phase1_checked, 3 * clusters);
        EXPECT_EQ(phase2_checked, 3 * clusters);
        EXPECT_GT(phase2_waits, 0U);
        EXPECT_NE(phase1_rows_offset, phase2_rows_offset);
        EXPECT_FALSE(img->has_task_timing);
    }
}

TEST_F(RangeCalendarCacheTest, RunWideTaskTimingDisablesEntryBarriersAcrossAllPhasesInBothOrders) {
    // AICore disables hardware entry barriers across the entire run whenever any
    // task has a timing slot. Verify that Host matches that run-wide mode in both
    // cached and uncached assembly across all-untimed, [untimed, timed], and
    // [timed, untimed] runs (both cold builds and warm cache hits).
    BodyTaskShape cube{1, false, false, 2, 2};
    BodyTaskShape vec{2, true, false, 4, 4};
    BodyTaskShape mix{7, true, false, 2, 6};
    const BodyTaskShape body_shape[]{cube, vec, mix};
    const int32_t body_offsets[]{0, 0, 1, 3};
    const int32_t body_fanins[]{0, 0, 1};
    ASSERT_EQ(
        build_graph_template(body_shape, 3, body_offsets, body_fanins, 3, 6, &bodies[0]).status, TemplateStatus::OK
    );
    bodies[1] = bodies[0];
    invocations[1].template_index = 1;

    rebuild_phases();
    ASSERT_EQ(phases.size(), 4U);
    phases[1].tasks[1].barrier_resources_available = true;
    phases[1].tasks[2].barrier_resources_available = true;
    phases[2].tasks[1].barrier_resources_available = true;
    phases[2].tasks[2].barrier_resources_available = true;

    auto shared_body_plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(
        build_static_calendar(phases[1].tasks, clusters, {}, shared_body_plan.get(), {.stable_mix_blocks = true})
    );
    inputs[1].plan = shared_body_plan;
    inputs[2].plan = shared_body_plan;

    constexpr int32_t timing_slot = NUM_TASK_TIMING_SLOTS - 1;
    const uint32_t phase1_mix_global = outer_count + 2;
    const uint32_t phase2_mix_global = outer_count + static_cast<uint32_t>(bodies[0].tasks.size()) + 2;

    struct MixPhaseSummary {
        size_t rows{0};
        size_t entry_barriers{0};
        size_t software_mix_sync{0};
        size_t software_waits{0};
        int32_t timing_slot{TASK_TIMING_SLOT_NONE};
    };
    const auto inspect_mix_phase = [&](const RangeCalendarImage &img, uint32_t target_global) {
        MixPhaseSummary summary{};
        const auto header = img.load<CalendarRangeHeader>(0);
        for (uint32_t r = 0; r < header.range_count; ++r) {
            const auto range = img.load<CalendarRange>(header.range_offset + r * sizeof(CalendarRange));
            for (uint32_t i = 0; i < range.row_count; ++i) {
                const auto row = img.load<CalendarExecutionRow>(range.rows_offset + i * sizeof(CalendarExecutionRow));
                if ((row.flags & CALENDAR_EXEC_CONTROL) != 0) continue;
                const auto dispatch = img.load<CalendarDispatch>(
                    range.binding_offset + calendar_dispatch_offset(row.dispatch_and_barriers)
                );
                if (dispatch.profile_task_id != target_global) continue;
                const auto extra = img.load<CalendarExecutionExtra>(dispatch.extra_offset);
                if (summary.rows == 0) summary.timing_slot = extra.timing_slot;
                else EXPECT_EQ(extra.timing_slot, summary.timing_slot);
                if ((row.flags & CALENDAR_EXEC_BARRIER_RECEIVE) != 0) ++summary.entry_barriers;
                if (row.mix_delta != 0) ++summary.software_mix_sync;
                if (row.wait_count != 0) ++summary.software_waits;
                ++summary.rows;
            }
        }
        return summary;
    };

    const auto check_run = [&](int32_t slot1, int32_t slot2, bool expect_timing) {
        bodies[0].tasks[2].timing_slot = slot1;
        bodies[1].tasks[2].timing_slot = slot2;
        phases[1].tasks[2].timing_slot = slot1;
        phases[2].tasks[2].timing_slot = slot2;

        // Run twice: first build may be cold (against existing cache entries), second is a warm hit.
        for (int pass = 0; pass < 2; ++pass) {
            RangeCalendarImage uncached, cached;
            ASSERT_TRUE(build_range_calendar(inputs, graphs(), outer_count, clusters, &uncached, pmu));
            ASSERT_TRUE(build_cached_range_calendar(inputs, graphs(), outer_count, clusters, &cached, pmu, &cache));
            expect_same_image(uncached, cached);

            for (const RangeCalendarImage *img : {&uncached, &cached}) {
                EXPECT_EQ(img->has_task_timing, expect_timing);
                const auto p1 = inspect_mix_phase(*img, phase1_mix_global);
                const auto p2 = inspect_mix_phase(*img, phase2_mix_global);
                EXPECT_EQ(p1.rows, 3 * clusters);
                EXPECT_EQ(p2.rows, 3 * clusters);
                EXPECT_EQ(p1.timing_slot, slot1);
                EXPECT_EQ(p2.timing_slot, slot2);
                if (expect_timing) {
                    EXPECT_EQ(p1.entry_barriers, 0U);
                    EXPECT_EQ(p2.entry_barriers, 0U);
                    EXPECT_EQ(p1.software_mix_sync, 3 * clusters);
                    EXPECT_EQ(p2.software_mix_sync, 3 * clusters);
                    EXPECT_GT(p1.software_waits, 0U);
                    EXPECT_GT(p2.software_waits, 0U);
                } else {
                    EXPECT_EQ(p1.entry_barriers, 3 * clusters);
                    EXPECT_EQ(p2.entry_barriers, 3 * clusters);
                    EXPECT_EQ(p1.software_mix_sync, 0U);
                    EXPECT_EQ(p2.software_mix_sync, 0U);
                    EXPECT_EQ(p1.software_waits, 0U);
                    EXPECT_EQ(p2.software_waits, 0U);
                }
            }
        }
    };

    // 1. All-untimed run populates the cache with an entry-barrier template for shared_body_plan.
    ASSERT_NO_FATAL_FAILURE(check_run(TASK_TIMING_SLOT_NONE, TASK_TIMING_SLOT_NONE, false));
    ASSERT_EQ(cache.range_images.size(), 1U);
    const auto untimed_templates = templates_for_plan(*cache.range_images.front(), shared_body_plan.get());
    ASSERT_EQ(untimed_templates.size(), 1U);

    // 2. Mixed [untimed, timed] must NOT reuse the entry-barrier template for its untimed phase.
    ASSERT_NO_FATAL_FAILURE(check_run(TASK_TIMING_SLOT_NONE, timing_slot, true));
    ASSERT_EQ(cache.range_images.size(), 2U);
    const auto mixed_ut_templates = templates_for_plan(*cache.range_images.front(), shared_body_plan.get());
    ASSERT_EQ(mixed_ut_templates.size(), 2U);
    EXPECT_NE(mixed_ut_templates[0], untimed_templates[0]);
    EXPECT_NE(mixed_ut_templates[1], untimed_templates[0]);

    // 3. Mixed [timed, untimed] (reversed phase order) must also suppress entry barriers on both phases
    //    and reuse the non-entry-barrier templates from [untimed, timed].
    ASSERT_NO_FATAL_FAILURE(check_run(timing_slot, TASK_TIMING_SLOT_NONE, true));
    ASSERT_EQ(cache.range_images.size(), 3U);
    const auto mixed_tu_templates = templates_for_plan(*cache.range_images.front(), shared_body_plan.get());
    EXPECT_EQ(mixed_tu_templates, mixed_ut_templates);

    // 4. All-untimed run again still hits the cached entry-barrier image.
    ASSERT_NO_FATAL_FAILURE(check_run(TASK_TIMING_SLOT_NONE, TASK_TIMING_SLOT_NONE, false));
    ASSERT_EQ(cache.range_images.size(), 3U);
}

TEST_F(RangeCalendarCacheTest, EphemeralPlanSkipsFullImageCacheWhileReusingStablePhaseTemplates) {
    // 1. Cold cache with an ephemeral plan (e.g., CalendarFeedbackMode::Disabled without a published plan)
    //    must not accumulate un-reusable range images.
    for (size_t i = 0; i < CalendarCache::max_range_images + 4; ++i) {
        auto ephemeral_inputs = inputs;
        auto ephemeral_plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(
            build_static_calendar(phases[2].tasks, clusters, {}, ephemeral_plan.get(), {.stable_mix_blocks = true})
        );
        ephemeral_inputs[2].plan = std::move(ephemeral_plan);
        ephemeral_inputs[2].cacheable = false;

        RangeCalendarImage reference, actual;
        ASSERT_TRUE(build_range_calendar(ephemeral_inputs, graphs(), outer_count, clusters, &reference, pmu));
        ASSERT_TRUE(
            build_cached_range_calendar(ephemeral_inputs, graphs(), outer_count, clusters, &actual, pmu, &cache)
        );
        expect_same_image(reference, actual);
        EXPECT_TRUE(cache.range_images.empty());
    }

    // 2. Warm the cache with reusable (published/training) plans, then run ephemeral-plan binds.
    //    The warm image must remain resident and un-evicted, and subsequent reusable binds still hit it.
    RangeCalendarImage warm_image;
    ASSERT_NO_FATAL_FAILURE(check_build(warm_image));
    ASSERT_EQ(cache.range_images.size(), 1U);
    const auto warm = cache.range_images.front();

    for (size_t i = 0; i < CalendarCache::max_range_images + 4; ++i) {
        auto ephemeral_inputs = inputs;
        auto ephemeral_plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(
            build_static_calendar(phases[2].tasks, clusters, {}, ephemeral_plan.get(), {.stable_mix_blocks = true})
        );
        ephemeral_inputs[2].plan = std::move(ephemeral_plan);
        ephemeral_inputs[2].cacheable = false;

        RangeCalendarImage reference, actual;
        ASSERT_TRUE(build_range_calendar(ephemeral_inputs, graphs(), outer_count, clusters, &reference, pmu));
        ASSERT_TRUE(
            build_cached_range_calendar(ephemeral_inputs, graphs(), outer_count, clusters, &actual, pmu, &cache)
        );
        expect_same_image(reference, actual);
        ASSERT_EQ(cache.range_images.size(), 1U);
        EXPECT_EQ(cache.range_images.front(), warm);
    }

    RangeCalendarImage after_image;
    ASSERT_NO_FATAL_FAILURE(check_build(after_image));
    ASSERT_EQ(cache.range_images.size(), 1U);
    EXPECT_EQ(cache.range_images.front(), warm);
}

TEST_F(RangeCalendarCacheTest, NonZeroArgumentReplicaBaseRebindsAllReplicasDeterministically) {
    RangeCalendarImage uncached0, cached0;
    ASSERT_TRUE(build_range_calendar(inputs, graphs(), outer_count, clusters, &uncached0, pmu));
    ASSERT_TRUE(build_cached_range_calendar(inputs, graphs(), outer_count, clusters, &cached0, pmu, &cache));
    ASSERT_EQ(cache.range_images.size(), 1U);
    const auto retained = cache.range_images.front()->image;

    for (uint32_t run = 0; run < 2; ++run) {
        RangeCalendarImage reference, actual;
        ASSERT_TRUE(build_range_calendar(inputs, graphs(), outer_count, clusters, &reference, pmu));
        ASSERT_TRUE(build_cached_range_calendar(inputs, graphs(), outer_count, clusters, &actual, pmu, &cache));
        EXPECT_EQ(cache.range_images.front()->image, retained);

        BindTables reference_host{}, actual_host{};
        PercounterLayout layout{};
        layout.task_count = reference.completion.tasks.size();
        ASSERT_LE(layout.task_count, reference_host.counters.size());
        layout.control_offset = offsetof(BindTables, control);
        layout.counters_offset = offsetof(BindTables, counters);
        const uint64_t base = 0x10000 + run * 0x10000;
        for (size_t id = 0; id < layout.task_count; ++id) {
            auto &counter = reference_host.counters[id];
            for (size_t role = 0; role < 3; ++role)
                counter.function_addresses[role] = base + 0x100 + 4 * id + role;
            counter.arguments_address = base + 0x1000 + 64 * id;
            counter.argument_replica_base = base + 0x4000 + 0x400 * id;
            counter.predicate_address = base + 0x8000 + 16 * id;
            counter.prefetch = {128 + 64 * run, 128, 64};
        }
        actual_host = reference_host;
        std::vector<uint64_t> notifications(reference.load<CalendarRangeHeader>(0).notify_slots_count);
        for (size_t i = 0; i < notifications.size(); ++i)
            notifications[i] = base + 0xc000 + i * 32;

        ASSERT_TRUE(bind_range_calendar(reference, layout, &reference_host, notifications));
        ASSERT_TRUE(bind_range_calendar(actual, layout, &actual_host, notifications));
        expect_same_image(reference, actual);

        bool checked_ordinary = false;
        const uint8_t zero_pad[4]{};
        for (const auto &patch : actual.dispatches) {
            if (patch.graph_body) continue;
            checked_ordinary = true;
            const auto &counter = actual_host.counters[patch.global_task];
            const auto base_record = actual.load<CalendarDispatch>(patch.offset);
            EXPECT_EQ(base_record.args_address, counter.arguments_address);
            EXPECT_EQ(base_record.prefetch_word, calendar_argument_prefetch_word(counter.prefetch));
            EXPECT_EQ(
                std::memcmp(
                    actual.bytes.data() + patch.offset + offsetof(CalendarDispatch, profile_task_id) + sizeof(uint32_t),
                    zero_pad, sizeof(zero_pad)
                ),
                0
            );
            auto expected_replica_prefetch = counter.prefetch;
            expected_replica_prefetch.tensor_distance = expected_replica_prefetch.tensor_bytes;
            const uint64_t expected_prefetch_word = calendar_argument_prefetch_word(expected_replica_prefetch);
            const uint32_t copy_bytes =
                calendar_argument_copy_bytes(counter.prefetch.tensor_bytes / sizeof(simpler::hbg::Tensor));
            for (uint32_t replica = 1; replica < CALENDAR_DISPATCH_REPLICAS; ++replica) {
                const uint32_t offset = patch.offset + replica * patch.replica_stride;
                const auto rep = actual.load<CalendarDispatch>(offset);
                EXPECT_EQ(rep.kernel_entry, base_record.kernel_entry);
                EXPECT_EQ(rep.done_add_cmd, base_record.done_add_cmd);
                EXPECT_EQ(rep.prefetch_word, expected_prefetch_word);
                EXPECT_EQ(
                    rep.args_address,
                    counter.argument_replica_base + counter.prefetch.tensor_bytes + (replica - 1) * copy_bytes
                );
                EXPECT_EQ(
                    std::memcmp(
                        actual.bytes.data() + offset + offsetof(CalendarDispatch, profile_task_id) + sizeof(uint32_t),
                        zero_pad, sizeof(zero_pad)
                    ),
                    0
                );
            }
        }
        EXPECT_TRUE(checked_ordinary);
    }
}

}  // namespace
}  // namespace simpler::percounter
