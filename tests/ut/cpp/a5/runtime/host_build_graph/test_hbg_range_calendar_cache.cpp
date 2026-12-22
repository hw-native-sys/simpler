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
#include <future>
#include <memory>
#include <thread>
#include <tuple>
#include <vector>

#include "host/calendar_cache.h"
#include "host/calendar_phase_placement.h"
#include "host/calendar_protocol_score.h"
#include "host/calendar_image.h"
#include "scheduler/argument_replicas.h"
#include "scheduler/calendar_lane_assembly.h"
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
    EXPECT_EQ(expected.exclusive_urma_task_count, actual.exclusive_urma_task_count);
    EXPECT_EQ(expected.sync_widths, actual.sync_widths);
    EXPECT_EQ(expected.fanin_slot_count, actual.fanin_slot_count);
    EXPECT_EQ(expected.completion_slot_remap, actual.completion_slot_remap);
    EXPECT_EQ(expected.fanin_slot_remap, actual.fanin_slot_remap);
    expect_same_records(expected.invocation_notify_resets, actual.invocation_notify_resets, [](const auto &range) {
        return std::tie(range.begin, range.end);
    });
    EXPECT_EQ(expected.uses_cluster_input_share, actual.uses_cluster_input_share);
    EXPECT_EQ(expected.has_task_timing, actual.has_task_timing);
    EXPECT_EQ(expected.range_worker_end, actual.range_worker_end);
    EXPECT_EQ(expected.completion.slot_count, actual.completion.slot_count);
    expect_same_records(expected.completion.tasks, actual.completion.tasks, [](const auto &task) {
        return std::tie(task.slot, task.target, task.defer_bit);
    });
    expect_same_records(expected.waits, actual.waits, [](const auto &patch) {
        return std::tie(patch.offset, patch.kind, patch.index, patch.target, patch.inlined);
    });
    expect_same_records(expected.dispatches, actual.dispatches, [](const auto &patch) {
        return std::tie(
            patch.offset, patch.global_task, patch.graph_body, patch.role, patch.replica_stride, patch.inline_wait_index
        );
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
    uint64_t outer_plan_uid = next_calendar_plan_uid();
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
        ASSERT_TRUE(
            build_cached_range_calendar(inputs, graphs(), outer_count, clusters, &image, pmu, &cache, outer_plan_uid)
        );
        expect_same_image(reference, image);
    }

    void check_planning_calls(RangeCalendarImage &image, uint64_t expected) {
        using namespace range_calendar_detail;
        const auto barriers = barrier_planning_call_counter().load();
        const auto waits = paced_wait_planning_call_counter().load();
        ASSERT_TRUE(
            build_cached_range_calendar(inputs, graphs(), outer_count, clusters, &image, pmu, &cache, outer_plan_uid)
        );
        EXPECT_EQ(barrier_planning_call_counter().load() - barriers, expected);
        EXPECT_EQ(paced_wait_planning_call_counter().load() - waits, expected);
    }

    void replan_phase(size_t index) {
        auto plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(
            build_static_calendar(phases.at(index).tasks, clusters, {}, plan.get(), {.stable_mix_blocks = true})
        );
        inputs.at(index).plan = std::move(plan);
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
            if (plan != nullptr && key.plan_uid == plan->plan_uid) matches.push_back(value);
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

TEST_F(RangeCalendarCacheTest, RepeatedGraphSinksDrainAtEachPhaseExit) {
    BodyTaskShape sink{2, false, false, 1, 1};
    sink.may_defer = true;
    const int32_t offsets[]{0, 0};
    ASSERT_EQ(
        build_graph_template(&sink, 1, offsets, nullptr, 0, clusters * PLATFORM_CORES_PER_BLOCKDIM, &bodies[0]).status,
        TemplateStatus::OK
    );
    rebuild_phases();
    for (size_t i = 0; i < phases.size(); ++i) {
        auto plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phases[i].tasks, clusters, {}, plan.get()));
        inputs[i] = {&phases[i], plan, false};
    }
    std::shared_ptr<const RangeCalendarImage> retained;
    for (int i = 0; i < 2; ++i) {
        RangeCalendarImage image;
        ASSERT_NO_FATAL_FAILURE(check_build(image));
        ASSERT_EQ(cache.range_images.size(), 1U);
        if (i == 0) retained = cache.range_images.front()->image;
        ASSERT_TRUE(retained);
        ASSERT_EQ(cache.range_images.front()->image, retained);
        EXPECT_EQ(image.exclusive_urma_task_count, 2U);
        unsigned sinks = 0;
        for (const auto &extra : image.extras) {
            if (!extra.graph_body) continue;
            ++sinks;
            EXPECT_EQ(
                image.load<CalendarExecutionExtra>(extra.offset).may_defer,
                CALENDAR_MAY_DEFER | CALENDAR_MAY_DEFER_EXCLUSIVE_URMA_ROW
            );
            EXPECT_FALSE(image.barrier_only_completion[extra.global_task]);
            EXPECT_TRUE(std::any_of(image.waits.begin(), image.waits.end(), [&](const auto &wait) {
                return wait.kind == RangeCalendarImage::WaitKind::COMPLETION && wait.index == extra.global_task;
            }));
        }
        EXPECT_EQ(sinks, 2U);

        const auto header = image.load<CalendarRangeHeader>(0);
        image.bytes.resize(header.execution_bytes);
        std::array<unsigned, 2> exits{};
        for (uint32_t worker = 0; worker < header.worker_count; ++worker) {
            ASSERT_TRUE(assemble_calendar_lane(reinterpret_cast<uint8_t *>(image.bytes.data()), header, worker));
            const auto lane = image.load<CalendarLane>(header.lanes_offset + worker * sizeof(CalendarLane));
            for (uint32_t j = 0; j < lane.row_count; ++j) {
                const auto row = image.load<CalendarExecutionRow>(lane.rows_offset + j * sizeof(CalendarExecutionRow));
                if (!calendar_row_is_sync_all(row.flags) || row.wait_count == 0) continue;
                ASSERT_GT(row.mix_delta, 0U);
                const auto invocation = phases.at(row.mix_delta - 1).invocation;
                if (invocation < 0) continue;
                ++exits.at(invocation);
                ASSERT_EQ(row.wait_count, 1U);
                EXPECT_TRUE(std::any_of(image.waits.begin(), image.waits.end(), [&](const auto &wait) {
                    return wait.offset == row.dispatch_and_barriers &&
                           wait.kind == RangeCalendarImage::WaitKind::COMPLETION &&
                           wait.index == outer_count + invocation;
                }));
            }
        }
        EXPECT_EQ(exits, (std::array<unsigned, 2>{1, 1}));
    }
}

struct BindTables {
    PercounterControl control{};
    std::array<PercounterCounter, 20> counters{};
    std::array<PercounterGraphInvocation, 4> graph_invocations{};
};

void check_bind(RangeCalendarImage &reference, RangeCalendarImage &cached, uint32_t run) {
    BindTables reference_host{}, cached_host{};
    PercounterLayout layout{};
    layout.task_count = reference.completion.tasks.size();
    const uint32_t first = run % 2;
    ASSERT_LE(first + layout.task_count, reference_host.counters.size());
    layout.control_offset = offsetof(BindTables, control);
    layout.counters_offset = offsetof(BindTables, counters) + first * sizeof(PercounterCounter);
    if (!reference.invocation_notify_resets.empty()) {
        ASSERT_LE(reference.invocation_notify_resets.size(), reference_host.graph_invocations.size());
        layout.graph_invocation_count = reference.invocation_notify_resets.size();
        layout.graph_invocations_offset = offsetof(BindTables, graph_invocations);
    }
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
    for (size_t rank = 0; rank < layout.graph_invocation_count; ++rank) {
        const auto &a = reference_host.graph_invocations[rank];
        const auto &b = cached_host.graph_invocations[rank];
        EXPECT_EQ(a.notify_reset_begin, b.notify_reset_begin);
        EXPECT_EQ(a.notify_reset_end, b.notify_reset_end);
    }
}

TEST_F(RangeCalendarCacheTest, RejectsDifferentTaskCountsBeforeCopyingOrReusingATemplate) {
    RangeCalendarImage image;
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    ASSERT_EQ(cache.range_images.size(), 1U);
    const auto original = cache.range_images.front();
    const auto build = [&](uint32_t count, uint64_t uid, RangeCalendarImage &out) {
        return build_cached_range_calendar(inputs, graphs(), count, clusters, &out, pmu, &cache, uid);
    };
    RangeCalendarImage rejected;
    // Different outer storage size, even though every phase still fits its plan.
    ASSERT_FALSE(build(outer_count + 1, outer_plan_uid, rejected));
    EXPECT_TRUE(rejected.bytes.empty());
    ASSERT_TRUE(build(outer_count, outer_plan_uid + 1, image));
    ASSERT_EQ(cache.range_images.size(), 2U);
    ASSERT_NE(cache.range_images.front(), original);
    ASSERT_FALSE(build(outer_count + 1, outer_plan_uid, rejected));
    EXPECT_TRUE(rejected.bytes.empty());

    // Inline completion reduces the first phase's task count without shrinking the outer table.
    outer[0].inline_completed = true;
    ASSERT_TRUE(plan_calendar_phases(outer, graphs(), &phases));
    ASSERT_EQ(phases.size(), inputs.size());
    for (size_t i = 0; i < phases.size(); ++i)
        inputs[i].phase = &phases[i];
    ASSERT_FALSE(inputs[0].plan->waits.has_dimensions(inputs[0].plan->rows.size(), phases[0].tasks.size()));
    ASSERT_FALSE(build(outer_count, outer_plan_uid, rejected));
    ASSERT_FALSE(build(outer_count, 0, rejected));
    EXPECT_TRUE(rejected.bytes.empty());
    ASSERT_EQ(cache.range_images.size(), 2U);
    ASSERT_NO_FATAL_FAILURE(rebuild_phases());
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    EXPECT_EQ(cache.range_images.front(), original);
}

TEST_F(RangeCalendarCacheTest, RebindsImmutableImagesWithCurrentNotificationsAndAddresses) {
    pmu = metadata.data();
    phases.back().tasks.front().timing_slot = 1;
    replan_phase(3);
    RangeCalendarImage image;
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    ASSERT_FALSE(image.waits.empty());
    ASSERT_FALSE(image.fused_fanins.empty());
    ASSERT_GT(image.barrier_count, 0U);
    EXPECT_NE(image.load<CalendarRangeHeader>(0).bootstrap_lane_cut, 0U);
    ASSERT_EQ(cache.range_images.size(), 1U);
    const auto retained = cache.range_images.front()->image;
    auto reference = image;
    check_bind(reference, image, 0);
    const auto first_bytes = image.bytes;

    rebuild_phases();
    phases.back().tasks.front().timing_slot = 1;
    ASSERT_NO_FATAL_FAILURE(check_planning_calls(image, 0));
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

TEST_F(RangeCalendarCacheTest, SamplingSkipsFullImageCacheWhileRetainingReusablePhaseTemplates) {
    // Warm up a stable unsampled image first.
    RangeCalendarImage warm_image;
    ASSERT_NO_FATAL_FAILURE(check_build(warm_image));
    ASSERT_EQ(cache.range_images.size(), 1U);
    const auto warm_entry = cache.range_images.front();

    // Eight consecutive sampled binds with newly created training plans must
    // match build_range_calendar (including sample_offsets) without admitting
    // one-shot sampled images or evicting warm_entry from range_images.
    std::shared_ptr<CalendarPlan> latest_plan;
    for (uint32_t attempt = 0; attempt < CalendarCache::max_range_images + 2; ++attempt) {
        auto training_plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(
            build_static_calendar(phases[1].tasks, clusters, {}, training_plan.get(), {.stable_mix_blocks = true})
        );
        inputs[1].plan = training_plan;
        inputs[1].sample = true;
        RangeCalendarImage sampled_image;
        ASSERT_NO_FATAL_FAILURE(check_build(sampled_image));
        EXPECT_NE(sampled_image.sample_offsets[1], 0U);
        ASSERT_EQ(cache.range_images.size(), 1U);
        EXPECT_EQ(cache.range_images.front(), warm_entry);
        latest_plan = std::move(training_plan);
    }

    // The template prepared for latest_plan during the sampled bind is retained
    // in cache.phase_templates and reused directly by the next unsampled bind,
    // while dropped earlier training plans were purged automatically.
    const auto pool_it =
        std::find_if(cache.phase_templates.begin(), cache.phase_templates.end(), [&](const auto &item) {
            return item != nullptr && item->key.plan_uid == latest_plan->plan_uid;
        });
    ASSERT_NE(pool_it, cache.phase_templates.end());
    const auto pooled_template = *pool_it;
    // Earlier iterations' dropped training plans were already pruned on subsequent
    // builds; only the final dropped attempt (released after the last check_build)
    // can still be awaiting pruning before the next bind.
    EXPECT_LE(cache.phase_templates.size(), 5U);

    inputs[1].sample = false;
    ASSERT_NO_FATAL_FAILURE(check_miss());
    ASSERT_EQ(cache.range_images.size(), 2U);
    EXPECT_EQ(unique_template_for_plan(*cache.range_images.front(), latest_plan.get()), pooled_template);
    EXPECT_EQ(cache.range_images.back(), warm_entry);
    EXPECT_TRUE(std::none_of(cache.phase_templates.begin(), cache.phase_templates.end(), [](const auto &item) {
        return item == nullptr || item->owner_plan.expired();
    }));
}

TEST_F(RangeCalendarCacheTest, SamplingPmuAndTaskTimingSelectMatchingImages) {
    RangeCalendarImage image;
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    const auto uninstrumented = cache.range_images.front();
    inputs[1].sample = true;
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    EXPECT_NE(image.sample_offsets[1], 0U);
    ASSERT_EQ(cache.range_images.size(), 1U);
    EXPECT_EQ(cache.range_images.front(), uninstrumented);
    inputs[1].sample = false;
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    EXPECT_EQ(cache.range_images.front(), uninstrumented);

    // Toggling PMU keeps all plan_uids unchanged and reuses cached PhaseTemplates
    // with zero barrier/wait planning calls while emitting a distinct RangeCalendarImage.
    pmu = metadata.data();
    RangeCalendarImage pmu_cached;
    ASSERT_NO_FATAL_FAILURE(check_planning_calls(pmu_cached, 0));
    ASSERT_EQ(cache.range_images.size(), 2U);
    EXPECT_NE(cache.range_images.front(), uninstrumented);
    RangeCalendarImage pmu_reference;
    ASSERT_TRUE(build_range_calendar(inputs, graphs(), outer_count, clusters, &pmu_reference, pmu));
    expect_same_image(pmu_reference, pmu_cached);

    metadata[0].active_mask = lane_mask_from_active_mask(1);
    outer_plan_uid = next_calendar_plan_uid();
    check_miss();
    metadata[0].kernel_ids[0] = 171;
    outer_plan_uid = next_calendar_plan_uid();
    check_miss();
    bodies[0].tasks[0].kernel_ids[2] = 63;
    ASSERT_NO_FATAL_FAILURE(replan_phase(1));
    inputs[2].plan = inputs[1].plan;
    check_miss();
    metadata[0].kernel_ids[0] = UINT16_MAX;
    outer_plan_uid = next_calendar_plan_uid();
    EXPECT_FALSE(
        build_cached_range_calendar(inputs, graphs(), outer_count, clusters, &image, pmu, &cache, outer_plan_uid)
    );
    metadata[0].kernel_ids[0] = 171;
    phases[0].tasks[0].timing_slot = 3;
    ASSERT_NO_FATAL_FAILURE(replan_phase(0));
    outer_plan_uid = next_calendar_plan_uid();
    check_miss();
    EXPECT_TRUE(cache.range_images.front()->image->has_task_timing);
}

TEST_F(RangeCalendarCacheTest, RedundantOuterDependencyHitsWhileIntraPhaseChangeReusesOtherTemplates) {
    RangeCalendarImage image;
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    const auto initial = cache.range_images.front();
    // A redundant inter-phase edge on the tail under the same outer_plan_uid hits directly.
    outer_fanins.back() = {4, 6};
    rebuild_phases();
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    EXPECT_EQ(initial, cache.range_images.front());

    // Changing an intra-phase dependency in phase 0 (new outer_plan_uid and phase-0 plan)
    // misses the full image while reusing unchanged phase templates with only 1 phase replanned.
    outer_fanins[3] = {0, 2};
    rebuild_phases();
    ASSERT_NO_FATAL_FAILURE(replan_phase(0));
    outer_plan_uid = next_calendar_plan_uid();
    ASSERT_NO_FATAL_FAILURE(check_planning_calls(image, 1));
    RangeCalendarImage reference;
    ASSERT_TRUE(build_range_calendar(inputs, graphs(), outer_count, clusters, &reference, pmu));
    expect_same_image(reference, image);
    const auto current = cache.range_images.front();
    EXPECT_NE(initial, current);
    for (size_t i : {1U, 3U}) {
        auto plan = inputs[i].plan.get();
        EXPECT_EQ(unique_template_for_plan(*initial, plan), unique_template_for_plan(*current, plan));
    }
    EXPECT_NE(
        unique_template_for_plan(*initial, initial->plans.front().get()),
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
    outer_plan_uid = next_calendar_plan_uid();
    check_miss();
    invocations[1].template_index = 1;
    ASSERT_NO_FATAL_FAILURE(replan_phase(2));
    check_miss();
    bodies[1].tasks[1].prefetch = {512, 256, 192};
    ASSERT_NO_FATAL_FAILURE(replan_phase(2));
    check_miss();
    ++outer_count;
    outer_plan_uid = next_calendar_plan_uid();
    check_miss();
    // A different cluster count also invalidates the old placement.
    EXPECT_FALSE(
        build_cached_range_calendar(inputs, graphs(), outer_count, clusters + 1, &image, pmu, &cache, outer_plan_uid)
    );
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

TEST_F(RangeCalendarCacheTest, SingleGraphPublishesInitialInvocationWithoutExtraBoundaries) {
    const GraphInvocationInput invocation{0, 0};
    const GraphPlanInput single{bodies.data(), 1, &invocation, 1};
    const std::vector<RangeCalendarInput> selected{inputs[1]};
    RangeCalendarImage reference;
    ASSERT_TRUE(build_range_calendar(selected, single, 1, clusters, &reference));
    const auto header = reference.load<CalendarRangeHeader>(0);
    ASSERT_EQ(header.boundary_count, 0U);
    ASSERT_EQ(header.initial_graph_invocation, 1U);
    ASSERT_NE(header.graph_order_offset, 0U);
    const uint64_t single_outer_uid = next_calendar_plan_uid();
    for (uint32_t run = 0; run < 2; ++run) {
        RangeCalendarImage actual;
        ASSERT_TRUE(
            build_cached_range_calendar(selected, single, 1, clusters, &actual, nullptr, &cache, single_outer_uid)
        );
        expect_same_image(reference, actual);
        auto bound = reference;
        check_bind(bound, actual, run);
        EXPECT_NE(actual.load<CalendarRangeHeader>(0).progress_notify, 0U);
    }
    EXPECT_EQ(cache.range_images.size(), 1U);
}

TEST_F(RangeCalendarCacheTest, FlatPreparedCalendarCachesAndRebindsEachLease) {
    auto plan = std::make_shared<CalendarPlan>(*inputs[0].plan);
    auto prefix = std::make_shared<range_calendar_detail::PreparedOrdinaryCalendar>();
    ASSERT_TRUE(range_calendar_detail::prepare_ordinary_calendar(phases[0], *plan, clusters, *prefix));
    plan->prepared = prefix;
    const uint32_t count = phases[0].tasks.size();
    std::shared_ptr<const RangeCalendarImage> cached_first;
    for (uint32_t run = 0; run < 3; ++run) {
        RangeCalendarImage reference, actual;
        const bool sample = run == 1;
        const auto *pmu_tasks = sample ? metadata.data() : nullptr;
        ASSERT_TRUE(
            build_range_calendar({{&phases[0], inputs[0].plan, sample}}, {}, count, clusters, &reference, pmu_tasks)
        );
        ASSERT_TRUE(build_cached_range_calendar(
            {{&phases[0], plan, sample}}, {}, count, clusters, &actual, pmu_tasks, &cache, outer_plan_uid
        ));
        expect_same_image(reference, actual);
        check_bind(reference, actual, run);
        ASSERT_EQ(cache.range_images.size(), 1U);
        if (run == 0) {
            cached_first = cache.range_images.front()->image;
        } else if (run == 2) {
            EXPECT_EQ(cache.range_images.front()->image, cached_first);
        }
    }
    EXPECT_EQ(cache.range_images.size(), 1U);
}

TEST_F(RangeCalendarCacheTest, FlatImageChecksPhaseAndTotalCountsBeforeReturningACachedImage) {
    std::vector<TaskInput> tasks(2);
    tasks[0].active_mask = tasks[1].active_mask = 1;
    tasks[1].inline_completed = true;
    std::vector<CalendarPhase> flat;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &flat));
    ASSERT_EQ(flat.size(), 1u);
    ASSERT_EQ(flat.front().tasks.size(), 1u);
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(flat.front().tasks, clusters, {}, plan.get(), {.stable_mix_blocks = true}));
    auto prefix = std::make_shared<range_calendar_detail::PreparedOrdinaryCalendar>();
    ASSERT_TRUE(range_calendar_detail::prepare_ordinary_calendar(flat.front(), *plan, clusters, *prefix));
    plan->prepared = prefix;
    std::shared_ptr<const RangeCalendarImage> cached;
    RangeCalendarImage owned;
    owned.bytes.assign(16, std::byte{0x5A});
    const auto sentinel = owned.bytes;
    const auto build = [&](uint32_t count, uint64_t uid) {
        return build_cached_range_calendar_shared(
            {{&flat.front(), plan}}, {}, count, clusters, &cached, &owned, nullptr, &cache, uid
        );
    };
    ASSERT_TRUE(build(2, outer_plan_uid));
    const auto original = cached;
    ASSERT_NE(original, nullptr);
    const auto bytes = original->bytes;
    ASSERT_EQ(original->completion.tasks.size(), 2u);
    ASSERT_TRUE(build(2, outer_plan_uid));
    ASSERT_EQ(cached, original);
    ASSERT_EQ(cache.range_images.size(), 1u);
    EXPECT_TRUE(cache.phase_templates.empty());

    // The physical task count and phase size still match, but the cached rows no longer cover all blocks.
    tasks[0].block_num = 2;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &flat));
    ASSERT_EQ(flat.size(), 1U);
    ASSERT_EQ(flat.front().tasks.size(), 1U);
    ASSERT_FALSE(build(2, outer_plan_uid));
    EXPECT_EQ(cached, nullptr);
    EXPECT_EQ(owned.bytes, sentinel);
    tasks[0].block_num = 1;

    // The task table grows while the same published plan and outer count still match the cache key.
    tasks[1].inline_completed = false;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &flat));
    ASSERT_EQ(flat.size(), 1u);
    ASSERT_EQ(flat.front().tasks.size(), 2u);
    ASSERT_FALSE(build(2, outer_plan_uid));
    EXPECT_EQ(cached, nullptr);
    EXPECT_EQ(owned.bytes, sentinel);

    // The inverse case keeps the phase shape but changes the physical task count.
    tasks[1].inline_completed = true;
    ASSERT_TRUE(plan_calendar_phases(tasks, {}, &flat));
    ASSERT_EQ(flat.size(), 1u);
    ASSERT_EQ(flat.front().tasks.size(), 1u);
    ASSERT_FALSE(build(3, outer_plan_uid));
    EXPECT_EQ(cached, nullptr);
    EXPECT_EQ(owned.bytes, sentinel);
    ASSERT_TRUE(build(2, outer_plan_uid));
    EXPECT_EQ(cached, original);
    EXPECT_EQ(original->bytes, bytes);
    EXPECT_EQ(owned.bytes, sentinel);
    EXPECT_EQ(cache.range_images.size(), 1u);
}

TEST_F(RangeCalendarCacheTest, ZeroCopySharedBindMatchesInPlaceBind) {
    const auto verify_case = [&](const std::vector<RangeCalendarInput> &case_inputs, const GraphPlanInput &case_graphs,
                                 uint32_t case_outer, const SchedulerTaskMetadata *case_pmu) {
        CalendarCache local_cache;
        std::shared_ptr<const RangeCalendarImage> first_cached;
        for (uint32_t run = 0; run < 2; ++run) {
            RangeCalendarImage reference;
            ASSERT_TRUE(build_range_calendar(case_inputs, case_graphs, case_outer, clusters, &reference, case_pmu));
            std::shared_ptr<const RangeCalendarImage> cached;
            RangeCalendarImage owned;
            ASSERT_TRUE(build_cached_range_calendar_shared(
                case_inputs, case_graphs, case_outer, clusters, &cached, &owned, case_pmu, &local_cache, outer_plan_uid
            ));
            ASSERT_NE(cached, nullptr);
            EXPECT_TRUE(owned.bytes.empty());
            if (run == 0) {
                first_cached = cached;
            } else {
                EXPECT_EQ(cached, first_cached);
            }
            const auto immutable_before = cached->bytes;
            std::vector<std::byte> bound_bytes = cached->bytes;

            BindTables reference_host{}, direct_host{};
            PercounterLayout layout{};
            layout.task_count = reference.completion.tasks.size();
            const uint32_t first = run % 2;
            ASSERT_LE(first + layout.task_count, reference_host.counters.size());
            layout.control_offset = offsetof(BindTables, control);
            layout.counters_offset = offsetof(BindTables, counters) + first * sizeof(PercounterCounter);
            if (!reference.invocation_notify_resets.empty()) {
                ASSERT_LE(reference.invocation_notify_resets.size(), reference_host.graph_invocations.size());
                layout.graph_invocation_count = reference.invocation_notify_resets.size();
                layout.graph_invocations_offset = offsetof(BindTables, graph_invocations);
            }
            const uint64_t base = 0x1000 + run * 0x1000;
            reference_host.control.args_dump_offset = first * 0x80;
            for (size_t id = 0; id < layout.task_count; ++id) {
                auto &counter = reference_host.counters[first + id];
                for (size_t role = 0; role < 3; ++role)
                    counter.function_addresses[role] = base + 4 * id + role;
                counter.arguments_address = base + 8 * id;
                counter.argument_replica_base = base + 0x4000 + 0x400 * id;
                counter.predicate_address = base + 16 * id;
                counter.prefetch = {128 + 64 * run, 128, 64};
            }
            direct_host = reference_host;
            std::vector<uint64_t> notifications(reference.load<CalendarRangeHeader>(0).notify_slots_count);
            for (size_t i = 0; i < notifications.size(); ++i)
                notifications[i] = base + i * 32;

            ASSERT_TRUE(bind_range_calendar(reference, layout, &reference_host, notifications));
            ASSERT_TRUE(bind_range_calendar_to_buffer(
                *cached, layout, &direct_host, bound_bytes.data(), bound_bytes.size(), notifications
            ));
            EXPECT_EQ(reference.bytes, bound_bytes);
            EXPECT_EQ(cached->bytes, immutable_before);
            for (size_t role = 0; role < 3; ++role)
                EXPECT_EQ(reference_host.control.max_sync_blocks[role], direct_host.control.max_sync_blocks[role]);
            for (size_t id = 0; id < layout.task_count; ++id) {
                const auto &a = reference_host.counters[first + id];
                const auto &b = direct_host.counters[first + id];
                EXPECT_EQ(a.completion_notify_address, b.completion_notify_address);
                EXPECT_EQ(a.completion_notify_target, b.completion_notify_target);
                EXPECT_EQ(a.calendar_defer_bit, b.calendar_defer_bit);
            }
            for (size_t rank = 0; rank < layout.graph_invocation_count; ++rank) {
                EXPECT_EQ(
                    reference_host.graph_invocations[rank].notify_reset_begin,
                    direct_host.graph_invocations[rank].notify_reset_begin
                );
                EXPECT_EQ(
                    reference_host.graph_invocations[rank].notify_reset_end,
                    direct_host.graph_invocations[rank].notify_reset_end
                );
            }
        }
        EXPECT_EQ(local_cache.range_images.size(), 1U);
    };

    verify_case(inputs, graphs(), outer_count, metadata.data());
    verify_case({{&phases[0], inputs[0].plan, false}}, {}, phases[0].tasks.size(), nullptr);
}

TEST_F(RangeCalendarCacheTest, ChangedPhaseExitAndMembershipSelectMatchingImages) {
    RangeCalendarImage image;
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    phases.back().tasks.front().may_defer = true;
    ASSERT_NO_FATAL_FAILURE(replan_phase(3));
    outer_plan_uid = next_calendar_plan_uid();
    check_miss();
    // Runtime topology flag allow_cross_group_handoffs selects a distinct image and templates
    // without requiring any change to outer_plan_uid or per-phase plan_uid.
    for (auto &phase : phases) {
        phase.allow_cross_group_handoffs = false;
    }
    check_miss();
    // Two independent ordinary producers exchange physical task IDs under another outer
    // placement while keeping the same local phase plan (0 template planning calls).
    std::swap(phases[0].task_ids[0], phases[0].task_ids[1]);
    outer_plan_uid = next_calendar_plan_uid();
    RangeCalendarImage swapped;
    ASSERT_NO_FATAL_FAILURE(check_planning_calls(swapped, 0));
    RangeCalendarImage swapped_ref;
    ASSERT_TRUE(build_range_calendar(inputs, graphs(), outer_count, clusters, &swapped_ref, pmu));
    expect_same_image(swapped_ref, swapped);

    phases[0].fanins[3].clear();
    calendar_phase_detail::bind_fanins(phases[0]);
    ASSERT_NO_FATAL_FAILURE(replan_phase(0));
    outer_plan_uid = next_calendar_plan_uid();
    check_miss();
}

TEST_F(RangeCalendarCacheTest, EvictsLeastRecentlyUsedImages) {
    RangeCalendarImage image;
    const uint64_t first_outer_uid = outer_plan_uid;
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    const std::weak_ptr<const RangeCalendarImage> first = cache.range_images.front()->image;
    const uint32_t initial_count = outer_count;
    for (size_t i = 1; i < CalendarCache::max_range_images; ++i) {
        ++outer_count;
        outer_plan_uid = next_calendar_plan_uid();
        ASSERT_NO_FATAL_FAILURE(check_build(image));
    }
    ASSERT_EQ(cache.range_images.size(), CalendarCache::max_range_images);
    EXPECT_EQ(first.lock(), cache.range_images.back()->image);
    outer_count = initial_count;
    outer_plan_uid = first_outer_uid;
    ASSERT_NO_FATAL_FAILURE(check_build(image));
    ASSERT_EQ(first.lock(), cache.range_images.front()->image);
    const std::weak_ptr<const RangeCalendarImage> oldest = cache.range_images.back()->image;
    for (size_t i = CalendarCache::max_range_images; i < CalendarCache::max_range_images * 3; ++i) {
        outer_count = initial_count + i;
        outer_plan_uid = next_calendar_plan_uid();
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
                ASSERT_TRUE(build_cached_range_calendar(
                    selected, graphs(), outer_count, clusters, &cached, nullptr, &cache, outer_plan_uid
                ));
                check_bind(reference, cached, i * 8 + round);
            }
        });
    }
    for (auto &thread : threads)
        thread.join();
    // Sampled rounds reuse phase_templates without entering range_images.
    EXPECT_EQ(cache.range_images.size(), 1U);
    EXPECT_FALSE(cache.phase_templates.empty());
}

TEST_F(RangeCalendarCacheTest, DistinctPhasePlansAndPhaseFlagsEmitDistinctBarrierTemplates) {
    // Two untimed Graph invocations differing in MIX entry-barrier eligibility allocate
    // distinct CalendarPlans (plan_uids) and emit distinct templates, while toggling
    // phase_exit_sync on the same CalendarPlan also emits a distinct PhaseTemplateKey.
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

    auto barrier_plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[1].tasks, clusters, {}, barrier_plan.get(), {.stable_mix_blocks = true}));
    auto software_plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[2].tasks, clusters, {}, software_plan.get(), {.stable_mix_blocks = true}));
    inputs[1].plan = barrier_plan;
    inputs[2].plan = software_plan;

    RangeCalendarImage uncached, cached;
    ASSERT_TRUE(build_range_calendar(inputs, graphs(), outer_count, clusters, &uncached, pmu));
    ASSERT_TRUE(
        build_cached_range_calendar(inputs, graphs(), outer_count, clusters, &cached, pmu, &cache, outer_plan_uid)
    );
    expect_same_image(uncached, cached);

    ASSERT_EQ(cache.range_images.size(), 1U);
    EXPECT_NE(
        unique_template_for_plan(*cache.range_images.front(), barrier_plan.get()),
        unique_template_for_plan(*cache.range_images.front(), software_plan.get())
    );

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

TEST_F(RangeCalendarCacheTest, MixedTimingPreservesEntryBarriersOnUntimedPhaseInBothOrders) {
    // AICore executes CALENDAR_EXEC_BARRIER_RECEIVE per row even when another phase
    // in the same run enables task timing slots. Verify that Host preserves per-phase
    // hardware entry barriers on untimed sub-Graphs and software sync on timed sub-Graphs
    // across [untimed, untimed], [untimed, timed], and [timed, untimed] runs, and that
    // [timed, untimed] reassembles from already-warm PhaseTemplates with zero barrier
    // or paced-wait planning calls.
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

    constexpr int32_t timing_slot = NUM_TASK_TIMING_SLOTS - 1;
    auto untimed_body_plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(
        build_static_calendar(phases[1].tasks, clusters, {}, untimed_body_plan.get(), {.stable_mix_blocks = true})
    );
    phases[2].tasks[2].timing_slot = timing_slot;
    auto timed_body_plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(
        build_static_calendar(phases[2].tasks, clusters, {}, timed_body_plan.get(), {.stable_mix_blocks = true})
    );
    phases[2].tasks[2].timing_slot = TASK_TIMING_SLOT_NONE;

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

    const auto check_phase = [&](const MixPhaseSummary &summary, int32_t expected_slot) {
        EXPECT_EQ(summary.rows, 3 * clusters);
        EXPECT_EQ(summary.timing_slot, expected_slot);
        if (expected_slot != TASK_TIMING_SLOT_NONE) {
            EXPECT_EQ(summary.entry_barriers, 0U);
            EXPECT_EQ(summary.software_mix_sync, 3 * clusters);
            EXPECT_GT(summary.software_waits, 0U);
        } else {
            EXPECT_EQ(summary.entry_barriers, 3 * clusters);
            EXPECT_EQ(summary.software_mix_sync, 0U);
            EXPECT_EQ(summary.software_waits, 0U);
        }
    };

    const auto check_run = [&](int32_t slot1, int32_t slot2, bool expect_zero_cold_template_plans) {
        bodies[0].tasks[2].timing_slot = slot1;
        bodies[1].tasks[2].timing_slot = slot2;
        phases[1].tasks[2].timing_slot = slot1;
        phases[2].tasks[2].timing_slot = slot2;
        inputs[1].plan = slot1 == TASK_TIMING_SLOT_NONE ? untimed_body_plan : timed_body_plan;
        inputs[2].plan = slot2 == TASK_TIMING_SLOT_NONE ? untimed_body_plan : timed_body_plan;
        const bool expect_run_timing = slot1 != TASK_TIMING_SLOT_NONE || slot2 != TASK_TIMING_SLOT_NONE;

        for (int pass = 0; pass < 2; ++pass) {
            RangeCalendarImage uncached, cached;
            ASSERT_TRUE(build_range_calendar(inputs, graphs(), outer_count, clusters, &uncached, pmu));
            if (pass == 1 || expect_zero_cold_template_plans) {
                ASSERT_NO_FATAL_FAILURE(check_planning_calls(cached, 0));
            } else {
                ASSERT_TRUE(build_cached_range_calendar(
                    inputs, graphs(), outer_count, clusters, &cached, pmu, &cache, outer_plan_uid
                ));
            }
            expect_same_image(uncached, cached);

            for (const RangeCalendarImage *img : {&uncached, &cached}) {
                EXPECT_EQ(img->has_task_timing, expect_run_timing);
                check_phase(inspect_mix_phase(*img, phase1_mix_global), slot1);
                check_phase(inspect_mix_phase(*img, phase2_mix_global), slot2);
            }
        }
    };

    // 1. All-untimed run populates the cache with an entry-barrier template for untimed_body_plan.
    ASSERT_NO_FATAL_FAILURE(check_run(TASK_TIMING_SLOT_NONE, TASK_TIMING_SLOT_NONE, false));
    ASSERT_EQ(cache.range_images.size(), 1U);
    const auto untimed_tmpl = unique_template_for_plan(*cache.range_images.front(), untimed_body_plan.get());
    ASSERT_NE(untimed_tmpl, nullptr);

    // 2. Mixed [untimed, timed] reuses the entry-barrier template for its untimed phase
    //    and emits a distinct software-sync template for timed_body_plan.
    ASSERT_NO_FATAL_FAILURE(check_run(TASK_TIMING_SLOT_NONE, timing_slot, false));
    ASSERT_EQ(cache.range_images.size(), 2U);
    EXPECT_EQ(unique_template_for_plan(*cache.range_images.front(), untimed_body_plan.get()), untimed_tmpl);
    const auto timed_tmpl = unique_template_for_plan(*cache.range_images.front(), timed_body_plan.get());
    ASSERT_NE(timed_tmpl, nullptr);
    EXPECT_NE(untimed_tmpl, timed_tmpl);

    // 3. Mixed [timed, untimed] (reversed phase order) reassembles from already-warm templates
    //    with zero barrier or paced-wait planning calls even on its cold full-image build.
    ASSERT_NO_FATAL_FAILURE(check_run(timing_slot, TASK_TIMING_SLOT_NONE, true));
    ASSERT_EQ(cache.range_images.size(), 3U);
    EXPECT_EQ(unique_template_for_plan(*cache.range_images.front(), untimed_body_plan.get()), untimed_tmpl);
    EXPECT_EQ(unique_template_for_plan(*cache.range_images.front(), timed_body_plan.get()), timed_tmpl);

    // 4. All-untimed run again still hits the cached entry-barrier image with zero planning calls.
    ASSERT_NO_FATAL_FAILURE(check_run(TASK_TIMING_SLOT_NONE, TASK_TIMING_SLOT_NONE, true));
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
        ASSERT_TRUE(build_cached_range_calendar(
            ephemeral_inputs, graphs(), outer_count, clusters, &actual, pmu, &cache, outer_plan_uid
        ));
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
        ASSERT_TRUE(build_cached_range_calendar(
            ephemeral_inputs, graphs(), outer_count, clusters, &actual, pmu, &cache, outer_plan_uid
        ));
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
    ASSERT_TRUE(
        build_cached_range_calendar(inputs, graphs(), outer_count, clusters, &cached0, pmu, &cache, outer_plan_uid)
    );
    ASSERT_EQ(cache.range_images.size(), 1U);
    const auto retained = cache.range_images.front()->image;

    for (uint32_t run = 0; run < 2; ++run) {
        RangeCalendarImage reference, actual;
        ASSERT_TRUE(build_range_calendar(inputs, graphs(), outer_count, clusters, &reference, pmu));
        ASSERT_TRUE(
            build_cached_range_calendar(inputs, graphs(), outer_count, clusters, &actual, pmu, &cache, outer_plan_uid)
        );
        EXPECT_EQ(cache.range_images.front()->image, retained);

        BindTables reference_host{}, actual_host{};
        PercounterLayout layout{};
        layout.task_count = reference.completion.tasks.size();
        ASSERT_LE(layout.task_count, reference_host.counters.size());
        layout.control_offset = offsetof(BindTables, control);
        layout.counters_offset = offsetof(BindTables, counters);
        ASSERT_EQ(reference.invocation_notify_resets.size(), invocations.size());
        ASSERT_LE(invocations.size(), reference_host.graph_invocations.size());
        layout.graph_invocation_count = invocations.size();
        layout.graph_invocations_offset = offsetof(BindTables, graph_invocations);
        const uint64_t base = 0x10000 + run * 0x10000;
        for (size_t id = 0; id < layout.task_count; ++id) {
            auto &counter = reference_host.counters[id];
            for (size_t role = 0; role < 3; ++role) {
                counter.function_addresses[role] = base + 0x100 + 4 * id + role;
                counter.kernel_ids[role] = 100 * run + 4 * id + role;
            }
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
        for (const auto &patch : actual.dispatches) {
            if (patch.graph_body) continue;
            checked_ordinary = true;
            const auto &counter = actual_host.counters[patch.global_task];
            const auto base_record = actual.load<CalendarDispatch>(patch.offset);
            EXPECT_EQ(base_record.args_address, counter.arguments_address);
            EXPECT_EQ(base_record.prefetch_word, calendar_argument_prefetch_word(counter.prefetch));
            EXPECT_EQ(base_record.kernel_id, counter.kernel_ids[patch.role]);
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
                EXPECT_EQ(rep.kernel_id, base_record.kernel_id);
            }
        }
        EXPECT_TRUE(checked_ordinary);
    }
}

TEST_F(RangeCalendarCacheTest, ExpiredAndReplacedPlanTemplatesArePurgedFromPool) {
    const auto original_plan = inputs[1].plan;
    const auto unrelated_plan = inputs[0].plan;
    // 1. A pooled template holds a weak_ptr to its CalendarPlan, so dropping the
    // plan immediately frees it without waiting for pool eviction.
    std::weak_ptr<const CalendarPlan> dropped_plan_weak;
    std::shared_ptr<const CachedPhaseTemplate> dropped_template;
    {
        auto transient_plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(
            build_static_calendar(phases[1].tasks, clusters, {}, transient_plan.get(), {.stable_mix_blocks = true})
        );
        dropped_plan_weak = transient_plan;
        inputs[1].plan = transient_plan;
        inputs[1].sample = true;
        RangeCalendarImage sampled_image;
        ASSERT_NO_FATAL_FAILURE(check_build(sampled_image));
        const auto found =
            std::find_if(cache.phase_templates.begin(), cache.phase_templates.end(), [&](const auto &item) {
                return item != nullptr && item->key.plan_uid == transient_plan->plan_uid;
            });
        ASSERT_NE(found, cache.phase_templates.end());
        dropped_template = *found;
        EXPECT_FALSE(dropped_template->owner_plan.expired());
        // Release the last strong reference to transient_plan.
        inputs[1].plan = original_plan;
        inputs[1].sample = false;
    }
    EXPECT_TRUE(dropped_plan_weak.expired());
    EXPECT_TRUE(dropped_template->owner_plan.expired());

    // A subsequent build prunes the expired entry from cache.phase_templates.
    RangeCalendarImage warm_image;
    ASSERT_NO_FATAL_FAILURE(check_build(warm_image));
    EXPECT_EQ(
        std::find(cache.phase_templates.begin(), cache.phase_templates.end(), dropped_template),
        cache.phase_templates.end()
    );
    EXPECT_TRUE(std::none_of(cache.phase_templates.begin(), cache.phase_templates.end(), [](const auto &item) {
        return item == nullptr || item->owner_plan.expired();
    }));

    // 2. OuterCalendarTraining rollback (destructor without publishing baseline)
    // immediately purges the baseline plan's template from phase_templates.
    auto shared_cache = std::make_shared<CalendarCache>();
    auto rolled_back_plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(
        build_static_calendar(phases[0].tasks, clusters, {}, rolled_back_plan.get(), {.stable_mix_blocks = true})
    );
    {
        OuterCalendarTraining training;
        training.cache = shared_cache;
        training.outer_hash = 9001;
        training.training_token = 1;
        training.baselines = {rolled_back_plan};
        training.owns_training = true;
        shared_cache->outer_training.insert_or_assign(
            training.outer_hash, OuterTrainingSeed{1, static_cast<uint32_t>(phases.size()), {rolled_back_plan}}
        );

        auto original_outer_plan = inputs[0].plan;
        inputs[0].plan = rolled_back_plan;
        inputs[0].sample = true;
        RangeCalendarImage img;
        ASSERT_TRUE(build_cached_range_calendar(
            inputs, graphs(), outer_count, clusters, &img, nullptr, shared_cache.get(), outer_plan_uid
        ));
        EXPECT_TRUE(
            std::any_of(
                shared_cache->phase_templates.begin(), shared_cache->phase_templates.end(), [&](const auto &item) {
                    return item != nullptr && item->key.plan_uid == rolled_back_plan->plan_uid;
                }
            )
        );
        inputs[0].plan = original_outer_plan;
        inputs[0].sample = false;
    }
    EXPECT_TRUE(
        std::none_of(shared_cache->phase_templates.begin(), shared_cache->phase_templates.end(), [&](const auto &item) {
            return item != nullptr && item->key.plan_uid == rolled_back_plan->plan_uid;
        })
    );

    // 3. OuterCalendarTraining::finish() replacing baseline with a faster candidate
    // immediately purges baseline's template from phase_templates while keeping
    // unrelated live templates intact.
    std::vector<TaskInput> race_tasks(3);
    for (auto &task : race_tasks) {
        task.active_mask = 2;
        task.core_type_index = 1;
    }
    auto baseline = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(race_tasks, 1, {}, baseline.get(), {.stable_mix_blocks = true}));
    auto baseline_tmpl = std::make_shared<CachedPhaseTemplate>();
    baseline_tmpl->key = {baseline->plan_uid, 1, true, false, false};
    baseline_tmpl->owner_plan = baseline;
    auto unrelated_tmpl = std::make_shared<CachedPhaseTemplate>();
    unrelated_tmpl->key = CachedRangeCalendar::PhaseTemplateKey{unrelated_plan->plan_uid, clusters, true, true, false};
    unrelated_tmpl->owner_plan = unrelated_plan;
    {
        const std::scoped_lock lock(shared_cache->mutex);
        shared_cache->phase_templates = {baseline_tmpl, unrelated_tmpl};
    }
    HostApiOps ops{};
    ops.copy_from_device = [](void *, void *dest, const void *src, size_t bytes) {
        std::memcpy(dest, src, bytes);
        return 0;
    };
    const HostApi api(nullptr, 0, 0, &ops);
    constexpr uint64_t outer_hash = 9002;
    {
        OuterCalendarTraining training;
        training.cache = shared_cache;
        training.outer_hash = outer_hash;
        training.training_token = 2;
        training.baselines = {baseline};
        training.cluster_count = 1;
        training.owns_training = true;
        std::vector<CalendarPhase> race_phases;
        ASSERT_TRUE(plan_calendar_phases(race_tasks, {}, &race_phases));
        training.copy_outer_graph(race_tasks, {}, race_phases);
        shared_cache->outer_training.insert_or_assign(outer_hash, OuterTrainingSeed{2, 1, {baseline}});
        // Make task 2 much longer than tasks 0 and 1 so longest-output-first beats cold order.
        const std::array<uint64_t, 3> durations{100, 100, 5000};
        std::vector<CalendarTiming> records(baseline->logical_row_by_packed.size());
        for (size_t i = 0; i < records.size(); ++i) {
            const auto row = baseline->logical_row_by_packed[i];
            records[i].start = 100;
            records[i].end = 100 + durations[row];
        }
        training.finish(api, {records.data()});
        ASSERT_EQ(shared_cache->outer_calendars.count(outer_hash), 1U);
        ASSERT_EQ(shared_cache->outer_calendars.at(outer_hash).plan->ordinary_plans.size(), 1U);
        ASSERT_NE(shared_cache->outer_calendars.at(outer_hash).plan->ordinary_plans[0], baseline);
        // Purged immediately inside finish(), even before training's destructor runs.
        EXPECT_TRUE(
            std::none_of(
                shared_cache->phase_templates.begin(), shared_cache->phase_templates.end(), [&](const auto &item) {
                    return item != nullptr && item->key.plan_uid == baseline->plan_uid;
                }
            )
        );
        EXPECT_TRUE(
            std::any_of(
                shared_cache->phase_templates.begin(), shared_cache->phase_templates.end(), [&](const auto &item) {
                    return item == unrelated_tmpl;
                }
            )
        );
    }
}

TEST_F(RangeCalendarCacheTest, PlanLruEvictionPurgesReferencingRangeImagesAndTemplates) {
    // 1. Sub-Graph Plan LRU eviction inside GraphCalendarTraining::finish() purges any
    //    range_images and phase_templates entries referencing the evicted plan so
    //    stale full images do not keep unreachable plans alive.
    auto shared_cache = std::make_shared<CalendarCache>();
    shared_cache->graph_plans.set_max_entries(1);

    const GraphBucketKey key_a{1, 9301};
    const GraphBucketKey key_b{1, 9302};

    std::weak_ptr<const CalendarPlan> plan_a_weak;
    {
        auto plan_a = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phases[1].tasks, clusters, {}, plan_a.get(), {.stable_mix_blocks = true}));
        plan_a_weak = plan_a;
        {
            const std::scoped_lock lock(shared_cache->mutex);
            shared_cache->graph_plans.try_emplace(key_a, GraphCalendarEntry{plan_a, {}});
        }
        auto a_inputs = inputs;
        a_inputs[1].plan = plan_a;
        RangeCalendarImage img_a;
        ASSERT_TRUE(build_cached_range_calendar(
            a_inputs, graphs(), outer_count, clusters, &img_a, pmu, shared_cache.get(), outer_plan_uid
        ));
        ASSERT_EQ(shared_cache->range_images.size(), 1U);
        EXPECT_TRUE(
            std::any_of(
                shared_cache->phase_templates.begin(), shared_cache->phase_templates.end(), [&](const auto &item) {
                    return item != nullptr && item->key.plan_uid == plan_a->plan_uid;
                }
            )
        );
    }
    EXPECT_FALSE(plan_a_weak.expired());

    // Train and publish key_b into the 1-entry graph_plans LRU, evicting key_a.
    HostApiOps ops{};
    ops.copy_from_device = [](void *, void *dest, const void *src, size_t bytes) {
        std::memcpy(dest, src, bytes);
        return 0;
    };
    const HostApi api(nullptr, 0, 0, &ops);
    {
        auto plan_b = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phases[1].tasks, clusters, {}, plan_b.get(), {.stable_mix_blocks = true}));
        GraphCalendarTraining training;
        training.cache = shared_cache;
        training.key = key_b;
        training.baseline = plan_b;
        training.cluster_count = clusters;
        training.owns_training = true;
        training.copy_phase(phases[1]);
        {
            const std::scoped_lock lock(shared_cache->mutex);
            shared_cache->graph_training.insert_or_assign(key_b, GraphTrainingSeed{plan_b, {}});
        }
        std::vector<CalendarTiming> records(plan_b->logical_row_by_packed.size());
        for (size_t i = 0; i < records.size(); ++i) {
            records[i].start = 100;
            records[i].end = 200;
        }
        training.finish(api, records.data());
    }
    EXPECT_EQ(shared_cache->graph_plans.count(key_a), 0U);
    EXPECT_EQ(shared_cache->graph_plans.count(key_b), 1U);
    EXPECT_TRUE(shared_cache->range_images.empty());
    EXPECT_TRUE(plan_a_weak.expired());
    EXPECT_TRUE(
        std::none_of(shared_cache->phase_templates.begin(), shared_cache->phase_templates.end(), [](const auto &item) {
            return item == nullptr || item->owner_plan.expired();
        })
    );

    // 2. Outer bucket LRU eviction in outer_calendars also purges range_images and
    //    phase_templates referencing the evicted outer plan's ordinary plans.
    shared_cache->outer_calendars.set_max_entries(1);
    std::weak_ptr<const CalendarPlan> outer_plan_weak;
    {
        auto ordinary_plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(
            build_static_calendar(phases[0].tasks, clusters, {}, ordinary_plan.get(), {.stable_mix_blocks = true})
        );
        outer_plan_weak = ordinary_plan;
        auto outer_entry_plan = std::make_shared<OuterCalendarPlan>();
        outer_entry_plan->initial_phase_count = static_cast<uint32_t>(phases.size());
        outer_entry_plan->placed_phase_count = static_cast<uint32_t>(phases.size());
        outer_entry_plan->ordinary_plans = {ordinary_plan, inputs[3].plan};
        {
            const std::scoped_lock lock(shared_cache->mutex);
            shared_cache->outer_calendars.try_emplace(9401ULL, OuterCalendarEntry{outer_entry_plan});
        }
        auto outer_inputs = inputs;
        outer_inputs[0].plan = ordinary_plan;
        RangeCalendarImage img_outer;
        ASSERT_TRUE(build_cached_range_calendar(
            outer_inputs, graphs(), outer_count, clusters, &img_outer, pmu, shared_cache.get(),
            outer_entry_plan->plan_uid
        ));
        ASSERT_EQ(shared_cache->range_images.size(), 1U);
    }
    EXPECT_FALSE(outer_plan_weak.expired());
    {
        const std::scoped_lock lock(shared_cache->mutex);
        auto replacement_outer = std::make_shared<OuterCalendarPlan>();
        shared_cache->outer_calendars.try_emplace_with_evict(
            9402ULL,
            [&](uint64_t, const OuterCalendarEntry &evicted) {
                shared_cache->erase_cached_for_outer_entry(evicted);
            },
            OuterCalendarEntry{replacement_outer}
        );
    }
    EXPECT_TRUE(shared_cache->range_images.empty());
    EXPECT_TRUE(outer_plan_weak.expired());

    // 3. Pure-Graph OuterCalendarPlan eviction (no ordinary_plans) also purges its
    //    RangeCalendarImage directly by outer_plan_uid.
    {
        auto pure_outer = std::make_shared<OuterCalendarPlan>();
        pure_outer->initial_phase_count = 1;
        pure_outer->placed_phase_count = 1;
        {
            const std::scoped_lock lock(shared_cache->mutex);
            shared_cache->outer_calendars.erase(9402ULL);
            shared_cache->outer_calendars.try_emplace(9403ULL, OuterCalendarEntry{pure_outer});
        }
        const GraphInvocationInput single_inv{0, 0};
        const GraphPlanInput single_graph{bodies.data(), 1, &single_inv, 1};
        const std::vector<RangeCalendarInput> pure_inputs{inputs[1]};
        RangeCalendarImage img_pure;
        ASSERT_TRUE(build_cached_range_calendar(
            pure_inputs, single_graph, 1, clusters, &img_pure, nullptr, shared_cache.get(), pure_outer->plan_uid
        ));
        ASSERT_EQ(shared_cache->range_images.size(), 1U);
        {
            const std::scoped_lock lock(shared_cache->mutex);
            shared_cache->outer_calendars.try_emplace_with_evict(
                9404ULL,
                [&](uint64_t, const OuterCalendarEntry &evicted) {
                    shared_cache->erase_cached_for_outer_entry(evicted);
                },
                OuterCalendarEntry{std::make_shared<OuterCalendarPlan>()}
            );
        }
        EXPECT_TRUE(shared_cache->range_images.empty());
    }
}

TEST_F(RangeCalendarCacheTest, ConcurrentReuseDoesNotResurrectOrPinRolledBackOrReplacedPlan) {
    // Use 5 independent AIV tasks on 2 clusters (4 AIV workers) so cold submission
    // order puts the long task (5000 cycles) behind a 100-cycle task while
    // longest-output-first selects a strictly faster replacement plan P2 != P1.
    BodyTaskShape aiv{2, false, false, 1, 1};
    const BodyTaskShape body_shape[]{aiv, aiv, aiv, aiv, aiv};
    const int32_t body_offsets[]{0, 0, 0, 0, 0, 0};
    ASSERT_EQ(build_graph_template(body_shape, 5, body_offsets, nullptr, 0, 6, &bodies[0]).status, TemplateStatus::OK);
    bodies[1] = bodies[0];
    invocations[1].template_index = 1;
    rebuild_phases();
    ASSERT_EQ(phases.size(), 4U);
    inputs.clear();
    for (auto &phase : phases) {
        auto plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, plan.get(), {.stable_mix_blocks = true}));
        inputs.push_back({&phase, std::move(plan), false, true});
    }

    HostApiOps ops{};
    ops.copy_from_device = [](void *, void *dest, const void *src, size_t bytes) {
        std::memcpy(dest, src, bytes);
        return 0;
    };
    const HostApi api(nullptr, 0, 0, &ops);

    const auto run_interleaving = [&](bool b_completes_before_cleanup, bool publish_replacement) {
        auto shared_cache = std::make_shared<CalendarCache>();
        // Warm cache with pre-existing published plans.
        RangeCalendarImage warm_img;
        ASSERT_TRUE(build_cached_range_calendar(
            inputs, graphs(), outer_count, clusters, &warm_img, pmu, shared_cache.get(), outer_plan_uid
        ));
        ASSERT_EQ(shared_cache->range_images.size(), 1U);
        const auto warm_entry = shared_cache->range_images.front();
        ASSERT_FALSE(shared_cache->phase_templates.empty());
        const auto warm_templates = shared_cache->phase_templates;

        const GraphBucketKey key{1, 9200};
        auto p1 = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phases[1].tasks, clusters, {}, p1.get(), {.stable_mix_blocks = true}));
        const CalendarPlan *const p1_raw = p1.get();
        const uint64_t p1_uid = p1->plan_uid;
        const std::weak_ptr<const CalendarPlan> p1_weak = p1;

        auto training = std::make_unique<GraphCalendarTraining>();
        training->cache = shared_cache;
        training->key = key;
        training->baseline = p1;
        training->cluster_count = clusters;
        training->owns_training = true;
        training->copy_phase(phases[1]);
        {
            const std::scoped_lock lock(shared_cache->mutex);
            shared_cache->graph_training.insert_or_assign(key, GraphTrainingSeed{p1, {}});
        }

        // Bind A owns sampling for P1 (sample=true, cacheable=true), populating
        // P1's template in phase_templates without touching range_images.
        {
            auto a_inputs = inputs;
            a_inputs[1].plan = p1;
            a_inputs[1].sample = true;
            a_inputs[1].cacheable = true;
            RangeCalendarImage a_ref, a_actual;
            ASSERT_TRUE(build_range_calendar(a_inputs, graphs(), outer_count, clusters, &a_ref, pmu));
            ASSERT_TRUE(build_cached_range_calendar(
                a_inputs, graphs(), outer_count, clusters, &a_actual, pmu, shared_cache.get(), outer_plan_uid
            ));
            expect_same_image(a_ref, a_actual);
        }
        std::shared_ptr<const CachedPhaseTemplate> p1_tmpl;
        {
            const std::scoped_lock lock(shared_cache->mutex);
            const auto found = std::find_if(
                shared_cache->phase_templates.begin(), shared_cache->phase_templates.end(), [&](const auto &item) {
                    return item != nullptr && item->key.plan_uid == p1_uid;
                }
            );
            ASSERT_NE(found, shared_cache->phase_templates.end());
            p1_tmpl = *found;
        }
        ASSERT_EQ(shared_cache->range_images.size(), 1U);
        EXPECT_EQ(shared_cache->range_images.front(), warm_entry);

        std::promise<void> b_ready;
        std::promise<void> allow_b_build;
        std::promise<void> b_done;
        auto b_ready_future = b_ready.get_future();
        auto allow_b_future = allow_b_build.get_future();
        auto b_done_future = b_done.get_future();
        bool allow_b_signaled = false;
        std::thread bind_b([&, ready = std::move(b_ready), done = std::move(b_done),
                            allow = std::move(allow_b_future)]() mutable {
            bool ready_sent = false;
            bool done_sent = false;
            struct NotifyOnExit {
                std::promise<void> &ready;
                bool &ready_sent;
                std::promise<void> &done;
                bool &done_sent;
                ~NotifyOnExit() {
                    if (!ready_sent) ready.set_value();
                    if (!done_sent) done.set_value();
                }
            } notify{ready, ready_sent, done, done_sent};

            std::shared_ptr<const CalendarPlan> borrowed_p1;
            {
                const std::scoped_lock lock(shared_cache->mutex);
                const auto pending = shared_cache->graph_training.find(key);
                ASSERT_NE(pending, shared_cache->graph_training.end());
                borrowed_p1 = pending->second.plan.lock();
            }
            ASSERT_EQ(borrowed_p1.get(), p1_raw);

            auto b_inputs = inputs;
            b_inputs[1].plan = borrowed_p1;
            b_inputs[1].sample = false;
            b_inputs[1].cacheable = false;  // REUSE branch in state.h

            if (!b_completes_before_cleanup) {
                ready_sent = true;
                ready.set_value();
                allow.wait();
            }

            RangeCalendarImage b_ref, b_actual;
            ASSERT_TRUE(build_range_calendar(b_inputs, graphs(), outer_count, clusters, &b_ref, pmu));
            ASSERT_TRUE(build_cached_range_calendar(
                b_inputs, graphs(), outer_count, clusters, &b_actual, pmu, shared_cache.get(), outer_plan_uid
            ));
            expect_same_image(b_ref, b_actual);

            if (b_completes_before_cleanup) {
                const std::scoped_lock lock(shared_cache->mutex);
                EXPECT_EQ(shared_cache->range_images.size(), 1U);
                EXPECT_EQ(shared_cache->range_images.front(), warm_entry);
                const auto p1_count = std::count_if(
                    shared_cache->phase_templates.begin(), shared_cache->phase_templates.end(), [&](const auto &item) {
                        return item != nullptr && item->key.plan_uid == p1_uid;
                    }
                );
                EXPECT_EQ(p1_count, 1);
            }
            b_inputs.clear();
            borrowed_p1.reset();
            done_sent = true;
            done.set_value();
        });
        struct JoinOnExit {
            std::thread &worker;
            std::promise<void> &allow;
            bool &allow_sent;
            ~JoinOnExit() {
                if (!allow_sent) allow.set_value();
                if (worker.joinable()) worker.join();
            }
        } join_guard{bind_b, allow_b_build, allow_b_signaled};

        const auto cleanup_a = [&] {
            if (publish_replacement) {
                const std::array<uint64_t, 5> durations{100, 100, 100, 100, 5000};
                std::vector<CalendarTiming> records(p1->logical_row_by_packed.size());
                for (size_t i = 0; i < records.size(); ++i) {
                    const auto row = p1->logical_row_by_packed[i];
                    records[i].start = 100;
                    records[i].end = 100 + durations[row];
                }
                training->finish(api, records.data());
                ASSERT_EQ(shared_cache->graph_plans.count(key), 1U);
                ASSERT_NE(shared_cache->graph_plans.at(key).plan.get(), p1_raw);
            }
            training.reset();
            p1.reset();
        };

        if (!b_completes_before_cleanup) {
            // Order 1: B acquires REUSE P1 and pauses -> A rolls back or publishes P2 -> B completes.
            b_ready_future.wait();
            cleanup_a();
            EXPECT_FALSE(p1_weak.expired());  // B still holds its local shared_ptr.
            allow_b_signaled = true;
            allow_b_build.set_value();
            b_done_future.wait();
        } else {
            // Order 2: B acquires REUSE P1 and completes -> A rolls back or publishes P2.
            b_done_future.wait();
            cleanup_a();
        }
        if (!allow_b_signaled) {
            allow_b_signaled = true;
            allow_b_build.set_value();
        }
        bind_b.join();

        // After both A and B drop local references, P1 must be completely released
        // and absent from both range_images and phase_templates.
        EXPECT_TRUE(p1_weak.expired());
        EXPECT_TRUE(p1_tmpl->owner_plan.expired());
        EXPECT_TRUE(shared_cache->graph_training.empty());
        ASSERT_EQ(shared_cache->range_images.size(), 1U);
        EXPECT_EQ(shared_cache->range_images.front(), warm_entry);
        EXPECT_TRUE(
            std::none_of(shared_cache->range_images.begin(), shared_cache->range_images.end(), [&](const auto &img) {
                return std::any_of(img->plans.begin(), img->plans.end(), [&](const auto &plan) {
                    return plan.get() == p1_raw;
                });
            })
        );
        EXPECT_TRUE(
            std::none_of(
                shared_cache->phase_templates.begin(), shared_cache->phase_templates.end(), [&](const auto &item) {
                    return item == nullptr || item->key.plan_uid == p1_uid || item->owner_plan.expired();
                }
            )
        );
        for (const auto &warm_tmpl : warm_templates) {
            EXPECT_NE(
                std::find(shared_cache->phase_templates.begin(), shared_cache->phase_templates.end(), warm_tmpl),
                shared_cache->phase_templates.end()
            );
            EXPECT_FALSE(warm_tmpl->owner_plan.expired());
        }

        // Pre-existing warm entry remains intact and hits directly.
        RangeCalendarImage warm_after;
        ASSERT_TRUE(build_cached_range_calendar(
            inputs, graphs(), outer_count, clusters, &warm_after, pmu, shared_cache.get(), outer_plan_uid
        ));
        expect_same_image(warm_img, warm_after);
        ASSERT_EQ(shared_cache->range_images.size(), 1U);
        EXPECT_EQ(shared_cache->range_images.front(), warm_entry);
    };

    SCOPED_TRACE("Order 1 (B pauses -> A rolls back -> B finishes)");
    ASSERT_NO_FATAL_FAILURE(run_interleaving(false, false));
    SCOPED_TRACE("Order 1 (B pauses -> A publishes P2 -> B finishes)");
    ASSERT_NO_FATAL_FAILURE(run_interleaving(false, true));
    SCOPED_TRACE("Order 2 (B finishes -> A rolls back)");
    ASSERT_NO_FATAL_FAILURE(run_interleaving(true, false));
    SCOPED_TRACE("Order 2 (B finishes -> A publishes P2)");
    ASSERT_NO_FATAL_FAILURE(run_interleaving(true, true));
}

TEST_F(RangeCalendarCacheTest, ConcurrentPlanEvictionSkipsRangeImageWriteback) {
    // Use an OUTER partition of capacity 1 and simulate a bind A selecting published plan P,
    // pausing before lock-free assembly while background training publishes Q and evicts P,
    // and then resuming build_cached_range_calendar_shared(). A must succeed for its current
    // run without resurrecting the evicted plan P into range_images.
    auto shared_cache = std::make_shared<CalendarCache>();
    shared_cache->outer_calendars.set_max_entries(1);
    constexpr uint64_t key_p = 9501, key_q = 9502;
    uint64_t selected_uid = 0;
    std::weak_ptr<const CalendarPlan> plan_p_weak;
    {
        auto plan_p = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phases[0].tasks, clusters, {}, plan_p.get(), {.stable_mix_blocks = true}));
        plan_p_weak = plan_p;
        uint64_t selected_eviction_gen = 0;
        {
            const std::scoped_lock lock(shared_cache->mutex);
            auto outer_plan = std::make_shared<OuterCalendarPlan>();
            outer_plan->ordinary_plans.push_back(plan_p);
            ASSERT_TRUE(shared_cache->publish_outer(key_p, {outer_plan, {}}));
            const auto *found = shared_cache->outer_calendars.find_and_touch(key_p);
            ASSERT_NE(found, nullptr);
            selected_uid = found->plan->plan_uid;
            selected_eviction_gen = shared_cache->plan_eviction_generation;
        }

        // Bind A holds its local ref to plan_p and pauses before range-image assembly while
        // thread B finishes training key_q and evicts key_p from the 1-slot OUTER partition.
        HostApiOps ops{};
        ops.copy_from_device = [](void *, void *dest, const void *src, size_t bytes) {
            std::memcpy(dest, src, bytes);
            return 0;
        };
        const HostApi api(nullptr, 0, 0, &ops);
        {
            auto plan_q = std::make_shared<CalendarPlan>();
            ASSERT_TRUE(
                build_static_calendar(phases[0].tasks, clusters, {}, plan_q.get(), {.stable_mix_blocks = true})
            );
            OuterCalendarTraining training;
            training.cache = shared_cache;
            training.outer_hash = key_q;
            training.training_token = 1;
            training.baselines = {plan_q};
            training.cluster_count = clusters;
            training.owns_training = true;
            std::vector<CalendarPhase> flat;
            ASSERT_TRUE(plan_calendar_phases(phases[0].tasks, {}, &flat));
            training.copy_outer_graph(phases[0].tasks, {}, flat);
            {
                const std::scoped_lock lock(shared_cache->mutex);
                shared_cache->outer_training.insert_or_assign(key_q, OuterTrainingSeed{1, 1, {plan_q}});
            }
            std::vector<CalendarTiming> records(plan_q->logical_row_by_packed.size());
            for (size_t i = 0; i < records.size(); ++i) {
                records[i].start = 100;
                records[i].end = 200;
            }
            training.finish(api, {records.data()});
        }
        EXPECT_EQ(shared_cache->outer_calendars.count(key_p), 0U);
        EXPECT_EQ(shared_cache->outer_calendars.count(key_q), 1U);

        EXPECT_GT(shared_cache->plan_eviction_generation, selected_eviction_gen);
        // Bind A resumes lock-free assembly with the eviction generation captured at plan hit.
        const uint32_t count = phases[0].tasks.size();
        const std::vector<RangeCalendarInput> a_inputs{{&phases[0], plan_p, false, true}};
        RangeCalendarImage reference, owned;
        std::shared_ptr<const RangeCalendarImage> cached;
        ASSERT_TRUE(build_range_calendar(a_inputs, {}, count, clusters, &reference, nullptr));
        ASSERT_TRUE(build_cached_range_calendar_shared(
            a_inputs, {}, count, clusters, &cached, &owned, nullptr, shared_cache.get(), selected_uid,
            &selected_eviction_gen
        ));
        ASSERT_NE(cached, nullptr);
        EXPECT_TRUE(owned.bytes.empty());
        expect_same_image(reference, *cached);
        EXPECT_TRUE(shared_cache->range_images.empty());
    }
    EXPECT_TRUE(shared_cache->range_images.empty());
    EXPECT_TRUE(plan_p_weak.expired());
}

TEST_F(RangeCalendarCacheTest, ConcurrentPlanEvictionSkipsPhaseTemplateWritebackOnPartialCacheBuild) {
    // Cover the !cache_full_image && has_graph path: bind A selects published GRAPH_BUCKET plan P
    // for a cacheable phase while another phase is non-cacheable, then pauses before lock-free
    // assembly while background training publishes Q and evicts P. A must succeed for its current
    // run without retaining stale templates for P in phase_templates.
    auto shared_cache = std::make_shared<CalendarCache>();
    shared_cache->graph_plans.set_max_entries(1);
    const GraphBucketKey key_p{9601, 0}, key_q{9601, 1};

    std::weak_ptr<const CalendarPlan> plan_p_weak;
    {
        auto plan_p = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phases[1].tasks, clusters, {}, plan_p.get(), {.stable_mix_blocks = true}));
        const uint64_t plan_p_uid = plan_p->plan_uid;
        plan_p_weak = plan_p;
        uint64_t selected_eviction_gen = 0;
        {
            const std::scoped_lock lock(shared_cache->mutex);
            shared_cache->graph_plans.try_emplace(key_p, GraphCalendarEntry{plan_p, {}});
            const auto *found = shared_cache->graph_plans.find_and_touch(key_p);
            ASSERT_NE(found, nullptr);
            selected_eviction_gen = shared_cache->plan_eviction_generation;
        }

        auto a_inputs = inputs;
        a_inputs[1].plan = plan_p;
        a_inputs[1].sample = false;
        a_inputs[1].cacheable = true;
        a_inputs[2].cacheable = false;

        HostApiOps ops{};
        ops.copy_from_device = [](void *, void *dest, const void *src, size_t bytes) {
            std::memcpy(dest, src, bytes);
            return 0;
        };
        const HostApi api(nullptr, 0, 0, &ops);
        {
            auto plan_q = std::make_shared<CalendarPlan>();
            ASSERT_TRUE(
                build_static_calendar(phases[1].tasks, clusters, {}, plan_q.get(), {.stable_mix_blocks = true})
            );
            GraphCalendarTraining training;
            training.cache = shared_cache;
            training.key = key_q;
            training.baseline = plan_q;
            training.cluster_count = clusters;
            training.owns_training = true;
            training.copy_phase(phases[1]);
            {
                const std::scoped_lock lock(shared_cache->mutex);
                shared_cache->graph_training.insert_or_assign(key_q, GraphTrainingSeed{plan_q, {}});
            }
            std::vector<CalendarTiming> records(plan_q->logical_row_by_packed.size());
            for (size_t i = 0; i < records.size(); ++i) {
                records[i].start = 100;
                records[i].end = 200;
            }
            training.finish(api, records.data());
        }
        EXPECT_EQ(shared_cache->graph_plans.count(key_p), 0U);
        EXPECT_EQ(shared_cache->graph_plans.count(key_q), 1U);
        EXPECT_GT(shared_cache->plan_eviction_generation, selected_eviction_gen);

        RangeCalendarImage reference, owned;
        std::shared_ptr<const RangeCalendarImage> cached;
        ASSERT_TRUE(build_range_calendar(a_inputs, graphs(), outer_count, clusters, &reference, pmu));
        ASSERT_TRUE(build_cached_range_calendar_shared(
            a_inputs, graphs(), outer_count, clusters, &cached, &owned, pmu, shared_cache.get(), outer_plan_uid,
            &selected_eviction_gen
        ));
        EXPECT_EQ(cached, nullptr);
        expect_same_image(reference, owned);
        EXPECT_TRUE(shared_cache->range_images.empty());
        EXPECT_TRUE(
            std::none_of(
                shared_cache->phase_templates.begin(), shared_cache->phase_templates.end(), [&](const auto &item) {
                    return item != nullptr && item->key.plan_uid == plan_p_uid;
                }
            )
        );
        EXPECT_TRUE(shared_cache->phase_templates.empty());
    }
    EXPECT_TRUE(shared_cache->phase_templates.empty());
    EXPECT_TRUE(plan_p_weak.expired());
}

void expect_flat_fold_parity(
    const std::vector<TaskInput> &base_tasks, const std::vector<std::vector<int32_t>> &fanin_rows, bool expect_ok = true
) {
    auto make_inputs = [&]() {
        std::vector<TaskInput> tasks = base_tasks;
        for (size_t i = 0; i < tasks.size(); ++i) {
            if (tasks[i].fanin_count == 0 && tasks[i].fanin_ids == nullptr && i < fanin_rows.size()) {
                tasks[i].fanin_count = static_cast<int32_t>(fanin_rows[i].size());
                tasks[i].fanin_ids = fanin_rows[i].empty() ? nullptr : fanin_rows[i].data();
            }
        }
        return tasks;
    };

    auto ref_tasks = make_inputs();
    std::vector<std::vector<int32_t>> ref_rows;
    std::vector<int64_t> ref_folded;
    const bool ref_ok = percounter_fold_dependency_tasks(ref_tasks, ref_rows, ref_folded);
    ASSERT_EQ(ref_ok, expect_ok);

    // Independently cross-check valid graphs against scheduler_fold_control_fanin from control_folding.h.
    if (expect_ok) {
        auto direct_tasks = make_inputs();
        const size_t n = direct_tasks.size();
        std::vector<std::vector<int32_t>> direct_fanins(n);
        std::vector<bool> direct_active(n, false);
        std::vector<bool> direct_controls(n, false);
        for (size_t i = 0; i < n; ++i) {
            const auto &t = direct_tasks[i];
            direct_active[i] = !t.inline_completed;
            direct_controls[i] = !t.inline_completed && t.graph_invocation < 0 && t.active_mask == 0 &&
                                 t.block_num == 1 && t.subtask_count == 1 && !t.has_predicate && !t.sync_start &&
                                 !t.is_mix;
            if (direct_active[i] && t.fanin_count > 0) {
                direct_fanins[i].assign(t.fanin_ids, t.fanin_ids + t.fanin_count);
            }
        }
        const auto direct_folded =
            scheduler_fold_control_fanin(direct_fanins, direct_active, direct_controls, CHIP_MAX_FANIN);
        EXPECT_EQ(ref_folded, direct_folded);
        for (size_t i = 0; i < n; ++i) {
            if (!direct_active[i]) continue;
            ASSERT_EQ(static_cast<size_t>(ref_tasks[i].fanin_count), direct_fanins[i].size()) << "task=" << i;
            for (size_t e = 0; e < direct_fanins[i].size(); ++e) {
                ASSERT_NE(ref_tasks[i].fanin_ids, nullptr) << "task=" << i;
                EXPECT_EQ(ref_tasks[i].fanin_ids[e], direct_fanins[i][e]) << "task=" << i << " edge=" << e;
            }
        }
    }

    // Pre-seed storage/folded with sentinel data to verify percounter_fold_dependency_tasks_flat clears reused buffers.
    std::vector<int32_t> flat_storage{999, 888};
    std::vector<int64_t> flat_folded{777};
    for (int pass = 0; pass < 2; ++pass) {
        auto flat_tasks = make_inputs();
        const bool flat_ok = percounter_fold_dependency_tasks_flat(flat_tasks, flat_storage, flat_folded);
        ASSERT_EQ(flat_ok, ref_ok) << "pass=" << pass;
        if (!ref_ok) continue;
        EXPECT_EQ(flat_folded, ref_folded) << "pass=" << pass;
        ASSERT_EQ(flat_tasks.size(), ref_tasks.size());
        for (size_t i = 0; i < ref_tasks.size(); ++i) {
            EXPECT_EQ(flat_tasks[i].inline_completed, ref_tasks[i].inline_completed) << "task=" << i;
            ASSERT_EQ(flat_tasks[i].fanin_count, ref_tasks[i].fanin_count) << "task=" << i;
            for (int32_t e = 0; e < ref_tasks[i].fanin_count; ++e) {
                ASSERT_NE(flat_tasks[i].fanin_ids, nullptr) << "task=" << i;
                ASSERT_NE(ref_tasks[i].fanin_ids, nullptr) << "task=" << i;
                EXPECT_EQ(flat_tasks[i].fanin_ids[e], ref_tasks[i].fanin_ids[e]) << "task=" << i << " edge=" << e;
            }
        }
    }
}

TaskInput make_ordinary_task(uint32_t mask = 1, int32_t blocks = 1) {
    TaskInput task{};
    task.active_mask = mask;
    task.block_num = blocks;
    task.subtask_count = mask == 0 ? 1 : __builtin_popcount(mask);
    task.core_type_index = mask == 1 ? 0 : 1;
    task.is_mix = mask > 0 && (mask & (mask - 1U)) != 0;
    task.barrier_resources_available = true;
    return task;
}

TEST(ControlFoldingFlatTest, ParityAcrossSingleChainMultiConsumerMaxFaninDuplicateTerminalAndInvalid) {
    // 1. Single foldable control task: {0, 1} -> ctrl(2) -> consumer(3), plus unmodified task(4).
    {
        std::vector<TaskInput> tasks = {
            make_ordinary_task(1), make_ordinary_task(2), make_ordinary_task(0),
            make_ordinary_task(2), make_ordinary_task(1),
        };
        std::vector<std::vector<int32_t>> rows = {{}, {}, {0, 1}, {2}, {0}};
        expect_flat_fold_parity(tasks, rows);
        // Verify unmodified consumer task 4 keeps its original fanin_ids pointer.
        for (size_t i = 0; i < tasks.size(); ++i) {
            tasks[i].fanin_count = static_cast<int32_t>(rows[i].size());
            tasks[i].fanin_ids = rows[i].empty() ? nullptr : rows[i].data();
        }
        std::vector<int32_t> storage;
        std::vector<int64_t> folded;
        ASSERT_TRUE(percounter_fold_dependency_tasks_flat(tasks, storage, folded));
        EXPECT_EQ(folded, std::vector<int64_t>{2});
        EXPECT_EQ(tasks[4].fanin_ids, rows[4].data());
    }

    // 2. Transitive chain fold: {0, 1} -> ctrl(2) -> ctrl(3) -> consumer(4), plus {0} -> ctrl(5) -> ctrl(6) -> {4}.
    {
        std::vector<TaskInput> tasks = {
            make_ordinary_task(1), make_ordinary_task(2), make_ordinary_task(0), make_ordinary_task(0),
            make_ordinary_task(1), make_ordinary_task(0), make_ordinary_task(0), make_ordinary_task(2),
        };
        std::vector<std::vector<int32_t>> rows = {{}, {}, {0, 1}, {2, 1}, {3}, {0}, {5}, {6, 4}};
        expect_flat_fold_parity(tasks, rows);
    }

    // 3. Multi-consumer control task does not fold; single-consumer sibling does fold.
    {
        std::vector<TaskInput> tasks = {
            make_ordinary_task(1), make_ordinary_task(0), make_ordinary_task(2),
            make_ordinary_task(2), make_ordinary_task(0), make_ordinary_task(1),
        };
        std::vector<std::vector<int32_t>> rows = {{}, {0}, {1}, {1}, {2, 3}, {4}};
        expect_flat_fold_parity(tasks, rows);
    }

    // 4. Duplicate edges from one consumer still count as a single consumer and deduplicate cleanly.
    {
        std::vector<TaskInput> tasks = {
            make_ordinary_task(1),
            make_ordinary_task(2),
            make_ordinary_task(0),
            make_ordinary_task(1),
        };
        std::vector<std::vector<int32_t>> rows = {{}, {}, {0, 1, 0}, {2, 2, 1}};
        expect_flat_fold_parity(tasks, rows);
    }

    // 5. Terminal control task (zero consumers) folds and clears its fanin row.
    {
        std::vector<TaskInput> tasks = {
            make_ordinary_task(1),
            make_ordinary_task(0),
            make_ordinary_task(0),
        };
        std::vector<std::vector<int32_t>> rows = {{}, {0}, {1}};
        expect_flat_fold_parity(tasks, rows);
    }

    // 6. CHIP_MAX_FANIN boundary: exact CHIP_MAX_FANIN folds, CHIP_MAX_FANIN + 1 does not fold.
    {
        constexpr size_t kProducers = CHIP_MAX_FANIN + 1;
        std::vector<TaskInput> tasks;
        std::vector<std::vector<int32_t>> rows;
        for (size_t i = 0; i < kProducers; ++i) {
            tasks.push_back(make_ordinary_task(1));
            rows.emplace_back();
        }
        // Control task consuming first CHIP_MAX_FANIN - 1 producers -> merges with 1 more = CHIP_MAX_FANIN (folds).
        tasks.push_back(make_ordinary_task(0));
        std::vector<int32_t> ctrl_ok;
        for (size_t i = 0; i < CHIP_MAX_FANIN - 1; ++i)
            ctrl_ok.push_back(static_cast<int32_t>(i));
        rows.push_back(ctrl_ok);
        tasks.push_back(make_ordinary_task(2));
        rows.push_back({static_cast<int32_t>(kProducers), static_cast<int32_t>(CHIP_MAX_FANIN - 1)});
        expect_flat_fold_parity(tasks, rows);

        // Control task consuming CHIP_MAX_FANIN producers + consumer also depending on producer kProducers-1 -> exceeds
        // CHIP_MAX_FANIN (must not fold).
        rows[kProducers].push_back(static_cast<int32_t>(CHIP_MAX_FANIN - 1));
        rows[kProducers + 1] = {static_cast<int32_t>(kProducers), static_cast<int32_t>(CHIP_MAX_FANIN)};
        expect_flat_fold_parity(tasks, rows);
    }

    // 6b. Single consumer absorbing >= 2 control tasks (repeated fanin_storage append + single rebase).
    {
        std::vector<TaskInput> tasks = {
            make_ordinary_task(1), make_ordinary_task(2), make_ordinary_task(1),
            make_ordinary_task(0), make_ordinary_task(0), make_ordinary_task(2),
        };
        std::vector<std::vector<int32_t>> rows = {{}, {}, {}, {0, 1}, {1, 2}, {3, 4}};
        expect_flat_fold_parity(tasks, rows);
    }

    // 6c. Zero-fanin control task as sole fanin of a consumer produces an empty merged row (fanin_count == 0, nullptr).
    {
        std::vector<TaskInput> tasks = {
            make_ordinary_task(0),
            make_ordinary_task(2),
        };
        std::vector<std::vector<int32_t>> rows = {{}, {0}};
        expect_flat_fold_parity(tasks, rows);
        tasks[1].fanin_count = 1;
        tasks[1].fanin_ids = rows[1].data();
        std::vector<int32_t> storage;
        std::vector<int64_t> folded;
        ASSERT_TRUE(percounter_fold_dependency_tasks_flat(tasks, storage, folded));
        EXPECT_EQ(folded, std::vector<int64_t>{0});
        EXPECT_TRUE(tasks[0].inline_completed);
        EXPECT_EQ(tasks[1].fanin_count, 0);
        EXPECT_EQ(tasks[1].fanin_ids, nullptr);
    }

    // 7. Invalid fanin rejections match percounter_fold_dependency_tasks.
    {
        std::vector<TaskInput> neg_count = {make_ordinary_task(0), make_ordinary_task(1)};
        neg_count[1].fanin_count = -1;
        expect_flat_fold_parity(neg_count, {}, false);

        std::vector<TaskInput> null_ids = {make_ordinary_task(0), make_ordinary_task(1)};
        null_ids[1].fanin_count = 1;
        null_ids[1].fanin_ids = nullptr;
        expect_flat_fold_parity(null_ids, {}, false);

        std::vector<TaskInput> neg_prod = {make_ordinary_task(0), make_ordinary_task(1)};
        expect_flat_fold_parity(neg_prod, {{}, {-1}}, false);

        std::vector<TaskInput> self_loop = {make_ordinary_task(0), make_ordinary_task(1)};
        expect_flat_fold_parity(self_loop, {{}, {1}}, false);

        std::vector<TaskInput> forward_edge = {make_ordinary_task(0), make_ordinary_task(1), make_ordinary_task(2)};
        expect_flat_fold_parity(forward_edge, {{}, {2}, {}}, false);
    }
}

void expect_same_phase(const CalendarPhase &expected, const CalendarPhase &actual) {
    EXPECT_EQ(actual.invocation, expected.invocation);
    EXPECT_EQ(actual.allow_cross_group_handoffs, expected.allow_cross_group_handoffs);
    EXPECT_EQ(actual.phase_exit_sync, expected.phase_exit_sync);
    EXPECT_EQ(actual.execution_rows, expected.execution_rows);
    EXPECT_EQ(actual.task_ids, expected.task_ids);
    EXPECT_EQ(actual.fanins, expected.fanins);
    ASSERT_EQ(actual.tasks.size(), expected.tasks.size());
    for (size_t i = 0; i < expected.tasks.size(); ++i) {
        const auto &e = expected.tasks[i];
        const auto &a = actual.tasks[i];
        EXPECT_EQ(a.core_type_index, e.core_type_index) << "task=" << i;
        EXPECT_EQ(a.is_mix, e.is_mix) << "task=" << i;
        EXPECT_EQ(a.inline_completed, e.inline_completed) << "task=" << i;
        ASSERT_EQ(a.fanin_count, e.fanin_count) << "task=" << i;
        EXPECT_EQ(a.block_num, e.block_num) << "task=" << i;
        EXPECT_EQ(a.subtask_count, e.subtask_count) << "task=" << i;
        EXPECT_EQ(a.sync_start, e.sync_start) << "task=" << i;
        EXPECT_EQ(a.has_predicate, e.has_predicate) << "task=" << i;
        EXPECT_EQ(a.active_mask, e.active_mask) << "task=" << i;
        EXPECT_EQ(a.may_defer, e.may_defer) << "task=" << i;
        EXPECT_EQ(a.phase_anchor, e.phase_anchor) << "task=" << i;
        for (int32_t k = 0; k < e.fanin_count; ++k) {
            ASSERT_NE(a.fanin_ids, nullptr);
            ASSERT_NE(e.fanin_ids, nullptr);
            EXPECT_EQ(a.fanin_ids[k], e.fanin_ids[k]) << "task=" << i << " fanin=" << k;
        }
    }
}

TEST_F(RangeCalendarCacheTest, SkeletonPlanningAndLazyMaterializationMatchFullPlanning) {
    // Include a foldable dependency-only body task inside bodies[0] so body folding row counts
    // are exercised on both skeleton validation and lazy materialization.
    BodyTaskShape mix{7, true, false, 2, 6};
    BodyTaskShape ctrl{0, false, false, 1, 0};
    BodyTaskShape deferred{1, false, false, 1, 1};
    deferred.may_defer = true;
    const BodyTaskShape shape[]{mix, ctrl, deferred};
    const int32_t offsets[]{0, 0, 1, 2};
    const int32_t fanins[]{0, 1};
    ASSERT_EQ(build_graph_template(shape, 3, offsets, fanins, 2, 6, &bodies[0]).status, TemplateStatus::OK);
    bodies[1] = bodies[0];
    rebuild_phases();
    inputs.clear();
    for (auto &phase : phases) {
        auto plan = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, plan.get(), {.stable_mix_blocks = true}));
        inputs.push_back({&phase, plan, false});
    }
    inputs[2].plan = inputs[1].plan;

    // Warm the range_images cache via full build.
    RangeCalendarImage reference;
    ASSERT_NO_FATAL_FAILURE(check_build(reference));
    ASSERT_EQ(cache.range_images.size(), 1U);

    // 1. Skeleton planning skips tasks/fanins while preserving exact task_count and execution_rows.
    std::vector<CalendarPhase> skeleton;
    ASSERT_TRUE(plan_calendar_phases_skeleton(outer, graphs(), &skeleton));
    ASSERT_EQ(skeleton.size(), phases.size());
    for (size_t i = 0; i < skeleton.size(); ++i) {
        EXPECT_FALSE(skeleton[i].materialized);
        EXPECT_TRUE(skeleton[i].tasks.empty());
        EXPECT_TRUE(skeleton[i].fanins.empty());
        EXPECT_EQ(skeleton[i].task_count(), phases[i].tasks.size());
        EXPECT_EQ(skeleton[i].execution_rows, phases[i].execution_rows);
        EXPECT_EQ(skeleton[i].invocation, phases[i].invocation);
        EXPECT_EQ(skeleton[i].phase_exit_sync, phases[i].phase_exit_sync);
    }

    // 2. Warm range_images lookup hits directly from skeleton phases with zero planning calls.
    auto skel_inputs = inputs;
    for (size_t i = 0; i < skeleton.size(); ++i)
        skel_inputs[i].phase = &skeleton[i];
    const auto barriers_before = range_calendar_detail::barrier_planning_call_counter().load();
    std::shared_ptr<const RangeCalendarImage> hit_img;
    EXPECT_EQ(
        lookup_cached_range_calendar(
            skel_inputs, graphs(), outer_count, clusters, &hit_img, pmu, &cache, outer_plan_uid
        ),
        RangeCalendarLookupStatus::HIT
    );
    ASSERT_NE(hit_img, nullptr);
    EXPECT_EQ(range_calendar_detail::barrier_planning_call_counter().load(), barriers_before);
    expect_same_image(reference, *hit_img);

    // 3. Dimension mismatch and outer task count mismatch return ERROR even on skeleton path.
    EXPECT_EQ(
        lookup_cached_range_calendar(
            skel_inputs, graphs(), outer_count + 1, clusters, &hit_img, pmu, &cache, outer_plan_uid
        ),
        RangeCalendarLookupStatus::ERROR
    );
    skeleton[0].execution_rows += 1;
    EXPECT_EQ(
        lookup_cached_range_calendar(
            skel_inputs, graphs(), outer_count, clusters, &hit_img, pmu, &cache, outer_plan_uid
        ),
        RangeCalendarLookupStatus::ERROR
    );
    skeleton[0].execution_rows -= 1;

    // 4. Cache eviction triggers MISS; direct build_cached_range_calendar_shared rejects unmaterialized skeleton,
    //    then lazy materialization matches full planning and rebuild matches reference.
    cache.range_images.clear();
    EXPECT_EQ(
        lookup_cached_range_calendar(
            skel_inputs, graphs(), outer_count, clusters, &hit_img, pmu, &cache, outer_plan_uid
        ),
        RangeCalendarLookupStatus::MISS
    );
    EXPECT_EQ(hit_img, nullptr);
    RangeCalendarImage rejected_owned;
    EXPECT_FALSE(build_cached_range_calendar_shared(
        skel_inputs, graphs(), outer_count, clusters, &hit_img, &rejected_owned, pmu, &cache, outer_plan_uid
    ));
    EXPECT_EQ(hit_img, nullptr);
    EXPECT_TRUE(rejected_owned.bytes.empty());
    EXPECT_TRUE(cache.range_images.empty());
    for (size_t i = 0; i < skeleton.size(); ++i) {
        ASSERT_TRUE(calendar_phase_detail::materialize_calendar_phase(skeleton[i], outer, graphs()));
        EXPECT_TRUE(skeleton[i].materialized);
        expect_same_phase(phases[i], skeleton[i]);
    }
    RangeCalendarImage owned;
    ASSERT_TRUE(build_cached_range_calendar_shared(
        skel_inputs, graphs(), outer_count, clusters, &hit_img, &owned, pmu, &cache, outer_plan_uid
    ));
    ASSERT_NE(hit_img, nullptr);
    expect_same_image(reference, *hit_img);

    // 5. outer_graph_slots_match detects matches and every mismatch shape.
    const auto expected_slots = extract_outer_graph_slots(phases, graphs());
    EXPECT_TRUE(outer_graph_slots_match(expected_slots, skeleton, graphs()));
    auto bad_phase_idx = expected_slots;
    bad_phase_idx[0].phase_index += 1;
    EXPECT_FALSE(outer_graph_slots_match(bad_phase_idx, skeleton, graphs()));
    auto bad_shell = expected_slots;
    bad_shell[0].shell_task_id += 1;
    EXPECT_FALSE(outer_graph_slots_match(bad_shell, skeleton, graphs()));
    auto short_slots = expected_slots;
    short_slots.pop_back();
    EXPECT_FALSE(outer_graph_slots_match(short_slots, skeleton, graphs()));

    // 6. apply_ordinary_placement_skeleton matches apply_ordinary_placement (including dropping an emptied phase).
    std::vector<uint32_t> positions(outer.size(), UINT32_MAX);
    for (uint32_t id : phases[0].task_ids)
        positions[id] = 0;
    for (uint32_t id : phases[3].task_ids)
        positions[id] = 0;  // move tail ordinary task into phase 0
    std::vector<CalendarPhase> full_placed, skel_placed;
    ASSERT_TRUE(plan_calendar_phases(outer, graphs(), &full_placed));
    ASSERT_TRUE(plan_calendar_phases_skeleton(outer, graphs(), &skel_placed));
    calendar_phase_detail::apply_ordinary_placement(outer, positions, full_placed);
    calendar_phase_detail::apply_ordinary_placement_skeleton(outer, positions, skel_placed);
    ASSERT_EQ(skel_placed.size(), full_placed.size());
    for (size_t i = 0; i < skel_placed.size(); ++i) {
        EXPECT_FALSE(skel_placed[i].materialized);
        EXPECT_EQ(skel_placed[i].task_count(), full_placed[i].tasks.size());
        EXPECT_EQ(skel_placed[i].execution_rows, full_placed[i].execution_rows);
        ASSERT_TRUE(calendar_phase_detail::materialize_calendar_phase(skel_placed[i], outer, graphs()));
        expect_same_phase(full_placed[i], skel_placed[i]);
    }

    // 7. No-Graph skeleton parity (both all-active and with inline_completed tasks).
    std::vector<TaskInput> plain_outer(4);
    std::array<std::vector<int32_t>, 4> plain_fanins{{{}, {0}, {0, 1}, {2}}};
    for (size_t i = 0; i < plain_outer.size(); ++i) {
        plain_outer[i] = make_ordinary_task(i % 2 == 0 ? 1 : 2, static_cast<int32_t>(i + 1));
        plain_outer[i].fanin_count = static_cast<int32_t>(plain_fanins[i].size());
        plain_outer[i].fanin_ids = plain_fanins[i].empty() ? nullptr : plain_fanins[i].data();
    }
    for (bool with_inline : {false, true}) {
        plain_outer[1].inline_completed = with_inline;
        std::vector<CalendarPhase> full_plain, skel_plain;
        ASSERT_TRUE(plan_calendar_phases(plain_outer, {}, &full_plain));
        ASSERT_TRUE(plan_calendar_phases_skeleton(plain_outer, {}, &skel_plain));
        ASSERT_EQ(skel_plain.size(), full_plain.size());
        EXPECT_FALSE(skel_plain[0].materialized);
        EXPECT_EQ(skel_plain[0].task_count(), full_plain[0].tasks.size());
        EXPECT_EQ(skel_plain[0].execution_rows, full_plain[0].execution_rows);
        ASSERT_TRUE(calendar_phase_detail::materialize_calendar_phase(skel_plain[0], plain_outer, {}));
        expect_same_phase(full_plain[0], skel_plain[0]);
    }

    // 7b. phase_anchor and pure-Graph (all ordinary tasks inline_completed) skeleton parity.
    {
        // phase_anchor on an independent ordinary task before a Graph keeps it ahead of the Graph.
        std::vector<TaskInput> anchor_outer(4);
        anchor_outer[0] = make_ordinary_task(1);
        anchor_outer[1] = make_ordinary_task(2);
        anchor_outer[1].phase_anchor = true;
        anchor_outer[2] = TaskInput{};
        anchor_outer[2].graph_invocation = 0;
        anchor_outer[3] = make_ordinary_task(1);
        const std::array<GraphInvocationInput, 1> single_inv{{{2, 0}}};
        const GraphPlanInput single_graph{bodies.data(), 1, single_inv.data(), single_inv.size()};
        std::vector<CalendarPhase> full_anchor, skel_anchor;
        ASSERT_TRUE(plan_calendar_phases(anchor_outer, single_graph, &full_anchor));
        ASSERT_TRUE(plan_calendar_phases_skeleton(anchor_outer, single_graph, &skel_anchor));
        ASSERT_EQ(skel_anchor.size(), full_anchor.size());
        for (size_t i = 0; i < skel_anchor.size(); ++i) {
            EXPECT_FALSE(skel_anchor[i].materialized);
            EXPECT_EQ(skel_anchor[i].task_count(), full_anchor[i].tasks.size());
            EXPECT_EQ(skel_anchor[i].execution_rows, full_anchor[i].execution_rows);
            ASSERT_TRUE(calendar_phase_detail::materialize_calendar_phase(skel_anchor[i], anchor_outer, single_graph));
            expect_same_phase(full_anchor[i], skel_anchor[i]);
        }

        // Pure-Graph outer DAG where all non-Graph ordinary tasks are inline_completed.
        std::vector<TaskInput> pure_graph_outer = anchor_outer;
        pure_graph_outer[0].inline_completed = true;
        pure_graph_outer[1].inline_completed = true;
        pure_graph_outer[3].inline_completed = true;
        std::vector<CalendarPhase> full_pure, skel_pure;
        ASSERT_TRUE(plan_calendar_phases(pure_graph_outer, single_graph, &full_pure));
        ASSERT_TRUE(plan_calendar_phases_skeleton(pure_graph_outer, single_graph, &skel_pure));
        ASSERT_EQ(skel_pure.size(), 1U);
        ASSERT_EQ(full_pure.size(), 1U);
        EXPECT_FALSE(skel_pure[0].materialized);
        EXPECT_EQ(skel_pure[0].invocation, 0);
        EXPECT_EQ(skel_pure[0].task_count(), full_pure[0].tasks.size());
        EXPECT_EQ(skel_pure[0].execution_rows, full_pure[0].execution_rows);
        ASSERT_TRUE(calendar_phase_detail::materialize_calendar_phase(skel_pure[0], pure_graph_outer, single_graph));
        expect_same_phase(full_pure[0], skel_pure[0]);
    }

    // 8. Invalid Graph body mask/fanin rejected identically on skeleton path and preserves *out.
    {
        auto bad_body = bodies[0];
        bad_body.tasks[0].active_mask = 9;
        std::array<HostGraphTemplate, 2> bad_bodies{bad_body, bodies[1]};
        const GraphPlanInput bad_graphs{bad_bodies.data(), bad_bodies.size(), invocations.data(), invocations.size()};
        std::vector<CalendarPhase> preserved;
        ASSERT_TRUE(plan_calendar_phases_skeleton(outer, graphs(), &preserved));
        const size_t preserved_size = preserved.size();
        EXPECT_FALSE(plan_calendar_phases_skeleton(outer, bad_graphs, &preserved));
        EXPECT_EQ(preserved.size(), preserved_size);

        auto bad_fanin_body = bodies[0];
        bad_fanin_body.fanin_indices[0] = 2;  // forward edge inside body
        bad_bodies[0] = bad_fanin_body;
        EXPECT_FALSE(plan_calendar_phases_skeleton(outer, bad_graphs, &preserved));
        EXPECT_EQ(preserved.size(), preserved_size);

        // Direct build_graph_phase must also leave phases unchanged on empty or invalid body.
        HostGraphTemplate empty_body{};
        EXPECT_FALSE(calendar_phase_detail::build_graph_phase(empty_body, 0, preserved));
        EXPECT_EQ(preserved.size(), preserved_size);
        EXPECT_FALSE(calendar_phase_detail::build_graph_phase(bad_body, 0, preserved));
        EXPECT_EQ(preserved.size(), preserved_size);
        EXPECT_FALSE(calendar_phase_detail::build_graph_phase(bad_fanin_body, 0, preserved));
        EXPECT_EQ(preserved.size(), preserved_size);
    }
}

TEST_F(RangeCalendarCacheTest, BindRangeCalendarToBufferParityAcrossReplicasInlineAndExternalWaits) {
    RangeCalendarImage source;
    ASSERT_TRUE(build_range_calendar(inputs, graphs(), outer_count, clusters, &source, pmu));
    const std::vector<std::byte> pristine_bytes = source.bytes;

    // Confirm the image contains ordinary + graph body dispatches and both inline + external waits.
    bool saw_ordinary_inline = false;
    bool saw_ordinary_external = false;
    bool saw_graph_body = false;
    for (const auto &patch : source.dispatches) {
        const auto d = source.load<CalendarDispatch>(patch.offset);
        const bool is_inline = d.waits_offset == patch.offset + offsetof(CalendarDispatch, inline_wait);
        if (patch.graph_body) {
            saw_graph_body = true;
        } else if (is_inline) {
            saw_ordinary_inline = true;
        } else if (d.waits_offset != 0) {
            saw_ordinary_external = true;
        }
    }
    EXPECT_TRUE(saw_ordinary_inline);
    EXPECT_TRUE(saw_ordinary_external);
    EXPECT_TRUE(saw_graph_body);

    BindTables ref_host{}, buf_host{};
    PercounterLayout layout{};
    layout.task_count = source.completion.tasks.size();
    layout.graph_invocation_count = invocations.size();
    layout.graph_invocations_offset = offsetof(BindTables, graph_invocations);
    layout.control_offset = offsetof(BindTables, control);
    layout.counters_offset = offsetof(BindTables, counters);
    ASSERT_LE(layout.task_count, ref_host.counters.size());
    for (size_t id = 0; id < layout.task_count; ++id) {
        auto &counter = ref_host.counters[id];
        for (size_t role = 0; role < 3; ++role) {
            counter.function_addresses[role] = 0x50000ULL + id * 0x100ULL + role * 0x10ULL;
            counter.kernel_ids[role] = static_cast<uint16_t>(10 + id * 3 + role);
        }
        counter.arguments_address = 0x90000ULL + id * 0x200ULL;
        counter.predicate_address = 0xA0000ULL + id * 0x40ULL;
        counter.prefetch = {256, 128, static_cast<uint16_t>(2 * sizeof(simpler::hbg::Tensor))};
        // Give even-indexed ordinary tasks argument replicas and odd-indexed ones none.
        counter.argument_replica_base = (id % 2 == 0) ? (0xD0000ULL + id * 0x1000ULL) : 0ULL;
    }
    buf_host = ref_host;

    std::vector<uint64_t> notifications(source.load<CalendarRangeHeader>(0).notify_slots_count);
    for (size_t i = 0; i < notifications.size(); ++i)
        notifications[i] = 0x20000ULL + i * 32ULL;

    // Bind in-place on a clone vs bind_range_calendar_to_buffer onto a separate destination buffer.
    RangeCalendarImage inplace = source;
    ASSERT_TRUE(bind_range_calendar(inplace, layout, &ref_host, notifications));

    std::vector<std::byte> dest_buf = source.bytes;
    ASSERT_TRUE(
        bind_range_calendar_to_buffer(source, layout, &buf_host, dest_buf.data(), dest_buf.size(), notifications)
    );

    // Source image bytes must remain completely untouched.
    EXPECT_EQ(source.bytes, pristine_bytes);
    // Bound output buffer must match in-place binding byte-for-byte.
    EXPECT_EQ(dest_buf, inplace.bytes);

    // Explicitly validate all 4 replicas for every dispatch record.
    for (const auto &patch : source.dispatches) {
        CalendarDispatch base_d{};
        std::memcpy(&base_d, dest_buf.data() + patch.offset, sizeof(base_d));
        const auto &counter = buf_host.counters[patch.global_task];
        const bool is_inline = base_d.waits_offset == patch.offset + offsetof(CalendarDispatch, inline_wait);
        if (is_inline) {
            EXPECT_NE(base_d.inline_wait.read_cmd, 0ULL);
        }
        for (uint32_t replica = 1; replica < CALENDAR_DISPATCH_REPLICAS; ++replica) {
            const uint32_t displacement = replica * patch.replica_stride;
            CalendarDispatch rep_d{};
            std::memcpy(&rep_d, dest_buf.data() + patch.offset + displacement, sizeof(rep_d));
            EXPECT_EQ(rep_d.done_add_cmd, base_d.done_add_cmd);
            EXPECT_EQ(rep_d.kernel_entry, base_d.kernel_entry);
            EXPECT_EQ(rep_d.kernel_id, base_d.kernel_id);
            EXPECT_EQ(rep_d.extra_offset, base_d.extra_offset);
            EXPECT_EQ(rep_d.profile_task_id, base_d.profile_task_id);
            EXPECT_EQ(rep_d.inline_wait.read_cmd, base_d.inline_wait.read_cmd);
            EXPECT_EQ(rep_d.inline_wait.target, base_d.inline_wait.target);
            if (is_inline) {
                EXPECT_EQ(rep_d.waits_offset, base_d.waits_offset + displacement);
            } else {
                EXPECT_EQ(rep_d.waits_offset, base_d.waits_offset);
            }
            if (!patch.graph_body && counter.argument_replica_base != 0) {
                auto expected_prefetch = counter.prefetch;
                expected_prefetch.tensor_distance = expected_prefetch.tensor_bytes;
                EXPECT_EQ(rep_d.prefetch_word, calendar_argument_prefetch_word(expected_prefetch));
                const uint64_t expected_args =
                    counter.argument_replica_base + expected_prefetch.tensor_bytes +
                    (replica - 1) *
                        calendar_argument_copy_bytes(expected_prefetch.tensor_bytes / sizeof(simpler::hbg::Tensor));
                EXPECT_EQ(rep_d.args_address, expected_args);
            } else {
                EXPECT_EQ(rep_d.args_address, base_d.args_address);
                EXPECT_EQ(rep_d.prefetch_word, base_d.prefetch_word);
            }
        }
    }
}

TEST_F(RangeCalendarCacheTest, BindRangeCalendarRejectsMismatchedInlineWaitMetadata) {
    RangeCalendarImage source;
    ASSERT_TRUE(build_range_calendar(inputs, graphs(), outer_count, clusters, &source, pmu));

    size_t inline_dispatch_idx = source.dispatches.size();
    size_t non_inline_dispatch_idx = source.dispatches.size();
    size_t external_wait_idx = source.waits.size();
    for (size_t i = 0; i < source.dispatches.size(); ++i) {
        const auto &dp = source.dispatches[i];
        const auto d = source.load<CalendarDispatch>(dp.offset);
        const bool is_inline = d.waits_offset == dp.offset + offsetof(CalendarDispatch, inline_wait);
        if (is_inline && inline_dispatch_idx == source.dispatches.size()) {
            inline_dispatch_idx = i;
        } else if (!is_inline && non_inline_dispatch_idx == source.dispatches.size()) {
            non_inline_dispatch_idx = i;
        }
    }
    for (size_t i = 0; i < source.waits.size(); ++i) {
        if (!source.waits[i].inlined) {
            external_wait_idx = i;
            break;
        }
    }
    ASSERT_LT(inline_dispatch_idx, source.dispatches.size());
    ASSERT_LT(non_inline_dispatch_idx, source.dispatches.size());
    ASSERT_LT(external_wait_idx, source.waits.size());
    const uint32_t valid_inline_wait_idx = source.dispatches[inline_dispatch_idx].inline_wait_index;
    ASSERT_LT(valid_inline_wait_idx, source.waits.size());
    ASSERT_TRUE(source.waits[valid_inline_wait_idx].inlined);

    const auto make_host_and_notifications = [&](BindTables &host, PercounterLayout &layout,
                                                 std::vector<uint64_t> &notifications) {
        host = BindTables{};
        layout = PercounterLayout{};
        layout.task_count = source.completion.tasks.size();
        layout.graph_invocation_count = invocations.size();
        layout.graph_invocations_offset = offsetof(BindTables, graph_invocations);
        layout.control_offset = offsetof(BindTables, control);
        layout.counters_offset = offsetof(BindTables, counters);
        ASSERT_LE(layout.task_count, host.counters.size());
        for (size_t id = 0; id < layout.task_count; ++id) {
            auto &counter = host.counters[id];
            for (size_t role = 0; role < 3; ++role) {
                counter.function_addresses[role] = 0x50000ULL + id * 0x100ULL + role * 0x10ULL;
                counter.kernel_ids[role] = static_cast<uint16_t>(10 + id * 3 + role);
            }
            counter.arguments_address = 0x90000ULL + id * 0x200ULL;
            counter.predicate_address = 0xA0000ULL + id * 0x40ULL;
        }
        notifications.resize(source.load<CalendarRangeHeader>(0).notify_slots_count);
        for (size_t i = 0; i < notifications.size(); ++i)
            notifications[i] = 0x20000ULL + i * 32ULL;
    };

    {
        BindTables host{};
        PercounterLayout layout{};
        std::vector<uint64_t> notifications;
        ASSERT_NO_FATAL_FAILURE(make_host_and_notifications(host, layout, notifications));
        auto valid = source;
        ASSERT_TRUE(bind_range_calendar(valid, layout, &host, notifications));
    }

    const auto expect_bind_rejected = [&](const char *label, auto mutate) {
        SCOPED_TRACE(label);
        RangeCalendarImage corrupted = source;
        mutate(corrupted);
        BindTables host{};
        PercounterLayout layout{};
        std::vector<uint64_t> notifications;
        ASSERT_NO_FATAL_FAILURE(make_host_and_notifications(host, layout, notifications));
        std::vector<std::byte> dest_buf = corrupted.bytes;
        EXPECT_FALSE(
            bind_range_calendar_to_buffer(corrupted, layout, &host, dest_buf.data(), dest_buf.size(), notifications)
        );
        BindTables inplace_host{};
        ASSERT_NO_FATAL_FAILURE(make_host_and_notifications(inplace_host, layout, notifications));
        EXPECT_FALSE(bind_range_calendar(corrupted, layout, &inplace_host, notifications));
    };

    expect_bind_rejected("missing inline_wait_index (UINT32_MAX)", [&](RangeCalendarImage &img) {
        img.dispatches[inline_dispatch_idx].inline_wait_index = UINT32_MAX;
    });
    expect_bind_rejected("out-of-bounds inline_wait_index", [&](RangeCalendarImage &img) {
        img.dispatches[inline_dispatch_idx].inline_wait_index = static_cast<uint32_t>(img.waits.size());
    });
    expect_bind_rejected("mismatched inline wait offset", [&](RangeCalendarImage &img) {
        img.waits[valid_inline_wait_idx].offset += sizeof(CalendarWait);
    });
    expect_bind_rejected("inline wait patch marked non-inlined", [&](RangeCalendarImage &img) {
        img.waits[valid_inline_wait_idx].inlined = false;
    });
    expect_bind_rejected("non-inline dispatch carries inline_wait_index", [&](RangeCalendarImage &img) {
        img.dispatches[non_inline_dispatch_idx].inline_wait_index = valid_inline_wait_idx;
    });
    expect_bind_rejected("external wait patch marked inlined", [&](RangeCalendarImage &img) {
        img.waits[external_wait_idx].inlined = true;
    });
}

TEST_F(RangeCalendarCacheTest, ConcurrentScratchPoolsAndSkeletonLookupAreThreadSafe) {
    RangeCalendarImage reference;
    ASSERT_NO_FATAL_FAILURE(check_build(reference));

    constexpr int kThreads = 4;
    constexpr int kIters = 64;
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
            std::vector<int32_t> fold_storage;
            std::vector<int64_t> folded;
            std::vector<CalendarPhase> skel;
            for (int iter = 0; iter < kIters; ++iter) {
                // 1. Concurrent flat control folding
                std::vector<TaskInput> fold_tasks = {
                    make_ordinary_task(1),
                    make_ordinary_task(2),
                    make_ordinary_task(0),
                    make_ordinary_task(1),
                };
                std::array<std::vector<int32_t>, 4> fold_rows{{{}, {}, {0, 1}, {2}}};
                for (size_t i = 0; i < fold_tasks.size(); ++i) {
                    fold_tasks[i].fanin_count = static_cast<int32_t>(fold_rows[i].size());
                    fold_tasks[i].fanin_ids = fold_rows[i].empty() ? nullptr : fold_rows[i].data();
                }
                if (!percounter_fold_dependency_tasks_flat(fold_tasks, fold_storage, folded) || folded.size() != 1U) {
                    failures.fetch_add(1);
                    return;
                }

                // 2. Concurrent skeleton planning + warm cache lookup + lazy materialization
                if (!plan_calendar_phases_skeleton(outer, graphs(), &skel) || skel.size() != phases.size()) {
                    failures.fetch_add(1);
                    return;
                }
                auto local_inputs = inputs;
                for (size_t i = 0; i < skel.size(); ++i)
                    local_inputs[i].phase = &skel[i];
                std::shared_ptr<const RangeCalendarImage> hit;
                if (lookup_cached_range_calendar(
                        local_inputs, graphs(), outer_count, clusters, &hit, pmu, &cache, outer_plan_uid
                    ) != RangeCalendarLookupStatus::HIT ||
                    hit == nullptr) {
                    failures.fetch_add(1);
                    return;
                }
                if ((iter + t) % 4 == 0) {
                    std::vector<uint32_t> local_pos(outer.size(), UINT32_MAX);
                    for (uint32_t id : phases[0].task_ids)
                        local_pos[id] = 0;
                    for (uint32_t id : phases[3].task_ids)
                        local_pos[id] = 0;
                    calendar_phase_detail::apply_ordinary_placement_skeleton(outer, local_pos, skel);
                    if (skel.size() != phases.size() - 1) {
                        failures.fetch_add(1);
                        return;
                    }
                }
                if ((iter + t) % 8 == 0) {
                    for (auto &phase : skel) {
                        if (!calendar_phase_detail::materialize_calendar_phase(phase, outer, graphs())) {
                            failures.fetch_add(1);
                            return;
                        }
                    }
                }

                // 3. Concurrent build_tables (both Graph and No-Graph paths)
                PercounterLayout layout{};
                const bool use_graph = ((iter + t) % 2) == 0;
                const GraphLayoutInput gl =
                    use_graph ? GraphLayoutInput{6, 2, 2 * sizeof(PercounterGraphTemplate)} : GraphLayoutInput{};
                const auto &bt_tasks = use_graph ? outer : fold_tasks;
                const GraphPlanInput bt_graph = use_graph ? graphs() : GraphPlanInput{};
                if (!plan_layout(bt_tasks.size(), 32, &layout, clusters, 0, gl)) {
                    failures.fetch_add(1);
                    return;
                }
                constexpr size_t kAlign = alignof(PercounterControl);
                const size_t total_size = static_cast<size_t>(layout.total_size);
                std::vector<uint8_t> region(total_size + kAlign, 0);
                void *aligned_ptr = region.data();
                size_t space = region.size();
                if (std::align(kAlign, total_size, aligned_ptr, space) == nullptr ||
                    !build_tables(bt_tasks, layout, aligned_ptr, {}, bt_graph)) {
                    failures.fetch_add(1);
                    return;
                }
            }
        });
    }
    for (auto &w : workers)
        w.join();
    EXPECT_EQ(failures.load(), 0);
}

TEST_F(RangeCalendarCacheTest, CachePreservesLazyNotifyResetPartitionAndBindAcrossHit) {
    // Use clusters = 4 with 1-block producers -> 2-block consumer -> trailing consumer so each Graph introduces a
    // deferred FUSED_FANIN slot, plus a trailing 5-producer ordinary tail so FANIN summary remapping is exercised too.
    constexpr uint32_t kClusters = 4;
    const BodyTaskShape single_aic{1, false, false, 1, 1};
    const BodyTaskShape pair_aic{1, false, false, 2, 2};
    const BodyTaskShape body_shapes[]{single_aic, single_aic, pair_aic, single_aic};
    const int32_t body_offsets[]{0, 0, 0, 2, 3};
    const int32_t body_fanins[]{0, 1, 2};
    HostGraphTemplate fanin_body;
    ASSERT_EQ(
        build_graph_template(body_shapes, 4, body_offsets, body_fanins, 3, kClusters * 3, &fanin_body).status,
        TemplateStatus::OK
    );
    const std::array<HostGraphTemplate, 2> local_bodies{fanin_body, fanin_body};
    const std::array<GraphInvocationInput, 2> local_invs{{{4, 0}, {6, 1}}};
    const GraphPlanInput local_graphs{local_bodies.data(), local_bodies.size(), local_invs.data(), local_invs.size()};
    const std::vector<std::vector<int32_t>> local_fanins{{},  {},  {0, 1}, {2}, {3}, {3}, {4, 5},
                                                         {6}, {6}, {6},    {6}, {6}, {6}, {8, 9, 10, 11, 12}};
    std::vector<TaskInput> local_outer(local_fanins.size());
    for (size_t i = 0; i < local_outer.size(); ++i) {
        local_outer[i].active_mask = 1;
        local_outer[i].fanin_count = static_cast<int32_t>(local_fanins[i].size());
        local_outer[i].fanin_ids = local_fanins[i].data();
    }
    local_outer[0].barrier_resources_available = true;
    local_outer[2].block_num = 2;
    local_outer[3].phase_anchor = true;
    local_outer[5].inline_completed = true;
    local_outer[7].has_predicate = true;
    for (size_t i = 8; i <= 12; ++i)
        local_outer[i].may_defer = true;
    local_outer[13].block_num = 2;
    local_outer[4].graph_invocation = 0;
    local_outer[6].graph_invocation = 1;
    std::vector<CalendarPhase> local_phases;
    ASSERT_TRUE(plan_calendar_phases(local_outer, local_graphs, &local_phases));
    ASSERT_EQ(local_phases.size(), 4U);
    std::vector<std::shared_ptr<CalendarPlan>> local_plans(local_phases.size());
    std::vector<RangeCalendarInput> local_inputs;
    for (size_t i = 0; i < local_phases.size(); ++i) {
        local_plans[i] = std::make_shared<CalendarPlan>();
        ASSERT_TRUE(build_static_calendar(local_phases[i].tasks, kClusters, {}, local_plans[i].get()));
        local_inputs.push_back({&local_phases[i], local_plans[i], false});
    }

    CalendarCache local_cache;
    RangeCalendarImage reference, miss_image, hit_image;
    ASSERT_TRUE(build_range_calendar(local_inputs, local_graphs, local_outer.size(), kClusters, &reference, nullptr));
    ASSERT_TRUE(build_cached_range_calendar(
        local_inputs, local_graphs, local_outer.size(), kClusters, &miss_image, nullptr, &local_cache, outer_plan_uid
    ));
    expect_same_image(reference, miss_image);
    ASSERT_EQ(local_cache.range_images.size(), 1U);
    const auto retained = local_cache.range_images.front()->image;
    const auto header = miss_image.load<CalendarRangeHeader>(0);
    EXPECT_GT(header.head_notify_slots_count, 0U);
    EXPECT_LT(header.head_notify_slots_count, header.notify_slots_count - 1U);
    ASSERT_EQ(miss_image.invocation_notify_resets.size(), local_invs.size());
    EXPECT_GE(miss_image.invocation_notify_resets[0].begin, header.head_notify_slots_count);
    EXPECT_LT(miss_image.invocation_notify_resets[0].begin, miss_image.invocation_notify_resets[0].end);
    EXPECT_EQ(miss_image.invocation_notify_resets[0].end, miss_image.invocation_notify_resets[1].begin);
    EXPECT_LT(miss_image.invocation_notify_resets[1].begin, miss_image.invocation_notify_resets[1].end);
    EXPECT_LE(miss_image.invocation_notify_resets[1].end, header.notify_slots_count - 1U);

    // Cache hit returns the exact same remap metadata and per-invocation ranges.
    ASSERT_TRUE(build_cached_range_calendar(
        local_inputs, local_graphs, local_outer.size(), kClusters, &hit_image, nullptr, &local_cache, outer_plan_uid
    ));
    EXPECT_EQ(local_cache.range_images.size(), 1U);
    expect_same_image(miss_image, hit_image);

    struct FullBindTables {
        PercounterControl control{};
        std::array<PercounterCounter, 32> counters{};
        std::array<PercounterGraphInvocation, 4> graph_invocations{};
    };
    const auto slot_index_for = [](const std::vector<uint64_t> &notifications, uint64_t addr) -> uint32_t {
        for (size_t i = 0; i < notifications.size(); ++i) {
            if (notifications[i] == addr) return static_cast<uint32_t>(i);
        }
        return UINT32_MAX;
    };
    const auto bind_with_graphs = [&](RangeCalendarImage &img, FullBindTables &host, uint64_t slot_base) {
        PercounterLayout layout{};
        layout.task_count = img.completion.tasks.size();
        layout.control_offset = offsetof(FullBindTables, control);
        layout.counters_offset = offsetof(FullBindTables, counters);
        layout.graph_invocation_count = local_invs.size();
        layout.graph_invocations_offset = offsetof(FullBindTables, graph_invocations);
        for (size_t id = 0; id < layout.task_count; ++id) {
            host.counters[id].arguments_address = 0x4000 + id * 8;
            host.counters[id].function_addresses[0] = 0x5000 + id * 4;
        }
        std::vector<uint64_t> notifications(header.notify_slots_count);
        for (size_t i = 0; i < notifications.size(); ++i)
            notifications[i] = slot_base + i * 32;
        ASSERT_TRUE(bind_range_calendar(img, layout, &host, notifications));
        EXPECT_EQ(img.load<CalendarRangeHeader>(0).progress_notify, notifications.back());
        ASSERT_EQ(img.completion_slot_remap.size(), img.completion.slot_count);
        ASSERT_EQ(img.fanin_slot_remap.size(), img.fanin_slot_count);
        bool saw_fanin = false;
        bool saw_fused_head = false;
        bool saw_fused_g0 = false;
        bool saw_fused_g1 = false;
        bool saw_completion = false;
        bool saw_fused_producer = false;
        for (const auto &wait : img.waits) {
            const uint64_t wait_addr = img.load<CalendarWait>(wait.offset).read_cmd & ~CALENDAR_WAIT_TAG_MASK;
            const uint32_t idx = slot_index_for(notifications, wait_addr);
            if (wait.kind == RangeCalendarImage::WaitKind::FANIN) {
                ASSERT_LT(wait.index, img.fanin_slot_remap.size());
                EXPECT_EQ(wait_addr, notifications[img.fanin_slot_remap[wait.index]]);
                EXPECT_LT(idx, header.head_notify_slots_count);
                for (uint32_t p = 1; p <= wait.target; ++p) {
                    const uint32_t prod_off = wait.offset + static_cast<uint32_t>(p * sizeof(CalendarWait));
                    const auto it = std::find_if(img.waits.begin(), img.waits.end(), [&](const auto &w) {
                        return w.offset == prod_off && w.kind == RangeCalendarImage::WaitKind::COMPLETION;
                    });
                    ASSERT_NE(it, img.waits.end());
                    const uint64_t prod_addr = img.load<CalendarWait>(it->offset).read_cmd & ~CALENDAR_WAIT_TAG_MASK;
                    ASSERT_LT(it->index, img.completion.tasks.size());
                    const uint32_t raw_slot = img.completion.tasks[it->index].slot;
                    ASSERT_LT(raw_slot, img.completion_slot_remap.size());
                    EXPECT_EQ(slot_index_for(notifications, prod_addr), img.completion_slot_remap[raw_slot]);
                    EXPECT_EQ(prod_addr, host.counters[it->index].completion_notify_address);
                    EXPECT_NE(prod_addr, wait_addr);
                }
                saw_fanin = true;
            } else if (wait.kind == RangeCalendarImage::WaitKind::FUSED_FANIN) {
                ASSERT_LT(wait.index, img.fused_fanins.size());
                const auto &group = img.fused_fanins[wait.index];
                ASSERT_LT(group.slot, img.fanin_slot_remap.size());
                EXPECT_EQ(wait_addr, notifications[img.fanin_slot_remap[group.slot]]);
                ASSERT_GT(group.producer_count, 0U);
                for (uint32_t p = 0; p < group.producer_count; ++p)
                    EXPECT_EQ(wait_addr, host.counters[group.producers[p]].completion_notify_address);
                if (group.producers[0] < local_outer.size()) {
                    EXPECT_LT(idx, header.head_notify_slots_count);
                    saw_fused_head = true;
                } else if (group.producers[0] < local_outer.size() + 4U) {
                    EXPECT_GE(idx, host.graph_invocations[0].notify_reset_begin);
                    EXPECT_LT(idx, host.graph_invocations[0].notify_reset_end);
                    saw_fused_g0 = true;
                } else {
                    EXPECT_GE(idx, host.graph_invocations[1].notify_reset_begin);
                    EXPECT_LT(idx, host.graph_invocations[1].notify_reset_end);
                    saw_fused_g1 = true;
                }
            } else if (wait.kind == RangeCalendarImage::WaitKind::COMPLETION) {
                EXPECT_EQ(wait_addr, host.counters[wait.index].completion_notify_address);
                EXPECT_LT(idx, header.notify_slots_count - 1U);
                saw_completion = true;
            } else if (wait.kind == RangeCalendarImage::WaitKind::FUSED_PRODUCER) {
                EXPECT_EQ(wait_addr, host.counters[wait.index].completion_notify_address);
                EXPECT_LT(idx, header.notify_slots_count - 1U);
                saw_fused_producer = true;
            }
        }
        EXPECT_TRUE(saw_fanin);
        EXPECT_TRUE(saw_fused_head);
        EXPECT_TRUE(saw_fused_g0);
        EXPECT_TRUE(saw_fused_g1);
        EXPECT_TRUE(saw_completion);
        EXPECT_TRUE(saw_fused_producer);
    };

    FullBindTables miss_host{}, hit_host{};
    ASSERT_NO_FATAL_FAILURE(bind_with_graphs(miss_image, miss_host, 0x10000));
    ASSERT_NO_FATAL_FAILURE(bind_with_graphs(hit_image, hit_host, 0x90000));
    for (size_t g = 0; g < local_invs.size(); ++g) {
        EXPECT_EQ(miss_host.graph_invocations[g].notify_reset_begin, miss_image.invocation_notify_resets[g].begin);
        EXPECT_EQ(miss_host.graph_invocations[g].notify_reset_end, miss_image.invocation_notify_resets[g].end);
        EXPECT_EQ(hit_host.graph_invocations[g].notify_reset_begin, miss_host.graph_invocations[g].notify_reset_begin);
        EXPECT_EQ(hit_host.graph_invocations[g].notify_reset_end, miss_host.graph_invocations[g].notify_reset_end);
    }

    // Direct binding must reuse the retained image without patching its bytes.
    std::shared_ptr<const RangeCalendarImage> shared_hit;
    RangeCalendarImage owned_unused;
    ASSERT_TRUE(build_cached_range_calendar_shared(
        local_inputs, local_graphs, local_outer.size(), kClusters, &shared_hit, &owned_unused, nullptr, &local_cache,
        outer_plan_uid
    ));
    ASSERT_NE(shared_hit, nullptr);
    EXPECT_EQ(shared_hit, retained);
    EXPECT_TRUE(owned_unused.bytes.empty());

    FullBindTables direct_host{};
    PercounterLayout direct_layout{};
    direct_layout.task_count = shared_hit->completion.tasks.size();
    direct_layout.control_offset = offsetof(FullBindTables, control);
    direct_layout.counters_offset = offsetof(FullBindTables, counters);
    direct_layout.graph_invocation_count = local_invs.size();
    direct_layout.graph_invocations_offset = offsetof(FullBindTables, graph_invocations);
    for (size_t id = 0; id < direct_layout.task_count; ++id) {
        direct_host.counters[id].arguments_address = 0x4000 + id * 8;
        direct_host.counters[id].function_addresses[0] = 0x5000 + id * 4;
    }
    std::vector<uint64_t> direct_notifications(header.notify_slots_count);
    for (size_t i = 0; i < direct_notifications.size(); ++i)
        direct_notifications[i] = 0x90000 + i * 32;
    std::vector<std::byte> direct_buffer = shared_hit->bytes;
    ASSERT_TRUE(bind_range_calendar_to_buffer(
        *shared_hit, direct_layout, &direct_host, direct_buffer.data(), direct_buffer.size(), direct_notifications
    ));
    ASSERT_EQ(direct_buffer.size(), hit_image.bytes.size());
    EXPECT_EQ(std::memcmp(direct_buffer.data(), hit_image.bytes.data(), direct_buffer.size()), 0);
    for (size_t id = 0; id < direct_layout.task_count; ++id) {
        EXPECT_EQ(direct_host.counters[id].completion_notify_address, hit_host.counters[id].completion_notify_address);
        EXPECT_EQ(direct_host.counters[id].completion_notify_target, hit_host.counters[id].completion_notify_target);
        EXPECT_EQ(direct_host.counters[id].calendar_defer_bit, hit_host.counters[id].calendar_defer_bit);
    }
    for (size_t g = 0; g < local_invs.size(); ++g) {
        EXPECT_EQ(
            direct_host.graph_invocations[g].notify_reset_begin, hit_host.graph_invocations[g].notify_reset_begin
        );
        EXPECT_EQ(direct_host.graph_invocations[g].notify_reset_end, hit_host.graph_invocations[g].notify_reset_end);
    }
    // Immutable cached image must remain untouched (progress_notify == 0).
    EXPECT_EQ(shared_hit->load<CalendarRangeHeader>(0).progress_notify, 0ULL);
}

}  // namespace
}  // namespace simpler::percounter
