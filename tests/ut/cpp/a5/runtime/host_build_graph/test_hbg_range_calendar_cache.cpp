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
#include "calendar_test_builder.h"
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

void expect_same_image(const CalendarImage &expected, const CalendarImage &actual) {
    ASSERT_EQ(expected.bytes.size(), actual.bytes.size());
    const auto mismatch = std::mismatch(expected.bytes.begin(), expected.bytes.end(), actual.bytes.begin());
    EXPECT_EQ(mismatch.first, expected.bytes.end()) << "source byte " << mismatch.first - expected.bytes.begin();
    EXPECT_EQ(expected.sample_offsets, actual.sample_offsets);
    EXPECT_EQ(expected.dispatch_stride, actual.dispatch_stride);
    EXPECT_EQ(expected.dispatch_begin, actual.dispatch_begin);
    EXPECT_EQ(expected.auxiliary_end, actual.auxiliary_end);
    EXPECT_EQ(expected.barrier_only_completion, actual.barrier_only_completion);
    EXPECT_EQ(expected.header.barrier_kinds_offset, actual.header.barrier_kinds_offset);
    EXPECT_EQ(expected.header.barrier_count, actual.header.barrier_count);
    EXPECT_EQ(expected.exclusive_urma_task_count, actual.exclusive_urma_task_count);
    EXPECT_EQ(expected.sync_widths, actual.sync_widths);
    EXPECT_EQ(expected.fanin_slot_count, actual.fanin_slot_count);
    EXPECT_EQ(expected.uses_cluster_input_share, actual.uses_cluster_input_share);
    EXPECT_EQ(expected.has_task_timing, actual.has_task_timing);
    EXPECT_EQ(expected.active_worker_end, actual.active_worker_end);
    EXPECT_EQ(expected.completion.slot_count, actual.completion.slot_count);
    expect_same_records(expected.completion.tasks, actual.completion.tasks, [](const auto &task) {
        return std::tie(task.slot, task.target, task.defer_bit);
    });
    expect_same_records(expected.waits, actual.waits, [](const auto &patch) {
        return std::tie(patch.offset, patch.kind, patch.index, patch.target, patch.inlined);
    });
    expect_same_records(expected.dispatches, actual.dispatches, [](const auto &patch) {
        return std::tie(patch.offset, patch.global_task, patch.role, patch.inline_wait_index);
    });
    expect_same_records(expected.extras, actual.extras, [](const auto &patch) {
        return std::tie(patch.offset, patch.global_task);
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
        ASSERT_TRUE(plan_test_calendar(outer, graphs(), &phases));
        for (size_t i = 0; i < inputs.size(); ++i)
            inputs[i].phase = &phases.at(i);
    }

    OuterCalendarPlan outer_plan;
    std::shared_ptr<const GraphCalendarPlan> first, second;

    void encode() {
        ASSERT_TRUE(
            encode_outer_calendar(phases, {inputs[0].plan, inputs[3].plan}, graphs(), outer_count, clusters, outer_plan)
        );
        first = encode_graph_calendar(phases[1], *inputs[1].plan, clusters);
        ASSERT_TRUE(first);
        second = inputs[2].plan == inputs[1].plan ? first : encode_graph_calendar(phases[2], *inputs[2].plan, clusters);
        ASSERT_TRUE(second);
    }

    bool assemble(CalendarImage &image) const {
        return assemble_calendar(
            {{&outer_plan.source, &outer_plan.graph_slots[0].before, -1, inputs[0].sample},
             {&first->source, &first->body, 0, inputs[1].sample},
             {&second->source, &second->body, 1, inputs[2].sample},
             {&outer_plan.source, &outer_plan.tail, -1, inputs[3].sample}},
            graphs(), outer_count, clusters, &image, pmu
        );
    }
};

struct BindTables {
    PercounterControl control{};
    std::array<PercounterCounter, 20> counters{};
};

void check_bind(CalendarImage &reference, CalendarImage &cached, uint32_t run) {
    BindTables reference_host{}, cached_host{};
    PercounterLayout layout{};
    layout.task_count = reference.task_count;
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
        counter.prefetch = {64 * run, 2, 1};
    }
    cached_host = reference_host;
    std::vector<uint64_t> notifications(reference.load<CalendarHeader>(0).notify_slots_count);
    for (size_t i = 0; i < notifications.size(); ++i)
        notifications[i] = base + i * 32;
    ASSERT_TRUE(bind_calendar(reference, layout, &reference_host, notifications));
    ASSERT_TRUE(bind_calendar(cached, layout, &cached_host, notifications));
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
    inputs[2].plan = inputs[1].plan;
    ASSERT_NO_FATAL_FAILURE(encode());
    ASSERT_EQ(first, second);
    for (unsigned pass = 0; pass < 2; ++pass) {
        CalendarImage image;
        ASSERT_TRUE(assemble(image));
        EXPECT_EQ(image.exclusive_urma_task_count, 2U);
        const auto &h = image.header;
        BindTables tables{};
        PercounterLayout layout{};
        layout.task_count = image.task_count;
        layout.control_offset = offsetof(BindTables, control);
        layout.counters_offset = offsetof(BindTables, counters);
        ASSERT_LE(layout.task_count, tables.counters.size());
        std::vector<uint64_t> notifications(h.notify_slots_count);
        for (size_t i = 0; i < notifications.size(); ++i)
            notifications[i] = 0x1000 + 32 * i;
        ASSERT_TRUE(bind_calendar(image, layout, &tables, notifications));
        std::vector<uint8_t> storage(h.execution_bytes + 127, 0xa5);
        auto *base = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(storage.data()) + 127) & ~uintptr_t{127});
        std::memcpy(base, image.bytes.data(), h.source_bytes);
        const auto &wire = *reinterpret_cast<const CalendarHeader *>(base);
        uint32_t cursor = 0;
        for (uint32_t inv = 0; inv < 2; ++inv) {
            const auto end = inv == 0 ? 2u : h.span_count;
            ASSERT_TRUE(
                relocate_calendar_completion(wire, tables.counters.data(), layout.task_count, 0, cursor, inv + 1, end)
            );
            const auto writer = test_graph_writer(base, inv, tables.counters.data(), image.instances[inv].body_base);
            ASSERT_TRUE(test_write_graph(writer));
            ASSERT_EQ(writer.graph.exit_count, 1U);
            const auto *extra =
                reinterpret_cast<const CalendarExecutionExtra *>(base + writer.graph.auxiliary + writer.task(0).extra);
            EXPECT_EQ(extra->task_id, outer_count + inv);
            EXPECT_EQ(extra->may_defer, CALENDAR_MAY_DEFER | CALENDAR_MAY_DEFER_EXCLUSIVE_URMA_ROW);
            ASSERT_NE(tables.counters[extra->task_id].completion_notify_address, 0U);
        }
        std::array<unsigned, 2> exits{};
        for (uint32_t worker = 0; worker < h.worker_count; ++worker) {
            ASSERT_TRUE(assemble_calendar_lane(base, wire, worker));
            const auto lane = image.load<CalendarLane>(h.lanes_offset + worker * sizeof(CalendarLane));
            const auto *rows = reinterpret_cast<const CalendarExecutionRow *>(base + lane.rows_offset);
            for (uint32_t j = 0; j < lane.row_count; ++j) {
                const auto &row = rows[j];
                if (!calendar_row_is_sync_all(row.flags) || row.wait_count == 0) continue;
                ASSERT_GT(row.mix_delta, 0U);
                const auto invocation = phases.at(row.mix_delta - 1).invocation;
                if (invocation < 0) continue;
                ++exits.at(invocation);
                ASSERT_EQ(row.wait_count, 1U);
                const auto &binding = calendar_graph_binding(wire, invocation);
                ASSERT_EQ(row.dispatch_and_barriers, binding.auxiliary);
                const auto wait = *reinterpret_cast<const CalendarWait *>(base + row.dispatch_and_barriers);
                const auto id = outer_count + invocation;
                EXPECT_EQ(wait.read_cmd, tables.counters[id].completion_notify_address | CALENDAR_WAIT_DEFER);
                EXPECT_EQ(wait.target >> 32, id);
            }
        }
        EXPECT_EQ(exits, (std::array<unsigned, 2>{1, 1}));
    }
}

TEST_F(RangeCalendarCacheTest, DirectAssemblyAfterReleasingSchedulingStorage) {
    ASSERT_NO_FATAL_FAILURE(encode());
    CalendarImage reference;
    ASSERT_TRUE(build_calendar(inputs, graphs(), outer_count, clusters, &reference));
    ASSERT_GT(reference.fusion_counts[2] + reference.fusion_counts[3] + reference.fusion_counts[4], 0U);
    ASSERT_GT(reference.header.barrier_count, 0U);
    const auto initial = reference.load<CalendarHeader>(0);
    EXPECT_NE(initial.bootstrap_lane_cut, 0U);
    phases.clear();
    for (auto &input : inputs)
        input = {};
    const auto barriers = range_calendar_detail::barrier_planning_call_counter().load();
    const auto waits = range_calendar_detail::paced_wait_planning_call_counter().load();
    for (uint32_t run = 0; run < 2; ++run) {
        CalendarImage image;
        ASSERT_TRUE(assemble(image));
        expect_same_image(reference, image);
        auto other = reference;
        check_bind(other, image, run);
    }
    inputs[2].sample = true;
    pmu = metadata.data();
    CalendarImage sampled;
    ASSERT_TRUE(assemble(sampled));
    ASSERT_EQ(sampled.sample_offsets.size(), 4u);
    EXPECT_EQ(sampled.sample_offsets[2], sizeof(CalendarSampleHeader));
    EXPECT_EQ(sampled.sample_offsets[1], 0U);
    EXPECT_EQ(
        sampled.load<CalendarHeader>(0).sample_bytes,
        sizeof(CalendarSampleHeader) + sizeof(CalendarTiming) * second->body.row_count
    );
    EXPECT_EQ(barriers, range_calendar_detail::barrier_planning_call_counter().load());
    EXPECT_EQ(waits, range_calendar_detail::paced_wait_planning_call_counter().load());
}

TEST_F(RangeCalendarCacheTest, ConcurrentCallsShareOnlyReadOnlyRows) {
    ASSERT_NO_FATAL_FAILURE(encode());
    std::promise<void> start;
    auto gate = start.get_future().share();
    const auto call = [&] {
        CalendarImage image;
        gate.wait();
        EXPECT_TRUE(assemble(image));
        return image;
    };
    auto a = std::async(std::launch::async, call);
    auto b = std::async(std::launch::async, call);
    start.set_value();
    auto x = a.get();
    auto y = b.get();
    ASSERT_NE(x.bytes.data(), y.bytes.data());
    expect_same_image(x, y);
    x.bytes[0] = std::byte{0};
    EXPECT_NE(x.bytes[0], y.bytes[0]);
}

TEST_F(RangeCalendarCacheTest, ChangingBodySizeMovesLaterInvocationWithoutReplacingItsRows) {
    invocations[1].template_index = 1;
    ASSERT_NO_FATAL_FAILURE(encode());
    const auto retained = second;
    CalendarImage image;
    ASSERT_TRUE(assemble(image));
    const auto old_body_size = bodies[0].tasks.size();
    // Appending a consumer turns the deferred sink into an internal task.
    auto &changed = bodies[0];
    changed.tasks.back().sink = false;
    auto last = changed.tasks.back();
    last.may_defer = false;
    last.sink = true;
    changed.tasks.push_back(last);
    changed.fanin_indices.push_back(static_cast<int32_t>(old_body_size - 1));
    changed.fanin_offsets.push_back(static_cast<int32_t>(changed.fanin_indices.size()));
    ++changed.executable_blocks;
    rebuild_phases();
    auto plan = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(phases[1].tasks, clusters, {}, plan.get(), {.stable_mix_blocks = true}));
    inputs[1].plan = plan;

    first = encode_graph_calendar(phases[1], *plan, clusters);
    ASSERT_TRUE(first);
    const auto before = range_calendar_detail::barrier_planning_call_counter().load();
    ASSERT_TRUE(assemble(image));
    EXPECT_EQ(second, retained);
    const uint32_t global = outer_count + old_body_size + 1;
    const auto g = image.load<CalendarGraphBinding>(image.header.patch_offset + sizeof(CalendarGraphBinding));
    const auto task = image.load<CalendarGraphTask>(g.tasks + sizeof(CalendarGraphTask));
    EXPECT_NE(task.bindings[0], UINT32_MAX);
    EXPECT_GE(g.bindings, image.header.source_bytes);
    EXPECT_GE(g.auxiliary, image.header.source_bytes);
    EXPECT_EQ(image.task_count, global + g.task_count);
    const auto range =
        image.load<CalendarCompletionRange>(image.header.completion_ranges + 2 * sizeof(CalendarCompletionRange));
    EXPECT_EQ(range.task_base, global);
    EXPECT_EQ(before, range_calendar_detail::barrier_planning_call_counter().load());
}

TEST_F(RangeCalendarCacheTest, LayoutRejectsInvalidShellIndicesBeforeAllocatingTables) {
    ASSERT_NO_FATAL_FAILURE(encode());
    for (const int64_t id : {-1, 3, 4, 8}) {
        SCOPED_TRACE(id);
        invocations[1].shell_task_id = id;
        CalendarImage image;
        EXPECT_FALSE(assemble(image));
    }
}

TEST_F(RangeCalendarCacheTest, RepeatedBodySharesLocalTablesButOwnsDeviceOutputs) {
    ASSERT_NO_FATAL_FAILURE(encode());
    const auto &source = outer_plan.source;
    ASSERT_NE(source.ordinary, nullptr);
    const auto &outer = *source.ordinary;
    ASSERT_FALSE(outer.bindings.dispatches.empty());
    EXPECT_TRUE(source.fusions.empty());
    EXPECT_TRUE(source.waits.empty());
    const std::vector<CalendarSelection> selected{
        {&source, &outer_plan.graph_slots[0].before, -1},
        {&first->source, &first->body, 0},
        {&second->source, &second->body, 1, false, 1},
        {&source, &outer_plan.tail, -1}
    };
    CalendarUpload upload;
    CalendarImage image;
    ASSERT_TRUE(layout_calendar(selected, graphs(), outer_count, clusters, outer, false, upload, image));
    const auto &h = image.header;
    ASSERT_EQ(h.span_count, 4U);
    image.bytes.resize(h.source_bytes);
    ASSERT_TRUE(write_calendar(selected, graphs(), upload, image, nullptr));
    EXPECT_EQ(image.fixed, &outer.bindings);
    EXPECT_TRUE(image.dispatches.empty());
    EXPECT_TRUE(image.waits.empty());
    EXPECT_TRUE(image.extras.empty());
    EXPECT_EQ(image.bindings().completion.tasks.size(), outer_count);
    const auto left = image.load<CalendarSpanRecord>(h.span_offset + sizeof(CalendarSpanRecord));
    const auto right = image.load<CalendarSpanRecord>(h.span_offset + 2 * sizeof(CalendarSpanRecord));
    EXPECT_EQ(left.slices_offset, right.slices_offset);
    EXPECT_EQ(left.rows_offset, right.rows_offset);
    EXPECT_NE(left.binding_offset, right.binding_offset);
    EXPECT_EQ(image.task_count, outer_count + 2 * bodies[0].tasks.size());
    EXPECT_TRUE(first->source.exits.empty());
    EXPECT_TRUE(first->source.tasks.empty());
    EXPECT_TRUE(first->source.waits.empty());
    EXPECT_TRUE(first->source.members.empty());
    const auto a = image.load<CalendarGraphBinding>(h.patch_offset);
    const auto b = image.load<CalendarGraphBinding>(h.patch_offset + sizeof(CalendarGraphBinding));
    ASSERT_EQ(a.tasks, b.tasks);
    EXPECT_EQ(a.tasks, left.rows_offset + first->body.graph_tasks);
    EXPECT_LE(a.exits + a.exit_count * sizeof(uint32_t), left.rows_offset + first->body.record_bytes);
    ASSERT_EQ(a.waits, b.waits);
    ASSERT_EQ(a.exits, b.exits);
    EXPECT_GE(a.bindings, h.source_bytes);
    EXPECT_LE(a.bindings + a.binding_count * sizeof(CalendarDispatch), b.bindings);
    EXPECT_LE(a.auxiliary + a.auxiliary_bytes, b.auxiliary);
    EXPECT_LE(b.auxiliary + b.auxiliary_bytes, h.execution_bytes);
    for (const auto &patch : image.bindings().dispatches)
        EXPECT_LT(patch.global_task, outer_count);
}

TEST_F(RangeCalendarCacheTest, MixedHitBindsEveryReplicaAndClearsOnlyUnusedSlots) {
    ASSERT_NO_FATAL_FAILURE(encode());
    const auto &outer = *outer_plan.source.ordinary;
    auto selected = outer_plan.sequence;
    ASSERT_EQ(selected.size(), 4u);
    selected[1] = {&first->source, &first->body, 0};
    selected[2] = {&first->source, &first->body, 1, false, 1};
    CalendarUpload upload;
    CalendarImage image;
    ASSERT_TRUE(layout_calendar(selected, graphs(), outer_count, clusters, outer, false, upload, image));
    ASSERT_TRUE(image.sample_offsets.empty());
    ASSERT_TRUE(outer_plan.source.tasks.empty());
    EXPECT_EQ(image.active_slices, outer.resources.active_slices + 2 * first->body.active_lanes);
    EXPECT_EQ(image.header.barrier_count, outer.resources.barriers + 2 * first->body.barrier_count);
    EXPECT_EQ(image.fanin_slots, outer.resources.fanins + 2 * first->body.fanin_count);
    EXPECT_EQ(upload.spans[1].references, 2U);
    EXPECT_EQ(upload.spans[2].references, 0U);
    EXPECT_EQ(outer_plan.sequence[1].span, nullptr);
    EXPECT_EQ(outer_plan.sequence[2].span, nullptr);

    constexpr auto poison = std::byte{0xa5};
    image.bytes.assign(image.header.source_bytes, poison);
    ASSERT_TRUE(write_calendar(selected, graphs(), upload, image, nullptr));
    const auto &bindings = image.bindings();
    std::vector<bool> occupied(bindings.dispatch_stride / sizeof(CalendarDispatch));
    for (const auto &d : bindings.dispatches) {
        const auto slot = (d.offset - bindings.dispatch_begin) / sizeof(CalendarDispatch);
        ASSERT_LT(slot, occupied.size());
        EXPECT_FALSE(occupied[slot]);
        occupied[slot] = true;
    }
    ASSERT_NE(std::count(occupied.begin(), occupied.end(), false), 0);
    for (uint32_t r = 0; r < CALENDAR_DISPATCH_REPLICAS; ++r) {
        const auto base = bindings.dispatch_begin + r * bindings.dispatch_stride;
        for (size_t slot = 0; slot < occupied.size(); ++slot) {
            const auto *record = image.data() + base + slot * sizeof(CalendarDispatch);
            const auto value = occupied[slot] ? poison : std::byte{};
            EXPECT_EQ(std::count(record, record + sizeof(CalendarDispatch), value), sizeof(CalendarDispatch));
        }
    }

    CalendarImage reference;
    ASSERT_TRUE(assemble(reference));
    BindTables tables{}, reference_tables{};
    PercounterLayout layout{};
    layout.task_count = image.task_count;
    layout.control_offset = offsetof(BindTables, control);
    layout.counters_offset = offsetof(BindTables, counters);
    ASSERT_LE(layout.task_count, tables.counters.size());
    std::vector<uint64_t> notifications(image.header.notify_slots_count);
    for (size_t i = 0; i < notifications.size(); ++i)
        notifications[i] = 0x1000 + i * 32;
    ASSERT_TRUE(bind_calendar(image, layout, &tables, notifications));
    ASSERT_TRUE(bind_calendar(reference, layout, &reference_tables, notifications));
    const auto first_byte = bindings.dispatch_begin;
    const auto bytes = bindings.dispatch_stride * CALENDAR_DISPATCH_REPLICAS;
    EXPECT_EQ(std::memcmp(image.data() + first_byte, reference.data() + first_byte, bytes), 0);

    // Per-call limits are still validated even though the offsets were checked at publication.
    image.header.outer_stride += sizeof(CalendarDispatchLine);
    EXPECT_FALSE(bind_calendar(image, layout, &tables, notifications));
    image.header.outer_stride = bindings.dispatch_stride;
    image.header.graph_output_end = image.header.dispatch_offset;
    EXPECT_FALSE(bind_calendar(image, layout, &tables, notifications));
}

TEST_F(RangeCalendarCacheTest, SingleGraphPublishesInitialInvocationWithoutExtraBoundaries) {
    const GraphInvocationInput invocation{0, 0};
    const GraphPlanInput single{bodies.data(), 1, &invocation, 1};
    const std::vector<RangeCalendarInput> selected{inputs[1]};
    CalendarImage reference;
    ASSERT_TRUE(build_calendar(selected, single, 1, clusters, &reference));
    const auto header = reference.load<CalendarHeader>(0);
    ASSERT_EQ(header.boundary_count, 0U);
    ASSERT_EQ(header.initial_graph_invocation, 1U);
    ASSERT_NE(header.graph_order_offset, 0U);
    auto plan = encode_graph_calendar(phases[1], *inputs[1].plan, clusters);
    ASSERT_TRUE(plan);
    for (uint32_t run = 0; run < 2; ++run) {
        CalendarImage actual;
        ASSERT_TRUE(assemble_calendar({{&plan->source, &plan->body, 0}}, single, 1, clusters, &actual));
        expect_same_image(reference, actual);
        auto bound = reference;
        check_bind(bound, actual, run);
        EXPECT_NE(actual.load<CalendarHeader>(0).progress_notify, 0U);
        ASSERT_GT(header.completion_slots, 0u);
        std::vector<uint8_t> storage(header.execution_bytes + 127, 0xA5);
        auto *base = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(storage.data()) + 127) & ~uintptr_t{127});
        std::memcpy(base, actual.bytes.data(), header.source_bytes);
        const auto &wire = *reinterpret_cast<const CalendarHeader *>(base);
        BindTables tables{};
        uint32_t cursor = 0;
        ASSERT_TRUE(relocate_calendar_completion(wire, tables.counters.data(), actual.task_count, 0, cursor, 0, 1));
        const auto writer = test_graph_writer(base, 0, tables.counters.data(), 1);
        ASSERT_TRUE(test_write_graph(writer));
        EXPECT_EQ(cursor, 1u);
        const auto &last = tables.counters[actual.task_count - 1];
        EXPECT_NE(last.completion_notify_address, 0U);
        EXPECT_EQ(last.completion_notify_target, writer.task(writer.graph.task_count - 1).target);
        ASSERT_GT(writer.graph.exit_count, 0u);
        const auto *wait = reinterpret_cast<const CalendarWait *>(base + writer.graph.auxiliary);
        EXPECT_EQ(wait->read_cmd, last.completion_notify_address | CALENDAR_WAIT_DEFER);

        // Graph references already name the first argument word, past the descriptors.
        const uint64_t first_copy = run ? 0x4800 : 0;
        const auto resolve = [](uint32_t role, uint32_t &kernel, uint64_t &entry) {
            kernel = 10 + role;
            entry = 0x8000 + role * 64;
            return true;
        };
        TaskPayload payload{};
        payload.tensor_count = 512;
        payload.scalar_count = 7673;
        ASSERT_TRUE(writer.write_task(0, 0, 0x2400, first_copy, 0x20000, payload, resolve));
        const auto &mix = writer.task(0);
        for (uint32_t role = 0; role < PLATFORM_CORES_PER_BLOCKDIM; ++role) {
            ASSERT_LT(mix.bindings[role], writer.graph.binding_count);
            const auto binding = writer.graph.bindings + mix.bindings[role] * sizeof(CalendarDispatch);
            for (uint32_t r = 0; r < CALENDAR_DISPATCH_REPLICAS; ++r) {
                const auto offset = binding + r * wire.replica_stride;
                const auto &record = *reinterpret_cast<const CalendarDispatch *>(base + offset);
                const bool copy = r && first_copy;
                EXPECT_EQ(record.kernel_entry, 0x8000 + role * 64);
                EXPECT_EQ(record.kernel_id, 10 + role);
                EXPECT_EQ(record.profile_task_id, 1U);
                EXPECT_EQ(record.done_add_cmd, a5_soc_sram_add_address(tables.counters[1].completion_notify_address));
                EXPECT_EQ(record.extra_offset, writer.graph.auxiliary + mix.extra);
                EXPECT_EQ(record.args_address, copy ? first_copy + (r - 1) * 131072 : 0x2400);
                EXPECT_EQ(record.prefetch_word, (512ULL << 48) | (8185ULL << 32) | (copy ? 65536 : 131072));
            }
        }
    }
}

TEST_F(RangeCalendarCacheTest, MixedTimingPreservesEntryBarriersOnUntimedPhaseInBothOrders) {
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

    const uint32_t phase1_mix_global = outer_count + 2;
    const uint32_t phase2_mix_global = outer_count + static_cast<uint32_t>(bodies[0].tasks.size()) + 2;

    struct MixPhaseSummary {
        size_t rows{0};
        size_t entry_barriers{0};
        size_t software_mix_sync{0};
        size_t software_waits{0};
        int32_t timing_slot{TASK_TIMING_SLOT_NONE};
    };
    const auto inspect_mix_phase = [&](const CalendarImage &img, uint32_t target_global) {
        MixPhaseSummary summary{};
        const auto header = img.load<CalendarHeader>(0);
        for (const auto &range : test_lane_slices(img)) {
            for (uint32_t i = 0; i < range.row_count; ++i) {
                const auto row = img.load<CalendarExecutionRow>(range.rows_offset + i * sizeof(CalendarExecutionRow));
                if ((row.flags & CALENDAR_EXEC_CONTROL) != 0) continue;
                const uint32_t rank = target_global == phase1_mix_global ? 0 : 1;
                const auto g =
                    img.load<CalendarGraphBinding>(header.patch_offset + rank * sizeof(CalendarGraphBinding));
                if (range.binding_offset != g.bindings) continue;
                const auto task = img.load<CalendarGraphTask>(g.tasks + 2 * sizeof(CalendarGraphTask));
                const auto idx = calendar_dispatch_offset(row.dispatch_and_barriers) / sizeof(CalendarDispatch);
                if (std::find(std::begin(task.bindings), std::end(task.bindings), idx) == std::end(task.bindings))
                    continue;
                if (summary.rows == 0) summary.timing_slot = task.timing_slot;
                else EXPECT_EQ(task.timing_slot, summary.timing_slot);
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

    inputs[1].plan = untimed_body_plan;
    inputs[2].plan = timed_body_plan;
    ASSERT_NO_FATAL_FAILURE(encode());
    const auto untimed = first;
    const auto timed = second;
    const auto check_run = [&](int32_t slot1, int32_t slot2) {
        bodies[0].tasks[2].timing_slot = slot1;
        bodies[1].tasks[2].timing_slot = slot2;
        phases[1].tasks[2].timing_slot = slot1;
        phases[2].tasks[2].timing_slot = slot2;
        inputs[1].plan = slot1 == TASK_TIMING_SLOT_NONE ? untimed_body_plan : timed_body_plan;
        inputs[2].plan = slot2 == TASK_TIMING_SLOT_NONE ? untimed_body_plan : timed_body_plan;
        const bool expect_run_timing = slot1 != TASK_TIMING_SLOT_NONE || slot2 != TASK_TIMING_SLOT_NONE;

        for (int pass = 0; pass < 2; ++pass) {
            CalendarImage uncached, cached;
            ASSERT_TRUE(build_calendar(inputs, graphs(), outer_count, clusters, &uncached, pmu));
            first = slot1 == TASK_TIMING_SLOT_NONE ? untimed : timed;
            second = slot2 == TASK_TIMING_SLOT_NONE ? untimed : timed;
            const auto before = range_calendar_detail::barrier_planning_call_counter().load();
            ASSERT_TRUE(assemble(cached));
            EXPECT_EQ(before, range_calendar_detail::barrier_planning_call_counter().load());
            expect_same_image(uncached, cached);

            for (const CalendarImage *img : {&uncached, &cached}) {
                EXPECT_EQ(img->has_task_timing, expect_run_timing);
                check_phase(inspect_mix_phase(*img, phase1_mix_global), slot1);
                check_phase(inspect_mix_phase(*img, phase2_mix_global), slot2);
            }
        }
    };

    ASSERT_NO_FATAL_FAILURE(check_run(TASK_TIMING_SLOT_NONE, TASK_TIMING_SLOT_NONE));
    ASSERT_NO_FATAL_FAILURE(check_run(TASK_TIMING_SLOT_NONE, timing_slot));
    ASSERT_NO_FATAL_FAILURE(check_run(timing_slot, TASK_TIMING_SLOT_NONE));
    ASSERT_NO_FATAL_FAILURE(check_run(TASK_TIMING_SLOT_NONE, TASK_TIMING_SLOT_NONE));
}

TEST_F(RangeCalendarCacheTest, GraphDiagnosticsKeepExactCountsBeyondPrefetchSaturation) {
    BodyTaskShape shape{1, false, false, 1, 1};
    const int32_t offsets[]{0, 0};
    HostGraphTemplate body;
    CalendarDfxReference reference;
    for (uint32_t run = 0; run < 2; ++run) {
        shape.scalar_count = 65536 + run;
        ASSERT_EQ(
            build_graph_template(&shape, 1, offsets, nullptr, 0, clusters * PLATFORM_CORES_PER_BLOCKDIM, &body).status,
            TemplateStatus::OK
        );
        EXPECT_EQ(body.argument_bytes, 3U * (524288 + run * 64));
        const auto difference = check_graph_structure(reference, clusters, body);
        ASSERT_EQ(difference.has_value(), run != 0);
        if (difference) EXPECT_STREQ(difference->field, "scalar_count");
    }
}

TEST_F(RangeCalendarCacheTest, FirstArgumentCopyAddressRebindsAllReplicasDeterministically) {
    ASSERT_NO_FATAL_FAILURE(encode());
    for (uint32_t run = 0; run < 4; ++run) {
        CalendarImage reference, actual;
        ASSERT_TRUE(build_calendar(inputs, graphs(), outer_count, clusters, &reference, pmu));
        ASSERT_TRUE(assemble(actual));

        BindTables reference_host{}, actual_host{};
        PercounterLayout layout{};
        layout.task_count = reference.task_count;
        ASSERT_LE(layout.task_count, reference_host.counters.size());
        layout.control_offset = offsetof(BindTables, control);
        layout.counters_offset = offsetof(BindTables, counters);
        const uint64_t base = 0x10000 + run * 0x10000;
        layout.table_task_count = outer_count;
        std::vector<ChipTaskStorage> tasks(outer_count);
        const uint32_t tensors = run < 2 ? 1 : 0;
        const uint32_t scalars = run < 2 ? 8 * run : 65534 + run;
        const uint32_t distance = tensors ? 128 + 64 * run : 0;
        for (auto &task : tasks) {
            task.payload.tensor_count = tensors;
            task.payload.scalar_count = scalars;
        }
        for (size_t id = 0; id < layout.task_count; ++id) {
            auto &counter = reference_host.counters[id];
            for (size_t role = 0; role < 3; ++role) {
                counter.function_addresses[role] = base + 0x100 + 4 * id + role;
                counter.kernel_ids[role] = 100 * run + 4 * id + role;
            }
            counter.arguments_address = base + 0x1000 + 64 * id;
            counter.first_argument_copy_address = base + 0x4000 + 0x200000 * id + 128 * tensors;
            counter.predicate_address = base + 0x8000 + 16 * id;
            counter.prefetch = calendar_argument_prefetch(tensors, scalars, distance);
            EXPECT_EQ(counter.prefetch.argument_count, run < 2 ? 1 + 8 * run : UINT16_MAX);
        }
        actual_host = reference_host;
        std::vector<uint64_t> notifications(reference.load<CalendarHeader>(0).notify_slots_count);
        for (size_t i = 0; i < notifications.size(); ++i)
            notifications[i] = base + 0xc000 + i * 32;

        ASSERT_TRUE(bind_calendar(reference, layout, &reference_host, notifications, tasks.data()));
        ASSERT_TRUE(bind_calendar(actual, layout, &actual_host, notifications, tasks.data()));
        expect_same_image(reference, actual);

        bool checked_ordinary = false;
        for (const auto &patch : actual.dispatches) {
            checked_ordinary = true;
            const auto &counter = actual_host.counters[patch.global_task];
            const auto base_record = actual.load<CalendarDispatch>(patch.offset);
            EXPECT_EQ(base_record.args_address, counter.arguments_address);
            EXPECT_EQ(base_record.prefetch_word, calendar_argument_prefetch_word(counter.prefetch));
            EXPECT_EQ(base_record.kernel_id, counter.kernel_ids[patch.role]);
            auto expected_replica_prefetch = counter.prefetch;
            expected_replica_prefetch.tensor_distance = tensors * 128;
            const uint64_t expected_prefetch_word = calendar_argument_prefetch_word(expected_replica_prefetch);
            constexpr uint32_t copy_bytes[]{192, 256, 524288, 524352};
            for (uint32_t replica = 1; replica < CALENDAR_DISPATCH_REPLICAS; ++replica) {
                const uint32_t offset = patch.offset + replica * actual.header.outer_stride;
                const auto rep = actual.load<CalendarDispatch>(offset);
                EXPECT_EQ(rep.kernel_entry, base_record.kernel_entry);
                EXPECT_EQ(rep.done_add_cmd, base_record.done_add_cmd);
                EXPECT_EQ(rep.prefetch_word, expected_prefetch_word);
                const auto descriptor_base = base + 0x4000 + 0x200000 * patch.global_task;
                EXPECT_EQ(rep.args_address, descriptor_base + tensors * 128 + (replica - 1) * copy_bytes[run]);
                EXPECT_EQ(rep.kernel_id, base_record.kernel_id);
            }
        }
        EXPECT_TRUE(checked_ordinary);
    }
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

TEST_F(RangeCalendarCacheTest, BindCalendarToBufferParityAcrossReplicasInlineAndExternalWaits) {
    CalendarImage source;
    ASSERT_TRUE(build_calendar(inputs, graphs(), outer_count, clusters, &source, pmu));
    const std::vector<std::byte> pristine_bytes = source.bytes;
    ASSERT_GT(source.header.replica_stride, source.header.outer_stride);

    // Confirm the image contains ordinary + graph body dispatches and both inline + external waits.
    bool saw_ordinary_inline = false;
    bool saw_ordinary_external = false;
    bool saw_graph_body = source.load<CalendarGraphBinding>(source.header.patch_offset).task_count != 0;
    for (const auto &patch : source.dispatches) {
        const auto d = patch.record();
        const bool is_inline = d.waits_offset == patch.offset + offsetof(CalendarDispatch, inline_wait);
        if (is_inline) {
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
    layout.task_count = source.task_count;
    layout.control_offset = offsetof(BindTables, control);
    layout.counters_offset = offsetof(BindTables, counters);
    ASSERT_LE(layout.task_count, ref_host.counters.size());
    layout.table_task_count = outer_count;
    std::vector<ChipTaskStorage> tasks(outer_count);
    for (auto &task : tasks) {
        task.payload.tensor_count = 2;
        task.payload.scalar_count = 7;
    }
    for (size_t id = 0; id < layout.task_count; ++id) {
        auto &counter = ref_host.counters[id];
        for (size_t role = 0; role < 3; ++role) {
            counter.function_addresses[role] = 0x50000ULL + id * 0x100ULL + role * 0x10ULL;
            counter.kernel_ids[role] = static_cast<uint16_t>(10 + id * 3 + role);
        }
        counter.arguments_address = 0x90000ULL + id * 0x200ULL;
        counter.predicate_address = 0xA0000ULL + id * 0x40ULL;
        counter.prefetch = {512, 9, 2};
        // Give even-indexed ordinary tasks argument replicas and odd-indexed ones none.
        counter.first_argument_copy_address = (id % 2 == 0) ? (0xD0000ULL + id * 0x1000ULL + 256) : 0ULL;
    }
    buf_host = ref_host;

    std::vector<uint64_t> notifications(source.load<CalendarHeader>(0).notify_slots_count);
    for (size_t i = 0; i < notifications.size(); ++i)
        notifications[i] = 0x20000ULL + i * 32ULL;

    // Bind in-place on a clone vs bind_calendar_to_buffer onto a separate destination buffer.
    CalendarImage inplace = source;
    ASSERT_TRUE(bind_calendar(inplace, layout, &ref_host, notifications, tasks.data()));

    std::vector<std::byte> dest_buf = source.bytes;
    auto worker_grant = notifications;
    worker_grant.insert(worker_grant.begin(), 0x10000ULL);
    worker_grant.push_back(0);
    ASSERT_TRUE(bind_calendar_to_buffer(
        source, layout, &buf_host, dest_buf.data(), dest_buf.size(), worker_grant, 1, tasks.data()
    ));
    EXPECT_EQ(worker_grant.front(), 0x10000ULL);
    EXPECT_FALSE(bind_calendar_to_buffer(
        source, layout, &buf_host, dest_buf.data(), dest_buf.size(), worker_grant, worker_grant.size() + 1, tasks.data()
    ));

    // Source image bytes must remain completely untouched.
    EXPECT_EQ(source.bytes, pristine_bytes);
    // Bound output buffer must match in-place binding byte-for-byte.
    EXPECT_EQ(dest_buf, inplace.bytes);

    // The compact upload and expanded execution tables use different addresses.
    for (const auto &patch : source.dispatches) {
        const auto &counter = buf_host.counters[patch.global_task];
        const bool is_inline = patch.inline_wait_index != UINT32_MAX;
        const auto local = patch.offset - source.header.outer_bindings;
        const auto first = inplace.load<CalendarDispatch>(patch.offset);
        const auto done = source.barrier_only_completion[patch.global_task] ?
                              0 :
                              a5_soc_sram_add_address(counter.completion_notify_address);
        if (is_inline) EXPECT_NE(first.inline_wait.read_cmd, 0ULL);
        for (uint32_t r = 0; r < CALENDAR_DISPATCH_REPLICAS; ++r) {
            const auto execution = source.header.dispatch_offset + local + r * source.header.replica_stride;
            CalendarDispatch record{};
            std::memcpy(&record, dest_buf.data() + patch.offset + r * source.header.outer_stride, sizeof(record));
            EXPECT_EQ(record.done_add_cmd, done);
            EXPECT_EQ(record.kernel_entry, counter.function_addresses[patch.role]);
            EXPECT_EQ(record.kernel_id, counter.kernel_ids[patch.role]);
            EXPECT_EQ(record.extra_offset, patch.extra_offset);
            EXPECT_EQ(record.profile_task_id, patch.global_task);
            EXPECT_EQ(record.inline_wait.read_cmd, first.inline_wait.read_cmd);
            EXPECT_EQ(record.inline_wait.target, first.inline_wait.target);
            EXPECT_EQ(
                record.waits_offset,
                is_inline ? execution + offsetof(CalendarDispatch, inline_wait) : patch.waits_offset
            );
            const bool copy = r && patch.global_task % 2 == 0;
            const auto descriptor_base = 0xD0000ULL + patch.global_task * 0x1000ULL;
            const auto expected = copy ? descriptor_base + 256 + (r - 1) * 384 : counter.arguments_address;
            EXPECT_EQ(record.args_address, expected);
            EXPECT_EQ(record.prefetch_word, (2ULL << 48) | (9ULL << 32) | (copy ? 256 : 512));
        }
    }
}

TEST_F(RangeCalendarCacheTest, EncodingRejectsMismatchedDispatchAndInlineWaitMetadata) {
    CalendarImage source;
    ASSERT_TRUE(build_calendar(inputs, graphs(), outer_count, clusters, &source, pmu));

    size_t inline_dispatch_idx = source.dispatches.size();
    size_t non_inline_dispatch_idx = source.dispatches.size();
    size_t external_wait_idx = source.waits.size();
    for (size_t i = 0; i < source.dispatches.size(); ++i) {
        const auto &dp = source.dispatches[i];
        const auto d = dp.record();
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

    ASSERT_TRUE(source.valid_dispatches());
    const auto expect_rejected = [&](const char *label, auto mutate) {
        SCOPED_TRACE(label);
        CalendarImage corrupted = source;
        mutate(corrupted);
        EXPECT_FALSE(corrupted.valid_dispatches());
    };
    expect_rejected("dispatch outside the compact replica", [](CalendarImage &img) {
        img.dispatches[0].offset = img.dispatch_begin + img.dispatch_stride;
    });
    expect_rejected("extra outside the auxiliary area", [](CalendarImage &img) {
        img.dispatches[0].extra_offset = img.auxiliary_end;
    });
    expect_rejected("missing inline_wait_index (UINT32_MAX)", [&](CalendarImage &img) {
        img.dispatches[inline_dispatch_idx].inline_wait_index = UINT32_MAX;
    });
    expect_rejected("out-of-bounds inline_wait_index", [&](CalendarImage &img) {
        img.dispatches[inline_dispatch_idx].inline_wait_index = static_cast<uint32_t>(img.waits.size());
    });
    expect_rejected("mismatched inline wait offset", [&](CalendarImage &img) {
        img.waits[valid_inline_wait_idx].offset += sizeof(CalendarWait);
    });
    expect_rejected("inline wait patch marked non-inlined", [&](CalendarImage &img) {
        img.waits[valid_inline_wait_idx].inlined = false;
    });
    expect_rejected("non-inline dispatch carries inline_wait_index", [&](CalendarImage &img) {
        img.dispatches[non_inline_dispatch_idx].inline_wait_index = valid_inline_wait_idx;
    });
    expect_rejected("external wait patch marked inlined", [&](CalendarImage &img) {
        img.waits[external_wait_idx].inlined = true;
    });
}

}  // namespace
}  // namespace simpler::percounter
