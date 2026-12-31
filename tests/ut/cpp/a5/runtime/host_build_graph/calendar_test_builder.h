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

#pragma once

#include <unordered_map>

#include "calendar_image.h"
#include "aicpu/calendar_graph_binding.h"
#include "calendar_plan.h"

namespace simpler::percounter {

inline CalendarGraphWriter
test_graph_writer(uint8_t *base, uint32_t rank, PercounterCounter *counters, uint32_t task_base, uint32_t thread = 0) {
    const auto &h = *reinterpret_cast<CalendarHeader *>(base);
    const auto &g = calendar_graph_binding(h, rank);
    const auto *incoming =
        h.completion_slots && !h.split_chains ?
            reinterpret_cast<const uint32_t *>(
                base + h.prefix_offset + uint64_t{thread} * calendar_prefix_stride(h.completion_slots)
            ) + h.completion_slots +
                1 :
            nullptr;
    return {h, g, base, counters + task_base, task_base, incoming};
}

inline bool test_write_graph(CalendarGraphWriter writer) {
    for (uint32_t i = 0; i < writer.graph.task_count; ++i)
        if (!writer.write_task(i, 0, 0, 0, 0, {}, [](uint32_t, uint32_t &, uint64_t &) {
                return true;
            }))
            return false;
    return writer.write_exits();
}

struct TestLaneSlice : CalendarLaneRange {
    uint32_t dispatch_replica_stride{};
    uint32_t worker{};
};

inline std::vector<TestLaneSlice> test_lane_slices(const uint8_t *base, const CalendarHeader &h) {
    std::vector<TestLaneSlice> result;
    const auto *lanes = reinterpret_cast<const CalendarLane *>(base + h.lanes_offset);
    for (uint32_t worker = 0; worker < h.worker_count; ++worker) {
        for (uint32_t p = 0; p < h.span_count; ++p) {
            TestLaneSlice range{};
            always_assert(calendar_lane_range(base, h, worker, p, range));
            if (!range.row_count) continue;
            range.dispatch_replica_stride = lanes[worker].dispatch_replica_stride;
            range.worker = worker;
            result.push_back(range);
        }
    }
    return result;
}

inline std::vector<TestLaneSlice> test_lane_slices(const CalendarImage &image) {
    return test_lane_slices(reinterpret_cast<const uint8_t *>(image.data()), image.header);
}

inline bool bind_calendar(
    CalendarImage &image, const PercounterLayout &layout, void *host, const std::vector<uint64_t> &notifications,
    const ChipTaskStorage *tasks = nullptr
) {
    return bind_calendar_to_buffer(
        image, layout, host, image.bytes.data(), image.bytes.size(), notifications, 0, tasks
    );
}

inline bool assemble_calendar(
    std::vector<CalendarSelection> inputs, const GraphPlanInput &graphs, uint32_t outer_count, uint32_t clusters,
    CalendarImage *out, const SchedulerTaskMetadata *pmu_outer_tasks = nullptr
) {
    CalendarUpload upload;
    CalendarImage image;
    std::unordered_map<const CalendarSpan *, uint32_t> first_use;
    for (uint32_t i = inputs.size(); i > 0; --i) {
        auto &input = inputs[i - 1];
        if (input.invocation < 0) continue;
        auto [it, first] = first_use.try_emplace(input.span, i - 1);
        if (!first) inputs[it->second].previous_use = i - 1;
        it->second = i - 1;
    }
    CalendarSource shells;
    shells.workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    const CalendarSource::OrdinaryRecords *outer = nullptr;
    for (const auto &slot : inputs)
        if (slot.invocation < 0) outer = slot.source->ordinary.get();
    if (!outer) {
        if (!encode_outer_records(shells, inputs, outer_count, graphs.invocation_count)) return false;
        outer = shells.ordinary.get();
    }
    if (!out ||
        !layout_calendar(inputs, graphs, outer_count, clusters, *outer, pmu_outer_tasks != nullptr, upload, image))
        return false;
    image.bytes.resize(image.header.source_bytes);
    if (!write_calendar(inputs, graphs, upload, image, pmu_outer_tasks)) return false;
    if (image.fixed) {
        const auto slots = image.completion.slot_count;
        static_cast<CalendarBindings &>(image) = *image.fixed;
        image.completion.slot_count = slots;
        image.fixed = nullptr;
    }
    for (const auto &patch : image.dispatches)
        image.store(patch.offset, patch.record());
    *out = std::move(image);
    return true;
}

inline bool
plan_test_calendar(const std::vector<TaskInput> &outer, const GraphPlanInput &graph, std::vector<CalendarPhase> *out) {
    std::vector<CalendarPhase> result;
    if (!plan_calendar_phases(outer, graph, &result)) return false;
    for (auto &phase : result) {
        if (phase.invocation < 0) continue;
        const auto &inv = graph.invocations[phase.invocation];
        if (!calendar_phase_detail::populate_graph_phase(graph.templates[inv.template_index], phase)) return false;
    }
    *out = std::move(result);
    return true;
}

struct RangeCalendarInput {
    const CalendarPhase *phase;
    std::shared_ptr<const CalendarPlan> plan;
    bool sample{false};
};

inline bool build_calendar(
    const std::vector<RangeCalendarInput> &inputs, const GraphPlanInput &graphs, uint32_t outer_count,
    uint32_t clusters, CalendarImage *out, const SchedulerTaskMetadata *pmu_outer_tasks = nullptr
) {
    CalendarSource source, graph_source;
    source.workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    std::vector<CalendarSpan> spans(inputs.size());
    std::vector<CalendarSelection> selected;
    std::unordered_map<const CalendarPlan *, const CalendarSpan *> bodies;
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto &input = inputs[i];
        if (!input.plan || !input.phase) return false;
        const auto &phase = *input.phase;
        auto *span = &spans[i];
        if (phase.invocation >= 0) {
            auto [it, added] = bodies.try_emplace(input.plan.get(), span);
            if (!added) {
                selected.push_back({&graph_source, it->second, phase.invocation, input.sample});
                continue;
            }
        }
        auto &owner = phase.invocation < 0 ? source : graph_source;
        if (!encode_calendar_rows(phase, *input.plan, clusters, graphs.invocation_count == 0, owner, *span))
            return false;
        selected.push_back({&owner, span, phase.invocation, input.sample});
    }
    if (!encode_outer_records(source, selected, outer_count, graphs.invocation_count)) return false;
    return assemble_calendar(selected, graphs, outer_count, clusters, out, pmu_outer_tasks);
}

}  // namespace simpler::percounter
