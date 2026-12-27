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

#include <algorithm>
#include <cstdint>

#include "aicpu/cache_maintenance.h"
#include "aicpu/pmu_collector_aicpu.h"
#include "common/memory_barrier.h"
#include "runtime.h"
#include "scheduler/calendar_wire.h"
#include "scheduler/calendar_lane_assembly.h"
#include "scheduler/wire_types.h"

namespace simpler::percounter {

template <typename T>
inline const T *calendar_pmu_table(const uint8_t *image, uint64_t bytes, uint64_t offset, uint64_t count) {
    if (offset < sizeof(CalendarHeader) || offset % alignof(T) != 0 || offset > bytes ||
        count > (bytes - offset) / sizeof(T))
        return nullptr;
    return reinterpret_cast<const T *>(image + offset);
}

// A retired core is the only writer of its cells. Missing cells prevent the
// collector from settling this run's accounting against a partial capture.
inline bool collect_calendar_pmu_records(Runtime *runtime, int32_t thread_idx, uint64_t *missing_out) {
    *missing_out = 0;
    auto *control = reinterpret_cast<const PercounterControl *>(runtime->dev.scheduler_bootstrap.worker_context_base);
    if (control == nullptr) return false;
    const uint64_t calendar_offset = control->calendar_offset;
    if (calendar_offset < sizeof(PercounterControl) || calendar_offset > control->image_bytes ||
        control->image_bytes - calendar_offset < sizeof(CalendarHeader))
        return false;
    const auto *image = reinterpret_cast<const uint8_t *>(control) + calendar_offset;
    const uint64_t bytes = control->image_bytes - calendar_offset;

    if (control->packet_calendar && control->packet_calendar_bytes < sizeof(CalendarHeader)) return false;
    const auto *calendar = calendar_header_at(control);
    const auto *source = reinterpret_cast<const uint8_t *>(calendar);
    const uint32_t workers = calendar->worker_count;
    if (workers != static_cast<uint32_t>(runtime->get_worker_count()) || workers % PLATFORM_CORES_PER_BLOCKDIM != 0)
        return false;
    if (calendar->source_bytes < sizeof(*calendar) || calendar->source_bytes > bytes ||
        (control->packet_calendar && calendar->source_bytes > control->packet_calendar_bytes))
        return false;
    if (!calendar->span_count) return !control->graph_invocation_count && !calendar->boundary_count;
    if (!calendar_spans_valid(*calendar)) return false;
    const PercounterGraphInvocation *graphs = nullptr;
    if (control->graph_invocation_count != 0) {
        const auto packet = control->packet_graph_inputs;
        const auto limit = packet ?
                               calendar_counter_inputs_offset(control->task_timing_offset, control->counters_offset) :
                               calendar_offset;
        if (packet % alignof(PercounterGraphInvocation) || limit > calendar_offset ||
            control->graph_invocations_offset < sizeof(*control))
            return false;
        const auto *inputs =
            packet ? reinterpret_cast<const uint8_t *>(packet) : reinterpret_cast<const uint8_t *>(control);
        graphs = calendar_pmu_table<PercounterGraphInvocation>(
            inputs, limit, control->graph_invocations_offset, control->graph_invocation_count
        );
        if (graphs == nullptr) return false;
        cache_invalidate_range(graphs, control->graph_invocation_count * sizeof(*graphs));
    }
    const uint32_t cubes = workers / PLATFORM_CORES_PER_BLOCKDIM;
    for (uint32_t worker = 0; worker < workers; ++worker) {
        const auto core_type = worker < cubes ? CoreType::AIC : CoreType::AIV;
        for (uint32_t span = 0; span < calendar->span_count; ++span) {
            CalendarLaneRange range{};
            if (!calendar_lane_range(source, *calendar, worker, span, range)) return false;
            if (!range.row_count) continue;
            const auto *rows = calendar_pmu_table<CalendarExecutionRow>(
                source, calendar->source_bytes, range.rows_offset, range.row_count
            );
            const auto *cells = calendar_pmu_table<CalendarPmuCell>(image, bytes, range.pmu_offset, range.row_count);
            if (rows == nullptr || cells == nullptr) return false;
            cache_invalidate_range(cells, range.row_count * sizeof(CalendarPmuCell));
            rmb();
            for (uint32_t i = 0; i < range.row_count; ++i) {
                const auto &row = rows[i];
                if ((row.flags & CALENDAR_EXEC_CONTROL) != 0) continue;
                const auto &cell = cells[i];
                if (cell.publication == CalendarPmuPublication::Skipped && (row.flags & CALENDAR_EXEC_PREDICATE) != 0)
                    continue;
                if (cell.publication != CalendarPmuPublication::Executed || cell.kernel_id == UINT16_MAX) {
                    ++*missing_out;
                    continue;
                }
                const uint64_t binding = range.binding_offset;
                const auto *dispatch = calendar_pmu_table<CalendarDispatch>(
                    image, bytes, binding + calendar_dispatch_offset(row.dispatch_and_barriers), 1
                );
                if (dispatch == nullptr) return false;
                const auto *extra = calendar_pmu_table<CalendarExecutionExtra>(image, bytes, dispatch->extra_offset, 1);
                if (extra == nullptr || extra->task_id >= control->task_count) return false;
                const auto id = static_cast<int32_t>(extra->task_id);
                TaskId task = TaskId::make_global(id);
                if (extra->task_id >= control->table_task_count) {
                    if (graphs == nullptr) return false;
                    const auto *next = std::upper_bound(
                        graphs, graphs + control->graph_invocation_count, uint64_t{extra->task_id},
                        [](uint64_t id, const PercounterGraphInvocation &graph) {
                            return id < graph.body_base;
                        }
                    );
                    if (next == graphs) return false;
                    const auto &graph = next[-1];
                    if (graph.shell_task_id >= control->graph_storage_count || id - graph.body_base >= graph.task_count)
                        return false;
                    task = TaskId::make_sub_task(static_cast<int32_t>(graph.shell_task_id), id - graph.body_base);
                }
                pmu_aicpu_record_staged_task(
                    static_cast<int>(worker), thread_idx, task, cell.kernel_id, core_type, cell.total_cycles,
                    cell.counters
                );
            }
        }
    }
    return *missing_out == 0;
}

}  // namespace simpler::percounter
