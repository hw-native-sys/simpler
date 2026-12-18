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
#include <cstring>

#include "scheduler/calendar_wire.h"
#include "scheduler/wire_types.h"

namespace simpler::percounter {

template <typename T>
inline bool calendar_span(uint64_t offset, uint64_t count, uint64_t bytes) {
    return offset % alignof(T) == 0 && offset <= bytes && count <= (bytes - offset) / sizeof(T);
}

#if !defined(__CCE_AICORE__)

template <typename EmitRow>
inline bool assemble_calendar_lane_rows(
    const uint8_t *base, const CalendarRangeHeader &header, uint32_t source_limit, uint32_t start_index,
    uint32_t end_index, uint32_t total_rows, uint32_t replica_stride, bool has_diagnostics, uint32_t until_boundary,
    bool finish_lane, PercounterLaneAssemblyCursor &state, EmitRow &&emit_row
) {
    if (until_boundary > header.boundary_count || (header.boundary_count != 0 && header.boundary_graphs_offset == 0))
        return false;
    if (state.range_index < start_index || state.range_index > end_index || state.boundary > until_boundary ||
        state.row_cursor > total_rows || replica_stride == 0 || replica_stride % sizeof(CalendarDispatchLine) != 0)
        return false;

    const auto *sources = reinterpret_cast<const CalendarRange *>(base + header.range_offset);
    const auto *boundary_graphs = header.boundary_graphs_offset == 0 ?
                                      nullptr :
                                      reinterpret_cast<const uint32_t *>(base + header.boundary_graphs_offset);
    const auto *sample_offsets = header.sample_index_offset == 0 ?
                                     nullptr :
                                     reinterpret_cast<const uint32_t *>(base + header.sample_index_offset);

    const auto append_boundaries = [&](uint32_t until) {
        if (until < state.boundary || until > header.boundary_count ||
            until - state.boundary > total_rows - state.row_cursor)
            return false;
        while (state.boundary < until) {
            ++state.boundary;
            const bool graph_entry = boundary_graphs != nullptr && boundary_graphs[state.boundary - 1] != 0;
            const bool has_range_after =
                state.range_index < end_index && sources[state.range_index].boundary_before == state.boundary;
            const uint32_t next_sequence = has_range_after ? sources[state.range_index].sequence_base : 0;
            uint16_t sync_flags = CALENDAR_EXEC_SYNC_ALL;
            if (graph_entry) sync_flags |= CALENDAR_EXEC_SYNC_GRAPH_ENTRY;
            if (!has_range_after && state.boundary < header.boundary_count) sync_flags |= CALENDAR_EXEC_NEXT_SYNC_ALL;
            emit_row(
                CalendarExecutionRow{
                    state.waits,
                    state.boundary,
                    static_cast<uint16_t>(next_sequence),
                    static_cast<uint16_t>(next_sequence >> 16),
                    static_cast<uint16_t>(state.wait_count),
                    sync_flags,
                },
                CalendarRowDiagnostics{}
            );
            ++state.row_cursor;
            state.waits = 0;
            state.wait_count = 0;
        }
        return true;
    };

    uint32_t prev_boundary = state.range_index > start_index && state.range_index <= end_index ?
                                 sources[state.range_index - 1].boundary_before :
                                 0;
    while (state.range_index < end_index &&
           (finish_lane || sources[state.range_index].boundary_before < until_boundary)) {
        const uint32_t index = state.range_index;
        const CalendarRange range = sources[index];
        if ((index != start_index && range.boundary_before <= prev_boundary) ||
            range.boundary_before < state.boundary || !append_boundaries(range.boundary_before) ||
            range.row_count == 0 || range.row_count > total_rows - state.row_cursor ||
            range.exit_wait_count > UINT16_MAX ||
            !calendar_span<CalendarWait>(range.exit_wait_offset, range.exit_wait_count, source_limit) ||
            !calendar_span<CalendarExecutionRow>(range.rows_offset, range.row_count, source_limit) ||
            range.dispatch_replica_stride != replica_stride ||
            range.binding_offset % alignof(CalendarDispatchLine) != 0 || range.binding_offset > source_limit ||
            uint64_t{CALENDAR_DISPATCH_REPLICAS - 1} * range.dispatch_replica_stride >
                source_limit - range.binding_offset)
            return false;
        const uint64_t replica_tail_room = source_limit - range.binding_offset -
                                           uint64_t{CALENDAR_DISPATCH_REPLICAS - 1} * range.dispatch_replica_stride;
        const uint64_t max_dispatch_end = std::min<uint64_t>(range.dispatch_replica_stride, replica_tail_room);
        bool prefetch_next_range = false;
        if (index + 1 < end_index) {
            const CalendarRange next_range = sources[index + 1];
            if (next_range.boundary_before <= range.boundary_before ||
                next_range.boundary_before > header.boundary_count || next_range.row_count == 0 ||
                !calendar_span<CalendarExecutionRow>(next_range.rows_offset, next_range.row_count, source_limit))
                return false;
            bool crosses_graph_entry = false;
            if (boundary_graphs != nullptr) {
                for (uint32_t b = range.boundary_before; b < next_range.boundary_before; ++b) {
                    if (boundary_graphs[b] != 0) {
                        crosses_graph_entry = true;
                        break;
                    }
                }
            }
            if (!crosses_graph_entry) {
                const auto *next_source = reinterpret_cast<const CalendarExecutionRow *>(base + next_range.rows_offset);
                prefetch_next_range = calendar_row_prefetchable(next_source[0].flags);
            }
        }
        const auto *source = reinterpret_cast<const CalendarExecutionRow *>(base + range.rows_offset);
        const uint32_t sample = sample_offsets == nullptr ? 0 : sample_offsets[index];
        for (uint32_t i = 0; i < range.row_count; ++i) {
            const CalendarExecutionRow src_row = source[i];
            const auto source_offset = static_cast<uint32_t>(range.rows_offset + i * sizeof(CalendarExecutionRow));
            const uint32_t local_dispatch = calendar_dispatch_offset(src_row.dispatch_and_barriers);
            if (uint64_t{local_dispatch} + sizeof(CalendarDispatch) > max_dispatch_end) return false;
            auto resolved = calendar_resolve_row(src_row, source_offset, range.binding_offset);
            if (i + 1 == range.row_count) {
                if (state.boundary < header.boundary_count) resolved.flags |= CALENDAR_EXEC_NEXT_SYNC_ALL;
                if (prefetch_next_range) resolved.flags |= CALENDAR_EXEC_PREFETCH_SUCCESSOR;
            }
            const auto diag =
                !has_diagnostics ? CalendarRowDiagnostics{} : calendar_row_diagnostics(sample, range.pmu_offset, i);
            emit_row(resolved, diag);
            ++state.row_cursor;
        }
        prev_boundary = range.boundary_before;
        state.waits = range.exit_wait_offset;
        state.wait_count = range.exit_wait_count;
        ++state.range_index;
    }
    if (!append_boundaries(finish_lane ? header.boundary_count : until_boundary)) return false;
    if (finish_lane && (state.range_index != end_index || state.row_cursor != total_rows)) return false;
    return true;
}

inline bool assemble_calendar_lane_segment(
    uint8_t *base, const CalendarRangeHeader &header, uint32_t worker, uint32_t until_boundary, bool finish_lane,
    PercounterLaneAssemblyCursor &state
) {
    if (worker >= header.worker_count) return false;
    const auto *indices = reinterpret_cast<const uint32_t *>(base + header.worker_index_offset);
    const auto &lane = reinterpret_cast<const CalendarLane *>(base + header.lanes_offset)[worker];
    if ((lane.row_count != 0 &&
         !calendar_span<CalendarExecutionRow>(lane.rows_offset, lane.row_count, header.execution_bytes)) ||
        (lane.diagnostics_offset != 0 &&
         !calendar_span<CalendarRowDiagnostics>(lane.diagnostics_offset, lane.row_count, header.execution_bytes)))
        return false;
    auto *dst_rows = reinterpret_cast<CalendarExecutionRow *>(base + lane.rows_offset);
    auto *dst_diags = lane.diagnostics_offset == 0 ?
                          nullptr :
                          reinterpret_cast<CalendarRowDiagnostics *>(base + lane.diagnostics_offset);

    constexpr uint32_t STAGE_CAPACITY = 64;
    CalendarExecutionRow row_stage[STAGE_CAPACITY];
    CalendarRowDiagnostics diag_stage[STAGE_CAPACITY];
    uint32_t staged = 0;
    uint32_t flush_cursor = state.row_cursor;
    const auto flush_stage = [&]() {
        if (staged == 0) return;
        std::memcpy(dst_rows + flush_cursor, row_stage, staged * sizeof(CalendarExecutionRow));
        if (dst_diags != nullptr)
            std::memcpy(dst_diags + flush_cursor, diag_stage, staged * sizeof(CalendarRowDiagnostics));
        flush_cursor += staged;
        staged = 0;
    };
    const auto emit = [&](const CalendarExecutionRow &row, const CalendarRowDiagnostics &diag) {
        row_stage[staged] = row;
        if (dst_diags != nullptr) diag_stage[staged] = diag;
        if (++staged == STAGE_CAPACITY) flush_stage();
    };
    if (!assemble_calendar_lane_rows(
            base, header, header.source_bytes, indices[worker], indices[worker + 1], lane.row_count,
            lane.dispatch_replica_stride, dst_diags != nullptr, until_boundary, finish_lane, state, emit
        ))
        return false;
    flush_stage();
    return true;
}

inline bool assemble_calendar_lane(uint8_t *base, const CalendarRangeHeader &header, uint32_t worker) {
    if (worker >= header.worker_count) return false;
    const auto *indices = reinterpret_cast<const uint32_t *>(base + header.worker_index_offset);
    PercounterLaneAssemblyCursor state{indices[worker], 0, 0, 0, 0};
    return assemble_calendar_lane_segment(base, header, worker, header.boundary_count, true, state);
}

#endif

}  // namespace simpler::percounter
