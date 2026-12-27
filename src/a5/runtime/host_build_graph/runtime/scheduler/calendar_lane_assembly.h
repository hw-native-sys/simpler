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

// Resolve a lane only when it is consumed. No worker-by-invocation array
// is materialized in either the upload or the device workspace.
struct CalendarLaneRange {
    uint32_t rows_offset, row_count, binding_offset, sequence_base;
    uint32_t exit_wait_offset, exit_wait_count, sample_offset, pmu_offset;
};

inline bool calendar_spans_valid(const CalendarHeader &header) {
    return header.span_count && header.span_count - 1 == header.boundary_count &&
           header.span_offset >= sizeof(header) &&
           calendar_span<CalendarSpanRecord>(header.span_offset, header.span_count, header.source_bytes);
}

inline bool calendar_lane_range(
    const uint8_t *base, const CalendarHeader &header, uint32_t worker, uint32_t index, CalendarLaneRange &range
) {
    if (worker >= header.worker_count || index >= header.span_count) return false;
    const auto &span = reinterpret_cast<const CalendarSpanRecord *>(base + header.span_offset)[index];
    if ((span.exit_wait_count && (span.exit_worker >= header.worker_count || span.exit_wait_offset < sizeof(header))) ||
        span.slices_offset < sizeof(header) ||
        !calendar_span<CalendarLaneSlice>(span.slices_offset, header.worker_count, header.source_bytes))
        return false;
    const auto &slice = reinterpret_cast<const CalendarLaneSlice *>(base + span.slices_offset)[worker];
    if (slice.first > span.row_count || slice.count > span.row_count - slice.first ||
        span.rows_offset < sizeof(header) ||
        !calendar_span<CalendarExecutionRow>(span.rows_offset, span.row_count, header.source_bytes) ||
        (span.sample_offset &&
         !calendar_span<CalendarTiming>(span.sample_offset, span.row_count, header.source_bytes)) ||
        (span.pmu_offset && !calendar_span<CalendarPmuCell>(span.pmu_offset, span.row_count, header.source_bytes)))
        return false;
    range.rows_offset = span.rows_offset + slice.first * sizeof(CalendarExecutionRow);
    range.row_count = slice.count;
    range.binding_offset = span.binding_offset;
    range.sequence_base = slice.count ? span.sequence_base : 0;
    const bool exit = worker == span.exit_worker && span.exit_wait_count;
    range.exit_wait_offset = exit ? span.exit_wait_offset : 0;
    range.exit_wait_count = exit ? span.exit_wait_count : 0;
    range.sample_offset = span.sample_offset ? span.sample_offset + slice.first * sizeof(CalendarTiming) : 0;
    range.pmu_offset = span.pmu_offset ? span.pmu_offset + slice.first * sizeof(CalendarPmuCell) : 0;
    return !exit || (slice.count && span.exit_wait_count <= UINT16_MAX &&
                     calendar_span<CalendarWait>(
                         span.exit_wait_offset, span.exit_wait_count,
                         header.patch_offset ? header.graph_output_end : header.source_bytes
                     ));
}

template <typename EmitRow>
inline bool assemble_calendar_lane_rows(
    const uint8_t *base, const CalendarHeader &header, uint32_t worker, uint32_t total_rows, uint32_t replica_stride,
    bool has_diagnostics, uint32_t until_boundary, bool finish_lane, PercounterLaneAssemblyCursor &state,
    EmitRow &&emit_row
) {
    if (!calendar_spans_valid(header) || until_boundary > header.boundary_count ||
        (header.boundary_count &&
         (!header.boundary_graphs_offset ||
          !calendar_span<uint32_t>(header.boundary_graphs_offset, header.boundary_count, header.source_bytes))) ||
        (finish_lane && until_boundary != header.boundary_count) || state.row_cursor > total_rows || !replica_stride ||
        replica_stride % sizeof(CalendarDispatchLine))
        return false;
    const auto *entries = reinterpret_cast<const uint32_t *>(base + header.boundary_graphs_offset);
    const uint32_t limit = header.patch_offset ? header.graph_output_end : header.source_bytes;
    if (limit > header.execution_bytes) return false;
    const uint32_t stop = finish_lane ? header.span_count : until_boundary;
    if (state.span_index > stop) return false;
    if (state.span_index == stop) return !finish_lane || state.row_cursor == total_rows;
    CalendarLaneRange range{};
    if (!calendar_lane_range(base, header, worker, state.span_index, range)) return false;
    while (state.span_index < stop) {
        const auto index = state.span_index;
        if (range.row_count > total_rows - state.row_cursor || range.binding_offset % alignof(CalendarDispatchLine) ||
            range.binding_offset > limit ||
            uint64_t{CALENDAR_DISPATCH_REPLICAS - 1} * replica_stride > limit - range.binding_offset)
            return false;
        const uint64_t room = limit - range.binding_offset - uint64_t{CALENDAR_DISPATCH_REPLICAS - 1} * replica_stride;
        const auto max_dispatch = std::min<uint64_t>(replica_stride, room);
        const bool boundary = index < header.boundary_count;
        CalendarLaneRange next{};
        if (boundary && !calendar_lane_range(base, header, worker, index + 1, next)) return false;
        bool prefetch = false;
        // Look past idle lanes only within the current Graph entry window.
        if (range.row_count && boundary && !entries[index]) {
            auto ahead = next;
            uint32_t i = index + 1;
            while (!ahead.row_count && i < header.boundary_count && !entries[i]) {
                if (!calendar_lane_range(base, header, worker, ++i, ahead)) return false;
            }
            if (ahead.row_count)
                prefetch = calendar_row_prefetchable(
                    reinterpret_cast<const CalendarExecutionRow *>(base + ahead.rows_offset)->flags
                );
        }
        const auto *source = reinterpret_cast<const CalendarExecutionRow *>(base + range.rows_offset);
        for (uint32_t i = 0; i < range.row_count; ++i) {
            const auto row = source[i];
            if (uint64_t{calendar_dispatch_offset(row.dispatch_and_barriers)} + sizeof(CalendarDispatch) > max_dispatch)
                return false;
            auto resolved =
                calendar_resolve_row(row, range.rows_offset + i * sizeof(CalendarExecutionRow), range.binding_offset);
            if (i + 1 == range.row_count) {
                if (boundary) resolved.flags |= CALENDAR_EXEC_NEXT_SYNC_ALL;
                if (prefetch) resolved.flags |= CALENDAR_EXEC_PREFETCH_SUCCESSOR;
            }
            emit_row(
                resolved, has_diagnostics ? calendar_row_diagnostics(range.sample_offset, range.pmu_offset, i) :
                                            CalendarRowDiagnostics{}
            );
            ++state.row_cursor;
        }
        ++state.span_index;
        if (boundary) {
            if (state.row_cursor == total_rows) return false;
            uint16_t flags = CALENDAR_EXEC_SYNC_ALL;
            if (entries[index]) flags |= CALENDAR_EXEC_SYNC_GRAPH_ENTRY;
            if (!next.row_count && state.span_index < header.boundary_count) flags |= CALENDAR_EXEC_NEXT_SYNC_ALL;
            emit_row(
                CalendarExecutionRow{
                    range.exit_wait_offset, state.span_index, static_cast<uint16_t>(next.sequence_base),
                    static_cast<uint16_t>(next.sequence_base >> 16), static_cast<uint16_t>(range.exit_wait_count), flags
                },
                CalendarRowDiagnostics{}
            );
            ++state.row_cursor;
        }
        range = next;
    }
    return !finish_lane || state.row_cursor == total_rows;
}

inline bool assemble_calendar_lane_segment(
    uint8_t *execution, const CalendarHeader &header, uint32_t worker, uint32_t until_boundary, bool finish_lane,
    PercounterLaneAssemblyCursor &state, const uint8_t *source = nullptr
) {
    if (worker >= header.worker_count) return false;
    if (!source) source = execution;
    const auto &lane = reinterpret_cast<const CalendarLane *>(source + header.lanes_offset)[worker];
    if ((lane.row_count != 0 &&
         !calendar_span<CalendarExecutionRow>(lane.rows_offset, lane.row_count, header.execution_bytes)) ||
        (lane.diagnostics_offset != 0 &&
         !calendar_span<CalendarRowDiagnostics>(lane.diagnostics_offset, lane.row_count, header.execution_bytes)))
        return false;
    auto *dst_rows = reinterpret_cast<CalendarExecutionRow *>(execution + lane.rows_offset);
    auto *dst_diags = lane.diagnostics_offset == 0 ?
                          nullptr :
                          reinterpret_cast<CalendarRowDiagnostics *>(execution + lane.diagnostics_offset);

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
            source, header, worker, lane.row_count, lane.dispatch_replica_stride, dst_diags != nullptr, until_boundary,
            finish_lane, state, emit
        ))
        return false;
    flush_stage();
    return true;
}

inline bool assemble_calendar_lane(uint8_t *base, const CalendarHeader &header, uint32_t worker) {
    if (worker >= header.worker_count) return false;
    PercounterLaneAssemblyCursor state{};
    return assemble_calendar_lane_segment(base, header, worker, header.boundary_count, true, state);
}

#endif

}  // namespace simpler::percounter
