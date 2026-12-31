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

#include <cstdint>
#include <cstring>

#include "aicpu/cache_maintenance.h"
#include "common/memory_barrier.h"
#include "host_build_graph/graph_execution.h"
#include "runtime.h"
#include "scheduler/calendar_lane_assembly.h"
#include "scheduler/calendar_wire.h"
#include "scheduler/wire_types.h"

namespace simpler::percounter {

template <typename T>
inline T *percounter_region(PercounterControl *control, uint64_t offset) {
    return reinterpret_cast<T *>(reinterpret_cast<uint8_t *>(control) + offset);
}

inline const uint64_t *percounter_calendar_slots(const CalendarRangeHeader &calendar) {
    return reinterpret_cast<const uint64_t *>(
        reinterpret_cast<const uint8_t *>(&calendar) + calendar.notify_slots_offset
    );
}

inline bool percounter_reset_calendar_notifications_partition(
    const CalendarRangeHeader &calendar, int32_t thread, int32_t threads
) {
    if (thread < 0 || threads <= 0 || thread >= threads) return false;
    const uint32_t total = calendar.notify_slots_count;
    const uint32_t lo =
        static_cast<uint32_t>((uint64_t{total} * static_cast<uint32_t>(thread)) / static_cast<uint32_t>(threads));
    const uint32_t hi =
        static_cast<uint32_t>((uint64_t{total} * static_cast<uint32_t>(thread + 1)) / static_cast<uint32_t>(threads));
    if (lo >= hi) return true;
    const auto *slots = percounter_calendar_slots(calendar);
    cache_invalidate_range(slots + lo, static_cast<size_t>(hi - lo) * sizeof(*slots));
    for (uint32_t i = lo; i < hi; ++i) {
        if (slots[i] == 0 || slots[i] % alignof(uint32_t) != 0) return false;
    }
    for (uint32_t i = lo; i < hi; ++i) {
        // Only the Graph progress word is a CntNotify SET address. All other
        // slots hold the completed HSCB thresholds reported by exit lanes in GM.
        if (calendar.progress_notify && i + 1 == total) {
            if (slots[i] != calendar.progress_notify) return false;
            *reinterpret_cast<volatile uint32_t *>(slots[i]) = 0;
            continue;
        }
        auto *word = reinterpret_cast<uint32_t *>(slots[i]);
        __atomic_store_n(word, 0U, __ATOMIC_RELAXED);
        cache_flush_range(word, sizeof(*word));
    }
    wmb();
    return true;
}

// The leader checked the table span before making this calendar available.
inline bool
validate_calendar_barrier_table_partition(const CalendarRangeHeader &header, int32_t thread, int32_t threads) {
    if (thread < 0 || thread >= threads) return false;
    const uint32_t lo = static_cast<uint32_t>(uint64_t{header.barrier_count} * thread / threads);
    const uint32_t hi = static_cast<uint32_t>(uint64_t{header.barrier_count} * (thread + 1) / threads);
    if (lo == hi) return true;
    const auto *kinds = reinterpret_cast<const CalendarBarrierKind *>(
        reinterpret_cast<const uint8_t *>(&header) + header.barrier_kinds_offset
    );
    cache_invalidate_range(kinds + lo, sizeof(*kinds) * (hi - lo));
    for (uint32_t i = lo; i < hi; ++i)
        if (kinds[i] < CalendarBarrierKind::Cube || kinds[i] > CalendarBarrierKind::VectorToMix) return false;
    return true;
}

inline bool calendar_lane_output_end(const CalendarRangeHeader &header, const CalendarLane &lane, uint64_t *end) {
    if (lane.rows_offset < header.source_bytes ||
        !calendar_span<CalendarExecutionRow>(lane.rows_offset, lane.row_count, header.execution_bytes))
        return false;
    uint64_t extent = lane.rows_offset + uint64_t{lane.row_count} * sizeof(CalendarExecutionRow);
    if (lane.diagnostics_offset != 0) {
        if (lane.diagnostics_offset < extent ||
            !calendar_span<CalendarRowDiagnostics>(lane.diagnostics_offset, lane.row_count, header.execution_bytes))
            return false;
        extent = lane.diagnostics_offset + uint64_t{lane.row_count} * sizeof(CalendarRowDiagnostics);
    }
    *end = extent;
    return true;
}

inline const CalendarLaneBootstrap *calendar_bootstrap_lanes(const CalendarRangeHeader &header) {
    if (header.bootstrap_lane_cut == 0) return nullptr;
    const uint64_t offset = uint64_t{header.lanes_offset} + uint64_t{header.worker_count} * sizeof(CalendarLane);
    return reinterpret_cast<const CalendarLaneBootstrap *>(reinterpret_cast<const uint8_t *>(&header) + offset);
}

inline PercounterLaneAssemblyCursor calendar_initial_lane_cursor(
    const CalendarRangeHeader &header, const uint32_t *indices, const CalendarLaneBootstrap *boot_lanes, uint32_t worker
) {
    if (boot_lanes == nullptr) return {indices[worker], 0, 0, 0, 0};
    const auto &boot = boot_lanes[worker];
    return {indices[worker] + boot.range_advance, boot.row_count, header.bootstrap_lane_cut >> 1U, 0, 0};
}

inline uint64_t
copy_calendar_lane_bootstrap(uint8_t *raw, const CalendarLane &lane, const CalendarLaneBootstrap &boot) {
    if (boot.row_count == 0) return 0;
    const size_t row_bytes = size_t{boot.row_count} * sizeof(CalendarExecutionRow);
    std::memcpy(raw + lane.rows_offset, raw + boot.rows_offset, row_bytes);
    cache_flush_range(raw + lane.rows_offset, row_bytes);
    uint64_t total_bytes = row_bytes;
    if (lane.diagnostics_offset != 0 && boot.diagnostics_offset != 0) {
        const size_t diag_bytes = size_t{boot.row_count} * sizeof(CalendarRowDiagnostics);
        std::memcpy(raw + lane.diagnostics_offset, raw + boot.diagnostics_offset, diag_bytes);
        cache_flush_range(raw + lane.diagnostics_offset, diag_bytes);
        total_bytes += diag_bytes;
    }
    return total_bytes;
}

inline bool validate_calendar_graph_lane_layout(
    const CalendarRangeHeader &header, const uint32_t *indices, const CalendarLane *lanes,
    const CalendarLaneBootstrap *boot_lanes, uint32_t worker
) {
    const auto &lane = lanes[worker];
    uint64_t prev_end = header.source_bytes;
    uint64_t cur_end = 0;
    if (indices[worker] > indices[worker + 1] || indices[worker + 1] > header.range_count ||
        lane.row_count < header.boundary_count || lane.business_end > lane.row_count ||
        lane.dispatch_replica_stride == 0 || lane.dispatch_replica_stride % sizeof(CalendarDispatchLine) != 0 ||
        uint64_t{CALENDAR_DISPATCH_REPLICAS - 1} * lane.dispatch_replica_stride >= header.execution_bytes ||
        (worker > 0 && !calendar_lane_output_end(header, lanes[worker - 1], &prev_end)) ||
        lane.rows_offset < prev_end || !calendar_lane_output_end(header, lane, &cur_end))
        return false;
    if (boot_lanes != nullptr) {
        const auto &boot = boot_lanes[worker];
        const uint32_t range_span = indices[worker + 1] - indices[worker];
        const uint32_t boot_boundary = header.bootstrap_lane_cut >> 1U;
        const bool boot_full = (header.bootstrap_lane_cut & 1U) != 0U;
        if (boot.range_advance > range_span || boot.row_count < boot_boundary || boot.row_count > lane.row_count ||
            (boot_full && (boot.range_advance != range_span || boot.row_count != lane.row_count)) ||
            (boot.row_count != 0 &&
             (boot.rows_offset < sizeof(CalendarRangeHeader) ||
              !calendar_span<CalendarExecutionRow>(boot.rows_offset, boot.row_count, header.source_bytes))))
            return false;
        if (lane.diagnostics_offset == 0 || boot.row_count == 0) {
            if (boot.diagnostics_offset != 0) return false;
        } else if (boot.diagnostics_offset < sizeof(CalendarRangeHeader) ||
                   !calendar_span<CalendarRowDiagnostics>(
                       boot.diagnostics_offset, boot.row_count, header.source_bytes
                   )) {
            return false;
        }
    }
    return true;
}

inline bool valid_calendar_graph_prepare_region(const PercounterControl *control) {
    return control != nullptr && control->graph_invocation_count != 0 &&
           control->calendar_offset <= control->image_bytes && control->graph_prepare_offset >= sizeof(*control) &&
           calendar_span<PercounterGraphPrepare>(control->graph_prepare_offset, 1, control->calendar_offset);
}

inline bool validate_calendar_graph_spans(PercounterControl *control, const CalendarRangeHeader &header) {
    const bool valid_boundaries =
        header.boundary_count == 0 ?
            header.boundary_graphs_offset == 0 :
            (header.boundary_graphs_offset >= sizeof(header) &&
             calendar_span<uint32_t>(header.boundary_graphs_offset, header.boundary_count, header.source_bytes));
    const uint32_t full_cut = (header.boundary_count << 1U) | 1U;
    const uint32_t boot_cut = header.bootstrap_lane_cut;
    const uint64_t boot_table_offset =
        uint64_t{header.lanes_offset} + uint64_t{header.worker_count} * sizeof(CalendarLane);
    const bool valid_bootstrap =
        boot_cut == 0 ||
        (header.boundary_count != 0 &&
         (boot_cut == full_cut ||
          ((boot_cut & 1U) == 0U && (boot_cut >> 1U) >= 1U && (boot_cut >> 1U) <= header.boundary_count)) &&
         calendar_span<CalendarLaneBootstrap>(boot_table_offset, header.worker_count, header.source_bytes));
    return header.progress_notify != 0 && control->table_task_count <= control->task_count &&
           control->graph_invocation_count <= control->table_task_count &&
           control->graph_invocations_offset >= sizeof(*control) &&
           control->graph_storage_count == control->table_task_count && header.patch_offset >= sizeof(header) &&
           uint64_t{header.boundary_count} + header.worker_count <= CALENDAR_COUNT_MASK && valid_boundaries &&
           valid_bootstrap && header.graph_order_offset >= sizeof(header) &&
           header.worker_index_offset >= sizeof(header) && header.range_offset >= sizeof(header) &&
           calendar_span<uint32_t>(header.graph_order_offset, control->graph_invocation_count, header.source_bytes) &&
           calendar_span<uint32_t>(header.worker_index_offset, header.worker_count + 1, header.source_bytes) &&
           calendar_span<CalendarRange>(header.range_offset, header.range_count, header.source_bytes) &&
           calendar_span<CalendarDispatchPatch>(header.patch_offset, control->task_count, header.source_bytes) &&
           (header.sample_index_offset == 0 ||
            calendar_span<uint32_t>(header.sample_index_offset, header.range_count, header.source_bytes)) &&
           calendar_span<PercounterGraphInvocation>(
               control->graph_invocations_offset, control->graph_invocation_count, control->calendar_offset
           ) &&
           valid_calendar_graph_prepare_region(control) && control->graph_storage_address != 0 &&
           control->graph_storage_address % alignof(ChipTaskStorage) == 0;
}

inline bool validate_calendar_invocations_and_order(
    PercounterControl *control, const CalendarRangeHeader &header, PercounterGraphPrepare *prepare
) {
    const auto *base = reinterpret_cast<const uint8_t *>(&header);
    auto *invocations = percounter_region<PercounterGraphInvocation>(control, control->graph_invocations_offset);
    cache_invalidate_range(invocations, control->graph_invocation_count * sizeof(*invocations));
    const uint64_t total = control->graph_invocation_count;
    // Larger orders use the invocation records as scratch until validation finishes.
    constexpr uint64_t BITMAP_CAPACITY = 4096;
    uint64_t seen_bitmap[BITMAP_CAPACITY / 64]{};
    const bool use_bitmap = total <= BITMAP_CAPACITY;
    uint64_t body_end = control->table_task_count;
    for (uint64_t rank = 0; rank < total; ++rank) {
        const auto &invocation = invocations[rank];
        // Host emits invocations in shell order. A shell must have exactly one
        // writer even when the calendar visits invocations in another order.
        if (invocation.body_base != body_end || invocation.shell_task_id >= control->graph_storage_count ||
            (rank && invocation.shell_task_id <= invocations[rank - 1].shell_task_id) ||
            invocation.template_offset < sizeof(*control) ||
            !calendar_span<PercounterGraphTemplate>(invocation.template_offset, 1, control->calendar_offset))
            return false;
        const uint64_t task_count = invocation.task_count;
        if (task_count == 0 || task_count > SUB_TASK_MAX_NUM || body_end > control->task_count ||
            task_count > control->task_count - body_end)
            return false;
        if (!use_bitmap) invocations[rank].prep_state = GraphPrepareState::Unseen;
        body_end += task_count;
    }
    if (body_end != control->task_count) return false;

    const auto *order = reinterpret_cast<const uint32_t *>(base + header.graph_order_offset);
    cache_invalidate_range(order, total * sizeof(*order));
    for (uint64_t step = 0; step < total; ++step) {
        const uint32_t rank = order[step];
        if (rank >= total) return false;
        if (use_bitmap) {
            const uint64_t mask = uint64_t{1} << (rank & 63U);
            if ((seen_bitmap[rank >> 6U] & mask) != 0) return false;
            seen_bitmap[rank >> 6U] |= mask;
        } else if (invocations[rank].prep_state != GraphPrepareState::Unseen) {
            return false;
        }
        invocations[rank].prep_state = GraphPrepareState::Pending;
    }
    uint64_t scheduled = 0;
    if (header.initial_graph_invocation != 0) {
        if (total == 0 || header.initial_graph_invocation - 1 != order[0]) return false;
        invocations[order[0]].entry_boundary = 0;
        scheduled = 1;
    }
    if (header.boundary_count != 0) {
        const auto *boundary_graphs = reinterpret_cast<const uint32_t *>(base + header.boundary_graphs_offset);
        cache_invalidate_range(boundary_graphs, header.boundary_count * sizeof(*boundary_graphs));
        for (uint32_t b = 0; b < header.boundary_count; ++b) {
            const uint32_t target = boundary_graphs[b];
            if (target == 0) continue;
            if (scheduled >= total || target - 1 != order[scheduled]) return false;
            invocations[order[scheduled]].entry_boundary = b + 1;
            ++scheduled;
        }
    }
    for (uint64_t step = scheduled; step < total; ++step)
        invocations[order[step]].entry_boundary = header.boundary_count;
    prepare->scheduled_graph_steps = scheduled;
    if (header.bootstrap_lane_cut != 0) {
        const uint64_t init_steps = header.initial_graph_invocation != 0 ? 1U : 0U;
        const uint32_t expected_cut = init_steps >= scheduled ? ((header.boundary_count << 1U) | 1U) :
                                                                (invocations[order[init_steps]].entry_boundary << 1U);
        if (header.bootstrap_lane_cut != expected_cut) return false;
    }
    cache_flush_range(invocations, total * sizeof(*invocations));
    return true;
}

inline void begin_calendar_graph_bootstrap(PercounterGraphPrepare &prepare, const CalendarRangeHeader &header) {
    prepare.next_graph_step = 0;
    prepare.published_step = 0;
    prepare.publish_lock = 0;
    // Reserve every prefix lane for its bootstrap owner. Graph binding may
    // overlap the copies, but cannot claim a lane or publish that cut.
    prepare.lane_cut_claim =
        header.bootstrap_lane_cut ? (uint64_t{header.bootstrap_lane_cut} << 32) | header.worker_count : 0;
    prepare.assembled_lane_cut = 0;
    prepare.completed_lane_workers = 0;
    prepare.lane_cut_lock = 0;
    prepare.error = 0;
    prepare.error_claim = 0;
    prepare.error_invocation = 0;
    prepare.aborted = 0;
    prepare.test_hold_waiter_observed = 0;
}

inline bool validate_calendar_header(const Runtime *runtime, PercounterControl *control) {
    if (runtime == nullptr || control == nullptr || calendar_capacity(control) < sizeof(CalendarRangeHeader))
        return false;
    const auto &header = *calendar_header_at(control);
    cache_invalidate_range(&header, sizeof(header));
    if (header.worker_count > PLATFORM_MAX_CORES || header.worker_count > SCHEDULER_WORKER_CAPACITY ||
        header.source_bytes < sizeof(header) || header.execution_bytes < header.source_bytes ||
        header.execution_bytes > calendar_capacity(control) || header.lanes_offset < sizeof(header) ||
        !calendar_span<CalendarLane>(header.lanes_offset, header.worker_count, header.source_bytes))
        return false;
    const bool has_graph = control->graph_invocation_count != 0;
    if (header.worker_count == 0 || header.worker_count != static_cast<uint32_t>(runtime->get_worker_count()) ||
        header.worker_count % PLATFORM_CORES_PER_BLOCKDIM || header.has_deferred_tasks ||
        control->completion_groups > PLATFORM_CALENDAR_GROUPS ||
        header.notify_slots_count != control->completion_groups + has_graph ||
        (header.notify_slots_count && header.notify_slots_offset < sizeof(header)) ||
        !calendar_span<uint64_t>(header.notify_slots_offset, header.notify_slots_count, header.source_bytes))
        return false;
    if (header.barrier_count &&
        (header.barrier_kinds_offset < sizeof(header) ||
         !calendar_span<CalendarBarrierKind>(header.barrier_kinds_offset, header.barrier_count, header.source_bytes)))
        return false;
    if (!has_graph)
        return !header.boundary_count && !header.boundary_graphs_offset && !header.graph_order_offset &&
               !header.initial_graph_invocation && !header.bootstrap_lane_cut && !header.progress_notify &&
               header.execution_bytes == header.source_bytes;

    if (!validate_calendar_graph_spans(control, header) ||
        header.progress_notify == runtime->dev.scheduler_bootstrap.lifecycle_notify_address)
        return false;
    cache_invalidate_range(&header, header.source_bytes);
    const auto *base = reinterpret_cast<const uint8_t *>(&header);
    const auto *indices = reinterpret_cast<const uint32_t *>(base + header.worker_index_offset);
    if (indices[0] != 0 || indices[header.worker_count] != header.range_count ||
        percounter_calendar_slots(header)[control->completion_groups] != header.progress_notify)
        return false;
    // The preparation record lives after the uploaded region. Reset it on
    // every launch, including a hit on both the outer and Graph plans.
    auto &prepare = *percounter_region<PercounterGraphPrepare>(control, control->graph_prepare_offset);
    begin_calendar_graph_bootstrap(prepare, header);
    return true;
}

inline bool prepare_calendar_graph_lane_partition(
    PercounterControl *control, int32_t tidx, int32_t nthreads, uint64_t *bytes_written
) {
    if (tidx < 0 || tidx >= nthreads || !bytes_written) return false;
    const auto &header = *calendar_header_at(control);
    auto *base = reinterpret_cast<uint8_t *>(control) + control->calendar_offset;
    auto &prepare = *percounter_region<PercounterGraphPrepare>(control, control->graph_prepare_offset);
    const auto *indices = reinterpret_cast<const uint32_t *>(base + header.worker_index_offset);
    const auto *lanes = reinterpret_cast<const CalendarLane *>(base + header.lanes_offset);
    const auto *boot_lanes = calendar_bootstrap_lanes(header);
    const auto lo = static_cast<uint32_t>(uint64_t{header.worker_count} * tidx / nthreads);
    const auto hi = static_cast<uint32_t>(uint64_t{header.worker_count} * (tidx + 1) / nthreads);
    for (uint32_t worker = lo; worker < hi; ++worker) {
        if (!validate_calendar_graph_lane_layout(header, indices, lanes, boot_lanes, worker)) return false;
        prepare.lane_cursors[worker] = calendar_initial_lane_cursor(header, indices, boot_lanes, worker);
        if (boot_lanes) *bytes_written += copy_calendar_lane_bootstrap(base, lanes[worker], boot_lanes[worker]);
    }
    if (!boot_lanes) {
        for (uint32_t cluster = tidx; cluster < SCHEDULER_CLUSTER_CAPACITY; cluster += nthreads)
            prepare.cluster_ready[cluster].state = 0;
    }
    return validate_calendar_barrier_table_partition(header, tidx, nthreads) &&
           percounter_reset_calendar_notifications_partition(header, tidx, nthreads);
}

}  // namespace simpler::percounter
