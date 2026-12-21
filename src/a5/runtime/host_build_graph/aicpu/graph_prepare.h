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
#include <atomic>
#include <cinttypes>
#include <cstdint>
#include <cstring>

#include "args_dump_service.h"
#include "aicpu/cache_maintenance.h"
#include "aicpu/device_time.h"
#include "common/memory_barrier.h"
#include "common/unified_log.h"
#include "device/graph_image_source.h"
#include "host_build_graph/graph_execution.h"
#include "runtime.h"
#include "scheduler/argument_replicas.h"
#include "scheduler/launch_arguments.h"
#include "scheduler/calendar_lane_assembly.h"
#include "scheduler/calendar_wire.h"
#include "scheduler/wire_types.h"
#include "scheduler/scheduler_graph.h"
#include "spin_hint.h"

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
    const CalendarRangeHeader &calendar, int32_t thread, int32_t threads, bool *wrote_any = nullptr
) {
    if (wrote_any != nullptr) *wrote_any = false;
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
        if (slots[i] == 0) return false;
        *reinterpret_cast<volatile uint32_t *>(slots[i]) = 0;
        if (wrote_any != nullptr) *wrote_any = true;
    }
    return true;
}

inline bool validate_calendar_barrier_table_partition(
    const PercounterControl *control, const CalendarRangeHeader &calendar, int32_t thread, int32_t threads
) {
    if (thread < 0 || threads <= 0 || thread >= threads) return false;
    if (calendar.barrier_count == 0) return true;
    const uint64_t calendar_bytes = calendar_capacity(control);
    const uint64_t barrier_offset = calendar.barrier_kinds_offset;
    const uint64_t barrier_bytes = uint64_t{calendar.barrier_count} * sizeof(CalendarBarrierKind);
    if (barrier_offset < sizeof(calendar) || barrier_offset % alignof(CalendarBarrierKind) != 0 ||
        barrier_offset > calendar_bytes || barrier_bytes > calendar_bytes - barrier_offset)
        return false;
    const uint32_t lo = static_cast<uint32_t>(
        (uint64_t{calendar.barrier_count} * static_cast<uint32_t>(thread)) / static_cast<uint32_t>(threads)
    );
    const uint32_t hi = static_cast<uint32_t>(
        (uint64_t{calendar.barrier_count} * static_cast<uint32_t>(thread + 1)) / static_cast<uint32_t>(threads)
    );
    if (lo >= hi) return true;
    const auto *kinds =
        reinterpret_cast<const CalendarBarrierKind *>(reinterpret_cast<const uint8_t *>(&calendar) + barrier_offset);
    cache_invalidate_range(kinds + lo, static_cast<size_t>(hi - lo) * sizeof(*kinds));
    for (uint32_t i = lo; i < hi; ++i) {
        const auto raw_kind = static_cast<uint32_t>(kinds[i]);
        if (raw_kind < static_cast<uint32_t>(CalendarBarrierKind::Cube) ||
            raw_kind > static_cast<uint32_t>(CalendarBarrierKind::VectorToMix))
            return false;
    }
    return true;
}

inline void percounter_reset_calendar_notifications(const CalendarRangeHeader &calendar) {
    (void)percounter_reset_calendar_notifications_partition(calendar, 0, 1);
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

inline void clear_calendar_graph_prepare_error(PercounterGraphPrepare &prepare) {
    __atomic_store_n(&prepare.error, uint64_t{0}, __ATOMIC_RELAXED);
    __atomic_store_n(&prepare.error_claim, uint64_t{0}, __ATOMIC_RELAXED);
    __atomic_store_n(&prepare.error_invocation, uint64_t{0}, __ATOMIC_RELAXED);
    __atomic_store_n(&prepare.aborted, uint64_t{0}, __ATOMIC_RELAXED);
}

inline bool validate_calendar_graph_spans(PercounterControl *control, const CalendarRangeHeader &header) {
    const bool valid_boundaries =
        header.boundary_count == 0 ?
            (header.boundary_arrivals_offset == 0 && header.boundary_graphs_offset == 0) :
            (header.boundary_arrivals_offset != 0 && header.boundary_graphs_offset != 0 &&
             calendar_span<uint64_t>(header.boundary_arrivals_offset, header.boundary_count, header.source_bytes) &&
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
    return header.progress_notify != 0 &&
           uint64_t{header.boundary_count} + header.worker_count <= CALENDAR_COUNT_MASK && valid_boundaries &&
           valid_bootstrap && header.graph_order_offset != 0 &&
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
           control->graph_storage_address % alignof(ChipTaskStorage) == 0 && control->callable_addresses_address != 0 &&
           control->callable_addresses_count <= SIZE_MAX / sizeof(uint64_t);
}

inline bool validate_calendar_invocations_and_order(
    PercounterControl *control, const CalendarRangeHeader &header, PercounterGraphPrepare *prepare
) {
    const auto *base = reinterpret_cast<const uint8_t *>(&header);
    auto *invocations = percounter_region<PercounterGraphInvocation>(control, control->graph_invocations_offset);
    cache_invalidate_range(invocations, control->graph_invocation_count * sizeof(*invocations));
    cache_invalidate_range(
        reinterpret_cast<const void *>(control->callable_addresses_address),
        control->callable_addresses_count * sizeof(uint64_t)
    );
    const uint64_t total = control->graph_invocation_count;
    constexpr uint64_t BITMAP_CAPACITY = 4096;
    uint64_t seen_bitmap[BITMAP_CAPACITY / 64]{};
    const bool use_bitmap = total <= BITMAP_CAPACITY;
    uint64_t body_end = control->table_task_count;
    for (uint64_t rank = 0; rank < total; ++rank) {
        auto &invocation = invocations[rank];
        if (invocation.body_base != body_end || invocation.shell_task_id >= control->graph_storage_count ||
            !calendar_span<PercounterGraphTemplate>(invocation.template_offset, 1, control->calendar_offset))
            return false;
        const uint64_t task_count = invocation.task_count;
        if (task_count == 0 || task_count > SUB_TASK_MAX_NUM || body_end > control->task_count ||
            task_count > control->task_count - body_end)
            return false;
        if (!use_bitmap) invocation.prep_state = PERCOUNTER_GRAPH_PREP_LOCALIZED;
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
        } else if (invocations[rank].prep_state != PERCOUNTER_GRAPH_PREP_LOCALIZED) {
            return false;
        }
        invocations[rank].next_local_task = 0;
        invocations[rank].completed_tasks = 0;
        invocations[rank].prep_state = PERCOUNTER_GRAPH_PREP_UNLOCALIZED;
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

inline void reset_calendar_graph_prepare_counters(PercounterGraphPrepare &prepare, uint32_t bootstrap_lane_cut) {
    prepare.next_localize_step = 0;
    prepare.next_bind_step = 0;
    prepare.published_step = 0;
    prepare.publish_lock = 0;
    prepare.lane_cut_claim = uint64_t{bootstrap_lane_cut} << 32;
    prepare.assembled_lane_cut = bootstrap_lane_cut;
    prepare.completed_lane_workers = 0;
    prepare.lane_cut_lock = 0;
    prepare.lazy_cursor_base_cut = bootstrap_lane_cut;
    prepare.error = 0;
    prepare.error_claim = 0;
    prepare.error_invocation = 0;
    prepare.aborted = 0;
    prepare.test_hold_waiter_observed = 0;
}

inline bool prepare_calendar_graph_lane_slice(
    uint8_t *raw, const CalendarRangeHeader &header, const uint32_t *indices, const CalendarLane *lanes,
    const CalendarLaneBootstrap *boot_lanes, PercounterGraphPrepare &prepare, uint32_t worker_lo, uint32_t worker_hi,
    uint64_t *bytes_written = nullptr
) {
    uint64_t copied_bytes = 0;
    for (uint32_t worker = worker_lo; worker < worker_hi; ++worker) {
        if (!validate_calendar_graph_lane_layout(header, indices, lanes, boot_lanes, worker)) return false;
        if (boot_lanes != nullptr) copied_bytes += copy_calendar_lane_bootstrap(raw, lanes[worker], boot_lanes[worker]);
        else prepare.lane_cursors[worker] = {indices[worker], 0, 0, 0, 0};
    }
    if (bytes_written != nullptr) *bytes_written += copied_bytes;
    return true;
}

inline bool validate_calendar_graph_header(const Runtime *runtime, PercounterControl *control) {
    if (runtime == nullptr || control == nullptr || control->graph_invocation_count == 0 ||
        control->args_dump_offset != 0)
        return false;
    const uint64_t offset = control->calendar_offset;
    if (offset < sizeof(*control) || offset % alignof(CalendarRangeHeader) != 0 || offset > control->image_bytes ||
        sizeof(CalendarRangeHeader) > control->image_bytes - offset)
        return false;
    const auto &header = *percounter_region<CalendarRangeHeader>(control, offset);
    cache_invalidate_range(&header, sizeof(header));
    if (header.worker_count == 0 || header.worker_count != static_cast<uint32_t>(runtime->get_worker_count()) ||
        header.worker_count % PLATFORM_CORES_PER_BLOCKDIM != 0 || header.worker_count > PLATFORM_MAX_CORES ||
        header.worker_count > SCHEDULER_WORKER_CAPACITY || header.source_bytes < sizeof(header) ||
        header.execution_bytes < header.source_bytes ||
        !calendar_span<uint8_t>(offset, header.execution_bytes, control->image_bytes) ||
        !calendar_span<CalendarLane>(header.lanes_offset, header.worker_count, header.source_bytes) ||
        !calendar_span<uint64_t>(header.notify_slots_offset, header.notify_slots_count, header.source_bytes) ||
        !validate_calendar_graph_spans(control, header) || header.notify_slots_count == 0)
        return false;
    const auto *base = reinterpret_cast<const uint8_t *>(&header);
    const auto *indices = reinterpret_cast<const uint32_t *>(base + header.worker_index_offset);
    cache_invalidate_range(&indices[0], sizeof(indices[0]));
    cache_invalidate_range(&indices[header.worker_count], sizeof(indices[header.worker_count]));
    if (indices[0] != 0 || indices[header.worker_count] != header.range_count) return false;
    const auto *last_slot = &percounter_calendar_slots(header)[header.notify_slots_count - 1];
    cache_invalidate_range(last_slot, sizeof(*last_slot));
    if (*last_slot != header.progress_notify) return false;

    auto *prepare = percounter_region<PercounterGraphPrepare>(control, control->graph_prepare_offset);
    cache_invalidate_range(prepare, offsetof(PercounterGraphPrepare, cluster_ready));
    prepare->scheduled_graph_steps = 0;
    reset_calendar_graph_prepare_counters(*prepare, header.bootstrap_lane_cut);
    cache_flush_range(prepare, offsetof(PercounterGraphPrepare, lane_cursors));
    return true;
}

inline bool prepare_calendar_graph_bootstrap_partition(
    PercounterControl *control, int32_t tidx, int32_t nthreads, bool *orders_ready = nullptr,
    uint64_t *bytes_written = nullptr
) {
    if (tidx < 0 || nthreads <= 0 || tidx >= nthreads) return false;
    const auto &header = *percounter_region<CalendarRangeHeader>(control, control->calendar_offset);
    const auto *base = reinterpret_cast<const uint8_t *>(&header);
    auto *prepare = percounter_region<PercounterGraphPrepare>(control, control->graph_prepare_offset);
    const bool split_order_worker = nthreads >= 3;
    const bool host_bootstrapped = header.bootstrap_lane_cut != 0;
    if (split_order_worker && tidx + 1 == nthreads) {
        if (host_bootstrapped) {
            for (uint32_t cluster = 0; cluster < SCHEDULER_CLUSTER_CAPACITY; ++cluster)
                prepare->cluster_ready[cluster].state = 0;
        }
        const bool ok = validate_calendar_invocations_and_order(control, header, prepare);
        wmb();
        if (ok && host_bootstrapped && orders_ready != nullptr) *orders_ready = true;
        return ok;
    }
    const int32_t lane_workers = split_order_worker ? nthreads - 1 : nthreads;
    auto *raw = const_cast<uint8_t *>(base);
    const auto *indices = reinterpret_cast<const uint32_t *>(base + header.worker_index_offset);
    const auto *lanes = reinterpret_cast<const CalendarLane *>(base + header.lanes_offset);
    const auto *boot_lanes = calendar_bootstrap_lanes(header);
    cache_invalidate_range(indices, (uint64_t{header.worker_count} + 1) * sizeof(*indices));
    cache_invalidate_range(lanes, uint64_t{header.worker_count} * sizeof(*lanes));
    if (boot_lanes != nullptr) cache_invalidate_range(boot_lanes, uint64_t{header.worker_count} * sizeof(*boot_lanes));

    if (!host_bootstrapped) {
        const uint32_t cluster_lo = static_cast<uint32_t>(
            (uint64_t{SCHEDULER_CLUSTER_CAPACITY} * static_cast<uint32_t>(tidx)) / static_cast<uint32_t>(lane_workers)
        );
        const uint32_t cluster_hi = static_cast<uint32_t>(
            (uint64_t{SCHEDULER_CLUSTER_CAPACITY} * static_cast<uint32_t>(tidx + 1)) /
            static_cast<uint32_t>(lane_workers)
        );
        for (uint32_t cluster = cluster_lo; cluster < cluster_hi; ++cluster) {
            prepare->cluster_ready[cluster].state = 0;
        }
    }
    const uint32_t worker_lo = static_cast<uint32_t>(
        (uint64_t{header.worker_count} * static_cast<uint32_t>(tidx)) / static_cast<uint32_t>(lane_workers)
    );
    const uint32_t worker_hi = static_cast<uint32_t>(
        (uint64_t{header.worker_count} * static_cast<uint32_t>(tidx + 1)) / static_cast<uint32_t>(lane_workers)
    );
    bool ok = prepare_calendar_graph_lane_slice(
        raw, header, indices, lanes, boot_lanes, *prepare, worker_lo, worker_hi, bytes_written
    );
    if (ok) ok = validate_calendar_barrier_table_partition(control, header, tidx, lane_workers);
    if (ok) ok = percounter_reset_calendar_notifications_partition(header, tidx, lane_workers);
    if (ok && !split_order_worker && tidx + 1 == nthreads) {
        if (host_bootstrapped) {
            for (uint32_t cluster = 0; cluster < SCHEDULER_CLUSTER_CAPACITY; ++cluster)
                prepare->cluster_ready[cluster].state = 0;
        }
        ok = validate_calendar_invocations_and_order(control, header, prepare);
        if (ok && host_bootstrapped && orders_ready != nullptr) *orders_ready = true;
    }
    wmb();
    return ok;
}

inline bool validate_calendar_assembly(
    PercounterControl *control, const CalendarRangeHeader &header, uint64_t *bytes_written = nullptr
) {
    if (header.worker_count > PLATFORM_MAX_CORES || header.worker_count > SCHEDULER_WORKER_CAPACITY ||
        header.source_bytes < sizeof(header) || header.execution_bytes < header.source_bytes ||
        header.execution_bytes > calendar_capacity(control) ||
        !calendar_span<CalendarLane>(header.lanes_offset, header.worker_count, header.source_bytes))
        return false;
    if (control->packet_calendar && (header.has_deferred_tasks || header.sample_index_offset)) return false;
    if (control->graph_invocation_count == 0)
        return header.boundary_count == 0 && header.boundary_graphs_offset == 0 && header.graph_order_offset == 0 &&
               header.initial_graph_invocation == 0 && header.bootstrap_lane_cut == 0 && header.progress_notify == 0 &&
               header.source_bytes == header.execution_bytes;

    if (!validate_calendar_graph_spans(control, header)) return false;

    const auto *base = reinterpret_cast<const uint8_t *>(&header);
    auto *raw = const_cast<uint8_t *>(base);
    cache_invalidate_range(base, header.source_bytes);
    const auto *indices = reinterpret_cast<const uint32_t *>(base + header.worker_index_offset);
    const auto *lanes = reinterpret_cast<const CalendarLane *>(base + header.lanes_offset);
    const auto *boot_lanes = calendar_bootstrap_lanes(header);
    if (indices[0] != 0 || indices[header.worker_count] != header.range_count) return false;
    auto *prepare = percounter_region<PercounterGraphPrepare>(control, control->graph_prepare_offset);
    cache_invalidate_range(prepare, sizeof(*prepare));
    if (!prepare_calendar_graph_lane_slice(
            raw, header, indices, lanes, boot_lanes, *prepare, 0, header.worker_count, bytes_written
        ) ||
        !validate_calendar_invocations_and_order(control, header, prepare))
        return false;
    reset_calendar_graph_prepare_counters(*prepare, header.bootstrap_lane_cut);
    for (uint32_t cluster = 0; cluster < SCHEDULER_CLUSTER_CAPACITY; ++cluster)
        prepare->cluster_ready[cluster].state = 0;
    cache_flush_range(prepare, sizeof(*prepare));
    return true;
}

// The restoring callback owns this packet until the last reader retires.
// Initialize only writable state. Calendar rows and sink targets stay in RTS.
inline bool bind_calendar_launch(Runtime *runtime, PercounterControl *control) {
    const uint64_t offset = runtime->dev.scheduler_bootstrap.packet_calendar_offset;
    if (!offset) return true;
    auto *header = static_cast<SharedMemoryHeader *>(runtime->get_gm_sm_ptr());
    const uint64_t bytes = runtime->dev.sm_image_bytes;
    if (!header || runtime->dev.host_total_tasks <= 0 || runtime->dev.image_section.bytes == 0 ||
        offset < sizeof(*header) || !calendar_span<CalendarLaunch>(offset, 1, bytes))
        return false;
    cache_invalidate_range(header, sizeof(*header));
    const auto *tasks = header->tasks.initial_storage;
    const auto count = static_cast<uint64_t>(runtime->dev.host_total_tasks);
    if (!tasks || count > (offset - sizeof(*header)) / sizeof(*tasks)) return false;
    const auto *base = reinterpret_cast<const uint8_t *>(tasks) + (offset - sizeof(*header));
    if (reinterpret_cast<uintptr_t>(base) % alignof(CalendarLaunch) != 0) return false;
    const auto *launch = reinterpret_cast<const CalendarLaunch *>(base);
    cache_invalidate_range(launch, sizeof(*launch));
    if (launch->sink_count > count) return false;
    const uint64_t rows = CalendarLaunch::rows_offset(launch->sink_count);
    const auto workers = static_cast<uint32_t>(runtime->get_worker_count());
    const uint64_t clusters = workers / PLATFORM_CORES_PER_BLOCKDIM;
    using Guard = pto2::resident::AsyncSdmaSubmissionGuard;
    if (workers > SCHEDULER_WORKER_CAPACITY || workers == 0 || launch->calendar_bytes < sizeof(CalendarRangeHeader) ||
        !calendar_span<uint8_t>(rows, launch->calendar_bytes, bytes - offset) ||
        launch->sdma_guards_offset < sizeof(*control) ||
        !calendar_span<Guard>(launch->sdma_guards_offset, clusters, launch->async_groups_offset) ||
        !calendar_span<pto2::resident::AsyncGroupData>(
            launch->async_groups_offset, workers, launch->async_entries_offset
        ) ||
        !calendar_span<DeferredCompletionEntry>(
            launch->async_entries_offset, workers * PERCOUNTER_ASYNC_CAPACITY, launch->workspace_bytes
        ))
        return false;

    *control = PercounterControl{};
    control->task_count = control->table_task_count = control->graph_storage_count = count;
    control->graph_storage_address = reinterpret_cast<uint64_t>(header + 1);
    control->argument_base_field = launch->argument_base_field;
    control->mix_task_count = launch->mix_task_count;
    control->requires_mix_init = runtime->dev.scheduler_bootstrap.packet_requires_mix_init;
    std::copy_n(launch->max_sync_blocks, 3, control->max_sync_blocks);
    control->image_bytes = launch->workspace_bytes;
    control->async_groups_offset = launch->async_groups_offset;
    control->async_entries_offset = launch->async_entries_offset;
    control->sdma_guards_offset = launch->sdma_guards_offset;
    control->sink_count = launch->sink_count;
    control->packet_sinks = reinterpret_cast<uint64_t>(launch + 1);
    control->packet_calendar = reinterpret_cast<uint64_t>(base + rows);
    control->packet_calendar_bytes = launch->calendar_bytes;
    auto *guards = percounter_region<Guard>(control, launch->sdma_guards_offset);
    std::memset(guards, 0, clusters * sizeof(Guard));
    cache_flush_range(guards, clusters * sizeof(Guard));
    cache_flush_range(control, sizeof(*control));
    return true;
}

inline bool validate_calendar_static_header(const Runtime *runtime, PercounterControl *control) {
    if (runtime == nullptr || control == nullptr || control->graph_invocation_count != 0 ||
        calendar_capacity(control) < sizeof(CalendarRangeHeader))
        return false;
    const auto &header = *calendar_header_at(control);
    cache_invalidate_range(&header, sizeof(header));
    return header.worker_count != 0 && header.worker_count == static_cast<uint32_t>(runtime->get_worker_count()) &&
           validate_calendar_assembly(control, header) &&
           calendar_span<uint64_t>(header.notify_slots_offset, header.notify_slots_count, header.source_bytes);
}

inline bool calendar_prepare_failed(const PercounterGraphPrepare &progress) {
    return __atomic_load_n(&progress.error, __ATOMIC_ACQUIRE) != 0;
}

inline bool calendar_prepare_stopped(const PercounterGraphPrepare &progress) {
    return calendar_prepare_failed(progress) || __atomic_load_n(&progress.aborted, __ATOMIC_ACQUIRE) != 0;
}

// Publishes `(published_step << 1) | PERCOUNTER_GRAPH_READY_FAILED` across every
// cluster sector under `publish_lock`, preserving step unanimity for already
// published Graph boundaries while waking lanes waiting on unready steps.
inline void calendar_abort_pending_graph_prepare(PercounterControl *control, PercounterGraphPrepare &progress) {
    __atomic_store_n(&progress.aborted, uint64_t{1}, __ATOMIC_RELEASE);
    if (control == nullptr) return;
    while (__atomic_exchange_n(&progress.publish_lock, uint64_t{1}, __ATOMIC_ACQ_REL) != 0)
        SPIN_WAIT_HINT();
    const uint64_t final_encoded =
        (__atomic_load_n(&progress.published_step, __ATOMIC_ACQUIRE) << PERCOUNTER_GRAPH_READY_STEP_SHIFT) |
        PERCOUNTER_GRAPH_READY_FAILED;
    wmb();
    for (uint64_t cluster = 0; cluster < SCHEDULER_CLUSTER_CAPACITY; ++cluster)
        __atomic_store_n(&progress.cluster_ready[cluster].state, final_encoded, __ATOMIC_RELEASE);
    wmb();
    __atomic_store_n(&progress.publish_lock, uint64_t{0}, __ATOMIC_RELEASE);
}

// Zero is unclaimed; UINT64_MAX attributes the first failure to a lane image.
inline void calendar_prepare_fail(
    PercounterControl *control, PercounterGraphPrepare &progress, uint64_t invocation, SchedulerGraphResult error
) {
    uint64_t unclaimed = 0;
    if (__atomic_compare_exchange_n(
            &progress.error_claim, &unclaimed, uint64_t{1}, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED
        )) {
        __atomic_store_n(&progress.error_invocation, invocation, __ATOMIC_RELAXED);
        const uint64_t published_error = error == SchedulerGraphResult::OK ?
                                             static_cast<uint64_t>(SchedulerGraphResult::INVALID_ARGUMENTS) :
                                             static_cast<uint64_t>(error);
        __atomic_store_n(&progress.error, published_error, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&progress.error, __ATOMIC_ACQUIRE) == 0)
            SPIN_WAIT_HINT();
    }
    calendar_abort_pending_graph_prepare(control, progress);
}

inline PercounterGraphProfile *calendar_graph_profile(PercounterControl *control, uint64_t rank) {
    if (control->profiling_address == 0 || rank >= control->graph_invocation_count ||
        !calendar_span<PercounterGraphProfile>(control->graph_profiles_offset, rank + 1, control->profiling_bytes))
        return nullptr;
    return reinterpret_cast<PercounterGraphProfile *>(control->profiling_address + control->graph_profiles_offset) +
           rank;
}

inline SchedulerGraphResult bind_calendar_graph_task(
    PercounterControl *control, const CalendarRangeHeader &header, GraphExecution &execution, uint64_t id,
    int32_t local, uint64_t argument_base
) {
    auto *base = reinterpret_cast<uint8_t *>(const_cast<CalendarRangeHeader *>(&header));
    const auto &patch = reinterpret_cast<const CalendarDispatchPatch *>(base + header.patch_offset)[id];
    const auto &child = execution.task_at(local);
    const auto &payload = child.payload;
    auto *args = execution.kernel_arguments(local);
    if (control->args_dump_offset != 0 && !bind_calendar_args_dump_child(
                                              percounter_region<void>(control, control->args_dump_offset), id, child,
                                              &execution, execution.outer_slot->to_descriptor().graph_execution_bytes
                                          ))
        return SchedulerGraphResult::INVALID_ARGUMENTS;
    if (payload.tensor_count != 0)
        cache_flush_range(payload.tensor_data(), payload.tensor_count * sizeof(*payload.tensor_data()));
    if (payload.tensor_count + payload.scalar_count != 0)
        cache_flush_range(args, (payload.tensor_count + payload.scalar_count) * sizeof(*args));
    const size_t tensor_bytes = size_t{patch.replica_tensor_count} * sizeof(simpler::hbg::Tensor);
    const size_t copy_bytes = calendar_argument_copy_bytes(patch.replica_tensor_count);
    if (patch.argument_replica_base != 0) {
        const auto origin = reinterpret_cast<uint64_t>(control);
        if (patch.replica_tensor_count != static_cast<uint32_t>(payload.tensor_count) ||
            patch.argument_replica_base < origin ||
            !calendar_span<uint8_t>(
                patch.argument_replica_base - origin, (CALENDAR_DISPATCH_REPLICAS - 1) * copy_bytes,
                control->image_bytes
            ))
            return SchedulerGraphResult::INVALID_ARGUMENTS;
        for (uint32_t n = 0; n < CALENDAR_DISPATCH_REPLICAS - 1; ++n) {
            const uint64_t address = patch.argument_replica_base + n * copy_bytes;
            auto *copy = reinterpret_cast<uint8_t *>(address);
            calendar_copy_arguments(
                copy, address, payload.tensor_data(), args, payload.tensor_count, payload.scalar_count
            );
            cache_flush_range(copy, copy_bytes);
        }
    }
    if (patch.predicate_extra_offset != 0) {
        if (!calendar_span<CalendarExecutionExtra>(patch.predicate_extra_offset, 1, header.source_bytes))
            return SchedulerGraphResult::INVALID_ARGUMENTS;
        auto *extra = reinterpret_cast<CalendarExecutionExtra *>(base + patch.predicate_extra_offset);
        extra->predicate_address = reinterpret_cast<uint64_t>(&payload.predicate) - argument_base;
        cache_flush_range(&payload.predicate, sizeof(payload.predicate));
        cache_flush_range(extra, sizeof(*extra));
    }
    const auto *entries = reinterpret_cast<const uint64_t *>(control->callable_addresses_address);
    for (uint32_t role = 0; role < PLATFORM_CORES_PER_BLOCKDIM; ++role) {
        const uint32_t offset = patch.dispatch_offsets[role];
        if (offset == 0) continue;
        const auto kernel = child.task.kernel_id[role];
        if (kernel < 0 || static_cast<uint64_t>(kernel) >= control->callable_addresses_count || entries[kernel] == 0)
            return SchedulerGraphResult::INVALID_CALLABLE;
        for (uint32_t replica = 0; replica < CALENDAR_DISPATCH_REPLICAS; ++replica) {
            const uint64_t at = offset + uint64_t{replica} * patch.dispatch_replica_stride;
            if (!calendar_span<CalendarDispatch>(at, 1, header.source_bytes))
                return SchedulerGraphResult::INVALID_ARGUMENTS;
            auto *dispatch = reinterpret_cast<CalendarDispatch *>(base + at);
            cache_invalidate_range(dispatch, sizeof(*dispatch));
            dispatch->kernel_entry = entries[kernel];
            dispatch->kernel_id = static_cast<uint32_t>(kernel);
            uint64_t address = reinterpret_cast<uint64_t>(args);
            if (replica && patch.argument_replica_base != 0) {
                address = patch.argument_replica_base + (replica - 1) * copy_bytes + tensor_bytes;
                auto prefetch = calendar_decode_argument_prefetch(dispatch->prefetch_word);
                prefetch.tensor_distance = static_cast<uint32_t>(tensor_bytes);
                dispatch->prefetch_word = calendar_argument_prefetch_word(prefetch);
            }
            dispatch->args_address = address - argument_base;
            cache_flush_range(dispatch, sizeof(*dispatch));
        }
    }
    return SchedulerGraphResult::OK;
}

inline constexpr uint32_t CALENDAR_FIRST_GRAPH_TASKS_PER_CLAIM = 2;
inline constexpr uint32_t CALENDAR_GRAPH_TASKS_PER_CLAIM = 8;
inline constexpr uint64_t CALENDAR_GRAPH_LOCALIZE_LOOKAHEAD = 8;
inline constexpr uint32_t CALENDAR_INITIAL_LANE_WORKERS_PER_STEP = 4;
inline constexpr uint32_t CALENDAR_LANE_WORKERS_PER_STEP = 8;

inline uint64_t calendar_initial_ready_steps(const CalendarRangeHeader &header) {
    return header.initial_graph_invocation != 0 ? 1 : 0;
}

inline uint32_t calendar_full_lane_cut(const CalendarRangeHeader &header) { return (header.boundary_count << 1U) | 1U; }

inline uint32_t calendar_required_lane_cut(
    const CalendarRangeHeader &header, const PercounterGraphPrepare &progress,
    const PercounterGraphInvocation *invocations, const uint32_t *order, uint64_t step_count
) {
    if (step_count >= progress.scheduled_graph_steps) return calendar_full_lane_cut(header);
    return invocations[order[step_count]].entry_boundary << 1U;
}

inline uint32_t calendar_initial_lane_cut(
    PercounterControl *control, const CalendarRangeHeader &header, const PercounterGraphPrepare &progress
) {
    const auto *invocations = percounter_region<PercounterGraphInvocation>(control, control->graph_invocations_offset);
    const auto *order =
        reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(&header) + header.graph_order_offset);
    return calendar_required_lane_cut(header, progress, invocations, order, calendar_initial_ready_steps(header));
}

inline bool calendar_start_ready(
    PercounterControl *control, const CalendarRangeHeader &header, const PercounterGraphPrepare &progress
) {
    return !calendar_prepare_stopped(progress) &&
           __atomic_load_n(&progress.assembled_lane_cut, __ATOMIC_ACQUIRE) >=
               calendar_initial_lane_cut(control, header, progress) &&
           __atomic_load_n(&progress.published_step, __ATOMIC_ACQUIRE) >= calendar_initial_ready_steps(header);
}

inline void advance_published_calendar_graphs(
    PercounterControl *control, PercounterGraphPrepare &progress, const PercounterGraphInvocation *invocations,
    const uint32_t *order, uint64_t total
) {
    // The fault test withholds readiness without taking the supervisor's publication lock.
    if (control->test_hold_ready_step != 0) total = std::min(total, control->test_hold_ready_step - 1);
    const auto &header = *percounter_region<CalendarRangeHeader>(control, control->calendar_offset);
    const uint64_t clusters =
        std::min<uint64_t>(header.worker_count / PLATFORM_CORES_PER_BLOCKDIM, SCHEDULER_CLUSTER_CAPACITY);
    for (;;) {
        if (__atomic_exchange_n(&progress.publish_lock, uint64_t{1}, __ATOMIC_ACQ_REL) != 0) return;
        const uint64_t published = __atomic_load_n(&progress.published_step, __ATOMIC_ACQUIRE);
        const uint32_t assembled_cut = __atomic_load_n(&progress.assembled_lane_cut, __ATOMIC_ACQUIRE);
        uint64_t next = published;
        while (next < total &&
               __atomic_load_n(&invocations[order[next]].prep_state, __ATOMIC_ACQUIRE) ==
                   PERCOUNTER_GRAPH_PREP_MATERIALIZED &&
               calendar_required_lane_cut(header, progress, invocations, order, next + 1) <= assembled_cut) {
            ++next;
        }
        if (next != published && !calendar_prepare_stopped(progress)) {
            wmb();
            const uint64_t encoded = next << PERCOUNTER_GRAPH_READY_STEP_SHIFT;
            for (uint64_t cluster = 0; cluster < clusters; ++cluster)
                __atomic_store_n(&progress.cluster_ready[cluster].state, encoded, __ATOMIC_RELAXED);
            wmb();
            __atomic_store_n(&progress.published_step, next, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&progress.publish_lock, uint64_t{0}, __ATOMIC_RELEASE);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        if (calendar_prepare_stopped(progress)) return;
        const uint64_t check = __atomic_load_n(&progress.published_step, __ATOMIC_ACQUIRE);
        const uint32_t check_cut = __atomic_load_n(&progress.assembled_lane_cut, __ATOMIC_ACQUIRE);
        if (check >= total ||
            __atomic_load_n(&invocations[order[check]].prep_state, __ATOMIC_ACQUIRE) !=
                PERCOUNTER_GRAPH_PREP_MATERIALIZED ||
            calendar_required_lane_cut(header, progress, invocations, order, check + 1) > check_cut)
            return;
    }
}

inline constexpr uint32_t PERCOUNTER_LAZY_CURSOR_ACTIVE_BIT = 1U << 31;

inline bool assemble_calendar_lane_cut_step(
    PercounterControl *control, const CalendarRangeHeader &header, PercounterGraphPrepare &progress,
    uint32_t target_cut, uint64_t *bytes_written = nullptr, uint32_t batch = CALENDAR_LANE_WORKERS_PER_STEP
) {
    if (calendar_prepare_stopped(progress) ||
        __atomic_load_n(&progress.assembled_lane_cut, __ATOMIC_ACQUIRE) >= target_cut)
        return false;
    const uint64_t initial_claim = __atomic_load_n(&progress.lane_cut_claim, __ATOMIC_ACQUIRE);
    const uint32_t initial_active = static_cast<uint32_t>(initial_claim >> 32);
    if (__atomic_load_n(&progress.assembled_lane_cut, __ATOMIC_ACQUIRE) == initial_active &&
        initial_active < target_cut) {
        if (__atomic_exchange_n(&progress.lane_cut_lock, uint32_t{1}, __ATOMIC_ACQ_REL) == 0) {
            const uint32_t cur_active =
                static_cast<uint32_t>(__atomic_load_n(&progress.lane_cut_claim, __ATOMIC_RELAXED) >> 32);
            if (__atomic_load_n(&progress.assembled_lane_cut, __ATOMIC_ACQUIRE) == cur_active &&
                cur_active < target_cut) {
                const uint32_t lazy_base = __atomic_load_n(&progress.lazy_cursor_base_cut, __ATOMIC_RELAXED);
                if (lazy_base != 0 && cur_active == lazy_base) {
                    __atomic_store_n(
                        &progress.lazy_cursor_base_cut, target_cut | PERCOUNTER_LAZY_CURSOR_ACTIVE_BIT, __ATOMIC_RELAXED
                    );
                }
                __atomic_store_n(&progress.completed_lane_workers, uint32_t{0}, __ATOMIC_RELAXED);
                __atomic_store_n(&progress.lane_cut_claim, uint64_t{target_cut} << 32, __ATOMIC_RELEASE);
            }
            __atomic_store_n(&progress.lane_cut_lock, uint32_t{0}, __ATOMIC_RELEASE);
        }
    }

    const uint32_t claim = std::max(uint32_t{1}, batch);
    uint64_t state = __atomic_load_n(&progress.lane_cut_claim, __ATOMIC_ACQUIRE);
    uint32_t active = 0;
    uint32_t first = 0;
    uint32_t last = 0;
    for (;;) {
        active = static_cast<uint32_t>(state >> 32);
        const uint32_t next_worker = static_cast<uint32_t>(state);
        if (active == 0 || next_worker >= header.worker_count ||
            __atomic_load_n(&progress.assembled_lane_cut, __ATOMIC_ACQUIRE) >= active) {
            SPIN_WAIT_HINT();
            return false;
        }
        first = next_worker;
        last = std::min(header.worker_count, first + claim);
        const uint64_t desired = (uint64_t{active} << 32) | uint64_t{last};
        if (__atomic_compare_exchange_n(
                &progress.lane_cut_claim, &state, desired, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE
            ))
            break;
    }

    auto *raw = reinterpret_cast<uint8_t *>(const_cast<CalendarRangeHeader *>(&header));
    const auto *lanes = reinterpret_cast<const CalendarLane *>(raw + header.lanes_offset);
    const bool seed_bootstrap_cursor =
        (__atomic_load_n(&progress.lazy_cursor_base_cut, __ATOMIC_RELAXED) ==
         (active | PERCOUNTER_LAZY_CURSOR_ACTIVE_BIT));
    const auto *indices =
        seed_bootstrap_cursor ? reinterpret_cast<const uint32_t *>(raw + header.worker_index_offset) : nullptr;
    const auto *boot_lanes = seed_bootstrap_cursor ? calendar_bootstrap_lanes(header) : nullptr;
    const uint32_t cut_boundary = active >> 1U;
    const bool finish_lane = (active & 1U) != 0U;
    for (uint32_t worker = first; worker < last; ++worker) {
        auto &cursor = progress.lane_cursors[worker];
        if (seed_bootstrap_cursor) cursor = calendar_initial_lane_cursor(header, indices, boot_lanes, worker);
        const uint32_t row_before = cursor.row_cursor;
        if (!assemble_calendar_lane_segment(raw, header, worker, cut_boundary, finish_lane, cursor)) {
            calendar_prepare_fail(control, progress, UINT64_MAX, SchedulerGraphResult::INVALID_ARGUMENTS);
            return false;
        }
        const uint32_t emitted = cursor.row_cursor - row_before;
        if (emitted != 0) {
            const auto &lane = lanes[worker];
            const uint64_t row_bytes = uint64_t{emitted} * sizeof(CalendarExecutionRow);
            cache_flush_range(
                raw + lane.rows_offset + uint64_t{row_before} * sizeof(CalendarExecutionRow),
                static_cast<size_t>(row_bytes)
            );
            uint64_t total_flushed = row_bytes;
            if (lane.diagnostics_offset != 0) {
                const uint64_t diag_bytes = uint64_t{emitted} * sizeof(CalendarRowDiagnostics);
                cache_flush_range(
                    raw + lane.diagnostics_offset + uint64_t{row_before} * sizeof(CalendarRowDiagnostics),
                    static_cast<size_t>(diag_bytes)
                );
                total_flushed += diag_bytes;
            }
            if (bytes_written != nullptr) *bytes_written += total_flushed;
        }
    }
    wmb();
    if (__atomic_add_fetch(&progress.completed_lane_workers, last - first, __ATOMIC_ACQ_REL) == header.worker_count) {
        while (__atomic_exchange_n(&progress.lane_cut_lock, uint32_t{1}, __ATOMIC_ACQ_REL) != 0)
            SPIN_WAIT_HINT();
        const uint32_t cur_active =
            static_cast<uint32_t>(__atomic_load_n(&progress.lane_cut_claim, __ATOMIC_RELAXED) >> 32);
        if (cur_active == active && __atomic_load_n(&progress.assembled_lane_cut, __ATOMIC_RELAXED) < active) {
            if (__atomic_load_n(&progress.lazy_cursor_base_cut, __ATOMIC_RELAXED) ==
                (active | PERCOUNTER_LAZY_CURSOR_ACTIVE_BIT)) {
                __atomic_store_n(&progress.lazy_cursor_base_cut, uint32_t{0}, __ATOMIC_RELAXED);
            }
            __atomic_store_n(&progress.assembled_lane_cut, active, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&progress.lane_cut_lock, uint32_t{0}, __ATOMIC_RELEASE);
        if (control != nullptr && control->graph_invocation_count != 0) {
            const auto *invocations =
                percounter_region<PercounterGraphInvocation>(control, control->graph_invocations_offset);
            const auto *order = reinterpret_cast<const uint32_t *>(raw + header.graph_order_offset);
            advance_published_calendar_graphs(control, progress, invocations, order, control->graph_invocation_count);
        }
    }
    return true;
}

inline bool calendar_graph_prepare_step(
    Runtime *runtime, PercounterControl *control, int32_t thread, uint64_t *tasks_prepared,
    uint64_t *bytes_written = nullptr, uint64_t max_steps = UINT64_MAX
) {
    const uint64_t total = control->graph_invocation_count;
    if (total == 0) return false;
    auto &progress = *percounter_region<PercounterGraphPrepare>(control, control->graph_prepare_offset);
    if (calendar_prepare_stopped(progress)) return false;
    auto *invocations = percounter_region<PercounterGraphInvocation>(control, control->graph_invocations_offset);
    const auto &header = *percounter_region<CalendarRangeHeader>(control, control->calendar_offset);
    const auto *order =
        reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(&header) + header.graph_order_offset);

    const uint64_t published = __atomic_load_n(&progress.published_step, __ATOMIC_ACQUIRE);
    const uint64_t step_cap = std::min(total, max_steps);
    const uint64_t initial_steps = calendar_initial_ready_steps(header);
    const bool urgent_first_graph = published == 0 && initial_steps != 0;
    const uint32_t initial_cut = calendar_initial_lane_cut(control, header, progress);
    const uint32_t assembled = __atomic_load_n(&progress.assembled_lane_cut, __ATOMIC_ACQUIRE);
    uint32_t required_cut = 0;
    if (max_steps <= initial_steps || assembled < initial_cut || urgent_first_graph) {
        required_cut = initial_cut;
    } else {
        const uint64_t cut_lookahead = published < 2 ? uint64_t{2} : CALENDAR_GRAPH_LOCALIZE_LOOKAHEAD;
        const uint64_t cut_steps = std::min(step_cap, published + cut_lookahead);
        required_cut = calendar_required_lane_cut(header, progress, invocations, order, cut_steps);
    }
    const uint32_t target_final_cut =
        (max_steps > initial_steps && step_cap >= total) ? calendar_full_lane_cut(header) : required_cut;
    const auto has_more_work = [&]() {
        if (calendar_prepare_stopped(progress)) return false;
        if (__atomic_load_n(&progress.assembled_lane_cut, __ATOMIC_ACQUIRE) < target_final_cut) return true;
        return __atomic_load_n(&progress.published_step, __ATOMIC_ACQUIRE) < step_cap;
    };
    if (assembled < required_cut) {
        const uint32_t lane_batch =
            published == 0 ? CALENDAR_INITIAL_LANE_WORKERS_PER_STEP : CALENDAR_LANE_WORKERS_PER_STEP;
        if (assemble_calendar_lane_cut_step(control, header, progress, required_cut, bytes_written, lane_batch))
            return has_more_work();
    }
    if (max_steps == 0 || published >= step_cap) return has_more_work();

    uint64_t bind_head = __atomic_load_n(&progress.next_bind_step, __ATOMIC_ACQUIRE);

    // All Graph readers share the initializer's relocated base, even with separate RTS packets.
    const auto *sm = static_cast<const SharedMemoryHeader *>(runtime->get_gm_sm_ptr());
    const auto *initial = sm ? sm->tasks.initial_storage : nullptr;
    const uint64_t argument_base = control->argument_base_field ? reinterpret_cast<uint64_t>(initial) : 0;
    const auto shell = [&](uint64_t id) -> ChipTaskStorage & {
        if (initial) return reinterpret_cast<CalendarTaskBinding *>(control->graph_storage_address)[id].graph;
        return reinterpret_cast<ChipTaskStorage *>(control->graph_storage_address)[id];
    };
    const auto view = graph_image_view_for_reader(*runtime);
    const auto bind_chunk = [&](uint64_t rank, PercounterGraphInvocation &inv, GraphExecution &execution,
                                const GraphImageValue &object, uint32_t task_count, uint32_t first, uint32_t last) {
        if (!graph_execution_materialize_interval(
                execution, view, object, static_cast<int32_t>(first), static_cast<int32_t>(last)
            )) {
            calendar_prepare_fail(control, progress, rank + 1, SchedulerGraphResult::INVALID_ARGUMENTS);
            return;
        }
        uint64_t id = inv.body_base + first;
        for (uint32_t local = first; local < last; ++local, ++id) {
            const auto result =
                bind_calendar_graph_task(control, header, execution, id, static_cast<int32_t>(local), argument_base);
            if (result != SchedulerGraphResult::OK) {
                calendar_prepare_fail(control, progress, rank + 1, result);
                return;
            }
        }
        const uint32_t chunk = last - first;
        if (tasks_prepared != nullptr) *tasks_prepared += chunk;
        if (__atomic_add_fetch(&inv.completed_tasks, chunk, __ATOMIC_ACQ_REL) == task_count) {
            graph_execution_publish_materialized(execution);
            if (auto *profile = calendar_graph_profile(control, rank)) {
                cache_invalidate_range(profile, sizeof(*profile));
                profile->materialize_end_cycles = get_sys_cnt_aicpu();
                cache_flush_range(profile, sizeof(*profile));
            }
            __atomic_store_n(&inv.prep_state, PERCOUNTER_GRAPH_PREP_MATERIALIZED, __ATOMIC_SEQ_CST);
            advance_published_calendar_graphs(control, progress, invocations, order, total);
        }
    };

    const uint64_t loc_tail = std::min(step_cap, __atomic_load_n(&progress.next_localize_step, __ATOMIC_ACQUIRE));
    for (uint64_t probe = bind_head; probe < loc_tail; ++probe) {
        const uint64_t rank = order[probe];
        auto &inv = invocations[rank];
        const uint32_t state = __atomic_load_n(&inv.prep_state, __ATOMIC_ACQUIRE);
        if (state == PERCOUNTER_GRAPH_PREP_UNLOCALIZED) continue;
        if (state == PERCOUNTER_GRAPH_PREP_MATERIALIZED) {
            if (probe == bind_head &&
                __atomic_compare_exchange_n(
                    &progress.next_bind_step, &bind_head, probe + 1, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE
                ))
                bind_head = probe + 1;
            continue;
        }
        auto *execution = graph_execution_from_outer_slot(shell(inv.shell_task_id).slot);
        const auto task_count = static_cast<uint32_t>(execution->task_count);
        const uint32_t claim = probe == 0 ? CALENDAR_FIRST_GRAPH_TASKS_PER_CLAIM : CALENDAR_GRAPH_TASKS_PER_CLAIM;
        const uint32_t first = __atomic_fetch_add(&inv.next_local_task, claim, __ATOMIC_RELAXED);
        if (first >= task_count) {
            if (probe == bind_head &&
                __atomic_compare_exchange_n(
                    &progress.next_bind_step, &bind_head, probe + 1, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE
                ))
                bind_head = probe + 1;
            continue;
        }
        const uint32_t last = std::min(task_count, first + claim);
        if (probe == bind_head && last >= task_count) {
            uint64_t expected = probe;
            (void)__atomic_compare_exchange_n(
                &progress.next_bind_step, &expected, probe + 1, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED
            );
        }
        GraphImageValue object{};
        if (!graph_image_decode_framed(view, execution->graph_image_offset, &object)) {
            calendar_prepare_fail(control, progress, rank + 1, SchedulerGraphResult::INVALID_ARGUMENTS);
            return false;
        }
        bind_chunk(rank, inv, *execution, object, task_count, first, last);
        return has_more_work();
    }

    uint64_t loc_step = __atomic_load_n(&progress.next_localize_step, __ATOMIC_ACQUIRE);
    const uint64_t loc_cap =
        std::min(step_cap, urgent_first_graph ? uint64_t{1} : published + CALENDAR_GRAPH_LOCALIZE_LOOKAHEAD);
    while (loc_step < loc_cap) {
        if (!__atomic_compare_exchange_n(
                &progress.next_localize_step, &loc_step, loc_step + 1, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE
            ))
            continue;
        const uint64_t rank = order[loc_step];
        auto &inv = invocations[rank];
        if (auto *profile = calendar_graph_profile(control, rank)) {
            cache_invalidate_range(profile, sizeof(*profile));
            profile->materializer_thread_id = static_cast<uint64_t>(thread);
            profile->materialize_start_cycles = get_sys_cnt_aicpu();
            cache_flush_range(profile, sizeof(*profile));
        }
        auto &outer = shell(inv.shell_task_id);
        cache_invalidate_range(&outer, sizeof(outer));
        auto *execution = graph_execution_localize(outer.slot, view, GraphArgumentStorage::KERNEL_ARGUMENTS);
        const auto *definition = percounter_region<PercounterGraphTemplate>(control, inv.template_offset);
        cache_invalidate_range(definition, sizeof(*definition));
        GraphImageValue object{};
        if (execution == nullptr || definition->task_count != inv.task_count ||
            static_cast<uint64_t>(execution->task_count) != inv.task_count ||
            !graph_image_decode_framed(view, execution->graph_image_offset, &object) ||
            !graph_execution_check_partition(*execution, view, object)) {
            calendar_prepare_fail(control, progress, rank + 1, SchedulerGraphResult::INVALID_ARGUMENTS);
            return false;
        }
        const uint32_t task_count = inv.task_count;
        const uint32_t claim = loc_step == 0 ? CALENDAR_FIRST_GRAPH_TASKS_PER_CLAIM : CALENDAR_GRAPH_TASKS_PER_CLAIM;
        const uint32_t first_end = std::min(task_count, claim);
        __atomic_store_n(&inv.next_local_task, first_end, __ATOMIC_RELAXED);
        if (first_end < task_count)
            __atomic_store_n(&inv.prep_state, PERCOUNTER_GRAPH_PREP_LOCALIZED, __ATOMIC_RELEASE);
        bind_chunk(rank, inv, *execution, object, task_count, 0, first_end);
        return has_more_work();
    }

    SPIN_WAIT_HINT();
    return has_more_work();
}

}  // namespace simpler::percounter
