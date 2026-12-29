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

#include "host_build_graph/aicpu/args_dump_service.h"
#include "calendar_graph_binding.h"
#include "aicpu/cache_maintenance.h"
#include "aicpu/device_time.h"
#include "common/device_phase.h"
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

// Invocation identity and template shape share offsets with the GM layout.
// Only prep_state and entry_boundary belong to the writable invocation records.
template <typename T>
inline const T *calendar_graph_input(const PercounterControl *control, uint64_t offset) {
    const auto *base = control->packet_graph_inputs ? reinterpret_cast<const uint8_t *>(control->packet_graph_inputs) :
                                                      reinterpret_cast<const uint8_t *>(control);
    return reinterpret_cast<const T *>(base + offset);
}

inline uint64_t calendar_graph_input_limit(const PercounterControl *control) {
    return control->packet_graph_inputs ?
               calendar_counter_inputs_offset(control->task_timing_offset, control->counters_offset) :
               control->calendar_offset;
}

inline bool calendar_invocation_storage_valid(const PercounterControl *control) {
    const auto limit = calendar_graph_input_limit(control);
    return control->packet_graph_inputs % alignof(PercounterGraphInvocation) == 0 &&
           limit <= control->calendar_offset && control->graph_invocations_offset >= sizeof(*control) &&
           calendar_span<PercounterGraphInvocation>(
               control->graph_invocations_offset, control->graph_invocation_count, limit
           );
}

inline const uint64_t *percounter_calendar_slots(const CalendarHeader &calendar) {
    return reinterpret_cast<const uint64_t *>(
        reinterpret_cast<const uint8_t *>(&calendar) + calendar.notify_slots_offset
    );
}

inline bool percounter_reset_calendar_notifications_partition(
    const CalendarHeader &calendar, int32_t thread, int32_t threads, bool *wrote_any = nullptr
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
    const PercounterControl *control, const CalendarHeader &calendar, int32_t thread, int32_t threads
) {
    if (thread < 0 || threads <= 0 || thread >= threads) return false;
    if (calendar.barrier_count == 0) return true;
    const uint64_t calendar_bytes =
        control->packet_calendar ? control->packet_calendar_bytes : calendar_capacity(control);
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

inline void percounter_reset_calendar_notifications(const CalendarHeader &calendar) {
    (void)percounter_reset_calendar_notifications_partition(calendar, 0, 1);
}

inline bool calendar_lane_output_end(const CalendarHeader &header, const CalendarLane &lane, uint64_t *end) {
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

inline bool
validate_calendar_graph_lane_layout(const CalendarHeader &header, const CalendarLane *lanes, uint32_t worker) {
    const auto &lane = lanes[worker];
    uint64_t prev_end = header.graph_output_end;
    uint64_t cur_end = 0;
    if (lane.row_count < header.boundary_count || lane.business_end > lane.row_count ||
        lane.dispatch_replica_stride == 0 || lane.dispatch_replica_stride % sizeof(CalendarDispatchLine) != 0 ||
        uint64_t{CALENDAR_DISPATCH_REPLICAS - 1} * lane.dispatch_replica_stride >= header.execution_bytes ||
        (worker > 0 && !calendar_lane_output_end(header, lanes[worker - 1], &prev_end)) ||
        lane.rows_offset < prev_end || !calendar_lane_output_end(header, lane, &cur_end) ||
        (header.prefix_offset && cur_end > header.prefix_offset))
        return false;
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

inline bool validate_calendar_graph_spans(PercounterControl *control, const CalendarHeader &header) {
    const bool valid_boundaries =
        header.boundary_count == 0 ?
            (header.boundary_arrivals_offset == 0 && header.boundary_graphs_offset == 0) :
            (header.boundary_arrivals_offset != 0 && header.boundary_graphs_offset != 0 &&
             calendar_span<uint64_t>(header.boundary_arrivals_offset, header.boundary_count, header.source_bytes) &&
             calendar_span<uint32_t>(header.boundary_graphs_offset, header.boundary_count, header.source_bytes));
    const uint32_t full_cut = (header.boundary_count << 1U) | 1U;
    const uint32_t boot_cut = header.bootstrap_lane_cut;
    const bool valid_bootstrap =
        boot_cut == 0 ||
        (header.boundary_count != 0 && (boot_cut == full_cut || ((boot_cut & 1U) == 0U && (boot_cut >> 1U) >= 1U &&
                                                                 (boot_cut >> 1U) <= header.boundary_count)));
    return calendar_completion_storage_valid(header) && header.progress_notify != 0 &&
           uint64_t{header.boundary_count} + header.worker_count <= CALENDAR_COUNT_MASK && valid_boundaries &&
           valid_bootstrap && header.graph_order_offset != 0 &&
           calendar_span<uint32_t>(header.graph_order_offset, control->graph_invocation_count, header.source_bytes) &&
           calendar_spans_valid(header) && calendar_binding_storage_valid(header, *control) &&
           calendar_invocation_storage_valid(control) && valid_calendar_graph_prepare_region(control) &&
           control->graph_storage_address != 0 && control->graph_storage_address % alignof(ChipTaskStorage) == 0;
}

inline bool validate_calendar_invocations_and_order(
    PercounterControl *control, const CalendarHeader &header, PercounterGraphPrepare *prepare
) {
    if (!calendar_invocation_storage_valid(control)) return false;
    const auto *base = reinterpret_cast<const uint8_t *>(&header);
    const auto *inputs = calendar_graph_input<PercounterGraphInvocation>(control, control->graph_invocations_offset);
    const auto limit = calendar_graph_input_limit(control);
    auto *invocations = percounter_region<PercounterGraphInvocation>(control, control->graph_invocations_offset);
    cache_invalidate_range(inputs, control->graph_invocation_count * sizeof(*inputs));
    if (control->graph_templates_offset < sizeof(*control) ||
        !calendar_span<uint8_t>(control->graph_templates_offset, control->graph_templates_bytes, limit))
        return false;
    const auto templates_end = control->graph_templates_offset + control->graph_templates_bytes;
    const uint64_t total = control->graph_invocation_count;
    // Larger orders use the invocation records as scratch until validation finishes.
    constexpr uint32_t ORDER_UNSEEN = UINT32_MAX;
    constexpr uint64_t BITMAP_CAPACITY = 4096;
    uint64_t seen_bitmap[BITMAP_CAPACITY / 64]{};
    const bool use_bitmap = total <= BITMAP_CAPACITY;
    uint64_t body_end = control->table_task_count;
    for (uint64_t rank = 0; rank < total; ++rank) {
        const auto &invocation = inputs[rank];
        if (invocation.body_base != body_end || invocation.shell_task_id >= control->graph_storage_count ||
            invocation.template_offset < control->graph_templates_offset ||
            !calendar_span<PercounterGraphTemplate>(invocation.template_offset, 1, templates_end))
            return false;
        const uint64_t task_count = invocation.task_count;
        if (task_count == 0 || task_count > SUB_TASK_MAX_NUM || body_end > control->task_count ||
            task_count > control->task_count - body_end)
            return false;
        if (!use_bitmap) invocations[rank].prep_state = ORDER_UNSEEN;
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
        } else if (invocations[rank].prep_state != ORDER_UNSEEN) {
            return false;
        }
        invocations[rank].prep_state = PERCOUNTER_GRAPH_PREP_PENDING;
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

inline bool initialize_calendar_graph_order(
    PercounterControl *control, const CalendarHeader &header, PercounterGraphPrepare *prepare
) {
    if (!validate_calendar_invocations_and_order(control, header, prepare)) return false;
    return prepare_calendar_bindings(
        *control, header, calendar_graph_input<PercounterGraphInvocation>(control, control->graph_invocations_offset),
        reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(&header) + header.graph_order_offset),
        prepare->scheduled_graph_steps
    );
}

inline void reset_calendar_graph_prepare_counters(PercounterGraphPrepare &prepare, uint32_t bootstrap_lane_cut) {
    for (auto &cursor : prepare.completion_cursors)
        cursor = 0;
    prepare.next_graph_step = 0;
    prepare.published_step = 0;
    prepare.publish_lock = 0;
    prepare.lane_cut_claim = uint64_t{bootstrap_lane_cut} << 32;
    prepare.assembled_lane_cut = bootstrap_lane_cut;
    prepare.completed_lane_workers = 0;
    prepare.lane_cut_lock = 0;
    prepare.error = 0;
    prepare.error_claim = 0;
    prepare.error_invocation = 0;
    prepare.aborted = 0;
    prepare.test_hold_waiter_observed = 0;
}

inline bool prepare_calendar_graph_lane_slice(
    uint8_t *execution, const CalendarHeader &header, const CalendarLane *lanes, PercounterGraphPrepare &prepare,
    uint32_t worker_lo, uint32_t worker_hi, uint64_t *bytes_written = nullptr
) {
    const uint32_t cut = header.bootstrap_lane_cut;
    const auto *source = reinterpret_cast<const uint8_t *>(&header);
    for (uint32_t worker = worker_lo; worker < worker_hi; ++worker) {
        if (!validate_calendar_graph_lane_layout(header, lanes, worker)) return false;
        auto &cursor = prepare.lane_cursors[worker];
        cursor = {};
        if (!cut) continue;
        if (!assemble_calendar_lane_segment(execution, header, worker, cut >> 1U, cut & 1U, cursor, source))
            return false;
        const auto &lane = lanes[worker];
        const size_t rows = cursor.row_cursor;
        cache_flush_range(execution + lane.rows_offset, rows * sizeof(CalendarExecutionRow));
        if (lane.diagnostics_offset)
            cache_flush_range(execution + lane.diagnostics_offset, rows * sizeof(CalendarRowDiagnostics));
        if (bytes_written)
            *bytes_written +=
                rows * (sizeof(CalendarExecutionRow) + (lane.diagnostics_offset ? sizeof(CalendarRowDiagnostics) : 0));
    }
    return true;
}

inline void begin_calendar_graph_bootstrap(PercounterGraphPrepare &prepare, const CalendarHeader &header) {
    reset_calendar_graph_prepare_counters(prepare, 0);
    // Bootstrap partitions own all lanes up to the first cut. Graph owners
    // may prepare tasks concurrently, but cannot claim or publish these rows.
    if (header.bootstrap_lane_cut)
        prepare.lane_cut_claim = (uint64_t{header.bootstrap_lane_cut} << 32) | header.worker_count;
}

inline bool validate_calendar_graph_header(const Runtime *runtime, PercounterControl *control) {
    if (runtime == nullptr || control == nullptr || control->graph_invocation_count == 0 ||
        control->args_dump_offset != 0)
        return false;
    const uint64_t offset = control->calendar_offset;
    if (offset < sizeof(*control) || offset % alignof(CalendarHeader) != 0 || offset > control->image_bytes ||
        sizeof(CalendarHeader) > control->image_bytes - offset)
        return false;
    if (control->packet_calendar && control->packet_calendar_bytes < sizeof(CalendarHeader)) return false;
    const auto &header = *calendar_header_at(control);
    cache_invalidate_range(&header, sizeof(header));
    if (header.worker_count == 0 || header.worker_count != static_cast<uint32_t>(runtime->get_worker_count()) ||
        header.worker_count % PLATFORM_CORES_PER_BLOCKDIM != 0 || header.worker_count > PLATFORM_MAX_CORES ||
        header.worker_count > SCHEDULER_WORKER_CAPACITY || header.source_bytes < sizeof(header) ||
        header.execution_bytes < header.source_bytes ||
        !calendar_sample_region(control->calendar_sample_base, header.sample_bytes) ||
        (control->packet_calendar && header.source_bytes > control->packet_calendar_bytes) ||
        !calendar_span<uint8_t>(offset, header.execution_bytes, control->image_bytes) ||
        !calendar_span<CalendarLane>(header.lanes_offset, header.worker_count, header.source_bytes) ||
        !calendar_span<uint64_t>(header.notify_slots_offset, header.notify_slots_count, header.source_bytes) ||
        !validate_calendar_graph_spans(control, header) || header.notify_slots_count == 0)
        return false;
    const auto *last_slot = &percounter_calendar_slots(header)[header.notify_slots_count - 1];
    cache_invalidate_range(last_slot, sizeof(*last_slot));
    if (*last_slot != header.progress_notify) return false;

    auto *prepare = percounter_region<PercounterGraphPrepare>(control, control->graph_prepare_offset);
    cache_invalidate_range(prepare, offsetof(PercounterGraphPrepare, cluster_ready));
    prepare->scheduled_graph_steps = 0;
    begin_calendar_graph_bootstrap(*prepare, header);
    cache_flush_range(prepare, offsetof(PercounterGraphPrepare, lane_cursors));
    return true;
}

inline void advance_published_calendar_graphs(
    PercounterControl *control, PercounterGraphPrepare &progress, const PercounterGraphInvocation *invocations,
    const uint32_t *order, uint64_t total
);

inline bool prepare_calendar_graph_bootstrap_partition(
    PercounterControl *control, int32_t tidx, int32_t nthreads, bool *orders_ready = nullptr,
    uint64_t *bytes_written = nullptr
) {
    if (tidx < 0 || nthreads <= 0 || tidx >= nthreads) return false;
    const auto &header = *calendar_header_at(control);
    const auto *base = reinterpret_cast<const uint8_t *>(&header);
    auto *prepare = percounter_region<PercounterGraphPrepare>(control, control->graph_prepare_offset);
    const bool split_order_worker = nthreads >= 3;
    const bool has_prefix = header.bootstrap_lane_cut != 0;
    const auto finish = [&]() {
        if (tidx + 1 == nthreads) {
            if (has_prefix) {
                for (uint32_t cluster = 0; cluster < SCHEDULER_CLUSTER_CAPACITY; ++cluster)
                    prepare->cluster_ready[cluster].state = 0;
            }
            if (!initialize_calendar_graph_order(control, header, prepare)) return false;
            if (has_prefix && orders_ready) *orders_ready = true;
        }
        wmb();
        // Count successful partitions, including the order worker. The next
        // cut resets this counter before distributing individual lanes.
        if (has_prefix && __atomic_add_fetch(&prepare->completed_lane_workers, 1U, __ATOMIC_ACQ_REL) ==
                              static_cast<uint32_t>(nthreads)) {
            __atomic_store_n(&prepare->assembled_lane_cut, header.bootstrap_lane_cut, __ATOMIC_RELEASE);
            if (header.initial_graph_invocation) {
                advance_published_calendar_graphs(
                    control, *prepare,
                    percounter_region<PercounterGraphInvocation>(control, control->graph_invocations_offset),
                    reinterpret_cast<const uint32_t *>(base + header.graph_order_offset),
                    control->graph_invocation_count
                );
            }
        }
        return true;
    };
    if (split_order_worker && tidx + 1 == nthreads) return finish();
    const int32_t lane_workers = split_order_worker ? nthreads - 1 : nthreads;
    auto *raw = calendar_execution_at(control);
    const auto *lanes = reinterpret_cast<const CalendarLane *>(base + header.lanes_offset);
    cache_invalidate_range(lanes, uint64_t{header.worker_count} * sizeof(*lanes));

    if (!has_prefix) {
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
    return prepare_calendar_graph_lane_slice(raw, header, lanes, *prepare, worker_lo, worker_hi, bytes_written) &&
           validate_calendar_barrier_table_partition(control, header, tidx, lane_workers) &&
           percounter_reset_calendar_notifications_partition(header, tidx, lane_workers) && finish();
}

inline bool validate_calendar_assembly(
    PercounterControl *control, const CalendarHeader &header, uint64_t *bytes_written = nullptr
) {
    if (header.worker_count > PLATFORM_MAX_CORES || header.worker_count > SCHEDULER_WORKER_CAPACITY ||
        header.source_bytes < sizeof(header) || header.execution_bytes < header.source_bytes ||
        header.execution_bytes > calendar_capacity(control) ||
        !calendar_sample_region(control->calendar_sample_base, header.sample_bytes) ||
        !calendar_span<CalendarLane>(header.lanes_offset, header.worker_count, header.source_bytes))
        return false;
    if (control->graph_invocation_count == 0) {
        if (control->packet_calendar && (header.has_deferred_tasks || header.sample_bytes)) return false;
        return header.boundary_count == 0 && header.boundary_graphs_offset == 0 && header.graph_order_offset == 0 &&
               header.initial_graph_invocation == 0 && header.bootstrap_lane_cut == 0 && header.progress_notify == 0 &&
               header.source_bytes == header.execution_bytes;
    }

    if (control->packet_calendar && header.source_bytes > control->packet_calendar_bytes) return false;
    if (!validate_calendar_graph_spans(control, header)) return false;

    const auto *base = reinterpret_cast<const uint8_t *>(&header);
    auto *raw = calendar_execution_at(control);
    cache_invalidate_range(base, header.source_bytes);
    const auto *lanes = reinterpret_cast<const CalendarLane *>(base + header.lanes_offset);
    auto *prepare = percounter_region<PercounterGraphPrepare>(control, control->graph_prepare_offset);
    cache_invalidate_range(prepare, sizeof(*prepare));
    if (!prepare_calendar_graph_lane_slice(raw, header, lanes, *prepare, 0, header.worker_count, bytes_written) ||
        !initialize_calendar_graph_order(control, header, prepare))
        return false;
    reset_calendar_graph_prepare_counters(*prepare, header.bootstrap_lane_cut);
    for (uint32_t cluster = 0; cluster < SCHEDULER_CLUSTER_CAPACITY; ++cluster)
        prepare->cluster_ready[cluster].state = 0;
    cache_flush_range(prepare, sizeof(*prepare));
    return true;
}

// Graph source rows live in the launch packet. Only waits patched during assembly
// and the optional PMU outputs occupy writable regions of the source layout.
inline bool initialize_graph_outputs(const CalendarLaunch &launch, const CalendarHeader &header, uint8_t *execution) {
    const auto *source = reinterpret_cast<const uint8_t *>(&header);
    const uint64_t bytes = header.source_bytes;
    const auto initialize = [&](uint64_t offset, uint64_t size) {
        cache_invalidate_range(source + offset, size);
        std::memcpy(execution + offset, source + offset, size);
        cache_flush_range(execution + offset, size);
    };
    if (launch.auxiliary_bytes) {
        if (!calendar_span<uint8_t>(launch.auxiliary_offset, launch.auxiliary_bytes, bytes)) return false;
        initialize(launch.auxiliary_offset, launch.auxiliary_bytes);
    }
#if defined(__CPU_SIM)
    if (header.boundary_count) {
        if (!calendar_span<uint64_t>(header.boundary_arrivals_offset, header.boundary_count, bytes)) return false;
        initialize(header.boundary_arrivals_offset, header.boundary_count * sizeof(uint64_t));
    }
#endif
    if (!launch.has_pmu) return true;
    if (!calendar_span<CalendarSpanRecord>(header.span_offset, header.span_count, bytes)) return false;
    const auto *spans = reinterpret_cast<const CalendarSpanRecord *>(source + header.span_offset);
    cache_invalidate_range(spans, header.span_count * sizeof(*spans));
    for (uint32_t i = 0; i < header.span_count; ++i) {
        const auto &span = spans[i];
        if (span.pmu_offset) {
            if (!calendar_span<CalendarPmuCell>(span.pmu_offset, span.row_count, bytes)) return false;
            initialize(span.pmu_offset, span.row_count * sizeof(CalendarPmuCell));
        }
    }
    return true;
}

// Outer tasks have independent atomic sectors. Body counters belong to their
// Graph materializer. Neither range can inherit the previous launch's state.
inline void initialize_calendar_counters(PercounterControl *control, uint64_t begin, uint64_t end) {
    if (begin >= end) return;
    const auto *inputs = reinterpret_cast<const CalendarCounterInput *>(control->packet_counter_inputs);
    auto *counters = percounter_region<PercounterCounter>(control, control->counters_offset);
    cache_invalidate_range(inputs + begin, (end - begin) * sizeof(*inputs));
    for (uint64_t i = begin; i < end; ++i) {
        auto &out = counters[i];
        out.completion_notify_address = inputs[i].completion_notify_address;
        out.completion_notify_target = inputs[i].completion_notify_target;
        out.calendar_defer_bit = inputs[i].calendar_defer_bit;
        out.calendar_defer_head = 0;
        out.calendar_barrier_defer_pending = 0;
        out.calendar_predicate_decision = 0;
#if defined(__CPU_SIM)
        out.calendar_barrier_sim_arrived = 0;
        out.calendar_barrier_sim_entered = 0;
#endif
    }
    cache_flush_range(counters + begin, (end - begin) * sizeof(*counters));
}

inline bool
bind_graph_calendar_launch(const CalendarLaunch &launch, uint64_t bytes, uint64_t count, PercounterControl *control) {
    const uint64_t state = CalendarLaunch::state_offset(launch.calendar_bytes);
    if (launch.sink_count || launch.calendar_bytes < sizeof(CalendarHeader) || launch.calendar_bytes > UINT32_MAX ||
        launch.state_bytes < sizeof(*control) || !calendar_span<uint8_t>(state, launch.state_bytes, bytes) ||
        launch.workspace_bytes < sizeof(*control))
        return false;

    const auto *source = reinterpret_cast<const CalendarHeader *>(&launch + 1);
    cache_invalidate_range(source, sizeof(*source));
    if (source->source_bytes != launch.calendar_bytes || source->execution_bytes < source->source_bytes) return false;

    // The packet can have only 64-byte alignment. Only the shared control
    // block needs its writable, 128-byte-aligned representation before binding.
    const auto *seed = reinterpret_cast<const uint8_t *>(&launch) + state;
    cache_invalidate_range(seed, sizeof(*control));
    std::memcpy(control, seed, sizeof(*control));
    const uint64_t inputs = calendar_counter_inputs_offset(control->task_timing_offset, control->counters_offset);
    if (control->image_bytes != launch.workspace_bytes || control->table_task_count != count ||
        control->graph_invocation_count == 0 || control->graph_invocation_count > count || inputs < sizeof(*control) ||
        inputs > control->counters_offset || control->task_count < count ||
        !calendar_span<CalendarCounterInput>(inputs, count, launch.state_bytes) ||
        launch.state_bytes - inputs != count * sizeof(CalendarCounterInput) ||
        !valid_calendar_graph_prepare_region(control) ||
        !calendar_span<PercounterCounter>(
            control->counters_offset, control->task_count, control->graph_prepare_offset
        ) ||
        !calendar_span<uint8_t>(control->calendar_offset, source->execution_bytes, control->image_bytes) ||
        control->async_groups_offset != launch.async_groups_offset ||
        control->fallback_argument_words != launch.fallback_argument_words ||
        control->async_entries_offset != launch.async_entries_offset)
        return false;
    if (control->task_timing_offset) {
        const uint64_t slots = uint64_t{source->worker_count} * NUM_TASK_TIMING_SLOTS;
        if (source->worker_count == 0 || source->worker_count > SCHEDULER_WORKER_CAPACITY ||
            !calendar_span<TaskTimingRecord>(inputs, slots, control->counters_offset))
            return false;
        auto *timing = percounter_region<TaskTimingRecord>(control, inputs);
        std::fill_n(timing, slots, TaskTimingRecord{kPhaseUnset, 0});
        cache_flush_range(timing, slots * sizeof(*timing));
    }
    control->packet_calendar = reinterpret_cast<uint64_t>(source);
    control->packet_calendar_bytes = launch.calendar_bytes;
    control->packet_graph_inputs = reinterpret_cast<uint64_t>(seed);
    control->packet_counter_inputs = reinterpret_cast<uint64_t>(seed + inputs);
    cache_flush_range(control, sizeof(*control));
    return initialize_graph_outputs(launch, *source, calendar_execution_at(control));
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
    if (workers > SCHEDULER_WORKER_CAPACITY || workers == 0 || launch->calendar_bytes < sizeof(CalendarHeader) ||
        !calendar_span<uint8_t>(rows, launch->calendar_bytes, bytes - offset) ||
        launch->async_groups_offset < sizeof(*control) ||
        !calendar_span<pto2::resident::AsyncGroupData>(
            launch->async_groups_offset, workers, launch->async_entries_offset
        ) ||
        !calendar_span<DeferredCompletionEntry>(
            launch->async_entries_offset, workers * PERCOUNTER_ASYNC_CAPACITY, launch->workspace_bytes
        ))
        return false;

    if (launch->state_bytes) return bind_graph_calendar_launch(*launch, bytes - offset, count, control);
    *control = PercounterControl{};
    control->task_count = control->table_task_count = control->graph_storage_count = count;
    control->graph_storage_address = reinterpret_cast<uint64_t>(header + 1);
    control->argument_base_field = launch->argument_base_field;
    control->fallback_argument_words = launch->fallback_argument_words;
    control->mix_task_count = launch->mix_task_count;
    control->requires_mix_init = runtime->dev.scheduler_bootstrap.packet_requires_mix_init;
    std::copy_n(launch->max_sync_blocks, 3, control->max_sync_blocks);
    control->image_bytes = launch->workspace_bytes;
    control->async_groups_offset = launch->async_groups_offset;
    control->async_entries_offset = launch->async_entries_offset;
    control->sink_count = launch->sink_count;
    control->packet_sinks = reinterpret_cast<uint64_t>(launch + 1);
    control->packet_calendar = reinterpret_cast<uint64_t>(base + rows);
    control->packet_calendar_bytes = launch->calendar_bytes;
    cache_flush_range(control, sizeof(*control));
    return true;
}

inline bool validate_calendar_static_header(const Runtime *runtime, PercounterControl *control) {
    if (runtime == nullptr || control == nullptr || control->graph_invocation_count != 0 ||
        calendar_capacity(control) < sizeof(CalendarHeader))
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
    PercounterControl *control, CalendarGraphWriter &writer, GraphExecution &execution, uint32_t local,
    uint64_t argument_base, const uint64_t *&next_entry, const uint64_t *entries_end
) {
    const auto &child = execution.task_at(local);
    const auto &payload = child.payload;
    auto *args = execution.kernel_arguments(local);
    const auto tensors = static_cast<uint32_t>(payload.tensor_count);
    const auto scalars = static_cast<uint32_t>(payload.scalar_count);
    if (!args || tensors > MAX_TENSOR_ARGS || scalars > MAX_SCALAR_ARGS) return SchedulerGraphResult::INVALID_ARGUMENTS;
    if (control->args_dump_offset != 0 &&
        !bind_calendar_args_dump_child(
            percounter_region<void>(control, control->args_dump_offset), writer.task_base + local, child, &execution,
            execution.outer_slot->to_descriptor().graph_execution_bytes
        ))
        return SchedulerGraphResult::INVALID_ARGUMENTS;
    const auto original = reinterpret_cast<uint64_t>(args);
    const auto *descriptors = tensors ? payload.tensor_data() : nullptr;
    const auto distance = tensors ? original - reinterpret_cast<uint64_t>(descriptors) : 0;
    if (distance > UINT32_MAX) return SchedulerGraphResult::INVALID_ARGUMENTS;
    const auto prefetch = calendar_argument_prefetch(tensors, scalars, static_cast<uint32_t>(distance));
    const bool active = !child.slot.active_mask.is_empty();
    // The Host verified the aggregate dimensions. Check each mapped task
    // against its concrete payload as the owner writes it, before Ready.
    const auto &mapped = writer.task(local);
    const auto &slot = child.slot;
    if (mapped.mask != slot.active_mask.raw() || mapped.rows != (active ? slot.total_required_subtasks : 1) ||
        mapped.sync_start != slot.task_attrs.requires_sync_start() ||
        (mapped.predicate != 0) != slot.task_attrs.has_predicate() ||
        ((mapped.may_defer & CALENDAR_MAY_DEFER) != 0) != slot.may_defer ||
        (active && mapped.timing_slot != slot.task_attrs.timing_slot()))
        return SchedulerGraphResult::INVALID_ARGUMENTS;
    uint64_t first_copy_address = 0;
    if (active && !calendar_copy_arguments(
                      reinterpret_cast<uint8_t *>(writer.graph.argument_base), writer.graph.argument_base,
                      writer.graph.argument_bytes, writer.copied, payload, first_copy_address
                  ))
        return SchedulerGraphResult::INVALID_ARGUMENTS;
    const auto copies = first_copy_address ? first_copy_address - argument_base : 0;
    auto status = SchedulerGraphResult::INVALID_ARGUMENTS;
    const auto resolve = [&](uint32_t role, uint32_t &kernel, uint64_t &entry) {
        if (!active) return true;
        kernel = static_cast<uint32_t>(child.task.kernel_id[role]);
        if (kernel >= CHIP_MAX_FUNC_ID || next_entry == entries_end || !*next_entry) {
            status = SchedulerGraphResult::INVALID_CALLABLE;
            return false;
        }
        entry = *next_entry++;
        return true;
    };
    // Coherent GM writes become visible together at the owner's release publication.
    return writer.write_task(
               local, reinterpret_cast<uint64_t>(&payload.predicate) - argument_base,
               active ? original - argument_base : 0, copies, prefetch, resolve
           ) ?
               SchedulerGraphResult::OK :
               status;
}

inline constexpr uint64_t CALENDAR_GRAPH_LOOKAHEAD = 8;
inline constexpr uint32_t CALENDAR_INITIAL_LANE_WORKERS_PER_STEP = 4;
inline constexpr uint32_t CALENDAR_LANE_WORKERS_PER_STEP = 8;

inline uint64_t calendar_initial_ready_steps(const CalendarHeader &header) {
    return header.initial_graph_invocation != 0 ? 1 : 0;
}

inline uint32_t calendar_full_lane_cut(const CalendarHeader &header) { return (header.boundary_count << 1U) | 1U; }

inline uint32_t calendar_required_lane_cut(
    const CalendarHeader &header, const PercounterGraphPrepare &progress, const PercounterGraphInvocation *invocations,
    const uint32_t *order, uint64_t step_count
) {
    if (step_count >= progress.scheduled_graph_steps) return calendar_full_lane_cut(header);
    return invocations[order[step_count]].entry_boundary << 1U;
}

inline uint32_t calendar_initial_lane_cut(
    PercounterControl *control, const CalendarHeader &header, const PercounterGraphPrepare &progress
) {
    const auto *invocations = percounter_region<PercounterGraphInvocation>(control, control->graph_invocations_offset);
    const auto *order =
        reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(&header) + header.graph_order_offset);
    return calendar_required_lane_cut(header, progress, invocations, order, calendar_initial_ready_steps(header));
}

inline bool
calendar_start_ready(PercounterControl *control, const CalendarHeader &header, const PercounterGraphPrepare &progress) {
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
    const auto &header = *calendar_header_at(control);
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

inline bool assemble_calendar_lane_cut_step(
    PercounterControl *control, const CalendarHeader &header, PercounterGraphPrepare &progress, uint32_t target_cut,
    uint64_t *bytes_written = nullptr, uint32_t batch = CALENDAR_LANE_WORKERS_PER_STEP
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

    const auto *source = reinterpret_cast<const uint8_t *>(&header);
    auto *raw = control ? calendar_execution_at(control) : const_cast<uint8_t *>(source);
    const auto *lanes = reinterpret_cast<const CalendarLane *>(source + header.lanes_offset);
    const uint32_t cut_boundary = active >> 1U;
    const bool finish_lane = (active & 1U) != 0U;
    for (uint32_t worker = first; worker < last; ++worker) {
        auto &cursor = progress.lane_cursors[worker];
        const uint32_t row_before = cursor.row_cursor;
        if (!assemble_calendar_lane_segment(raw, header, worker, cut_boundary, finish_lane, cursor, source)) {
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
            __atomic_store_n(&progress.assembled_lane_cut, active, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&progress.lane_cut_lock, uint32_t{0}, __ATOMIC_RELEASE);
        if (control != nullptr && control->graph_invocation_count != 0) {
            const auto *invocations =
                percounter_region<PercounterGraphInvocation>(control, control->graph_invocations_offset);
            const auto *order = reinterpret_cast<const uint32_t *>(source + header.graph_order_offset);
            advance_published_calendar_graphs(control, progress, invocations, order, control->graph_invocation_count);
        }
    }
    return true;
}

enum class CalendarPreparePhase { STARTUP, RUN };

inline bool valid_packet_pool_span(
    uintptr_t pool_base, uint64_t pool_bytes, const void *ptr, int32_t count, size_t elem_size, size_t alignment
) {
    if (count < 0) return false;
    if (count == 0) return true;
    if (ptr == nullptr) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    if (addr % alignment != 0 || addr < pool_base || addr - pool_base > pool_bytes) return false;
    return static_cast<uint64_t>(count) <= (pool_bytes - (addr - pool_base)) / elem_size;
}

// bind_packet_arguments validates the task table before any owner starts.
// An appended Calendar and its seed are outside the argument pools.
inline bool bind_relocated_graph_shell(
    const Runtime *runtime, const ChipTaskStorage *initial, ChipTaskStorage &binding, uint64_t shell_task_id
) {
    const auto &source = initial[shell_task_id];
    cache_invalidate_range(&source, sizeof(source));
    const auto &payload = source.payload;
    if (source.slot.task_kind != TaskKind::GRAPH || payload.image_arguments != nullptr) return false;
    const uint64_t task_bytes = static_cast<uint64_t>(runtime->dev.host_total_tasks) * sizeof(ChipTaskStorage);
    const uintptr_t pool_base = reinterpret_cast<uintptr_t>(initial) + task_bytes;
    const uint64_t calendar = runtime->dev.scheduler_bootstrap.packet_calendar_offset;
    const uint64_t end = calendar ? calendar : runtime->dev.sm_image_bytes;
    const uint64_t pool_bytes = end - sizeof(SharedMemoryHeader) - task_bytes;
    if (!valid_packet_pool_span(
            pool_base, pool_bytes, payload.tensor_data(), payload.tensor_count, sizeof(simpler::hbg::Tensor),
            alignof(simpler::hbg::Tensor)
        ) ||
        !valid_packet_pool_span(
            pool_base, pool_bytes, payload.scalar_data(), payload.scalar_count, sizeof(uint64_t), alignof(uint64_t)
        ))
        return false;
    if (payload.tensor_count != 0)
        cache_invalidate_range(
            payload.tensor_data(), static_cast<size_t>(payload.tensor_count) * sizeof(simpler::hbg::Tensor)
        );
    if (payload.scalar_count != 0)
        cache_invalidate_range(payload.scalar_data(), static_cast<size_t>(payload.scalar_count) * sizeof(uint64_t));
    bind_calendar_graph_shell(binding, source);
    return true;
}

inline bool calendar_graph_prepare_step(
    Runtime *runtime, PercounterControl *control, int32_t thread, uint64_t *tasks_prepared,
    uint64_t *bytes_written = nullptr, CalendarPreparePhase phase = CalendarPreparePhase::RUN
) {
    const uint64_t total = control->graph_invocation_count;
    if (total == 0) return false;
    auto &progress = *percounter_region<PercounterGraphPrepare>(control, control->graph_prepare_offset);
    if (calendar_prepare_stopped(progress)) return false;
    auto *invocations = percounter_region<PercounterGraphInvocation>(control, control->graph_invocations_offset);
    const auto &header = *calendar_header_at(control);
    const auto *order =
        reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(&header) + header.graph_order_offset);

    const uint64_t published = __atomic_load_n(&progress.published_step, __ATOMIC_ACQUIRE);
    const uint64_t initial_steps = calendar_initial_ready_steps(header);
    const bool startup = phase == CalendarPreparePhase::STARTUP;
    const uint64_t step_cap = startup ? initial_steps : total;
    const bool urgent_first_graph = published == 0 && initial_steps != 0;
    const uint32_t initial_cut = calendar_initial_lane_cut(control, header, progress);
    const uint32_t assembled = __atomic_load_n(&progress.assembled_lane_cut, __ATOMIC_ACQUIRE);
    uint32_t required_cut = 0;
    if (startup || assembled < initial_cut || urgent_first_graph) {
        required_cut = initial_cut;
    } else {
        const uint64_t cut_lookahead = published < 2 ? uint64_t{2} : CALENDAR_GRAPH_LOOKAHEAD;
        const uint64_t cut_steps = std::min(step_cap, published + cut_lookahead);
        required_cut = calendar_required_lane_cut(header, progress, invocations, order, cut_steps);
    }
    const uint32_t target_final_cut = startup ? initial_cut : calendar_full_lane_cut(header);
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
    if (published >= step_cap) return has_more_work();

    const uint64_t claim_limit =
        std::min(step_cap, urgent_first_graph ? uint64_t{1} : published + CALENDAR_GRAPH_LOOKAHEAD);
    uint64_t step = __atomic_load_n(&progress.next_graph_step, __ATOMIC_ACQUIRE);
    while (step < claim_limit && !calendar_prepare_stopped(progress)) {
        if (!__atomic_compare_exchange_n(
                &progress.next_graph_step, &step, step + 1, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE
            ))
            continue;
        const uint64_t rank = order[step];
        const auto &inv =
            calendar_graph_input<PercounterGraphInvocation>(control, control->graph_invocations_offset)[rank];
        auto *profile = calendar_graph_profile(control, rank);
        if (profile != nullptr) {
            cache_invalidate_range(profile, sizeof(*profile));
            profile->materializer_thread_id = static_cast<uint64_t>(thread);
            profile->prefix_ticks = 0;
            profile->completion_relocate_ticks = 0;
            profile->task_bind_ticks = 0;
            profile->materialize_start_cycles = get_sys_cnt_aicpu();
            cache_flush_range(profile, sizeof(*profile));
        }

        auto *counters = percounter_region<PercounterCounter>(control, control->counters_offset);
        const bool scheduled = step < progress.scheduled_graph_steps;
        if (inv.body_base > control->task_count || inv.task_count > control->task_count - inv.body_base ||
            !calendar_span<PercounterCounter>(
                control->counters_offset, control->task_count, control->calendar_offset
            )) {
            calendar_prepare_fail(control, progress, rank + 1, SchedulerGraphResult::INVALID_ARGUMENTS);
            return false;
        }
        std::memset(counters + inv.body_base, 0, inv.task_count * sizeof(PercounterCounter));
        if (header.completion_slots && scheduled) {
            const uint32_t next = step + 1 < progress.scheduled_graph_steps ?
                                      invocations[order[step + 1]].entry_boundary :
                                      header.boundary_count + 1;
            if (thread < 0 || thread >= PLATFORM_MAX_AICPU_THREADS ||
                !relocate_calendar_completion(
                    header, counters, control->task_count, thread, progress.completion_cursors[thread],
                    invocations[rank].entry_boundary, next, profile, calendar_execution_at(control)
                )) {
                calendar_prepare_fail(control, progress, rank + 1, SchedulerGraphResult::INVALID_ARGUMENTS);
                return false;
            }
        }
        // The initializer's relocated base is shared even with separate RTS packets.
        const auto *sm = static_cast<const SharedMemoryHeader *>(runtime->get_gm_sm_ptr());
        const auto *initial = sm ? sm->tasks.initial_storage : nullptr;
        const uint64_t argument_base = control->argument_base_field ? reinterpret_cast<uint64_t>(initial) : 0;
        // Launch packets store only the shells in invocation order. The original
        // task id still names the immutable source and the non-packet task table.
        auto *storage = reinterpret_cast<ChipTaskStorage *>(control->graph_storage_address);
        auto &outer = storage[initial ? rank : inv.shell_task_id];
        const bool bind_shell = initial && control->argument_base_field && !control->args_dump_offset;
        if (!bind_shell) cache_invalidate_range(&outer, sizeof(outer));
        if ((bind_shell && !bind_relocated_graph_shell(runtime, initial, outer, inv.shell_task_id)) ||
            (initial && !bind_shell && outer.payload.image_arguments != &initial[inv.shell_task_id].payload)) {
            calendar_prepare_fail(control, progress, rank + 1, SchedulerGraphResult::INVALID_ARGUMENTS);
            return false;
        }
        const auto view = graph_image_view_for_reader(*runtime);
        auto *execution = graph_execution_localize(outer.slot, view, GraphArgumentStorage::KERNEL_ARGUMENTS);
        const auto start = control->graph_templates_offset;
        const auto bytes = control->graph_templates_bytes;
        if (start < sizeof(*control) || !calendar_span<uint8_t>(start, bytes, calendar_graph_input_limit(control)) ||
            inv.template_offset < start ||
            !calendar_span<PercounterGraphTemplate>(inv.template_offset, 1, start + bytes)) {
            calendar_prepare_fail(control, progress, rank + 1, SchedulerGraphResult::INVALID_ARGUMENTS);
            return false;
        }
        const auto *definition = calendar_graph_input<PercounterGraphTemplate>(control, inv.template_offset);
        cache_invalidate_range(definition, sizeof(*definition));
        if (execution == nullptr || definition->task_count != inv.task_count ||
            definition->entry_count > inv.task_count * PLATFORM_CORES_PER_BLOCKDIM ||
            !calendar_span<uint64_t>(
                inv.template_offset + sizeof(*definition), definition->entry_count, start + bytes
            ) ||
            static_cast<uint64_t>(execution->task_count) != inv.task_count ||
            !graph_execution_materialize_body(*execution, view)) {
            calendar_prepare_fail(control, progress, rank + 1, SchedulerGraphResult::INVALID_ARGUMENTS);
            return false;
        }
        if (scheduled) {
            const auto bind_start = profile ? get_sys_cnt_aicpu() : 0;
            const auto &graph = calendar_graph_binding(header, rank);
            auto *base = calendar_execution_at(control);
            const auto *incoming =
                header.completion_slots && !header.split_chains ?
                    reinterpret_cast<const uint32_t *>(
                        base + header.prefix_offset +
                        static_cast<uint64_t>(thread) * calendar_prefix_stride(header.completion_slots)
                    ) + header.completion_slots +
                        1 :
                    nullptr;
            CalendarGraphWriter writer{
                header, graph, base, counters + inv.body_base, static_cast<uint32_t>(inv.body_base), incoming
            };
            const auto *entry = reinterpret_cast<const uint64_t *>(definition + 1);
            const auto *entries_end = entry + definition->entry_count;
            for (uint32_t local = 0; local < inv.task_count; ++local) {
                const auto result =
                    bind_calendar_graph_task(control, writer, *execution, local, argument_base, entry, entries_end);
                if (result != SchedulerGraphResult::OK) {
                    calendar_prepare_fail(control, progress, rank + 1, result);
                    return false;
                }
            }
            if (entry != entries_end || !writer.write_exits()) {
                calendar_prepare_fail(control, progress, rank + 1, SchedulerGraphResult::INVALID_ARGUMENTS);
                return false;
            }
            if (profile) profile->task_bind_ticks = get_sys_cnt_aicpu() - bind_start;
        }
        if (tasks_prepared != nullptr) *tasks_prepared += inv.task_count;
        graph_execution_publish_materialized(*execution);
        if (profile != nullptr) {
            profile->materialize_end_cycles = get_sys_cnt_aicpu();
            cache_flush_range(profile, sizeof(*profile));
        }
        // Another worker can advance Ready on our behalf. Complete this
        // owner's GM writes before handing the invocation to that publisher.
        wmb();
        __atomic_store_n(&invocations[rank].prep_state, PERCOUNTER_GRAPH_PREP_MATERIALIZED, __ATOMIC_SEQ_CST);
        advance_published_calendar_graphs(control, progress, invocations, order, total);
        return has_more_work();
    }

    SPIN_WAIT_HINT();
    return has_more_work();
}

}  // namespace simpler::percounter
