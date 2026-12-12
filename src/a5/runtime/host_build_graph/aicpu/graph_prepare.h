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
#include "scheduler/calendar_wire.h"
#include "scheduler/wire_types.h"
#include "scheduler/scheduler_graph.h"

namespace simpler::percounter {

template <typename T>
inline T *percounter_region(PercounterControl *control, uint64_t offset) {
    return reinterpret_cast<T *>(reinterpret_cast<uint8_t *>(control) + offset);
}

template <typename T>
inline bool calendar_span(uint64_t offset, uint64_t count, uint64_t bytes) {
    return offset % alignof(T) == 0 && offset <= bytes && count <= (bytes - offset) / sizeof(T);
}

inline constexpr uint64_t kSmallShellTaskLimit = 32;

inline bool validate_calendar_assembly(
    PercounterControl *control, const CalendarRangeHeader &header, bool &has_large_graph_invocations
) {
    has_large_graph_invocations = false;
    if (header.worker_count > PLATFORM_MAX_CORES || header.source_bytes < sizeof(header) ||
        header.execution_bytes < header.source_bytes ||
        !calendar_span<uint8_t>(control->calendar_offset, header.execution_bytes, control->image_bytes) ||
        !calendar_span<CalendarLane>(header.lanes_offset, header.worker_count, header.source_bytes))
        return false;
    if (control->graph_invocation_count == 0)
        return header.boundary_count == 0 && header.source_bytes == header.execution_bytes;

    if (header.boundary_count == 0 || header.progress_notify == 0 ||
        uint64_t{header.boundary_count} + header.worker_count > CALENDAR_COUNT_MASK ||
        !calendar_span<uint64_t>(header.boundary_arrivals_offset, header.boundary_count, header.source_bytes) ||
        !calendar_span<uint32_t>(header.worker_index_offset, header.worker_count + 1, header.source_bytes) ||
        !calendar_span<CalendarRange>(header.range_offset, header.range_count, header.source_bytes) ||
        !calendar_span<CalendarDispatchPatch>(header.patch_offset, control->task_count, header.source_bytes) ||
        (header.sample_index_offset != 0 &&
         !calendar_span<uint32_t>(header.sample_index_offset, header.range_count, header.source_bytes)) ||
        !calendar_span<PercounterGraphInvocation>(
            control->graph_invocations_offset, control->graph_invocation_count, control->calendar_offset
        ) ||
        !calendar_span<PercounterGraphPrepare>(control->graph_prepare_offset, 1, control->calendar_offset) ||
        control->graph_storage_address == 0 || control->graph_storage_address % alignof(ChipTaskStorage) != 0 ||
        control->callable_addresses_address == 0 || control->callable_addresses_count > SIZE_MAX / sizeof(uint64_t))
        return false;

    const auto *base = reinterpret_cast<const uint8_t *>(&header);
    cache_invalidate_range(base, header.source_bytes);
    const auto *indices = reinterpret_cast<const uint32_t *>(base + header.worker_index_offset);
    const auto *lanes = reinterpret_cast<const CalendarLane *>(base + header.lanes_offset);
    if (indices[0] != 0 || indices[header.worker_count] != header.range_count) return false;
    uint64_t previous_end = header.source_bytes;
    for (uint32_t i = 0; i < header.worker_count; ++i) {
        const auto &lane = lanes[i];
        if (indices[i] > indices[i + 1] || indices[i + 1] > header.range_count ||
            lane.row_count < header.boundary_count || lane.business_end > lane.row_count ||
            lane.rows_offset < previous_end ||
            !calendar_span<CalendarExecutionRow>(lane.rows_offset, lane.row_count, header.execution_bytes))
            return false;
        previous_end = lane.rows_offset + uint64_t{lane.row_count} * sizeof(CalendarExecutionRow);
        if (lane.diagnostics_offset == 0) continue;
        if (lane.diagnostics_offset < previous_end ||
            !calendar_span<CalendarRowDiagnostics>(lane.diagnostics_offset, lane.row_count, header.execution_bytes))
            return false;
        previous_end = lane.diagnostics_offset + uint64_t{lane.row_count} * sizeof(CalendarRowDiagnostics);
    }

    const auto *invocations = percounter_region<PercounterGraphInvocation>(control, control->graph_invocations_offset);
    cache_invalidate_range(invocations, control->graph_invocation_count * sizeof(*invocations));
    cache_invalidate_range(
        percounter_region<PercounterGraphPrepare>(control, control->graph_prepare_offset),
        sizeof(PercounterGraphPrepare)
    );
    cache_invalidate_range(
        reinterpret_cast<const void *>(control->callable_addresses_address),
        control->callable_addresses_count * sizeof(uint64_t)
    );
    uint64_t body_end = control->table_task_count;
    for (uint64_t rank = 0; rank < control->graph_invocation_count; ++rank) {
        const auto &invocation = invocations[rank];
        if (invocation.body_base != body_end || invocation.shell_task_id >= control->graph_storage_count ||
            !calendar_span<PercounterGraphTemplate>(invocation.template_offset, 1, control->calendar_offset))
            return false;
        const auto *definition = percounter_region<PercounterGraphTemplate>(control, invocation.template_offset);
        cache_invalidate_range(definition, sizeof(*definition));
        if (definition->task_count == 0 || definition->task_count > SUB_TASK_MAX_NUM ||
            body_end > control->task_count || definition->task_count > control->task_count - body_end)
            return false;
        has_large_graph_invocations |= definition->task_count > kSmallShellTaskLimit;
        body_end += definition->task_count;
    }
    return body_end == control->task_count;
}

inline void invalidate_calendar_row_residency(CalendarRowResidency &residency) {
    __atomic_store_n(&residency.magic, uint64_t{0}, __ATOMIC_RELEASE);
    cache_flush_range(&residency.magic, sizeof(residency.magic));
    wmb();
}

inline bool select_calendar_row_residency(PercounterControl *control, const CalendarRangeHeader &header) {
    auto *residency = reinterpret_cast<CalendarRowResidency *>(control->row_residency_address);
    if (residency == nullptr) return false;
    cache_invalidate_range(residency, sizeof(*residency));
    if (control->graph_invocation_count != 0 &&
        __atomic_load_n(&residency->magic, __ATOMIC_ACQUIRE) == kCalendarRowResidencyMagic &&
        residency->device_base == reinterpret_cast<uint64_t>(control) &&
        residency->calendar_offset == control->calendar_offset && residency->source_bytes == header.source_bytes &&
        residency->execution_bytes == header.execution_bytes && residency->worker_count == header.worker_count &&
        residency->boundary_count == header.boundary_count && residency->range_count == header.range_count &&
        std::memcmp(residency->row_recipe_hash, header.row_recipe_hash, sizeof(header.row_recipe_hash)) == 0 &&
        std::memcmp(residency->dispatch_replica_by_worker, control->dispatch_replica_by_worker, header.worker_count) ==
            0)
        return true;
    invalidate_calendar_row_residency(*residency);
    return false;
}

inline void publish_calendar_row_residency(PercounterControl *control, const CalendarRangeHeader &header) {
    auto *residency = reinterpret_cast<CalendarRowResidency *>(control->row_residency_address);
    if (residency == nullptr) return;
    residency->device_base = reinterpret_cast<uint64_t>(control);
    residency->calendar_offset = control->calendar_offset;
    residency->source_bytes = header.source_bytes;
    residency->execution_bytes = header.execution_bytes;
    residency->worker_count = header.worker_count;
    residency->boundary_count = header.boundary_count;
    residency->range_count = header.range_count;
    std::memcpy(residency->row_recipe_hash, header.row_recipe_hash, sizeof(header.row_recipe_hash));
    std::memcpy(residency->dispatch_replica_by_worker, control->dispatch_replica_by_worker, header.worker_count);
    cache_flush_range(residency, sizeof(*residency));
    wmb();
    __atomic_store_n(&residency->magic, kCalendarRowResidencyMagic, __ATOMIC_RELEASE);
    cache_flush_range(&residency->magic, sizeof(residency->magic));
    wmb();
}

// Zero is unclaimed; UINT64_MAX attributes the first failure to a lane image.
inline void calendar_prepare_fail(PercounterGraphPrepare &progress, uint64_t invocation, SchedulerGraphResult error) {
    uint64_t unclaimed = 0;
    if (__atomic_compare_exchange_n(
            &progress.error_invocation, &unclaimed, invocation, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE
        ))
        __atomic_store_n(&progress.error, static_cast<uint64_t>(error), __ATOMIC_RELEASE);
}

inline bool calendar_prepare_failed(const PercounterGraphPrepare &progress) {
    return __atomic_load_n(&progress.error_invocation, __ATOMIC_ACQUIRE) != 0;
}

template <bool WriteRows>
inline bool prepare_calendar_lane(uint8_t *base, const CalendarRangeHeader &header, uint32_t worker, uint32_t replica) {
    if (replica >= CALENDAR_DISPATCH_REPLICAS) return false;
    const auto *indices = reinterpret_cast<const uint32_t *>(base + header.worker_index_offset);
    const auto *sources = reinterpret_cast<const CalendarRange *>(base + header.range_offset);
    const auto *sample_offsets = header.sample_index_offset == 0 ?
                                     nullptr :
                                     reinterpret_cast<const uint32_t *>(base + header.sample_index_offset);
    const auto &lane = reinterpret_cast<const CalendarLane *>(base + header.lanes_offset)[worker];
    auto *rows = reinterpret_cast<CalendarExecutionRow *>(base + lane.rows_offset);
    auto *diagnostics = lane.diagnostics_offset == 0 ?
                            nullptr :
                            reinterpret_cast<CalendarRowDiagnostics *>(base + lane.diagnostics_offset);
    uint32_t cursor = 0;
    uint32_t boundary = 0;
    uint32_t waits = 0;
    uint32_t wait_count = 0;
    uint32_t previous_business = UINT32_MAX;
    const auto append_boundaries = [&](uint32_t until, uint32_t sequence) {
        if (until < boundary || until > header.boundary_count || until - boundary > lane.row_count - cursor)
            return false;
        if constexpr (!WriteRows) {
            cursor += until - boundary;
            boundary = until;
            return true;
        }
        while (boundary < until) {
            if (cursor != 0) rows[cursor - 1].flags |= CALENDAR_EXEC_NEXT_SYNC_ALL;
            ++boundary;
            const uint32_t next_sequence = boundary == until ? sequence : 0;
            rows[cursor] = {
                waits,
                boundary,
                static_cast<uint16_t>(next_sequence),
                static_cast<uint16_t>(next_sequence >> 16),
                static_cast<uint16_t>(wait_count),
                CALENDAR_EXEC_SYNC_ALL
            };
            if (diagnostics != nullptr) diagnostics[cursor] = {};
            ++cursor;
            waits = 0;
            wait_count = 0;
        }
        return true;
    };

    for (uint32_t index = indices[worker]; index < indices[worker + 1]; ++index) {
        const auto &range = sources[index];
        const uint64_t binding = range.binding_offset + uint64_t{replica} * range.dispatch_replica_stride;
        if ((index != indices[worker] && range.boundary_before <= boundary) ||
            !append_boundaries(range.boundary_before, range.sequence_base) || range.row_count == 0 ||
            range.row_count > lane.row_count - cursor || range.exit_wait_count > UINT16_MAX ||
            !calendar_span<CalendarWait>(range.exit_wait_offset, range.exit_wait_count, header.source_bytes) ||
            !calendar_span<CalendarExecutionRow>(range.rows_offset, range.row_count, header.source_bytes) ||
            range.dispatch_replica_stride == 0 || range.dispatch_replica_stride % sizeof(CalendarDispatchLine) != 0 ||
            !calendar_span<CalendarDispatchLine>(
                binding, range.dispatch_replica_stride / sizeof(CalendarDispatchLine), header.source_bytes
            ))
            return false;
        const auto *source = reinterpret_cast<const CalendarExecutionRow *>(base + range.rows_offset);
        const uint32_t sample = sample_offsets == nullptr ? 0 : sample_offsets[index];
        for (uint32_t i = 0; i < range.row_count; ++i) {
            const auto source_offset = static_cast<uint32_t>(range.rows_offset + i * sizeof(CalendarExecutionRow));
            if (calendar_dispatch_offset(source[i].dispatch_and_barriers) >= range.dispatch_replica_stride)
                return false;
            if constexpr (WriteRows) {
                rows[cursor] = calendar_resolve_row(source[i], source_offset, static_cast<uint32_t>(binding));
                if (i == 0 && previous_business != UINT32_MAX && calendar_row_prefetchable(rows[cursor].flags))
                    rows[previous_business].flags |= CALENDAR_EXEC_PREFETCH_SUCCESSOR;
                previous_business = cursor;
                if (diagnostics != nullptr) diagnostics[cursor] = calendar_row_diagnostics(sample, range.pmu_offset, i);
            }
            ++cursor;
        }
        waits = range.exit_wait_offset;
        wait_count = range.exit_wait_count;
    }
    return append_boundaries(header.boundary_count, 0) && cursor == lane.row_count;
}

template <bool WriteRows, bool Measure>
inline uint64_t prepare_calendar_lanes(
    PercounterControl *control, PercounterGraphPrepare &progress, int thread, int threads,
    const std::atomic<bool> &failed
) {
    auto *base = percounter_region<uint8_t>(control, control->calendar_offset);
    const auto &header = *reinterpret_cast<const CalendarRangeHeader *>(base);
    const auto *lanes = reinterpret_cast<const CalendarLane *>(base + header.lanes_offset);
    uint64_t bytes = 0;
    for (uint32_t worker = thread; worker < header.worker_count; worker += threads) {
        if (failed.load(std::memory_order_acquire) || calendar_prepare_failed(progress)) break;
        if (!prepare_calendar_lane<WriteRows>(base, header, worker, control->dispatch_replica_by_worker[worker])) {
            calendar_prepare_fail(progress, UINT64_MAX, SchedulerGraphResult::INVALID_ARGUMENTS);
            break;
        }
        if constexpr (!WriteRows) continue;
        const auto &lane = lanes[worker];
        const uint64_t rows = uint64_t{lane.row_count} * sizeof(CalendarExecutionRow);
        cache_flush_range(base + lane.rows_offset, rows);
        if constexpr (Measure) bytes += rows;
        if (lane.diagnostics_offset != 0) {
            const uint64_t records = uint64_t{lane.row_count} * sizeof(CalendarRowDiagnostics);
            cache_flush_range(base + lane.diagnostics_offset, records);
            if constexpr (Measure) bytes += records;
        }
    }
    return bytes;
}

inline PercounterGraphProfile *calendar_graph_profile(PercounterControl *control, uint64_t rank) {
    if (control->profiling_address == 0 || rank >= control->graph_invocation_count ||
        !calendar_span<PercounterGraphProfile>(control->graph_profiles_offset, rank + 1, control->profiling_bytes))
        return nullptr;
    return reinterpret_cast<PercounterGraphProfile *>(control->profiling_address + control->graph_profiles_offset) +
           rank;
}

template <bool Measure>
inline SchedulerGraphResult bind_calendar_graph_task(
    PercounterControl *control, const CalendarRangeHeader &header, GraphExecution &execution, uint64_t id,
    int32_t local, uint64_t &replica_bytes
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
            patch.argument_replica_base - origin < control->calendar_offset + header.execution_bytes ||
            patch.argument_replica_base % alignof(DispatchPayload) != 0 ||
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
        if constexpr (Measure) replica_bytes += (CALENDAR_DISPATCH_REPLICAS - 1) * copy_bytes;
    }
    if (patch.predicate_extra_offset != 0) {
        if (!calendar_span<CalendarExecutionExtra>(patch.predicate_extra_offset, 1, header.source_bytes))
            return SchedulerGraphResult::INVALID_ARGUMENTS;
        auto *extra = reinterpret_cast<CalendarExecutionExtra *>(base + patch.predicate_extra_offset);
        extra->predicate_address = reinterpret_cast<uint64_t>(&payload.predicate);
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
            dispatch->args_address = reinterpret_cast<uint64_t>(args);
            if (replica && patch.argument_replica_base != 0) {
                dispatch->args_address = patch.argument_replica_base + (replica - 1) * copy_bytes + tensor_bytes;
                auto prefetch = calendar_decode_argument_prefetch(dispatch->prefetch_word);
                prefetch.tensor_distance = static_cast<uint32_t>(tensor_bytes);
                dispatch->prefetch_word = calendar_argument_prefetch_word(prefetch);
            }
            cache_flush_range(dispatch, sizeof(*dispatch));
        }
    }
    return SchedulerGraphResult::OK;
}

template <bool Measure>
inline SchedulerGraphResult bind_calendar_graph_interval(
    PercounterControl *control, const CalendarRangeHeader &header, GraphExecution &execution,
    const GraphImageView &view, const GraphImageValue &object, uint64_t body_base, int32_t first, int32_t last,
    uint64_t &prepared, uint64_t &replica_bytes
) {
    if (!graph_execution_materialize_interval(execution, view, object, first, last))
        return SchedulerGraphResult::INVALID_ARGUMENTS;
    for (int32_t local = first; local < last; ++local) {
        const auto result =
            bind_calendar_graph_task<Measure>(control, header, execution, body_base + local, local, replica_bytes);
        if (result != SchedulerGraphResult::OK) return result;
        if constexpr (Measure) ++prepared;
    }
    return SchedulerGraphResult::OK;
}

inline void publish_calendar_graph(GraphExecution &execution, PercounterGraphProfile *profile) {
    graph_execution_publish_materialized(execution);
    if (profile != nullptr) {
        cache_invalidate_range(profile, sizeof(*profile));
        profile->materialize_end_cycles = get_sys_cnt_aicpu();
        cache_flush_range(profile, sizeof(*profile));
    }
}

template <bool Measure>
inline void prepare_calendar_invocations(
    Runtime *runtime, PercounterControl *control, PercounterGraphPrepare &progress, int thread,
    const std::atomic<bool> &failed, bool fuse, PercounterAicpuTiming *timing
) {
    (void)thread;
    (void)timing;
    auto *invocations = percounter_region<PercounterGraphInvocation>(control, control->graph_invocations_offset);
    auto *storage = reinterpret_cast<ChipTaskStorage *>(control->graph_storage_address);
    const auto &header = *percounter_region<CalendarRangeHeader>(control, control->calendar_offset);
    uint64_t prepared = 0;
    uint64_t replica_bytes = 0;
    const auto view = graph_image_view_for_reader(*runtime);
    while (!failed.load(std::memory_order_acquire) && !calendar_prepare_failed(progress)) {
        const auto rank = __atomic_fetch_add(&progress.next_invocation, uint64_t{1}, __ATOMIC_RELAXED);
        if (rank >= control->graph_invocation_count) break;
        auto &invocation = invocations[rank];
        PercounterGraphProfile *profile = nullptr;
        if constexpr (Measure) {
            profile = calendar_graph_profile(control, rank);
            if (profile != nullptr) {
                cache_invalidate_range(profile, sizeof(*profile));
                profile->materializer_thread_id = thread;
                profile->materialize_start_cycles = get_sys_cnt_aicpu();
                cache_flush_range(profile, sizeof(*profile));
            }
        }
        auto &outer = storage[invocation.shell_task_id];
        cache_invalidate_range(&outer, sizeof(outer));
        GraphImageValue object{};
        auto *execution = graph_execution_localize(outer.slot, view, GraphArgumentStorage::KERNEL_ARGUMENTS, object);
        const auto *definition = percounter_region<PercounterGraphTemplate>(control, invocation.template_offset);
        if (execution == nullptr || static_cast<uint64_t>(execution->task_count) != definition->task_count ||
            !graph_execution_check_partition(*execution, view, object)) {
            calendar_prepare_fail(progress, rank + 1, SchedulerGraphResult::INVALID_ARGUMENTS);
            break;
        }
        if (!fuse) continue;
        const auto result = bind_calendar_graph_interval<Measure>(
            control, header, *execution, view, object, invocation.body_base, 0, execution->task_count, prepared,
            replica_bytes
        );
        if (result != SchedulerGraphResult::OK) {
            calendar_prepare_fail(progress, rank + 1, result);
            break;
        }
        publish_calendar_graph(*execution, profile);
    }
    if constexpr (Measure) {
        timing->graph_tasks_prepared = prepared;
        timing->graph_replica_bytes_written = replica_bytes;
    }
}

template <bool Measure>
inline void bind_calendar_graph_chunks(
    Runtime *runtime, PercounterControl *control, PercounterGraphPrepare &progress, const std::atomic<bool> &failed,
    PercounterAicpuTiming *timing
) {
    (void)timing;
    constexpr uint64_t tasks_per_claim = 16;
    const auto *invocations = percounter_region<PercounterGraphInvocation>(control, control->graph_invocations_offset);
    auto *storage = reinterpret_cast<ChipTaskStorage *>(control->graph_storage_address);
    const auto &header = *percounter_region<CalendarRangeHeader>(control, control->calendar_offset);
    const auto view = graph_image_view_for_reader(*runtime);
    uint64_t prepared = 0;
    uint64_t replica_bytes = 0;
    while (!failed.load(std::memory_order_acquire) && !calendar_prepare_failed(progress)) {
        uint64_t id =
            control->table_task_count + __atomic_fetch_add(&progress.next_task, tasks_per_claim, __ATOMIC_RELAXED);
        if (id >= control->task_count) break;
        const uint64_t end = std::min(control->task_count, id + tasks_per_claim);
        const auto *invocation = std::upper_bound(
                                     invocations, invocations + control->graph_invocation_count, id,
                                     [](uint64_t task, const PercounterGraphInvocation &current) {
                                         return task < current.body_base;
                                     }
                                 ) -
                                 1;
        while (id < end) {
            auto *execution = graph_execution_from_outer_slot(storage[invocation->shell_task_id].slot);
            const auto first = static_cast<int32_t>(id - invocation->body_base);
            const auto last = static_cast<int32_t>(
                std::min(end - invocation->body_base, static_cast<uint64_t>(execution->task_count))
            );
            GraphImageValue object{};
            const auto result = graph_image_decode_framed(view, execution->graph_image_offset, &object) ?
                                    bind_calendar_graph_interval<Measure>(
                                        control, header, *execution, view, object, invocation->body_base, first, last,
                                        prepared, replica_bytes
                                    ) :
                                    SchedulerGraphResult::INVALID_ARGUMENTS;
            if (result != SchedulerGraphResult::OK) {
                calendar_prepare_fail(progress, invocation - invocations + 1, result);
                break;
            }
            id = invocation->body_base + last;
            ++invocation;
        }
    }
    if constexpr (Measure) {
        timing->graph_tasks_prepared = prepared;
        timing->graph_replica_bytes_written = replica_bytes;
    }
}

template <bool Measure>
inline void publish_calendar_graphs(PercounterControl *control) {
    auto *invocations = percounter_region<PercounterGraphInvocation>(control, control->graph_invocations_offset);
    auto *storage = reinterpret_cast<ChipTaskStorage *>(control->graph_storage_address);
    for (uint64_t rank = 0; rank < control->graph_invocation_count; ++rank) {
        auto &invocation = invocations[rank];
        auto *execution = graph_execution_from_outer_slot(storage[invocation.shell_task_id].slot);
        PercounterGraphProfile *profile = nullptr;
        if constexpr (Measure) profile = calendar_graph_profile(control, rank);
        publish_calendar_graph(*execution, profile);
    }
}

}  // namespace simpler::percounter
