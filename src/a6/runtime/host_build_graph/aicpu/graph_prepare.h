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

#include "aicpu/device_time.h"
#include "host_build_graph/aicpu/args_dump_service.h"
#include "calendar_validation.h"
#include "device/graph_image_source.h"
#include "host_build_graph/graph_execution.h"
#include "scheduler/argument_replicas.h"
#include "scheduler/launch_arguments.h"
#include "spin_hint.h"

namespace simpler::percounter {

// The Host binds kernel entries and the HSCB protocol. Only the invocation
// supplies the final argument addresses, including its own predicate operands.
inline bool bind_graph_task(
    PercounterControl *control, CalendarRangeHeader &header, GraphExecution &execution, uint64_t id, int32_t local,
    uint64_t argument_base
) {
    auto *base = reinterpret_cast<uint8_t *>(&header);
    const auto &patch = reinterpret_cast<const CalendarDispatchPatch *>(base + header.patch_offset)[id];
    const auto &child = execution.task_at(local);
    const auto &payload = child.payload;
    const auto *args = execution.kernel_arguments(local);
    if (!args || child.slot.may_defer || child.slot.active_mask.has_aiv1() ||
        static_cast<uint32_t>(payload.tensor_count) > MAX_TENSOR_ARGS ||
        static_cast<uint32_t>(payload.scalar_count) > MAX_SCALAR_ARGS ||
        (patch.predicate_extra_offset != 0) != child.slot.task_attrs.has_predicate())
        return false;
    if (control->args_dump_offset && !bind_calendar_args_dump_child(
                                         percounter_region<void>(control, control->args_dump_offset), id, child,
                                         &execution, execution.outer_slot->to_descriptor().graph_execution_bytes
                                     ))
        return false;

    const size_t tensor_bytes = size_t{patch.replica_tensor_count} * sizeof(simpler::hbg::Tensor);
    const size_t copy_bytes = calendar_argument_copy_bytes(patch.replica_tensor_count);
    if (payload.tensor_count)
        cache_flush_range(payload.tensor_data(), payload.tensor_count * sizeof(*payload.tensor_data()));
    if (payload.tensor_count || payload.scalar_count)
        cache_flush_range(args, (payload.tensor_count + payload.scalar_count) * sizeof(*args));
    if (patch.argument_replica_base) {
        const uint64_t origin = reinterpret_cast<uint64_t>(control);
        if (patch.replica_tensor_count != static_cast<uint32_t>(payload.tensor_count) ||
            patch.argument_replica_base < origin || patch.argument_replica_base % 128 ||
            patch.argument_replica_base - origin < control->calendar_offset + header.execution_bytes ||
            !calendar_span<uint8_t>(
                patch.argument_replica_base - origin, (CALENDAR_DISPATCH_REPLICAS - 1) * copy_bytes,
                control->image_bytes
            ))
            return false;
        for (uint32_t n = 0; n < CALENDAR_DISPATCH_REPLICAS - 1; ++n) {
            const uint64_t address = patch.argument_replica_base + n * copy_bytes;
            auto *copy = reinterpret_cast<uint8_t *>(address);
            calendar_copy_arguments(
                copy, address, payload.tensor_data(), args, payload.tensor_count, payload.scalar_count
            );
            cache_flush_range(copy, copy_bytes);
        }
    }
    if (patch.predicate_extra_offset) {
        if (!calendar_span<CalendarExecutionExtra>(patch.predicate_extra_offset, 1, header.source_bytes)) return false;
        auto *extra = reinterpret_cast<CalendarExecutionExtra *>(base + patch.predicate_extra_offset);
        if (extra->task_id != id) return false;
        extra->predicate_address = reinterpret_cast<uint64_t>(&payload.predicate) - argument_base;
        cache_flush_range(&payload.predicate, sizeof(payload.predicate));
        cache_flush_range(extra, sizeof(*extra));
    }
    for (uint32_t role = 0; role < PLATFORM_CORES_PER_BLOCKDIM; ++role) {
        const uint32_t offset = patch.dispatch_offsets[role];
        if ((offset != 0) != ((child.slot.active_mask.raw() & (1U << role)) != 0)) return false;
        if (!offset) continue;
        for (uint32_t replica = 0; replica < CALENDAR_DISPATCH_REPLICAS; ++replica) {
            const uint64_t at = offset + uint64_t{replica} * patch.dispatch_replica_stride;
            if (!calendar_span<CalendarDispatch>(at, 1, header.source_bytes)) return false;
            auto *dispatch = reinterpret_cast<CalendarDispatch *>(base + at);
            if (dispatch->profile_task_id != id || !dispatch->kernel_entry ||
                dispatch->kernel_id != static_cast<uint32_t>(child.task.kernel_id[role]))
                return false;
            dispatch->args_address = reinterpret_cast<uint64_t>(args) - argument_base;
            if (replica && patch.argument_replica_base) {
                dispatch->args_address =
                    patch.argument_replica_base + (replica - 1) * copy_bytes + tensor_bytes - argument_base;
                auto prefetch = calendar_decode_argument_prefetch(dispatch->prefetch_word);
                prefetch.tensor_distance = static_cast<uint32_t>(tensor_bytes);
                dispatch->prefetch_word = calendar_argument_prefetch_word(prefetch);
            }
            cache_flush_range(dispatch, sizeof(*dispatch));
        }
    }
    return true;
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

inline constexpr uint64_t CALENDAR_GRAPH_LOOKAHEAD = 8;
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

inline bool calendar_graph_materialized(const PercounterGraphInvocation &invocation) {
    GraphPrepareState state;
    __atomic_load(&invocation.prep_state, &state, __ATOMIC_ACQUIRE);
    return state == GraphPrepareState::Materialized;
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
        while (next < total && calendar_graph_materialized(invocations[order[next]]) &&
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
        if (check >= total || !calendar_graph_materialized(invocations[order[check]]) ||
            calendar_required_lane_cut(header, progress, invocations, order, check + 1) > check_cut)
            return;
    }
}

inline bool prepare_calendar_graph_bootstrap_partition(
    PercounterControl *control, int32_t tidx, int32_t nthreads, uint64_t *bytes_written, bool *orders_ready = nullptr
) {
    if (tidx < 0 || tidx >= nthreads) return false;
    const auto &header = *calendar_header_at(control);
    auto &prepare = *percounter_region<PercounterGraphPrepare>(control, control->graph_prepare_offset);
    const int32_t lane_workers = nthreads >= 3 ? nthreads - 1 : nthreads;
    if (tidx < lane_workers && !prepare_calendar_graph_lane_partition(control, tidx, lane_workers, bytes_written))
        return false;
    const bool has_prefix = header.bootstrap_lane_cut != 0;
    if (tidx + 1 == nthreads) {
        // No lane worker may clear a ready or failed state after this owner
        // releases the order for early materialization.
        if (has_prefix) {
            for (auto &cluster : prepare.cluster_ready)
                cluster.state = 0;
        }
        if (!validate_calendar_invocations_and_order(control, header, &prepare)) return false;
        if (orders_ready) *orders_ready = has_prefix;
    }
    wmb();
    // The next cut resets this count before distributing individual lanes.
    if (has_prefix &&
        __atomic_add_fetch(&prepare.completed_lane_workers, 1U, __ATOMIC_ACQ_REL) == static_cast<uint32_t>(nthreads)) {
        __atomic_store_n(&prepare.assembled_lane_cut, header.bootstrap_lane_cut, __ATOMIC_RELEASE);
        if (header.initial_graph_invocation) {
            const auto *order = reinterpret_cast<const uint32_t *>(
                reinterpret_cast<const uint8_t *>(&header) + header.graph_order_offset
            );
            advance_published_calendar_graphs(
                control, prepare,
                percounter_region<PercounterGraphInvocation>(control, control->graph_invocations_offset), order,
                control->graph_invocation_count
            );
        }
    }
    return true;
}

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
    auto *raw = const_cast<uint8_t *>(source);
    const auto *lanes = reinterpret_cast<const CalendarLane *>(source + header.lanes_offset);
    const uint32_t cut_boundary = active >> 1U;
    const bool finish_lane = (active & 1U) != 0U;
    for (uint32_t worker = first; worker < last; ++worker) {
        auto &cursor = progress.lane_cursors[worker];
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
inline bool bind_relocated_graph_shell(
    const Runtime *runtime, const ChipTaskStorage *initial, CalendarTaskBinding &binding, uint64_t shell_task_id
) {
    const auto &source = initial[shell_task_id];
    cache_invalidate_range(&source, sizeof(source));
    const auto &payload = source.payload;
    if (source.slot.task_kind != TaskKind::GRAPH || payload.image_arguments != nullptr) return false;
    const uint64_t task_bytes = static_cast<uint64_t>(runtime->dev.host_total_tasks) * sizeof(ChipTaskStorage);
    const uintptr_t pool_base = reinterpret_cast<uintptr_t>(initial) + task_bytes;
    const uint64_t end = runtime->dev.sm_image_bytes;
    if (end < sizeof(SharedMemoryHeader) || task_bytes > end - sizeof(SharedMemoryHeader)) return false;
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
    return bind_calendar_launch_arguments(binding, source);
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
        const auto &inv = invocations[rank];
        auto *profile = calendar_graph_profile(control, rank);
        if (profile != nullptr) {
            cache_invalidate_range(profile, sizeof(*profile));
            profile->materializer_thread_id = static_cast<uint64_t>(thread);
            profile->materialize_start_cycles = get_sys_cnt_aicpu();
            cache_flush_range(profile, sizeof(*profile));
        }

        // The initializer's relocated base is shared even with separate RTS packets.
        const auto *sm = static_cast<const SharedMemoryHeader *>(runtime->get_gm_sm_ptr());
        if (!sm || !control->graph_storage_address) {
            calendar_prepare_fail(control, progress, rank + 1, SchedulerGraphResult::INVALID_ARGUMENTS);
            return false;
        }
        const auto *initial = sm->tasks.initial_storage;
        const uint64_t argument_base = control->argument_base_field ? reinterpret_cast<uint64_t>(initial) : 0;
        auto *bindings = initial ? reinterpret_cast<CalendarTaskBinding *>(control->graph_storage_address) : nullptr;
        const bool bind_shell = bindings && control->argument_base_field && !control->args_dump_offset;
        if (bind_shell &&
            !bind_relocated_graph_shell(runtime, initial, bindings[inv.shell_task_id], inv.shell_task_id)) {
            calendar_prepare_fail(control, progress, rank + 1, SchedulerGraphResult::INVALID_ARGUMENTS);
            return false;
        }
        auto &outer = bindings ? bindings[inv.shell_task_id].graph :
                                 reinterpret_cast<ChipTaskStorage *>(control->graph_storage_address)[inv.shell_task_id];
        if (!bind_shell) cache_invalidate_range(&outer, sizeof(outer));
        const auto view = graph_image_view_for_reader(*runtime);
        auto *execution = graph_execution_localize(outer.slot, view, GraphArgumentStorage::KERNEL_ARGUMENTS);
        const auto *definition = percounter_region<PercounterGraphTemplate>(control, inv.template_offset);
        cache_invalidate_range(definition, sizeof(*definition));
        if (execution == nullptr || definition->task_count != inv.task_count ||
            static_cast<uint64_t>(execution->task_count) != inv.task_count ||
            !graph_execution_materialize_body(*execution, view)) {
            calendar_prepare_fail(control, progress, rank + 1, SchedulerGraphResult::INVALID_ARGUMENTS);
            return false;
        }
        if (step < progress.scheduled_graph_steps) {
            auto &output = *percounter_region<CalendarRangeHeader>(control, control->calendar_offset);
            for (uint32_t local = 0; local < inv.task_count; ++local) {
                if (!bind_graph_task(control, output, *execution, inv.body_base + local, local, argument_base)) {
                    calendar_prepare_fail(control, progress, rank + 1, SchedulerGraphResult::INVALID_ARGUMENTS);
                    return false;
                }
            }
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
        auto state = GraphPrepareState::Materialized;
        __atomic_store(&invocations[rank].prep_state, &state, __ATOMIC_SEQ_CST);
        advance_published_calendar_graphs(control, progress, invocations, order, total);
        return has_more_work();
    }

    SPIN_WAIT_HINT();
    return has_more_work();
}

}  // namespace simpler::percounter
