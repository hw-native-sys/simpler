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
/**
 * The AICPU's part in a percounter run.
 *
 * AICPU publishes the topology, resets the SoC SRAM counters, releases the AICores and
 * watches run completion.
 *
 * Header-only because aicpu_executor.cpp is included by name into a unit test.
 */

#pragma once

#include <atomic>
#include <cinttypes>
#include <cstdint>

#include "aicore_lifecycle.h"
#include "aicore_scheduler_error.h"
#include "aicpu/cache_maintenance.h"
#include "aicpu/device_time.h"
#include "aicpu/platform_regs.h"
#include "common/memory_barrier.h"
#include "common/platform_config.h"
#include "common/unified_log.h"
#include "host_build_graph/runtime_status.h"
#include "host_build_graph/shared_memory.h"
#include "graph_prepare.h"
#include "runtime.h"
#include "aicpu/chip_swimlane_collector_aicpu.h"
#include "scheduler/wire_types.h"
#include "scheduler/scheduler_watchdog.h"
#include "spin_hint.h"

namespace simpler::percounter {

inline bool percounter_mode_enabled(const Runtime *runtime) {
    return runtime != nullptr && runtime->get_worker_count() > 0 &&
           runtime->dev.scheduler_bootstrap.lifecycle_notify_address != 0 &&
           runtime->dev.scheduler_bootstrap.runtime_mode == SCHEDULER_RUNTIME_MODE_CALENDAR;
}

/** The control block this run's host published, or null when the run is not percounter's. */
inline PercounterControl *percounter_control(Runtime *runtime) {
    if (!percounter_mode_enabled(runtime)) return nullptr;
    const uint64_t address = runtime->dev.scheduler_bootstrap.worker_context_base;
    if (address == 0 || address % alignof(PercounterControl) != 0) return nullptr;
    return reinterpret_cast<PercounterControl *>(address);
}

inline uint32_t percounter_read_slot(uint64_t address) {
    return __atomic_load_n(reinterpret_cast<const uint32_t *>(address), __ATOMIC_RELAXED);
}

inline uint64_t percounter_report_graph_prepare_error(PercounterGraphPrepare &progress, SharedMemoryHeader *header) {
    const uint64_t error = __atomic_load_n(&progress.error, __ATOMIC_ACQUIRE);
    if (error == 0) return 0;
    const uint64_t failed = __atomic_load_n(&progress.error_invocation, __ATOMIC_ACQUIRE);
    if (failed == UINT64_MAX) LOG_ERROR("A5 HBG: calendar row assembly failed, code=%" PRIu64, error);
    else if (failed != 0)
        LOG_ERROR("A5 HBG: Graph invocation %" PRIu64 " failed to prepare, code=%" PRIu64, failed - 1, error);
    if (header != nullptr) (void)latch_aicore_scheduler_runtime_error(&header->sched_error_code, error);
    return error;
}

/**
 * Publish the discovered topology into the control block. Leader only, after
 * every thread has handshaken its slice.
 *
 * A lane derives its cluster from its block index and these two counts, so a
 * partial bring-up must fail here rather than place lanes on clusters that do
 * not exist.
 */
inline int32_t percounter_post_handshake_init(
    Runtime *runtime, AicoreLifecycle &lifecycle, uint64_t scheduler_timeout_cycles,
    bool skip_assembly_validation = false, bool skip_barrier_validation = false,
    uint64_t *bootstrap_bytes_written = nullptr
) {
    PercounterControl *control = percounter_control(runtime);
    if (control == nullptr || runtime->dev.host_total_tasks < 0) return -1;

    static_assert(CALENDAR_DISPATCH_REPLICAS == 2 * PLATFORM_NUM_DIES);
    const uint32_t clusters = lifecycle.core_count() / PLATFORM_CORES_PER_BLOCKDIM;
    uint8_t worker_clusters[PLATFORM_MAX_CORES]{};
    uint32_t active[PLATFORM_NUM_DIES]{};
    int32_t aic_count = 0;
    int32_t aiv_count = 0;
    bool barrier_topology_ordered = true;
    for (int32_t i = 0; i < lifecycle.core_count(); ++i) {
        // A silent core's slot is zero-initialized, so its type reads as AIC.
        // Counting it would make an incomplete cluster look like a whole one.
        if (!lifecycle.core_reported(i)) {
            barrier_topology_ordered = false;
            continue;
        }
        const uint32_t physical = lifecycle.physical_core_id(i);
        const uint32_t cluster = platform_cluster_from_core_id(physical, clusters);
        if (cluster >= PLATFORM_NUM_DIES * PLATFORM_AICORE_PER_DIE) {
            LOG_ERROR("A5 HBG calendar: worker %d reported invalid physical core %u", i, physical);
            return -1;
        }
        worker_clusters[i] = static_cast<uint8_t>(cluster);
        active[cluster / PLATFORM_AICORE_PER_DIE] |= 1U << (cluster % PLATFORM_AICORE_PER_DIE);
        const CoreType reported_type = lifecycle.core_type(i);
        const CoreType expected_type = static_cast<uint32_t>(i) < clusters ? CoreType::AIC : CoreType::AIV;
        if (reported_type != expected_type) barrier_topology_ordered = false;
        if (reported_type == CoreType::AIC) {
            ++aic_count;
        } else if (reported_type == CoreType::AIV) {
            ++aiv_count;
        } else {
            LOG_ERROR("A5 HBG calendar: core %d reported invalid core type", i);
            return -1;
        }
    }
    if (aic_count <= 0 || aic_count > static_cast<int32_t>(SCHEDULER_CLUSTER_CAPACITY) ||
        aiv_count != aic_count * PLATFORM_AIV_CORES_PER_BLOCKDIM) {
        LOG_ERROR("A5 HBG calendar: incomplete cluster topology AIC=%d AIV=%d", aic_count, aiv_count);
        return -1;
    }

    cache_invalidate_range(control, sizeof(*control));
    if (!percounter_sync_widths_fit(control->max_sync_blocks, aic_count, PLATFORM_AIV_CORES_PER_BLOCKDIM)) {
        LOG_ERROR("A5 HBG calendar: sync_start width exceeds the reported topology");
        return -1;
    }
    // Bisect the actual cluster mask on each die. Fused-off clusters do not consume a reader position.
    uint32_t upper[PLATFORM_NUM_DIES]{};
    for (uint32_t die = 0; die < PLATFORM_NUM_DIES; ++die) {
        upper[die] = active[die];
        for (int n = (__builtin_popcount(active[die]) + 1) / 2; n > 0; --n)
            upper[die] &= upper[die] - 1;
    }
    for (int32_t i = 0; i < lifecycle.core_count(); ++i) {
        if (!lifecycle.core_reported(i)) continue;
        const uint32_t cluster = worker_clusters[i];
        const uint32_t die = cluster / PLATFORM_AICORE_PER_DIE;
        control->dispatch_replica_by_worker[i] = 2 * die + ((upper[die] >> (cluster % PLATFORM_AICORE_PER_DIE)) & 1U);
    }
    LOG_DEBUG(
        "calendar dispatch reader masks (die 0, die 1): %x/%x, %x/%x", active[0] ^ upper[0], upper[0],
        active[1] ^ upper[1], upper[1]
    );
    control->cluster_count = static_cast<uint64_t>(aic_count);
    control->aiv_per_cluster = static_cast<uint64_t>(PLATFORM_AIV_CORES_PER_BLOCKDIM);
    // Publish the configured timeout for AICPU supervision and bounded lane startup waits.
    control->scheduler_timeout_cycles = scheduler_timeout_cycles;
    cache_flush_range(control, sizeof(*control));
    const uint64_t offset = control->calendar_offset;
    if (offset < sizeof(*control) || offset % alignof(CalendarRangeHeader) != 0 || offset > control->image_bytes ||
        sizeof(CalendarRangeHeader) > control->image_bytes - offset)
        return -1;
    auto *calendar = scheduler_state_at<CalendarRangeHeader>(control, offset);
    cache_invalidate_range(calendar, sizeof(*calendar));
    if (calendar->worker_count != static_cast<uint32_t>(aic_count) * PLATFORM_CORES_PER_BLOCKDIM ||
        (!skip_assembly_validation && !validate_calendar_assembly(control, *calendar, bootstrap_bytes_written)) ||
        !calendar_span<uint64_t>(calendar->notify_slots_offset, calendar->notify_slots_count, calendar->source_bytes)) {
        LOG_ERROR("A5 HBG calendar: invalid execution image or worker topology");
        return -1;
    }
    if (calendar->progress_notify != 0 &&
        (calendar->notify_slots_count == 0 ||
         percounter_calendar_slots(*calendar)[calendar->notify_slots_count - 1] != calendar->progress_notify)) {
        LOG_ERROR("A5 HBG calendar: invalid run completion notification");
        return -1;
    }
    if (calendar->barrier_count != 0 || calendar->boundary_count != 0 || control->graph_invocation_count != 0) {
        if (calendar->worker_count != static_cast<uint32_t>(lifecycle.core_count())) {
            LOG_ERROR("A5 HBG calendar: completion barrier group differs from the launch topology");
            return -1;
        }
        if (!skip_barrier_validation && !validate_calendar_barrier_table_partition(control, *calendar, 0, 1)) {
            LOG_ERROR("A5 HBG calendar: invalid completion barrier table");
            return -1;
        }
        if (!barrier_topology_ordered) {
            LOG_ERROR("A5 HBG calendar: invalid core ordering in the completion barrier topology");
            return -1;
        }
    }
    if (control->graph_invocation_count == 0 && !skip_assembly_validation)
        percounter_reset_calendar_notifications(*calendar);
    wmb();
    LOG_INFO("A5 HBG calendar: topology %d clusters x %d AIV", aic_count, PLATFORM_AIV_CORES_PER_BLOCKDIM);
    return 0;
}

/** What an AICPU thread other than the supervisor does while the lanes run. */
inline PercounterAicpuTiming *percounter_aicpu_timing(PercounterControl *control, int32_t thread_idx) {
    if (control == nullptr || thread_idx < 0 || thread_idx >= PLATFORM_MAX_AICPU_THREADS) return nullptr;
    const uint64_t offset = control->aicpu_profile_offset;
    const uint64_t bytes = control->profiling_bytes;
    if (control->profiling_address == 0 || offset > bytes || offset % alignof(PercounterAicpuTiming) != 0 ||
        bytes - offset < PLATFORM_MAX_AICPU_THREADS * sizeof(PercounterAicpuTiming))
        return nullptr;
    return reinterpret_cast<PercounterAicpuTiming *>(control->profiling_address + offset) + thread_idx;
}

inline bool percounter_task_published(const PercounterCounter &counter) {
    return (percounter_read_slot(counter.completion_notify_address) & CALENDAR_COUNT_MASK) >=
           counter.completion_notify_target;
}

inline uint64_t percounter_progress_fingerprint(const CalendarRangeHeader &calendar) {
    const auto *slots = percounter_calendar_slots(calendar);
    uint64_t hash = 0xcbf29ce484222325ULL;
    for (uint32_t i = 0; i < calendar.notify_slots_count; ++i)
        hash = (hash ^ percounter_read_slot(slots[i])) * 0x100000001b3ULL;
    return hash;
}

/**
 * This runtime's error, settled into the shared header at the terminal.
 *
 * The supervisor stops watching when the completion count is in, and a lane
 * can fail after that: it publishes its last block and then fails on the way
 * out, or fails while draining, which it does after its final calendar range. The
 * terminal is the first point at which every core has stopped, so it is the
 * only place the whole run's error can be read.
 *
 * The header outranks what the supervisor returned, and `latch` keeps the
 * first error, so a run that already failed keeps the error it failed with.
 * The prepare record is read without reporting: whatever first found it named
 * the invocation already.
 */
inline int32_t percounter_settle_run_error(Runtime *runtime, bool check_graph_prepare = true) {
    if (runtime == nullptr || runtime->get_gm_sm_ptr() == nullptr) return 0;
    auto *header = static_cast<SharedMemoryHeader *>(runtime->get_gm_sm_ptr());
    const int32_t latched = runtime_status_from_error_code(header->sched_error_code.load(std::memory_order_acquire));
    if (latched != 0) return latched;
    auto *control = percounter_control(runtime);
    if (control == nullptr) return 0;
    cache_invalidate_range(&control->lane_error, sizeof(control->lane_error));
    uint64_t error = control->lane_error;
    if (error == 0 && check_graph_prepare && valid_calendar_graph_prepare_region(control)) {
        const auto *progress = percounter_region<PercounterGraphPrepare>(control, control->graph_prepare_offset);
        error = __atomic_load_n(&progress->error, __ATOMIC_ACQUIRE);
    }
    if (error == 0) return 0;
    LOG_ERROR("A5 HBG calendar: run error %" PRIu64 " settled at the terminal", error);
    (void)latch_aicore_scheduler_runtime_error(&header->sched_error_code, error);
    return runtime_status_from_error_code(header->sched_error_code.load(std::memory_order_acquire));
}

/**
 * Wait until the top-level sinks and deferred completions settle, an error
 * arrives, or progress stalls. Graph runs publish one credit per boundary and lane.
 */
template <typename ServiceArgsDump>
inline int32_t percounter_supervise(
    Runtime *runtime, uint64_t timeout_cycles, int32_t aicpu_thread_count, int32_t thread_idx,
    ServiceArgsDump service_args_dump
) {
    PercounterControl *control = percounter_control(runtime);
    if (control == nullptr || runtime->dev.host_total_tasks < 0 || runtime->get_gm_sm_ptr() == nullptr) {
        LOG_ERROR("A5 HBG calendar: supervisor requires an initialized graph");
        return -1;
    }
    auto *header = static_cast<SharedMemoryHeader *>(runtime->get_gm_sm_ptr());

    cache_invalidate_range(control, sizeof(*control));
    auto *timing = percounter_aicpu_timing(control, thread_idx);
    if (timing != nullptr) timing->observe_start_cycles = get_sys_cnt_aicpu();
    const auto *calendar = scheduler_state_at<CalendarRangeHeader>(control, control->calendar_offset);
    cache_invalidate_range(calendar, sizeof(*calendar));
    const uint64_t progress_notify = calendar->progress_notify;
    const bool has_deferred_tasks = calendar->has_deferred_tasks != 0;
    const uint64_t completion_target =
        progress_notify == 0 ? control->sink_count : uint64_t{calendar->boundary_count} + calendar->worker_count;
    const uint64_t *sinks = scheduler_state_at<uint64_t>(control, control->sinks_offset);
    // Host-built and immutable for the run, but this line can still hold what
    // the previous run left at the same address.
    const auto *counters = scheduler_state_at<PercounterCounter>(control, control->counters_offset);
    if (progress_notify == 0) {
        cache_invalidate_range(sinks, completion_target * sizeof(*sinks));
        cache_invalidate_range(counters, control->table_task_count * sizeof(*counters));
    }
    cache_invalidate_range(percounter_calendar_slots(*calendar), calendar->notify_slots_count * sizeof(uint64_t));
    auto *graph_prepare = control->graph_invocation_count == 0 ?
                              nullptr :
                              percounter_region<PercounterGraphPrepare>(control, control->graph_prepare_offset);
    bool prepare_active = graph_prepare != nullptr;
    uint64_t prepared_tasks = 0;
    uint64_t written_bytes = 0;
    // Published sink counters stay satisfied for the rest of the run.
    uint64_t resolved = 0;
    uint64_t last_progress = ~uint64_t{0};
    uint64_t last_progress_cycles = get_sys_cnt_aicpu();
    // A whole-graph scan costs too much to repeat, so the stall path takes one
    // fingerprint half a budget after the cheap signals go still and declares
    // the stall a half budget later if nothing moved. A healthy run pays
    // nothing: any sink or deferred progress resets both.
    const uint64_t scan_cycles = timeout_cycles / 2;
    uint64_t fingerprint = 0;
    bool scanned = false;
    uint32_t error_poll_count = 0;
    uint64_t error = 0;
    uint64_t outstanding = 0;
    uint64_t deferred_progress = 0;
    while (true) {
        uint64_t prepared_delta = 0;
        uint64_t written_delta = 0;
        if (prepare_active) {
            if (timing != nullptr && timing->graph_prepare_start_cycles == 0)
                timing->graph_prepare_start_cycles = get_sys_cnt_aicpu();
            prepare_active = calendar_graph_prepare_step(runtime, control, thread_idx, &prepared_delta, &written_delta);
            prepared_tasks += prepared_delta;
            written_bytes += written_delta;
            if (timing != nullptr && (prepared_delta != 0 || written_delta != 0))
                timing->graph_prepare_end_cycles = get_sys_cnt_aicpu();
            if (calendar_prepare_failed(*graph_prepare)) {
                error = percounter_report_graph_prepare_error(*graph_prepare, header);
                if (error == 0) error = static_cast<uint64_t>(SchedulerGraphResult::INVALID_ARGUMENTS);
                break;
            }
        }
        if (progress_notify != 0) {
            resolved = percounter_read_slot(progress_notify) & CALENDAR_COUNT_MASK;
        } else {
            while (resolved < completion_target && percounter_task_published(counters[sinks[resolved]]))
                ++resolved;
        }
        const bool sinks_done = resolved >= completion_target;
        // The final sink publication follows every registration allocation.
        if (has_deferred_tasks && (sinks_done || error_poll_count == 63)) {
            cache_invalidate_range(&control->async_registered, 2 * sizeof(uint64_t));
            const uint64_t registered = control->async_registered;
            const uint64_t settled = control->async_settled;
            deferred_progress = registered + settled;
            outstanding = registered - settled;
        }
        const uint64_t now = get_sys_cnt_aicpu();
        // A deferred kernel that returned without its condition met shows up in
        // the registration count before any counter moves, so both are progress.
        const uint64_t progress = resolved + deferred_progress;
        if (service_args_dump() || prepared_delta != 0 || written_delta != 0 || progress != last_progress) {
            last_progress = progress;
            last_progress_cycles = now;
            scanned = false;
        }
        if (!prepare_active && sinks_done && outstanding == 0) {
            if (timing != nullptr) timing->sinks_observed_cycles = now;
            break;
        }
        if (++error_poll_count == 64) {
            error_poll_count = 0;
            chip_swimlane_aicpu_poll_self_scheduled_cores(thread_idx, aicpu_thread_count, runtime->get_worker_count());
            if (graph_prepare != nullptr && calendar_prepare_failed(*graph_prepare)) {
                error = percounter_report_graph_prepare_error(*graph_prepare, header);
                if (error == 0) error = static_cast<uint64_t>(SchedulerGraphResult::INVALID_ARGUMENTS);
                break;
            }
            cache_invalidate_range(&control->lane_error, sizeof(control->lane_error));
            if (control->lane_error != 0) {
                error = control->lane_error;
                cache_invalidate_range(&control->lane_error_claim, 3 * sizeof(uint64_t));
                const int64_t task =
                    control->lane_error_claim == 2 ? static_cast<int64_t>(control->lane_error_task) - 1 : -1;
                LOG_ERROR(
                    "A5 HBG calendar: lane reported error %" PRIu64 "; task=%" PRId64 " detail=%" PRIu64 "; %" PRIu64
                    " of %" PRIu64 " completion credits observed",
                    error, task, control->lane_error_detail, resolved, completion_target
                );
                break;
            }
        }
        if (scheduler_watchdog_expired(last_progress_cycles, now, scan_cycles)) {
            const uint64_t current = percounter_progress_fingerprint(*calendar);
            if (!scanned || current != fingerprint) {
                // Some component moved, so the graph is running and only the
                // sinks and the deferred counts were still.
                fingerprint = current;
                scanned = true;
                last_progress_cycles = now;
            } else {
                // Two scans a half-budget apart saw the same component state.
                error = static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT);
                LOG_ERROR(
                    "A5 HBG calendar: no progress; %" PRIu64 " of %" PRIu64 " completion credits observed, %" PRIu64
                    " deferred completions outstanding",
                    resolved, completion_target, outstanding
                );
                break;
            }
        }
        if (!prepare_active) SPIN_WAIT_HINT();
    }
    if (timing != nullptr) {
        timing->graph_tasks_prepared += prepared_tasks;
        timing->calendar_bytes_written += written_bytes;
        timing->observe_end_cycles = get_sys_cnt_aicpu();
        cache_flush_range(timing, sizeof(*timing));
    }
    if (error == 0) return 0;
    if (graph_prepare != nullptr) calendar_abort_pending_graph_prepare(control, *graph_prepare);
    (void)latch_aicore_scheduler_runtime_error(&header->sched_error_code, error);
    const int32_t rc = runtime_status_from_error_code(header->sched_error_code.load(std::memory_order_acquire));
    return rc != 0 ? rc : -1;
}

}  // namespace simpler::percounter
