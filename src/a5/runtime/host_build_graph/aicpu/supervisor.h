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
 * watches logical sinks. The assisting threads bind the Graph bodies.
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
#include "peer_fanout.h"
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

inline const uint64_t *percounter_calendar_slots(const CalendarRangeHeader &calendar) {
    return reinterpret_cast<const uint64_t *>(
        reinterpret_cast<const uint8_t *>(&calendar) + calendar.notify_slots_offset
    );
}

inline uint32_t percounter_read_slot(uint64_t address) {
    return __atomic_load_n(reinterpret_cast<const uint32_t *>(address), __ATOMIC_RELAXED);
}

inline void percounter_reset_calendar_notifications(const CalendarRangeHeader &calendar) {
    const auto *slots = percounter_calendar_slots(calendar);
    cache_invalidate_range(slots, static_cast<size_t>(calendar.notify_slots_count) * sizeof(*slots));
    for (uint32_t i = 0; i < calendar.notify_slots_count; ++i)
        *reinterpret_cast<volatile uint32_t *>(slots[i]) = 0;
}

// Before START, these logical entries are private to the binder. Discovery
// already rejected duplicate physical windows. Only subscribed workers need
// their actual low DMB word sampled for this launch.
inline bool percounter_bind_peer_endpoints(
    CalendarRangeHeader &calendar, uint64_t bytes, int32_t aic_count, AicoreLifecycle &lifecycle
) {
    const uint32_t offset = calendar.peer_endpoints_offset;
    if (offset == 0) return calendar.peer_fanouts_offset == 0;
    const uint32_t workers = calendar.worker_count;
    if (workers != static_cast<uint32_t>(lifecycle.core_count()) || offset < sizeof(calendar) ||
        offset % alignof(CalendarPeerEndpoint) != 0 || offset > bytes ||
        workers > (bytes - offset) / sizeof(CalendarPeerEndpoint))
        return false;
    auto *endpoints = reinterpret_cast<CalendarPeerEndpoint *>(reinterpret_cast<uint8_t *>(&calendar) + offset);
    const size_t table_bytes = workers * sizeof(*endpoints);
    cache_invalidate_range(endpoints, table_bytes);
    rmb();
    for (uint32_t worker = 0; worker < workers; ++worker) {
        auto &endpoint = endpoints[worker];
        if (endpoint.input_count == 0) continue;
        const auto expected_type = worker < static_cast<uint32_t>(aic_count) ? CoreType::AIC : CoreType::AIV;
        const bool spmd = endpoint.input_count == CALENDAR_PEER_SPMD_ENDPOINT;
        if ((!spmd && endpoint.input_count > 2) || !lifecycle.core_reported(worker) ||
            lifecycle.core_type(worker) != expected_type)
            return false;
        auto *cell = get_reg_ptr(lifecycle.core_reg_base(worker), RegId::DATA_MAIN_BASE);
        endpoint.address = reinterpret_cast<uint64_t>(cell);
        const uint32_t initial = reg_load_acquire(cell);
        endpoint.token_base = spmd ? initial : ((initial ^ 2U) & 2U);
    }
    cache_flush_range(endpoints, table_bytes);
    if (!percounter_bind_peer_fanouts(calendar, bytes, endpoints)) return false;
    lifecycle.retain_peer_dmb_group();
    return true;
}

/**
 * Publish the discovered topology into the control block. Leader only, after
 * every thread has handshaken its slice.
 *
 * A lane derives its cluster from its block index and these two counts, so a
 * partial bring-up must fail here rather than place lanes on clusters that do
 * not exist.
 */
inline int32_t
percounter_post_handshake_init(Runtime *runtime, AicoreLifecycle &lifecycle, uint64_t scheduler_timeout_cycles) {
    PercounterControl *control = percounter_control(runtime);
    if (control == nullptr || runtime->dev.host_total_tasks < 0) return -1;

    int32_t aic_count = 0;
    int32_t aiv_count = 0;
    for (int32_t i = 0; i < lifecycle.core_count(); ++i) {
        // A silent core's slot is zero-initialized, so its type reads as AIC.
        // Counting it would make an incomplete cluster look like a whole one.
        if (!lifecycle.core_reported(i)) continue;
        if (lifecycle.core_type(i) == CoreType::AIC) {
            ++aic_count;
        } else if (lifecycle.core_type(i) == CoreType::AIV) {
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
    control->cluster_count = static_cast<uint64_t>(aic_count);
    control->aiv_per_cluster = static_cast<uint64_t>(PLATFORM_AIV_CORES_PER_BLOCKDIM);
    // Publish the configured timeout for AICPU supervision and bounded lane startup waits.
    control->scheduler_timeout_cycles = scheduler_timeout_cycles;
    cache_flush_range(control, sizeof(*control));
    percounter_graph_prepare_init(control);
    const uint64_t offset = control->calendar_offset;
    if (offset < sizeof(*control) || offset % alignof(CalendarRangeHeader) != 0 || offset > control->image_bytes ||
        sizeof(CalendarRangeHeader) > control->image_bytes - offset)
        return -1;
    auto *calendar = scheduler_state_at<CalendarRangeHeader>(control, offset);
    cache_invalidate_range(calendar, sizeof(*calendar));
    if (calendar->barrier_count != 0) {
        if (calendar->worker_count != static_cast<uint32_t>(aic_count) * PLATFORM_CORES_PER_BLOCKDIM) {
            LOG_ERROR("A5 HBG calendar: completion barrier group differs from the launch topology");
            return -1;
        }
        const uint64_t calendar_bytes = control->image_bytes - offset;
        const uint64_t barrier_offset = calendar->barrier_kinds_offset;
        const uint64_t barrier_bytes = uint64_t{calendar->barrier_count} * sizeof(CalendarBarrierKind);
        if (barrier_offset < sizeof(*calendar) || barrier_offset % alignof(CalendarBarrierKind) != 0 ||
            barrier_offset > calendar_bytes || barrier_bytes > calendar_bytes - barrier_offset) {
            LOG_ERROR("A5 HBG calendar: invalid completion barrier table");
            return -1;
        }
        const auto *kinds =
            reinterpret_cast<const CalendarBarrierKind *>(reinterpret_cast<const uint8_t *>(calendar) + barrier_offset);
        cache_invalidate_range(kinds, barrier_bytes);
        for (uint32_t i = 0; i < calendar->barrier_count; ++i) {
            if (kinds[i] != CalendarBarrierKind::Cube && kinds[i] != CalendarBarrierKind::Vector &&
                kinds[i] != CalendarBarrierKind::Mix && kinds[i] != CalendarBarrierKind::CubeToMix &&
                kinds[i] != CalendarBarrierKind::VectorToMix) {
                LOG_ERROR("A5 HBG calendar: invalid barrier kind at %u", i);
                return -1;
            }
        }
        for (int32_t worker = 0; worker < lifecycle.core_count(); ++worker) {
            const auto type = worker < aic_count ? CoreType::AIC : CoreType::AIV;
            if (!lifecycle.core_reported(worker) || lifecycle.core_type(worker) != type) {
                LOG_ERROR("A5 HBG calendar: invalid core %d in the completion barrier topology", worker);
                return -1;
            }
        }
    }
    if (!percounter_bind_peer_endpoints(*calendar, control->image_bytes - offset, aic_count, lifecycle)) {
        LOG_ERROR("A5 percounter: invalid peer DMB endpoint table");
        return -1;
    }
    percounter_reset_calendar_notifications(*calendar);
    wmb();
    LOG_INFO("A5 HBG calendar: topology %d clusters x %d AIV", aic_count, PLATFORM_AIV_CORES_PER_BLOCKDIM);
    return 0;
}

/** What an AICPU thread other than the supervisor does while the lanes run. */
inline PercounterAicpuTiming *percounter_aicpu_timing(PercounterControl *control, int32_t thread_idx) {
    if (control == nullptr || thread_idx < 0 || thread_idx >= PLATFORM_MAX_AICPU_THREADS) return nullptr;
    const uint64_t offset = control->aicpu_profile_offset;
    if (offset == 0 || offset > control->image_bytes || offset % alignof(PercounterAicpuTiming) != 0 ||
        control->image_bytes - offset < PLATFORM_MAX_AICPU_THREADS * sizeof(PercounterAicpuTiming))
        return nullptr;
    return percounter_region<PercounterAicpuTiming>(control, control->aicpu_profile_offset) + thread_idx;
}

inline void percounter_assist(Runtime *runtime, int32_t thread_idx) {
    percounter_prepare_graphs(runtime, percounter_control(runtime), thread_idx);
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
inline int32_t percounter_settle_run_error(Runtime *runtime) {
    if (runtime == nullptr || runtime->get_gm_sm_ptr() == nullptr) return 0;
    auto *header = static_cast<SharedMemoryHeader *>(runtime->get_gm_sm_ptr());
    const int32_t latched = runtime_status_from_error_code(header->sched_error_code.load(std::memory_order_acquire));
    if (latched != 0) return latched;
    auto *control = percounter_control(runtime);
    if (control == nullptr) return 0;
    cache_invalidate_range(&control->lane_error, sizeof(control->lane_error));
    uint64_t error = control->lane_error;
    if (error == 0) error = percounter_graph_prepare_error(control, false);
    if (error == 0) return 0;
    LOG_ERROR("A5 HBG calendar: run error %" PRIu64 " settled at the terminal", error);
    (void)latch_aicore_scheduler_runtime_error(&header->sched_error_code, error);
    return runtime_status_from_error_code(header->sched_error_code.load(std::memory_order_acquire));
}

/**
 * Wait until the top-level sinks and deferred completions settle, an error
 * arrives, or progress stalls. A sink covers its producers, and a Graph shell
 * covers its body's sinks. The terminal collects errors after retirement.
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
    const uint64_t start_cycles = get_sys_cnt_aicpu();

    cache_invalidate_range(control, sizeof(*control));
    if (aicpu_thread_count <= 1) percounter_prepare_graphs(runtime, control, thread_idx);
    auto *timing = percounter_aicpu_timing(control, thread_idx);
    if (timing != nullptr) timing->observe_start_cycles = get_sys_cnt_aicpu();
    const uint64_t sink_count = control->sink_count;
    const uint64_t *sinks = scheduler_state_at<uint64_t>(control, control->sinks_offset);
    // Host-built and immutable for the run, but this line can still hold what
    // the previous run left at the same address.
    cache_invalidate_range(sinks, static_cast<size_t>(sink_count) * sizeof(uint64_t));
    const auto *counters = scheduler_state_at<PercounterCounter>(control, control->counters_offset);
    cache_invalidate_range(counters, static_cast<size_t>(control->table_task_count) * sizeof(*counters));
    const auto *calendar = scheduler_state_at<CalendarRangeHeader>(control, control->calendar_offset);
    cache_invalidate_range(calendar, sizeof(*calendar));
    cache_invalidate_range(percounter_calendar_slots(*calendar), calendar->notify_slots_count * sizeof(uint64_t));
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
    uint64_t registered = 0;
    uint64_t settled = 0;
    while (true) {
        while (resolved < sink_count && percounter_task_published(counters[sinks[resolved]]))
            ++resolved;
        const bool sinks_done = resolved >= sink_count;
        // The final sink publication follows every registration allocation.
        if (sinks_done || error_poll_count == 63) {
            cache_invalidate_range(&control->async_registered, 2 * sizeof(uint64_t));
            registered = control->async_registered;
            settled = control->async_settled;
            outstanding = registered - settled;
        }
        const uint64_t now = get_sys_cnt_aicpu();
        // A deferred kernel that returned without its condition met shows up in
        // the registration count before any counter moves, so both are progress.
        const uint64_t progress = resolved + registered + settled;
        if (service_args_dump() || progress != last_progress) {
            last_progress = progress;
            last_progress_cycles = now;
            scanned = false;
        }
        if (sinks_done && outstanding == 0) {
            if (timing != nullptr) timing->sinks_observed_cycles = now;
            break;
        }
        if (++error_poll_count == 64) {
            error_poll_count = 0;
            chip_swimlane_aicpu_poll_self_scheduled_cores(thread_idx, aicpu_thread_count, runtime->get_worker_count());
            cache_invalidate_range(&control->lane_error, sizeof(control->lane_error));
            if (control->lane_error != 0) {
                error = control->lane_error;
                cache_invalidate_range(&control->lane_error_claim, 3 * sizeof(uint64_t));
                const int64_t task =
                    control->lane_error_claim == 2 ? static_cast<int64_t>(control->lane_error_task) - 1 : -1;
                LOG_ERROR(
                    "A5 HBG calendar: lane reported error %" PRIu64 "; task=%" PRId64 " detail=%" PRIu64 "; %" PRIu64
                    " of %" PRIu64 " sinks complete",
                    error, task, control->lane_error_detail, resolved, sink_count
                );
                break;
            }
            error = percounter_graph_prepare_error(control);
            if (error != 0) break;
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
                    "A5 HBG calendar: no progress; %" PRIu64 " of %" PRIu64 " sinks complete, %" PRIu64
                    " deferred completions outstanding",
                    resolved, sink_count, outstanding
                );
                break;
            }
        }
        SPIN_WAIT_HINT();
    }
    // An assistant still preparing a failed run stops at its next slice.
    percounter_graph_prepare_stop(control, error);
    percounter_graph_prepare_report(control, start_cycles);
    if (timing != nullptr) {
        timing->observe_end_cycles = get_sys_cnt_aicpu();
        cache_flush_range(timing, sizeof(*timing));
    }
    if (error == 0) return 0;
    (void)latch_aicore_scheduler_runtime_error(&header->sched_error_code, error);
    const int32_t rc = runtime_status_from_error_code(header->sched_error_code.load(std::memory_order_acquire));
    return rc != 0 ? rc : -1;
}

}  // namespace simpler::percounter
