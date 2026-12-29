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
#include <atomic>
#include <cstdint>

#include "aicpu/chip_swimlane_collector_aicpu.h"
#include "aicpu/device_phase_aicpu.h"
#include "common/runtime_phase.h"
#include "common/core_swimlane_profiling.h"
#include "aicpu_executor.h"
#include "supervisor.h"
#include "runtime.h"
#include "scheduler_timeout.h"
#include "spin_hint.h"

namespace {

struct OneshotMonitor {
    AicoreLifecycle *lifecycle{nullptr};
    simpler::percounter::PercounterControl *control{nullptr};
    SharedMemoryHeader *header{nullptr};
    const simpler::percounter::CalendarHeader *calendar{nullptr};
    simpler::percounter::PercounterGraphPrepare *graph_prepare{nullptr};
    simpler::percounter::CalendarProgressWatchdog watchdog;
    size_t last_remaining{SIZE_MAX};
    int32_t last_retired{0};
    uint64_t last_published_step{0};
    uint32_t last_assembled_cut{0};
    uint32_t polls{0};

    // The shared header holds the first error before any participant claims cleanup.
    void abort_latched_run() {
        if (!lifecycle->claim_oneshot_abort()) return;
        if (graph_prepare != nullptr)
            simpler::percounter::calendar_abort_pending_graph_prepare(control, *graph_prepare);
        lifecycle->complete_oneshot_abort();
    }

    void trigger_timeout_abort() {
        if (latch_aicore_scheduler_runtime_error(
                &header->sched_error_code, static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT)
            )) {
            uint64_t resolved = 0;
            uint64_t completion_target = 0;
            simpler::percounter::percounter_observe_completion_counts(control, calendar, resolved, completion_target);
            LOG_ERROR(
                "A5 HBG calendar: no progress; %" PRIu64 " of %" PRIu64 " completion credits observed, %" PRIu64
                " deferred completions outstanding",
                resolved, completion_target, watchdog.outstanding()
            );
        }
        abort_latched_run();
    }

    bool abort_if_failed() {
        if (lifecycle->oneshot_teardown_deadline() != 0) return true;
        if (header->sched_error_code.load(std::memory_order_acquire) == SIMPLER_ERROR_NONE) {
            if (graph_prepare != nullptr && simpler::percounter::calendar_prepare_failed(*graph_prepare)) {
                simpler::percounter::percounter_report_graph_prepare_error(*graph_prepare, header);
            } else if (simpler::percounter::percounter_check_lane_error(control, *header, 0, 0, calendar) == 0) {
                return false;
            }
        }
        abort_latched_run();
        return true;
    }

    bool check_abort_or_progress(bool cheap_progress) {
        if (abort_if_failed()) return false;
        if (calendar->has_deferred_tasks != 0) {
            cheap_progress |= watchdog.poll_deferred();
        }
        if (cheap_progress) {
            watchdog.reset();
            return true;
        }
        if (!watchdog.stalled(*calendar, get_sys_cnt_aicpu())) return true;
        trigger_timeout_abort();
        return false;
    }

    bool step_prepare(bool made_progress) {
        if (lifecycle->oneshot_teardown_deadline() != 0) return false;
        if (!made_progress) SPIN_WAIT_HINT();
        if ((++polls & 63U) != 0) {
            if (made_progress) watchdog.reset();
            return true;
        }
        bool tracked_progress = made_progress;
        if (graph_prepare != nullptr) {
            const uint64_t published = __atomic_load_n(&graph_prepare->published_step, __ATOMIC_ACQUIRE);
            const uint32_t assembled = __atomic_load_n(&graph_prepare->assembled_lane_cut, __ATOMIC_ACQUIRE);
            if (published != last_published_step || assembled != last_assembled_cut) {
                last_published_step = published;
                last_assembled_cut = assembled;
                tracked_progress = true;
            }
        }
        return check_abort_or_progress(tracked_progress);
    }

    void finish_prepare() {
        (void)abort_if_failed();
        watchdog.reset();
    }

    static uint64_t poll_callback(void *context, size_t remaining, uint64_t current_deadline) {
        auto *self = static_cast<OneshotMonitor *>(context);
        const uint64_t shared = self->lifecycle->oneshot_teardown_deadline();
        if (shared != 0) return shared;
        if ((++self->polls & 63U) != 0) return current_deadline;
        const int32_t retired = self->lifecycle->retired_core_count();
        bool cheap_progress = false;
        if (remaining != self->last_remaining || retired != self->last_retired) {
            self->last_remaining = remaining;
            self->last_retired = retired;
            cheap_progress = true;
        }
        if (self->check_abort_or_progress(cheap_progress)) return current_deadline;
        const uint64_t updated = self->lifecycle->oneshot_teardown_deadline();
        return updated != 0 ? updated : current_deadline;
    }
};

}  // namespace

bool AicpuExecutor::schedules_on_aicore(const Runtime *runtime) const {
    return simpler::percounter::percounter_mode_enabled(runtime);
}

int32_t AicpuExecutor::post_handshake_init(Runtime *runtime) {
    if (is_chip_swimlane_enabled() && runtime->dev.chip_swimlane_level == 1)
        chip_swimlane_aicpu_use_self_scheduled_cores();
    const int32_t early_state = early_graph_state_.load(std::memory_order_acquire);
    if (early_state < 0 || (early_state > 0 && early_graph_invalid_.load(std::memory_order_acquire))) {
        LOG_ERROR("A5 HBG calendar: invalid execution image or worker topology");
        return -1;
    }
    uint64_t bootstrap_bytes = 0;
    const uint64_t prep_start = early_state == kEarlyNone ? get_sys_cnt_aicpu() : 0;
    const int32_t rc = simpler::percounter::percounter_post_handshake_init(
        runtime, aicore_lifecycle_, scheduler_timeout_cycles(), early_state > 0, early_state > 0, &bootstrap_bytes
    );
    if (rc == 0) {
        const auto *control = simpler::percounter::percounter_control(runtime);
        if (control != nullptr && control->graph_invocation_count != 0)
            graph_prepare_initialized_.store(true, std::memory_order_release);
        if (bootstrap_bytes != 0) {
            auto &leader_early = early_graph_threads_[0];
            if (leader_early.start_cycles == 0) leader_early.start_cycles = prep_start;
            leader_early.bytes_written += bootstrap_bytes;
            leader_early.end_cycles = get_sys_cnt_aicpu();
        }
    }
    return rc;
}

void AicpuExecutor::publish_partition(Runtime *runtime, int32_t tidx, int32_t) {
    if (tidx != 0) return;
    auto *timing = simpler::percounter::percounter_aicpu_timing(simpler::percounter::percounter_control(runtime), tidx);
    if (timing != nullptr) timing->ready_publish_start_cycles = get_sys_cnt_aicpu();
    aicore_lifecycle_.publish_lifecycle_start();
    if (timing != nullptr) {
        timing->ready_publish_end_cycles = get_sys_cnt_aicpu();
        cache_flush_range(timing, sizeof(*timing));
    }
}

int32_t AicpuExecutor::supervise(Runtime *runtime, int32_t thread_idx) {
    AicpuPhaseTimer sched_timer(device_phase::Sched, thread_idx);
    sched_timer.start();
    CoreSwimlaneCheckpointTimer core_swimlane_timer;
    const int32_t rc = simpler::percounter::percounter_supervise(
        runtime, scheduler_timeout_cycles(), aicpu_thread_num_, thread_idx, [this, thread_idx, &core_swimlane_timer] {
            if (core_swimlane_timer.due()) aicore_lifecycle_.checkpoint_core_swimlane_partition(thread_idx);
            return service_args_dump(thread_idx);
        }
    );
    sched_timer.finish();
    return rc;
}

bool AicpuExecutor::can_retire_without_supervisor(Runtime *runtime) const {
    if (!aicore_lifecycle_.uses_lifecycle_broadcast()) return false;
    if (args_dump_services_ != nullptr || is_chip_swimlane_enabled() || is_core_swimlane_incremental_copy_enabled())
        return false;
    if (runtime == nullptr || runtime->dev.host_total_tasks < 0 || runtime->get_gm_sm_ptr() == nullptr) return false;
    return simpler::percounter::percounter_control(runtime) != nullptr;
}

void AicpuExecutor::run_oneshot_partition(
    Runtime *runtime, int32_t thread_idx, bool parallel_urma, int32_t *run_rc, int32_t *shutdown_rc
) {
    AicpuPhaseTimer sched_timer(device_phase::Sched, thread_idx);
    sched_timer.start();
    auto *control = simpler::percounter::percounter_control(runtime);
    auto *header = static_cast<SharedMemoryHeader *>(runtime->get_gm_sm_ptr());
    const auto *calendar = simpler::percounter::calendar_header_at(control);
    auto *graph_prepare =
        control->graph_invocation_count != 0 && simpler::percounter::valid_calendar_graph_prepare_region(control) ?
            simpler::percounter::percounter_region<simpler::percounter::PercounterGraphPrepare>(
                control, control->graph_prepare_offset
            ) :
            nullptr;
    OneshotMonitor monitor{&aicore_lifecycle_,
                           control,
                           header,
                           calendar,
                           graph_prepare,
                           simpler::percounter::CalendarProgressWatchdog(*control, scheduler_timeout_cycles())};

    if (prepare_graphs_) {
        uint64_t prepared = 0;
        uint64_t written = 0;
        while (simpler::percounter::calendar_graph_prepare_step(runtime, control, thread_idx, &prepared, &written)) {
            const bool made_progress = (prepared != 0 || written != 0);
            prepared = 0;
            written = 0;
            if (!monitor.step_prepare(made_progress)) break;
        }
        monitor.finish_prepare();
    }

    uint64_t poll_end = 0;
    *shutdown_rc = aicore_lifecycle_.finish_shutdown_partition(
        thread_idx, runtime, &OneshotMonitor::poll_callback, &monitor, sched_timer.enabled() ? &poll_end : nullptr
    );
    sched_timer.finish(poll_end);
    (void)monitor.abort_if_failed();
    if (parallel_urma) {
        // Other partitions may still be executing after the last local ACK.
        retirement_arrived_.fetch_add(1, std::memory_order_acq_rel);
        while (retirement_arrived_.load(std::memory_order_acquire) < aicpu_thread_num_) {
            const uint64_t deadline = OneshotMonitor::poll_callback(&monitor, 0, UINT64_MAX);
            if (deadline != UINT64_MAX && get_sys_cnt_aicpu() > deadline) break;
            SPIN_WAIT_HINT();
        }
    }
    *run_rc = runtime_status_from_error_code(header->sched_error_code.load(std::memory_order_acquire));
}

// Materialize pending Graphs in parallel with AICore execution, then service diagnostics until shutdown.
void AicpuExecutor::await_shutdown(Runtime *runtime, int32_t thread_idx) {
    AicpuPhaseTimer sched_timer(device_phase::Sched, thread_idx);
    sched_timer.start();
    CoreSwimlaneCheckpointTimer core_swimlane_timer;
    auto *control = simpler::percounter::percounter_control(runtime);
    auto *timing = simpler::percounter::percounter_aicpu_timing(control, thread_idx);
    const bool poll_swimlane = is_chip_swimlane_enabled() && runtime->dev.chip_swimlane_level == 1;
    uint32_t checks = 0;
    if (prepare_graphs_ && control != nullptr) {
        if (timing != nullptr && timing->graph_prepare_start_cycles == 0)
            timing->graph_prepare_start_cycles = get_sys_cnt_aicpu();
        uint64_t prepared = 0;
        uint64_t written = 0;
        while (!shutdown_ready_.load(std::memory_order_acquire) &&
               simpler::percounter::calendar_graph_prepare_step(runtime, control, thread_idx, &prepared, &written)) {
            if (core_swimlane_timer.due()) aicore_lifecycle_.checkpoint_core_swimlane_partition(thread_idx);
            service_args_dump(thread_idx);
            if (poll_swimlane && ++checks == 64) {
                checks = 0;
                chip_swimlane_aicpu_poll_self_scheduled_cores(
                    thread_idx, aicpu_thread_num_, runtime->get_worker_count()
                );
            }
        }
        if (timing != nullptr) {
            timing->graph_tasks_prepared += prepared;
            timing->calendar_bytes_written += written;
            if (prepared != 0 || written != 0 || timing->graph_prepare_end_cycles == 0)
                timing->graph_prepare_end_cycles = get_sys_cnt_aicpu();
        }
    }
    if (timing != nullptr) timing->shutdown_start_cycles = get_sys_cnt_aicpu();
    while (!shutdown_ready_.load(std::memory_order_acquire)) {
        if (core_swimlane_timer.due()) aicore_lifecycle_.checkpoint_core_swimlane_partition(thread_idx);
        service_args_dump(thread_idx);
        if (poll_swimlane && ++checks == 64) {
            checks = 0;
            chip_swimlane_aicpu_poll_self_scheduled_cores(thread_idx, aicpu_thread_num_, runtime->get_worker_count());
        }
        SPIN_WAIT_HINT();
    }
    sched_timer.finish();
    if (timing != nullptr) {
        timing->shutdown_end_cycles = get_sys_cnt_aicpu();
        cache_flush_range(timing, sizeof(*timing));
    }
}

int32_t AicpuExecutor::settle_run_error(Runtime *runtime) {
    return simpler::percounter::percounter_settle_run_error(
        runtime, graph_prepare_initialized_.load(std::memory_order_acquire)
    );
}
