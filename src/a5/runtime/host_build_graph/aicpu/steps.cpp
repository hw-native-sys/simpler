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

#include "aicpu/aicpu_device_config.h"
#include "aicpu/chip_swimlane_collector_aicpu.h"
#include "aicpu_executor.h"
#include "common/platform_config.h"
#include "supervisor.h"
#include "runtime.h"
#include "scheduler/scheduler_watchdog.h"
#include "spin_hint.h"

namespace {

// The same budget host_build_graph's own waits use, read from the same knob.
// Its copy of this is file-local to that translation unit.
uint64_t scheduler_timeout_cycles() {
    const int32_t timeout_ms = get_scheduler_timeout_ms();
    return timeout_ms > 0 ? static_cast<uint64_t>(timeout_ms) * (PLATFORM_PROF_SYS_CNT_FREQ / 1000) :
                            SCHEDULER_TIMEOUT_CYCLES;
}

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
    const uint64_t prep_start = early_state == 0 ? get_sys_cnt_aicpu() : 0;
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
    return simpler::percounter::percounter_supervise(
        runtime, scheduler_timeout_cycles(), aicpu_thread_num_, thread_idx, [this, thread_idx] {
            return service_args_dump(thread_idx);
        }
    );
}

// Materialize pending Graphs in parallel with AICore execution, then service diagnostics until shutdown.
void AicpuExecutor::await_shutdown(Runtime *runtime, int32_t thread_idx) {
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
            if (args_dump_services_ != nullptr) service_args_dump(thread_idx);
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
        if (args_dump_services_ != nullptr) service_args_dump(thread_idx);
        if (poll_swimlane && ++checks == 64) {
            checks = 0;
            chip_swimlane_aicpu_poll_self_scheduled_cores(thread_idx, aicpu_thread_num_, runtime->get_worker_count());
        }
        SPIN_WAIT_HINT();
    }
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
