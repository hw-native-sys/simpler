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
#include "scheduler/scheduler_context.h"

#include <cinttypes>

#include "aicpu/args_dump_aicpu.h"
#include "aicpu/aicpu_device_config.h"
#include "aicpu/device_phase_aicpu.h"
#include "aicpu/device_time.h"
#include "runtime_core.h"

using simpler::tmr::OrchestrationSetupFailure;
using simpler::tmr::SharedFailure;

bool SchedulerContext::self_owns_running_task(int32_t thread_idx) const {
    const int32_t *cores = core_trackers_[thread_idx].core_ids();
    int32_t core_num = core_trackers_[thread_idx].core_num();
    for (int32_t i = 0; i < core_num; i++) {
        if (core_exec_states_[cores[i]].running_slot_state != nullptr) {
            return true;
        }
    }
    return false;
}

bool SchedulerContext::should_latch_timeout(int32_t thread_idx, int32_t task_count) const {
    // A running dispatch is subject to its owner's own idle budget.
    if (self_owns_running_task(thread_idx)) return true;

    // Only diagnose a WAIT-only deadlock after this dispatch iteration
    // observed the final count. Work published mid-iteration must get a
    // chance to dispatch before an idle thread can declare it stuck.
    if (task_count == 0 || completed_tasks_.load(std::memory_order_relaxed) >= task_count) return false;
    for (int32_t t = 0; t < aicpu_thread_num_; ++t) {
        if (t != thread_idx && self_owns_running_task(t)) return false;
    }
    return true;
}

void SchedulerContext::handle_failure(int32_t thread_idx, simpler::tmr::LocalSchedulerFailure failure) {
    // The detecting thread publishes the first code before waking the other schedulers to retire their own cores.
    latch_scheduler_error(failure.header, thread_idx, failure.code);
    completed_.store(true, std::memory_order_release);
}

void SchedulerContext::handle_failure(Runtime *runtime, int32_t thread_idx, const simpler::tmr::Failure &failure) {
    if (const auto *setup = std::get_if<OrchestrationSetupFailure>(&failure)) {
        // No bound scheduler or valid error header yet. Wake peers to skip dispatch,
        // retire their own cores and meet the reporting thread at the completion gate.
        setup->runtime_init_ready.store(true, std::memory_order_release);
        return;
    }

    const auto *shared = std::get_if<SharedFailure>(&failure);
    const bool from_orch = shared != nullptr && shared->source == SharedFailure::Source::Orchestrator;
    const bool tensor_wait = from_orch && shared->code == SIMPLER_ERROR_TENSOR_WAIT_TIMEOUT;
    if (shared != nullptr && thread_idx >= 0) {
        LOG_ERROR(
            "Thread %d: %s fatal error detected (code=%d)", thread_idx, from_orch ? "Orchestrator" : "Scheduler",
            shared->code
        );
        if (tensor_wait) log_owned_dispatch_records(thread_idx, StallDumpReport::Shutdown);
    }

    retire_after_failure(runtime, thread_idx, failure);
}
