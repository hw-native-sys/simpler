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
#include <cstdio>

#include "aicpu/args_dump_aicpu.h"
#include "aicpu/aicpu_device_config.h"
#include "aicpu/device_phase_aicpu.h"
#include "aicpu/device_time.h"
#include "runtime_core.h"
#include "spin_hint.h"

using simpler::tmr::OrchestrationSetupFailure;
using simpler::tmr::SharedFailure;

bool SchedulerContext::should_latch_timeout(int32_t thread_idx, int32_t task_count) {
    // Each owner enforces its own deadline, including during orchestration.
    if (core_trackers_[thread_idx].has_any_running_cores()) return true;

    // A cleared core can still have a completion awaiting batch publication.
    // Count only owners that reached their own idle deadline after observing
    // the final task count. Orchestration threads never participate.
    if (task_count == 0) return false;
    if (completed_tasks_.load(std::memory_order_relaxed) >= task_count) return false;
    while (!is_completed()) {
        // A sync-start drain needs every scheduler to participate in its ACK.
        if (drain_state_.sync_start_pending.load(std::memory_order_acquire) != 0) {
            idle_deadlines_.withdraw(thread_idx);
            return false;
        }
        switch (idle_deadlines_.observe(thread_idx, active_sched_threads_)) {
        case IdleDecision::Poll:
            return false;
        case IdleDecision::Confirm:
            SPIN_WAIT_HINT();
            break;
        case IdleDecision::Timeout:
            return completed_tasks_.load(std::memory_order_relaxed) < task_count;
        }
    }
    return false;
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

StallClassification SchedulerContext::classify_stall_reason(
    int32_t thread_idx, int32_t idle_iterations, int32_t last_progress_count
) const {
    StallClassification cls{};
    cls.orch_done = orchestrator_done_.load(std::memory_order_acquire);
    cls.stuck_task_id = TaskId::invalid();
    cls.stuck_core = -1;
    TaskId async_task_id = TaskId::invalid();
    const bool report = idle_iterations >= 0;
    const CoreTracker *tracker =
        thread_idx >= 0 && thread_idx < active_sched_threads_ ? &core_trackers_[thread_idx] : nullptr;
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
        SharedMemoryRingHeader &ring = *sched_->ring_sched_states[r].ring;
        int32_t ring_task_count = ring.fc.current_task_index.load(std::memory_order_acquire);
        cls.total += ring_task_count;
        // Scan only live task_ids [last_task_alive, current_task_index): slots
        // wrap (slot = task_id % window), so starting at 0 re-reads each live
        // slot once per earlier task_id and inflates the scan_* counts.
        int32_t ring_task_start = ring.fc.last_task_alive.load(std::memory_order_relaxed);
        for (int32_t si = ring_task_start; si < ring_task_count; si++) {
            ChipTaskSlotState &slot_state = ring.get_slot_state_by_task_id(si);
            ChipTaskState st = slot_state.task_state.load(std::memory_order_relaxed);
            if (st >= CHIP_TASK_COMPLETED) continue;
            // A running slot is pinned until this scheduler accepts its completion.
            // Peer dispatch fields remain mutable even after emergency shutdown starts.
            char running_on[192] = {0};
            int32_t pos = 0;
            int32_t run_core = -1;
            for (int32_t i = 0; tracker && i < tracker->core_num() && pos + 32 < (int32_t)sizeof(running_on); ++i) {
                const int32_t cid = tracker->core_ids()[i];
                if (core_exec_states_[cid].running_slot_state != &slot_state) continue;
                if (run_core < 0) run_core = cid;
                if (!report) break;
                const char *sname = subslot_name(core_exec_states_[cid].running_subslot);
                int32_t written = snprintf(
                    running_on + pos, sizeof(running_on) - pos, "%score=%d(%s)", pos == 0 ? "" : " ", cid, sname
                );
                if (written > 0) pos += written;
            }

            // The head precedes descriptor binding. Orchestration may recycle
            // unowned slots or finish wiring an early-dispatched task's fanin.
            const int32_t rc = slot_state.fanin_refcount.load(std::memory_order_acquire);
            if (run_core < 0 && (!cls.orch_done || rc == 0)) continue;
            const int32_t fi = cls.orch_done ? slot_state.fanin_count : -1;
            const auto &task = *slot_state.task;
            const uint64_t task_id = TaskId::to_uint64(task.task_id);
            if (run_core >= 0) {
                if (cls.cnt_running == 0) {
                    cls.stuck_task_id = task.task_id;
                    cls.stuck_core = run_core;
                }
                cls.cnt_running++;
                if (!report || cls.cnt_running > STALL_DUMP_READY_MAX) continue;
                LOG_WARN(
                    "[STALL thread=%d idle_iterations=%d] TASK ring=%d task_id=0x%" PRIx64
                    " state=RUNNING fanin_refcount=%d/%d kernels=[aic:%d aiv0:%d aiv1:%d] "
                    "running_on=[owner_thread=%d cores=[%s]]",
                    thread_idx, idle_iterations, r, task_id, rc, fi, task.kernel_id[0], task.kernel_id[1],
                    task.kernel_id[2], thread_idx, running_on
                );
                continue;
            }
            if (slot_state.has_finished_deferred_subtasks()) {
                if (cls.cnt_async_wait == 0) async_task_id = task.task_id;
                cls.cnt_async_wait++;
                if (!report || cls.cnt_async_wait > STALL_DUMP_READY_MAX) continue;
                LOG_WARN(
                    "[STALL thread=%d idle_iterations=%d] TASK ring=%d task_id=0x%" PRIx64
                    " state=ASYNC_WAIT fanin_refcount=%d/%d subtasks_done=%d/%d",
                    thread_idx, idle_iterations, r, task_id, rc, fi,
                    slot_state.completed_subtasks.load(std::memory_order_relaxed), slot_state.total_required_subtasks
                );
                continue;
            }
            if (rc >= fi) {
                cls.cnt_ready++;
                if (!report || cls.cnt_ready > STALL_DUMP_READY_MAX) continue;
                LOG_WARN(
                    "[STALL thread=%d idle_iterations=%d] TASK ring=%d task_id=0x%" PRIx64
                    " state=READY   fanin_refcount=%d/%d kernels=[aic:%d aiv0:%d aiv1:%d]",
                    thread_idx, idle_iterations, r, task_id, rc, fi, task.kernel_id[0], task.kernel_id[1],
                    task.kernel_id[2]
                );
                continue;
            }
            cls.cnt_waiting++;
            if (!report || cls.cnt_waiting > STALL_DUMP_WAIT_MAX) continue;
            LOG_WARN(
                "[STALL thread=%d idle_iterations=%d] TASK ring=%d task_id=0x%" PRIx64
                " state=WAIT    fanin_refcount=%d/%d kernels=[aic:%d aiv0:%d aiv1:%d] missing_deps=%d",
                thread_idx, idle_iterations, r, task_id, rc, fi, task.kernel_id[0], task.kernel_id[1],
                task.kernel_id[2], fi - rc
            );
        }
    }
    cls.completed = completed_tasks_.load(std::memory_order_relaxed);
    cls.detail =
        classify_stall_detail(cls.cnt_running, cls.cnt_ready, cls.cnt_waiting, cls.cnt_async_wait, cls.orch_done);
    if (cls.detail == SIMPLER_STALL_DETAIL_ASYNC_WAIT) cls.stuck_task_id = async_task_id;
    if (report) {
        LOG_WARN(
            "[STALL thread=%d idle_iterations=%d] SUMMARY completed=%d/%d last_progress_iteration=%d "
            "scan_ready=%d scan_waiting=%d scan_running=%d scan_async_wait=%d running_scope=owner",
            thread_idx, idle_iterations, cls.completed, cls.total, last_progress_count, cls.cnt_ready, cls.cnt_waiting,
            cls.cnt_running, cls.cnt_async_wait
        );
    }
    return cls;
}

void SchedulerContext::log_shutdown_stall_snapshot(
    int32_t trigger_thread_idx, int32_t trigger_idle_iterations, int32_t trigger_last_progress_count, const char *reason
) {
    LOG_WARN(
        "[SHUTDOWN_SNAPSHOT trigger_thread=%d reason=%s idle_iterations=%d] "
        "dumping shared state and reporting scheduler cores",
        trigger_thread_idx, reason, trigger_idle_iterations
    );
    if (sched_ == nullptr) {
        LOG_WARN(
            "[SHUTDOWN_SNAPSHOT trigger_thread=%d reason=%s] scheduler runtime is not bound; "
            "skipping stall diagnostics",
            trigger_thread_idx, reason
        );
        return;
    }
    classify_stall_reason(trigger_thread_idx, trigger_idle_iterations, trigger_last_progress_count);
    if (trigger_thread_idx >= 0 && trigger_thread_idx < active_sched_threads_) {
        log_stall_diagnostics(trigger_thread_idx, trigger_idle_iterations, StallDumpReport::Shutdown);
    }
    AICoreCompletionMailbox *mailbox = rt_ != nullptr ? rt_->aicore_mailbox : nullptr;
    sched_->async_wait_list.log_diagnostics(mailbox, reason);
}
