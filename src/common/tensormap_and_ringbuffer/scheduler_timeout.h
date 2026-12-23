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

#include "runtime_status/error_codes.h"
#include "runtime_status/scheduler_error.h"
#include "shared_memory.h"

// A scheduler that reached its idle deadline keeps polling while peers
// are active. Once all have reported, each must confirm at a loop boundary
// before dispatch stops. An owner still publishing a completion or starting
// new work can withdraw its report and invalidate all confirmations.
enum class IdleDecision { Poll, Confirm, Timeout };

class IdleDeadlines {
public:
    void reset() { state_.store(0, std::memory_order_relaxed); }

    __attribute__((noinline)) void withdraw(int32_t owner) {
        state_.fetch_and(kReports & ~(1U << owner), std::memory_order_acq_rel);
    }

    IdleDecision observe(int32_t owner, int32_t schedulers) {
        const uint32_t bit = 1U << owner;
        const uint32_t all = (1U << schedulers) - 1;
        auto state = state_.load(std::memory_order_acquire);
        if (!(state & bit)) state = state_.fetch_or(bit, std::memory_order_acq_rel) | bit;
        while ((state & kReports) == all) {
            const uint32_t confirmed = state | (bit << kShift);
            if (confirmed == state || state_.compare_exchange_weak(state, confirmed, std::memory_order_acq_rel)) {
                return (confirmed >> kShift) == all ? IdleDecision::Timeout : IdleDecision::Confirm;
            }
        }
        return IdleDecision::Poll;
    }

private:
    static constexpr unsigned kShift = 16;
    static constexpr uint32_t kReports = (1U << kShift) - 1;
    static_assert(PLATFORM_MAX_AICPU_THREADS <= kShift);
    std::atomic<uint32_t> state_{0};
};

// Counts and task identity observed by a TMR scheduler at the no-progress deadline.
struct StallClassification {
    int32_t detail;          // SIMPLER_STALL_DETAIL_*
    int32_t cnt_running;     // tasks observed RUNNING on the reporter's cores
    int32_t cnt_ready;       // other fanin-satisfied tasks, possibly running on a peer
    int32_t cnt_waiting;     // still waiting on fanin
    int32_t cnt_async_wait;  // all AICore subtasks finished, deferred completion pending
    int32_t completed;       // completed_tasks_ snapshot
    int32_t total;           // current run ring heads summed at timeout
    int32_t orch_done;       // orchestrator_done flag (0/1)
    TaskId stuck_task_id;    // S1/S6: first task in the dominant class, invalid() if none
    int32_t stuck_core;      // S1: core hosting it (-1 if none)
};

inline void note_scheduler_reporter(SharedMemoryHeader *header, int32_t thread_idx) {
    if (thread_idx >= 0 && thread_idx < 32) {
        header->sched_error_bitmap.fetch_or(1U << static_cast<uint32_t>(thread_idx), std::memory_order_acq_rel);
    }
}

// The first reporter owns the error and its thread identity. Later reporters
// still contribute their bits, including when a different code won the latch.
inline bool latch_scheduler_error(SharedMemoryHeader *header, int32_t thread_idx, int32_t code) {
    if (header == nullptr || code == SIMPLER_ERROR_NONE) return false;
    const bool first = try_latch_runtime_error(header->sched_error_code, code);
    if (first) header->sched_error_thread.store(thread_idx, std::memory_order_release);
    note_scheduler_reporter(header, thread_idx);
    return first;
}

// A deadline can coincide with a peer's report or even normal completion.
inline int32_t scheduler_timeout_status(const SharedMemoryHeader *header) {
    if (header == nullptr) return -SIMPLER_ERROR_SCHEDULER_TIMEOUT;
    return runtime_status_from_error_codes(
        header->orch_error_code.load(std::memory_order_acquire),
        header->sched_error_code.load(std::memory_order_acquire)
    );
}

// Only the reporter that won the timeout latch may publish its snapshot.
// The emergency shutdown owner is elected independently.
inline void publish_scheduler_timeout_snapshot(SharedMemoryHeader *header, const StallClassification &cls) {
    header->sched_stall_completed.store(cls.completed, std::memory_order_relaxed);
    header->sched_stall_total.store(cls.total, std::memory_order_relaxed);
    header->sched_stall_cnt_running.store(cls.cnt_running, std::memory_order_relaxed);
    header->sched_stall_cnt_ready.store(cls.cnt_ready, std::memory_order_relaxed);
    header->sched_stall_cnt_waiting.store(cls.cnt_waiting, std::memory_order_relaxed);
    header->sched_stall_cnt_async_wait.store(cls.cnt_async_wait, std::memory_order_relaxed);
    header->sched_stall_orch_done.store(cls.orch_done, std::memory_order_relaxed);
    header->sched_stall_task_id.store(cls.stuck_task_id, std::memory_order_relaxed);
    header->sched_stall_core.store(cls.stuck_core, std::memory_order_relaxed);
    // detail published last (release) so a host reading a non-NONE detail
    // sees the locators above already settled.
    header->sched_stall_detail.store(cls.detail, std::memory_order_release);
}
