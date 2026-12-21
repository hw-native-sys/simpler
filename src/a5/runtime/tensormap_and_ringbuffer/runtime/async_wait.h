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

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "aicpu/platform_regs.h"
#include "backend/rdma/rdma_completion_scheduler.h"
#include "intrinsic.h"
#include "aicore_completion_mailbox.h"
#include "completion_token.h"
#include "comm/async/arch_backends.h"
#include "platform_comm/async/io.h"
#include "runtime_types.h"
#include "common/unified_log.h"

struct SchedulerState;
struct CompletionStats;

inline constexpr int32_t MAX_ASYNC_WAITS = 64;

// The mailbox transport (has_pending / try_push_condition /
// try_push_normal_done / try_pop) lives as AICoreCompletionMailbox member
// functions in aicore_completion_mailbox.h. This file only holds the
// application layer: translating drained messages into wait-list state.

struct CompletionCondition {
    AsyncEngine engine{ASYNC_ENGINE_SDMA};
    int32_t completion_type{COMPLETION_TYPE_COUNTER};
    bool satisfied{false};
    bool retired{false};
    volatile uint32_t *counter_addr{nullptr};
    uint64_t addr{0};
    uint64_t backend_cookie{0};
    uint32_t expected_value{0};

    CompletionPollResult test() const;
    void retire();
    // Two conditions share one completion resource. SDMA keys on the post-done
    // record address; URMA keys on the workspace handle and queue row. COUNTER,
    // RDMA and CCU never merge.
    bool same_group(const CompletionCondition &other) const;

    // This condition's target is at least as late as `other`'s on the same
    // resource. URMA compares both the CQE and WQ watermarks; SDMA compares the
    // post-done id.
    bool covers(const CompletionCondition &other) const;

    // Replace this condition's target with a later one from the same resource.
    // The resource key fields stay untouched because same_group() already
    // matched them.
    void take_later_target(const CompletionCondition &later);
};

struct TmrPollEnv {
    pto2::rdma_backend::LogFailedCqe on_cqe_error;
};

inline bool CompletionCondition::same_group(const CompletionCondition &other) const {
    if (completion_type != other.completion_type) return false;
    switch (completion_type) {
    case COMPLETION_TYPE_URMA_EVENT_HANDLE:
        return backend_cookie == other.backend_cookie && (addr >> 32) == (other.addr >> 32);
    case COMPLETION_TYPE_SDMA_EVENT_RECORD:
        return addr == other.addr;
    default:
        return false;
    }
}

inline bool CompletionCondition::covers(const CompletionCondition &other) const {
    if (completion_type != other.completion_type) return false;
    switch (completion_type) {
    case COMPLETION_TYPE_URMA_EVENT_HANDLE: {
        const uint32_t bb = static_cast<uint32_t>(addr);
        const uint32_t other_bb = static_cast<uint32_t>(other.addr);
        if (!simpler::comm::async::urma::has_reached(expected_value, other.expected_value) ||
            !simpler::comm::async::urma::has_reached(bb, other_bb)) {
            return false;
        }
        // Each additional CQE must advance at least one SQ basic block. If the
        // deltas disagree, keep the pair separate so poll_row can reject the
        // inconsistent target instead of folding it away.
        return (expected_value - other.expected_value) <= (bb - other_bb);
    }
    case COMPLETION_TYPE_SDMA_EVENT_RECORD:
        return backend_cookie >= other.backend_cookie;
    default:
        return false;
    }
}

inline void CompletionCondition::take_later_target(const CompletionCondition &later) {
    addr = later.addr;
    expected_value = later.expected_value;
    backend_cookie = later.backend_cookie;
    counter_addr = later.counter_addr;
}

inline CompletionPollResult CompletionCondition::test() const {
    if (satisfied) {
        return {CompletionPollState::READY, SIMPLER_ERROR_NONE};
    }
    if (completion_type == COMPLETION_TYPE_COUNTER && counter_addr == nullptr) {
        return {CompletionPollState::FAILED, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID};
    }
    simpler::comm::async::HostAtomicIo io;
    simpler::comm::async::CompletionToken token;
    token.addr = addr;
    token.expected_value = expected_value;
    token.engine = static_cast<uint32_t>(engine);
    token.completion_type = completion_type;
    token.backend_cookie = backend_cookie;
    const auto result = simpler::comm::async::poll_completion(token, io, TmrPollEnv{});
    if (result.state == CompletionPollState::FAILED) {
        LOG_ERROR(
            "async completion failed: type=%d engine=%u addr=0x%llx cookie=%llu expected=%u error=%d", completion_type,
            static_cast<unsigned>(engine), static_cast<unsigned long long>(addr),
            static_cast<unsigned long long>(backend_cookie), expected_value, result.error_code
        );
    }
    return result;
}

inline void CompletionCondition::retire() {
    if (retired) return;
    simpler::comm::async::CompletionToken token;
    token.addr = addr;
    token.expected_value = expected_value;
    token.engine = static_cast<uint32_t>(engine);
    token.completion_type = completion_type;
    token.backend_cookie = backend_cookie;
    simpler::comm::async::retire_completion(token, TmrPollEnv{});
    retired = true;
}

struct AsyncWaitEntry {
    ChipTaskSlotState *slot_state{nullptr};
    TaskId task_token{TaskId::invalid()};
    CompletionCondition conditions[MAX_COMPLETIONS_PER_TASK];
    int32_t condition_count{0};
    int32_t waiting_completion_count{0};
    bool normal_done{false};
};

struct AsyncPollResult {
    int32_t completed{0};
    int32_t error_code{SIMPLER_ERROR_NONE};
    ChipTaskSlotState *failed_slot_state{nullptr};
};

inline const char *async_engine_name(AsyncEngine engine) {
    switch (engine) {
    case ASYNC_ENGINE_SDMA:
        return "SDMA";
    case ASYNC_ENGINE_ROCE:
        return "ROCE";
    case ASYNC_ENGINE_URMA:
        return "URMA";
    case ASYNC_ENGINE_CCU:
        return "CCU";
    default:
        return "UNKNOWN";
    }
}

struct AsyncWaitList {
    std::atomic<int32_t> busy{0};
    AsyncWaitEntry entries[MAX_ASYNC_WAITS];
    // The dispatch loop reads count as a polling hint. Entry access and
    // count updates during scheduling are serialized by busy.
    std::atomic<int32_t> count{0};
    // Diagnostic: counts every FIN-side try_push that hit a full mailbox.
    // Expected to stay zero on real workloads (ring is 4096 entries); a
    // non-zero value means consumers are too slow or the ring is undersized.
    // Read by scheduler shutdown / l2 perf summary; not on the hot path.
    std::atomic<uint64_t> mpsc_skipped_count{0};

    void reset_for_reuse() {
        busy.store(0, std::memory_order_relaxed);
        count.store(0, std::memory_order_relaxed);
        mpsc_skipped_count.store(0, std::memory_order_relaxed);
    }

    bool needs_poll(AICoreCompletionMailbox &mailbox) const {
        return count.load(std::memory_order_relaxed) > 0 || mailbox.has_pending();
    }

    bool try_lock() {
        int32_t expected = 0;
        return busy.compare_exchange_strong(expected, 1, std::memory_order_acquire, std::memory_order_relaxed);
    }

    void unlock() { busy.store(0, std::memory_order_release); }

    AsyncWaitEntry *find_entry_by_token(TaskId token, int32_t entry_count) {
        for (int32_t i = 0; i < entry_count; i++) {
            if (entries[i].task_token == token) return &entries[i];
        }
        return nullptr;
    }

    // Captures the side-channel a scheduler-aware drain needs to complete
    // NotDeferred tasks inline (without storing a transient entry in
    // entries[]).
    struct DrainCompletionSink {
        SchedulerState *sched{nullptr};
        ChipTaskSlotState **deferred_release_slot_states{nullptr};
        int32_t *deferred_release_count{nullptr};
        int32_t deferred_release_capacity{0};
        int32_t inline_completed{0};
#if SIMPLER_SCHED_PROFILING
        int32_t thread_idx{0};
#endif

        bool can_inline_complete() const { return sched != nullptr; }
    };

    // Inline-complete a NotDeferred task during drain. Returns false on
    // deferred_release_slot_states overflow.
    bool try_inline_complete_locked(DrainCompletionSink &sink, ChipTaskSlotState &slot_state);

    // Single-consumer drain: pop each published message in tail order and
    // translate it into wait-list state. An empty sink (sched == nullptr) just
    // materializes entries; a sched-aware sink additionally inline-completes
    // lonely NotDeferred NORMAL_DONEs without ever growing entries[].
    int32_t drain_aicore_completion_mailbox_locked(
        AICoreCompletionMailbox *aicore_mailbox, DrainCompletionSink &sink, int32_t &error_code
    ) {
        error_code = SIMPLER_ERROR_NONE;
        if (aicore_mailbox == nullptr) return 0;

        int32_t drained = 0;
        AICoreCompletionMsgView msg;
        // try_pop is the transport layer (seq-gated, in-order dequeue); this
        // loop is the application layer (translate each message into wait-list
        // state). try_pop returns false at the first gap or when empty.
        while (aicore_mailbox->try_pop(msg)) {
            drained++;
            const int32_t entry_count = count.load(std::memory_order_relaxed);
            if (msg.kind == MSG_KIND_CONDITION) {
                AsyncWaitEntry *entry = find_entry_by_token(msg.task_token, entry_count);
                if (entry == nullptr) {
                    // First message for this task — materialize the entry here.
                    // slot_state stays null until the matching TASK_NORMAL_DONE
                    // sentinel arrives.
                    if (entry_count >= MAX_ASYNC_WAITS) {
                        error_code = SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW;
                        return drained;
                    }
                    entry = &entries[entry_count];
                    entry->task_token = msg.task_token;
                    entry->slot_state = nullptr;
                    entry->condition_count = 0;
                    entry->waiting_completion_count = 0;
                    entry->normal_done = false;
                    count.store(entry_count + 1, std::memory_order_relaxed);
                }
                if (!append_condition_locked(
                        *entry, msg.addr, msg.backend_cookie, msg.expected_value, static_cast<AsyncEngine>(msg.engine),
                        msg.completion_type, error_code
                    )) {
                    return drained;
                }
            } else if (msg.kind == MSG_KIND_TASK_NORMAL_DONE) {
                ChipTaskSlotState *slot_state_ptr =
                    reinterpret_cast<ChipTaskSlotState *>(static_cast<uintptr_t>(msg.addr));
                AsyncWaitEntry *entry = find_entry_by_token(msg.task_token, entry_count);
                if (entry == nullptr) {
                    // Producers strictly order: all CONDITIONs for token T are
                    // pushed before the matching NORMAL_DONE (the acq_rel on
                    // on_subtask_complete enforces this across producers). So
                    // observing NORMAL_DONE first => the task registered no
                    // conditions => NotDeferred. Complete it inline when the
                    // sink allows; otherwise fall back to the entry-store path.
                    if (sink.can_inline_complete()) {
                        (void)try_inline_complete_locked(sink, *slot_state_ptr);
                        continue;
                    }
                    if (entry_count >= MAX_ASYNC_WAITS) {
                        error_code = SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW;
                        return drained;
                    }
                    entry = &entries[entry_count];
                    entry->task_token = msg.task_token;
                    entry->slot_state = slot_state_ptr;
                    entry->condition_count = 0;
                    entry->waiting_completion_count = 0;
                    entry->normal_done = true;
                    count.store(entry_count + 1, std::memory_order_relaxed);
                } else {
                    if (entry->slot_state == nullptr) {
                        entry->slot_state = slot_state_ptr;
                    }
                    entry->normal_done = true;
                }
            } else {
                error_code = SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED;
                return drained;
            }
        }
        return drained;
    }

    bool append_condition_locked(
        AsyncWaitEntry &entry, uint64_t addr, uint64_t backend_cookie, uint32_t expected_value, AsyncEngine engine,
        int32_t completion_type, int32_t &error_code
    ) {
        // Merge only the backends whose poll is expensive enough to pay for
        // the append-time scan. COUNTER/RDMA/CCU keep the baseline append:
        // their poll is a single load+compare, or has no measured benefit.
        const bool mergeable = completion_type == COMPLETION_TYPE_SDMA_EVENT_RECORD ||
                               completion_type == COMPLETION_TYPE_URMA_EVENT_HANDLE;

        // Fast path: non-mergeable backends append identically to the baseline,
        // so a one-load backend pays no scan and no temporary condition.
        if (!mergeable) {
            if (entry.condition_count >= MAX_COMPLETIONS_PER_TASK) {
                error_code = SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED;
                return false;
            }
            CompletionCondition &cond = entry.conditions[entry.condition_count++];
            cond.engine = engine;
            cond.completion_type = completion_type;
            cond.satisfied = false;
            cond.retired = false;
            cond.addr = addr;
            cond.backend_cookie = backend_cookie;
            cond.counter_addr = completion_type == COMPLETION_TYPE_COUNTER ?
                                    reinterpret_cast<volatile uint32_t *>(static_cast<uintptr_t>(addr)) :
                                    nullptr;
            cond.expected_value = expected_value;
            entry.waiting_completion_count++;
            return true;
        }

        CompletionCondition incoming;
        incoming.engine = engine;
        incoming.completion_type = completion_type;
        incoming.satisfied = false;
        incoming.retired = false;
        incoming.addr = addr;
        incoming.backend_cookie = backend_cookie;
        incoming.counter_addr = nullptr;
        incoming.expected_value = expected_value;

        for (int32_t i = 0; i < entry.condition_count; ++i) {
            CompletionCondition &existing = entry.conditions[i];
            if (!existing.same_group(incoming)) continue;

            if (existing.covers(incoming)) {
                // The existing target already covers this request. It needs
                // no slot: when the existing condition retires, this request
                // is known complete.
                return true;
            }
            if (incoming.covers(existing)) {
                if (!existing.satisfied) {
                    // Fold the later target into the pending slot.
                    existing.take_later_target(incoming);
                    return true;
                }
                // The slot already retired. Do not resurrect it; keep
                // scanning in case another slot for this resource is still
                // pending, otherwise append a new one.
                continue;
            }
            // Incomparable watermarks on the same resource: do not merge.
        }

        if (entry.condition_count >= MAX_COMPLETIONS_PER_TASK) {
            error_code = SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED;
            return false;
        }
        CompletionCondition &cond = entry.conditions[entry.condition_count++];
        cond.engine = engine;
        cond.completion_type = completion_type;
        cond.satisfied = false;
        cond.retired = false;
        cond.addr = addr;
        cond.backend_cookie = backend_cookie;
        cond.counter_addr = completion_type == COMPLETION_TYPE_COUNTER ?
                                reinterpret_cast<volatile uint32_t *>(static_cast<uintptr_t>(addr)) :
                                nullptr;
        cond.expected_value = expected_value;
        entry.waiting_completion_count++;
        return true;
    }

    template <bool Profiling>
    AsyncPollResult poll_and_complete(
        AICoreCompletionMailbox *aicore_mailbox, SchedulerState *sched,
        ChipTaskSlotState **deferred_release_slot_states, int32_t &deferred_release_count,
        int32_t deferred_release_capacity
#if SIMPLER_SCHED_PROFILING
        ,
        int thread_idx
#endif
    );

    // Report what the list is still waiting on. `reason` names the event that
    // asked for the dump.
    void log_diagnostics(AICoreCompletionMailbox *aicore_mailbox, const char *reason);
};
