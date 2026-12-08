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
#include <cstdint>

#include "aicore_completion_mailbox.h"
#include "aicore_completion_mailbox_types.h"
#include "aicpu/cache_maintenance.h"
#include "host_build_graph/completion_token.h"
#include "host_build_graph/runtime_status.h"
#include "host_build_graph/runtime_types.h"
#include "platform_comm/async/backends/sdma/completion.h"
#include "platform_comm/async/backends/counter/completion.h"
#include "platform_comm/async/dispatch.h"
#include "platform_comm/async/io.h"

struct SchedulerState;

inline constexpr int32_t MAX_ASYNC_WAITS = 64;

// The mailbox transport (has_pending / try_push_condition /
// try_push_normal_done / try_pop) lives as AICoreCompletionMailbox member
// functions in aicore_completion_mailbox.h. This file only holds the
// application layer: translating drained messages into wait-list state.

inline uintptr_t mailbox_cache_line(const volatile void *addr) {
    return reinterpret_cast<uintptr_t>(addr) & ~(uintptr_t(CHIP_ALIGN_SIZE) - 1u);
}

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
};

using HbgBackends =
    simpler::comm::async::BackendList<simpler::comm::async::counter::Backend, simpler::comm::async::sdma::Backend>;

inline CompletionPollResult CompletionCondition::test() const {
    if (satisfied) {
        return {CompletionPollState::READY, SIMPLER_ERROR_NONE};
    }
    if (completion_type == COMPLETION_TYPE_COUNTER && counter_addr == nullptr) {
        return {CompletionPollState::FAILED, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID};
    }
    // On a2a3, an SDMA post-done record in GM is outside AICPU's data cache.
    // Its cache line is invalidated before the poll load.
    if (completion_type == COMPLETION_TYPE_SDMA_EVENT_RECORD && addr != 0) {
        volatile uint64_t *record = reinterpret_cast<volatile uint64_t *>(static_cast<uintptr_t>(addr));
        cache_invalidate_range(reinterpret_cast<const void *>(mailbox_cache_line(record)), CHIP_ALIGN_SIZE);
    }
    simpler::comm::async::HostAtomicIo io;
    simpler::comm::async::CompletionToken token;
    token.addr = addr;
    token.expected_value = expected_value;
    token.engine = static_cast<uint32_t>(engine);
    token.completion_type = completion_type;
    token.backend_cookie = backend_cookie;
    simpler::comm::async::NoPollEnv env;
    return simpler::comm::async::poll_in(HbgBackends{}, token, io, env);
}

inline void CompletionCondition::retire() {
    if (retired) return;
    simpler::comm::async::CompletionToken token;
    token.addr = addr;
    token.expected_value = expected_value;
    token.engine = static_cast<uint32_t>(engine);
    token.completion_type = completion_type;
    token.backend_cookie = backend_cookie;
    simpler::comm::async::NoPollEnv env;
    simpler::comm::async::retire_in(HbgBackends{}, token, env);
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
    int32_t completed{0};  // Host-submitted stream tasks completed.
    int32_t resolved{0};   // All task completions, including sub-tasks.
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
    int32_t count{0};
    // Diagnostic: counts every FIN-side try_push that hit a full mailbox.
    // Expected to stay zero on real workloads (ring is 4096 entries); a
    // non-zero value means consumers are too slow or the ring is undersized.
    // Read by scheduler shutdown / l2 perf summary; not on the hot path.
    std::atomic<uint64_t> mpsc_skipped_count{0};

    // Empty state of a wait list sitting on the arena's device-only zone, whose
    // bytes are whatever the pooled allocation last held. `count` bounds every
    // read of entries[], and a drain assigns an entry in full before raising the
    // count that admits it, so clearing the three scalars is the whole reset —
    // the 190 KB entries[] region needs no per-bind sweep.
    void reset_for_reuse() {
        busy.store(0, std::memory_order_relaxed);
        count = 0;
        mpsc_skipped_count.store(0, std::memory_order_relaxed);
    }

    bool try_lock() {
        int32_t expected = 0;
        return busy.compare_exchange_strong(expected, 1, std::memory_order_acquire, std::memory_order_relaxed);
    }

    void unlock() { busy.store(0, std::memory_order_release); }

    AsyncWaitEntry *find_entry_by_token(TaskId token) {
        for (int32_t i = 0; i < count; i++) {
            if (entries[i].task_token == token) return &entries[i];
        }
        return nullptr;
    }

    // Captures the side-channel a scheduler-aware drain needs to complete
    // NotDeferred tasks inline (without storing a transient entry in
    // entries[]).
    struct DrainCompletionSink {
        SchedulerState *sched{nullptr};
        int32_t inline_completed{0};
        int32_t inline_resolved{0};
        int32_t error_code{SIMPLER_ERROR_NONE};
        int32_t thread_idx;

        bool can_inline_complete() const { return sched != nullptr; }
    };

    // Inline-complete a NotDeferred task during drain.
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
            if (msg.kind == MSG_KIND_CONDITION) {
                AsyncWaitEntry *entry = find_entry_by_token(msg.task_token);
                if (entry == nullptr) {
                    // First message for this task — materialize the entry here.
                    // slot_state stays null until the matching TASK_NORMAL_DONE
                    // sentinel arrives.
                    if (count >= MAX_ASYNC_WAITS) {
                        error_code = SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW;
                        return drained;
                    }
                    entry = &entries[count++];
                    entry->task_token = msg.task_token;
                    entry->slot_state = nullptr;
                    entry->condition_count = 0;
                    entry->waiting_completion_count = 0;
                    entry->normal_done = false;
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
                AsyncWaitEntry *entry = find_entry_by_token(msg.task_token);
                if (entry == nullptr) {
                    // Producers strictly order: all CONDITIONs for token T are
                    // pushed before the matching NORMAL_DONE (the acq_rel on
                    // on_subtask_complete enforces this across producers). So
                    // observing NORMAL_DONE first => the task registered no
                    // conditions => NotDeferred. Complete it inline when the
                    // sink allows; otherwise fall back to the entry-store path.
                    if (sink.can_inline_complete()) {
                        if (!try_inline_complete_locked(sink, *slot_state_ptr)) {
                            error_code = sink.error_code;
                            return drained;
                        }
                        continue;
                    }
                    if (count >= MAX_ASYNC_WAITS) {
                        error_code = SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW;
                        return drained;
                    }
                    entry = &entries[count++];
                    entry->task_token = msg.task_token;
                    entry->slot_state = slot_state_ptr;
                    entry->condition_count = 0;
                    entry->waiting_completion_count = 0;
                    entry->normal_done = true;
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
    AsyncPollResult
    poll_and_complete(AICoreCompletionMailbox *aicore_mailbox, SchedulerState *sched, int32_t thread_idx);
};
