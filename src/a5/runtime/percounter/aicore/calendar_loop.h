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

template <typename T>
inline __aicore__ const __gm__ T *
percounter_calendar_table(const __gm__ uint8_t *image, uint64_t bytes, uint32_t offset, uint64_t count) {
    if (offset < sizeof(CalendarRangeHeader) || offset % alignof(T) != 0 || offset > bytes ||
        count > (bytes - offset) / sizeof(T))
        return nullptr;
    return reinterpret_cast<const __gm__ T *>(image + offset);
}

template <typename Ready>
inline __aicore__ bool percounter_calendar_wait(const LaneConfig &cfg, Ready ready, const uint32_t &retry_cycles = 0) {
    uint32_t pending = 0;
#if !defined(__CCE_AICORE__)
    uint64_t last_exit_poll = 0;
#endif
    while (!ready()) {
        ++pending;
#if !defined(__CCE_AICORE__)
        // Simulated cores are host threads, so EXIT must wake a blocked thread
        // cooperatively. On-device execution has an operator watchdog.
        if (percounter_exit_signalled(cfg, last_exit_poll)) {
            if constexpr (profile_compiled) {
                if (cfg.scalar != nullptr) cfg.scalar->poll_loops += pending;
            }
            return false;
        }
#else
        if (retry_cycles != 0 && pending > 2) {
            const uint64_t retry_start = get_sys_cnt_aicore();
            while (get_sys_cnt_aicore() - retry_start < retry_cycles) {}
        }
#endif
        SPIN_WAIT_HINT();
    }
    (void)retry_cycles;
    if constexpr (profile_compiled) {
        if (cfg.scalar != nullptr) cfg.scalar->poll_loops += pending;
    }
    return true;
}

inline __aicore__ uint32_t
percounter_calendar_retry_cycles(const LaneConfig &cfg, uint32_t blocks, bool completion_helper) {
    if (blocks < 16) return 0;
    const auto offset = (static_cast<uint32_t>(cfg.cluster_index) & 7U) * 12U;
    return (completion_helper ? 128U : 256U) + offset;
}

inline __aicore__ uint32_t percounter_calendar_retry_scale(uint32_t remaining) {
    return (remaining > 2U) + (remaining > 8U) + (remaining > 16U);
}

template <bool FusedHelper = false>
inline __aicore__ bool percounter_calendar_wait_threshold(
    const LaneConfig &cfg, uint64_t address, uint32_t target, uint32_t base_retry_cycles
) {
    auto *counter = reinterpret_cast<__gm__ volatile uint32_t *>(address);
    uint32_t retry_cycles = 0;
    return percounter_calendar_wait(
        cfg,
        [&]() __aicore__ {
            const uint32_t observed = percounter_soc_sram_read(*counter) & CALENDAR_COUNT_MASK;
            if (observed >= target) return true;
            const uint32_t remaining = target - observed;
            // A large distance to the last credit can tolerate a longer retry
            // interval. Observe the final credits with no added delay.
            if constexpr (FusedHelper) retry_cycles = remaining > 2 ? base_retry_cycles : 0;
            else retry_cycles = base_retry_cycles * percounter_calendar_retry_scale(remaining);
            return false;
        },
        retry_cycles
    );
}

inline __aicore__ void percounter_calendar_add(uint64_t address) {
    if (address != 0) percounter_soc_sram_increment(address);
}

static inline __attribute__((noinline, cold)) __aicore__ bool percounter_calendar_seal(
    const LaneConfig &cfg, const __gm__ CalendarExecutionExtra *extra, __gm__ CalendarTiming *sample, uint64_t entry,
    bool barrier_only, bool *deferred
) {
    ProfileScope profile_scope(cfg.scalar, ProfilePhase::AsyncSeal, entry);
    auto *scratch = cfg.async_group;
    const uint32_t count = scratch->count;
    const int32_t error = scratch->error_code;
    if (error != SIMPLER_ERROR_NONE || count > PERCOUNTER_ASYNC_CAPACITY || scratch->reservation_limit != 0) {
        percounter_fail(
            cfg, error == SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW      ? SchedulerGraphResult::ASYNC_WAIT_OVERFLOW :
                 error == SIMPLER_ERROR_ASYNC_COMPLETION_INVALID ? SchedulerGraphResult::ASYNC_COMPLETION_INVALID :
                                                                   SchedulerGraphResult::ASYNC_REGISTRATION_FAILED
        );
        return false;
    }
    if (count == 0) return true;
    const uint32_t task = extra->task_id;
    if (task >= cfg.task_count) {
        percounter_fail(cfg, SchedulerGraphResult::ASYNC_REGISTRATION_FAILED, task);
        return false;
    }
    auto &counter = cfg.counters[task];
    const uint64_t address = counter.completion_notify_address;
    const uint32_t bit = counter.calendar_defer_bit;
    if (!barrier_only && (address == 0 || bit == 0 || (bit & CALENDAR_COUNT_MASK) != 0 || (bit & (bit - 1)) != 0)) {
        percounter_fail(cfg, SchedulerGraphResult::ASYNC_REGISTRATION_FAILED, task);
        return false;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const auto &source = cfg.async_entries[i];
        const CompletionToken token{
            source.addr, source.expected_value, source.engine, source.completion_type, source.backend_cookie
        };
        if (source._pad != 0 || !percounter_completion_token_valid(token, cfg.control, cfg.urma_sender_plus_one)) {
            percounter_fail(cfg, SchedulerGraphResult::ASYNC_COMPLETION_INVALID, task);
            return false;
        }
        // A single monotonic counter can already be ready when the kernel
        // returns. Its read is non-consuming, so pending values still use the
        // regular registration and any successor can settle that registration.
        if (count == 1 && token.completion_type == COMPLETION_TYPE_COUNTER &&
            percounter_poll_valid_completion(token).state == CompletionPollState::READY) {
            scratch->count = 0;
            dcci(scratch, SINGLE_CACHE_LINE, CACHELINE_OUT);
            percounter_memory_barrier();
            if (sample != nullptr) sample->end = get_sys_cnt_aicore();
            *deferred = false;
            return true;
        }
    }

    const uint64_t index = percounter_gm_fetch_add(cfg.control->async_registered, uint64_t{1});
    if (index >= cfg.async_completion_capacity) {
        percounter_fail(cfg, SchedulerGraphResult::ASYNC_REGISTRATION_FAILED, task);
        return false;
    }
    auto *group = &cfg.async_completions[index];
    group->calendar_defer_owner = 0;
    group->pending_mask = UINT64_MAX >> (64 - count);
    group->completion_add_cmd = barrier_only ? 0 : percounter_soc_sram_add_address(address);
    group->calendar_sample = reinterpret_cast<uint64_t>(sample);
    group->urma_sender_plus_one = cfg.urma_sender_plus_one;
    for (uint32_t i = 0; i < count; ++i) {
        const auto &source = cfg.async_entries[i];
        auto &target = group->entries[i];
        target.addr = source.addr;
        target.backend_cookie = source.backend_cookie;
        target.expected_value = source.expected_value;
        target.engine = source.engine;
        target.completion_type = source.completion_type;
        target._pad = 0;
    }

    auto &head = counter.calendar_defer_head;
    uint64_t previous = percounter_gm_read(head);
    group->next = previous;
    const uint64_t bytes = offsetof(PercounterAsyncCompletion, entries) + count * sizeof(DeferredCompletionEntry);
    for (uint64_t offset = 0; offset < bytes; offset += 64)
        dcci(reinterpret_cast<__gm__ uint8_t *>(group) + offset, SINGLE_CACHE_LINE, CACHELINE_OUT);
    scratch->count = 0;
    dcci(scratch, SINGLE_CACHE_LINE, CACHELINE_OUT);
    if (sample != nullptr) {
        sample->defer_register = get_sys_cnt_aicore();
        dcci(sample, SINGLE_CACHE_LINE, CACHELINE_OUT);
    }
    percounter_memory_barrier();

    if (barrier_only) percounter_gm_fetch_add(counter.calendar_barrier_defer_pending, uint64_t{1});

    // The head only grows. A later registration can be observed immediately
    // through an already-set defer bit, so its record is visible before CAS.
    const uint64_t ref = index + 1;
    for (;;) {
        const uint64_t observed = percounter_gm_compare_exchange(head, previous, ref);
        if (observed == previous) break;
        previous = observed;
        percounter_gm_store(group->next, previous);
        percounter_memory_barrier();
    }
    percounter_memory_barrier();
    const uint64_t issued = percounter_task_event_clock(cfg);
    if (!barrier_only) percounter_soc_sram_or(address, bit);
    *deferred = true;
    percounter_record_task_event(cfg, PercounterTaskEventKind::DeferRegistered, entry, issued, ref);
    return true;
}

inline __aicore__ void percounter_calendar_record_defer_completion(uint64_t address) {
    if (address == 0) return;
    auto *sample = reinterpret_cast<__gm__ CalendarTiming *>(address);
    const uint64_t cycles = get_sys_cnt_aicore();
    percounter_scalar_memory_issue(ProfilePhase::BypassStoreIssue, 1, [=]() __aicore__ {
#if defined(__CCE_AICORE__)
        __builtin_cce_st_dev(cycles, &sample->defer_completion, 0);
#else
        __atomic_store_n(&sample->defer_completion, cycles, __ATOMIC_RELEASE);
#endif
    });
}

static inline __attribute__((noinline, cold)) __aicore__ bool
percounter_calendar_service_defer(const LaneConfig &cfg, uint32_t task, uint64_t *cursor) {
    const uint64_t ref = *cursor != 0 ? *cursor : percounter_gm_read(cfg.counters[task].calendar_defer_head);
    if (ref == 0) return true;
    if (ref > cfg.async_completion_capacity) {
        percounter_fail(cfg, SchedulerGraphResult::ASYNC_COMPLETION_INVALID, task);
        return false;
    }
    auto &group = cfg.async_completions[ref - 1];
    *cursor = percounter_gm_read(group.next);
    const uint64_t lane = 1 + cfg.cluster_index * PLATFORM_CORES_PER_BLOCKDIM + cfg.cluster_lane;
    auto &owner_word = group.calendar_defer_owner;
    uint64_t owner = percounter_gm_read(owner_word);
    if (owner == 0) {
        owner = percounter_gm_compare_exchange(owner_word, uint64_t{0}, lane);
        if (owner == 0) {
            owner = lane;
            percounter_record_task_event(
                cfg, PercounterTaskEventKind::DeferPollBegin, 0, percounter_task_event_clock(cfg), ref
            );
        }
    }
    if (owner != lane) return true;

    ProfileScope profile_scope(cfg.scalar, ProfilePhase::AsyncPoll);
    const uint64_t pending = percounter_gm_read(group.pending_mask);
    uint64_t remaining = pending;
    for (uint64_t conditions = pending; conditions != 0; conditions &= conditions - 1) {
        const uint32_t index = static_cast<uint32_t>(__builtin_ctzll(conditions));
        auto &entry = group.entries[index];
        percounter_observe_cache_line(&entry);
        const CompletionToken token{
            entry.addr, entry.expected_value, entry.engine, entry.completion_type, entry.backend_cookie
        };
        const CompletionPollResult result = percounter_poll_valid_completion(token, cfg.control, group);
        if (result.state == CompletionPollState::FAILED) {
            percounter_fail(cfg, SchedulerGraphResult::ASYNC_COMPLETION_INVALID, task);
            return false;
        }
        if (result.state == CompletionPollState::READY) remaining &= ~(uint64_t{1} << index);
    }
    if (remaining != pending) percounter_gm_store(group.pending_mask, remaining);
    if (remaining != 0) return true;

    percounter_record_task_event(
        cfg, PercounterTaskEventKind::DeferSignalReady, 0, percounter_task_event_clock(cfg), ref
    );
    percounter_calendar_record_defer_completion(percounter_gm_read(group.calendar_sample));
    percounter_memory_barrier();
    const uint64_t completion = percounter_gm_read(group.completion_add_cmd);
    if (completion != 0) percounter_calendar_add(completion);
    else percounter_gm_fetch_add_issue(cfg.counters[task].calendar_barrier_defer_pending, UINT64_MAX);
    const uint64_t issued = percounter_task_event_clock(cfg);
    percounter_memory_barrier();
    percounter_gm_fetch_add_issue(cfg.control->async_settled, uint64_t{1});
    percounter_gm_store(owner_word, UINT64_MAX);
    percounter_record_task_event(cfg, PercounterTaskEventKind::DeferredCompletionIssue, 0, issued, ref);
    return true;
}

inline __aicore__ CompletionPollState percounter_calendar_check_deferred_word(
    const LaneConfig &cfg, uint32_t word, uint32_t target, uint32_t task, uint32_t bit, uint64_t *cursor,
    uint32_t *remaining
) {
    const uint32_t observed = word & CALENDAR_COUNT_MASK;
    if (observed >= target) return CompletionPollState::READY;
    const bool has_defer = (word & bit) != 0;
    if (remaining != nullptr) *remaining = has_defer ? 0 : target - observed;
    if (__builtin_expect(has_defer, false) && !percounter_calendar_service_defer(cfg, task, cursor))
        return CompletionPollState::FAILED;
    return CompletionPollState::PENDING;
}

inline __aicore__ CompletionPollState percounter_calendar_poll_deferred_count(
    const LaneConfig &cfg, uint64_t address, uint32_t target, uint32_t task, uint32_t bit, uint64_t *cursor,
    uint32_t *remaining = nullptr
) {
    auto *counter = reinterpret_cast<__gm__ volatile uint32_t *>(address);
    return percounter_calendar_check_deferred_word(
        cfg, percounter_soc_sram_read(*counter), target, task, bit, cursor, remaining
    );
}

// Enter with the pending observation already made by the caller. Keep the retry cursor across all subsequent reads.
static __attribute__((noinline)) __aicore__ bool percounter_calendar_wait_pending_defer(
    const LaneConfig &cfg, uint64_t address, uint32_t target, uint32_t task, uint32_t bit, uint32_t first_word,
    uint32_t retry_cycles, bool fused
) {
    auto *counter = reinterpret_cast<__gm__ volatile uint32_t *>(address);
    bool first = true;
    bool failed = false;
    uint64_t cursor = 0;
    uint32_t retry_delay = 0;
    const bool finished = percounter_calendar_wait(
        cfg,
        [&]() __aicore__ {
            const uint32_t word = first ? first_word : percounter_soc_sram_read(*counter);
            first = false;
            uint32_t remaining = 0;
            const auto state =
                percounter_calendar_check_deferred_word(cfg, word, target, task, bit, &cursor, &remaining);
            failed = state == CompletionPollState::FAILED;
            retry_delay =
                fused ? (remaining > 2 ? retry_cycles : 0) : retry_cycles * percounter_calendar_retry_scale(remaining);
            return state != CompletionPollState::PENDING;
        },
        retry_delay
    );
    return finished && !failed;
}

inline __aicore__ bool percounter_calendar_wait_deferred_threshold(
    const LaneConfig &cfg, uint64_t address, uint32_t target, uint32_t task, uint32_t bit, uint32_t retry_cycles,
    bool fused
) {
    const uint32_t word = percounter_soc_sram_read(*reinterpret_cast<__gm__ volatile uint32_t *>(address));
    return (word & CALENDAR_COUNT_MASK) >= target ||
           percounter_calendar_wait_pending_defer(cfg, address, target, task, bit, word, retry_cycles, fused);
}

inline __aicore__ CompletionPollState percounter_calendar_poll_completion(
    const LaneConfig &cfg, uint64_t command, uint64_t target, uint64_t *cursor, uint32_t *remaining = nullptr
) {
    const uint64_t tag = command & CALENDAR_WAIT_TAG_MASK;
    auto *counter = reinterpret_cast<__gm__ volatile uint32_t *>(command & ~CALENDAR_WAIT_TAG_MASK);
    if (tag == CALENDAR_WAIT_NOTIFY)
        return (percounter_soc_sram_read(*counter) & CALENDAR_COUNT_MASK) >= target ? CompletionPollState::READY :
                                                                                      CompletionPollState::PENDING;
    const uint32_t task = static_cast<uint32_t>(target >> 32);
    const uint32_t bit_index = static_cast<uint8_t>(target >> 24);
    if (tag != CALENDAR_WAIT_DEFER || task >= cfg.task_count || bit_index < 24 || bit_index >= 32) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, task, bit_index);
        return CompletionPollState::FAILED;
    }
    return percounter_calendar_poll_deferred_count(
        cfg, command & ~CALENDAR_WAIT_TAG_MASK, static_cast<uint32_t>(target) & CALENDAR_COUNT_MASK, task,
        uint32_t{1} << bit_index, cursor, remaining
    );
}

inline __aicore__ bool percounter_calendar_wait_list(
    const LaneConfig &cfg, const __gm__ CalendarWait *waits, uint32_t count, uint64_t entry = 0,
    uint32_t retry_cycles = 0, bool row_wait = false
) {
    ProfileScope profile_scope(cfg.scalar, ProfilePhase::Fanin, entry);
    const uint64_t wait_begin = row_wait && count != 0 ? percounter_l2_clock() : 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t command = waits[i].read_cmd;
        const uint64_t target = waits[i].target;
        const uint64_t tag = command & CALENDAR_WAIT_TAG_MASK;
        const uint64_t address = command & ~CALENDAR_WAIT_TAG_MASK;
        if (tag == CALENDAR_WAIT_NOTIFY) {
            if (!percounter_calendar_wait_threshold(cfg, address, static_cast<uint32_t>(target), retry_cycles))
                return false;
        } else if (tag == CALENDAR_WAIT_DEFER) {
            const uint32_t task = static_cast<uint32_t>(target >> 32);
            const uint32_t bit_index = static_cast<uint8_t>(target >> 24);
            if (task >= cfg.task_count || bit_index < 24 || bit_index >= 32) {
                percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, task, bit_index);
                return false;
            }
            if (!percounter_calendar_wait_deferred_threshold(
                    cfg, address, static_cast<uint32_t>(target) & CALENDAR_COUNT_MASK, task, uint32_t{1} << bit_index,
                    retry_cycles, false
                ))
                return false;
        } else {
            percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, -1, command);
            return false;
        }
        if (row_wait && i + 1 == count)
            percounter_confirm_l2_wait(cfg, wait_begin, PercounterWaitSource::DirectCounter);
    }
    return true;
}

template <bool CheckDefer = true>
inline __aicore__ bool percounter_calendar_wait_fused_fanin(
    const LaneConfig &cfg, const __gm__ CalendarWait *waits, uint64_t address, uint64_t group_target, uint32_t begin,
    uint32_t count, uint64_t entry, uint32_t retry_cycles
) {
    const auto target = static_cast<uint32_t>(group_target);
    const auto producers = static_cast<uint32_t>(group_target >> 32);
    if (address == 0 || target == 0 || target > CALENDAR_COUNT_MASK || producers < 2 ||
        producers > CALENDAR_FUSED_FANIN_MAX_PRODUCERS || count > 1 || (count != 0 && begin >= producers)) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, percounter_order_task_id(entry));
        return false;
    }

    if (count == 0) return percounter_calendar_wait_threshold(cfg, address, target, retry_cycles);

    if constexpr (!CheckDefer) return percounter_calendar_wait_threshold<true>(cfg, address, target, retry_cycles);

    // A helper services deferred completion for its assigned producer.
    const auto *member = waits + 1 + begin;
    const uint64_t member_command = member->read_cmd;
    if (member_command == (address | CALENDAR_WAIT_NOTIFY))
        return percounter_calendar_wait_threshold<true>(cfg, address, target, retry_cycles);
    const uint64_t member_target = member->target;
    const uint32_t task = static_cast<uint32_t>(member_target >> 32);
    const uint32_t bit_index = 24 + begin;
    if (member_command != (address | CALENDAR_WAIT_DEFER) || task >= cfg.task_count ||
        static_cast<uint32_t>(member_target) != ((bit_index << 24) | target)) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, task);
        return false;
    }
    return percounter_calendar_wait_deferred_threshold(
        cfg, address, target, task, uint32_t{1} << bit_index, retry_cycles, true
    );
}

template <bool CheckDefer = true>
inline __aicore__ bool percounter_calendar_wait_fanin(
    const LaneConfig &cfg, const __gm__ CalendarWait *waits, uint32_t begin, uint32_t count, uint64_t entry,
    uint32_t retry_cycles = 0
) {
    ProfileScope scope(cfg.scalar, ProfilePhase::Fanin, entry);
    const uint64_t command = waits[0].read_cmd;
    const uint64_t target = waits[0].target;
    const uint64_t tag = command & CALENDAR_WAIT_TAG_MASK;
    const uint64_t address = command & ~CALENDAR_WAIT_TAG_MASK;
    if (tag == CALENDAR_WAIT_FUSED_FANIN)
        return percounter_calendar_wait_fused_fanin<CheckDefer>(
            cfg, waits, address, target, begin, count, entry, retry_cycles
        );
    if (count > CALENDAR_FANIN_TASKS_PER_LANE || begin > target || count > target - begin ||
        tag != CALENDAR_WAIT_NOTIFY) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, percounter_order_task_id(entry));
        return false;
    }
    if (count != 0) {
        uint64_t cursors[CALENDAR_FANIN_TASKS_PER_LANE]{};
        uint32_t pending = (1U << count) - 1;
        bool failed = false;
        const uint64_t add = percounter_soc_sram_add_address(address);
        const auto *assigned = waits + 1 + begin;
        if (!percounter_calendar_wait(
                cfg,
                [&]() __aicore__ {
                    for (uint32_t work = pending; work != 0; work &= work - 1) {
                        const uint32_t i = static_cast<uint32_t>(__builtin_ctz(work));
                        const auto state = percounter_calendar_poll_completion(
                            cfg, assigned[i].read_cmd, assigned[i].target, &cursors[i]
                        );
                        if (state == CompletionPollState::FAILED) {
                            failed = true;
                            return true;
                        }
                        if (state != CompletionPollState::READY) continue;
                        // Publish the dependencies observed by this lane before
                        // followers start on the shared completion threshold.
                        percounter_memory_barrier();
                        percounter_calendar_add(add);
                        pending &= ~(1U << i);
                    }
                    return pending == 0;
                },
                retry_cycles
            ) ||
            failed)
            return false;
    }
    return percounter_calendar_wait_threshold(cfg, address, static_cast<uint32_t>(target), retry_cycles);
}

inline __aicore__ bool percounter_calendar_wait_exit(
    const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, uint32_t offset, uint32_t count,
    uint32_t boundary = 0
) {
    if (count == 0) return true;
    const auto *waits = percounter_calendar_table<CalendarWait>(image, bytes, offset, count);
    if (waits == nullptr) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return false;
    }
    const uint64_t begin = percounter_task_event_clock(cfg);
    if (!percounter_calendar_wait_list(cfg, waits, count)) return false;
    percounter_memory_barrier();
    if constexpr (task_profile_compiled) {
        if (begin != 0) {
            const uint64_t end = percounter_task_event_clock(cfg);
            if (end - begin >= PLATFORM_PROF_SYS_CNT_FREQ / 1000000)
                percounter_record_task_event(cfg, PercounterTaskEventKind::CalendarExitWait, boundary, begin, end);
        }
    }
    return true;
}

// Mode 0 handles same-type rendezvous. Mode 2 broadcasts or relays after
// rendezvous. Mode 4 carries each AIV arrival on Scalar after the output fence.
inline constexpr uint16_t CALENDAR_VECTOR_HANDOFF = 5;
inline constexpr uint16_t CALENDAR_VECTOR_TO_CUBE = 6;
inline constexpr uint16_t CALENDAR_CUBE_TO_VECTOR = 7;
inline constexpr uint16_t CALENDAR_AIV1_FLAG_BASE = 16;
inline constexpr uint16_t CALENDAR_CUBE_BARRIER = 8;
inline constexpr uint16_t CALENDAR_VECTOR_BARRIER = 9;
inline constexpr uint16_t CALENDAR_CUBE_HANDOFF = 10;
inline constexpr uint16_t CALENDAR_SAME_TYPE_MODE = 0x01;
inline constexpr uint16_t CALENDAR_CLUSTER_PEERS_MODE = 0x21;

inline __aicore__ void percounter_signal_calendar_barrier(CalendarBarrierKind kind) {
#if defined(__CCE_AICORE__)
#if defined(__DAV_CUBE__)
    if (kind == CalendarBarrierKind::VectorToMix) return;
    if (kind == CalendarBarrierKind::Mix) {
        wait_intra_block(PIPE_MTE1, CALENDAR_VECTOR_TO_CUBE);
        wait_intra_block(PIPE_MTE1, CALENDAR_VECTOR_TO_CUBE + CALENDAR_AIV1_FLAG_BASE);
        ffts_cross_core_sync(PIPE_MTE1, (CALENDAR_CUBE_BARRIER << 8) | CALENDAR_SAME_TYPE_MODE);
        wait_flag_dev(PIPE_MTE1, CALENDAR_CUBE_BARRIER);
        ffts_cross_core_sync(PIPE_MTE1, (CALENDAR_CUBE_TO_VECTOR << 8) | CALENDAR_CLUSTER_PEERS_MODE);
        set_flag(PIPE_MTE1, PIPE_S, EVENT_ID0);
        return;
    }
    ffts_cross_core_sync(PIPE_FIX, (CALENDAR_CUBE_BARRIER << 8) | CALENDAR_SAME_TYPE_MODE);
#else
    if (kind == CalendarBarrierKind::CubeToMix) return;
    if (kind == CalendarBarrierKind::Mix) set_intra_block(PIPE_S, CALENDAR_VECTOR_TO_CUBE);
    else ffts_cross_core_sync(PIPE_MTE3, (CALENDAR_VECTOR_BARRIER << 8) | CALENDAR_SAME_TYPE_MODE);
#endif
#else
    (void)kind;
#endif
}

inline __aicore__ void percounter_wait_calendar_barrier(CalendarBarrierKind kind) {
#if defined(__CCE_AICORE__)
#if defined(__DAV_CUBE__)
    if (kind == CalendarBarrierKind::VectorToMix) {
        wait_flag_dev(PIPE_S, CALENDAR_VECTOR_HANDOFF);
        return;
    }
    if (kind == CalendarBarrierKind::Mix) {
        wait_flag(PIPE_MTE1, PIPE_S, EVENT_ID0);
        return;
    }
    wait_flag_dev(PIPE_S, CALENDAR_CUBE_BARRIER);
    if (kind == CalendarBarrierKind::CubeToMix)
        ffts_cross_core_sync(PIPE_FIX, (CALENDAR_CUBE_HANDOFF << 8) | CALENDAR_CLUSTER_PEERS_MODE);
#else
    if (kind == CalendarBarrierKind::CubeToMix) {
        wait_flag_dev(PIPE_S, CALENDAR_CUBE_HANDOFF);
    } else if (kind == CalendarBarrierKind::Mix) {
        wait_flag_dev(PIPE_S, CALENDAR_CUBE_TO_VECTOR);
    } else {
        wait_flag_dev(PIPE_S, CALENDAR_VECTOR_BARRIER);
        if (kind == CalendarBarrierKind::VectorToMix)
            ffts_cross_core_sync(PIPE_MTE3, (CALENDAR_VECTOR_HANDOFF << 8) | CALENDAR_CLUSTER_PEERS_MODE);
    }
#endif
#else
    (void)kind;
#endif
}

inline __aicore__ bool percounter_advance_calendar_barrier(
    const LaneConfig &cfg, CalendarBarrierKind kind, uint32_t task_id, uint32_t blocks
) {
    if (kind == CalendarBarrierKind::None) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, task_id);
        return false;
    }
#if defined(__CPU_SIM)
    if (kind == CalendarBarrierKind::Mix || kind == CalendarBarrierKind::Cube || kind == CalendarBarrierKind::Vector) {
        auto &arrivals = cfg.counters[task_id].calendar_barrier_sim_entered;
        const uint32_t expected = kind == CalendarBarrierKind::Mix ? blocks * PLATFORM_CORES_PER_BLOCKDIM : blocks;
        percounter_gm_fetch_add(arrivals, uint64_t{1});
        return percounter_calendar_wait(cfg, [&]() __aicore__ {
            return percounter_gm_read(arrivals) == expected;
        });
    }
#else
    (void)blocks;
#endif
    percounter_signal_calendar_barrier(kind);
    percounter_wait_calendar_barrier(kind);
    return true;
}

inline __aicore__ bool
percounter_calendar_wait_wave_defer(const LaneConfig &cfg, const __gm__ CalendarWait *wait, bool &pending) {
    const uint64_t command = wait->read_cmd;
    const uint64_t tag = command & CALENDAR_WAIT_TAG_MASK;
    const auto target = wait->target;
    if (command == CALENDAR_WAIT_GM_TARGET) {
        const uint32_t task = static_cast<uint32_t>(target >> 32);
        if (task >= cfg.task_count) {
            percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, task);
            return false;
        }
        auto &counter = cfg.counters[task];
#if defined(__CPU_SIM)
        if (!percounter_calendar_wait(cfg, [&]() __aicore__ {
                return percounter_gm_read(counter.calendar_barrier_sim_arrived) ==
                       (static_cast<uint32_t>(target) & CALENDAR_COUNT_MASK);
            }))
            return false;
#endif
        uint64_t cursor = 0;
        bool failed = false;
        return percounter_calendar_wait(
                   cfg,
                   [&]() __aicore__ {
                       if (percounter_gm_read(counter.calendar_barrier_defer_pending) == 0) return true;
                       pending = true;
                       failed = !percounter_calendar_service_defer(cfg, task, &cursor);
                       return failed;
                   }
               ) &&
               !failed;
    }
#if defined(__CCE_AICORE__)
    if (tag == CALENDAR_WAIT_NOTIFY) return true;
    const auto bit = static_cast<uint8_t>(target >> 24);
    if (tag == CALENDAR_WAIT_DEFER && bit >= 24 && bit < 32) {
        auto *counter = reinterpret_cast<__gm__ volatile uint32_t *>(command & ~CALENDAR_WAIT_TAG_MASK);
        const uint32_t word = percounter_soc_sram_read(*counter);
        // Every registration and its sticky bit preceded the physical barrier.
        if ((word & (uint32_t{1} << bit)) == 0 || (word & CALENDAR_COUNT_MASK) >= (target & CALENDAR_COUNT_MASK))
            return true;
    }
#endif
    pending = true;
    return percounter_calendar_wait_list(cfg, wait, 1);
}

// Recheck a short list of ordinary completion counters at most once per interval.
template <uint32_t Inputs>
inline __aicore__ bool
percounter_wait_paced_inputs(const LaneConfig &cfg, const __gm__ CalendarWait *waits, uint64_t entry) {
    uint64_t commands[Inputs], targets[Inputs];
    for (uint32_t i = 0; i < Inputs; ++i) {
        commands[i] = waits[i].read_cmd;
        targets[i] = waits[i].target;
        const uint64_t tag = commands[i] & CALENDAR_WAIT_TAG_MASK;
        if ((tag != CALENDAR_WAIT_NOTIFY && tag != CALENDAR_WAIT_DEFER) ||
            (commands[i] & ~CALENDAR_WAIT_TAG_MASK) == 0 || (targets[i] & CALENDAR_COUNT_MASK) == 0) {
            percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, percounter_order_task_id(entry));
            return false;
        }
    }
    const uint64_t wait_begin = percounter_l2_clock();
    uint32_t rounds = 0;
    uint32_t input = 0;
    uint64_t cursor = 0;
    uint64_t last_check = 0;
    bool failed = false;
    const bool ready = percounter_calendar_wait(cfg, [&]() __aicore__ {
        constexpr uint64_t retry_cycles = 160;
        if (last_check != 0 && get_sys_cnt_aicore() - last_check < retry_cycles) return false;
        if constexpr (TaskProfileCompilation<>::enabled) ++rounds;
        for (; input < Inputs; ++input) {
            const auto state = percounter_calendar_poll_completion(cfg, commands[input], targets[input], &cursor);
            if (state == CompletionPollState::FAILED) {
                failed = true;
                return true;
            }
            if (state == CompletionPollState::PENDING) {
                last_check = get_sys_cnt_aicore();
                return false;
            }
            cursor = 0;
        }
        return true;
    });
    if (ready && !failed)
        percounter_confirm_l2_wait(
            cfg, wait_begin, rounds == 1 ? PercounterWaitSource::InitialReady : PercounterWaitSource::PeriodicCounter,
            rounds
        );
    return ready && !failed;
}

template <bool PlainL0>
inline __aicore__ bool percounter_calendar_enter(
    const LaneConfig &cfg, const __gm__ CalendarLocalJoin *join, const __gm__ CalendarWait *waits, uint32_t wait_count,
    uint32_t sequence_base, uint32_t row_ordinal, uint32_t leader_flags, uint32_t blocks, bool sync, uint64_t entry,
    uint16_t flags, bool pending_wave_defer, bool &inputs_ordered
) {
    // Keep the first probes immediate. Longer groups use a staggered
    // retry interval so idle lanes do not flood one completion word.
    const uint32_t retry_cycles = wait_count == 1 && !sync ? percounter_calendar_retry_cycles(cfg, blocks, true) : 0;
    const auto record_inputs_ready = [&]() __aicore__ {
        percounter_record_task_event(
            cfg, PercounterTaskEventKind::InputsReady, entry, percounter_detail_event_clock(cfg)
        );
    };
    const auto enter = [&]() __aicore__ {
        if (wait_count == 0) {
            if (pending_wave_defer || (leader_flags & CALENDAR_JOIN_RELEASE_ONLY) == 0) record_inputs_ready();
            return true;
        }
        if ((flags & CALENDAR_EXEC_PACED_WAIT) != 0) {
            if (wait_count != 1 && wait_count != 2) {
                percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, percounter_order_task_id(entry));
                return false;
            }
            const bool ready = wait_count == 1 ? percounter_wait_paced_inputs<1>(cfg, waits, entry) :
                                                 percounter_wait_paced_inputs<2>(cfg, waits, entry);
            if (!ready) return false;
        } else if (!percounter_calendar_wait_list(cfg, waits, wait_count, entry, retry_cycles, true)) {
            return false;
        }
        record_inputs_ready();
        return true;
    };
    if (join == nullptr) {
        return enter();
    }

    ProfileScope mix_scope(cfg.scalar, ProfilePhase::MixRendezvous, entry);
#if defined(__DAV_CUBE__)
    // The admitted cube worker is physical lane zero in every A5 cluster.
    constexpr uint32_t lane = 0;
#else
    const uint32_t lane = static_cast<uint32_t>(cfg.cluster_lane);
#endif
    auto *signal = &cfg.ssbuf->mix;
    // Tokens are per-lane ordinals across phases. A newer token also
    // satisfies an observer still polling an older arrival or release.
    const uint32_t lead = leader_flags & CALENDAR_JOIN_LANE_MASK;
    if (lead != lane) {
        const uint32_t release = sequence_base + join->arrive[lead];
        const uint64_t begin = percounter_l2_clock();
        if (!percounter_calendar_wait(cfg, [&]() __aicore__ {
                return percounter_ssbuf_load_field(&signal->release[lead]) >= release;
            }))
            return false;
        percounter_confirm_l2_wait(cfg, begin, PercounterWaitSource::MixRelease);
        percounter_record_task_event(
            cfg, PercounterTaskEventKind::MixReleaseObserved, entry, percounter_detail_event_clock(cfg)
        );
        return true;
    }
    const uint32_t release = sequence_base + (PlainL0 ? row_ordinal : join->arrive[lane]);
    const auto wait_local = [&]() __aicore__ {
        if ((leader_flags & CALENDAR_JOIN_RELEASE_ONLY) != 0) return true;
        const uint32_t low_lane = lane == 0 ? 1 : 0;
        const uint32_t high_lane = lane == 2 ? 1 : 2;
        const uint32_t low_ordinal = join->arrive[low_lane];
        const uint32_t high_ordinal = join->arrive[high_lane];
        if (low_ordinal == 0 && high_ordinal == 0) return true;
        const auto *first = &signal->arrive[low_ordinal != 0 ? low_lane : high_lane];
        const uint32_t first_token = sequence_base + (low_ordinal != 0 ? low_ordinal : high_ordinal);
        const uint64_t begin = percounter_l2_begin(cfg);
        bool arrived;
        if (low_ordinal != 0 && high_ordinal != 0) {
            const auto *second = &signal->arrive[high_lane];
            const uint32_t second_token = sequence_base + high_ordinal;
            arrived = percounter_calendar_wait(cfg, [&]() __aicore__ {
                return percounter_ssbuf_load_field(first) >= first_token &&
                       percounter_ssbuf_load_field(second) >= second_token;
            });
        } else {
            arrived = percounter_calendar_wait(cfg, [&]() __aicore__ {
                return percounter_ssbuf_load_field(first) >= first_token;
            });
        }
        if constexpr (TaskProfileCompilation<>::enabled) {
            if (begin != 0 && arrived) {
                if (auto *event = percounter_record_task_event(
                        cfg, PercounterTaskEventKind::HandoffMixArrival, entry, begin, percounter_l2_clock()
                    )) {
                    event->wait_detail =
                        (uint32_t(low_ordinal != 0) << low_lane) | (uint32_t(high_ordinal != 0) << high_lane);
                }
            }
        }
        return arrived;
    };
    if (!wait_local() || !enter()) return false;
    // The fence before the release also orders this lane's input observation.
    percounter_ssbuf_store_release(&signal->release[lane], release);
    inputs_ordered = true;
    return true;
}

template <bool Summarized = false, typename WaitTable>
inline __aicore__ bool
percounter_calendar_wait_cluster_input(const LaneConfig &cfg, WaitTable wait_table, uint32_t sequence, uint64_t entry) {
    const uint32_t peer = 3 - cfg.cluster_lane;
    const auto *wait = wait_table();
    const uint64_t command = wait->read_cmd;
    const uint64_t target = wait->target;
    auto *summary = reinterpret_cast<__gm__ volatile uint32_t *>(command & ~CALENDAR_WAIT_TAG_MASK);
    const uint32_t threshold = static_cast<uint32_t>(target);
    if constexpr (Summarized) {
        const uint64_t tag = command & CALENDAR_WAIT_TAG_MASK;
        const uint32_t writers = static_cast<uint32_t>(target >> 32);
        if (summary == nullptr || threshold == 0 || threshold > CALENDAR_COUNT_MASK ||
            (tag == CALENDAR_WAIT_FUSED_FANIN ? (writers < 2 || writers > CALENDAR_FUSED_FANIN_MAX_PRODUCERS) :
                                                (tag != CALENDAR_WAIT_NOTIFY || writers != 0))) {
            percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, percounter_order_task_id(entry));
            return false;
        }
    }
    uint32_t attempts = 0;
    PercounterWaitSource source = PercounterWaitSource::DirectCounter;
    const uint64_t wait_begin = percounter_l2_clock();
    uint64_t cursor = 0;
    bool failed = false;
    if (!percounter_calendar_wait(
            cfg,
            [&]() __aicore__ {
                if (percounter_ssbuf_load_field(&cfg.ssbuf->mix.release[peer]) >= sequence) {
                    if constexpr (TaskProfileCompilation<>::enabled) source = PercounterWaitSource::MixRelease;
                    return true;
                }
                // Device communication may have dependencies outside this rank's
                // calendar. Keep the original DONE observer as an escape path.
                constexpr uint32_t interval =
                    Summarized ? CALENDAR_FOLLOWER_FANIN_INTERVAL : CALENDAR_FOLLOWER_DONE_INTERVAL;
                if (++attempts % interval != 0) return false;
                if constexpr (Summarized) {
                    // A follower has no assigned producer to service.
                    return (percounter_soc_sram_read(*summary) & CALENDAR_COUNT_MASK) >= threshold;
                } else {
                    const auto state = percounter_calendar_poll_completion(cfg, command, target, &cursor);
                    failed = state == CompletionPollState::FAILED;
                    return state != CompletionPollState::PENDING;
                }
            }
        ) ||
        failed)
        return false;
    percounter_confirm_l2_wait(cfg, wait_begin, source);
    // The memory barrier before kernel entry acquires either observation.
    percounter_record_task_event(cfg, PercounterTaskEventKind::InputsReady, entry, percounter_detail_event_clock(cfg));
    return true;
}

enum class CalendarDispatchDecision { Run, Skip, Stop };

__attribute__((noinline, cold)) __aicore__ CalendarDispatchDecision percounter_decide_special_dispatch(
    const LaneConfig &cfg, const __gm__ CalendarExecutionExtra &extra, bool control_row, bool has_predicate,
    bool capture
) {
    bool skip_kernel = control_row;
    if (has_predicate) {
        const uint64_t address = percounter_gm_read_immutable_word(&extra.predicate_address);
        const auto verdict =
            scheduler_evaluate_task_predicate(reinterpret_cast<__gm__ SchedulerDispatchPredicate *>(address));
        if (verdict == SchedulerPredicateResult::MALFORMED) {
            percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, extra.task_id);
            return CalendarDispatchDecision::Stop;
        }
        skip_kernel = verdict == SchedulerPredicateResult::FAIL;
    }
    if (capture && !calendar_args_dump_boundary(cfg, extra.task_id, ArgsDumpStage::BEFORE_DISPATCH)) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, extra.task_id);
        return CalendarDispatchDecision::Stop;
    }
    return skip_kernel ? CalendarDispatchDecision::Skip : CalendarDispatchDecision::Run;
}

struct CalendarSyncState {
    uint32_t count;
    uint32_t received{0};
    bool issued{false};
    uint64_t boundary_credit{0};
#if defined(__CPU_SIM)
    uint32_t participants{0};
    __gm__ uint64_t *arrivals{nullptr};
#endif

    inline __aicore__ void issue(const LaneConfig &cfg) {
#if defined(__CPU_SIM)
        percounter_gm_fetch_add(arrivals[received], uint64_t{1});
#else
        percounter_signal_calendar_barrier(CalendarBarrierKind::Mix);
#endif
        percounter_calendar_add(boundary_credit);
        issued = true;
        percounter_record_task_event(
            cfg, PercounterTaskEventKind::SyncAllIssued, received + 1, percounter_task_event_clock(cfg)
        );
    }

    inline __aicore__ bool acquire(const LaneConfig &cfg, bool fence) {
#if defined(__CPU_SIM)
        if (!percounter_calendar_wait(cfg, [&]() __aicore__ {
                return percounter_gm_read(arrivals[received - 1]) == participants;
            }))
            return false;
#else
        percounter_wait_calendar_barrier(CalendarBarrierKind::Mix);
#endif
        if (fence) percounter_memory_barrier();
        issued = false;
        percounter_record_task_event(
            cfg, PercounterTaskEventKind::SyncAllReceived, received, percounter_task_event_clock(cfg)
        );
        return true;
    }
};

inline __aicore__ uint64_t calendar_claim_finished(const LaneConfig &cfg) {
    const uint32_t worker = cfg.cluster_lane == 0 ?
                                cfg.cluster_index :
                                cfg.cluster_count + cfg.cluster_index * cfg.aiv_per_cluster + cfg.cluster_lane - 1;
    return uint64_t{2} + worker;
}

inline __aicore__ bool percounter_calendar_help_range(
    const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, const __gm__ CalendarLane &range,
    uint32_t first = 0, uint32_t budget = UINT32_MAX, bool *executed = nullptr
) {
    const uint32_t count = range.row_count;
    const auto *rows = percounter_calendar_table<CalendarExecutionRow>(image, bytes, range.rows_offset, count);
    const auto *offsets = percounter_calendar_table<uint32_t>(image, bytes, range.claim_offsets_offset, count);
    const uint64_t displacement = uint64_t{cfg.dispatch_replica} * range.dispatch_replica_stride;
    if (!rows || !offsets || cfg.dispatch_replica >= CALENDAR_DISPATCH_REPLICAS || displacement >= bytes) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return false;
    }
    for (uint32_t i = first; i < count && i - first < budget; ++i) {
        const auto &row = rows[i];
        const auto *cell = percounter_calendar_table<CalendarBlockClaim>(image, bytes, offsets[i], 1);
        const uint32_t role = cfg.cluster_lane == 0 ? 0U : 1U;
        if (!cell || row.flags != role || row.mix_delta || row.wait_count || row.block_index >= row.block_count ||
            row.dispatch_and_barriers != calendar_dispatch_offset(row.dispatch_and_barriers) ||
            displacement + row.dispatch_and_barriers + sizeof(CalendarDispatch) > bytes ||
            (displacement + row.dispatch_and_barriers) % alignof(CalendarDispatch) != 0) {
            percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
            return false;
        }
        auto &state = const_cast<__gm__ CalendarBlockClaim *>(cell)->state;
        if (percounter_gm_read(state) != 0) continue;
        const uint32_t n = cell->wait_count;
        const auto *waits = percounter_calendar_table<CalendarWait>(image, bytes, cell->waits_offset, n);
        if (n && !waits) {
            percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
            return false;
        }
        bool ready = true;
        for (uint32_t w = 0; w < n; ++w) {
            if ((waits[w].read_cmd & CALENDAR_WAIT_TAG_MASK) != CALENDAR_WAIT_NOTIFY) {
                percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
                return false;
            }
            if (percounter_calendar_poll_completion(cfg, waits[w].read_cmd, waits[w].target, nullptr) !=
                CompletionPollState::READY) {
                ready = false;
                break;
            }
        }
        if (!ready || percounter_gm_compare_exchange(state, uint64_t{0}, uint64_t{1}) != 0) continue;
        const auto *dispatch =
            reinterpret_cast<const __gm__ CalendarDispatch *>(image + displacement + row.dispatch_and_barriers);
        CalendarKernelCall call{};
        if (!percounter_prepare_kernel_call<false, true>(
                cfg, *dispatch, nullptr, row.block_index, row.block_count, row.flags, 0, call, 0, false
            ))
            return false;
        if (!percounter_run_task<false>(
                cfg, call, nullptr, 0, nullptr, nullptr, false, false, true,
                []() __aicore__ {
                    return true;
                },
                [&]() __aicore__ {
                    percounter_calendar_add(dispatch->done_add_cmd);
                }
            ))
            return false;
        percounter_gm_store(state, calendar_claim_finished(cfg));
        if (executed) *executed = true;
    }
    return true;
}

// Terminal decisions preserve the generation so a late participant from a withdrawn
// attempt cannot mistake a later decision for permission to run its old block.
inline __aicore__ uint64_t calendar_cohort_home(__gm__ uint64_t &word) {
    uint64_t seen = percounter_gm_read(word);
    while (uint32_t(seen) < CALENDAR_COHORT_DYNAMIC) {
        const uint64_t home = (seen & 0xffffffff00000000ULL) | CALENDAR_COHORT_HOME;
        const uint64_t old = percounter_gm_compare_exchange(word, seen, home);
        if (old == seen) return home;
        seen = old;
    }
    return seen;
}

inline __aicore__ bool calendar_cohort_wait_decision(__gm__ uint64_t &word, uint64_t seen, uint64_t epoch) {
    const uint64_t commit = epoch | CALENDAR_COHORT_DYNAMIC;
    // Enrollment pins this lane until this exact attempt commits or is withdrawn.
    // At most width-1 successful joins can race the withdrawal CAS.
    for (uint32_t spins = 0; seen != commit; ++spins) {
        if ((seen & 0xffffffff00000000ULL) != epoch || uint32_t(seen) == CALENDAR_COHORT_HOME) return false;
        if (spins >= 128) {
            const uint64_t withdraw =
                (epoch >> 32) == UINT32_MAX ? epoch | CALENDAR_COHORT_HOME : epoch + (uint64_t{1} << 32);
            const uint64_t old = percounter_gm_compare_exchange(word, seen, withdraw);
            if (old == seen) return false;
            seen = old;
        } else {
            seen = percounter_gm_read(word);
        }
    }
    return true;
}

struct CalendarCohortVolunteer {
    const __gm__ uint32_t *groups{};
    uint32_t cursor{}, count{};

    inline __aicore__ bool open(const __gm__ uint8_t *image, uint64_t bytes, uint32_t offset) {
        const auto *pool = percounter_calendar_table<CalendarCohortPool>(image, bytes, offset, 1);
        if (!pool || !pool->count) return false;
        count = pool->count;
        groups = percounter_calendar_table<uint32_t>(image, bytes, pool->groups_offset, count);
        return groups != nullptr;
    }

    inline __aicore__ bool
    probe(const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, uint64_t displacement) {
        if (cursor == count) return true;
        auto *group = const_cast<__gm__ CalendarCohort *>(
            percounter_calendar_table<CalendarCohort>(image, bytes, groups[cursor], 1)
        );
        if (!group) return false;
        auto &word = group->enrollment;
        uint64_t seen = percounter_gm_read(word);
        const uint32_t block = uint32_t(seen);
        if (block >= CALENDAR_COHORT_DYNAMIC) {
            ++cursor;
            return true;
        }
        const uint32_t width = group->width;
        if (block >= width || width < 2 || width >= cfg.cluster_count * (cfg.cluster_lane ? 2U : 1U)) return false;
        const uint64_t epoch = seen & 0xffffffff00000000ULL;
        const auto *waits =
            percounter_calendar_table<CalendarWait>(image, bytes, group->waits_offset, group->wait_count);
        if (group->wait_count && !waits) return false;
        for (uint32_t i = 0; i < group->wait_count; ++i) {
            if ((waits[i].read_cmd & CALENDAR_WAIT_TAG_MASK) != CALENDAR_WAIT_NOTIFY) return false;
            if (percounter_calendar_poll_completion(cfg, waits[i].read_cmd, waits[i].target, nullptr) !=
                CompletionPollState::READY)
                return true;
        }
        const auto *blocks = percounter_calendar_table<CalendarCohortBlock>(image, bytes, group->blocks_offset, width);
        if (!blocks || blocks[block].group != groups[cursor]) return false;
        auto &record = const_cast<__gm__ CalendarCohortBlock *>(blocks)[block];
        const uint64_t where = displacement + record.dispatch;
        if (where + sizeof(CalendarDispatch) > bytes || where % alignof(CalendarDispatch)) return false;
        const auto *dispatch = reinterpret_cast<const __gm__ CalendarDispatch *>(image + where);
        const uint64_t commit = epoch | CALENDAR_COHORT_DYNAMIC;
        const uint64_t next = block + 1 == width ? commit : seen + 1;
        if (percounter_gm_compare_exchange(word, seen, next) != seen) return true;
        if (!calendar_cohort_wait_decision(word, next, epoch)) return true;
        percounter_memory_barrier();
        CalendarKernelCall call{};
        if (!percounter_prepare_kernel_call<false, true>(
                cfg, *dispatch, nullptr, block, width, cfg.cluster_lane ? 1 : 0, 0, call, 0, false
            ))
            return false;
        if (!percounter_run_task<false>(
                cfg, call, nullptr, 0, nullptr, nullptr, false, false, true,
                []() __aicore__ {
                    return true;
                },
                [&]() __aicore__ {
                    if (record.credit) percounter_calendar_add(dispatch->done_add_cmd);
                }
            ))
            return false;
        percounter_gm_store(record.finished, calendar_claim_finished(cfg));
        percounter_memory_barrier();
        percounter_gm_fetch_add(group->completed, uint64_t{1});
        ++cursor;
        return true;
    }
};

// The local MIX offer already pins every required role in this cluster.
inline __aicore__ bool
calendar_mix_cohort_reserve(__gm__ CalendarCohort &group, uint64_t seen, uint32_t &block, uint64_t &next) {
    const uint64_t epoch = seen & 0xffffffff00000000ULL;
    while ((seen & 0xffffffff00000000ULL) == epoch && uint32_t(seen) < group.width) {
        block = uint32_t(seen);
        next = block + 1 == group.width ? epoch | CALENDAR_COHORT_DYNAMIC : seen + 1;
        const uint64_t old = percounter_gm_compare_exchange(group.enrollment, seen, next);
        if (old == seen) return true;
        seen = old;
    }
    return false;
}

struct CalendarMixStartupMemory {
    inline __aicore__ void clear(PERCOUNTER_SSBUF uint32_t *word) const { percounter_ssbuf_store_release(word, 0); }
    inline __aicore__ bool is_initialized(__gm__ uint64_t &word) const { return percounter_gm_read(word) != 0; }
    inline __aicore__ void fence() const { percounter_memory_barrier(); }
};

// The proposal and ACKs are local to a cluster. Only the successfully assembled
// cluster touches the shared owner word. An ACK pins that role until a decision.
template <class StartupMemory>
struct CalendarMixVolunteerImpl : StartupMemory {
    const __gm__ CalendarMixPool *pool{};
    __gm__ CalendarMixTicket *tickets{};
    __gm__ uint64_t *initialized{};
    PERCOUNTER_SSBUF CalendarMixHandshake *channels{};
    uint32_t cursor{}, generation{}, ready_peers{};

    inline __aicore__ bool peer_initialized(uint32_t peer) {
        const uint32_t bit = 1U << peer;
        if (ready_peers & bit) return true;
        if (!this->is_initialized(initialized[peer])) return false;
        // Order subsequent SSBUF reads after observing this launch's GM publication.
        this->fence();
        ready_peers |= bit;
        return true;
    }

    inline __aicore__ bool open(const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, uint32_t offset) {
        pool = percounter_calendar_table<CalendarMixPool>(image, bytes, offset, 1);
        if (!pool || !pool->count || uint32_t(cfg.cluster_index) >= cfg.cluster_count ||
            uint32_t(cfg.cluster_lane) >= 3)
            return false;
        tickets = const_cast<__gm__ CalendarMixTicket *>(
            percounter_calendar_table<CalendarMixTicket>(image, bytes, pool->tickets, pool->count)
        );
        auto *init = percounter_calendar_table<uint64_t>(image, bytes, pool->initialized, 3 * cfg.cluster_count);
        if (!tickets || !init) return false;
        initialized = const_cast<__gm__ uint64_t *>(init) + 3 * cfg.cluster_index;
        static_assert(2 * sizeof(CalendarMixHandshake) <= sizeof(cfg.ssbuf->reserved));
        static_assert(offsetof(PercounterSsbufRegion, reserved) % alignof(CalendarMixHandshake) == 0);
        channels = reinterpret_cast<PERCOUNTER_SSBUF CalendarMixHandshake *>(cfg.ssbuf->reserved);
        for (int lead = 0; lead < 2; ++lead) {
            if (cfg.cluster_lane == lead) this->clear(&channels[lead].proposal);
            else this->clear(&channels[lead].ack[cfg.cluster_lane]);
        }
        // The final SSBUF release-store orders its predecessors, not the following GM store.
        this->fence();
        percounter_gm_store(initialized[cfg.cluster_lane], uint64_t{1});
        ready_peers = 0;
        cursor = cfg.cluster_index % pool->count;
        return true;
    }

    template <bool MixedCohorts = false>
    inline __aicore__ bool
    probe(const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, uint64_t displacement) {
        const uint32_t lane = cfg.cluster_lane;
        uint32_t index = 0, offer = 0, lead = lane;
        for (uint32_t peer = 0; peer < lane; ++peer) {
            if (!peer_initialized(peer)) continue;
            const uint32_t token = percounter_ssbuf_load_acquire(&channels[peer].proposal);
            if (!token || token % 4) continue;
            index = percounter_ssbuf_load_field(&channels[peer].index);
            if (index >= pool->count) return false;
            if ((tickets[index].mask & (1U << lane)) &&
                percounter_ssbuf_load_acquire(&channels[peer].proposal) == token) {
                lead = peer;
                offer = token;
                break;
            }
        }
        if (lead == 2) return true;
        auto *signal = channels + lead;
        __gm__ CalendarCohort *group = nullptr;
        uint64_t enrollment = 0;
        if (lead == lane) {
            index = cursor++;
            if (cursor == pool->count) cursor = 0;
            auto &ticket = tickets[index];
            if (((ticket.mask & 1U) ? 0U : 1U) != lead) return true;
            if constexpr (MixedCohorts) {
                if (ticket.cohort) {
                    group = const_cast<__gm__ CalendarCohort *>(
                        percounter_calendar_table<CalendarCohort>(image, bytes, ticket.cohort, 1)
                    );
                    if (!group || group->width != ticket.blocks || group->width < 2 ||
                        group->width >= uint32_t(cfg.cluster_count) || ticket.block > index ||
                        pool->count - (index - ticket.block) < group->width)
                        return false;
                    enrollment = percounter_gm_read(group->enrollment);
                    if (uint32_t(enrollment) >= group->width) return true;
                }
            }
            if (!group && (ticket.home == uint32_t(cfg.cluster_index) || percounter_gm_read(ticket.owner))) return true;
            auto *waits = percounter_calendar_table<CalendarWait>(image, bytes, ticket.waits_offset, ticket.wait_count);
            if (ticket.wait_count && !waits) return false;
            for (uint32_t i = 0; i < ticket.wait_count; ++i) {
                if ((waits[i].read_cmd & CALENDAR_WAIT_TAG_MASK) != CALENDAR_WAIT_NOTIFY) return false;
                if (percounter_calendar_poll_completion(cfg, waits[i].read_cmd, waits[i].target, nullptr) !=
                    CompletionPollState::READY)
                    return true;
            }
            if (generation == UINT32_MAX / 4) return true;
            for (uint32_t peer = lead + 1; peer < 3; ++peer)
                if ((ticket.mask & (1U << peer)) && !peer_initialized(peer)) return true;
            offer = 4 * ++generation;
            percounter_ssbuf_store_field(&signal->index, index);
            percounter_ssbuf_store_release(&signal->proposal, offer);
            bool assembled = false;
            for (unsigned poll = 0; poll < 64 && !assembled; ++poll) {
                assembled = true;
                for (uint32_t peer = lead + 1; peer < 3; ++peer)
                    if ((ticket.mask & (1U << peer)) && percounter_ssbuf_load_acquire(&signal->ack[peer]) != offer)
                        assembled = false;
            }
            bool won = false;
            if (assembled) {
                if (group) {
                    uint32_t block = 0;
                    uint64_t next = 0;
                    won = calendar_mix_cohort_reserve(*group, enrollment, block, next) &&
                          calendar_cohort_wait_decision(group->enrollment, next, enrollment & 0xffffffff00000000ULL);
                    if (won) {
                        index = index - ticket.block + block;
                        percounter_gm_store(tickets[index].owner, uint64_t(cfg.cluster_index + 1));
                        percounter_ssbuf_store_field(&signal->index, index);
                    }
                } else {
                    won = !percounter_gm_compare_exchange(
                        tickets[index].owner, uint64_t{0}, uint64_t(cfg.cluster_index + 1)
                    );
                }
            }
            percounter_ssbuf_store_release(&signal->proposal, offer + (won ? 1 : 2));
            if (!won) return true;
        } else {
            percounter_ssbuf_store_release(&signal->ack[lane], offer);
            uint32_t decision = offer;
            if (!percounter_calendar_wait(cfg, [&]() __aicore__ {
                    decision = percounter_ssbuf_load_acquire(&signal->proposal);
                    return decision != offer;
                }))
                return false;
            if (decision != offer + 1) return true;
            if constexpr (MixedCohorts) {
                // The block index is final only after this offer commits.
                index = percounter_ssbuf_load_field(&signal->index);
                if (index >= pool->count) return false;
            }
        }
        auto &ticket = tickets[index];
        const auto where = displacement + ticket.dispatch[lane];
        if (where + sizeof(CalendarDispatch) > bytes || where % alignof(CalendarDispatch)) return false;
        const auto *dispatch = reinterpret_cast<const __gm__ CalendarDispatch *>(image + where);
        CalendarKernelCall call{};
        if (!percounter_prepare_kernel_call<false, true>(
                cfg, *dispatch, nullptr, ticket.block, ticket.blocks, lane, 0, call, 0, false
            ))
            return false;
        if (!percounter_run_task<false>(
                cfg, call, nullptr, 0, nullptr, nullptr, false, false, true,
                []() __aicore__ {
                    return true;
                },
                [&]() __aicore__ {
                    if (ticket.credit_mask & (1U << lane)) percounter_calendar_add(dispatch->done_add_cmd);
                }
            ))
            return false;
        percounter_gm_store(ticket.finished[lane], uint64_t{1});
        // Keep COMMIT observable until every follower has consumed it.
        if (lead == lane && !percounter_calendar_wait(cfg, [&]() __aicore__ {
                for (uint32_t peer = lead + 1; peer < 3; ++peer)
                    if ((ticket.mask & (1U << peer)) && !percounter_gm_read(ticket.finished[peer])) return false;
                return true;
            }))
            return false;
        if constexpr (MixedCohorts) {
            if (group) {
                percounter_memory_barrier();
                percounter_gm_fetch_add(group->completed, uint64_t{1});
            }
        }
        return true;
    }
};

using CalendarMixVolunteer = CalendarMixVolunteerImpl<CalendarMixStartupMemory>;

#ifndef PERCOUNTER_DYNAMIC_PROBES_PER_CALENDAR_CHECK
#define PERCOUNTER_DYNAMIC_PROBES_PER_CALENDAR_CHECK 1
#endif

template <
    bool CheckDefer, bool RecordDiagnostics, bool PlainCalls = false, bool ClaimedRows = false,
    int ProbesPerCheck = PERCOUNTER_DYNAMIC_PROBES_PER_CALENDAR_CHECK, bool MixedCohorts = false>
inline __aicore__ bool percounter_calendar_execute_lane(
    const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, const __gm__ CalendarLane &lane,
    CalendarSyncState &boundaries
) {
    static_assert(ProbesPerCheck > 0, "a probe batch must examine at least one ticket");
    static_assert(!PlainCalls || (!CheckDefer && !RecordDiagnostics));
    constexpr bool plain_l0 = PlainCalls && !task_profile_compiled;
    const uint32_t row_count = lane.row_count;
    const uint64_t displacement = uint64_t{cfg.dispatch_replica} * lane.dispatch_replica_stride;
    if (cfg.dispatch_replica >= CALENDAR_DISPATCH_REPLICAS || displacement >= bytes) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return false;
    }
    const auto *dispatch_base = image + displacement;
    const auto *rows = percounter_calendar_table<CalendarExecutionRow>(image, bytes, lane.rows_offset, row_count);
    const __gm__ CalendarRowDiagnostics *diagnostics = nullptr;
    if constexpr (RecordDiagnostics) {
        if (lane.diagnostics_offset != 0)
            diagnostics =
                percounter_calendar_table<CalendarRowDiagnostics>(image, bytes, lane.diagnostics_offset, row_count);
    }
    if ((row_count != 0 && rows == nullptr) ||
        (RecordDiagnostics && lane.diagnostics_offset != 0 && diagnostics == nullptr)) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return false;
    }
    const __gm__ uint32_t *claim_offsets = nullptr;
    const __gm__ CalendarLane *pool = nullptr;
    uint32_t cursor = 0;
    CalendarMixVolunteer mix{};
    CalendarCohortVolunteer cohort{};
    if constexpr (ClaimedRows) {
        static_assert(PlainCalls);
        if (lane.cohort_pool_offset && !cohort.open(image, bytes, lane.cohort_pool_offset)) return false;
        if (lane.mix_pool_offset && !mix.open(cfg, image, bytes, lane.mix_pool_offset)) {
            percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
            return false;
        }
        if (lane.helper_range_offset) {
            pool = percounter_calendar_table<CalendarLane>(image, bytes, lane.helper_range_offset, 1);
            if (!pool || !pool->row_count) {
                percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
                return false;
            }
            if (!row_count && !percounter_calendar_help_range(cfg, image, bytes, *pool)) return false;
            cursor = (calendar_claim_finished(cfg) - 2) % pool->row_count;
        }
        claim_offsets = percounter_calendar_table<uint32_t>(image, bytes, lane.claim_offsets_offset, row_count);
        if (row_count && (!claim_offsets || !lane.claim_offsets_offset)) {
            percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
            return false;
        }
    }
    uint32_t sequence_base = 0;
    uint32_t phase_begin = 0;
    const bool profile_tasks = RecordDiagnostics && (cfg.profile != nullptr || cfg.profile_buffer != nullptr);
    const bool args_dump = RecordDiagnostics && cfg.args_dump_enabled;
    const bool task_timing = RecordDiagnostics && cfg.task_timing_slots != nullptr;
    CalendarKernelCall call{};
    CalendarExecutionRow next_metadata{};
    const __gm__ CalendarDispatch *next_binding = nullptr;
    const __gm__ CalendarExecutionExtra *next_aux = nullptr;
    uint64_t next_done = 0;
    uint32_t next_task = 0;
    bool call_prepared = false;
    auto signaled_entry = CalendarBarrierKind::None;
    bool pending_mix_release = false;
#if defined(__CCE_AICORE__)
#if defined(__DAV_CUBE__)
    constexpr bool cube = true;
#else
    constexpr bool cube = false;
#endif
#else
    const bool cube = cfg.cluster_lane == 0;
#endif
    uint64_t successor_prefetched_entry = 0;
    bool successor_arguments_prefetched = false;
    const auto load_mix_delta = [](const __gm__ CalendarExecutionRow *row, uint16_t flags) __aicore__ {
        return (flags & CALENDAR_EXEC_ZERO_MIX_DELTA) != 0 ? 0U : row->mix_delta;
    };
    const auto successor_has_no_input_wait = [&]() __aicore__ {
        return call_prepared && next_metadata.mix_delta == 0 && next_metadata.wait_count == 0 &&
               (next_metadata.flags & CALENDAR_EXEC_SEPARATE_INPUT) == 0;
    };
    const auto prepare_successor = [&](const __gm__ CalendarExecutionRow *next) __aicore__ {
        const uint16_t next_flags = next->flags;
        if (!PlainCalls && (next_flags & (CALENDAR_EXEC_CONTROL | CALENDAR_EXEC_PREDICATE)) != 0) return true;

        const uint64_t bind_begin = percounter_l2_begin(cfg);
        const uint32_t next_tagged_dispatch = next->dispatch_and_barriers;
        next_binding = reinterpret_cast<const __gm__ CalendarDispatch *>(
            dispatch_base + calendar_dispatch_offset(next_tagged_dispatch)
        );
        if constexpr (!plain_l0)
            next_aux = reinterpret_cast<const __gm__ CalendarExecutionExtra *>(image + next_binding->extra_offset);
        next_metadata = {next_tagged_dispatch, load_mix_delta(next, next_flags),
                         next->block_index,    next->block_count,
                         next->wait_count,     next_flags};
        next_done = (next_flags & CALENDAR_EXEC_BARRIER_ONLY_COMPLETION) != 0 ?
                        0 :
                        static_cast<const __gm__ volatile CalendarDispatch &>(*next_binding).done_add_cmd;
        next_task = profile_tasks ? next_binding->profile_task_id : 0;
        const uint64_t entry =
            profile_tasks ? percounter_order_entry(next_task, next_metadata.block_index, next_metadata.block_count) : 0;
        call = {};
        call_prepared = percounter_prepare_kernel_call<RecordDiagnostics, plain_l0>(
            cfg, *next_binding, next_aux, next_metadata.block_index, next_metadata.block_count, next_flags, entry, call,
            successor_prefetched_entry, successor_arguments_prefetched
        );
        percounter_l2_interval(cfg, PercounterTaskEventKind::HandoffLoadBinding, entry, bind_begin);
        return call_prepared;
    };
    // Prefer a ready ordinary home row at launch. Only peek: its normal claim,
    // input ordering, and completion path still decide who actually executes it.
    const auto first_home_ready = [&]() __aicore__ {
        const auto &row = rows[0];
        const uint16_t flags = row.flags;
        constexpr uint16_t cooperative = CALENDAR_EXEC_SYNC_START | CALENDAR_EXEC_CONTROL | CALENDAR_EXEC_PREDICATE |
                                         CALENDAR_EXEC_INPUT_OWNER | CALENDAR_EXEC_INPUT_FOLLOWER |
                                         CALENDAR_EXEC_BARRIER_RECEIVE;
        const uint32_t offset = claim_offsets[0];
        if ((flags & cooperative) || (offset & (CALENDAR_MIX_CLAIM | CALENDAR_COHORT_CLAIM)) ||
            (row.mix_delta && !(flags & CALENDAR_EXEC_FANIN)))
            return false;

        uint32_t count;
        const __gm__ CalendarWait *waits;
        if (offset) {
            auto *cell = const_cast<__gm__ CalendarBlockClaim *>(
                percounter_calendar_table<CalendarBlockClaim>(image, bytes, offset, 1)
            );
            if (!cell || percounter_gm_read(cell->state) != 0) return false;
            count = cell->wait_count;
            waits = percounter_calendar_table<CalendarWait>(image, bytes, cell->waits_offset, count);
        } else {
            // A fused fan-in can require active service from this lane.
            if (flags & CALENDAR_EXEC_FANIN) return false;
            count = row.wait_count;
            if (!count) return true;
            const auto *binding = reinterpret_cast<const __gm__ CalendarDispatch *>(
                dispatch_base + calendar_dispatch_offset(row.dispatch_and_barriers)
            );
            waits = (flags & CALENDAR_EXEC_INLINE_WAIT) ? &binding->inline_wait :
                        percounter_calendar_table<CalendarWait>(image, bytes, binding->waits_offset, count);
        }
        for (uint32_t w = 0; w < count; ++w) {
            if (!waits || (waits[w].read_cmd & CALENDAR_WAIT_TAG_MASK) != CALENDAR_WAIT_NOTIFY ||
                percounter_calendar_poll_completion(cfg, waits[w].read_cmd, waits[w].target, nullptr) !=
                    CompletionPollState::READY)
                return false;
        }
        return true;
    };
    const auto probe_batch = [&](bool *executed) __aicore__ {
        if (!pool) return true;
        const uint32_t first = cursor;
        for (int attempt = 0; attempt < ProbesPerCheck; ++attempt) {
            if (!percounter_calendar_help_range(cfg, image, bytes, *pool, cursor, 1, executed)) return false;
            if (++cursor == pool->row_count) cursor = 0;
            if (cursor == first) break;
        }
        return true;
    };
    for (uint32_t i = 0; i < row_count; ++i) {
        const bool may_help = ClaimedRows && (pool || mix.pool || cohort.cursor < cohort.count) && !call_prepared &&
                              !boundaries.issued && !pending_mix_release && signaled_entry == CalendarBarrierKind::None;
        if constexpr (ClaimedRows) {
            if (may_help && pool && (i != 0 || !first_home_ready()) && !probe_batch(nullptr)) return false;
        }
        __gm__ CalendarCohortBlock *cohort_block = nullptr;
        __gm__ CalendarCohort *cohort_group = nullptr;
        bool dynamic_cohort = false;
        if constexpr (ClaimedRows) {
            if (claim_offsets[i] & CALENDAR_COHORT_CLAIM) {
                if (MixedCohorts && (claim_offsets[i] & CALENDAR_MIX_CLAIM)) {
                    const auto *ticket = percounter_calendar_table<CalendarMixTicket>(
                        image, bytes, claim_offsets[i] & ~(CALENDAR_COHORT_CLAIM | CALENDAR_MIX_CLAIM), 1
                    );
                    if (!ticket || ticket->home != uint32_t(cfg.cluster_index) ||
                        !(ticket->mask & (1U << cfg.cluster_lane)))
                        return false;
                    cohort_group = const_cast<__gm__ CalendarCohort *>(
                        percounter_calendar_table<CalendarCohort>(image, bytes, ticket->cohort, 1)
                    );
                } else {
                    cohort_block =
                        const_cast<__gm__ CalendarCohortBlock *>(percounter_calendar_table<CalendarCohortBlock>(
                            image, bytes, claim_offsets[i] & ~CALENDAR_COHORT_CLAIM, 1
                        ));
                    if (!cohort_block) return false;
                    cohort_group = const_cast<__gm__ CalendarCohort *>(
                        percounter_calendar_table<CalendarCohort>(image, bytes, cohort_block->group, 1)
                    );
                }
                if (!cohort_group) return false;
                dynamic_cohort = uint32_t(calendar_cohort_home(cohort_group->enrollment)) == CALENDAR_COHORT_DYNAMIC;
            }
        }
        const auto *row = rows + i;
        const uint16_t flags = call_prepared ? next_metadata.flags : row->flags;
        const bool next_boundary = (flags & CALENDAR_EXEC_NEXT_SYNC_ALL) != 0;
        const bool has_successor = i + 1 < row_count && !next_boundary;
        if (__builtin_expect(calendar_row_is_sync_all(flags), false)) {
            if (row->mix_delta != boundaries.received + 1 || boundaries.received >= boundaries.count) {
                percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
                return false;
            }
            ProfileScope scope(cfg.scalar, ProfilePhase::BoundarySync);
            if (!percounter_calendar_wait_exit(
                    cfg, image, bytes, row->dispatch_and_barriers, row->wait_count, row->mix_delta
                ))
                return false;
            if (!boundaries.issued) boundaries.issue(cfg);
            sequence_base = uint32_t{row->block_index} | (uint32_t{row->block_count} << 16);
            phase_begin = i + 1;
            const bool bound = !has_successor || args_dump || prepare_successor(row + 1);
#if defined(__CPU_SIM)
            pending_mix_release = false;
#else
            // A successor with no row-level input waits can finish preparing
            // its call before acquiring the MIX release at kernel entry.
            pending_mix_release = !CheckDefer && successor_has_no_input_wait();
#endif
            ++boundaries.received;
            if (!pending_mix_release && !boundaries.acquire(cfg, has_successor || RecordDiagnostics)) return false;
            if (!bound) return false;
            continue;
        }
        const uint64_t row_begin = percounter_task_event_clock(cfg);
        const uint32_t row_ordinal = i - phase_begin + 1;
        const uint32_t mix_delta = call_prepared ? next_metadata.mix_delta : load_mix_delta(row, flags);
        constexpr uint16_t non_join_flags =
            CALENDAR_EXEC_FANIN | CALENDAR_EXEC_INPUT_OWNER | CALENDAR_EXEC_INPUT_FOLLOWER;
        const auto *join = mix_delta != 0 && (flags & non_join_flags) == 0 ?
                               reinterpret_cast<const __gm__ CalendarLocalJoin *>(image + mix_delta) :
                               nullptr;
        uint32_t leader_flags = 0;
        if (join != nullptr) {
            leader_flags = join->leader_lane;
            const uint32_t lane = static_cast<uint32_t>(cfg.cluster_lane);
            if ((leader_flags & CALENDAR_JOIN_RELEASE_ONLY) == 0 && (leader_flags & CALENDAR_JOIN_LANE_MASK) != lane) {
                // Under Scalar tracing this publication is a child of ResolveRow.
                if constexpr (profile_compiled) {
                    if (cfg.scalar != nullptr) ++cfg.scalar->depth;
                }
                percounter_ssbuf_store_release(
                    &cfg.ssbuf->mix.arrive[lane], sequence_base + (plain_l0 ? row_ordinal : join->arrive[lane])
                );
                if constexpr (profile_compiled) {
                    if (cfg.scalar != nullptr) --cfg.scalar->depth;
                }
            }
        }
        const uint32_t block = call_prepared ? next_metadata.block_index : row->block_index;
        const uint32_t blocks = call_prepared ? next_metadata.block_count : row->block_count;
        const uint32_t role = flags & CALENDAR_EXEC_ROLE_MASK;
        const bool sync = (flags & CALENDAR_EXEC_SYNC_START) != 0;
        const bool control_row = !PlainCalls && (flags & CALENDAR_EXEC_CONTROL) != 0;
        const bool has_predicate = !PlainCalls && (flags & CALENDAR_EXEC_PREDICATE) != 0;
        const bool special_dispatch = control_row || has_predicate || args_dump;
        const uint32_t dispatch_and_barriers =
            call_prepared ? next_metadata.dispatch_and_barriers : row->dispatch_and_barriers;
        const auto *dispatch = call_prepared ? next_binding :
                                               reinterpret_cast<const __gm__ CalendarDispatch *>(
                                                   dispatch_base + calendar_dispatch_offset(dispatch_and_barriers)
                                               );
        const __gm__ CalendarExecutionExtra *extra = nullptr;
        if constexpr (!plain_l0)
            extra = call_prepared ?
                        next_aux :
                        reinterpret_cast<const __gm__ CalendarExecutionExtra *>(image + dispatch->extra_offset);
        // Preparing a successor may overwrite the saved binding before an error is reported.
        const auto row_task_id = [dispatch, extra]() __aicore__ {
            if constexpr (plain_l0) return dispatch->profile_task_id;
            return extra->task_id;
        };
        bool deferred = false;
        const uint64_t done_add_cmd =
            (flags & CALENDAR_EXEC_BARRIER_ONLY_COMPLETION) != 0 ? 0 :
            call_prepared                                        ? next_done :
                            static_cast<const __gm__ volatile CalendarDispatch &>(*dispatch).done_add_cmd;
        const bool has_barrier = (flags & CALENDAR_EXEC_COMPLETION_BARRIER) != 0;
        const bool barrier_only = cfg.barrier_count != 0 && done_add_cmd == 0;
        const uint64_t entry =
            profile_tasks ?
                percounter_order_entry(call_prepared ? next_task : dispatch->profile_task_id, block, blocks) :
                0;
        if constexpr (profile_compiled) {
            if (cfg.scalar != nullptr)
                cfg.scalar->append_function(
                    ProfilePhase::Resolve, row_begin, percounter_scalar_clock(), static_cast<int64_t>(entry)
                );
        }
        auto *row_event = percounter_record_task_event(
            cfg, PercounterTaskEventKind::RowBegin, entry, profile_compiled ? row_begin : 0
        );
        if constexpr (RecordDiagnostics) {
            if (cfg.profile_level == 2) {
                cfg.profile_row_begin = row_begin;
                cfg.profile_row_index = i;
                cfg.profile_wait = {};
                cfg.profile_completion_event = 0;
            }
        }
        __gm__ CalendarTiming *sample = nullptr;
        __gm__ CalendarPmuCell *measurement = nullptr;
        if constexpr (RecordDiagnostics) {
            if (diagnostics != nullptr) {
                const auto sample_offset = diagnostics[i].sample_offset;
                const auto pmu_offset = diagnostics[i].pmu_offset;
                if (sample_offset != 0)
                    sample =
                        reinterpret_cast<__gm__ CalendarTiming *>(const_cast<__gm__ uint8_t *>(image) + sample_offset);
                if (pmu_offset != 0 && !control_row)
                    measurement =
                        reinterpret_cast<__gm__ CalendarPmuCell *>(const_cast<__gm__ uint8_t *>(image) + pmu_offset);
            }
        }
        bool inputs_ordered = false;
        const uint64_t prefetched_entry = successor_prefetched_entry;
        const bool arguments_prefetched = successor_arguments_prefetched;
        successor_prefetched_entry = 0;
        successor_arguments_prefetched = false;
        const auto bind_call = [&]() __aicore__ {
            call = {};
            const uint64_t bind_begin = percounter_l2_begin(cfg);
            const bool bound = percounter_prepare_kernel_call<RecordDiagnostics, plain_l0>(
                cfg, *dispatch, extra, block, blocks, flags, entry, call, prefetched_entry, arguments_prefetched
            );
            percounter_l2_interval(cfg, PercounterTaskEventKind::HandoffLoadBinding, entry, bind_begin);
            return bound;
        };
        const uint32_t wait_count = call_prepared ? next_metadata.wait_count : row->wait_count;
        if constexpr (ClaimedRows) {
            // Helping binds the helper block in lane-local memory. Finish probing before binding this row.
            constexpr uint16_t fixed = CALENDAR_EXEC_SYNC_START | CALENDAR_EXEC_CONTROL | CALENDAR_EXEC_PREDICATE |
                                       CALENDAR_EXEC_INPUT_OWNER | CALENDAR_EXEC_INPUT_FOLLOWER |
                                       CALENDAR_EXEC_BARRIER_RECEIVE;
            const bool fanin = (flags & CALENDAR_EXEC_FANIN) != 0;
            const bool valid_pacing = !(flags & CALENDAR_EXEC_PACED_WAIT) || wait_count <= 2;
            if (valid_pacing && may_help && !join && !(flags & fixed) && (fanin ? wait_count == 0 : wait_count != 0)) {
                const auto *waits = (flags & CALENDAR_EXEC_INLINE_WAIT) != 0 ?
                                        &dispatch->inline_wait :
                                        reinterpret_cast<const __gm__ CalendarWait *>(image + dispatch->waits_offset);
                const uint32_t count = fanin ? 1 : wait_count;
                for (uint32_t w = 0; w < count; ++w) {
                    const uint64_t cmd = waits[w].read_cmd;
                    const uint64_t tag = cmd & CALENDAR_WAIT_TAG_MASK;
                    // A fused summary with no assigned producers is a read-only threshold.
                    if (tag != CALENDAR_WAIT_NOTIFY && !(fanin && tag == CALENDAR_WAIT_FUSED_FANIN)) break;
                    const uint64_t goal = waits[w].target;
                    const uint32_t target = static_cast<uint32_t>(goal);
                    if (fanin && tag == CALENDAR_WAIT_NOTIFY && mix_delta > goal) break;
                    if (tag == CALENDAR_WAIT_FUSED_FANIN &&
                        (target == 0 || (goal >> 32) < 2 || (goal >> 32) > CALENDAR_FUSED_FANIN_MAX_PRODUCERS))
                        break;
                    auto *word = reinterpret_cast<__gm__ volatile uint32_t *>(cmd & ~CALENDAR_WAIT_TAG_MASK);
                    if (!word || target > CALENDAR_COUNT_MASK) break;
                    bool failed = false;
                    if (!percounter_calendar_wait(
                            cfg,
                            [&]() __aicore__ {
                                if ((percounter_soc_sram_read(*word) & CALENDAR_COUNT_MASK) >= target) return true;
                                bool executed = false;
                                // Enrollment pins this lane. Offer only after observing a missing input.
                                if (cohort.cursor < cohort.count)
                                    failed = !cohort.probe(cfg, image, bytes, displacement);
                                if (!failed) failed = !probe_batch(&executed);
                                if (!failed && !executed && mix.pool &&
                                    (percounter_soc_sram_read(*word) & CALENDAR_COUNT_MASK) < target)
                                    failed = !mix.template probe<MixedCohorts>(cfg, image, bytes, displacement);
                                return failed;
                            }
                        ) ||
                        failed)
                        return false;
                }
            }
        }
        // Predicated rows bind only once their data-dependent predicate selects the kernel.
        if (!call_prepared && !control_row && !has_predicate && !bind_call()) return false;
        call_prepared = false;
#if defined(__CCE_AICORE__)
        // Read-only prefetch follows the business rows. The dispatch cursor
        // still consumes each control row before entering the successor.
        const auto *prefetch_next = row + 1;
        if (__builtin_expect(next_boundary, false)) {
            while (prefetch_next != rows + row_count && calendar_row_is_sync_all(prefetch_next->flags))
                ++prefetch_next;
        }
        const bool has_prefetch_successor = prefetch_next != rows + row_count;
#endif
#if defined(__CCE_AICORE__)
        // A completion barrier already advances binding of the next row.
        // Otherwise overlap its instruction fetch with this row's wait and call.
        if (!has_barrier && !special_dispatch && !task_timing && has_prefetch_successor &&
            (flags & CALENDAR_EXEC_PREFETCH_SUCCESSOR) != 0) {
            const auto *next = prefetch_next;
            const auto *next_dispatch = reinterpret_cast<const __gm__ volatile CalendarDispatch *>(
                dispatch_base + calendar_dispatch_offset(next->dispatch_and_barriers)
            );
#if defined(__DAV_VEC__)
            auto *line = reinterpret_cast<__gm__ uint64_t *>(const_cast<__gm__ CalendarDispatch *>(next_dispatch));
            dc_preload(line, 0);
#endif
            const uint64_t function = next_dispatch->kernel_entry;
            if (function != 0) {
                percounter_preload_calendar_entry(function);
                successor_prefetched_entry = function;
#if defined(__DAV_VEC__)
                if constexpr (PlainCalls) {
                    if (wait_count != 0 || mix_delta != 0 || pending_mix_release ||
                        (flags & CALENDAR_EXEC_SEPARATE_INPUT) != 0) {
                        successor_arguments_prefetched = percounter_prefetch_calendar_arguments(*next_dispatch);
                    }
                }
#endif
            }
        }
#endif
#if defined(__CCE_AICORE__)
        // The cube handoff flag already proves the next row can use the MIX release.
        const bool prefetch_across_barrier =
            cube ? PlainCalls && (dispatch_and_barriers & CALENDAR_CUBE_LATE_RELEASE) != 0 : has_barrier || task_timing;
        if (prefetch_across_barrier && !special_dispatch && has_prefetch_successor) {
            const auto *next = prefetch_next;
            constexpr uint16_t sync_row = CALENDAR_EXEC_SYNC_START | CALENDAR_EXEC_BARRIER_RECEIVE;
            constexpr uint16_t non_call = CALENDAR_EXEC_CONTROL | CALENDAR_EXEC_PREDICATE;
            const uint16_t next_flags = PlainCalls ? 0 : next->flags;
            const uint32_t next_dispatch_tag = next->dispatch_and_barriers;
            if (PlainCalls || ((cube || (next_flags & sync_row) != 0) && (next_flags & non_call) == 0)) {
                const uint32_t offset = calendar_dispatch_offset(next_dispatch_tag);
                auto *line = reinterpret_cast<__gm__ uint64_t *>(const_cast<__gm__ uint8_t *>(dispatch_base) + offset);
                dc_preload(line, 0);
                if constexpr (PlainCalls) {
                    const auto *next_dispatch = reinterpret_cast<const __gm__ volatile CalendarDispatch *>(line);
                    if ((flags & CALENDAR_EXEC_PREFETCH_SUCCESSOR) != 0) {
                        if (const uint64_t function = next_dispatch->kernel_entry; function != 0) {
                            percounter_preload_calendar_entry(function);
                            successor_prefetched_entry = function;
                        }
                    }
                    successor_arguments_prefetched = percounter_prefetch_calendar_arguments(*next_dispatch);
                }
            }
        }
#endif
        bool acquire_at_launch = pending_mix_release;
        pending_mix_release = false;
        if ((flags & CALENDAR_EXEC_BARRIER_RECEIVE) != 0 && cfg.barrier_count != 0 && !task_timing) {
            const uint64_t barrier_begin = percounter_l2_begin(cfg);
            if (signaled_entry != CalendarBarrierKind::None) {
                percounter_wait_calendar_barrier(signaled_entry);
                signaled_entry = CalendarBarrierKind::None;
            } else if (!percounter_advance_calendar_barrier(
                           cfg, calendar_decode_barrier(dispatch_and_barriers & CALENDAR_BARRIER_TAG_MASK, cube, true),
                           row_task_id(), blocks
                       )) {
                return false;
            }
            percounter_confirm_l2_wait(cfg, barrier_begin, PercounterWaitSource::HardwareBarrier);
            percounter_l2_interval(cfg, PercounterTaskEventKind::HandoffWaitBarrier, entry, barrier_begin);
        }
        bool pending_wave_defer = false;
        if constexpr (CheckDefer) {
            if (cfg.barrier_count != 0 && (join == nullptr || (leader_flags & CALENDAR_JOIN_LANE_MASK) ==
                                                                  static_cast<uint32_t>(cfg.cluster_lane))) {
                const uint32_t count = extra->barrier_defer_wait_count;
                if (count != 0) {
#if !defined(__DAV_CUBE__)
                    // The producer publishes its defer registration before signaling.
                    if (acquire_at_launch) {
                        percounter_wait_calendar_barrier(CalendarBarrierKind::Mix);
                        percounter_memory_barrier();
                        acquire_at_launch = false;
                    }
#endif
                    const auto *defer_waits =
                        percounter_calendar_table<CalendarWait>(image, bytes, extra->barrier_defer_wait_offset, count);
                    if (defer_waits == nullptr) {
                        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, row_task_id());
                        return false;
                    }
                    for (uint32_t i = 0; i < count; ++i)
                        if (!percounter_calendar_wait_wave_defer(cfg, defer_waits + i, pending_wave_defer))
                            return false;
                }
            }
        }
        const auto wait_table = [&]() __aicore__ {
            if constexpr (PlainCalls) {
                if ((flags & CALENDAR_EXEC_INLINE_WAIT) != 0) return &dispatch->inline_wait;
            }
            const __gm__ volatile CalendarDispatch &binding = *dispatch;
            return reinterpret_cast<const __gm__ CalendarWait *>(image + binding.waits_offset);
        };
        if ((flags & CALENDAR_EXEC_INPUT_FOLLOWER) != 0) {
            if (wait_count != 0) {
                percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, percounter_order_task_id(entry));
                return false;
            }
            const uint32_t sequence = sequence_base + mix_delta;
            const bool ready = (flags & CALENDAR_EXEC_FANIN) != 0 ?
                                   percounter_calendar_wait_cluster_input<true>(cfg, wait_table, sequence, entry) :
                                   percounter_calendar_wait_cluster_input(cfg, wait_table, sequence, entry);
            if (!ready) return false;
        } else if ((flags & CALENDAR_EXEC_FANIN) != 0) {
            const auto retry_cycles = percounter_calendar_retry_cycles(cfg, blocks, wait_count != 0);
            const uint64_t wait_begin = percounter_l2_clock();
            if (!percounter_calendar_wait_fanin<CheckDefer>(
                    cfg, wait_table(), mix_delta, wait_count, entry, retry_cycles
                ))
                return false;
            percounter_confirm_l2_wait(cfg, wait_begin, PercounterWaitSource::DirectCounter);
            percounter_record_task_event(
                cfg, PercounterTaskEventKind::InputsReady, entry, percounter_detail_event_clock(cfg)
            );
        } else if (join != nullptr || wait_count != 0) {
            const auto *waits = wait_count == 0 ? nullptr : wait_table();
            if (!percounter_calendar_enter<plain_l0>(
                    cfg, join, waits, wait_count, sequence_base, row_ordinal, leader_flags, blocks, sync, entry, flags,
                    pending_wave_defer, inputs_ordered
                ))
                return false;
        } else if (pending_wave_defer) {
            percounter_record_task_event(
                cfg, PercounterTaskEventKind::InputsReady, entry, percounter_detail_event_clock(cfg)
            );
        }
        if ((flags & CALENDAR_EXEC_INPUT_OWNER) != 0) {
            const uint32_t sequence = sequence_base + row_ordinal;
            percounter_ssbuf_store_release(&cfg.ssbuf->mix.release[cfg.cluster_lane], sequence);
            inputs_ordered = true;
        }
        if (row_event != nullptr && !acquire_at_launch) row_event->detail = get_sys_cnt_aicore();
        bool capture = false;
        bool skip_kernel = false;
        if (__builtin_expect(special_dispatch, false)) {
            capture = !control_row && args_dump;
            const auto decision = percounter_decide_special_dispatch(cfg, *extra, control_row, has_predicate, capture);
            if (decision == CalendarDispatchDecision::Stop) return false;
            skip_kernel = decision == CalendarDispatchDecision::Skip;
            if (has_predicate || capture) inputs_ordered = false;
            if (has_predicate && !skip_kernel && !bind_call()) return false;
        }
        bool credited = false;
        const auto completion_barrier = [&]() __aicore__ {
            return calendar_decode_barrier(
                (dispatch_and_barriers >> CALENDAR_BARRIER_EXIT_SHIFT) & CALENDAR_BARRIER_TAG_MASK, cube, false
            );
        };
        bool completion_signaled = false;
        const auto publish_completion = [&](bool at_kernel_return) __aicore__ {
            ProfileScope profile_scope(cfg.scalar, ProfilePhase::Complete, entry);
            percounter_calendar_add(done_add_cmd);
            const uint64_t issued = percounter_task_event_clock(cfg);
            if constexpr (TaskProfileCompilation<>::enabled) {
                if (cfg.profile_level == 2) {
                    if (!skip_kernel) {
                        cfg.profile_completion_event =
                            (issued << 2) | (uint64_t{at_kernel_return} << 1) | uint64_t{done_add_cmd != 0};
                        return;
                    }
                    // A skipped row has no kernel timing record. Attach its
                    // input observation directly to the completion event.
                    if (cfg.profile_wait.detail != 0) {
                        if (auto *event = percounter_record_task_event(
                                cfg, PercounterTaskEventKind::SkippedRowWait, entry, cfg.profile_wait.begin,
                                cfg.profile_wait.ready
                            ))
                            event->wait_detail = cfg.profile_wait.detail;
                    }
                }
            }
            percounter_record_task_event(
                cfg, PercounterTaskEventKind::CompletionIssue, entry, issued, done_add_cmd != 0
            );
        };
        if (skip_kernel) {
            if (measurement != nullptr) measurement->publication = CalendarPmuPublication::Skipped;
            percounter_memory_barrier();
            if (sample != nullptr) {
                const uint64_t cycles = get_sys_cnt_aicore();
                sample->start = cycles;
                sample->end = cycles;
            }
        } else {
            bool may_defer = false;
            if constexpr (CheckDefer) {
                may_defer = extra->may_defer != 0;
                if (cfg.defer_enabled != may_defer) {
                    percounter_ssbuf_store_field(&cfg.lane_context->global.async_present, uint32_t{may_defer});
                    cfg.defer_enabled = may_defer;
                }
            }
            const bool issue_sync_all = next_boundary && !has_barrier && i + 1 < row_count && row[1].wait_count == 0 &&
                                        row[1].mix_delta == boundaries.received + 1 &&
                                        boundaries.received < boundaries.count;
            bool async_touched = false;
            const auto on_return = [&]() __aicore__ {
                if constexpr (CheckDefer)
                    async_touched = may_defer && percounter_ssbuf_load_field(&cfg.lane_context->async_touched) != 0;
                if (async_touched || capture || measurement != nullptr) return;
#if !defined(__DAV_CUBE__)
                // A Vector arrival only publishes a flag. Send it after the
                // output fence, ahead of DONE, for either kind of MIX handoff.
                if (issue_sync_all) {
                    boundaries.issue(cfg);
                } else if (has_barrier && completion_barrier() == CalendarBarrierKind::Mix) {
                    percounter_signal_calendar_barrier(CalendarBarrierKind::Mix);
                    completion_signaled = true;
                }
#endif
                if (!credited) publish_completion(true);
                credited = true;
#if defined(__DAV_CUBE__)
                if (issue_sync_all) boundaries.issue(cfg);
#endif
            };
            const auto acquire_inputs = [&]() __aicore__ {
                if (!acquire_at_launch) return true;
                if (boundaries.issued) {
                    if (!boundaries.acquire(cfg, true)) return false;
                    if (row_event != nullptr) row_event->detail = get_sys_cnt_aicore();
                    return true;
                }
                const uint64_t begin = percounter_l2_begin(cfg);
                percounter_wait_calendar_barrier(CalendarBarrierKind::Mix);
                percounter_confirm_l2_wait(cfg, begin, PercounterWaitSource::WaitCalendarBarrier);
                percounter_l2_interval(cfg, PercounterTaskEventKind::HandoffWaitBarrier, entry, begin);
                if (row_event != nullptr) row_event->detail = get_sys_cnt_aicore();
                percounter_memory_barrier();
                return true;
            };
            // Every plain row calls a kernel. The lane only needs the last output-fence timestamp.
            const bool record_window_end = !PlainCalls || i + 1 == lane.business_end;
            __gm__ CalendarBlockClaim *claim = nullptr;
            __gm__ CalendarMixTicket *mix_claim = nullptr;
            bool execute_here = true;
            if constexpr (ClaimedRows) {
                if (cohort_group) {
                    execute_here = !dynamic_cohort;
                    if constexpr (MixedCohorts) {
                        if (!cohort_block && execute_here) {
                            mix_claim =
                                const_cast<__gm__ CalendarMixTicket *>(percounter_calendar_table<CalendarMixTicket>(
                                    image, bytes, claim_offsets[i] & ~(CALENDAR_COHORT_CLAIM | CALENDAR_MIX_CLAIM), 1
                                ));
                            if (cfg.cluster_lane == ((mix_claim->mask & 1U) ? 0 : 1))
                                percounter_gm_store(mix_claim->owner, uint64_t(cfg.cluster_index + 1));
                        }
                    }
                    if (dynamic_cohort) {
                        if (!acquire_inputs() || !percounter_calendar_wait(cfg, [&]() __aicore__ {
                                return percounter_gm_read(cohort_group->completed) == blocks;
                            }))
                            return false;
                        percounter_memory_barrier();
                        credited = true;
                        on_return();
                        if (record_window_end) cfg.work_window.end_cycle = get_sys_cnt_aicore();
                    }
                } else if (claim_offsets[i] & CALENDAR_MIX_CLAIM) {
                    mix_claim = const_cast<__gm__ CalendarMixTicket *>(percounter_calendar_table<CalendarMixTicket>(
                        image, bytes, claim_offsets[i] & ~CALENDAR_MIX_CLAIM, 1
                    ));
                    if (!mix_claim || sync || mix_claim->home != uint32_t(cfg.cluster_index) ||
                        !(mix_claim->mask & (1U << cfg.cluster_lane))) {
                        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
                        return false;
                    }
                    const uint64_t home = 1 + cfg.cluster_index;
                    const uint64_t owner = percounter_gm_compare_exchange(mix_claim->owner, uint64_t{0}, home);
                    execute_here = !owner || owner == home;
                    if (!execute_here) {
                        if (!acquire_inputs() || !percounter_calendar_wait(cfg, [&]() __aicore__ {
                                return percounter_gm_read(mix_claim->finished[cfg.cluster_lane]) != 0;
                            }))
                            return false;
                        percounter_memory_barrier();
                        credited = true;
                        on_return();
                        if (record_window_end) cfg.work_window.end_cycle = get_sys_cnt_aicore();
                    }
                } else if (claim_offsets[i]) {
                    claim = const_cast<__gm__ CalendarBlockClaim *>(
                        percounter_calendar_table<CalendarBlockClaim>(image, bytes, claim_offsets[i], 1)
                    );
                    if (!claim || join || sync || (flags & (CALENDAR_EXEC_PREDICATE | CALENDAR_EXEC_CONTROL))) {
                        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
                        return false;
                    }
                    execute_here = percounter_gm_compare_exchange(claim->state, uint64_t{0}, uint64_t{1}) == 0;
                    if (!execute_here) {
                        if (!acquire_inputs() || !percounter_calendar_wait(cfg, [&]() __aicore__ {
                                return percounter_gm_read(claim->state) >= 2;
                            }))
                            return false;
                        percounter_memory_barrier();
                        credited = true;
                        on_return();  // The home lane still owes its physical barrier arrivals.
                        if (record_window_end) cfg.work_window.end_cycle = get_sys_cnt_aicore();
                    }
                }
            }
            if (execute_here && !percounter_run_task<RecordDiagnostics>(
                                    cfg, call, extra, entry, sample, measurement, profile_tasks,
                                    inputs_ordered || acquire_at_launch, record_window_end, acquire_inputs, on_return
                                ))
                return false;
            if constexpr (ClaimedRows) {
                if (cohort_block && execute_here)
                    percounter_gm_store(cohort_block->finished, calendar_claim_finished(cfg));
                if (mix_claim && execute_here) percounter_gm_store(mix_claim->finished[cfg.cluster_lane], uint64_t{1});
                if (claim && execute_here) percounter_gm_store(claim->state, calendar_claim_finished(cfg));
            }
            if constexpr (CheckDefer) {
                if (__builtin_expect(async_touched, false)) {
                    if (!percounter_calendar_seal(cfg, extra, sample, entry, barrier_only, &deferred)) return false;
                    percounter_ssbuf_store_field(&cfg.lane_context->async_touched, uint32_t{0});
                }
            }
        }
        if (measurement != nullptr) {
            dcci(measurement, SINGLE_CACHE_LINE, CACHELINE_OUT);
            percounter_memory_barrier();
        }
        if (capture && !calendar_args_dump_boundary(cfg, extra->task_id, ArgsDumpStage::AFTER_COMPLETION)) {
            percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, row_task_id());
            return false;
        }
        if (!credited && !deferred) publish_completion(false);
#if defined(__CPU_SIM)
        if (barrier_only || has_barrier)
            percounter_gm_fetch_add(cfg.counters[row_task_id()].calendar_barrier_sim_arrived, uint64_t{1});
#endif
        if (deferred && cfg.barrier_count != 0) percounter_memory_barrier();
        if (has_barrier) {
            const auto kind = completion_barrier();
            if (kind == CalendarBarrierKind::None) {
                percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, row_task_id());
                return false;
            }
#if defined(__CPU_SIM)
            const uint32_t expected = kind == CalendarBarrierKind::Mix ? blocks * PLATFORM_CORES_PER_BLOCKDIM : blocks;
            if (!percounter_calendar_wait(cfg, [&]() __aicore__ {
                    return percounter_gm_read(cfg.counters[row_task_id()].calendar_barrier_sim_arrived) == expected;
                }))
                return false;
#endif
            if (!completion_signaled) {
                const auto begin = percounter_l2_begin(cfg);
                percounter_signal_calendar_barrier(kind);
                percounter_l2_interval(cfg, PercounterTaskEventKind::HandoffSignalBarrier, entry, begin);
            }
            // Keep the handoff to any other core type on the critical path.
            const bool can_prepare = kind == CalendarBarrierKind::Cube || kind == CalendarBarrierKind::Vector ||
                                     kind == CalendarBarrierKind::Mix;
            const bool bound = !can_prepare || !has_successor || args_dump || prepare_successor(row + 1);
#if !defined(__DAV_CUBE__)
            const bool ordinary_lane =
                PlainCalls || (RecordDiagnostics && !CheckDefer && !args_dump && !task_timing && sample == nullptr &&
                               measurement == nullptr && (lane.flags & CALENDAR_LANE_PLAIN_CALLS) != 0);
            pending_mix_release = kind == CalendarBarrierKind::Mix &&
                                  (ordinary_lane || (flags & CALENDAR_EXEC_BARRIER_RECEIVE) != 0) &&
                                  successor_has_no_input_wait();
#else
            if constexpr (PlainCalls) {
                pending_mix_release = kind == CalendarBarrierKind::Mix && call_prepared &&
                                      (dispatch_and_barriers & CALENDAR_CUBE_LATE_RELEASE) != 0;
            }
#endif
            if (!pending_mix_release) {
                const auto begin = percounter_l2_begin(cfg);
                percounter_wait_calendar_barrier(kind);
                percounter_l2_interval(cfg, PercounterTaskEventKind::HandoffWaitBarrier, entry, begin);
            }
            if (!bound) return false;
        }
#if !defined(__CPU_SIM)
        if (cfg.barrier_count != 0 && !task_timing && !args_dump && has_successor) {
            const auto *next = row + 1;
            const bool inspect_entry = call_prepared ? (next_metadata.flags & CALENDAR_EXEC_BARRIER_RECEIVE) != 0 :
                                       PlainCalls    ? (flags & CALENDAR_EXEC_PREFETCH_SUCCESSOR) != 0 :
                                                       (next->flags & CALENDAR_EXEC_BARRIER_RECEIVE) != 0;
            if (inspect_entry) {
                const uint32_t tagged =
                    call_prepared ? next_metadata.dispatch_and_barriers : next->dispatch_and_barriers;
                const auto kind = calendar_decode_barrier(tagged & CALENDAR_BARRIER_TAG_MASK, cube, true);
                if (kind != CalendarBarrierKind::None) {
                    signaled_entry = kind;
                    percounter_signal_calendar_barrier(signaled_entry);
                } else if (!PlainCalls || call_prepared) {
                    // The prefetch hint can also denote sync-start without an entry barrier.
                    percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, row_task_id());
                    return false;
                }
            }
        }
#endif
        percounter_record_task_event(
            cfg, PercounterTaskEventKind::LocalRetired, entry, percounter_detail_event_clock(cfg)
        );
        if constexpr (RecordDiagnostics) percounter_commit_task_timing(cfg);
    }

    if constexpr (ClaimedRows) {
        if (cohort.cursor < cohort.count) {
            bool failed = false;
            if (!percounter_calendar_wait(
                    cfg,
                    [&]() __aicore__ {
                        failed = !cohort.probe(cfg, image, bytes, displacement);
                        return failed || cohort.cursor == cohort.count;
                    }
                ) ||
                failed)
                return false;
        }
        // Retired lanes can still lend their cluster. Stop once each ticket has an owner.
        if (mix.pool) {
            uint32_t checked = 0;
            bool failed = false;
            if (!percounter_calendar_wait(
                    cfg,
                    [&]() __aicore__ {
                        while (checked < mix.pool->count && percounter_gm_read(mix.tickets[checked].owner))
                            ++checked;
                        if (checked == mix.pool->count) return true;
                        failed = !mix.template probe<MixedCohorts>(cfg, image, bytes, displacement);
                        return failed;
                    }
                ) ||
                failed)
                return false;
        }
        // One circular pass after the last local row and cooperative handoff.
        // A ticket that is still blocked remains the responsibility of its home row.
        if (pool && row_count && !boundaries.count) {
            if (!percounter_calendar_help_range(cfg, image, bytes, *pool, cursor)) return false;
            if (cursor && !percounter_calendar_help_range(cfg, image, bytes, *pool, 0, cursor)) return false;
        }
    }
    if (!percounter_calendar_wait_exit(cfg, image, bytes, lane.exit_wait_offset, lane.exit_wait_count)) return false;
    if (boundaries.received != boundaries.count) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return false;
    }
    if constexpr (RecordDiagnostics) {
        if (diagnostics != nullptr) {
            auto *writable = const_cast<__gm__ uint8_t *>(image);
            for (uint32_t i = 0; i < row_count; ++i) {
                if (diagnostics[i].sample_offset != 0)
                    dcci(writable + diagnostics[i].sample_offset, SINGLE_CACHE_LINE, CACHELINE_OUT);
                if (diagnostics[i].pmu_offset != 0)
                    dcci(writable + diagnostics[i].pmu_offset, SINGLE_CACHE_LINE, CACHELINE_OUT);
            }
            dsb((mem_dsb_t)0);
        }
    }
    return true;
}

inline __aicore__ void percounter_calendar_loop(const LaneConfig &cfg, uint64_t offset, uint64_t image_bytes) {
    if (cfg.aiv_per_cluster != 2 || offset < sizeof(PercounterControl) || offset % alignof(CalendarRangeHeader) != 0 ||
        offset > image_bytes || image_bytes - offset < sizeof(CalendarRangeHeader)) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return;
    }
    const auto *calendar = scheduler_state_at<CalendarRangeHeader>(cfg.control, offset);
    const auto *image = reinterpret_cast<const __gm__ uint8_t *>(calendar);
    const uint64_t bytes = calendar->execution_bytes;
    const uint32_t workers = calendar->worker_count;
    const uint32_t cluster = static_cast<uint32_t>(cfg.cluster_index);
    const uint32_t lane_index = static_cast<uint32_t>(cfg.cluster_lane);
    const uint32_t worker =
        lane_index == 0 ? cluster : cfg.cluster_count + cluster * cfg.aiv_per_cluster + lane_index - 1;
    const auto *lanes = percounter_calendar_table<CalendarLane>(image, bytes, calendar->lanes_offset, workers);
    if (bytes > image_bytes - offset || workers != cfg.cluster_count * PLATFORM_CORES_PER_BLOCKDIM ||
        worker >= workers || lanes == nullptr) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return;
    }
    const auto &lane = lanes[worker];
    const uint64_t credit =
        calendar->progress_notify == 0 ? 0 : percounter_soc_sram_add_address(calendar->progress_notify);
    CalendarSyncState boundaries{calendar->boundary_count};
    if (worker + 1 == workers) boundaries.boundary_credit = credit;
#if defined(__CPU_SIM)
    boundaries.participants = workers;
    boundaries.arrivals = const_cast<__gm__ uint64_t *>(
        percounter_calendar_table<uint64_t>(image, bytes, calendar->boundary_arrivals_offset, boundaries.count)
    );
    if (boundaries.count != 0 && boundaries.arrivals == nullptr) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return;
    }
#endif
    const bool diagnostics = lane.diagnostics_offset != 0 || cfg.pmu_reg_base != 0 ||
                             cfg.task_timing_slots != nullptr || cfg.profile != nullptr ||
                             cfg.profile_buffer != nullptr || cfg.args_dump_enabled;
    const auto execute = [&](auto defer) __aicore__ {
        constexpr bool check_defer = decltype(defer)::value;
        if (lane.helper_range_offset || lane.claim_offsets_offset || lane.mix_pool_offset || lane.cohort_pool_offset) {
            if (check_defer || diagnostics || profile_compiled || task_profile_compiled ||
                !(lane.flags & CALENDAR_LANE_PLAIN_CALLS)) {
                percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
                return false;
            }
            if (lane.flags & CALENDAR_LANE_MIX_COHORT)
                return percounter_calendar_execute_lane<
                    false, false, true, true, PERCOUNTER_DYNAMIC_PROBES_PER_CALENDAR_CHECK, true>(
                    cfg, image, bytes, lane, boundaries
                );
            return percounter_calendar_execute_lane<false, false, true, true>(cfg, image, bytes, lane, boundaries);
        }
        if constexpr (!task_profile_compiled) {
            if (!diagnostics) {
                if constexpr (!check_defer) {
                    if ((lane.flags & CALENDAR_LANE_PLAIN_CALLS) != 0)
                        return percounter_calendar_execute_lane<false, false, true>(
                            cfg, image, bytes, lane, boundaries
                        );
                }
                return percounter_calendar_execute_lane<check_defer, false>(cfg, image, bytes, lane, boundaries);
            }
        }
        return percounter_calendar_execute_lane<check_defer, true>(cfg, image, bytes, lane, boundaries);
    };
    const bool defer = calendar->has_deferred_tasks != 0;
    if (!defer) percounter_ssbuf_store_field(&cfg.lane_context->global.async_present, uint32_t{0});
    if ((defer ? execute(std::true_type{}) : execute(std::false_type{})) && credit != 0) {
        percounter_memory_barrier();
        percounter_calendar_add(credit);
    }
}
