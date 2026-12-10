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
    const LaneConfig &cfg, const __gm__ CalendarExecutionExtra *extra, bool sink, __gm__ CalendarTiming *sample,
    uint64_t entry, bool barrier_only, bool *deferred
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
    group->calendar_shell_add_cmd = sink ? extra->shell_add_cmd : 0;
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
    percounter_calendar_add(percounter_gm_read(group.calendar_shell_add_cmd));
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
    uint64_t range_key = UINT64_MAX, uint32_t retry_cycles = 0, bool row_wait = false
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
        } else if (tag == CALENDAR_WAIT_GM_TARGET) {
            auto *watermark = reinterpret_cast<__gm__ volatile uint64_t *>(address);
            if (!percounter_calendar_wait(cfg, [&]() __aicore__ {
                    return percounter_gm_read(*watermark) >= target;
                }))
                return false;
            if (range_key != UINT64_MAX)
                percounter_record_task_event(
                    cfg, PercounterTaskEventKind::GraphReadyObserved, range_key, percounter_task_event_clock(cfg),
                    target
                );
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
            percounter_confirm_l2_wait(
                cfg, wait_begin,
                tag == CALENDAR_WAIT_GM_TARGET ? PercounterWaitSource::GmWatermark : PercounterWaitSource::DirectCounter
            );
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

inline __aicore__ bool percounter_calendar_wait_range(
    const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, uint32_t offset, uint32_t count,
    uint64_t range_key = UINT64_MAX
) {
    if (count == 0) return true;
    const auto *waits = percounter_calendar_table<CalendarWait>(image, bytes, offset, count);
    if (waits == nullptr) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return false;
    }
    if (!percounter_calendar_wait_list(cfg, waits, count, 0, range_key)) return false;
    percounter_memory_barrier();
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
    ProfileScope scope(percounter_scalar_current(), ProfilePhase::SignalCalendarBarrier);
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
    ProfileScope scope(percounter_scalar_current(), ProfilePhase::WaitCalendarBarrier);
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
    ProfileScope scope(cfg.scalar, ProfilePhase::AdvanceCalendarBarrier);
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
    ProfileScope scope(cfg.scalar, ProfilePhase::WaitWaveDefer);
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

inline __aicore__ bool percounter_calendar_enter(
    const LaneConfig &cfg, const __gm__ CalendarLocalJoin *join, const __gm__ CalendarWait *waits, uint32_t wait_count,
    uint32_t sequence_base, uint32_t leader_flags, uint32_t blocks, bool sync, uint64_t entry, uint16_t flags,
    bool pending_wave_defer, bool &inputs_ordered, PercounterL2Handoff *handoff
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
        } else if (!percounter_calendar_wait_list(cfg, waits, wait_count, entry, UINT64_MAX, retry_cycles, true)) {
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
        const uint64_t wait_begin = percounter_l2_clock();
        if (!percounter_calendar_wait(cfg, [&]() __aicore__ {
                return percounter_ssbuf_load_field(&signal->release[lead]) >= release;
            }))
            return false;
        percounter_confirm_l2_wait(cfg, wait_begin, PercounterWaitSource::MixRelease);
        percounter_record_task_event(
            cfg, PercounterTaskEventKind::MixReleaseObserved, entry, percounter_detail_event_clock(cfg)
        );
        return true;
    }
    const uint32_t release = sequence_base + join->arrive[lane];
    const auto wait_local = [&]() __aicore__ {
        if ((leader_flags & CALENDAR_JOIN_RELEASE_ONLY) != 0) return true;
        const uint32_t low_lane = lane == 0 ? 1 : 0;
        const uint32_t high_lane = lane == 2 ? 1 : 2;
        const uint32_t low_ordinal = join->arrive[low_lane];
        const uint32_t high_ordinal = join->arrive[high_lane];
        if (low_ordinal == 0 && high_ordinal == 0) return true;
        const auto *first = &signal->arrive[low_ordinal != 0 ? low_lane : high_lane];
        const uint32_t first_token = sequence_base + (low_ordinal != 0 ? low_ordinal : high_ordinal);
        const uint64_t begin = percounter_l2_clock();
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
            handoff->mix_arrival_end = percounter_l2_clock();
            const uint32_t mask = (uint32_t(low_ordinal != 0) << low_lane) | (uint32_t(high_ordinal != 0) << high_lane);
            handoff->mix_arrival_begin_and_mask = (begin << 3) | mask;
        }
        return arrived;
    };
    if (!wait_local() || !enter()) return false;
    // The fence before the release also orders this lane's input observation.
    percounter_ssbuf_store_release(&signal->release[lane], release);
    inputs_ordered = true;
    return true;
}

template <bool Summarized = false>
inline __aicore__ bool percounter_calendar_wait_cluster_input(
    const LaneConfig &cfg, const __gm__ CalendarWait &wait, uint32_t sequence, uint64_t entry
) {
    const uint32_t peer = 3 - cfg.cluster_lane;
    const uint64_t command = wait.read_cmd;
    const uint64_t target = wait.target;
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

struct CalendarRowBinding {
    const __gm__ CalendarDispatch *dispatch;
    const __gm__ CalendarExecutionExtra *extra;
    const __gm__ CalendarWait *waits;
    uint64_t done_add_cmd;
    uint64_t entry;
    uint32_t dispatch_and_barriers;
    uint32_t mix_delta;
    uint16_t block_index, block_count, wait_count, flags;
    CalendarKernelCall call;
};

enum class CalendarBindingPart { RowAndCall, RowOnly, SelectedCall };

// Predicated rows read their row metadata before waiting, and their callable only if selected.
// A successor prepared across a completion barrier reuses the same binding on the next iteration.
template <bool RecordDiagnostics>
inline __aicore__ bool percounter_load_calendar_binding(
    const LaneConfig &cfg, const __gm__ uint8_t *base, const __gm__ CalendarExecutionRow &row,
    CalendarRowBinding &bound, CalendarBindingPart part, bool profile_tasks, bool instruction_prefetched,
    bool arguments_prefetched
) {
    ProfileScope scope(cfg.scalar, ProfilePhase::LoadBinding);
    if (part != CalendarBindingPart::SelectedCall) {
        bound.dispatch_and_barriers = row.dispatch_and_barriers;
        bound.block_index = row.block_index;
        bound.block_count = row.block_count;
        bound.wait_count = row.wait_count;
        bound.dispatch = reinterpret_cast<const __gm__ CalendarDispatch *>(
            base + calendar_dispatch_offset(bound.dispatch_and_barriers)
        );
        const __gm__ volatile CalendarDispatch &dispatch = *bound.dispatch;
        bound.extra = reinterpret_cast<const __gm__ CalendarExecutionExtra *>(base + dispatch.extra_offset);
        bound.waits = reinterpret_cast<const __gm__ CalendarWait *>(base + dispatch.waits_offset);
        bound.done_add_cmd = dispatch.done_add_cmd;
        if constexpr (TaskProfileCompilation<>::enabled) {
            bound.entry = percounter_order_entry(dispatch.profile_task_id, bound.block_index, bound.block_count);
        } else {
            bound.entry =
                profile_tasks ? percounter_order_entry(bound.extra->task_id, bound.block_index, bound.block_count) : 0;
        }
        bound.call = {};
    }
    scope.set_entry(bound.entry);
    if (part == CalendarBindingPart::RowOnly) return true;
    const __gm__ volatile CalendarDispatch &binding = *bound.dispatch;
    const uint64_t function = binding.kernel_entry;
    auto *payload = reinterpret_cast<__gm__ DispatchPayload *>(binding.args_address);
    if (function == 0 || payload == nullptr) {
        percounter_fail(
            cfg, SchedulerGraphResult::INVALID_CALLABLE, bound.extra->task_id, bound.flags & CALENDAR_EXEC_ROLE_MASK
        );
        return false;
    }
#if defined(__CCE_AICORE__) && __NPU_ARCH__ == 3510
    constexpr uint16_t synchronized = CALENDAR_EXEC_SYNC_START | CALENDAR_EXEC_BARRIER_RECEIVE;
    if (!instruction_prefetched && (bound.flags & synchronized) != 0) {
        // Fetch the 2 KiB instruction window containing the resolved entry
        // while this lane is still preparing its arguments and waiting for inputs.
        percounter_preload_calendar_entry(function);
    }
#endif
#if defined(__CCE_AICORE__)
    if (!arguments_prefetched) percounter_prefetch_arguments(payload, binding.prefetch_word);
#endif
    auto &call = bound.call;
    call.kernel = reinterpret_cast<PercounterKernelFunc>(function);
    call.arguments = reinterpret_cast<__gm__ int64_t *>(payload->args);
    if (RecordDiagnostics && __builtin_expect(cfg.task_timing_slots != nullptr, false)) {
        const int32_t timing_slot = bound.extra->timing_slot;
        if (timing_slot >= 0 && timing_slot < NUM_TASK_TIMING_SLOTS)
            call.timing_slot = cfg.task_timing_slots + timing_slot;
    }
    auto *context = cfg.lane_context;
    percounter_ssbuf_store_field(&context->local.block_idx, static_cast<int32_t>(bound.block_index));
    percounter_ssbuf_store_field(&context->local.block_num, static_cast<int32_t>(bound.block_count));
    return true;
}

template <bool CheckDefer, bool RecordDiagnostics, bool PlainCalls = false>
inline __aicore__ bool percounter_calendar_execute_range_pipelined(
    const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, const __gm__ CalendarRange &range,
    uint32_t sample_offset, uint32_t range_index, bool &pending_exit_mix_barrier, bool is_last_range,
    const __gm__ CalendarRange *next_range, bool &next_instr_prefetched, bool &next_args_prefetched
) {
    static_assert(!PlainCalls || (!CheckDefer && !RecordDiagnostics));
    ProfileScope range_scope(cfg.scalar, ProfilePhase::ExecuteRange);
    const uint32_t row_count = range.row_count;
    const uint32_t binding_offset = range.binding_offset;
    const uint32_t sequence_base = range.sequence_base;
    const auto *rows = percounter_calendar_table<CalendarExecutionRow>(image, bytes, range.rows_offset, row_count);
    if ((row_count != 0 && (rows == nullptr || binding_offset < sizeof(CalendarRangeHeader) ||
                            binding_offset >= bytes || binding_offset % alignof(CalendarDispatch) != 0))) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return false;
    }
    __gm__ CalendarPmuCell *pmu = nullptr;
    if (RecordDiagnostics && range.pmu_offset != 0) {
        pmu = const_cast<__gm__ CalendarPmuCell *>(
            percounter_calendar_table<CalendarPmuCell>(image, bytes, range.pmu_offset, row_count)
        );
        if (pmu == nullptr || cfg.pmu_reg_base == 0) {
            percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
            return false;
        }
    }
    const __gm__ uint8_t *binding = image + binding_offset;
    __gm__ CalendarTiming *samples = nullptr;
    if (RecordDiagnostics && sample_offset != 0) {
        samples = const_cast<__gm__ CalendarTiming *>(
            percounter_calendar_table<CalendarTiming>(image, bytes, sample_offset, row_count)
        );
        if (samples == nullptr) {
            percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
            return false;
        }
    }
    uint64_t range_key = UINT64_MAX;
    if constexpr (task_profile_compiled) {
        if (cfg.task_events != nullptr &&
            (profile_compiled || range.entry_wait_count != 0 || range.graph_shell_id != UINT32_MAX)) {
            range_key = (uint64_t{range.graph_shell_id} << 32) | range_index;
            percounter_record_task_event(
                cfg, PercounterTaskEventKind::RangeEnterBegin, range_key, percounter_task_event_clock(cfg)
            );
        }
    }
    if (range.entry_wait_count != 0) {
        if (pending_exit_mix_barrier) {
            percounter_wait_calendar_barrier(CalendarBarrierKind::Mix);
            percounter_memory_barrier();
            pending_exit_mix_barrier = false;
        }
        ProfileScope scope(cfg.scalar, ProfilePhase::RangeEnter);
        if (!percounter_calendar_wait_range(
                cfg, image, bytes, range.entry_wait_offset, range.entry_wait_count, range_key
            ))
            return false;
    }
    if (range_key != UINT64_MAX)
        percounter_record_task_event(
            cfg, PercounterTaskEventKind::RangeEntered, range_key, percounter_task_event_clock(cfg)
        );

    const bool exit_mix_barrier = (range.flags & CALENDAR_RANGE_EXIT_MIX_BARRIER) != 0;
    const bool host_immutable = (range.flags & CALENDAR_RANGE_HOST_IMMUTABLE) != 0;
    if (row_count == 0) {
        if (pending_exit_mix_barrier) {
            percounter_wait_calendar_barrier(CalendarBarrierKind::Mix);
            percounter_memory_barrier();
            pending_exit_mix_barrier = false;
        }
        ProfileScope scope(cfg.scalar, ProfilePhase::RangeExit);
        if (!percounter_calendar_wait_range(cfg, image, bytes, range.exit_wait_offset, range.exit_wait_count))
            return false;
        percounter_calendar_add(range.tail_add_cmd);
        if (exit_mix_barrier) {
            percounter_signal_calendar_barrier(CalendarBarrierKind::Mix);
            pending_exit_mix_barrier = true;
        }
        return true;
    }
    const bool exit_mix_on_last_row = exit_mix_barrier && range.exit_wait_count == 0 && range.tail_add_cmd == 0;
    const bool profile_tasks = TaskProfileCompilation<>::enabled ||
                               (RecordDiagnostics && (cfg.profile != nullptr || cfg.profile_buffer != nullptr));
    const bool args_dump = RecordDiagnostics && cfg.args_dump_enabled;
    const bool task_timing = RecordDiagnostics && cfg.task_timing_slots != nullptr;
    bool deferred_entry_mix_wait = false;
    bool range_entry_ordered = false;
    if (pending_exit_mix_barrier) {
        pending_exit_mix_barrier = false;
        const uint16_t first_flags = rows[0].flags;
        const bool can_defer_to_launch =
            host_immutable && !args_dump && rows[0].mix_delta == 0 && rows[0].wait_count == 0 &&
            (first_flags & (CALENDAR_EXEC_SEPARATE_INPUT | CALENDAR_EXEC_CONTROL | CALENDAR_EXEC_PREDICATE)) == 0;
        if (can_defer_to_launch) {
            deferred_entry_mix_wait = true;
        } else {
            percounter_wait_calendar_barrier(CalendarBarrierKind::Mix);
            percounter_memory_barrier();
            range_entry_ordered = true;
        }
    }
    CalendarRowBinding bound{};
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
    bool successor_prefetched = next_instr_prefetched;
    bool successor_arguments_prefetched = next_args_prefetched;
    next_instr_prefetched = false;
    next_args_prefetched = false;
    for (uint32_t i = 0; i < row_count; ++i) {
        const bool has_successor = i + 1 < row_count;
        const uint64_t row_begin = percounter_task_event_clock(cfg);
        const auto *row = rows + i;
        const uint16_t flags = call_prepared ? bound.flags : row->flags;
        const uint32_t mix_delta = call_prepared ? bound.mix_delta : row->mix_delta;
        constexpr uint16_t non_join_flags =
            CALENDAR_EXEC_FANIN | CALENDAR_EXEC_INPUT_OWNER | CALENDAR_EXEC_INPUT_FOLLOWER;
        const auto *join = mix_delta != 0 && (flags & non_join_flags) == 0 ?
                               reinterpret_cast<const __gm__ CalendarLocalJoin *>(
                                   reinterpret_cast<const __gm__ uint8_t *>(row) + mix_delta
                               ) :
                               nullptr;
        uint32_t leader_flags = 0;
        if (join != nullptr) {
            leader_flags = join->leader_lane;
            const uint32_t lane = static_cast<uint32_t>(cfg.cluster_lane);
            if ((leader_flags & CALENDAR_JOIN_RELEASE_ONLY) == 0 && (leader_flags & CALENDAR_JOIN_LANE_MASK) != lane) {
                percounter_ssbuf_store_release(&cfg.ssbuf->mix.arrive[lane], sequence_base + join->arrive[lane]);
            }
        }
        const uint32_t role = flags & CALENDAR_EXEC_ROLE_MASK;
        const bool sync = (flags & CALENDAR_EXEC_SYNC_START) != 0;
        const bool sink = !PlainCalls && (flags & CALENDAR_EXEC_SINK) != 0;
        const bool control_row = !PlainCalls && (flags & CALENDAR_EXEC_CONTROL) != 0;
        const bool has_predicate = !PlainCalls && (flags & CALENDAR_EXEC_PREDICATE) != 0;
        const bool special_dispatch = control_row || has_predicate || args_dump;
        const bool instruction_prefetched = successor_prefetched;
        const bool arguments_prefetched = successor_arguments_prefetched;
        successor_prefetched = false;
        successor_arguments_prefetched = false;
        PercounterWaitObservation overflow_wait;
        PercounterL2Row *staged_row = nullptr;
        PercounterL2Handoff overflow_handoff;
        PercounterL2Handoff *handoff = nullptr;
        if constexpr (TaskProfileCompilation<>::enabled) {
            // Skipped rows release this reservation without incrementing the kernel stream cursor.
            const auto slot = *cfg.profile_task_count;
            if (slot < PERCOUNTER_L2_STAGED_ROWS && slot < cfg.task_capacity) staged_row = &cfg.l2_rows[slot];
            cfg.active_wait = staged_row != nullptr ? &staged_row->wait : &overflow_wait;
            handoff = staged_row != nullptr ? &staged_row->handoff : &overflow_handoff;
            cfg.active_wait->detail = 0;
            handoff->clear();
        }
        if (!call_prepared) {
            bound.flags = flags;
            bound.mix_delta = mix_delta;
            const auto part =
                control_row || has_predicate ? CalendarBindingPart::RowOnly : CalendarBindingPart::RowAndCall;
            const uint64_t begin = percounter_l2_clock();
            if (!percounter_load_calendar_binding<RecordDiagnostics>(
                    cfg, binding, *row, bound, part, profile_tasks, instruction_prefetched, arguments_prefetched
                ))
                return false;
            if constexpr (TaskProfileCompilation<>::enabled) {
                handoff->row_binding_end = percounter_l2_clock();
                handoff->row_binding_begin = begin;
            }
        }
        call_prepared = false;
        const uint32_t block = bound.block_index;
        const uint32_t blocks = bound.block_count;
        const uint32_t wait_count = bound.wait_count;
        const uint32_t dispatch_and_barriers = bound.dispatch_and_barriers;
        const auto *waits = bound.waits;
        const auto *extra = bound.extra;
        const uint64_t entry = bound.entry;
        bool deferred = false;
        const uint64_t done_add_cmd = bound.done_add_cmd;
        const bool has_barrier = (flags & CALENDAR_EXEC_COMPLETION_BARRIER) != 0;
        const bool barrier_only = cfg.barrier_count != 0 && done_add_cmd == 0;
        auto *row_event = percounter_record_task_event(
            cfg, PercounterTaskEventKind::RowBegin, entry, profile_compiled ? row_begin : 0
        );
        __gm__ CalendarTiming *sample = samples != nullptr ? samples + i : nullptr;
        __gm__ CalendarPmuCell *measurement = pmu != nullptr && !control_row ? pmu + i : nullptr;
        const bool has_row_input_wait =
            (flags & (CALENDAR_EXEC_INPUT_FOLLOWER | CALENDAR_EXEC_FANIN)) != 0 || join != nullptr || wait_count != 0;
        bool inputs_ordered = range_entry_ordered && !has_row_input_wait;
        range_entry_ordered = false;
#if defined(__CCE_AICORE__) && __NPU_ARCH__ == 3510
        // A completion barrier already advances binding of the next row.
        // Otherwise overlap its instruction fetch with this row's wait and call.
        if (!has_barrier && !special_dispatch && !task_timing && has_successor) {
            const auto *next = row + 1;
            constexpr uint16_t synchronized = CALENDAR_EXEC_SYNC_START | CALENDAR_EXEC_BARRIER_RECEIVE;
            constexpr uint16_t non_call = CALENDAR_EXEC_CONTROL | CALENDAR_EXEC_PREDICATE;
            const uint16_t next_flags = next->flags;
            if ((next_flags & synchronized) != 0 && (PlainCalls || (next_flags & non_call) == 0)) {
                const uint64_t prefetch_begin = percounter_l2_clock();
                const auto *next_dispatch = reinterpret_cast<const __gm__ volatile CalendarDispatch *>(
                    binding + calendar_dispatch_offset(next->dispatch_and_barriers)
                );
#if defined(__DAV_VEC__)
                auto *line = reinterpret_cast<__gm__ uint64_t *>(const_cast<__gm__ CalendarDispatch *>(next_dispatch));
                dc_preload(line, 0);
#endif
                const uint64_t function = next_dispatch->kernel_entry;
                if (function != 0) {
                    percounter_preload_calendar_entry(function);
                    successor_prefetched = true;
#if defined(__DAV_VEC__)
                    if constexpr (PlainCalls) {
                        if (wait_count != 0 || mix_delta != 0 || pending_mix_release ||
                            (flags & CALENDAR_EXEC_SEPARATE_INPUT) != 0) {
                            successor_arguments_prefetched = percounter_prefetch_calendar_arguments(*next_dispatch);
                        }
                    }
#endif
                }
                if constexpr (TaskProfileCompilation<>::enabled) {
                    if (!cube || successor_prefetched) {
                        handoff->prefetch_end = percounter_l2_clock();
                        handoff->prefetch_begin = prefetch_begin;
                    }
                }
            }
        }
#endif
#if defined(__CCE_AICORE__)
        // The cube handoff flag already proves the next row can use the MIX release.
        const bool prefetch_across_barrier =
            cube ? PlainCalls && (dispatch_and_barriers & CALENDAR_CUBE_LATE_RELEASE) != 0 : has_barrier || task_timing;
        if (prefetch_across_barrier && !special_dispatch && has_successor) {
            const auto *next = row + 1;
            constexpr uint16_t sync_row = CALENDAR_EXEC_SYNC_START | CALENDAR_EXEC_BARRIER_RECEIVE;
            constexpr uint16_t non_call = CALENDAR_EXEC_CONTROL | CALENDAR_EXEC_PREDICATE;
            const uint16_t next_flags = next->flags;
            const uint32_t next_dispatch_tag = next->dispatch_and_barriers;
            if (PlainCalls || ((cube || (next_flags & sync_row) != 0) && (next_flags & non_call) == 0)) {
                const uint64_t prefetch_begin = percounter_l2_clock();
                const uint32_t offset = calendar_dispatch_offset(next_dispatch_tag);
                auto *line = reinterpret_cast<__gm__ uint64_t *>(const_cast<__gm__ uint8_t *>(binding) + offset);
                dc_preload(line, 0);
                if constexpr (PlainCalls) {
                    const auto *next_dispatch = reinterpret_cast<const __gm__ volatile CalendarDispatch *>(line);
#if __NPU_ARCH__ == 3510
                    if ((next_flags & sync_row) != 0) {
                        if (const uint64_t function = next_dispatch->kernel_entry; function != 0) {
                            percounter_preload_calendar_entry(function);
                            successor_prefetched = true;
                        }
                    }
#endif
                    successor_arguments_prefetched = percounter_prefetch_calendar_arguments(*next_dispatch);
                }
                if constexpr (TaskProfileCompilation<>::enabled) {
                    handoff->prefetch_end = percounter_l2_clock();
                    handoff->prefetch_begin = prefetch_begin;
                }
            }
        }
        if (!has_successor && !special_dispatch && !deferred_entry_mix_wait && next_range != nullptr &&
            next_range->row_count != 0 && (next_range->flags & CALENDAR_RANGE_HOST_IMMUTABLE) != 0 &&
            next_range->entry_wait_count == 0 &&
            (exit_mix_on_last_row || (!exit_mix_barrier && range.exit_wait_count == 0))) {
            const auto *next_rows =
                reinterpret_cast<const __gm__ CalendarExecutionRow *>(image + next_range->rows_offset);
            const uint16_t next_flags = next_rows[0].flags;
            if (PlainCalls || (next_flags & (CALENDAR_EXEC_CONTROL | CALENDAR_EXEC_PREDICATE)) == 0) {
                const uint64_t prefetch_begin = percounter_l2_clock();
                const uint32_t next_offset = calendar_dispatch_offset(next_rows[0].dispatch_and_barriers);
                auto *line = reinterpret_cast<__gm__ uint64_t *>(
                    const_cast<__gm__ uint8_t *>(image) + next_range->binding_offset + next_offset
                );
                dc_preload(line, 0);
                if constexpr (PlainCalls) {
                    const auto *next_dispatch = reinterpret_cast<const __gm__ volatile CalendarDispatch *>(line);
#if __NPU_ARCH__ == 3510
                    if (const uint64_t function = next_dispatch->kernel_entry; function != 0) {
                        percounter_preload_calendar_entry(function);
                        next_instr_prefetched = true;
                    }
#endif
                    next_args_prefetched = percounter_prefetch_calendar_arguments(*next_dispatch);
                }
                if constexpr (TaskProfileCompilation<>::enabled) {
                    handoff->prefetch_end = percounter_l2_clock();
                    handoff->prefetch_begin = prefetch_begin;
                }
            }
        }
#endif
#if !defined(__DAV_CUBE__)
        bool acquire_at_launch = pending_mix_release;
        pending_mix_release = false;
#else
        bool acquire_at_launch = PlainCalls && pending_mix_release;
        pending_mix_release = false;
#endif
        if (deferred_entry_mix_wait) {
            deferred_entry_mix_wait = false;
            if (!special_dispatch && (flags & CALENDAR_EXEC_SEPARATE_INPUT) == 0 && join == nullptr &&
                wait_count == 0) {
                acquire_at_launch = true;
            } else {
                percounter_wait_calendar_barrier(CalendarBarrierKind::Mix);
                percounter_memory_barrier();
                if (!has_row_input_wait) inputs_ordered = true;
            }
        }
        const auto wait_mix_inputs = [&]() __aicore__ {
            const uint64_t begin = percounter_l2_clock();
            percounter_wait_calendar_barrier(CalendarBarrierKind::Mix);
            percounter_confirm_l2_wait(cfg, begin, PercounterWaitSource::WaitCalendarBarrier);
        };
        if ((flags & CALENDAR_EXEC_BARRIER_RECEIVE) != 0 && cfg.barrier_count != 0 && !task_timing) {
            const uint64_t begin = percounter_l2_clock();
            const bool signaled = signaled_entry != CalendarBarrierKind::None;
            if (signaled) {
                percounter_wait_calendar_barrier(signaled_entry);
                signaled_entry = CalendarBarrierKind::None;
            } else if (!percounter_advance_calendar_barrier(
                           cfg, calendar_decode_barrier(dispatch_and_barriers & CALENDAR_BARRIER_TAG_MASK, cube, true),
                           extra->task_id, blocks
                       )) {
                return false;
            }
            percounter_confirm_l2_wait(
                cfg, begin,
                signaled ? PercounterWaitSource::WaitCalendarBarrier : PercounterWaitSource::AdvanceCalendarBarrier
            );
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
                        wait_mix_inputs();
                        percounter_memory_barrier();
                        acquire_at_launch = false;
                    }
#endif
                    const auto *defer_waits =
                        percounter_calendar_table<CalendarWait>(image, bytes, extra->barrier_defer_wait_offset, count);
                    if (defer_waits == nullptr) {
                        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, extra->task_id);
                        return false;
                    }
                    const uint64_t begin = percounter_l2_clock();
                    for (uint32_t i = 0; i < count; ++i)
                        if (!percounter_calendar_wait_wave_defer(cfg, defer_waits + i, pending_wave_defer))
                            return false;
                    if (pending_wave_defer) {
                        inputs_ordered = false;
                        percounter_confirm_l2_wait(cfg, begin, PercounterWaitSource::DeferredCompletion);
                    }
                }
            }
        }
        if ((flags & CALENDAR_EXEC_INPUT_FOLLOWER) != 0) {
            if (wait_count != 0) {
                percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, percounter_order_task_id(entry));
                return false;
            }
            const uint32_t sequence = sequence_base + mix_delta;
            const bool ready = (flags & CALENDAR_EXEC_FANIN) != 0 ?
                                   percounter_calendar_wait_cluster_input<true>(cfg, waits[0], sequence, entry) :
                                   percounter_calendar_wait_cluster_input(cfg, waits[0], sequence, entry);
            if (!ready) return false;
        } else if ((flags & CALENDAR_EXEC_FANIN) != 0) {
            const auto retry_cycles = percounter_calendar_retry_cycles(cfg, blocks, wait_count != 0);
            const uint64_t wait_begin = percounter_l2_clock();
            if (!percounter_calendar_wait_fanin<CheckDefer>(cfg, waits, mix_delta, wait_count, entry, retry_cycles))
                return false;
            percounter_confirm_l2_wait(cfg, wait_begin, PercounterWaitSource::DirectCounter);
            percounter_record_task_event(
                cfg, PercounterTaskEventKind::InputsReady, entry, percounter_detail_event_clock(cfg)
            );
        } else if (join != nullptr || wait_count != 0) {
            if (!percounter_calendar_enter(
                    cfg, join, waits, wait_count, sequence_base, leader_flags, blocks, sync, entry, flags,
                    pending_wave_defer, inputs_ordered, handoff
                ))
                return false;
        } else if (pending_wave_defer) {
            percounter_record_task_event(
                cfg, PercounterTaskEventKind::InputsReady, entry, percounter_detail_event_clock(cfg)
            );
        }
        if ((flags & CALENDAR_EXEC_INPUT_OWNER) != 0) {
            const uint32_t sequence = sequence_base + range.phase_row_offset + i + 1;
            percounter_ssbuf_store_release(&cfg.ssbuf->mix.release[cfg.cluster_lane], sequence);
            inputs_ordered = true;
        }
        if (row_event != nullptr && !acquire_at_launch) row_event->detail = get_sys_cnt_aicore();
        const bool capture = !control_row && args_dump;
        bool skip_kernel = control_row;
        if (__builtin_expect(has_predicate || capture, false)) {
            if (has_predicate) {
                const uint64_t address = percounter_gm_read_immutable_word(&extra->predicate_address);
                const auto verdict =
                    scheduler_evaluate_task_predicate(reinterpret_cast<__gm__ SchedulerDispatchPredicate *>(address));
                if (verdict == SchedulerPredicateResult::MALFORMED) {
                    percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, extra->task_id);
                    return false;
                }
                skip_kernel = verdict == SchedulerPredicateResult::FAIL;
            }
            if (capture && !calendar_args_dump_boundary(cfg, extra->task_id, ArgsDumpStage::BEFORE_DISPATCH)) {
                percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, extra->task_id);
                return false;
            }
            inputs_ordered = false;
            if (has_predicate && !skip_kernel) {
                const uint64_t begin = percounter_l2_clock();
                if (!percounter_load_calendar_binding<RecordDiagnostics>(
                        cfg, binding, *row, bound, CalendarBindingPart::SelectedCall, profile_tasks,
                        instruction_prefetched, arguments_prefetched
                    ))
                    return false;
                if constexpr (TaskProfileCompilation<>::enabled)
                    percounter_record_task_event(
                        cfg, PercounterTaskEventKind::HandoffLoadBinding, entry, begin, percounter_l2_clock()
                    );
            }
        }
        bool credited = false;
        const auto completion_barrier = [&]() __aicore__ {
            return calendar_decode_barrier(
                (dispatch_and_barriers >> CALENDAR_BARRIER_EXIT_SHIFT) & CALENDAR_BARRIER_TAG_MASK, cube, false
            );
        };
        const auto record_signal = [&](CalendarBarrierKind kind, unsigned site) __aicore__ {
            if (kind == (cube ? CalendarBarrierKind::VectorToMix : CalendarBarrierKind::CubeToMix)) return;
            const uint64_t begin = percounter_l2_clock();
            percounter_signal_calendar_barrier(kind);
            if constexpr (TaskProfileCompilation<>::enabled) {
                handoff->signal_end[site] = percounter_l2_clock();
                handoff->signal_begin[site] = (begin << 1) | (cube && kind == CalendarBarrierKind::Mix);
            }
        };
        bool completion_signaled = false;
        uint64_t completion_event = 0;
        PercounterKernelTimes times;
        const auto publish_completion = [&](bool at_kernel_return) __aicore__ {
            ProfileScope profile_scope(cfg.scalar, ProfilePhase::Complete, entry);
            percounter_calendar_add(done_add_cmd);
            const uint64_t issued = percounter_task_event_clock(cfg);
            if (sink) percounter_calendar_add(extra->shell_add_cmd);
            if (TaskProfileCompilation<>::enabled && !skip_kernel) {
                completion_event = (issued << 2) | (uint64_t{at_kernel_return} << 1) | uint64_t{done_add_cmd != 0};
            } else {
                if constexpr (TaskProfileCompilation<>::enabled) {
                    if (cfg.active_wait->detail != 0) {
                        if (auto *record = percounter_record_task_event(
                                cfg, PercounterTaskEventKind::SkippedRowWait, entry, cfg.active_wait->begin,
                                cfg.active_wait->ready
                            ))
                            record->wait_detail = cfg.active_wait->detail;
                    }
                }
                percounter_record_task_event(
                    cfg, PercounterTaskEventKind::CompletionIssue, entry, issued, done_add_cmd != 0
                );
            }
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
            bool async_touched = false;
            // The plain calendar uses the worker's final output fence as the end of its work window.
            const bool record_window_end = !PlainCalls || (is_last_range && !has_successor);
            const auto &call = bound.call;
            const uint64_t receive_time = task_profile_compiled || profile_tasks ? get_sys_cnt_aicore() : 0;
            // A MIX leader can order its inputs before publishing release.
            if (!inputs_ordered && !acquire_at_launch) percounter_memory_barrier();
            __gm__ ChipSwimlaneAicoreTaskRecord *record = nullptr;
            if (RecordDiagnostics && cfg.profile != nullptr) {
                record = chip_swimlane_aicore_wait_task_record(cfg.profile_head, cfg.profile);
                if (record == nullptr) {
                    percounter_fail(cfg, SchedulerGraphResult::TIMEOUT);
                    return false;
                }
            }

            if (acquire_at_launch) {
                wait_mix_inputs();
                if (row_event != nullptr) row_event->detail = get_sys_cnt_aicore();
                percounter_memory_barrier();
            }
            if (measurement != nullptr) pmu_aicore_begin();
            const bool first_kernel = cfg.work_window.start_cycle == 0;
            auto *slot = call.timing_slot;
            const uint64_t start_time =
                profile_tasks || slot != nullptr || first_kernel || sample != nullptr ? get_sys_cnt_aicore() : 0;
            if (first_kernel) cfg.work_window.start_cycle = start_time;
            if constexpr (profile_compiled) {
                if (cfg.scalar != nullptr) ++cfg.scalar->depth;
            }
#if defined(__CCE_AICORE__)
            init_native_incore_state();
#else
            init_incore_state(cfg.cluster_lane != 0);
#endif
            call.kernel(call.arguments);
            const uint64_t kernel_end = profile_tasks || slot != nullptr ? get_sys_cnt_aicore() : 0;
            if (measurement != nullptr) pmu_aicore_end();
            if constexpr (profile_compiled) {
                if (cfg.scalar != nullptr) --cfg.scalar->depth;
            }
            // Finish writing kernel outputs before any completion can be published.
            {
                ProfileScope fence_scope(cfg.scalar, ProfilePhase::OutputFence, entry);
                OUT_OF_ORDER_STORE_BARRIER();
            }
            const uint64_t end_time = record_window_end || sample != nullptr || slot != nullptr ||
                                              (profile_tasks && !TaskProfileCompilation<>::enabled) ?
                                          get_sys_cnt_aicore() :
                                          0;
            if (record_window_end) cfg.work_window.end_cycle = end_time;
            if constexpr (CheckDefer)
                async_touched = may_defer && percounter_ssbuf_load_field(&cfg.lane_context->async_touched) != 0;
            if (!async_touched && !capture && measurement == nullptr) {
                if (has_barrier) {
#if !defined(__DAV_CUBE__)
                    if (completion_barrier() == CalendarBarrierKind::Mix) {
                        if constexpr (TaskProfileCompilation<>::enabled) record_signal(CalendarBarrierKind::Mix, 0);
                        else percounter_signal_calendar_barrier(CalendarBarrierKind::Mix);
                        completion_signaled = true;
                    }
#endif
                } else if (exit_mix_on_last_row && !has_successor && done_add_cmd == 0 && !sink) {
                    if constexpr (TaskProfileCompilation<>::enabled) record_signal(CalendarBarrierKind::Mix, 0);
                    else percounter_signal_calendar_barrier(CalendarBarrierKind::Mix);
                    pending_exit_mix_barrier = true;
                }
            }
            if (!async_touched && !capture && measurement == nullptr && !sink) {
                publish_completion(true);
                credited = true;
            }
            if (slot != nullptr && kernel_end > start_time) {
                if (start_time < slot->dispatch_cycle) slot->dispatch_cycle = start_time;
                if (kernel_end > slot->finish_cycle) slot->finish_cycle = kernel_end;
            }
            if (sample != nullptr) {
                sample->start = start_time;
                sample->end = end_time;
            }
            if (measurement != nullptr) {
                pmu_aicore_read_counters(cfg.pmu_reg_base, measurement->counters, &measurement->total_cycles);
                measurement->publication = CalendarPmuPublication::Executed;
            }
            if constexpr (TaskProfileCompilation<>::enabled) {
                times = {receive_time, start_time, kernel_end};
            } else if (RecordDiagnostics && profile_tasks) {
                cfg.pending_task.kernel_end = kernel_end;
                cfg.pending_task.entry = entry;
                cfg.pending_task.finish = end_time;
                cfg.pending_task.dispatch = receive_time;
                cfg.pending_task.start = start_time;
                const TaskId token = extra->shell_task_id < 0 ?
                                         TaskId::make_global(static_cast<int32_t>(extra->task_id)) :
                                         TaskId::make_sub_task(extra->shell_task_id, extra->local_task_id);
                TaskId::assign(cfg.pending_task.task_token, token);
                cfg.pending_stream_record = record;
                cfg.pending_task_valid = true;
            }
            if constexpr (CheckDefer) {
                if (__builtin_expect(async_touched, false)) {
                    if (!percounter_calendar_seal(cfg, extra, sink, sample, entry, barrier_only, &deferred))
                        return false;
                    percounter_ssbuf_store_field(&cfg.lane_context->async_touched, uint32_t{0});
                }
            }
        }
        if (measurement != nullptr) {
            dcci(measurement, SINGLE_CACHE_LINE, CACHELINE_OUT);
            percounter_memory_barrier();
        }
        if (capture && !calendar_args_dump_boundary(cfg, extra->task_id, ArgsDumpStage::AFTER_COMPLETION)) {
            percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, extra->task_id);
            return false;
        }
        if (!credited && !deferred) publish_completion(false);
#if defined(__CPU_SIM)
        if (barrier_only || has_barrier)
            percounter_gm_fetch_add(cfg.counters[extra->task_id].calendar_barrier_sim_arrived, uint64_t{1});
#endif
        if (deferred && cfg.barrier_count != 0) percounter_memory_barrier();
        if (has_barrier) {
            const auto kind = completion_barrier();
            if (kind == CalendarBarrierKind::None) {
                percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, extra->task_id);
                return false;
            }
#if defined(__CPU_SIM)
            const uint32_t expected = kind == CalendarBarrierKind::Mix ? blocks * PLATFORM_CORES_PER_BLOCKDIM : blocks;
            if (!percounter_calendar_wait(cfg, [&]() __aicore__ {
                    return percounter_gm_read(cfg.counters[extra->task_id].calendar_barrier_sim_arrived) == expected;
                }))
                return false;
#endif
            if (!completion_signaled) {
                if constexpr (TaskProfileCompilation<>::enabled) record_signal(kind, 0);
                else percounter_signal_calendar_barrier(kind);
            }
            // Keep the handoff to any other core type on the critical path.
            const bool can_prepare = kind == CalendarBarrierKind::Cube || kind == CalendarBarrierKind::Vector ||
                                     kind == CalendarBarrierKind::Mix;
            if (can_prepare && has_successor && !args_dump) {
                const auto *next = row + 1;
                const uint16_t next_flags = next->flags;
                if (PlainCalls || (next_flags & (CALENDAR_EXEC_CONTROL | CALENDAR_EXEC_PREDICATE)) == 0) {
                    bound.flags = next_flags;
                    bound.mix_delta = next->mix_delta;
                    const uint64_t begin = percounter_l2_clock();
                    call_prepared = percounter_load_calendar_binding<RecordDiagnostics>(
                        cfg, binding, *next, bound, CalendarBindingPart::RowAndCall, profile_tasks,
                        successor_prefetched, successor_arguments_prefetched
                    );
                    if constexpr (TaskProfileCompilation<>::enabled) {
                        handoff->binding_end = percounter_l2_clock();
                        handoff->binding_begin = begin;
                        handoff->next_entry = bound.entry;
                    }
                }
            }
#if !defined(__DAV_CUBE__)
            const bool ordinary_range =
                PlainCalls || (RecordDiagnostics && !CheckDefer && !args_dump && !task_timing && sample == nullptr &&
                               measurement == nullptr && (range.flags & CALENDAR_RANGE_PLAIN_CALLS) != 0);
            pending_mix_release = kind == CalendarBarrierKind::Mix && call_prepared &&
                                  (ordinary_range || (flags & CALENDAR_EXEC_BARRIER_RECEIVE) != 0) &&
                                  bound.mix_delta == 0 && bound.wait_count == 0 &&
                                  (bound.flags & CALENDAR_EXEC_SEPARATE_INPUT) == 0;
#else
            if constexpr (PlainCalls) {
                pending_mix_release = kind == CalendarBarrierKind::Mix && call_prepared &&
                                      (dispatch_and_barriers & CALENDAR_CUBE_LATE_RELEASE) != 0;
            }
#endif
            if (!pending_mix_release) {
                const uint64_t begin = percounter_l2_clock();
                percounter_wait_calendar_barrier(kind);
                if constexpr (TaskProfileCompilation<>::enabled) {
                    handoff->wait_end = percounter_l2_clock();
                    handoff->wait_begin = begin;
                }
            }
        }
#if !defined(__CPU_SIM)
        if (cfg.barrier_count != 0 && !task_timing && !args_dump && has_successor &&
            ((call_prepared ? bound.flags : (rows + i + 1)->flags) & CALENDAR_EXEC_BARRIER_RECEIVE) != 0) {
            const uint32_t tagged = call_prepared ? bound.dispatch_and_barriers : (rows + i + 1)->dispatch_and_barriers;
            signaled_entry = calendar_decode_barrier(tagged & CALENDAR_BARRIER_TAG_MASK, cube, true);
            if (signaled_entry == CalendarBarrierKind::None) {
                percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, extra->task_id);
                return false;
            }
            if constexpr (TaskProfileCompilation<>::enabled) record_signal(signaled_entry, 1);
            else percounter_signal_calendar_barrier(signaled_entry);
        }
#endif
        percounter_record_task_event(
            cfg, PercounterTaskEventKind::LocalRetired, entry, percounter_detail_event_clock(cfg)
        );
        if constexpr (TaskProfileCompilation<>::enabled) {
            if (!skip_kernel) {
                const bool trace_staging = handoff == &overflow_handoff && *cfg.profile_task_count < cfg.task_capacity;
                const uint64_t begin = trace_staging ? percounter_l2_clock() : 0;
                percounter_append_l2_row(
                    cfg, staged_row, times, entry, extra, completion_event, range_index, row_begin
                );
                if (trace_staging)
                    percounter_record_task_event(
                        cfg, PercounterTaskEventKind::HandoffSpillRow, entry, begin, percounter_l2_clock()
                    );
            }
            // Skipped rows do not own a staged kernel record. Long streams spill at row retirement.
            if (skip_kernel || handoff == &overflow_handoff) percounter_flush_l2_handoff(cfg, *handoff, entry);
        } else if constexpr (RecordDiagnostics) {
            percounter_commit_task_timing(cfg);
        }
    }

    {
        ProfileScope scope(cfg.scalar, ProfilePhase::RangeExit);
        const uint32_t count = range.exit_wait_count;
        const uint64_t begin = count != 0 ? percounter_l2_clock() : 0;
        if (!percounter_calendar_wait_range(cfg, image, bytes, range.exit_wait_offset, count)) return false;
        const uint64_t end = begin != 0 ? percounter_l2_clock() : 0;
        percounter_calendar_add(range.tail_add_cmd);
        if constexpr (TaskProfileCompilation<>::enabled) {
            if (end - begin >= PLATFORM_PROF_SYS_CNT_FREQ / 1000000) {
                const uint64_t key = (uint64_t{range.graph_shell_id} << 32) | range_index;
                percounter_record_task_event(cfg, PercounterTaskEventKind::RangeExitWait, key, begin, end);
            }
        }
        if (exit_mix_barrier && !pending_exit_mix_barrier) {
            percounter_signal_calendar_barrier(CalendarBarrierKind::Mix);
            pending_exit_mix_barrier = true;
        }
    }
    return true;
}

template <bool CheckDefer, bool RecordDiagnostics, bool PlainCalls = false>
inline __aicore__ bool percounter_calendar_execute_range(
    const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, const __gm__ CalendarRange &range,
    uint32_t sample_offset, uint32_t range_index
) {
    bool pending = false;
    bool next_instr = false;
    bool next_args = false;
    if (!percounter_calendar_execute_range_pipelined<CheckDefer, RecordDiagnostics, PlainCalls>(
            cfg, image, bytes, range, sample_offset, range_index, pending, true, nullptr, next_instr, next_args
        ))
        return false;
    if (pending) {
        percounter_wait_calendar_barrier(CalendarBarrierKind::Mix);
        percounter_memory_barrier();
    }
    return true;
}

// A diagnostic range can sample, dump arguments, and publish timing records. Keep its full row loop
// out of the instruction stream used by ordinary calendar execution.
template <bool CheckDefer>
static __attribute__((noinline)) __aicore__ bool percounter_calendar_execute_diagnostic_range(
    const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, const __gm__ CalendarRange &range,
    const __gm__ uint32_t *sample_indices, uint32_t range_index, bool &pending_exit_mix_barrier, bool is_last_range,
    const __gm__ CalendarRange *next_range, bool &next_instr_prefetched, bool &next_args_prefetched
) {
    const uint32_t samples = sample_indices == nullptr ? 0 : sample_indices[range_index];
    return percounter_calendar_execute_range_pipelined<CheckDefer, true>(
        cfg, image, bytes, range, samples, range_index, pending_exit_mix_barrier, is_last_range, next_range,
        next_instr_prefetched, next_args_prefetched
    );
}

inline __aicore__ void percounter_calendar_loop(const LaneConfig &cfg, uint64_t offset, uint64_t image_bytes) {
    if (cfg.aiv_per_cluster != 2 || offset < sizeof(PercounterControl) || offset % alignof(CalendarRangeHeader) != 0 ||
        offset > image_bytes || image_bytes - offset < sizeof(CalendarRangeHeader)) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return;
    }
    const auto *calendar = scheduler_state_at<CalendarRangeHeader>(cfg.control, offset);
    const auto *image = reinterpret_cast<const __gm__ uint8_t *>(calendar);
    const uint64_t bytes = image_bytes - offset;
    const uint32_t workers = calendar->worker_count;
    const uint32_t range_count = calendar->range_count;
    const auto *indices =
        percounter_calendar_table<uint32_t>(image, bytes, calendar->worker_index_offset, uint64_t{workers} + 1);
    const auto *ranges = percounter_calendar_table<CalendarRange>(image, bytes, calendar->range_offset, range_count);
    if (calendar->range_offset == 0) {
        const uint64_t index_address = cfg.control->calendar_indices_address;
        const uint64_t range_address = cfg.control->calendar_ranges_address;
        const uint64_t tag_address = cfg.control->calendar_epoch_address;
        if (calendar->worker_index_offset != 0 || index_address == 0 || range_address == 0 || tag_address == 0 ||
            index_address % alignof(uint32_t) != 0 || range_address % alignof(CalendarRange) != 0 ||
            tag_address % alignof(uint64_t) != 0 ||
            *reinterpret_cast<const __gm__ volatile uint64_t *>(tag_address) != cfg.control->async_run_epoch) {
            percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
            return;
        }
        indices = reinterpret_cast<const __gm__ uint32_t *>(index_address);
        ranges = reinterpret_cast<const __gm__ CalendarRange *>(range_address);
    }
    const uint32_t sample_offset = calendar->sample_index_offset;
    const auto *sample_indices =
        sample_offset == 0 ? nullptr : percounter_calendar_table<uint32_t>(image, bytes, sample_offset, range_count);
    if (workers != cfg.cluster_count * PLATFORM_CORES_PER_BLOCKDIM || indices == nullptr || ranges == nullptr ||
        (sample_offset != 0 && sample_indices == nullptr)) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return;
    }

    const uint32_t lane = static_cast<uint32_t>(cfg.cluster_lane);
    const uint32_t cluster = static_cast<uint32_t>(cfg.cluster_index);
    const uint32_t worker = lane == 0 ? cluster : cfg.cluster_count + cluster * cfg.aiv_per_cluster + lane - 1;
    const __gm__ volatile uint32_t *index_words = indices;
    const uint32_t begin = index_words[worker];
    const uint32_t end = index_words[worker + 1];
    if (begin > end || end > range_count) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return;
    }
    // L2 records its row timings in the plain executor. Other diagnostics need the general row loop.
    const bool has_diagnostics = sample_indices != nullptr || cfg.pmu_reg_base != 0 ||
                                 cfg.task_timing_slots != nullptr || cfg.profile != nullptr ||
                                 (!TaskProfileCompilation<>::enabled && cfg.profile_buffer != nullptr) ||
                                 cfg.args_dump_enabled;
    const auto execute = [&](auto check_defer) __aicore__ {
        constexpr bool check_async = decltype(check_defer)::value;
        uint32_t last_work_range = end;
        for (uint32_t j = end; j > begin; --j) {
            if (ranges[j - 1].row_count != 0) {
                last_work_range = j - 1;
                break;
            }
        }
        bool pending_exit_mix_barrier = false;
        bool next_instr_prefetched = false;
        bool next_args_prefetched = false;
        for (uint32_t i = begin; i < end; ++i) {
            const auto &range = ranges[i];
            const bool is_last_range = (i == last_work_range);
            const __gm__ CalendarRange *next_range = (i + 1 < end) ? &ranges[i + 1] : nullptr;
            if constexpr (!profile_compiled) {
                if (!has_diagnostics && range.pmu_offset == 0) {
                    if constexpr (!check_async) {
                        if ((range.flags & CALENDAR_RANGE_PLAIN_CALLS) != 0) {
                            if (!percounter_calendar_execute_range_pipelined<false, false, true>(
                                    cfg, image, bytes, range, 0, i, pending_exit_mix_barrier, is_last_range, next_range,
                                    next_instr_prefetched, next_args_prefetched
                                ))
                                return false;
                            continue;
                        }
                    }
                    if constexpr (!task_profile_compiled) {
                        if (!percounter_calendar_execute_range_pipelined<check_async, false>(
                                cfg, image, bytes, range, 0, i, pending_exit_mix_barrier, is_last_range, next_range,
                                next_instr_prefetched, next_args_prefetched
                            ))
                            return false;
                        continue;
                    }
                }
            }
            if (!percounter_calendar_execute_diagnostic_range<check_async>(
                    cfg, image, bytes, range, sample_indices, i, pending_exit_mix_barrier, is_last_range, next_range,
                    next_instr_prefetched, next_args_prefetched
                ))
                return false;
        }
        if (pending_exit_mix_barrier) {
            percounter_wait_calendar_barrier(CalendarBarrierKind::Mix);
            percounter_memory_barrier();
        }
        return true;
    };
    if (calendar->has_deferred_tasks != 0) {
        if (!execute(std::true_type{})) return;
    } else {
        percounter_ssbuf_store_field(&cfg.lane_context->global.async_present, uint32_t{0});
        if (!execute(std::false_type{})) return;
    }
    if (sample_indices == nullptr && cfg.pmu_reg_base == 0) return;
    // Diagnostic writes must reach GM before retirement, off the phase gates.
    for (uint32_t i = begin; i < end; ++i) {
        const uint32_t sample_span = sample_indices == nullptr ? 0 : sample_indices[i];
        if (sample_span != 0) {
            auto *samples =
                reinterpret_cast<__gm__ CalendarTiming *>(const_cast<__gm__ uint8_t *>(image) + sample_span);
            for (uint32_t j = 0; j < ranges[i].row_count; ++j)
                dcci(samples + j, SINGLE_CACHE_LINE, CACHELINE_OUT);
        }
        const uint32_t pmu_span = ranges[i].pmu_offset;
        if (pmu_span != 0) {
            auto *cells = reinterpret_cast<__gm__ CalendarPmuCell *>(const_cast<__gm__ uint8_t *>(image) + pmu_span);
            for (uint32_t j = 0; j < ranges[i].row_count; ++j)
                dcci(cells + j, SINGLE_CACHE_LINE, CACHELINE_OUT);
        }
    }
    dsb((mem_dsb_t)0);
}
