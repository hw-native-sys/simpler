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
    const uint32_t word = percounter_soc_sram_read(*counter);
    const uint32_t observed = word & CALENDAR_COUNT_MASK;
    const uint32_t required = static_cast<uint32_t>(target) & CALENDAR_COUNT_MASK;
    if (observed >= required) return CompletionPollState::READY;
    const bool needs_service = (word & (uint32_t{1} << bit_index)) != 0;
    if (remaining != nullptr) *remaining = needs_service ? 0 : required - observed;
    if (__builtin_expect(needs_service, false) && !percounter_calendar_service_defer(cfg, task, cursor))
        return CompletionPollState::FAILED;
    return CompletionPollState::PENDING;
}

inline __aicore__ bool percounter_calendar_wait_list(
    const LaneConfig &cfg, const __gm__ CalendarWait *waits, uint32_t count, uint64_t entry = 0,
    uint64_t range_key = UINT64_MAX, uint32_t retry_cycles = 0
) {
    ProfileScope profile_scope(cfg.scalar, ProfilePhase::Fanin, entry);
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
            uint64_t cursor = 0;
            bool failed = false;
            uint32_t retry_delay = 0;
            if (!percounter_calendar_wait(
                    cfg,
                    [&]() __aicore__ {
                        uint32_t remaining = 0;
                        const auto state =
                            percounter_calendar_poll_completion(cfg, command, target, &cursor, &remaining);
                        failed = state == CompletionPollState::FAILED;
                        retry_delay = retry_cycles * percounter_calendar_retry_scale(remaining);
                        return state != CompletionPollState::PENDING;
                    },
                    retry_delay
                ) ||
                failed)
                return false;
        } else {
            percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, -1, command);
            return false;
        }
    }
    return true;
}

inline __aicore__ CompletionPollState percounter_calendar_poll_fused_fanin(
    const LaneConfig &cfg, uint64_t address, uint32_t target, uint32_t task, uint32_t bit, uint64_t *cursor,
    uint32_t *remaining = nullptr
) {
    auto *counter = reinterpret_cast<__gm__ volatile uint32_t *>(address);
    const uint32_t word = percounter_soc_sram_read(*counter);
    const uint32_t observed = word & CALENDAR_COUNT_MASK;
    if (observed >= target) return CompletionPollState::READY;
    const bool has_defer = (word & bit) != 0;
    if (remaining != nullptr) *remaining = has_defer ? 0 : target - observed;
    if (__builtin_expect(has_defer, false) && !percounter_calendar_service_defer(cfg, task, cursor))
        return CompletionPollState::FAILED;
    return CompletionPollState::PENDING;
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
    const uint32_t bit = uint32_t{1} << bit_index;

    uint64_t cursor = 0;
    bool failed = false;
    uint32_t retry_delay = 0;
    const bool finished = percounter_calendar_wait(
        cfg,
        [&]() __aicore__ {
            uint32_t remaining = 0;
            const auto state =
                percounter_calendar_poll_fused_fanin(cfg, address, target, task, bit, &cursor, &remaining);
            retry_delay = remaining > 2 ? retry_cycles : 0;
            failed = state == CompletionPollState::FAILED;
            return state != CompletionPollState::PENDING;
        },
        retry_delay
    );
    return finished && !failed;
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

// The observation clock supplies the counted wait's retry deadline, including at L0.
inline __aicore__ uint32_t percounter_read_dmb_sample(uint64_t &cycles) {
#if defined(__CCE_AICORE__)
    uint64_t token;
    asm volatile("MOV %0, DATA_MAIN_BASE\nMOV %1, SYS_CNT" : "=&l"(token), "=&l"(cycles) : : "memory");
    return static_cast<uint32_t>(token);
#else
    const auto token = static_cast<uint32_t>(read_reg(RegId::DATA_MAIN_BASE));
    cycles = get_sys_cnt_aicore();
    return token;
#endif
}

inline __aicore__ void percounter_record_dmb_sample(
    const LaneConfig &cfg, uint64_t entry, uint64_t cycles, uint64_t previous, uint32_t token, uint32_t sequence
) {
    if constexpr (task_profile_compiled) {
        const auto kind =
            previous == 0 ? PercounterTaskEventKind::PeerDmbMovAtEntry : PercounterTaskEventKind::PeerDmbMovChanged;
        if (auto *sample = percounter_record_task_event(cfg, kind, entry, cycles, (uint64_t{token} << 32) | sequence)) {
            const auto delta = cycles - previous;
            sample->previous_poll_delta =
                previous != 0 && delta < UINT32_MAX ? static_cast<uint32_t>(delta) : UINT32_MAX;
        }
    }
}

// A return hint prompts a check of the original DONE and defer states.
inline constexpr uint64_t CALENDAR_COMPLETION_RECHECK_CYCLES = 300;

struct CalendarNoLocalWait {
    __aicore__ bool operator()() const { return true; }
};

template <
    uint32_t Inputs, bool ReadDmb, bool Spmd = false, bool CountFirst = false, typename WaitLocal = CalendarNoLocalWait>
inline __aicore__ bool percounter_wait_paced_inputs(
    const LaneConfig &cfg, const __gm__ CalendarWait *waits, uint32_t token_base, uint64_t entry,
    WaitLocal wait_local = {}
) {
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
    if (!wait_local()) return false;

    const uint64_t begin = percounter_task_event_clock(cfg);
    uint64_t cursor = 0;
    if constexpr (CountFirst) {
        static_assert(Inputs == 1 && ReadDmb && Spmd);
        const auto state = percounter_calendar_poll_completion(cfg, commands[0], targets[0], &cursor);
        if (state == CompletionPollState::READY) {
            percounter_record_task_event(
                cfg, PercounterTaskEventKind::PeerInitialCountProof, entry, percounter_task_event_clock(cfg), 1
            );
            percounter_record_task_event(cfg, PercounterTaskEventKind::PeerWaitBegin, entry, begin, 1);
            return true;
        }
        if (state == CompletionPollState::FAILED) return false;
        // The first DMB sample below also reprobes DONE, including a hint that raced the read above.
    }
    uint64_t mov_cycles = 0;
    uint64_t last_check = 0;
    uint64_t seen = UINT64_MAX;
    uint32_t ready_inputs = 0;
    bool failed = false;
    const bool ready = percounter_calendar_wait(cfg, [&]() __aicore__ {
        const uint64_t previous_poll = mov_cycles;
        uint32_t token = 0;
        bool changed = false;
        const bool initial = last_check == 0;
        if constexpr (ReadDmb) {
            token = percounter_read_dmb_sample(mov_cycles);
            changed = token != seen && (Spmd || token - token_base < Inputs);
            seen = token;
        } else {
            mov_cycles = get_sys_cnt_aicore();
        }
        const uint64_t elapsed = mov_cycles - last_check;
        constexpr uint64_t retry_interval = ReadDmb ? CALENDAR_COMPLETION_RECHECK_CYCLES : 160;
        if (!initial && !changed && elapsed < retry_interval) return false;

        while (ready_inputs < Inputs) {
            const auto state =
                percounter_calendar_poll_completion(cfg, commands[ready_inputs], targets[ready_inputs], &cursor);
            if (state == CompletionPollState::FAILED) {
                failed = true;
                return true;
            }
            if (state == CompletionPollState::PENDING) break;
            ++ready_inputs;
            cursor = 0;
        }
        const bool satisfied = ready_inputs == Inputs;
        if constexpr (!task_profile_compiled) {
            if (satisfied) return true;
        }
        last_check = get_sys_cnt_aicore();
        if constexpr (task_profile_compiled && ReadDmb) {
            if (cfg.task_events != nullptr) {
                if (initial || changed) {
                    percounter_record_dmb_sample(
                        cfg, entry, mov_cycles, previous_poll, token, Spmd ? token ^ token_base : 0
                    );
                    const auto kind =
                        initial ? PercounterTaskEventKind::PeerInitialProof : PercounterTaskEventKind::PeerObserved;
                    auto *observation = percounter_record_task_event(
                        cfg, kind, entry, last_check, (uint64_t{token} << 32) | ready_inputs
                    );
                    if (observation != nullptr && !satisfied) {
                        // Publish the unsatisfied observation while the receiver is still waiting.
                        dcci(observation, SINGLE_CACHE_LINE, CACHELINE_OUT);
                        percounter_memory_barrier();
                    }
                } else if (satisfied) {
                    const uint64_t interval = elapsed > UINT32_MAX ? UINT32_MAX : elapsed;
                    percounter_record_task_event(
                        cfg, PercounterTaskEventKind::PeerPeriodicReady, entry, last_check,
                        (interval << 32) | ready_inputs
                    );
                }
            }
        }
        return satisfied;
    });
    if constexpr (ReadDmb)
        percounter_record_task_event(cfg, PercounterTaskEventKind::PeerWaitBegin, entry, begin, Inputs);
    return ready && !failed;
}

template <bool CountFirst = false, typename WaitLocal = CalendarNoLocalWait>
inline __aicore__ bool percounter_wait_spmd_input(
    const LaneConfig &cfg, const __gm__ CalendarWait *waits, uint32_t count, uint64_t entry, uint32_t worker,
    WaitLocal wait_local = {}
) {
    if (count != 1 || cfg.peer_endpoints == nullptr ||
        cfg.peer_endpoints[worker].input_count != CALENDAR_PEER_SPMD_ENDPOINT) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, percounter_order_task_id(entry));
        return false;
    }
    return percounter_wait_paced_inputs<1, true, true, CountFirst>(
        cfg, waits, cfg.peer_endpoints[worker].token_base, entry, wait_local
    );
}

template <bool PeerNotifications>
inline __aicore__ bool percounter_calendar_enter(
    const LaneConfig &cfg, const __gm__ CalendarLocalJoin *join, const __gm__ CalendarWait *waits, uint32_t wait_count,
    uint32_t sequence_base, uint32_t leader_flags, uint32_t blocks, bool sync, uint64_t entry, uint16_t flags,
    uint32_t worker, bool pending_wave_defer, bool &inputs_ordered
) {
    // Keep the first probes immediate. Longer groups use a staggered
    // retry interval so idle lanes do not flood one completion word.
    const uint32_t retry_cycles = wait_count == 1 && !sync ? percounter_calendar_retry_cycles(cfg, blocks, true) : 0;
    const auto record_inputs_ready = [&]() __aicore__ {
        percounter_record_task_event(
            cfg, PercounterTaskEventKind::InputsReady, entry, percounter_task_event_clock(cfg)
        );
    };
    const auto enter = [&]() __aicore__ {
        if (wait_count == 0) {
            if (pending_wave_defer || (leader_flags & CALENDAR_JOIN_RELEASE_ONLY) == 0) record_inputs_ready();
            return true;
        }
        if (PeerNotifications && (flags & CALENDAR_EXEC_SPMD_WAIT) != 0) {
            if (!percounter_wait_spmd_input(cfg, waits, wait_count, entry, worker)) return false;
        } else if ((flags & CALENDAR_EXEC_PACED_WAIT) != 0) {
            if (wait_count != 1 && wait_count != 2) {
                percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, percounter_order_task_id(entry));
                return false;
            }
            const bool ready = wait_count == 1 ? percounter_wait_paced_inputs<1, false>(cfg, waits, 0, entry) :
                                                 percounter_wait_paced_inputs<2, false>(cfg, waits, 0, entry);
            if (!ready) return false;
        } else if (!percounter_calendar_wait_list(cfg, waits, wait_count, entry, UINT64_MAX, retry_cycles)) {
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
        if (!percounter_calendar_wait(cfg, [&]() __aicore__ {
                return percounter_ssbuf_load_field(&signal->release[lead]) >= release;
            }))
            return false;
        percounter_record_task_event(
            cfg, PercounterTaskEventKind::MixReleaseObserved, entry, percounter_task_event_clock(cfg)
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
        const auto *first = &signal->arrive[low_ordinal != 0 ? low_lane : high_lane];
        const uint32_t first_token = sequence_base + (low_ordinal != 0 ? low_ordinal : high_ordinal);
        if (low_ordinal != 0 && high_ordinal != 0) {
            const auto *second = &signal->arrive[high_lane];
            const uint32_t second_token = sequence_base + high_ordinal;
            return percounter_calendar_wait(cfg, [&]() __aicore__ {
                return percounter_ssbuf_load_field(first) >= first_token &&
                       percounter_ssbuf_load_field(second) >= second_token;
            });
        }
        if (low_ordinal == 0 && high_ordinal == 0) return true;
        return percounter_calendar_wait(cfg, [&]() __aicore__ {
            return percounter_ssbuf_load_field(first) >= first_token;
        });
    };
    if (PeerNotifications && blocks == 1 && (flags & CALENDAR_EXEC_SPMD_WAIT) != 0) {
        // Prepare the dependency descriptor while the local follower approaches the join.
        if (!percounter_wait_spmd_input<true>(cfg, waits, wait_count, entry, worker, wait_local)) return false;
        record_inputs_ready();
    } else if (!wait_local() || !enter()) {
        return false;
    }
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
    uint64_t cursor = 0;
    bool failed = false;
    if (!percounter_calendar_wait(
            cfg,
            [&]() __aicore__ {
                if (percounter_ssbuf_load_field(&cfg.ssbuf->mix.release[peer]) >= sequence) return true;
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
    // The memory barrier before kernel entry acquires either observation.
    percounter_record_task_event(cfg, PercounterTaskEventKind::InputsReady, entry, percounter_task_event_clock(cfg));
    return true;
}

inline __aicore__ bool percounter_wait_peer_inputs(
    const LaneConfig &cfg, const __gm__ CalendarPeerExtra &peer, const __gm__ CalendarWait *waits, uint32_t wait_count,
    uint32_t worker, uint64_t entry
) {
    const uint32_t inputs = peer.input_count;
    if (cfg.peer_endpoints == nullptr || inputs == 0 || inputs > 2 || inputs != wait_count ||
        inputs != cfg.peer_endpoints[worker].input_count) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, peer.execution.task_id);
        return false;
    }
    const uint32_t base = cfg.peer_endpoints[worker].token_base;
    return inputs == 1 ? percounter_wait_paced_inputs<1, true>(cfg, waits, base, entry) :
                         percounter_wait_paced_inputs<2, true>(cfg, waits, base, entry);
}

#if !defined(__DAV_CUBE__)
inline __aicore__ void percounter_write_peer_dmb(
    const LaneConfig &cfg, __gm__ uint32_t *dmb, uint32_t worker, uint32_t token, uint64_t entry
) {
#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)
    percounter_release_dmb_source(cfg);
    pipe_barrier(PIPE_ALL);
    set_atomic_none();
    set_loop_size_ubtoout((1U << 21) | 1U);
    auto *word = reinterpret_cast<__ubuf__ uint32_t *>(32);
    *word = token;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
#endif
    const uint64_t write_begin = percounter_task_event_clock(cfg);
#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)
    copy_ubuf_to_gm_align_v2(dmb, word, 0, 1, sizeof(token), 0, 0, 0);
#else
    __atomic_store_n(dmb, token, __ATOMIC_RELEASE);
#endif
    const uint64_t issued = percounter_task_event_clock(cfg);
#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    cfg.peer_dmb_source_in_use = true;
    constexpr auto published = PercounterTaskEventKind::PeerMtePublished;
#else
    constexpr auto published = PercounterTaskEventKind::PeerPublished;
#endif
    const uint64_t detail = (uint64_t{worker} << 32) | token;
    percounter_record_task_event(cfg, PercounterTaskEventKind::PeerWriteBegin, entry, write_begin, detail);
    percounter_record_task_event(cfg, published, entry, issued, detail);
}

// A DMB wakeup can make its receiver read CntNotify immediately.
inline __aicore__ void percounter_order_credit_before_dmb() {
#if defined(__CCE_AICORE__)
    dsb(DSB_DDR);
#else
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
}

#endif  // !__DAV_CUBE__

#if !defined(__DAV_CUBE__)
inline __aicore__ bool percounter_send_peer_notifications(
    const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, const __gm__ CalendarPeerExtra &peer,
    uint64_t entry
) {
    const uint32_t count = peer.send_count;
    const auto *sends = percounter_calendar_table<CalendarPeerSend>(image, bytes, peer.sends_offset, count);
    if (sends == nullptr || cfg.peer_endpoints == nullptr) return false;
    percounter_order_credit_before_dmb();
    for (uint32_t i = 0; i < count; ++i) {
        const auto &send = sends[i];
        const uint32_t worker = send.worker;
        if (worker >= cfg.cluster_count * PLATFORM_CORES_PER_BLOCKDIM) return false;
        const auto &target = cfg.peer_endpoints[worker];
        const uint32_t ordinal = send.ordinal;
        if (ordinal >= target.input_count || target.address == 0) return false;
        auto *dmb = reinterpret_cast<__gm__ uint32_t *>(target.address);
        percounter_write_peer_dmb(cfg, dmb, worker, target.token_base + ordinal, entry);
    }
    return true;
}

#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)
inline __aicore__ void percounter_finish_dmb_batch(
    const LaneConfig &cfg, uint64_t entry, uint64_t begin, uint32_t count, uint32_t commands, uint32_t sequence
) {
    const uint64_t issued = percounter_task_event_clock(cfg);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    cfg.peer_dmb_source_in_use = true;
    const uint64_t detail = (uint64_t{commands} << 48) | (uint64_t{count} << 32) | sequence;
    percounter_record_task_event(cfg, PercounterTaskEventKind::PeerBatchBegin, entry, begin, detail);
    percounter_record_task_event(cfg, PercounterTaskEventKind::PeerMteBatchIssued, entry, issued, detail);
}

template <bool SharedWord, uint32_t Width = 0>
inline __aicore__ void percounter_issue_dmb_batch(
    const LaneConfig &cfg, const __ubuf__ uint64_t *addresses, uint32_t count, __ubuf__ uint32_t *words, uint64_t entry,
    uint32_t sequence
) {
    constexpr uint32_t words_per_line = 32 / sizeof(uint32_t);
    const uint64_t first = addresses[0];
    if constexpr (task_profile_compiled) asm volatile("" : : "l"(first) : "memory");
    const uint64_t begin = percounter_task_event_clock(cfg);
    copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint32_t *>(first), words, 0, 1, sizeof(uint32_t), 0, 0, 0);
    const auto write = [&](uint32_t i) __aicore__ {
        auto *destination = reinterpret_cast<__gm__ uint32_t *>(addresses[i]);
        auto *source = SharedWord ? words : words + i * words_per_line;
        copy_ubuf_to_gm_align_v2(destination, source, 0, 1, sizeof(uint32_t), 0, 0, 0);
    };
    if constexpr (Width != 0) {
#pragma clang loop unroll(full)
        for (uint32_t i = 1; i < Width; ++i)
            write(i);
    } else {
        for (uint32_t i = 1; i < count; ++i)
            write(i);
    }
    percounter_finish_dmb_batch(cfg, entry, begin, count, count, sequence);
}

#endif

__attribute__((noinline)) __aicore__ bool percounter_send_prepared_fanout(
    const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, uint32_t offset, uint32_t count,
    uint32_t sequence, uint64_t entry
) {
    const auto *fanout = percounter_calendar_table<CalendarPeerFanout>(image, bytes, offset, 1);
    if (fanout == nullptr || count > SCHEDULER_WORKER_CAPACITY || fanout->count != count ||
        sizeof(*fanout) + uint64_t{count} * CALENDAR_FANOUT_TARGET_BYTES > bytes - offset)
        return false;
    const auto *addresses = reinterpret_cast<const __gm__ uint64_t *>(fanout + 1);
    const auto *bases = reinterpret_cast<const __gm__ uint32_t *>(addresses + count);
    const uint64_t common = fanout->common_token_base;
#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)
    constexpr uint32_t words_per_line = 32 / sizeof(uint32_t);
    auto *words = reinterpret_cast<__ubuf__ uint32_t *>(32);

    percounter_release_dmb_source(cfg);
    pipe_barrier(PIPE_ALL);
    set_atomic_none();
    set_loop_size_ubtoout((1U << 21) | 1U);
    const uint32_t commands = fanout->burst_count;
    if (commands != 0) {
        if (common == UINT64_MAX || commands > count * sizeof(uint32_t) / sizeof(CalendarPeerBurst)) return false;
        const auto *bursts = reinterpret_cast<const __gm__ CalendarPeerBurst *>(bases);
        *words = static_cast<uint32_t>(common) ^ sequence;
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        const uint64_t first_address = bursts[0].start;
        const uint32_t first_count = bursts[0].targets;
        const uint32_t first_stride = bursts[0].stride_bytes;
        if constexpr (task_profile_compiled)
            asm volatile("" : : "l"(first_address), "l"(uint64_t{first_count}), "l"(uint64_t{first_stride}) : "memory");
        const uint64_t begin = percounter_task_event_clock(cfg);
        copy_ubuf_to_gm_align_v2(
            reinterpret_cast<__gm__ uint32_t *>(first_address), words, 0, first_count, sizeof(uint32_t), 0,
            first_stride, 0
        );
        for (uint32_t i = 1; i < commands; ++i) {
            auto *destination = reinterpret_cast<__gm__ uint32_t *>(bursts[i].start);
            copy_ubuf_to_gm_align_v2(
                destination, words, 0, bursts[i].targets, sizeof(uint32_t), 0, bursts[i].stride_bytes, 0
            );
        }
        percounter_finish_dmb_batch(cfg, entry, begin, count, commands, sequence);
        return true;
    }
    // Copy the immutable multicast list in one transfer while Scalar prepares the payload.
    auto *local_addresses = reinterpret_cast<__ubuf__ uint64_t *>(32 * (1 + SCHEDULER_WORKER_CAPACITY));
    set_loop_size_outtoub((1U << 21) | 1U);
    copy_gm_to_ubuf_align_v2(
        reinterpret_cast<__ubuf__ uint8_t *>(local_addresses),
        reinterpret_cast<__gm__ uint8_t *>(const_cast<__gm__ uint64_t *>(addresses)), 0, 1, count * sizeof(uint64_t), 0,
        0, false, 0, 0, 0
    );
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    if (common != UINT64_MAX) {
        *words = static_cast<uint32_t>(common) ^ sequence;
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        // A full cube wave, vector wave and mixed wave have fixed multicast widths on A5.
        if (count == 32) percounter_issue_dmb_batch<true, 32>(cfg, local_addresses, count, words, entry, sequence);
        else if (count == 64) percounter_issue_dmb_batch<true, 64>(cfg, local_addresses, count, words, entry, sequence);
        else if (count == 96) percounter_issue_dmb_batch<true, 96>(cfg, local_addresses, count, words, entry, sequence);
        else percounter_issue_dmb_batch<true>(cfg, local_addresses, count, words, entry, sequence);
    } else {
        // Distinct source lines stay immutable while the whole batch is in flight.
        for (uint32_t i = 0; i < count; ++i)
            words[i * words_per_line] = bases[i] ^ sequence;
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        percounter_issue_dmb_batch<false>(cfg, local_addresses, count, words, entry, sequence);
    }
#else
    const uint32_t shared_word = static_cast<uint32_t>(common) ^ sequence;
    const uint64_t begin = percounter_task_event_clock(cfg);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t token = common == UINT64_MAX ? bases[i] ^ sequence : shared_word;
        auto *destination = reinterpret_cast<__gm__ uint32_t *>(addresses[i]);
        __atomic_store_n(destination, token, __ATOMIC_RELEASE);
    }
    const uint64_t issued = percounter_task_event_clock(cfg);
    const uint64_t detail = (uint64_t{count} << 32) | sequence;
    percounter_record_task_event(cfg, PercounterTaskEventKind::PeerBatchBegin, entry, begin, detail);
    percounter_record_task_event(cfg, PercounterTaskEventKind::PeerScalarBatchIssued, entry, issued, detail);
#endif
    return true;
}

inline __aicore__ bool percounter_send_spmd_return_hint(
    const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, const __gm__ CalendarSpmdPeerExtra &peer,
    uint32_t block, uint32_t role, uint64_t entry, bool deferred
) {
    const uint32_t count = peer.target_count;
    const uint32_t sequence = peer.token_begin + PLATFORM_CORES_PER_BLOCKDIM * block + role;
    percounter_order_credit_before_dmb();
    // A pruned multicast retains its whole-task threshold even with a single remaining subscriber.
    if (!deferred) {
        const uint64_t command = peer.completion.read_cmd;
        if (count > 1 || command != 0) {
            const uint64_t tag = command & CALENDAR_WAIT_TAG_MASK;
            const uint64_t address = command & ~CALENDAR_WAIT_TAG_MASK;
            const uint32_t target = peer.completion.target & CALENDAR_COUNT_MASK;
            if ((tag != CALENDAR_WAIT_NOTIFY && tag != CALENDAR_WAIT_DEFER) || address == 0 || target == 0)
                return false;
            auto *counter = reinterpret_cast<__gm__ volatile uint32_t *>(address);
            if ((percounter_soc_sram_read(*counter) & CALENDAR_COUNT_MASK) < target) return true;
        }
    }
    if (count > 1)
        return percounter_send_prepared_fanout(cfg, image, bytes, peer.fanout_offset, count, sequence, entry);
    const uint32_t worker = peer.single_worker;
    if (count != 1 || cfg.peer_endpoints == nullptr || worker >= cfg.cluster_count * PLATFORM_CORES_PER_BLOCKDIM)
        return false;
    const auto &target = cfg.peer_endpoints[worker];
    if (target.input_count != CALENDAR_PEER_SPMD_ENDPOINT || target.address == 0) return false;
    percounter_write_peer_dmb(
        cfg, reinterpret_cast<__gm__ uint32_t *>(target.address), worker, target.token_base ^ sequence, entry
    );
    return true;
}

#endif  // !__DAV_CUBE__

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

__attribute__((noinline, cold)) inline __aicore__ bool percounter_calendar_wait_graph_row(
    const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, uint64_t gate_index, uint32_t range_index
) {
    auto *prepare = scheduler_state_at<PercounterGraphPrepare>(cfg.control, cfg.control->graph_prepare_offset);
    if (percounter_gm_read(prepare->bindings_published) != 0) {
        percounter_memory_barrier();
        cfg.graph_bindings_published = true;
        return true;
    }

    const auto *header = reinterpret_cast<const __gm__ CalendarRangeHeader *>(image);
    const uint32_t gate_count = header->graph_row_gates_count;
    const auto *gates =
        percounter_calendar_table<CalendarGraphRowGate>(image, bytes, header->graph_row_gates_offset, gate_count);
    if (gates == nullptr || gate_index >= gate_count) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return false;
    }
    const uint32_t rank = gates[gate_index].invocation_rank;
    const uint32_t need = gates[gate_index].need;
    if (rank >= cfg.control->graph_invocation_count || need == 0) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return false;
    }
    auto *invocations =
        scheduler_state_at<PercounterGraphInvocation>(cfg.control, cfg.control->graph_invocations_offset);
    if (!percounter_calendar_wait(cfg, [&]() __aicore__ {
            if (percounter_gm_read(prepare->bindings_published) != 0) {
                cfg.graph_bindings_published = true;
                return true;
            }
            return percounter_gm_read(invocations[rank].calendar_ready) >= need;
        }))
        return false;
    percounter_memory_barrier();
    if constexpr (task_profile_compiled) {
        if (cfg.task_events != nullptr) {
            const uint64_t range_key = (invocations[rank].shell_task_id << 32) | range_index;
            percounter_record_task_event(
                cfg, PercounterTaskEventKind::GraphReadyObserved, range_key, percounter_task_event_clock(cfg), need
            );
        }
    }
    return true;
}

template <bool CheckDefer, bool RecordDiagnostics, bool PeerNotifications = true, bool PlainCalls = false>
inline __aicore__ bool percounter_calendar_execute_range(
    const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, const __gm__ CalendarRange &range,
    uint32_t sample_offset, uint32_t range_index, uint32_t worker
) {
    static_assert(!PlainCalls || (!CheckDefer && !RecordDiagnostics));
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
        if (cfg.task_events != nullptr) {
            range_key = (uint64_t{range.graph_shell_id} << 32) | range_index;
            percounter_record_task_event(
                cfg, PercounterTaskEventKind::RangeEnterBegin, range_key, percounter_task_event_clock(cfg)
            );
        }
    }
    {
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

    const bool profile_tasks = RecordDiagnostics && (cfg.profile != nullptr || cfg.profile_buffer != nullptr);
    const bool args_dump = RecordDiagnostics && cfg.args_dump_enabled;
    const bool task_timing = RecordDiagnostics && cfg.task_timing_slots != nullptr;
    CalendarKernelCall call{};
    CalendarExecutionRow next_metadata{};
    const __gm__ CalendarDispatch *next_binding = nullptr;
    const __gm__ CalendarExecutionExtra *next_aux = nullptr;
    const __gm__ CalendarWait *next_waits = nullptr;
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
    bool successor_prefetched = false;
    bool successor_arguments_prefetched = false;
    for (uint32_t i = 0; i < row_count; ++i) {
        const bool has_successor = i + 1 < row_count;
        const bool successor_published =
            has_successor &&
            (cfg.graph_bindings_published || ((rows + i + 1)->dispatch_and_barriers & CALENDAR_EXEC_GRAPH_BODY) == 0);
        const uint64_t row_begin = percounter_task_event_clock(cfg);
        const auto *row = rows + i;
        const uint16_t flags = call_prepared ? next_metadata.flags : row->flags;
        const uint32_t mix_delta = call_prepared ? next_metadata.mix_delta : row->mix_delta;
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
                // Under Scalar tracing this publication is a child of ResolveRow.
                if constexpr (profile_compiled) {
                    if (cfg.scalar != nullptr) ++cfg.scalar->depth;
                }
                percounter_ssbuf_store_release(&cfg.ssbuf->mix.arrive[lane], sequence_base + join->arrive[lane]);
                if constexpr (profile_compiled) {
                    if (cfg.scalar != nullptr) --cfg.scalar->depth;
                }
            }
        }
        const uint32_t block = call_prepared ? next_metadata.block_index : row->block_index;
        const uint32_t blocks = call_prepared ? next_metadata.block_count : row->block_count;
        const uint32_t role = flags & CALENDAR_EXEC_ROLE_MASK;
        const bool sync = (flags & CALENDAR_EXEC_SYNC_START) != 0;
        const bool sink = !PlainCalls && (flags & CALENDAR_EXEC_SINK) != 0;
        const bool control_row = !PlainCalls && (flags & CALENDAR_EXEC_CONTROL) != 0;
        const bool has_predicate = !PlainCalls && (flags & CALENDAR_EXEC_PREDICATE) != 0;
        const bool special_dispatch = control_row || has_predicate || args_dump;
        const uint32_t dispatch_and_barriers =
            call_prepared ? next_metadata.dispatch_and_barriers : row->dispatch_and_barriers;
        // Materializers own the dispatch and predicate cache lines until publication.
        if (__builtin_expect(
                (dispatch_and_barriers & CALENDAR_EXEC_GRAPH_BODY) != 0 && !cfg.graph_bindings_published, false
            )) {
            // Keep the gate's memory operations inside the ResolveRow interval.
            if constexpr (profile_compiled) {
                if (cfg.scalar != nullptr) ++cfg.scalar->depth;
            }
            const uint64_t gate_index = uint64_t{range.graph_row_gate_index} +
                                        calendar_dispatch_offset(dispatch_and_barriers) / sizeof(CalendarDispatch);
            const bool ready = percounter_calendar_wait_graph_row(cfg, image, bytes, gate_index, range_index);
            if constexpr (profile_compiled) {
                if (cfg.scalar != nullptr) {
                    --cfg.scalar->depth;
                    if (!ready)
                        cfg.scalar->append_function(ProfilePhase::ResolveRow, row_begin, percounter_scalar_clock());
                }
            }
            if (!ready) return false;
        }
        const auto *dispatch = call_prepared ? next_binding :
                                               reinterpret_cast<const __gm__ CalendarDispatch *>(
                                                   binding + calendar_dispatch_offset(dispatch_and_barriers)
                                               );
        const auto *waits = call_prepared ?
                                next_waits :
                                reinterpret_cast<const __gm__ CalendarWait *>(binding + dispatch->waits_offset);
        const auto *extra =
            call_prepared ? next_aux :
                            reinterpret_cast<const __gm__ CalendarExecutionExtra *>(binding + dispatch->extra_offset);
        const auto *peer = PeerNotifications && (flags & CALENDAR_EXEC_PEER) != 0 ?
                               reinterpret_cast<const __gm__ CalendarPeerExtra *>(extra) :
                               nullptr;
        bool deferred = false;
        const __gm__ volatile uint64_t &done_command = dispatch->done_add_cmd;
        const uint64_t done_add_cmd = call_prepared ? next_done : done_command;
        const bool has_barrier = (flags & CALENDAR_EXEC_COMPLETION_BARRIER) != 0;
        const bool barrier_only = cfg.barrier_count != 0 && done_add_cmd == 0;
        const uint64_t entry =
            profile_tasks ? percounter_order_entry(call_prepared ? next_task : extra->task_id, block, blocks) : 0;
        if constexpr (profile_compiled) {
            if (cfg.scalar != nullptr)
                cfg.scalar->append_function(
                    ProfilePhase::ResolveRow, row_begin, percounter_scalar_clock(), static_cast<int64_t>(entry)
                );
        }
        auto *row_event = percounter_record_task_event(cfg, PercounterTaskEventKind::RowBegin, entry, row_begin);
        __gm__ CalendarTiming *sample = samples != nullptr ? samples + i : nullptr;
        __gm__ CalendarPmuCell *measurement = pmu != nullptr && !control_row ? pmu + i : nullptr;
        bool inputs_ordered = false;
        const bool instruction_prefetched = successor_prefetched;
        const bool arguments_prefetched = successor_arguments_prefetched;
        successor_prefetched = false;
        successor_arguments_prefetched = false;
        const auto bind_call = [&]() __aicore__ {
            call = {};
            return percounter_prepare_kernel_call<RecordDiagnostics>(
                cfg, *dispatch, *extra, block, blocks, flags, entry, call, instruction_prefetched, arguments_prefetched
            );
        };
        const uint32_t wait_count = call_prepared ? next_metadata.wait_count : row->wait_count;
        // Predicated rows bind only once their data-dependent predicate selects the kernel.
        if (!call_prepared && !control_row && !has_predicate && !bind_call()) return false;
        call_prepared = false;
#if defined(__CCE_AICORE__) && __NPU_ARCH__ == 3510
        // A completion barrier already advances binding of the next row.
        // Otherwise overlap its instruction fetch with this row's wait and call.
        if (!has_barrier && !special_dispatch && !task_timing && successor_published) {
            const auto *next = row + 1;
            constexpr uint16_t synchronized = CALENDAR_EXEC_SYNC_START | CALENDAR_EXEC_BARRIER_RECEIVE;
            constexpr uint16_t non_call = CALENDAR_EXEC_CONTROL | CALENDAR_EXEC_PREDICATE;
            const uint16_t next_flags = next->flags;
            if ((next_flags & synchronized) != 0 && (PlainCalls || (next_flags & non_call) == 0)) {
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
            }
        }
#endif
#if defined(__CCE_AICORE__)
        // The cube handoff flag already proves the next row can use the MIX release.
        const bool prefetch_across_barrier =
            cube ? PlainCalls && (dispatch_and_barriers & CALENDAR_CUBE_LATE_RELEASE) != 0 : has_barrier || task_timing;
        if (prefetch_across_barrier && !special_dispatch && successor_published) {
            const auto *next = row + 1;
            constexpr uint16_t sync_row = CALENDAR_EXEC_SYNC_START | CALENDAR_EXEC_BARRIER_RECEIVE;
            constexpr uint16_t non_call = CALENDAR_EXEC_CONTROL | CALENDAR_EXEC_PREDICATE;
            const uint16_t next_flags = next->flags;
            const uint32_t next_dispatch_tag = next->dispatch_and_barriers;
            if (PlainCalls || ((cube || (next_flags & sync_row) != 0) && (next_flags & non_call) == 0)) {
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
            }
        }
#endif
#if !defined(__DAV_CUBE__)
        bool acquire_at_launch = pending_mix_release;
        pending_mix_release = false;
#else
        const bool acquire_at_launch = PlainCalls && pending_mix_release;
        pending_mix_release = false;
#endif
        if ((flags & CALENDAR_EXEC_BARRIER_RECEIVE) != 0 && cfg.barrier_count != 0 && !task_timing) {
            if (signaled_entry != CalendarBarrierKind::None) {
                percounter_wait_calendar_barrier(signaled_entry);
                signaled_entry = CalendarBarrierKind::None;
            } else if (!percounter_advance_calendar_barrier(
                           cfg, calendar_decode_barrier(dispatch_and_barriers & CALENDAR_BARRIER_TAG_MASK, cube, true),
                           extra->task_id, blocks
                       )) {
                return false;
            }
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
                        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, extra->task_id);
                        return false;
                    }
                    for (uint32_t i = 0; i < count; ++i)
                        if (!percounter_calendar_wait_wave_defer(cfg, defer_waits + i, pending_wave_defer))
                            return false;
                }
            }
        }
        if (peer != nullptr && peer->input_count != 0) {
            if (!percounter_wait_peer_inputs(cfg, *peer, waits, wait_count, worker, entry)) return false;
            percounter_record_task_event(
                cfg, PercounterTaskEventKind::InputsReady, entry, percounter_task_event_clock(cfg)
            );
        } else if ((flags & CALENDAR_EXEC_INPUT_FOLLOWER) != 0) {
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
            if (!percounter_calendar_wait_fanin<CheckDefer>(cfg, waits, mix_delta, wait_count, entry, retry_cycles))
                return false;
            percounter_record_task_event(
                cfg, PercounterTaskEventKind::InputsReady, entry, percounter_task_event_clock(cfg)
            );
        } else if (join != nullptr || wait_count != 0) {
            if (!percounter_calendar_enter<PeerNotifications>(
                    cfg, join, waits, wait_count, sequence_base, leader_flags, blocks, sync, entry, flags, worker,
                    pending_wave_defer, inputs_ordered
                ))
                return false;
        } else if (pending_wave_defer) {
            percounter_record_task_event(
                cfg, PercounterTaskEventKind::InputsReady, entry, percounter_task_event_clock(cfg)
            );
        }
        if ((flags & CALENDAR_EXEC_INPUT_OWNER) != 0) {
            const uint32_t sequence = sequence_base + range.phase_row_offset + i + 1;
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
        const auto publish_completion = [&]() __aicore__ {
            ProfileScope profile_scope(cfg.scalar, ProfilePhase::Complete, entry);
            percounter_calendar_add(done_add_cmd);
            const uint64_t issued = percounter_task_event_clock(cfg);
            if (sink) percounter_calendar_add(extra->shell_add_cmd);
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
            bool async_touched = false;
            const auto on_return = [&]() __aicore__ {
                if constexpr (CheckDefer)
                    async_touched = may_defer && percounter_ssbuf_load_field(&cfg.lane_context->async_touched) != 0;
#if !defined(__DAV_CUBE__)
                if (!async_touched && has_barrier && !capture && measurement == nullptr) {
                    if (completion_barrier() == CalendarBarrierKind::Mix) {
                        percounter_signal_calendar_barrier(CalendarBarrierKind::Mix);
                        completion_signaled = true;
                    }
                }
#endif
                if (!async_touched && !capture && measurement == nullptr && (!sink || extra->shell_add_cmd == 0)) {
                    publish_completion();
                    credited = true;
                }
            };
            const auto acquire_inputs = [&]() __aicore__ {
                if (acquire_at_launch) {
                    percounter_wait_calendar_barrier(CalendarBarrierKind::Mix);
                    if (row_event != nullptr) row_event->detail = get_sys_cnt_aicore();
                    percounter_memory_barrier();
                }
            };
            // Every plain row calls a kernel. The range only needs the last output-fence timestamp.
            const bool record_window_end = !PlainCalls || !has_successor;
            if (!percounter_run_task<RecordDiagnostics>(
                    cfg, call, extra, entry, sample, measurement, profile_tasks, inputs_ordered || acquire_at_launch,
                    record_window_end, acquire_inputs, on_return
                ))
                return false;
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
        if (!credited && !deferred) publish_completion();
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
            if (!completion_signaled) percounter_signal_calendar_barrier(kind);
            // Keep the handoff to any other core type on the critical path.
            const bool can_prepare = kind == CalendarBarrierKind::Cube || kind == CalendarBarrierKind::Vector ||
                                     kind == CalendarBarrierKind::Mix;
            if (can_prepare && successor_published && !args_dump) {
                const auto *next = row + 1;
                const uint16_t next_flags = next->flags;
                if (PlainCalls || (next_flags & (CALENDAR_EXEC_CONTROL | CALENDAR_EXEC_PREDICATE)) == 0) {
                    const uint32_t next_tagged_dispatch = next->dispatch_and_barriers;
                    const auto *next_dispatch = reinterpret_cast<const __gm__ CalendarDispatch *>(
                        binding + calendar_dispatch_offset(next_tagged_dispatch)
                    );
                    const auto *next_extra =
                        reinterpret_cast<const __gm__ CalendarExecutionExtra *>(binding + next_dispatch->extra_offset);
                    next_metadata = {next_tagged_dispatch, next->mix_delta,  next->block_index,
                                     next->block_count,    next->wait_count, next_flags};
                    next_binding = next_dispatch;
                    next_aux = next_extra;
                    next_waits = reinterpret_cast<const __gm__ CalendarWait *>(binding + next_binding->waits_offset);
                    next_done = static_cast<const __gm__ volatile CalendarDispatch &>(*next_binding).done_add_cmd;
                    next_task = next_aux->task_id;
                    const auto next_entry =
                        profile_tasks ?
                            percounter_order_entry(next_task, next_metadata.block_index, next_metadata.block_count) :
                            0;
                    call = {};
                    call_prepared = percounter_prepare_kernel_call<RecordDiagnostics>(
                        cfg, *next_dispatch, *next_extra, next_metadata.block_index, next_metadata.block_count,
                        next_flags, next_entry, call, successor_prefetched, successor_arguments_prefetched
                    );
                }
            }
#if !defined(__DAV_CUBE__)
            // The next ordinary row owns the wait when this row has no pending return hint.
            const bool sends_spmd_hint = PeerNotifications && (flags & CALENDAR_EXEC_SPMD_SEND) != 0 &&
                                         (flags & CALENDAR_EXEC_SPMD_DEFER_ONLY) == 0;
            const bool ordinary_range =
                PlainCalls ||
                (RecordDiagnostics && !CheckDefer && !args_dump && !task_timing && cfg.peer_endpoints == nullptr &&
                 sample == nullptr && measurement == nullptr && (range.flags & CALENDAR_RANGE_PLAIN_CALLS) != 0);
            pending_mix_release = kind == CalendarBarrierKind::Mix && call_prepared && !sends_spmd_hint &&
                                  (ordinary_range || (flags & CALENDAR_EXEC_BARRIER_RECEIVE) != 0) &&
                                  (peer == nullptr || peer->send_count == 0) && next_metadata.mix_delta == 0 &&
                                  next_metadata.wait_count == 0 &&
                                  (next_metadata.flags & CALENDAR_EXEC_SEPARATE_INPUT) == 0;
#else
            if constexpr (PlainCalls) {
                pending_mix_release = kind == CalendarBarrierKind::Mix && call_prepared &&
                                      (dispatch_and_barriers & CALENDAR_CUBE_LATE_RELEASE) != 0;
            }
#endif
            if (!pending_mix_release) percounter_wait_calendar_barrier(kind);
        }
#if !defined(__CPU_SIM)
        if (cfg.barrier_count != 0 && !task_timing && !args_dump && successor_published &&
            ((call_prepared ? next_metadata.flags : (rows + i + 1)->flags) & CALENDAR_EXEC_BARRIER_RECEIVE) != 0) {
            const uint32_t tagged =
                call_prepared ? next_metadata.dispatch_and_barriers : (rows + i + 1)->dispatch_and_barriers;
            signaled_entry = calendar_decode_barrier(tagged & CALENDAR_BARRIER_TAG_MASK, cube, true);
            if (signaled_entry == CalendarBarrierKind::None) {
                percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, extra->task_id);
                return false;
            }
            percounter_signal_calendar_barrier(signaled_entry);
        }
#endif
#if !defined(__DAV_CUBE__)
        if (PeerNotifications && !skip_kernel) {
            bool notified = true;
            if ((flags & CALENDAR_EXEC_SPMD_SEND) != 0) {
                if ((flags & CALENDAR_EXEC_SPMD_DEFER_ONLY) == 0 || deferred)
                    notified = percounter_send_spmd_return_hint(
                        cfg, image, bytes, *reinterpret_cast<const __gm__ CalendarSpmdPeerExtra *>(extra), block, role,
                        entry, deferred
                    );
            } else if (peer != nullptr && peer->send_count != 0) {
                notified = percounter_send_peer_notifications(cfg, image, bytes, *peer, entry);
            }
            if (!notified) {
                percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, extra->task_id);
                return false;
            }
        }
#endif
        percounter_record_task_event(
            cfg, PercounterTaskEventKind::LocalRetired, entry, percounter_task_event_clock(cfg)
        );
        if constexpr (RecordDiagnostics) percounter_commit_task_timing(cfg);
    }

    {
        ProfileScope scope(cfg.scalar, ProfilePhase::RangeExit);
        if (!percounter_calendar_wait_range(cfg, image, bytes, range.exit_wait_offset, range.exit_wait_count))
            return false;
        percounter_calendar_add(range.tail_add_cmd);
    }
    return true;
}

template <bool CheckDefer>
__attribute__((noinline)) static __aicore__ bool percounter_calendar_execute_general_range(
    const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, const __gm__ CalendarRange &range,
    uint32_t samples, uint32_t range_index, uint32_t worker, bool has_diagnostics
) {
    if constexpr (!task_profile_compiled) {
        if (!has_diagnostics && range.pmu_offset == 0) {
            if (cfg.peer_endpoints == nullptr)
                return percounter_calendar_execute_range<CheckDefer, false, false>(
                    cfg, image, bytes, range, 0, range_index, worker
                );
            if constexpr (!CheckDefer) {
                if ((range.flags & CALENDAR_RANGE_PLAIN_CALLS) != 0)
                    return percounter_calendar_execute_range<false, false, true, true>(
                        cfg, image, bytes, range, 0, range_index, worker
                    );
            }
            return percounter_calendar_execute_range<CheckDefer, false>(
                cfg, image, bytes, range, 0, range_index, worker
            );
        }
    }
    return percounter_calendar_execute_range<CheckDefer, true>(cfg, image, bytes, range, samples, range_index, worker);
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
    if (calendar->peer_endpoints_offset != 0) {
        cfg.peer_endpoints =
            percounter_calendar_table<CalendarPeerEndpoint>(image, bytes, calendar->peer_endpoints_offset, workers);
        if (cfg.peer_endpoints == nullptr) {
            percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
            return;
        }
    }
    const uint32_t begin = indices[worker];
    const uint32_t end = indices[worker + 1];
    if (begin > end || end > range_count) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return;
    }
    const bool has_diagnostics = sample_indices != nullptr || cfg.pmu_reg_base != 0 ||
                                 cfg.task_timing_slots != nullptr || cfg.profile != nullptr ||
                                 cfg.profile_buffer != nullptr || cfg.args_dump_enabled;
    const auto execute = [&](auto check_defer) __aicore__ {
        constexpr bool check_async = decltype(check_defer)::value;
        for (uint32_t i = begin; i < end; ++i) {
            const auto &range = ranges[i];
            if constexpr (!check_async && !task_profile_compiled) {
                if (!has_diagnostics && range.pmu_offset == 0 && cfg.peer_endpoints == nullptr &&
                    (range.flags & CALENDAR_RANGE_PLAIN_CALLS) != 0) {
                    if (!percounter_calendar_execute_range<false, false, false, true>(
                            cfg, image, bytes, range, 0, i, worker
                        ))
                        return false;
                    continue;
                }
            }
            const uint32_t samples = sample_indices != nullptr ? sample_indices[i] : 0;
            if (!percounter_calendar_execute_general_range<check_async>(
                    cfg, image, bytes, range, samples, i, worker, has_diagnostics
                ))
                return false;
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
