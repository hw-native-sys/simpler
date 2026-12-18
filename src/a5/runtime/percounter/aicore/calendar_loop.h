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

// A direct dependency wait can keep one owned group between list visits.
// The registration and its queue binding stay live until the run retires.
inline constexpr uint32_t CALENDAR_URMA_PROBE_INTERVAL = 32;

struct CalendarUrmaFastPoll {
    UrmaPollCache urma{};
    uint64_t ref{0};
    uint64_t completion{0};
    uint64_t sample{0};
    uint32_t polls{0};
    bool row_busy{false};
};

inline __aicore__ uint64_t percounter_calendar_owner_id(const LaneConfig &cfg) {
    return 1 + cfg.cluster_index * PLATFORM_CORES_PER_BLOCKDIM + cfg.cluster_lane;
}

inline __aicore__ void percounter_calendar_finish_defer(
    const LaneConfig &cfg, uint32_t task, uint64_t ref, __gm__ PercounterAsyncCompletion &group,
    const CalendarUrmaFastPoll *fast = nullptr
) {
    percounter_record_task_event(
        cfg, PercounterTaskEventKind::DeferSignalReady, 0, percounter_task_event_clock(cfg), ref
    );
    percounter_calendar_record_defer_completion(fast ? fast->sample : percounter_gm_read(group.calendar_sample));
    percounter_memory_barrier();
    const uint64_t completion = fast ? fast->completion : percounter_gm_read(group.completion_add_cmd);
    if (completion != 0) percounter_calendar_add(completion);
    else percounter_gm_fetch_add_issue(cfg.counters[task].calendar_barrier_defer_pending, UINT64_MAX);
    const uint64_t issued = percounter_task_event_clock(cfg);
    percounter_memory_barrier();
    percounter_gm_fetch_add_issue(cfg.control->async_settled, uint64_t{1});
    percounter_gm_store(group.calendar_defer_owner, UINT64_MAX);
    percounter_record_task_event(cfg, PercounterTaskEventKind::DeferredCompletionIssue, 0, issued, ref);
}

static inline __attribute__((noinline, cold)) __aicore__ bool
percounter_calendar_settle_urma(const LaneConfig &cfg, uint32_t task, CalendarUrmaFastPoll &fast) {
    ProfileScope profile_scope(cfg.scalar, ProfilePhase::AsyncPoll);
    // Both periodic probes and list rescans can retry a row whose publisher
    // advanced CQ tail before releasing ownership.
    if (fast.row_busy && percounter_gm_read(fast.urma.owner->value) != 0) return true;
    const auto result = fast.urma.poll_locked(&fast.row_busy);
    if (result.state == CompletionPollState::PENDING) return true;
    const uint64_t ref = fast.ref;
    fast.ref = 0;
    if (result.state == CompletionPollState::FAILED) {
        percounter_fail(cfg, SchedulerGraphResult::ASYNC_COMPLETION_INVALID, task);
        return false;
    }
    auto &group = cfg.async_completions[ref - 1];
    percounter_gm_store(group.pending_mask, uint64_t{0});
    percounter_calendar_finish_defer(cfg, task, ref, group, &fast);
    return true;
}

enum class CalendarUrmaStep { Pending, Scan, Stop };

inline __aicore__ CalendarUrmaStep
percounter_calendar_probe_urma(const LaneConfig &cfg, uint32_t task, CalendarUrmaFastPoll &fast) {
    if (++fast.polls < CALENDAR_URMA_PROBE_INTERVAL) {
        if (!fast.row_busy && !fast.urma.needs_locked_poll()) return CalendarUrmaStep::Pending;
    } else {
        // An already advanced tail can require one last locked poll. Even a busy
        // row must give the list its turn before another batch of probes.
        if (fast.polls > CALENDAR_URMA_PROBE_INTERVAL || !fast.urma.target_reached()) {
            fast.polls = 0;
            return CalendarUrmaStep::Scan;
        }
    }
    if (!percounter_calendar_settle_urma(cfg, task, fast)) return CalendarUrmaStep::Stop;
    return fast.ref ? CalendarUrmaStep::Pending : CalendarUrmaStep::Scan;
}

static inline __attribute__((noinline, cold)) __aicore__ bool percounter_calendar_service_defer(
    const LaneConfig &cfg, uint32_t task, uint64_t *cursor, CalendarUrmaFastPoll *fast = nullptr
) {
    const uint64_t ref = *cursor != 0 ? *cursor : percounter_gm_read(cfg.counters[task].calendar_defer_head);
    if (ref == 0) return true;
    if (ref > cfg.async_completion_capacity) {
        percounter_fail(cfg, SchedulerGraphResult::ASYNC_COMPLETION_INVALID, task);
        return false;
    }
    auto &group = cfg.async_completions[ref - 1];
    *cursor = percounter_gm_read(group.next);
    if (fast && fast->ref == ref) return percounter_calendar_settle_urma(cfg, task, *fast);
    const uint64_t lane = percounter_calendar_owner_id(cfg);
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
    // Keep the current probe while scanning a group that might still need
    // several conditions. It can take over on a later single-condition visit.
    const bool multiple = (pending & (pending - 1)) != 0;
    auto *probe = fast && (!fast->ref || !multiple) ? &fast->urma : nullptr;
    const uint64_t saved_address = probe ? probe->probe_address : 0;
    if (probe) probe->probe_address = 0;
    for (uint64_t conditions = pending; conditions != 0; conditions &= conditions - 1) {
        const uint32_t index = static_cast<uint32_t>(__builtin_ctzll(conditions));
        auto &entry = group.entries[index];
        percounter_observe_cache_line(&entry);
        const CompletionToken token{
            entry.addr, entry.expected_value, entry.engine, entry.completion_type, entry.backend_cookie
        };
        const auto result = percounter_poll_valid_completion(token, cfg.control, group, probe);
        if (result.state == CompletionPollState::FAILED) {
            percounter_fail(cfg, SchedulerGraphResult::ASYNC_COMPLETION_INVALID, task);
            return false;
        }
        if (result.state == CompletionPollState::READY) remaining &= ~(uint64_t{1} << index);
    }
    if (remaining != pending) percounter_gm_store(group.pending_mask, remaining);
    if (probe) {
        if (!probe->valid()) {
            probe->probe_address = saved_address;
        } else if ((remaining & (remaining - 1)) == 0) {
            fast->completion = percounter_gm_read(group.completion_add_cmd);
            fast->sample = percounter_gm_read(group.calendar_sample);
            fast->polls = 0;
            fast->row_busy = false;
            fast->ref = ref;
        } else {
            // A multi-condition group stays on the regular cursor.
            fast->ref = 0;
        }
    }
    if (remaining != 0) return true;
    percounter_calendar_finish_defer(cfg, task, ref, group);
    return true;
}

inline __aicore__ CompletionPollState percounter_calendar_check_deferred_word(
    const LaneConfig &cfg, uint32_t word, uint32_t target, uint32_t task, uint32_t bit, uint64_t *cursor,
    uint32_t *remaining, CalendarUrmaFastPoll *fast = nullptr
) {
    const uint32_t observed = word & CALENDAR_COUNT_MASK;
    if (observed >= target) return CompletionPollState::READY;
    const bool has_defer = (word & bit) != 0;
    if (remaining != nullptr) *remaining = has_defer ? 0 : target - observed;
    if (__builtin_expect(has_defer, false) && !percounter_calendar_service_defer(cfg, task, cursor, fast))
        return CompletionPollState::FAILED;
    return CompletionPollState::PENDING;
}

inline __aicore__ CompletionPollState percounter_calendar_poll_deferred_count(
    const LaneConfig &cfg, uint64_t address, uint32_t target, uint32_t task, uint32_t bit, uint64_t *cursor,
    uint32_t *remaining = nullptr, CalendarUrmaFastPoll *fast = nullptr
) {
    auto *counter = reinterpret_cast<__gm__ volatile uint32_t *>(address);
    return percounter_calendar_check_deferred_word(
        cfg, percounter_soc_sram_read(*counter), target, task, bit, cursor, remaining, fast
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
    CalendarUrmaFastPoll fast{};
    uint32_t retry_delay = 0;
    const bool finished = percounter_calendar_wait(
        cfg,
        [&]() __aicore__ {
            if (fast.ref != 0) {
                const auto step = percounter_calendar_probe_urma(cfg, task, fast);
                if (step == CalendarUrmaStep::Pending) return false;
                if (step == CalendarUrmaStep::Stop) {
                    failed = true;
                    return true;
                }
            }
            const uint32_t word = first ? first_word : percounter_soc_sram_read(*counter);
            first = false;
            uint32_t remaining = 0;
            const auto state = percounter_calendar_check_deferred_word(
                cfg, word, target, task, bit, &cursor, &remaining, !fused ? &fast : nullptr
            );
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
    const LaneConfig &cfg, uint64_t command, uint64_t target, uint64_t *cursor, uint32_t *remaining = nullptr,
    CalendarUrmaFastPoll *fast = nullptr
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
        uint32_t{1} << bit_index, cursor, remaining, fast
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

static __attribute__((noinline)) __aicore__ bool percounter_calendar_wait_nonempty_exit(
    const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, uint32_t offset, uint32_t count,
    uint32_t boundary
) {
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

inline __aicore__ bool percounter_calendar_wait_exit(
    const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, uint32_t offset, uint32_t count,
    uint32_t boundary = 0
) {
    return count == 0 || percounter_calendar_wait_nonempty_exit(cfg, image, bytes, offset, count, boundary);
}

// Mode 0 synchronizes same-type cores. Mode 2 relays between pure and MIX waves.
// A full MIX barrier uses one intra-block flag per AIV in both directions.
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
        set_intra_block(PIPE_MTE1, CALENDAR_CUBE_TO_VECTOR);
        set_intra_block(PIPE_MTE1, CALENDAR_CUBE_TO_VECTOR + CALENDAR_AIV1_FLAG_BASE);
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
        wait_intra_block(PIPE_S, CALENDAR_CUBE_TO_VECTOR);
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

inline __aicore__ bool percounter_wait_cube_progress(const LaneConfig &cfg, uint32_t until, uint64_t entry) {
    const uint64_t begin = percounter_l2_begin(cfg);
    const bool reached = percounter_calendar_wait(cfg, [&]() __aicore__ {
        return percounter_ssbuf_load_field(&cfg.ssbuf->cube_progress) >= until;
    });
    percounter_l2_interval(cfg, PercounterTaskEventKind::HandoffCubeProgress, entry, begin);
    return reached;
}

template <bool PlainCalls>
inline __aicore__ bool percounter_calendar_enter(
    const LaneConfig &cfg, const __gm__ CalendarLocalJoin *join, const __gm__ CalendarWait *waits, uint32_t wait_count,
    uint32_t sequence_base, uint32_t row_ordinal, uint32_t leader_flags, uint32_t compact_join, uint32_t blocks,
    bool sync, uint64_t entry, uint16_t flags, bool pending_wave_defer, bool &inputs_ordered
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
    if (join == nullptr && !compact_join) {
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
        const uint32_t release =
            sequence_base + (compact_join ? compact_join >> CALENDAR_JOIN_PAYLOAD_SHIFT : join->arrive[lead]);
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
    const uint32_t release = sequence_base + (PlainCalls || compact_join ? row_ordinal : join->arrive[lane]);
    const auto wait_local = [&]() __aicore__ {
        if ((leader_flags & CALENDAR_JOIN_RELEASE_ONLY) != 0) return true;
        const uint32_t low_lane = lane == 0 ? 1 : 0;
        const uint32_t high_lane = lane == 2 ? 1 : 2;
        const uint32_t low_ordinal =
            compact_join ? ((compact_join >> CALENDAR_JOIN_PAYLOAD_SHIFT) & (CALENDAR_JOIN_LOW_LIMIT - 1)) :
                           join->arrive[low_lane];
        const uint32_t high_ordinal = compact_join ? compact_join >> CALENDAR_JOIN_HIGH_SHIFT : join->arrive[high_lane];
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

template <bool Summarized, bool CheckDefer>
struct CalendarFollowerPoll {
    struct NoProbe {};
    static constexpr bool probe_enabled = !Summarized && CheckDefer;
    uint32_t attempts{0};
    uint64_t cursor{0};
    std::conditional_t<probe_enabled, CalendarUrmaFastPoll, NoProbe> fast{};
    PercounterWaitSource source{PercounterWaitSource::DirectCounter};

    inline __aicore__ CompletionPollState
    step(const LaneConfig &cfg, uint64_t command, uint64_t target, uint32_t sequence) {
        const uint32_t peer = 3 - cfg.cluster_lane;
        if (percounter_ssbuf_load_field(&cfg.ssbuf->mix.release[peer]) >= sequence) {
            if constexpr (TaskProfileCompilation<>::enabled) source = PercounterWaitSource::MixRelease;
            return CompletionPollState::READY;
        }
        // An owner can be waiting on another rank. Keep the original counter
        // escape, but service this lane's claimed URMA record every turn.
        if constexpr (Summarized) {
            if (++attempts % CALENDAR_FOLLOWER_FANIN_INTERVAL != 0) return CompletionPollState::PENDING;
            auto *summary = reinterpret_cast<__gm__ volatile uint32_t *>(command & ~CALENDAR_WAIT_TAG_MASK);
            return (percounter_soc_sram_read(*summary) & CALENDAR_COUNT_MASK) >= static_cast<uint32_t>(target) ?
                       CompletionPollState::READY :
                       CompletionPollState::PENDING;
        } else {
            CalendarUrmaFastPoll *probe = nullptr;
            if constexpr (probe_enabled) probe = &fast;
            if (probe && probe->ref != 0) {
                const auto action = percounter_calendar_probe_urma(cfg, static_cast<uint32_t>(target >> 32), *probe);
                if (action == CalendarUrmaStep::Pending) return CompletionPollState::PENDING;
                if (action == CalendarUrmaStep::Stop) return CompletionPollState::FAILED;
            } else if (++attempts % CALENDAR_FOLLOWER_DONE_INTERVAL != 0) {
                return CompletionPollState::PENDING;
            }
            return percounter_calendar_poll_completion(cfg, command, target, &cursor, nullptr, probe);
        }
    }
};

template <bool Summarized = false, bool CheckDefer = true, typename WaitTable>
inline __aicore__ bool
percounter_calendar_wait_cluster_input(const LaneConfig &cfg, WaitTable wait_table, uint32_t sequence, uint64_t entry) {
    const auto *wait = wait_table();
    const uint64_t command = wait->read_cmd;
    const uint64_t target = wait->target;
    if constexpr (Summarized) {
        auto *summary = reinterpret_cast<__gm__ volatile uint32_t *>(command & ~CALENDAR_WAIT_TAG_MASK);
        const uint32_t threshold = static_cast<uint32_t>(target);
        const uint64_t tag = command & CALENDAR_WAIT_TAG_MASK;
        const uint32_t writers = static_cast<uint32_t>(target >> 32);
        if (summary == nullptr || threshold == 0 || threshold > CALENDAR_COUNT_MASK ||
            (tag == CALENDAR_WAIT_FUSED_FANIN ? (writers < 2 || writers > CALENDAR_FUSED_FANIN_MAX_PRODUCERS) :
                                                (tag != CALENDAR_WAIT_NOTIFY || writers != 0))) {
            percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, percounter_order_task_id(entry));
            return false;
        }
    }
    CalendarFollowerPoll<Summarized, CheckDefer> poll{};
    const uint64_t wait_begin = percounter_l2_clock();
    bool failed = false;
    if (!percounter_calendar_wait(
            cfg,
            [&]() __aicore__ {
                const auto state = poll.step(cfg, command, target, sequence);
                failed = state == CompletionPollState::FAILED;
                return state != CompletionPollState::PENDING;
            }
        ) ||
        failed)
        return false;
    percounter_confirm_l2_wait(cfg, wait_begin, poll.source);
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

inline __aicore__ CalendarBarrierKind percounter_calendar_prefix(uint32_t tag, bool cube) {
    return !cube && (tag & CALENDAR_VECTOR_PREFIX) ? CalendarBarrierKind::Vector : CalendarBarrierKind::Mix;
}

inline constexpr uint16_t CALENDAR_COLLECT = 1U << 7;
inline constexpr uint16_t CALENDAR_LOCAL_CUBE = 1U << 8;

inline __aicore__ uint16_t percounter_collect_role(const __gm__ CalendarExecutionRow *row) {
    return static_cast<uint16_t>((row->mix_delta & CALENDAR_ROW_ACTIONS) >> 21);
}

inline __aicore__ void percounter_publish_barrier_progress(
    const LaneConfig &cfg, CalendarBarrierKind kind, uint32_t slot, uint32_t sequence, uint16_t actions
) {
#if defined(__DAV_CUBE__)
    if (kind == CalendarBarrierKind::Cube && slot == CALENDAR_RELAY_EXIT_SLOT)
        percounter_ssbuf_store_release(&cfg.ssbuf->cube_exit, sequence);
#else
    if (kind != CalendarBarrierKind::Vector) return;
    if (cfg.cluster_lane == 1) percounter_ssbuf_store_release(&cfg.ssbuf->vector_progress[slot], sequence);
#if defined(__CCE_AICORE__)
    // Publish the input ordinal first. A participating Cube may still
    // be waiting for it before it can produce the cluster's return.
    if (actions & CALENDAR_COLLECT) {
        if (actions & CALENDAR_LOCAL_CUBE) wait_intra_block(PIPE_MTE3, CALENDAR_CUBE_TO_VECTOR);
        percounter_signal_calendar_barrier(CalendarBarrierKind::Vector);
        percounter_wait_calendar_barrier(CalendarBarrierKind::Vector);
    }
#endif
#endif
}

struct CalendarSyncState {
    uint32_t count;
    uint32_t received{0};
    uint32_t graphs_entered{0};
    bool issued{false};
    uint64_t boundary_credit{0};
#if defined(__CPU_SIM)
    uint32_t participants{0};
    __gm__ uint64_t *arrivals{nullptr};
    __gm__ uint64_t *graph_ready_waits{nullptr};
#endif

    inline __aicore__ bool can_preissue(const __gm__ CalendarExecutionRow &next) const {
        const uint16_t flags = next.flags;
        return calendar_row_is_sync_all(flags) && !calendar_row_is_graph_entry_sync(flags) && next.wait_count == 0 &&
               received < count && next.mix_delta == received + 1;
    }

    inline __aicore__ void issue(const LaneConfig &cfg) {
#if defined(__CPU_SIM)
        percounter_gm_fetch_add(arrivals[received], uint64_t{1});
#else
        percounter_signal_calendar_barrier(CalendarBarrierKind::Mix);
#endif
        issued = true;
        percounter_calendar_add(boundary_credit);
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
        issued = false;
        if (fence) percounter_memory_barrier();
        percounter_record_task_event(
            cfg, PercounterTaskEventKind::SyncAllReceived, received, percounter_task_event_clock(cfg)
        );
        return true;
    }
};

inline __aicore__ bool
percounter_calendar_wait_graph_ready(const LaneConfig &cfg, uint32_t target_step, CalendarSyncState &boundaries) {
    (void)boundaries;
    auto *ready = cfg.graph_ready_state;
    if (ready == nullptr) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return false;
    }
    const uint64_t required = uint64_t{target_step} << PERCOUNTER_GRAPH_READY_STEP_SHIFT;
    uint64_t observed = percounter_gm_read(*ready);
    if (__builtin_expect(observed < required, false)) {
        if ((observed & PERCOUNTER_GRAPH_READY_FAILED) != 0) return false;
        if constexpr (task_profile_compiled) {
            if (cfg.task_events != nullptr && cfg.control != nullptr && cfg.control->graph_prepare_offset != 0) {
                auto *prepare = reinterpret_cast<__gm__ PercounterGraphPrepare *>(
                    reinterpret_cast<__gm__ uint8_t *>(cfg.control) + cfg.control->graph_prepare_offset
                );
                if (cfg.control->test_hold_ready_step == target_step &&
                    percounter_gm_read(prepare->test_hold_waiter_observed) == 0) {
                    percounter_gm_store<false>(prepare->test_hold_waiter_observed, uint64_t{1});
                }
            }
        }
#if defined(__CPU_SIM)
        if (boundaries.graph_ready_waits != nullptr) {
            percounter_gm_fetch_add(*boundaries.graph_ready_waits, uint64_t{1});
        }
#endif
        const uint32_t retry_cycles =
            128U + static_cast<uint32_t>(cfg.cluster_lane) * 16U + (static_cast<uint32_t>(cfg.cluster_index) & 7U) * 8U;
        if (!percounter_calendar_wait(
                cfg,
                [&]() __aicore__ {
                    observed = percounter_gm_read(*ready);
                    return observed >= required || (observed & PERCOUNTER_GRAPH_READY_FAILED) != 0;
                },
                retry_cycles
            ) ||
            observed < required)
            return false;
    }
    percounter_memory_barrier();
    return true;
}

inline __aicore__ void percounter_observe_calendar_range(__gm__ void *begin, __gm__ void *end) {
    if (begin >= end) return;
    constexpr uintptr_t line_bytes = CALENDAR_PREFETCH_LINE_BYTES;
    uintptr_t line = reinterpret_cast<uintptr_t>(begin) & ~(line_bytes - 1);
    const uintptr_t limit = reinterpret_cast<uintptr_t>(end);
    for (; line < limit; line += line_bytes) {
        percounter_scalar_memory_issue(ProfilePhase::DcciSingle, 1, [=]() __aicore__ {
#if defined(__CCE_AICORE__)
            dcci(reinterpret_cast<__gm__ void *>(line), SINGLE_CACHE_LINE);
#else
            (void)line;
#endif
        });
    }
    percounter_memory_barrier();
}

#if defined(__CCE_AICORE__)
// Each phase's bindings are immutable once START or its Graph entry gate admits it.
// The block context becomes live at each call.
struct CalendarLocalCall {
    PercounterKernelFunc kernel;
    __gm__ int64_t *arguments;
    uint64_t done;
    // The low half of each 32-bit field matches the SSBUF block
    // context. Its high halves are private to this interpreter.
    uint64_t control;

    __aicore__ uint16_t barriers() const { return static_cast<uint16_t>(control >> 16); }
    __aicore__ uint16_t peer_release() const { return static_cast<uint16_t>(control >> 48); }
};
static_assert(sizeof(CalendarLocalCall) == 32);

// Carry a compact MIX follower or a release-only leader in a bound call.
// Control rows, software fan-ins and leaders awaiting peers end a run.
struct CalendarLaunchWindow {
    static constexpr uint32_t local_replicas = CALENDAR_DISPATCH_REPLICAS / PLATFORM_NUM_DIES;
    CalendarLocalCall calls[CALENDAR_WINDOW_SIZE];
    const __gm__ CalendarRangeHeader *calendar;
    const __gm__ CalendarLane *lane;
    uint64_t first_prefetch;
    uint32_t count;
};

inline constexpr uint16_t CALENDAR_LOCAL_RELEASE = 1U << 6;
// Start filling the dispatch cache once the rows belong to this phase.
// A scan only reads immutable metadata and issues preloads, never a call.
template <bool Trace>
static inline __aicore__ uint32_t percounter_prefetch_window(
    const LaneConfig &cfg, const __gm__ CalendarExecutionRow *row, uint32_t rows, const __gm__ uint8_t *dispatch_base,
    const CalendarSyncState &boundaries, bool &issue_sync, uint32_t skip
) {
    if (!rows) return 0;
    const uint32_t count = calendar_window_length(*row);
    if (!count || count > CALENDAR_WINDOW_SIZE || count > rows) return 0;
    for (uint32_t i = 0; i < count; ++i) {
        const auto offset = calendar_dispatch_offset(row[i].dispatch_and_barriers);
        dc_preload(reinterpret_cast<__gm__ uint64_t *>(const_cast<__gm__ uint8_t *>(dispatch_base) + offset), 0);
        if constexpr (Trace) {
            auto *records = reinterpret_cast<__gm__ PercounterWindowTiming *>(cfg.task_records);
            auto *out = reinterpret_cast<__gm__ uint64_t *>(records + *cfg.profile_task_count + skip + i);
            dc_preload(out, 0);
            dc_preload(out, 64);
        }
    }
    // Look at the boundary while the current dispatch lines are in flight.
    // An ordinary SyncAll belongs to the same published lane segment. Warm
    // its first binding without consuming any input or touching a Graph entry.
    if (boundaries.count && count < rows && (row[count - 1].flags & CALENDAR_EXEC_NEXT_SYNC_ALL)) {
        const auto &boundary = row[count];
        issue_sync = boundaries.can_preissue(boundary);
        if (issue_sync && count + 1 < rows && !(boundary.flags & CALENDAR_EXEC_NEXT_SYNC_ALL)) {
            const auto offset = calendar_dispatch_offset(row[count + 1].dispatch_and_barriers);
            dc_preload(reinterpret_cast<__gm__ uint64_t *>(const_cast<__gm__ uint8_t *>(dispatch_base) + offset), 0);
        }
    }
    return count;
}

// Return the number bound. Only the active path reports a malformed
// binding. A speculative load can fall back to normal dispatch after START.
template <bool Trace = false>
static inline __aicore__ uint32_t percounter_bind_window(
    const __gm__ uint8_t *base, const __gm__ CalendarExecutionRow *rows, uint32_t count, uint64_t prefetched_entry,
    bool arguments_prefetched, CalendarLocalCall *calls, uint64_t *first_prefetch = nullptr,
    const LaneConfig *profile = nullptr, uint64_t *entries = nullptr, uint32_t skip = 0
) {
    uint64_t previous_entry = prefetched_entry;
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t begin = Trace ? get_sys_cnt_aicore() : 0;
        const auto &row = rows[i];
        const auto tag = row.dispatch_and_barriers;
        const auto *binding = reinterpret_cast<const __gm__ CalendarDispatch *>(base + calendar_dispatch_offset(tag));
        const uint64_t function = i == 0 && prefetched_entry ? prefetched_entry : binding->kernel_entry;
        auto *payload = reinterpret_cast<__gm__ DispatchPayload *>(binding->args_address);
        if (function == 0 || payload == nullptr) return i;
        if (function != previous_entry) percounter_preload_calendar_entry(function);
        previous_entry = function;
        // Keep the first argument lines hot by prefetching them at START.
        // The remaining calls can overlap their prefetch with discovery.
        if (first_prefetch && i == 0) *first_prefetch = binding->prefetch_word;
        else if (i != 0 || !arguments_prefetched) percounter_prefetch_arguments(payload, binding->prefetch_word);
        auto &call = calls[i];
        call.kernel = reinterpret_cast<PercounterKernelFunc>(function);
        call.arguments = reinterpret_cast<__gm__ int64_t *>(payload->args);
        call.done = (row.flags & CALENDAR_EXEC_BARRIER_ONLY_COMPLETION) != 0 ? 0 : binding->done_add_cmd;
        const uint64_t block = row.block_index;
        const uint64_t blocks = row.block_count;
        uint64_t barriers = tag & ~CALENDAR_DISPATCH_OFFSET_MASK;
        uint64_t peer = 0;
        if (!(row.flags & CALENDAR_EXEC_ZERO_MIX_DELTA)) {
            const uint32_t word = row.mix_delta & UINT16_MAX;
            if (word < (1U << CALENDAR_JOIN_PAYLOAD_SHIFT)) barriers |= CALENDAR_LOCAL_RELEASE;
            else peer = word;
        }
#if defined(__DAV_VEC__)
        else {
            barriers |= percounter_collect_role(&row);
        }

        // A shared MIX arrival can follow the previous call's output
        // fence when there is no intervening local or hardware wait.
        // Leave the separate startup path and its DONE credits intact.
        if (!first_prefetch && i && !peer && !(barriers & CALENDAR_MIX_PREFIX) &&
            calendar_decode_barrier(barriers & CALENDAR_BARRIER_TAG_MASK, false, true) == CalendarBarrierKind::Mix) {
            auto &previous = calls[i - 1];
            constexpr auto exits = CALENDAR_BARRIER_TAG_MASK << CALENDAR_BARRIER_EXIT_SHIFT;
            if (!(previous.barriers() & exits) && !previous.done) {
                previous.control |= (barriers & CALENDAR_BARRIER_TAG_MASK) << (16 + CALENDAR_BARRIER_EXIT_SHIFT);
                barriers &= ~uint64_t{CALENDAR_BARRIER_TAG_MASK};
            }
        }
#endif
        call.control = block | (barriers << 16) | (blocks << 32) | (peer << 48);
        if constexpr (Trace) {
            entries[i] = percounter_order_entry(binding->profile_task_id, block, blocks);
            auto &out = reinterpret_cast<__gm__ PercounterWindowTiming *>(
                profile->task_records
            )[*profile->profile_task_count + i + skip];
            out.bind_begin = begin;
            out.bind_end = get_sys_cnt_aicore();
        }
    }
    return count;
}

template <bool Trace = false, typename Stage = std::nullptr_t>
static inline __aicore__ bool percounter_issue_window(
    const LaneConfig &cfg, const CalendarLocalCall *calls, uint32_t count, bool last, CalendarBarrierKind signaled,
    const uint64_t *entries = nullptr, uint32_t row_index = 0, uint32_t first_sequence = 1, uint32_t sequence_base = 0,
    Stage stage = nullptr
) {
#if defined(__DAV_CUBE__)
    constexpr bool cube = true;
#else
    constexpr bool cube = false;
#endif
    // Keep the untraced comparison after CALLR. The L2 recorder
    // already handles the return timestamps inside percounter_run_task.
    const std::conditional_t<Trace, uint32_t, volatile uint32_t> terminal_call = last ? count : 0;
    bool pending_mix = false;
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t task_entry = Trace ? entries[i] : 0;
        if constexpr (Trace) {
            cfg.profile_row_begin = get_sys_cnt_aicore();
            cfg.profile_row_index = row_index + i;
            cfg.profile_wait = {};
        }
        const auto &local = calls[i];
        const auto barrier_flags = local.barriers();
        if (const uint32_t packed = local.peer_release()) {
            const uint32_t leader = (packed & CALENDAR_JOIN_TAG) - 1;
            // Binding must not advertise arrival. Publish only when this
            // lane reaches the row, after its preceding call returned.
            if (!(packed & CALENDAR_JOIN_RELEASE))
                percounter_ssbuf_store_release(&cfg.ssbuf->mix.arrive[cfg.cluster_lane], first_sequence + i);
            const uint32_t release = sequence_base + (packed >> CALENDAR_JOIN_PAYLOAD_SHIFT);
            const uint64_t begin = Trace ? get_sys_cnt_aicore() : 0;
            if (!percounter_calendar_wait(cfg, [&]() __aicore__ {
                    return percounter_ssbuf_load_field(&cfg.ssbuf->mix.release[leader]) >= release;
                }))
                return false;
            if constexpr (Trace) percounter_confirm_l2_wait(cfg, begin, PercounterWaitSource::MixRelease);
        }
        const auto entry = calendar_decode_barrier(barrier_flags & CALENDAR_BARRIER_TAG_MASK, cube, true);
        const auto prefix_kind = percounter_calendar_prefix(barrier_flags, cube);
        const bool prefix = calendar_has_prefix(barrier_flags, cube);
        if constexpr (Trace) {
            // The double wait emits two intervals. Prefetch both records
            // before the waits to avoid fetching them on the release path.
            if (prefix) {
                auto *line = reinterpret_cast<__gm__ uint64_t *>(cfg.task_events + cfg.task_event_count);
                dc_preload(line, 0);
                dc_preload(line, sizeof(PercounterTaskEvent));
            }
        }
        const auto exit = calendar_decode_barrier(
            (barrier_flags >> CALENDAR_BARRIER_EXIT_SHIFT) & CALENDAR_BARRIER_TAG_MASK, cube, false
        );
        if (entry != CalendarBarrierKind::None && (i != 0 || signaled == CalendarBarrierKind::None))
            percounter_signal_calendar_barrier(prefix ? prefix_kind : entry);
        if constexpr (!cube && !std::is_same_v<Stage, std::nullptr_t>) {
            // Leave space in the trace for all unissued calls in the current run.
            if (!prefix && (barrier_flags & CALENDAR_VECTOR_LOOKAHEAD)) stage(count - i);
        }
        percounter_set_local_block(
            cfg, static_cast<uint16_t>(local.control), static_cast<uint16_t>(local.control >> 32)
        );
        CalendarKernelCall call{};
        call.kernel = local.kernel;
        call.arguments = local.arguments;
        const auto acquire = [&]() __aicore__ {
            // The previous MIX has signaled. Only private preparation
            // can precede this acquire. Release the next call after it.
            if (pending_mix) {
                const auto begin = Trace ? get_sys_cnt_aicore() : 0;
                percounter_wait_calendar_barrier(CalendarBarrierKind::Mix);
                pending_mix = false;
                if constexpr (Trace) {
                    const auto end = get_sys_cnt_aicore();
                    auto &out = reinterpret_cast<__gm__ PercounterWindowTiming *>(
                        cfg.task_records
                    )[*cfg.profile_task_count - 1];
                    out.wait_begin = begin;
                    out.wait_end = end;
                }
            }
            if (prefix) {
                const auto begin = Trace ? get_sys_cnt_aicore() : 0;
                percounter_wait_calendar_barrier(prefix_kind);
                percounter_publish_barrier_progress(
                    cfg, prefix_kind, CALENDAR_RELAY_PREFIX_SLOT, first_sequence + i, barrier_flags
                );
                if constexpr (Trace) {
                    percounter_confirm_l2_wait(cfg, begin, PercounterWaitSource::HardwareBarrier);
                    percounter_l2_interval<true>(cfg, PercounterTaskEventKind::HandoffWaitBarrier, task_entry, begin);
                }
                percounter_signal_calendar_barrier(entry);
            }
            if (entry != CalendarBarrierKind::None) {
                const auto begin = Trace ? get_sys_cnt_aicore() : 0;
                percounter_wait_calendar_barrier(entry);
                percounter_publish_barrier_progress(
                    cfg, entry, CALENDAR_RELAY_ENTRY_SLOT, first_sequence + i, barrier_flags
                );
                if constexpr (Trace) {
                    if (prefix) {
                        percounter_confirm_l2_wait(cfg, begin, PercounterWaitSource::HardwareBarrier);
                        percounter_l2_interval<true>(
                            cfg, PercounterTaskEventKind::HandoffWaitBarrier, task_entry, begin
                        );
                    } else {
                        cfg.profile_wait = {
                            begin, get_sys_cnt_aicore(),
                            static_cast<uint32_t>(PercounterWaitSource::WaitCalendarBarrier)
                        };
                    }
                }
            }
            percounter_memory_barrier();
            if ((barrier_flags & CALENDAR_LOCAL_RELEASE) != 0)
                percounter_ssbuf_store_field(&cfg.ssbuf->mix.release[cfg.cluster_lane], first_sequence + i);
            return true;
        };
        uint64_t signal_end = 0;
        const auto publish = [&]() __aicore__ {
            // A bound call reaches this callback immediately after its
            // output fence and before publishing any completion.
            if constexpr (!Trace)
                if (i + 1 == terminal_call) cfg.work_window.end_cycle = get_sys_cnt_aicore();
            if (!cube && exit == CalendarBarrierKind::Mix) percounter_signal_calendar_barrier(exit);
            percounter_calendar_add(local.done);
            if (cube && (barrier_flags & CALENDAR_CUBE_PROGRESS))
                percounter_ssbuf_store_field(&cfg.ssbuf->cube_progress, first_sequence + i);
            if constexpr (Trace)
                cfg.profile_completion_event = (get_sys_cnt_aicore() << 2) | 2U | uint64_t{local.done != 0};
            if (exit == CalendarBarrierKind::None) return;
            if (cube || exit != CalendarBarrierKind::Mix) {
                percounter_signal_calendar_barrier(exit);
                if constexpr (Trace) signal_end = get_sys_cnt_aicore();
            }
            if (exit == CalendarBarrierKind::Mix && i + 1 < count) {
                const auto &next = calls[i + 1];
                if (calendar_can_defer_mix_exit(next.barriers(), cube, next.peer_release() != 0)) {
                    pending_mix = true;
                    return;
                }
            }
            if constexpr (!Trace) {
                percounter_wait_calendar_barrier(exit);
                percounter_publish_barrier_progress(
                    cfg, exit, CALENDAR_RELAY_EXIT_SLOT, first_sequence + i, barrier_flags
                );
            }
        };
        if (!percounter_run_task<Trace, Trace>(
                cfg, call, nullptr, task_entry, nullptr, nullptr, Trace, true, Trace && i + 1 == terminal_call, acquire,
                publish
            ))
            return false;
        if constexpr (Trace) {
            // Complete the timing record with the exit signal in flight.
            // Distinguish those stores from the actual blocking instruction.
            auto &out =
                reinterpret_cast<__gm__ PercounterWindowTiming *>(cfg.task_records)[*cfg.profile_task_count - 1];
            if (pending_mix) {
                out.signal_end = signal_end;
            } else if (exit != CalendarBarrierKind::None) {
                const auto begin = get_sys_cnt_aicore();
                percounter_wait_calendar_barrier(exit);
                percounter_publish_barrier_progress(
                    cfg, exit, CALENDAR_RELAY_EXIT_SLOT, first_sequence + i, barrier_flags
                );
                const auto end = get_sys_cnt_aicore();
                out.signal_end = signal_end;
                out.wait_begin = begin;
                out.wait_end = end;
            } else {
                out.wait_begin = 0;
            }
        }
    }
    return true;
}

template <bool Trace>
struct CalendarBatch {
    CalendarLocalCall calls[CALENDAR_WINDOW_SIZE];
    uint64_t entries[Trace ? CALENDAR_WINDOW_SIZE : 1];
};

template <bool Trace, bool CanStage>
static inline __aicore__ bool percounter_execute_call_window(
    const LaneConfig &cfg, const __gm__ uint8_t *base, const __gm__ CalendarExecutionRow *rows, uint32_t count,
    bool last, CalendarBarrierKind signaled, uint64_t prefetched_entry, bool arguments_prefetched,
    CalendarSyncState &boundaries, uint32_t row_index, uint32_t first_sequence, uint32_t sequence_base,
    uint32_t remaining, CalendarBatch<Trace> &batch, CalendarBatch<Trace> &later, uint32_t &staged,
    uint32_t &early_count
) {
    auto *calls = batch.calls;
    auto *entries = batch.entries;
    const auto bound = staged ?
                           count :
                           percounter_bind_window<Trace>(
                               base, rows, count, prefetched_entry, arguments_prefetched, calls, nullptr, &cfg, entries
                           );
    if (boundaries.issued && !boundaries.acquire(cfg, bound != count)) return false;
    if (bound != count) {
        const auto &row = rows[bound];
        const auto *bad = reinterpret_cast<const __gm__ CalendarDispatch *>(
            base + calendar_dispatch_offset(row.dispatch_and_barriers)
        );
        percounter_fail(
            cfg, SchedulerGraphResult::INVALID_CALLABLE, bad->profile_task_id, row.flags & CALENDAR_EXEC_ROLE_MASK
        );
        return false;
    }
    staged = 0;
    // Signal the passive arrival first. Only bind immutable calls, either
    // the very next run or one following an intervening input observation.
    // All waits, publications and launches still execute on their own rows.
    auto stage = [&](uint32_t skip) __aicore__ {
        if constexpr (CanStage) {
            if (staged || boundaries.count || remaining <= count) return;
            auto *start = rows + count;
            uint32_t length = remaining - count;
            const bool direct = percounter_window_row(*start);
            if (!direct) {
                const uint16_t flags = start->flags;
                if (length == 1 || !(flags & CALENDAR_EXEC_PREFETCH_SUCCESSOR) ||
                    (flags & CALENDAR_EXEC_COMPLETION_BARRIER) ||
                    (!start->wait_count && !(flags & CALENDAR_EXEC_INPUT_FOLLOWER)))
                    return;
                // The intervening input row is still interpreted separately.
                // Fetch its dispatch line along with the following run.
                const auto offset = calendar_dispatch_offset(start->dispatch_and_barriers);
                dc_preload(reinterpret_cast<__gm__ uint64_t *>(const_cast<__gm__ uint8_t *>(base) + offset), 0);
                ++start;
                --length;
                ++skip;
            }
            bool ignored = false;
            const auto n = percounter_prefetch_window<Trace>(cfg, start, length, base, boundaries, ignored, skip);
            if (n && percounter_bind_window<Trace>(
                         base, start, n, 0, false, later.calls, nullptr, &cfg, later.entries, skip
                     ) == n) {
                staged = n;
                if (direct) early_count = n;
            }
        }
    };
    return percounter_issue_window<Trace>(
        cfg, calls, count, last, signaled, entries, row_index, first_sequence, sequence_base, stage
    );
}
#endif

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
inline __attribute__((noinline)) __aicore__ bool percounter_calendar_execute_lane(
    const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, const __gm__ CalendarLane &lane,
    CalendarSyncState &boundaries
) {
    static_assert(ProbesPerCheck > 0, "a probe batch must examine at least one ticket");
    static_assert(!PlainCalls || (!CheckDefer && (!RecordDiagnostics || TaskProfileCompilation<>::enabled)));
    constexpr bool compact_l2 = PlainCalls && RecordDiagnostics;
    constexpr bool full_diagnostics = RecordDiagnostics && !compact_l2;
    const uint32_t row_count = lane.row_count;
    const uint64_t displacement = uint64_t{cfg.dispatch_replica} * lane.dispatch_replica_stride;
    if (cfg.dispatch_replica >= CALENDAR_DISPATCH_REPLICAS || displacement >= bytes) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return false;
    }
    const auto *dispatch_base = image + displacement;
    const auto *rows = percounter_calendar_table<CalendarExecutionRow>(image, bytes, lane.rows_offset, row_count);
    const __gm__ CalendarRowDiagnostics *diagnostics = nullptr;
    if constexpr (full_diagnostics) {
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
    const bool profile_tasks =
        compact_l2 || (RecordDiagnostics && (cfg.profile != nullptr || cfg.profile_buffer != nullptr));
    const bool args_dump = full_diagnostics && cfg.args_dump_enabled;
    const bool task_timing = full_diagnostics && cfg.task_timing_slots != nullptr;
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
#if defined(__CCE_AICORE__)
    uint32_t early_count = 0;
#if defined(__DAV_VEC__)
    constexpr bool stage_next = PlainCalls;
#else
    constexpr bool stage_next = false;
#endif
    // Keep the active calls intact until the entire run has issued. Only
    // a plain Vector lane can have another bound run waiting in parallel.
    CalendarBatch<compact_l2> batches[stage_next ? 2 : 1];
    uint32_t selected = 0, staged = 0;
#endif
    uint64_t successor_prefetched_entry = 0;
    bool successor_arguments_prefetched = false;
    const auto load_mix_delta = [](const __gm__ CalendarExecutionRow *row, uint16_t flags) __aicore__ {
        if (flags & CALENDAR_EXEC_ZERO_MIX_DELTA) return 0U;
        const uint32_t raw = row->mix_delta;
        if (percounter_window_row(*row)) return raw & UINT16_MAX;
        return flags & CALENDAR_ROW_AUX ? raw & ~CALENDAR_ROW_ACTIONS : raw;
    };
    const auto successor_has_no_input_wait = [&]() __aicore__ {
        return call_prepared && next_metadata.mix_delta == 0 && next_metadata.wait_count == 0 &&
               (next_metadata.flags & CALENDAR_EXEC_SEPARATE_INPUT) == 0;
    };
    const auto prepare_successor = [&](const __gm__ CalendarExecutionRow *next) __aicore__ {
        const uint16_t next_flags = next->flags;
        if (!PlainCalls && (next_flags & (CALENDAR_EXEC_CONTROL | CALENDAR_EXEC_PREDICATE)) != 0) return true;

        const uint64_t bind_begin = percounter_l2_begin<compact_l2>(cfg);
        const uint32_t next_tagged_dispatch = next->dispatch_and_barriers;
        next_binding = reinterpret_cast<const __gm__ CalendarDispatch *>(
            dispatch_base + calendar_dispatch_offset(next_tagged_dispatch)
        );
        if constexpr (!PlainCalls)
            next_aux = reinterpret_cast<const __gm__ CalendarExecutionExtra *>(image + next_binding->extra_offset);
        next_metadata = {next_tagged_dispatch, load_mix_delta(next, next_flags),
                         next->block_index,    next->block_count,
                         next->wait_count,     next_flags};
        next_done = (next_flags & CALENDAR_EXEC_BARRIER_ONLY_COMPLETION) != 0 ? 0 : next_binding->done_add_cmd;
        next_task = profile_tasks ? next_binding->profile_task_id : 0;
        const uint64_t entry =
            profile_tasks ? percounter_order_entry(next_task, next_metadata.block_index, next_metadata.block_count) : 0;
        call = {};
        call_prepared = percounter_prepare_kernel_call<full_diagnostics, PlainCalls>(
            cfg, *next_binding, next_aux, next_metadata.block_index, next_metadata.block_count, next_flags, entry, call,
            successor_prefetched_entry, successor_arguments_prefetched
        );
        percounter_l2_interval<compact_l2>(cfg, PercounterTaskEventKind::HandoffLoadBinding, entry, bind_begin);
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
            (load_mix_delta(&row, flags) && !(flags & CALENDAR_EXEC_FANIN)))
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
        if (__builtin_expect(calendar_row_is_sync_all(row->flags), false)) {
            if (row->mix_delta != boundaries.received + 1 || boundaries.received >= boundaries.count) {
                percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
                return false;
            }
            ProfileScope scope(cfg.scalar, ProfilePhase::BoundarySync);
            if (!percounter_calendar_wait_exit(
                    cfg, image, bytes, row->dispatch_and_barriers, row->wait_count, row->mix_delta
                ))
                return false;
            if (calendar_row_is_graph_entry_sync(row->flags)) {
                if (!percounter_calendar_wait_graph_ready(cfg, ++boundaries.graphs_entered, boundaries)) return false;
                // Invalidate any Scalar DCache lines covering or prefetched past
                // this SyncAll row before reading the newly assembled Graph segment.
                const uint32_t remaining_rows = row_count - (i + 1);
                if (remaining_rows != 0) {
                    constexpr uint32_t prefetch_guard_rows = 16;
                    const uint32_t guard_count =
                        remaining_rows > prefetch_guard_rows ? prefetch_guard_rows : remaining_rows;
                    auto *next_rows = const_cast<__gm__ CalendarExecutionRow *>(row + 1);
                    percounter_observe_calendar_range(next_rows, next_rows + guard_count);
                    if constexpr (RecordDiagnostics) {
                        if (diagnostics != nullptr) {
                            auto *next_diags = const_cast<__gm__ CalendarRowDiagnostics *>(diagnostics + i + 1);
                            percounter_observe_calendar_range(next_diags, next_diags + guard_count);
                        }
                    }
                }
            }
            if (!boundaries.issued) boundaries.issue(cfg);
            sequence_base = uint32_t{row->block_index} | (uint32_t{row->block_count} << 16);
            phase_begin = i + 1;
            const bool has_successor = i + 1 < row_count && !(row->flags & CALENDAR_EXEC_NEXT_SYNC_ALL);
            bool bind_window = false;
#if defined(__CCE_AICORE__)
            if constexpr ((!RecordDiagnostics || compact_l2) && !CheckDefer) {
                // Binding does not signal a row-level barrier. The window
                // acquires this SyncAll before publishing its first arrival.
                bind_window = has_successor && percounter_window_row(row[1]);
            }
#endif
            ++boundaries.received;
            if (!bind_window) {
                const bool bound = !has_successor || args_dump || prepare_successor(row + 1);
#if defined(__CPU_SIM)
                pending_mix_release = false;
#else
                // A successor with no row-level input waits can finish preparing
                // its call before acquiring the MIX release at kernel entry.
                pending_mix_release = !CheckDefer && successor_has_no_input_wait();
#endif
                if (!pending_mix_release && !boundaries.acquire(cfg, has_successor || RecordDiagnostics)) return false;
                if (!bound) return false;
                continue;
            }
            // Bind the first run of this phase while SyncAll is outstanding.
            // The window acquires its release before issuing any call.
            ++i;
            ++row;
        }
#if defined(__CCE_AICORE__)
        if constexpr ((!RecordDiagnostics || compact_l2) && !CheckDefer) {
            // The sole intervening row is known to require an input check.
            // The already bound run is eligible immediately after that row.
            if ((!stage_next || !staged || early_count) && !call_prepared && !pending_mix_release) {
                bool issue_sync = false;
                const auto count = early_count ? early_count :
                                                 percounter_prefetch_window<compact_l2>(
                                                     cfg, row, row_count - i, dispatch_base, boundaries, issue_sync, 0
                                                 );
                early_count = 0;
                if (count != 0) {
                    if (!percounter_execute_call_window<compact_l2, stage_next>(
                            cfg, dispatch_base, row, count, !PlainCalls || i + count == lane.business_end,
                            signaled_entry, successor_prefetched_entry, successor_arguments_prefetched, boundaries, i,
                            sequence_base + i - phase_begin + 1, sequence_base, row_count - i, batches[selected],
                            batches[stage_next ? selected ^ 1U : 0U], staged, early_count
                        ))
                        return false;
                    if constexpr (stage_next) {
                        if (staged) selected ^= 1U;
                    }
                    // The window has acquired the prior release and fenced its last output.
                    if (issue_sync) boundaries.issue(cfg);
                    signaled_entry = CalendarBarrierKind::None;
                    successor_prefetched_entry = 0;
                    successor_arguments_prefetched = false;
                    i += count - 1;
                    continue;
                }
            }
        }
#endif
        const uint16_t flags = call_prepared ? next_metadata.flags : row->flags;
        const bool next_boundary = (flags & CALENDAR_EXEC_NEXT_SYNC_ALL) != 0;
        const bool has_successor = i + 1 < row_count && !next_boundary;
        if constexpr (compact_l2) {
            percounter_prefetch_l2_records(cfg, i + 1 < row_count);
            reinterpret_cast<__gm__ PercounterWindowTiming *>(cfg.task_records)[*cfg.profile_task_count].bind_begin = 0;
        }
#if defined(__CCE_AICORE__)
        if constexpr (PlainCalls) {
            // A forward scan can span several Scalar cache lines. Start the
            // metadata loads while binding this call, within its phase.
            if (!staged && (flags & CALENDAR_EXEC_PREFETCH_SUCCESSOR) && !boundaries.count &&
                row_count - i > CALENDAR_WINDOW_SIZE) {
                constexpr uint32_t rows_per_line = CALENDAR_PREFETCH_LINE_BYTES / sizeof(CalendarExecutionRow);
                static_assert(2 * rows_per_line < CALENDAR_WINDOW_SIZE);
                auto *next = const_cast<__gm__ CalendarExecutionRow *>(row + 1);
                dc_preload(reinterpret_cast<__gm__ uint64_t *>(next + rows_per_line), 0);
                dc_preload(reinterpret_cast<__gm__ uint64_t *>(next + 2 * rows_per_line), 0);
            }
        }
#endif
        const uint64_t row_begin = percounter_task_event_clock<compact_l2>(cfg);
        const uint32_t row_ordinal = i - phase_begin + 1;
        const uint32_t mix_delta = call_prepared ? next_metadata.mix_delta : load_mix_delta(row, flags);
        constexpr uint16_t non_join_flags =
            CALENDAR_EXEC_FANIN | CALENDAR_EXEC_INPUT_OWNER | CALENDAR_EXEC_INPUT_FOLLOWER;
        const bool joined = mix_delta != 0 && (flags & non_join_flags) == 0;
        const uint32_t compact_join = joined && (mix_delta & CALENDAR_JOIN_TAG) != 0 ? mix_delta : 0;
        const auto *join =
            joined && !compact_join ? reinterpret_cast<const __gm__ CalendarLocalJoin *>(image + mix_delta) : nullptr;
        uint32_t leader_flags = 0;
        if (joined) {
            leader_flags = compact_join ?
                               ((compact_join & CALENDAR_JOIN_TAG) - 1) |
                                   ((compact_join & CALENDAR_JOIN_RELEASE) ? CALENDAR_JOIN_RELEASE_ONLY : 0U) :
                               join->leader_lane;
            const uint32_t lane = static_cast<uint32_t>(cfg.cluster_lane);
            if ((leader_flags & CALENDAR_JOIN_RELEASE_ONLY) == 0 && (leader_flags & CALENDAR_JOIN_LANE_MASK) != lane) {
                // Under Scalar tracing this publication is a child of ResolveRow.
                if constexpr (profile_compiled) {
                    if (cfg.scalar != nullptr) ++cfg.scalar->depth;
                }
                percounter_ssbuf_store_release(
                    &cfg.ssbuf->mix.arrive[lane],
                    sequence_base + (PlainCalls || compact_join ? row_ordinal : join->arrive[lane])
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
        if constexpr (!PlainCalls)
            extra = call_prepared ?
                        next_aux :
                        reinterpret_cast<const __gm__ CalendarExecutionExtra *>(image + dispatch->extra_offset);
        // Preparing a successor may overwrite the saved binding before an error is reported.
        const auto row_task_id = [dispatch, extra]() __aicore__ {
            if constexpr (PlainCalls) return dispatch->profile_task_id;
            return extra->task_id;
        };
        bool deferred = false;
        const uint64_t done_add_cmd = (flags & CALENDAR_EXEC_BARRIER_ONLY_COMPLETION) != 0 ? 0 :
                                      call_prepared                                        ? next_done :
                                                                                             dispatch->done_add_cmd;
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
            if (compact_l2 || cfg.profile_level == 2) {
                cfg.profile_row_begin = row_begin;
                cfg.profile_row_index = i;
                cfg.profile_wait = {};
                cfg.profile_completion_event = 0;
            }
        }
        __gm__ CalendarTiming *sample = nullptr;
        __gm__ CalendarPmuCell *measurement = nullptr;
        if constexpr (full_diagnostics) {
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
            const uint64_t bind_begin = percounter_l2_begin<compact_l2>(cfg);
            const bool bound = percounter_prepare_kernel_call<full_diagnostics, PlainCalls>(
                cfg, *dispatch, extra, block, blocks, flags, entry, call, prefetched_entry, arguments_prefetched
            );
            percounter_l2_interval<compact_l2>(cfg, PercounterTaskEventKind::HandoffLoadBinding, entry, bind_begin);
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
        // Read-only prefetch follows the business rows across already-bound
        // boundaries, stopping before a Graph entry until its SyncAll acquires readiness.
        const auto *row_end = rows + row_count;
        const auto *prefetch_next = row + 1;
        if (__builtin_expect(next_boundary, false)) {
            while (prefetch_next != row_end && calendar_row_is_sync_all(prefetch_next->flags) &&
                   !calendar_row_is_graph_entry_sync(prefetch_next->flags))
                ++prefetch_next;
        }
        const bool has_prefetch_successor =
            !staged && prefetch_next != row_end && !calendar_row_is_sync_all(prefetch_next->flags);
#endif
#if defined(__CCE_AICORE__)
        // A completion barrier already advances binding of the next row.
        // Otherwise overlap its instruction fetch with this row's wait and call.
        if (stage_next && staged) {
            // This row has an input observation, so it cannot have been
            // folded into a window. Consume the staged calls on the next row.
            early_count = staged;
        } else if (!has_barrier && !special_dispatch && !task_timing && has_prefetch_successor &&
                   (flags & CALENDAR_EXEC_PREFETCH_SUCCESSOR) != 0) {
            // Non-boundary plain lanes execute every row once. Discover
            // the window only when it will be the next thing consumed.
            if constexpr (PlainCalls) {
                if (!boundaries.count && (wait_count || (flags & CALENDAR_EXEC_INPUT_FOLLOWER))) {
                    bool ignored = false;
                    early_count = percounter_prefetch_window<compact_l2>(
                        cfg, row + 1, row_count - i - 1, dispatch_base, boundaries, ignored, 1
                    );
                }
            }
            const auto *next = prefetch_next;
            const auto *next_dispatch = reinterpret_cast<const __gm__ CalendarDispatch *>(
                dispatch_base + calendar_dispatch_offset(next->dispatch_and_barriers)
            );
#if defined(__DAV_VEC__)
            auto *line = reinterpret_cast<__gm__ uint64_t *>(const_cast<__gm__ CalendarDispatch *>(next_dispatch));
            dc_preload(line, 0);
#endif
            const uint64_t function = next_dispatch->kernel_entry;
            if (function != 0) {
                if (reinterpret_cast<PercounterKernelFunc>(function) != call.kernel)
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
                    const auto *next_dispatch = reinterpret_cast<const __gm__ CalendarDispatch *>(line);
                    if ((flags & CALENDAR_EXEC_PREFETCH_SUCCESSOR) != 0) {
                        if (const uint64_t function = next_dispatch->kernel_entry; function != 0) {
                            if (reinterpret_cast<PercounterKernelFunc>(function) != call.kernel)
                                percounter_preload_calendar_entry(function);
                            successor_prefetched_entry = function;
                        }
                    }
                    successor_arguments_prefetched = percounter_prefetch_calendar_arguments(*next_dispatch);
                }
            }
        }
#endif
#if defined(__DAV_VEC__)
        // In a plain run with no separate exit or DONE, the next MIX
        // arrival is the first publication after the output fence. Use
        // the successor tag already touched by the lookahead.
        bool next_mix = false;
        if constexpr (PlainCalls) {
            if (early_count && barrier_only && !has_barrier && has_successor && cfg.barrier_count) {
                const auto tag = staged ? batches[selected].calls[0].barriers() : row[1].dispatch_and_barriers;
                next_mix =
                    !(tag & CALENDAR_MIX_PREFIX) &&
                    calendar_decode_barrier(tag & CALENDAR_BARRIER_TAG_MASK, false, true) == CalendarBarrierKind::Mix;
            }
        }
#endif
        bool acquire_at_launch = pending_mix_release;
        pending_mix_release = false;
        // Timing slots are enabled across the run. An untimed phase can
        // still contain a required receive even if another phase is timed.
        if ((flags & CALENDAR_EXEC_BARRIER_RECEIVE) != 0 && cfg.barrier_count != 0) {
            uint64_t barrier_begin = percounter_l2_begin<compact_l2>(cfg);
            const auto prefix_kind = percounter_calendar_prefix(dispatch_and_barriers, cube);
            const bool prefix = (dispatch_and_barriers & CALENDAR_MIX_PREFIX) != 0;
            const auto entry_kind =
                calendar_decode_barrier(dispatch_and_barriers & CALENDAR_BARRIER_TAG_MASK, cube, true);
            const bool preissued = signaled_entry != CalendarBarrierKind::None;
            if (preissued) {
                percounter_wait_calendar_barrier(signaled_entry);
                signaled_entry = CalendarBarrierKind::None;
            } else if (!percounter_advance_calendar_barrier(
                           cfg, prefix ? prefix_kind : entry_kind, row_task_id(), blocks
                       )) {
                return false;
            }
            if (prefix) {
                percounter_publish_barrier_progress(
                    cfg, prefix_kind, CALENDAR_RELAY_PREFIX_SLOT, sequence_base + row_ordinal,
                    (flags & CALENDAR_ROW_AUX) ? percounter_collect_role(row) : 0
                );
                percounter_confirm_l2_wait(cfg, barrier_begin, PercounterWaitSource::HardwareBarrier);
                percounter_l2_interval<compact_l2>(
                    cfg, PercounterTaskEventKind::HandoffWaitBarrier, entry, barrier_begin
                );
                barrier_begin = percounter_l2_begin<compact_l2>(cfg);
                if (!percounter_advance_calendar_barrier(cfg, entry_kind, row_task_id(), blocks)) return false;
            }
            percounter_publish_barrier_progress(
                cfg, entry_kind, CALENDAR_RELAY_ENTRY_SLOT, sequence_base + row_ordinal,
                (flags & CALENDAR_ROW_AUX) ? percounter_collect_role(row) : 0
            );
            // The row already carries the exact interval for a single HWTS wait.
            // With another input check, retain the separate HWTS event as well.
            if (compact_l2 && !prefix && wait_count == 0 && !joined &&
                (flags & (CALENDAR_EXEC_INPUT_FOLLOWER | CALENDAR_EXEC_FANIN)) == 0 && !acquire_at_launch) {
                cfg.profile_wait = {
                    barrier_begin, get_sys_cnt_aicore(),
                    static_cast<uint32_t>(
                        preissued ? PercounterWaitSource::WaitCalendarBarrier :
                                    PercounterWaitSource::AdvanceCalendarBarrier
                    )
                };
            } else {
                percounter_confirm_l2_wait(cfg, barrier_begin, PercounterWaitSource::HardwareBarrier);
                percounter_l2_interval<compact_l2>(
                    cfg, PercounterTaskEventKind::HandoffWaitBarrier, entry, barrier_begin
                );
            }
        }
        bool pending_wave_defer = false;
        if constexpr (CheckDefer) {
            if (cfg.barrier_count != 0 &&
                (!joined || (leader_flags & CALENDAR_JOIN_LANE_MASK) == static_cast<uint32_t>(cfg.cluster_lane))) {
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
            return reinterpret_cast<const __gm__ CalendarWait *>(image + dispatch->waits_offset);
        };
        const uint32_t slot = mix_delta >> CALENDAR_RELAY_SLOT_SHIFT;
        if ((flags & CALENDAR_EXEC_INPUT_FOLLOWER) != 0 && (cube || slot == CALENDAR_RELAY_EXIT_SLOT)) {
            const uint32_t position = mix_delta & ((1U << CALENDAR_RELAY_SLOT_SHIFT) - 1);
            if (slot > CALENDAR_RELAY_EXIT_SLOT || wait_count || !position) {
                percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, percounter_order_task_id(entry));
                return false;
            }
            const auto *progress = cube ? &cfg.ssbuf->vector_progress[slot] : &cfg.ssbuf->cube_exit;
            const uint64_t begin = percounter_l2_clock();
            if (!percounter_calendar_wait(cfg, [&]() __aicore__ {
                    return percounter_ssbuf_load_field(progress) >= sequence_base + position;
                }))
                return false;
            percounter_confirm_l2_wait(
                cfg, begin, cube ? PercounterWaitSource::VectorProgress : PercounterWaitSource::CubeProgress
            );
        } else if ((flags & CALENDAR_EXEC_INPUT_FOLLOWER) != 0) {
            if (wait_count != 0) {
                percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, percounter_order_task_id(entry));
                return false;
            }
            const uint32_t sequence = sequence_base + mix_delta;
            const bool ready =
                (flags & CALENDAR_EXEC_FANIN) != 0 ?
                    percounter_calendar_wait_cluster_input<true>(cfg, wait_table, sequence, entry) :
                    percounter_calendar_wait_cluster_input<false, CheckDefer>(cfg, wait_table, sequence, entry);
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
        } else if (joined || wait_count != 0) {
            if constexpr (!CheckDefer) {
                // Local progress only delays the first read. The original
                // counter still proves completion of all producer blocks.
                if (!cube && (flags & CALENDAR_EXEC_INPUT_OWNER) != 0 && mix_delta != 0 &&
                    !percounter_wait_cube_progress(cfg, sequence_base + mix_delta, entry))
                    return false;
            }
            const auto *waits = wait_count == 0 ? nullptr : wait_table();
            if (!percounter_calendar_enter<PlainCalls>(
                    cfg, join, waits, wait_count, sequence_base, row_ordinal, leader_flags, compact_join, blocks, sync,
                    entry, flags, pending_wave_defer, inputs_ordered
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
        const auto signal_home_progress = [&]() __aicore__ {
#if defined(__CCE_AICORE__) && defined(__DAV_CUBE__)
            if ((flags & CALENDAR_EXEC_INPUT_FOLLOWER) && (row->mix_delta & CALENDAR_ROW_COLLECT))
                set_intra_block(PIPE_FIX, CALENDAR_CUBE_TO_VECTOR);
#endif
            if constexpr (!CheckDefer) {
                // Only this Cube writes its monotonically increasing arrival token.
                if (cube && (dispatch_and_barriers & CALENDAR_CUBE_PROGRESS) != 0)
                    percounter_ssbuf_store_field(&cfg.ssbuf->cube_progress, sequence_base + row_ordinal);
            }
        };
        const auto publish_completion = [&](bool at_kernel_return) __aicore__ {
            ProfileScope profile_scope(cfg.scalar, ProfilePhase::Complete, entry);
            percounter_calendar_add(done_add_cmd);
            signal_home_progress();
            const uint64_t issued = percounter_task_event_clock<compact_l2>(cfg);
            if constexpr (TaskProfileCompilation<>::enabled) {
                if (compact_l2 || cfg.profile_level == 2) {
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
            const bool issue_sync_all =
                next_boundary && !has_barrier && i + 1 < row_count && boundaries.can_preissue(row[1]);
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
#if defined(__DAV_VEC__)
                } else if (next_mix) {
                    signaled_entry = CalendarBarrierKind::Mix;
                    percounter_signal_calendar_barrier(signaled_entry);
#endif
                }
#endif
                if (!credited) publish_completion(true);
                else if constexpr (ClaimedRows) {
                    // The helper issued DONE. Only the home lane can release its own cluster's waiters.
                    signal_home_progress();
                }
                credited = true;
                // Keep the L2 stores out of the interval from kernel return
                // to the hardware signal. The ordinary tail acquires it below.
                if constexpr (compact_l2) {
                    if (has_barrier && !completion_signaled) {
                        const auto kind = completion_barrier();
                        if (kind != CalendarBarrierKind::None) {
                            const auto begin = get_sys_cnt_aicore();
                            percounter_signal_calendar_barrier(kind);
                            percounter_l2_interval<true>(
                                cfg, PercounterTaskEventKind::HandoffSignalBarrier, entry, begin
                            );
                            completion_signaled = true;
                        }
                    }
                }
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
                const uint64_t begin = percounter_l2_begin<compact_l2>(cfg);
                percounter_wait_calendar_barrier(CalendarBarrierKind::Mix);
                percounter_confirm_l2_wait(cfg, begin, PercounterWaitSource::WaitCalendarBarrier);
                if constexpr (TaskProfileCompilation<>::enabled) {
                    if (cfg.profile_wait.detail != static_cast<uint32_t>(PercounterWaitSource::WaitCalendarBarrier))
                        percounter_l2_interval<compact_l2>(
                            cfg, PercounterTaskEventKind::HandoffWaitBarrier, entry, begin
                        );
                }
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
            if (execute_here && !percounter_run_task<RecordDiagnostics, compact_l2>(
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
                const auto begin = percounter_l2_begin<compact_l2>(cfg);
                percounter_signal_calendar_barrier(kind);
                percounter_l2_interval<compact_l2>(cfg, PercounterTaskEventKind::HandoffSignalBarrier, entry, begin);
            }
            // Keep the handoff to any other core type on the critical path.
            const bool can_prepare = calendar_can_prepare_successor(kind);
            // An ordinary exit followed by a new hardware entry can
            // signal it before binding a window. Preparing a single call
            // instead would carry the interpreter into the subsequent run.
            bool resume_window = false;
#if defined(__CCE_AICORE__)
            if constexpr (PlainCalls) {
                resume_window = has_successor && !staged && calendar_resume_window(kind, cube, row[1]);
            }
#endif
            const bool bound =
                !can_prepare || !has_successor || args_dump || resume_window || prepare_successor(row + 1);
#if !defined(__DAV_CUBE__)
            const bool ordinary_lane =
                PlainCalls || (RecordDiagnostics && !CheckDefer && !args_dump && !task_timing && sample == nullptr &&
                               measurement == nullptr && (lane.flags & CALENDAR_LANE_PLAIN_CALLS) != 0);
            pending_mix_release = kind == CalendarBarrierKind::Mix &&
                                  (ordinary_lane || (flags & CALENDAR_EXEC_BARRIER_RECEIVE) != 0) &&
                                  successor_has_no_input_wait();
#else
            if constexpr (PlainCalls) {
                pending_mix_release = kind == CalendarBarrierKind::Mix && successor_has_no_input_wait();
            }
#endif
            if (!pending_mix_release) {
                const auto begin = percounter_l2_begin<compact_l2>(cfg);
                percounter_wait_calendar_barrier(kind);
                percounter_publish_barrier_progress(
                    cfg, kind, CALENDAR_RELAY_EXIT_SLOT, sequence_base + row_ordinal,
                    (flags & CALENDAR_ROW_AUX) ? percounter_collect_role(row) : 0
                );
                percounter_l2_interval<compact_l2>(cfg, PercounterTaskEventKind::HandoffWaitBarrier, entry, begin);
            }
            if (!bound) return false;
        }
#if !defined(__CPU_SIM)
        if (signaled_entry == CalendarBarrierKind::None && cfg.barrier_count != 0 && !task_timing && !args_dump &&
            has_successor) {
            const auto *next = row + 1;
            const bool inspect_entry = call_prepared ? (next_metadata.flags & CALENDAR_EXEC_BARRIER_RECEIVE) != 0 :
                                       PlainCalls    ? (flags & CALENDAR_EXEC_PREFETCH_SUCCESSOR) != 0 :
                                                       (next->flags & CALENDAR_EXEC_BARRIER_RECEIVE) != 0;
            if (inspect_entry) {
                const uint32_t tagged =
                    call_prepared ? next_metadata.dispatch_and_barriers : next->dispatch_and_barriers;
                const auto kind = calendar_decode_barrier(tagged & CALENDAR_BARRIER_TAG_MASK, cube, true);
                if (kind != CalendarBarrierKind::None) {
                    signaled_entry = (tagged & CALENDAR_MIX_PREFIX) ? percounter_calendar_prefix(tagged, cube) : kind;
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
        if constexpr (full_diagnostics) percounter_commit_task_timing(cfg);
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
            // EXIT can arrive while another lane is scanning a pool whose tickets are all settled.
            // Stop lending, but still perform this lane's normal exit waits and retirement.
            constexpr uint32_t chunk_size = 16;
            uint64_t last_poll = get_sys_cnt_aicore() - PERCOUNTER_EXIT_POLL_CYCLES;
            for (uint32_t left = pool->row_count; left && !percounter_exit_signalled(cfg, last_poll);) {
                uint32_t count = pool->row_count - cursor;
                if (count > left) count = left;
                if (count > chunk_size) count = chunk_size;
                if (!percounter_calendar_help_range(cfg, image, bytes, *pool, cursor, count)) return false;
                left -= count;
                cursor += count;
                if (cursor == pool->row_count) cursor = 0;
            }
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
    CalendarSyncState boundaries{calendar->boundary_count};
    // A single Graph still requires lane retirement credits even without a SyncAll.
    uint64_t credit = 0;
    if (calendar->graph_order_offset != 0) {
        if (calendar->initial_graph_invocation != 0) boundaries.graphs_entered = 1;
        credit = percounter_soc_sram_add_address(calendar->progress_notify);
        if (worker + 1 == workers) boundaries.boundary_credit = credit;
    }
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
        if constexpr (TaskProfileCompilation<>::enabled && !check_defer) {
            // Keep synchronous L2 lanes on the same argument-prefetch and
            // inline-wait path as L0 while collecting all row milestones.
            if (lane.diagnostics_offset == 0 && cfg.pmu_reg_base == 0 && cfg.task_timing_slots == nullptr &&
                !cfg.args_dump_enabled &&
                percounter_can_write_plain_l2(cfg, lane.row_count, get_aicore_profiling_flag()) &&
                (lane.flags & CALENDAR_LANE_PLAIN_CALLS) != 0) {
                cfg.profile_buffer->window_l2 = 1;
                return percounter_calendar_execute_lane<false, true, true>(cfg, image, bytes, lane, boundaries);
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
