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
/**
 * @file platform_regs.cpp
 * @brief Platform-level register access implementation for AICPU
 *
 * Provides unified interface for:
 * 1. Platform register base address management (set/get_platform_regs)
 * 2. Register read/write operations (volatile MMIO, no barrier)
 * 3. Platform-agnostic AICore register initialization/deinitialization
 *
 * Ordering: read_reg / write_reg emit only the volatile MMIO load/store.
 * The MMIO region is Device-nGnRE (Early-write-ack, no Gathering, no
 * Reordering) — see docs/hardware/mmio-performance.md for the driver
 * source trace. nR orders accesses within the same region; cross
 * Device <-> Normal-cacheable ordering is the caller's responsibility
 * (wmb() before a publishing register write, rmb() after observing a
 * register hand-off bit).
 *
 * Platform Support:
 * - a2a3: MMIO volatile pointer access to real hardware registers
 * - a2a3sim: Volatile pointer access to host-allocated simulated registers
 */

#include <cstdint>
#include "aicpu/platform_regs.h"
#include "aicpu/device_time.h"
#include "common/platform_config.h"
#include "common/memory_barrier.h"
#include "aicore_teardown.h"

static uint64_t g_platform_regs = 0;
static uint64_t g_platform_pmu_reg_addrs = 0;

void set_platform_regs(uint64_t regs) { g_platform_regs = regs; }

uint64_t get_platform_regs() { return g_platform_regs; }

void set_platform_pmu_reg_addrs(uint64_t pmu_regs) { g_platform_pmu_reg_addrs = pmu_regs; }

uint64_t get_platform_pmu_reg_addrs() { return g_platform_pmu_reg_addrs; }

volatile uint32_t *get_reg_ptr(uint64_t reg_base_addr, RegId reg) {
    return reinterpret_cast<volatile uint32_t *>(reg_base_addr + reg_offset(reg));
}

uint64_t read_reg(uint64_t reg_base_addr, RegId reg) {
    return static_cast<uint64_t>(reg_load_acquire(get_reg_ptr(reg_base_addr, reg)));
}

void platform_init_aicore_regs(uint64_t reg_addr) {
    // Both a2a3 and a2a3sim require fast path control to be enabled before use
    write_reg(reg_addr, RegId::FAST_PATH_ENABLE, REG_SPR_FAST_PATH_OPEN);

    // Initialize task dispatch register to idle state
    write_reg(reg_addr, RegId::DATA_MAIN_BASE, AICPU_IDLE_TASK_ID);
}

void platform_open_aicore_exit_window(uint64_t reg_addr) {
    write_reg(reg_addr, RegId::FAST_PATH_ENABLE, REG_SPR_FAST_PATH_OPEN);
}

void platform_signal_aicore_exit(uint64_t reg_addr) { write_reg(reg_addr, RegId::DATA_MAIN_BASE, AICORE_EXIT_SIGNAL); }

uint64_t platform_aicore_exit_deadline() { return get_sys_cnt_aicpu() + inner_get_deinit_timeout_ticks(); }

namespace {
enum class ExitState : uint8_t { WaitingForAck, Acknowledged, WaitingForWriter, TimedOut };

inline uint64_t read_ordered_sys_cnt_aicpu() {
    // Order prior MMIO readbacks, shared-state reads, and enrollment callbacks
    // ahead of CNTVCT_EL0, which AArch64 may execute speculatively.
    rmb();
#if defined(__aarch64__)
    __asm__ __volatile__("isb" ::: "memory");
#endif
    return get_sys_cnt_aicpu();
}

__attribute__((noinline, cold)) bool
prepare_exit_requests(const AicoreExitTarget *targets, size_t count, uint32_t *exit_requests) {
    bool wrote_exit_request = false;
    for (size_t i = 0; i < count; ++i) {
        if (targets[i].exit_ack != nullptr) continue;
        const uint32_t old_cond = static_cast<uint32_t>(read_reg(targets[i].reg_addr, RegId::COND));
        const uint32_t request = old_cond == AICORE_EXIT_NONCE_0 ? AICORE_EXIT_NONCE_1 : AICORE_EXIT_NONCE_0;
        exit_requests[i] = request;
        __atomic_store_n(&targets[i].teardown->exit_request, request, __ATOMIC_RELAXED);
        wrote_exit_request = true;
    }
    // The request is Normal memory and EXIT is posted Device memory. Publish
    // every request before any core can observe the EXIT that asks for it.
    if (wrote_exit_request) wmb();
    return wrote_exit_request;
}

__attribute__((noinline, cold)) size_t enroll_additional_targets(
    const AicoreExitEnrollment &enroll, AicoreExitTarget *targets, size_t cur_count, bool closing,
    AicoreExitEnrollOut &out, bool &invalid_add
) {
    if (enroll.poll == nullptr) return 0;
    const size_t max_add = enroll.capacity - cur_count;
    const size_t added = enroll.poll(enroll.context, targets, cur_count, max_add, closing, &out);
    if (added == 0) return 0;
    if (added > max_add) {
        invalid_add = true;
        return 0;
    }
    for (size_t i = cur_count; i < cur_count + added; ++i) {
        if (targets[i].reg_addr == 0 || targets[i].teardown == nullptr || targets[i].exit_ack == nullptr) {
            invalid_add = true;
            return 0;
        }
    }
    for (size_t i = cur_count; i < cur_count + added; ++i) {
        platform_signal_aicore_exit(targets[i].reg_addr);
    }
    wmb();
    return added;
}

struct DynamicEnrollLoopState {
    const AicoreExitTarget *targets;
    const AicoreExitEnrollment &enroll;
    uint64_t initial_deadline;
    uint64_t *target_deadlines;
    size_t &count;
    size_t &live_remaining;
    uint64_t &min_live_deadline;
    bool &any_expired;
    bool &enroll_closed;
    bool &invalid_add;
};

struct WaitAllEnrollOps {
    ExitState *state;
    bool is_live(size_t i) const { return state[i] == ExitState::WaitingForAck; }
    void mark_acked(size_t i) const { state[i] = ExitState::Acknowledged; }
    void mark_timed_out(size_t i) const { state[i] = ExitState::TimedOut; }
    void init_added(size_t i) const { state[i] = ExitState::WaitingForAck; }
    void disable_wave() const {}
    void record_wave(size_t, uint8_t *, size_t &) const {}
};

struct WaveEnrollOps {
    bool *acked;
    bool *expired;
    bool &allow_wave_close;
    bool is_live(size_t i) const { return !acked[i] && !expired[i]; }
    void mark_acked(size_t i) const { acked[i] = true; }
    void mark_timed_out(size_t i) const { expired[i] = true; }
    void init_added(size_t) const {}
    void disable_wave() const { allow_wave_close = false; }
    void record_wave(size_t idx, uint8_t *wave, size_t &wave_count) const {
        if (!allow_wave_close) return;
        wave[wave_count++] = static_cast<uint8_t>(idx);
    }
};

enum class AckAcceptResult : uint8_t { Accepted, ExpiredTargetOnly, ExpiredFixedBatch };

template <typename Ops>
__attribute__((noinline, cold)) uint64_t expire_overdue_targets(
    const Ops &ops, size_t count, uint64_t now, const uint64_t *target_deadlines, size_t &live_remaining,
    bool &newly_expired
) {
    uint64_t next_min = UINT64_MAX;
    for (size_t i = 0; i < count; ++i) {
        if (!ops.is_live(i)) continue;
        if (now > target_deadlines[i]) {
            ops.mark_timed_out(i);
            --live_remaining;
            newly_expired = true;
        } else if (target_deadlines[i] < next_min) {
            next_min = target_deadlines[i];
        }
    }
    return next_min;
}

template <typename Ops>
__attribute__((noinline, cold)) bool enroll_once_and_expire(const Ops &ops, DynamicEnrollLoopState &st, bool closing) {
    AicoreExitEnrollOut out{st.initial_deadline, false, false};
    const size_t added =
        enroll_additional_targets(st.enroll, st.enroll.targets, st.count, closing, out, st.invalid_add);
    if (out.stop_wave_close) ops.disable_wave();
    if (out.stop_enroll) st.enroll_closed = true;
    if (added != 0) {
        for (size_t k = 0; k < added; ++k) {
            ops.init_added(st.count + k);
            st.target_deadlines[st.count + k] = out.added_deadline;
        }
        st.count += added;
        st.live_remaining += added;
        if (out.added_deadline < st.min_live_deadline) st.min_live_deadline = out.added_deadline;
    }
    if (st.min_live_deadline != UINT64_MAX) {
        const uint64_t post_now = read_ordered_sys_cnt_aicpu();
        if (post_now > st.min_live_deadline) {
            bool post_expired = false;
            st.min_live_deadline =
                expire_overdue_targets(ops, st.count, post_now, st.target_deadlines, st.live_remaining, post_expired);
            if (post_expired) {
                st.any_expired = true;
                return true;
            }
        }
    }
    return false;
}

template <typename Ops>
__attribute__((noinline, cold)) bool step_dynamic_enrollment(const Ops &ops, DynamicEnrollLoopState &st, uint64_t now) {
    if (now > st.min_live_deadline) {
        bool newly_expired = false;
        st.min_live_deadline =
            expire_overdue_targets(ops, st.count, now, st.target_deadlines, st.live_remaining, newly_expired);
        if (newly_expired) {
            st.any_expired = true;
            if (!st.enroll_closed && !st.invalid_add) {
                st.enroll_closed = true;
                (void)enroll_once_and_expire(ops, st, true);
            }
        }
        if (st.live_remaining == 0) return false;
        if (st.enroll_closed) return true;
    }
    if (!st.enroll_closed && !st.invalid_add) {
        if (enroll_once_and_expire(ops, st, false)) {
            if (!st.enroll_closed && !st.invalid_add) {
                st.enroll_closed = true;
                (void)enroll_once_and_expire(ops, st, true);
            }
        }
    }
    return st.live_remaining != 0;
}

template <typename Ops>
inline AckAcceptResult accept_observed_ack(
    const Ops &ops, DynamicEnrollLoopState &st, size_t idx, bool first_sweep, bool has_enroll, uint8_t *wave,
    size_t &wave_count, uint64_t &expiry_now
) {
    if (first_sweep) {
        ops.mark_acked(idx);
        --st.live_remaining;
        ops.record_wave(idx, wave, wave_count);
        return AckAcceptResult::Accepted;
    }
    const uint64_t ack_now = read_ordered_sys_cnt_aicpu();
    const uint64_t target_deadline = has_enroll ? st.target_deadlines[idx] : st.initial_deadline;
    if (ack_now <= target_deadline) {
        ops.mark_acked(idx);
        --st.live_remaining;
        ops.record_wave(idx, wave, wave_count);
        return AckAcceptResult::Accepted;
    }
    st.any_expired = true;
    if (!has_enroll) {
        return AckAcceptResult::ExpiredFixedBatch;
    }
    ops.mark_timed_out(idx);
    --st.live_remaining;
    if (ack_now > expiry_now) expiry_now = ack_now;
    return AckAcceptResult::ExpiredTargetOnly;
}

template <typename Ops>
__attribute__((noinline, cold)) void
finalize_enrolled_sweep_expiry(const Ops &ops, DynamicEnrollLoopState &st, uint64_t expiry_now) {
    bool extra_expired = false;
    st.min_live_deadline =
        expire_overdue_targets(ops, st.count, expiry_now, st.target_deadlines, st.live_remaining, extra_expired);
    if (!st.enroll_closed && !st.invalid_add) {
        st.enroll_closed = true;
        (void)enroll_once_and_expire(ops, st, true);
    }
}

__attribute__((noinline, cold)) void
close_unclosed_acked_targets(const AicoreExitTarget *targets, const bool *acked, const bool *closed, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (!acked[i] || closed[i]) continue;
        write_reg(targets[i].reg_addr, RegId::DATA_MAIN_BASE, AICPU_IDLE_TASK_ID);
        write_reg(targets[i].reg_addr, RegId::FAST_PATH_ENABLE, REG_SPR_FAST_PATH_CLOSE);
    }
    for (size_t i = 0; i < count; ++i) {
        if (!acked[i] || closed[i]) continue;
        (void)read_reg(targets[i].reg_addr, RegId::FAST_PATH_ENABLE);
    }
}

__attribute__((noinline, cold)) int32_t retire_aicore_group_wait_all_full(
    const AicoreExitTarget *targets, size_t count, uint64_t deadline, bool *released, AicoreExitReadiness readiness,
    bool has_nonce_target
) {
    uint32_t exit_requests[PLATFORM_MAX_CORES];
    if (has_nonce_target) {
        (void)prepare_exit_requests(targets, count, exit_requests);
    }

    // Broadcast to the whole group before waiting on any member, so the cores
    // drain concurrently and a dead core's wait does not serialize behind the
    // cores ahead of it.
    ExitState state[PLATFORM_MAX_CORES];
    for (size_t i = 0; i < count; ++i) {
        if (readiness.ready && !readiness.ready(readiness.context, i)) {
            state[i] = ExitState::WaitingForWriter;
        } else {
            platform_signal_aicore_exit(targets[i].reg_addr);
            state[i] = ExitState::WaitingForAck;
        }
    }
    wmb();

    // Poll all targets against per-target deadlines. A suspended register writer
    // delays EXIT only for its own targets. Its retained COND cannot count as an ACK.
    const bool has_enroll = (readiness.enroll.poll != nullptr);
    uint64_t target_deadlines[PLATFORM_MAX_CORES];
    if (__builtin_expect(has_enroll, 0)) {
        for (size_t i = 0; i < count; ++i) {
            target_deadlines[i] = deadline;
        }
    }
    size_t live_remaining = count;
    uint64_t min_live_deadline = deadline;
    bool any_expired = false;
    bool enroll_closed = false;
    bool invalid_add = false;
    WaitAllEnrollOps enroll_ops{state};
    DynamicEnrollLoopState enroll_state{targets,        readiness.enroll,  deadline,    target_deadlines, count,
                                        live_remaining, min_live_deadline, any_expired, enroll_closed,    invalid_add};
    // Wait up to `deadline` for all targets to acknowledge. Initial targets get one
    // immediate first-sweep poll; on subsequent sweeps, each newly observed ACK is
    // validated individually at observation time via an ordered counter read before
    // advancing to later targets or closing/releasing.
    bool first_sweep = true;
    size_t unused_wave_count = 0;
    while (live_remaining != 0) {
        bool fixed_batch_expired = false;
        bool enroll_sweep_expired = false;
        uint64_t expiry_now = 0;
        for (size_t i = 0; i < count; ++i) {
            bool newly_signaled = false;
            if (state[i] != ExitState::WaitingForAck) {
                if (state[i] == ExitState::Acknowledged || state[i] == ExitState::TimedOut) continue;
                if (fixed_batch_expired || get_sys_cnt_aicpu() > deadline || !readiness.ready(readiness.context, i)) {
                    continue;
                }
                platform_signal_aicore_exit(targets[i].reg_addr);
                wmb();
                state[i] = ExitState::WaitingForAck;
                newly_signaled = true;
            }
            const bool matches =
                targets[i].exit_ack != nullptr ?
                    __atomic_load_n(targets[i].exit_ack, __ATOMIC_ACQUIRE) == AICORE_EXIT_ACKNOWLEDGED :
                    static_cast<uint32_t>(read_reg(targets[i].reg_addr, RegId::COND)) == exit_requests[i];
            if (matches) {
                const AckAcceptResult res = accept_observed_ack(
                    enroll_ops, enroll_state, i, first_sweep && !newly_signaled, has_enroll, nullptr, unused_wave_count,
                    expiry_now
                );
                if (res == AckAcceptResult::ExpiredFixedBatch) {
                    fixed_batch_expired = true;
                    if (!first_sweep) break;
                }
                if (res == AckAcceptResult::ExpiredTargetOnly) {
                    enroll_sweep_expired = true;
                }
            }
        }
        first_sweep = false;
        if (fixed_batch_expired) break;
        if (enroll_sweep_expired) {
            finalize_enrolled_sweep_expiry(enroll_ops, enroll_state, expiry_now);
        }
        if (live_remaining == 0) break;
        const uint64_t now = get_sys_cnt_aicpu();
        if (!has_enroll || enroll_closed) {
            if (now > min_live_deadline) {
                if (!has_enroll) {
                    any_expired = true;
                    break;
                }
                if (!step_dynamic_enrollment(enroll_ops, enroll_state, now)) {
                    break;
                }
            }
        } else if (!step_dynamic_enrollment(enroll_ops, enroll_state, now)) {
            break;
        }
    }

    // The polling sweep finishes before any acknowledged window closes.
    // The accepted ACKs remain valid; each Core waits for its release and does
    // not write its SPRs or report again.
    int32_t rc = (any_expired || live_remaining != 0 || invalid_add) ? -1 : 0;
    for (size_t i = 0; i < count; ++i) {
        if (state[i] == ExitState::Acknowledged) {
            write_reg(targets[i].reg_addr, RegId::DATA_MAIN_BASE, AICPU_IDLE_TASK_ID);
            write_reg(targets[i].reg_addr, RegId::FAST_PATH_ENABLE, REG_SPR_FAST_PATH_CLOSE);
        } else {
            rc = -1;
        }
    }
    // Each acknowledged window retains its own completion readback before
    // the common drain and release pass. Unacknowledged windows stay open.
    for (size_t i = 0; i < count; ++i) {
        if (state[i] == ExitState::Acknowledged) {
            (void)read_reg(targets[i].reg_addr, RegId::FAST_PATH_ENABLE);
        }
    }
    // One drain covers every readback the close pass issued, and it is what
    // orders every store below after the CLOSE it belongs to: a dsb blocks
    // every later instruction until it completes, so the relaxed stores cannot
    // move ahead of it.
    rmb();
    // An open return gate is only ever paired with a closed window: releasing a
    // core whose window is still open is the ordering violation this protocol
    // exists to prevent. Unreleased cores are reported through `released` so
    // the caller can name them; the host recovery path owns them from here.
    for (size_t i = 0; i < count; ++i) {
        if (state[i] == ExitState::Acknowledged) {
            __atomic_store_n(&targets[i].teardown->post_close_release, AICORE_POST_CLOSE_RELEASE, __ATOMIC_RELAXED);
        }
        if (released != nullptr) released[i] = state[i] == ExitState::Acknowledged;
    }
    if (readiness.enroll.poll != nullptr && readiness.enroll.final_count != nullptr) {
        *readiness.enroll.final_count = count;
    }
    return rc;
}
}  // namespace

int32_t platform_retire_aicore_group(
    const AicoreExitTarget *targets, size_t count, uint64_t deadline, bool *released, AicoreExitReadiness readiness
) {
    // `released` is filled before anything can return, rejection included, so a
    // caller may read it without initializing the buffer. When dynamic enrollment
    // is enabled, the caller's `released` buffer has capacity `enroll.capacity`,
    // never an unvalidated or larger `count`.
    const size_t raw_cap = (readiness.enroll.poll != nullptr) ? readiness.enroll.capacity : count;
    const size_t reportable = raw_cap < PLATFORM_MAX_CORES ? raw_cap : PLATFORM_MAX_CORES;
    if (readiness.enroll.poll != nullptr && readiness.enroll.final_count != nullptr) {
        *readiness.enroll.final_count = count < reportable ? count : reportable;
    }
    if (released != nullptr) {
        for (size_t i = 0; i < reportable; ++i)
            released[i] = false;
    }
    if (count > PLATFORM_MAX_CORES || (count != 0 && targets == nullptr)) return -1;
    if (readiness.enroll.poll != nullptr &&
        (readiness.enroll.targets == nullptr || readiness.enroll.targets != targets ||
         readiness.enroll.capacity < count || readiness.enroll.capacity > PLATFORM_MAX_CORES ||
         readiness.enroll.final_count == nullptr || readiness.ready != nullptr)) {
        return -1;
    }
    for (size_t i = 0; i < count; ++i) {
        if (targets[i].reg_addr == 0 || targets[i].teardown == nullptr) return -1;
    }

    // COND can retain a prior launch's EXITED or nonce. Only this physical
    // core writes it; ordinary task tokens cannot use the reserved encodings.
    // The unique retirement owner selects a value different from that actual
    // retained value, so only a response to this request can acknowledge exit.
    bool has_nonce_target = false;
    for (size_t i = 0; i < count; ++i) {
        if (targets[i].exit_ack == nullptr) {
            has_nonce_target = true;
            break;
        }
    }
    if (readiness.enroll.poll != nullptr && has_nonce_target) return -1;
    if (has_nonce_target || !readiness.wave_close || readiness.ready != nullptr) {
        return retire_aicore_group_wait_all_full(targets, count, deadline, released, readiness, has_nonce_target);
    }

    // On the GM exit_ack fast path with no readiness predicate when wave_close
    // is enabled (normal clean-dispatch shutdown), close and read back each wave
    // of newly acknowledged cores while slower peers drain. `deadline` bounds
    // waiting for unacknowledged cores: non-final waves order close/readbacks
    // ahead of the deadline check before polling remaining cores, while the
    // final wave (`live_remaining == 0`) completes close, trailing drain, and
    // release, returning 0 iff `!any_expired && !invalid_add` (or -1 if an
    // earlier dynamic-enrollment batch expired or failed validation).
    for (size_t i = 0; i < count; ++i) {
        platform_signal_aicore_exit(targets[i].reg_addr);
    }
    wmb();

    static_assert(PLATFORM_MAX_CORES <= 255, "wave index fits in uint8_t");
    bool acked[PLATFORM_MAX_CORES] = {};
    bool expired[PLATFORM_MAX_CORES] = {};
    bool closed[PLATFORM_MAX_CORES] = {};
    uint8_t wave[PLATFORM_MAX_CORES];
    const bool has_enroll = (readiness.enroll.poll != nullptr);
    uint64_t target_deadlines[PLATFORM_MAX_CORES];
    if (__builtin_expect(has_enroll, 0)) {
        for (size_t i = 0; i < count; ++i) {
            target_deadlines[i] = deadline;
        }
    }
    size_t live_remaining = count;
    uint64_t min_live_deadline = deadline;
    bool any_expired = false;
    bool enroll_closed = false;
    bool allow_wave_close = true;
    bool invalid_add = false;
    WaveEnrollOps enroll_ops{acked, expired, allow_wave_close};
    DynamicEnrollLoopState enroll_state{targets,        readiness.enroll,  deadline,    target_deadlines, count,
                                        live_remaining, min_live_deadline, any_expired, enroll_closed,    invalid_add};
    bool first_sweep = true;
    while (live_remaining != 0) {
        size_t wave_count = 0;
        bool fixed_batch_expired = false;
        bool enroll_sweep_expired = false;
        uint64_t expiry_now = 0;
        for (size_t i = 0; i < count; ++i) {
            if (acked[i] || expired[i]) continue;
            if (__atomic_load_n(targets[i].exit_ack, __ATOMIC_ACQUIRE) == AICORE_EXIT_ACKNOWLEDGED) {
                const AckAcceptResult res = accept_observed_ack(
                    enroll_ops, enroll_state, i, first_sweep, has_enroll, wave, wave_count, expiry_now
                );
                if (res == AckAcceptResult::ExpiredFixedBatch) {
                    fixed_batch_expired = true;
                    break;
                }
                if (res == AckAcceptResult::ExpiredTargetOnly) {
                    enroll_sweep_expired = true;
                }
            }
        }
        first_sweep = false;
        if (enroll_sweep_expired) {
            finalize_enrolled_sweep_expiry(enroll_ops, enroll_state, expiry_now);
        }
        const bool did_wave_close = (allow_wave_close && wave_count != 0);
        if (did_wave_close) {
            for (size_t w = 0; w < wave_count; ++w) {
                const uint32_t idx = wave[w];
                closed[idx] = true;
                write_reg(targets[idx].reg_addr, RegId::DATA_MAIN_BASE, AICPU_IDLE_TASK_ID);
                write_reg(targets[idx].reg_addr, RegId::FAST_PATH_ENABLE, REG_SPR_FAST_PATH_CLOSE);
            }
            for (size_t w = 0; w < wave_count; ++w) {
                (void)read_reg(targets[wave[w]].reg_addr, RegId::FAST_PATH_ENABLE);
            }
        }
        if (fixed_batch_expired || live_remaining == 0) break;
        const uint64_t now = did_wave_close ? read_ordered_sys_cnt_aicpu() : get_sys_cnt_aicpu();
        if (!has_enroll || enroll_closed) {
            if (now > min_live_deadline) {
                if (!has_enroll) {
                    any_expired = true;
                    break;
                }
                if (!step_dynamic_enrollment(enroll_ops, enroll_state, now)) {
                    break;
                }
            }
        } else if (!step_dynamic_enrollment(enroll_ops, enroll_state, now)) {
            break;
        }
    }
    if (__builtin_expect(!allow_wave_close || any_expired, 0)) {
        close_unclosed_acked_targets(targets, acked, closed, count);
    }
    rmb();
    const int32_t rc = (!any_expired && live_remaining == 0 && !invalid_add) ? 0 : -1;
    for (size_t i = 0; i < count; ++i) {
        if (acked[i]) {
            __atomic_store_n(&targets[i].teardown->post_close_release, AICORE_POST_CLOSE_RELEASE, __ATOMIC_RELAXED);
        }
        if (released != nullptr) released[i] = acked[i];
    }
    if (readiness.enroll.poll != nullptr && readiness.enroll.final_count != nullptr) {
        *readiness.enroll.final_count = count;
    }
    return rc;
}

uint32_t platform_get_physical_cores_count() {
    return DAV_2201::PLATFORM_MAX_PHYSICAL_CORES * PLATFORM_CORES_PER_BLOCKDIM;
}
