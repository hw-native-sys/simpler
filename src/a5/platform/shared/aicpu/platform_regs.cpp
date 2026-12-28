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
 * @brief AICPU register interface - shared implementation
 *
 * Contains platform-agnostic functions shared across all platforms.
 * Platform-specific read_reg/write_reg are in:
 *   sim/aicpu/inner_platform_regs.cpp    -- sparse_reg_ptr mapping for simulation
 *   onboard/aicpu/inner_platform_regs.cpp -- direct MMIO offset for hardware
 */

#include <atomic>
#include <cstdint>
#include "aicpu/device_time.h"
#include "aicpu/platform_regs.h"
#include "common/memory_barrier.h"
#include "common/platform_config.h"
#include "spin_hint.h"

static uint64_t g_platform_regs = 0;

void set_platform_regs(uint64_t regs) { g_platform_regs = regs; }

uint64_t get_platform_regs() { return g_platform_regs; }

void platform_init_aicore_regs(uint64_t reg_addr) {
    // Initialize task dispatch register to idle state
    write_reg(reg_addr, RegId::DATA_MAIN_BASE, AICPU_IDLE_TASK_ID);
}

void platform_open_aicore_exit_window(uint64_t) {
    // A5 has no separate FAST_PATH enable register. EXIT itself opens the window.
}

void platform_signal_aicore_exit(uint64_t reg_addr) { write_reg(reg_addr, RegId::DATA_MAIN_BASE, AICORE_EXIT_SIGNAL); }

// Timeout is variant-specific (sim wider than onboard) — see
// inner_get_deinit_timeout_ticks declaration in platform_regs.h.
uint64_t platform_aicore_exit_deadline() { return get_sys_cnt_aicpu() + inner_get_deinit_timeout_ticks(); }

void publish_aicore_lifecycle_word(volatile uint32_t *word, uint32_t value) {
    wmb();
    __atomic_store_n(word, value, __ATOMIC_RELEASE);
    // Drain the posted SET before any later publication or release of the lease.
    (void)__atomic_load_n(word, __ATOMIC_RELAXED);
    rmb();
}

void platform_close_aicore_window(uint64_t reg_addr) {
    // Initialize task dispatch register to idle state
    write_reg(reg_addr, RegId::DATA_MAIN_BASE, AICPU_IDLE_TASK_ID);
    // Complete the posted MMIO close. The store retires into the bus's
    // outstanding queue on its early write-ack and is not a device-write
    // completion fence on its own; a load to the same register cannot pass it,
    // so this readback is what drains it. The drain that pairs with this read is
    // the caller's, so several windows share one.
    (void)read_reg(reg_addr, RegId::DATA_MAIN_BASE);
}

int32_t platform_retire_aicore_group(
    const AicoreExitTarget *targets, size_t count, uint64_t deadline, bool *released, AicoreExitReadiness readiness
) {
    // `released` is filled before anything can return, rejection included, so a
    // caller may read it without initializing the buffer. An over-large `count`
    // says nothing about how big that buffer is, so the fill stops at the one
    // size the contract guarantees.
    if (released != nullptr) {
        const size_t reportable = count < PLATFORM_MAX_CORES ? count : PLATFORM_MAX_CORES;
        for (size_t i = 0; i < reportable; ++i)
            released[i] = false;
    }
    if (count > PLATFORM_MAX_CORES || (count != 0 && targets == nullptr)) return -1;
    for (size_t i = 0; i < count; ++i) {
        if (targets[i].reg_addr == 0 || targets[i].teardown == nullptr) return -1;
    }

    // COND can retain a prior launch's EXITED or nonce. Only this physical
    // core writes it; ordinary task tokens cannot use the reserved encodings.
    // The unique retirement owner selects a value different from that actual
    // retained value, so only a response to this request can acknowledge exit.
    uint32_t exit_requests[PLATFORM_MAX_CORES];
    for (size_t i = 0; i < count; ++i) {
        const uint32_t old_cond = static_cast<uint32_t>(read_reg(targets[i].reg_addr, RegId::COND));
        const uint32_t request = old_cond == AICORE_EXIT_NONCE_0 ? AICORE_EXIT_NONCE_1 : AICORE_EXIT_NONCE_0;
        exit_requests[i] = request;
        __atomic_store_n(&targets[i].teardown->exit_request, request, __ATOMIC_RELAXED);
    }
    // The request is Normal memory and EXIT is posted Device memory. Publish
    // every request before any core can observe the EXIT that asks for it.
    wmb();

    // Broadcast to the whole group before waiting on any member, so the cores
    // drain concurrently and a dead core's wait does not serialize behind the
    // cores ahead of it.
    enum class ExitState : uint8_t { WaitingForAck, Acknowledged, WaitingForWriter };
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

    // Poll all targets against the same deadline. A suspended register writer
    // delays EXIT only for its own targets. Its retained COND cannot count as an ACK.
    size_t remaining = count;
    while (remaining != 0) {
        for (size_t i = 0; i < count; ++i) {
            if (state[i] != ExitState::WaitingForAck) {
                if (state[i] == ExitState::Acknowledged) continue;
                if (get_sys_cnt_aicpu() > deadline || !readiness.ready(readiness.context, i)) continue;
                platform_signal_aicore_exit(targets[i].reg_addr);
                wmb();
                state[i] = ExitState::WaitingForAck;
            }
            if (static_cast<uint32_t>(read_reg(targets[i].reg_addr, RegId::COND)) == exit_requests[i]) {
                state[i] = ExitState::Acknowledged;
                --remaining;
            }
        }
        if (remaining == 0 || get_sys_cnt_aicpu() > deadline) break;
    }

    // After all acknowledgements arrive or the deadline expires, close and
    // release only the cores that echoed this round's nonce.
    int32_t rc = 0;
    for (size_t i = 0; i < count; ++i) {
        if (state[i] == ExitState::Acknowledged) {
            platform_close_aicore_window(targets[i].reg_addr);
        } else {
            rc = -1;
        }
    }
    // One drain covers every readback the close pass issued, and it is what
    // orders every store below after the close it belongs to: a dsb blocks every
    // later instruction until it completes.
    rmb();
    for (size_t i = 0; i < count; ++i) {
        if (state[i] == ExitState::Acknowledged) {
            __atomic_store_n(&targets[i].teardown->post_close_release, AICORE_POST_CLOSE_RELEASE, __ATOMIC_RELAXED);
        }
    }
    if (released != nullptr) {
        for (size_t i = 0; i < count; ++i)
            released[i] = state[i] == ExitState::Acknowledged;
    }
    return rc;
}

int32_t platform_retire_calendar_handshake_group(
    const AicoreHandshakeExitTarget *targets, size_t count, uint32_t expected_exit_signal, uint64_t deadline,
    bool *released, AicoreHandshakeRetirePollFn poll_fn, void *poll_context, uint64_t *poll_end_cycle
) {
    if (poll_end_cycle != nullptr) *poll_end_cycle = 0;
    if (released != nullptr) {
        const size_t reportable = count < PLATFORM_MAX_CORES ? count : PLATFORM_MAX_CORES;
        for (size_t i = 0; i < reportable; ++i)
            released[i] = false;
    }
    if (count > PLATFORM_MAX_CORES || (count != 0 && targets == nullptr) || expected_exit_signal == 0) return -1;
    if (count == 0) return 0;
    for (size_t i = 0; i < count; ++i) {
        if (targets[i].retired_lifecycle == nullptr || targets[i].teardown == nullptr) return -1;
    }

    bool acknowledged[PLATFORM_MAX_CORES]{};
    size_t remaining = count;
    while (remaining != 0) {
        for (size_t i = 0; i < count; ++i) {
            if (acknowledged[i]) continue;
            if (__atomic_load_n(targets[i].retired_lifecycle, __ATOMIC_RELAXED) == expected_exit_signal) {
                acknowledged[i] = true;
                if (--remaining == 0) {
                    if (poll_end_cycle != nullptr) *poll_end_cycle = get_sys_cnt_aicpu();
                    break;
                }
            }
        }
        if (remaining == 0) break;
        if (poll_fn != nullptr) deadline = poll_fn(poll_context, remaining, deadline);
        if (deadline != UINT64_MAX) {
            const uint64_t now = get_sys_cnt_aicpu();
            if (now > deadline) {
                if (poll_end_cycle != nullptr) *poll_end_cycle = now;
                break;
            }
        }
        SPIN_WAIT_HINT();
    }
    // Acquire before reading handshake data; release before post_close_release stores.
    std::atomic_thread_fence(std::memory_order_acq_rel);
    rmb();

    int32_t rc = 0;
    for (size_t i = 0; i < count; ++i) {
        if (acknowledged[i]) {
            __atomic_store_n(&targets[i].teardown->post_close_release, expected_exit_signal, __ATOMIC_RELAXED);
        } else {
            rc = -1;
        }
        if (released != nullptr) released[i] = acknowledged[i];
    }
    return rc;
}

uint32_t platform_get_physical_cores_count() {
    return DAV_3510::PLATFORM_MAX_PHYSICAL_CORES * PLATFORM_CORES_PER_BLOCKDIM;
}
