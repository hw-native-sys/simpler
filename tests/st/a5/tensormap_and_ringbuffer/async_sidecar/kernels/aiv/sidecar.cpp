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

#include "aicore/sidecar_device_a5.h"
#include "common/platform_config.h"
#include "tensor.h"

namespace {

constexpr uint32_t kCapacity = 263;
constexpr uint64_t kTimeout = PLATFORM_PROF_SYS_CNT_FREQ * 2;
constexpr uint64_t kTimeoutTest = PLATFORM_PROF_SYS_CNT_FREQ / 20;
constexpr uint32_t kOpcodeBase = 0xa5120000;
constexpr uint32_t kErrorPeriod = 19;
enum class TestMode : uint64_t { LOOP, TIMEOUT, CANCEL, EARLY_EXIT };

__aicore__ uint32_t length(uint64_t sequence) { return kCapacity - (sequence % 149); }
__aicore__ uint8_t request_byte(uint64_t sequence, uint32_t byte) {
    return static_cast<uint8_t>(37 * sequence + 11 * byte + (byte >> 3));
}
__aicore__ uint8_t reply_byte(uint64_t sequence, uint32_t byte) {
    return request_byte(sequence, length(sequence) - 1 - byte) ^ 0xc7;
}

__aicore__ void record(
    __gm__ uint64_t *out, uint64_t stage, uint64_t sequence, uint64_t detail, uint64_t elapsed, uint64_t round_ticks = 0
) {
    out[0] = stage;
    out[1] = sequence;
    out[2] = detail;
    out[3] = elapsed;
    out[4] = round_ticks;
    dcci(out, SINGLE_CACHE_LINE, CACHELINE_OUT);
    dsb(DSB_DDR);
}
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    auto *ring_tensor = reinterpret_cast<__gm__ Tensor *>(args[0]);
    auto *result = reinterpret_cast<__gm__ Tensor *>(args[1]);
    auto *base = reinterpret_cast<__gm__ uint64_t *>(ring_tensor->buffer.addr);
    auto *out = reinterpret_cast<__gm__ uint64_t *>(result->buffer.addr);
    const uint64_t rounds = args[2];
    const auto mode = static_cast<TestMode>(args[3]);
    simpler::A5SidecarDevice ring{simpler::A5SidecarMemory{base}};
    if (ring.sidecar_open() != SidecarResult::READY) {
        record(out, 1, 0, 0, 0);
        return;
    }
    const auto start = get_sys_cnt();
    uint64_t round_ticks = 0;
    for (uint64_t batch = 1; batch <= rounds; batch += SIDECAR_SLOT_COUNT) {
        SidecarTicket tickets[SIDECAR_SLOT_COUNT];
        uint64_t submitted_at[SIDECAR_SLOT_COUNT];
        uint8_t bytes[kCapacity];
        for (uint32_t slot = 0; slot < SIDECAR_SLOT_COUNT; ++slot) {
            const auto seq = batch + slot;
            for (uint32_t i = 0; i < length(seq); ++i)
                bytes[i] = request_byte(seq, i);
            submitted_at[slot] = get_sys_cnt();
            const auto submitted = ring.sidecar_submit(kOpcodeBase | seq, bytes, length(seq), tickets[slot]);
            if (submitted != SidecarResult::READY || tickets[slot].sequence != seq) {
                record(out, 2, seq, static_cast<uint64_t>(submitted), 0);
                return;
            }
        }
        SidecarTicket extra{};
        if (ring.sidecar_submit(0, nullptr, 0, extra) != SidecarResult::BUSY) {
            record(out, 3, batch, 0, 0);
            return;
        }
        for (const auto ticket : tickets) {
            uint32_t size = 0;
            int32_t status = 0;
            const auto got = ring.sidecar_wait(
                ticket, bytes, kCapacity, size, status, mode == TestMode::TIMEOUT ? kTimeoutTest : kTimeout
            );
            const auto seq = ticket.sequence;
            const int32_t expected_status = seq % kErrorPeriod == 0 ? -73 : 0;
            if (mode == TestMode::TIMEOUT || mode == TestMode::CANCEL) {
                const auto expected = mode == TestMode::TIMEOUT ? SidecarResult::TIMEOUT : SidecarResult::CANCELLED;
                record(out, got == expected ? 0 : 4, seq, static_cast<uint64_t>(got), get_sys_cnt() - start);
                return;
            }
            const auto expected = expected_status ? SidecarResult::FAILED : SidecarResult::READY;
            if (got != expected || size != length(seq) || status != expected_status) {
                record(out, 5, seq, static_cast<uint64_t>(got), 0);
                return;
            }
            for (uint32_t i = 0; i < size; ++i) {
                if (bytes[i] != reply_byte(seq, i)) {
                    record(out, 6, seq, i, 0);
                    return;
                }
            }
            if (mode == TestMode::EARLY_EXIT) {
                record(out, 0, seq, 0, get_sys_cnt() - start);
                return;
            }
            if (ring.sidecar_consume(ticket) != SidecarResult::READY ||
                ring.sidecar_consume(ticket) != SidecarResult::INVALID) {
                record(out, 7, seq, 0, 0);
                return;
            }
            round_ticks += get_sys_cnt() - submitted_at[seq - batch];
        }
    }
    record(out, 0, rounds, 0, get_sys_cnt() - start, round_ticks);
}
