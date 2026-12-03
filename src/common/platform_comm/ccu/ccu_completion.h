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
#include "ccu_native_abi.h"
#include "platform_comm/async/backends/ccu/completion.h"

namespace simpler::ccu {
enum class CompletionPollState : uint8_t { pending, ready, failed, protocol_error };
struct CompletionPollResult {
    CompletionPollState state{CompletionPollState::pending};
    int64_t native_error{};
};

struct EventIo {
    static uint64_t load(uint64_t address) {
        const auto value = *reinterpret_cast<volatile uint64_t *>(address);
#if defined(__aarch64__)
        __asm__ volatile("dsb sy" ::: "memory");
#else
        std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
        return value;
    }
    static void clear(uint64_t address) {
        *reinterpret_cast<volatile uint64_t *>(address) = 0;
#if defined(__aarch64__)
        __asm__ volatile("dsb sy" ::: "memory");
#else
        std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
    }
};

template <typename Io = EventIo>
inline CompletionPollResult poll_completion(uint64_t address, uint64_t mask) {
    struct Adapter {
        uint64_t load_u64(uint64_t addr) const { return Io::load(addr); }
        void store_u64(uint64_t addr, uint64_t value) const {
            if (value == 0) Io::clear(addr);
        }
        uint32_t load_u32(uint64_t) const { return 0; }
        void store_u32(uint64_t, uint32_t) const {}
        void acquire() const {}
        void release() const {}
        void device_barrier() const {}
    } adapter;
    const auto result = simpler::comm::async::ccu::poll(simpler::comm::async::ccu::event_token(address, mask), adapter);
    if (result.state == simpler::comm::async::CompletionPollState::PENDING) return {CompletionPollState::pending, 0};
    if (result.state == simpler::comm::async::CompletionPollState::READY) return {CompletionPollState::ready, 0};
    return {CompletionPollState::protocol_error, 0};
}
}  // namespace simpler::ccu
