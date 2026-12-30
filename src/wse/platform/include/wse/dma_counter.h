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
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <stdexcept>
#include <thread>
#ifdef __linux__
#include <cerrno>
#include <climits>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace wse::detail {
// Wait for a counter change, with periodic cancellation checks by the caller.
inline bool wait_counter_change(
    const uint32_t *counter, uint32_t value, std::chrono::nanoseconds interval = std::chrono::milliseconds(10)
) {
#ifdef __linux__
    const auto ns = interval.count();
    const timespec timeout{static_cast<time_t>(ns / 1000000000), static_cast<long>(ns % 1000000000)};
    return syscall(SYS_futex, counter, FUTEX_WAIT, value, &timeout, nullptr, 0) == 0 || errno == EAGAIN ||
           errno == EINTR || errno == ETIMEDOUT;
#else
    (void)counter;
    (void)value;
    (void)interval;
    std::this_thread::yield();
    return true;
#endif
}

inline void wait_counter(
    const uint32_t *counter, uint32_t threshold, const std::atomic<bool> &failed,
    std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::time_point::max()
) {
    for (;;) {
        const auto value = __atomic_load_n(counter, __ATOMIC_ACQUIRE);
        if (value >= threshold) return;
        if (failed.load(std::memory_order_acquire)) throw std::runtime_error("WSE DMA counter wait cancelled");
        if (deadline != std::chrono::steady_clock::time_point::max() && std::chrono::steady_clock::now() >= deadline) {
            char message[96];
            std::snprintf(
                message, sizeof(message), "WSE DMA counter wait timed out: arrived=%u expected=%u", value, threshold
            );
            throw std::runtime_error(message);
        }
        // Shared SRAM counters can be updated by another Device process. Recheck cancellation on timeout.
        if (!wait_counter_change(counter, value)) throw std::runtime_error("WSE DMA counter wait failed");
    }
}

inline void add_counter_bytes(uint32_t *counter, uint32_t bytes) {
    __atomic_fetch_add(counter, bytes, __ATOMIC_RELEASE);
#ifdef __linux__
    // Subscribers may have different thresholds.
    syscall(SYS_futex, counter, FUTEX_WAKE, INT_MAX, nullptr, nullptr, 0);
#endif
}
}  // namespace wse::detail
