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
#ifdef __linux__
        // All participating Cores share one Device process. Recheck cancellation on timeout.
        const timespec timeout{0, 10000000};
        if (syscall(SYS_futex, counter, FUTEX_WAIT_PRIVATE, value, &timeout, nullptr, 0) < 0 && errno != EAGAIN &&
            errno != EINTR && errno != ETIMEDOUT)
            throw std::runtime_error("WSE DMA counter wait failed");
#else
        std::this_thread::yield();
#endif
    }
}

inline void add_counter_bytes(uint32_t *counter, uint32_t bytes) {
    __atomic_fetch_add(counter, bytes, __ATOMIC_RELEASE);
#ifdef __linux__
    // Subscribers may have different thresholds.
    syscall(SYS_futex, counter, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
#endif
}
}  // namespace wse::detail
