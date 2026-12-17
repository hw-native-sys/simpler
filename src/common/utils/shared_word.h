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

#include <cerrno>
#include <cstddef>
#include <cstdint>

#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <ctime>
#else
#include <chrono>
#endif

namespace simpler::ipc {

// The word is mapped by multiple processes. FUTEX_PRIVATE_FLAG cannot
// wake another process. Callers must recheck after every wake.
inline void wake_word(int32_t *addr) {
#if defined(__linux__)
    (void)::syscall(SYS_futex, addr, FUTEX_WAKE, INT32_MAX, nullptr, nullptr, 0);
#else
    (void)addr;
#endif
}

enum class WaitWordResult : int32_t {
    NO_WAIT = 0,
    VALUE_MISMATCH = 1,
    WOKEN = 2,
    TIMED_OUT = 3,
    INTERRUPTED = 4,
    ERROR = 5,
};

// Blocks until the word at `addr` differs from `expected`, a wake arrives, or
// `timeout_s` elapses. Non-Linux builds have no futex and poll the word until
// the timeout instead.
inline WaitWordResult wait_word(int32_t *addr, int32_t expected, double timeout_s) {
    if (!(timeout_s > 0.0)) return WaitWordResult::NO_WAIT;
#if defined(__linux__)
    struct timespec ts;
    const int64_t timeout_ns = static_cast<int64_t>(timeout_s * 1e9);
    ts.tv_sec = static_cast<time_t>(timeout_ns / 1000000000);
    ts.tv_nsec = static_cast<long>(timeout_ns % 1000000000);
    long rc = ::syscall(SYS_futex, addr, FUTEX_WAIT, expected, &ts, nullptr, 0);
    if (rc == 0) return WaitWordResult::WOKEN;
    if (errno == EAGAIN) return WaitWordResult::VALUE_MISMATCH;
    if (errno == ETIMEDOUT) return WaitWordResult::TIMED_OUT;
    if (errno == EINTR) return WaitWordResult::INTERRUPTED;
    return WaitWordResult::ERROR;
#else
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout_s);
    int32_t value = expected;
    while (std::chrono::steady_clock::now() < deadline) {
        __atomic_load(addr, &value, __ATOMIC_ACQUIRE);
        if (value != expected) return WaitWordResult::VALUE_MISMATCH;
    }
    return WaitWordResult::TIMED_OUT;
#endif
}

}  // namespace simpler::ipc
