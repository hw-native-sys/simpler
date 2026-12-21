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
 * Test-local `profiling_copy` implementation with distinct host and device
 * storage.
 *
 * Takes the place of an arch's `profiling_copy.cpp` at link time, so the
 * collector under test follows the non-SVM path: `alloc_paired_buffer` mallocs
 * a host shadow separate from the device allocation, and every host read of
 * device state goes through a real copy that can fail.
 *
 * The arch stubs a test would otherwise link are no-ops over aliased pointers,
 * which makes both failure branches unreachable — a copy that cannot fail
 * cannot show what the collector does when one does.
 *
 * Failure injection lives here rather than in production: the collector has no
 * flag, environment variable or macro that changes its copy behaviour.
 */

#include "profiling_copy_fault.h"

#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>

#include "host/profiling_copy.h"

namespace copy_fault {
namespace {

std::mutex g_mutex;
std::condition_variable g_copied;
Plan g_plan{};
Counts g_counts{};

}  // namespace

void arm(const Plan &plan) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_plan = plan;
    g_counts = Counts{};
}

void reset() { arm(Plan{}); }

Counts counts() {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_counts;
}

bool wait_for_copy(const std::function<bool(const Counts &)> &ready) {
    std::unique_lock<std::mutex> lock(g_mutex);
    return g_copied.wait_for(lock, std::chrono::seconds(5), [&] {
        return ready(g_counts);
    });
}

int to_device(void *dev_dst, const void *host_src, size_t size) {
    std::unique_lock<std::mutex> lock(g_mutex);
    ++g_counts.to_device_calls;
    if (g_plan.fail_to_device_size != 0 && size == g_plan.fail_to_device_size) {
        ++g_counts.to_device_failures;
        return g_plan.fail_rc;
    }
    std::memcpy(dev_dst, host_src, size);
    g_copied.notify_all();
    auto after_copy = g_plan.after_to_device;
    lock.unlock();
    if (after_copy) after_copy(dev_dst, size);
    return 0;
}

// Real transfer between the separate host shadow and device allocation, except
// for the one size a test armed to fail. A failed copy leaves the destination
// untouched, which is what makes the host shadow's stale contents plausible to
// a reader that ignores the return code.
int from_device(void *host_dst, const void *dev_src, size_t size) {
    std::unique_lock<std::mutex> lock(g_mutex);
    g_counts.from_device_calls++;
    if (g_plan.fail_from_device_size != 0 && size == g_plan.fail_from_device_size) {
        g_counts.from_device_failures++;
        return g_plan.fail_rc;
    }
    std::memcpy(host_dst, dev_src, size);
    g_copied.notify_all();
    auto after_copy = g_plan.after_from_device;
    lock.unlock();
    if (after_copy) after_copy(dev_src, size);
    return 0;
}

}  // namespace copy_fault

int profiling_copy_to_device(volatile void *dev_dst, const void *host_src, size_t size) {
    return copy_fault::to_device(const_cast<void *>(dev_dst), host_src, size);
}

int profiling_copy_from_device(volatile void *host_dst, const volatile void *dev_src, size_t size) {
    return copy_fault::from_device(const_cast<void *>(host_dst), const_cast<const void *>(dev_src), size);
}

std::function<int(void *, const void *, size_t)> profiling_copy_to_device_or_null() {
    return &profiling_copy_to_device_for_ops;
}

std::function<int(void *, const void *, size_t)> profiling_copy_from_device_or_null() {
    return &profiling_copy_from_device_for_ops;
}
