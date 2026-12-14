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

#include <cstdlib>
#include <cstddef>
#include <cstdint>

#include <new>
#include <type_traits>

#include <gtest/gtest.h>

#include "host/memory_allocator.h"
#include "host/reported_pool.h"

namespace {
thread_local int allocation_countdown = -1;
thread_local bool allocation_failed = false;
}  // namespace

void *operator new(std::size_t bytes) {
    if (allocation_countdown == 0) {
        allocation_countdown = -1;
        allocation_failed = true;
        throw std::bad_alloc();
    }
    if (allocation_countdown > 0) --allocation_countdown;
    if (void *storage = std::malloc(bytes == 0 ? 1 : bytes)) return storage;
    throw std::bad_alloc();
}
void operator delete(void *ptr) noexcept { std::free(ptr); }
void operator delete(void *ptr, std::size_t) noexcept { std::free(ptr); }

namespace {

static_assert(!std::is_copy_constructible_v<ReportedPool::Lease>);
static_assert(!std::is_copy_assignable_v<ReportedPool::Lease>);

TEST(ReportedPoolTest, AcquireReleaseReusesInitializedIdleRegionWithoutHostAllocation) {
    MemoryAllocator alloc;
    ReportedPool pool(alloc);
    ReportedPool::Lease first;
    ASSERT_EQ(pool.acquire(0, 128, first), 0);
    void *original = first.device_ptr();
    ASSERT_NE(original, nullptr);
    EXPECT_FALSE(first.initialized());
    first.mark_initialized();
    ASSERT_EQ(pool.recycle(0, first), 0);
    EXPECT_EQ(first.device_ptr(), nullptr);
    EXPECT_EQ(first.bytes(), 0u);
    EXPECT_FALSE(first.initialized());
    EXPECT_EQ(pool.idle_device_ptr(), original);
    EXPECT_TRUE(pool.idle_region_initialized());

    ReportedPool::Lease second;
    allocation_failed = false;
    allocation_countdown = 0;
    const int rc = pool.acquire(1, 64, second);
    allocation_countdown = -1;
    ASSERT_EQ(rc, 0);
    EXPECT_FALSE(allocation_failed);
    EXPECT_EQ(second.device_ptr(), original);
    EXPECT_EQ(second.bytes(), 128u);
    EXPECT_TRUE(second.reused());
    EXPECT_FALSE(second.initialized());
    EXPECT_EQ(pool.idle_device_ptr(), nullptr);
    ASSERT_EQ(pool.release(second), 0);
    EXPECT_EQ(second.device_ptr(), nullptr);
    EXPECT_EQ(alloc.committed_bytes(), 0u);
}

TEST(ReportedPoolTest, FinalizingIdleStoragePreservesTheOutstandingLease) {
    MemoryAllocator alloc;
    ReportedPool pool(alloc);
    ReportedPool::Lease earlier, later;
    ASSERT_EQ(pool.acquire(0, 64, earlier), 0);
    ASSERT_EQ(pool.acquire(0, 64, later), 0);
    ASSERT_NE(earlier.device_ptr(), later.device_ptr());
    ASSERT_EQ(pool.recycle(0, later), 0);
    EXPECT_EQ(alloc.get_allocation_count(), 2u);
    ASSERT_EQ(pool.finalize(), 0);
    EXPECT_EQ(alloc.get_allocation_count(), 1u);
    EXPECT_TRUE(alloc.owning_allocation(earlier.device_ptr(), nullptr, nullptr));
    EXPECT_EQ(pool.release(earlier), 0);
    EXPECT_EQ(alloc.committed_bytes(), 0u);
}

TEST(ReportedPoolTest, ReleasingInReverseOrderKeepsOnlyOneIdleRegion) {
    MemoryAllocator alloc;
    ReportedPool pool(alloc);
    ReportedPool::Lease earlier, later;
    ASSERT_EQ(pool.acquire(0, 64, earlier), 0);
    ASSERT_EQ(pool.acquire(0, 64, later), 0);
    void *cached = later.device_ptr();
    ASSERT_EQ(pool.recycle(0, later), 0);
    ASSERT_EQ(pool.recycle(0, earlier), 0);
    EXPECT_EQ(pool.idle_device_ptr(), cached);
    EXPECT_FALSE(pool.idle_region_initialized());
    EXPECT_EQ(alloc.get_allocation_count(), 1u);
    EXPECT_EQ(pool.finalize(), 0);
    EXPECT_EQ(alloc.committed_bytes(), 0u);
}

TEST(ReportedPoolTest, RetryingAnExistingLeaseCannotReplaceItsAllocation) {
    MemoryAllocator alloc;
    ReportedPool pool(alloc);
    ReportedPool::Lease lease;
    EXPECT_EQ(pool.acquire(0, 0, lease), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(alloc.committed_bytes(), 0u);
    ASSERT_EQ(pool.acquire(0, 64, lease), 0);
    void *original = lease.device_ptr();
    ASSERT_EQ(pool.acquire(0, 64, lease), 0);
    EXPECT_EQ(pool.acquire(0, 128, lease), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(lease.device_ptr(), original);
    EXPECT_EQ(alloc.get_allocation_count(), 1u);
    EXPECT_EQ(pool.release(lease), 0);
    EXPECT_EQ(alloc.committed_bytes(), 0u);
}

TEST(ReportedPoolTest, HostAllocationFailureLeavesTheLeaseEmptyAndRetryable) {
    bool reached_success = false;
    for (int fail_at = 0; fail_at < 16; ++fail_at) {
        MemoryAllocator alloc;
        ReportedPool pool(alloc);
        ReportedPool::Lease result;
        allocation_failed = false;
        allocation_countdown = fail_at;
        const int rc = pool.acquire(0, 128, result);
        allocation_countdown = -1;
        if (allocation_failed) {
            EXPECT_EQ(rc, PTO_RUNTIME_ERR_INTERNAL);
            EXPECT_EQ(result.device_ptr(), nullptr);
            EXPECT_EQ(alloc.committed_bytes(), 0u);
            ASSERT_EQ(pool.acquire(0, 128, result), 0);
        } else {
            ASSERT_EQ(rc, 0);
            reached_success = true;
        }
        ASSERT_EQ(pool.release(result), 0);
        EXPECT_EQ(alloc.committed_bytes(), 0u);
        if (reached_success) break;
    }
    EXPECT_TRUE(reached_success);
}

}  // namespace
