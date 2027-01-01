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

#include <algorithm>
#include <atomic>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <gtest/gtest.h>

#include "host/scratch_pool.h"

namespace {

struct Allocator {
    size_t allocations{0};
    size_t frees{0};
    size_t fail_at{0};
    size_t max_bytes{0};
};

void *fake_alloc(void *ctx, size_t bytes) {
    auto *allocator = static_cast<Allocator *>(ctx);
    if (allocator->max_bytes != 0 && bytes > allocator->max_bytes) return nullptr;
    if (allocator->fail_at != 0 && allocator->allocations + 1 == allocator->fail_at) return nullptr;
    ++allocator->allocations;
    return std::malloc(bytes);
}

void fake_free(void *ctx, void *ptr) {
    ++static_cast<Allocator *>(ctx)->frees;
    std::free(ptr);
}

TEST(ScratchPool, ReusesCapacityAndGrowsMonotonically) {
    Allocator allocator;
    ScratchPool pool(fake_alloc, fake_free, &allocator);
    ScratchPool::Lease first, second, smaller;
    bool grew = false;
    ASSERT_EQ(pool.acquire(4096, &first, 0, {}, &grew), 0);
    EXPECT_TRUE(grew);
    EXPECT_EQ(first.capacity, 4096u);
    ASSERT_EQ(pool.acquire(4096, &second, 0, {}, &grew), 0);
    EXPECT_FALSE(grew);
    EXPECT_EQ(first.base, second.base);
    ASSERT_EQ(pool.acquire(2048, &smaller, 0, {}, &grew), 0);
    EXPECT_FALSE(grew);
    EXPECT_EQ(smaller.base, first.base);
    EXPECT_EQ(smaller.capacity, 4096u);
    EXPECT_EQ(pool.live_leases(), 3u);
    EXPECT_EQ(pool.allocation_count(), 1u);
    EXPECT_EQ(allocator.allocations, 1u);

    pool.release(first);
    pool.release(second);
    pool.release(smaller);
    EXPECT_EQ(pool.live_leases(), 0u);

    ScratchPool::Lease grown;
    ASSERT_EQ(pool.acquire(8192, &grown, 0, {}, &grew), 0);
    EXPECT_TRUE(grew);
    EXPECT_EQ(grown.capacity, 8192u);
    EXPECT_NE(grown.generation_id, first.generation_id);
    EXPECT_EQ(pool.capacity(), 8192u);
    EXPECT_EQ(pool.allocation_count(), 2u);
    EXPECT_EQ(allocator.allocations, 2u);
    // Idle superseded generation is reclaimed immediately on growth commit.
    EXPECT_EQ(pool.retired_count(), 0u);
    EXPECT_EQ(allocator.frees, 1u);

    ScratchPool::Lease reused;
    ASSERT_EQ(pool.acquire(4096, &reused, 0, {}, &grew), 0);
    EXPECT_FALSE(grew);
    EXPECT_EQ(reused.base, grown.base);
    EXPECT_EQ(reused.capacity, 8192u);
    EXPECT_EQ(pool.allocation_count(), 2u);

    pool.release(grown);
    pool.release(reused);
    pool.reset();
    EXPECT_EQ(allocator.frees, 2u);
    EXPECT_EQ(pool.current_base(), nullptr);
    EXPECT_EQ(pool.capacity(), 0u);
}

TEST(ScratchPool, GrowthBesideLiveLeasePinsSupersededGenerationUntilReclaim) {
    Allocator allocator;
    std::vector<void *> retired_raws;
    ScratchPool pool(fake_alloc, fake_free, &allocator, [&](void *raw) {
        retired_raws.push_back(raw);
    });
    ScratchPool::Lease first;
    ASSERT_EQ(pool.acquire(4096, &first), 0);
    std::memset(first.base, 0x5a, 4096);

    ScratchPool::Lease second;
    ASSERT_EQ(pool.acquire(8192, &second), 0);
    EXPECT_NE(second.base, first.base);
    EXPECT_EQ(pool.live_leases(), 2u);
    EXPECT_EQ(pool.retired_count(), 1u);
    EXPECT_EQ(allocator.frees, 0u);
    EXPECT_TRUE(retired_raws.empty());

    // Reclaim must leave the live superseded generation intact.
    EXPECT_EQ(pool.reclaim_retired(), 0u);
    EXPECT_EQ(pool.retired_count(), 1u);
    EXPECT_EQ(allocator.frees, 0u);
    const std::vector<unsigned char> expected(4096, 0x5a);
    EXPECT_EQ(std::memcmp(first.base, expected.data(), expected.size()), 0);

    // release() only decrements the lease count; it never performs device frees.
    pool.release(first);
    EXPECT_EQ(pool.live_leases(), 1u);
    EXPECT_EQ(pool.retired_count(), 1u);
    EXPECT_EQ(allocator.frees, 0u);

    // Explicit device-attached reclaim frees the drained superseded generation.
    EXPECT_EQ(pool.reclaim_retired(), 1u);
    EXPECT_EQ(pool.retired_count(), 0u);
    EXPECT_EQ(allocator.frees, 1u);
    ASSERT_EQ(retired_raws.size(), 1u);
    EXPECT_EQ(retired_raws[0], first.raw);

    pool.release(second);
    pool.reset();
    EXPECT_EQ(allocator.frees, 2u);
}

TEST(ScratchPool, FailedGrowthAndPublishFailurePreserveCurrentGeneration) {
    Allocator allocator;
    ScratchPool pool(fake_alloc, fake_free, &allocator);
    ScratchPool::Lease first;
    ASSERT_EQ(pool.acquire(4096, &first), 0);
    std::memset(first.base, 0x3c, 4096);

    allocator.fail_at = 2;
    ScratchPool::Lease refused;
    EXPECT_EQ(pool.acquire(8192, &refused), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_FALSE(refused.valid());
    EXPECT_EQ(pool.current_base(), first.base);
    EXPECT_EQ(pool.capacity(), 4096u);
    EXPECT_EQ(pool.allocation_count(), 1u);
    EXPECT_EQ(pool.live_leases(), 1u);

    allocator.fail_at = 0;
    const int publish_rc = pool.acquire(8192, &refused, 0, [](void *, std::shared_ptr<const void> *) {
        return PTO_RUNTIME_ERR_INVALID_STATE;
    });
    EXPECT_EQ(publish_rc, PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_FALSE(refused.valid());
    EXPECT_EQ(pool.current_base(), first.base);
    EXPECT_EQ(pool.capacity(), 4096u);
    EXPECT_EQ(pool.allocation_count(), 1u);
    EXPECT_EQ(allocator.frees, 1u);
    const std::vector<unsigned char> expected(4096, 0x3c);
    EXPECT_EQ(std::memcmp(first.base, expected.data(), expected.size()), 0);

    pool.release(first);
    pool.reset();
    EXPECT_EQ(allocator.frees, 2u);
}

TEST(ScratchPool, QuantizedTargetFallsBackToRequiredBytes) {
    Allocator allocator;
    allocator.max_bytes = 6144;
    ScratchPool pool(fake_alloc, fake_free, &allocator);
    ScratchPool::Lease first;
    // 8192 + alignment pad exceeds max_bytes, so acquire falls back to 4096.
    ASSERT_EQ(pool.acquire(4096, &first, /*alloc_bytes=*/8192), 0);
    EXPECT_EQ(first.capacity, 4096u);
    EXPECT_TRUE(pool.covers(4096));
    EXPECT_EQ(pool.allocation_count(), 1u);

    // Subsequent identical request reuses the 4096 allocation without retrying 8192.
    ScratchPool::Lease second;
    ASSERT_EQ(pool.acquire(4096, &second, /*alloc_bytes=*/8192), 0);
    EXPECT_EQ(second.base, first.base);
    EXPECT_EQ(pool.allocation_count(), 1u);

    pool.release(first);
    pool.release(second);
    pool.reset();
    EXPECT_EQ(allocator.frees, 1u);
}

TEST(ScratchPool, AbandonDropsCurrentAndRetiredWithoutFreeing) {
    Allocator allocator;
    ScratchPool pool(fake_alloc, fake_free, &allocator);
    ScratchPool::Lease first, second;
    ASSERT_EQ(pool.acquire(4096, &first), 0);
    ASSERT_EQ(pool.acquire(8192, &second), 0);
    ASSERT_EQ(pool.retired_count(), 1u);
    pool.abandon();
    EXPECT_EQ(allocator.frees, 0u);
    EXPECT_EQ(pool.current_base(), nullptr);
    EXPECT_EQ(pool.retired_count(), 0u);
    EXPECT_EQ(pool.live_leases(), 0u);
    // Reclaim the raw test buffers directly so LeakSanitizer stays clean.
    std::free(first.raw);
    std::free(second.raw);
}

TEST(ScratchPool, FailedInitialAllocationCanBeRetried) {
    Allocator allocator;
    allocator.fail_at = 1;
    ScratchPool pool(fake_alloc, fake_free, &allocator);
    ScratchPool::Lease lease;
    EXPECT_NE(pool.acquire(4096, &lease), 0);
    EXPECT_FALSE(lease.valid());
    EXPECT_EQ(pool.current_base(), nullptr);
    allocator.fail_at = 0;
    ASSERT_EQ(pool.acquire(4096, &lease), 0);
    pool.release(lease);
}

TEST(ScratchPool, ConcurrentLeasesShareOneAllocation) {
    Allocator allocator;
    ScratchPool pool(fake_alloc, fake_free, &allocator);
    std::vector<std::thread> threads;
    for (int i = 0; i < 8; ++i)
        threads.emplace_back([&] {
            for (int j = 0; j < 100; ++j) {
                ScratchPool::Lease lease;
                ASSERT_EQ(pool.acquire(4096, &lease), 0);
                pool.release(lease);
            }
        });
    for (auto &thread : threads)
        thread.join();
    EXPECT_EQ(pool.live_leases(), 0u);
    EXPECT_EQ(pool.allocation_count(), 1u);
    EXPECT_EQ(allocator.allocations, 1u);
    EXPECT_EQ(allocator.frees, 0u);
}

TEST(ScratchPool, OverflowingTargetFallsBackAndOverflowingRequiredIsRejected) {
    Allocator allocator;
    ScratchPool pool(fake_alloc, fake_free, &allocator);
    ScratchPool::Lease lease;

    // Overflowing quantized target falls back cleanly to exact required bytes.
    ASSERT_EQ(pool.acquire(4096, &lease, SIZE_MAX), 0);
    EXPECT_EQ(lease.capacity, 4096u);
    EXPECT_EQ(allocator.allocations, 1u);

    // Overflowing required sizes are rejected before any allocator call and
    // preserve the committed generation.
    ScratchPool::Lease rejected;
    EXPECT_EQ(pool.acquire(SIZE_MAX, &rejected), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(pool.acquire(SIZE_MAX - 10, &rejected), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_FALSE(rejected.valid());
    EXPECT_EQ(allocator.allocations, 1u);
    EXPECT_EQ(pool.capacity(), 4096u);
    pool.release(lease);

    // DeviceArena::commit itself refuses alignment-padding wrap-around directly.
    DeviceArena arena(fake_alloc, fake_free, &allocator);
    arena.reserve(SIZE_MAX - 10, DeviceArena::kDefaultBaseAlign);
    EXPECT_EQ(arena.commit(DeviceArena::kDefaultBaseAlign), nullptr);
    EXPECT_EQ(allocator.allocations, 1u);
    arena.release();
}

TEST(ScratchPool, PublishFailureAndExceptionInvokeRetireCallback) {
    Allocator allocator;
    std::vector<void *> retired_raws;
    ScratchPool pool(fake_alloc, fake_free, &allocator, [&](void *raw) {
        retired_raws.push_back(raw);
    });

    ScratchPool::Lease initial;
    ASSERT_EQ(pool.acquire(4096, &initial), 0);
    void *initial_base = initial.base;

    // Non-zero publish return invokes retire_ on the rejected candidate.
    void *rejected_raw = nullptr;
    ScratchPool::Lease failed;
    EXPECT_EQ(
        pool.acquire(
            8192, &failed, 8192,
            [&](void *raw, std::shared_ptr<const void> *) {
                rejected_raw = raw;
                return PTO_RUNTIME_ERR_INTERNAL;
            }
        ),
        PTO_RUNTIME_ERR_INTERNAL
    );
    ASSERT_NE(rejected_raw, nullptr);
    ASSERT_EQ(retired_raws.size(), 1u);
    EXPECT_EQ(retired_raws[0], rejected_raw);
    EXPECT_EQ(pool.current_base(), initial_base);
    EXPECT_EQ(pool.retired_count(), 0u);

    // Thrown publish callback also invokes retire_ on the rejected candidate.
    void *thrown_raw = nullptr;
    EXPECT_EQ(
        pool.acquire(
            8192, &failed, 8192,
            [&](void *raw, std::shared_ptr<const void> *) -> int {
                thrown_raw = raw;
                throw std::runtime_error("publish failed");
            }
        ),
        PTO_RUNTIME_ERR_INTERNAL
    );
    ASSERT_NE(thrown_raw, nullptr);
    ASSERT_EQ(retired_raws.size(), 2u);
    EXPECT_EQ(retired_raws[1], thrown_raw);
    EXPECT_EQ(pool.current_base(), initial_base);
    EXPECT_EQ(pool.retired_count(), 0u);
    pool.release(initial);
}

TEST(ScratchPool, DrainedRetiredGenerationIsReclaimedBeforeGrowthAllocation) {
    struct BudgetAllocator {
        size_t limit{0};
        size_t used{0};
        std::unordered_map<void *, size_t> sizes;
        static void *alloc(void *ctx, size_t bytes) {
            auto *self = static_cast<BudgetAllocator *>(ctx);
            if (self->used + bytes > self->limit) return nullptr;
            void *p = std::malloc(bytes);
            if (!p) return nullptr;
            self->used += bytes;
            self->sizes[p] = bytes;
            return p;
        }
        static void free_fn(void *ctx, void *ptr) {
            auto *self = static_cast<BudgetAllocator *>(ctx);
            auto it = self->sizes.find(ptr);
            if (it != self->sizes.end()) {
                self->used -= it->second;
                self->sizes.erase(it);
            }
            std::free(ptr);
        }
    };

    BudgetAllocator budget;
    // Fits gen2 (8 KiB) + gen3 (12 KiB) + alignment padding, but NOT gen1 (4 KiB) + gen2 + gen3.
    budget.limit = 23 * 1024;
    ScratchPool pool(&BudgetAllocator::alloc, &BudgetAllocator::free_fn, &budget);

    ScratchPool::Lease gen1, gen2, gen3;
    ASSERT_EQ(pool.acquire(4096, &gen1), 0);
    ASSERT_EQ(pool.acquire(8192, &gen2), 0);
    ASSERT_EQ(pool.retired_count(), 1u);

    // Drain gen1 without calling reclaim_retired() explicitly; gen2 stays live.
    pool.release(gen1);
    ASSERT_EQ(pool.retired_count(), 1u);

    // Growth reclaims drained gen1 before allocating gen3.
    ASSERT_EQ(pool.acquire(12288, &gen3), 0);
    EXPECT_EQ(gen3.capacity, 12288u);
    EXPECT_EQ(pool.retired_count(), 1u);  // only live gen2 remains retired
    pool.release(gen2);
    pool.release(gen3);
    EXPECT_EQ(pool.reclaim_retired(), 1u);
}

TEST(ScratchPool, RollbackUnusedGrowthRestoresPredecessorAndCommitUnpinsIt) {
    Allocator allocator;
    std::vector<void *> retired_raws;
    ScratchPool pool(fake_alloc, fake_free, &allocator, [&](void *raw) {
        retired_raws.push_back(raw);
    });

    ScratchPool::Lease gen1;
    ASSERT_EQ(pool.acquire(4096, &gen1), 0);
    pool.release(gen1);
    void *const gen1_base = gen1.base;
    void *const gen1_raw = gen1.raw;

    // Grow with defer_reclaim=true: idle gen1 stays pinned in retired_ even if
    // reclaim_retired() runs concurrently.
    ScratchPool::Lease gen2;
    bool grew = false;
    ASSERT_EQ(pool.acquire(8192, &gen2, 8192, {}, &grew, /*defer_reclaim=*/true), 0);
    ASSERT_TRUE(grew);
    EXPECT_EQ(pool.reclaim_retired(), 0u);
    EXPECT_EQ(pool.retired_count(), 1u);

    // Rolling back gen2 tears down gen2 and restores gen1 as current.
    void *restored_raw = nullptr;
    EXPECT_TRUE(pool.rollback_unused_growth(gen2, [&](void *raw) {
        restored_raw = raw;
    }));
    EXPECT_EQ(restored_raw, gen1_raw);
    EXPECT_EQ(pool.current_base(), gen1_base);
    EXPECT_EQ(pool.capacity(), 4096u);
    EXPECT_EQ(pool.retired_count(), 0u);
    ASSERT_EQ(retired_raws.size(), 1u);
    EXPECT_EQ(retired_raws[0], gen2.raw);

    // A subsequent committed growth unpins and reclaims idle gen1 on commit_growth.
    ScratchPool::Lease gen3;
    ASSERT_EQ(pool.acquire(12288, &gen3, 12288, {}, &grew, /*defer_reclaim=*/true), 0);
    ASSERT_TRUE(grew);
    EXPECT_EQ(pool.retired_count(), 1u);
    EXPECT_EQ(pool.commit_growth(gen3), 1u);
    EXPECT_EQ(pool.retired_count(), 0u);
    pool.release(gen3);
}

TEST(ScratchPool, TryAcquireExistingAtomicallyReusesCurrentAndPinsAgainstGrowth) {
    Allocator allocator;
    ScratchPool pool(fake_alloc, fake_free, &allocator);
    ScratchPool::Lease lease;
    EXPECT_FALSE(pool.try_acquire_existing(4096, &lease));

    ScratchPool::Lease initial;
    ASSERT_EQ(pool.acquire(4096, &initial), 0);
    pool.release(initial);
    ASSERT_EQ(pool.live_leases(), 0u);

    // Oversized check misses without acquiring; covered check atomically takes a
    // lease and keeps `initial` pinned if a larger generation grows beside it.
    EXPECT_FALSE(pool.try_acquire_existing(8192, &lease));
    EXPECT_EQ(pool.live_leases(), 0u);
    ASSERT_TRUE(pool.try_acquire_existing(2048, &lease));
    EXPECT_EQ(lease.base, initial.base);
    EXPECT_EQ(pool.live_leases(), 1u);

    ScratchPool::Lease grown;
    ASSERT_EQ(pool.acquire(8192, &grown), 0);
    EXPECT_EQ(pool.retired_count(), 1u);
    EXPECT_EQ(allocator.frees, 0u);

    pool.release(lease);
    EXPECT_EQ(pool.reclaim_retired(), 1u);
    EXPECT_EQ(allocator.frees, 1u);
    pool.release(grown);
}

TEST(ScratchPool, RollbackUnusedGrowthReturnsFalseWhenConcurrentConsumerOrNewerGrowthExists) {
    // Subcase A: concurrent consumer reused `current_`, so rollback must keep
    // `current_` live while unpinning and reclaiming the idle superseded predecessor.
    {
        Allocator allocator;
        std::vector<void *> retired_raws;
        ScratchPool pool(fake_alloc, fake_free, &allocator, [&](void *raw) {
            retired_raws.push_back(raw);
        });

        ScratchPool::Lease gen1;
        ASSERT_EQ(pool.acquire(4096, &gen1), 0);
        void *const gen1_raw = gen1.raw;
        pool.release(gen1);

        ScratchPool::Lease gen2;
        bool grew = false;
        ASSERT_EQ(pool.acquire(8192, &gen2, 8192, {}, &grew, /*defer_reclaim=*/true), 0);
        ASSERT_TRUE(grew);
        ASSERT_EQ(pool.retired_count(), 1u);

        ScratchPool::Lease consumer;
        ASSERT_TRUE(pool.try_acquire_existing(4096, &consumer));
        ASSERT_EQ(consumer.base, gen2.base);
        ASSERT_EQ(pool.live_leases(), 2u);

        bool restore_called = false;
        EXPECT_FALSE(pool.rollback_unused_growth(gen2, [&](void *) {
            restore_called = true;
        }));
        EXPECT_FALSE(restore_called);
        EXPECT_EQ(pool.current_base(), gen2.base);
        EXPECT_EQ(pool.capacity(), 8192u);
        EXPECT_EQ(pool.live_leases(), 1u);
        EXPECT_EQ(pool.retired_count(), 0u);
        ASSERT_EQ(retired_raws.size(), 1u);
        EXPECT_EQ(retired_raws[0], gen1_raw);

        pool.release(consumer);
        EXPECT_EQ(pool.live_leases(), 0u);
    }

    // Subcase B: concurrent larger growth superseded the grower's generation
    // into `retired_`, so rollback must decrement the retired generation's lease,
    // reclaim both drained generations, and leave the newer `current_` untouched.
    {
        Allocator allocator;
        std::vector<void *> retired_raws;
        ScratchPool pool(fake_alloc, fake_free, &allocator, [&](void *raw) {
            retired_raws.push_back(raw);
        });

        ScratchPool::Lease gen1;
        ASSERT_EQ(pool.acquire(4096, &gen1), 0);
        void *const gen1_raw = gen1.raw;
        pool.release(gen1);

        ScratchPool::Lease gen2;
        bool grew2 = false;
        ASSERT_EQ(pool.acquire(8192, &gen2, 8192, {}, &grew2, /*defer_reclaim=*/true), 0);
        ASSERT_TRUE(grew2);
        ASSERT_EQ(pool.retired_count(), 1u);

        ScratchPool::Lease gen3;
        bool grew3 = false;
        ASSERT_EQ(pool.acquire(16384, &gen3, 16384, {}, &grew3, /*defer_reclaim=*/false), 0);
        ASSERT_TRUE(grew3);
        ASSERT_EQ(pool.retired_count(), 2u);

        bool restore_called = false;
        EXPECT_FALSE(pool.rollback_unused_growth(gen2, [&](void *) {
            restore_called = true;
        }));
        EXPECT_FALSE(restore_called);
        EXPECT_EQ(pool.current_base(), gen3.base);
        EXPECT_EQ(pool.capacity(), 16384u);
        EXPECT_EQ(pool.live_leases(), 1u);
        EXPECT_EQ(pool.retired_count(), 0u);
        ASSERT_EQ(retired_raws.size(), 2u);
        EXPECT_NE(std::find(retired_raws.begin(), retired_raws.end(), gen1_raw), retired_raws.end());
        EXPECT_NE(std::find(retired_raws.begin(), retired_raws.end(), gen2.raw), retired_raws.end());

        pool.release(gen3);
        EXPECT_EQ(pool.live_leases(), 0u);
    }
}

TEST(ScratchPool, ConcurrentMixedSizeGrowthReuseReleaseAndReclaim) {
    Allocator allocator;
    std::mutex alloc_mu;
    auto locked_alloc = [](void *ctx, size_t bytes) -> void * {
        auto *pair = static_cast<std::pair<Allocator *, std::mutex *> *>(ctx);
        std::lock_guard<std::mutex> lk(*pair->second);
        return fake_alloc(pair->first, bytes);
    };
    auto locked_free = [](void *ctx, void *ptr) {
        auto *pair = static_cast<std::pair<Allocator *, std::mutex *> *>(ctx);
        std::lock_guard<std::mutex> lk(*pair->second);
        fake_free(pair->first, ptr);
    };
    std::pair<Allocator *, std::mutex *> alloc_ctx{&allocator, &alloc_mu};
    ScratchPool pool(locked_alloc, locked_free, &alloc_ctx);

    constexpr int kThreads = 6;
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    int arrived = 0;
    auto wait_start = [&]() {
        std::unique_lock<std::mutex> lk(gate_mu);
        if (++arrived == kThreads) gate_cv.notify_all();
        else
            gate_cv.wait(lk, [&]() {
                return arrived == kThreads;
            });
    };

    const size_t sizes[] = {2048, 4096, 8192, 16384, 32768};
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t]() {
            wait_start();
            for (int iter = 0; iter < 50; ++iter) {
                const size_t req = sizes[(t + iter) % 5];
                ScratchPool::Lease lease;
                ASSERT_EQ(pool.acquire(req, &lease), 0);
                ASSERT_TRUE(lease.valid());
                EXPECT_GE(lease.capacity, req);
                pool.release(lease);
                if ((iter % 4) == 0) (void)pool.reclaim_retired();
            }
        });
    }
    for (auto &th : threads)
        th.join();
    (void)pool.reclaim_retired();
    EXPECT_EQ(pool.live_leases(), 0u);
    EXPECT_EQ(pool.retired_count(), 0u);
    EXPECT_GE(pool.capacity(), 32768u);
}

TEST(ScratchPool, AcquireFallsBackToRequiredWhenTargetAllocatorThrows) {
    struct ThrowingAllocator {
        size_t alloc_attempts{0};
        size_t live_blocks{0};
        size_t throw_above{0};
        static void *alloc(void *ctx, size_t bytes) {
            auto *self = static_cast<ThrowingAllocator *>(ctx);
            ++self->alloc_attempts;
            if (self->throw_above != 0 && bytes > self->throw_above) {
                throw std::bad_alloc();
            }
            void *ptr = std::malloc(bytes);
            if (ptr != nullptr) ++self->live_blocks;
            return ptr;
        }
        static void free_fn(void *ctx, void *ptr) {
            if (ptr == nullptr) return;
            auto *self = static_cast<ThrowingAllocator *>(ctx);
            if (self->live_blocks != 0) --self->live_blocks;
            std::free(ptr);
        }
    };

    ThrowingAllocator allocator;
    allocator.throw_above = 4096 + DeviceArena::kDefaultBaseAlign - 1;
    ScratchPool pool(&ThrowingAllocator::alloc, &ThrowingAllocator::free_fn, &allocator);

    // Optional target allocation (8192) throws std::bad_alloc; acquire must
    // fall back to exact required (4096) and succeed on the second attempt.
    ScratchPool::Lease lease;
    bool grew = false;
    ASSERT_EQ(pool.acquire(4096, &lease, 8192, {}, &grew), 0);
    EXPECT_TRUE(grew);
    EXPECT_TRUE(lease.valid());
    EXPECT_EQ(lease.capacity, 4096u);
    EXPECT_EQ(allocator.alloc_attempts, 2u);
    EXPECT_EQ(allocator.live_blocks, 1u);

    // A publication exception stays on its own error path (no retry), frees
    // the candidate block, and leaves the previously committed generation intact.
    allocator.throw_above = 0;
    const size_t attempts_before_publish_throw = allocator.alloc_attempts;
    ScratchPool::Lease failed_lease;
    bool failed_grew = false;
    EXPECT_EQ(
        pool.acquire(
            8192, &failed_lease, 16384,
            [](void *, std::shared_ptr<const void> *) -> int {
                throw std::runtime_error("injected publication throw");
            },
            &failed_grew
        ),
        PTO_RUNTIME_ERR_INTERNAL
    );
    EXPECT_FALSE(failed_grew);
    EXPECT_FALSE(failed_lease.valid());
    EXPECT_EQ(allocator.alloc_attempts, attempts_before_publish_throw + 1);
    EXPECT_EQ(allocator.live_blocks, 1u);
    EXPECT_EQ(pool.capacity(), 4096u);

    pool.release(lease);
    EXPECT_EQ(pool.live_leases(), 0u);
}

TEST(ScratchPool, ArenaReleaseRunsBeforeRetireAndBackingLeaseReset) {
    struct OrderingCtx {
        std::vector<std::string> events;
        std::unordered_map<void *, std::weak_ptr<int>> observers;
        std::unordered_map<void *, std::string> labels;
        size_t free_saw_expired_lease{0};
        size_t retire_before_free{0};
        std::unordered_map<void *, bool> freed;
    } ctx;

    auto alloc_fn = [](void *raw_ctx, size_t bytes) -> void * {
        auto *c = static_cast<OrderingCtx *>(raw_ctx);
        void *ptr = std::malloc(bytes);
        if (ptr != nullptr) {
            c->freed.erase(ptr);
            c->observers.erase(ptr);
            c->labels.erase(ptr);
        }
        return ptr;
    };
    auto free_fn = [](void *raw_ctx, void *ptr) {
        auto *c = static_cast<OrderingCtx *>(raw_ctx);
        auto obs_it = c->observers.find(ptr);
        if (obs_it != c->observers.end()) {
            if (obs_it->second.expired()) ++c->free_saw_expired_lease;
            c->observers.erase(obs_it);
        }
        c->freed[ptr] = true;
        auto lbl_it = c->labels.find(ptr);
        c->events.push_back("free:" + (lbl_it != c->labels.end() ? lbl_it->second : std::string("?")));
        std::free(ptr);
    };
    ScratchPool pool(alloc_fn, free_fn, &ctx, [&](void *raw) {
        if (!ctx.freed[raw]) ++ctx.retire_before_free;
        auto lbl_it = ctx.labels.find(raw);
        ctx.events.push_back("retire:" + (lbl_it != ctx.labels.end() ? lbl_it->second : std::string("?")));
    });

    auto make_publish = [&](const char *label, std::weak_ptr<int> *obs_out) {
        return [&, label, obs_out](void *raw, std::shared_ptr<const void> *backing_out) -> int {
            auto token = std::make_shared<int>(42);
            *obs_out = token;
            ctx.observers[raw] = token;
            ctx.labels[raw] = label;
            *backing_out = std::move(token);
            return 0;
        };
    };

    // 1. Drained retired generation reclaimed via `reclaim_retired()`.
    ScratchPool::Lease gen1, gen2;
    std::weak_ptr<int> obs1, obs2;
    ASSERT_EQ(pool.acquire(4096, &gen1, 4096, make_publish("gen1", &obs1)), 0);
    ASSERT_EQ(pool.acquire(8192, &gen2, 8192, make_publish("gen2", &obs2), nullptr, /*defer_reclaim=*/false), 0);
    pool.release(gen1);
    EXPECT_EQ(pool.reclaim_retired(), 1u);
    EXPECT_TRUE(obs1.expired());

    // 2. Superseded predecessor reclaimed via `commit_growth()`.
    ScratchPool::Lease gen3;
    std::weak_ptr<int> obs3;
    ASSERT_EQ(pool.acquire(16384, &gen3, 16384, make_publish("gen3", &obs3), nullptr, /*defer_reclaim=*/true), 0);
    pool.release(gen2);
    EXPECT_FALSE(obs2.expired());
    EXPECT_EQ(pool.commit_growth(gen3), 1u);
    EXPECT_TRUE(obs2.expired());

    // 3. Uncommitted growth undone via `rollback_unused_growth()`.
    ScratchPool::Lease gen4;
    std::weak_ptr<int> obs4;
    ASSERT_EQ(pool.acquire(32768, &gen4, 32768, make_publish("gen4", &obs4), nullptr, /*defer_reclaim=*/true), 0);
    EXPECT_TRUE(pool.rollback_unused_growth(gen4));
    EXPECT_TRUE(obs4.expired());

    // 4. Aborted `on_new_generation` (non-zero return and thrown exception).
    ScratchPool::Lease aborted;
    EXPECT_EQ(
        pool.acquire(
            65536, &aborted, 65536,
            [&](void *raw, std::shared_ptr<const void> *) -> int {
                ctx.labels[raw] = "abort_rc";
                return PTO_RUNTIME_ERR_INTERNAL;
            }
        ),
        PTO_RUNTIME_ERR_INTERNAL
    );
    EXPECT_EQ(
        pool.acquire(
            65536, &aborted, 65536,
            [&](void *raw, std::shared_ptr<const void> *) -> int {
                ctx.labels[raw] = "abort_throw";
                throw std::runtime_error("publish threw");
            }
        ),
        PTO_RUNTIME_ERR_INTERNAL
    );

    // 5. Explicit `reset()` tearing down the active generation.
    pool.release(gen3);
    pool.reset();
    EXPECT_TRUE(obs3.expired());

    EXPECT_EQ(ctx.free_saw_expired_lease, 0u);
    EXPECT_EQ(ctx.retire_before_free, 0u);
    const std::vector<std::string> expected_events = {
        "free:gen1",     "retire:gen1",     "free:gen2",        "retire:gen2",        "free:gen4", "retire:gen4",
        "free:abort_rc", "retire:abort_rc", "free:abort_throw", "retire:abort_throw", "free:gen3", "retire:gen3",
    };
    EXPECT_EQ(ctx.events, expected_events);
}

TEST(ScratchPool, AllowRequiredFallbackSuppressesExactRetryWhenFalse) {
    Allocator allocator;
    ScratchPool pool(fake_alloc, fake_free, &allocator);
    ScratchPool::Lease gen1;
    ASSERT_EQ(pool.acquire(4096, &gen1), 0);
    void *const gen1_base = gen1.base;
    pool.release(gen1);

    // Target 16384 fails (> max_bytes 10000); returning false from
    // `allow_required_fallback` must stop before retrying exact 8192.
    allocator.max_bytes = 10000;
    const size_t allocs_before = allocator.allocations;
    size_t fallback_checks = 0;
    ScratchPool::Lease rejected;
    EXPECT_EQ(
        pool.acquire(
            8192, &rejected, 16384, {}, nullptr, /*defer_reclaim=*/false,
            [&]() {
                ++fallback_checks;
                return false;
            }
        ),
        PTO_RUNTIME_ERR_INTERNAL
    );
    EXPECT_EQ(fallback_checks, 1u);
    EXPECT_EQ(allocator.allocations, allocs_before);
    EXPECT_EQ(pool.current_base(), gen1_base);
    EXPECT_EQ(pool.capacity(), 4096u);

    // Returning true allows exact fallback to succeed cleanly.
    ScratchPool::Lease exact;
    ASSERT_EQ(
        pool.acquire(
            8192, &exact, 16384, {}, nullptr, /*defer_reclaim=*/false,
            [&]() {
                ++fallback_checks;
                return true;
            }
        ),
        0
    );
    EXPECT_EQ(fallback_checks, 2u);
    EXPECT_EQ(exact.capacity, 8192u);
    EXPECT_NE(exact.base, gen1_base);
    pool.release(exact);
    pool.reset();
}

TEST(ScratchPool, RollbackUnusedGrowthAbandonSkipsDeviceFreeAndRestoresPredecessor) {
    // Subcase A: exclusive-owner rollback with abandon_device_storage=true must
    // abandon gen2 without freeing it, restore gen1, AND skip reclaiming a
    // drainable gen0 that became lease-free in `retired_` after gen2 was staged.
    {
        Allocator allocator;
        std::vector<void *> retired_raws;
        ScratchPool pool(fake_alloc, fake_free, &allocator, [&](void *raw) {
            retired_raws.push_back(raw);
        });

        // Keep gen0 leased across gen2's acquire so `acquire`'s pre-allocation
        // `reclaim_retired_locked()` cannot free gen0 before rollback runs.
        ScratchPool::Lease gen0;
        ASSERT_EQ(pool.acquire(2048, &gen0), 0);
        ScratchPool::Lease gen1;
        ASSERT_EQ(pool.acquire(4096, &gen1), 0);
        pool.release(gen1);

        std::weak_ptr<int> gen2_obs;
        ScratchPool::Lease gen2;
        ASSERT_EQ(
            pool.acquire(
                8192, &gen2, 8192,
                [&](void *, std::shared_ptr<const void> *backing_out) -> int {
                    auto token = std::make_shared<int>(42);
                    gen2_obs = token;
                    *backing_out = std::move(token);
                    return 0;
                },
                nullptr, /*defer_reclaim=*/true
            ),
            0
        );
        // Now release gen0 so `retired_` holds both drainable gen0 and pinned gen1.
        pool.release(gen0);
        ASSERT_EQ(pool.retired_count(), 2u);

        const size_t frees_before = allocator.frees;
        void *restored_raw = nullptr;
        EXPECT_TRUE(pool.rollback_unused_growth(
            gen2,
            [&](void *raw) {
                restored_raw = raw;
            },
            /*abandon_device_storage=*/true
        ));
        // Poisoned-device abandon must issue zero backend frees (neither gen2 nor
        // drainable gen0) while retiring gen2's host metadata and restoring gen1.
        EXPECT_EQ(allocator.frees, frees_before);
        EXPECT_EQ(pool.retired_count(), 1u);  // gen1 restored; drainable gen0 still retained unfreed.
        EXPECT_TRUE(gen2_obs.expired());
        EXPECT_EQ(restored_raw, gen1.raw);
        EXPECT_EQ(pool.current_base(), gen1.base);
        EXPECT_EQ(pool.capacity(), 4096u);
        ASSERT_FALSE(retired_raws.empty());
        EXPECT_EQ(retired_raws.back(), gen2.raw);

        // Manually free abandoned gen2 raw pointer in test allocator before pool reset
        // so ASan/LSan sees zero leaks from the test harness.
        fake_free(&allocator, gen2.raw);
        pool.reset();
        EXPECT_EQ(allocator.frees, allocator.allocations);
    }

    // Subcase B: concurrent-consumer branch (`rollback_unused_growth` returns
    // false) with abandon_device_storage=true must also skip reclaiming
    // drainable retired generations (zero backend frees).
    {
        Allocator allocator;
        ScratchPool pool(fake_alloc, fake_free, &allocator);

        ScratchPool::Lease gen0;
        ASSERT_EQ(pool.acquire(2048, &gen0), 0);
        ScratchPool::Lease gen1;
        ASSERT_EQ(pool.acquire(4096, &gen1), 0);
        pool.release(gen1);

        ScratchPool::Lease gen2_a;
        ASSERT_EQ(pool.acquire(8192, &gen2_a, 8192, nullptr, nullptr, /*defer_reclaim=*/true), 0);
        ScratchPool::Lease gen2_b;
        ASSERT_TRUE(pool.try_acquire_existing(8192, &gen2_b));
        pool.release(gen0);
        ASSERT_EQ(pool.retired_count(), 2u);

        const size_t frees_before = allocator.frees;
        EXPECT_FALSE(pool.rollback_unused_growth(gen2_a, nullptr, /*abandon_device_storage=*/true));
        EXPECT_EQ(allocator.frees, frees_before);
        EXPECT_EQ(pool.retired_count(), 2u);  // Neither drainable gen0 nor gen1 was freed.
        EXPECT_EQ(pool.live_leases(), 1u);

        pool.release(gen2_b);
        pool.reset();
        EXPECT_EQ(allocator.frees, allocator.allocations);
    }
}

TEST(ScratchPoolTest, StatusFreePropagatesResetAndStopsFollowUpFreesAcrossReclaimAcquireRollbackAndReset) {
    struct StatusAlloc {
        size_t allocs{0};
        size_t frees{0};
        std::vector<int> free_rcs;
        std::vector<void *> live;
        ~StatusAlloc() {
            for (void *p : live)
                std::free(p);
        }
        static void *alloc_fn(void *ctx, size_t size) {
            auto *self = static_cast<StatusAlloc *>(ctx);
            ++self->allocs;
            void *p = std::malloc(size);
            if (p != nullptr) self->live.push_back(p);
            return p;
        }
        static int free_fn(void *ctx, void *ptr) {
            auto *self = static_cast<StatusAlloc *>(ctx);
            const size_t idx = self->frees++;
            auto it = std::find(self->live.begin(), self->live.end(), ptr);
            if (it != self->live.end()) self->live.erase(it);
            std::free(ptr);
            if (idx < self->free_rcs.size()) return self->free_rcs[idx];
            return 0;
        }
    };

    // Case A: pre-growth reclaim_retired hits 507899 on gen0 -> stops before
    // freeing gen1 and aborts acquire() before allocating gen3.
    {
        StatusAlloc a;
        ScratchPool pool(&StatusAlloc::alloc_fn, &StatusAlloc::free_fn, &a);
        ScratchPool::Lease g0, g1, g2;
        ASSERT_EQ(pool.acquire(1024, &g0), 0);
        ASSERT_EQ(pool.acquire(2048, &g1), 0);
        ASSERT_EQ(pool.acquire(4096, &g2), 0);
        pool.release(g0);
        pool.release(g1);
        ASSERT_EQ(pool.retired_count(), 2u);

        a.free_rcs = {507899, 0};
        const size_t allocs_before = a.allocs;
        simpler::DeviceReleaseOutcome outcome;
        ScratchPool::Lease g3;
        EXPECT_EQ(pool.acquire(8192, &g3, 8192, {}, nullptr, false, {}, &outcome), 507899);
        EXPECT_TRUE(outcome.has_reset());
        EXPECT_EQ(outcome.reset_error, 507899);
        EXPECT_EQ(a.frees, 1u);
        EXPECT_EQ(a.allocs, allocs_before);
        EXPECT_EQ(pool.retired_count(), 1u);
        pool.abandon();
    }

    // Case B: reset() hits [-44, 507899] across retired generations -> stops
    // before freeing current_ (zero 3rd free) and records both errors.
    {
        StatusAlloc a;
        ScratchPool pool(&StatusAlloc::alloc_fn, &StatusAlloc::free_fn, &a);
        ScratchPool::Lease g0, g1, g2;
        ASSERT_EQ(pool.acquire(1024, &g0), 0);
        ASSERT_EQ(pool.acquire(2048, &g1), 0);
        ASSERT_EQ(pool.acquire(4096, &g2), 0);
        pool.release(g0);
        pool.release(g1);
        pool.release(g2);

        a.free_rcs = {-44, 507899, 0};
        simpler::DeviceReleaseOutcome outcome;
        pool.reset(&outcome);
        EXPECT_EQ(a.frees, 2u);
        EXPECT_EQ(outcome.first_error, -44);
        EXPECT_EQ(outcome.reset_error, 507899);
    }

    // Case C: rollback_unused_growth hits 507899 freeing candidate -> skips
    // retired reclaim and records reset outcome with a non-allocating lambda.
    {
        StatusAlloc a;
        ScratchPool pool(&StatusAlloc::alloc_fn, &StatusAlloc::free_fn, &a);
        ScratchPool::Lease g0, g1, g2;
        ASSERT_EQ(pool.acquire(1024, &g0), 0);
        ASSERT_EQ(pool.acquire(2048, &g1), 0);
        ASSERT_EQ(pool.acquire(4096, &g2, 4096, {}, nullptr, /*defer_reclaim=*/true), 0);
        pool.release(g0);
        ASSERT_EQ(pool.retired_count(), 2u);

        a.free_rcs = {507899, 0};
        void *restored = nullptr;
        simpler::DeviceReleaseOutcome outcome;
        EXPECT_TRUE(pool.rollback_unused_growth(
            g2,
            [&](void *raw) noexcept {
                restored = raw;
            },
            /*abandon_device_storage=*/false, &outcome
        ));
        EXPECT_EQ(restored, g1.raw);
        EXPECT_EQ(a.frees, 1u);
        EXPECT_EQ(outcome.reset_error, 507899);
        EXPECT_EQ(pool.retired_count(), 1u);  // Drained g0 was NOT freed after reset.
        pool.abandon();
    }
}

TEST(ScratchPoolTest, DefaultArgumentReclaimAndPreLatchedResetHonorResetCutOff) {
    struct StatusAlloc {
        std::vector<int> free_rcs;
        std::vector<void *> live;
        size_t frees{0};
        ~StatusAlloc() {
            for (void *p : live)
                std::free(p);
        }
        static void *alloc_fn(void *ctx, size_t n) {
            auto *self = static_cast<StatusAlloc *>(ctx);
            void *p = std::malloc(n);
            if (p != nullptr) self->live.push_back(p);
            return p;
        }
        static int free_fn(void *ctx, void *p) {
            auto *self = static_cast<StatusAlloc *>(ctx);
            const size_t idx = self->frees++;
            const int rc = idx < self->free_rcs.size() ? self->free_rcs[idx] : 0;
            if (rc == 0) {
                self->live.erase(std::remove(self->live.begin(), self->live.end(), p), self->live.end());
                std::free(p);
            }
            return rc;
        }
    };

    // Default-argument `reclaim_retired()` must still stop after 507899.
    {
        StatusAlloc a;
        ScratchPool pool(&StatusAlloc::alloc_fn, &StatusAlloc::free_fn, &a);
        ScratchPool::Lease g0, g1, g2;
        ASSERT_EQ(pool.acquire(1024, &g0), 0);
        ASSERT_EQ(pool.acquire(2048, &g1), 0);
        ASSERT_EQ(pool.acquire(4096, &g2), 0);
        pool.release(g0);
        pool.release(g1);
        ASSERT_EQ(pool.retired_count(), 2u);

        a.free_rcs = {507899, 0};
        EXPECT_EQ(pool.reclaim_retired(), 1u);
        EXPECT_EQ(a.frees, 1u);
        EXPECT_EQ(pool.retired_count(), 1u);
        pool.release(g2);
        pool.abandon();
    }

    // Default-argument `commit_growth()` must also stop after 507899.
    {
        StatusAlloc a;
        ScratchPool pool(&StatusAlloc::alloc_fn, &StatusAlloc::free_fn, &a);
        ScratchPool::Lease g0, g1, g2;
        ASSERT_EQ(pool.acquire(1024, &g0), 0);
        ASSERT_EQ(pool.acquire(2048, &g1), 0);
        ASSERT_EQ(pool.acquire(4096, &g2, 4096, {}, nullptr, /*defer_reclaim=*/true), 0);
        pool.release(g0);
        pool.release(g1);

        a.free_rcs = {507899, 0};
        EXPECT_EQ(pool.commit_growth(g2), 1u);
        EXPECT_EQ(a.frees, 1u);
        EXPECT_EQ(pool.retired_count(), 1u);
        pool.release(g2);
        pool.abandon();
    }

    // `reset()` with a pre-latched reset outcome must issue zero frees.
    {
        StatusAlloc a;
        ScratchPool pool(&StatusAlloc::alloc_fn, &StatusAlloc::free_fn, &a);
        ScratchPool::Lease g0, g1;
        ASSERT_EQ(pool.acquire(1024, &g0), 0);
        ASSERT_EQ(pool.acquire(2048, &g1), 0);
        pool.release(g0);
        pool.release(g1);

        simpler::DeviceReleaseOutcome pre_reset;
        (void)pre_reset.record(507899);
        pool.reset(&pre_reset);
        EXPECT_EQ(a.frees, 0u);
        EXPECT_EQ(pre_reset.reset_error, 507899);
        EXPECT_EQ(pool.retired_count(), 0u);
        EXPECT_EQ(pool.current_base(), nullptr);
    }
}

TEST(ScratchPool, OverlappingProvisionalConsumersRestorePredecessorOnlyWhenAllRollBack) {
    // Case A: A grows G1 -> provisional G2, B joins provisionally, A rolls back
    // (G1 stays pinned), then B also rolls back -> G2 is freed and G1 restored.
    {
        Allocator allocator;
        std::vector<void *> retired_raws;
        ScratchPool pool(fake_alloc, fake_free, &allocator, [&](void *raw) {
            retired_raws.push_back(raw);
        });

        ScratchPool::Lease gen1;
        ASSERT_EQ(pool.acquire(4096, &gen1), 0);
        void *const gen1_base = gen1.base;
        void *const gen1_raw = gen1.raw;
        pool.release(gen1);

        ScratchPool::Lease gen2_a;
        bool grew = false;
        ASSERT_EQ(pool.acquire(8192, &gen2_a, 8192, {}, &grew, /*defer_reclaim=*/true), 0);
        ASSERT_TRUE(grew);
        ASSERT_TRUE(gen2_a.provisional);

        ScratchPool::Lease gen2_b;
        ASSERT_TRUE(pool.try_acquire_existing(6144, &gen2_b, /*provisional=*/true));
        ASSERT_TRUE(gen2_b.provisional);
        ASSERT_EQ(gen2_b.base, gen2_a.base);

        // Transaction A rolls back first: G1 must stay pinned because B is still provisional.
        bool restored_a = false;
        EXPECT_FALSE(pool.rollback_unused_growth(gen2_a, [&](void *) {
            restored_a = true;
        }));
        EXPECT_FALSE(restored_a);
        EXPECT_EQ(pool.current_base(), gen2_a.base);
        EXPECT_EQ(pool.retired_count(), 1u);
        EXPECT_TRUE(retired_raws.empty());

        // Transaction B also rolls back: last provisional consumer restores G1 and frees G2.
        void *restored_raw = nullptr;
        EXPECT_TRUE(pool.rollback_unused_growth(gen2_b, [&](void *raw) {
            restored_raw = raw;
        }));
        EXPECT_EQ(restored_raw, gen1_raw);
        EXPECT_EQ(pool.current_base(), gen1_base);
        EXPECT_EQ(pool.capacity(), 4096u);
        EXPECT_EQ(pool.retired_count(), 0u);
        EXPECT_EQ(pool.live_leases(), 0u);
        ASSERT_EQ(retired_raws.size(), 1u);
        EXPECT_EQ(retired_raws[0], gen2_a.raw);
    }

    // Case B: A grows G1 -> provisional G2, B joins provisionally, A rolls back,
    // then B commits -> G2 becomes committed and idle G1 is reclaimed.
    {
        Allocator allocator;
        std::vector<void *> retired_raws;
        ScratchPool pool(fake_alloc, fake_free, &allocator, [&](void *raw) {
            retired_raws.push_back(raw);
        });

        ScratchPool::Lease gen1;
        ASSERT_EQ(pool.acquire(4096, &gen1), 0);
        void *const gen1_raw = gen1.raw;
        pool.release(gen1);

        ScratchPool::Lease gen2_a;
        ASSERT_EQ(pool.acquire(8192, &gen2_a, 8192, {}, nullptr, /*defer_reclaim=*/true), 0);
        ScratchPool::Lease gen2_b;
        ASSERT_TRUE(pool.try_acquire_existing(6144, &gen2_b, /*provisional=*/true));
        ASSERT_TRUE(gen2_b.provisional);

        EXPECT_FALSE(pool.rollback_unused_growth(gen2_a));
        EXPECT_EQ(pool.retired_count(), 1u);
        EXPECT_EQ(pool.commit_growth(gen2_b), 1u);
        EXPECT_EQ(pool.current_base(), gen2_b.base);
        EXPECT_EQ(pool.capacity(), 8192u);
        EXPECT_EQ(pool.retired_count(), 0u);
        ASSERT_EQ(retired_raws.size(), 1u);
        EXPECT_EQ(retired_raws[0], gen1_raw);

        pool.release(gen2_b);
        EXPECT_EQ(pool.live_leases(), 0u);
    }
}

TEST(ScratchPoolTest, ChainedProvisionalGrowthRollbackRestoresCommittedAncestorOrEmpty) {
    // Case A: Committed G1 -> provisional G2 -> provisional G3; G2 rolls back
    // first, then G3 rolls back -> G1 must be restored and both G2 and G3 freed.
    {
        Allocator allocator;
        std::vector<void *> retired_raws;
        ScratchPool pool(fake_alloc, fake_free, &allocator, [&](void *raw) {
            retired_raws.push_back(raw);
        });

        ScratchPool::Lease gen1;
        ASSERT_EQ(pool.acquire(4096, &gen1), 0);
        void *const gen1_base = gen1.base;
        void *const gen1_raw = gen1.raw;
        pool.release(gen1);

        ScratchPool::Lease gen2;
        ASSERT_EQ(pool.acquire(8192, &gen2, 8192, {}, nullptr, /*defer_reclaim=*/true), 0);
        ScratchPool::Lease gen3;
        ASSERT_EQ(pool.acquire(16384, &gen3, 16384, {}, nullptr, /*defer_reclaim=*/true), 0);
        EXPECT_EQ(pool.retired_count(), 2u);

        // G2 fails while G3 is still provisional: G1 must stay pinned and neither
        // G1 nor G2 may be freed yet.
        EXPECT_FALSE(pool.rollback_unused_growth(gen2));
        EXPECT_EQ(pool.current_base(), gen3.base);
        EXPECT_EQ(pool.retired_count(), 2u);
        EXPECT_TRUE(retired_raws.empty());

        // G3 also fails: rollback unwinds past dead provisional G2 and restores G1.
        void *restored_raw = nullptr;
        EXPECT_TRUE(pool.rollback_unused_growth(gen3, [&](void *raw) {
            restored_raw = raw;
        }));
        EXPECT_EQ(restored_raw, gen1_raw);
        EXPECT_EQ(pool.current_base(), gen1_base);
        EXPECT_EQ(pool.capacity(), 4096u);
        EXPECT_EQ(pool.retired_count(), 0u);
        EXPECT_EQ(pool.live_leases(), 0u);
        ASSERT_EQ(retired_raws.size(), 2u);
        EXPECT_EQ(retired_raws[0], gen3.raw);
        EXPECT_EQ(retired_raws[1], gen2.raw);
    }

    // Case B: Cold pool (empty) -> provisional G1 -> provisional G2; G1 rolls
    // back then G2 rolls back -> pool returns to empty with both generations freed.
    {
        Allocator allocator;
        std::vector<void *> retired_raws;
        ScratchPool pool(fake_alloc, fake_free, &allocator, [&](void *raw) {
            retired_raws.push_back(raw);
        });

        ScratchPool::Lease gen1;
        ASSERT_EQ(pool.acquire(8192, &gen1, 8192, {}, nullptr, /*defer_reclaim=*/true), 0);
        ScratchPool::Lease gen2;
        ASSERT_EQ(pool.acquire(16384, &gen2, 16384, {}, nullptr, /*defer_reclaim=*/true), 0);

        EXPECT_FALSE(pool.rollback_unused_growth(gen1));
        EXPECT_TRUE(retired_raws.empty());

        bool restored_called = false;
        EXPECT_TRUE(pool.rollback_unused_growth(gen2, [&](void *) {
            restored_called = true;
        }));
        EXPECT_FALSE(restored_called);
        EXPECT_EQ(pool.current_base(), nullptr);
        EXPECT_EQ(pool.capacity(), 0u);
        EXPECT_EQ(pool.retired_count(), 0u);
        EXPECT_EQ(pool.live_leases(), 0u);
        ASSERT_EQ(retired_raws.size(), 2u);
        EXPECT_EQ(retired_raws[0], gen2.raw);
        EXPECT_EQ(retired_raws[1], gen1.raw);
    }

    // Case C: Shared provisional G2 (two consumers T1, T3) superseded by G3 (T2).
    // T1 rolls back (G1 stays pinned), T2 rolls back (G2 restored as still-provisional
    // current with G1 still pinned), then T3 rolls back (restores G1).
    {
        Allocator allocator;
        std::vector<void *> retired_raws;
        ScratchPool pool(fake_alloc, fake_free, &allocator, [&](void *raw) {
            retired_raws.push_back(raw);
        });

        ScratchPool::Lease gen1;
        ASSERT_EQ(pool.acquire(4096, &gen1), 0);
        void *const gen1_base = gen1.base;
        void *const gen1_raw = gen1.raw;
        pool.release(gen1);

        ScratchPool::Lease gen2_t1;
        ASSERT_EQ(pool.acquire(8192, &gen2_t1, 8192, {}, nullptr, /*defer_reclaim=*/true), 0);
        ScratchPool::Lease gen2_t3;
        ASSERT_TRUE(pool.try_acquire_existing(6144, &gen2_t3, /*provisional=*/true));
        ScratchPool::Lease gen3_t2;
        ASSERT_EQ(pool.acquire(16384, &gen3_t2, 16384, {}, nullptr, /*defer_reclaim=*/true), 0);

        EXPECT_FALSE(pool.rollback_unused_growth(gen2_t1));
        EXPECT_EQ(pool.retired_count(), 2u);
        EXPECT_TRUE(retired_raws.empty());

        void *restored_after_t2 = nullptr;
        EXPECT_TRUE(pool.rollback_unused_growth(gen3_t2, [&](void *raw) {
            restored_after_t2 = raw;
        }));
        EXPECT_EQ(restored_after_t2, gen2_t1.raw);
        EXPECT_EQ(pool.current_base(), gen2_t1.base);
        EXPECT_EQ(pool.retired_count(), 1u);

        void *restored_after_t3 = nullptr;
        EXPECT_TRUE(pool.rollback_unused_growth(gen2_t3, [&](void *raw) {
            restored_after_t3 = raw;
        }));
        EXPECT_EQ(restored_after_t3, gen1_raw);
        EXPECT_EQ(pool.current_base(), gen1_base);
        EXPECT_EQ(pool.capacity(), 4096u);
        EXPECT_EQ(pool.retired_count(), 0u);
        ASSERT_EQ(retired_raws.size(), 2u);
        EXPECT_EQ(retired_raws[0], gen3_t2.raw);
        EXPECT_EQ(retired_raws[1], gen2_t1.raw);
    }

    // Case D: G1 -> provisional G2 -> provisional G3; G2 fails, then G3 commits
    // -> cascade-unpins G1 and reclaims both dead provisional G2 and obsolete G1.
    {
        Allocator allocator;
        std::vector<void *> retired_raws;
        ScratchPool pool(fake_alloc, fake_free, &allocator, [&](void *raw) {
            retired_raws.push_back(raw);
        });

        ScratchPool::Lease gen1;
        ASSERT_EQ(pool.acquire(4096, &gen1), 0);
        void *const gen1_raw = gen1.raw;
        pool.release(gen1);

        ScratchPool::Lease gen2;
        ASSERT_EQ(pool.acquire(8192, &gen2, 8192, {}, nullptr, /*defer_reclaim=*/true), 0);
        ScratchPool::Lease gen3;
        ASSERT_EQ(pool.acquire(16384, &gen3, 16384, {}, nullptr, /*defer_reclaim=*/true), 0);

        EXPECT_FALSE(pool.rollback_unused_growth(gen2));
        EXPECT_EQ(pool.retired_count(), 2u);
        EXPECT_EQ(pool.commit_growth(gen3), 2u);
        EXPECT_EQ(pool.current_base(), gen3.base);
        EXPECT_EQ(pool.retired_count(), 0u);
        ASSERT_EQ(retired_raws.size(), 2u);
        EXPECT_EQ(retired_raws[0], gen1_raw);
        EXPECT_EQ(retired_raws[1], gen2.raw);
        pool.release(gen3);
    }

    // Case E: G1 -> provisional G2 -> provisional G3; G2 commits while G3 is
    // provisional, then G3 fails -> committed G2 is restored and G1/G3 are freed.
    {
        Allocator allocator;
        std::vector<void *> retired_raws;
        ScratchPool pool(fake_alloc, fake_free, &allocator, [&](void *raw) {
            retired_raws.push_back(raw);
        });

        ScratchPool::Lease gen1;
        ASSERT_EQ(pool.acquire(4096, &gen1), 0);
        void *const gen1_raw = gen1.raw;
        pool.release(gen1);

        ScratchPool::Lease gen2;
        ASSERT_EQ(pool.acquire(8192, &gen2, 8192, {}, nullptr, /*defer_reclaim=*/true), 0);
        ScratchPool::Lease gen3;
        ASSERT_EQ(pool.acquire(16384, &gen3, 16384, {}, nullptr, /*defer_reclaim=*/true), 0);

        EXPECT_EQ(pool.commit_growth(gen2), 1u);
        ASSERT_EQ(retired_raws.size(), 1u);
        EXPECT_EQ(retired_raws[0], gen1_raw);

        void *restored_raw = nullptr;
        EXPECT_TRUE(pool.rollback_unused_growth(gen3, [&](void *raw) {
            restored_raw = raw;
        }));
        EXPECT_EQ(restored_raw, gen2.raw);
        EXPECT_EQ(pool.current_base(), gen2.base);
        EXPECT_EQ(pool.capacity(), 8192u);
        EXPECT_EQ(pool.retired_count(), 0u);
        ASSERT_EQ(retired_raws.size(), 2u);
        EXPECT_EQ(retired_raws[1], gen3.raw);
        pool.release(gen2);
    }
}

TEST(ScratchPoolTest, NonProvisionalPromotionUnpinsSupersededPredecessor) {
    for (bool via_try_acquire : {true, false}) {
        SCOPED_TRACE(testing::Message() << "via_try_acquire=" << via_try_acquire);
        Allocator allocator;
        ScratchPool pool(fake_alloc, fake_free, &allocator);

        ScratchPool::Lease g1;
        ASSERT_EQ(pool.acquire(4096, &g1), 0);
        pool.release(g1);

        ScratchPool::Lease g2_a;
        bool grew_g2 = false;
        ASSERT_EQ(pool.acquire(8192, &g2_a, 8192, {}, &grew_g2, /*defer_reclaim=*/true), 0);
        ASSERT_TRUE(grew_g2);
        EXPECT_EQ(pool.retired_count(), 1u);

        ScratchPool::Lease g2_b;
        if (via_try_acquire) {
            ASSERT_TRUE(pool.try_acquire_existing(8192, &g2_b, /*provisional=*/false));
        } else {
            ASSERT_EQ(pool.acquire(8192, &g2_b, 8192, {}, nullptr, /*defer_reclaim=*/false), 0);
        }
        EXPECT_FALSE(g2_b.provisional);

        ScratchPool::Lease g3;
        bool grew_g3 = false;
        ASSERT_EQ(pool.acquire(16384, &g3, 16384, {}, &grew_g3, /*defer_reclaim=*/true), 0);
        ASSERT_TRUE(grew_g3);

        // G1 was unpinned by B's non-provisional promotion and reclaimed before G3 grew.
        EXPECT_EQ(allocator.frees, 1u);

        EXPECT_FALSE(pool.rollback_unused_growth(g2_a));
        pool.release(g2_b);
        EXPECT_EQ(pool.commit_growth(g3), 1u);
        EXPECT_EQ(pool.retired_count(), 0u);
        EXPECT_EQ(allocator.frees, 2u);
        EXPECT_EQ(pool.capacity(), 16384u);

        pool.release(g3);
        pool.reset();
        EXPECT_EQ(allocator.frees, 3u);
    }
}

TEST(ScratchPoolTest, FailedPublishSurfacesAbortResetStatusUniformly) {
    constexpr int kResetFaultRc = 507899;
    struct StatusAlloc {
        size_t allocs{0};
        size_t frees{0};
        std::vector<void *> raw_ptrs;
    } st;
    auto alloc_fn = +[](void *ctx, size_t bytes) -> void * {
        auto *a = static_cast<StatusAlloc *>(ctx);
        ++a->allocs;
        void *p = std::malloc(bytes);
        if (p) a->raw_ptrs.push_back(p);
        return p;
    };
    auto free_fn = +[](void *ctx, void *ptr) -> int {
        auto *a = static_cast<StatusAlloc *>(ctx);
        ++a->frees;
        (void)ptr;
        return kResetFaultRc;
    };
    ScratchPool pool(alloc_fn, free_fn, &st);
    ScratchPool::Lease lease;
    simpler::DeviceReleaseOutcome outcome;
    const int rc = pool.acquire(
        4096, &lease, 4096,
        [](void *, std::shared_ptr<const void> *) {
            return PTO_RUNTIME_ERR_INTERNAL;
        },
        nullptr, false, {}, &outcome
    );
    EXPECT_EQ(rc, kResetFaultRc);
    EXPECT_EQ(outcome.reset_error, kResetFaultRc);
    EXPECT_EQ(st.frees, 1u);
    pool.abandon();
    for (void *p : st.raw_ptrs)
        std::free(p);
}

}  // namespace
