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
// The retained temporary buffer's grow/slice logic, exercised against a fake
// HostApi that stands in for the platform's {addr, size} slot. The runtimes
// that stage through it are covered end to end elsewhere
// (test_trb_runtime_temp_buffer.cpp and the pipeline-slot scene tests); this
// file is about the mechanism alone.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <future>
#include <mutex>
#include <thread>
#include <vector>

#include "common/host_api.h"

#include "utils/retained_temp_bump.h"
#include "utils/retained_temp_transfer.h"
#include "utils/tensor_lease.h"

namespace {

// Stands in for one pipeline slot on a DeviceRunner: a remembered {addr, size}
// plus counts of the allocator traffic the bump generates.
struct FakeSlot {
    void *addr = nullptr;
    size_t size = 0;
    int acquire_count = 0;
    int malloc_count = 0;
    int free_count = 0;
    bool malloc_fails = false;
    std::vector<void *> live;

    void release_all() {
        for (void *p : live) {
            std::free(p);
        }
        live.clear();
        addr = nullptr;
        size = 0;
    }
};

FakeSlot *g_slot = nullptr;

void *fake_device_malloc(void * /*runner_ctx*/, size_t size) {
    ++g_slot->malloc_count;
    if (g_slot->malloc_fails) {
        return nullptr;
    }
    // Deliberately NOT over-aligned. The sim backend's device_malloc is
    // std::malloc (src/common/platform/sim/host/memory_allocator.cpp), which
    // guarantees only max_align_t, so a fake that handed back 1024-aligned
    // memory would hide whether the bump aligns its own base.
    void *p = std::malloc(size);
    g_slot->live.push_back(p);
    return p;
}

void fake_device_free(void * /*runner_ctx*/, void *dev_ptr) {
    ++g_slot->free_count;
    for (size_t i = 0; i < g_slot->live.size(); ++i) {
        if (g_slot->live[i] == dev_ptr) {
            g_slot->live.erase(g_slot->live.begin() + static_cast<long>(i));
            break;
        }
    }
    std::free(dev_ptr);
}

void fake_get_retained_temp_buffer(void * /*runner_ctx*/, uint32_t /*pipeline_slot*/, void **addr, size_t *size) {
    if (addr != nullptr) *addr = g_slot->addr;
    if (size != nullptr) *size = g_slot->size;
}

void fake_set_retained_temp_buffer(void * /*runner_ctx*/, uint32_t /*pipeline_slot*/, void *addr, size_t size) {
    g_slot->addr = addr;
    g_slot->size = size;
}

// The grow the platform now owns, as the sequence the bump used to run
// itself: release the old block, take a bigger one, and stop naming the old
// one either way.
int fake_acquire_retained_temp(
    void *runner_ctx, uint32_t pipeline_slot, size_t bytes, void **addr_out, size_t *size_out
) {
    ++g_slot->acquire_count;
    fake_get_retained_temp_buffer(runner_ctx, pipeline_slot, addr_out, size_out);
    if (bytes == 0 || bytes <= *size_out) return 0;
    if (*addr_out != nullptr) fake_device_free(runner_ctx, *addr_out);
    void *grown = fake_device_malloc(runner_ctx, bytes);
    fake_set_retained_temp_buffer(runner_ctx, pipeline_slot, grown, grown == nullptr ? 0 : bytes);
    if (grown == nullptr) {
        *addr_out = nullptr;
        *size_out = 0;
        return -1;
    }
    *addr_out = grown;
    *size_out = bytes;
    return 0;
}

const HostApiOps &fake_ops() {
    static const HostApiOps ops = []() {
        HostApiOps result{};
        result.device_malloc = fake_device_malloc;
        result.device_free = fake_device_free;
        result.get_retained_temp_buffer = fake_get_retained_temp_buffer;
        result.set_retained_temp_buffer = fake_set_retained_temp_buffer;
        result.acquire_retained_temp = fake_acquire_retained_temp;
        return result;
    }();
    return ops;
}

class RetainedTempBumpTest : public ::testing::Test {
protected:
    void SetUp() override { g_slot = &slot_; }
    void TearDown() override {
        slot_.release_all();
        g_slot = nullptr;
    }

    FakeSlot slot_;
    HostApi api_{nullptr, 0, 0, &fake_ops()};
};

constexpr size_t kAlign = RetainedTempBump::kAlignment;

}  // namespace

TEST_F(RetainedTempBumpTest, AlignUpRoundsToTheSliceAlignment) {
    EXPECT_EQ(RetainedTempBump::align_up(0), 0u);
    EXPECT_EQ(RetainedTempBump::align_up(1), kAlign);
    EXPECT_EQ(RetainedTempBump::align_up(kAlign), kAlign);
    EXPECT_EQ(RetainedTempBump::align_up(kAlign + 1), 2 * kAlign);
}

TEST_F(RetainedTempBumpTest, AllocationBytesIncludeHeadroomOnlyForNonemptyRuns) {
    EXPECT_EQ(RetainedTempBump::allocation_bytes(0), 0u);
    EXPECT_EQ(RetainedTempBump::allocation_bytes(1), RetainedTempBump::kAlignment);
    EXPECT_EQ(RetainedTempBump::allocation_bytes(2048), 2048 + RetainedTempBump::kAlignment - 1);
}

TEST_F(RetainedTempBumpTest, FirstRunAllocatesAndPublishesTheSlot) {
    RetainedTempBump bump;
    ASSERT_TRUE(bump.begin(&api_, 3 * kAlign));

    EXPECT_EQ(slot_.malloc_count, 1);
    EXPECT_EQ(slot_.free_count, 0);
    EXPECT_NE(slot_.addr, nullptr);
    // The slot carries the raw allocation, which is over-sized by the headroom
    // begin() may spend aligning the base.
    EXPECT_EQ(slot_.size, 3 * kAlign + kAlign - 1);
    // What the caller is promised is usable bytes, not the raw size.
    EXPECT_GE(bump.capacity(), 3 * kAlign);
}

TEST_F(RetainedTempBumpTest, SlicesAreAlignedContiguousAndDisjoint) {
    RetainedTempBump bump;
    ASSERT_TRUE(bump.begin(&api_, 3 * kAlign));

    void *a = bump.acquire(10);
    void *b = bump.acquire(kAlign);
    void *c = bump.acquire(1);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    ASSERT_NE(c, nullptr);

    // Not slot_.addr: the base is aligned inside the raw allocation.
    EXPECT_GE(reinterpret_cast<uintptr_t>(a), reinterpret_cast<uintptr_t>(slot_.addr));
    EXPECT_LT(reinterpret_cast<uintptr_t>(a) - reinterpret_cast<uintptr_t>(slot_.addr), kAlign);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(b) - reinterpret_cast<uintptr_t>(a), kAlign);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(c) - reinterpret_cast<uintptr_t>(a), 2 * kAlign);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(a) % kAlign, 0u);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(b) % kAlign, 0u);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(c) % kAlign, 0u);
}

TEST_F(RetainedTempBumpTest, ARunThatFitsReusesTheRetainedBufferWithNoAllocation) {
    RetainedTempBump first;
    ASSERT_TRUE(first.begin(&api_, 4 * kAlign));
    void *raw = slot_.addr;
    void *base = first.acquire(kAlign);
    ASSERT_NE(base, nullptr);

    // A later, smaller run keeps the larger buffer: the slot only grows.
    RetainedTempBump second;
    ASSERT_TRUE(second.begin(&api_, kAlign));
    EXPECT_EQ(slot_.malloc_count, 1);
    EXPECT_EQ(slot_.free_count, 0);
    EXPECT_EQ(slot_.addr, raw);
    EXPECT_EQ(slot_.size, 4 * kAlign + kAlign - 1);
    EXPECT_EQ(slot_.acquire_count, 2) << "warm storage must be referenced for each attempt";
    // ...and the cursor restarts, so the second run's first slice is the same
    // aligned base the first run got.
    EXPECT_EQ(second.acquire(kAlign), base);
}

TEST_F(RetainedTempBumpTest, ALargerRunGrowsTheSlotAndFreesTheOldBuffer) {
    RetainedTempBump first;
    ASSERT_TRUE(first.begin(&api_, kAlign));

    RetainedTempBump second;
    ASSERT_TRUE(second.begin(&api_, 8 * kAlign));
    EXPECT_EQ(slot_.malloc_count, 2);
    EXPECT_EQ(slot_.free_count, 1);
    EXPECT_EQ(slot_.size, 8 * kAlign + kAlign - 1);
    EXPECT_GE(second.capacity(), 8 * kAlign);
}

TEST_F(RetainedTempBumpTest, AcquireBeyondTheReservedSizeMisses) {
    RetainedTempBump bump;
    ASSERT_TRUE(bump.begin(&api_, 2 * kAlign));
    ASSERT_NE(bump.acquire(2 * kAlign), nullptr);

    // The run asked for 2*kAlign, so that much must slice; the headroom left
    // over from base alignment is not promised and is not relied on here.
    EXPECT_EQ(bump.next_offset(), 2 * kAlign);
    EXPECT_GE(bump.capacity(), 2 * kAlign);
    EXPECT_EQ(bump.acquire(bump.capacity()), nullptr);
}

TEST_F(RetainedTempBumpTest, SlicesAreAlignedEvenWhenTheBackendReturnsUnalignedMemory) {
    RetainedTempBump bump;
    ASSERT_TRUE(bump.begin(&api_, 3 * kAlign));

    // The fake allocator is plain malloc, so the retained allocation is almost
    // never 1024-aligned; every slice handed out must be regardless.
    ASSERT_NE(slot_.addr, nullptr);
    for (size_t bytes : {size_t{1}, kAlign, size_t{7}}) {
        void *p = bump.acquire(bytes);
        ASSERT_NE(p, nullptr);
        EXPECT_EQ(reinterpret_cast<uintptr_t>(p) % kAlign, 0u) << "slice " << p << " is not " << kAlign << "-aligned";
    }
    // The slot still names the raw allocation, not the aligned base: that is the
    // pointer device_free must receive at finalize.
    EXPECT_TRUE(std::find(slot_.live.begin(), slot_.live.end(), slot_.addr) != slot_.live.end());
}

TEST_F(RetainedTempBumpTest, AnOversizedRequestCannotWrapPastTheBuffer) {
    RetainedTempBump bump;
    ASSERT_TRUE(bump.begin(&api_, 2 * kAlign));
    ASSERT_NE(bump.acquire(kAlign), nullptr);

    // A byte count that overflowed upstream would make `offset + bytes` wrap to
    // a small value; the slice must be refused rather than handed out.
    EXPECT_EQ(bump.acquire(SIZE_MAX), nullptr);
    EXPECT_EQ(bump.acquire(SIZE_MAX - kAlign + 1), nullptr);
    // ...and the cursor is untouched by a refusal, so the next real slice fits.
    EXPECT_NE(bump.acquire(kAlign), nullptr);
}

TEST_F(RetainedTempBumpTest, ARunNeedingNothingLeavesTheSlotUntouched) {
    RetainedTempBump bump;
    ASSERT_TRUE(bump.begin(&api_, 0));

    EXPECT_EQ(slot_.malloc_count, 0);
    EXPECT_EQ(slot_.free_count, 0);
    EXPECT_EQ(slot_.addr, nullptr);
    // No buffer means nothing to slice at all. Callers skip empty tensors before
    // they get here, so this pins the class rather than a reachable path.
    EXPECT_EQ(bump.acquire(0), nullptr);
}

TEST_F(RetainedTempBumpTest, APlanKeepsTheOriginalBackingWhenTheFirstSliceNeedsAlignment) {
    alignas(kAlign) unsigned char storage[2 * kAlign];
    RetainedTempBump bump;
    bump.begin_buffer(storage + 1, sizeof(storage) - 1);
    EXPECT_EQ(bump.backing(), storage + 1);
    EXPECT_EQ(bump.acquire(kAlign), storage + kAlign);
}

TEST_F(RetainedTempBumpTest, AnEmptyRunDoesNotBorrowThePreviousRunsStorage) {
    RetainedTempBump bump;
    ASSERT_TRUE(bump.begin(&api_, kAlign));
    void *slice = bump.acquire(kAlign);
    ASSERT_NE(slice, nullptr);

    ASSERT_TRUE(bump.begin(&api_, 0));
    EXPECT_EQ(bump.backing(), nullptr);
    EXPECT_EQ(bump.capacity(), 0u);
    EXPECT_EQ(bump.acquire(1), nullptr);

    ASSERT_TRUE(bump.begin(&api_, kAlign));
    EXPECT_EQ(bump.acquire(kAlign), slice);
    EXPECT_EQ(slot_.malloc_count, 1);
    EXPECT_EQ(slot_.free_count, 0);
}

TEST_F(RetainedTempBumpTest, AFailedGrowClearsTheSlotRatherThanLeavingTheFreedBuffer) {
    RetainedTempBump first;
    ASSERT_TRUE(first.begin(&api_, kAlign));
    ASSERT_NE(slot_.addr, nullptr);

    slot_.malloc_fails = true;
    RetainedTempBump second;
    EXPECT_FALSE(second.begin(&api_, 8 * kAlign));

    // The old buffer was released to make room, so the slot must not keep
    // naming it — a later run would otherwise free it a second time.
    EXPECT_EQ(slot_.free_count, 1);
    EXPECT_EQ(slot_.addr, nullptr);
    EXPECT_EQ(slot_.size, 0u);
    EXPECT_EQ(second.acquire(kAlign), nullptr);
}

namespace {

struct TransferFixture {
    void *retained_addr = nullptr;
    size_t retained_size = 0;
    int h2d_calls = 0;
    int d2h_calls = 0;
    int fail_h2d_on = 0;
    int fail_d2h_on = 0;
    const void *fail_d2h_src = nullptr;
    int h2d_error_rc = -101;
    int d2h_error_rc = -202;
    struct CopyRecord {
        void *dst = nullptr;
        const void *src = nullptr;
        size_t bytes = 0;
    };
    std::vector<CopyRecord> h2d_records;
    std::vector<CopyRecord> d2h_records;
    std::vector<void *> live;
    std::vector<uint8_t> pinned_staging;
    std::atomic<bool> staging_checked_out{false};
    std::atomic<int> staging_acquires{0};
    std::atomic<int> staging_releases{0};
    std::atomic<int> staging_busy_rejections{0};
    bool fail_staging = false;
    std::mutex records_mu;
    std::promise<void> *h2d_entered = nullptr;
    std::shared_future<void> h2d_release;

    ~TransferFixture() {
        for (void *p : live)
            std::free(p);
    }

    static void get_retained(void *ctx, uint32_t, void **addr, size_t *size) {
        auto *f = static_cast<TransferFixture *>(ctx);
        if (addr != nullptr) *addr = f->retained_addr;
        if (size != nullptr) *size = f->retained_size;
    }

    static void set_retained(void *ctx, uint32_t, void *addr, size_t size) {
        auto *f = static_cast<TransferFixture *>(ctx);
        f->retained_addr = addr;
        f->retained_size = size;
    }

    static int acquire_retained(void *ctx, uint32_t, size_t bytes, void **addr_out, size_t *size_out) {
        auto *f = static_cast<TransferFixture *>(ctx);
        if (bytes == 0 || bytes <= f->retained_size) {
            *addr_out = f->retained_addr;
            *size_out = f->retained_size;
            return 0;
        }
        void *grown = std::malloc(bytes);
        if (grown == nullptr) return -1;
        // Fill with non-zero poison to verify padding bytes get zeroed on H2D.
        std::memset(grown, 0xCC, bytes);
        f->live.push_back(grown);
        f->retained_addr = grown;
        f->retained_size = bytes;
        *addr_out = grown;
        *size_out = bytes;
        return 0;
    }

    static int copy_h2d(void *ctx, void *dev, const void *host, size_t bytes) {
        auto *f = static_cast<TransferFixture *>(ctx);
        if (f->h2d_entered != nullptr) {
            f->h2d_entered->set_value();
            f->h2d_entered = nullptr;
            if (f->h2d_release.valid()) f->h2d_release.wait();
        }
        {
            std::lock_guard<std::mutex> lock(f->records_mu);
            ++f->h2d_calls;
            if (f->fail_h2d_on == f->h2d_calls) return f->h2d_error_rc;
            f->h2d_records.push_back({dev, host, bytes});
        }
        std::memcpy(dev, host, bytes);
        return 0;
    }

    static int copy_d2h(void *ctx, void *host, const void *dev, size_t bytes) {
        auto *f = static_cast<TransferFixture *>(ctx);
        {
            std::lock_guard<std::mutex> lock(f->records_mu);
            ++f->d2h_calls;
            if (f->fail_d2h_on == f->d2h_calls || (f->fail_d2h_src != nullptr && dev == f->fail_d2h_src)) {
                return f->d2h_error_rc;
            }
            f->d2h_records.push_back({host, dev, bytes});
        }
        std::memcpy(host, dev, bytes);
        return 0;
    }

    static int acquire_staging(void *ctx, uint32_t, size_t bytes, size_t alignment, void **host_out) {
        auto *f = static_cast<TransferFixture *>(ctx);
        if (host_out != nullptr) *host_out = nullptr;
        if (f->fail_staging || bytes == 0 || alignment == 0 || (alignment & (alignment - 1)) != 0) return -1;
        if (f->staging_checked_out.exchange(true, std::memory_order_acq_rel)) {
            f->staging_busy_rejections.fetch_add(1, std::memory_order_relaxed);
            return -1;
        }
        f->staging_acquires.fetch_add(1, std::memory_order_relaxed);
        if (f->pinned_staging.size() < bytes) {
            f->pinned_staging.assign(bytes, 0xAA);
        }
        *host_out = f->pinned_staging.data();
        return 0;
    }

    static void release_staging(void *ctx, uint32_t) {
        auto *f = static_cast<TransferFixture *>(ctx);
        f->staging_releases.fetch_add(1, std::memory_order_relaxed);
        f->staging_checked_out.store(false, std::memory_order_release);
    }

    static const HostApiOps &ops() {
        static const HostApiOps kOps = []() {
            HostApiOps o{};
            o.get_retained_temp_buffer = get_retained;
            o.set_retained_temp_buffer = set_retained;
            o.acquire_retained_temp = acquire_retained;
            o.copy_to_device = copy_h2d;
            o.copy_from_device = copy_d2h;
            o.acquire_host_transfer_staging = acquire_staging;
            o.release_host_transfer_staging = release_staging;
            return o;
        }();
        return kOps;
    }

    static const HostApiOps &ops_without_staging() {
        static const HostApiOps kOps = []() {
            HostApiOps o{};
            o.get_retained_temp_buffer = get_retained;
            o.set_retained_temp_buffer = set_retained;
            o.acquire_retained_temp = acquire_retained;
            o.copy_to_device = copy_h2d;
            o.copy_from_device = copy_d2h;
            return o;
        }();
        return kOps;
    }

    HostApi api() { return HostApi(this, 0, 0, &ops()); }
    HostApi api_without_staging() { return HostApi(this, 0, 0, &ops_without_staging()); }
};

std::vector<uint8_t> make_pattern(size_t n, uint8_t seed) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i)
        v[i] = static_cast<uint8_t>((seed + i * 13u) & 0xFFu);
    return v;
}

}  // namespace

TEST(RetainedTempTransferTest, CoalescesMultipleSmallInAndInoutIntoSingleH2dAndSingleD2h) {
    TransferFixture fx;
    HostApi api = fx.api();

    auto out0 = make_pattern(17, 0x10);
    auto in1 = make_pattern(1300, 0x20);
    auto inout2 = make_pattern(64, 0x30);
    auto out3 = make_pattern(513, 0x40);
    auto in4 = make_pattern(2048, 0x50);
    auto inout5 = make_pattern(99, 0x60);

    std::vector<simpler::host_transfer::StagedTempArg> args = {
        {0, out0.data(), nullptr, out0.size(), false, true},    {1, in1.data(), nullptr, in1.size(), true, false},
        {2, inout2.data(), nullptr, inout2.size(), true, true}, {3, out3.data(), nullptr, out3.size(), false, true},
        {4, in4.data(), nullptr, in4.size(), true, false},      {5, inout5.data(), nullptr, inout5.size(), true, true},
    };

    size_t required = 0;
    for (const auto &a : args)
        required += RetainedTempBump::align_up(a.size);

    RetainedTempBump bump;
    ASSERT_EQ(bump.begin_status(&api, required), 0);
    int failed = -1;
    bool bump_missed = false;
    ASSERT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, args, &failed, &bump_missed), 0);
    EXPECT_EQ(failed, -1);
    EXPECT_FALSE(bump_missed);

    // 4 H2D tensors (in1, in4, inout2, inout5) coalesced into 1 H2D call.
    ASSERT_EQ(fx.h2d_calls, 1);
    ASSERT_EQ(fx.h2d_records.size(), 1u);

    // Every slice is 1024-aligned and H2D slices hold exact input bytes.
    for (const auto &a : args) {
        ASSERT_NE(a.dev_ptr, nullptr);
        EXPECT_EQ(reinterpret_cast<uintptr_t>(a.dev_ptr) % kAlign, 0u);
    }
    EXPECT_EQ(std::memcmp(args[1].dev_ptr, in1.data(), in1.size()), 0);
    EXPECT_EQ(std::memcmp(args[2].dev_ptr, inout2.data(), inout2.size()), 0);
    EXPECT_EQ(std::memcmp(args[4].dev_ptr, in4.data(), in4.size()), 0);
    EXPECT_EQ(std::memcmp(args[5].dev_ptr, inout5.data(), inout5.size()), 0);

    // Inter-slice alignment padding inside the coalesced H2D span is zeroed (not 0xCC poison).
    const auto *in1_pad = static_cast<const uint8_t *>(args[1].dev_ptr) + in1.size();
    const size_t pad_bytes = RetainedTempBump::align_up(in1.size()) - in1.size();
    for (size_t p = 0; p < pad_bytes; ++p)
        EXPECT_EQ(in1_pad[p], 0u);

    // Simulate kernel writing updated outputs to OUT/INOUT slices on device.
    auto out0_dev = make_pattern(out0.size(), 0xA0);
    auto inout2_dev = make_pattern(inout2.size(), 0xB0);
    auto out3_dev = make_pattern(out3.size(), 0xC0);
    auto inout5_dev = make_pattern(inout5.size(), 0xD0);
    std::memcpy(args[0].dev_ptr, out0_dev.data(), out0_dev.size());
    std::memcpy(args[2].dev_ptr, inout2_dev.data(), inout2_dev.size());
    std::memcpy(args[3].dev_ptr, out3_dev.data(), out3_dev.size());
    std::memcpy(args[5].dev_ptr, inout5_dev.data(), inout5_dev.size());
    // Poison IN device slices to prove they are not copied back over host IN buffers.
    const auto in1_orig = in1;
    const auto in4_orig = in4;
    std::memset(args[1].dev_ptr, 0xEE, in1.size());
    std::memset(args[4].dev_ptr, 0xEE, in4.size());

    std::vector<TensorLease> leases;
    for (const auto &a : args) {
        leases.push_back({a.host_ptr, a.dev_ptr, a.size, a.needs_copy_in, a.needs_copy_back});
    }

    int failed_lease = -1;
    ASSERT_EQ(
        simpler::host_transfer::copy_back_retained_temp_leases(
            leases.data(), static_cast<int>(leases.size()), &api, fx.retained_addr, fx.retained_size, &failed_lease
        ),
        0
    );
    EXPECT_EQ(failed_lease, -1);
    // 4 D2H tensors (inout2, inout5, out0, out3) coalesced into 1 D2H call.
    ASSERT_EQ(fx.d2h_calls, 1);
    EXPECT_EQ(out0, out0_dev);
    EXPECT_EQ(inout2, inout2_dev);
    EXPECT_EQ(out3, out3_dev);
    EXPECT_EQ(inout5, inout5_dev);
    EXPECT_EQ(in1, in1_orig);
    EXPECT_EQ(in4, in4_orig);
}

TEST(RetainedTempTransferTest, SingleH2dOrSingleD2hBypassesStagingAndCopiesDirect) {
    TransferFixture fx;
    HostApi api = fx.api();

    auto in0 = make_pattern(128, 0x11);
    auto out1 = make_pattern(256, 0x22);
    std::vector<simpler::host_transfer::StagedTempArg> args = {
        {0, in0.data(), nullptr, in0.size(), true, false},
        {1, out1.data(), nullptr, out1.size(), false, true},
    };
    const size_t required = RetainedTempBump::align_up(in0.size()) + RetainedTempBump::align_up(out1.size());
    RetainedTempBump bump;
    ASSERT_EQ(bump.begin_status(&api, required), 0);
    ASSERT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, args), 0);
    ASSERT_EQ(fx.h2d_calls, 1);
    // Direct copy uses caller's exact host pointer (no staging buffer).
    EXPECT_EQ(fx.h2d_records[0].src, in0.data());
    EXPECT_EQ(fx.h2d_records[0].dst, args[0].dev_ptr);
    EXPECT_EQ(fx.h2d_records[0].bytes, in0.size());

    auto out1_dev = make_pattern(out1.size(), 0x77);
    std::memcpy(args[1].dev_ptr, out1_dev.data(), out1_dev.size());
    std::vector<TensorLease> leases = {
        {args[0].host_ptr, args[0].dev_ptr, args[0].size, true, false},
        {args[1].host_ptr, args[1].dev_ptr, args[1].size, false, true},
    };
    ASSERT_EQ(
        simpler::host_transfer::copy_back_retained_temp_leases(
            leases.data(), 2, &api, fx.retained_addr, fx.retained_size
        ),
        0
    );
    ASSERT_EQ(fx.d2h_calls, 1);
    EXPECT_EQ(fx.d2h_records[0].dst, out1.data());
    EXPECT_EQ(fx.d2h_records[0].src, args[1].dev_ptr);
    EXPECT_EQ(out1, out1_dev);
}

TEST(RetainedTempTransferTest, OversizedTensorsStayDirectWhileSmallTensorsStillCoalesce) {
    TransferFixture fx;
    HostApi api = fx.api();

    const size_t big_bytes = simpler::host_transfer::kCoalesceMaxTensorBytes + 64u;
    auto in0 = make_pattern(64, 0x01);
    std::vector<uint8_t> big_inout(big_bytes, 0x5A);
    big_inout.front() = 0x12;
    big_inout.back() = 0x34;
    auto in2 = make_pattern(128, 0x03);
    auto out3 = make_pattern(96, 0x04);
    auto out4 = make_pattern(160, 0x05);

    std::vector<simpler::host_transfer::StagedTempArg> args = {
        {0, in0.data(), nullptr, in0.size(), true, false},
        {1, big_inout.data(), nullptr, big_inout.size(), true, true},
        {2, in2.data(), nullptr, in2.size(), true, false},
        {3, out3.data(), nullptr, out3.size(), false, true},
        {4, out4.data(), nullptr, out4.size(), false, true},
    };
    size_t required = 0;
    for (const auto &a : args)
        required += RetainedTempBump::align_up(a.size);

    RetainedTempBump bump;
    ASSERT_EQ(bump.begin_status(&api, required), 0);
    ASSERT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, args), 0);
    // 1 coalesced H2D for (in0, in2) + 1 direct H2D for big_inout.
    ASSERT_EQ(fx.h2d_calls, 2);
    EXPECT_EQ(fx.h2d_records[1].src, big_inout.data());
    EXPECT_EQ(fx.h2d_records[1].bytes, big_inout.size());
    EXPECT_EQ(std::memcmp(args[0].dev_ptr, in0.data(), in0.size()), 0);
    EXPECT_EQ(std::memcmp(args[2].dev_ptr, in2.data(), in2.size()), 0);
    EXPECT_EQ(std::memcmp(args[1].dev_ptr, big_inout.data(), big_inout.size()), 0);

    auto out3_dev = make_pattern(out3.size(), 0xE1);
    auto out4_dev = make_pattern(out4.size(), 0xE2);
    std::memcpy(args[3].dev_ptr, out3_dev.data(), out3_dev.size());
    std::memcpy(args[4].dev_ptr, out4_dev.data(), out4_dev.size());
    static_cast<uint8_t *>(args[1].dev_ptr)[0] = 0x99;
    static_cast<uint8_t *>(args[1].dev_ptr)[big_bytes - 1] = 0x88;

    std::vector<TensorLease> leases;
    for (const auto &a : args) {
        leases.push_back({a.host_ptr, a.dev_ptr, a.size, a.needs_copy_in, a.needs_copy_back});
    }
    ASSERT_EQ(
        simpler::host_transfer::copy_back_retained_temp_leases(
            leases.data(), static_cast<int>(leases.size()), &api, fx.retained_addr, fx.retained_size
        ),
        0
    );
    // 1 coalesced D2H for (out3, out4) + 1 direct D2H for big_inout.
    ASSERT_EQ(fx.d2h_calls, 2);
    EXPECT_EQ(out3, out3_dev);
    EXPECT_EQ(out4, out4_dev);
    EXPECT_EQ(big_inout.front(), 0x99u);
    EXPECT_EQ(big_inout.back(), 0x88u);
}

TEST(RetainedTempTransferTest, CopyBackPreservesOriginalLeaseOrderUnderHostAliasing) {
    TransferFixture fx;
    HostApi api = fx.api();

    std::vector<uint8_t> shared_host(64, 0);
    std::vector<uint8_t> other_host(64, 0);
    std::vector<simpler::host_transfer::StagedTempArg> args = {
        {0, shared_host.data(), nullptr, shared_host.size(), false, true},
        {1, other_host.data(), nullptr, other_host.size(), true, true},
        {2, shared_host.data(), nullptr, shared_host.size(), false, true},
    };
    const size_t required = 3 * RetainedTempBump::align_up(64);
    RetainedTempBump bump;
    ASSERT_EQ(bump.begin_status(&api, required), 0);
    ASSERT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, args), 0);

    // Lease 0 writes 0x11, lease 2 writes 0x22 to the same host buffer;
    // even though band order places lease 1 (INOUT) before leases 0 & 2 (OUT),
    // replay must preserve index order 0 -> 1 -> 2 so shared_host ends with 0x22.
    std::memset(args[0].dev_ptr, 0x11, 64);
    std::memset(args[1].dev_ptr, 0x33, 64);
    std::memset(args[2].dev_ptr, 0x22, 64);

    std::vector<TensorLease> leases = {
        {args[0].host_ptr, args[0].dev_ptr, 64, false, true},
        {args[1].host_ptr, args[1].dev_ptr, 64, true, true},
        {args[2].host_ptr, args[2].dev_ptr, 64, false, true},
    };
    ASSERT_EQ(
        simpler::host_transfer::copy_back_retained_temp_leases(
            leases.data(), 3, &api, fx.retained_addr, fx.retained_size
        ),
        0
    );
    EXPECT_EQ(fx.d2h_calls, 1);
    EXPECT_EQ(shared_host, std::vector<uint8_t>(64, 0x22));
    EXPECT_EQ(other_host, std::vector<uint8_t>(64, 0x33));
}

TEST(RetainedTempTransferTest, CopyBackSkipsNullAndOutOfRangeLeasesSafely) {
    TransferFixture fx;
    HostApi api = fx.api();

    auto out0 = make_pattern(64, 0x01);
    auto out1 = make_pattern(64, 0x02);
    std::vector<simpler::host_transfer::StagedTempArg> args = {
        {0, out0.data(), nullptr, out0.size(), false, true},
        {1, out1.data(), nullptr, out1.size(), false, true},
    };
    RetainedTempBump bump;
    ASSERT_EQ(bump.begin_status(&api, 2 * kAlign), 0);
    ASSERT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, args), 0);

    std::vector<uint8_t> external_dev(64, 0x7E);
    std::vector<uint8_t> external_host(64, 0x00);
    std::memset(args[0].dev_ptr, 0x41, 64);
    std::memset(args[1].dev_ptr, 0x42, 64);

    std::vector<TensorLease> leases = {
        {out0.data(), args[0].dev_ptr, 64, false, true}, {nullptr, args[0].dev_ptr, 64, false, true},
        {out0.data(), nullptr, 64, false, true},         {external_host.data(), external_dev.data(), 64, false, true},
        {out1.data(), args[1].dev_ptr, 64, false, true},
    };
    ASSERT_EQ(
        simpler::host_transfer::copy_back_retained_temp_leases(
            leases.data(), static_cast<int>(leases.size()), &api, fx.retained_addr, fx.retained_size
        ),
        0
    );
    // 1 coalesced D2H for (out0, out1) + 1 direct D2H for Free external lease.
    EXPECT_EQ(fx.d2h_calls, 2);
    EXPECT_EQ(out0, std::vector<uint8_t>(64, 0x41));
    EXPECT_EQ(out1, std::vector<uint8_t>(64, 0x42));
    EXPECT_EQ(external_host, std::vector<uint8_t>(64, 0x7E));
}

TEST(RetainedTempTransferTest, ErrorPropagationOnH2dAndD2hFailureDoesNotCorruptHostBuffers) {
    TransferFixture fx;
    HostApi api = fx.api();

    auto in0 = make_pattern(64, 0x10);
    auto in1 = make_pattern(64, 0x20);
    std::vector<simpler::host_transfer::StagedTempArg> args = {
        {0, in0.data(), nullptr, in0.size(), true, true},
        {1, in1.data(), nullptr, in1.size(), true, true},
    };
    RetainedTempBump bump;
    ASSERT_EQ(bump.begin_status(&api, 2 * kAlign), 0);

    // 1. H2D failure propagates status code and failed_arg_index.
    fx.fail_h2d_on = 1;
    int failed_arg = -1;
    bool bump_missed = false;
    EXPECT_EQ(
        simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, args, &failed_arg, &bump_missed),
        fx.h2d_error_rc
    );
    EXPECT_EQ(failed_arg, 0);
    EXPECT_FALSE(bump_missed);

    // Recover H2D and populate distinct device results for D2H failure cases.
    fx.fail_h2d_on = 0;
    fx.h2d_calls = 0;
    ASSERT_EQ(bump.begin_status(&api, 2 * kAlign), 0);
    ASSERT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, args), 0);

    // 2. Recoverable per-source D2H error (src == args[0].dev_ptr fails with -17):
    //    Coalesced span read fails, releases staging, and falls back to per-lease direct D2H in
    //    exact lease order so lease 1 still delivers 22 and only lease 0 is reported failed.
    {
        uint8_t out0 = 0;
        uint8_t out1 = 0;
        static_cast<uint8_t *>(args[0].dev_ptr)[0] = 11;
        static_cast<uint8_t *>(args[1].dev_ptr)[0] = 22;
        std::vector<TensorLease> leases = {
            {&out0, args[0].dev_ptr, 1, false, true},
            {&out1, args[1].dev_ptr, 1, false, true},
        };
        fx.d2h_calls = 0;
        fx.fail_d2h_on = 0;
        fx.fail_d2h_src = args[0].dev_ptr;
        fx.d2h_error_rc = -17;
        int failed_lease = -1;
        std::vector<int> reported_failures;
        EXPECT_EQ(
            simpler::host_transfer::copy_back_retained_temp_leases(
                leases.data(), static_cast<int>(leases.size()), &api, fx.retained_addr, fx.retained_size, &failed_lease,
                [&](int idx, int copy_rc) {
                    EXPECT_EQ(copy_rc, -17);
                    reported_failures.push_back(idx);
                }
            ),
            -17
        );
        EXPECT_EQ(failed_lease, 0);
        EXPECT_EQ(reported_failures, (std::vector<int>{0}));
        EXPECT_EQ(out0, 0);
        EXPECT_EQ(out1, 22);
        EXPECT_EQ(fx.d2h_calls, 3);  // 1 failed coalesced span + 2 per-lease fallbacks
        EXPECT_FALSE(fx.staging_checked_out.load(std::memory_order_acquire));
        EXPECT_EQ(fx.staging_acquires.load(), fx.staging_releases.load());
        fx.fail_d2h_src = nullptr;
    }

    // 3. Transient span-only D2H error (only the coalesced span call fails with -17):
    //    Per-lease direct fallback delivers both outputs cleanly and returns 0.
    {
        uint8_t out0 = 0;
        uint8_t out1 = 0;
        std::vector<TensorLease> leases = {
            {&out0, args[0].dev_ptr, 1, false, true},
            {&out1, args[1].dev_ptr, 1, false, true},
        };
        fx.d2h_calls = 0;
        fx.fail_d2h_on = 1;
        fx.d2h_error_rc = -17;
        int failed_lease = -1;
        std::vector<int> reported_failures;
        EXPECT_EQ(
            simpler::host_transfer::copy_back_retained_temp_leases(
                leases.data(), static_cast<int>(leases.size()), &api, fx.retained_addr, fx.retained_size, &failed_lease,
                [&](int idx, int) {
                    reported_failures.push_back(idx);
                }
            ),
            0
        );
        EXPECT_EQ(failed_lease, -1);
        EXPECT_TRUE(reported_failures.empty());
        EXPECT_EQ(out0, 11);
        EXPECT_EQ(out1, 22);
        EXPECT_EQ(fx.d2h_calls, 3);
        EXPECT_FALSE(fx.staging_checked_out.load(std::memory_order_acquire));
        EXPECT_EQ(fx.staging_acquires.load(), fx.staging_releases.load());
    }

    // 4. Fatal device error (507018) on coalesced D2H: do not retry failed span leases
    //    against a faulted context; keep span host buffers untouched while preserving
    //    best-effort reporting.
    {
        const auto in0_before = in0;
        const auto in1_before = in1;
        std::vector<uint8_t> direct_dev(64, 0x55);
        std::vector<uint8_t> direct_host(64, 0x00);
        std::vector<TensorLease> leases = {
            {in0.data(), args[0].dev_ptr, 64, true, true},
            {in1.data(), args[1].dev_ptr, 64, true, true},
            {direct_host.data(), direct_dev.data(), 64, false, true},
        };
        fx.d2h_calls = 0;
        fx.fail_d2h_on = 1;
        fx.d2h_error_rc = 507018;
        int failed_lease = -1;
        std::vector<int> reported_failures;
        EXPECT_EQ(
            simpler::host_transfer::copy_back_retained_temp_leases(
                leases.data(), static_cast<int>(leases.size()), &api, fx.retained_addr, fx.retained_size, &failed_lease,
                [&](int idx, int copy_rc) {
                    EXPECT_EQ(copy_rc, 507018);
                    reported_failures.push_back(idx);
                }
            ),
            507018
        );
        EXPECT_EQ(failed_lease, 1);
        EXPECT_EQ(reported_failures, (std::vector<int>{0, 1}));
        EXPECT_EQ(fx.d2h_calls, 2);  // 1 fatal coalesced span (no per-lease retry) + 1 direct lease
        EXPECT_EQ(in0, in0_before);
        EXPECT_EQ(in1, in1_before);
        EXPECT_EQ(direct_host, direct_dev);
        EXPECT_FALSE(fx.staging_checked_out.load(std::memory_order_acquire));
        EXPECT_EQ(fx.staging_acquires.load(), fx.staging_releases.load());
    }
}

TEST(RetainedTempTransferTest, SameSlotOverlappingTransfersSerializeCheckoutAndFallbackWithoutCorruption) {
    TransferFixture fx;
    HostApi api = fx.api();

    // Prepare Run 1's retired device slices and Run 2's active device slices in two
    // distinct device buffers (as happens after retire_run_workspace detaches slot 0).
    std::vector<uint8_t> run1_dev(4 * kAlign, 0);
    std::vector<uint8_t> run2_dev(4 * kAlign, 0);
    auto run1_out0_expected = make_pattern(311, 0x41);
    auto run1_out1_expected = make_pattern(777, 0x52);
    std::memcpy(run1_dev.data(), run1_out0_expected.data(), run1_out0_expected.size());
    std::memcpy(run1_dev.data() + kAlign, run1_out1_expected.data(), run1_out1_expected.size());

    std::vector<uint8_t> run1_out0(run1_out0_expected.size(), 0);
    std::vector<uint8_t> run1_out1(run1_out1_expected.size(), 0);
    std::vector<TensorLease> run1_leases = {
        {run1_out0.data(), run1_dev.data(), run1_out0.size(), false, true},
        {run1_out1.data(), run1_dev.data() + kAlign, run1_out1.size(), false, true},
    };

    auto run2_in0 = make_pattern(512, 0x11);
    auto run2_in1 = make_pattern(900, 0x22);
    std::vector<simpler::host_transfer::StagedTempArg> run2_args = {
        {0, run2_in0.data(), nullptr, run2_in0.size(), true, false},
        {1, run2_in1.data(), nullptr, run2_in1.size(), true, false},
    };
    RetainedTempBump run2_bump;
    run2_bump.begin_buffer(run2_dev.data(), run2_dev.size());

    // Thread A parks inside coalesced H2D while holding the slot's staging checkout.
    std::promise<void> h2d_entered;
    auto h2d_entered_fut = h2d_entered.get_future();
    std::promise<void> h2d_release;
    fx.h2d_entered = &h2d_entered;
    fx.h2d_release = h2d_release.get_future().share();

    int h2d_rc = -1;
    bool h2d_released = false;
    std::thread h2d_thread([&]() {
        h2d_rc = simpler::host_transfer::slice_and_copy_in_retained_temp_args(run2_bump, &api, run2_args);
    });
    struct JoinH2dGuard {
        std::promise<void> &release;
        bool &released;
        std::thread &thread;
        ~JoinH2dGuard() {
            if (!released) {
                released = true;
                release.set_value();
            }
            if (thread.joinable()) thread.join();
        }
    } join_h2d{h2d_release, h2d_released, h2d_thread};
    ASSERT_EQ(h2d_entered_fut.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_TRUE(fx.staging_checked_out.load(std::memory_order_acquire));

    // Thread B (current thread) runs Run 1's copy-back on the SAME slot while Thread A
    // holds the checkout: must observe busy, fall back cleanly to 2 direct D2H copies,
    // and never touch Thread A's checked-out staging buffer.
    ASSERT_EQ(
        simpler::host_transfer::copy_back_retained_temp_leases(
            run1_leases.data(), static_cast<int>(run1_leases.size()), &api, run1_dev.data(), run1_dev.size()
        ),
        0
    );
    EXPECT_EQ(fx.staging_busy_rejections.load(), 1);
    EXPECT_EQ(fx.d2h_calls, 2);
    EXPECT_EQ(run1_out0, run1_out0_expected);
    EXPECT_EQ(run1_out1, run1_out1_expected);

    h2d_released = true;
    h2d_release.set_value();
    h2d_thread.join();

    ASSERT_EQ(h2d_rc, 0);
    EXPECT_EQ(fx.h2d_calls, 1);
    EXPECT_FALSE(fx.staging_checked_out.load(std::memory_order_acquire));
    EXPECT_EQ(fx.staging_acquires.load(), 1);
    EXPECT_EQ(fx.staging_releases.load(), 1);
    EXPECT_EQ(std::memcmp(run2_args[0].dev_ptr, run2_in0.data(), run2_in0.size()), 0);
    EXPECT_EQ(std::memcmp(run2_args[1].dev_ptr, run2_in1.data(), run2_in1.size()), 0);

    // Once released, the slot's pinned staging is available for coalesced D2H again.
    std::fill(run1_out0.begin(), run1_out0.end(), 0);
    std::fill(run1_out1.begin(), run1_out1.end(), 0);
    ASSERT_EQ(
        simpler::host_transfer::copy_back_retained_temp_leases(
            run1_leases.data(), static_cast<int>(run1_leases.size()), &api, run1_dev.data(), run1_dev.size()
        ),
        0
    );
    EXPECT_EQ(fx.d2h_calls, 3);  // +1 coalesced D2H call
    EXPECT_EQ(fx.staging_acquires.load(), 2);
    EXPECT_EQ(fx.staging_releases.load(), 2);
    EXPECT_EQ(run1_out0, run1_out0_expected);
    EXPECT_EQ(run1_out1, run1_out1_expected);
}

TEST(RetainedTempTransferTest, ReusedDirtyStagingBufferStillZeroesAlignmentGaps) {
    TransferFixture fx;
    HostApi api = fx.api();

    // Run 1 fills the pooled staging buffer completely with 0xAA bytes.
    std::vector<uint8_t> fill0(2 * kAlign, 0xAA);
    std::vector<uint8_t> fill1(2 * kAlign, 0xAA);
    std::vector<simpler::host_transfer::StagedTempArg> warm = {
        {0, fill0.data(), nullptr, fill0.size(), true, false},
        {1, fill1.data(), nullptr, fill1.size(), true, false},
    };
    RetainedTempBump bump;
    ASSERT_EQ(bump.begin_status(&api, 4 * kAlign), 0);
    ASSERT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, warm), 0);
    EXPECT_EQ(fx.h2d_calls, 1);

    // Run 2 reuses the pooled dirty buffer with non-aligned sizes; the alignment
    // gap between slice 0 and slice 1 must be explicitly zeroed by pack_band.
    std::memset(fx.retained_addr, 0xCC, fx.retained_size);
    auto a0 = make_pattern(33, 0x15);
    auto a1 = make_pattern(45, 0x25);
    std::vector<simpler::host_transfer::StagedTempArg> args = {
        {0, a0.data(), nullptr, a0.size(), true, false},
        {1, a1.data(), nullptr, a1.size(), true, false},
    };
    ASSERT_EQ(bump.begin_status(&api, 2 * kAlign), 0);
    ASSERT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, args), 0);
    EXPECT_EQ(fx.h2d_calls, 2);
    EXPECT_EQ(std::memcmp(args[0].dev_ptr, a0.data(), a0.size()), 0);
    EXPECT_EQ(std::memcmp(args[1].dev_ptr, a1.data(), a1.size()), 0);
    const auto *pad = static_cast<const uint8_t *>(args[0].dev_ptr) + a0.size();
    for (size_t p = 0; p < kAlign - a0.size(); ++p)
        EXPECT_EQ(pad[p], 0u);
}

TEST(RetainedTempTransferTest, SpanCapSplitsCoalescedBatchAndFallsBackDirectForOverflow) {
    TransferFixture fx;
    HostApi api = fx.api();

    // 5 x 4 MiB INOUT tensors: first 4 fit exactly in kCoalesceMaxSpanBytes (16 MiB)
    // and coalesce into 1 H2D + 1 D2H; the 5th overflows to direct H2D + direct D2H.
    constexpr size_t kChunk = simpler::host_transfer::kCoalesceMaxTensorBytes;
    std::vector<std::vector<uint8_t>> bufs;
    std::vector<simpler::host_transfer::StagedTempArg> args;
    for (int i = 0; i < 5; ++i) {
        bufs.emplace_back(kChunk, static_cast<uint8_t>(0x10 + i));
        bufs.back().front() = static_cast<uint8_t>(0xA0 + i);
        bufs.back().back() = static_cast<uint8_t>(0xB0 + i);
    }
    for (int i = 0; i < 5; ++i)
        args.push_back({i, bufs[static_cast<size_t>(i)].data(), nullptr, kChunk, true, true});

    RetainedTempBump bump;
    ASSERT_EQ(bump.begin_status(&api, 5 * RetainedTempBump::align_up(kChunk)), 0);
    ASSERT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, args), 0);
    ASSERT_EQ(fx.h2d_calls, 2);
    EXPECT_EQ(fx.h2d_records[0].bytes, 4 * kChunk);
    EXPECT_EQ(fx.h2d_records[1].src, bufs[4].data());
    EXPECT_EQ(fx.h2d_records[1].bytes, kChunk);

    std::vector<TensorLease> leases;
    for (int i = 0; i < 5; ++i) {
        auto *dev = static_cast<uint8_t *>(args[static_cast<size_t>(i)].dev_ptr);
        dev[0] = static_cast<uint8_t>(0xC0 + i);
        dev[kChunk - 1] = static_cast<uint8_t>(0xD0 + i);
        leases.push_back(
            {args[static_cast<size_t>(i)].host_ptr, args[static_cast<size_t>(i)].dev_ptr, kChunk, true, true}
        );
    }
    ASSERT_EQ(
        simpler::host_transfer::copy_back_retained_temp_leases(
            leases.data(), 5, &api, fx.retained_addr, fx.retained_size
        ),
        0
    );
    ASSERT_EQ(fx.d2h_calls, 2);
    for (int i = 0; i < 5; ++i) {
        EXPECT_EQ(bufs[static_cast<size_t>(i)].front(), static_cast<uint8_t>(0xC0 + i));
        EXPECT_EQ(bufs[static_cast<size_t>(i)].back(), static_cast<uint8_t>(0xD0 + i));
    }
}

TEST(RetainedTempTransferTest, HandlesZeroSizeArgsNullHostPtrAndBumpMissCleanly) {
    TransferFixture fx;
    HostApi api = fx.api();

    // 1. Zero-size args with nullptr host_ptr take no slice and issue no copies.
    RetainedTempBump empty_bump;
    ASSERT_EQ(empty_bump.begin_status(&api, 0), 0);
    std::vector<simpler::host_transfer::StagedTempArg> zero_single = {
        {0, nullptr, reinterpret_cast<void *>(0x1), 0, true, true},
    };
    EXPECT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(empty_bump, &api, zero_single), 0);
    EXPECT_EQ(zero_single[0].dev_ptr, nullptr);
    EXPECT_EQ(fx.h2d_calls, 0);

    auto valid = make_pattern(64, 0x33);
    std::vector<simpler::host_transfer::StagedTempArg> zero_mixed = {
        {0, nullptr, reinterpret_cast<void *>(0x1), 0, true, true},
        {1, valid.data(), nullptr, valid.size(), true, false},
    };
    RetainedTempBump small_bump;
    ASSERT_EQ(small_bump.begin_status(&api, kAlign), 0);
    ASSERT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(small_bump, &api, zero_mixed), 0);
    EXPECT_EQ(zero_mixed[0].dev_ptr, nullptr);
    EXPECT_NE(zero_mixed[1].dev_ptr, nullptr);
    EXPECT_EQ(fx.h2d_calls, 1);

    // Zero-size lease is skipped without calling copy_from_device.
    std::vector<TensorLease> zero_leases = {
        {valid.data(), zero_mixed[1].dev_ptr, 0, false, true},
    };
    EXPECT_EQ(
        simpler::host_transfer::copy_back_retained_temp_leases(
            zero_leases.data(), 1, &api, fx.retained_addr, fx.retained_size
        ),
        0
    );
    EXPECT_EQ(fx.d2h_calls, 0);

    // 2. Non-empty needs_copy_in with null host_ptr fails cleanly without calling copy_to_device.
    std::vector<simpler::host_transfer::StagedTempArg> null_host = {
        {3, valid.data(), nullptr, valid.size(), true, false},
        {7, nullptr, nullptr, 64, true, false},
    };
    ASSERT_EQ(small_bump.begin_status(&api, 2 * kAlign), 0);
    int failed_arg = -1;
    bool bump_missed = false;
    EXPECT_NE(
        simpler::host_transfer::slice_and_copy_in_retained_temp_args(
            small_bump, &api, null_host, &failed_arg, &bump_missed
        ),
        0
    );
    EXPECT_EQ(failed_arg, 7);
    EXPECT_FALSE(bump_missed);
    EXPECT_EQ(fx.h2d_calls, 1);

    // 3. Bump miss (including huge wrapping size > SIZE_MAX - kAlign) reports bump_missed and arg_index.
    std::vector<simpler::host_transfer::StagedTempArg> huge_args = {
        {4, valid.data(), nullptr, valid.size(), true, false},
        {9, valid.data(), nullptr, std::numeric_limits<size_t>::max() - 10u, true, false},
    };
    ASSERT_EQ(small_bump.begin_status(&api, 2 * kAlign), 0);
    failed_arg = -1;
    bump_missed = false;
    EXPECT_NE(
        simpler::host_transfer::slice_and_copy_in_retained_temp_args(
            small_bump, &api, huge_args, &failed_arg, &bump_missed
        ),
        0
    );
    EXPECT_EQ(failed_arg, 9);
    EXPECT_TRUE(bump_missed);
}

TEST(RetainedTempTransferTest, CopyBackBoundsChecksOutOfRangeAndDisjointRuns) {
    TransferFixture fx;
    HostApi api = fx.api();

    // Allocate an intentionally unaligned retained region inside a larger backing buffer
    // so we can place leases strictly below, strictly above, and straddling the end.
    std::vector<uint8_t> backing(10 * kAlign, 0);
    uint8_t *raw_unaligned = backing.data() + kAlign + 37;
    const size_t raw_size = 5 * kAlign;
    fx.retained_addr = raw_unaligned;
    fx.retained_size = raw_size;

    uint8_t *below_dev = backing.data() + 16;
    uint8_t *straddle_dev = raw_unaligned + raw_size - 16;
    uint8_t *above_dev = raw_unaligned + raw_size + 64;
    std::memset(below_dev, 0x11, 32);
    std::memset(straddle_dev, 0x22, 32);
    std::memset(above_dev, 0x33, 32);

    // Inside retained region: two disjoint runs separated by a gap >= kAlign (e.g. an intervening IN slice):
    // Run A (1 lease at +64) and Run B (2 adjacent leases at +2*kAlign and +3*kAlign).
    uint8_t *in_a0 = raw_unaligned + 64;
    uint8_t *in_b0 = raw_unaligned + 2 * kAlign;
    uint8_t *in_b1 = raw_unaligned + 3 * kAlign;
    std::memset(in_a0, 0x44, 64);
    std::memset(in_b0, 0x55, 64);
    std::memset(in_b1, 0x66, 64);

    std::vector<uint8_t> h_below(32, 0), h_straddle(32, 0), h_above(32, 0);
    std::vector<uint8_t> h_a0(64, 0), h_b0(64, 0), h_b1(64, 0);
    std::vector<TensorLease> leases = {
        {h_below.data(), below_dev, 32, false, true},       {h_a0.data(), in_a0, 64, false, true},
        {h_straddle.data(), straddle_dev, 32, false, true}, {h_b0.data(), in_b0, 64, false, true},
        {h_above.data(), above_dev, 32, false, true},       {h_b1.data(), in_b1, 64, false, true},
    };

    ASSERT_EQ(
        simpler::host_transfer::copy_back_retained_temp_leases(
            leases.data(), static_cast<int>(leases.size()), &api, fx.retained_addr, fx.retained_size
        ),
        0
    );
    // Only (in_b0, in_b1) coalesce into 1 D2H; the 4 others (below, in_a0, straddle, above) stay direct => 5 calls.
    EXPECT_EQ(fx.d2h_calls, 5);
    EXPECT_EQ(h_below, std::vector<uint8_t>(32, 0x11));
    EXPECT_EQ(h_straddle, std::vector<uint8_t>(32, 0x22));
    EXPECT_EQ(h_above, std::vector<uint8_t>(32, 0x33));
    EXPECT_EQ(h_a0, std::vector<uint8_t>(64, 0x44));
    EXPECT_EQ(h_b0, std::vector<uint8_t>(64, 0x55));
    EXPECT_EQ(h_b1, std::vector<uint8_t>(64, 0x66));
}

TEST(RetainedTempTransferTest, AbsentOrFailingPinnedStagingFallsBackDirectWithoutDoubleCopy) {
    for (bool use_null_hook : {true, false}) {
        TransferFixture fx;
        fx.fail_staging = !use_null_hook;
        HostApi api = use_null_hook ? fx.api_without_staging() : fx.api();

        auto in0 = make_pattern(128, 0x11);
        auto inout1 = make_pattern(256, 0x22);
        auto out2 = make_pattern(96, 0x33);
        std::vector<simpler::host_transfer::StagedTempArg> args = {
            {0, in0.data(), nullptr, in0.size(), true, false},
            {1, inout1.data(), nullptr, inout1.size(), true, true},
            {2, out2.data(), nullptr, out2.size(), false, true},
        };
        size_t required = 0;
        for (const auto &a : args)
            required += RetainedTempBump::align_up(a.size);
        RetainedTempBump bump;
        ASSERT_EQ(bump.begin_status(&api, required), 0);
        ASSERT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, args), 0);
        ASSERT_EQ(fx.h2d_calls, 2);
        EXPECT_EQ(fx.h2d_records[0].src, in0.data());
        EXPECT_EQ(fx.h2d_records[1].src, inout1.data());

        auto inout1_dev = make_pattern(inout1.size(), 0x81);
        auto out2_dev = make_pattern(out2.size(), 0x82);
        std::memcpy(args[1].dev_ptr, inout1_dev.data(), inout1_dev.size());
        std::memcpy(args[2].dev_ptr, out2_dev.data(), out2_dev.size());
        std::vector<TensorLease> leases = {
            {args[0].host_ptr, args[0].dev_ptr, args[0].size, true, false},
            {args[1].host_ptr, args[1].dev_ptr, args[1].size, true, true},
            {args[2].host_ptr, args[2].dev_ptr, args[2].size, false, true},
        };
        ASSERT_EQ(
            simpler::host_transfer::copy_back_retained_temp_leases(
                leases.data(), 3, &api, fx.retained_addr, fx.retained_size
            ),
            0
        );
        ASSERT_EQ(fx.d2h_calls, 2);
        EXPECT_EQ(fx.d2h_records[0].dst, inout1.data());
        EXPECT_EQ(fx.d2h_records[1].dst, out2.data());
        EXPECT_EQ(inout1, inout1_dev);
        EXPECT_EQ(out2, out2_dev);
    }
}
