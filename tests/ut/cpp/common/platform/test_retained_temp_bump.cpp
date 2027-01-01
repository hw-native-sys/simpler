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

#if defined(__linux__)
#include <dirent.h>
#endif
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "common/host_api.h"

#include "utils/host_tensor_transfers.h"
#include "utils/program_input_layout.h"
#include "utils/program_tensor_args.h"
#include "utils/retained_temp_bump.h"
#include "utils/retained_temp_transfer.h"
#include "worker/native_call_arguments.h"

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

int fake_acquire_retained_temp(
    void *runner_ctx, uint32_t pipeline_slot, size_t bytes, void **addr_out, size_t *size_out
) {
    ++g_slot->acquire_count;
    fake_get_retained_temp_buffer(runner_ctx, pipeline_slot, addr_out, size_out);
    if (bytes == 0 || bytes <= *size_out) return 0;
    if (*addr_out != nullptr) fake_device_free(runner_ctx, *addr_out);
    void *grown = fake_device_malloc(runner_ctx, bytes);
    g_slot->addr = grown;
    g_slot->size = grown == nullptr ? 0 : bytes;
    *addr_out = g_slot->addr;
    *size_out = g_slot->size;
    return grown == nullptr ? -1 : 0;
}

const HostApiOps &fake_ops() {
    static const HostApiOps ops = []() {
        HostApiOps result{};
        result.device_malloc = fake_device_malloc;
        result.device_free = fake_device_free;
        result.get_retained_temp_buffer = fake_get_retained_temp_buffer;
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
    int staging_error_rc = -1;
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
        if (f->fail_staging) return f->staging_error_rc;
        if (bytes == 0 || alignment == 0 || (alignment & (alignment - 1)) != 0) return -1;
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

template <typename OnCopyError = simpler::host_transfer::NoopCopyError>
int copy_back_outputs(
    const std::vector<simpler::host_transfer::StagedTempArg> &args, const HostApi *api, void *retained, size_t bytes,
    int *last_failed_index = nullptr, OnCopyError on_error = {}
) {
    ChipStorageTaskArgs accepted;
    for (const auto &arg : args) {
        EXPECT_EQ(arg.arg_index, accepted.tensor_count());
        const uint32_t shape[] = {static_cast<uint32_t>(arg.size)};
        accepted.add_tensor(
            make_tensor_external(arg.host_ptr, shape, 1, DataType::UINT8, AddressSpace::HOST, TensorTransfer::H2D)
        );
        auto &tensor = accepted.tensor(arg.arg_index);
        if (arg.needs_copy_back) tensor.tag = arg.needs_copy_in ? TensorArgType::INOUT : TensorArgType::OUTPUT_EXISTING;
    }
    HostTensorTransfers transfers;
    transfers.bind(accepted);
    auto device_address = [&](int i) {
        return args.at(static_cast<size_t>(i)).dev_ptr;
    };
    return simpler::host_transfer::copy_back_retained_temp_outputs(
        transfers, device_address, api, retained, bytes, last_failed_index, on_error
    );
}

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

    int failed_output = -1;
    ASSERT_EQ(copy_back_outputs(args, &api, fx.retained_addr, fx.retained_size, &failed_output), 0);
    EXPECT_EQ(failed_output, -1);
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
    ASSERT_EQ(copy_back_outputs(args, &api, fx.retained_addr, fx.retained_size), 0);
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

    ASSERT_EQ(copy_back_outputs(args, &api, fx.retained_addr, fx.retained_size), 0);
    // 1 coalesced D2H for (out3, out4) + 1 direct D2H for big_inout.
    ASSERT_EQ(fx.d2h_calls, 2);
    EXPECT_EQ(out3, out3_dev);
    EXPECT_EQ(out4, out4_dev);
    EXPECT_EQ(big_inout.front(), 0x99u);
    EXPECT_EQ(big_inout.back(), 0x88u);
}

TEST(RetainedTempTransferTest, CopyBackPreservesOriginalArgumentOrderUnderHostAliasing) {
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

    // Arguments 0 and 2 share a host buffer. Band order puts INOUT argument 1 first.
    // Copy-back must preserve argument order so the final write to shared_host comes from argument 2.
    std::memset(args[0].dev_ptr, 0x11, 64);
    std::memset(args[1].dev_ptr, 0x33, 64);
    std::memset(args[2].dev_ptr, 0x22, 64);

    ASSERT_EQ(copy_back_outputs(args, &api, fx.retained_addr, fx.retained_size), 0);
    EXPECT_EQ(fx.d2h_calls, 1);
    EXPECT_EQ(shared_host, std::vector<uint8_t>(64, 0x22));
    EXPECT_EQ(other_host, std::vector<uint8_t>(64, 0x33));
}

TEST(RetainedTempTransferTest, CopyBackSkipsNullPointersAndCopiesExternalOutputsDirectly) {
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

    const std::vector<simpler::host_transfer::StagedTempArg> outputs = {
        {0, out0.data(), args[0].dev_ptr, 64, false, true},
        {1, nullptr, args[0].dev_ptr, 64, false, true},
        {2, out0.data(), nullptr, 64, false, true},
        {3, external_host.data(), external_dev.data(), 64, false, true},
        {4, out1.data(), args[1].dev_ptr, 64, false, true},
    };
    ASSERT_EQ(copy_back_outputs(outputs, &api, fx.retained_addr, fx.retained_size), 0);
    // The two retained outputs coalesce. The external device buffer uses direct D2H.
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
    //    Retry each output in argument order so argument 1 still delivers 22
    //    and only argument 0 is reported failed.
    {
        uint8_t out0 = 0;
        uint8_t out1 = 0;
        static_cast<uint8_t *>(args[0].dev_ptr)[0] = 11;
        static_cast<uint8_t *>(args[1].dev_ptr)[0] = 22;
        const std::vector<simpler::host_transfer::StagedTempArg> outputs = {
            {0, &out0, args[0].dev_ptr, 1, false, true},
            {1, &out1, args[1].dev_ptr, 1, false, true},
        };
        fx.d2h_calls = 0;
        fx.fail_d2h_on = 0;
        fx.fail_d2h_src = args[0].dev_ptr;
        fx.d2h_error_rc = -17;
        int failed_output = -1;
        std::vector<int> reported_failures;
        EXPECT_EQ(
            copy_back_outputs(
                outputs, &api, fx.retained_addr, fx.retained_size, &failed_output,
                [&](int idx, int copy_rc) {
                    EXPECT_EQ(copy_rc, -17);
                    reported_failures.push_back(idx);
                }
            ),
            -17
        );
        EXPECT_EQ(failed_output, 0);
        EXPECT_EQ(reported_failures, (std::vector<int>{0}));
        EXPECT_EQ(out0, 0);
        EXPECT_EQ(out1, 22);
        EXPECT_EQ(fx.d2h_calls, 3);  // 1 failed coalesced span + 2 per-output fallbacks
        EXPECT_FALSE(fx.staging_checked_out.load(std::memory_order_acquire));
        EXPECT_EQ(fx.staging_acquires.load(), fx.staging_releases.load());
        fx.fail_d2h_src = nullptr;
    }

    // 3. Transient span-only D2H error (only the coalesced span call fails with -17):
    //    Per-output direct fallback delivers both outputs cleanly and returns 0.
    {
        uint8_t out0 = 0;
        uint8_t out1 = 0;
        const std::vector<simpler::host_transfer::StagedTempArg> outputs = {
            {0, &out0, args[0].dev_ptr, 1, false, true},
            {1, &out1, args[1].dev_ptr, 1, false, true},
        };
        fx.d2h_calls = 0;
        fx.fail_d2h_on = 1;
        fx.d2h_error_rc = -17;
        int failed_output = -1;
        std::vector<int> reported_failures;
        EXPECT_EQ(
            copy_back_outputs(
                outputs, &api, fx.retained_addr, fx.retained_size, &failed_output,
                [&](int idx, int) {
                    reported_failures.push_back(idx);
                }
            ),
            0
        );
        EXPECT_EQ(failed_output, -1);
        EXPECT_TRUE(reported_failures.empty());
        EXPECT_EQ(out0, 11);
        EXPECT_EQ(out1, 22);
        EXPECT_EQ(fx.d2h_calls, 3);
        EXPECT_FALSE(fx.staging_checked_out.load(std::memory_order_acquire));
        EXPECT_EQ(fx.staging_acquires.load(), fx.staging_releases.load());
    }

    // 4. A fatal span error leaves all host buffers untouched: report every
    //    failed span member, do not retry the span, and do not dispatch further
    //    direct D2H callbacks against the faulted context.
    for (const int fatal_rc : {507018, 507899}) {
        const auto in0_before = in0;
        const auto in1_before = in1;
        std::vector<uint8_t> direct_dev(64, 0x55);
        std::vector<uint8_t> direct_host(64, 0x00);
        const auto direct_host_before = direct_host;
        auto outputs = args;
        outputs.push_back({2, direct_host.data(), direct_dev.data(), 64, false, true});
        fx.d2h_calls = 0;
        fx.fail_d2h_on = 1;
        fx.d2h_error_rc = fatal_rc;
        int failed_output = -1;
        std::vector<int> reported_failures;
        EXPECT_EQ(
            copy_back_outputs(
                outputs, &api, fx.retained_addr, fx.retained_size, &failed_output,
                [&](int idx, int copy_rc) {
                    EXPECT_EQ(copy_rc, fatal_rc);
                    reported_failures.push_back(idx);
                }
            ),
            fatal_rc
        );
        EXPECT_EQ(failed_output, 1);
        EXPECT_EQ(reported_failures, (std::vector<int>{0, 1}));
        EXPECT_EQ(fx.d2h_calls, 1);
        EXPECT_EQ(in0, in0_before);
        EXPECT_EQ(in1, in1_before);
        EXPECT_EQ(direct_host, direct_host_before);
        EXPECT_FALSE(fx.staging_checked_out.load(std::memory_order_acquire));
        EXPECT_EQ(fx.staging_acquires.load(), fx.staging_releases.load());
    }
}

TEST(RetainedTempTransferTest, CoalescedErrorsUseOriginalArgumentIndices) {
    TransferFixture fx;
    HostApi api = fx.api();

    // Input-only arguments separate the outputs, whose device order is reversed.
    std::vector<uint8_t> host{1, 2, 3, 4};
    std::vector<uint8_t> device(2 * kAlign, 0);
    const std::vector<simpler::host_transfer::StagedTempArg> args = {
        {0, &host[0], nullptr, 1, true, false},
        {1, &host[1], device.data() + kAlign, 1, false, true},
        {2, &host[2], nullptr, 1, true, false},
        {3, &host[3], device.data(), 1, true, true},
    };
    fx.fail_d2h_on = 1;
    fx.d2h_error_rc = 507018;
    int failed_output = -1;
    std::vector<int> failures;
    EXPECT_EQ(
        copy_back_outputs(
            args, &api, device.data(), device.size(), &failed_output,
            [&](int i, int rc) {
                EXPECT_EQ(rc, fx.d2h_error_rc);
                failures.push_back(i);
            }
        ),
        fx.d2h_error_rc
    );
    EXPECT_EQ(fx.d2h_calls, 1);
    EXPECT_EQ(failures, (std::vector<int>{1, 3}));
    EXPECT_EQ(failed_output, 3);
    EXPECT_EQ(host, (std::vector<uint8_t>{1, 2, 3, 4}));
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
    const std::vector<simpler::host_transfer::StagedTempArg> run1_args = {
        {0, run1_out0.data(), run1_dev.data(), run1_out0.size(), false, true},
        {1, run1_out1.data(), run1_dev.data() + kAlign, run1_out1.size(), false, true},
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
    ASSERT_EQ(copy_back_outputs(run1_args, &api, run1_dev.data(), run1_dev.size()), 0);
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
    ASSERT_EQ(copy_back_outputs(run1_args, &api, run1_dev.data(), run1_dev.size()), 0);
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

TEST(RetainedTempTransferTest, OutputBudgetCannotSplitPackedProgramInputs) {
    TransferFixture fx;
    HostApi api = fx.api();
    constexpr size_t kChunk = simpler::host_transfer::kCoalesceMaxTensorBytes;
    uint32_t in = 0, inout = 0;
    alignas(kAlign) uint32_t snapshot[kAlign / sizeof(uint32_t) + 1]{};
    snapshot[0] = 7;
    snapshot[kAlign / sizeof(uint32_t)] = 29;
    const void *inputs[] = {snapshot, nullptr, nullptr, nullptr, nullptr, snapshot + kAlign / sizeof(uint32_t)};
    api.set_program_inputs(inputs);

    // Four OUTs fill the entire readback budget before the final INOUT.
    std::vector<uint8_t> output(kChunk);
    std::vector<simpler::host_transfer::StagedTempArg> args{{0, &in, nullptr, sizeof(in), true, false}};
    for (int i = 1; i <= 4; ++i)
        args.push_back({i, output.data(), nullptr, kChunk, false, true});
    args.push_back({5, &inout, nullptr, sizeof(inout), true, true});

    RetainedTempBump bump;
    ASSERT_EQ(bump.begin_status(&api, 4 * kChunk + 2 * kAlign), 0);
    ASSERT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, args), 0);
    ASSERT_EQ(fx.h2d_calls, 1);
    EXPECT_EQ(fx.h2d_records[0].src, snapshot);
    EXPECT_EQ(fx.h2d_records[0].bytes, kAlign + sizeof(inout));
    EXPECT_EQ(*static_cast<uint32_t *>(args.front().dev_ptr), 7u);
    EXPECT_EQ(*static_cast<uint32_t *>(args.back().dev_ptr), 29u);

    for (int i = 1; i <= 4; ++i)
        *static_cast<uint8_t *>(args[i].dev_ptr) = static_cast<uint8_t>(i);
    *static_cast<uint32_t *>(args.back().dev_ptr) = 31;
    ASSERT_EQ(copy_back_outputs(args, &api, fx.retained_addr, fx.retained_size), 0);
    EXPECT_EQ(output.front(), 4);  // Aliasing OUTs are still delivered in argument order.
    EXPECT_EQ(inout, 31u);
    EXPECT_EQ(fx.d2h_calls, 2);
    for (const auto &copy : fx.d2h_records)
        EXPECT_LE(copy.bytes, simpler::host_transfer::kCoalesceMaxSpanBytes);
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

    for (int i = 0; i < 5; ++i) {
        auto *dev = static_cast<uint8_t *>(args[static_cast<size_t>(i)].dev_ptr);
        dev[0] = static_cast<uint8_t>(0xC0 + i);
        dev[kChunk - 1] = static_cast<uint8_t>(0xD0 + i);
    }
    ASSERT_EQ(copy_back_outputs(args, &api, fx.retained_addr, fx.retained_size), 0);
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

    // The zero-size output never reaches copy_from_device.
    const std::vector<simpler::host_transfer::StagedTempArg> zero_output = {
        {0, valid.data(), zero_mixed[1].dev_ptr, 0, false, true},
    };
    EXPECT_EQ(copy_back_outputs(zero_output, &api, fx.retained_addr, fx.retained_size), 0);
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
    // so we can place outputs strictly below, strictly above, and straddling the end.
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
    // Run A (1 output at +64) and Run B (2 adjacent outputs at +2*kAlign and +3*kAlign).
    uint8_t *in_a0 = raw_unaligned + 64;
    uint8_t *in_b0 = raw_unaligned + 2 * kAlign;
    uint8_t *in_b1 = raw_unaligned + 3 * kAlign;
    std::memset(in_a0, 0x44, 64);
    std::memset(in_b0, 0x55, 64);
    std::memset(in_b1, 0x66, 64);

    std::vector<uint8_t> h_below(32, 0), h_straddle(32, 0), h_above(32, 0);
    std::vector<uint8_t> h_a0(64, 0), h_b0(64, 0), h_b1(64, 0);
    const std::vector<simpler::host_transfer::StagedTempArg> outputs = {
        {0, h_below.data(), below_dev, 32, false, true},       {1, h_a0.data(), in_a0, 64, false, true},
        {2, h_straddle.data(), straddle_dev, 32, false, true}, {3, h_b0.data(), in_b0, 64, false, true},
        {4, h_above.data(), above_dev, 32, false, true},       {5, h_b1.data(), in_b1, 64, false, true},
    };
    ASSERT_EQ(copy_back_outputs(outputs, &api, fx.retained_addr, fx.retained_size), 0);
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
        ASSERT_EQ(copy_back_outputs(args, &api, fx.retained_addr, fx.retained_size), 0);
        ASSERT_EQ(fx.d2h_calls, 2);
        EXPECT_EQ(fx.d2h_records[0].dst, inout1.data());
        EXPECT_EQ(fx.d2h_records[1].dst, out2.data());
        EXPECT_EQ(inout1, inout1_dev);
        EXPECT_EQ(out2, out2_dev);
    }
}

TEST(RetainedTempTransferTest, ParallelH2dPackExactParityAndGapZeroingAcrossThresholds) {
    auto run_case = [](const std::vector<size_t> &sizes, uint8_t seed_base) {
        TransferFixture fx;
        HostApi api = fx.api();

        std::vector<std::vector<uint8_t>> bufs;
        std::vector<simpler::host_transfer::StagedTempArg> args;
        bufs.reserve(sizes.size());
        args.reserve(sizes.size());
        size_t required = 0;
        for (size_t i = 0; i < sizes.size(); ++i) {
            bufs.push_back(make_pattern(sizes[i], static_cast<uint8_t>(seed_base + i * 7u)));
            const bool is_inout = (i % 3u) == 1u;
            args.push_back({static_cast<int>(i), bufs.back().data(), nullptr, sizes[i], true, is_inout});
            required += RetainedTempBump::align_up(sizes[i]);
        }

        // Pre-dirty pooled staging with 0xAA to verify every inter-tensor alignment gap is zeroed.
        fx.pinned_staging.assign(required, 0xAA);

        RetainedTempBump bump;
        ASSERT_EQ(bump.begin_status(&api, required), 0);
        ASSERT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, args), 0);
        ASSERT_EQ(fx.h2d_calls, 1);

        // Sort device pointers by address to verify both payload parity and zeroed inter-slice gaps.
        std::vector<size_t> order(args.size());
        for (size_t i = 0; i < order.size(); ++i)
            order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return reinterpret_cast<uintptr_t>(args[a].dev_ptr) < reinterpret_cast<uintptr_t>(args[b].dev_ptr);
        });

        for (size_t k = 0; k < order.size(); ++k) {
            const size_t idx = order[k];
            const auto *dev = static_cast<const uint8_t *>(args[idx].dev_ptr);
            ASSERT_NE(dev, nullptr);
            EXPECT_EQ(std::memcmp(dev, bufs[idx].data(), bufs[idx].size()), 0) << "mismatch on arg " << idx;
            if (k + 1u < order.size()) {
                const auto *next_dev = static_cast<const uint8_t *>(args[order[k + 1u]].dev_ptr);
                const size_t gap = static_cast<size_t>(next_dev - (dev + bufs[idx].size()));
                for (size_t g = 0; g < gap; ++g) {
                    ASSERT_EQ(dev[bufs[idx].size() + g], 0u) << "non-zero alignment gap after arg " << idx;
                }
            }
        }
    };

    // Below kParallelCopyMinBytes (sequential pack path).
    run_case({256u * 1024u, 128u * 1024u, 17u, 33u}, 0x10);

    // Exact threshold boundary (kParallelCopyMinBytes - 1, exact, + 1) split across odd sizes.
    constexpr size_t kMin = simpler::host_transfer::kParallelCopyMinBytes;
    run_case({kMin / 2u - 1u, kMin / 2u}, 0x20);
    run_case({kMin / 2u + 13u, kMin / 2u - 13u}, 0x30);
    run_case({kMin / 2u + 1u, kMin / 2u}, 0x40);

    // Skewed multi-MB + many tiny tensors (>= 2 MiB total, parallel pack path).
    std::vector<size_t> skewed = {2u * 1024u * 1024u + 19u};
    for (int i = 0; i < 24; ++i)
        skewed.push_back(16u);
    skewed.push_back(777u * 1024u + 7u);
    skewed.push_back(13u);
    skewed.push_back(513u);
    run_case(skewed, 0x50);

    // Overlapping and identical read-only host input buffers (>= kParallelCopyMinBytes):
    // staging destinations are disjoint so concurrent reads from shared input spans are safe.
    {
        TransferFixture fx;
        HostApi api = fx.api();
        constexpr size_t kHalf = 512u * 1024u;
        constexpr size_t kSlice = 640u * 1024u;
        auto shared_in = make_pattern(kHalf + kSlice, 0x7A);
        std::vector<simpler::host_transfer::StagedTempArg> args = {
            {0, shared_in.data(), nullptr, kSlice, true, false},
            {1, shared_in.data(), nullptr, kSlice, true, false},
            {2, shared_in.data() + kHalf, nullptr, kSlice, true, false},
        };
        const size_t required = 3u * RetainedTempBump::align_up(kSlice);
        fx.pinned_staging.assign(required, 0xAA);
        RetainedTempBump bump;
        ASSERT_EQ(bump.begin_status(&api, required), 0);
        ASSERT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, args), 0);
        ASSERT_EQ(fx.h2d_calls, 1);
        EXPECT_EQ(std::memcmp(args[0].dev_ptr, shared_in.data(), kSlice), 0);
        EXPECT_EQ(std::memcmp(args[1].dev_ptr, shared_in.data(), kSlice), 0);
        EXPECT_EQ(std::memcmp(args[2].dev_ptr, shared_in.data() + kHalf, kSlice), 0);
    }
}

TEST(RetainedTempTransferTest, CopyLanePartitionsOddTotalsAndZeroSegmentsWithoutGapsOrOverlaps) {
    constexpr uint8_t kGuard = 0xFD;
    const std::vector<size_t> totals = {1u, 3u, 63u, 64u, 255u, 256u, 257u, 4099u};
    for (size_t total : totals) {
        std::vector<size_t> part_sizes;
        if (total == 1u) {
            part_sizes = {0u, 1u, 0u};
        } else {
            const size_t first = total / 3u;
            const size_t second = total / 5u;
            part_sizes = {0u, first, 0u, second, total - first - second, 0u};
        }

        std::vector<std::vector<uint8_t>> srcs;
        std::vector<std::vector<uint8_t>> dsts;
        std::vector<simpler::host_transfer::detail::CopySegment> segs;
        for (size_t i = 0; i < part_sizes.size(); ++i) {
            srcs.push_back(make_pattern(part_sizes[i], static_cast<uint8_t>(0x10 + i * 11u)));
            dsts.emplace_back(part_sizes[i] + 2u, kGuard);
            segs.push_back({dsts.back().data() + 1u, srcs.back().data(), part_sizes[i]});
        }

        constexpr size_t kLanes = 4u;
        const size_t active_lanes = std::min(kLanes, total);
        for (size_t lane = 0; lane < active_lanes; ++lane) {
            simpler::host_transfer::detail::copy_lane(segs.data(), segs.size(), total, lane, active_lanes);
        }
        for (size_t i = 0; i < part_sizes.size(); ++i) {
            EXPECT_EQ(dsts[i].front(), kGuard);
            EXPECT_EQ(dsts[i].back(), kGuard);
            if (part_sizes[i] > 0u) {
                EXPECT_EQ(std::memcmp(dsts[i].data() + 1u, srcs[i].data(), part_sizes[i]), 0)
                    << "total=" << total << " seg=" << i;
            }
        }
    }
}

TEST(RetainedTempTransferTest, ConcurrentCallersParallelH2dPackStress) {
    constexpr int kThreads = 4;
    constexpr int kIters = 16;
    const std::vector<size_t> sizes = {1024u * 1024u + 17u, 128u * 1024u + 3u, 17u, 513u, 64u * 1024u};

    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);

    for (int tid = 0; tid < kThreads; ++tid) {
        threads.emplace_back([&, tid]() {
            TransferFixture fx;
            HostApi api = fx.api();
            size_t required = 0;
            for (size_t sz : sizes)
                required += RetainedTempBump::align_up(sz);

            ready.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) {}

            for (int iter = 0; iter < kIters; ++iter) {
                const uint8_t seed = static_cast<uint8_t>((tid * 37 + iter * 13) & 0xFF);
                std::vector<std::vector<uint8_t>> host_bufs;
                std::vector<simpler::host_transfer::StagedTempArg> args;
                host_bufs.reserve(sizes.size());
                args.reserve(sizes.size());

                for (size_t i = 0; i < sizes.size(); ++i) {
                    host_bufs.push_back(make_pattern(sizes[i], static_cast<uint8_t>(seed + i * 3u)));
                    args.push_back(
                        {static_cast<int>(i), host_bufs.back().data(), nullptr, sizes[i], true, (i % 2u) == 1u}
                    );
                }

                fx.pinned_staging.assign(required, 0xAA);
                fx.h2d_calls = 0;
                RetainedTempBump bump;
                ASSERT_EQ(bump.begin_status(&api, required), 0);
                ASSERT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, args), 0);
                ASSERT_EQ(fx.h2d_calls, 1);

                std::vector<size_t> order(args.size());
                for (size_t i = 0; i < order.size(); ++i)
                    order[i] = i;
                std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                    return reinterpret_cast<uintptr_t>(args[a].dev_ptr) < reinterpret_cast<uintptr_t>(args[b].dev_ptr);
                });
                for (size_t k = 0; k < order.size(); ++k) {
                    const size_t idx = order[k];
                    const auto *dev = static_cast<const uint8_t *>(args[idx].dev_ptr);
                    ASSERT_EQ(std::memcmp(dev, host_bufs[idx].data(), sizes[idx]), 0);
                    if (k + 1u < order.size()) {
                        const auto *next_dev = static_cast<const uint8_t *>(args[order[k + 1u]].dev_ptr);
                        const size_t gap = static_cast<size_t>(next_dev - (dev + sizes[idx]));
                        for (size_t g = 0; g < gap; ++g) {
                            ASSERT_EQ(dev[sizes[idx] + g], 0u);
                        }
                    }
                }
            }
        });
    }

    while (ready.load(std::memory_order_acquire) < kThreads) {}
    go.store(true, std::memory_order_release);
    for (auto &t : threads)
        t.join();
}

TEST(RetainedTempTransferTest, ShutdownIsIdempotentAndReinitializesOnNextLargeTransfer) {
    auto run_large_h2d_pack = [](uint8_t seed) {
        TransferFixture fx;
        HostApi api = fx.api();
        constexpr size_t kPart = 512u * 1024u + 19u;
        auto in0 = make_pattern(kPart, seed);
        auto in1 = make_pattern(kPart, static_cast<uint8_t>(seed + 17u));
        std::vector<simpler::host_transfer::StagedTempArg> args = {
            {0, in0.data(), nullptr, kPart, true, false},
            {1, in1.data(), nullptr, kPart, true, true},
        };
        RetainedTempBump bump;
        ASSERT_EQ(bump.begin_status(&api, 2u * RetainedTempBump::align_up(kPart)), 0);
        ASSERT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, args), 0);
        ASSERT_EQ(fx.h2d_calls, 1);
        ASSERT_EQ(std::memcmp(args[0].dev_ptr, in0.data(), kPart), 0);
        ASSERT_EQ(std::memcmp(args[1].dev_ptr, in1.data(), kPart), 0);
    };

    const bool expects_workers = simpler::host_transfer::detail::copy_hardware_concurrency() >= 4u;
    run_large_h2d_pack(0x11);
    if (expects_workers) {
        EXPECT_GT(simpler::host_transfer::detail::g_transfer_copy_pool.worker_count_for_test(), 0u);
    }
    simpler::host_transfer::shutdown_transfer_copy_pool();
    EXPECT_EQ(simpler::host_transfer::detail::g_transfer_copy_pool.worker_count_for_test(), 0u);
    simpler::host_transfer::shutdown_transfer_copy_pool();
    EXPECT_EQ(simpler::host_transfer::detail::g_transfer_copy_pool.worker_count_for_test(), 0u);
    run_large_h2d_pack(0x22);
    if (expects_workers) {
        EXPECT_GT(simpler::host_transfer::detail::g_transfer_copy_pool.worker_count_for_test(), 0u);
    }
    simpler::host_transfer::shutdown_transfer_copy_pool();
    EXPECT_EQ(simpler::host_transfer::detail::g_transfer_copy_pool.worker_count_for_test(), 0u);
}

namespace {
enum class ChildWaitResult {
    kExited,
    kTimedOut,
    kWaitError,
};

ChildWaitResult wait_for_child_exit(pid_t pid, int *status, std::chrono::milliseconds timeout, int *wait_errno) {
    if (wait_errno != nullptr) *wait_errno = 0;
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    for (;;) {
        const pid_t rc = ::waitpid(pid, status, WNOHANG);
        if (rc == pid) return ChildWaitResult::kExited;
        if (rc < 0) {
            if (errno == EINTR) continue;
            if (wait_errno != nullptr) *wait_errno = errno;
            return ChildWaitResult::kWaitError;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            (void)::kill(pid, SIGKILL);
            for (;;) {
                const pid_t reap_rc = ::waitpid(pid, status, 0);
                if (reap_rc == pid) break;
                if (reap_rc < 0 && errno == EINTR) continue;
                break;
            }
            return ChildWaitResult::kTimedOut;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

#if defined(__linux__)
enum class ThreadWaitResult {
    kZero,
    kObservationFailed,
    kTimedOut,
};

int count_transfer_copy_threads() {
    DIR *dir = ::opendir("/proc/self/task");
    if (dir == nullptr) return -1;
    int count = 0;
    while (struct dirent *ent = ::readdir(dir)) {
        if (ent->d_name[0] == '.') continue;
        std::ifstream comm(std::string("/proc/self/task/") + ent->d_name + "/comm");
        std::string name;
        if (std::getline(comm, name) && name == "transfer-copy") {
            ++count;
        }
    }
    ::closedir(dir);
    return count;
}

// pthread_join() returns on CLONE_CHILD_CLEARTID before release_task() unlinks
// /proc/self/task/<tid>, so poll briefly until zero transfer-copy entries remain.
ThreadWaitResult wait_for_zero_transfer_copy_threads() {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    for (;;) {
        const int count = count_transfer_copy_threads();
        if (count < 0) return ThreadWaitResult::kObservationFailed;
        if (count == 0) return ThreadWaitResult::kZero;
        if (std::chrono::steady_clock::now() >= deadline) return ThreadWaitResult::kTimedOut;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}
#endif
}  // namespace

TEST(RetainedTempTransferTest, ForkAfterPoolInitFallsBackSafelyAndExitsWithoutHanging) {
#if defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "ThreadSanitizer does not support fork() after spawning helper threads";
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
    GTEST_SKIP() << "ThreadSanitizer does not support fork() after spawning helper threads";
#endif
#endif
    auto run_large_h2d_pack = [](uint8_t seed) -> bool {
        TransferFixture fx;
        HostApi api = fx.api();
        constexpr size_t kPart = 512u * 1024u + 31u;
        auto in0 = make_pattern(kPart, seed);
        auto in1 = make_pattern(kPart, static_cast<uint8_t>(seed + 23u));
        std::vector<simpler::host_transfer::StagedTempArg> args = {
            {0, in0.data(), nullptr, kPart, true, false},
            {1, in1.data(), nullptr, kPart, true, true},
        };
        RetainedTempBump bump;
        if (bump.begin_status(&api, 2u * RetainedTempBump::align_up(kPart)) != 0) return false;
        if (simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, args) != 0) return false;
        if (fx.h2d_calls != 1) return false;
        if (std::memcmp(args[0].dev_ptr, in0.data(), kPart) != 0) return false;
        if (std::memcmp(args[1].dev_ptr, in1.data(), kPart) != 0) return false;
        return true;
    };

    // Initialize the parent pool before fork().
    ASSERT_TRUE(run_large_h2d_pack(0x10));

    const pid_t pid = ::fork();
    ASSERT_NE(pid, -1);
    if (pid == 0) {
        const bool ok = run_large_h2d_pack(0x40);
        simpler::host_transfer::shutdown_transfer_copy_pool();
        // Use std::exit() so static destructors (~TransferCopyPool) run in the child.
        std::exit(ok ? 0 : 1);
    }

    int status = 0;
    int wait_errno = 0;
    const ChildWaitResult wait_rc = wait_for_child_exit(pid, &status, std::chrono::seconds(10), &wait_errno);
    ASSERT_EQ(wait_rc, ChildWaitResult::kExited)
        << (wait_rc == ChildWaitResult::kTimedOut ? "forked child timed out after 10s and was killed with SIGKILL" :
                                                    "waitpid failed with errno=" + std::to_string(wait_errno));
    ASSERT_TRUE(WIFEXITED(status)) << "child terminated abnormally, status=" << status;
    EXPECT_EQ(WEXITSTATUS(status), 0);

    // Parent pool remains functional after child exits.
    ASSERT_TRUE(run_large_h2d_pack(0x70));
}

TEST(RetainedTempTransferTest, ForkBeforePoolInitAllowsChildToClaimAndRunParallelCopy) {
#if defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "ThreadSanitizer does not support fork() after spawning helper threads";
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
    GTEST_SKIP() << "ThreadSanitizer does not support fork() after spawning helper threads";
#endif
#endif
    auto run_pool_copy = [](simpler::host_transfer::detail::TransferCopyPool &pool, uint8_t seed) -> bool {
        constexpr size_t kPart = simpler::host_transfer::kParallelCopyMinBytes + 31u;
        auto src0 = make_pattern(kPart, seed);
        auto src1 = make_pattern(kPart, static_cast<uint8_t>(seed + 29u));
        std::vector<uint8_t> dst0(kPart, 0u);
        std::vector<uint8_t> dst1(kPart, 0u);
        const simpler::host_transfer::detail::CopySegment segments[] = {
            {dst0.data(), src0.data(), kPart},
            {dst1.data(), src1.data(), kPart},
        };
        pool.copy(segments, 2u, 2u * kPart);
        return dst0 == src0 && dst1 == src1;
    };

    // Ensure no unrelated process-global helper threads remain before fork().
    simpler::host_transfer::shutdown_transfer_copy_pool();
#if defined(__linux__)
    const ThreadWaitResult pre_fork_wait = wait_for_zero_transfer_copy_threads();
    if (pre_fork_wait == ThreadWaitResult::kObservationFailed) {
        GTEST_SKIP() << "Cannot observe /proc/self/task to verify transfer-copy worker lifecycle";
    }
    ASSERT_EQ(pre_fork_wait, ThreadWaitResult::kZero) << "Unexpected transfer-copy threads present before fork()";
#endif

    // Pool starts unclaimed (owner_pid_ == 0); shutdown() before any copy must
    // remain a lock-free no-op so a forked child can still claim it.
    auto pool = std::make_unique<simpler::host_transfer::detail::TransferCopyPool>();
    pool->shutdown();

    constexpr int kChildCopy1Failed = 1;
    constexpr int kChildCopy2Failed = 4;
#if defined(__linux__)
    constexpr int kChildThreadsAfterCopy1Missing = 2;
    constexpr int kChildShutdownTimedOut = 3;
    constexpr int kChildThreadsAfterCopy2Missing = 5;
    constexpr int kChildDestructorTimedOut = 6;
    constexpr int kChildObservationFailed = 77;
#endif

    const pid_t pid = ::fork();
    ASSERT_NE(pid, -1);
    if (pid == 0) {
        if (!run_pool_copy(*pool, 0x31)) std::exit(kChildCopy1Failed);
#if defined(__linux__)
        if (simpler::host_transfer::detail::copy_hardware_concurrency() >= 4u) {
            const int threads = count_transfer_copy_threads();
            if (threads < 0) std::exit(kChildObservationFailed);
            if (threads == 0) std::exit(kChildThreadsAfterCopy1Missing);
        }
#endif
        pool->shutdown();
#if defined(__linux__)
        const ThreadWaitResult after_shutdown = wait_for_zero_transfer_copy_threads();
        if (after_shutdown == ThreadWaitResult::kObservationFailed) std::exit(kChildObservationFailed);
        if (after_shutdown != ThreadWaitResult::kZero) std::exit(kChildShutdownTimedOut);
#endif
        // Re-initialize after shutdown in the claiming child, then run ~TransferCopyPool().
        if (!run_pool_copy(*pool, 0x62)) std::exit(kChildCopy2Failed);
#if defined(__linux__)
        if (simpler::host_transfer::detail::copy_hardware_concurrency() >= 4u) {
            const int threads = count_transfer_copy_threads();
            if (threads < 0) std::exit(kChildObservationFailed);
            if (threads == 0) std::exit(kChildThreadsAfterCopy2Missing);
        }
#endif
        pool.reset();
#if defined(__linux__)
        const ThreadWaitResult after_dtor = wait_for_zero_transfer_copy_threads();
        if (after_dtor == ThreadWaitResult::kObservationFailed) std::exit(kChildObservationFailed);
        if (after_dtor != ThreadWaitResult::kZero) std::exit(kChildDestructorTimedOut);
#endif
        std::exit(0);
    }

    int status = 0;
    int wait_errno = 0;
    const ChildWaitResult wait_rc = wait_for_child_exit(pid, &status, std::chrono::seconds(10), &wait_errno);
    ASSERT_EQ(wait_rc, ChildWaitResult::kExited)
        << (wait_rc == ChildWaitResult::kTimedOut ? "forked child timed out after 10s and was killed with SIGKILL" :
                                                    "waitpid failed with errno=" + std::to_string(wait_errno));
    ASSERT_TRUE(WIFEXITED(status)) << "child terminated abnormally, status=" << status;
#if defined(__linux__)
    if (WEXITSTATUS(status) == kChildObservationFailed) {
        FAIL() << "child failed to observe /proc/self/task after parent verified it was readable";
    }
#endif
    EXPECT_EQ(WEXITSTATUS(status), 0);

    // Parent's unclaimed pool remains independently claimable after child exits.
    ASSERT_TRUE(run_pool_copy(*pool, 0x93));
#if defined(__linux__)
    if (simpler::host_transfer::detail::copy_hardware_concurrency() >= 4u) {
        const int threads = count_transfer_copy_threads();
        ASSERT_GE(threads, 0) << "failed to observe /proc/self/task in parent";
        EXPECT_GT(threads, 0);
    }
#endif
    pool.reset();
#if defined(__linux__)
    EXPECT_EQ(wait_for_zero_transfer_copy_threads(), ThreadWaitResult::kZero);
#endif
}

namespace {
ChipTensor program_input(int32_t &value, TensorArgType tag = TensorArgType::INPUT) {
    ChipTensor tensor{};
    tensor.buffer = {reinterpret_cast<uintptr_t>(&value), sizeof(value)};
    tensor.shapes[0] = tensor.strides[0] = tensor.ndims = 1;
    tensor.dtype = DataType::INT32;
    tensor.address_space = AddressSpace::HOST;
    tensor.transfer = TensorTransfer::H2D;
    tensor.tag = tag;
    return tensor;
}

TEST(ProgramInputSnapshot, AdjacentInputsUseOneSynchronousCopy) {
    TransferFixture fx;
    auto api = fx.api();
    int32_t submitted[] = {7, 9, 11, 13};
    int32_t device[5] = {};
    int32_t original = 19;
    const void *inputs[] = {submitted, submitted + 1, submitted + 2, submitted + 3, nullptr};
    api.set_program_inputs(inputs);
    ProgramInputCopies copies(api);
    const int arena = 0;
    ASSERT_EQ(copies.add(0, device, &original, sizeof(int32_t)), 0);
    ASSERT_EQ(copies.add(1, device + 1, &original, sizeof(int32_t)), 0);
    ASSERT_EQ(copies.add(2, device + 2, &original, sizeof(int32_t), &arena), 0);
    ASSERT_EQ(fx.h2d_records.size(), 1u);
    EXPECT_EQ(fx.h2d_records[0].bytes, 2 * sizeof(int32_t));
    EXPECT_EQ(fx.h2d_records[0].src, submitted);
    ASSERT_EQ(copies.add(3, device + 4, &original, sizeof(int32_t), &arena), 0);
    ASSERT_EQ(copies.add(4, device + 3, &original, sizeof(int32_t)), 0);
    ASSERT_EQ(copies.flush(), 0);
    EXPECT_EQ(fx.h2d_calls, 4);
    EXPECT_EQ(std::vector<int32_t>(device, device + 5), (std::vector<int32_t>{7, 9, 11, 19, 13}));
}

TEST(ProgramInputSnapshot, CopyErrorStopsBeforeNextSource) {
    TransferFixture fx;
    fx.fail_h2d_on = 1;
    auto api = fx.api();
    int32_t submitted[] = {7, 0, 9};
    int32_t device[2] = {};
    const void *inputs[] = {submitted, submitted + 2};
    api.set_program_inputs(inputs);
    ProgramInputCopies copies(api);
    ASSERT_EQ(copies.add(0, device, submitted, sizeof(int32_t)), 0);
    EXPECT_EQ(copies.add(1, device + 1, submitted, sizeof(int32_t)), fx.h2d_error_rc);
    EXPECT_EQ(copies.flush(), 0);
    EXPECT_EQ(fx.h2d_calls, 1);
    EXPECT_EQ(device[1], 0);
}

TEST(ProgramInputLayout, InputOffsetsAreStableRegardlessOfWhenInoutsAreSeen) {
    ProgramInputLayout layout;
    EXPECT_EQ(layout.add(ArgDirection::INOUT, 3), 0u);
    EXPECT_EQ(layout.add(ArgDirection::IN, 1025), 0u);
    EXPECT_FALSE(layout.add(ArgDirection::IN, kProgramInputMaxTensorBytes + 1));
    EXPECT_EQ(layout.add(ArgDirection::IN, 4), 2048u);
    EXPECT_EQ(layout.add(ArgDirection::INOUT, 5), 1024u);
    EXPECT_EQ(layout.span(), 5120u);
    auto cursor = layout.cursor();
    EXPECT_EQ(cursor.take(ArgDirection::INOUT, 3), 3072u);
    EXPECT_EQ(cursor.take(ArgDirection::IN, 1025), 0u);
    EXPECT_EQ(cursor.take(ArgDirection::IN, 4), 2048u);
    EXPECT_EQ(cursor.take(ArgDirection::INOUT, 5), 4096u);
}

TEST(ProgramInputLayout, PrivateSingleUsesPayloadAndSharedLimitIncludesPadding) {
    ProgramInputLayout layout;
    ASSERT_TRUE(layout.add(ArgDirection::INOUT, 13));
    EXPECT_EQ(layout.allocation_bytes(), 13u);
    EXPECT_EQ(layout.span(), 1024u);
    for (int i = 0; i < 3; ++i)
        ASSERT_TRUE(layout.add(ArgDirection::IN, kProgramInputMaxTensorBytes));
    ASSERT_TRUE(layout.add(ArgDirection::IN, kProgramInputMaxTensorBytes - 1024));
    EXPECT_EQ(layout.allocation_bytes(), kProgramInputMaxSpanBytes);
    EXPECT_TRUE(layout.fits_shared());
    ASSERT_TRUE(layout.add(ArgDirection::IN, 1));
    EXPECT_FALSE(layout.fits_shared());
}

TEST(ProgramInputSnapshot, SparseLargeArgumentListKeepsTensorIndices) {
    int32_t originals[17]{};
    originals[16] = 7;
    ChipStorageTaskArgs args;
    std::vector<ArgDirection> directions(17, ArgDirection::OUT);
    directions.back() = ArgDirection::IN;
    for (size_t i = 0; i + 1 < directions.size(); ++i)
        args.add_tensor(program_input(originals[i], TensorArgType::OUTPUT_EXISTING));
    args.add_tensor(program_input(originals[16]));
    NativeCallArguments call(ChipRunArgs::capture<ChipStorageTaskArgs>(args));
    call.capture_inputs(directions, [](size_t bytes) {
        return std::shared_ptr<void>(std::malloc(bytes), &std::free);
    });
    originals[16] = 9;
    ASSERT_NE(call.program_inputs(), nullptr);
    for (size_t i = 0; i + 1 < directions.size(); ++i)
        EXPECT_EQ(call.program_inputs()[i], nullptr);
    EXPECT_EQ(*static_cast<const int32_t *>(call.program_inputs()[16]), 7);
}

TEST(ProgramInputSnapshot, ImmutablePackSurvivesRetryAndLeavesDestinationsIntact) {
    int32_t inout = 11, in = 7, out = 3;
    ChipStorageTaskArgs args;
    args.add_tensor(program_input(inout, TensorArgType::INOUT));
    args.add_tensor(program_input(out, TensorArgType::OUTPUT_EXISTING));
    args.add_tensor(program_input(in));
    NativeCallArguments call(ChipRunArgs::capture<ChipStorageTaskArgs>(args));
    call.capture_inputs({}, [](size_t bytes) {
        return std::shared_ptr<void>(std::malloc(bytes), &std::free);
    });
    ASSERT_NE(call.program_inputs(), nullptr);
    EXPECT_EQ(call.program_inputs()[1], nullptr);
    EXPECT_EQ(call.args.tensors[0].data_as<void>(), &inout);
    EXPECT_EQ(call.args.tensors[1].data_as<void>(), &out);
    EXPECT_EQ(call.args.tensors[2].data_as<void>(), &in);
    in = 9;
    inout = 13;
    TransferFixture fx;
    HostApi api = fx.api();
    api.set_program_inputs(call.program_inputs());
    for (int attempt = 1; attempt <= 2; ++attempt) {
        std::vector<simpler::host_transfer::StagedTempArg> staged{
            {0, &inout, nullptr, sizeof(inout), true, true},
            {1, &out, nullptr, sizeof(out), false, true},
            {2, &in, nullptr, sizeof(in), true, false}
        };
        RetainedTempBump bump;
        ASSERT_EQ(bump.begin_status(&api, 3 * kAlign), 0);
        ASSERT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, staged), 0);
        ASSERT_EQ(fx.h2d_calls, attempt);
        EXPECT_EQ(fx.h2d_records.back().src, call.program_inputs()[2]);
        EXPECT_EQ(fx.staging_acquires.load(), 0);
        EXPECT_EQ(*static_cast<int32_t *>(staged[0].dev_ptr), 11);
        EXPECT_EQ(*static_cast<int32_t *>(staged[2].dev_ptr), 7);
        EXPECT_EQ(static_cast<uint8_t *>(staged[2].dev_ptr)[sizeof(in)], 0);
    }
}

TEST(ProgramInputSnapshot, MailboxFillsOnlyMissingBandsBeforeOneTransfer) {
    alignas(kAlign) int32_t pool[4 * kAlign / sizeof(int32_t)]{};
    auto &ready = pool[2 * kAlign / sizeof(int32_t)];
    ready = 17;
    int32_t inout = 29, in = 13, out = 3;
    ChipStorageTaskArgs args;
    args.add_tensor(program_input(inout, TensorArgType::INOUT));
    args.add_tensor(program_input(in));
    args.add_tensor(program_input(out, TensorArgType::OUTPUT_EXISTING));
    args.add_tensor(program_input(ready));
    ChipArgsView view(args);
    view.input_pack_offset = kAlign;
    NativeCallArguments call(ChipRunArgs::capture<ChipStorageTaskArgs>(view));
    call.capture_inputs(
        {},
        [](size_t) -> std::shared_ptr<void> {
            return {};
        },
        pool, sizeof(pool)
    );
    auto *first = reinterpret_cast<uint8_t *>(pool) + kAlign;
    ASSERT_NE(call.program_inputs(), nullptr);
    EXPECT_EQ(call.program_inputs()[0], first + 2 * kAlign);
    EXPECT_EQ(call.program_inputs()[1], first);
    EXPECT_EQ(call.program_inputs()[2], nullptr);
    EXPECT_EQ(call.program_inputs()[3], &ready);
    EXPECT_EQ(call.args.tensors[0].data_as<void>(), &inout);
    EXPECT_EQ(call.args.tensors[2].data_as<void>(), &out);
    EXPECT_EQ(call.prefilled_count, 1u);
    EXPECT_EQ(call.copied_count, 2u);
    in = inout = -1;
    TransferFixture fx;
    HostApi api = fx.api();
    api.set_program_inputs(call.program_inputs());
    std::vector<simpler::host_transfer::StagedTempArg> staged{
        {0, &inout, nullptr, sizeof(inout), true, true},
        {1, &in, nullptr, sizeof(in), true, false},
        {2, &out, nullptr, sizeof(out), false, true},
        {3, &ready, nullptr, sizeof(ready), true, false}
    };
    RetainedTempBump bump;
    ASSERT_EQ(bump.begin_status(&api, 4 * kAlign), 0);
    ASSERT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, staged), 0);
    ASSERT_EQ(fx.h2d_calls, 1);
    EXPECT_EQ(fx.h2d_records.back().src, first);
    EXPECT_EQ(fx.staging_acquires.load(), 0);
    EXPECT_EQ(*static_cast<int32_t *>(staged[0].dev_ptr), 29);
    EXPECT_EQ(*static_cast<int32_t *>(staged[1].dev_ptr), 13);
    EXPECT_EQ(*static_cast<int32_t *>(staged[3].dev_ptr), 17);
}

TEST(ProgramInputSnapshot, PendingInputsFillTheReservedRangeAtPrepare) {
    alignas(kAlign) uint8_t pool[2 * kAlign]{};
    int32_t a = 0, b = 0;
    ChipStorageTaskArgs args;
    args.add_tensor(program_input(a));
    args.add_tensor(program_input(b));
    ChipArgsView view(args);
    view.input_pack_offset = 0;
    NativeCallArguments call(ChipRunArgs::capture<ChipStorageTaskArgs>(view));
    a = 13;
    b = 19;
    call.capture_inputs(
        {},
        [](size_t) -> std::shared_ptr<void> {
            return {};
        },
        pool, sizeof(pool)
    );
    EXPECT_EQ(call.prefilled_count, 0u);
    EXPECT_EQ(call.copied_count, 2u);
    ASSERT_NE(call.program_inputs(), nullptr);
    ASSERT_EQ(call.storage, nullptr);
    TransferFixture fx;
    HostApi api = fx.api();
    api.set_program_inputs(call.program_inputs());
    std::vector<simpler::host_transfer::StagedTempArg> staged{
        {0, &a, nullptr, sizeof(a), true, false}, {1, &b, nullptr, sizeof(b), true, false}
    };
    RetainedTempBump bump;
    ASSERT_EQ(bump.begin_status(&api, 2 * kAlign), 0);
    ASSERT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, staged), 0);
    EXPECT_EQ(fx.staging_acquires.load(), 0);
    ASSERT_EQ(fx.h2d_calls, 1);
    EXPECT_EQ(fx.h2d_records[0].src, pool);
    EXPECT_EQ(*static_cast<int32_t *>(staged[0].dev_ptr), 13);
    EXPECT_EQ(*static_cast<int32_t *>(staged[1].dev_ptr), 19);
}

TEST(ProgramInputSnapshot, InoutWithoutASharedRangeDoesNotRequirePrivatePinnedMemory) {
    alignas(kAlign) uint8_t pool[kAlign]{};
    int32_t value = 19;
    ChipStorageTaskArgs args;
    args.add_tensor(program_input(value, TensorArgType::INOUT));
    ChipArgsView view(args);
    view.input_pack_offset = -1;
    NativeCallArguments call(ChipRunArgs::capture<ChipStorageTaskArgs>(view));
    auto refuse = [](size_t) -> std::shared_ptr<void> {
        return {};
    };
    ASSERT_NO_THROW(call.capture_inputs({}, refuse, pool, sizeof(pool)));
    EXPECT_EQ(call.copied_count, 0u);
    EXPECT_EQ(call.args.tensors[0].data_as<void>(), &value);
    ASSERT_NE(call.program_inputs(), nullptr);
    EXPECT_EQ(call.program_inputs()[0], nullptr);
}

TEST(ProgramInputSnapshot, CompactMailboxFallbackNeverRestagesHeapInputsWithoutMapping) {
    int32_t a = 13, b = 19;
    ChipStorageTaskArgs args;
    args.add_tensor(program_input(a));
    args.add_tensor(program_input(b));
    ChipArgsView view(args);
    view.input_pack_offset = -1;
    NativeCallArguments call(ChipRunArgs::capture<ChipStorageTaskArgs>(view));
    call.capture_inputs({}, [](size_t) -> std::shared_ptr<void> {
        return {};
    });
    EXPECT_EQ(call.copied_count, 0u);
    EXPECT_EQ(call.prefilled_count, 0u);
    TransferFixture fx;
    HostApi api = fx.api();
    api.set_program_inputs(call.program_inputs());
    std::vector<simpler::host_transfer::StagedTempArg> staged{
        {0, &a, nullptr, sizeof(a), true, false}, {1, &b, nullptr, sizeof(b), true, false}
    };
    RetainedTempBump bump;
    ASSERT_EQ(bump.begin_status(&api, 2 * kAlign), 0);
    ASSERT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, staged), 0);
    EXPECT_EQ(fx.staging_acquires.load(), 0);
    ASSERT_EQ(fx.h2d_calls, 2);
    EXPECT_EQ(fx.h2d_records[0].src, &a);
    EXPECT_EQ(fx.h2d_records[1].src, &b);
}

TEST(ProgramInputSnapshot, RejectsInconsistentMailboxLayoutBeforeWriting) {
    alignas(kAlign) int32_t pool[3 * kAlign / sizeof(int32_t)]{};
    auto refuse = [](size_t) -> std::shared_ptr<void> {
        return {};
    };
    int32_t missing = 9;
    ChipStorageTaskArgs args;
    args.add_tensor(program_input(missing));
    args.add_tensor(program_input(pool[kAlign / sizeof(int32_t)]));
    args.add_tensor(program_input(pool[0]));
    ChipArgsView view(args);
    view.input_pack_offset = 0;
    NativeCallArguments wrong(ChipRunArgs::capture<ChipStorageTaskArgs>(view));
    EXPECT_THROW(wrong.capture_inputs({}, refuse, pool, sizeof(pool)), std::invalid_argument);
    args.tensor(2) = program_input(missing);
    NativeCallArguments truncated(ChipRunArgs::capture<ChipStorageTaskArgs>(view));
    EXPECT_THROW(truncated.capture_inputs({}, refuse, pool, 2 * kAlign), std::invalid_argument);
    view.input_pack_offset = 1;
    NativeCallArguments unaligned(ChipRunArgs::capture<ChipStorageTaskArgs>(view));
    EXPECT_THROW(unaligned.capture_inputs({}, refuse, pool, sizeof(pool)), std::invalid_argument);
    view.input_pack_offset = sizeof(pool);
    NativeCallArguments past_end(ChipRunArgs::capture<ChipStorageTaskArgs>(view));
    EXPECT_THROW(past_end.capture_inputs({}, refuse, pool, sizeof(pool)), std::invalid_argument);
    EXPECT_EQ(pool[0], 0);
}

TEST(ProgramInputSnapshot, FailedAllocationRefusesCaptureAndNeverReadsAnOutput) {
    int32_t in = 7;
    ChipStorageTaskArgs args;
    args.add_tensor(program_input(in, TensorArgType::OUTPUT_EXISTING));
    const auto refuse = [](size_t) -> std::shared_ptr<void> {
        return {};
    };
    NativeCallArguments output(ChipRunArgs::capture<ChipStorageTaskArgs>(args));
    output.capture_inputs({}, refuse);
    EXPECT_EQ(output.program_inputs(), nullptr);
    args.tensor(0).tag = TensorArgType::INPUT;
    NativeCallArguments input(ChipRunArgs::capture<ChipStorageTaskArgs>(args));
    EXPECT_THROW(input.capture_inputs({}, refuse), std::bad_alloc);
    args.tensor(0).buffer.size = 1;
    NativeCallArguments invalid(ChipRunArgs::capture<ChipStorageTaskArgs>(args));
    EXPECT_THROW(invalid.capture_inputs({}, refuse), std::invalid_argument);
}

TEST(ProgramInputSnapshot, RejectsInvalidInvocationBeforeAllocatingAnyInput) {
    int32_t first = 7, second = 9;
    ChipStorageTaskArgs args;
    args.add_tensor(program_input(first));
    args.add_tensor(program_input(second));
    const auto expect_rejected = [&](const std::vector<ArgDirection> &signature) {
        NativeCallArguments call(ChipRunArgs::capture<ChipStorageTaskArgs>(args));
        const auto allocate = [](size_t) -> std::shared_ptr<void> {
            ADD_FAILURE() << "attempted to allocate before validating all arguments";
            return {};
        };
        EXPECT_THROW(call.capture_inputs(signature, allocate), std::invalid_argument);
        EXPECT_EQ(call.program_inputs(), nullptr);
    };
    expect_rejected({ArgDirection::IN, ArgDirection::OUT});
    args.tensor(1).address_space = AddressSpace::DEVICE;
    expect_rejected({});
    args.tensor(1) = program_input(first, TensorArgType::INOUT);
    expect_rejected({});
}

TEST(RetainedTempTransfer, FatalStagingErrorAbortsWithoutDirectCopyFallback) {
    constexpr int kResetFaultRc = 507899;  // ACL_ERROR_RT_DRV_INTERNAL_ERROR
    std::vector<uint8_t> in_a = make_pattern(64, 1);
    std::vector<uint8_t> in_b = make_pattern(64, 2);

    // H2D: fatal staging failure must abort and return 507899 without direct H2D fallback.
    {
        TransferFixture fx;
        fx.fail_staging = true;
        fx.staging_error_rc = kResetFaultRc;
        HostApi api = fx.api();
        std::vector<simpler::host_transfer::StagedTempArg> args{
            {0, in_a.data(), nullptr, in_a.size(), true, false},
            {1, in_b.data(), nullptr, in_b.size(), true, false},
        };
        RetainedTempBump bump;
        ASSERT_EQ(bump.begin_status(&api, 2 * kAlign), 0);
        EXPECT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, args), kResetFaultRc);
        EXPECT_EQ(fx.h2d_calls, 0);
        EXPECT_EQ(fx.staging_releases.load(), 0);
    }

    // D2H: fatal staging failure must abort and return 507899 without direct D2H fallback.
    {
        TransferFixture fx;
        HostApi api = fx.api();
        std::vector<uint8_t> out_a(64, 0);
        std::vector<uint8_t> out_b(64, 0);
        std::vector<simpler::host_transfer::StagedTempArg> args{
            {0, out_a.data(), nullptr, out_a.size(), true, true},
            {1, out_b.data(), nullptr, out_b.size(), true, true},
        };
        RetainedTempBump bump;
        ASSERT_EQ(bump.begin_status(&api, 2 * kAlign), 0);
        ASSERT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, args), 0);
        fx.fail_staging = true;
        fx.staging_error_rc = kResetFaultRc;
        int last_failed = -1;
        EXPECT_EQ(copy_back_outputs(args, &api, fx.retained_addr, fx.retained_size, &last_failed), kResetFaultRc);
        EXPECT_EQ(fx.d2h_calls, 0);
    }

    // Direct D2H fallback hitting 507899 on the 1st output must stop without
    // copying the 2nd output or overwriting 507899.
    {
        TransferFixture fx;
        HostApi api = fx.api();
        std::vector<uint8_t> out_a(64, 0);
        std::vector<uint8_t> out_b(64, 0);
        std::vector<simpler::host_transfer::StagedTempArg> args{
            {0, out_a.data(), nullptr, out_a.size(), true, true},
            {1, out_b.data(), nullptr, out_b.size(), true, true},
        };
        RetainedTempBump bump;
        ASSERT_EQ(bump.begin_status(&api, 2 * kAlign), 0);
        ASSERT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, args), 0);
        fx.fail_staging = true;
        fx.staging_error_rc = -1;  // Force direct per-output D2H fallback.
        fx.fail_d2h_on = 1;
        fx.d2h_error_rc = kResetFaultRc;
        int last_failed = -1;
        EXPECT_EQ(copy_back_outputs(args, &api, fx.retained_addr, fx.retained_size, &last_failed), kResetFaultRc);
        EXPECT_EQ(fx.d2h_calls, 1);
        EXPECT_EQ(last_failed, 0);
    }
}

}  // namespace

TEST(ProgramInputSnapshot, LimitIsPerTensorAndIndependentOfParallelPacking) {
    std::vector<int32_t> source(kProgramInputMaxTensorBytes / sizeof(int32_t) + 1, 7);
    auto small = program_input(source[0]);
    small.shapes[0] = source.size() - 1;
    small.buffer.size = source.size() * sizeof(int32_t);
    auto large = small;
    ++large.shapes[0];
    auto device = small;
    device.address_space = AddressSpace::DEVICE;
    device.transfer = TensorTransfer::NONE;
    ChipStorageTaskArgs args;
    for (auto tensor : {large, small, device})
        args.add_tensor(tensor);
    NativeCallArguments call(ChipRunArgs::capture<ChipStorageTaskArgs>(args));
    call.capture_inputs({ArgDirection::IN, ArgDirection::IN, ArgDirection::IN}, [](size_t bytes) {
        EXPECT_EQ(bytes, kProgramInputMaxTensorBytes);
        return std::shared_ptr<void>(std::malloc(bytes), &std::free);
    });
    ASSERT_NE(call.program_inputs(), nullptr);
    EXPECT_EQ(call.program_inputs()[0], nullptr);
    EXPECT_EQ(call.program_inputs()[2], nullptr);
    ASSERT_NE(call.program_inputs()[1], nullptr);
    source[0] = 9;
    EXPECT_EQ(*static_cast<const int32_t *>(call.program_inputs()[1]), 7);
}

TEST(ProgramInputSnapshot, MixedStagingNeverPacksAMutableAlias) {
    int32_t raw = 5, next = 9, captured = 7;
    TransferFixture fx;
    HostApi api = fx.api();
    const void *inputs[] = {nullptr, &captured};
    api.set_program_inputs(inputs);
    std::vector<simpler::host_transfer::StagedTempArg> args{
        {0, &raw, nullptr, sizeof(raw), true, false}, {1, &next, nullptr, sizeof(next), true, false}
    };
    RetainedTempBump bump;
    ASSERT_EQ(bump.begin_status(&api, 2 * kAlign), 0);
    ASSERT_EQ(simpler::host_transfer::slice_and_copy_in_retained_temp_args(bump, &api, args), 0);
    EXPECT_EQ(*static_cast<int32_t *>(args[0].dev_ptr), 5);
    EXPECT_EQ(*static_cast<int32_t *>(args[1].dev_ptr), 7);
    EXPECT_EQ(fx.staging_acquires.load(), 0);
}
