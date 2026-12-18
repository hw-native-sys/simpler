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
// Exercise the production onboard helper and allocator with host-backed RTS
// storage. The stub observes API boundaries; descriptor preparation stays real.
#include <gtest/gtest.h>

#include <cstdlib>
#include <cstring>
#include <new>
#include <utility>
#include <vector>
#include <limits>

#include "acl/acl.h"
#include "device_runner_helpers.h"

namespace {
// Byte every fresh device block is seeded with, standing in for what the device
// left there. A range still holding it was not copied into.
constexpr unsigned char kDeviceMark = 0xa5;

struct RtsState {
    int alloc_rc = 0;
    int copy_rc = 0;
    int copies = 0;
    int async_copies = 0;
    int fail_copy_on = 0;
    struct Copy {
        void *target;
        const void *source;
        size_t bytes;
        rtStream_t stream;
    };
    std::vector<Copy> queued;
    int host_alloc_rc = 0;
    int host_free_rc = 0;
    int host_allocations = 0;
    int host_frees = 0;
    LaunchProgressSink sink;
    bool defer = false;
    void *pending_target = nullptr;
    const void *pending_source = nullptr;
    size_t pending_bytes = 0;
    rtStream_t stream = nullptr;
    int allocations = 0;
    int frees = 0;
    // Descriptor copies exclude the independently initialized shared state.
    uint64_t steady_copy_bytes = 0;
} rts;

class KernelArgsPublication : public ::testing::Test {
protected:
    void SetUp() override { rts = {}; }
    void TearDown() override {
        EXPECT_EQ(release_slot_persistent_args(slot, allocator), 0);
        EXPECT_EQ(allocator.get_allocation_count(), 0U);
    }

    MemoryAllocator allocator;
    SlotPersistentArgs slot;
    Runtime runtime;
    KernelArgsHelper helper;

    int prepare(KernelArgsHelper &current, SlotPersistentArgs &storage) {
        runtime.set_active_callable_id(3);
        const int rc = current.prepare_runtime_args(runtime, allocator, storage);
        if (rc != 0) return rc;
        const auto plan = runtime_launch_entry_args_plan(runtime);
        return plan.supported ? current.prepare_entry_args({3, 7, plan.tensor_count, plan.scalar_count}) : 0;
    }

    int prepare() { return prepare(helper, slot); }

    int published_worker_count(KernelArgsHelper &current) const {
        DeviceRuntimeLaunchDesc descriptor{};
        std::memcpy(&descriptor, current.runtime_launch_data(), current.runtime_launch_bytes());
        return descriptor.worker_count;
    }
};
}  // namespace

TEST_F(KernelArgsPublication, AdoptedStorageKeepsItsReleaseCallbackAndPhysicalAccountingUntilSuccess) {
    int calls = 0;
    auto release = [](void *state, void *) {
        return ++*static_cast<int *>(state) == 1 ? 17 : 0;
    };
    void *ordinary = allocator.alloc(32);
    ASSERT_NE(ordinary, nullptr);
    auto *shared = std::malloc(4096);
    ASSERT_NE(shared, nullptr);
    ASSERT_TRUE(allocator.adopt(shared, 73, 4096, release, &calls));
    EXPECT_EQ(allocator.committed_bytes(), 4128u);
    auto keep = [](void *, size_t bytes, void *) {
        EXPECT_EQ(bytes, 73u);
        return MemoryAllocator::SweepAction::KeepIt;
    };
    EXPECT_NE(allocator.finalize_except(keep, nullptr, nullptr), 0);
    EXPECT_EQ(calls, 0);
    ASSERT_EQ(allocator.free(shared), 17);
    EXPECT_EQ(allocator.committed_bytes(), 4128u);
    EXPECT_EQ(rts.frees, 0);
    EXPECT_EQ(allocator.finalize(), 0);
    EXPECT_EQ(calls, 2);
    EXPECT_EQ(rts.frees, 1);
    EXPECT_EQ(allocator.committed_bytes(), 0u);
    std::free(shared);
}

extern "C" aclError aclrtPointerGetAttributes(const void *, aclrtPtrAttributes *attributes) {
    if (attributes == nullptr) return -1;
    *attributes = {};
    attributes->pageSize = static_cast<uint32_t>(DEVICE_HUGE_PAGE_BYTES);
    return ACL_SUCCESS;
}
extern "C" rtError_t rtMalloc(void **ptr, uint64_t bytes, uint32_t, uint16_t) {
    if (rts.alloc_rc != 0) return rts.alloc_rc;
    *ptr = std::malloc(bytes);
    if (*ptr == nullptr) return -1;
    std::memset(*ptr, kDeviceMark, bytes);
    ++rts.allocations;
    return 0;
}
extern "C" rtError_t rtFree(void *ptr) {
    ++rts.frees;
    std::free(ptr);
    return 0;
}
static rtError_t copy_descriptor(void *dst, uint64_t capacity, const void *src, uint64_t bytes, rtMemcpyKind_t kind) {
    ++rts.copies;
    EXPECT_EQ(kind, RT_MEMCPY_HOST_TO_DEVICE);
    EXPECT_EQ(capacity, bytes);
    if (rts.copy_rc != 0 && (rts.fail_copy_on == 0 || rts.copies == rts.fail_copy_on)) return rts.copy_rc;
    std::memcpy(dst, src, bytes);
    return 0;
}
extern "C" rtError_t rtMallocHost(void **ptr, uint64_t bytes, uint16_t) {
    if (rts.host_alloc_rc != 0) return rts.host_alloc_rc;
    *ptr = std::malloc(bytes);
    if (*ptr == nullptr) return -1;
    ++rts.host_allocations;
    return 0;
}
extern "C" rtError_t rtFreeHost(void *ptr) {
    if (rts.host_free_rc != 0) return rts.host_free_rc;
    ++rts.host_frees;
    std::free(ptr);
    return 0;
}
extern "C" rtError_t rtMemcpy(void *dst, uint64_t capacity, const void *src, uint64_t bytes, rtMemcpyKind_t kind) {
    EXPECT_EQ(bytes, sizeof(RuntimeSharedState::workers));
    EXPECT_EQ(capacity, bytes);
    EXPECT_EQ(kind, RT_MEMCPY_HOST_TO_DEVICE);
    std::memcpy(dst, src, bytes);
    return 0;
}
extern "C" rtError_t
rtMemcpyAsync(void *dst, uint64_t capacity, const void *src, uint64_t bytes, rtMemcpyKind_t kind, rtStream_t stream) {
    ++rts.async_copies;
    rts.stream = stream;
    rts.queued.push_back({dst, src, bytes, stream});
    if (rts.defer) {
        ++rts.copies;
        rts.pending_target = dst;
        rts.pending_source = src;
        rts.pending_bytes = bytes;
        return rts.copy_rc;
    }
    return copy_descriptor(dst, capacity, src, bytes, kind);
}
extern "C" rtError_t rtStreamQuery(rtStream_t) { return 0; }
extern "C" const char *aclGetRecentErrMsg() { return nullptr; }
// These cases drive the publication step with the launch route refused, so the
// permit never consults a live stream; the query only has to link.
extern "C" aclError aclmdlRICaptureThreadExchangeMode(aclmdlRICaptureMode *) { return -1; }
extern "C" aclError aclmdlRICaptureGetInfo(aclrtStream, aclmdlRICaptureStatus *status, aclmdlRI *) {
    if (status != nullptr) *status = ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE;
    return ACL_SUCCESS;
}

TEST(KernelArgsDefaults, FreshRuntimeStartsWithDiagnosticsDisabled) {
    alignas(Runtime) unsigned char storage[sizeof(Runtime)];
    std::memset(storage, kDeviceMark, sizeof(storage));
    auto *fresh = new (storage) Runtime;
    EXPECT_EQ(fresh->dev.chip_swimlane_level, 0U);
    EXPECT_EQ(fresh->dev.pmu_event_type, 0U);
    EXPECT_EQ(fresh->dev.dump_args_level, 0U);
    fresh->~Runtime();
}

TEST_F(KernelArgsPublication, PrepareOwnsAnIndependentControlSnapshot) {
    runtime.dev.worker_count = 7;
    ASSERT_EQ(prepare(), 0);
    EXPECT_TRUE(helper.runtime_args_prepared());
    EXPECT_EQ(rts.copies, 0);
    EXPECT_EQ(rts.allocations, 1);
    EXPECT_EQ(rts.host_allocations, 0);
    runtime.dev.worker_count = 9;
    EXPECT_EQ(prepare(), PTO_RUNTIME_ERR_INVALID_STATE);
    KernelArgsHelper moved(std::move(helper));
    helper.release_run_view();
    ASSERT_EQ(moved.publish_runtime_args(&rts, rts.sink), 0);
    EXPECT_EQ(published_worker_count(moved), 7);
    EXPECT_EQ(rts.async_copies, 0);
    EXPECT_FALSE(rts.sink.submitted());
    EXPECT_EQ(moved.publish_runtime_args(&rts, rts.sink), PTO_RUNTIME_ERR_INVALID_STATE);
}

TEST_F(KernelArgsPublication, AllocationFailureLeavesNoPublishableRunAndCanRetry) {
    rts.alloc_rc = -78;
    EXPECT_NE(prepare(), 0);
    EXPECT_FALSE(helper.launchable());
    EXPECT_EQ(helper.launch_payload(), nullptr);
    rts.alloc_rc = 0;
    ASSERT_EQ(prepare(), 0);
    ASSERT_EQ(helper.publish_runtime_args(&rts, rts.sink), 0);
    EXPECT_EQ(rts.allocations, 1);
}

TEST_F(KernelArgsPublication, RejectedReprepareDoesNotTouchAnotherSlot) {
    ASSERT_EQ(prepare(), 0);
    SlotPersistentArgs other;
    EXPECT_EQ(prepare(helper, other), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_EQ(other.shared_state, nullptr);
    EXPECT_EQ(other.runtime_upload_source, nullptr);
    EXPECT_TRUE(helper.runtime_args_prepared());
    ASSERT_EQ(helper.publish_runtime_args(&rts, rts.sink), 0);
}

TEST_F(KernelArgsPublication, PinnedSourceAllocationFailurePreservesSharedState) {
    uint64_t value = 17, target = 0;
    HostMetadataRegion region{&target, &value, sizeof(value)};
    ASSERT_EQ(slot.staged_launch_metadata.prepare(&region, 1), 0);
    rts.host_alloc_rc = -72;
    EXPECT_EQ(prepare(), -72);
    EXPECT_FALSE(helper.launchable());
    auto *shared = slot.shared_state;
    ASSERT_NE(shared, nullptr);
    rts.host_alloc_rc = 0;
    ASSERT_EQ(prepare(), 0);
    EXPECT_EQ(slot.shared_state, shared);
    ASSERT_EQ(helper.publish_runtime_args(&rts, rts.sink), 0);
    EXPECT_EQ(target, value);
    EXPECT_EQ(rts.copies, 1);
}

TEST_F(KernelArgsPublication, AbandonmentNeverFreesAPotentialDmaSource) {
    uint64_t value = 17, target = 0;
    HostMetadataRegion region{&target, &value, sizeof(value)};
    ASSERT_EQ(slot.staged_launch_metadata.prepare(&region, 1), 0);
    ASSERT_EQ(prepare(), 0);
    rts.defer = true;
    ASSERT_EQ(helper.publish_runtime_args(&rts, rts.sink), 0);
    void *source = slot.runtime_upload_source;
    void *shared = slot.shared_state;
    abandon_slot_persistent_args(slot);
    EXPECT_EQ(rts.host_frees, 0);
    EXPECT_EQ(rts.frees, 0);
    std::memcpy(rts.pending_target, rts.pending_source, rts.pending_bytes);
    EXPECT_EQ(target, value);
    std::free(source);
    EXPECT_EQ(allocator.free(shared), 0);
}

TEST_F(KernelArgsPublication, MetadataPublicationRetainsOnlyTheExternalSources) {
    uint64_t first = 0, second = 0;
    {
        uint64_t values[] = {17, 29};
        const HostMetadataRegion regions[] = {
            {&first, &values[0], sizeof(first)}, {&second, &values[1], sizeof(second)}
        };
        ASSERT_EQ(slot.staged_launch_metadata.prepare(regions, 2), 0);
        values[0] = 900;
    }
    runtime.dev.worker_count = 7;
    ASSERT_EQ(prepare(), 0);
    EXPECT_EQ(rts.copies, 0);
    EXPECT_EQ(first, 0U);
    EXPECT_EQ(second, 0U);
    EXPECT_EQ(slot.runtime_upload_bytes, sizeof(first) + sizeof(second));
    KernelArgsHelper moved(std::move(helper));
    helper.release_run_view();
    rts.defer = true;
    ASSERT_EQ(moved.publish_runtime_args(&rts, rts.sink), 0);
    EXPECT_EQ(published_worker_count(moved), 7);
    moved.release_run_view();
    ASSERT_EQ(rts.queued.size(), 2U);
    EXPECT_EQ(first, 0U);
    EXPECT_EQ(second, 0U);
    EXPECT_EQ(rts.queued[0].target, &first);
    EXPECT_EQ(rts.queued[1].target, &second);
    auto *pinned = static_cast<std::byte *>(slot.runtime_upload_source);
    ASSERT_EQ(rts.queued[0].source, pinned);
    ASSERT_EQ(rts.queued[1].source, pinned + sizeof(first));
    ASSERT_EQ(rts.host_frees, 0);
    for (const auto &copy : rts.queued) {
        EXPECT_EQ(copy.stream, &rts);
        std::memcpy(copy.target, copy.source, copy.bytes);
    }
    EXPECT_EQ(first, 17U);
    EXPECT_EQ(second, 29U);
    // Replay the recorded DMA operations without another Host prepare/publication.
    const int recorded_copies = rts.copies;
    for (int round = 0; round < 3; ++round) {
        first = 800 + round;
        second = 900 + round;
        for (const auto &copy : rts.queued)
            std::memcpy(copy.target, copy.source, copy.bytes);
        EXPECT_EQ(first, 17U);
        EXPECT_EQ(second, 29U);
        EXPECT_EQ(rts.copies, recorded_copies);
    }
}

TEST_F(KernelArgsPublication, EveryMetadataEnqueueFailureStopsTheDescriptorAndRetainsTheSource) {
    for (int failure = 1; failure <= 2; ++failure) {
        SCOPED_TRACE(failure);
        uint64_t first = 0, second = 0;
        const uint64_t value = 37;
        const HostMetadataRegion regions[] = {{&first, &value, sizeof(value)}, {&second, &value, sizeof(value)}};
        ASSERT_EQ(slot.staged_launch_metadata.prepare(regions, 2), 0);
        ASSERT_EQ(prepare(), 0);
        rts.copies = 0;
        rts.queued.clear();
        rts.sink = {};
        rts.copy_rc = -81;
        rts.fail_copy_on = failure;
        EXPECT_EQ(helper.publish_runtime_args(&rts, rts.sink), -81);
        EXPECT_EQ(rts.copies, failure);
        EXPECT_EQ(rts.queued.size(), static_cast<size_t>(failure));
        EXPECT_TRUE(rts.sink.submitted());
        EXPECT_FALSE(helper.launchable());
        EXPECT_FALSE(helper.runtime_args_published()) << "scheduler DFX cannot read an unpublished batch";
        EXPECT_EQ(helper.launch_payload(), nullptr);
        EXPECT_EQ(first, failure > 1 ? value : 0U);
        EXPECT_EQ(second, failure > 2 ? value : 0U);
        EXPECT_EQ(rts.host_frees, 0);
        EXPECT_NE(slot.runtime_upload_source, nullptr);
        EXPECT_NE(helper.publish_runtime_args(&rts, rts.sink), 0);
        EXPECT_EQ(rts.copies, failure);
    }
    rts.copy_rc = 0;
    // A fresh legacy run has no metadata. It cannot replay the failed batch.
    rts.queued.clear();
    ASSERT_EQ(prepare(), 0);
    ASSERT_EQ(helper.publish_runtime_args(&rts, rts.sink), 0);
    EXPECT_TRUE(rts.queued.empty());
}

TEST_F(KernelArgsPublication, MetadataSourceGrowthFailuresAreRetryableWithoutDeviceSubmission) {
    uint32_t small_source = 19, small_target = 0;
    const HostMetadataRegion small{&small_target, &small_source, sizeof(small_source)};
    ASSERT_EQ(slot.staged_launch_metadata.prepare(&small, 1), 0);
    ASSERT_EQ(prepare(), 0);
    ASSERT_EQ(helper.publish_runtime_args(&rts, rts.sink), 0);
    auto *destination = slot.shared_state;
    void *old_source = slot.runtime_upload_source;
    uint64_t value = 73, target = 0;
    const HostMetadataRegion region{&target, &value, sizeof(value)};
    ASSERT_EQ(slot.staged_launch_metadata.prepare(&region, 1), 0);
    rts.queued.clear();
    rts.sink = {};
    rts.host_free_rc = -71;
    EXPECT_EQ(prepare(), -71);
    EXPECT_EQ(slot.runtime_upload_source, old_source);
    EXPECT_FALSE(helper.launchable());
    EXPECT_FALSE(rts.sink.submitted());
    rts.host_free_rc = 0;
    rts.host_alloc_rc = -72;
    EXPECT_EQ(prepare(), -72);
    EXPECT_EQ(slot.runtime_upload_source, nullptr);
    EXPECT_EQ(slot.runtime_upload_bytes, 0U);
    EXPECT_EQ(slot.shared_state, destination);
    EXPECT_TRUE(rts.queued.empty());
    rts.host_alloc_rc = 0;
    ASSERT_EQ(prepare(), 0);
    ASSERT_EQ(helper.publish_runtime_args(&rts, rts.sink), 0);
    EXPECT_EQ(target, value);
    EXPECT_EQ(slot.shared_state, destination);
    EXPECT_EQ(rts.queued.size(), 1U);
}

TEST_F(KernelArgsPublication, WholeMetadataBatchIsValidatedBeforeAnySourceIsRead) {
    uint64_t target = 0;
    const HostMetadataRegion regions[] = {
        {&target, reinterpret_cast<void *>(1), sizeof(target)}, {nullptr, &target, sizeof(target)}
    };
    EXPECT_EQ(slot.staged_launch_metadata.prepare(regions, 2), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    const HostMetadataRegion overflowing[] = {{&target, reinterpret_cast<void *>(1), SIZE_MAX}, {&target, &target, 1}};
    EXPECT_EQ(slot.staged_launch_metadata.prepare(overflowing, 2), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    const uint64_t value = 47;
    const HostMetadataRegion valid{&target, &value, sizeof(value)};
    ASSERT_EQ(slot.staged_launch_metadata.prepare(&valid, 1), 0);
    EXPECT_EQ(slot.staged_launch_metadata.prepare(regions, 2), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    ASSERT_EQ(prepare(), 0);
    ASSERT_EQ(helper.publish_runtime_args(&rts, rts.sink), 0);
    EXPECT_EQ(target, value);
}

TEST_F(KernelArgsPublication, EmptyStagingClearsAnAbandonedUnpublishedBatch) {
    uint64_t target = 0, value = 53;
    const HostMetadataRegion region{&target, &value, sizeof(value)};
    ASSERT_EQ(slot.staged_launch_metadata.prepare(&region, 1), 0);
    ASSERT_EQ(slot.staged_launch_metadata.prepare(nullptr, 0), 0);
    ASSERT_EQ(prepare(), 0);
    ASSERT_EQ(helper.publish_runtime_args(&rts, rts.sink), 0);
    EXPECT_EQ(target, 0U);
    EXPECT_TRUE(rts.queued.empty());
}

TEST_F(KernelArgsPublication, AppendedResetPreservesEarlierMetadataAndOwnsItsSnapshot) {
    uint64_t target = 0, reset_target = 0;
    const uint64_t value = 67;
    const HostMetadataRegion first{&target, &value, sizeof(value)};
    ASSERT_EQ(slot.staged_launch_metadata.prepare(&first, 1), 0);
    {
        uint64_t reset = 91;
        ASSERT_EQ(slot.staged_launch_metadata.append({&reset_target, &reset, sizeof(reset)}), 0);
        reset = 0;
    }
    // A rejected addition cannot consume or replace the previously staged batch.
    EXPECT_EQ(slot.staged_launch_metadata.append({nullptr, &value, 8}), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(
        slot.staged_launch_metadata.append({&target, reinterpret_cast<void *>(1), SIZE_MAX}),
        PTO_RUNTIME_ERR_INVALID_ARGUMENT
    );
    ASSERT_EQ(prepare(), 0);
    ASSERT_EQ(helper.publish_runtime_args(&rts, rts.sink), 0);
    EXPECT_EQ(target, value);
    EXPECT_EQ(reset_target, 91U);
    ASSERT_EQ(rts.queued.size(), 2U);
    EXPECT_EQ(rts.queued[0].target, &target);
    EXPECT_EQ(rts.queued[1].target, &reset_target);
}

TEST_F(KernelArgsPublication, ReleaseAndReallocationAssignsFreshSharedStateGeneration) {
    ASSERT_EQ(prepare(), 0);
    const uint64_t gen1 = slot.shared_state_generation;
    EXPECT_NE(gen1, 0U);
    helper.release_run_view();
    ASSERT_EQ(release_slot_persistent_args(slot, allocator), 0);
    EXPECT_EQ(slot.shared_state, nullptr);
    EXPECT_EQ(slot.shared_state_generation, 0U);
    ASSERT_EQ(prepare(), 0);
    const uint64_t gen2 = slot.shared_state_generation;
    EXPECT_NE(gen2, 0U);
    EXPECT_NE(gen2, gen1);
}
