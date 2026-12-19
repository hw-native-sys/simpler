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
// Shared handshake initialization and descriptor publication have independent lifetimes.
// CPU-backed RTS storage observes the production helper and allocator boundaries.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "acl/acl.h"
#include "device_runner_helpers.h"

namespace {
// Byte every fresh device block is seeded with, standing in for what the device
// left there. A range still holding it was not copied into.
constexpr unsigned char kDeviceMark = 0xa5;

struct RtsState {
    int alloc_rc = 0;
    int free_rc = 0;
    int free_host_rc = 0;
    int copy_rc = 0;
    int copies = 0;
    int initialization_rc = 0;
    int initializations = 0;
    LaunchProgressSink sink;
    int allocations = 0;
    int frees = 0;
    uint64_t last_copy_bytes = 0;
} rts;

class WorkersPublication : public ::testing::Test {
protected:
    void SetUp() override { rts = {}; }
    void TearDown() override {
        EXPECT_EQ(release_slot_persistent_args(slot, allocator), 0);
        EXPECT_EQ(allocator.get_allocation_count(), expected_leaked_allocations);
    }

    // Blocks the case dropped without freeing. Only the quarantine path does
    // that, and it does it deliberately: a poisoned card cannot retire
    // per-resource frees, so the allocation outlives the slot and the force
    // reset in finalize() is what reclaims it.
    size_t expected_leaked_allocations = 0;

    int prepare_replayable() {
        runtime.set_active_callable_id(3);
        const int rc = helper.prepare_runtime_args(runtime, allocator, slot);
        if (rc != 0) return rc;
        const auto plan = runtime_launch_entry_args_plan(runtime);
        return plan.supported ? helper.prepare_entry_args({3, 7, plan.tensor_count, plan.scalar_count}) : 0;
    }

    int publish_once() {
        const int rc = prepare_replayable();
        return rc != 0 ? rc : helper.publish_runtime_args(this, rts.sink);
    }

    // The block's handshake region, as the device would see it.
    const unsigned char *device_workers() const {
        return reinterpret_cast<const unsigned char *>(slot.shared_state->workers);
    }
    bool device_workers_all(unsigned char value) const {
        const unsigned char *bytes = device_workers();
        for (size_t i = 0; i < sizeof(RuntimeSharedState::workers); ++i) {
            if (bytes[i] != value) return false;
        }
        return true;
    }

    MemoryAllocator allocator;
    SlotPersistentArgs slot;
    Runtime runtime;
    KernelArgsHelper helper;
};
}  // namespace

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
    if (rts.free_rc != 0) return rts.free_rc;
    std::free(ptr);
    return 0;
}
extern "C" rtError_t rtMallocHost(void **ptr, uint64_t bytes, uint16_t) {
    *ptr = std::malloc(bytes);
    return *ptr == nullptr ? -1 : 0;
}
extern "C" rtError_t rtFreeHost(void *ptr) {
    if (rts.free_host_rc != 0) return rts.free_host_rc;
    std::free(ptr);
    return 0;
}
extern "C" rtError_t rtMemcpy(void *dst, uint64_t capacity, const void *src, uint64_t bytes, rtMemcpyKind_t kind) {
    ++rts.initializations;
    EXPECT_EQ(kind, RT_MEMCPY_HOST_TO_DEVICE);
    EXPECT_EQ(capacity, bytes);
    if (rts.initialization_rc != 0) return rts.initialization_rc;
    std::memcpy(dst, src, bytes);
    return 0;
}
extern "C" rtError_t
rtMemcpyAsync(void *dst, uint64_t capacity, const void *src, uint64_t bytes, rtMemcpyKind_t kind, rtStream_t) {
    ++rts.copies;
    rts.last_copy_bytes = bytes;
    EXPECT_EQ(kind, RT_MEMCPY_HOST_TO_DEVICE);
    EXPECT_EQ(capacity, bytes);
    if (rts.copy_rc != 0) return rts.copy_rc;
    std::memcpy(dst, src, bytes);
    return 0;
}
extern "C" rtError_t rtStreamQuery(rtStream_t) { return 0; }
extern "C" const char *aclGetRecentErrMsg() { return nullptr; }
// The production publication path no longer consults capture status.
extern "C" aclError aclmdlRICaptureGetInfo(aclrtStream, aclmdlRICaptureStatus *status, aclmdlRI *) {
    if (status != nullptr) *status = ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE;
    return ACL_SUCCESS;
}

TEST_F(WorkersPublication, FirstAndLaterPacketsKeepOneSharedStateWithoutReinitializingReports) {
    ASSERT_EQ(publish_once(), 0);
    EXPECT_TRUE(slot.workers_initialized);
    EXPECT_TRUE(device_workers_all(0u));
    EXPECT_EQ(rts.initializations, 1);
    EXPECT_EQ(rts.copies, 0);
    auto *shared = slot.shared_state;
    std::memset(const_cast<unsigned char *>(device_workers()), 0x5a, sizeof(RuntimeSharedState::workers));
    helper.release_run_view();
    ASSERT_EQ(publish_once(), 0);
    EXPECT_TRUE(device_workers_all(0x5a));
    EXPECT_EQ(slot.shared_state, shared);
    EXPECT_EQ(rts.allocations, 1);
    EXPECT_EQ(rts.initializations, 1);
    EXPECT_EQ(rts.copies, 0);
}

TEST_F(WorkersPublication, FailedInitializationRetainsAllocationForRetry) {
    rts.initialization_rc = -82;
    EXPECT_EQ(prepare_replayable(), -82);
    EXPECT_FALSE(slot.workers_initialized);
    EXPECT_FALSE(helper.launchable());
    auto *allocation = slot.shared_state;
    ASSERT_NE(allocation, nullptr);
    rts.initialization_rc = 0;
    ASSERT_EQ(prepare_replayable(), 0);
    EXPECT_EQ(slot.shared_state, allocation);
    EXPECT_EQ(rts.allocations, 1);
    EXPECT_EQ(rts.initializations, 2);
    EXPECT_TRUE(device_workers_all(0u));
}

TEST_F(WorkersPublication, FailedMetadataPublicationDoesNotReinitializeReports) {
    uint64_t value = 7, target = 0;
    HostMetadataRegion region{&target, &value, sizeof(value)};
    ASSERT_EQ(slot.staged_launch_metadata.prepare(&region, 1), 0);
    rts.copy_rc = -91;
    EXPECT_EQ(publish_once(), -91);
    EXPECT_TRUE(slot.workers_initialized);
    EXPECT_FALSE(helper.launchable());
    EXPECT_EQ(target, 0u);
    ASSERT_EQ(slot.staged_launch_metadata.prepare(&region, 1), 0);
    rts.copy_rc = 0;
    ASSERT_EQ(publish_once(), 0);
    EXPECT_EQ(target, value);
    EXPECT_EQ(rts.initializations, 1);
    EXPECT_EQ(rts.copies, 2);
}

TEST_F(WorkersPublication, ReleasedOrAbandonedStateDoesNotInheritInitialization) {
    ASSERT_EQ(publish_once(), 0);
    ASSERT_EQ(release_slot_persistent_args(slot, allocator), 0);
    EXPECT_FALSE(slot.workers_initialized);
    helper.release_run_view();
    ASSERT_EQ(publish_once(), 0);
    EXPECT_EQ(rts.allocations, 2);
    EXPECT_EQ(rts.initializations, 2);
    auto *abandoned = slot.shared_state;
    abandon_slot_persistent_args(slot);
    EXPECT_FALSE(slot.workers_initialized);
    EXPECT_EQ(slot.shared_state, nullptr);
    EXPECT_EQ(allocator.free(abandoned), 0);
    helper.release_run_view();
    ASSERT_EQ(publish_once(), 0);
    EXPECT_EQ(rts.initializations, 3);
}

TEST_F(WorkersPublication, FailedDeviceAndPinnedFreeRetainOnlyUnreleasedBacking) {
    uint64_t value = 7, target = 0;
    HostMetadataRegion region{&target, &value, sizeof(value)};
    ASSERT_EQ(slot.staged_launch_metadata.prepare(&region, 1), 0);
    ASSERT_EQ(publish_once(), 0);
    helper.release_run_view();
    auto *allocation = slot.shared_state;
    auto *source = slot.runtime_upload_source;
    rts.free_rc = -71;
    rts.free_host_rc = -72;
    EXPECT_EQ(release_slot_persistent_args(slot, allocator), -71);
    EXPECT_EQ(slot.shared_state, allocation);
    EXPECT_EQ(slot.runtime_upload_source, source);
    rts.free_rc = 0;
    EXPECT_EQ(release_slot_persistent_args(slot, allocator), -72);
    EXPECT_EQ(slot.shared_state, nullptr);
    EXPECT_EQ(slot.runtime_upload_source, source);
    rts.free_host_rc = 0;
    ASSERT_EQ(release_slot_persistent_args(slot, allocator), 0);
    EXPECT_FALSE(slot.workers_initialized);
    EXPECT_EQ(slot.runtime_upload_source, nullptr);
}
