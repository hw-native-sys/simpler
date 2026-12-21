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
 * Unit tests for SharedMemory layout from shared_memory.h
 *
 * Tests creation, validation, per-ring independence, alignment, size
 * calculation, and error handling under the DeviceArena-backed init model:
 *   - Wrapper and SM buffer both live in a caller-supplied DeviceArena.
 *   - handle->init(...) writes fields in place; arena.release() reclaims.
 */

#include <gtest/gtest.h>
#include <cstring>
#include <limits>
#include <new>
#include <vector>
#include "runtime_core.h"
#include "runtime_status.h"
#include "shared_memory.h"
#include "support/shared_memory_fixture.h"

// =============================================================================
// Fixture (default-sized, libc-backed arena)
// =============================================================================

class SharedMemoryTest : public ::testing::Test {
protected:
    DeviceArena arena;
    SharedMemoryHandle *handle = nullptr;

    void SetUp() override {
        handle = simpler::ut::make_shared_memory(arena, CHIP_TASK_WINDOW_SIZE, CHIP_HEAP_SIZE);
        ASSERT_NE(handle, nullptr);
    }
};

// =============================================================================
// Normal path
// =============================================================================

TEST_F(SharedMemoryTest, CreateDefaultReturnsNonNull) {
    EXPECT_NE(handle->sm_base, nullptr);
    EXPECT_GT(handle->sm_size, 0u);
}

TEST_F(SharedMemoryTest, ArenaOwnsHandleAndBufferInOneAllocation) {
    ASSERT_TRUE(arena.contains(handle, sizeof(*handle)));
    EXPECT_TRUE(arena.contains(handle->sm_base, handle->sm_size));
    EXPECT_EQ(handle->header, handle->sm_base);
    EXPECT_EQ(arena.alloc_count(), 1u);
    arena.release();
    EXPECT_EQ(arena.free_count(), 1u);
}

TEST_F(SharedMemoryTest, HeaderInitValues) {
    auto *hdr = handle->header;
    EXPECT_EQ(hdr->orchestrator_done.load(), 0);
    EXPECT_EQ(hdr->orch_error_code.load(), 0);
    EXPECT_EQ(hdr->sched_error_bitmap.load(), 0);
    EXPECT_EQ(hdr->sched_error_code.load(), 0);

    // Stall sub-classification fields start cleared; task_id/core are -1 (no S1
    // locator) so a stale read never points at a real task/core.
    EXPECT_EQ(hdr->sched_stall_detail.load(), SIMPLER_STALL_DETAIL_NONE);
    EXPECT_EQ(hdr->sched_stall_completed.load(), 0);
    EXPECT_EQ(hdr->sched_stall_total.load(), 0);
    EXPECT_EQ(hdr->sched_stall_cnt_running.load(), 0);
    EXPECT_EQ(hdr->sched_stall_cnt_ready.load(), 0);
    EXPECT_EQ(hdr->sched_stall_cnt_waiting.load(), 0);
    EXPECT_EQ(hdr->sched_stall_cnt_async_wait.load(), 0);
    EXPECT_EQ(hdr->sched_stall_orch_done.load(), 0);
    EXPECT_EQ(hdr->sched_stall_task_id.load(), TaskId::invalid());
    EXPECT_EQ(hdr->sched_stall_core.load(), -1);

    for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
        auto &fc = hdr->rings[r].fc;
        EXPECT_EQ(fc.current_task_index.load(), 0);
        EXPECT_EQ(fc.last_task_alive.load(), 0);
    }
}

// =============================================================================
// Stall sub-classification (pure decision, no scheduler state)
// =============================================================================

TEST(StallClassificationTest, PriorityRunningOverEverything) {
    // RUNNING dominates regardless of ready/waiting/orch_done.
    EXPECT_EQ(classify_stall_detail(2, 5, 7, 0, 0), SIMPLER_STALL_DETAIL_RUNNING_STALLED);
    EXPECT_EQ(classify_stall_detail(1, 0, 0, 0, 1), SIMPLER_STALL_DETAIL_RUNNING_STALLED);
}

TEST(StallClassificationTest, PriorityReadyThenWaiting) {
    EXPECT_EQ(classify_stall_detail(0, 3, 4, 0, 0), SIMPLER_STALL_DETAIL_READY_IDLE);
    EXPECT_EQ(classify_stall_detail(0, 0, 4, 0, 1), SIMPLER_STALL_DETAIL_DEP_DEADLOCK);
}

TEST(StallClassificationTest, AsyncWaitPrecedesDependencyWaitAndPreservesRunningAndReadyPriority) {
    EXPECT_EQ(classify_stall_detail(0, 0, 0, 1, 1), SIMPLER_STALL_DETAIL_ASYNC_WAIT);
    EXPECT_EQ(classify_stall_detail(0, 0, 3, 1, 0), SIMPLER_STALL_DETAIL_ASYNC_WAIT);
    EXPECT_EQ(classify_stall_detail(1, 0, 3, 1, 1), SIMPLER_STALL_DETAIL_RUNNING_STALLED);
    EXPECT_EQ(classify_stall_detail(0, 1, 3, 1, 1), SIMPLER_STALL_DETAIL_READY_IDLE);
}

TEST(StallClassificationTest, AllZeroSplitsOnOrchDone) {
    // No running/ready/waiting: orchestrator-not-done is starvation; done is the
    // accounting/corruption 'unknown' bucket.
    EXPECT_EQ(classify_stall_detail(0, 0, 0, 0, 0), SIMPLER_STALL_DETAIL_ORCH_STARVATION);
    EXPECT_EQ(classify_stall_detail(0, 0, 0, 0, 1), SIMPLER_STALL_DETAIL_UNKNOWN);
}

TEST(StallClassificationTest, NamesAreStableAndDistinct) {
    EXPECT_STREQ(stall_detail_name(SIMPLER_STALL_DETAIL_NONE), "none");
    EXPECT_STREQ(stall_detail_name(SIMPLER_STALL_DETAIL_RUNNING_STALLED), "S1:running-stalled");
    EXPECT_STREQ(stall_detail_name(SIMPLER_STALL_DETAIL_READY_IDLE), "S3:ready-but-all-idle");
    EXPECT_STREQ(stall_detail_name(SIMPLER_STALL_DETAIL_DEP_DEADLOCK), "S4:dependency-deadlock");
    EXPECT_STREQ(stall_detail_name(SIMPLER_STALL_DETAIL_ORCH_STARVATION), "S5:orchestrator-starvation");
    EXPECT_STREQ(stall_detail_name(SIMPLER_STALL_DETAIL_ASYNC_WAIT), "S6:async-completion-wait");
    EXPECT_STREQ(stall_detail_name(SIMPLER_STALL_DETAIL_UNKNOWN), "unknown:accounting/corruption");
    EXPECT_STREQ(stall_detail_name(12345), "invalid");
}

TEST_F(SharedMemoryTest, Validate) { EXPECT_TRUE(handle->validate()); }

TEST_F(SharedMemoryTest, PerRingIndependence) {
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
        EXPECT_NE(handle->header->rings[r].task_descriptors, nullptr) << "Ring " << r;
        EXPECT_NE(handle->header->rings[r].task_payloads, nullptr) << "Ring " << r;
    }
    for (int r = 1; r < CHIP_MAX_RING_DEPTH; r++) {
        EXPECT_NE(handle->header->rings[r].task_descriptors, handle->header->rings[0].task_descriptors) << "Ring " << r;
    }
}

TEST_F(SharedMemoryTest, PointerAlignment) {
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
        auto addr = reinterpret_cast<uintptr_t>(handle->header->rings[r].task_descriptors);
        EXPECT_EQ(addr % CHIP_ALIGN_SIZE, 0u) << "Ring " << r << " descriptors not aligned";
    }
}

TEST_F(SharedMemoryTest, HeaderAlignment) {
    uintptr_t header_addr = (uintptr_t)handle->header;
    EXPECT_EQ(header_addr % CHIP_ALIGN_SIZE, 0u) << "Header must be cache-line aligned";
}

// Descriptor and payload regions don't overlap within or across rings.
TEST(SharedMemoryLayout, RegionsNonOverlapping) {
    DeviceArena arena;
    SharedMemoryHandle *h = simpler::ut::make_shared_memory(arena, /*ws=*/64, /*heap=*/4096);
    ASSERT_NE(h, nullptr);

    for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
        uintptr_t desc_start = (uintptr_t)h->header->rings[r].task_descriptors;
        uintptr_t desc_end = desc_start + 64 * sizeof(TaskDescriptor);
        uintptr_t payload_start = (uintptr_t)h->header->rings[r].task_payloads;

        EXPECT_GE(payload_start, desc_end) << "Ring " << r << ": payload region should not overlap descriptors";
    }

    for (int r = 0; r < CHIP_MAX_RING_DEPTH - 1; r++) {
        uintptr_t this_payload_end = (uintptr_t)h->header->rings[r].task_payloads + 64 * sizeof(TaskPayload);
        uintptr_t next_desc_start = (uintptr_t)h->header->rings[r + 1].task_descriptors;
        EXPECT_GE(next_desc_start, this_payload_end) << "Ring " << r << " and " << (r + 1) << " should not overlap";
    }
}

// =============================================================================
// Size calculation
// =============================================================================

TEST(SharedMemoryCalcSize, NonZero) {
    uint64_t size = SharedMemoryHandle::calculate_size(CHIP_TASK_WINDOW_SIZE);
    EXPECT_GT(size, 0u);
}

TEST(SharedMemoryCalcSize, LargerWindowGivesLargerSize) {
    uint64_t small_size = SharedMemoryHandle::calculate_size(64);
    uint64_t large_size = SharedMemoryHandle::calculate_size(256);
    EXPECT_GT(large_size, small_size);
}

TEST(SharedMemoryCalcSize, HeaderAligned) { EXPECT_EQ(sizeof(SharedMemoryHeader) % CHIP_ALIGN_SIZE, 0u); }

TEST(SharedMemoryCalcSize, PerRingDifferentSizes) {
    uint64_t ws[CHIP_MAX_RING_DEPTH] = {128, 256, 512, 1024};
    uint64_t size = SharedMemoryHandle::calculate_size_per_ring(ws);

    uint64_t uniform_size = SharedMemoryHandle::calculate_size(128);
    EXPECT_GT(size, uniform_size);
}

TEST(SharedMemoryLayout, InitPerRingWritesHeaderValues) {
    uint64_t ws[CHIP_MAX_RING_DEPTH] = {16, 32, 64, 128};
    uint64_t heaps[CHIP_MAX_RING_DEPTH] = {10 * 1024, 20 * 1024, 30 * 1024, 40 * 1024};
    const uint64_t sm_size = SharedMemoryHandle::calculate_size_per_ring(ws);

    DeviceArena arena;
    const size_t off_handle = arena.reserve(sizeof(SharedMemoryHandle), alignof(SharedMemoryHandle));
    const size_t off_buffer = arena.reserve(static_cast<size_t>(sm_size), CHIP_ALIGN_SIZE);
    ASSERT_NE(arena.commit(), nullptr);

    auto *handle = static_cast<SharedMemoryHandle *>(arena.region_ptr(off_handle));
    std::memset(handle, 0, sizeof(*handle));
    void *buffer = arena.region_ptr(off_buffer);
    std::memset(buffer, 0, static_cast<size_t>(sm_size));
    ASSERT_TRUE(handle->init_per_ring(buffer, sm_size, ws, heaps));

    for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
        EXPECT_EQ(handle->header->rings[r].task_window_size, ws[r]);
        EXPECT_EQ(handle->header->rings[r].heap_size, heaps[r]);
        EXPECT_EQ(handle->header->rings[r].task_window_mask, static_cast<int32_t>(ws[r] - 1));
    }
}

TEST(RuntimeArenaLayout, PerRingConfigInitializesRuntimeComponents) {
    // Four descriptors require padding before the first payload array.
    uint64_t ws[CHIP_MAX_RING_DEPTH] = {4, 32, 64, 128};
    uint64_t heaps[CHIP_MAX_RING_DEPTH] = {10 * 1024, 20 * 1024, 30 * 1024, 40 * 1024};
    int32_t dep_caps[CHIP_MAX_RING_DEPTH] = {4, 8, 16, 32};
    const uint64_t sm_size = SharedMemoryHandle::calculate_size_per_ring(ws);
    uint64_t total_heap = 0;
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
        total_heap += heaps[r];
    }

    DeviceArena runtime_arena;
    RuntimeArenaLayout layout = runtime_reserve_layout(runtime_arena, ws, heaps, dep_caps);
    ASSERT_NE(runtime_arena.commit(DeviceArena::kDefaultBaseAlign), nullptr);

    DeviceArena sm_arena;
    const size_t sm_off = sm_arena.reserve(static_cast<size_t>(sm_size), CHIP_ALIGN_SIZE);
    ASSERT_NE(sm_arena.commit(), nullptr);
    void *sm = sm_arena.region_ptr(sm_off);
    std::memset(sm, 0, static_cast<size_t>(sm_size));

    std::vector<char> gm(static_cast<size_t>(total_heap));
    RuntimeContext *rt = runtime_init_instance(runtime_arena, layout, sm, gm.data());
    ASSERT_NE(rt, nullptr);

    EXPECT_EQ(rt->orchestrator.gm_heap_base, gm.data());
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
        EXPECT_EQ(layout.sizing.task_window_sizes[r], ws[r]);
        EXPECT_EQ(layout.sizing.heap_sizes[r], heaps[r]);
        EXPECT_EQ(layout.sizing.dep_pool_capacities[r], dep_caps[r]);
        EXPECT_EQ(rt->orchestrator.rings[r].task_allocator.window_size(), static_cast<int32_t>(ws[r]));
        EXPECT_EQ(rt->orchestrator.rings[r].task_allocator.heap_capacity(), heaps[r]);
        EXPECT_EQ(rt->orchestrator.rings[r].fanin_pool.capacity, dep_caps[r]);
        EXPECT_EQ(rt->scheduler.ring_sched_states[r].dep_pool.capacity, dep_caps[r]);
        EXPECT_TRUE(rt->scheduler.ring_sched_states[r].publication_batching_enabled);
    }

    // Shared scratch can have a fresh header at the same address.
    ASSERT_EQ(rt->sm_handle->header, sm);
    auto *header = ::new (sm) SharedMemoryHeader{};
    header->orchestrator_done.store(1);
    header->rings[0].fc.current_task_index.store(3);
    header->rings[0].fc.last_task_alive.store(2);
    ASSERT_TRUE(runtime_reset_for_reuse(rt, sm));
    EXPECT_EQ(header->orchestrator_done.load(), 0);
    EXPECT_EQ(header->rings[0].fc.current_task_index.load(), 0);
    EXPECT_EQ(header->rings[0].fc.last_task_alive.load(), 0);
    EXPECT_EQ(header->total_size, sm_size);
    size_t offset = sizeof(SharedMemoryHeader);
    auto *base = static_cast<char *>(sm);
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; r++) {
        EXPECT_TRUE(rt->scheduler.ring_sched_states[r].publication_batching_enabled);
        const auto &ring = header->rings[r];
        EXPECT_EQ(ring.task_window_size, ws[r]);
        EXPECT_EQ(ring.task_window_mask, static_cast<int32_t>(ws[r] - 1));
        EXPECT_EQ(ring.heap_size, heaps[r]);
        EXPECT_EQ(ring.task_descriptors_offset, offset);
        EXPECT_EQ(ring.task_descriptors, reinterpret_cast<TaskDescriptor *>(base + offset));
        offset += CHIP_ALIGN_UP(ws[r] * sizeof(TaskDescriptor), CHIP_ALIGN_SIZE);
        EXPECT_EQ(ring.task_payloads, reinterpret_cast<TaskPayload *>(base + offset));
        offset += CHIP_ALIGN_UP(ws[r] * sizeof(TaskPayload), CHIP_ALIGN_SIZE);
        EXPECT_EQ(ring.slot_states, reinterpret_cast<ChipTaskSlotState *>(base + offset));
        offset += CHIP_ALIGN_UP(ws[r] * sizeof(ChipTaskSlotState), CHIP_ALIGN_SIZE);
    }
    EXPECT_EQ(offset, sm_size);
}

TEST(RuntimeArenaLayout, ReplaysPreserveReclaimPublicationAfterAbort) {
    uint64_t ws[CHIP_MAX_RING_DEPTH] = {16, 32, 64, 128};
    uint64_t heaps[CHIP_MAX_RING_DEPTH] = {10 * 1024, 20 * 1024, 30 * 1024, 40 * 1024};
    int32_t dep_caps[CHIP_MAX_RING_DEPTH] = {4, 8, 16, 32};
    const uint64_t sm_size = SharedMemoryHandle::calculate_size_per_ring(ws);

    DeviceArena arena;
    const RuntimeArenaLayout layout = runtime_reserve_layout(arena, ws, heaps, dep_caps);
    ASSERT_NE(arena.commit(), nullptr);
    std::memset(arena.base(), 0xa5, arena.total_size());
    DeviceArena sm_arena;
    sm_arena.reserve(sm_size, CHIP_ALIGN_SIZE);
    void *sm = sm_arena.commit();
    ASSERT_NE(sm, nullptr);
    std::vector<char> gm(100 * 1024, 0x5a);
    const RuntimeInstanceArgs args{
        reinterpret_cast<uint64_t>(arena.base()), reinterpret_cast<uint64_t>(sm), reinterpret_cast<uint64_t>(gm.data()),
        layout
    };
    ASSERT_EQ(runtime_create_instance(args), 0);
    auto *rt = static_cast<RuntimeContext *>(arena.region_ptr(layout.offsets.off_runtime));
    auto &queue = rt->scheduler.ready_queues[static_cast<int>(ResourceShape::MIX)];
    ChipTaskSlotState slot{};
    slot.active_mask = LaneMask::all();

    for (int round = 0; round < 3; ++round) {
        ASSERT_EQ(rt->orchestrator.scheduler, &rt->scheduler);
        ASSERT_TRUE(runtime_reset_for_reuse(rt, sm));
        auto *request = &rt->scheduler.publication_request_mask;
        auto *ack = &rt->scheduler.publication_ack_mask;
        EXPECT_EQ(queue.size(), 0u);
        EXPECT_TRUE(queue.reserved_mix_lanes().is_empty());
        ASSERT_TRUE(queue.push(&slot));
        ASSERT_TRUE(queue.reserved_mix_lanes().is_full());
        EXPECT_EQ(rt->gm_heap, gm.data());
        EXPECT_EQ(gm.front(), 0x5a);
        EXPECT_EQ(request->load(), 0u);
        EXPECT_EQ(ack->load(), 0u);
        for (uint8_t r = 0; r < CHIP_MAX_RING_DEPTH; ++r) {
            const auto &ring = rt->orchestrator.rings[r];
            const auto &sched = rt->scheduler.ring_sched_states[r];
            EXPECT_TRUE(ring.task_allocator.reclaim_publication_is_wired_to(request, ack, r));
            EXPECT_TRUE(ring.fanin_pool.reclaim_publication_is_wired_to(request, ack, r));
            EXPECT_TRUE(sched.dep_pool.reclaim_publication_is_wired_to(request, ack, r));
            EXPECT_TRUE(sched.publication_batching_enabled);
        }
        request->store(1);
        ack->store(2);
        if (round != 1) EXPECT_EQ(queue.pop(), &slot);
    }
}

TEST(RuntimeArenaLayout, RejectsOverflowingPerRingHeapSum) {
    uint64_t ws[CHIP_MAX_RING_DEPTH] = {16, 32, 64, 128};
    uint64_t heaps[CHIP_MAX_RING_DEPTH] = {std::numeric_limits<uint64_t>::max(), 1, 0, 0};
    int32_t dep_caps[CHIP_MAX_RING_DEPTH] = {4, 8, 16, 32};

    DeviceArena runtime_arena;
    RuntimeArenaLayout layout = runtime_reserve_layout(runtime_arena, ws, heaps, dep_caps);
    ASSERT_NE(runtime_arena.commit(DeviceArena::kDefaultBaseAlign), nullptr);

    char sm = 0;
    char gm = 0;
    EXPECT_EQ(runtime_init_instance(runtime_arena, layout, &sm, &gm), nullptr);

    OrchestratorState orch{};
    EXPECT_FALSE(orch.init_data_from_layout(layout.offsets.orch, runtime_arena, &sm, &gm, heaps, ws));
}

// =============================================================================
// Boundary conditions
// =============================================================================

// Zero window size: all ring descriptor pointers collapse to the same address.
TEST(SharedMemoryBoundary, ZeroWindowSize) {
    uint64_t size = SharedMemoryHandle::calculate_size(0);
    uint64_t header_size = CHIP_ALIGN_UP(sizeof(SharedMemoryHeader), CHIP_ALIGN_SIZE);
    EXPECT_EQ(size, header_size);

    DeviceArena arena;
    SharedMemoryHandle *h = simpler::ut::make_shared_memory(arena, /*ws=*/0, /*heap=*/4096);
    if (h) {
        for (int r = 0; r < CHIP_MAX_RING_DEPTH - 1; r++) {
            EXPECT_EQ(h->header->rings[r].task_descriptors, h->header->rings[r + 1].task_descriptors)
                << "Zero window: all rings' descriptor pointers collapse to same address";
        }
    }
}

TEST(SharedMemoryBoundary, ValidateDetectsCorruption) {
    DeviceArena arena;
    SharedMemoryHandle *h = simpler::ut::make_shared_memory(arena, /*ws=*/256, /*heap=*/4096);
    ASSERT_NE(h, nullptr);
    EXPECT_TRUE(h->validate());

    h->header->rings[0].fc.current_task_index.store(-1);
    EXPECT_FALSE(h->validate());
}

TEST(SharedMemoryBoundary, InitRejectsUndersizedBuffer) {
    // init() must refuse an SM buffer smaller than calculate_size(window_size).
    SharedMemoryHandle handle{};
    char buf[64]{};
    EXPECT_FALSE(handle.init(buf, sizeof(buf), /*task_window_size=*/256, /*heap=*/4096));
}
