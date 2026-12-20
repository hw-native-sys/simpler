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
 * Unit tests for TaskAllocator from ring_buffer.h
 *
 * Tests ring buffer allocation, heap bump logic, wrap-around, alignment,
 * task window flow control, and heap_available semantics.
 *
 * The allocator is single-threaded (orchestrator thread), so no concurrency
 * tests are needed. TaskAllocator owns the task window and the heap together,
 * so a slot and its output buffer are checked and committed as one unit.
 *
 * Design contracts (try_bump_heap):
 *
 * - Wrap-around guard uses `tail > alloc_size` (strict >).  When
 *   tail == alloc_size the wrap branch returns nullptr.  Allowing it
 *   would create top == tail (full/empty ambiguity).  Strict >
 *   sacrifices one quantum of capacity.
 *
 * - heap_available() returns max(at_end, at_begin), not the sum.
 *   A single allocation cannot split across the wrap boundary.
 *
 * - Zero-size allocation is a no-op returning the current top.
 *   Two consecutive zero-size allocs return the SAME pointer.
 *
 * - Wrap path wasted space: space between old top and heap_size is not
 *   reclaimed.  Inherent ring-buffer fragmentation cost.
 */

#include <gtest/gtest.h>

#include <atomic>
#include <climits>
#include <cstring>
#include <set>
#include <vector>

#include "ring_buffer.h"

// =============================================================================
// Helpers
//
// WHITE-BOX: consume_up_to simulates the scheduler consuming tasks by directly
// writing descriptor.packed_buffer_end and advancing last_alive.  This binds
// to the internal tail-derivation mechanism.  If the allocator's reclaim
// protocol changes (e.g. explicit tail field instead of packed_buffer_end),
// this helper and all wrap/reclaim tests must be updated.
// =============================================================================

static void consume_up_to(
    std::vector<TaskDescriptor> &descriptors, std::atomic<int32_t> &last_alive, void *heap_base, int32_t window_size,
    int32_t new_last_alive, uint64_t heap_tail_offset
) {
    int32_t last_consumed = new_last_alive - 1;
    descriptors[last_consumed & (window_size - 1)].packed_buffer_end =
        static_cast<char *>(heap_base) + heap_tail_offset;
    last_alive.store(new_last_alive, std::memory_order_release);
}

// =============================================================================
// Fixture
// =============================================================================

class TaskAllocatorTest : public ::testing::Test {
protected:
    static constexpr int32_t WINDOW_SIZE = 16;
    static constexpr uint64_t HEAP_SIZE = 4096;

    std::vector<TaskDescriptor> descriptors;
    ChipTaskSlotState slots[WINDOW_SIZE]{};
    alignas(64) uint8_t heap_buf[HEAP_SIZE]{};
    std::atomic<int32_t> current_index{0};
    std::atomic<int32_t> last_alive{0};
    std::atomic<int32_t> error_code{SIMPLER_ERROR_NONE};
    TaskAllocator allocator{};

    void SetUp() override {
        descriptors.assign(WINDOW_SIZE, TaskDescriptor{});
        std::memset(heap_buf, 0, sizeof(heap_buf));
        current_index.store(0);
        last_alive.store(0);
        error_code.store(SIMPLER_ERROR_NONE);
        allocator.init(
            descriptors.data(), WINDOW_SIZE, &current_index, &last_alive, heap_buf, HEAP_SIZE, &error_code, slots
        );
    }
};

// =============================================================================
// Normal path
// =============================================================================

TEST_F(TaskAllocatorTest, InitialState) {
    EXPECT_EQ(allocator.window_size(), WINDOW_SIZE);
    EXPECT_EQ(allocator.active_count(), 0);
    EXPECT_EQ(allocator.heap_top(), 0u);
    EXPECT_EQ(allocator.heap_capacity(), HEAP_SIZE);
    EXPECT_EQ(allocator.heap_available(), HEAP_SIZE);
}

TEST_F(TaskAllocatorTest, AllocNonZeroSize) {
    auto result = allocator.alloc(100);
    ASSERT_FALSE(result.failed());
    EXPECT_EQ(result.task_id, 0);
    EXPECT_EQ(result.slot, 0);
    EXPECT_NE(result.packed_base, nullptr);
    // 100 bytes aligned up to CHIP_ALIGN_SIZE (64) = 128
    uint64_t expected_aligned = CHIP_ALIGN_UP(100u, CHIP_ALIGN_SIZE);
    EXPECT_EQ(expected_aligned, 128u);
    EXPECT_EQ(allocator.heap_top(), expected_aligned);
    EXPECT_EQ(
        static_cast<char *>(result.packed_end) - static_cast<char *>(result.packed_base),
        static_cast<ptrdiff_t>(expected_aligned)
    );
}

TEST_F(TaskAllocatorTest, SequentialTaskIds) {
    int32_t prev_id = -1;
    for (int i = 0; i < 5; i++) {
        auto result = allocator.alloc(0);
        ASSERT_FALSE(result.failed()) << "Alloc failed at i=" << i;
        EXPECT_EQ(result.task_id, prev_id + 1) << "Task IDs must be monotonically increasing";
        EXPECT_EQ(result.slot, result.task_id & (WINDOW_SIZE - 1));
        prev_id = result.task_id;
    }
    EXPECT_EQ(allocator.active_count(), 5);
}

TEST_F(TaskAllocatorTest, OutputSizeAlignment) {
    // 1 byte -> aligned to 64
    auto r1 = allocator.alloc(1);
    ASSERT_FALSE(r1.failed());
    EXPECT_EQ(allocator.heap_top(), 64u);

    // Another 33 bytes -> aligned to 64, total 128
    auto r2 = allocator.alloc(33);
    ASSERT_FALSE(r2.failed());
    EXPECT_EQ(allocator.heap_top(), 128u);

    // Exactly 64 bytes -> stays 64, total 192
    auto r3 = allocator.alloc(64);
    ASSERT_FALSE(r3.failed());
    EXPECT_EQ(allocator.heap_top(), 192u);
}

TEST_F(TaskAllocatorTest, SlotMappingPowerOfTwoWindow) {
    std::set<int32_t> slots;
    for (int i = 0; i < WINDOW_SIZE; i++) {
        consume_up_to(descriptors, last_alive, heap_buf, WINDOW_SIZE, i, 0);
        auto r = allocator.alloc(0);
        ASSERT_FALSE(r.failed());
        EXPECT_EQ(r.slot, r.task_id & (WINDOW_SIZE - 1));
        slots.insert(r.slot);
    }
    EXPECT_EQ(slots.size(), static_cast<size_t>(WINDOW_SIZE))
        << "Every slot should be visited exactly once over one window cycle";
}

TEST_F(TaskAllocatorTest, UpdateHeapTailFromConsumedTask) {
    auto r1 = allocator.alloc(256);
    ASSERT_FALSE(r1.failed());
    EXPECT_EQ(allocator.heap_top(), 256u);

    EXPECT_EQ(allocator.heap_available(), HEAP_SIZE - 256u);

    consume_up_to(descriptors, last_alive, heap_buf, WINDOW_SIZE, 1, 256);

    // Force the allocator to observe the new last_alive by doing another alloc
    auto r2 = allocator.alloc(0);
    ASSERT_FALSE(r2.failed());

    // top=256, tail=256: the ring is empty despite both cursors being non-zero.
    EXPECT_EQ(allocator.heap_available(), HEAP_SIZE);
}

TEST_F(TaskAllocatorTest, UpdateHeapTailAtTask0) {
    auto r1 = allocator.alloc(64);
    ASSERT_FALSE(r1.failed());
    EXPECT_EQ(r1.task_id, 0);

    descriptors[0].packed_buffer_end = static_cast<char *>(static_cast<void *>(heap_buf)) + 64;
    last_alive.store(1, std::memory_order_release);

    auto r2 = allocator.alloc(0);
    ASSERT_FALSE(r2.failed());
    EXPECT_EQ(r2.task_id, 1);
}

TEST_F(TaskAllocatorTest, UpdateHeapTailIdempotent) {
    auto r1 = allocator.alloc(128);
    ASSERT_FALSE(r1.failed());

    consume_up_to(descriptors, last_alive, heap_buf, WINDOW_SIZE, 1, 128);

    auto r2 = allocator.alloc(0);
    ASSERT_FALSE(r2.failed());
    uint64_t avail_after_first = allocator.heap_available();

    auto r3 = allocator.alloc(0);
    ASSERT_FALSE(r3.failed());
    EXPECT_EQ(allocator.heap_available(), avail_after_first);
}

TEST_F(TaskAllocatorTest, HeapAvailableTopGeTail) {
    EXPECT_EQ(allocator.heap_available(), HEAP_SIZE);

    auto r1 = allocator.alloc(256);
    ASSERT_FALSE(r1.failed());
    EXPECT_EQ(allocator.heap_available(), HEAP_SIZE - 256u);
}

TEST_F(TaskAllocatorTest, HeapAvailableTopLtTail) {
    auto r1 = allocator.alloc(HEAP_SIZE - 64);
    ASSERT_FALSE(r1.failed());
    consume_up_to(descriptors, last_alive, heap_buf, WINDOW_SIZE, 1, HEAP_SIZE - 64);

    auto r2 = allocator.alloc(128);
    ASSERT_FALSE(r2.failed());
    // top=128, tail=HEAP_SIZE-64: available = (HEAP_SIZE-64) - 128
    EXPECT_EQ(allocator.heap_available(), HEAP_SIZE - 64 - 128);
}

// =============================================================================
// Boundary conditions
// =============================================================================

TEST_F(TaskAllocatorTest, HeapExactFitAtEnd) {
    // Allocate 4032 bytes to leave exactly 64 at end.
    auto r1 = allocator.alloc(HEAP_SIZE - 64);
    ASSERT_FALSE(r1.failed());
    EXPECT_EQ(allocator.heap_top(), HEAP_SIZE - 64u);

    auto r2 = allocator.alloc(64);
    ASSERT_FALSE(r2.failed());
    EXPECT_EQ(allocator.heap_top(), HEAP_SIZE);
    EXPECT_EQ(static_cast<char *>(r2.packed_base), reinterpret_cast<char *>(heap_buf) + HEAP_SIZE - 64);
}

// Wrap guard `tail > alloc_size` uses strict > to prevent full/empty ambiguity.
// If the allocation were allowed, heap_top would advance to alloc_size == tail,
// making top == tail.  Because top == tail is the canonical "empty" state, the
// ring could not distinguish "completely full" from "completely empty".
TEST_F(TaskAllocatorTest, HeapWrapGuardRejectsTailEqualsAllocSize) {
    auto r1 = allocator.alloc(HEAP_SIZE);
    ASSERT_FALSE(r1.failed());
    EXPECT_EQ(allocator.heap_top(), HEAP_SIZE);

    consume_up_to(descriptors, last_alive, heap_buf, WINDOW_SIZE, 1, 64);

    auto r2 = allocator.alloc(64);
    EXPECT_TRUE(r2.failed()) << "wrap guard must reject when tail == alloc_size (full/empty ambiguity)";
}

TEST_F(TaskAllocatorTest, HeapWrapAroundSuccess) {
    auto r1 = allocator.alloc(HEAP_SIZE);
    ASSERT_FALSE(r1.failed());

    consume_up_to(descriptors, last_alive, heap_buf, WINDOW_SIZE, 1, 128);

    auto r2 = allocator.alloc(64);
    ASSERT_FALSE(r2.failed());
    EXPECT_EQ(r2.packed_base, static_cast<void *>(heap_buf));
    EXPECT_EQ(allocator.heap_top(), 64u);
}

TEST_F(TaskAllocatorTest, HeapEmptyRingRebasesForContiguousAlloc) {
    constexpr uint64_t allocation_size = 3000;
    auto r1 = allocator.alloc(allocation_size);
    ASSERT_FALSE(r1.failed());
    const uint64_t aligned_size = allocator.heap_top();

    consume_up_to(descriptors, last_alive, heap_buf, WINDOW_SIZE, 1, aligned_size);

    auto r2 = allocator.alloc(allocation_size);
    ASSERT_FALSE(r2.failed()) << "an empty ring must place an allocation that fits its full capacity";
    EXPECT_EQ(r2.packed_base, static_cast<void *>(heap_buf));
    EXPECT_EQ(allocator.heap_top(), aligned_size);
    EXPECT_EQ(allocator.heap_tail(), 0u);
}

TEST_F(TaskAllocatorTest, HeapAvailableReportsCapacityForParkedEmptyRing) {
    constexpr uint64_t allocation_size = 1024;
    auto r1 = allocator.alloc(allocation_size);
    ASSERT_FALSE(r1.failed());

    consume_up_to(descriptors, last_alive, heap_buf, WINDOW_SIZE, 1, allocation_size);
    auto zero_size_probe = allocator.alloc(0);
    ASSERT_FALSE(zero_size_probe.failed());

    ASSERT_EQ(allocator.heap_top(), allocation_size);
    ASSERT_EQ(allocator.heap_tail(), allocation_size);
    EXPECT_EQ(allocator.heap_available(), HEAP_SIZE);
}

TEST_F(TaskAllocatorTest, HeapRebaseKeepsNewAllocationLiveWhenOlderZeroSizeTaskRetires) {
    constexpr uint64_t allocation_size = 3000;
    auto r1 = allocator.alloc(allocation_size);
    ASSERT_FALSE(r1.failed());
    const uint64_t aligned_size = allocator.heap_top();

    consume_up_to(descriptors, last_alive, heap_buf, WINDOW_SIZE, 1, aligned_size);
    auto old_zero_size = allocator.alloc(0);
    ASSERT_FALSE(old_zero_size.failed());

    auto rebased = allocator.alloc(allocation_size);
    ASSERT_FALSE(rebased.failed());
    descriptors[rebased.slot].packed_buffer_end = rebased.packed_end;
    ASSERT_EQ(allocator.heap_tail(), 0u);
    ASSERT_EQ(allocator.heap_used_bytes(), aligned_size);

    consume_up_to(descriptors, last_alive, heap_buf, WINDOW_SIZE, 2, aligned_size);
    auto live_probe = allocator.alloc(0);
    ASSERT_FALSE(live_probe.failed());
    EXPECT_EQ(allocator.heap_tail(), 0u);
    EXPECT_EQ(allocator.heap_used_bytes(), aligned_size);

    consume_up_to(descriptors, last_alive, heap_buf, WINDOW_SIZE, 3, aligned_size);
    auto retired_probe = allocator.alloc(0);
    ASSERT_FALSE(retired_probe.failed());
    EXPECT_EQ(allocator.heap_tail(), aligned_size);
    EXPECT_EQ(allocator.heap_used_bytes(), 0u);
}

// Linear-gap guard `tail - top > alloc_size` uses strict > for the same reason.
TEST_F(TaskAllocatorTest, HeapLinearGapGuardRejectsExactFit) {
    // Fill most of heap, leaving just 64 at end so next alloc wraps.
    auto r1 = allocator.alloc(HEAP_SIZE - 64);
    ASSERT_FALSE(r1.failed());
    consume_up_to(descriptors, last_alive, heap_buf, WINDOW_SIZE, 1, HEAP_SIZE - 64);

    // Allocate 128 bytes: space_at_end = 64, not enough -> wrap.
    // tail = HEAP_SIZE-64, which is > 128 -> wraps to beginning.
    auto r2 = allocator.alloc(128);
    ASSERT_FALSE(r2.failed());
    EXPECT_EQ(allocator.heap_top(), 128u);

    // Now top=128, tail=HEAP_SIZE-64 (top < tail)
    // gap = (HEAP_SIZE-64) - 128 = HEAP_SIZE-192
    // Allocate exactly gap bytes: gap > alloc_size -> FALSE
    uint64_t gap = (HEAP_SIZE - 64) - 128;
    auto r3 = allocator.alloc(gap);
    EXPECT_TRUE(r3.failed()) << "linear-gap guard must reject exact fit (full/empty ambiguity)";
}

TEST_F(TaskAllocatorTest, HeapTopLessThanTailInsufficientSpace) {
    auto r1 = allocator.alloc(HEAP_SIZE - 64);
    ASSERT_FALSE(r1.failed());
    consume_up_to(descriptors, last_alive, heap_buf, WINDOW_SIZE, 1, HEAP_SIZE - 64);

    auto r2 = allocator.alloc(128);
    ASSERT_FALSE(r2.failed());

    // gap = (HEAP_SIZE-64) - 128. Try to allocate more than gap.
    auto r3 = allocator.alloc(HEAP_SIZE);
    EXPECT_TRUE(r3.failed());
    EXPECT_NE(error_code.load(), 0);
}

// heap_available reports max(at_end, at_begin), not the sum -- a single
// allocation cannot split across the wrap boundary.
TEST_F(TaskAllocatorTest, AvailableReportsMaxNotSum) {
    auto r1 = allocator.alloc(3008);
    ASSERT_FALSE(r1.failed());
    uint64_t actual_top = allocator.heap_top();

    consume_up_to(descriptors, last_alive, heap_buf, WINDOW_SIZE, 1, 1024);

    auto r_probe = allocator.alloc(0);
    ASSERT_FALSE(r_probe.failed());

    uint64_t avail = allocator.heap_available();
    uint64_t at_end = HEAP_SIZE - actual_top;
    uint64_t at_begin = 1024;
    EXPECT_EQ(avail, std::max(at_end, at_begin));
    EXPECT_LT(avail, at_end + at_begin);
}

// Zero-size allocs return the same address and don't advance the top.
TEST_F(TaskAllocatorTest, ZeroSizeAllocationAliased) {
    auto r1 = allocator.alloc(0);
    auto r2 = allocator.alloc(0);
    ASSERT_FALSE(r1.failed());
    ASSERT_FALSE(r2.failed());

    EXPECT_EQ(r1.packed_base, r2.packed_base) << "Zero-size allocs return same address";
    EXPECT_EQ(r1.packed_base, r1.packed_end) << "packed_end == packed_base for zero-size";
    EXPECT_EQ(allocator.heap_top(), 0u) << "top doesn't advance for zero-size allocs";
}

// Wrap path: wasted space between old top and heap_size is not reclaimed.
TEST_F(TaskAllocatorTest, WrapPathWastedSpace) {
    auto r1 = allocator.alloc(4000);
    ASSERT_FALSE(r1.failed());
    uint64_t top_after = allocator.heap_top();
    EXPECT_GE(top_after, 4000u);
    EXPECT_LT(top_after, HEAP_SIZE);

    consume_up_to(descriptors, last_alive, heap_buf, WINDOW_SIZE, 1, top_after);

    auto r2 = allocator.alloc(128);
    ASSERT_FALSE(r2.failed());
    EXPECT_EQ(r2.packed_base, static_cast<void *>(heap_buf)) << "Allocation wrapped to beginning";

    uint64_t avail = allocator.heap_available();
    EXPECT_LT(avail, HEAP_SIZE) << "Wasted space at end reduces available capacity";
}

TEST_F(TaskAllocatorTest, AllocExactlyHeapSize) {
    auto r1 = allocator.alloc(HEAP_SIZE);
    ASSERT_FALSE(r1.failed());
    EXPECT_EQ(r1.packed_base, static_cast<void *>(heap_buf));
    EXPECT_EQ(allocator.heap_top(), HEAP_SIZE);

    auto r2 = allocator.alloc(64);
    EXPECT_TRUE(r2.failed()) << "No space after full allocation";
    EXPECT_EQ(error_code.load(), SIMPLER_ERROR_HEAP_RING_DEADLOCK);
}

TEST_F(TaskAllocatorTest, AllocLargerThanHeap) {
    auto r = allocator.alloc(HEAP_SIZE * 2);
    EXPECT_TRUE(r.failed()) << "Cannot allocate more than heap size";
    EXPECT_EQ(error_code.load(), SIMPLER_ERROR_HEAP_RING_DEADLOCK);
}

TEST_F(TaskAllocatorTest, AllocAboveInt32MaxDoesNotWrapToZeroSize) {
    const uint64_t big = 1ull << 31;
    auto r = allocator.alloc(big);
    EXPECT_TRUE(r.failed()) << "A request above INT32_MAX must fail by capacity, not wrap to a zero-size allocation";
    EXPECT_EQ(error_code.load(), SIMPLER_ERROR_HEAP_RING_DEADLOCK);
    EXPECT_EQ(allocator.heap_top(), 0ull);
}

TEST_F(TaskAllocatorTest, TaskWindowSaturates) {
    for (int i = 0; i < WINDOW_SIZE - 1; i++) {
        auto r = allocator.alloc(0);
        ASSERT_FALSE(r.failed()) << "Alloc failed at i=" << i;
        EXPECT_EQ(r.task_id, i);
    }
    EXPECT_EQ(allocator.active_count(), WINDOW_SIZE - 1);

    auto overflow = allocator.alloc(0);
    EXPECT_TRUE(overflow.failed());
    EXPECT_EQ(error_code.load(), SIMPLER_ERROR_FLOW_CONTROL_DEADLOCK);
}

// Task IDs grow monotonically as int32_t. Near INT32_MAX, the same
// signed-overflow concern applies but is cosmetic since we use
// task_id & window_mask for indexing.
TEST_F(TaskAllocatorTest, TaskIdNearInt32Max) {
    current_index.store(INT32_MAX - 2);
    last_alive.store(INT32_MAX - 2);
    allocator.init(
        descriptors.data(), WINDOW_SIZE, &current_index, &last_alive, heap_buf, HEAP_SIZE, &error_code, slots,
        /*initial_local_task_id=*/INT32_MAX - 2
    );

    auto r1 = allocator.alloc(0);
    ASSERT_FALSE(r1.failed());
    EXPECT_EQ(r1.task_id, INT32_MAX - 2);
    EXPECT_EQ(r1.slot, (INT32_MAX - 2) & (WINDOW_SIZE - 1));

    auto r2 = allocator.alloc(0);
    ASSERT_FALSE(r2.failed());
    EXPECT_EQ(r2.task_id, INT32_MAX - 1);

    auto r3 = allocator.alloc(0);
    ASSERT_FALSE(r3.failed());
    EXPECT_EQ(r3.task_id, INT32_MAX);
    EXPECT_GE(r3.slot, 0);
    EXPECT_LT(r3.slot, WINDOW_SIZE);
}
