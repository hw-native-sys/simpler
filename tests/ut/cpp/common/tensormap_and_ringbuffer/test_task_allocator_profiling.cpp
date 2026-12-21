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

#include <gtest/gtest.h>

#include <atomic>
#include <functional>
#include <utility>

#include "spin_hint.h"

// This target compiles the allocator in isolation. A spin gives the simulated
// scheduler a turn, so the old owner releases only after a busy lock read.
static std::function<void()> on_spin;
#undef SPIN_WAIT_HINT
#define SPIN_WAIT_HINT() on_spin()
#include "ring_buffer.h"
#undef SPIN_WAIT_HINT

uint64_t g_orch_alloc_atomic_count = 0;
uint64_t g_orch_alloc_wait_cycle = 0;
static uint64_t ticks;
static std::atomic<int32_t> *blocked_tail;
static constexpr int32_t kWindow = 4;
static constexpr uint64_t kCapacityTicks = 13;
static constexpr uint64_t kLockTicks = 37;

uint64_t get_sys_cnt_aicpu() {
    // Publish capacity at the start of the allocator's first wait.
    if (blocked_tail) {
        blocked_tail->store(kWindow, std::memory_order_release);
        blocked_tail = nullptr;
    }
    return ticks;
}

extern "C" bool is_scope_stats_enabled() { return false; }
extern "C" void scope_stats_note_heap_wrap(int) {}

TEST(TaskAllocatorProfiling, SeparatesCapacityAndSlotHandoff) {
    for (const auto &[capacity_wait, lock_wait] : {std::pair{false, false}, {false, true}, {true, true}}) {
        SCOPED_TRACE(::testing::Message() << "capacity=" << capacity_wait << " lock=" << lock_wait);
        alignas(64) char heap[64]{};
        TaskDescriptor tasks[kWindow]{};
        ChipTaskSlotState slots[kWindow]{};
        tasks[0].packed_buffer_end = tasks[kWindow - 1].packed_buffer_end = heap;
        auto &slot = slots[0];
        slot.fanout_lock.store(0);
        slot.lock_fanout();
        constexpr uint32_t kReleased = FANOUT_SCOPE_BIT | 2U;
        slot.fanout_count = kReleased;
        slot.fanout_refcount.store(kReleased);
        slot.mark_completed();
        ASSERT_TRUE(slot.try_consume_locked());
        if (!lock_wait) slot.unlock_fanout();

        std::atomic<int32_t> head{kWindow};
        std::atomic<int32_t> tail{capacity_wait ? 1 : kWindow};
        TaskAllocator allocator;
        allocator.init(tasks, kWindow, &head, &tail, heap, sizeof(heap), nullptr, slots, kWindow);
        blocked_tail = capacity_wait ? &tail : nullptr;
        ticks = g_orch_alloc_atomic_count = g_orch_alloc_wait_cycle = 0;
        bool capacity_released = false;
        bool lock_released = false;
        on_spin = [&] {
            EXPECT_EQ(head.load(), kWindow);
            EXPECT_EQ(slot.task_state.load(), CHIP_TASK_CONSUMED);
            EXPECT_EQ(slot.fanout_lock.load(), 1);
            EXPECT_EQ(slot.fanout_count, kReleased);
            EXPECT_EQ(slot.fanout_refcount.load(), kReleased);
            if (capacity_wait && !capacity_released) {
                EXPECT_EQ(tail.load(), kWindow);
                capacity_released = true;
                ticks += kCapacityTicks;
                return;
            }
            EXPECT_FALSE(lock_released);
            lock_released = true;
            ticks += kLockTicks;
            slot.unlock_fanout();
        };
        const auto result = allocator.alloc(0);
        on_spin = {};
        blocked_tail = nullptr;
        ASSERT_FALSE(result.failed());
        EXPECT_EQ(capacity_released, capacity_wait);
        EXPECT_EQ(lock_released, lock_wait);
        EXPECT_EQ(head.load(), kWindow + 1);
        EXPECT_EQ(slot.task_state.load(), CHIP_TASK_PENDING);
        EXPECT_EQ(slot.fanout_lock.load(), 0);
        EXPECT_EQ(slot.fanout_count, FANOUT_SCOPE_BIT);
        EXPECT_EQ(slot.fanout_refcount.load(), 0U);
        EXPECT_EQ(g_orch_alloc_wait_cycle, (capacity_wait ? kCapacityTicks : 0) + (lock_wait ? kLockTicks : 0));
        // Watermark reads, the busy read if any, successful CAS and unlock.
        // A weak CAS may also retry.
        EXPECT_GE(g_orch_alloc_atomic_count, 3U + capacity_wait + lock_wait);
    }
}
