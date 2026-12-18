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

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

#include "runtime_core.h"
#include "shared_memory.h"

TEST(NativeReplayReconstruction, ResidentAndRebuiltInstancesResetOnlyExecutionState) {
    uint64_t windows[CHIP_MAX_RING_DEPTH];
    uint64_t heaps[CHIP_MAX_RING_DEPTH];
    int32_t dependencies[CHIP_MAX_RING_DEPTH];
    for (int ring = 0; ring < CHIP_MAX_RING_DEPTH; ++ring) {
        windows[ring] = 8;
        heaps[ring] = 4096;
        dependencies[ring] = 4;
    }
    DeviceArena arena;
    const auto layout = runtime_reserve_layout(arena, windows, heaps, dependencies);
    ASSERT_NE(arena.commit(), nullptr);
    std::memset(arena.base(), 0xa5, arena.total_size());
    DeviceArena shared;
    const auto shared_bytes = SharedMemoryHandle::calculate_size_per_ring(windows);
    const auto offset = shared.reserve(shared_bytes, CHIP_ALIGN_SIZE);
    ASSERT_NE(shared.commit(), nullptr);
    void *const shared_base = shared.region_ptr(offset);
    std::vector<uint8_t> user_heap(CHIP_MAX_RING_DEPTH * 4096, 0x5a);
    auto *bootstrap = ::new (runtime_arena_bootstrap(arena.base(), layout.offsets.off_runtime))
        RuntimeArenaBootstrap{layout, reinterpret_cast<uint64_t>(user_heap.data()), 0};
    RuntimeContext *runtime = nullptr;
    for (int round = 0; round < 4; ++round) {
        const bool reuse = bootstrap->begin();
        ASSERT_EQ(reuse, round == 1 || round == 3);
        if (!reuse) {
            runtime = runtime_rebuild_prebuilt_arena(arena, *bootstrap, shared_base);
            ASSERT_NE(runtime, nullptr);
        }
        ASSERT_EQ(runtime, arena.region_ptr(layout.offsets.off_runtime));
        ASSERT_EQ(runtime->sm_handle, arena.region_ptr(layout.offsets.off_sm_handle));
        ASSERT_EQ(runtime->aicore_mailbox, arena.region_ptr(layout.offsets.off_mailbox));
        ASSERT_EQ(runtime->orchestrator.scheduler, &runtime->scheduler);
        ASSERT_EQ(
            runtime->orchestrator.tensor_map.buckets, arena.region_ptr(layout.offsets.orch.tensor_map.off_buckets)
        );
        ASSERT_EQ(
            runtime->scheduler.ready_queues[0].slots, arena.region_ptr(layout.offsets.sched.off_ready_queue_slots[0])
        );
        if (round == 1) {
            // Reject a different backing before modifying any execution state.
            EXPECT_FALSE(runtime_reset_for_reuse(runtime, arena.base()));
            runtime->gm_heap = arena.base();
            EXPECT_FALSE(runtime_reset_for_reuse(runtime, shared_base));
            runtime->gm_heap = user_heap.data();
            EXPECT_EQ(runtime->sm_handle->header->orch_error_code.load(), 9);
            EXPECT_EQ(runtime->total_cycles, 99u);
        }
        const uint64_t ticket = reuse ? 17 : 0;
        ASSERT_TRUE(runtime_reset_for_reuse(runtime, shared_base));
        EXPECT_EQ(runtime->aicore_mailbox->head.load(), ticket);
        EXPECT_EQ(runtime->aicore_mailbox->tail.load(), ticket);
        EXPECT_EQ(runtime->pending_scope_mode, ScopeMode::AUTO);
        EXPECT_EQ(runtime->total_cycles, 0u);
        EXPECT_EQ(runtime->sm_handle->header->orch_error_code.load(), 0);
        EXPECT_EQ(runtime->sm_handle->header->sched_error_code.load(), 0);
        for (int ring = 0; ring < CHIP_MAX_RING_DEPTH; ++ring) {
            EXPECT_EQ(runtime->scheduler.ring_sched_states[ring].last_task_alive, 0);
            EXPECT_EQ(runtime->scheduler.ring_sched_states[ring].advance_lock.load(), 0);
            EXPECT_EQ(runtime->orchestrator.rings[ring].task_allocator.window_size(), 8);
        }
        EXPECT_TRUE(std::all_of(user_heap.begin(), user_heap.end(), [](uint8_t value) {
            return value == 0x5a;
        }));

        runtime->pending_scope_mode = ScopeMode::MANUAL;
        runtime->total_cycles = 99;
        runtime->aicore_mailbox->head.store(17);
        runtime->aicore_mailbox->tail.store(12);
        runtime->sm_handle->header->orch_error_code.store(9);
        runtime->sm_handle->header->sched_error_code.store(100);
        for (int ring = 0; ring < CHIP_MAX_RING_DEPTH; ++ring) {
            runtime->scheduler.ring_sched_states[ring].last_task_alive = 7;
            runtime->scheduler.ring_sched_states[ring].advance_lock.store(1);
        }
        // An interrupted invocation leaves ready clear. The next entry
        // reconstructs the same allocation from the original bootstrap.
        if (round != 1) bootstrap->complete(true);
    }
}
