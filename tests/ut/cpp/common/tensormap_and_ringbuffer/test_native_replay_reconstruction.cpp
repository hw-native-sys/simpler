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
#include <vector>

#include "runtime_core.h"
#include "shared_memory.h"

namespace {

class NativeReplayReconstruction : public ::testing::Test {
protected:
    DeviceArena arena;
    DeviceArena shared;
    std::vector<uint8_t> user_heap;
    RuntimeInstanceArgs args{};

    void SetUp() override {
        uint64_t windows[CHIP_MAX_RING_DEPTH];
        uint64_t heaps[CHIP_MAX_RING_DEPTH];
        int32_t dependencies[CHIP_MAX_RING_DEPTH];
        for (int ring = 0; ring < CHIP_MAX_RING_DEPTH; ++ring) {
            windows[ring] = 8;
            heaps[ring] = 4096;
            dependencies[ring] = 4;
        }
        args.layout = runtime_reserve_layout(arena, windows, heaps, dependencies);
        ASSERT_NE(arena.commit(), nullptr);
        std::memset(arena.base(), 0xa5, arena.total_size());
        shared.reserve(SharedMemoryHandle::calculate_size_per_ring(windows), CHIP_ALIGN_SIZE);
        ASSERT_NE(shared.commit(), nullptr);
        std::memset(shared.base(), 0xa5, shared.total_size());
        user_heap.assign(CHIP_MAX_RING_DEPTH * 4096, 0x5a);
        args.arena = reinterpret_cast<uint64_t>(arena.base());
        args.sm = reinterpret_cast<uint64_t>(shared.base());
        args.heap = reinterpret_cast<uint64_t>(user_heap.data());
    }
};

TEST_F(NativeReplayReconstruction, InvalidInstanceBindingsAreRejectedBeforeWritingStorage) {
    auto invalid = args;
    invalid.arena = 0;
    EXPECT_NE(runtime_create_instance(invalid), 0);
    invalid.arena = args.arena + 1;
    EXPECT_NE(runtime_create_instance(invalid), 0);
    invalid = args;
    invalid.sm = 0;
    EXPECT_NE(runtime_create_instance(invalid), 0);
    invalid.sm = args.sm + 1;
    EXPECT_NE(runtime_create_instance(invalid), 0);
    invalid = args;
    invalid.heap = 0;
    EXPECT_NE(runtime_create_instance(invalid), 0);

    invalid = args;
    auto &offsets = invalid.layout.offsets;
    offsets.off_runtime = 0;
    EXPECT_NE(runtime_create_instance(invalid), 0);
    offsets.off_runtime = args.layout.offsets.off_runtime + 1;
    EXPECT_NE(runtime_create_instance(invalid), 0);
    offsets.off_runtime = args.layout.offsets.off_runtime;
    offsets.arena_size = offsets.off_runtime - 1;
    EXPECT_NE(runtime_create_instance(invalid), 0);
    offsets.arena_size = offsets.off_runtime + sizeof(RuntimeContext) - 1;
    EXPECT_NE(runtime_create_instance(invalid), 0);

    for (auto *region : {&arena, &shared}) {
        auto *base = static_cast<const uint8_t *>(region->base());
        EXPECT_TRUE(std::all_of(base, base + region->total_size(), [](uint8_t value) {
            return value == 0xa5;
        }));
    }
    EXPECT_TRUE(std::all_of(user_heap.begin(), user_heap.end(), [](uint8_t value) {
        return value == 0x5a;
    }));
}

TEST_F(NativeReplayReconstruction, ResetDropsUnconsumedSpeculationBeforeTaskIdsRepeat) {
    ASSERT_EQ(runtime_create_instance(args), 0);
    auto *rt = static_cast<RuntimeContext *>(arena.region_ptr(args.layout.offsets.off_runtime));
    auto &sched = rt->scheduler;
    const auto shape = static_cast<int32_t>(ResourceShape::AIC);
    for (bool sync : {false, true}) {
        ASSERT_TRUE(runtime_reset_for_reuse(rt, shared.base()));
        TaskDescriptor task{};
        task.task_id = TaskId::make(0, 1);
        TaskPayload payload{};
        ChipTaskSlotState consumer{};
        consumer.task = &task;
        consumer.payload = &payload;
        consumer.logical_block_num = 1;
        consumer.active_mask = LaneMask::aic();
        if (sync) consumer.task_attrs.set_sync_start();
        auto &early = sync ? sched.early_sync_start_queue : sched.early_dispatch_queues[shape];
        auto &ready = sync ? sched.ready_sync_queues[shape] : sched.ready_queues[shape];

        // Producer completion wins the race with speculative dispatch. Completing
        // the ordinary ready path leaves the original candidate in the early queue.
        sched.try_enqueue_early_dispatch_candidate(consumer);
        ASSERT_TRUE(sched.route_ready_once(consumer));
        ASSERT_EQ(ready.pop(), &consumer);
        ASSERT_EQ(early.size(), 1u);
        ASSERT_TRUE(runtime_reset_for_reuse(rt, shared.base()));
        ASSERT_EQ(early.pop(), nullptr);
        for (uint64_t i = 0; i < early.capacity; ++i) {
            ASSERT_TRUE(early.push(&consumer));
            ASSERT_EQ(early.pop(), &consumer);
        }
    }
}

TEST_F(NativeReplayReconstruction, ReplaysResetExecutionStateAfterSuccessfulAndAbortedRuns) {
    const auto &layout = args.layout;
    void *const shared_base = shared.base();
    ASSERT_EQ(runtime_create_instance(args), 0);
    auto *runtime = static_cast<RuntimeContext *>(arena.region_ptr(layout.offsets.off_runtime));
    ASSERT_EQ(runtime->sm_handle, arena.region_ptr(layout.offsets.off_sm_handle));
    ASSERT_EQ(runtime->sm_handle->header, shared_base);
    auto &scheduler = runtime->scheduler;
    std::vector<ChipReadyQueue *> queues{&scheduler.dummy_ready_queue, &scheduler.early_sync_start_queue};
    for (int i = 0; i < NUM_RESOURCE_SHAPES; ++i) {
        queues.push_back(&scheduler.ready_queues[i]);
        queues.push_back(&scheduler.ready_sync_queues[i]);
        queues.push_back(&scheduler.early_dispatch_queues[i]);
    }
    ChipTaskSlotState abandoned{}, next{};
    abandoned.active_mask = next.active_mask = LaneMask::all();
    for (int round = 0; round < 4; ++round) {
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
        const uint64_t ticket = round == 0 ? 0 : 17;
        ASSERT_TRUE(runtime_reset_for_reuse(runtime, shared_base));
        EXPECT_EQ(runtime->aicore_mailbox->head.load(), ticket);
        EXPECT_EQ(runtime->aicore_mailbox->tail.load(), ticket);
        for (auto *queue : queues) {
            ASSERT_EQ(queue->size(), 0u);
            ASSERT_EQ(queue->pop(), nullptr);
            ASSERT_TRUE(queue->push(&next));
            EXPECT_EQ(queue->pop(), &next);
        }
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
        if (round == 1) {
            for (auto *queue : queues) {
                ASSERT_TRUE(queue->push(&abandoned));
                ASSERT_EQ(queue->size(), 1u);
            }
            EXPECT_EQ(runtime->sm_handle->header->orch_error_code.load(), 9);
            EXPECT_EQ(runtime->sm_handle->header->sched_error_code.load(), 100);
            EXPECT_EQ(runtime->aicore_mailbox->head.load(), 17u);
            EXPECT_EQ(runtime->aicore_mailbox->tail.load(), 12u);
        }
    }
}

}  // namespace
