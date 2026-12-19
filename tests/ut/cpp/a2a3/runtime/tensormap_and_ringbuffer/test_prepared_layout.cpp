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
#include <limits>
#include <vector>
#include "runtime_core.h"

namespace {
ArenaSizingKey sizing_key() {
    ArenaSizingKey key{};
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; ++r) {
        key.task_window_sizes[r] = 64ULL << r;
        key.heap_sizes[r] = 4096ULL * (r + 1);
        key.dep_pool_capacities[r] = 128 << r;
    }
    return key;
}

TEST(PreparedLayout, InvalidInstanceHasDedicatedCreationStatus) {
    EXPECT_EQ(runtime_create_instance(RuntimeInstanceArgs{}), -300204);
}

TEST(PreparedLayout, MatchesExistingLayoutForUnequalRings) {
    auto key = sizing_key();
    PreparedRunLayout plan{};
    ASSERT_TRUE(build_prepared_run_layout(key, plan));
    uint64_t heap_total = 0;
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; ++r) {
        const auto expected = sm_layout::ring_segment_offsets(key.task_window_sizes, r);
        EXPECT_EQ(plan.rings[r].descriptors, expected.descriptors);
        EXPECT_EQ(plan.rings[r].payloads, expected.payloads);
        EXPECT_EQ(plan.rings[r].slot_states, expected.slot_states);
        heap_total += key.heap_sizes[r];
    }
    EXPECT_EQ(plan.sm_bytes, SharedMemoryHandle::calculate_size_per_ring(key.task_window_sizes));
    EXPECT_EQ(plan.heap_bytes, heap_total);
    EXPECT_EQ(sizeof(plan), 112U);
}

TEST(PreparedLayout, RejectsOverflowWithoutPublishingPartialPlan) {
    auto key = sizing_key();
    PreparedRunLayout plan{};
    ASSERT_TRUE(build_prepared_run_layout(key, plan));
    const auto saved = plan;
    key.heap_sizes[0] = std::numeric_limits<uint64_t>::max();
    ASSERT_FALSE(build_prepared_run_layout(key, plan));
    EXPECT_EQ(std::memcmp(&plan, &saved, sizeof(plan)), 0);
    key = sizing_key();
    key.task_window_sizes[2] = static_cast<uint64_t>(INT32_MAX) + 1;
    ASSERT_FALSE(build_prepared_run_layout(key, plan));
    EXPECT_EQ(std::memcmp(&plan, &saved, sizeof(plan)), 0);
}

class PreparedRuntime : public ::testing::Test {
protected:
    ArenaSizingKey key = sizing_key();
    RuntimeArenaLayout layout{};
    DeviceArena sm_arena;
    DeviceArena arena;
    std::vector<char> heap;
    void *sm = nullptr;
    RuntimeContext *rt = nullptr;

    void SetUp() override {
        layout = runtime_reserve_layout(arena, key.task_window_sizes, key.heap_sizes, key.dep_pool_capacities);
        ASSERT_TRUE(build_prepared_run_layout(layout.sizing, layout.prepared));
        const auto off = sm_arena.reserve(layout.prepared.sm_bytes, CHIP_ALIGN_SIZE);
        ASSERT_NE(sm_arena.commit(), nullptr);
        sm = sm_arena.region_ptr(off);
        heap.resize(layout.prepared.heap_bytes);
        ASSERT_NE(arena.commit(), nullptr);
        rt = runtime_init_instance(arena, layout, MODE_SIMULATE, sm, heap.data());
        ASSERT_NE(rt, nullptr);
        ASSERT_TRUE(rt->sm_handle->init_per_ring(sm, layout.prepared.sm_bytes, key.task_window_sizes, key.heap_sizes));
    }

    void check_header() {
        auto *header = rt->sm_handle->header;
        for (int r = 0; r < CHIP_MAX_RING_DEPTH; ++r) {
            const auto off = sm_layout::ring_segment_offsets(key.task_window_sizes, r);
            const auto &ring = header->rings[r];
            EXPECT_EQ(
                ring.task_descriptors, reinterpret_cast<TaskDescriptor *>(static_cast<char *>(sm) + off.descriptors)
            );
            EXPECT_EQ(ring.task_payloads, reinterpret_cast<TaskPayload *>(static_cast<char *>(sm) + off.payloads));
            EXPECT_EQ(
                ring.slot_states, reinterpret_cast<ChipTaskSlotState *>(static_cast<char *>(sm) + off.slot_states)
            );
            EXPECT_EQ(ring.task_window_size, key.task_window_sizes[r]);
            EXPECT_EQ(ring.task_window_mask, key.task_window_sizes[r] - 1);
            EXPECT_EQ(ring.heap_size, key.heap_sizes[r]);
            EXPECT_EQ(ring.task_descriptors_offset, off.descriptors);
            EXPECT_EQ(ring.fc.current_task_index.load(), 0);
            EXPECT_EQ(ring.fc.last_task_alive.load(), 0);
        }
        EXPECT_EQ(header->total_size, layout.prepared.sm_bytes);
        EXPECT_EQ(header->orchestrator_done.load(), 0);
        EXPECT_EQ(header->orch_error_code.load(), SIMPLER_ERROR_NONE);
        EXPECT_EQ(header->sched_error_bitmap.load(), 0U);
        EXPECT_EQ(header->sched_error_code.load(), SIMPLER_ERROR_NONE);
        EXPECT_EQ(header->sched_error_thread.load(), -1);
        EXPECT_EQ(header->sched_stall_detail.load(), SIMPLER_STALL_DETAIL_NONE);
        EXPECT_EQ(header->sched_stall_completed.load(), 0);
        EXPECT_EQ(header->sched_stall_total.load(), 0);
        EXPECT_EQ(header->sched_stall_cnt_running.load(), 0);
        EXPECT_EQ(header->sched_stall_cnt_ready.load(), 0);
        EXPECT_EQ(header->sched_stall_cnt_waiting.load(), 0);
        EXPECT_EQ(header->sched_stall_cnt_async_wait.load(), 0);
        EXPECT_EQ(header->sched_stall_orch_done.load(), 0);
        EXPECT_EQ(header->sched_stall_task_id.load(), TaskId::invalid());
        EXPECT_EQ(header->sched_stall_core.load(), -1);
    }

    void check_restart(uint32_t epoch) {
        auto &orch = rt->orchestrator;
        orch.fatal = true;
        orch.inline_completed_tasks = 42;
        orch.submit_seq = 19;
        orch.fanin_seen_current_epoch = epoch;
        orch.tensor_map.current_epoch = epoch;
        orch.tensor_map.next_entry_idx = 5;
        orch.tensor_map.free_num = 3;
        orch.scope_tasks_size = 9;
        orch.scope_stack_top = 2;
        orch.total_cluster_count = 24;
        orch.total_aiv_count = 48;
        rt->gm_heap_size = 1;
        rt->gm_heap_owned = true;
        rt->total_cycles = 999;
        for (int r = 0; r < CHIP_MAX_RING_DEPTH; ++r) {
            std::fill_n(orch.fanin_seen_epoch[r], key.task_window_sizes[r], 17U);
            std::fill_n(orch.tensor_map.task_entry_head_epochs[r], key.task_window_sizes[r], 17U);
            orch.tensor_map.last_task_alives[r] = 8;
            orch.tensor_map.last_cleanup[r] = 7;
        }
        std::fill_n(orch.tensor_map.bucket_epochs, orch.tensor_map.num_buckets, 17U);
        ASSERT_TRUE(runtime_reset_for_reuse(rt, sm));
        EXPECT_FALSE(orch.fatal);
        EXPECT_EQ(orch.inline_completed_tasks, 0);
        EXPECT_EQ(orch.submit_seq, 0U);
        const uint32_t next = epoch == UINT32_MAX ? 1 : epoch + 1;
        EXPECT_EQ(orch.fanin_seen_current_epoch, next);
        EXPECT_EQ(orch.tensor_map.current_epoch, next);
        EXPECT_EQ(orch.tensor_map.next_entry_idx, 0);
        EXPECT_EQ(orch.tensor_map.free_num, 0);
        EXPECT_EQ(orch.scope_tasks_size, 0);
        EXPECT_EQ(orch.scope_stack_top, -1);
        EXPECT_EQ(orch.total_cluster_count, 0);
        EXPECT_EQ(orch.total_aiv_count, 0);
        EXPECT_EQ(rt->gm_heap_size, layout.prepared.heap_bytes);
        EXPECT_EQ(orch.gm_heap_size, layout.prepared.heap_bytes);
        EXPECT_FALSE(rt->gm_heap_owned);
        EXPECT_EQ(rt->total_cycles, 0U);
        EXPECT_EQ(rt->pending_scope_mode, ScopeMode::AUTO);
        for (int r = 0; r < CHIP_MAX_RING_DEPTH; ++r) {
            EXPECT_EQ(orch.rings[r].task_allocator.task_head(), 0);
            EXPECT_EQ(orch.rings[r].task_allocator.window_size(), key.task_window_sizes[r]);
            EXPECT_EQ(orch.rings[r].task_allocator.heap_capacity(), key.heap_sizes[r]);
            EXPECT_EQ(orch.tensor_map.last_task_alives[r], 0);
            EXPECT_EQ(orch.tensor_map.last_cleanup[r], 0);
            for (size_t i = 0; i < key.task_window_sizes[r]; ++i) {
                EXPECT_EQ(orch.fanin_seen_epoch[r][i], epoch == UINT32_MAX ? 0U : 17U);
                EXPECT_EQ(orch.tensor_map.task_entry_head_epochs[r][i], epoch == UINT32_MAX ? 0U : 17U);
            }
        }
    }
};

TEST_F(PreparedRuntime, RestoresHeaderFromPreviousRun) {
    for (bool prepared : {false, true}) {
        SCOPED_TRACE(prepared ? "prepared" : "generic");
        check_header();
        auto *h = rt->sm_handle->header;
        h->orch_error_code.store(123);
        h->sched_error_code.store(456);
        h->sched_stall_completed.store(89);
        h->sched_stall_cnt_async_wait.store(7);
        h->orchestrator_done.store(1);
        for (auto &ring : h->rings) {
            ring.fc.current_task_index.store(67);
            ring.fc.last_task_alive.store(41);
        }
        const bool ok =
            prepared ?
                rt->sm_handle->init_prepared(
                    sm, layout.prepared.sm_bytes, key.task_window_sizes, key.heap_sizes, layout.prepared
                ) :
                rt->sm_handle->init_per_ring(sm, layout.prepared.sm_bytes, key.task_window_sizes, key.heap_sizes);
        ASSERT_TRUE(ok);
        check_header();
    }
}

TEST_F(PreparedRuntime, FailedResetLeavesNoActiveHeaderUntilSuccessfulRetry) {
    rt->sm_handle->header->orch_error_code.store(100401);
    RuntimeContext *active = rt;
    EXPECT_EQ(runtime_reset_instance(nullptr, layout.offsets.off_runtime, sm, active), -300205);
    EXPECT_EQ(active, nullptr);
    EXPECT_EQ(runtime_reset_instance(arena.base(), layout.offsets.off_runtime, nullptr, active), -300205);
    EXPECT_EQ(active, nullptr);
    EXPECT_EQ(rt->sm_handle->header->orch_error_code.load(), 100401);
    ASSERT_EQ(runtime_reset_instance(arena.base(), layout.offsets.off_runtime, sm, active), 0);
    ASSERT_EQ(active, rt);
    EXPECT_EQ(active->orchestrator.sm_header->orch_error_code.load(), 0);
}

TEST_F(PreparedRuntime, RejectsInvalidCapacityBeforeWritingHeader) {
    rt->sm_handle->header->orch_error_code.store(123);
    EXPECT_FALSE(rt->sm_handle->init_prepared(
        sm, layout.prepared.sm_bytes - 1, key.task_window_sizes, key.heap_sizes, layout.prepared
    ));
    EXPECT_EQ(rt->sm_handle->header->orch_error_code.load(), 123);
    EXPECT_FALSE(rt->sm_handle->init_prepared(
        nullptr, layout.prepared.sm_bytes, key.task_window_sizes, key.heap_sizes, layout.prepared
    ));
    EXPECT_FALSE(runtime_reset_for_reuse(nullptr, sm));
}

TEST_F(PreparedRuntime, InstanceRestartNormalEpoch) { check_restart(5); }

TEST_F(PreparedRuntime, InstanceRestartWrappedEpoch) { check_restart(UINT32_MAX); }

TEST_F(PreparedRuntime, ResidentInstanceRestartsAllocatorAtSameAddresses) {
    for (int invocation = 0; invocation < 3; ++invocation) {
        ASSERT_EQ(rt->orchestrator.tensor_map.buckets, arena.region_ptr(layout.offsets.orch.tensor_map.off_buckets));
        ASSERT_TRUE(runtime_reset_for_reuse(rt, sm));
        uint64_t heap_offset = 0;
        for (int ring = 0; ring < CHIP_MAX_RING_DEPTH; ++ring) {
            auto &allocator = rt->orchestrator.rings[ring].task_allocator;
            const auto first = allocator.alloc(CHIP_ALIGN_SIZE);
            ASSERT_FALSE(first.failed());
            EXPECT_EQ(first.task_id, 0);
            EXPECT_EQ(first.packed_base, heap.data() + heap_offset);
            EXPECT_EQ(rt->sm_handle->header->rings[ring].fc.current_task_index.load(), 1);
            const auto second = allocator.alloc(CHIP_ALIGN_SIZE);
            ASSERT_FALSE(second.failed());
            EXPECT_EQ(second.task_id, 1);
            EXPECT_EQ(second.packed_base, heap.data() + heap_offset + CHIP_ALIGN_SIZE);
            heap_offset += key.heap_sizes[ring];
        }
    }
}
}  // namespace

TEST_F(PreparedRuntime, CreateInstanceInitializesUnwrittenStorageBeforeFirstReset) {
    std::memset(arena.base(), 0xa5, arena.total_size());
    RuntimeInstanceArgs args{
        reinterpret_cast<uint64_t>(arena.base()), reinterpret_cast<uint64_t>(sm),
        reinterpret_cast<uint64_t>(heap.data()), layout
    };
    args.layout.prepared = {};
    ASSERT_EQ(runtime_create_instance(args), 0);
    rt = static_cast<RuntimeContext *>(arena.region_ptr(layout.offsets.off_runtime));
    EXPECT_EQ(rt->scheduler.ready_queues[0].slots[1].sequence.load(), 1);
    EXPECT_EQ(rt->aicore_mailbox->head.load(), 0u);
    EXPECT_EQ(
        rt->prebuilt_layout.prepared.sm_bytes, SharedMemoryHandle::calculate_size_per_ring(key.task_window_sizes)
    );
    EXPECT_EQ(rt->gm_heap, heap.data());
    EXPECT_EQ(rt->orchestrator.scheduler, &rt->scheduler);
    ASSERT_TRUE(runtime_reset_for_reuse(rt, sm));
    check_header();
}

TEST_F(PreparedRuntime, AbortedExecutionReleasesMixDemandAndPreservesInstance) {
    std::fill(heap.begin(), heap.end(), char{0x5a});
    ASSERT_TRUE(runtime_reset_for_reuse(rt, sm));
    auto &queue = rt->scheduler.ready_queues[static_cast<int>(ResourceShape::MIX)];
    auto *const slots = queue.slots;
    ChipTaskSlotState slot{};
    slot.active_mask = LaneMask::all();
    ASSERT_TRUE(queue.push_mix(&slot));
    ASSERT_TRUE(queue.mix_demand().is_full());
    rt->scheduler.ring_sched_states[0].last_task_alive = 13;
    ASSERT_TRUE(runtime_reset_for_reuse(rt, sm));
    EXPECT_TRUE(queue.mix_demand().is_empty());
    EXPECT_EQ(queue.slots, slots);
    EXPECT_EQ(queue.size(), 0u);
    EXPECT_EQ(rt->scheduler.ring_sched_states[0].last_task_alive, 0);
    EXPECT_EQ(rt->gm_heap, heap.data());
    EXPECT_EQ(rt->orchestrator.scheduler, &rt->scheduler);
    EXPECT_TRUE(std::all_of(heap.begin(), heap.end(), [](char value) {
        return value == char{0x5a};
    }));
}

TEST_F(PreparedRuntime, ResetOrInitPreparedRestoresHeaderOnReuseAndFallback) {
    auto reset = [&]() {
        return rt->sm_handle->reset_or_init_prepared(
            sm, layout.prepared.sm_bytes, key.task_window_sizes, key.heap_sizes, layout.prepared
        );
    };
    auto *h = rt->sm_handle->header;
    h->orchestrator_done.store(1, std::memory_order_relaxed);
    h->rings[0].fc.current_task_index.store(5, std::memory_order_relaxed);
    h->rings[0].fc.last_task_alive.store(3, std::memory_order_relaxed);
    ASSERT_TRUE(reset());
    check_header();

    h->sched_error_code.store(SIMPLER_ERROR_SCHEDULER_TIMEOUT, std::memory_order_relaxed);
    ASSERT_TRUE(reset());
    check_header();

    h->rings[1].task_window_mask = -1;
    h->rings[1].slot_states = nullptr;
    ASSERT_TRUE(reset());
    check_header();
}

TEST_F(PreparedRuntime, ResetOrInitPreparedRejectsShortBufferAndCanRetry) {
    ASSERT_FALSE(rt->sm_handle->reset_or_init_prepared(
        sm, layout.prepared.sm_bytes - 1, key.task_window_sizes, key.heap_sizes, layout.prepared
    ));
    EXPECT_EQ(rt->sm_handle->header, nullptr);
    EXPECT_EQ(rt->sm_handle->sm_base, nullptr);
    ASSERT_TRUE(rt->sm_handle->reset_or_init_prepared(
        sm, layout.prepared.sm_bytes, key.task_window_sizes, key.heap_sizes, layout.prepared
    ));
    check_header();
}

TEST_F(PreparedRuntime, ResetPreparedFastResetsDirtyFlowControlAndPreservesCleanRings) {
    ASSERT_TRUE(rt->sm_handle->init_prepared(
        sm, layout.prepared.sm_bytes, key.task_window_sizes, key.heap_sizes, layout.prepared
    ));
    auto *h = rt->sm_handle->header;
    h->orchestrator_done.store(1, std::memory_order_relaxed);
    h->rings[0].fc.current_task_index.store(7, std::memory_order_relaxed);
    h->rings[0].fc.last_task_alive.store(7, std::memory_order_relaxed);

    EXPECT_TRUE(rt->sm_handle->reset_prepared_fast(
        sm, layout.prepared.sm_bytes, key.task_window_sizes, key.heap_sizes, layout.prepared
    ));
    EXPECT_EQ(h->orchestrator_done.load(std::memory_order_relaxed), 0);
    for (int r = 0; r < CHIP_MAX_RING_DEPTH; ++r) {
        EXPECT_EQ(h->rings[r].fc.current_task_index.load(std::memory_order_relaxed), 0);
        EXPECT_EQ(h->rings[r].fc.last_task_alive.load(std::memory_order_relaxed), 0);
        EXPECT_EQ(h->rings[r].task_descriptors_offset, layout.prepared.rings[r].descriptors);
    }
}

TEST_F(PreparedRuntime, ResetPreparedFastRejectsDirtyErrorTailAndFallsBack) {
    for (int field = 0; field < 15; ++field) {
        std::memset(rt->sm_handle, 0, sizeof(*rt->sm_handle));
        ASSERT_TRUE(rt->sm_handle->init_prepared(
            sm, layout.prepared.sm_bytes, key.task_window_sizes, key.heap_sizes, layout.prepared
        ));
        auto *h = rt->sm_handle->header;
        switch (field) {
        case 0:
            h->orch_error_code.store(SIMPLER_ERROR_FLOW_CONTROL_DEADLOCK, std::memory_order_relaxed);
            break;
        case 1:
            h->sched_error_bitmap.store(1U, std::memory_order_relaxed);
            break;
        case 2:
            h->sched_error_code.store(SIMPLER_ERROR_SCHEDULER_TIMEOUT, std::memory_order_relaxed);
            break;
        case 3:
            h->kernel_failure.code = 1;
            break;
        case 4:
            h->sched_error_thread.store(0, std::memory_order_relaxed);
            break;
        case 5:
            h->sched_stall_detail.store(1, std::memory_order_relaxed);
            break;
        case 6:
            h->sched_stall_completed.store(1, std::memory_order_relaxed);
            break;
        case 7:
            h->sched_stall_total.store(1, std::memory_order_relaxed);
            break;
        case 8:
            h->sched_stall_cnt_running.store(1, std::memory_order_relaxed);
            break;
        case 9:
            h->sched_stall_cnt_ready.store(1, std::memory_order_relaxed);
            break;
        case 10:
            h->sched_stall_cnt_waiting.store(1, std::memory_order_relaxed);
            break;
        case 11:
            h->sched_stall_cnt_async_wait.store(1, std::memory_order_relaxed);
            break;
        case 12:
            h->sched_stall_orch_done.store(1, std::memory_order_relaxed);
            break;
        case 13:
            h->sched_stall_task_id.store(TaskId::make(0, 0), std::memory_order_relaxed);
            break;
        case 14:
            h->sched_stall_core.store(0, std::memory_order_relaxed);
            break;
        }
        EXPECT_FALSE(rt->sm_handle->reset_prepared_fast(
            sm, layout.prepared.sm_bytes, key.task_window_sizes, key.heap_sizes, layout.prepared
        )) << "error-tail field "
           << field;

        ASSERT_TRUE(rt->sm_handle->init_prepared(
            sm, layout.prepared.sm_bytes, key.task_window_sizes, key.heap_sizes, layout.prepared
        ));
        EXPECT_TRUE(rt->sm_handle->reset_prepared_fast(
            sm, layout.prepared.sm_bytes, key.task_window_sizes, key.heap_sizes, layout.prepared
        )) << "post-fallback field "
           << field;
    }
}

TEST_F(PreparedRuntime, ResetPreparedFastRejectsBaseSizeAndGeometryMismatches) {
    ASSERT_TRUE(rt->sm_handle->init_prepared(
        sm, layout.prepared.sm_bytes, key.task_window_sizes, key.heap_sizes, layout.prepared
    ));
    auto *h = rt->sm_handle->header;

    std::vector<char> other_sm(layout.prepared.sm_bytes, 0);
    EXPECT_FALSE(rt->sm_handle->reset_prepared_fast(
        other_sm.data(), layout.prepared.sm_bytes, key.task_window_sizes, key.heap_sizes, layout.prepared
    ));
    EXPECT_FALSE(rt->sm_handle->reset_prepared_fast(
        sm, layout.prepared.sm_bytes - 1, key.task_window_sizes, key.heap_sizes, layout.prepared
    ));

    auto alt_windows = key;
    alt_windows.task_window_sizes[1] *= 2;
    EXPECT_FALSE(rt->sm_handle->reset_prepared_fast(
        sm, layout.prepared.sm_bytes, alt_windows.task_window_sizes, key.heap_sizes, layout.prepared
    ));

    auto alt_heaps = key;
    alt_heaps.heap_sizes[0] += 64;
    EXPECT_FALSE(rt->sm_handle->reset_prepared_fast(
        sm, layout.prepared.sm_bytes, key.task_window_sizes, alt_heaps.heap_sizes, layout.prepared
    ));

    auto alt_prepared = layout.prepared;
    alt_prepared.rings[2].descriptors += 64;
    EXPECT_FALSE(rt->sm_handle->reset_prepared_fast(
        sm, layout.prepared.sm_bytes, key.task_window_sizes, key.heap_sizes, alt_prepared
    ));

    h->total_size -= 64;
    EXPECT_FALSE(rt->sm_handle->reset_prepared_fast(
        sm, layout.prepared.sm_bytes, key.task_window_sizes, key.heap_sizes, layout.prepared
    ));
    h->total_size = layout.prepared.sm_bytes;

    rt->sm_handle->is_owner = true;
    EXPECT_FALSE(rt->sm_handle->reset_prepared_fast(
        sm, layout.prepared.sm_bytes, key.task_window_sizes, key.heap_sizes, layout.prepared
    ));
    rt->sm_handle->is_owner = false;

    h->rings[0].task_descriptors = nullptr;
    EXPECT_FALSE(rt->sm_handle->reset_prepared_fast(
        sm, layout.prepared.sm_bytes, key.task_window_sizes, key.heap_sizes, layout.prepared
    ));
}

TEST_F(PreparedRuntime, ResetReuseSkipsUntouchedRingsWhileResettingTouchedRings) {
    ASSERT_TRUE(runtime_reset_for_reuse(rt, sm));

    // Touched ring 0 mutates allocator, fanin_pool, and scheduler dep_pool state.
    auto &alloc0 = rt->orchestrator.rings[0].task_allocator;
    ASSERT_FALSE(alloc0.alloc(0).failed());
    rt->orchestrator.rings[0].fanin_pool.top = 3;
    rt->scheduler.ring_sched_states[0].last_task_alive = 2;
    rt->scheduler.ring_sched_states[0].dep_pool.top = 4;

    // Plant sentinels in untouched ring 2 base[0] entries: because scalar counters
    // show ring 2 is clean, reuse skips rewriting base[0].
    rt->orchestrator.rings[2].fanin_pool.base[0].packed = 0x1234U;
    rt->scheduler.ring_sched_states[2].dep_pool.base[0].slot_state =
        reinterpret_cast<ChipTaskSlotState *>(uintptr_t{0x5678});

    ASSERT_TRUE(runtime_reset_for_reuse(rt, sm));

    EXPECT_EQ(rt->orchestrator.rings[0].task_allocator.task_head(), 0);
    EXPECT_EQ(rt->orchestrator.rings[0].fanin_pool.top, 1);
    EXPECT_EQ(rt->scheduler.ring_sched_states[0].last_task_alive, 0);
    EXPECT_EQ(rt->scheduler.ring_sched_states[0].dep_pool.top, 1);

    EXPECT_EQ(rt->orchestrator.rings[2].fanin_pool.base[0].packed, 0x1234U);
    EXPECT_EQ(
        rt->scheduler.ring_sched_states[2].dep_pool.base[0].slot_state,
        reinterpret_cast<ChipTaskSlotState *>(uintptr_t{0x5678})
    );

    // A detached ring must rebind without clearing its clean dependency pool.
    rt->scheduler.ring_sched_states[2].ring = nullptr;
    rt->orchestrator.rings[0].fanin_pool.base[0].clear();
    rt->scheduler.ring_sched_states[0].dep_pool.top = 2;
    ASSERT_TRUE(runtime_reset_for_reuse(rt, sm));
    EXPECT_EQ(rt->scheduler.ring_sched_states[0].ring, sm_layout::ring_header_addr(sm, 0));
    EXPECT_EQ(rt->scheduler.ring_sched_states[0].dep_pool.top, 1);
    EXPECT_EQ(rt->scheduler.ring_sched_states[2].ring, sm_layout::ring_header_addr(sm, 2));
    EXPECT_EQ(
        rt->scheduler.ring_sched_states[2].dep_pool.base[0].slot_state,
        reinterpret_cast<ChipTaskSlotState *>(uintptr_t{0x5678})
    );
}
