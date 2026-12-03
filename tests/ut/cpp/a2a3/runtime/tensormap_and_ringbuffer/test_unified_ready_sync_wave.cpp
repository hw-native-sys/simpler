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

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include "callable.h"
#include "scheduler/scheduler_context.h"

class UnifiedReadyWaveTestPeer {
public:
    static void bind(
        SchedulerContext &ctx, SchedulerState &sched, int owners, int clusters_per_owner, uint64_t *callables,
        uint64_t *regs, size_t words
    ) {
        ctx.sched_ = &sched;
        ctx.active_sched_threads_ = owners;
        ctx.sched_thread_num_ = owners;
        const int total_clusters = owners * clusters_per_owner;
        ctx.aic_count_ = total_clusters;
        ctx.aiv_count_ = total_clusters * 2;
        ctx.cores_total_num_ = total_clusters * PLATFORM_CORES_PER_BLOCKDIM;
        ctx.func_id_to_addr_ = callables;
        ctx.func_id_to_addr_count_ = 1;
        ctx.completed_.store(false);
        ctx.drain_state_.sync_start_pending.store(0);
        ctx.drain_state_.drain_attempt.store(0);
        ctx.ready_wave_.gen = 0;
        ctx.ready_wave_.block_num = 0;
        ctx.ready_wave_.shape = ResourceShape::MIX;
        ctx.ready_wave_.lanes = LaneMask::none();
        for (int i = 0; i < MAX_AICPU_THREADS; ++i) {
            ctx.ready_wave_.slice_first[i] = 0;
            ctx.ready_wave_.slice_count[i] = 0;
        }
        ctx.ready_wave_.offer.store(0);
        ctx.ready_wave_.remaining.store(0);
        ctx.ready_wave_.state.store(SchedulerContext::ReadyWaveState::Idle);
        for (auto &local : ctx.ready_wave_local_) {
            local = {};
        }

        for (int cid = 0; cid < ctx.cores_total_num_; ++cid) {
            auto &core = ctx.core_exec_states_[cid];
            core = {};
            core.reg_addr = reinterpret_cast<uint64_t>(regs + cid * words);
            core.running_reg_task_id = AICPU_TASK_INVALID;
            core.pending_reg_task_id = AICPU_TASK_INVALID;
        }
        for (int owner = 0; owner < owners; ++owner) {
            auto &tracker = ctx.core_trackers_[owner];
            tracker.init(clusters_per_owner);
            for (int c = 0; c < clusters_per_owner; ++c) {
                const int cluster_id = owner * clusters_per_owner + c;
                tracker.set_cluster(
                    c, cluster_id, total_clusters + cluster_id * 2, total_clusters + cluster_id * 2 + 1
                );
            }
        }
    }

    static void dispatch_ready(SchedulerContext &ctx, int owner) {
        bool progress = false;
        bool pushed = false;
        ctx.dispatch_ready_tasks(owner, ctx.core_trackers_[owner], false, progress, pushed);
    }

    static int32_t service_wave(SchedulerContext &ctx, int owner) { return ctx.service_ready_sync_wave(owner); }

    static int32_t pending_gate(const SchedulerContext &ctx) {
        return ctx.drain_state_.sync_start_pending.load(std::memory_order_acquire);
    }

    static int32_t ready_ss_gate() { return SchedulerContext::READY_SS_GATE; }

    static bool is_collecting(const SchedulerContext &ctx) {
        return ctx.ready_wave_.state.load(std::memory_order_acquire) == SchedulerContext::ReadyWaveState::Collecting;
    }

    static bool is_fallback(const SchedulerContext &ctx) {
        return ctx.ready_wave_.state.load(std::memory_order_acquire) == SchedulerContext::ReadyWaveState::Fallback;
    }

    static int32_t slice_count(const SchedulerContext &ctx, int owner) { return ctx.ready_wave_.slice_count[owner]; }

    static uint64_t wave_gen(const SchedulerContext &ctx) { return ctx.ready_wave_.gen; }

    static void set_cluster_busy(
        SchedulerContext &ctx, int owner, int cluster_offset_idx, ChipTaskSlotState *task_slot, bool aic_busy = true,
        bool aiv0_busy = true, bool aiv1_busy = true
    ) {
        auto &tracker = ctx.core_trackers_[owner];
        const int base = cluster_offset_idx * PLATFORM_CORES_PER_BLOCKDIM;
        const bool flags[3] = {aic_busy, aiv0_busy, aiv1_busy};
        for (int lane = 0; lane < 3; ++lane) {
            if (!flags[lane]) continue;
            const int bit = base + lane;
            const int cid = tracker.get_core_id_by_offset(bit);
            tracker.change_core_state(bit);
            tracker.set_pending_occupied(bit);
            ctx.core_exec_states_[cid].running_slot_state = task_slot;
            ctx.core_exec_states_[cid].running_reg_task_id = 1;
        }
    }

    static void clear_cluster_busy(SchedulerContext &ctx, int owner, int cluster_offset_idx) {
        auto &tracker = ctx.core_trackers_[owner];
        const int base = cluster_offset_idx * PLATFORM_CORES_PER_BLOCKDIM;
        for (int lane = 0; lane < 3; ++lane) {
            const int bit = base + lane;
            const int cid = tracker.get_core_id_by_offset(bit);
            tracker.change_core_state(bit);
            tracker.clear_pending_occupied(bit);
            ctx.core_exec_states_[cid].running_slot_state = nullptr;
            ctx.core_exec_states_[cid].running_reg_task_id = AICPU_TASK_INVALID;
        }
    }

    static int32_t placed_block(const SchedulerContext &ctx, int core_id, const ChipTaskSlotState &slot) {
        const auto &core = ctx.core_exec_states_[core_id];
        if (core.running_slot_state != &slot || core.running_reg_task_id == AICPU_TASK_INVALID) return -1;
        const uint32_t buf = static_cast<uint32_t>(core.running_reg_task_id) & 1u;
        return ctx.payload_per_core_[core_id][buf].local_context.block_idx;
    }

    static ChipTaskSlotState *running_slot(const SchedulerContext &ctx, int core_id) {
        return ctx.core_exec_states_[core_id].running_slot_state;
    }
};

namespace {

constexpr int kOwners = 3;
constexpr int kClustersPerOwner = 8;
constexpr int kTotalClusters = kOwners * kClustersPerOwner;                // 24
constexpr int kTotalCores = kTotalClusters * PLATFORM_CORES_PER_BLOCKDIM;  // 72
constexpr int kQueueCap = 8;

void init_queue(ChipReadyQueue &q, ChipReadyQueueSlot *cells) {
    q.capacity = kQueueCap;
    q.mask = kQueueCap - 1;
    q.slots = cells;
    q.enqueue_pos.store(0);
    q.dequeue_pos.store(0);
    q.mixed_lanes.reset();
    for (int i = 0; i < kQueueCap; ++i) {
        cells[i].sequence.store(i);
        cells[i].slot_value = CapturedReadySlot{};
    }
}

struct TestTaskBox {
    TaskDescriptor desc{};
    TaskPayload payload{};
    ChipTaskSlotState slot{};

    void init(int blocks, LaneMask lanes, bool sync_start, uint32_t local_id, bool allow_early = true) {
        desc = {};
        slot.task = &desc;
        slot.payload = &payload;
        slot.active_mask = lanes;
        slot.logical_block_num = blocks;
        slot.total_required_subtasks = blocks * lanes.count();
        if (sync_start) slot.task_attrs.set_sync_start();
        slot.task_attrs.set_early_resolve(allow_early);
        desc.task_id = TaskId::make(0, local_id);
        desc.kernel_id[0] = lanes.has_aic() ? 0 : INVALID_KERNEL_ID;
        desc.kernel_id[1] = lanes.has_aiv0() ? 0 : INVALID_KERNEL_ID;
        desc.kernel_id[2] = lanes.has_aiv1() ? 0 : INVALID_KERNEL_ID;
    }
};

class UnifiedReadySyncWaveTest : public ::testing::Test {
protected:
    std::unique_ptr<SchedulerState> sched = std::make_unique<SchedulerState>();
    std::unique_ptr<SchedulerContext> ctx = std::make_unique<SchedulerContext>();
    SharedMemoryHeader header{};
    ChipReadyQueueSlot queue_cells[10][kQueueCap]{};
    std::vector<uint8_t> callable_bytes = make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, nullptr, 0);
    uint64_t callables[1]{};
    std::vector<uint64_t> registers;

    void SetUp() override {
        sched->sm_header = &header;
        int qi = 0;
        for (int s = 0; s < NUM_RESOURCE_SHAPES; ++s) {
            init_queue(sched->ready_sync_queues[s], queue_cells[qi++]);
            init_queue(sched->ready_queues[s], queue_cells[qi++]);
            init_queue(sched->early_dispatch_queues[s], queue_cells[qi++]);
        }
        init_queue(sched->early_sync_start_queue, queue_cells[qi]);
        auto *callable = reinterpret_cast<CoreCallable *>(callable_bytes.data());
        callable->set_resolved_addr(1);
        callables[0] = reinterpret_cast<uint64_t>(callable);
        const size_t words = (reg_offset(RegId::COND) + sizeof(uint64_t)) / sizeof(uint64_t);
        registers.assign(kTotalCores * words, 0);
        UnifiedReadyWaveTestPeer::bind(*ctx, *sched, kOwners, kClustersPerOwner, callables, registers.data(), words);
    }

    std::array<int32_t, kOwners> run_wave_concurrently() {
        std::array<int32_t, kOwners> published{};
        std::array<std::thread, kOwners> threads;
        for (int owner = 0; owner < kOwners; ++owner) {
            threads[owner] = std::thread([this, owner, &published] {
                while (UnifiedReadyWaveTestPeer::pending_gate(*ctx) == UnifiedReadyWaveTestPeer::ready_ss_gate()) {
                    published[owner] += UnifiedReadyWaveTestPeer::service_wave(*ctx, owner);
                }
            });
        }
        for (auto &t : threads) {
            t.join();
        }
        return published;
    }

    void verify_all_blocks_disjointly_placed(const ChipTaskSlotState &slot, int expected_blocks, LaneMask lanes) {
        std::vector<int> seen(expected_blocks, 0);
        for (int cid = 0; cid < kTotalClusters; ++cid) {
            const int32_t b_aic = UnifiedReadyWaveTestPeer::placed_block(*ctx, cid, slot);
            const int32_t b_v0 = UnifiedReadyWaveTestPeer::placed_block(*ctx, kTotalClusters + cid * 2, slot);
            const int32_t b_v1 = UnifiedReadyWaveTestPeer::placed_block(*ctx, kTotalClusters + cid * 2 + 1, slot);
            const int32_t b = lanes.has_aic() ? b_aic : (lanes.has_aiv0() ? b_v0 : b_v1);
            if (b >= 0) {
                ASSERT_LT(b, expected_blocks);
                seen[b]++;
                EXPECT_EQ(b_aic, lanes.has_aic() ? b : -1);
                EXPECT_EQ(b_v0, lanes.has_aiv0() ? b : -1);
                EXPECT_EQ(b_v1, lanes.has_aiv1() ? b : -1);
            } else {
                EXPECT_EQ(b_aic, -1);
                EXPECT_EQ(b_v0, -1);
                EXPECT_EQ(b_v1, -1);
            }
        }
        for (int b = 0; b < expected_blocks; ++b) {
            EXPECT_EQ(seen[b], 1) << "block " << b;
        }
    }
};

TEST_F(UnifiedReadySyncWaveTest, FullMix24AllIdleDispatchesDisjointSlices) {
    TestTaskBox ss24;
    ss24.init(24, LaneMask::all(), true, 1);
    ASSERT_TRUE(sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)].push_mix(&ss24.slot));

    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 0);
    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), UnifiedReadyWaveTestPeer::ready_ss_gate());
    EXPECT_EQ(ss24.slot.next_block_idx.load(), 0);

    const auto published = run_wave_concurrently();
    EXPECT_EQ(published, (std::array<int32_t, kOwners>{8, 8, 8}));
    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), 0);
    EXPECT_EQ(ss24.slot.next_block_idx.load(), 24);
    EXPECT_EQ(ss24.payload.published_block_count.load(), 24);
    EXPECT_TRUE(ss24.slot.has_dispatch_propagated());
    verify_all_blocks_disjointly_placed(ss24.slot, 24, LaneMask::all());
}

TEST_F(UnifiedReadySyncWaveTest, BackToBackMix24Plus24StaysOnFastPath) {
    TestTaskBox prev24, next24;
    prev24.init(24, LaneMask::all(), false, 1);
    next24.init(24, LaneMask::all(), true, 2);

    for (int owner = 0; owner < kOwners; ++owner) {
        for (int c = 0; c < kClustersPerOwner; ++c) {
            UnifiedReadyWaveTestPeer::set_cluster_busy(*ctx, owner, c, &prev24.slot);
        }
    }

    ASSERT_TRUE(sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)].push_mix(&next24.slot));
    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 0);

    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), UnifiedReadyWaveTestPeer::ready_ss_gate());
    EXPECT_TRUE(UnifiedReadyWaveTestPeer::is_collecting(*ctx));
    EXPECT_EQ(UnifiedReadyWaveTestPeer::service_wave(*ctx, 1), 0);
    EXPECT_EQ(UnifiedReadyWaveTestPeer::service_wave(*ctx, 2), 0);
    EXPECT_TRUE(UnifiedReadyWaveTestPeer::is_collecting(*ctx));

    for (int c = 0; c < kClustersPerOwner; ++c) {
        UnifiedReadyWaveTestPeer::clear_cluster_busy(*ctx, 2, c);
        if (c < 7) UnifiedReadyWaveTestPeer::clear_cluster_busy(*ctx, 1, c);
        UnifiedReadyWaveTestPeer::clear_cluster_busy(*ctx, 0, c);
    }
    EXPECT_EQ(UnifiedReadyWaveTestPeer::service_wave(*ctx, 2), 0);
    EXPECT_EQ(UnifiedReadyWaveTestPeer::service_wave(*ctx, 1), 0);
    EXPECT_EQ(UnifiedReadyWaveTestPeer::service_wave(*ctx, 0), 0);
    EXPECT_EQ(next24.slot.next_block_idx.load(), 0);
    EXPECT_TRUE(UnifiedReadyWaveTestPeer::is_collecting(*ctx));

    UnifiedReadyWaveTestPeer::clear_cluster_busy(*ctx, 1, 7);
    const auto published = run_wave_concurrently();
    EXPECT_EQ(published, (std::array<int32_t, kOwners>{8, 8, 8}));
    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), 0);
    EXPECT_EQ(next24.slot.next_block_idx.load(), 24);
    EXPECT_EQ(next24.payload.published_block_count.load(), 24);
    EXPECT_TRUE(next24.slot.has_dispatch_propagated());
    verify_all_blocks_disjointly_placed(next24.slot, 24, LaneMask::all());
}

TEST_F(UnifiedReadySyncWaveTest, SerialDependentMix24To24ReusesSamePath) {
    TestTaskBox first24, second24;
    first24.init(24, LaneMask::all(), true, 1);
    second24.init(24, LaneMask::all(), true, 2);

    ASSERT_TRUE(sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)].push_mix(&first24.slot));
    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 0);
    const uint64_t gen1 = UnifiedReadyWaveTestPeer::wave_gen(*ctx);
    EXPECT_EQ(run_wave_concurrently(), (std::array<int32_t, kOwners>{8, 8, 8}));
    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), 0);

    for (int owner = 0; owner < kOwners; ++owner) {
        for (int c = 0; c < kClustersPerOwner; ++c) {
            UnifiedReadyWaveTestPeer::clear_cluster_busy(*ctx, owner, c);
        }
    }

    ASSERT_TRUE(sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)].push_mix(&second24.slot));
    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 1);
    const uint64_t gen2 = UnifiedReadyWaveTestPeer::wave_gen(*ctx);
    EXPECT_GT(gen2, gen1);
    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), UnifiedReadyWaveTestPeer::ready_ss_gate());
    EXPECT_EQ(run_wave_concurrently(), (std::array<int32_t, kOwners>{8, 8, 8}));
    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), 0);
    EXPECT_EQ(second24.payload.published_block_count.load(), 24);
    verify_all_blocks_disjointly_placed(second24.slot, 24, LaneMask::all());
}

TEST_F(UnifiedReadySyncWaveTest, SteadyStateMix16LaunchesWithTwoIdleOwnersWhileThirdBusy) {
    TestTaskBox busy_task, ss16;
    busy_task.init(1, LaneMask::all(), false, 1);
    ss16.init(16, LaneMask::all(), true, 2);

    for (int c = 0; c < kClustersPerOwner; ++c) {
        UnifiedReadyWaveTestPeer::set_cluster_busy(*ctx, 2, c, &busy_task.slot);
    }

    ASSERT_TRUE(sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)].push_mix(&ss16.slot));
    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 0);
    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), UnifiedReadyWaveTestPeer::ready_ss_gate());

    const auto published = run_wave_concurrently();
    EXPECT_EQ(published, (std::array<int32_t, kOwners>{8, 8, 0}));
    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), 0);
    EXPECT_EQ(ss16.payload.published_block_count.load(), 16);
    EXPECT_TRUE(ss16.slot.has_dispatch_propagated());
    verify_all_blocks_disjointly_placed(ss16.slot, 16, LaneMask::all());
    for (int c = 0; c < kClustersPerOwner; ++c) {
        const int cid = 2 * kClustersPerOwner + c;
        EXPECT_EQ(UnifiedReadyWaveTestPeer::running_slot(*ctx, cid), &busy_task.slot);
    }
}

TEST_F(UnifiedReadySyncWaveTest, PartialLaneMaskMix16AndSmallSsLocalFit) {
    TestTaskBox busy_v0, ss16_partial, ss4_local;
    const LaneMask aic_aiv1(true, false, true);
    busy_v0.init(1, LaneMask(false, true, false), false, 1);
    ss16_partial.init(16, aic_aiv1, true, 2);
    ss4_local.init(4, LaneMask::all(), true, 3);

    for (int c = 0; c < kClustersPerOwner; ++c) {
        UnifiedReadyWaveTestPeer::set_cluster_busy(*ctx, 1, c, &busy_v0.slot, false, true, false);
        UnifiedReadyWaveTestPeer::set_cluster_busy(*ctx, 2, c, &busy_v0.slot, true, true, true);
    }

    ASSERT_TRUE(sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)].push_mix(&ss16_partial.slot));
    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 0);
    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), UnifiedReadyWaveTestPeer::ready_ss_gate());
    const auto published = run_wave_concurrently();
    EXPECT_EQ(published, (std::array<int32_t, kOwners>{8, 8, 0}));
    EXPECT_EQ(ss16_partial.payload.published_block_count.load(), 16);
    verify_all_blocks_disjointly_placed(ss16_partial.slot, 16, aic_aiv1);

    for (int c = 0; c < kClustersPerOwner; ++c) {
        UnifiedReadyWaveTestPeer::clear_cluster_busy(*ctx, 2, c);
    }
    ASSERT_TRUE(sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)].push_mix(&ss4_local.slot));
    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 2);
    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), 0);
    EXPECT_EQ(ss4_local.slot.next_block_idx.load(), 4);
    EXPECT_EQ(ss4_local.payload.published_block_count.load(), 4);
    EXPECT_TRUE(ss4_local.slot.has_dispatch_propagated());
}

TEST_F(UnifiedReadySyncWaveTest, GatedPredecessorFallsBackToLegacyDrain) {
    TestTaskBox gated_running, ss24;
    gated_running.init(1, LaneMask::all(), false, 1);
    gated_running.payload.early_dispatch_state.store(EARLY_DISPATCH_STAGING);
    ss24.init(24, LaneMask::all(), true, 2);

    UnifiedReadyWaveTestPeer::set_cluster_busy(*ctx, 2, 0, &gated_running.slot);
    ASSERT_TRUE(sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)].push_mix(&ss24.slot));

    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 0);
    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), UnifiedReadyWaveTestPeer::ready_ss_gate());

    EXPECT_EQ(UnifiedReadyWaveTestPeer::service_wave(*ctx, 2), 0);
    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), 24);
    EXPECT_TRUE(UnifiedReadyWaveTestPeer::is_fallback(*ctx));
    EXPECT_EQ(ss24.slot.next_block_idx.load(), 0);
    EXPECT_EQ(ss24.payload.published_block_count.load(), 0);
}

TEST_F(UnifiedReadySyncWaveTest, WaitingWithoutPublishDoesNotRefreshWatchdogProgress) {
    TestTaskBox blocker, ss24;
    blocker.init(1, LaneMask::all(), false, 1);
    ss24.init(24, LaneMask::all(), true, 2);

    UnifiedReadyWaveTestPeer::set_cluster_busy(*ctx, 1, 0, &blocker.slot);
    ASSERT_TRUE(sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)].push_mix(&ss24.slot));

    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 0);
    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), UnifiedReadyWaveTestPeer::ready_ss_gate());

    for (int iter = 0; iter < 3; ++iter) {
        EXPECT_EQ(UnifiedReadyWaveTestPeer::service_wave(*ctx, 0), 0);
        EXPECT_EQ(UnifiedReadyWaveTestPeer::service_wave(*ctx, 1), 0);
        EXPECT_EQ(UnifiedReadyWaveTestPeer::service_wave(*ctx, 2), 0);
    }
    EXPECT_EQ(ss24.slot.next_block_idx.load(), 0);

    UnifiedReadyWaveTestPeer::clear_cluster_busy(*ctx, 1, 0);
    const auto published = run_wave_concurrently();
    EXPECT_EQ(published, (std::array<int32_t, kOwners>{8, 8, 8}));
    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), 0);
    EXPECT_EQ(ss24.payload.published_block_count.load(), 24);
}

}  // namespace
