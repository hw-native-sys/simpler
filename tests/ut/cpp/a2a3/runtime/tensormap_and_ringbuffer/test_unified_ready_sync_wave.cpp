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
        ctx.ready_wave_.reset();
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
            ctx.publish_idle_cores(owner);
        }
    }

    static void dispatch_ready(SchedulerContext &ctx, int owner) {
        bool progress = false;
        bool pushed = false;
        ctx.dispatch_ready_tasks(owner, ctx.core_trackers_[owner], false, progress, pushed);
    }

    static int32_t service_wave(SchedulerContext &ctx, int owner) { return ctx.service_ready_sync_wave(owner); }

    static void close_core(SchedulerContext &ctx, int core) { ctx.core_publications_.close(&core, 1); }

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

    static int32_t service_capacity_drain(SchedulerContext &ctx, int owner) { return ctx.handle_drain_mode(owner); }

    static bool peer_has_idle_mix(const SchedulerContext &ctx, int owner) {
        return ctx.has_idle_in_other_threads(owner, ResourceShape::MIX);
    }

    static uint64_t wave_gen(const SchedulerContext &ctx) {
        return ctx.drain_state_.drain_attempt.load(std::memory_order_acquire);
    }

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
    ChipReadyQueueSlot queue_cells[3 * NUM_RESOURCE_SHAPES + 2][kQueueCap]{};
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
        init_queue(sched->early_sync_start_queue, queue_cells[qi++]);
        init_queue(sched->dummy_ready_queue, queue_cells[qi]);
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
                    published[owner] = UnifiedReadyWaveTestPeer::service_wave(*ctx, owner);
                    if (published[owner] > 0) return;
                }
            });
        }
        for (auto &t : threads) {
            t.join();
        }
        return published;
    }

    template <typename Enqueue>
    void verify_handoff_yields(ChipReadyQueue &waiting, Enqueue enqueue) {
        TestTaskBox first, next;
        first.init(kTotalClusters, LaneMask::all(), true, 1);
        next.init(kTotalClusters, LaneMask::all(), true, 2);
        auto &mix = sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)];
        ASSERT_TRUE(mix.push_mix(&first.slot));
        ASSERT_TRUE(mix.push_mix(&next.slot));
        UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 1);
        ASSERT_TRUE(UnifiedReadyWaveTestPeer::is_collecting(*ctx));
        enqueue();
        ASSERT_EQ(waiting.size(), 1u);

        EXPECT_EQ(run_wave_concurrently(), (std::array<int32_t, kOwners>{8, 8, 8}));
        EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), 0);
        EXPECT_EQ(waiting.size(), 1u);
        EXPECT_EQ(mix.dequeue_pos.load(), 1u);
        EXPECT_EQ(mix.size(), 1u);
        EXPECT_EQ(next.slot.next_block_idx.load(), 0);
        EXPECT_EQ(first.payload.published_block_count.load(), kTotalClusters);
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

TEST_F(UnifiedReadySyncWaveTest, FullWaveLeavesCapacityForNewReadyTasks) {
    header.rings[0].task_window_size = 2 * kQueueCap;
    TestTaskBox first, busy;
    first.init(kTotalClusters, LaneMask::all(), true, 1);
    busy.init(1, LaneMask::all(), false, 2);
    UnifiedReadyWaveTestPeer::set_cluster_busy(*ctx, 2, 0, &busy.slot);
    auto &queue = sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)];
    sched->push_ready_routed(&first.slot);
    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 0);
    ASSERT_TRUE(UnifiedReadyWaveTestPeer::is_collecting(*ctx));
    std::array<TestTaskBox, kQueueCap> later;
    for (int i = 0; i < kQueueCap; ++i) {
        later[i].init(kTotalClusters, LaneMask::all(), true, i + 3);
        if (i == kQueueCap - 1) {
            ASSERT_TRUE(sched->route_ready_once(later[i].slot));
        } else {
            sched->push_ready_routed(&later[i].slot);
        }
    }
    EXPECT_EQ(queue.enqueue_pos.load(), kQueueCap + 1);
    EXPECT_EQ(queue.size(), kQueueCap);
    EXPECT_EQ(first.slot.next_block_idx.load(), 0);
}

TEST_F(UnifiedReadySyncWaveTest, SyncOverflowReportsClaimedTaskFailure) {
    std::array<TestTaskBox, kQueueCap + 2> tasks;
    for (int i = 0; i < kQueueCap + 2; ++i) {
        tasks[i].init(kTotalClusters, LaneMask::all(), true, i + 1);
    }
    for (int i = 0; i < kQueueCap; ++i)
        sched->push_ready_routed(&tasks[i].slot);
    ASSERT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_NONE);
    EXPECT_FALSE(sched->route_ready_once(tasks[kQueueCap].slot));
    EXPECT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
    header.sched_error_code.store(SIMPLER_ERROR_NONE);
    sched->push_ready_routed(&tasks.back().slot);
    EXPECT_EQ(header.sched_error_code.load(), SIMPLER_ERROR_READY_QUEUE_OVERFLOW);
}

TEST_F(UnifiedReadySyncWaveTest, WidePureAicOffersIdleCores) {
    TestTaskBox aic;
    aic.init(12, LaneMask::aic(), true, 1);
    sched->push_ready_routed(&aic.slot);
    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 0);
    ASSERT_TRUE(UnifiedReadyWaveTestPeer::is_collecting(*ctx));
    EXPECT_EQ(run_wave_concurrently(), (std::array<int32_t, kOwners>{8, 4, 0}));
    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), 0);
    EXPECT_EQ(aic.payload.published_block_count.load(), 12);
    verify_all_blocks_disjointly_placed(aic.slot, 12, LaneMask::aic());
}

TEST_F(UnifiedReadySyncWaveTest, WidePureAivOffersBothVectorCores) {
    TestTaskBox aiv;
    aiv.init(24, LaneMask::aiv0(), true, 1);
    sched->push_ready_routed(&aiv.slot);
    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 0);
    ASSERT_TRUE(UnifiedReadyWaveTestPeer::is_collecting(*ctx));
    EXPECT_EQ(run_wave_concurrently(), (std::array<int32_t, kOwners>{16, 8, 0}));
    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), 0);
    EXPECT_EQ(aiv.payload.published_block_count.load(), 24);
    for (int i = 0; i < 24; ++i) {
        EXPECT_EQ(UnifiedReadyWaveTestPeer::placed_block(*ctx, kTotalClusters + i, aiv.slot), i);
    }
}

TEST_F(UnifiedReadySyncWaveTest, RetiredCoreRejectsLocalPublicationBeforeFanout) {
    TestTaskBox local;
    local.init(4, LaneMask::all(), true, 1);
    ASSERT_TRUE(sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)].push_mix(&local.slot));
    UnifiedReadyWaveTestPeer::close_core(*ctx, 0);
    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 0);
    EXPECT_EQ(local.payload.published_block_count.load(), 0);
    EXPECT_FALSE(local.slot.has_dispatch_propagated());
}

TEST_F(UnifiedReadySyncWaveTest, RetiredCoreRejectsWaveSliceBeforeFanout) {
    TestTaskBox full;
    full.init(kTotalClusters, LaneMask::all(), true, 1);
    ASSERT_TRUE(sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)].push_mix(&full.slot));
    using Peer = UnifiedReadyWaveTestPeer;
    Peer::dispatch_ready(*ctx, 0);
    EXPECT_EQ(Peer::service_wave(*ctx, 1), 0);
    Peer::close_core(*ctx, 2 * kClustersPerOwner);
    EXPECT_EQ(Peer::service_wave(*ctx, 2), 0);
    EXPECT_EQ(full.payload.published_block_count.load(), 0);
    EXPECT_FALSE(full.slot.has_dispatch_propagated());
    EXPECT_EQ(Peer::pending_gate(*ctx), Peer::ready_ss_gate());
}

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

TEST_F(UnifiedReadySyncWaveTest, SequentialMix24To24ReusesSamePath) {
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

    // Two offers cover the width, but owner 2 is still in its dispatch pass.
    EXPECT_EQ(UnifiedReadyWaveTestPeer::service_wave(*ctx, 1), 0);
    EXPECT_EQ(ss16.slot.next_block_idx.load(), 0);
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
    EXPECT_EQ(sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)].size(), 0u);
    EXPECT_EQ(ss24.slot.next_block_idx.load(), 0);
    EXPECT_EQ(ss24.payload.published_block_count.load(), 0);
}

TEST_F(UnifiedReadySyncWaveTest, GatedInitiatorRetiresOnlyTheReservedHead) {
    TestTaskBox gated, full, next;
    gated.init(1, LaneMask::all(), false, 1);
    gated.payload.early_dispatch_state.store(EARLY_DISPATCH_STAGING);
    full.init(24, LaneMask::all(), true, 2);
    next.init(24, LaneMask::all(), true, 3);
    UnifiedReadyWaveTestPeer::set_cluster_busy(*ctx, 0, 0, &gated.slot);
    auto &queue = sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)];
    ASSERT_TRUE(queue.push_mix(&full.slot));
    ASSERT_TRUE(queue.push_mix(&next.slot));
    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 0);
    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), 24);
    EXPECT_EQ(queue.dequeue_pos.load(), 1u);
    EXPECT_EQ(queue.size(), 1u);
    EXPECT_EQ(full.slot.next_block_idx.load(), 0);
    EXPECT_EQ(next.slot.next_block_idx.load(), 0);
}

TEST_F(UnifiedReadySyncWaveTest, CapacityDrainYieldsToReadyWaveWithoutReportingProgress) {
    using Peer = UnifiedReadyWaveTestPeer;
    TestTaskBox full;
    full.init(kTotalClusters, LaneMask::all(), true, 1);
    auto &queue = sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)];
    sched->push_ready_routed(&full.slot);
    ASSERT_TRUE(Peer::peer_has_idle_mix(*ctx, 0));
    Peer::dispatch_ready(*ctx, 0);
    ASSERT_TRUE(Peer::is_collecting(*ctx));
    // A peer entering the capacity drain during gate initialization rechecks
    // the gate after the selecting owner has installed the ready wave.
    const uint64_t gen = Peer::wave_gen(*ctx);
    EXPECT_EQ(Peer::service_capacity_drain(*ctx, 1), 0);
    EXPECT_EQ(Peer::wave_gen(*ctx), gen);
    EXPECT_EQ(Peer::pending_gate(*ctx), Peer::ready_ss_gate());
    EXPECT_EQ(queue.size(), 1u);
    EXPECT_EQ(full.slot.next_block_idx.load(), 0);
    EXPECT_EQ(run_wave_concurrently(), (std::array<int32_t, kOwners>{8, 8, 8}));
    EXPECT_EQ(queue.size(), 0u);
    EXPECT_EQ(full.payload.published_block_count.load(), kTotalClusters);
    for (int owner = 0; owner < kOwners; ++owner) {
        EXPECT_FALSE(Peer::peer_has_idle_mix(*ctx, owner));
    }
}

TEST_F(UnifiedReadySyncWaveTest, WaitingWithoutPublishReturnsNoProgress) {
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

TEST_F(UnifiedReadySyncWaveTest, LateConsumerCannotTakeSecondReadyMix) {
    TestTaskBox a, b;
    a.init(24, LaneMask::all(), true, 1);
    b.init(24, LaneMask::all(), true, 2);
    auto &queue = sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)];
    ASSERT_TRUE(queue.push_mix(&a.slot));
    ASSERT_TRUE(queue.push_mix(&b.slot));
    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 1);
    // Owner 0 reaches the queue while the first full cohort is collecting.
    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 0);
    EXPECT_EQ(queue.dequeue_pos.load(), 0u);
    EXPECT_EQ(queue.enqueue_pos.load(), 2u);
    EXPECT_EQ(queue.size(), 2u);
    EXPECT_EQ(b.slot.next_block_idx.load(), 0);
    EXPECT_TRUE(queue.mix_demand() == LaneMask::all());
}

TEST_F(UnifiedReadySyncWaveTest, LateOwnerSeesFullSyncBeforeOrdinaryMix) {
    TestTaskBox full, plain;
    full.init(24, LaneMask::all(), true, 1);
    plain.init(24, LaneMask::all(), false, 2);
    auto &sync = sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)];
    auto &normal = sched->ready_queues[static_cast<int>(ResourceShape::MIX)];
    ASSERT_TRUE(normal.push_mix(&plain.slot));
    ASSERT_TRUE(sync.push_mix(&full.slot));

    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 1);
    ASSERT_TRUE(UnifiedReadyWaveTestPeer::is_collecting(*ctx));
    // Owner 0 has passed the loop gate but has not inspected the ready queues.
    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 0);
    ASSERT_EQ(plain.slot.next_block_idx.load(), 0);
    ASSERT_EQ(normal.size(), 1u);
    EXPECT_EQ(full.slot.next_block_idx.load(), 0);
    const auto published = run_wave_concurrently();
    EXPECT_EQ(published, (std::array<int32_t, kOwners>{8, 8, 8}));
    EXPECT_EQ(sync.size(), 0u);
    EXPECT_EQ(normal.size(), 1u);
    EXPECT_EQ(plain.payload.published_block_count.load(), 0);
    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), 0);
}

TEST_F(UnifiedReadySyncWaveTest, UnpublishedHeadAllowsOrdinaryMix) {
    TestTaskBox plain;
    plain.init(4, LaneMask::all(), false, 1);
    auto &queue = sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)];
    queue.enqueue_pos.store(1);
    ASSERT_TRUE(sched->ready_queues[static_cast<int>(ResourceShape::MIX)].push_mix(&plain.slot));
    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 0);
    EXPECT_EQ(queue.dequeue_pos.load(), 0u);
    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), 0);
    EXPECT_EQ(plain.payload.published_block_count.load(), 4);
}

TEST_F(UnifiedReadySyncWaveTest, BusyOwnerLeavesSmallCohortForIdlePeer) {
    TestTaskBox busy, small;
    busy.init(8, LaneMask::all(), false, 1);
    small.init(4, LaneMask::all(), true, 2);
    auto &queue = sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)];
    for (int i = 0; i < kClustersPerOwner; ++i) {
        UnifiedReadyWaveTestPeer::set_cluster_busy(*ctx, 0, i, &busy.slot);
    }
    ASSERT_TRUE(queue.push_mix(&small.slot));
    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 0);
    EXPECT_EQ(queue.dequeue_pos.load(), 0u);
    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), 0);
    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 2);
    EXPECT_EQ(queue.dequeue_pos.load(), 1u);
    EXPECT_EQ(small.payload.published_block_count.load(), 4);
    verify_all_blocks_disjointly_placed(small.slot, 4, LaneMask::all());
}

TEST_F(UnifiedReadySyncWaveTest, HandoffRequiresAllOwnersAndFullNextCohort) {
    TestTaskBox a, b;
    a.init(16, LaneMask::all(), true, 1);
    b.init(24, LaneMask::all(), true, 2);
    auto &queue = sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)];
    ASSERT_TRUE(queue.push_mix(&a.slot));
    ASSERT_TRUE(queue.push_mix(&b.slot));
    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 1);
    run_wave_concurrently();
    EXPECT_EQ(queue.size(), 1u);
    EXPECT_EQ(a.payload.published_block_count.load(), 16);
    EXPECT_EQ(b.slot.next_block_idx.load(), 0);
}

TEST_F(UnifiedReadySyncWaveTest, FullCohortLeavesNarrowHeadInPlace) {
    TestTaskBox a, b;
    a.init(24, LaneMask::all(), true, 1);
    b.init(4, LaneMask::all(), true, 2);
    auto &queue = sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)];
    ASSERT_TRUE(queue.push_mix(&a.slot));
    ASSERT_TRUE(queue.push_mix(&b.slot));
    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 1);
    run_wave_concurrently();
    EXPECT_EQ(queue.size(), 1u);
    EXPECT_EQ(a.payload.published_block_count.load(), 24);
    EXPECT_EQ(b.slot.next_block_idx.load(), 0);
}

TEST_F(UnifiedReadySyncWaveTest, HandoffYieldsToDependencyOnlyWork) {
    TestTaskBox dummy;
    dummy.init(1, LaneMask::none(), false, 3);
    verify_handoff_yields(sched->dummy_ready_queue, [&] {
        sched->push_ready_routed(&dummy.slot);
    });
}

TEST_F(UnifiedReadySyncWaveTest, HandoffYieldsToEarlySync) {
    TestTaskBox early;
    early.init(kTotalClusters, LaneMask::all(), true, 3);
    verify_handoff_yields(sched->early_sync_start_queue, [&] {
        sched->try_enqueue_early_dispatch_candidate(early.slot);
    });
}

TEST_F(UnifiedReadySyncWaveTest, HandoffYieldsToReadySyncAic) {
    TestTaskBox aic;
    aic.init(2, LaneMask::aic(), true, 3);
    verify_handoff_yields(sched->ready_sync_queues[static_cast<int>(ResourceShape::AIC)], [&] {
        sched->push_ready_routed(&aic.slot);
    });
}

TEST_F(UnifiedReadySyncWaveTest, HandoffYieldsToReadySyncAiv) {
    TestTaskBox aiv;
    aiv.init(2, LaneMask::aiv0(), true, 3);
    verify_handoff_yields(sched->ready_sync_queues[static_cast<int>(ResourceShape::AIV)], [&] {
        sched->push_ready_routed(&aiv.slot);
    });
}

TEST_F(UnifiedReadySyncWaveTest, HandoffLeavesUnpublishedSuccessorInPlace) {
    TestTaskBox first, next;
    first.init(kTotalClusters, LaneMask::all(), true, 1);
    next.init(kTotalClusters, LaneMask::all(), true, 2);
    auto &mix = sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)];
    ASSERT_TRUE(mix.push_mix(&first.slot));
    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 1);
    // The producer has filled the second cell but has not published its sequence.
    mix.enqueue_pos.store(2);
    mix.slots[1].slot_value = CapturedReadySlot(&next.slot, LaneMask::all());
    EXPECT_EQ(run_wave_concurrently(), (std::array<int32_t, kOwners>{8, 8, 8}));
    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), 0);
    EXPECT_EQ(mix.dequeue_pos.load(), 1u);
    EXPECT_FALSE(mix.head_published(1));
    EXPECT_EQ(next.slot.next_block_idx.load(), 0);
}

TEST_F(UnifiedReadySyncWaveTest, HandoffLeavesPartialLaneSuccessorInPlace) {
    TestTaskBox first, next;
    first.init(kTotalClusters, LaneMask::all(), true, 1);
    const LaneMask partial(true, false, true);
    next.init(kTotalClusters, partial, true, 2);
    auto &mix = sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)];
    ASSERT_TRUE(mix.push_mix(&first.slot));
    ASSERT_TRUE(mix.push_mix(&next.slot));
    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 1);
    EXPECT_EQ(run_wave_concurrently(), (std::array<int32_t, kOwners>{8, 8, 8}));
    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), 0);
    EXPECT_EQ(mix.dequeue_pos.load(), 1u);
    EXPECT_TRUE(mix.mix_demand() == partial);
    EXPECT_EQ(next.slot.next_block_idx.load(), 0);
}

TEST_F(UnifiedReadySyncWaveTest, HandoffWaitsForAllClustersAndReopensAfterOneSuccessor) {
    TestTaskBox a, b, c;
    a.init(24, LaneMask::all(), true, 1);
    b.init(24, LaneMask::all(), true, 2);
    c.init(24, LaneMask::all(), true, 3);
    auto &queue = sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)];
    ASSERT_TRUE(queue.push_mix(&a.slot));
    ASSERT_TRUE(queue.push_mix(&b.slot));
    ASSERT_TRUE(queue.push_mix(&c.slot));
    UnifiedReadyWaveTestPeer::dispatch_ready(*ctx, 1);
    const uint64_t first = UnifiedReadyWaveTestPeer::wave_gen(*ctx);
    EXPECT_EQ(run_wave_concurrently(), (std::array<int32_t, kOwners>{8, 8, 8}));
    ASSERT_GT(UnifiedReadyWaveTestPeer::wave_gen(*ctx), first);
    ASSERT_TRUE(UnifiedReadyWaveTestPeer::is_collecting(*ctx));
    EXPECT_EQ(queue.size(), 1u);
    EXPECT_TRUE(a.slot.has_dispatch_propagated());
    verify_all_blocks_disjointly_placed(a.slot, 24, LaneMask::all());
    for (int owner = 0; owner < kOwners; ++owner) {
        for (int i = 0; i < kClustersPerOwner; ++i) {
            if (owner != 1 || i != 7) UnifiedReadyWaveTestPeer::clear_cluster_busy(*ctx, owner, i);
        }
        EXPECT_EQ(UnifiedReadyWaveTestPeer::service_wave(*ctx, owner), 0);
    }
    ASSERT_EQ(b.slot.next_block_idx.load(), 0);
    EXPECT_EQ(b.payload.published_block_count.load(), 0);
    UnifiedReadyWaveTestPeer::clear_cluster_busy(*ctx, 1, 7);
    const auto published = run_wave_concurrently();
    EXPECT_EQ(published, (std::array<int32_t, kOwners>{8, 8, 8}));
    verify_all_blocks_disjointly_placed(b.slot, 24, LaneMask::all());
    EXPECT_EQ(b.payload.published_block_count.load(), 24);
    EXPECT_TRUE(b.slot.has_dispatch_propagated());
    EXPECT_EQ(UnifiedReadyWaveTestPeer::pending_gate(*ctx), 0);
    EXPECT_EQ(queue.size(), 1u);
    EXPECT_EQ(c.slot.next_block_idx.load(), 0);
}

TEST_F(UnifiedReadySyncWaveTest, MixBitmapMatchesPerClusterPlacement) {
    CoreTracker tracker;
    tracker.init(kTotalClusters);
    for (int c = 0; c < kTotalClusters; ++c) {
        for (unsigned state = 0; state < 64; ++state) {
            for (int bit = 0; bit < 3; ++bit) {
                if (state & (1u << bit)) tracker.change_core_state(3 * c + bit);
                if (state & (8u << bit)) tracker.set_pending_occupied(3 * c + bit);
            }
            for (unsigned mask = 0; mask < 8; ++mask) {
                const LaneMask lanes(mask & 1, mask & 2, mask & 4);
                auto slots = tracker.get_mix_running_cluster_offset_states(lanes);
                for (int i = 0; i < kTotalClusters; ++i) {
                    if (tracker.classify_mix_cluster(3 * i, lanes) == CoreTracker::MixPlacement::RUNNING) {
                        ASSERT_EQ(slots.pop_first(), 3 * i);
                    }
                }
                ASSERT_FALSE(slots.has_value());
            }
            for (int bit = 0; bit < 3; ++bit) {
                if (state & (1u << bit)) tracker.change_core_state(3 * c + bit);
                tracker.clear_pending_occupied(3 * c + bit);
            }
        }
    }
}

}  // namespace
