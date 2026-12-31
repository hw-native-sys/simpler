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

#include "support/mix_lane_priority_fixture.h"

class ReadyMixHandoffTestPeer {
public:
    static void
    bind(SchedulerContext &ctx, SchedulerState &sched, uint64_t *callables, std::vector<uint64_t> &regs, int owners) {
        const size_t words = (reg_offset(RegId::COND) + sizeof(uint64_t)) / sizeof(uint64_t);
        regs.resize(6 * words);
        SchedulerContextTestPeer::bind(ctx, sched, callables, regs.data(), words, false);
        ctx.active_sched_threads_ = owners;
        ctx.aic_count_ = 2;
        sched.cluster_count = 2;
        for (int cluster = 0; cluster < 2; ++cluster) {
            int base = cluster * 3;
            ctx.core_trackers_[cluster % owners].set_cluster(cluster / owners, base, base + 1, base + 2);
        }
        for (int owner = 0; owner < owners; ++owner) {
            ctx.core_trackers_[owner].init(2 / owners);
        }
        for (int core = 3; core < 6; ++core) {
            auto &state = ctx.core_exec_states_[core];
            state = {};
            state.reg_addr = reinterpret_cast<uint64_t>(regs.data() + core * words);
            state.running_reg_task_id = AICPU_TASK_INVALID;
            state.pending_reg_task_id = AICPU_TASK_INVALID;
        }
    }

    static void drain(SchedulerContext &ctx, int expected_per_owner) {
        if (ctx.active_sched_threads_ == 1) {
            EXPECT_EQ(ctx.handle_drain_mode(0), expected_per_owner);
            return;
        }
        int peer_blocks = 0;
        std::thread peer([&] {
            peer_blocks = ctx.handle_drain_mode(1);
        });
        const int local_blocks = ctx.handle_drain_mode(0);
        peer.join();
        EXPECT_EQ(local_blocks, expected_per_owner);
        EXPECT_EQ(peer_blocks, expected_per_owner);
    }

    static void acknowledge(SchedulerContext &ctx, int cluster) {
        auto &tracker = ctx.core_trackers_[cluster % ctx.active_sched_threads_];
        const int base = (cluster / ctx.active_sched_threads_) * 3;
        for (int lane = 0; lane < 3; ++lane)
            tracker.clear_pending_occupied(base + lane);
    }

    static ChipTaskSlotState *held(SchedulerContext &ctx) { return ctx.drain_state_.pending_task.load(); }

    static int pending_block(SchedulerContext &ctx, int core) {
        auto id = ctx.core_exec_states_[core].pending_reg_task_id;
        const auto &payload = ctx.payload_per_core_[core][id & 1];
        EXPECT_EQ(payload.src_payload, 0u);
        return payload.local_context.block_idx;
    }

    static int try_early(SchedulerContext &ctx, int owner) {
        bool progress = false;
        bool pushed = false;
        return ctx.try_early_dispatch(owner, ctx.core_trackers_[owner], false, progress, pushed);
    }
};

using Handoff = ReadyMixHandoffTestPeer;
using Peer = SchedulerContextTestPeer;

TEST_P(LanePriority, FullWaveHandsOffOneReadyMix) {
    const auto [bits, tail, direct] = GetParam();
    Handoff::bind(*context, *sched, callables, registers, 2);
    TestTask first, second, other;
    first.init(7, 2, 1);
    second.init(7, 2, 2);
    first.slot.task_attrs.set_sync_start();
    second.slot.task_attrs.set_sync_start();
    mixed.init(bits, tail ? 5 : 2, 3);
    if (tail) mixed.slot.next_block_idx.store(1);
    other.init(7, 1, 4);
    sched->push_ready_routed(&first.slot);
    sched->push_ready_routed(&second.slot);
    if (direct) {
        sched->push_ready_routed(&mixed.slot);
    } else {
        ASSERT_TRUE(sched->route_ready_once(mixed.slot));
    }
    sched->push_ready_routed(&other.slot);
    Peer::ready(*context, false);
    ASSERT_EQ(Handoff::held(*context), &first.slot);
    Handoff::drain(*context, 1);
    ASSERT_EQ(first.slot.next_block_idx.load(), 2);
    ASSERT_EQ(Handoff::held(*context), &mixed.slot);
    EXPECT_EQ(sched->ready_full_mix_count.load(), 1u);

    // A partial ACK must not release a fraction of this wave.
    Handoff::acknowledge(*context, 0);
    Handoff::drain(*context, 0);
    EXPECT_EQ(mixed.slot.next_block_idx.load(), tail ? 1 : 0);
    ASSERT_EQ(Handoff::held(*context), &mixed.slot);
    Handoff::acknowledge(*context, 1);
    Handoff::drain(*context, 1);
    EXPECT_EQ(mixed.slot.next_block_idx.load(), tail ? 3 : 2);
    EXPECT_EQ(Peer::drain_pending(*context), 0);
    EXPECT_EQ(Handoff::held(*context), nullptr);
    EXPECT_EQ(other.slot.next_block_idx.load(), 0);
    EXPECT_EQ(second.slot.next_block_idx.load(), 0);

    int blocks[2] = {-1, -1};
    for (int owner = 0; owner < 2; ++owner) {
        for (int lane = 0; lane < 3; ++lane) {
            int core = 3 * owner + lane;
            auto *placed = Peer::placed(*context, core, true);
            ASSERT_EQ(placed, (bits & (1 << lane)) ? &mixed.slot : nullptr);
            if (placed == nullptr) continue;
            int block = Handoff::pending_block(*context, core);
            if (blocks[owner] < 0) blocks[owner] = block;
            EXPECT_EQ(blocks[owner], block);
        }
    }
    EXPECT_NE(blocks[0], blocks[1]);
    EXPECT_EQ(blocks[0] + blocks[1], tail ? 3 : 1);
    auto &queue = sched->ready_queues[static_cast<int>(ResourceShape::MIX)];
    CapturedReadySlot batch[2];
    ASSERT_EQ(queue.pop_shaped_batch(batch, nullptr, 2, ResourceShape::MIX), tail ? 2 : 1);
    EXPECT_EQ(batch[0].ptr(), &other.slot);
    if (tail) EXPECT_EQ(batch[1].ptr(), &mixed.slot);
}

TEST_P(LanePriority, LocalGroupHandsOffWhenContended) {
    const auto [bits, other_sync, has_mix] = GetParam();
    Handoff::bind(*context, *sched, callables, registers, 1);
    TestTask first, second;
    first.init(7, 2, 1);
    second.init(7, 2, 2);
    first.slot.task_attrs.set_sync_start();
    second.slot.task_attrs.set_sync_start();
    mixed.init(bits, 2, 3);
    sched->push_ready_routed(&first.slot);
    if (other_sync) sched->push_ready_routed(&second.slot);
    if (has_mix) sched->push_ready_routed(&mixed.slot);
    Peer::ready(*context, false);
    ASSERT_EQ(first.slot.next_block_idx.load(), 2);
    ASSERT_EQ(sched->ready_full_mix_count.load(), static_cast<unsigned>(other_sync));
    if (!other_sync || !has_mix) {
        EXPECT_EQ(Handoff::held(*context), nullptr);
        EXPECT_EQ(Peer::drain_pending(*context), 0);
        return;
    }
    ASSERT_EQ(Handoff::held(*context), &mixed.slot);
    Handoff::acknowledge(*context, 0);
    Handoff::acknowledge(*context, 1);
    Handoff::drain(*context, 2);
    EXPECT_EQ(Peer::drain_pending(*context), 0);
    EXPECT_EQ(mixed.slot.next_block_idx.load(), 2);
    EXPECT_EQ(second.slot.next_block_idx.load(), 0);
    EXPECT_EQ(sched->ready_sync_queues[static_cast<int>(ResourceShape::MIX)].size(), 1u);
}

TEST_P(LanePriority, SharedReadyMixPrecedesLocalAndPeerEarlySync) {
    const auto [bits, peer, direct] = GetParam();
    Handoff::bind(*context, *sched, callables, registers, 2);
    TestTask aic, early;
    aic.init(1, 2, 1);
    aic.slot.task_attrs.set_sync_start();
    sched->push_ready_routed(&aic.slot);
    Peer::ready(*context, false);
    ASSERT_EQ(Handoff::held(*context), &aic.slot);
    mixed.init(bits, 1, 2);
    if (direct) {
        sched->push_ready_routed(&mixed.slot);
    } else {
        ASSERT_TRUE(sched->route_ready_once(mixed.slot));
    }
    Handoff::drain(*context, 1);
    ASSERT_EQ(Peer::drain_pending(*context), 0);
    ASSERT_EQ(Peer::placed(*context, 0, false), &aic.slot);
    ASSERT_EQ(Peer::placed(*context, 3, false), &aic.slot);

    // Each owner has two idle vector cores. Three blocks require global drain.
    early.init(2, peer ? 3 : 2, 3);
    early.slot.task_attrs.set_sync_start();
    early.payload.early_dispatch_state.store(EARLY_DISPATCH_STAGING);
    ASSERT_TRUE(sched->early_sync_start_queue.push_sync_start(&early.slot, early.descriptor.task_id));
    EXPECT_EQ(Handoff::try_early(*context, peer ? 1 : 0), 0);
    EXPECT_EQ(Peer::drain_pending(*context), 0);
    EXPECT_EQ(early.slot.next_block_idx.load(), 0);
    EXPECT_EQ(sched->early_sync_start_queue.size(), 1u);
    EXPECT_EQ(sched->ready_queues[static_cast<int>(ResourceShape::MIX)].mix_demand(), mask_of(bits));
    Handoff::acknowledge(*context, 0);
    Peer::ready(*context, false);
    EXPECT_EQ(mixed.slot.next_block_idx.load(), 1);
}

// An old queue entry can outlive the previous slot occupant, including
// the interval after reset and before the new descriptor is bound.
TEST_P(LanePriority, ReclaimedEarlyCandidateCannotClaimAnotherShape) {
    const auto [bits, vector, sync] = GetParam();
    Handoff::bind(*context, *sched, callables, registers, 2);
    const auto shape = vector ? ResourceShape::AIV : ResourceShape::AIC;
    const auto old = TaskId::make(0, 0);
    mixed.init(vector ? 2 : 1, 2, 0);
    if (sync) mixed.slot.task_attrs.set_sync_start();
    sched->try_enqueue_early_dispatch_candidate(mixed.slot);
    header.rings[0].fc.last_task_alive.store(1, std::memory_order_release);
    mixed.slot.lock_fanout();
    mixed.slot.reset_for_reuse(0);
    mixed.slot.unlock_fanout();
    mixed.slot.task = nullptr;
    mixed.slot.payload = nullptr;
    LaneMask observed = LaneMask::none();
    if (sync) {
        EXPECT_EQ(Handoff::try_early(*context, 0), 0);
    } else {
        Peer::leaf(*context, shape, false, true, observed);
    }
    mixed.slot.bind_buffers(&mixed.payload, &mixed.descriptor);
    mixed.slot.task_attrs = {};
    mixed.init(bits, 1, 8);
    mixed.payload.early_dispatch_state.store(EARLY_DISPATCH_STAGING);
    int32_t start = 0;
    int32_t count = 0;
    EXPECT_FALSE(sched->try_claim_early_range(mixed.slot, old, 1, start, count));
    EXPECT_EQ(count, 0);
    EXPECT_EQ(mixed.slot.next_block_idx.load(), 0);
    ASSERT_TRUE(sched->route_ready_once(mixed.slot));
    Peer::ready(*context, false);
    EXPECT_EQ(mixed.slot.next_block_idx.load(), 1);
    for (int lane = 0; lane < 3; ++lane) {
        EXPECT_EQ(Peer::placed(*context, lane, false), (bits & (1 << lane)) ? &mixed.slot : nullptr);
    }
}

INSTANTIATE_TEST_SUITE_P(
    PhysicalLanes, LanePriority, testing::Combine(testing::Values(3, 5, 6, 7), testing::Bool(), testing::Bool())
);
