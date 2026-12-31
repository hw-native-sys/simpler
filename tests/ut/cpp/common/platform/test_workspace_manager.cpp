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
#include <map>
#include <vector>

#include "host/workspace_manager.h"

namespace {

/**
 * A backend whose allocations are distinct addresses, so a test can tell one
 * generation from another, and whose failures are injectable — the production
 * one fails on device pressure, which a unit test cannot produce.
 */
class FakeBackend {
public:
    WorkspaceManager::Backend ops() {
        WorkspaceManager::Backend b;
        b.ctx = this;
        b.acquire = [](void *ctx, size_t bytes) -> void * {
            return static_cast<FakeBackend *>(ctx)->acquire(bytes);
        };
        b.release = [](void *ctx, void *base, int *platform_rc) {
            return static_cast<FakeBackend *>(ctx)->release(base, platform_rc);
        };
        return b;
    }

    void *acquire(size_t bytes) {
        ++acquire_calls;
        if (fail_next_acquire) {
            fail_next_acquire = false;
            return nullptr;
        }
        if (next_forced != nullptr) {
            // Hands back an address the platform has already reclaimed, which
            // is what a real allocator is free to do.
            void *forced = next_forced;
            next_forced = nullptr;
            live_bytes[forced] = bytes;
            return forced;
        }
        next_ += 0x10000;
        live_bytes[reinterpret_cast<void *>(next_)] = bytes;
        return reinterpret_cast<void *>(next_);
    }

    WorkspaceManager::ReleaseOutcome release(void *base, int *platform_rc) {
        released.push_back(base);
        if (fail_release_of == base) {
            if (platform_rc != nullptr) *platform_rc = -7;
            return WorkspaceManager::ReleaseOutcome::FreeFailed;
        }
        if (keep_mapped_of == base) {
            if (platform_rc != nullptr) *platform_rc = -9;
            return WorkspaceManager::ReleaseOutcome::StillMapped;
        }
        live_bytes.erase(base);
        return WorkspaceManager::ReleaseOutcome::Freed;
    }

    bool fail_next_acquire{false};
    void *fail_release_of{nullptr};
    // The unmap half of the pair: the range stays mapped, so the bytes are
    // never freed and the block can never be offered again.
    void *keep_mapped_of{nullptr};
    // The next acquire returns exactly this address, once.
    void *next_forced{nullptr};
    int acquire_calls{0};
    std::vector<void *> released;
    std::map<void *, size_t> live_bytes;

private:
    uintptr_t next_{0x100000};
};

// The facts an ordinary launched run reports, in the order its phases produce
// them. Split so a case can stop partway and assert what that leaves.
void report_launched_and_drained(WorkspaceManager &m, const WorkspaceManager::Run &run) {
    m.note_run_fact(run, WorkspaceManager::RunFact::Launched);
    m.note_run_fact(run, WorkspaceManager::RunFact::DrainAttempted);
    m.note_run_fact(run, WorkspaceManager::RunFact::DrainProvedComplete);
}

void report_host_side_done(WorkspaceManager &m, const WorkspaceManager::Run &run) {
    m.note_run_fact(run, WorkspaceManager::RunFact::BindingsReleased);
}

constexpr uint64_t kBudget = 1u << 20;

static void *reuse_execution_input(WorkspaceManager &manager, const WorkspaceManager::Run &run, size_t bytes) {
    WorkspaceManager::RegionKey source;
    return manager.reuse_staging(WorkspaceManager::execution_input_region(), run, bytes, source, [](uint32_t, void *) {
        return false;
    });
}

TEST(WorkspaceManager, DisabledUntilAFiniteBudgetIsLatched) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    EXPECT_FALSE(m.enabled());
    // Nothing is served and nothing is charged while off, which is what keeps
    // an unconfigured context on the path it always had.
    EXPECT_EQ(m.acquire(WorkspaceManager::staging_region(0), run, 4096), nullptr);
    EXPECT_EQ(backend.acquire_calls, 0);
    SimplerWorkspaceReport report{};
    EXPECT_FALSE(m.report(&report));

    EXPECT_FALSE(m.limit_enforced());
    EXPECT_FALSE(m.set_limit(kBudget));  // a limit needs management first
    EXPECT_TRUE(m.configure(backend.ops()));
    EXPECT_TRUE(m.enabled());
    EXPECT_FALSE(m.configure(backend.ops()));  // latched once
    EXPECT_FALSE(m.set_limit(0));              // a zero budget is not a budget
    EXPECT_TRUE(m.set_limit(kBudget));
    EXPECT_TRUE(m.limit_enforced());
    EXPECT_FALSE(m.set_limit(kBudget));  // latched once
}

TEST(WorkspaceManager, ReuseNeedsBothCapacityAndNoRemainingConsumer) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    auto third = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));

    void *first = m.acquire(WorkspaceManager::staging_region(0), run, 4096);
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(backend.acquire_calls, 1);

    // Same slot, a request the block fits — but the first run has reported nothing, so
    // its contents may still be read and the block is not reusable.
    void *while_held = m.acquire(WorkspaceManager::staging_region(0), peer, 2048);
    EXPECT_NE(while_held, first);
    EXPECT_EQ(backend.acquire_calls, 2);

    // Retire both runs, and the first block becomes reusable at its capacity.
    report_launched_and_drained(m, run);
    report_host_side_done(m, run);
    report_launched_and_drained(m, peer);
    report_host_side_done(m, peer);
    void *reused = m.acquire(WorkspaceManager::staging_region(0), third, 2048);
    EXPECT_TRUE(reused == first || reused == while_held);
    EXPECT_EQ(backend.acquire_calls, 2);  // nothing new was allocated
}

TEST(WorkspaceManager, SameSlotReadersKeepIndependentProofsWhenObservationLags) {
    FakeBackend backend;
    WorkspaceManager manager;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(manager.configure(backend.ops()));
    const auto region = WorkspaceManager::staging_region(0);
    void *first = manager.acquire(region, run, 4096);
    void *second = manager.acquire(region, peer, 4096);
    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);
    report_launched_and_drained(manager, run);
    manager.note_run_fact(peer, WorkspaceManager::RunFact::Launched);
    report_host_side_done(manager, run);
    manager.note_run_fact(run, WorkspaceManager::RunFact::ContextDestroyed);
    EXPECT_EQ(manager.block_state(first), WorkspaceManager::BlockState::ProvenUnused);
    EXPECT_EQ(manager.block_state(second), WorkspaceManager::BlockState::Referenced);
    EXPECT_EQ(manager.live_drainable_consumers(), 1u);
}

TEST(WorkspaceManager, ScratchAndStagingRetireTogetherAfterDrainAndBindingRelease) {
    FakeBackend backend;
    WorkspaceManager manager;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    auto third = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(manager.configure(backend.ops()));
    ASSERT_TRUE(manager.set_limit(12 * 1024));
    const auto input_region = WorkspaceManager::execution_input_region();
    void *input = manager.acquire(input_region, run, 4096);
    ASSERT_NE(input, nullptr);
    void *output = manager.acquire(WorkspaceManager::staging_region(0), run, 1024);
    ASSERT_NE(output, nullptr);

    void *scratch =
        manager.acquire(WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap), run, 1024);
    ASSERT_NE(scratch, nullptr);

    manager.note_run_fact(run, WorkspaceManager::RunFact::Launched);
    EXPECT_EQ(reuse_execution_input(manager, peer, 4096), nullptr);
    manager.note_run_fact(run, WorkspaceManager::RunFact::DrainProvedComplete);
    for (void *block : {scratch, input, output})
        EXPECT_EQ(manager.block_state(block), WorkspaceManager::BlockState::Referenced);
    EXPECT_EQ(reuse_execution_input(manager, peer, 4096), nullptr);
    report_host_side_done(manager, run);
    for (void *block : {scratch, input, output})
        EXPECT_EQ(manager.block_state(block), WorkspaceManager::BlockState::ProvenUnused);

    // Cancelling a new input reservation can fund growth without disturbing
    // an independent consumer of the old output block.
    EXPECT_EQ(reuse_execution_input(manager, peer, 4096), input);
    ASSERT_TRUE(manager.reference(output, third));
    const auto other = WorkspaceManager::arena_region(1, WorkspaceManager::ArenaRegion::GmHeap);
    EXPECT_EQ(manager.acquire(other, third, 10 * 1024), nullptr);
    manager.release_unsubmitted_attempt_refs(peer, false);
    EXPECT_NE(manager.acquire(other, third, 10 * 1024), nullptr);
    EXPECT_FALSE(manager.owns(input));
    EXPECT_EQ(manager.block_state(output), WorkspaceManager::BlockState::Referenced);
}

TEST(WorkspaceManager, OverlappingSlotsKeepBothExecutionInputsAcrossRetirement) {
    FakeBackend backend;
    WorkspaceManager manager;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    auto third = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(manager.configure(backend.ops()));
    const auto inputs = WorkspaceManager::execution_input_region();
    void *first = manager.acquire(inputs, run, 4096);
    ASSERT_NE(first, nullptr);
    report_launched_and_drained(manager, run);
    report_host_side_done(manager, run);

    ASSERT_EQ(reuse_execution_input(manager, peer, 4096), first);
    ASSERT_EQ(reuse_execution_input(manager, third, 8192), nullptr);
    void *second = manager.acquire(inputs, third, 8192);
    ASSERT_NE(second, nullptr);
    ASSERT_NE(second, first);
    for (int i = 0; i < 8; ++i) {
        report_launched_and_drained(manager, peer);
        report_host_side_done(manager, peer);
        ASSERT_EQ(manager.reclaim_obsolete(), 0);
        peer = std::make_shared<WorkspaceRun>();
        EXPECT_EQ(reuse_execution_input(manager, peer, 4096), first);
        report_launched_and_drained(manager, third);
        report_host_side_done(manager, third);
        ASSERT_EQ(manager.reclaim_obsolete(), 0);
        third = std::make_shared<WorkspaceRun>();
        EXPECT_EQ(reuse_execution_input(manager, third, 8192), second);
    }
    EXPECT_EQ(backend.acquire_calls, 2);
    EXPECT_TRUE(backend.released.empty());
}

TEST(WorkspaceManager, SmallerRequestPreservesTheLargerIdleExecutionInput) {
    FakeBackend backend;
    WorkspaceManager manager;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    auto third = std::make_shared<WorkspaceRun>();
    auto fourth = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(manager.configure(backend.ops()));
    const auto inputs = WorkspaceManager::execution_input_region();
    void *large = manager.acquire(inputs, run, 8192);
    void *small = manager.acquire(inputs, peer, 4096);
    ASSERT_NE(large, nullptr);
    ASSERT_NE(small, nullptr);
    manager.release_unsubmitted_attempt_refs(run, false);
    manager.release_unsubmitted_attempt_refs(peer, false);
    EXPECT_EQ(reuse_execution_input(manager, third, 3072), small);
    EXPECT_EQ(reuse_execution_input(manager, fourth, 8192), large);
    EXPECT_EQ(backend.acquire_calls, 2);
}

TEST(WorkspaceManager, IdleInputSizesStayReusableUntilTheBudgetNeedsTheirSpace) {
    FakeBackend backend;
    WorkspaceManager manager;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    auto third = std::make_shared<WorkspaceRun>();
    auto fourth = std::make_shared<WorkspaceRun>();
    auto fifth = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(manager.configure(backend.ops()));
    ASSERT_TRUE(manager.set_limit(12 * 1024));
    const auto inputs = WorkspaceManager::execution_input_region();
    void *small = manager.acquire(inputs, run, 4096);
    ASSERT_NE(small, nullptr);
    manager.release_unsubmitted_attempt_refs(run, false);
    void *large = manager.acquire(inputs, peer, 8192);
    ASSERT_NE(large, nullptr);
    manager.release_unsubmitted_attempt_refs(peer, false);
    ASSERT_EQ(manager.reclaim_obsolete(), 0);
    EXPECT_TRUE(backend.released.empty());
    EXPECT_EQ(reuse_execution_input(manager, third, 4096), small);
    EXPECT_EQ(reuse_execution_input(manager, fourth, 8192), large);

    manager.release_unsubmitted_attempt_refs(third, false);
    manager.release_unsubmitted_attempt_refs(fourth, false);
    ASSERT_NE(manager.acquire(inputs, fifth, 12 * 1024), nullptr);
    EXPECT_EQ(backend.released.size(), 2u);
    EXPECT_EQ(manager.reserved_bytes(), 12u * 1024);
}

TEST(WorkspaceManager, PressureReclaimsSupersededOutputOnlyAfterItsLastReader) {
    FakeBackend backend;
    WorkspaceManager manager;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(manager.configure(backend.ops()));
    const auto region = WorkspaceManager::staging_region(0);
    void *old_output = manager.acquire(region, run, 4096);
    ASSERT_NE(old_output, nullptr);
    void *current_output = manager.acquire(region, peer, 8192);
    ASSERT_NE(current_output, nullptr);
    manager.note_published(region, current_output);
    ASSERT_TRUE(manager.release_ref(current_output, peer));

    size_t freed = 0;
    ASSERT_EQ(manager.reclaim_unused_staging(freed), 0);
    EXPECT_EQ(freed, 0u);
    auto readback = manager.retain_backing(old_output);
    ASSERT_TRUE(readback);
    ASSERT_TRUE(manager.release_ref(old_output, run));
    ASSERT_EQ(manager.reclaim_unused_staging(freed), 0);
    EXPECT_EQ(freed, 0u);
    readback.reset();
    ASSERT_EQ(manager.reclaim_unused_staging(freed), 0);
    EXPECT_EQ(freed, 4096u);
    EXPECT_EQ(backend.released, std::vector<void *>({old_output}));
    EXPECT_TRUE(manager.owns(current_output));
}

TEST(WorkspaceManager, PhysicalPressureOnlyReclaimsExecutionInputsWithNoConsumers) {
    FakeBackend backend;
    WorkspaceManager manager;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    auto third = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(manager.configure(backend.ops()));
    const auto inputs = WorkspaceManager::execution_input_region();
    void *saved = manager.acquire(inputs, run, 4096);
    void *held = manager.acquire(inputs, peer, 4096);
    void *idle = manager.acquire(inputs, third, 4096);
    void *staging = manager.acquire(WorkspaceManager::staging_region(0), third, 4096);
    ASSERT_NE(saved, nullptr);
    ASSERT_NE(held, nullptr);
    ASSERT_NE(idle, nullptr);
    ASSERT_NE(staging, nullptr);
    manager.release_unsubmitted_attempt_refs(run, true);
    auto lease = manager.retain_backing(held);
    ASSERT_TRUE(lease);
    manager.release_unsubmitted_attempt_refs(peer, false);
    manager.release_unsubmitted_attempt_refs(third, false);
    size_t freed = 0;
    EXPECT_EQ(manager.reclaim_unused_staging(freed), 0);
    EXPECT_EQ(freed, 4096u);
    EXPECT_EQ(backend.released, std::vector<void *>({idle}));
    EXPECT_EQ(manager.reclaim_unused_staging(freed), 0);
    EXPECT_EQ(freed, 0u);
    EXPECT_TRUE(manager.holds_references(run));
    lease.reset();
    backend.fail_release_of = held;
    EXPECT_EQ(manager.reclaim_unused_staging(freed), -7);
    EXPECT_EQ(manager.block_state(held), WorkspaceManager::BlockState::ReleaseUnconfirmed);
    EXPECT_EQ(backend.released, std::vector<void *>({idle, held}));
}

TEST(WorkspaceManager, PressureReleasesOnlyIdleRetainedStagingAndClearsTheAliasEvenOnError) {
    for (bool fail_release : {false, true}) {
        FakeBackend backend;
        WorkspaceManager manager;
        auto run = std::make_shared<WorkspaceRun>();
        ASSERT_TRUE(manager.configure(backend.ops()));
        size_t capacity = 4096;
        void *alias = manager.acquire(WorkspaceManager::staging_region(0), run, capacity);
        ASSERT_NE(alias, nullptr);
        void *base = alias;
        EXPECT_FALSE(manager.release_idle_staging(0, alias, capacity).has_value());
        auto saved = manager.retain_backing(base);
        ASSERT_TRUE(saved);
        ASSERT_TRUE(manager.release_ref(base, run));
        EXPECT_FALSE(manager.release_idle_staging(0, alias, capacity).has_value());
        saved.reset();
        EXPECT_FALSE(manager.release_idle_staging(1, alias, capacity).has_value());
        ASSERT_EQ(alias, base);
        ASSERT_EQ(capacity, 4096u);
        if (fail_release) backend.fail_release_of = base;
        EXPECT_EQ(manager.release_idle_staging(0, alias, capacity), fail_release ? -7 : 0);
        EXPECT_EQ(alias, nullptr);
        EXPECT_EQ(capacity, 0u);
        EXPECT_EQ(backend.released, std::vector<void *>({base}));
        EXPECT_EQ(manager.reserved_bytes(), fail_release ? 4096u : 0u);
        if (fail_release) EXPECT_EQ(manager.block_state(base), WorkspaceManager::BlockState::ReleaseUnconfirmed);
    }
}

TEST(WorkspaceManager, ADrainThatDidNotProveCompletionDoesNotRetire) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));
    void *block = m.acquire(WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap), run, 4096);
    ASSERT_NE(block, nullptr);

    // Releasing bindings does not prove that an attempted drain completed.
    m.note_run_fact(run, WorkspaceManager::RunFact::Launched);
    m.note_run_fact(run, WorkspaceManager::RunFact::DrainAttempted);
    report_host_side_done(m, run);
    EXPECT_EQ(m.block_state(block), WorkspaceManager::BlockState::Referenced);

    m.note_run_fact(run, WorkspaceManager::RunFact::DrainProvedComplete);
    EXPECT_EQ(m.block_state(block), WorkspaceManager::BlockState::ProvenUnused);
}

TEST(WorkspaceManager, ARunThatSubmittedNothingRetiresWithoutADrain) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));
    void *block = m.acquire(WorkspaceManager::staging_region(1), run, 4096);
    ASSERT_NE(block, nullptr);

    // A prepare that failed, or a run cancelled before launch: no device
    // consumer ever existed, so demanding a drain would demand one that cannot
    // happen. The host-side facts still have to arrive.
    m.note_run_fact(run, WorkspaceManager::RunFact::NoDeviceSubmission);
    EXPECT_EQ(m.block_state(block), WorkspaceManager::BlockState::Referenced);
    EXPECT_EQ(m.live_drainable_consumers(), 1u);  // its host facts are still outstanding
    report_host_side_done(m, run);
    EXPECT_EQ(m.block_state(block), WorkspaceManager::BlockState::ProvenUnused);
    EXPECT_EQ(m.live_drainable_consumers(), 0u);
}

TEST(WorkspaceManager, ThreeRetainedGenerationsAllStayAccountedFor) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    auto third = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));

    // One region growing across three runs whose earlier consumers never
    // retire: every generation stays charged and none is dropped from the
    // ledger, which is what a fixed two-entry list would have lost.
    void *g1 = m.acquire(WorkspaceManager::staging_region(0), run, 1024);
    void *g2 = m.acquire(WorkspaceManager::staging_region(0), peer, 2048);
    void *g3 = m.acquire(WorkspaceManager::staging_region(0), third, 4096);
    ASSERT_NE(g1, nullptr);
    ASSERT_NE(g2, nullptr);
    ASSERT_NE(g3, nullptr);
    EXPECT_NE(g1, g2);
    EXPECT_NE(g2, g3);
    EXPECT_EQ(m.reserved_bytes(), 1024u + 2048u + 4096u);
    EXPECT_EQ(m.block_count(), 3u);

    SimplerWorkspaceReport report{};
    ASSERT_TRUE(m.report(&report));
    EXPECT_EQ(report.blocks_published, 3u);
    EXPECT_EQ(report.coverage_is_partial, 1u);

    // Only the runs that reported everything release their hold.
    report_launched_and_drained(m, run);
    report_host_side_done(m, run);
    EXPECT_EQ(m.block_state(g1), WorkspaceManager::BlockState::ProvenUnused);
    EXPECT_EQ(m.block_state(g2), WorkspaceManager::BlockState::Referenced);
    EXPECT_EQ(m.block_state(g3), WorkspaceManager::BlockState::Referenced);
}

TEST(WorkspaceManager, AnOverBudgetRequestFailsAndChangesNothing) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(8192));
    void *held = m.acquire(WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap), run, 4096);
    ASSERT_NE(held, nullptr);
    const uint64_t charged = m.reserved_bytes();

    // A second generation would exceed the budget, and the first is still held,
    // so it cannot be reused to make room. The refusal leaves the published
    // address, its charge and the block count exactly as they were.
    EXPECT_EQ(m.acquire(WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap), peer, 8192), nullptr);
    EXPECT_EQ(m.reserved_bytes(), charged);
    EXPECT_EQ(m.block_count(), 1u);
    EXPECT_EQ(m.block_state(held), WorkspaceManager::BlockState::Referenced);
    EXPECT_EQ(backend.acquire_calls, 1);  // the device was never asked
}

TEST(WorkspaceManager, ADeviceAllocationFailureLeavesPublishedStateIntact) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));
    void *held = m.acquire(WorkspaceManager::staging_region(0), run, 4096);
    ASSERT_NE(held, nullptr);
    const uint64_t charged = m.reserved_bytes();

    backend.fail_next_acquire = true;
    EXPECT_EQ(m.acquire(WorkspaceManager::staging_region(0), peer, 8192), nullptr);
    EXPECT_EQ(m.reserved_bytes(), charged);
    EXPECT_EQ(m.block_count(), 1u);
    EXPECT_EQ(m.block_bytes(held), 4096u);
}

TEST(WorkspaceManager, AFailedReleaseKeepsItsOwnerAndItsCharge) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));
    void *block = m.acquire(WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap), run, 4096);
    ASSERT_NE(block, nullptr);
    report_launched_and_drained(m, run);
    report_host_side_done(m, run);

    backend.fail_release_of = block;
    EXPECT_NE(m.release_unreferenced(), 0);
    // Not reported as released, not dropped: the block keeps its owner and its
    // bytes keep their charge.
    EXPECT_EQ(m.block_state(block), WorkspaceManager::BlockState::ReleaseUnconfirmed);
    EXPECT_TRUE(m.owns(block));
    EXPECT_EQ(m.reserved_bytes(), 4096u);
    SimplerWorkspaceReport report{};
    ASSERT_TRUE(m.report(&report));
    EXPECT_EQ(report.release_unconfirmed_blocks, 1u);
    EXPECT_EQ(report.proof_unavailable, 1u);
}

TEST(WorkspaceManager, ASuccessfulReleaseDropsItsChargeAndIsNotReused) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));
    void *block = m.acquire(WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap), run, 4096);
    ASSERT_NE(block, nullptr);
    report_launched_and_drained(m, run);
    report_host_side_done(m, run);

    EXPECT_EQ(m.release_unreferenced(), 0);
    EXPECT_EQ(m.reserved_bytes(), 0u);
    EXPECT_FALSE(m.owns(block));
    EXPECT_FALSE(m.must_keep(block));
}

TEST(WorkspaceManager, ADestroyedContextQuarantinesTheWholeBlockItHeld) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));
    void *block = m.acquire(WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap), run, 4096);
    ASSERT_NE(block, nullptr);

    // The run owned device work, its drain never proved anything, and its
    // context is gone: no further fact can arrive, so the block is excluded
    // from every release path instead of being refused on forever.
    m.note_run_fact(run, WorkspaceManager::RunFact::Launched);
    m.note_run_fact(run, WorkspaceManager::RunFact::DrainAttempted);
    m.note_run_fact(run, WorkspaceManager::RunFact::ContextDestroyed);

    EXPECT_EQ(m.block_state(block), WorkspaceManager::BlockState::Quarantined);
    EXPECT_TRUE(m.must_keep(block));
    EXPECT_EQ(m.live_drainable_consumers(), 0u);  // a refusal here would never clear
    EXPECT_EQ(m.release_unreferenced(), 0);
    EXPECT_TRUE(backend.released.empty());  // never individually released

    // Nor reused: the contents behind it may still be written.
    void *again = m.acquire(WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap), peer, 1024);
    EXPECT_NE(again, block);

    SimplerWorkspaceReport report{};
    ASSERT_TRUE(m.report(&report));
    EXPECT_EQ(report.quarantined_blocks, 1u);
    EXPECT_EQ(report.proof_unavailable, 1u);
}

TEST(WorkspaceManager, ALiveDrainableConsumerIsCountedAndClearsOnRetirement) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));
    void *block = m.acquire(WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap), run, 4096);
    ASSERT_NE(block, nullptr);

    // Holds a reference with facts still outstanding: exactly the state a
    // caller can resolve by finalizing the run, which is why a teardown
    // refusal on it is a refusal the caller can act on.
    m.note_run_fact(run, WorkspaceManager::RunFact::Launched);
    EXPECT_EQ(m.live_drainable_consumers(), 1u);
    SimplerWorkspaceReport report{};
    ASSERT_TRUE(m.report(&report));
    EXPECT_EQ(report.live_blocked, 1u);

    // A drain that has been entered, and even one that proved the device side
    // finished, still leaves the host consumers to report: the run keeps
    // counting until every fact its retirement needs has arrived.
    m.note_run_fact(run, WorkspaceManager::RunFact::DrainAttempted);
    EXPECT_EQ(m.live_drainable_consumers(), 1u);
    m.note_run_fact(run, WorkspaceManager::RunFact::DrainProvedComplete);
    EXPECT_EQ(m.live_drainable_consumers(), 1u);
    report_host_side_done(m, run);
    EXPECT_EQ(m.live_drainable_consumers(), 0u);
    EXPECT_EQ(m.block_state(block), WorkspaceManager::BlockState::ProvenUnused);
}

TEST(WorkspaceManager, TheSweepKeepsQuarantinedBlocksAndRecordsEveryOutcome) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));
    void *kept = m.acquire(WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap), run, 4096);
    void *freed = m.acquire(WorkspaceManager::staging_region(1), peer, 2048);
    ASSERT_NE(kept, nullptr);
    ASSERT_NE(freed, nullptr);
    m.note_run_fact(run, WorkspaceManager::RunFact::Launched);
    m.note_run_fact(run, WorkspaceManager::RunFact::DrainAttempted);
    m.note_run_fact(run, WorkspaceManager::RunFact::ContextDestroyed);

    EXPECT_TRUE(m.must_keep(kept));
    EXPECT_FALSE(m.must_keep(freed));

    // What the allocator's terminal sweep reports back, including an address
    // outside this ledger — which goes into the fixed aggregate rather than a
    // buffer built during cleanup.
    m.note_sweep_result(kept, 0, true);
    m.note_sweep_result(freed, 0, false);
    m.note_sweep_result(reinterpret_cast<void *>(0xdeadbeef), -3, false);

    SimplerWorkspaceReport report{};
    ASSERT_TRUE(m.report(&report));
    EXPECT_EQ(report.quarantined_blocks, 1u);
    EXPECT_EQ(report.foreign_release_failures, 1u);
    EXPECT_EQ(report.last_foreign_release_rc, -3);
}

TEST(WorkspaceManager, ARetainedMappingIsAccountedSeparately) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));
    void *block = m.acquire(WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap), run, 4096);
    ASSERT_NE(block, nullptr);
    m.note_run_fact(run, WorkspaceManager::RunFact::Launched);
    m.note_run_fact(run, WorkspaceManager::RunFact::DrainAttempted);
    m.note_run_fact(run, WorkspaceManager::RunFact::ContextDestroyed);

    m.note_mapping_retained(block, m.block_bytes(block));
    SimplerWorkspaceReport report{};
    ASSERT_TRUE(m.report(&report));
    EXPECT_EQ(report.quarantined_mapped_bytes, 4096u);
}

TEST(WorkspaceManager, ClosedAdmissionServesNoNewRequest) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));
    // A drain still admits the work already accepted, which is what lets an
    // in-progress prepare finish; a closed manager admits nothing.
    m.enter_drain_only();
    EXPECT_NE(m.acquire(WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap), run, 1024), nullptr);
    m.enter_closed();
    EXPECT_EQ(m.acquire(WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap), peer, 1024), nullptr);
}

TEST(WorkspaceManager, TheReportNamesItsOwnCoverageAsPartial) {
    FakeBackend backend;
    WorkspaceManager m;
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));
    SimplerWorkspaceReport report{};
    ASSERT_TRUE(m.report(&report));
    // The one field that stops a reader treating limit_bytes as a device-wide
    // ceiling: external tensors, results, diagnostics, code and provider
    // memory are all outside this budget.
    EXPECT_EQ(report.coverage_is_partial, 1u);
    EXPECT_EQ(report.budget_enforced, 1u);
    EXPECT_EQ(report.limit_bytes, kBudget);
    EXPECT_EQ(report.schema, static_cast<uint32_t>(WORKSPACE_REPORT_SCHEMA));
}

// --- Regressions for the corrections the exact-head review asked for ---

TEST(WorkspaceManagerOwnership, AReleasedBlockIsNeverHandedOutAgain) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));
    const WorkspaceManager::RegionKey region = WorkspaceManager::staging_region(0);

    void *first = m.acquire(region, run, 4096);
    ASSERT_NE(first, nullptr);
    report_launched_and_drained(m, run);
    report_host_side_done(m, run);
    ASSERT_EQ(m.release_unreferenced(), 0);
    ASSERT_EQ(backend.released.size(), 1u);

    // The address belongs to the platform again, so the record is history: a
    // matching request must allocate rather than hand back freed memory.
    void *second = m.acquire(region, peer, 4096);
    ASSERT_NE(second, nullptr);
    EXPECT_NE(second, first);
    EXPECT_EQ(backend.acquire_calls, 2);
    EXPECT_EQ(m.reserved_bytes(), 4096u);
}

TEST(WorkspaceManagerOwnership, OneRegionsBlockIsNeverGivenToAnother) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));
    const WorkspaceManager::RegionKey heap = WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap);
    const WorkspaceManager::RegionKey sm = WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmSm);

    void *heap_block = m.acquire(heap, run, 4096);
    void *sm_block = m.acquire(sm, run, 16384);
    ASSERT_NE(heap_block, nullptr);
    ASSERT_NE(sm_block, nullptr);
    report_launched_and_drained(m, run);
    report_host_side_done(m, run);

    // Run 2 needs a bigger heap and the same shared memory. The SM block now
    // has no reference and is large enough, so a pool keyed by domain alone
    // would hand it to the heap — while the SM region is still published at it,
    // leaving two live regions overlapping.
    void *grown_heap = m.acquire(heap, peer, 8192);
    ASSERT_NE(grown_heap, nullptr);
    EXPECT_NE(grown_heap, sm_block);
    EXPECT_NE(grown_heap, heap_block);
    // The unchanged SM region keeps the very block it is published at, and run
    // 2 registers as its consumer rather than being handed something else.
    EXPECT_TRUE(m.reference(sm_block, peer));
    EXPECT_EQ(m.block_bytes(sm_block), 16384u);
    EXPECT_EQ(m.block_state(sm_block), WorkspaceManager::BlockState::Referenced);
    // Three distinct blocks, so the two live regions cannot overlap.
    EXPECT_EQ(m.block_count(), 3u);
}

TEST(WorkspaceManagerOwnership, AReusedBlockRegistersItsNewConsumer) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));
    const WorkspaceManager::RegionKey region = WorkspaceManager::staging_region(0);

    void *block = m.acquire(region, run, 4096);
    ASSERT_NE(block, nullptr);
    report_launched_and_drained(m, run);
    report_host_side_done(m, run);
    ASSERT_EQ(m.block_state(block), WorkspaceManager::BlockState::ProvenUnused);

    // The second run's request fits, so it allocates nothing — but it is about
    // to read and write those bytes, so registering is what stops a later
    // growth from treating them as free.
    EXPECT_TRUE(m.reference(block, peer));
    EXPECT_EQ(m.block_state(block), WorkspaceManager::BlockState::Referenced);
    EXPECT_EQ(m.live_drainable_consumers(), 1u);

    report_launched_and_drained(m, peer);
    report_host_side_done(m, peer);
    EXPECT_EQ(m.block_state(block), WorkspaceManager::BlockState::ProvenUnused);
}

TEST(WorkspaceManagerOwnership, AQuarantinedBlockRefusesNewConsumers) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));
    void *block = m.acquire(WorkspaceManager::staging_region(0), run, 4096);
    ASSERT_NE(block, nullptr);
    m.note_run_fact(run, WorkspaceManager::RunFact::Launched);
    m.note_run_fact(run, WorkspaceManager::RunFact::DrainAttempted);
    m.note_run_fact(run, WorkspaceManager::RunFact::ContextDestroyed);
    ASSERT_TRUE(m.must_keep(block));

    // Registering a consumer of a block nobody can prove is finished would be
    // handing out the very bytes the quarantine exists to withhold.
    EXPECT_FALSE(m.reference(block, peer));
    EXPECT_EQ(m.block_state(block), WorkspaceManager::BlockState::Quarantined);
}

TEST(WorkspaceManagerAccounting, TheTerminalSweepMovesEveryChargeExactlyOnce) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    auto third = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));
    void *kept = m.acquire(WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap), run, 4096);
    void *freed = m.acquire(WorkspaceManager::staging_region(1), peer, 2048);
    void *unconfirmed = m.acquire(WorkspaceManager::staging_region(0), third, 1024);
    ASSERT_NE(kept, nullptr);
    ASSERT_NE(freed, nullptr);
    ASSERT_NE(unconfirmed, nullptr);
    ASSERT_EQ(m.reserved_bytes(), 4096u + 2048u + 1024u);

    m.note_run_fact(run, WorkspaceManager::RunFact::Launched);
    m.note_run_fact(run, WorkspaceManager::RunFact::DrainAttempted);
    m.note_run_fact(run, WorkspaceManager::RunFact::ContextDestroyed);
    ASSERT_TRUE(m.must_keep(kept));

    {
        WorkspaceManager::TerminalSweep sweep = m.begin_terminal_sweep();
        sweep.note_result(kept, 0, true);
        sweep.note_result(freed, 0, false);
        sweep.note_result(unconfirmed, -5, false);
    }

    SimplerWorkspaceReport report{};
    ASSERT_TRUE(m.report(&report));
    // Kept bytes move to relinquished, a successful free leaves the budget, and
    // a failed free stays charged — it was not reclaimed.
    EXPECT_EQ(report.relinquished_bytes, 4096u);
    EXPECT_EQ(report.reserved_bytes, 1024u);
    EXPECT_EQ(report.quarantined_blocks, 1u);
    EXPECT_EQ(report.release_unconfirmed_blocks, 1u);
    EXPECT_EQ(report.proof_unavailable, 1u);

    // A second close finds the same records and must not account again.
    {
        WorkspaceManager::TerminalSweep sweep = m.begin_terminal_sweep();
        sweep.note_result(kept, 0, true);
        sweep.note_result(freed, 0, false);
    }
    SimplerWorkspaceReport again{};
    ASSERT_TRUE(m.report(&again));
    EXPECT_EQ(again.relinquished_bytes, 4096u);
    EXPECT_EQ(again.reserved_bytes, 1024u);
}

TEST(WorkspaceManagerAccounting, AnOrdinaryReleaseIsNotCountedTwiceByTheSweep) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));
    void *block = m.acquire(WorkspaceManager::staging_region(0), run, 4096);
    ASSERT_NE(block, nullptr);
    report_launched_and_drained(m, run);
    report_host_side_done(m, run);
    ASSERT_EQ(m.release_unreferenced(), 0);
    ASSERT_EQ(m.reserved_bytes(), 0u);

    {
        WorkspaceManager::TerminalSweep sweep = m.begin_terminal_sweep();
        sweep.note_result(block, 0, false);
    }
    SimplerWorkspaceReport report{};
    ASSERT_TRUE(m.report(&report));
    EXPECT_EQ(report.reserved_bytes, 0u);
    EXPECT_EQ(report.relinquished_bytes, 0u);
}

TEST(WorkspaceManagerOwnership, ARunIsLiveFromItsFirstReferenceUntilItRetires) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));
    void *block = m.acquire(WorkspaceManager::staging_region(0), run, 4096);
    ASSERT_NE(block, nullptr);

    // Prepared and holding workspace, with no launch reported yet: a close here
    // must still see it, because its bytes are already named by a plan.
    EXPECT_EQ(m.live_drainable_consumers(), 1u);
    m.note_run_fact(run, WorkspaceManager::RunFact::Launched);
    EXPECT_EQ(m.live_drainable_consumers(), 1u);
    m.note_run_fact(run, WorkspaceManager::RunFact::DrainAttempted);
    m.note_run_fact(run, WorkspaceManager::RunFact::DrainProvedComplete);
    // Device side proved, host side not: still live.
    EXPECT_EQ(m.live_drainable_consumers(), 1u);
    m.note_run_fact(run, WorkspaceManager::RunFact::BindingsReleased);
    EXPECT_EQ(m.live_drainable_consumers(), 0u);
}

TEST(WorkspaceManagerOwnership, ALaunchedRunKeepsThatFactAgainstALateNoSubmission) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));
    void *block = m.acquire(WorkspaceManager::staging_region(0), run, 4096);
    ASSERT_NE(block, nullptr);

    // The launch reported ownership; a partial unwind can then leave the
    // caller's pointer null, and finalize would report "never submitted". That
    // must not retire a run whose device work was real.
    m.note_run_fact(run, WorkspaceManager::RunFact::Launched);
    m.note_run_fact(run, WorkspaceManager::RunFact::NoDeviceSubmission);
    report_host_side_done(m, run);
    EXPECT_EQ(m.block_state(block), WorkspaceManager::BlockState::Referenced);
    EXPECT_EQ(m.live_drainable_consumers(), 1u);

    m.note_run_fact(run, WorkspaceManager::RunFact::DrainAttempted);
    m.note_run_fact(run, WorkspaceManager::RunFact::DrainProvedComplete);
    EXPECT_EQ(m.block_state(block), WorkspaceManager::BlockState::ProvenUnused);
}

// One region's generations under a finite budget, sized so the arithmetic of a
// reclaim is visible: 1 + 2 fits, 1 + 2 + 4 does not, and 2 + 4 does.
constexpr uint64_t kSixMiB = 6u << 20;
constexpr size_t kOneMiB = 1u << 20;
constexpr size_t kTwoMiB = 2u << 20;
constexpr size_t kFourMiB = 4u << 20;

void retire(WorkspaceManager &m, const WorkspaceManager::Run &run) {
    report_launched_and_drained(m, run);
    report_host_side_done(m, run);
}

TEST(WorkspaceManagerLifecycle, PreparedBackingSurvivesRunRetirementAndBlocksReuseAndSweep) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    const auto region = WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::RuntimePool);
    void *first = m.acquire(region, run, 4096);
    ASSERT_NE(first, nullptr);
    auto held = m.retain_backing(first);
    ASSERT_NE(held, nullptr);
    retire(m, run);
    m.note_run_fact(run, WorkspaceManager::RunFact::ContextDestroyed);
    EXPECT_TRUE(m.must_keep(first));
    EXPECT_EQ(m.block_state(first), WorkspaceManager::BlockState::Referenced);
    {
        auto sweep = m.begin_terminal_sweep();
        EXPECT_TRUE(sweep.must_keep(first));
    }
    EXPECT_FALSE(m.idle_backing(first));
    void *next = m.acquire(region, peer, 4096);
    ASSERT_NE(next, nullptr);
    EXPECT_NE(next, first);
    m.note_published(region, next);
    ASSERT_EQ(m.reclaim_obsolete(), 0);
    ASSERT_EQ(m.release_unreferenced(), 0);
    EXPECT_EQ(backend.live_bytes.count(first), 1U);
    held.reset();
    EXPECT_FALSE(m.must_keep(first));
    ASSERT_EQ(m.reclaim_obsolete(), 0);
    EXPECT_EQ(backend.live_bytes.count(first), 0U);
}

TEST(WorkspaceManagerLifecycle, TheContextsOwnBackingIsNoConsumerACloseMustWaitFor) {
    FakeBackend backend;
    WorkspaceManager m;
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));
    const WorkspaceManager::RegionKey region =
        WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::RuntimePool);

    // The eager device initialization allocates before any run exists, so its
    // requests carry no run reference.
    void *block = m.acquire(region, nullptr, 4096);
    ASSERT_NE(block, nullptr);
    m.note_published(region, block);

    // No run can ever report this identity finished, so counting it as a
    // consumer would refuse every close for the life of the context.
    EXPECT_EQ(m.live_drainable_consumers(), 0u);
    SimplerWorkspaceReport report{};
    ASSERT_TRUE(m.report(&report));
    EXPECT_EQ(report.live_blocked, 0u);
    EXPECT_EQ(report.blocks_published, 1u);

    // And it is the context's to release when the context tears down.
    EXPECT_EQ(m.release_unreferenced(), 0);
    EXPECT_EQ(backend.released, std::vector<void *>{block});
    EXPECT_EQ(m.reserved_bytes(), 0u);
}

TEST(WorkspaceManagerLifecycle, EveryGrantedRunResourceSetMayHoldAConsumerOfOneBlock) {
    // Even a shared block with many readers stays live until its last reader retires.
    constexpr uint32_t kGranted = 9;
    FakeBackend backend;
    WorkspaceManager m;
    ASSERT_TRUE(m.grant_is_replaceable());
    std::vector<WorkspaceManager::Run> consumers(kGranted);
    for (auto &consumer : consumers)
        consumer = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));
    const WorkspaceManager::RegionKey region = WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap);
    void *block = m.acquire(region, consumers[0], 4096);
    ASSERT_NE(block, nullptr);
    m.note_published(region, block);

    const uint32_t last_slot = kGranted - 1;
    for (uint32_t slot = 1; slot <= last_slot; ++slot) {
        ASSERT_TRUE(m.reference(block, consumers[slot])) << "slot " << slot << " could not reference the block";
    }
    for (uint32_t slot = 0; slot <= last_slot; ++slot) {
        m.note_run_fact(consumers[slot], WorkspaceManager::RunFact::Launched);
    }
    EXPECT_EQ(m.live_drainable_consumers(), kGranted);

    for (uint32_t slot = 0; slot < last_slot; ++slot) {
        retire(m, consumers[slot]);
        EXPECT_EQ(m.live_drainable_consumers(), last_slot - slot);
        EXPECT_EQ(m.block_state(block), WorkspaceManager::BlockState::Referenced)
            << "the block was proved unused while slot " << (slot + 1) << " still held it";
    }

    retire(m, consumers[last_slot]);
    EXPECT_EQ(m.live_drainable_consumers(), 0u);
    EXPECT_EQ(m.block_state(block), WorkspaceManager::BlockState::ProvenUnused);
}

TEST(WorkspaceManagerLifecycle, ARunOnTheContextsBackingLeavesNothingBehindWhenItRetires) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kBudget));
    const WorkspaceManager::RegionKey region = WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap);

    void *block = m.acquire(region, nullptr, 4096);
    ASSERT_NE(block, nullptr);
    m.note_published(region, block);

    // A run whose request that block already covers registers against it and is
    // then the only consumer a close has to wait for.
    ASSERT_TRUE(m.reference(block, run));
    EXPECT_EQ(m.live_drainable_consumers(), 1u);
    retire(m, run);
    EXPECT_EQ(m.live_drainable_consumers(), 0u);
    EXPECT_EQ(m.block_state(block), WorkspaceManager::BlockState::ProvenUnused);
    EXPECT_EQ(backend.acquire_calls, 1);

    // A second run over the same block leaves the same state behind.
    ASSERT_TRUE(m.reference(block, peer));
    EXPECT_EQ(m.live_drainable_consumers(), 1u);
    retire(m, peer);
    EXPECT_EQ(m.live_drainable_consumers(), 0u);

    EXPECT_EQ(m.release_unreferenced(), 0);
    EXPECT_EQ(m.reserved_bytes(), 0u);
}

TEST(WorkspaceManagerBudget, GrowthReclaimsAnObsoleteGenerationRatherThanRefusing) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    auto third = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kSixMiB));
    const WorkspaceManager::RegionKey region = WorkspaceManager::staging_region(0);

    void *first = m.acquire(region, run, kOneMiB);
    ASSERT_NE(first, nullptr);
    m.note_published(region, first);
    retire(m, run);

    // The region republishes bigger, which makes the 1 MiB generation obsolete:
    // nothing names it and nothing can come to name it again.
    void *second = m.acquire(region, peer, kTwoMiB);
    ASSERT_NE(second, first);
    m.note_published(region, second);
    retire(m, peer);
    EXPECT_EQ(m.reserved_bytes(), kOneMiB + kTwoMiB);

    // 3 MiB charged and 4 MiB asked for exceeds the budget, and refusing here
    // would be wrong: the obsolete 1 MiB is reclaimable, and 2 + 4 fits.
    void *grown = m.acquire(region, third, kFourMiB);
    ASSERT_NE(grown, nullptr);
    EXPECT_EQ(m.reserved_bytes(), kTwoMiB + kFourMiB);
    EXPECT_EQ(backend.released, std::vector<void *>{first});
    // The generation the region is published at was not touched to fund it.
    EXPECT_EQ(m.block_bytes(second), kTwoMiB);
    EXPECT_TRUE(m.owns(second));
}

TEST(WorkspaceManagerBudget, GrowthNeverReclaimsTheAddressAFailedPlanPreserved) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    auto third = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kSixMiB));
    const WorkspaceManager::RegionKey region = WorkspaceManager::staging_region(0);

    void *published = m.acquire(region, run, kOneMiB);
    ASSERT_NE(published, nullptr);
    m.note_published(region, published);
    retire(m, run);

    // A plan that took a bigger block and then failed before publication. The
    // region still uses the old address, which is therefore still current.
    void *abandoned = m.acquire(region, peer, kTwoMiB);
    ASSERT_NE(abandoned, nullptr);
    retire(m, peer);
    EXPECT_EQ(m.reserved_bytes(), kOneMiB + kTwoMiB);

    // Until the plan's abort is reported, this manager cannot tell the two
    // apart: both are current, so neither funds the request. That is the state
    // between the two events, not a resting state — the block is still charged
    // because nothing has yet said the staging ended.
    EXPECT_EQ(m.acquire(region, third, kFourMiB), nullptr);
    EXPECT_TRUE(backend.released.empty());
    EXPECT_EQ(m.reserved_bytes(), kOneMiB + kTwoMiB);

    // The abort ends that claim, and only that one. The published address is
    // the one a failure has to preserve, so it is still current and still
    // unreclaimable; the abandoned block is now the obsolete generation the
    // request may reclaim.
    EXPECT_TRUE(m.note_unpublished(abandoned));
    void *grown = m.acquire(region, third, kFourMiB);
    ASSERT_NE(grown, nullptr);
    EXPECT_EQ(backend.released, std::vector<void *>{abandoned});
    EXPECT_EQ(m.reserved_bytes(), kOneMiB + kFourMiB);
    EXPECT_TRUE(m.owns(published));
    EXPECT_EQ(m.block_bytes(published), kOneMiB);
}

TEST(WorkspaceManagerBudget, AnIdleCurrentBackingIsNotEvictableForAnotherRegion) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kSixMiB));
    const WorkspaceManager::RegionKey heap = WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap);
    const WorkspaceManager::RegionKey sm = WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmSm);

    void *heap_block = m.acquire(heap, run, kFourMiB);
    ASSERT_NE(heap_block, nullptr);
    m.note_published(heap, heap_block);
    retire(m, run);
    // Idle, not abandoned: no run holds it, and the heap is published at it.
    EXPECT_EQ(m.block_state(heap_block), WorkspaceManager::BlockState::ProvenUnused);

    EXPECT_EQ(m.acquire(sm, peer, kFourMiB), nullptr);
    EXPECT_TRUE(backend.released.empty());
    EXPECT_EQ(m.reserved_bytes(), kFourMiB);
    EXPECT_TRUE(m.owns(heap_block));
}

TEST(WorkspaceManagerOwnership, AnUnmappableBlockIsKeptRatherThanFreedUnderItsMapping) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kSixMiB));
    const WorkspaceManager::RegionKey region = WorkspaceManager::staging_region(0);

    void *mapped = m.acquire(region, run, kOneMiB);
    ASSERT_NE(mapped, nullptr);
    m.note_published(region, mapped);
    retire(m, run);

    // The unmap failed, so a host address still covers this whole allocation.
    // Releasing the bytes would hand that range to the next allocation.
    EXPECT_TRUE(m.note_mapping_unregister_failed(mapped));
    EXPECT_EQ(m.block_state(mapped), WorkspaceManager::BlockState::Quarantined);
    EXPECT_TRUE(m.must_keep(mapped));
    EXPECT_FALSE(m.note_mapping_unregister_failed(reinterpret_cast<void *>(0xdead)));

    SimplerWorkspaceReport report{};
    ASSERT_TRUE(m.report(&report));
    EXPECT_EQ(report.quarantined_blocks, 1u);
    EXPECT_EQ(report.quarantined_mapped_bytes, kOneMiB);
    EXPECT_EQ(report.proof_unavailable, 1u);

    // Not by an ordinary release: a block a host address still covers is
    // excluded from every release path.
    EXPECT_EQ(m.release_unreferenced(), 0);
    EXPECT_TRUE(backend.released.empty());

    // The region cannot republish past it either, and for a stronger reason
    // than this case once asserted. It used to publish a successor and check
    // that growth's reclamation stepped over the mapped block; now ownership
    // of that block is unprovable, so no new block is published at all and
    // the mapped one can never even become an obsolete generation.
    WorkspaceManager::AcquireRefusal why = WorkspaceManager::AcquireRefusal::None;
    EXPECT_EQ(m.acquire(region, peer, kTwoMiB, &why), nullptr);
    EXPECT_EQ(why, WorkspaceManager::AcquireRefusal::Degraded);

    // Through all of it the bytes stay owned here and unfreed, which is the
    // property the mapping made necessary.
    EXPECT_TRUE(backend.released.empty());
    EXPECT_TRUE(m.owns(mapped));
    EXPECT_TRUE(m.must_keep(mapped));
    EXPECT_EQ(m.block_state(mapped), WorkspaceManager::BlockState::Quarantined);
    ASSERT_TRUE(m.report(&report));
    EXPECT_EQ(report.quarantined_mapped_bytes, kOneMiB);
    EXPECT_EQ(m.reserved_bytes(), kOneMiB);
}

TEST(WorkspaceManagerBudget, AGivenUpClaimStillWaitsForItsLastConsumer) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kSixMiB));
    const WorkspaceManager::RegionKey region = WorkspaceManager::staging_region(0);
    const WorkspaceManager::RegionKey peer_region = WorkspaceManager::staging_region(1);

    void *given_up = m.acquire(region, run, kFourMiB);
    ASSERT_NE(given_up, nullptr);
    m.note_published(region, given_up);

    // The region gives up its claim while a run is still using the block — a
    // detach ordered mid-flight, or a staging aborted after its run had already
    // registered. The claim is the region's to end; whether the bytes may go is
    // still the consumer's to answer.
    EXPECT_TRUE(m.note_unpublished(given_up));
    EXPECT_EQ(m.live_drainable_consumers(), 1u);
    EXPECT_EQ(m.block_state(given_up), WorkspaceManager::BlockState::Referenced);
    EXPECT_EQ(m.acquire(peer_region, peer, kFourMiB), nullptr);
    EXPECT_TRUE(backend.released.empty());

    // Once that consumer retires the bytes are reclaimable, and a peer region's
    // growth takes them.
    retire(m, run);
    void *peer_block = m.acquire(peer_region, peer, kFourMiB);
    ASSERT_NE(peer_block, nullptr);
    EXPECT_EQ(backend.released, std::vector<void *>{given_up});
    EXPECT_EQ(m.reserved_bytes(), kFourMiB);
}

TEST(WorkspaceManagerOwnership, AGivenUpClaimLiftsNoQuarantine) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kSixMiB));
    const WorkspaceManager::RegionKey region = WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmSm);
    const WorkspaceManager::RegionKey peer_region =
        WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap);

    void *unprovable = m.acquire(region, run, kFourMiB);
    ASSERT_NE(unprovable, nullptr);
    m.note_published(region, unprovable);
    // Its context went away, so no further fact about its consumer can arrive.
    m.note_run_fact(run, WorkspaceManager::RunFact::ContextDestroyed);
    ASSERT_EQ(m.block_state(unprovable), WorkspaceManager::BlockState::Quarantined);

    // The region may still stop publishing it. What that must not do is turn an
    // unprovable last consumer into a reclaimable block: nothing here knows
    // whether those bytes are still being written.
    EXPECT_TRUE(m.note_unpublished(unprovable));
    EXPECT_EQ(m.block_state(unprovable), WorkspaceManager::BlockState::Quarantined);
    EXPECT_TRUE(m.must_keep(unprovable));
    EXPECT_EQ(m.acquire(peer_region, peer, kFourMiB), nullptr);
    EXPECT_TRUE(backend.released.empty());
    EXPECT_EQ(m.reserved_bytes(), kFourMiB);

    // And an address this manager never owned is not a claim it can end.
    EXPECT_FALSE(m.note_unpublished(reinterpret_cast<void *>(0xfeed)));
}

// Management with no byte limit — the default this contract adds. A separate
// region per case so nothing here depends on another's leftovers.
void publish_and_retire(WorkspaceManager &m, const WorkspaceManager::RegionKey &region, size_t bytes, void **out) {
    const auto run = std::make_shared<WorkspaceRun>();
    void *block = m.acquire(region, run, bytes);
    ASSERT_NE(block, nullptr);
    m.note_published(region, block);
    report_launched_and_drained(m, run);
    report_host_side_done(m, run);
    if (out != nullptr) *out = block;
}

TEST(WorkspaceManagerDefault, ManagementIsOnWithoutAnyByteLimit) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    auto third = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    EXPECT_TRUE(m.enabled());
    EXPECT_FALSE(m.limit_enforced());

    const WorkspaceManager::RegionKey region = WorkspaceManager::staging_region(0);
    void *block = m.acquire(region, run, 4096);
    ASSERT_NE(block, nullptr);
    EXPECT_EQ(m.reserved_bytes(), 4096u);

    // Nothing caps it, so a request no budget would have allowed still lands.
    void *huge = m.acquire(WorkspaceManager::staging_region(1), peer, size_t{1} << 40);
    EXPECT_NE(huge, nullptr);

    SimplerWorkspaceReport report{};
    ASSERT_TRUE(m.report(&report));
    // The two questions are answered separately: this record exists because
    // the context is managed, and this field says no limit is enforced.
    EXPECT_EQ(report.budget_enforced, 0u);
    EXPECT_EQ(report.limit_bytes, 0u);
    EXPECT_EQ(report.coverage_is_partial, 1u);
    EXPECT_EQ(report.blocks_published, 2u);

    WorkspaceManager::AcquireRefusal why = WorkspaceManager::AcquireRefusal::None;
    EXPECT_EQ(m.acquire(region, third, 0, &why), nullptr);
    EXPECT_EQ(why, WorkspaceManager::AcquireRefusal::NotServing);
}

TEST(WorkspaceManagerDefault, ObsoleteGenerationsAreReclaimedWithNoBudgetPressure) {
    FakeBackend backend;
    WorkspaceManager m;
    ASSERT_TRUE(m.configure(backend.ops()));
    const WorkspaceManager::RegionKey region = WorkspaceManager::staging_region(0);

    void *first = nullptr;
    ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, region, kOneMiB, &first));
    void *second = nullptr;
    ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, region, kTwoMiB, &second));
    ASSERT_NE(second, first);
    EXPECT_EQ(m.reserved_bytes(), kOneMiB + kTwoMiB);

    // No limit is set, so nothing is under pressure. The first generation is
    // reclaimed because its region republished and nothing references it.
    EXPECT_TRUE(m.has_reclaimable());
    EXPECT_EQ(m.reclaim_obsolete(), 0);
    EXPECT_EQ(backend.released, std::vector<void *>{first});
    EXPECT_EQ(m.reserved_bytes(), kTwoMiB);
    EXPECT_TRUE(m.owns(second));
    // Its record went with it, so the ledger tracks live ownership only.
    EXPECT_EQ(m.block_count(), 1u);
    EXPECT_FALSE(m.has_reclaimable());
}

TEST(WorkspaceManagerDefault, PrepareReusesOnlyMatchingIdleStaging) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    const auto slot = WorkspaceManager::staging_region(0);
    const auto other = WorkspaceManager::staging_region(1);
    void *old_size = nullptr;
    void *other_slot = nullptr;
    void *wanted = nullptr;
    ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, slot, kOneMiB, &old_size));
    ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, other, kTwoMiB, &other_slot));
    ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, slot, kTwoMiB, &wanted));
    ASSERT_TRUE(m.note_unpublished(other_slot));
    ASSERT_TRUE(m.note_unpublished(wanted));

    ASSERT_EQ(m.reclaim_obsolete(0, kTwoMiB), 0);
    EXPECT_FALSE(m.owns(old_size));
    EXPECT_FALSE(m.owns(other_slot));
    EXPECT_EQ(m.reserved_bytes(), kTwoMiB);
    EXPECT_EQ(m.acquire(slot, run, kTwoMiB), wanted);
}

TEST(WorkspaceManagerDefault, StagingHintDoesNotReserveCapacity) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    ASSERT_TRUE(m.set_limit(kOneMiB));
    const auto region = WorkspaceManager::staging_region(0);
    void *idle = nullptr;
    ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, region, kOneMiB, &idle));
    ASSERT_TRUE(m.note_unpublished(idle));

    ASSERT_EQ(m.reclaim_obsolete(0, kOneMiB), 0);
    ASSERT_TRUE(backend.released.empty());
    // A different prepare can reach the allocator before the hinted bind.
    ASSERT_NE(m.acquire(WorkspaceManager::staging_region(1), run, kOneMiB), nullptr);
    EXPECT_EQ(backend.released, std::vector<void *>{idle});
    EXPECT_EQ(m.reserved_bytes(), kOneMiB);
}

TEST(WorkspaceManagerDefault, ACurrentBackingIsNeverReclaimed) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    const WorkspaceManager::RegionKey region = WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap);

    void *warm = nullptr;
    ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, region, kOneMiB, &warm));
    // Idle, not abandoned: the region is still published at it, so the next
    // same-sized call reuses it rather than paying another allocation.
    EXPECT_FALSE(m.has_reclaimable());
    EXPECT_EQ(m.reclaim_obsolete(), 0);
    EXPECT_TRUE(backend.released.empty());
    EXPECT_TRUE(m.owns(warm));
    EXPECT_EQ(m.acquire(region, run, kOneMiB), warm);
}

// Idle current backing and an obsolete generation differ in exactly one fact —
// whether a region still publishes the block — and only the second is the
// reclaim's to take. The first is a trim's, and only after its owner has given
// up naming it.
TEST(WorkspaceManagerDefault, IdleBackingIsDetachableWhereAnObsoleteGenerationIsReclaimable) {
    FakeBackend backend;
    WorkspaceManager m;
    ASSERT_TRUE(m.configure(backend.ops()));
    const WorkspaceManager::RegionKey region = WorkspaceManager::staging_region(0);

    void *warm = nullptr;
    ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, region, kOneMiB, &warm));
    EXPECT_TRUE(m.idle_backing(warm));
    EXPECT_FALSE(m.has_reclaimable()) << "published, so no reclaim reaches it";

    void *publication = warm;
    size_t capacity = kOneMiB;
    EXPECT_FALSE(m.detach_idle_staging(1, publication, capacity));
    EXPECT_EQ(publication, warm);
    EXPECT_EQ(capacity, kOneMiB);
    EXPECT_TRUE(m.detach_idle_staging(0, publication, capacity));
    EXPECT_EQ(publication, nullptr);
    EXPECT_EQ(capacity, 0u);
    EXPECT_FALSE(m.idle_backing(warm)) << "it publishes nothing now";
    EXPECT_TRUE(m.has_reclaimable());
    EXPECT_EQ(m.reclaim_obsolete(), 0);
    ASSERT_EQ(backend.released.size(), 1u);
    EXPECT_EQ(backend.released[0], warm);
}

// Capacity is not permission here either: a block a consumer still references
// is refused rather than detached, so a request that found it idle a moment
// earlier cannot take it from the run that took it since.
TEST(WorkspaceManagerDefault, ReferencedBackingIsRefusedByTheDetach) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    const WorkspaceManager::RegionKey region = WorkspaceManager::staging_region(0);

    void *block = m.acquire(region, run, kOneMiB);
    ASSERT_NE(block, nullptr);
    m.note_published(region, block);
    EXPECT_FALSE(m.idle_backing(block));
    size_t capacity = kOneMiB;
    EXPECT_FALSE(m.detach_idle_staging(0, block, capacity));
    EXPECT_EQ(capacity, kOneMiB);
    EXPECT_TRUE(m.owns(block));
    EXPECT_EQ(m.reclaim_obsolete(), 0);
    EXPECT_TRUE(backend.released.empty());
}

// A launched run on another slot can release bytes to this request. A
// prepared run and a caller-retained model cannot retire through lane progress.
TEST(WorkspaceManagerOwnership, EligibleHoldersAreLaunchedRunsTheWorkerCanRetire) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    const WorkspaceManager::RegionKey other_set =
        WorkspaceManager::arena_region(3, WorkspaceManager::ArenaRegion::RuntimePool);
    const WorkspaceManager::RegionKey context_own = WorkspaceManager::staging_region(5);

    void *launched = m.acquire(other_set, run, kOneMiB);
    ASSERT_NE(launched, nullptr);
    m.note_published(other_set, launched);
    m.note_run_fact(run, WorkspaceManager::RunFact::Launched);

    void *prepared = m.acquire(WorkspaceManager::staging_region(2), peer, kOneMiB);
    ASSERT_NE(prepared, nullptr);  // no fact at all: prepared and nothing more

    void *context = m.acquire(context_own, nullptr, kOneMiB);
    ASSERT_NE(context, nullptr);

    auto retained = std::make_shared<WorkspaceRun>(WorkspaceRun::RetirementOwner::Caller);
    ASSERT_NE(m.acquire(WorkspaceManager::staging_region(4), retained, kOneMiB), nullptr);
    m.note_run_fact(retained, WorkspaceManager::RunFact::Launched);

    auto holders = m.eligible_holders();
    ASSERT_EQ(holders.size(), 1u);
    EXPECT_EQ(holders[0], run);

    // The launched run finishes: there is nothing left to wait for.
    report_launched_and_drained(m, run);
    report_host_side_done(m, run);
    holders = m.eligible_holders();
    EXPECT_TRUE(holders.empty());
    EXPECT_TRUE(m.holds_references(retained));
    report_launched_and_drained(m, retained);
    report_host_side_done(m, retained);
    EXPECT_FALSE(m.holds_references(retained));
}

// Only a block a run has held is a set's to give back.
TEST(WorkspaceManagerDefault, TheContextsOwnBackingIsNeverIdleBackingToTrim) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    const WorkspaceManager::RegionKey region = WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap);

    void *backing = m.acquire(region, nullptr, kOneMiB);
    ASSERT_NE(backing, nullptr);
    m.note_published(region, backing);
    EXPECT_FALSE(m.idle_backing(backing));
    size_t capacity = kOneMiB;
    EXPECT_FALSE(m.detach_idle_staging(0, backing, capacity));

    // A run holds it, then retires: now it is a set's storage, and idle.
    ASSERT_TRUE(m.reference(backing, run));
    report_launched_and_drained(m, run);
    report_host_side_done(m, run);
    EXPECT_TRUE(m.idle_backing(backing));
}

TEST(WorkspaceManagerLedger, CompactionBoundsTheLedgerAndSurvivesAReissuedAddress) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    const WorkspaceManager::RegionKey region = WorkspaceManager::staging_region(0);

    void *freed = nullptr;
    for (uint64_t gen = 1; gen <= 6; ++gen) {
        void *block = nullptr;
        ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, region, kOneMiB * static_cast<size_t>(gen), &block));
        if (gen == 1) freed = block;
        EXPECT_EQ(m.reclaim_obsolete(), 0);
    }
    // Six generations, one live block: history does not accumulate.
    EXPECT_EQ(m.block_count(), 1u);
    EXPECT_EQ(backend.released.size(), 5u);
    SimplerWorkspaceReport report{};
    ASSERT_TRUE(m.report(&report));
    // Compaction removes records, never the cumulative audit.
    EXPECT_EQ(report.blocks_published, 6u);

    // The platform hands back an address whose record was compacted away. It
    // must be matched to the new block only, not resurrected as the old one.
    ASSERT_NE(freed, nullptr);
    backend.next_forced = freed;
    void *reissued = m.acquire(WorkspaceManager::staging_region(1), run, kOneMiB);
    ASSERT_EQ(reissued, freed);
    EXPECT_EQ(m.block_state(reissued), WorkspaceManager::BlockState::Referenced);
    EXPECT_EQ(m.block_count(), 2u);
}

TEST(WorkspaceManagerDegraded, AFailedFreeStopsNewPublicationButNotReuse) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    auto third = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    const WorkspaceManager::RegionKey region = WorkspaceManager::staging_region(0);

    void *stale = nullptr;
    ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, region, kOneMiB, &stale));
    void *current = nullptr;
    ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, region, kTwoMiB, &current));

    backend.fail_release_of = stale;
    EXPECT_NE(m.reclaim_obsolete(), 0);
    EXPECT_EQ(m.block_state(stale), WorkspaceManager::BlockState::ReleaseUnconfirmed);
    EXPECT_TRUE(m.owns(stale));
    EXPECT_EQ(m.reserved_bytes(), kOneMiB + kTwoMiB);

    // Ownership of one block is now unprovable, so no new block is published —
    // which is what keeps the ledger from growing one failed record per round.
    WorkspaceManager::AcquireRefusal why = WorkspaceManager::AcquireRefusal::None;
    EXPECT_EQ(m.acquire(WorkspaceManager::staging_region(1), run, kOneMiB, &why), nullptr);
    EXPECT_EQ(why, WorkspaceManager::AcquireRefusal::Degraded);

    // Blocks already proven safe stay usable, so accepted work continues.
    void *reused = m.acquire(region, peer, kOneMiB);
    EXPECT_EQ(reused, current);
    EXPECT_TRUE(m.reference(current, third));

    SimplerWorkspaceReport report{};
    ASSERT_TRUE(m.report(&report));
    EXPECT_EQ(report.release_unconfirmed_blocks, 1u);
    EXPECT_EQ(report.quarantined_blocks, 0u);
    EXPECT_EQ(report.proof_unavailable, 1u);
}

TEST(WorkspaceManagerDegraded, AFailedUnmapAndAFailedFreeAreDifferentDispositions) {
    FakeBackend backend;
    WorkspaceManager m;
    ASSERT_TRUE(m.configure(backend.ops()));
    const WorkspaceManager::RegionKey mapped_region = WorkspaceManager::staging_region(0);
    const WorkspaceManager::RegionKey freed_region = WorkspaceManager::staging_region(1);

    void *mapped = nullptr;
    ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, mapped_region, kOneMiB, &mapped));
    ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, mapped_region, kTwoMiB, nullptr));
    void *unfreed = nullptr;
    ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, freed_region, kOneMiB, &unfreed));
    ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, freed_region, kTwoMiB, nullptr));

    backend.keep_mapped_of = mapped;
    backend.fail_release_of = unfreed;
    EXPECT_NE(m.reclaim_obsolete(), 0);

    // Still mapped: the bytes can never be handed to another allocation, so
    // the block is quarantined and excluded from the terminal sweep.
    EXPECT_EQ(m.block_state(mapped), WorkspaceManager::BlockState::Quarantined);
    EXPECT_TRUE(m.must_keep(mapped));
    // Unmapped but not freed: the charge stays and the block is never offered
    // again, but this is a reclamation cost rather than a live mapping.
    EXPECT_EQ(m.block_state(unfreed), WorkspaceManager::BlockState::ReleaseUnconfirmed);
    EXPECT_FALSE(m.must_keep(unfreed));

    SimplerWorkspaceReport report{};
    ASSERT_TRUE(m.report(&report));
    EXPECT_EQ(report.quarantined_blocks, 1u);
    EXPECT_EQ(report.quarantined_mapped_bytes, kOneMiB);
    EXPECT_EQ(report.release_unconfirmed_blocks, 1u);
}

TEST(WorkspaceManagerDegraded, AnUnprovableRunStopsNewPublication) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    const WorkspaceManager::RegionKey region = WorkspaceManager::staging_region(0);

    void *held = m.acquire(region, run, kOneMiB);
    ASSERT_NE(held, nullptr);
    // Its context went away with facts outstanding, so its last consumer can
    // never be proved. That record is permanent, and publishing more blocks
    // would only add more of them.
    m.note_run_fact(run, WorkspaceManager::RunFact::ContextDestroyed);
    EXPECT_EQ(m.block_state(held), WorkspaceManager::BlockState::Quarantined);

    WorkspaceManager::AcquireRefusal why = WorkspaceManager::AcquireRefusal::None;
    EXPECT_EQ(m.acquire(WorkspaceManager::staging_region(1), peer, kOneMiB, &why), nullptr);
    EXPECT_EQ(why, WorkspaceManager::AcquireRefusal::Degraded);
    // Nothing was freed to get there.
    EXPECT_TRUE(backend.released.empty());
    EXPECT_EQ(m.reserved_bytes(), kOneMiB);
}

TEST(WorkspaceManagerPreparedClose, OnlyNamedBackingIsFreedAndUnrelatedFailureStillBlocksGrowth) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    void *selected = nullptr;
    void *other = nullptr;
    ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, WorkspaceManager::staging_region(0), kOneMiB, &selected));
    ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, WorkspaceManager::staging_region(1), kTwoMiB, &other));
    std::vector<WorkspaceManager::BackingIdentity> selected_identity{m.retain_backing(selected)};
    std::vector<WorkspaceManager::BackingIdentity> other_identity{m.retain_backing(other)};
    ASSERT_TRUE(m.note_unpublished(selected));
    ASSERT_TRUE(m.note_unpublished(other));

    backend.fail_release_of = other;
    ASSERT_EQ(m.release_prepared_backing(selected_identity), 0);
    ASSERT_EQ(backend.released, std::vector<void *>({selected}));
    EXPECT_EQ(m.reserved_bytes(), kTwoMiB);
    EXPECT_EQ(m.release_prepared_backing(other_identity), -7);
    EXPECT_EQ(m.block_state(other), WorkspaceManager::BlockState::ReleaseUnconfirmed);
    backend.fail_release_of = nullptr;
    const auto attempts = backend.released.size();
    EXPECT_EQ(m.reclaim_obsolete(), 0);
    EXPECT_EQ(m.release_prepared_backing(selected_identity), 0);
    EXPECT_EQ(backend.released.size(), attempts);
    WorkspaceManager::AcquireRefusal why{};
    EXPECT_EQ(m.acquire(WorkspaceManager::staging_region(2), run, kOneMiB, &why), nullptr);
    EXPECT_EQ(why, WorkspaceManager::AcquireRefusal::Degraded);

    ASSERT_EQ(m.release_prepared_backing(other_identity), 0);
    EXPECT_EQ(backend.released.back(), other);
    EXPECT_EQ(m.reserved_bytes(), 0u);
    SimplerWorkspaceReport recovered{};
    ASSERT_TRUE(m.report(&recovered));
    EXPECT_EQ(recovered.proof_unavailable, 0u);
    EXPECT_NE(m.acquire(WorkspaceManager::staging_region(2), peer, kOneMiB), nullptr);
}

TEST(WorkspaceManagerPreparedClose, SuccessfulRetryDoesNotClearUnrelatedFailedOrQuarantinedBacking) {
    for (int other_failure : {0, 1, 2}) {
        SCOPED_TRACE(other_failure);
        FakeBackend backend;
        WorkspaceManager m;
        auto run = std::make_shared<WorkspaceRun>();
        ASSERT_TRUE(m.configure(backend.ops()));
        void *selected = nullptr;
        void *other = nullptr;
        ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, WorkspaceManager::staging_region(0), kOneMiB, &selected));
        ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, WorkspaceManager::staging_region(1), kTwoMiB, &other));
        std::vector<WorkspaceManager::BackingIdentity> selected_identity{m.retain_backing(selected)};
        std::vector<WorkspaceManager::BackingIdentity> other_identity{m.retain_backing(other)};
        ASSERT_TRUE(m.note_unpublished(selected));
        backend.fail_release_of = selected;
        ASSERT_EQ(m.release_prepared_backing(selected_identity), -7);
        backend.fail_release_of = nullptr;
        ASSERT_TRUE(m.note_unpublished(other));
        if (other_failure == 0) backend.fail_release_of = other;
        if (other_failure == 1) backend.keep_mapped_of = other;
        if (other_failure == 2) ASSERT_TRUE(m.note_mapping_unregister_failed(other));
        EXPECT_NE(m.release_prepared_backing(other_identity), 0);
        const auto attempts = backend.released.size();
        backend.fail_release_of = backend.keep_mapped_of = nullptr;
        EXPECT_EQ(m.release_prepared_backing(selected_identity), 0);
        EXPECT_EQ(backend.released.size(), attempts + 1);
        EXPECT_EQ(backend.released.back(), selected);
        WorkspaceManager::AcquireRefusal why{};
        EXPECT_EQ(m.acquire(WorkspaceManager::staging_region(2), run, kOneMiB, &why), nullptr);
        EXPECT_EQ(why, WorkspaceManager::AcquireRefusal::Degraded);
    }
}

TEST(WorkspaceManagerPreparedClose, MappedAndUnprovedDeviceUseAreNeverRetried) {
    for (bool mapped : {false, true}) {
        SCOPED_TRACE(mapped);
        FakeBackend backend;
        WorkspaceManager m;
        auto run = std::make_shared<WorkspaceRun>();
        ASSERT_TRUE(m.configure(backend.ops()));
        void *block = m.acquire(WorkspaceManager::staging_region(0), run, kOneMiB);
        ASSERT_NE(block, nullptr);
        m.note_published(WorkspaceManager::staging_region(0), block);
        std::vector<WorkspaceManager::BackingIdentity> identity{m.retain_backing(block)};
        if (mapped) {
            report_launched_and_drained(m, run);
            report_host_side_done(m, run);
            ASSERT_TRUE(m.note_unpublished(block));
            backend.keep_mapped_of = block;
            ASSERT_EQ(m.release_prepared_backing(identity), -9);
            backend.keep_mapped_of = nullptr;
        } else {
            m.note_run_fact(run, WorkspaceManager::RunFact::Launched);
            m.note_run_fact(run, WorkspaceManager::RunFact::ContextDestroyed);
        }
        const auto attempts = backend.released.size();
        EXPECT_NE(m.release_prepared_backing(identity), 0);
        EXPECT_EQ(backend.released.size(), attempts);
        EXPECT_EQ(m.block_state(block), WorkspaceManager::BlockState::Quarantined);
        EXPECT_EQ(m.reserved_bytes(), kOneMiB);
        EXPECT_TRUE(m.must_keep(block));
    }
}

TEST(WorkspaceManagerPreparedClose, EmptyAndExpiredIdentitiesCannotReleaseAReissuedAddress) {
    FakeBackend backend;
    WorkspaceManager m;
    ASSERT_TRUE(m.configure(backend.ops()));
    const auto region = WorkspaceManager::staging_region(0);
    void *old = nullptr;
    ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, region, kOneMiB, &old));
    std::vector<WorkspaceManager::BackingIdentity> old_identity{m.retain_backing(old), {}};
    ASSERT_TRUE(m.note_unpublished(old));
    ASSERT_EQ(m.release_prepared_backing(old_identity), 0);
    ASSERT_TRUE(old_identity.front().expired());
    backend.next_forced = old;
    void *reissued = nullptr;
    ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, region, kTwoMiB, &reissued));
    ASSERT_EQ(reissued, old);
    std::vector<WorkspaceManager::BackingIdentity> new_identity{m.retain_backing(reissued)};
    ASSERT_TRUE(m.note_unpublished(reissued));
    backend.fail_release_of = reissued;
    ASSERT_EQ(m.release_prepared_backing(new_identity), -7);
    backend.fail_release_of = nullptr;
    const auto attempts = backend.released.size();
    EXPECT_EQ(m.release_prepared_backing({}), 0);
    EXPECT_EQ(m.release_prepared_backing(old_identity), 0);
    EXPECT_EQ(backend.released.size(), attempts);
    EXPECT_EQ(m.block_state(reissued), WorkspaceManager::BlockState::ReleaseUnconfirmed);
    EXPECT_EQ(m.release_prepared_backing(new_identity), 0);
    EXPECT_EQ(backend.released.size(), attempts + 1);
    EXPECT_EQ(m.reserved_bytes(), 0u);
}

TEST(WorkspaceManagerOwnership, LateRollbackCannotDetachAReissuedAddress) {
    FakeBackend backend;
    WorkspaceManager manager;
    ASSERT_TRUE(manager.configure(backend.ops()));
    const auto region = WorkspaceManager::staging_region(0);
    const auto first = std::make_shared<WorkspaceRun>();
    const auto next = std::make_shared<WorkspaceRun>();
    void *base = manager.acquire(region, first, 4096);
    ASSERT_NE(base, nullptr);
    ASSERT_TRUE(manager.release_ref(base, first, /*unpublish=*/true));
    ASSERT_EQ(manager.reclaim_obsolete(), 0);
    ASSERT_FALSE(manager.owns(base));

    backend.next_forced = base;
    ASSERT_EQ(manager.acquire(region, next, 4096), base);
    manager.note_published(region, base);
    EXPECT_FALSE(manager.release_ref(base, first, /*unpublish=*/true));
    EXPECT_TRUE(manager.holds_references(next));
    retire(manager, next);
    EXPECT_TRUE(manager.idle_backing(base));
    EXPECT_FALSE(manager.has_reclaimable());
}

TEST(WorkspaceManagerOwnership, AbortingAnAttemptCannotReleaseAnUnprovedLaunch) {
    FakeBackend backend;
    WorkspaceManager manager;
    ASSERT_TRUE(manager.configure(backend.ops()));
    auto run = std::make_shared<WorkspaceRun>();
    std::weak_ptr<WorkspaceRun> observed = run;
    void *base = manager.acquire(WorkspaceManager::staging_region(0), run, 4096);
    ASSERT_NE(base, nullptr);
    manager.note_run_fact(run, WorkspaceManager::RunFact::Launched);
    manager.release_unsubmitted_attempt_refs(run, false);
    EXPECT_TRUE(manager.holds_references(run));
    manager.note_run_fact(run, WorkspaceManager::RunFact::ContextDestroyed);
    EXPECT_EQ(manager.block_state(base), WorkspaceManager::BlockState::Quarantined);
    EXPECT_FALSE(manager.reference(base, run));
    run.reset();
    EXPECT_TRUE(observed.expired());
    EXPECT_TRUE(manager.must_keep(base));
}

TEST(WorkspaceManagerOwnership, ALateFactFromAReleasedSlotDoesNotReplaceItsSuccessor) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    const WorkspaceManager::RegionKey old_region = WorkspaceManager::staging_region(0);
    const WorkspaceManager::RegionKey new_region = WorkspaceManager::staging_region(1);

    void *predecessor_block = m.acquire(old_region, run, kOneMiB);
    ASSERT_NE(predecessor_block, nullptr);
    // The slot is handed to a successor, which reports against it.
    void *successor_block = m.acquire(new_region, peer, kOneMiB);
    ASSERT_NE(successor_block, nullptr);
    m.note_run_fact(peer, WorkspaceManager::RunFact::Launched);

    // The predecessor reports its final fact after the slot has a successor.
    m.note_run_fact(run, WorkspaceManager::RunFact::ContextDestroyed);

    // Its own references are still disposed of — a late destruction must not
    // leave those blocks looking reclaimable.
    EXPECT_EQ(m.block_state(predecessor_block), WorkspaceManager::BlockState::Quarantined);

    // And the successor's record survived: a launch it reported cannot be
    // undone by a stale "never submitted", so it does not retire.
    m.note_run_fact(peer, WorkspaceManager::RunFact::NoDeviceSubmission);
    report_host_side_done(m, peer);
    EXPECT_EQ(m.block_state(successor_block), WorkspaceManager::BlockState::Referenced);
    EXPECT_EQ(m.live_drainable_consumers(), 1u);
}

TEST(WorkspaceManagerOwnership, AReleaseUnconfirmedBlockIsNotHandedBackByReference) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    const WorkspaceManager::RegionKey region = WorkspaceManager::staging_region(0);

    void *stale = nullptr;
    ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, region, kOneMiB, &stale));
    ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, region, kTwoMiB, nullptr));
    backend.fail_release_of = stale;
    EXPECT_NE(m.reclaim_obsolete(), 0);
    ASSERT_EQ(m.block_state(stale), WorkspaceManager::BlockState::ReleaseUnconfirmed);

    // A caller arriving from a capacity hit has not re-derived the block's
    // disposition. Handing back storage whose free was attempted and failed
    // would let a run write where the platform may already have reclaimed.
    EXPECT_FALSE(m.reference(stale, run));
}

TEST(WorkspaceManagerDegraded, ASweepThatProvesTheFreeClearsTheEarlierDoubt) {
    FakeBackend backend;
    WorkspaceManager m;
    ASSERT_TRUE(m.configure(backend.ops()));
    const WorkspaceManager::RegionKey region = WorkspaceManager::staging_region(0);

    void *stale = nullptr;
    ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, region, kOneMiB, &stale));
    ASSERT_NO_FATAL_FAILURE(publish_and_retire(m, region, kTwoMiB, nullptr));
    backend.fail_release_of = stale;
    EXPECT_NE(m.reclaim_obsolete(), 0);
    ASSERT_EQ(m.block_state(stale), WorkspaceManager::BlockState::ReleaseUnconfirmed);

    // The ordinary close path does not try this block again — that failure is
    // the run boundary's and is already recorded. It still releases the other,
    // unreferenced block, so what must not grow is this block's own attempt
    // count rather than the total.
    const auto attempts_on = [&backend](void *base) {
        return std::count(backend.released.begin(), backend.released.end(), base);
    };
    ASSERT_EQ(attempts_on(stale), 1);
    EXPECT_EQ(m.release_unreferenced(), 0);
    EXPECT_EQ(attempts_on(stale), 1);

    // The terminal sweep gets the one further attempt that can settle it, and
    // when it succeeds the doubt is over: a freed block reported as
    // unconfirmed would stay that way for the rest of the context's life and
    // never leave the ledger.
    {
        WorkspaceManager::TerminalSweep sweep = m.begin_terminal_sweep();
        EXPECT_FALSE(sweep.must_keep(stale));
        sweep.note_result(stale, 0, /*kept=*/false);
    }
    EXPECT_FALSE(m.owns(stale));
    SimplerWorkspaceReport report{};
    ASSERT_TRUE(m.report(&report));
    EXPECT_EQ(report.release_unconfirmed_blocks, 0u);
    EXPECT_EQ(report.proof_unavailable, 0u);
}

/**
 * What a close may read to decide it completed, and in what order it may read
 * it.
 *
 * `TerminalSweep` holds this manager's mutex for its whole lifetime and
 * `report` takes the same mutex, so a close that wants the ledger's own verdict
 * has to let the sweep's scope end first. This case pins that sequence and the
 * verdict it produces on each of the two outcomes a sweep can reach.
 */
TEST(WorkspaceManagerLifecycle, TheLedgersVerdictIsReadableOnlyAfterTheSweepScopeEnds) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    void *proven = m.acquire(WorkspaceManager::staging_region(0), run, kOneMiB);
    void *unprovable = m.acquire(WorkspaceManager::staging_region(1), run, kOneMiB);
    ASSERT_NE(proven, nullptr);
    ASSERT_NE(unprovable, nullptr);
    report_launched_and_drained(m, run);
    report_host_side_done(m, run);

    // One block goes back and one cannot, which is the pair a close has to tell
    // apart afterwards.
    {
        WorkspaceManager::TerminalSweep sweep = m.begin_terminal_sweep();
        EXPECT_FALSE(sweep.must_keep(proven));
        sweep.note_result(proven, 0, /*kept=*/false);
        sweep.note_result(unprovable, 0, /*kept=*/true);
    }

    // Past the scope, so this call can take the lock the sweep was holding.
    SimplerWorkspaceReport after_sweep{};
    ASSERT_TRUE(m.report(&after_sweep));
    EXPECT_EQ(after_sweep.quarantined_blocks, 1u);
    EXPECT_EQ(after_sweep.release_unconfirmed_blocks, 0u);
    // A close reading this pair sees one unproven block, so it cannot call
    // itself complete — which is the whole point of reading it.
    EXPECT_NE(after_sweep.quarantined_blocks + after_sweep.release_unconfirmed_blocks, 0u);
    EXPECT_EQ(after_sweep.relinquished_bytes, kOneMiB);
}

/**
 * The same read on a sweep that proved everything: both counts zero, which is
 * the only ledger state a close may treat as its own completion.
 */
TEST(WorkspaceManagerLifecycle, AFullyProvedSweepLeavesNoUnprovenBlockBehind) {
    FakeBackend backend;
    WorkspaceManager m;
    auto run = std::make_shared<WorkspaceRun>();
    ASSERT_TRUE(m.configure(backend.ops()));
    void *block = m.acquire(WorkspaceManager::staging_region(0), run, kOneMiB);
    ASSERT_NE(block, nullptr);
    report_launched_and_drained(m, run);
    report_host_side_done(m, run);
    EXPECT_EQ(m.release_unreferenced(), 0);

    {
        WorkspaceManager::TerminalSweep sweep = m.begin_terminal_sweep();
        EXPECT_FALSE(sweep.must_keep(block));
    }

    SimplerWorkspaceReport after_sweep{};
    ASSERT_TRUE(m.report(&after_sweep));
    EXPECT_EQ(after_sweep.quarantined_blocks, 0u);
    EXPECT_EQ(after_sweep.release_unconfirmed_blocks, 0u);
    EXPECT_EQ(after_sweep.relinquished_bytes, 0u);
}

/**
 * A launched run that never reports its drain cannot retire, and what that
 * costs is the next run on its region.
 *
 * The fixture path that drains a run outside `simpler_wait_run` /
 * `simpler_finalize_run` owes the facts that drain establishes: finalize skips
 * its own drain for a run already Complete, so a fact nobody reports is a fact
 * the run never gets. This case is the consequence — the block its successor
 * has to reuse is quarantined — and the same sequence with the drain reported.
 */
TEST(WorkspaceManagerOwnership, AnUnreportedDrainQuarantinesTheRegionTheNextRunReuses) {
    const WorkspaceManager::RegionKey region = WorkspaceManager::arena_region(1, WorkspaceManager::ArenaRegion::GmHeap);
    for (const bool drain_reported : {false, true}) {
        FakeBackend backend;
        WorkspaceManager m;
        auto run = std::make_shared<WorkspaceRun>();
        auto peer = std::make_shared<WorkspaceRun>();
        ASSERT_TRUE(m.configure(backend.ops()));

        // The first run takes the bank's gm_heap and publishes it, exactly as
        // an arena setup does.
        void *block = m.acquire(region, run, kOneMiB);
        ASSERT_NE(block, nullptr);
        m.note_published(region, block);
        m.note_run_fact(run, WorkspaceManager::RunFact::Launched);
        if (drain_reported) {
            m.note_run_fact(run, WorkspaceManager::RunFact::DrainAttempted);
            m.note_run_fact(run, WorkspaceManager::RunFact::DrainProvedComplete);
        }
        m.note_run_fact(run, WorkspaceManager::RunFact::BindingsReleased);
        m.note_run_fact(run, WorkspaceManager::RunFact::ContextDestroyed);

        // The next run on that slot finds the region still committed, so it
        // registers as a consumer rather than allocating.
        const bool referenced = m.reference(block, peer);
        EXPECT_EQ(referenced, drain_reported);
        EXPECT_EQ(
            m.block_state(block),
            drain_reported ? WorkspaceManager::BlockState::Referenced : WorkspaceManager::BlockState::Quarantined
        );
        SimplerWorkspaceReport report{};
        ASSERT_TRUE(m.report(&report));
        EXPECT_EQ(report.quarantined_blocks, drain_reported ? 0u : 1u);
    }
}

TEST(WorkspaceManagerOwnership, AcquireWithStatusFailureReleasesCleanlyAndAccountsUnconfirmedOrMapped) {
    struct StatusBackend {
        uintptr_t next{0x200000};
        int acquire_calls{0};
        int fail_status{0};
        bool fail_with_storage{false};
        WorkspaceManager::ReleaseOutcome release_outcome{WorkspaceManager::ReleaseOutcome::Freed};
        int release_rc{0};
        std::map<void *, size_t> live_bytes;
        std::vector<void *> released;

        WorkspaceManager::Backend ops() {
            WorkspaceManager::Backend b{};
            b.ctx = this;
            b.acquire_with_status = [](void *ctx, size_t bytes) -> WorkspaceManager::AcquireResult {
                auto *self = static_cast<StatusBackend *>(ctx);
                ++self->acquire_calls;
                if (self->fail_status != 0 && !self->fail_with_storage) return {nullptr, self->fail_status};
                self->next += 0x10000;
                void *ptr = reinterpret_cast<void *>(self->next);
                self->live_bytes[ptr] = bytes;
                return {ptr, self->fail_status};
            };
            b.release = [](void *ctx, void *base, int *platform_rc) -> WorkspaceManager::ReleaseOutcome {
                auto *self = static_cast<StatusBackend *>(ctx);
                self->released.push_back(base);
                if (platform_rc != nullptr) *platform_rc = self->release_rc;
                if (self->release_outcome == WorkspaceManager::ReleaseOutcome::Freed) self->live_bytes.erase(base);
                return self->release_outcome;
            };
            return b;
        }
    };

    const auto region = WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap);

    // Case A: error + non-null storage released cleanly -> BackendFailed, zero
    // residual accounting, status propagated, ledger remains healthy.
    {
        StatusBackend backend;
        backend.fail_status = 207001;
        backend.fail_with_storage = true;
        backend.release_outcome = WorkspaceManager::ReleaseOutcome::Freed;
        WorkspaceManager m;
        ASSERT_TRUE(m.configure(backend.ops()));
        auto run = std::make_shared<WorkspaceRun>();
        WorkspaceManager::AcquireRefusal why = WorkspaceManager::AcquireRefusal::None;
        int platform_rc = 0;
        EXPECT_EQ(m.acquire(region, run, 4096, &why, /*exact=*/false, &platform_rc), nullptr);
        EXPECT_EQ(why, WorkspaceManager::AcquireRefusal::BackendFailed);
        EXPECT_EQ(platform_rc, 207001);
        EXPECT_FALSE(m.degraded());
        EXPECT_EQ(m.reserved_bytes(), 0u);
        EXPECT_TRUE(backend.live_bytes.empty());
        ASSERT_EQ(backend.released.size(), 1u);
        EXPECT_FALSE(m.owns(backend.released[0]));
        EXPECT_EQ(m.live_drainable_consumers(), 0u);
        SimplerWorkspaceReport report{};
        ASSERT_TRUE(m.report(&report));
        EXPECT_EQ(report.blocks_published, 0u);
        EXPECT_EQ(report.release_unconfirmed_blocks, 0u);
        EXPECT_EQ(report.quarantined_blocks, 0u);
    }

    // Case B: error + non-null storage whose release fails -> block accounted as
    // ReleaseUnconfirmed without pinning the run, ledger latches Degraded, and
    // subsequent acquires refuse immediately without invoking the backend.
    {
        StatusBackend backend;
        backend.fail_status = 207001;
        backend.fail_with_storage = true;
        backend.release_outcome = WorkspaceManager::ReleaseOutcome::FreeFailed;
        backend.release_rc = -751;
        WorkspaceManager m;
        ASSERT_TRUE(m.configure(backend.ops()));
        auto run = std::make_shared<WorkspaceRun>();
        WorkspaceManager::AcquireRefusal why = WorkspaceManager::AcquireRefusal::None;
        int platform_rc = 0;
        int release_rc = 0;
        EXPECT_EQ(m.acquire(region, run, 4096, &why, /*exact=*/false, &platform_rc, &release_rc), nullptr);
        EXPECT_EQ(why, WorkspaceManager::AcquireRefusal::Degraded);
        EXPECT_EQ(platform_rc, 207001);
        EXPECT_EQ(release_rc, -751);
        EXPECT_TRUE(m.degraded());
        EXPECT_EQ(m.reserved_bytes(), 4096u);
        ASSERT_EQ(backend.released.size(), 1u);
        void *const leaked = backend.released[0];
        EXPECT_TRUE(m.owns(leaked));
        EXPECT_EQ(m.block_state(leaked), WorkspaceManager::BlockState::ReleaseUnconfirmed);
        EXPECT_EQ(m.live_drainable_consumers(), 0u);
        EXPECT_FALSE(m.holds_references(run));
        SimplerWorkspaceReport report{};
        ASSERT_TRUE(m.report(&report));
        EXPECT_EQ(report.blocks_published, 0u);
        EXPECT_EQ(report.release_unconfirmed_blocks, 1u);
        EXPECT_EQ(report.quarantined_blocks, 0u);
        EXPECT_EQ(report.proof_unavailable, 1u);
        EXPECT_EQ(report.reserved_bytes, 4096u);

        const int calls_before = backend.acquire_calls;
        EXPECT_EQ(m.acquire(region, run, 1024, &why, /*exact=*/false, &platform_rc), nullptr);
        EXPECT_EQ(why, WorkspaceManager::AcquireRefusal::Degraded);
        EXPECT_EQ(backend.acquire_calls, calls_before);
    }

    // Case C: error + non-null storage whose unmap fails -> block accounted as
    // Quarantined with retained mapping bytes, ledger latches Degraded.
    {
        StatusBackend backend;
        backend.fail_status = -748;
        backend.fail_with_storage = true;
        backend.release_outcome = WorkspaceManager::ReleaseOutcome::StillMapped;
        backend.release_rc = -9;
        WorkspaceManager m;
        ASSERT_TRUE(m.configure(backend.ops()));
        auto run = std::make_shared<WorkspaceRun>();
        WorkspaceManager::AcquireRefusal why = WorkspaceManager::AcquireRefusal::None;
        int platform_rc = 0;
        int release_rc = 0;
        EXPECT_EQ(m.acquire(region, run, 4096, &why, /*exact=*/false, &platform_rc, &release_rc), nullptr);
        EXPECT_EQ(why, WorkspaceManager::AcquireRefusal::Degraded);
        EXPECT_EQ(platform_rc, -748);
        EXPECT_EQ(release_rc, -9);
        EXPECT_TRUE(m.degraded());
        EXPECT_EQ(m.reserved_bytes(), 4096u);
        ASSERT_EQ(backend.released.size(), 1u);
        void *const mapped = backend.released[0];
        EXPECT_TRUE(m.owns(mapped));
        EXPECT_EQ(m.block_state(mapped), WorkspaceManager::BlockState::Quarantined);
        EXPECT_EQ(m.live_drainable_consumers(), 0u);
        SimplerWorkspaceReport report{};
        ASSERT_TRUE(m.report(&report));
        EXPECT_EQ(report.blocks_published, 0u);
        EXPECT_EQ(report.quarantined_blocks, 1u);
        EXPECT_EQ(report.quarantined_mapped_bytes, 4096u);
        EXPECT_EQ(report.proof_unavailable, 1u);
    }

    // Case D: device-reset error (507899) + non-null storage must NOT invoke
    // backend_.release on the poisoned device; account it as ReleaseUnconfirmed
    // and latch Degraded immediately.
    {
        StatusBackend backend;
        backend.fail_status = 507899;
        backend.fail_with_storage = true;
        backend.release_outcome = WorkspaceManager::ReleaseOutcome::Freed;
        WorkspaceManager m;
        ASSERT_TRUE(m.configure(backend.ops()));
        auto run = std::make_shared<WorkspaceRun>();
        WorkspaceManager::AcquireRefusal why = WorkspaceManager::AcquireRefusal::None;
        int platform_rc = 0;
        int release_rc = 0;
        EXPECT_EQ(m.acquire(region, run, 4096, &why, /*exact=*/false, &platform_rc, &release_rc), nullptr);
        EXPECT_EQ(why, WorkspaceManager::AcquireRefusal::Degraded);
        EXPECT_EQ(platform_rc, 507899);
        EXPECT_EQ(release_rc, 0);
        EXPECT_TRUE(m.degraded());
        EXPECT_EQ(m.reserved_bytes(), 4096u);
        EXPECT_TRUE(backend.released.empty());
        ASSERT_EQ(backend.live_bytes.size(), 1u);
        void *const unpublished = backend.live_bytes.begin()->first;
        EXPECT_TRUE(m.owns(unpublished));
        EXPECT_EQ(m.block_state(unpublished), WorkspaceManager::BlockState::ReleaseUnconfirmed);
        EXPECT_EQ(m.live_drainable_consumers(), 0u);
        EXPECT_FALSE(m.holds_references(run));
        SimplerWorkspaceReport report{};
        ASSERT_TRUE(m.report(&report));
        EXPECT_EQ(report.blocks_published, 0u);
        EXPECT_EQ(report.release_unconfirmed_blocks, 1u);
        EXPECT_EQ(report.quarantined_blocks, 0u);
        EXPECT_EQ(report.proof_unavailable, 1u);
        EXPECT_EQ(report.reserved_bytes, 4096u);
    }
}

TEST(WorkspaceManagerTest, DeviceResetReleaseFailureStopsReclaimLoopsAndPreservesResetStatus) {
    struct ScriptedReleaseBackend {
        uintptr_t next{0x700000};
        std::vector<int> release_rcs;
        size_t release_calls{0};
        std::vector<void *> released;

        WorkspaceManager::Backend ops() {
            WorkspaceManager::Backend b{};
            b.ctx = this;
            b.acquire = [](void *ctx, size_t) -> void * {
                auto *self = static_cast<ScriptedReleaseBackend *>(ctx);
                self->next += 0x10000;
                return reinterpret_cast<void *>(self->next);
            };
            b.release = [](void *ctx, void *base, int *platform_rc) -> WorkspaceManager::ReleaseOutcome {
                auto *self = static_cast<ScriptedReleaseBackend *>(ctx);
                const size_t idx = self->release_calls++;
                self->released.push_back(base);
                const int rc = idx < self->release_rcs.size() ? self->release_rcs[idx] : 0;
                if (platform_rc != nullptr) *platform_rc = rc;
                return rc == 0 ? WorkspaceManager::ReleaseOutcome::Freed : WorkspaceManager::ReleaseOutcome::FreeFailed;
            };
            return b;
        }
    };

    auto seed_obsolete_blocks = [](WorkspaceManager &m, const WorkspaceManager::RegionKey &region, size_t count) {
        std::vector<void *> ptrs;
        for (size_t i = 0; i < count; ++i) {
            auto run = std::make_shared<WorkspaceRun>();
            void *p = m.acquire(region, run, (i + 1) * 1024);
            EXPECT_NE(p, nullptr);
            if (p == nullptr) break;
            m.note_published(region, p);
            m.note_unpublished(p);
            for (auto fact :
                 {WorkspaceManager::RunFact::NoDeviceSubmission, WorkspaceManager::RunFact::BindingsReleased,
                  WorkspaceManager::RunFact::ContextDestroyed}) {
                m.note_run_fact(run, fact);
            }
            ptrs.push_back(p);
        }
        return ptrs;
    };

    const auto heap0 = WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap);

    // 1. reclaim_obsolete_region: -44 on block 1, 507899 on block 2 -> stop before block 3, return 507899.
    {
        ScriptedReleaseBackend backend;
        backend.release_rcs = {-44, 507899, -45};
        WorkspaceManager m;
        ASSERT_TRUE(m.configure(backend.ops()));
        const auto ptrs = seed_obsolete_blocks(m, heap0, 3);
        EXPECT_EQ(m.reclaim_obsolete_region(heap0), 507899);
        EXPECT_EQ(backend.release_calls, 2u);
        EXPECT_EQ(m.block_state(ptrs[0]), WorkspaceManager::BlockState::ReleaseUnconfirmed);
        EXPECT_EQ(m.block_state(ptrs[1]), WorkspaceManager::BlockState::ReleaseUnconfirmed);
        EXPECT_EQ(m.block_state(ptrs[2]), WorkspaceManager::BlockState::ProvenUnused);
    }

    // 2. reclaim_obsolete_arena_region: 507899 on block 1 -> stop before blocks 2 and 3.
    {
        ScriptedReleaseBackend backend;
        backend.release_rcs = {507899, -44, -45};
        WorkspaceManager m;
        ASSERT_TRUE(m.configure(backend.ops()));
        const auto ptrs = seed_obsolete_blocks(m, heap0, 3);
        EXPECT_EQ(m.reclaim_obsolete_arena_region(WorkspaceManager::ArenaRegion::GmHeap), 507899);
        EXPECT_EQ(backend.release_calls, 1u);
        EXPECT_EQ(m.block_state(ptrs[0]), WorkspaceManager::BlockState::ReleaseUnconfirmed);
        EXPECT_EQ(m.block_state(ptrs[1]), WorkspaceManager::BlockState::ProvenUnused);
        EXPECT_EQ(m.block_state(ptrs[2]), WorkspaceManager::BlockState::ProvenUnused);
    }

    // 3. reclaim_obsolete: -44 then 507899 -> stop before block 3, return 507899.
    {
        ScriptedReleaseBackend backend;
        backend.release_rcs = {-44, 507899, -45};
        WorkspaceManager m;
        ASSERT_TRUE(m.configure(backend.ops()));
        (void)seed_obsolete_blocks(m, heap0, 3);
        EXPECT_EQ(m.reclaim_obsolete(), 507899);
        EXPECT_EQ(backend.release_calls, 2u);
    }

    // 4. make_room_locked during acquire under a tight limit stops on 507899 and
    // reports it via release_rc_out.
    {
        ScriptedReleaseBackend backend;
        backend.release_rcs = {-44, 507899, -45};
        WorkspaceManager m;
        ASSERT_TRUE(m.configure(backend.ops()));
        (void)seed_obsolete_blocks(m, heap0, 3);  // 1024 + 2048 + 3072 = 6144
        ASSERT_TRUE(m.set_limit(6144));
        auto run = std::make_shared<WorkspaceRun>();
        WorkspaceManager::AcquireRefusal why = WorkspaceManager::AcquireRefusal::None;
        int platform_rc = 0;
        int release_rc = 0;
        EXPECT_EQ(
            m.acquire(WorkspaceManager::staging_region(0), run, 4096, &why, /*exact=*/false, &platform_rc, &release_rc),
            nullptr
        );
        EXPECT_EQ(why, WorkspaceManager::AcquireRefusal::Degraded);
        EXPECT_EQ(platform_rc, 0);
        EXPECT_EQ(release_rc, 507899);
        EXPECT_EQ(backend.release_calls, 2u);
    }

    // 5. release_prepared_backing: -44 on block 0 then 507899 on block 1 across
    // 3 selected blocks -> stops before block 2, latches device_reset_rc_=507899,
    // and follow-up calls with the FULL `ids` (including earlier non-reset block 0)
    // as well as direct `reclaim_obsolete*` calls return 507899 with zero
    // additional backend releases.
    {
        ScriptedReleaseBackend backend;
        backend.release_rcs = {-44, 507899, -45};
        WorkspaceManager m;
        ASSERT_TRUE(m.configure(backend.ops()));
        const auto ptrs = seed_obsolete_blocks(m, heap0, 3);
        std::vector<WorkspaceManager::BackingIdentity> ids;
        {
            std::vector<WorkspaceManager::BackingLease> leases;
            for (void *p : ptrs) {
                auto lease = m.retain_backing(p);
                ASSERT_TRUE(lease);
                ids.emplace_back(lease);
                leases.push_back(std::move(lease));
            }
        }
        EXPECT_EQ(m.release_prepared_backing(ids), 507899);
        EXPECT_EQ(backend.release_calls, 2u);
        EXPECT_EQ(m.block_state(ptrs[0]), WorkspaceManager::BlockState::ReleaseUnconfirmed);
        EXPECT_EQ(m.block_state(ptrs[1]), WorkspaceManager::BlockState::ReleaseUnconfirmed);
        EXPECT_EQ(m.block_state(ptrs[2]), WorkspaceManager::BlockState::ProvenUnused);

        // Retry with full `ids` (block 0 had non-reset -44) and direct reclaim loops:
        // zero additional backend releases once device_reset_rc_ is latched.
        EXPECT_EQ(m.release_prepared_backing(ids), 507899);
        EXPECT_EQ(m.reclaim_obsolete(), 507899);
        EXPECT_EQ(m.reclaim_obsolete_region(heap0), 507899);
        EXPECT_EQ(m.reclaim_obsolete_arena_region(WorkspaceManager::ArenaRegion::GmHeap), 507899);
        size_t freed_bytes = 999;
        EXPECT_EQ(m.reclaim_unused_staging(freed_bytes), 507899);
        EXPECT_EQ(freed_bytes, 0u);
        EXPECT_EQ(backend.release_calls, 2u);
    }

    // 6. Null-base device-reset acquire (`{nullptr, 507899}`) latches
    // device_reset_rc_ without degrading a block: subsequent acquire() (even
    // when an idle block covers the request, both with and without
    // `release_rc_out`), reference(), reuse_staging(), and
    // budget_allows_with_reclaim() must all refuse with zero backend calls and
    // preserve 507899.
    {
        struct NullResetBackend {
            uintptr_t next_addr{0x60000};
            bool fail_next_with_reset{false};
            size_t acquire_calls{0};
            size_t release_calls{0};
            WorkspaceManager::Backend ops() {
                WorkspaceManager::Backend b{};
                b.ctx = this;
                b.acquire_with_status = [](void *ctx, size_t bytes) -> WorkspaceManager::AcquireResult {
                    auto *self = static_cast<NullResetBackend *>(ctx);
                    ++self->acquire_calls;
                    if (self->fail_next_with_reset) return {nullptr, 507899};
                    void *p = reinterpret_cast<void *>(self->next_addr);
                    self->next_addr += bytes + 64;
                    return {p, 0};
                };
                b.release = [](void *ctx, void *, int *) -> WorkspaceManager::ReleaseOutcome {
                    ++static_cast<NullResetBackend *>(ctx)->release_calls;
                    return WorkspaceManager::ReleaseOutcome::Freed;
                };
                return b;
            }
        } backend;
        WorkspaceManager m;
        ASSERT_TRUE(m.configure(backend.ops()));
        const auto staging0 = WorkspaceManager::staging_region(0);
        auto run0 = std::make_shared<WorkspaceRun>();
        void *idle_staging = m.acquire(staging0, run0, 4096);
        ASSERT_NE(idle_staging, nullptr);
        m.note_published(staging0, idle_staging);
        m.note_run_fact(run0, WorkspaceManager::RunFact::NoDeviceSubmission);
        m.note_run_fact(run0, WorkspaceManager::RunFact::BindingsReleased);
        m.note_run_fact(run0, WorkspaceManager::RunFact::ContextDestroyed);
        ASSERT_TRUE(m.budget_allows_with_reclaim(1024));

        // Trigger null-base device-reset acquire on another region.
        backend.fail_next_with_reset = true;
        auto run1 = std::make_shared<WorkspaceRun>();
        WorkspaceManager::AcquireRefusal why = WorkspaceManager::AcquireRefusal::None;
        int platform_rc = 0;
        int release_rc = 0;
        EXPECT_EQ(m.acquire(heap0, run1, 8192, &why, /*exact=*/false, &platform_rc, &release_rc), nullptr);
        EXPECT_EQ(why, WorkspaceManager::AcquireRefusal::BackendFailed);
        EXPECT_EQ(platform_rc, 507899);
        EXPECT_EQ(release_rc, 0);
        const size_t acquires_after_reset = backend.acquire_calls;

        // Even though `idle_staging` covers staging0, acquire() must refuse
        // before the reuse loop both when `release_rc_out` is passed and when
        // it is omitted (falling back to `platform_rc`).
        auto run2 = std::make_shared<WorkspaceRun>();
        platform_rc = 0;
        release_rc = 0;
        EXPECT_EQ(m.acquire(staging0, run2, 4096, &why, /*exact=*/false, &platform_rc, &release_rc), nullptr);
        EXPECT_EQ(why, WorkspaceManager::AcquireRefusal::Degraded);
        EXPECT_EQ(release_rc, 507899);
        platform_rc = 0;
        EXPECT_EQ(m.acquire(staging0, run2, 4096, &why, /*exact=*/false, &platform_rc), nullptr);
        EXPECT_EQ(why, WorkspaceManager::AcquireRefusal::Degraded);
        EXPECT_EQ(platform_rc, 507899);

        // reference(), reuse_staging(), and budget_allows_with_reclaim() must
        // all refuse once device_reset_rc_ is latched.
        EXPECT_FALSE(m.reference(idle_staging, run2));
        size_t cap = 4096;
        WorkspaceManager::RegionKey source{};
        EXPECT_EQ(
            m.reuse_staging(
                staging0, run2, cap, source,
                [](uint32_t, void *) {
                    return true;
                }
            ),
            nullptr
        );
        EXPECT_FALSE(m.budget_allows_with_reclaim(1024));
        EXPECT_EQ(backend.acquire_calls, acquires_after_reset);
        EXPECT_EQ(backend.release_calls, 0u);
    }
}

TEST(WorkspaceManagerTest, ReleaseUnreferencedStopsBackendCallsAfterDeviceResetWhilePreservingFirstError) {
    struct SeqBackend {
        std::vector<int> release_rcs;
        size_t release_calls{0};
        size_t next_addr{0x900000};
        WorkspaceManager::AcquireResult acquire(size_t bytes) {
            void *p = reinterpret_cast<void *>(next_addr);
            next_addr += bytes + 4096;
            return {p, 0};
        }
        WorkspaceManager::ReleaseOutcome release(void *, int *platform_rc) {
            const size_t idx = release_calls++;
            const int rc = idx < release_rcs.size() ? release_rcs[idx] : 0;
            if (platform_rc != nullptr) *platform_rc = rc;
            return rc == 0 ? WorkspaceManager::ReleaseOutcome::Freed : WorkspaceManager::ReleaseOutcome::FreeFailed;
        }
    } backend;
    WorkspaceManager::Backend hooks{};
    hooks.ctx = &backend;
    hooks.acquire_with_status = [](void *ctx, size_t bytes) {
        return static_cast<SeqBackend *>(ctx)->acquire(bytes);
    };
    hooks.release = [](void *ctx, void *base, int *platform_rc) {
        return static_cast<SeqBackend *>(ctx)->release(base, platform_rc);
    };
    WorkspaceManager m;
    ASSERT_TRUE(m.configure(hooks));

    void *b0 = m.acquire(WorkspaceManager::staging_region(0), {}, 512);
    void *b1 = m.acquire(WorkspaceManager::staging_region(1), {}, 512);
    void *b2 = m.acquire(WorkspaceManager::staging_region(2), {}, 512);
    ASSERT_NE(b0, nullptr);
    ASSERT_NE(b1, nullptr);
    ASSERT_NE(b2, nullptr);

    backend.release_rcs = {-44, 507899, 0};
    EXPECT_EQ(m.release_unreferenced(), -44);
    EXPECT_EQ(backend.release_calls, 2u);
    EXPECT_TRUE(m.degraded());
    EXPECT_EQ(m.block_state(b0), WorkspaceManager::BlockState::ReleaseUnconfirmed);
    EXPECT_EQ(m.block_state(b1), WorkspaceManager::BlockState::ReleaseUnconfirmed);
    EXPECT_EQ(m.block_state(b2), WorkspaceManager::BlockState::ReleaseUnconfirmed);
    WorkspaceManager::AcquireRefusal why = WorkspaceManager::AcquireRefusal::None;
    int platform_rc = 0;
    EXPECT_EQ(m.acquire(WorkspaceManager::staging_region(3), {}, 512, &why, false, &platform_rc), nullptr);
    EXPECT_EQ(why, WorkspaceManager::AcquireRefusal::Degraded);
    EXPECT_EQ(platform_rc, 507899);
    SimplerWorkspaceReport report{};
    ASSERT_TRUE(m.report(&report));
    EXPECT_EQ(report.release_unconfirmed_blocks, 3u);
    // Once all blocks are marked unconfirmed, a subsequent close pass is a no-op.
    EXPECT_EQ(m.release_unreferenced(), 0);
    EXPECT_EQ(backend.release_calls, 2u);
}

TEST(WorkspaceManagerTest, ReleasePreparedBackingPreservesFirstOrdinaryErrorAndPrioritizesReset) {
    struct SeqBackend {
        std::vector<int> release_rcs;
        size_t release_calls{0};
        size_t next_addr{0xa00000};
        WorkspaceManager::AcquireResult acquire(size_t bytes) {
            void *p = reinterpret_cast<void *>(next_addr);
            next_addr += bytes + 4096;
            return {p, 0};
        }
        WorkspaceManager::ReleaseOutcome release(void *, int *platform_rc) {
            const size_t idx = release_calls++;
            const int rc = idx < release_rcs.size() ? release_rcs[idx] : 0;
            if (platform_rc != nullptr) *platform_rc = rc;
            return rc == 0 ? WorkspaceManager::ReleaseOutcome::Freed : WorkspaceManager::ReleaseOutcome::FreeFailed;
        }
    } backend;
    WorkspaceManager::Backend hooks{};
    hooks.ctx = &backend;
    hooks.acquire_with_status = [](void *ctx, size_t bytes) {
        return static_cast<SeqBackend *>(ctx)->acquire(bytes);
    };
    hooks.release = [](void *ctx, void *base, int *platform_rc) {
        return static_cast<SeqBackend *>(ctx)->release(base, platform_rc);
    };
    WorkspaceManager m;
    ASSERT_TRUE(m.configure(hooks));

    const auto r0 = WorkspaceManager::staging_region(0);
    const auto r1 = WorkspaceManager::staging_region(1);
    void *old0 = m.acquire(r0, {}, 512);
    void *old1 = m.acquire(r1, {}, 512);
    ASSERT_NE(old0, nullptr);
    ASSERT_NE(old1, nullptr);
    auto lease0 = m.retain_backing(old0);
    auto lease1 = m.retain_backing(old1);
    ASSERT_TRUE(lease0);
    ASSERT_TRUE(lease1);
    WorkspaceManager::BackingIdentity id0 = lease0;
    WorkspaceManager::BackingIdentity id1 = lease1;
    // Publish both regions, supersede them, and drop the retained leases so
    // old0 and old1 become obsolete and eligible for prepared-owner release.
    m.note_published(r0, old0);
    m.note_published(r1, old1);
    void *new0 = m.acquire(r0, {}, 1024);
    void *new1 = m.acquire(r1, {}, 1024);
    ASSERT_NE(new0, nullptr);
    ASSERT_NE(new1, nullptr);
    m.note_published(r0, new0);
    m.note_published(r1, new1);
    lease0.reset();
    lease1.reset();

    // Two ordinary errors preserve the first error (-44).
    backend.release_rcs = {-44, -45};
    EXPECT_EQ(m.release_prepared_backing({id0, id1}), -44);
    EXPECT_EQ(backend.release_calls, 2u);

    // A subsequent retry hitting ordinary (-44) then reset (507899) returns 507899.
    backend.release_calls = 0;
    backend.release_rcs = {-44, 507899};
    EXPECT_EQ(m.release_prepared_backing({id0, id1}), 507899);
    EXPECT_EQ(backend.release_calls, 2u);
}

TEST(WorkspaceManager, MakeRoomFailureFallsBackToPlatformRcWhenReleaseRcOutIsOmitted) {
    struct SeqBackend {
        std::vector<int> release_rcs;
        size_t release_calls{0};
        size_t next_addr{0xb00000};
        WorkspaceManager::AcquireResult acquire(size_t bytes) {
            void *p = reinterpret_cast<void *>(next_addr);
            next_addr += bytes + 4096;
            return {p, 0};
        }
        WorkspaceManager::ReleaseOutcome release(void *, int *platform_rc) {
            const size_t idx = release_calls++;
            const int rc = idx < release_rcs.size() ? release_rcs[idx] : 0;
            if (platform_rc != nullptr) *platform_rc = rc;
            return rc == 0 ? WorkspaceManager::ReleaseOutcome::Freed : WorkspaceManager::ReleaseOutcome::FreeFailed;
        }
    } backend;
    WorkspaceManager::Backend hooks{};
    hooks.ctx = &backend;
    hooks.acquire_with_status = [](void *ctx, size_t bytes) {
        return static_cast<SeqBackend *>(ctx)->acquire(bytes);
    };
    hooks.release = [](void *ctx, void *base, int *platform_rc) {
        return static_cast<SeqBackend *>(ctx)->release(base, platform_rc);
    };
    WorkspaceManager m;
    ASSERT_TRUE(m.configure(hooks));
    ASSERT_TRUE(m.set_limit(1024));
    const auto r0 = WorkspaceManager::staging_region(0);
    const auto r1 = WorkspaceManager::staging_region(1);

    void *first = m.acquire(r0, {}, 768);
    ASSERT_NE(first, nullptr);
    m.note_published(r0, first);
    m.note_unpublished(first);

    backend.release_rcs = {507899};
    WorkspaceManager::AcquireRefusal why = WorkspaceManager::AcquireRefusal::None;
    int platform_rc = 0;
    EXPECT_EQ(m.acquire(r1, {}, 512, &why, /*exact=*/false, &platform_rc), nullptr);
    EXPECT_EQ(why, WorkspaceManager::AcquireRefusal::Degraded);
    EXPECT_EQ(platform_rc, 507899);
}

TEST(WorkspaceManager, FailedAllocWithStorageCleanupResetFallsBackToPlatformRc) {
    constexpr int kResetFaultRc = 507899;
    WorkspaceManager m;
    WorkspaceManager::Backend hooks{};
    hooks.acquire_with_status = [](void *, std::size_t) {
        return WorkspaceManager::AcquireResult{reinterpret_cast<void *>(0xc00000), 207001};
    };
    hooks.release = [](void *, void *, int *rc_out) {
        if (rc_out != nullptr) *rc_out = kResetFaultRc;
        return WorkspaceManager::ReleaseOutcome::FreeFailed;
    };
    ASSERT_TRUE(m.configure(hooks));
    ASSERT_TRUE(m.set_limit(1024));

    WorkspaceManager::AcquireRefusal why = WorkspaceManager::AcquireRefusal::None;
    int platform_rc = 0;
    EXPECT_EQ(m.acquire(WorkspaceManager::staging_region(0), {}, 256, &why, /*exact=*/false, &platform_rc), nullptr);
    EXPECT_EQ(why, WorkspaceManager::AcquireRefusal::Degraded);
    EXPECT_EQ(platform_rc, kResetFaultRc);
    EXPECT_TRUE(m.degraded());
}

TEST(WorkspaceManager, ReleaseUnreferencedReportsOrdinaryFirstAndResetOutcome) {
    constexpr int kResetFaultRc = 507899;
    struct State {
        uintptr_t next_addr{0xd00000};
        size_t releases{0};
    } state;
    WorkspaceManager::Backend hooks{};
    hooks.ctx = &state;
    hooks.acquire = [](void *ctx, std::size_t bytes) -> void * {
        auto &st = *static_cast<State *>(ctx);
        void *ptr = reinterpret_cast<void *>(st.next_addr);
        st.next_addr += bytes + 64;
        return ptr;
    };
    hooks.release = [](void *ctx, void *, int *rc_out) -> WorkspaceManager::ReleaseOutcome {
        auto &st = *static_cast<State *>(ctx);
        const int rc = (++st.releases == 1u) ? -44 : kResetFaultRc;
        if (rc_out != nullptr) *rc_out = rc;
        return WorkspaceManager::ReleaseOutcome::FreeFailed;
    };
    WorkspaceManager m;
    ASSERT_TRUE(m.configure(hooks));
    ASSERT_TRUE(m.set_limit(4096));

    void *b0 = m.acquire(WorkspaceManager::staging_region(0), {}, 512);
    void *b1 = m.acquire(WorkspaceManager::staging_region(1), {}, 512);
    void *b2 = m.acquire(WorkspaceManager::staging_region(2), {}, 512);
    ASSERT_NE(b0, nullptr);
    ASSERT_NE(b1, nullptr);
    ASSERT_NE(b2, nullptr);

    simpler::DeviceReleaseOutcome outcome;
    EXPECT_EQ(m.release_unreferenced(&outcome), -44);
    EXPECT_EQ(outcome.first_error, -44);
    EXPECT_EQ(outcome.reset_error, kResetFaultRc);
    EXPECT_EQ(state.releases, 2u);
    EXPECT_TRUE(m.degraded());
}

}  // namespace
