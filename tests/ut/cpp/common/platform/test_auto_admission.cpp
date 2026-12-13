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

#include <set>
#include <thread>
#include <vector>

#include "host/auto_admission.h"
#include "host/workspace_manager.h"

namespace {

using Consumer = WorkspaceManager::Run;
using Phase = AutoAdmissionState::Phase;
using Park = AutoAdmissionState::Park;
using Growth = AutoAdmissionState::Growth;

constexpr uint32_t kDirectory = 8;

/**
 * A configured state, constructed in place.
 *
 * The class owns a mutex and is deliberately non-copyable, so each case holds
 * its own rather than taking one by value.
 */
struct ConfiguredState {
    explicit ConfiguredState(size_t slots = kDirectory) { state.configure(slots); }
    AutoAdmissionState *operator->() { return &state; }
    AutoAdmissionState state;
};

// A context that never asks keeps reporting the grant it was given, so every
// route this feature excludes is excluded by the state holding nothing.
TEST(AutoAdmissionCapacity, AnUnconfiguredStateReportsTheGrantUnchanged) {
    AutoAdmissionState state;
    EXPECT_FALSE(state.enabled());
    EXPECT_EQ(state.affordable_sets(kDirectory), kDirectory);
    EXPECT_EQ(state.proven_prefix(), 0u);
    // Asking for growth permission is a no-op rather than a refusal, so an
    // unmanaged context's prepare path is the one it had before.
    EXPECT_EQ(state.acquire_growth_token(0), Growth::Granted);
}

// E1: nothing has been demonstrated, so one slot is offered — not the whole
// directory, which is what inferring the proof from an untouched slot's absent
// storage would have produced.
TEST(AutoAdmissionCapacity, ColdStartOffersExactlyOneSet) {
    ConfiguredState state;
    EXPECT_EQ(state->proven_prefix(), 0u);
    EXPECT_EQ(state->affordable_sets(kDirectory), 1u);
    for (uint32_t slot = 0; slot < kDirectory; ++slot) {
        EXPECT_FALSE(state->proven(slot)) << "slot " << slot << " was never prepared";
    }
}

// E2a: the commit is the proof, so a set whose private byte demand was
// legitimately zero proves its slot exactly as one that allocated. This is the
// case a storage-derived predicate left at one set for ever.
TEST(AutoAdmissionCapacity, ACompletedCommitProvesItsSlotWithoutAnyBytes) {
    ConfiguredState state;
    state->note_proven(0);
    EXPECT_EQ(state->proven_prefix(), 1u);
    EXPECT_EQ(state->affordable_sets(kDirectory), 2u);
    state->note_proven(1);
    EXPECT_EQ(state->affordable_sets(kDirectory), 3u);
}

// The prefix is what the lease pool scans, so a proven slot above an unproven
// one must not be counted: a population count of two would offer slot 1, which
// nothing has demonstrated.
TEST(AutoAdmissionCapacity, SparseProofsAreCountedAsAPrefixNotAPopulation) {
    ConfiguredState state;
    state->note_proven(0);
    state->note_proven(2);
    EXPECT_EQ(state->proven_prefix(), 1u);
    EXPECT_EQ(state->affordable_sets(kDirectory), 2u);
}

// E2: withdrawing a middle slot's proof caps what is offered at that slot,
// whatever is proven above it.
TEST(AutoAdmissionCapacity, WithdrawingAMiddleProofCapsTheOffer) {
    ConfiguredState state;
    state->note_proven(0);
    state->note_proven(1);
    state->note_proven(2);
    EXPECT_EQ(state->affordable_sets(kDirectory), 4u);
    state->clear_proven(1);
    EXPECT_EQ(state->proven_prefix(), 1u);
    EXPECT_EQ(state->affordable_sets(kDirectory), 2u);
    EXPECT_TRUE(state->proven(2)) << "a slot above the cap keeps its own proof";
}

TEST(AutoAdmissionCapacity, TheOfferNeverExceedsTheDirectory) {
    ConfiguredState state(2);
    state->note_proven(0);
    state->note_proven(1);
    EXPECT_EQ(state->affordable_sets(2), 2u);
}

// The exploratory set is offered only while no growth is in flight, which is
// the same exclusivity the token enforces: the count cannot invite a second
// simultaneous replacement peak.
TEST(AutoAdmissionCapacity, TheExploratorySetIsWithheldWhileAGrowerHoldsTheToken) {
    ConfiguredState state;
    state->note_proven(0);
    EXPECT_EQ(state->affordable_sets(kDirectory), 2u);
    ASSERT_EQ(state->acquire_growth_token(1), Growth::Granted);
    EXPECT_EQ(state->affordable_sets(kDirectory), 1u);
    state->release_growth_token(1);
    EXPECT_EQ(state->affordable_sets(kDirectory), 2u);
}

// The recorded cost is what the set's commit reported, and withdrawing the
// proof withdraws the figure with it: a slot that cannot carry a run has no
// footprint to estimate the next one from.
TEST(AutoAdmissionCost, AProvenSetKeepsTheCostItsCommitReported) {
    AutoAdmissionState state;
    state.configure(kDirectory);
    RunResourceCost cost;
    cost.heap_bytes = 100;
    cost.image_bytes = 40;
    cost.shared_memory_bytes = 10;
    cost.scheduler_bytes = 5;
    cost.reported_bytes = 7;
    state.note_proven(0, cost);
    const RunResourceCost recorded = state.proven_cost(0);
    EXPECT_EQ(recorded.heap_bytes, 100u);
    EXPECT_EQ(recorded.image_bytes, 40u);
    EXPECT_EQ(recorded.shared_memory_bytes, 10u);
    EXPECT_EQ(recorded.scheduler_bytes, 5u);
    EXPECT_EQ(recorded.reported_bytes, 7u);
    EXPECT_EQ(recorded.budgeted_bytes(), 150u);
    EXPECT_EQ(recorded.total_bytes(), 162u);
    state.clear_proven(0);
    EXPECT_FALSE(state.proven_cost(0).any());
}

// Footprints include shared regions and cannot predict incremental allocations.
TEST(AutoAdmissionCost, LargeSharedFootprintsDoNotWithholdTheExploratorySet) {
    AutoAdmissionState state;
    state.configure(kDirectory);
    RunResourceCost cost;
    cost.heap_bytes = 1ull << 40;
    state.note_proven(0, cost);
    EXPECT_EQ(state.affordable_sets(kDirectory), 2u);
    state.note_proven(1, cost);
    EXPECT_EQ(state.max_proven_cost().heap_bytes, cost.heap_bytes);
    EXPECT_EQ(state.affordable_sets(kDirectory), 3u);
}

// One grower per context, and the holder keeps it across its own stages: a plan
// that grows its inputs and then its regions is one growth attempt.
TEST(AutoAdmissionToken, OneGrowerAtATimeAndTheHolderIsIdempotent) {
    ConfiguredState state;
    auto run = std::make_shared<WorkspaceRun>();
    state->begin_plan(0, run, Phase::Staging);
    ASSERT_EQ(state->acquire_growth_token(0), Growth::Granted);
    EXPECT_EQ(state->acquire_growth_token(0), Growth::Granted) << "the holder re-asking is not a wait";
    EXPECT_EQ(state->acquire_growth_token(1), Growth::WaitForToken);
    EXPECT_TRUE(state->token_held_by_other(1));
    EXPECT_FALSE(state->token_held_by_other(0));
    state->release_growth_token(0);
    EXPECT_TRUE(state->token_free());
    EXPECT_EQ(state->acquire_growth_token(1), Growth::Granted);
}

TEST(AutoAdmissionToken, EndingAPlanReleasesItsToken) {
    ConfiguredState state;
    auto run = std::make_shared<WorkspaceRun>();
    state->begin_plan(0, run, Phase::Staging);
    ASSERT_EQ(state->acquire_growth_token(0), Growth::Granted);
    state->end_plan(0);
    EXPECT_TRUE(state->token_free());
    EXPECT_FALSE(state->holds_token(0));
}

// The wait set is captured once. A consumer that launches after the plan first
// could not proceed neither extends the wait nor rescues it, which is what
// bounds the waits by the captured set's own size.
TEST(AutoAdmissionWait, TheWaitSetIsCapturedOnceAndNeverGrows) {
    ConfiguredState state;
    auto run = std::make_shared<WorkspaceRun>();
    auto first = std::make_shared<WorkspaceRun>();
    auto second = std::make_shared<WorkspaceRun>();
    auto third = std::make_shared<WorkspaceRun>();
    state->begin_plan(0, run, Phase::Committing);
    ASSERT_TRUE(state->capture_wait_set(0, Phase::Committing, {first, second}));
    EXPECT_EQ(state->pending_wait_set(0, Phase::Committing).size(), 2u);
    // A later report naming a third consumer does not extend it.
    EXPECT_TRUE(state->capture_wait_set(0, Phase::Committing, {first, second, third}));
    const std::vector<Consumer> pending = state->pending_wait_set(0, Phase::Committing);
    ASSERT_EQ(pending.size(), 2u);
    const std::set<Consumer> as_set(pending.begin(), pending.end());
    EXPECT_EQ(as_set, (std::set<Consumer>{first, second}));
}

// A plan never waits for itself.
TEST(AutoAdmissionWait, ThePlansOwnIdentityIsNotAConsumerItCanWaitFor) {
    ConfiguredState state;
    auto run = std::make_shared<WorkspaceRun>();
    state->begin_plan(0, run, Phase::Committing);
    EXPECT_FALSE(state->capture_wait_set(0, Phase::Committing, {run}));
    EXPECT_TRUE(state->pending_wait_set(0, Phase::Committing).empty());
}

TEST(AutoAdmissionWait, AnEmptyHolderSetIsNotAdmissible) {
    ConfiguredState state;
    auto run = std::make_shared<WorkspaceRun>();
    state->begin_plan(0, run, Phase::Committing);
    EXPECT_FALSE(state->capture_wait_set(0, Phase::Committing, {}));
}

// E34: two named consumers finishing separately cost one wait each, in the
// order they finish, and the set is exhausted afterwards.
TEST(AutoAdmissionWait, TwoNamedConsumersAreSpentOneAtATime) {
    ConfiguredState state;
    auto run = std::make_shared<WorkspaceRun>();
    auto first = std::make_shared<WorkspaceRun>();
    auto second = std::make_shared<WorkspaceRun>();
    state->begin_plan(0, run, Phase::Committing);
    ASSERT_TRUE(state->capture_wait_set(0, Phase::Committing, {first, second}));
    std::set<Consumer> still_holding{first, second};
    const auto holding = [&still_holding](const Consumer &holder) {
        return still_holding.count(holder) != 0;
    };

    EXPECT_FALSE(state->consume_finished_holder(0, Phase::Committing, holding))
        << "nothing has finished, so there is nothing to spend";

    still_holding.erase(second);
    EXPECT_TRUE(state->consume_finished_holder(0, Phase::Committing, holding));
    EXPECT_EQ(state->pending_wait_set(0, Phase::Committing), (std::vector<Consumer>{first}));
    EXPECT_FALSE(state->consume_finished_holder(0, Phase::Committing, holding))
        << "The second consumer has retired and the first still holds storage";

    still_holding.erase(first);
    EXPECT_TRUE(state->consume_finished_holder(0, Phase::Committing, holding));
    EXPECT_TRUE(state->pending_wait_set(0, Phase::Committing).empty());
    EXPECT_FALSE(state->consume_finished_holder(0, Phase::Committing, holding));
}

// E35: a consumer outside the captured set finishing is not this plan's event.
TEST(AutoAdmissionWait, AnUnrelatedFinishSpendsNothingAndClearsNoWait) {
    ConfiguredState state;
    auto run = std::make_shared<WorkspaceRun>();
    auto first = std::make_shared<WorkspaceRun>();
    state->begin_plan(0, run, Phase::Committing);
    ASSERT_TRUE(state->capture_wait_set(0, Phase::Committing, {first}));
    state->note_parked(0, Park::Bytes);
    const auto holding = [&](const Consumer &holder) {
        return holder == first;  // Only this consumer still holds storage.
    };
    EXPECT_FALSE(state->consume_finished_holder(0, Phase::Committing, holding));
    EXPECT_EQ(state->parked(0), Park::Bytes) << "the plan is still waiting for its own consumer";
}

// Consuming an identity is what clears the wait, so the caller may try again.
TEST(AutoAdmissionWait, SpendingAnIdentityClearsTheParkedMark) {
    ConfiguredState state;
    auto run = std::make_shared<WorkspaceRun>();
    auto first = std::make_shared<WorkspaceRun>();
    state->begin_plan(0, run, Phase::Committing);
    ASSERT_TRUE(state->capture_wait_set(0, Phase::Committing, {first}));
    state->note_parked(0, Park::Bytes);
    const auto nothing_holds = [](const Consumer &) {
        return false;
    };
    EXPECT_TRUE(state->consume_finished_holder(0, Phase::Committing, nothing_holds));
    EXPECT_EQ(state->parked(0), Park::None);
}

// E37: once the captured set is spent, a consumer that launched later is not
// appended — the plan fails rather than waiting on a newcomer.
TEST(AutoAdmissionWait, AnExhaustedSetIsNotRefilledByANewConsumer) {
    ConfiguredState state;
    auto run = std::make_shared<WorkspaceRun>();
    auto first = std::make_shared<WorkspaceRun>();
    auto newcomer = std::make_shared<WorkspaceRun>();
    state->begin_plan(0, run, Phase::Committing);
    ASSERT_TRUE(state->capture_wait_set(0, Phase::Committing, {first}));
    const auto nothing_holds = [](const Consumer &) {
        return false;
    };
    ASSERT_TRUE(state->consume_finished_holder(0, Phase::Committing, nothing_holds));
    // A later report, naming a consumer that started after the first wait.
    EXPECT_FALSE(state->capture_wait_set(0, Phase::Committing, {newcomer}))
        << "the set is immutable, so it is exhausted rather than extended";
    EXPECT_TRUE(state->pending_wait_set(0, Phase::Committing).empty());
}

// The two stages hold separate sets, because the consumer population genuinely
// differs between staging inputs and committing regions — but the spent
// identities are the plan's and span both, so no retirement is used twice.
TEST(AutoAdmissionWait, StagesHoldSeparateSetsAndShareTheSpentIdentities) {
    ConfiguredState state;
    auto run = std::make_shared<WorkspaceRun>();
    auto first = std::make_shared<WorkspaceRun>();
    auto second = std::make_shared<WorkspaceRun>();
    auto third = std::make_shared<WorkspaceRun>();
    state->begin_plan(0, run, Phase::Staging);
    ASSERT_TRUE(state->capture_wait_set(0, Phase::Staging, {first, second}));
    const auto only_first_holds = [&](const Consumer &holder) {
        return holder == first;
    };
    ASSERT_TRUE(state->consume_finished_holder(0, Phase::Staging, only_first_holds));  // spends the second retirement

    state->set_phase(0, Phase::Committing);
    ASSERT_TRUE(state->capture_wait_set(0, Phase::Committing, {first, second, third}));
    const std::vector<Consumer> pending = state->pending_wait_set(0, Phase::Committing);
    const std::set<Consumer> as_set(pending.begin(), pending.end());
    EXPECT_EQ(as_set, (std::set<Consumer>{first, third}))
        << "The second consumer's retirement was already spent in staging";
}

// E36: a capacity decrease while a plan waits leaves the captured set — and so
// the number of waits it may still take — untouched. The bound is the identity
// directory, not a figure that can shrink underneath the plan.
TEST(AutoAdmissionWait, ACapacityDecreaseDoesNotShrinkACapturedWaitSet) {
    ConfiguredState state;
    auto run = std::make_shared<WorkspaceRun>();
    auto first = std::make_shared<WorkspaceRun>();
    auto second = std::make_shared<WorkspaceRun>();
    auto third = std::make_shared<WorkspaceRun>();
    state->note_proven(0);
    state->begin_plan(2, run, Phase::Committing);
    ASSERT_TRUE(state->capture_wait_set(2, Phase::Committing, {first, second, third}));
    ASSERT_EQ(state->pending_wait_set(2, Phase::Committing).size(), 3u);

    // Every other slot loses its proof, so the offer falls back to one set.
    state->clear_proven(0);
    ASSERT_EQ(state->affordable_sets(kDirectory), 1u);

    EXPECT_EQ(state->pending_wait_set(2, Phase::Committing).size(), 3u)
        << "the plan may still spend every identity it captured";
}

// A retry is the same submission continuing, so re-entering the plan under the
// attempt's new identity must not re-open the wait. Without this a plan would
// capture a fresh set on every attempt and wait once per live consumer for
// ever, which is the retry loop this design exists to avoid.
TEST(AutoAdmissionPlan, ARetryUnderANewIdentityKeepsTheWaitItAlreadySpent) {
    ConfiguredState state;
    auto run = std::make_shared<WorkspaceRun>();
    auto retry = std::make_shared<WorkspaceRun>();
    auto first = std::make_shared<WorkspaceRun>();
    auto second = std::make_shared<WorkspaceRun>();
    auto newcomer = std::make_shared<WorkspaceRun>();
    state->begin_plan(0, run, Phase::Committing);
    ASSERT_TRUE(state->capture_wait_set(0, Phase::Committing, {first, second}));
    const auto only_first_holds = [&](const Consumer &holder) {
        return holder == first;
    };
    ASSERT_TRUE(
        state->consume_finished_holder(0, Phase::Committing, only_first_holds)
    );  // spends the second retirement

    // The next attempt mints its own run identity; the plan is the same one.
    state->adopt_plan_attempt(0);
    state->begin_plan(0, retry, Phase::Committing);
    EXPECT_EQ(state->plan(0).run, retry);
    EXPECT_EQ(state->pending_wait_set(0, Phase::Committing), (std::vector<Consumer>{first}))
        << "The second consumer's retirement stays spent across the attempt boundary";
    // Still something to wait for — the first consumer has not finished — but the set it is
    // waiting on is the one captured at the first wait, so a consumer that
    // appeared since is not added to it.
    EXPECT_TRUE(state->capture_wait_set(0, Phase::Committing, {first, second, newcomer}));
    EXPECT_EQ(state->pending_wait_set(0, Phase::Committing), (std::vector<Consumer>{first}))
        << "The newcomer appeared after the first wait, so it neither extends nor rescues it";
}

// Only an ended plan starts clean, and that is what a completed commit or an
// abandonment does. Otherwise the slot's next occupant would inherit a wait
// set naming consumers it never named.
TEST(AutoAdmissionPlan, ANewRunOnASlotStartsWithNoWaitState) {
    ConfiguredState state;
    auto run = std::make_shared<WorkspaceRun>();
    auto retry = std::make_shared<WorkspaceRun>();
    auto first = std::make_shared<WorkspaceRun>();
    state->begin_plan(0, run, Phase::Committing);
    ASSERT_TRUE(state->capture_wait_set(0, Phase::Committing, {first}));
    state->note_parked(0, Park::Bytes);
    state->note_plan_stamped(0);
    state->note_input_staging_held(0);

    state->end_plan(0);
    state->adopt_plan_attempt(0);
    state->begin_plan(0, retry, Phase::Staging);
    const AutoAdmissionState::SlotPlan plan = state->plan(0);
    EXPECT_EQ(plan.run, retry);
    EXPECT_EQ(plan.parked, Park::None);
    EXPECT_FALSE(plan.plan_stamped);
    EXPECT_FALSE(plan.holds_input_staging);
    EXPECT_TRUE(state->pending_wait_set(0, Phase::Committing).empty());
}

// The wait hands back the attempt's own references, because the retry takes
// its own. Keeping them would leave one reference per attempt on a block only
// one attempt will ever use, and a block's reference table is finite.
TEST(AutoAdmissionPlan, AWaitGivesBackTheAttemptsOwnReferencesAndKeepsThePlan) {
    ConfiguredState state;
    auto run = std::make_shared<WorkspaceRun>();
    auto first = std::make_shared<WorkspaceRun>();
    state->begin_plan(0, run, Phase::Staging);
    state->note_input_staging_held(0);
    state->note_plan_stamped(0);
    ASSERT_TRUE(state->capture_wait_set(0, Phase::Staging, {first}));
    ASSERT_EQ(state->acquire_growth_token(0), Growth::Granted);

    state->note_attempt_refs_released(0, &run);

    const AutoAdmissionState::SlotPlan plan = state->plan(0);
    EXPECT_FALSE(plan.holds_input_staging) << "the attempt's reference is back";
    EXPECT_TRUE(plan.plan_stamped) << "the slot's saved plan is not the attempt's to discard";
    EXPECT_TRUE(state->holds_token(0)) << "it is still this context's one outstanding grower";
    EXPECT_EQ(state->pending_wait_set(0, Phase::Staging), (std::vector<Consumer>{first}));
}

// The growth permission is the context's, not the plan's, so it survives one
// plan replacing another on the same slot — the holder is still the one
// outstanding grower until it releases.
TEST(AutoAdmissionPlan, ARetryKeepsTheGrowthPermissionItAlreadyHeld) {
    ConfiguredState state;
    auto run = std::make_shared<WorkspaceRun>();
    auto retry = std::make_shared<WorkspaceRun>();
    state->begin_plan(0, run, Phase::Staging);
    ASSERT_EQ(state->acquire_growth_token(0), Growth::Granted);
    state->adopt_plan_attempt(0);
    state->begin_plan(0, retry, Phase::Staging);
    EXPECT_TRUE(state->holds_token(0)) << "the same submission is still the one outstanding grower";
    EXPECT_EQ(state->acquire_growth_token(0), Growth::Granted);
}

TEST(AutoAdmissionPlan, PlanStateRecordsWhatAnAbandonmentHasToGiveBack) {
    ConfiguredState state;
    auto run = std::make_shared<WorkspaceRun>();
    state->adopt_plan_attempt(1);
    state->begin_plan(1, run, Phase::Staging);
    state->note_input_staging_held(1);
    state->set_phase(1, Phase::Planned);
    state->note_plan_stamped(1);

    const AutoAdmissionState::SlotPlan plan = state->plan(1);
    EXPECT_EQ(plan.phase, Phase::Planned);
    EXPECT_EQ(plan.run, run);
    EXPECT_TRUE(plan.holds_input_staging);
    EXPECT_TRUE(plan.plan_stamped);

    state->end_plan(1);
    EXPECT_EQ(state->plan(1).phase, Phase::None);
    EXPECT_FALSE(state->plan(1).holds_input_staging);
}

// A plan parked before its inputs were staged owns neither a stamp nor a
// staging reference, which is what makes an abandonment at that stage safe
// without any of the later releases.
TEST(AutoAdmissionPlan, AStagingStageParkOwnsNeitherStampNorStaging) {
    ConfiguredState state;
    auto run = std::make_shared<WorkspaceRun>();
    state->begin_plan(0, run, Phase::Staging);
    state->note_parked(0, Park::Bytes);
    const AutoAdmissionState::SlotPlan plan = state->plan(0);
    EXPECT_FALSE(plan.plan_stamped);
    EXPECT_FALSE(plan.holds_input_staging);
    EXPECT_EQ(plan.phase, Phase::Staging);
}

// Claims are this thread's in-flight transaction, so a successor prepared on
// another thread cannot have its staged block rolled back by this one.
TEST(AutoAdmissionClaims, ClaimsAreThreadLocalAndClearedOnCommit) {
    AutoAdmissionState::ClaimScope prepare_claims;
    int marker = 0;
    AutoAdmissionState::Claim claim;
    claim.base = &marker;
    claim.run = std::make_shared<WorkspaceRun>();
    AutoAdmissionState::record_claim(claim);
    ASSERT_EQ(AutoAdmissionState::claims().size(), 1u);
    EXPECT_EQ(AutoAdmissionState::claims()[0].base, &marker);
    EXPECT_EQ(AutoAdmissionState::claims()[0].run, claim.run);
    AutoAdmissionState::commit_claims();
    EXPECT_TRUE(AutoAdmissionState::claims().empty());
}

TEST(AutoAdmissionClaims, ARegionsOwnBackingIsMarkedSoARollbackLeavesItPublished) {
    AutoAdmissionState::ClaimScope prepare_claims;
    int first = 0;
    int second = 0;
    AutoAdmissionState::Claim fresh;
    fresh.base = &first;
    fresh.was_region_backing = false;
    AutoAdmissionState::Claim reused;
    reused.base = &second;
    reused.was_region_backing = true;
    AutoAdmissionState::record_claim(fresh);
    AutoAdmissionState::record_claim(reused);
    ASSERT_EQ(AutoAdmissionState::claims().size(), 2u);
    EXPECT_FALSE(AutoAdmissionState::claims()[0].was_region_backing);
    EXPECT_TRUE(AutoAdmissionState::claims()[1].was_region_backing);
    AutoAdmissionState::commit_claims();
}

}  // namespace

TEST(AutoAdmissionPlan, AReservedRetryOwnsItsPlanBeforeAnyFalliblePreparation) {
    ConfiguredState state;
    auto run = std::make_shared<WorkspaceRun>();
    auto first = std::make_shared<WorkspaceRun>();
    auto second = std::make_shared<WorkspaceRun>();
    ASSERT_FALSE(state->adopt_plan_attempt(0));
    state->begin_plan(0, run, Phase::Committing);
    state->note_plan_stamped(0);
    ASSERT_EQ(state->acquire_growth_token(0), Growth::Granted);
    ASSERT_TRUE(state->capture_wait_set(0, Phase::Committing, {first, second}));
    ASSERT_TRUE(state->consume_finished_holder(0, Phase::Committing, [&](const Consumer &holder) {
        return holder == first;
    }));
    state->note_parked(0, Park::Bytes);
    state->note_attempt_refs_released(0, &run);

    // A retry can fail before bind. Its reservation must already have
    // disarmed the previous wait while retaining the saved graph.
    ASSERT_TRUE(state->waiting_for(0, &run));
    EXPECT_EQ(state->adopt_plan_attempt(0), run);
    const auto adopted = state->plan(0);
    EXPECT_FALSE(state->waiting_for(0, &run));
    EXPECT_EQ(adopted.phase, Phase::Committing);
    EXPECT_EQ(adopted.parked, Park::Bytes);
    EXPECT_TRUE(adopted.plan_stamped);
    EXPECT_TRUE(adopted.holds_token);
    EXPECT_FALSE(adopted.holds_input_staging);
    EXPECT_EQ(state->pending_wait_set(0, Phase::Committing), (std::vector<Consumer>{first}));
    EXPECT_EQ(adopted.consumed, (std::vector<Consumer>{second}));
    // The matching cleanup ends both the host plan and its growth permission.
    state->end_plan(0);
    EXPECT_TRUE(state->token_free());
    EXPECT_EQ(state->plan(0).phase, Phase::None);

    state->adopt_plan_attempt(1);
    EXPECT_EQ(state->plan(1).phase, Phase::None) << "reservation alone creates no plan for a fresh run";
}

TEST(AutoAdmissionClaims, ScopeRetainsClaimsThroughExceptionCleanup) {
    EXPECT_FALSE(AutoAdmissionState::has_claim_scope());
    auto run = std::make_shared<WorkspaceRun>();
    {
        AutoAdmissionState::ClaimScope transaction;
        try {
            AutoAdmissionState::Claim claim;
            claim.run = run;
            AutoAdmissionState::record_claim(claim);
            throw 1;
        } catch (int) {
            ASSERT_EQ(AutoAdmissionState::claims().size(), 1u);
            EXPECT_EQ(AutoAdmissionState::claims()[0].run, run);
            AutoAdmissionState::commit_claims();
        }
    }
    EXPECT_FALSE(AutoAdmissionState::has_claim_scope());
}

TEST(AutoAdmissionClaims, ConcurrentScopesOwnIndependentLedgers) {
    AutoAdmissionState::ClaimScope transaction;
    AutoAdmissionState::Claim claim;
    claim.run = std::make_shared<WorkspaceRun>();
    AutoAdmissionState::record_claim(claim);
    std::thread other([] {
        EXPECT_FALSE(AutoAdmissionState::has_claim_scope());
        AutoAdmissionState::ClaimScope transaction;
        EXPECT_TRUE(AutoAdmissionState::claims().empty());
        AutoAdmissionState::Claim claim;
        claim.run = std::make_shared<WorkspaceRun>();
        AutoAdmissionState::record_claim(claim);
        AutoAdmissionState::commit_claims();
    });
    other.join();
    ASSERT_EQ(AutoAdmissionState::claims().size(), 1u);
    EXPECT_EQ(AutoAdmissionState::claims()[0].run, claim.run);
    AutoAdmissionState::commit_claims();
}
