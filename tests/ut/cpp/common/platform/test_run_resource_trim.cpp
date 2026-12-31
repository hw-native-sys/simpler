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
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

#include "host/arena_replacement_transaction.h"
#include "host/run_resource_growth.h"
#include "runtime_c_api.h"

namespace {

using Phase = AutoAdmissionState::Phase;

constexpr std::size_t kRegionCount = static_cast<std::size_t>(WorkspaceManager::ArenaRegion::kCount);
constexpr std::size_t kHeap = static_cast<std::size_t>(WorkspaceManager::ArenaRegion::GmHeap);

/**
 * A device allocator with a finite extent, so a refusal is reproducible.
 *
 * The pressure this feature answers is the allocator's own: it returns nothing
 * and names no figure, which is why nothing above it queries free capacity. A
 * unit test cannot exhaust real HBM, so the extent stands in for it — and no
 * ledger byte limit is set, because the default managed context enforces none
 * and the ledger's own quota path would otherwise reclaim and hide the point.
 */
class BoundedBackend {
public:
    explicit BoundedBackend(std::uint64_t capacity) :
        capacity_(capacity) {}

    WorkspaceManager::Backend ops() {
        WorkspaceManager::Backend b;
        b.ctx = this;
        b.acquire = [](void *ctx, std::size_t bytes) -> void * {
            return static_cast<BoundedBackend *>(ctx)->acquire(bytes);
        };
        b.release = [](void *ctx, void *base, int *platform_rc) {
            return static_cast<BoundedBackend *>(ctx)->release(base, platform_rc);
        };
        return b;
    }

    void *acquire(std::size_t bytes) {
        ++acquire_calls;
        if (used_ + bytes > capacity_) {
            ++refusals;
            return nullptr;
        }
        next_ += 0x1000;
        void *base = reinterpret_cast<void *>(next_);
        live[base] = bytes;
        used_ += bytes;
        return base;
    }

    WorkspaceManager::ReleaseOutcome release(void *base, int *platform_rc) {
        released.push_back(base);
        if (before_release != nullptr) before_release(base);
        if (fail_release_of == base) {
            if (platform_rc != nullptr) *platform_rc = fail_release_rc;
            return WorkspaceManager::ReleaseOutcome::FreeFailed;
        }
        if (keep_mapped_of == base) {
            if (platform_rc != nullptr) *platform_rc = -9;
            return WorkspaceManager::ReleaseOutcome::StillMapped;
        }
        auto it = live.find(base);
        if (it != live.end()) {
            used_ -= it->second;
            live.erase(it);
        }
        return WorkspaceManager::ReleaseOutcome::Freed;
    }

    std::uint64_t free_bytes() const { return capacity_ - used_; }

    void *fail_release_of{nullptr};
    int fail_release_rc{-7};
    void *keep_mapped_of{nullptr};
    // Observed at the instant of the platform free, which is where the
    // detach-before-free ordering is either true or not.
    void (*before_release)(void *base){nullptr};
    int acquire_calls{0};
    int refusals{0};
    std::vector<void *> released;
    std::map<void *, std::size_t> live;

private:
    std::uint64_t capacity_;
    std::uint64_t used_{0};
    std::uintptr_t next_{0x200000};
};

// The bounded device backend drives the production admission, ledger,
// arena transaction and staging trim under allocation pressure.
class Endpoint {
    AutoAdmissionState::ClaimScope prepare_claims_;

public:
    Endpoint(std::size_t sets, std::uint64_t capacity, bool sizes_itself = true, std::size_t base_align = 1) :
        backend(capacity),
        base_align_(base_align) {
        AutoAdmissionState::claims().clear();
        ledger.configure(backend.ops());
        // An endpoint a caller configured never asks, which is what leaves the
        // admission state holding nothing and every decision below inert.
        if (sizes_itself) admission.configure(sets);
        staging_.resize(sets);
        reserved_slot_.assign(sets, false);
        announces_.resize(sets);
        banks_.reserve(sets);
        for (std::size_t i = 0; i < sets; ++i) {
            banks_.push_back(std::make_unique<Bank>(this));
            announces_[i] = {this, i};
        }
    }

    std::size_t trim_passes{0};
    void reclaim_after_refusal(uint32_t requesting_slot) {
        ++trim_passes;
        trim(requesting_slot);
        ledger.reclaim_obsolete();
    }

    void *staging(std::size_t slot) const { return staging_[slot].base; }
    void reserve(std::size_t slot) { reserved_slot_[slot] = true; }
    void release_reservation(std::size_t slot) { reserved_slot_[slot] = false; }

    /** The one fact a holder needs before it is worth waiting for. */
    void report_launched(const WorkspaceManager::Run &run) {
        ledger.note_run_fact(run, WorkspaceManager::RunFact::Launched);
    }

    /** Every fact a run reports as its phases produce them. */
    void retire(const WorkspaceManager::Run &run) {
        ledger.note_run_fact(run, WorkspaceManager::RunFact::Launched);
        ledger.note_run_fact(run, WorkspaceManager::RunFact::DrainAttempted);
        ledger.note_run_fact(run, WorkspaceManager::RunFact::DrainProvedComplete);
        ledger.note_run_fact(run, WorkspaceManager::RunFact::BindingsReleased);
    }

    // ------------------------------------------------------------ the paths

    /** `DeviceRunnerBase::acquire_retained_temp`'s managed branch. */
    int grow_staging(std::size_t slot, const WorkspaceManager::Run &run, std::size_t bytes) {
        const uint32_t s = static_cast<uint32_t>(slot);
        RunResourceGrowth growth(ledger, admission);
        const int permission = growth.claim_permission(s, run, Phase::Staging);
        if (permission != 0) return permission;
        plan_run_ = run;
        plan_region_ = WorkspaceManager::staging_region(s);
        void *grown = nullptr;
        const GrowthAttempt outcome = growth.attempt_with_one_retry(
            /*rollback_before_retry=*/false,
            [&] {
                WorkspaceManager::AcquireRefusal why = WorkspaceManager::AcquireRefusal::None;
                grown = ledger.acquire(plan_region_, plan_run_, bytes, &why);
                return grown ? GrowthAttempt::Served : classify_growth_refusal(why);
            },
            [&] {
                reclaim_after_refusal(s);
            }
        );
        if (grown == nullptr) {
            const int refusal = growth.report_refusal(s, Phase::Staging, bytes, outcome);
            return refusal != 0 ? refusal : PTO_RUNTIME_ERR_INTERNAL;
        }
        staging_[slot] = {grown, bytes};
        ledger.note_published(plan_region_, grown);
        admission.note_input_staging_held(s);
        return 0;
    }

    // The toy byte budgets describe payloads. Alignment one makes raw ledger
    // charges equal those payloads; production retains its device alignment.
    /** `DeviceRunnerBase::setup_static_arena`: the whole bank staged together. */
    int commit_arena(
        std::size_t slot, std::size_t bank, const WorkspaceManager::Run &run, const std::size_t (&sizes)[kRegionCount]
    ) {
        const uint32_t s = static_cast<uint32_t>(slot);
        RunResourceGrowth growth(ledger, admission);
        std::array<ArenaRegionRequest, kRegionCount> requests = bank_requests(bank, sizes);
        bool needs_growth = false;
        for (std::size_t i = 0; i < kRegionCount; ++i) {
            if (arena_region_action(requests[i]) == ArenaRegionAction::Replace) needs_growth = true;
        }
        if (needs_growth) {
            const int permission = growth.claim_permission(s, run, Phase::Committing);
            if (permission != 0) return permission;
        }
        plan_run_ = run;
        const GrowthAttempt outcome = growth.attempt_with_one_retry(
            /*rollback_before_retry=*/true,
            [&] {
                last_refusal_ = WorkspaceManager::AcquireRefusal::None;
                const auto result = run_bank_arena_setup(requests.data(), kRegionCount, base_align_);
                return result.rc == 0 ? GrowthAttempt::Served : classify_growth_refusal(last_refusal_);
            },
            [&] {
                reclaim_after_refusal(s);
            }
        );
        if (outcome != GrowthAttempt::Served) {
            const int refusal = growth.report_refusal(s, Phase::Committing, sizes[kHeap], outcome);
            return refusal != 0 ? refusal : PTO_RUNTIME_ERR_INTERNAL;
        }
        // The transaction already published its replacements. A later failure
        // while attaching consumers cannot roll them back as staged claims.
        AutoAdmissionState::commit_claims();
        if (refuse_reference) return PTO_RUNTIME_ERR_INTERNAL;
        for (std::size_t i = 0; i < kRegionCount; ++i) {
            if (!requests[i].arena->is_committed()) continue;
            void *owned = requests[i].arena->raw_backing();
            EXPECT_TRUE(ledger.reference(owned, run));
            ledger.note_published(
                WorkspaceManager::arena_region(
                    static_cast<uint32_t>(bank), static_cast<WorkspaceManager::ArenaRegion>(i)
                ),
                owned
            );
        }
        AutoAdmissionState::commit_claims();
        return 0;
    }

    // A bank committed outside any run plan belongs to the context.
    int commit_context_arena(std::size_t bank, const std::size_t (&sizes)[kRegionCount]) {
        plan_run_ = nullptr;
        std::array<ArenaRegionRequest, kRegionCount> requests = bank_requests(bank, sizes);
        const BankArenaSetupOutcome outcome = run_bank_arena_setup(requests.data(), kRegionCount, base_align_);
        if (outcome.rc != 0) return outcome.rc;
        for (std::size_t i = 0; i < kRegionCount; ++i) {
            if (!requests[i].arena->is_committed()) continue;
            ledger.note_published(
                WorkspaceManager::arena_region(
                    static_cast<uint32_t>(bank), static_cast<WorkspaceManager::ArenaRegion>(i)
                ),
                requests[i].arena->raw_backing()
            );
        }
        AutoAdmissionState::commit_claims();
        return 0;
    }

    /** `DeviceRunnerBase::note_run_resources_proven`. */
    void note_proven(std::size_t slot) {
        const uint32_t s = static_cast<uint32_t>(slot);
        admission.note_proven(s);
        AutoAdmissionState::commit_claims();
        admission.end_plan(s);
    }

    std::size_t trim(uint32_t requesting_slot) {
        return admission.trim_idle_staging(requesting_slot, reserved_slot_, [this](uint32_t slot) {
            auto &storage = staging_[slot];
            return ledger.detach_idle_staging(slot, storage.base, storage.capacity);
        });
    }

    bool still_blocked(std::size_t slot, Phase phase) {
        return RunResourceGrowth(ledger, admission).still_blocked(static_cast<uint32_t>(slot), phase);
    }

    /** The committed backing of one region, as the ledger knows it. */
    void *region_backing(std::size_t bank, std::size_t region) const {
        return banks_[bank]->region(region).raw_backing();
    }

    WorkspaceManager ledger;
    AutoAdmissionState admission;
    BoundedBackend backend;
    bool refuse_reference{false};

private:
    /** One bank's three arenas, allocating through the ledger. */
    struct Bank {
        explicit Bank(Endpoint *owner) :
            gm_heap(&alloc, &free_backing, owner),
            gm_sm(&alloc, &free_backing, owner),
            runtime_pool(&alloc, &free_backing, owner) {}

        DeviceArena &region(std::size_t index) { return index == 0 ? gm_heap : (index == 1 ? gm_sm : runtime_pool); }
        const DeviceArena &region(std::size_t index) const {
            return index == 0 ? gm_heap : (index == 1 ? gm_sm : runtime_pool);
        }

        DeviceArena gm_heap;
        DeviceArena gm_sm;
        DeviceArena runtime_pool;
        std::size_t cached[kRegionCount]{0, 0, 0};
    };

    // `DeviceRunnerBase::acquire_arena_backing`: the region is named by the
    // announce, because the callback's own arguments carry only a byte count.
    static void *alloc(void *ctx, std::size_t size) {
        auto *self = static_cast<Endpoint *>(ctx);
        WorkspaceManager::AcquireRefusal why = WorkspaceManager::AcquireRefusal::None;
        void *base = self->ledger.acquire(self->plan_region_, self->plan_run_, size, &why);
        if (base == nullptr) {
            self->last_refusal_ = why;
            return nullptr;
        }
        AutoAdmissionState::Claim claim;
        claim.base = base;
        claim.run = self->plan_run_;
        claim.was_region_backing = base == self->plan_region_backing_;
        AutoAdmissionState::record_claim(claim);
        return base;
    }

    // `DeviceRunnerBase::release_arena_backing`: a managed block belongs to the
    // ledger, so the arena dropping its base is not permission to free.
    static void free_backing(void *ctx, void *p) {
        auto *self = static_cast<Endpoint *>(ctx);
        EXPECT_TRUE(self->ledger.owns(p)) << "an unmanaged block reached the managed path";
    }

    static void announce_region(void *ctx, std::size_t region_index) {
        const auto &announce = *static_cast<BankAnnounce *>(ctx);
        auto *self = announce.endpoint;
        self->plan_region_ = WorkspaceManager::arena_region(
            static_cast<uint32_t>(announce.bank), static_cast<WorkspaceManager::ArenaRegion>(region_index)
        );
        self->plan_region_backing_ = self->banks_[announce.bank]->region(region_index).raw_backing();
    }

    // `note_arena_region_disposition`: the region stops publishing the block,
    // and the ledger — not the arena — owns whether its bytes may go back.
    static void region_gave_up(void *ctx, std::size_t region_index, ArenaRegionDisposition what, void *base) {
        auto *self = static_cast<Endpoint *>(ctx);
        (void)region_index;
        (void)what;
        (void)self->ledger.note_unpublished(base);
    }

    std::array<ArenaRegionRequest, kRegionCount>
    bank_requests(std::size_t bank, const std::size_t (&sizes)[kRegionCount]) {
        Bank &b = *banks_[bank];
        static constexpr const char *kNames[kRegionCount] = {"gm_heap", "gm_sm", "runtime_pool"};
        std::array<ArenaRegionRequest, kRegionCount> requests{};
        for (std::size_t i = 0; i < kRegionCount; ++i) {
            requests[i].arena = &b.region(i);
            requests[i].cached_size = &b.cached[i];
            requests[i].requested_size = sizes[i];
            requests[i].name = kNames[i];
            requests[i].announce = &announce_region;
            requests[i].announce_ctx = &announces_[bank];
            requests[i].disposition = &region_gave_up;
            requests[i].disposition_ctx = this;
        }
        return requests;
    }

    std::size_t base_align_;
    struct Staging {
        void *base{nullptr};
        size_t capacity{0};
    };
    std::vector<Staging> staging_;
    std::vector<bool> reserved_slot_;
    std::vector<std::unique_ptr<Bank>> banks_;
    struct BankAnnounce {
        Endpoint *endpoint;
        std::size_t bank;
    };
    std::vector<BankAnnounce> announces_;
    WorkspaceManager::RegionKey plan_region_{};
    void *plan_region_backing_{nullptr};
    WorkspaceManager::Run plan_run_;
    WorkspaceManager::AcquireRefusal last_refusal_{WorkspaceManager::AcquireRefusal::None};
};

TEST(RunResourceGrowthTrim, IdleStagingFundsArenaGrowthWithoutUnpublishingAnotherRegion) {
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    Endpoint e(4, /*capacity=*/60);
    const std::size_t twenty[kRegionCount] = {20, 0, 0};
    ASSERT_EQ(e.grow_staging(2, run, 30), 0);
    ASSERT_EQ(e.commit_arena(2, 0, run, twenty), 0);
    e.note_proven(2);
    e.retire(run);
    void *const idle = e.staging(2);
    void *const backing = e.region_backing(0, kHeap);
    ASSERT_NE(idle, nullptr);
    ASSERT_NE(backing, nullptr);
    ASSERT_EQ(e.backend.free_bytes(), 10u);

    const std::size_t forty[kRegionCount] = {40, 0, 0};
    ASSERT_EQ(e.commit_arena(1, 1, peer, forty), 0);
    EXPECT_EQ(e.backend.refusals, 1);
    EXPECT_EQ(e.backend.free_bytes(), 0u);
    EXPECT_FALSE(e.ledger.owns(idle));
    EXPECT_FALSE(e.admission.proven(2));
    EXPECT_EQ(e.region_backing(0, kHeap), backing);
    EXPECT_TRUE(e.ledger.owns(backing));
}

// Returning 30 bytes of idle staging is insufficient until the launched
// consumer retires and returns its 20 bytes.
TEST(RunResourceGrowthWait, ARefusedPlanWaitsForALaunchedHolderAndThenFits) {
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    auto third = std::make_shared<WorkspaceRun>();
    auto fourth = std::make_shared<WorkspaceRun>();
    Endpoint e(4, /*capacity=*/60);

    e.reserve(2);
    ASSERT_EQ(e.grow_staging(2, run, 30), 0);
    e.note_proven(2);
    e.retire(run);
    e.release_reservation(2);

    e.reserve(0);
    ASSERT_EQ(e.grow_staging(0, peer, 20), 0);
    e.note_proven(0);
    e.report_launched(peer);
    ASSERT_EQ(e.backend.free_bytes(), 10u);

    // 45 does not fit in 10, nor in the 40 the trim of slot 2 produces.
    e.reserve(1);
    const std::size_t forty_five[kRegionCount] = {45, 0, 0};
    EXPECT_EQ(e.commit_arena(1, 1, third, forty_five), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    EXPECT_EQ(e.admission.pending_wait_set(1, Phase::Committing).size(), 1u)
        << "the launched holder on slot 0 is the one thing to wait for";
    EXPECT_EQ(e.backend.free_bytes(), 40u) << "the idle set came back even though it was not enough";
    EXPECT_TRUE(e.still_blocked(1, Phase::Committing)) << "slot 0 is still holding";

    // Slot 0 finishes. Its references drop, which is what the wait was for.
    e.retire(peer);
    e.release_reservation(0);
    EXPECT_FALSE(e.still_blocked(1, Phase::Committing));

    // One re-activation, paid for by one real retirement: the holder's set is
    // now idle, so the trim takes it and the retry fits.
    EXPECT_EQ(e.commit_arena(1, 1, fourth, forty_five), 0);
    EXPECT_FALSE(e.admission.proven(0)) << "slot 0's set was trimmed to serve this one";
    EXPECT_EQ(e.admission.affordable_sets(4), 1u) << "nothing is proven but the set being committed";
}

// The staging half of the same two steps, and the ordering asserted where it
// matters: at the instant of the platform free, the slot must already have
// stopped naming the address.
TEST(RunResourceGrowthTrim, AnIdleStagingBlockIsDetachedBeforeItIsFreed) {
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    static Endpoint *observed = nullptr;
    static void *detached = nullptr;
    Endpoint e(4, /*capacity=*/50);
    observed = &e;
    detached = nullptr;
    e.backend.before_release = [](void *base) {
        if (base != detached) return;
        EXPECT_FALSE(observed->admission.proven(2));
        EXPECT_EQ(observed->staging(2), nullptr) << "the slot still named the block the platform is taking back";
    };

    e.reserve(2);
    ASSERT_EQ(e.grow_staging(2, run, 30), 0);
    EXPECT_EQ(e.trim_passes, 0u);
    e.note_proven(2);
    e.retire(run);
    e.release_reservation(2);
    detached = e.staging(2);
    ASSERT_NE(detached, nullptr);

    e.reserve(1);
    ASSERT_EQ(e.grow_staging(1, peer, 40), 0);
    EXPECT_EQ(e.trim_passes, 1u);
    EXPECT_EQ(e.staging(2), nullptr);
    EXPECT_FALSE(e.ledger.owns(detached));
    EXPECT_FALSE(e.admission.proven(2));
    EXPECT_EQ(e.backend.refusals, 1);
    observed = nullptr;
}

// Staging under pressure with nothing to trim: the plan parks on the launched
// holder and succeeds once that holder's set has been given back.
TEST(RunResourceGrowthWait, AStagingRefusalWaitsForALaunchedHolderAndThenFits) {
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    auto third = std::make_shared<WorkspaceRun>();
    Endpoint e(4, /*capacity=*/40);
    e.reserve(0);
    ASSERT_EQ(e.grow_staging(0, run, 25), 0);
    e.note_proven(0);
    e.report_launched(run);

    e.reserve(1);
    EXPECT_EQ(e.grow_staging(1, peer, 30), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    EXPECT_EQ(e.admission.pending_wait_set(1, Phase::Staging).size(), 1u);

    e.retire(run);
    e.release_reservation(0);
    ASSERT_FALSE(e.still_blocked(1, Phase::Staging));
    EXPECT_EQ(e.grow_staging(1, third, 30), 0);
    EXPECT_FALSE(e.admission.proven(0));
}

// F2's shape on its own: the holder occupies another set, so its region keys
// are never the candidate's. A candidate whose own keys decide the wait set
// finds nothing — a set being offered for the first time has no prior holder of
// its own keys at all — and fails where it should have waited.
TEST(RunResourceGrowthWait, AHolderOnAnotherSetIsFoundThoughItsRegionKeysDiffer) {
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    Endpoint e(4, /*capacity=*/40);
    const std::size_t twenty[kRegionCount] = {20, 0, 0};
    e.reserve(0);
    ASSERT_EQ(e.commit_arena(0, 0, run, twenty), 0);
    e.note_proven(0);
    e.report_launched(run);

    // The holder's blocks are keyed to bank 0; the candidate asks about bank 1,
    // and has never held anything of its own.
    const auto holders = e.ledger.eligible_holders();
    ASSERT_EQ(holders.size(), 1u);
    EXPECT_EQ(holders[0], run);

    e.reserve(1);
    const std::size_t thirty[kRegionCount] = {30, 0, 0};
    EXPECT_EQ(e.commit_arena(1, 1, peer, thirty), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT)
        << "the predecessor is the named releaser";
    EXPECT_EQ(e.admission.pending_wait_set(1, Phase::Committing).size(), 1u);
}

// Launched is what makes a holder worth waiting for. A run that has only
// prepared is queued behind the same grower as the caller, so it cannot retire
// while the caller waits and naming it would be a wait nothing can end.
TEST(RunResourceGrowthWait, APreparedButUnlaunchedHolderIsNotSomethingToWaitFor) {
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    Endpoint e(4, /*capacity=*/40);
    const std::size_t twenty[kRegionCount] = {20, 0, 0};
    e.reserve(0);
    ASSERT_EQ(e.commit_arena(0, 0, run, twenty), 0);
    e.note_proven(0);
    // No Launched fact: this run has committed its resources and nothing else.

    const auto holders = e.ledger.eligible_holders();
    EXPECT_TRUE(holders.empty());

    e.reserve(1);
    const std::size_t thirty[kRegionCount] = {30, 0, 0};
    EXPECT_EQ(e.commit_arena(1, 1, peer, thirty), SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
}

TEST(RunResourceGrowthWait, TheAskingRunIsNeverItsOwnHolder) {
    auto run = std::make_shared<WorkspaceRun>();
    Endpoint e(4, /*capacity=*/40);
    const std::size_t twenty[kRegionCount] = {20, 0, 0};
    e.reserve(0);
    ASSERT_EQ(e.commit_arena(0, 0, run, twenty), 0);
    e.report_launched(run);

    const auto holders = e.ledger.eligible_holders();
    EXPECT_FALSE(e.admission.capture_wait_set(0, Phase::Committing, holders));
}

TEST(RunResourceGrowthWait, ARetiredHolderIsAlreadyDischarged) {
    auto run = std::make_shared<WorkspaceRun>();
    Endpoint e(4, /*capacity=*/40);
    const std::size_t twenty[kRegionCount] = {20, 0, 0};
    e.reserve(0);
    ASSERT_EQ(e.commit_arena(0, 0, run, twenty), 0);
    e.retire(run);

    const auto holders = e.ledger.eligible_holders();
    EXPECT_TRUE(holders.empty());
}

// Once the captured set is spent and the request still cannot be served, the
// plan takes the typed failure rather than waiting on a consumer that launched
// since — the set is immutable, so it is exhausted rather than extended.
TEST(RunResourceGrowthWait, AnExhaustedWaitSetFailsRatherThanWaitingAgain) {
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    auto third = std::make_shared<WorkspaceRun>();
    Endpoint e(4, /*capacity=*/40);
    const std::size_t twenty[kRegionCount] = {20, 0, 0};
    e.reserve(0);
    ASSERT_EQ(e.commit_arena(0, 0, run, twenty), 0);
    e.note_proven(0);
    e.report_launched(run);

    e.reserve(1);
    const std::size_t too_much[kRegionCount] = {40, 0, 0};
    ASSERT_EQ(e.commit_arena(1, 1, peer, too_much), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    ASSERT_EQ(e.admission.pending_wait_set(1, Phase::Committing).size(), 1u);

    e.retire(run);
    e.release_reservation(0);
    ASSERT_FALSE(e.still_blocked(1, Phase::Committing));
    // One byte more than the whole device: the retry refuses and the captured
    // set has nothing left to spend.
    const std::size_t impossible[kRegionCount] = {41, 0, 0};
    EXPECT_EQ(e.commit_arena(1, 1, third, impossible), SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
    EXPECT_TRUE(e.admission.pending_wait_set(1, Phase::Committing).empty());
}

// A quarantined block's storage never comes back, so its holder is not a
// releaser and its backing is not trimmable. This is the stop-unknown case the
// ledger can see: a context destroyed before its run's facts completed.
TEST(RunResourceGrowthTrim, QuarantinedBackingIsNeitherAHolderNorTrimmable) {
    auto run = std::make_shared<WorkspaceRun>();
    Endpoint e(4, /*capacity=*/40);
    e.reserve(0);
    ASSERT_EQ(e.grow_staging(0, run, 20), 0);
    e.note_proven(0);
    e.report_launched(run);
    void *held = e.staging(0);
    e.release_reservation(0);
    e.ledger.note_run_fact(run, WorkspaceManager::RunFact::ContextDestroyed);

    EXPECT_EQ(e.ledger.block_state(held), WorkspaceManager::BlockState::Quarantined);
    EXPECT_FALSE(e.ledger.idle_backing(held));
    size_t capacity = 20;
    EXPECT_FALSE(e.ledger.detach_idle_staging(0, held, capacity));
    const auto holders = e.ledger.eligible_holders();
    EXPECT_TRUE(holders.empty());

    EXPECT_EQ(e.trim(1), 0u);
    EXPECT_TRUE(e.backend.released.empty());
}

// A release that failed leaves ownership of the allocation unknown, so the
// block is not offered again by any path.
TEST(RunResourceGrowthTrim, ReleaseUnconfirmedBackingIsNotTrimmedAgain) {
    auto run = std::make_shared<WorkspaceRun>();
    Endpoint e(4, /*capacity=*/60);
    e.reserve(2);
    ASSERT_EQ(e.grow_staging(2, run, 30), 0);
    e.note_proven(2);
    e.retire(run);
    e.release_reservation(2);

    void *idle = e.staging(2);
    e.backend.fail_release_of = idle;
    ASSERT_EQ(e.trim(1), 1u);
    EXPECT_NE(e.ledger.reclaim_obsolete(), 0);
    EXPECT_EQ(e.ledger.block_state(idle), WorkspaceManager::BlockState::ReleaseUnconfirmed);
    EXPECT_FALSE(e.ledger.idle_backing(idle));
    size_t capacity = 30;
    EXPECT_FALSE(e.ledger.detach_idle_staging(2, idle, capacity));
}

// A failed free degrades the ledger, and a degraded ledger publishes nothing
// further — so the growth that follows is a failure to report rather than a
// wait, however many launched holders exist.
TEST(RunResourceGrowthWait, ADegradedLedgerFailsInsteadOfWaiting) {
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    auto third = std::make_shared<WorkspaceRun>();
    Endpoint e(4, /*capacity=*/60);
    const std::size_t ten[kRegionCount] = {10, 0, 0};
    e.reserve(2);
    ASSERT_EQ(e.grow_staging(2, run, 30), 0);
    e.note_proven(2);
    e.retire(run);
    e.release_reservation(2);

    e.reserve(0);
    ASSERT_EQ(e.commit_arena(0, 0, peer, ten), 0);
    e.note_proven(0);
    e.report_launched(peer);

    // The one block the trim can take is the one whose free will fail.
    e.backend.fail_release_of = e.staging(2);
    e.reserve(1);
    const std::size_t too_much[kRegionCount] = {40, 0, 0};
    EXPECT_EQ(e.commit_arena(1, 1, third, too_much), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_TRUE(e.admission.pending_wait_set(1, Phase::Committing).empty())
        << "a degraded ledger offers nothing to wait for";
}

// A block whose host mapping could not be dropped cannot be handed to another
// allocation at all, so it is excluded from the trim and from the wait set.
TEST(RunResourceGrowthTrim, StillMappedBackingIsExcluded) {
    auto run = std::make_shared<WorkspaceRun>();
    Endpoint e(4, /*capacity=*/60);
    e.reserve(2);
    ASSERT_EQ(e.grow_staging(2, run, 30), 0);
    e.note_proven(2);
    e.retire(run);
    e.release_reservation(2);
    void *idle = e.staging(2);
    ASSERT_TRUE(e.ledger.note_mapping_unregister_failed(idle));

    EXPECT_FALSE(e.ledger.idle_backing(idle));
    EXPECT_EQ(e.trim(1), 0u);
}

// Busy is decided by what holds a set, never by what its blocks look like: a
// live run's set is unreferenced only in the instant between its facts, and
// trimming it would take storage out from under executing work.
TEST(RunResourceGrowthTrim, AReservedSetIsNeverTrimmedHoweverIdleItsBlocksLook) {
    auto run = std::make_shared<WorkspaceRun>();
    Endpoint e(4, /*capacity=*/60);
    e.reserve(2);
    ASSERT_EQ(e.grow_staging(2, run, 30), 0);
    e.note_proven(2);
    e.retire(run);  // references dropped, but the reservation is still held

    void *idle = e.staging(2);
    EXPECT_TRUE(e.ledger.idle_backing(idle)) << "the ledger sees no consumer";
    EXPECT_EQ(e.trim(1), 0u) << "its owner still holds it";
    EXPECT_TRUE(e.ledger.owns(idle));
}

// The requesting set is excluded by name, so a refusal still leaves it naming
// everything it had.
TEST(RunResourceGrowthTrim, TheRequestingSetIsExcludedFromItsOwnTrim) {
    auto run = std::make_shared<WorkspaceRun>();
    Endpoint e(4, /*capacity=*/60);
    ASSERT_EQ(e.grow_staging(1, run, 30), 0);
    e.note_proven(1);
    e.retire(run);

    void *own = e.staging(1);
    EXPECT_EQ(e.trim(1), 0u);
    EXPECT_TRUE(e.ledger.owns(own));
    EXPECT_TRUE(e.admission.proven(1));
}

TEST(RunResourceGrowthTrim, AParkedPlanKeepsOnlyItsOwnStaging) {
    Endpoint e(4, /*capacity=*/60);
    for (uint32_t slot : {2u, 3u}) {
        auto run = std::make_shared<WorkspaceRun>();
        ASSERT_EQ(e.grow_staging(slot, run, 30), 0);
        e.note_proven(slot);
        e.retire(run);
    }

    auto parked = std::make_shared<WorkspaceRun>();
    e.admission.begin_plan(3, parked, Phase::Committing);
    void *const kept = e.staging(3);
    ASSERT_TRUE(e.ledger.idle_backing(kept));
    EXPECT_EQ(e.trim(1), 1u);
    EXPECT_EQ(e.staging(3), kept);
    EXPECT_TRUE(e.admission.proven(3));
    EXPECT_EQ(e.staging(2), nullptr);
    EXPECT_FALSE(e.admission.proven(2));
}

TEST(RunResourceGrowthTrim, ABankWithOneLiveRegionKeepsEveryRegion) {
    auto run = std::make_shared<WorkspaceRun>();
    Endpoint e(4, /*capacity=*/90);
    const std::size_t two_regions[kRegionCount] = {20, 20, 0};
    e.reserve(2);
    ASSERT_EQ(e.commit_arena(2, 2, run, two_regions), 0);
    e.note_proven(2);
    e.release_reservation(2);
    // Only the heap's consumer went away.
    void *heap = e.region_backing(2, kHeap);
    void *sm = e.region_backing(2, 1);
    ASSERT_TRUE(e.ledger.release_ref(heap, run));

    EXPECT_TRUE(e.ledger.idle_backing(heap));
    EXPECT_FALSE(e.ledger.idle_backing(sm));
    EXPECT_EQ(e.trim(1), 0u);
    EXPECT_TRUE(e.ledger.owns(heap));
    EXPECT_TRUE(e.ledger.owns(sm));
}

TEST(RunResourceGrowthTrim, AContextOwnedBankIsNotAnIdleSet) {
    Endpoint e(4, /*capacity=*/60);
    const std::size_t thirty[kRegionCount] = {30, 0, 0};
    ASSERT_EQ(e.commit_context_arena(2, thirty), 0);
    void *backing = e.region_backing(2, kHeap);
    ASSERT_NE(backing, nullptr);

    EXPECT_FALSE(e.ledger.idle_backing(backing));
    EXPECT_EQ(e.trim(1), 0u);
    EXPECT_TRUE(e.ledger.owns(backing));
    EXPECT_TRUE(e.backend.released.empty());
}

// A refused transaction gives back every reference it took, which is what makes
// the storage it staged recoverable. Keeping them would leave the bytes charged
// and referenced until the whole run retired — which a plan that resumes never
// does.
TEST(RunResourceGrowthTrim, ARefusedTransactionLeavesNoClaimCharged) {
    auto run = std::make_shared<WorkspaceRun>();
    Endpoint e(4, /*capacity=*/50);
    const std::size_t two_regions[kRegionCount] = {20, 40, 0};
    e.reserve(1);
    // The heap stages 20, then the shared-memory region's 40 cannot be served:
    // the transaction holds both peaks at once and publishes neither.
    EXPECT_NE(e.commit_arena(1, 1, run, two_regions), 0);
    EXPECT_EQ(e.backend.acquire_calls, 4) << "both attempts stage heap then refuse the second region";
    EXPECT_EQ(e.backend.refusals, 2);
    EXPECT_EQ(e.backend.released.size(), 1u) << "first staged allocation was rolled back before retry";
    EXPECT_EQ(e.ledger.reclaim_obsolete(), 0);
    EXPECT_EQ(e.backend.free_bytes(), 50u) << "the staged block went back";
    EXPECT_TRUE(AutoAdmissionState::claims().empty());
    EXPECT_EQ(e.region_backing(1, kHeap), nullptr) << "a refusal publishes nothing";
}

// An endpoint a caller configured keeps the single attempt it always had. The
// trim moves storage to serve a capacity this endpoint derives, and a caller
// who set its own has not asked for that.
TEST(RunResourceGrowthTrim, AnEndpointThatDoesNotSizeItselfIsNeitherTrimmedNorRetried) {
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    Endpoint e(4, /*capacity=*/60, /*sizes_itself=*/false);
    e.reserve(2);
    ASSERT_EQ(e.grow_staging(2, run, 30), 0);
    e.retire(run);
    e.release_reservation(2);
    void *idle = e.staging(2);
    ASSERT_TRUE(e.ledger.idle_backing(idle));

    e.reserve(1);
    const std::size_t forty[kRegionCount] = {40, 0, 0};
    const int before = e.backend.acquire_calls;
    EXPECT_NE(e.commit_arena(1, 1, peer, forty), 0);
    EXPECT_EQ(e.backend.acquire_calls - before, 1) << "one attempt, as it had before";
    EXPECT_EQ(e.trim_passes, 0u);
    EXPECT_TRUE(e.ledger.owns(idle)) << "the idle set was not moved underneath its caller";
}

// Exactly two attempts per activation: one before the trim and one after it.
// More would be a retry loop, and the design has no timer to bound one.
TEST(RunResourceGrowthTrim, ARefusalCostsTwoAttemptsAndNoMore) {
    auto run = std::make_shared<WorkspaceRun>();
    Endpoint e(4, /*capacity=*/10);
    e.reserve(0);
    const int before = e.backend.acquire_calls;
    EXPECT_EQ(e.grow_staging(0, run, 40), SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
    EXPECT_EQ(e.backend.acquire_calls - before, 2);
    EXPECT_EQ(e.trim_passes, 1u);
    EXPECT_EQ(e.backend.refusals, 2);
}

}  // namespace

TEST(RunResourceGrowthTrim, ProductionAlignmentIsChargedAsRawBackingBytes) {
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    constexpr size_t alignment = DeviceArena::kDefaultBaseAlign;
    constexpr size_t heap_charge = 30 + alignment - 1;
    Endpoint e(4, heap_charge + alignment - 1, true, alignment);
    const std::size_t thirty[kRegionCount] = {30, 0, 0};
    e.reserve(0);
    ASSERT_EQ(e.commit_arena(0, 0, run, thirty), 0);
    e.note_proven(0);
    EXPECT_EQ(e.ledger.reserved_bytes(), heap_charge);
    const std::size_t one[kRegionCount] = {1, 0, 0};
    e.reserve(1);
    EXPECT_EQ(e.commit_arena(1, 1, peer, one), SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
    EXPECT_EQ(e.backend.free_bytes(), alignment - 1);
    EXPECT_EQ(e.backend.refusals, 2) << "one payload byte still requires a full aligned backing request";
}

TEST(RunResourceGrowthWait, OnlyCapacityRefusalsMayRetryOrWaitForAConsumer) {
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    using Refusal = WorkspaceManager::AcquireRefusal;
    EXPECT_EQ(classify_growth_refusal(Refusal::OverQuota), GrowthAttempt::Refused);
    EXPECT_EQ(classify_growth_refusal(Refusal::BackendFailed), GrowthAttempt::Refused);
    EXPECT_EQ(classify_growth_refusal(Refusal::BackendFailed, 207001), GrowthAttempt::Refused);
    EXPECT_EQ(classify_growth_refusal(Refusal::BackendFailed, 507899), GrowthAttempt::Failed);
    EXPECT_EQ(classify_growth_refusal(Refusal::BackendFailed, 107022), GrowthAttempt::Failed);
    Endpoint e(4, 100);
    e.reserve(1);
    ASSERT_EQ(e.grow_staging(1, run, 30), 0);
    e.note_proven(1);
    e.report_launched(run);
    e.admission.begin_plan(0, peer, Phase::Committing);
    RunResourceGrowth growth(e.ledger, e.admission);
    for (Refusal why : {Refusal::None, Refusal::NotServing, Refusal::Overflow, Refusal::Degraded}) {
        int calls = 0;
        auto result = growth.attempt_with_one_retry(
            true,
            [&] {
                ++calls;
                return classify_growth_refusal(why);
            },
            [] {
                ADD_FAILURE() << "non-capacity refusal triggered reclamation";
            }
        );
        EXPECT_EQ(calls, 1);
        EXPECT_EQ(growth.report_refusal(0, Phase::Committing, 10, result), 0);
    }
    // Device-reset platform errors also bypass retry, reclamation, and consumer waits.
    int reset_calls = 0;
    const auto reset_result = growth.attempt_with_one_retry(
        true,
        [&] {
            ++reset_calls;
            return classify_growth_refusal(Refusal::BackendFailed, 507899);
        },
        [] {
            ADD_FAILURE() << "device-reset backend failure triggered reclamation";
        }
    );
    EXPECT_EQ(reset_calls, 1);
    EXPECT_EQ(reset_result, GrowthAttempt::Failed);
    EXPECT_EQ(
        growth.resolve_refusal(0, Phase::Committing, 10, GrowthAttempt::Refused, Refusal::BackendFailed, 507899),
        PTO_RUNTIME_ERR_INTERNAL
    );
    // Device-reset classification in resolve_refusal is unconditional on platform_rc.
    EXPECT_EQ(
        growth.resolve_refusal(0, Phase::Committing, 10, GrowthAttempt::Refused, Refusal::OverQuota, 507899),
        PTO_RUNTIME_ERR_INTERNAL
    );
    EXPECT_EQ(
        growth.resolve_refusal(0, Phase::Committing, 10, GrowthAttempt::Refused, Refusal::None, 507899),
        PTO_RUNTIME_ERR_INTERNAL
    );
    EXPECT_EQ(e.admission.parked(0), AutoAdmissionState::Park::None);

    // Automatic mode int-returning reclaim failure stops without retrying attempt()
    // and reports the reclaim error through reclaim_rc_out.
    int auto_reclaim_attempts = 0;
    int auto_reclaim_rc = 0;
    const auto auto_reclaim_outcome = growth.attempt_with_one_retry(
        true,
        [&] {
            ++auto_reclaim_attempts;
            return GrowthAttempt::Refused;
        },
        []() -> int {
            return 507899;
        },
        &auto_reclaim_rc
    );
    EXPECT_EQ(auto_reclaim_attempts, 1);
    EXPECT_EQ(auto_reclaim_outcome, GrowthAttempt::Degraded);
    EXPECT_EQ(auto_reclaim_rc, 507899);

    // FixedGrant mode propagates reclaim_unused_staging failure via reclaim_rc_out
    // and stops before retrying attempt().
    Endpoint fixed(4, 100, /*automatic=*/false);
    fixed.reserve(1);
    ASSERT_EQ(fixed.grow_staging(1, run, 40), 0);
    fixed.note_proven(1);
    fixed.retire(run);
    void *const staged = fixed.staging(1);
    ASSERT_NE(staged, nullptr);
    ASSERT_TRUE(fixed.ledger.note_unpublished(staged));
    fixed.backend.fail_release_of = staged;
    fixed.backend.fail_release_rc = 507899;
    RunResourceGrowth fixed_growth(fixed.ledger, fixed.admission);
    int fixed_attempts = 0;
    int fixed_reclaim_rc = 0;
    const auto fixed_outcome = fixed_growth.attempt_with_one_retry(
        false,
        [&] {
            ++fixed_attempts;
            return GrowthAttempt::Refused;
        },
        [] {}, &fixed_reclaim_rc
    );
    EXPECT_EQ(fixed_attempts, 1);
    EXPECT_EQ(fixed_outcome, GrowthAttempt::Degraded);
    EXPECT_EQ(fixed_reclaim_rc, 507899);
}

TEST(RunResourceGrowthTrim, AReferenceFailureCannotRollBackAlreadyPublishedBacking) {
    auto run = std::make_shared<WorkspaceRun>();
    auto peer = std::make_shared<WorkspaceRun>();
    Endpoint e(4, 100);
    const std::size_t thirty[kRegionCount] = {30, 0, 0};
    e.reserve(0);
    e.refuse_reference = true;
    EXPECT_EQ(e.commit_arena(0, 0, run, thirty), PTO_RUNTIME_ERR_INTERNAL);
    void *const published = e.region_backing(0, kHeap);
    ASSERT_NE(published, nullptr);
    EXPECT_TRUE(AutoAdmissionState::claims().empty());
    RunResourceGrowth(e.ledger, e.admission).rollback_claims();
    e.retire(run);
    ASSERT_EQ(e.ledger.reclaim_obsolete(), 0);
    EXPECT_TRUE(e.ledger.owns(published));
    EXPECT_TRUE(e.backend.released.empty());
    EXPECT_EQ(
        e.ledger.acquire(WorkspaceManager::arena_region(0, WorkspaceManager::ArenaRegion::GmHeap), peer, 30), published
    );
}

TEST(RunResourceGrowthTrim, PositiveNonOomBackendErrorFailsWithoutCapacityWaitOrOomClassification) {
    EXPECT_EQ(classify_growth_refusal(WorkspaceManager::AcquireRefusal::BackendFailed, 107000), GrowthAttempt::Failed);
    EXPECT_EQ(classify_growth_refusal(WorkspaceManager::AcquireRefusal::BackendFailed, 107001), GrowthAttempt::Failed);
    EXPECT_EQ(classify_growth_refusal(WorkspaceManager::AcquireRefusal::BackendFailed, 207001), GrowthAttempt::Refused);
    EXPECT_EQ(classify_growth_refusal(WorkspaceManager::AcquireRefusal::BackendFailed, -12), GrowthAttempt::Refused);

    // Automatic admission must not park on a live holder when a positive non-OOM
    // ACL error (e.g. 107000 ACL_ERROR_INVALID_PARAM) is reported.
    Endpoint auto_ep(4, 100, /*sizes_itself=*/true);
    auto holder = std::make_shared<WorkspaceRun>();
    auto_ep.ledger.note_run_fact(holder, WorkspaceManager::RunFact::Launched);
    ASSERT_NE(auto_ep.ledger.acquire(WorkspaceManager::staging_region(0), holder, 40), nullptr);
    RunResourceGrowth auto_growth(auto_ep.ledger, auto_ep.admission);
    const int auto_rc = auto_growth.resolve_refusal(
        1, AutoAdmissionState::Phase::Planned, 40,
        classify_growth_refusal(WorkspaceManager::AcquireRefusal::BackendFailed, 107000),
        WorkspaceManager::AcquireRefusal::BackendFailed, 107000, PTO_RUNTIME_ERR_INTERNAL
    );
    EXPECT_EQ(auto_rc, PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(auto_ep.admission.parked(1), AutoAdmissionState::Park::None);

    // FixedGrant also maps 107000 to fallback (-1000), not -1007.
    Endpoint fixed_ep(4, 100, /*sizes_itself=*/false);
    RunResourceGrowth fixed_growth(fixed_ep.ledger, fixed_ep.admission);
    EXPECT_EQ(
        fixed_growth.resolve_refusal(
            0, AutoAdmissionState::Phase::Planned, 40, GrowthAttempt::Refused,
            WorkspaceManager::AcquireRefusal::BackendFailed, 107000, PTO_RUNTIME_ERR_INTERNAL
        ),
        PTO_RUNTIME_ERR_INTERNAL
    );
}
