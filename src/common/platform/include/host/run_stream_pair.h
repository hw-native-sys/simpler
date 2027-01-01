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

#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <functional>
#include <mutex>
#include <memory>
#include <utility>
#include <vector>

#include "acl_error_names.h"
#include "device_health_state.h"
#include "run_resource_arena.h"
#include "runtime_c_api.h"

/**
 * One owned AICPU + AICore stream pair, shared or leased exclusively.
 *
 * A stream is an ordered queue. A pair can carry successive runs, or a
 * runner can lease it to one call through result observation. In either
 * case the pair is not indexed by pipeline slot: a slot exists for resources
 * that *preparation* mutates, while only launch submits to a stream.
 *
 * The two streams must stay distinct. The AICPU Run kernel spins in the
 * handshake waiting for the AICore workers, so serializing both onto one queue
 * would leave the AICore submission behind a spin that can never end.
 *
 * The AICore stream carries instruction-cache state: cores may retain code
 * fetched from a GM address whose contents a later registration replaced.
 * Publishing new AICore code therefore marks the stream stale, and the next
 * prepare replaces it; retained preparations keep their original stream.
 * Creating a stream is the only operation known to leave a core free of the
 * previous image's instructions.
 *
 * **Submission state is per owner.** More than one run may have submitted and
 * not yet retired, so a completion, a query and a retirement each name the run
 * they belong to; a successor's poll must never be answered by a predecessor's
 * result. Owners are kept in submission order, which is also retirement order.
 * Replacing the AICore stream still requires that no owner holds the pair, and
 * an unproven retirement while another owner is live marks the stream stale
 * instead of destroying it out from under live work.
 *
 * Threading: launch and drain are the owning operations, but poll may query the
 * pair from a progress thread while the executor retires it. The pair therefore
 * serializes query with handle mutation. Poll uses try-lock and reports
 * NOT_READY rather than waiting behind retirement. `created_count_` is
 * additionally readable from unrelated threads and remains atomic. Stream
 * creation and destruction are injected so this state machine is exercisable
 * without a device.
 */
class RunStreamPair {
public:
    struct Lease {
        void *aicpu{nullptr};
        void *aicore{nullptr};
    };

    using CreateFn = std::function<int(void **out_stream)>;
    using DestroyFn = std::function<int(void *stream)>;
    enum class CompletionStatus { Unproven, Complete };

    // Kept by one active execution through cleanup. The pair mutex protects
    // publication and lookup, including queries racing with retirement.
    class RetirementReceipt {
        friend class RunStreamPair;
        const void *owner_{nullptr};
    };

    RunStreamPair(CreateFn create, DestroyFn destroy, RunStreamIdentities *identities = nullptr) :
        create_(std::move(create)),
        destroy_(std::move(destroy)),
        identities_(identities),
        live_ids_(identities ? &identities->add_pair() : nullptr) {}

    std::atomic<int32_t> *identity_slot(void *stream) const {
        if (!live_ids_) return nullptr;
        if (stream == aicpu_) return &live_ids_->aicpu;
        return stream == aicore_ ? &live_ids_->aicore : nullptr;
    }

    /**
     * Ready the pair for a launch: both streams on first use, and a
     * replacement AICore stream when a code publication marked it stale.
     * If supplied, created starts false and becomes true only after this
     * call successfully creates the initial or replacement AICore stream.
     *
     * A live owner blocks only the replacement: readying the pair for a run
     * that joins one already submitted must leave that run's stream and its
     * recorded state alone.
     */
    int ensure(bool *created = nullptr) {
        std::lock_guard lock(mutex_);
        if (created) *created = false;
        const int reclaim_rc = reclaim_locked();
        if (reclaim_rc != 0) return reclaim_rc;
        if (aicpu_ == nullptr) {
            int rc = create_(&aicpu_);
            if (rc != 0) {
                aicpu_ = nullptr;
                return rc;
            }
        }
        if (aicore_ != nullptr) {
            if (!stale_) return 0;
            // Active executions still name this queue. Retired observations
            // retain their own lifetime reference independently of this table.
            if (owner_count_ != 0) return PTO_RUNTIME_ERR_INTERNAL;
            if (lease_.use_count() > 1) {
                auto next = std::make_shared<Lease>();
                next->aicpu = aicpu_;
                retired_.push_back(lease_);
                lease_ = std::move(next);
            } else {
                int rc = destroy_stream(aicore_);
                if (rc != 0) return rc;
                lease_->aicore = nullptr;
            }
            aicore_ = nullptr;
        }
        int rc = create_(&aicore_);
        if (rc != 0) {
            aicore_ = nullptr;
            return rc;
        }
        lease_->aicpu = aicpu_;
        lease_->aicore = aicore_;
        if (created) *created = true;
        created_count_.fetch_add(1, std::memory_order_relaxed);
        stale_ = false;
        last_retired_owner_ = nullptr;
        last_retired_complete_ = false;
        return 0;
    }

    /** Mark the AICore stream stale after new AICore code is published. */
    void mark_stale() {
        std::lock_guard lock(mutex_);
        stale_ = true;
    }

    /** Make this run's submission visible to poll, in submission order. */
    int mark_submitted(const void *owner, void *core_stream = nullptr, void *borrowed_cpu = nullptr) {
        if (owner == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
        std::lock_guard lock(mutex_);
        if (borrowed_cpu == nullptr && (aicpu_ == nullptr || aicore_ == nullptr)) return PTO_RUNTIME_ERR_INTERNAL;
        if (borrowed_cpu != nullptr && core_stream == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        if (owner_count_ >= owners_.size()) return PTO_RUNTIME_ERR_INTERNAL;
        if (find_owner(owner) != nullptr) return PTO_RUNTIME_ERR_INTERNAL;
        std::shared_ptr<Lease> submitted = lease_;
        if (borrowed_cpu != nullptr) {
            submitted = std::make_shared<Lease>(Lease{borrowed_cpu, core_stream});
        } else if (core_stream != nullptr && core_stream != submitted->aicore) {
            submitted.reset();
            for (const auto &old : retired_)
                if (old->aicore == core_stream) submitted = old;
            if (!submitted) return PTO_RUNTIME_ERR_INVALID_STATE;
        }
        owners_[owner_count_] = OwnerSlot{owner, false, std::move(submitted)};
        ++owner_count_;
        if (last_retired_owner_ == owner) {
            last_retired_owner_ = nullptr;
            last_retired_complete_ = false;
        }
        return 0;
    }

    /**
     * Query this run's streams without waiting behind retirement.
     *
     * A completed result is sticky for the run that produced it until the pair
     * is readied again, so a poll racing with successful stream destruction
     * never observes a missing handle as an error. A run that never submitted,
     * or one whose unproven retirement cleared its completion, answers ERROR.
     */
    template <typename QueryPairFn>
    int poll(const void *owner, QueryPairFn &&query, const RetirementReceipt *receipt = nullptr) {
        std::unique_lock lock(mutex_, std::try_to_lock);
        if (!lock.owns_lock()) return SIMPLER_NATIVE_RUN_POLL_NOT_READY;
        OwnerSlot *slot = find_owner(owner);
        if (slot == nullptr) {
            if (owner != nullptr && receipt != nullptr && receipt->owner_ == owner)
                return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
            const bool sticky = owner != nullptr && owner == last_retired_owner_ && last_retired_complete_;
            return sticky ? SIMPLER_NATIVE_RUN_POLL_COMPLETE : SIMPLER_NATIVE_RUN_POLL_ERROR;
        }
        if (slot->complete) return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
        if (!slot->streams || slot->streams->aicpu == nullptr || slot->streams->aicore == nullptr)
            return SIMPLER_NATIVE_RUN_POLL_ERROR;
        const int rc = std::forward<QueryPairFn>(query)(slot->streams->aicpu, slot->streams->aicore);
        if (rc == SIMPLER_NATIVE_RUN_POLL_COMPLETE) slot->complete = true;
        return rc;
    }

    /**
     * Retire the pair on behalf of one run that submitted it.
     *
     * Complete keeps the AICore stream for the next launch. Unproven with no
     * other owner destroys it: a failed launch or an abandoned drain may leave
     * the stream in the error state rtStreamDestroy is the supported teardown
     * for, and the handle survives a failed destroy so teardown can retry it.
     * Unproven *while another run still owns the pair* cannot destroy it —
     * that run's work is still queued on it — so the stream is marked stale
     * and the last owner's retirement replaces it. A caller that never
     * submitted retires nothing.
     */
    int retire(CompletionStatus completion_status, const void *owner) {
        std::lock_guard lock(mutex_);
        if (owner == nullptr || find_owner(owner) == nullptr) return 0;
        // Publish the proven terminal state before destroying the handle. Poll
        // either finishes its in-flight query first or observes this result.
        // An error-path retirement clears a completion that raced ahead of a
        // later failing sync, so the sync error remains authoritative.
        const bool current_generation = find_owner(owner)->streams == lease_;
        publish_retirement(owner, completion_status);
        if (completion_status == CompletionStatus::Complete || !current_generation) return 0;
        if (owner_count_ != 0) {
            stale_ = true;
            return 0;
        }
        if (aicore_ == nullptr) return 0;
        if (lease_.use_count() > 1) {
            stale_ = true;
            return 0;
        }
        int rc = destroy_stream(aicore_);
        if (rc != 0) return rc;
        aicore_ = nullptr;
        lease_->aicore = nullptr;
        return 0;
    }

    // Caller has already proved both device boundaries and their queued waits.
    // A lock timeout leaves the live owner and its original handles intact.
    int retire_proven(const void *owner, std::chrono::milliseconds timeout, RetirementReceipt &receipt) {
        std::unique_lock lock(mutex_, std::defer_lock);
        if (!lock.try_lock_for(timeout)) return PTO_RUNTIME_ERR_INTERNAL;
        if (find_owner(owner) == nullptr) return PTO_RUNTIME_ERR_INVALID_STATE;
        publish_retirement(owner, CompletionStatus::Complete);
        receipt.owner_ = owner;
        return 0;
    }

    /** Destroy both streams, keeping a handle whose destroy failed. */
    int destroy(
        simpler::DeviceReleaseOutcome *outcome_out = nullptr, bool (*should_stop)(void *) = nullptr,
        void *stop_ctx = nullptr
    ) {
        std::lock_guard lock(mutex_);
        if (lease_.use_count() > 1) {
            if (outcome_out != nullptr) (void)outcome_out->record(PTO_RUNTIME_ERR_INVALID_STATE);
            return PTO_RUNTIME_ERR_INVALID_STATE;
        }
        for (const auto &old : retired_) {
            if (old.use_count() > 1) {
                if (outcome_out != nullptr) (void)outcome_out->record(PTO_RUNTIME_ERR_INVALID_STATE);
                return PTO_RUNTIME_ERR_INVALID_STATE;
            }
        }
        auto stopped = [&]() {
            return should_stop != nullptr && should_stop(stop_ctx);
        };
        simpler::DeviceReleaseOutcome outcome;
        const int reclaim_rc = reclaim_locked(&outcome, should_stop, stop_ctx);
        bool cut_off = (reclaim_rc == PTO_RUNTIME_ERR_INVALID_STATE && outcome.error_or_reset() == 0);
        owner_count_ = 0;
        last_retired_owner_ = nullptr;
        last_retired_complete_ = false;
        for (void **stream : {&aicpu_, &aicore_}) {
            if (*stream == nullptr) continue;
            if (outcome.has_reset()) break;
            if (stopped()) {
                cut_off = true;
                break;
            }
            int rc = destroy_stream(*stream);
            if (rc != 0) {
                if (!outcome.record(rc)) break;
                continue;
            }
            *stream = nullptr;
        }
        // A handle that survived teardown may still hold the previous image's
        // instructions, so it stays stale for whoever retries it.
        lease_->aicpu = aicpu_;
        lease_->aicore = aicore_;
        stale_ = aicore_ != nullptr;
        if (outcome_out != nullptr) (void)outcome_out->merge(outcome);
        const int rc = outcome.error_or_reset();
        return (cut_off && rc == 0) ? PTO_RUNTIME_ERR_INVALID_STATE : rc;
    }

    /** Forget both handles after a device reset without invoking destroy_. */
    void abandon() {
        std::lock_guard lock(mutex_);
        aicpu_ = nullptr;
        aicore_ = nullptr;
        lease_->aicpu = nullptr;
        lease_->aicore = nullptr;
        for (auto &old : retired_) {
            old->aicpu = nullptr;
            old->aicore = nullptr;
        }
        retired_.clear();
        for (auto &owner : owners_)
            owner = OwnerSlot{};
        stale_ = false;
        owner_count_ = 0;
        last_retired_owner_ = nullptr;
        last_retired_complete_ = false;
    }

    // The pair keeps ownership of the actual handle; the call keeps this
    // lifetime reference until its explicit observer no longer uses it.
    std::shared_ptr<void> retain_aicore() const {
        std::lock_guard lock(mutex_);
        return lease_;
    }

    // Handle reads are unsynchronized: the claim holder is the only writer once
    // the pair is readied, and poll must never block behind a retirement.
    void *aicpu() const { return aicpu_; }
    void *aicore() const { return aicore_; }
    bool ready() const { return aicpu_ != nullptr && aicore_ != nullptr; }
    /**
     * Whether both handles are gone — a `destroy()` that reported no failure, or an `abandon()`.
     *
     * The negation is the load-bearing case: a handle this pair kept because its own destroy
     * failed may still hold queued instructions, so anything whose safety rests on this pair
     * being finished has to ask rather than assume the destroy succeeded.
     */
    bool retired() const {
        std::lock_guard lock(mutex_);
        return aicpu_ == nullptr && aicore_ == nullptr && retired_.empty();
    }
    size_t created_count() const { return created_count_.load(std::memory_order_relaxed); }
    /** How many runs have submitted on this pair and not yet retired. */
    size_t live_owner_count() const {
        std::lock_guard lock(mutex_);
        return owner_count_;
    }

    // Physical retirement alone does not release a stream-wide observer.
    // An exclusive user may reuse this pair only after the last such lease ends.
    bool exclusive_available() const {
        std::lock_guard lock(mutex_);
        return owner_count_ == 0 && lease_.use_count() == 1 && retired_.empty();
    }

    /**
     * Whether the next `ensure()` must replace the AICore stream.
     *
     * A joined launch cannot happen across that replacement: the predecessor
     * is still running on the stream a publication marked stale, so `ensure()`
     * refuses. Asking first lets the caller leave the successor on the
     * ordinary path instead of turning a fallback into a launch failure.
     */
    bool aicore_replacement_pending() const {
        std::lock_guard lock(mutex_);
        return stale_ || aicore_ == nullptr;
    }

    std::shared_ptr<const Lease> retain() {
        std::lock_guard lock(mutex_);
        if (aicpu_ == nullptr || aicore_ == nullptr) return {};
        return lease_;
    }
    int reclaim(
        simpler::DeviceReleaseOutcome *outcome_out = nullptr, bool (*should_stop)(void *) = nullptr,
        void *stop_ctx = nullptr
    ) {
        std::lock_guard lock(mutex_);
        return reclaim_locked(outcome_out, should_stop, stop_ctx);
    }

private:
    int destroy_stream(void *stream) {
        auto *slot = identity_slot(stream);
        const int rc = destroy_(stream);
        if (rc == 0 && slot) identities_->retire_stream(*slot);
        return rc;
    }

    int reclaim_locked(
        simpler::DeviceReleaseOutcome *outcome_out = nullptr, bool (*should_stop)(void *) = nullptr,
        void *stop_ctx = nullptr
    ) {
        simpler::DeviceReleaseOutcome local;
        bool cut_off = false;
        for (auto it = retired_.begin(); it != retired_.end();) {
            if (local.has_reset()) break;
            if (it->use_count() > 1) {
                ++it;
                continue;
            }
            if ((*it)->aicore != nullptr && should_stop != nullptr && should_stop(stop_ctx)) {
                cut_off = true;
                break;
            }
            const int rc = (*it)->aicore == nullptr ? 0 : destroy_((*it)->aicore);
            if (rc != 0) {
                ++it;
                if (!local.record(rc)) break;
            } else it = retired_.erase(it);
        }
        if (outcome_out != nullptr) (void)outcome_out->merge(local);
        const int rc = local.error_or_reset();
        return (cut_off && rc == 0) ? PTO_RUNTIME_ERR_INVALID_STATE : rc;
    }
    std::shared_ptr<Lease> lease_ = std::make_shared<Lease>();
    std::vector<std::shared_ptr<Lease>> retired_;

    struct OwnerSlot {
        const void *owner{nullptr};
        bool complete{false};
        std::shared_ptr<Lease> streams;
    };

    OwnerSlot *find_owner(const void *owner) {
        if (owner == nullptr) return nullptr;
        for (size_t i = 0; i < owner_count_; ++i) {
            if (owners_[i].owner == owner) return &owners_[i];
        }
        return nullptr;
    }

    void publish_retirement(const void *owner, CompletionStatus completion_status) {
        last_retired_owner_ = owner;
        last_retired_complete_ = completion_status == CompletionStatus::Complete;

        for (size_t i = 0; i < owner_count_; ++i) {
            if (owners_[i].owner != owner) continue;
            for (size_t j = i + 1; j < owner_count_; ++j)
                owners_[j - 1] = owners_[j];
            --owner_count_;
            owners_[owner_count_] = OwnerSlot{};
            return;
        }
    }

    mutable std::timed_mutex mutex_;
    void *aicpu_{nullptr};
    void *aicore_{nullptr};
    // Runs that submitted and have not retired, in submission order. As many as
    // the grant allows: a run holds its place here for as long as it is
    // unretired, so the capacity is the count of runs a context may hold.
    std::vector<OwnerSlot> owners_ = std::vector<OwnerSlot>(kDefaultRunResourceSets);
    size_t owner_count_{0};
    // The most recent retirement, so a poll arriving after it still reads that
    // run's proven result instead of an error.
    const void *last_retired_owner_{nullptr};
    bool last_retired_complete_{false};
    bool stale_{false};

    CreateFn create_;
    DestroyFn destroy_;
    RunStreamIdentities *identities_;
    RunStreamIdentities::LivePair *live_ids_;

public:
    using Storage = std::vector<OwnerSlot>;

    /** Build an unretired-owner table for the grant, detached. May throw; mutates nothing. */
    static Storage build(size_t granted) { return Storage(granted); }

    /**
     * Whether the table may be replaced at all.
     *
     * Refused while any run is still unretired: an entry is identified by the
     * run that holds it, so the table is settled before the first submission.
     */
    bool grant_is_replaceable() const {
        std::lock_guard lock(mutex_);
        return owner_count_ == 0;
    }

    /** Adopt a built table. Never throws, so a multi-owner grant cannot half-apply. */
    void commit(Storage &&built) noexcept {
        std::lock_guard lock(mutex_);
        owners_.swap(built);
    }

private:
    std::atomic<size_t> created_count_{0};
};
