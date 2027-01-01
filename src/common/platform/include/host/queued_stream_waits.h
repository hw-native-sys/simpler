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

#include <cstddef>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "native_run_execution.h"
#include "acl_error_names.h"
#include "run_completion_fence.h"
#include "run_resource_arena.h"
#include "runtime_c_api.h"

/**
 * Every stream wait a run has queued on a completion boundary, and the evidence
 * that retires each one.
 *
 * Two shapes of wait exist, and they differ only in what proves the wait was
 * consumed:
 *
 * - **Own.** A run queues, on its own AICPU stream, a wait for its own AICore
 *   boundary, and records its AICPU boundary behind that wait. Its AICPU
 *   boundary therefore covers the whole operator — both kernels — rather than
 *   only the AICPU one. The run's own boundaries completing is the proof: the
 *   wait sits ahead of a boundary that has fired.
 * - **Cross-run.** A successor queues, on its execution stream, a wait for the
 *   predecessor's whole-operator boundary. Nothing about the predecessor
 *   completing proves the host has observed the successor's stream passing that
 *   wait, so the wait carries a proof event of its own, recorded into the
 *   successor stream immediately behind it. That event completes when the wait
 *   is consumed — shortly after the predecessor's boundary fires, and well
 *   before the successor's kernels finish.
 *
 * The reference protocol on the boundary itself belongs to
 * `RunCompletionFence`; this holds the tokens it mints and pairs each with the
 * evidence that may release it. The entries are keyed by the *waiting* run,
 * because a run queues at most one wait of each shape, while a predecessor may
 * be named by both its own wait and a successor's.
 *
 * A proof event is created on first use and reused, for the reason the fence
 * reuses its boundary events: a reuse-capable event re-records without a reset,
 * so creating one per join would add device calls to every dispatch for no gain.
 *
 * Threading: a drain discharges while a launch on another thread may be opening
 * an entry, so the whole table is mutex-guarded. Device operations are injected
 * so the state machine is exercisable without a device.
 */
class QueuedStreamWaits {
public:
    using StreamRole = RunCompletionFence::StreamRole;

    /** Which run's completion proves this wait was consumed. */
    enum class Shape : uint8_t {
        /** The waiter's own boundaries. */
        Own,
        /** A proof event recorded behind the wait. */
        CrossRun,
    };

    explicit QueuedStreamWaits(RunCompletionFence::DeviceEventOps ops) :
        ops_(std::move(ops)) {}
    QueuedStreamWaits(const QueuedStreamWaits &) = delete;
    QueuedStreamWaits &operator=(const QueuedStreamWaits &) = delete;

    /**
     * Take an entry for one wait and hand back the boundary event to queue it
     * on, before the wait is queued.
     *
     * Reserving ahead of the wait is what makes the failure path safe, and it is
     * the fence that refuses a boundary that was never recorded — so a queued
     * wait can never name an event that nothing will record. A cross-run entry
     * also creates its proof event here, ahead of any submission, so a run that
     * cannot be proved fails while it is still rollback-able.
     *
     * @param waiter          the run queueing the wait
     * @param boundary_owner  the run whose boundary is waited on; equal to
     *                        `waiter` for an `Own` wait
     * @param boundary_fence  `boundary_owner`'s fence
     */
    int open(
        Shape shape, const NativeRunIdentity &waiter, const NativeRunIdentity &boundary_owner,
        RunCompletionFence &boundary_fence, StreamRole boundary_role, StreamRole waiter_role, void **boundary_event_out
    ) {
        if (boundary_event_out == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
        *boundary_event_out = nullptr;
        std::lock_guard<std::mutex> lock(mutex_);
        Entry *entry = free_entry(shape, waiter);
        if (entry == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
        void *boundary_event = boundary_fence.boundary_event(boundary_owner, boundary_role);
        if (boundary_event == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
        if (shape == Shape::CrossRun && entry->proof_release_pending) {
            const int rc = release_proof(*entry);
            if (rc != 0) return rc;
        }
        if (shape == Shape::CrossRun && entry->proof_event == nullptr) {
            void *event = nullptr;
            int rc = ops_.create(&event);
            if (rc != 0) return rc;
            entry->proof_event = event;
        }
        int rc = boundary_fence.reserve_wait_reference(boundary_owner, boundary_role, waiter_role, &entry->reference);
        if (rc != 0) return rc;
        entry->shape = shape;
        entry->waiter = waiter;
        entry->boundary_owner = boundary_owner;
        entry->fence = &boundary_fence;
        entry->proof_recorded = false;
        entry->occupied = true;
        *boundary_event_out = boundary_event;
        return 0;
    }

    /** Promote the entry whose stream wait reached the device queue. */
    int commit(Shape shape, const NativeRunIdentity &waiter) {
        std::lock_guard<std::mutex> lock(mutex_);
        Entry *entry = find(shape, waiter);
        if (entry == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
        return entry->fence->commit_wait_reference(entry->reference);
    }

    /**
     * Record the proof event behind a committed cross-run wait, on the stream
     * that holds it.
     *
     * A failure leaves the reference committed and the entry live: the wait is
     * queued, so the only thing lost is the cheap proof, and the entry falls
     * back to the quiescence proof at discharge.
     */
    int record_proof(const NativeRunIdentity &waiter, void *waiter_stream) {
        std::lock_guard<std::mutex> lock(mutex_);
        Entry *entry = find(Shape::CrossRun, waiter);
        if (entry == nullptr || entry->proof_event == nullptr || waiter_stream == nullptr) {
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        if (!entry->reference.committed()) return PTO_RUNTIME_ERR_INTERNAL;
        int rc = ops_.record(entry->proof_event, waiter_stream);
        if (rc != 0) return rc;
        entry->proof_recorded = true;
        return 0;
    }

    /** Drop an entry whose stream wait was never queued. */
    int revoke(Shape shape, const NativeRunIdentity &waiter) {
        std::lock_guard<std::mutex> lock(mutex_);
        Entry *entry = find(shape, waiter);
        if (entry == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
        int rc = entry->fence->revoke_wait_reference(entry->reference);
        if (rc != 0) return rc;
        clear(*entry);
        return 0;
    }

    /**
     * Retire every wait naming a boundary of `boundary_owner` that the caller's
     * evidence covers. A completed waiter also checks its outgoing proof
     * before reusing its descriptor, even if its predecessor is still live.
     *
     * `boundaries_complete` is the caller's first-hand observation that
     * `boundary_owner`'s own boundaries completed. It retires that run's own
     * intra-run wait outright, and it is also the precondition for waiting on a
     * cross-run proof event: the boundary the successor waits on has fired, so
     * its stream is already past the wait and the proof can only be pending for
     * as long as the host takes to see it. Without that observation a cross-run
     * proof is only queried, never waited on.
     *
     * Reports the first device error. Retiring nothing is not an error — the
     * caller decides what an undischarged reference costs by asking
     * `holds_reference_to` afterwards.
     */
    int discharge(
        const NativeRunIdentity &boundary_owner, bool boundaries_complete, int timeout_ms, bool wait_for_proofs = true
    ) {
        std::lock_guard<std::mutex> lock(mutex_);
        return *discharge_locked(boundary_owner, boundaries_complete, timeout_ms, wait_for_proofs, std::nullopt);
    }

    std::optional<int>
    progress_discharge(const NativeRunIdentity &boundary_owner, int timeout_ms, EventObservationBudget::TimePoint now) {
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock.owns_lock()) return std::nullopt;
        return discharge_locked(boundary_owner, true, timeout_ms, true, now);
    }

    /**
     * Retire waits covered by the owner's synchronized stream pair. A cross-run
     * CPU wait still needs its own proof event because the table does not retain
     * enough stream identity to prove it shares that pair.
     */
    int discharge_on_quiescence(const NativeRunIdentity &boundary_owner) {
        std::lock_guard<std::mutex> lock(mutex_);
        int first_rc = 0;
        for (Entry &entry : entries_) {
            if (!entry.occupied || entry.boundary_owner != boundary_owner) continue;
            if (!entry.reference.committed()) continue;
            // A CPU cross-run wait has no stream-identity proof tying it to this pair.
            if (entry.shape == Shape::CrossRun && entry.reference.waiter() == StreamRole::Aicpu) continue;
            int rc = entry.fence->release_wait_reference_on_quiescence(entry.reference);
            if (rc != 0) {
                if (first_rc == 0) first_rc = rc;
                continue;
            }
            clear(entry);
        }
        return first_rc;
    }

    /** Whether any live wait names a boundary of `boundary_owner`. */
    bool holds_reference_to(const NativeRunIdentity &boundary_owner) const {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const Entry &entry : entries_) {
            if (entry.occupied && entry.boundary_owner == boundary_owner) return true;
        }
        return false;
    }

    /**
     * Forget every entry after a verified reset, without any device call.
     *
     * A reset invalidates every device reference to the generation the waits and
     * their events belonged to, which is the one proof that covers a queued wait
     * without the stream holding it ever completing. **The fences must already
     * have been abandoned** when this runs: dropping a token is the minting
     * fence's judgement, and a fence that still recognises its token refuses,
     * which is reported rather than overridden.
     */
    int abandon() {
        std::lock_guard<std::mutex> lock(mutex_);
        int first_rc = 0;
        for (Entry &entry : entries_) {
            // The events belonged to the invalidated generation; their handles
            // name nothing now, so they are forgotten rather than destroyed.
            entry.proof_event = nullptr;
            entry.proof_release_pending = false;
            if (!entry.occupied) continue;
            if (entry.reference.valid()) {
                int rc = entry.fence->discard_stale_wait_reference(entry.reference);
                if (rc != 0) {
                    if (first_rc == 0) first_rc = rc;
                    continue;
                }
            }
            clear(entry);
        }
        return first_rc;
    }

    /** Destroy the proof events, keeping a handle whose destroy failed. */
    int release_events(
        simpler::DeviceReleaseOutcome *outcome_out = nullptr, bool (*should_stop)(void *) = nullptr,
        void *stop_ctx = nullptr
    ) {
        std::lock_guard<std::mutex> lock(mutex_);
        bool released = false;
        return release_proof_events_locked(/*idle_only=*/false, released, outcome_out, should_stop, stop_ctx);
    }

    /** Reclaim cached proofs under pressure. Set released on progress and leave live waits intact. */
    int release_idle_events(bool &released, bool (*should_stop)(void *) = nullptr, void *stop_ctx = nullptr) {
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock.owns_lock()) return 0;
        return release_proof_events_locked(/*idle_only=*/true, released, nullptr, should_stop, stop_ctx);
    }

    /** How many waits are live. */
    size_t live_count() const {
        std::lock_guard<std::mutex> lock(mutex_);
        size_t count = 0;
        for (const Entry &entry : entries_) {
            if (entry.occupied) ++count;
        }
        return count;
    }

private:
    struct Entry {
        Shape shape{Shape::Own};
        NativeRunIdentity waiter{};
        NativeRunIdentity boundary_owner{};
        RunCompletionFence *fence{nullptr};
        RunCompletionFence::WaitReference reference{};
        void *proof_event{nullptr};
        bool proof_release_pending{false};
        bool proof_recorded{false};
        bool occupied{false};
        EventObservationBudget observation_budget;
    };

    int release_proof(Entry &entry) {
        const int rc = ops_.destroy(entry.proof_event);
        entry.proof_release_pending = rc != 0;
        if (rc == 0) entry.proof_event = nullptr;
        return rc;
    }

    int release_proof_events_locked(
        bool idle_only, bool &released, simpler::DeviceReleaseOutcome *outcome_out = nullptr,
        bool (*should_stop)(void *) = nullptr, void *stop_ctx = nullptr
    ) {
        simpler::DeviceReleaseOutcome outcome;
        bool stopped = false;
        for (Entry &entry : entries_) {
            if (entry.occupied || entry.reference.valid()) {
                if (!idle_only) (void)outcome.record(PTO_RUNTIME_ERR_INTERNAL);
                continue;
            }
            if (entry.proof_event == nullptr) continue;
            if (should_stop != nullptr && should_stop(stop_ctx)) {
                stopped = true;
                break;
            }
            const int rc = release_proof(entry);
            if (rc != 0) {
                if (!outcome.record(rc)) break;
                continue;
            }
            released = true;
        }
        if (outcome_out != nullptr) (void)outcome_out->merge(outcome);
        const int rc = outcome.error_or_reset();
        return (stopped && rc == 0) ? PTO_RUNTIME_ERR_INVALID_STATE : rc;
    }

    std::optional<int> discharge_locked(
        const NativeRunIdentity &boundary_owner, bool boundaries_complete, int timeout_ms, bool wait_for_proofs,
        std::optional<EventObservationBudget::TimePoint> now
    ) {
        int first_rc = 0;
        for (Entry &entry : entries_) {
            if (!entry.occupied || !entry.reference.committed()) continue;
            const bool completed_waiter = boundaries_complete && entry.waiter == boundary_owner;
            if (entry.boundary_owner != boundary_owner && !completed_waiter) continue;
            if (entry.shape == Shape::Own) {
                if (!boundaries_complete) continue;
                // The stream the proof is about comes from the token because
                // the table is the token's holder, not a caller passing a role
                // alongside it: an `Own` wait sits in the run's own AICPU
                // stream, whose boundary is one of the two just observed.
                int rc = entry.fence->release_wait_reference(entry.reference, entry.reference.waiter());
                if (rc != 0) {
                    if (first_rc == 0) first_rc = rc;
                    continue;
                }
                clear(entry);
                continue;
            }
            if (!entry.proof_recorded) continue;
            bool complete = false;
            int rc = ops_.query(entry.proof_event, &complete);
            if (rc != 0) {
                if (first_rc == 0) first_rc = rc;
                continue;
            }
            if (!complete && boundaries_complete && wait_for_proofs) {
                const auto step = entry.observation_budget.wait_pending(timeout_ms, now, [&](int budget_ms) {
                    return ops_.wait(entry.proof_event, budget_ms);
                });
                // A later proof gets its own budget only when the current
                // synchronization has answered. Preserve any earlier error.
                if (!step) return first_rc == 0 ? std::nullopt : std::optional<int>(first_rc);
                rc = *step;
                if (rc != 0) {
                    if (first_rc == 0) first_rc = rc;
                    continue;
                }
                complete = true;
            }
            if (!complete) continue;
            rc = entry.fence->release_wait_reference(entry.reference, entry.reference.waiter());
            if (rc != 0) {
                if (first_rc == 0) first_rc = rc;
                continue;
            }
            clear(entry);
        }
        return first_rc;
    }

    /** Keep the reused proof event; drop everything that belonged to one wait. */
    static void clear(Entry &entry) {
        entry.shape = Shape::Own;
        entry.waiter = NativeRunIdentity{};
        entry.boundary_owner = NativeRunIdentity{};
        entry.fence = nullptr;
        entry.proof_recorded = false;
        entry.occupied = false;
        entry.observation_budget.reset();
    }

    Entry *find(Shape shape, const NativeRunIdentity &waiter) {
        for (Entry &entry : entries_) {
            if (entry.occupied && entry.shape == shape && entry.waiter == waiter) return &entry;
        }
        return nullptr;
    }

    /**
     * An entry for a wait this run does not already hold.
     *
     * One run may hold one wait of each shape, and a second wait of the same
     * shape would be a second token against one queued wait — the thing the
     * whole reference model exists to prevent — so it is refused rather than
     * given a fresh entry.
     */
    Entry *free_entry(Shape shape, const NativeRunIdentity &waiter) {
        if (find(shape, waiter) != nullptr) return nullptr;
        for (Entry &entry : entries_) {
            if (!entry.occupied && !entry.reference.valid()) return &entry;
        }
        return nullptr;
    }

    mutable std::mutex mutex_;
    // One own wait and one cross-run wait per run-resource set is the most the
    // launch path can queue, and the grant is the runner's admission bound.
    std::vector<Entry> entries_ = std::vector<Entry>(kDefaultRunResourceSets * 2);
    RunCompletionFence::DeviceEventOps ops_;

public:
    using Storage = std::vector<Entry>;

    /**
     * Build a wait table for the grant, detached.
     *
     * May throw; mutates nothing. Constructed in place rather than assigned: an
     * entry carries a move-only wait reference, so it is built, never copied.
     */
    static Storage build(size_t granted) { return Storage(granted * 2); }

    /**
     * Whether the table may be replaced at all.
     *
     * Refused while any entry is live: an entry is reachable from the
     * predecessor's drain, which is the side that must not release anything
     * while the wait it names is still queued.
     */
    bool grant_is_replaceable() const {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const Entry &entry : entries_) {
            if (entry.occupied || entry.reference.valid()) return false;
        }
        return true;
    }

    /** Adopt a built table. Never throws, so a multi-owner grant cannot half-apply. */
    void commit(Storage &&built) noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        entries_.swap(built);
    }
};
