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

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>

#include "acl_error_names.h"
#include "native_run_execution.h"
#include "runtime_c_api.h"
#include "common/host_span.h"
#include "common/host_span_attributes.h"
#include "common/strace.h"

/**
 * A cooperative wait budgets one pending synchronization operation, not an
 * entire run. Its owner resets it with the corresponding event's generation.
 * The expiry check asks the SDK for the actual wait verdict with the smallest
 * positive timeout; a query alone cannot report the blocking wait's error.
 */
class EventObservationBudget {
public:
    using Clock = std::chrono::steady_clock;
    using TimePoint = Clock::time_point;

    // The owner has established that its event is still incomplete. A
    // blocking caller uses the full SDK wait; cooperative progress keeps
    // this event's deadline and checks the actual SDK verdict at expiry.
    template <typename Wait>
    std::optional<int> wait_pending(int timeout_ms, std::optional<TimePoint> now, Wait &&wait) {
        if (!now) return std::forward<Wait>(wait)(timeout_ms);
        if (timeout_ms < 0) return std::nullopt;
        if (!deadline_) deadline_ = *now + std::chrono::milliseconds(timeout_ms);
        if (*now < *deadline_) return std::nullopt;
        return std::forward<Wait>(wait)(1);
    }

    template <typename Wait>
    std::optional<int> wait_slice(int timeout_ms, TimePoint now, int slice_ms, int timeout_rc, Wait &&wait) {
        using Ms = std::chrono::milliseconds;
        if (!deadline_) deadline_ = now + Ms(timeout_ms);
        const auto remaining = std::chrono::ceil<Ms>(*deadline_ - now).count();
        const bool expired = remaining <= 0;
        const int budget_ms = expired ? 1 : static_cast<int>(std::min<int64_t>(slice_ms, remaining));
        const int rc = wait(budget_ms);
        if (!expired && rc == timeout_rc) return std::nullopt;
        return rc;
    }

    void reset() noexcept { deadline_.reset(); }

private:
    std::optional<TimePoint> deadline_;
};

/**
 * One launched run's completion boundary on the two streams it submits to.
 *
 * A stream query answers "is this queue drained", which is a fact about the
 * queue rather than about a run. Once a successor is queued behind a
 * predecessor, that answer covers the successor too, so a run's own completion
 * needs a boundary of its own: an event recorded on each stream immediately
 * after that stream's kernel. Stream order then makes the event complete only
 * after the kernel it follows has exited, and a run is device-complete when
 * both of its recorded boundaries complete. Neither one alone establishes it —
 * the two kernels handshake, so either may still be running while the other has
 * exited — and a device-side handshake flag does not establish it either, since
 * it is published before the kernel returns.
 *
 * Event handles are runner-owned and live for one pipeline slot, like the
 * slot's `SlotPersistentArgs` device blocks: an event created with the
 * reuse-capable flag re-records without a reset, so creating and destroying a
 * pair per run would add device calls to every dispatch for no gain. The facts
 * — which kernels were submitted, which boundaries were recorded, which have
 * completed — belong to one run, so every read and mutation is keyed on that
 * run's `NativeRunIdentity`. A stale poller and a later run reusing the slot
 * therefore both fail the identity check rather than observing a boundary that
 * is not theirs.
 *
 * Submission and completion are separate facts because a record can fail after
 * its kernel is already submitted. Such a run is `Unfenced`: it holds device
 * work its own events cannot decide, and appending another event proves
 * nothing, because AICore may already be waiting on an AICPU kernel whose
 * submission failed. The caller owes it an independent bounded quiescence
 * proof.
 *
 * Threading: drain retires while a progress thread may be polling, so the state
 * is mutex-guarded, and `poll` try-locks so that a query never waits behind the
 * bounded wait drain holds. Device operations are injected so the whole state
 * machine is exercisable without a device.
 */
class RunCompletionFence {
public:
    /** Boundary owners and waiters. Caller only waits; it owns no boundary. */
    enum class StreamRole : size_t { Aicore = 0, Aicpu = 1, Caller = 2 };
    static constexpr size_t kRoleCount = 2;
    static constexpr size_t kWaiterCount = 3;

    // A failed destroy leaves a handle for cleanup only. It cannot serve another run.
    enum class EventCacheState : uint8_t { Unbound, Recorded, ReleasePending };

    enum class Completion {
        Pending,
        Complete,
        Error,
        /** Submitted device work that no recorded boundary covers. */
        Unfenced,
    };

private:
    struct WaitCounts {
        unsigned pending{0};
        std::array<unsigned, kWaiterCount> committed{};

        unsigned total() const {
            unsigned count = 0;
            for (unsigned waits : committed)
                count += waits;
            return count;
        }
    };

public:
    /**
     * Boundary reference held by a successor or caller that queued a stream
     * wait on it.
     *
     * `boundary` names the recorded event waited on; `waiter` names the
     * stream the wait was queued into, which is the stream whose own
     * completion later covers it. The two are distinct on purpose: the join
     * crosses the streams, so a proof about one stream cannot retire a wait
     * sitting in the other.
     *
     * The token *is* the count it holds, so it moves and never copies: two
     * tokens naming one reference would each be releasable, and the second
     * release would consume some other live wait's count. A move empties the
     * source, and move assignment is deleted rather than allowed to overwrite —
     * and so drop — a live destination token.
     *
     * Each token pins the counters for the event it reserved. Ordinary
     * rearming requires zero references. A reset drops the event and its
     * counters even if a token survives with identical launch metadata.
     */
    class WaitReference {
    public:
        WaitReference() = default;
        WaitReference(const WaitReference &) = delete;
        WaitReference &operator=(const WaitReference &) = delete;
        WaitReference &operator=(WaitReference &&) = delete;

        WaitReference(WaitReference &&other) noexcept :
            fence_(other.fence_),
            counts_(std::move(other.counts_)),
            boundary_(other.boundary_),
            waiter_(other.waiter_),
            state_(other.state_) {
            other.clear();
        }

        bool valid() const { return state_ != State::Empty; }
        bool committed() const { return state_ == State::Committed; }
        StreamRole boundary() const { return boundary_; }
        StreamRole waiter() const { return waiter_; }

    private:
        friend class RunCompletionFence;
        enum class State : uint8_t { Empty, Reserved, Committed };

        void clear() {
            fence_ = nullptr;
            counts_.reset();
            boundary_ = StreamRole::Aicore;
            waiter_ = StreamRole::Aicore;
            state_ = State::Empty;
        }

        const RunCompletionFence *fence_{nullptr};
        std::shared_ptr<WaitCounts> counts_;
        StreamRole boundary_{StreamRole::Aicore};
        StreamRole waiter_{StreamRole::Aicore};
        State state_{State::Empty};
    };

    using CreateEventFn = std::function<int(void **out_event)>;
    using RecordEventFn = std::function<int(void *event, void *stream)>;
    using QueryEventFn = std::function<int(void *event, bool *complete)>;
    using WaitEventFn = std::function<int(void *event, int timeout_ms)>;
    using DestroyEventFn = std::function<int(void *event)>;

    struct DeviceEventOps {
        CreateEventFn create;
        RecordEventFn record;
        QueryEventFn query;
        WaitEventFn wait;
        DestroyEventFn destroy;
    };

    explicit RunCompletionFence(DeviceEventOps ops) :
        ops_(std::move(ops)) {}
    RunCompletionFence(const RunCompletionFence &) = delete;
    RunCompletionFence &operator=(const RunCompletionFence &) = delete;

    // Allocation only: preserve the current run's identity, completion and wait references.
    int prepare_resources() {
        std::lock_guard<std::mutex> lock(mutex_);
        return prepare_resources_locked();
    }

    /**
     * Take the fence for one run, committing both events on first use.
     *
     * Reuse pre-created events, creating any missing ones ahead of the caller's
     * first device-visible submission, so a run that cannot be fenced fails while it is still
     * rollback-able. A previous run's facts are dropped; outstanding wait
     * references are not droppable, so an armed-over fence that still holds
     * one is refused and its slot stops admitting runs.
     */
    int arm(const NativeRunIdentity &identity) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (references_outstanding()) return PTO_RUNTIME_ERR_INTERNAL;
        const int rc = prepare_resources_locked();
        if (rc != 0) return rc;
        for (Boundary &boundary : boundaries_) {
            boundary.reset_run_facts();
        }
        identity_ = identity;
        armed_ = true;
        return 0;
    }

    /**
     * Record that one stream's kernel reached its device queue.
     *
     * Separate from `record` so the caller states it the instant the
     * submission is accepted, before anything that can still fail.
     */
    void note_kernel_submitted(const NativeRunIdentity &identity, StreamRole role) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!owns(identity)) return;
        boundary(role).kernel_submitted = true;
    }

    /** Record this run's boundary on one stream, after that stream's kernel. */
    int record(const NativeRunIdentity &identity, StreamRole role, void *stream, bool whole_operator = false) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!owns(identity) || stream == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
        Boundary &target = boundary(role);
        if (target.event == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
        // A boundary another run's join still waits on cannot be re-recorded:
        // its wait would then be satisfied by this run's kernel instead.
        if (target.referenced()) {
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        int rc = ops_.record(target.event, stream);
        if (rc != 0) {
            if (target.error == 0) target.error = rc;
            return rc;
        }
        target.recorded = true;
        event_cache_ = EventCacheState::Recorded;
        target.whole_operator = whole_operator;
        target.complete = false;
        target.observation_budget.reset();
        trace_record(role, target.event, stream);
        return 0;
    }

    /**
     * Whether this run's completion is decidable from its own boundaries: both
     * kernels submitted and both boundaries recorded.
     */
    bool fenced(const NativeRunIdentity &identity) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return owns(identity) && fully_fenced();
    }

    // A successor may wait on AICPU only when its record followed the
    // intra-run wait for AICore. Re-arming the event clears that fact.
    bool covers_operator(const NativeRunIdentity &identity) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return owns(identity) && boundary(StreamRole::Aicpu).whole_operator;
    }

    /** Whether any device operation still names this run's resources. */
    bool has_device_references(const NativeRunIdentity &identity) const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!owns(identity)) return false;
        for (const Boundary &target : boundaries_) {
            if (target.kernel_submitted || target.committed_waits_total() > 0) return true;
        }
        return false;
    }

    /**
     * Query both boundaries without waiting.
     *
     * Reports `Pending` rather than waiting behind the run's owner: drain holds
     * the state for the whole of its bounded wait, and a progress thread that
     * blocked there would stall for that timeout — on a2a3 while also holding
     * the stream pair, whose retirement would then block too. "Ask again" is
     * the correct answer for a non-blocking query, and it is what
     * `RunStreamPair::poll` answers in the same situation.
     */
    Completion poll(const NativeRunIdentity &identity) {
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock.owns_lock()) return Completion::Pending;
        if (!owns(identity)) return Completion::Error;
        if (first_error() != 0) return Completion::Error;
        if (!fully_fenced()) return Completion::Unfenced;
        const unsigned cached = cached_completion_mask();
        for (size_t index = 0; index != boundaries_.size(); ++index) {
            Boundary &target = boundaries_[index];
            const auto role = static_cast<StreamRole>(index);
            if (target.complete) continue;
            bool complete = false;
            int rc = ops_.query(target.event, &complete);
            if (rc != 0 || complete) trace_observation(role, "query", rc, complete, cached, true);
            if (rc != 0) {
                if (target.error == 0) target.error = rc;
                return Completion::Error;
            }
            target.complete = complete;
        }
        return fully_complete() ? Completion::Complete : Completion::Pending;
    }

    /**
     * Wait for both boundaries with a bounded per-boundary timeout.
     *
     * Reports the first device error, so the caller's timeout and recovery
     * policy reads the same rc it reads from a stream wait. A fence that cannot
     * decide the run returns `PTO_RUNTIME_ERR_INTERNAL` rather than a false
     * completion — the caller owes an `Unfenced` run its own bounded proof.
     */
    int wait(const NativeRunIdentity &identity, int timeout_ms) {
        std::lock_guard<std::mutex> lock(mutex_);
        return *wait_boundaries_locked(identity, timeout_ms, std::nullopt);
    }

    // Release the fence between SDK waits so an independent recovery observer
    // can inspect the AICore boundary. Each event owns its deadline and asks
    // the SDK for a final verdict when that deadline has elapsed.
    std::optional<int> wait_slice(
        const NativeRunIdentity &identity, int timeout_ms, int slice_ms, int timeout_rc,
        EventObservationBudget::TimePoint now
    ) {
        std::lock_guard<std::mutex> lock(mutex_);
        return wait_boundaries_locked(identity, timeout_ms, std::nullopt, WaitSlice{slice_ms, timeout_rc, now});
    }

    // Same ordered physical wait as wait(), but return pending instead of
    // occupying the progress owner while the current event has time left.
    std::optional<int>
    progress_wait(const NativeRunIdentity &identity, int timeout_ms, EventObservationBudget::TimePoint now) {
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock.owns_lock()) return std::nullopt;
        return wait_boundaries_locked(identity, timeout_ms, now);
    }

    /**
     * Query one recorded boundary of one run, without waiting and without
     * touching that run's own completion facts.
     *
     * Separate from `poll` because this answers a question *about* a run asked
     * by someone else — a successor deciding whether there is anything left to
     * be ordered behind — rather than deciding the run. It caches nothing for
     * the same reason: the observation belongs to the asker, and the owner's
     * `complete` flags stay the record of what the owner itself observed.
     *
     * Refuses a run this fence no longer owns and a boundary that was never
     * recorded, which is what makes a true answer attributable to that exact
     * run's boundary rather than to a slot that has moved on.
     */
    int query_boundary(const NativeRunIdentity &identity, StreamRole role, bool *complete) const {
        if (complete == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
        *complete = false;
        std::lock_guard<std::mutex> lock(mutex_);
        if (!owns(identity)) return PTO_RUNTIME_ERR_INTERNAL;
        const Boundary &target = boundary(role);
        if (!target.recorded || target.event == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
        if (target.complete) {
            *complete = true;
            return 0;
        }
        const int rc = ops_.query(target.event, complete);
        if (rc != 0 || *complete) trace_observation(role, "query", rc, *complete, 0, false);
        return rc;
    }

    /**
     * Give up this run's arming so the slot can serve its next run.
     *
     * Idempotent, and a no-op for a caller that does not own the arming, so
     * every path that can end a run may call it. A wait reference cannot be
     * abandoned by retiring, so a fence still holding one stays armed and its
     * slot stops admitting runs until the reference is released.
     */
    int retire(const NativeRunIdentity &identity) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!owns(identity)) return 0;
        if (references_outstanding()) return PTO_RUNTIME_ERR_INTERNAL;
        armed_ = false;
        identity_ = NativeRunIdentity{};
        return 0;
    }

    // A preallocated fence has no stream binding. A retired one can still
    // retain a counter, even across a later arming that submitted nothing.
    int release_idle_events(bool &released, bool (*should_stop)(void *) = nullptr, void *stop_ctx = nullptr) {
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock.owns_lock()) return 0;
        if (armed_ || references_outstanding() || event_cache_ == EventCacheState::Unbound) return 0;
        const int rc = release_locked(nullptr, should_stop, stop_ctx);
        if (rc == 0 && event_cache_ == EventCacheState::Unbound) released = true;
        return rc;
    }

    /**
     * Destroy both events, keeping a handle whose destroy failed.
     *
     * Refuses while any reservation or committed reference is outstanding, for
     * the reason `arm`, `record` and `retire` do: destroying an event a queued
     * wait still names is the hazard the whole reference model exists to
     * prevent, and it is the last place that could still happen. The counters
     * and handles are left untouched so a caller that has since released can
     * retry. Teardown after a verified reset takes `abandon()` instead, which
     * invalidates the whole generation in one step rather than per handle.
     */
    int release(
        simpler::DeviceReleaseOutcome *outcome_out = nullptr, bool (*should_stop)(void *) = nullptr,
        void *stop_ctx = nullptr
    ) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (references_outstanding()) return PTO_RUNTIME_ERR_INTERNAL;
        return release_locked(outcome_out, should_stop, stop_ctx);
    }

    /**
     * Forget both handles after a device reset without invoking destroy.
     *
     * Unlike `release()` this drops outstanding references too, because a
     * verified reset invalidates every device reference to this generation at
     * once — which is the one proof that covers a queued wait without the
     * stream it sits in ever completing. Tokens still held against that
     * generation now name counters that are gone;
     * `discard_stale_wait_reference` is how their holders drop them.
     */
    void abandon() {
        std::lock_guard<std::mutex> lock(mutex_);
        for (Boundary &target : boundaries_) {
            target = Boundary{};
        }
        armed_ = false;
        event_cache_ = EventCacheState::Unbound;
        identity_ = NativeRunIdentity{};
    }

    // ---- Cross-run join contract -----------------------------------------
    //
    // A successor waits on its actual CPU stream for this run's whole-operator
    // CPU boundary before publication. Its fork orders Core behind that CPU
    // dependency. A proof event behind the cross-run wait covers consumption
    // without waiting for successor computation. Each queued wait holds its
    // own boundary reference until the corresponding proof is observed.
    //
    // A reference is a count, and every guard below exists because there is
    // exactly one way to get a count wrong: decrement one that is not yours.
    // The token therefore moves rather than copies (no second releaser), and
    // carries the fence and the arming it was minted against, which every
    // mutation re-checks (no other fence's counter, no later run's). The only
    // thing that may drop a count without a per-stream proof is a verified
    // reset, and it does so wholesale through `abandon()`.

    /**
     * Reserve a reference to one recorded boundary before queueing a wait on
     * it. Reserving ahead of the wait is what makes the failure path safe: a
     * wait that was never queued is revoked, and one that was is committed.
     */
    int reserve_wait_reference(
        const NativeRunIdentity &identity, StreamRole boundary_role, StreamRole waiter_role, WaitReference *out
    ) {
        if (out == nullptr || out->valid() || static_cast<size_t>(boundary_role) >= kRoleCount ||
            static_cast<size_t>(waiter_role) > static_cast<size_t>(StreamRole::Caller))
            return PTO_RUNTIME_ERR_INTERNAL;
        std::lock_guard<std::mutex> lock(mutex_);
        if (!owns(identity)) return PTO_RUNTIME_ERR_INTERNAL;
        Boundary &target = boundary(boundary_role);
        if (!target.recorded) return PTO_RUNTIME_ERR_INTERNAL;
        ++target.counts->pending;
        out->fence_ = this;
        out->counts_ = target.counts;
        out->boundary_ = boundary_role;
        out->waiter_ = waiter_role;
        out->state_ = WaitReference::State::Reserved;
        return 0;
    }

    /**
     * The device event a reserved reference names, for the caller to queue its
     * stream wait on. Null unless this run owns a recorded boundary there.
     */
    void *boundary_event(const NativeRunIdentity &identity, StreamRole role) const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!owns(identity)) return nullptr;
        const Boundary &target = boundary(role);
        return target.recorded ? target.event : nullptr;
    }

    /** Promote a reservation whose stream wait was queued successfully. */
    int commit_wait_reference(WaitReference &ref) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (ref.state_ != WaitReference::State::Reserved || !recognises(ref)) {
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        --ref.counts_->pending;
        ++ref.counts_->committed[static_cast<size_t>(ref.waiter_)];
        ref.state_ = WaitReference::State::Committed;
        return 0;
    }

    /** Drop a reservation whose stream wait was never queued. */
    int revoke_wait_reference(WaitReference &ref) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (ref.state_ != WaitReference::State::Reserved || !recognises(ref)) {
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        --ref.counts_->pending;
        ref.clear();
        return 0;
    }

    /**
     * Release a committed reference against the completion of the successor
     * stream that holds its wait.
     *
     * `proven_waiter` must be that stream: a proof about the other one leaves
     * the wait uncovered, so it is refused rather than silently accepted.
     */
    int release_wait_reference(WaitReference &ref, StreamRole proven_waiter) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (ref.state_ != WaitReference::State::Committed || !recognises(ref)) {
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        if (proven_waiter != ref.waiter_) return PTO_RUNTIME_ERR_INTERNAL;
        return drop_committed_reference(ref);
    }

    /**
     * Release a committed reference against a proof that covers the device as
     * a whole — a verified reset or quarantine that invalidated every
     * reference to this generation's events.
     *
     * Still bound to the arming that minted the token: quiescence licenses
     * releasing a reference without a per-stream proof, not charging one run's
     * release to a later run's counters. A token whose generation is gone is
     * `discard_stale_wait_reference`'s business.
     */
    int release_wait_reference_on_quiescence(WaitReference &ref) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (ref.state_ != WaitReference::State::Committed || !recognises(ref)) {
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        return drop_committed_reference(ref);
    }

    /**
     * Empty a token whose generation on *this* fence is gone, holding every
     * counter still.
     *
     * `abandon()` drops the counts of an invalidated device generation in one
     * step, which leaves whoever held tokens against it holding names for
     * counters that are gone. This is how those are dropped.
     *
     * Only the fence that minted a token may judge it stale, and only two
     * answers are refusals rather than one. A token this fence still recognises
     * is current, so emptying it would leak the count it holds — release it
     * instead. And a token *another* fence minted is not stale here either: it
     * is simply not this fence's to judge, and emptying it would strand the
     * count it still holds over there, leaving that fence blocked from retiring
     * with no token left to release it. "Not mine" and "no longer live" are
     * different questions; conflating them is how a foreign fence deletes a
     * live reference.
     */
    int discard_stale_wait_reference(WaitReference &ref) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!ref.valid()) return PTO_RUNTIME_ERR_INTERNAL;
        if (ref.fence_ != this) return PTO_RUNTIME_ERR_INTERNAL;
        if (recognises(ref)) return PTO_RUNTIME_ERR_INTERNAL;
        ref.clear();
        return 0;
    }

    /** Committed references naming one boundary, summed over waiter streams. */
    unsigned committed_wait_count(StreamRole boundary_role) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return boundary(boundary_role).committed_waits_total();
    }

    bool armed() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return armed_;
    }
    bool kernel_submitted(const NativeRunIdentity &identity, StreamRole role) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return owns(identity) && boundary(role).kernel_submitted;
    }
    bool boundary_recorded(const NativeRunIdentity &identity, StreamRole role) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return owns(identity) && boundary(role).recorded;
    }
    int boundary_error(const NativeRunIdentity &identity, StreamRole role) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return owns(identity) ? boundary(role).error : 0;
    }

private:
    int release_locked(
        simpler::DeviceReleaseOutcome *outcome_out = nullptr, bool (*should_stop)(void *) = nullptr,
        void *stop_ctx = nullptr
    ) {
        simpler::DeviceReleaseOutcome outcome;
        bool stopped = false;
        for (Boundary &target : boundaries_) {
            if (target.event == nullptr) continue;
            if (should_stop != nullptr && should_stop(stop_ctx)) {
                stopped = true;
                break;
            }
            const int rc = ops_.destroy(target.event);
            if (rc != 0) {
                if (!outcome.record(rc)) break;
                continue;
            }
            target = Boundary{};
        }
        if (outcome_out != nullptr) (void)outcome_out->merge(outcome);
        const int rc = outcome.error_or_reset();
        armed_ = false;
        identity_ = NativeRunIdentity{};
        event_cache_ = (rc == 0 && !stopped) ? EventCacheState::Unbound : EventCacheState::ReleasePending;
        return (stopped && rc == 0) ? PTO_RUNTIME_ERR_INVALID_STATE : rc;
    }

    unsigned cached_completion_mask() const {
        unsigned mask = 0;
        for (size_t index = 0; index != boundaries_.size(); ++index)
            if (boundaries_[index].complete) mask |= 1U << index;
        return mask;
    }

    // These records describe existing operations; they neither query an event
    // nor change the cache. The SDK adapter's raw return is paired by event,
    // operation and thread, while this fence supplies its full owner identity.
    void trace_record(StreamRole role, void *event, void *stream) const {
        try {
            if (!SIMPLER_HOST_STRACE || !unified_log_host_span_enabled()) return;
            char attrs[SIMPLER_HOST_SPAN_ATTRIBUTES_CAPACITY];
            if (!simpler::host_trace::format_attributes(
                    attrs, "f=", this, " e=", event, " s=", stream, " role=", static_cast<size_t>(role),
                    " gen=", identity_.generation, " disp=", identity_.dispatch_id, " slot=", identity_.pipeline_slot
                )) {
                STRACE_HOST_SPAN_AT_A("chip.run.proof.invalid", STRACE_NOW_NS(), 0, 1, "truncated=1");
                return;
            }
            STRACE_HOST_SPAN_AT_A("chip.run.proof.record", STRACE_NOW_NS(), 0, 1, attrs);
        } catch (...) {}
    }

    void trace_observation(
        StreamRole role, const char *operation, int rc, bool complete, unsigned cached, bool owner
    ) const {
        try {
            if (!SIMPLER_HOST_STRACE || !unified_log_host_span_enabled()) return;
            char attrs[SIMPLER_HOST_SPAN_ATTRIBUTES_CAPACITY];
            if (!simpler::host_trace::format_attributes(
                    attrs, "f=", this, " e=", boundary(role).event, " role=", static_cast<size_t>(role),
                    " gen=", identity_.generation, " disp=", identity_.dispatch_id, " slot=", identity_.pipeline_slot,
                    " op=", operation, " rc=", rc, " c=", complete, " cache=", cached, " owner=", owner
                )) {
                STRACE_HOST_SPAN_AT_A("chip.run.proof.invalid", STRACE_NOW_NS(), 0, 1, "truncated=1");
                return;
            }
            STRACE_HOST_SPAN_AT_A("chip.run.proof.consume", STRACE_NOW_NS(), 0, 1, attrs);
        } catch (...) {}
    }

    int prepare_resources_locked() {
        if (event_cache_ == EventCacheState::ReleasePending) {
            const int rc = release_locked();
            if (rc != 0) return rc;
        }
        for (Boundary &boundary : boundaries_) {
            if (boundary.event != nullptr) continue;
            // Allocate only when creating the event, never while submitting a wait.
            try {
                boundary.counts = std::make_shared<WaitCounts>();
            } catch (const std::bad_alloc &) {
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            void *event = nullptr;
            const int rc = ops_.create(&event);
            if (rc != 0) return rc;
            boundary.event = event;
        }
        return 0;
    }

    struct Boundary {
        void *event{nullptr};
        bool kernel_submitted{false};
        bool recorded{false};
        bool whole_operator{false};
        bool complete{false};
        // First query / wait / record failure seen on this boundary.
        int error{0};
        EventObservationBudget observation_budget;
        std::shared_ptr<WaitCounts> counts;

        /** Drop the previous run's facts, keeping the event and its references. */
        void reset_run_facts() {
            kernel_submitted = false;
            recorded = false;
            whole_operator = false;
            complete = false;
            error = 0;
            observation_budget.reset();
        }

        unsigned committed_waits_total() const { return counts ? counts->total() : 0; }
        bool referenced() const { return counts && (counts->pending || counts->total()); }
    };

    struct WaitSlice {
        int ms;
        int timeout_rc;
        EventObservationBudget::TimePoint now;
    };

    std::optional<int> wait_boundaries_locked(
        const NativeRunIdentity &identity, int timeout_ms, std::optional<EventObservationBudget::TimePoint> now,
        std::optional<WaitSlice> slice = std::nullopt
    ) {
        if (!owns(identity) || !fully_fenced()) return PTO_RUNTIME_ERR_INTERNAL;
        // AICPU first, with a separate wait budget for each boundary.
        const unsigned cached = cached_completion_mask();
        for (StreamRole role : {StreamRole::Aicpu, StreamRole::Aicore}) {
            Boundary &target = boundary(role);
            if (target.complete) continue;
            int rc = 0;
            bool complete = false;
            if ((now || slice) && target.error != 0) return target.error;
            if (now) {
                rc = ops_.query(target.event, &complete);
                if (rc != 0 || complete) trace_observation(role, "query", rc, complete, cached, true);
            }
            if (rc == 0 && !complete) {
                auto wait = [&](int budget_ms) {
                    const int wait_rc = ops_.wait(target.event, budget_ms);
                    trace_observation(role, "wait", wait_rc, wait_rc == 0, cached, true);
                    return wait_rc;
                };
                const auto step = slice ? target.observation_budget.wait_slice(
                                              timeout_ms, slice->now, slice->ms, slice->timeout_rc, wait
                                          ) :
                                          target.observation_budget.wait_pending(timeout_ms, now, wait);
                if (!step) return std::nullopt;
                rc = *step;
            }
            if (rc != 0) {
                if (target.error == 0) target.error = rc;
                return rc;
            }
            target.complete = true;
            if (slice && role == StreamRole::Aicpu && !boundary(StreamRole::Aicore).complete) return std::nullopt;
        }
        return 0;
    }

    bool owns(const NativeRunIdentity &identity) const { return armed_ && identity_ == identity; }

    bool recognises(const WaitReference &ref) const {
        return armed_ && ref.fence_ == this && ref.counts_ == boundary(ref.boundary_).counts;
    }

    Boundary &boundary(StreamRole role) { return boundaries_[static_cast<size_t>(role)]; }
    const Boundary &boundary(StreamRole role) const { return boundaries_[static_cast<size_t>(role)]; }

    bool fully_fenced() const {
        for (const Boundary &target : boundaries_) {
            if (!target.kernel_submitted || !target.recorded) return false;
        }
        return true;
    }

    bool fully_complete() const {
        for (const Boundary &target : boundaries_) {
            if (!target.complete) return false;
        }
        return true;
    }

    int first_error() const {
        for (const Boundary &target : boundaries_) {
            if (target.error != 0) return target.error;
        }
        return 0;
    }

    bool references_outstanding() const {
        for (const Boundary &target : boundaries_) {
            if (target.referenced()) return true;
        }
        return false;
    }

    /**
     * Consume one committed reference. Callers establish that this fence
     * recognises the token (`recognises`) before reaching here — that check is
     * what makes the counter this decrements the token's own.
     */
    int drop_committed_reference(WaitReference &ref) {
        unsigned &count = ref.counts_->committed[static_cast<size_t>(ref.waiter_)];
        if (count == 0) return PTO_RUNTIME_ERR_INTERNAL;
        --count;
        ref.clear();
        return 0;
    }

    mutable std::mutex mutex_;
    std::array<Boundary, kRoleCount> boundaries_{};
    NativeRunIdentity identity_{};
    bool armed_{false};
    EventCacheState event_cache_{EventCacheState::Unbound};
    DeviceEventOps ops_;
};
