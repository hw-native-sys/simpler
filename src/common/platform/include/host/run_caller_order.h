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

#include <array>
#include <functional>
#include <mutex>
#include <optional>
#include <utility>

#include "acl_error_names.h"
#include "run_completion_fence.h"

/**
 * One slot's publication/caller entry fork and caller exit-wait proof.
 * The AICPU stream publishes before the AICore may read shared state; without
 * a caller or any queued dependency/publication no fork is queued. Kernel completion belongs
 * to RunCompletionFence; a distinct caller keeps its AICPU boundary referenced
 * until the caller has consumed the wait. An aliased CPU caller records only
 * its tail proof. No caller stream is owned here.
 */
class RunCallerOrder {
public:
    using StreamWait = std::function<int(void *, void *)>;
    using StreamSync = std::function<int(void *, int)>;
    using Completion = RunCompletionFence::Completion;
    using Role = RunCompletionFence::StreamRole;
    using EventCacheState = RunCompletionFence::EventCacheState;

    RunCallerOrder(RunCompletionFence::DeviceEventOps ops, StreamWait stream_wait, StreamSync sync) :
        ops_(std::move(ops)),
        stream_wait_(std::move(stream_wait)),
        sync_(std::move(sync)) {}

    // Provision every possible caller edge without binding a run or queueing work.
    int prepare_resources() {
        std::lock_guard<std::mutex> lock(mutex_);
        return prepare_resources_locked(true, false);
    }

    int arm(const NativeRunIdentity &id, void *caller, void *aicpu, void *aicore) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (active_ || aicpu == nullptr || aicore == nullptr || caller == aicore) return PTO_RUNTIME_ERR_INVALID_STATE;
        const int rc = prepare_resources_locked(caller != nullptr, caller == aicpu);
        if (rc != 0) return rc;
        identity_ = id;
        tail_observation_budget_.reset();
        streams_ = {caller, aicpu, aicore};
        active_ = true;
        return 0;
    }

    template <typename Publish>
    int fork(const NativeRunIdentity &id, LaunchProgressSink &sink, Publish &&publish) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!owns(id) || submitted_) return PTO_RUNTIME_ERR_INVALID_STATE;
        // Earlier dependency commands can already make this transaction Partial.
        if (streams_[Caller] != nullptr && streams_[Caller] != streams_[Aicpu]) {
            // A failed record/wait can still leave a queued reference.
            submitted_ = true;
            sink.mark_submitted();
            int rc = ops_.record(events_[Start], streams_[Caller]);
            if (rc != 0) return rc;
            rc = stream_wait_(streams_[Aicpu], events_[Start]);
            if (rc != 0) return rc;
        }
        int rc = 0;
        try {
            rc = std::forward<Publish>(publish)();
        } catch (...) {
            submitted_ = submitted_ || sink.submitted();
            throw;
        }
        submitted_ = submitted_ || sink.submitted();
        if (rc == 0 && streams_[Caller] == streams_[Aicpu]) {
            // A caller's preceding commands must order the Core even without publication.
            submitted_ = true;
            sink.mark_submitted();
        }
        if (rc != 0 || !submitted_) return rc;
        // The AICore cannot read its descriptor or report startup before the
        // AICPU-stream publication has completed, including on a cold block.
        rc = ops_.record(events_[Fork], streams_[Aicpu]);
        if (rc != 0) return rc;
        return stream_wait_(streams_[Aicore], events_[Fork]);
    }

    // Called after the AICPU boundary is recorded behind its own AICore wait.
    int join(const NativeRunIdentity &id, RunCompletionFence &fence) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!owns(id) || !submitted_ || reference_.valid()) return PTO_RUNTIME_ERR_INVALID_STATE;
        if (streams_[Caller] == streams_[Aicpu]) {
            const int rc = ops_.record(events_[Tail], streams_[Caller]);
            tail_recorded_ = rc == 0;
            return rc;
        }
        int rc = fence.reserve_wait_reference(id, Role::Aicpu, Role::Caller, &reference_);
        if (rc != 0) return rc;
        fence_ = &fence;
        rc = stream_wait_(streams_[Caller], fence.boundary_event(id, Role::Aicpu));
        const int commit_rc = fence.commit_wait_reference(reference_);
        if (rc != 0) return rc;
        if (commit_rc != 0) return commit_rc;
        rc = ops_.record(events_[Tail], streams_[Caller]);
        tail_recorded_ = rc == 0;
        return rc;
    }

    Completion poll(const NativeRunIdentity &id) {
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock.owns_lock()) return Completion::Pending;
        if (!owns(id)) return Completion::Error;
        if (!submitted_ || consumed_) return Completion::Complete;
        if (!tail_recorded_) return Completion::Unfenced;
        bool complete = false;
        if (ops_.query(events_[Tail], &complete) != 0) return Completion::Error;
        return complete ? Completion::Complete : Completion::Pending;
    }

    // Consume only first-hand physical proof; never wait or synchronize.
    int poll_discharge(const NativeRunIdentity &id, bool boundaries_complete) {
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock.owns_lock()) return SIMPLER_NATIVE_RUN_POLL_NOT_READY;
        const auto rc = discharge_locked(id, std::nullopt, boundaries_complete, false, std::nullopt);
        if (!rc) return SIMPLER_NATIVE_RUN_POLL_NOT_READY;
        return *rc == 0 ? SIMPLER_NATIVE_RUN_POLL_COMPLETE : SIMPLER_NATIVE_RUN_POLL_ERROR;
    }

    int discharge(
        const NativeRunIdentity &id, int timeout_ms, bool boundaries_complete = false, bool allow_stream_sync = true
    ) {
        std::lock_guard<std::mutex> lock(mutex_);
        return *discharge_locked(id, timeout_ms, boundaries_complete, allow_stream_sync, std::nullopt);
    }

    std::optional<int>
    progress_discharge(const NativeRunIdentity &id, int timeout_ms, EventObservationBudget::TimePoint now) {
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock.owns_lock()) return std::nullopt;
        return discharge_locked(id, timeout_ms, true, false, now);
    }

    // The caller is the CPU stream and its drain already covers the tail.
    int confirm_caller_drained(const NativeRunIdentity &id) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!active_) return 0;
        if (!owns(id) || reference_.valid() || streams_[Caller] != streams_[Aicpu])
            return PTO_RUNTIME_ERR_INVALID_STATE;
        consumed_ = true;
        return 0;
    }

    int retire(const NativeRunIdentity &id) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!active_) return 0;
        if (!owns(id) || reference_.valid() || (submitted_ && !consumed_)) return PTO_RUNTIME_ERR_INVALID_STATE;
        if (submitted_) event_cache_ = EventCacheState::Recorded;
        active_ = submitted_ = tail_recorded_ = consumed_ = false;
        streams_ = {};
        fence_ = nullptr;
        return 0;
    }

    int release(
        simpler::DeviceReleaseOutcome *outcome_out = nullptr, bool (*should_stop)(void *) = nullptr,
        void *stop_ctx = nullptr
    ) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (active_) return PTO_RUNTIME_ERR_INVALID_STATE;
        return release_locked(outcome_out, should_stop, stop_ctx);
    }

    int release_idle_events(bool &released, bool (*should_stop)(void *) = nullptr, void *stop_ctx = nullptr) {
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock.owns_lock()) return 0;
        if (active_ || event_cache_ == EventCacheState::Unbound) return 0;
        const int rc = release_locked(nullptr, should_stop, stop_ctx);
        if (rc == 0 && event_cache_ == EventCacheState::Unbound) released = true;
        return rc;
    }

    // No device calls: the caller has ended or quarantined the generation.
    void abandon() {
        std::lock_guard<std::mutex> lock(mutex_);
        events_ = {};
        streams_ = {};
        active_ = submitted_ = tail_recorded_ = consumed_ = false;
        event_cache_ = EventCacheState::Unbound;
        if (fence_ != nullptr) fence_->discard_stale_wait_reference(reference_);
        fence_ = nullptr;
    }

private:
    int release_locked(
        simpler::DeviceReleaseOutcome *outcome_out = nullptr, bool (*should_stop)(void *) = nullptr,
        void *stop_ctx = nullptr
    ) {
        simpler::DeviceReleaseOutcome outcome;
        bool stopped = false;
        for (void *&event : events_) {
            if (event == nullptr) continue;
            if (should_stop != nullptr && should_stop(stop_ctx)) {
                stopped = true;
                break;
            }
            const int rc = ops_.destroy(event);
            if (rc == 0) {
                event = nullptr;
            } else if (!outcome.record(rc)) {
                break;
            }
        }
        if (outcome_out != nullptr) (void)outcome_out->merge(outcome);
        const int rc = outcome.error_or_reset();
        event_cache_ = (rc == 0 && !stopped) ? EventCacheState::Unbound : EventCacheState::ReleasePending;
        return (stopped && rc == 0) ? PTO_RUNTIME_ERR_INVALID_STATE : rc;
    }

    // No timeout means query-only: never wait, arm a budget or synchronize.
    // A supplied timeout with now selects cooperative rather than blocking wait.
    std::optional<int> discharge_locked(
        const NativeRunIdentity &id, std::optional<int> timeout_ms, bool boundaries_complete, bool allow_stream_sync,
        std::optional<EventObservationBudget::TimePoint> now
    ) {
        if (!active_) return 0;
        if (!owns(id)) return PTO_RUNTIME_ERR_INVALID_STATE;
        if (submitted_ && !consumed_) {
            if (streams_[Caller] == nullptr && boundaries_complete) {
                consumed_ = true;
            } else if (tail_recorded_) {
                bool complete = false;
                if (now || !timeout_ms) {
                    const int rc = ops_.query(events_[Tail], &complete);
                    if (rc != 0) return rc;
                }
                if (!complete) {
                    if (!timeout_ms) return std::nullopt;
                    const auto step = tail_observation_budget_.wait_pending(*timeout_ms, now, [&](int budget_ms) {
                        return ops_.wait(events_[Tail], budget_ms);
                    });
                    if (!step || *step != 0) return step;
                }
            } else {
                if (!allow_stream_sync || !timeout_ms) return PTO_RUNTIME_ERR_INTERNAL;
                // Only the caller can still reference the missing tail once
                // both execution boundaries have proved their last use.
                int first = 0;
                for (size_t i = 0; i < streams_.size(); ++i) {
                    if (boundaries_complete && i != Caller) continue;
                    void *stream = streams_[i];
                    if (stream == nullptr) continue;
                    bool duplicate = false;
                    for (size_t j = 0; j < i; ++j)
                        duplicate = duplicate || streams_[j] == stream;
                    if (duplicate) continue;
                    const int rc = sync_(stream, *timeout_ms);
                    if (first == 0) first = rc;
                }
                if (first != 0) return first;
            }
            consumed_ = true;
        }
        if (reference_.valid()) {
            int rc = reference_.committed() ? fence_->release_wait_reference(reference_, Role::Caller) :
                                              fence_->revoke_wait_reference(reference_);
            if (rc != 0) return rc;
        }
        return 0;
    }

    int prepare_resources_locked(bool has_caller, bool aliases_aicpu) {
        if (event_cache_ == EventCacheState::ReleasePending) {
            const int rc = release_locked();
            if (rc != 0) return rc;
        }
        for (size_t i = 0; i < events_.size(); ++i) {
            if (!has_caller && i != Fork) continue;
            if (aliases_aicpu && i == Start) continue;
            if (events_[i] != nullptr) continue;
            void *event = nullptr;
            const int rc = ops_.create(&event);
            if (rc != 0) return rc;
            events_[i] = event;
        }
        return 0;
    }

    static constexpr size_t Start = 0, Fork = 1, Tail = 2;
    static constexpr size_t Caller = 0, Aicpu = 1, Aicore = 2;
    bool owns(const NativeRunIdentity &id) const { return active_ && identity_ == id; }
    std::mutex mutex_;
    RunCompletionFence::DeviceEventOps ops_;
    StreamWait stream_wait_;
    StreamSync sync_;
    std::array<void *, 3> events_{};
    std::array<void *, 3> streams_{};
    NativeRunIdentity identity_{};
    RunCompletionFence *fence_{nullptr};
    RunCompletionFence::WaitReference reference_;
    EventObservationBudget tail_observation_budget_;
    bool active_{false};
    EventCacheState event_cache_{EventCacheState::Unbound};
    bool submitted_{false};
    bool tail_recorded_{false};
    bool consumed_{false};
};
