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
#include <cstdint>
#include <functional>
#include <mutex>
#include <utility>
#include <vector>

#include "run_resource_arena.h"
#include "runtime_c_api.h"

/**
 * Two passive device-timestamp markers per pipeline slot.
 *
 * A run's completion fence answers *whether* it finished. These answer *when*, on the device's own
 * counter, at two positions the fence brackets:
 *
 * - `AicoreStart` — on the AICore stream, after any cross-run wait and before the kernel launch:
 *   the instant that stream was released to begin this run's work.
 * - `WholeOperatorEnd` — on the AICPU stream, behind the wait on this run's *own* AICore boundary:
 *   an instant at which its AICore kernel had returned.
 *
 * Together they make one comparison expressible that neither the AICPU run wall nor any host
 * signal can: a successor's `AicoreStart` against its predecessor's `WholeOperatorEnd`.
 *
 * **No device stream waits on these.** Recording an event is not a wait and no stream ever waits on
 * one of these, so they add no ordering to the streams they sit in and cannot make a missing
 * production wait look satisfied. The production completion fence is untouched: its events stay
 * completion-only with their own contract, and these are separate handles with a separate creation
 * flag, because a timestamp needs a capability the completion flag does not promise.
 *
 * **Reading is two steps: this event's own completion, then its timestamp.** The device having
 * passed the record does not by itself make the timestamp retrievable, so `read()` establishes the
 * event's completion first, bounded by the caller's timeout, and then retrieves. A failure at
 * either step is unavailable with that rc.
 *
 * The completion step is a host call that blocks the host, and it is taken under this object's
 * mutex, so it can delay another position's record. What it does not do is reach a stream: it is
 * per event rather than a stream drain, and it queues nothing, so no device ordering edge exists
 * because of it. `read()` is called at a run's finalize, once that run's own completion has been
 * established.
 *
 * **Ownership is per slot for the runner's life, not per run.** A queued record names its event and
 * the API documents no guarantee that a *failed* record was not queued, so an event is never
 * destroyed per run. It is destroyed at teardown, and only once the streams that recorded it are
 * proven retired — a run stream whose own destroy failed is kept by `RunStreamPair` because it may
 * still hold instructions, and such a stream may still name a marker. Otherwise the events are
 * `retain()`ed for the process's remaining life and the caller reports it. The bootstrap stream
 * pair records none of these and is not part of that condition.
 *
 * Each execution owns its two recording outcomes and any timestamps read back. A position
 * skipped by this execution stays unavailable even when it reuses every field of a descriptor.
 * Only the event and its history survive slot reuse. A second record before a successful read
 * makes attribution ambiguous, as does a timestamp that fails to advance. The event stays
 * uncertain until teardown. Even a failed record may have reached the stream.
 *
 * **Every answer is explicit.** Not recorded by this run, event not created, record failed,
 * synchronize failed, retrieval failed, value did not advance, or uncertain — each is *unavailable*
 * with the rc that says why, never a time. A caller cannot read an absence or an error as an
 * ordering.
 *
 * Event operations are injected, so this state machine is exercisable without a device.
 */
class RunBoundaryMarks {
public:
    enum class Position : size_t { AicoreStart = 0, WholeOperatorEnd = 1, kCount = 2 };

    struct DeviceEventOps {
        /** Create a timestamp-capable event. */
        std::function<int(void **out_event)> create;
        std::function<int(void *event, void *stream)> record;
        /** Establish this event's own completion, bounded. Blocks the caller; queues nothing. */
        std::function<int(void *event, int timeout_ms)> synchronize;
        std::function<int(void *event, uint64_t *out_timestamp)> read_timestamp;
        std::function<int(void *event)> destroy;
    };

    /** One position's answer. `available` is the only thing that licenses reading `timestamp`. */
    struct Mark {
        uint64_t timestamp{0};
        int rc{PTO_RUNTIME_ERR_INTERNAL};
        bool available{false};
    };

    using Recording = std::array<Mark, static_cast<size_t>(Position::kCount)>;

    explicit RunBoundaryMarks(DeviceEventOps ops) :
        ops_(std::move(ops)) {}

    int record(Position position, uint32_t slot, Recording &recording, void *stream) {
        const size_t index = static_cast<size_t>(position);
        if (slot >= slots_.size() || index >= recording.size()) return PTO_RUNTIME_ERR_INTERNAL;
        std::lock_guard<std::mutex> lock(mutex_);
        auto &state = slots_[slot].positions[index];
        Mark &mark = recording[index];
        mark = {};
        if (state.event == nullptr) {
            mark.rc = ops_.create(&state.event);
            if (mark.rc != 0) {
                state.event = nullptr;
                return mark.rc;
            }
        }
        if (state.pending) state.uncertain = true;
        state.pending = true;
        mark.rc = ops_.record(state.event, stream);
        return mark.rc;
    }

    /** Called after completion and before releasing the slot. Repeated reads use this execution's answer. */
    Mark read(Position position, uint32_t slot, Recording &recording, int timeout_ms) {
        const size_t index = static_cast<size_t>(position);
        if (slot >= slots_.size() || index >= recording.size()) return {};
        std::lock_guard<std::mutex> lock(mutex_);
        Mark &mark = recording[index];
        if (mark.available || mark.rc != 0) return mark;

        auto &state = slots_[slot].positions[index];
        if (state.uncertain || !state.pending || state.event == nullptr) {
            mark.rc = PTO_RUNTIME_ERR_INVALID_STATE;
            return mark;
        }
        // The timestamp is retrievable only after this event's own completion.
        uint64_t timestamp = 0;
        mark.rc = ops_.synchronize(state.event, timeout_ms);
        if (mark.rc == 0) mark.rc = ops_.read_timestamp(state.event, &timestamp);
        if (mark.rc == 0 && timestamp <= state.last_timestamp) mark.rc = PTO_RUNTIME_ERR_INVALID_STATE;
        if (mark.rc != 0) {
            state.uncertain = true;
            return mark;
        }
        state.pending = false;
        state.last_timestamp = timestamp;
        mark.timestamp = timestamp;
        mark.available = true;
        return mark;
    }

    /**
     * Destroy every event, reporting the first failure and keeping a handle that survived.
     *
     * Refuses outright once `retain()` has been called: a stream that may still hold a queued
     * record naming one of these events is exactly the condition under which destroying it is
     * not allowed, and that condition does not expire.
     */
    int release() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (retained_) return PTO_RUNTIME_ERR_INVALID_STATE;
        int first_error = 0;
        for (SlotState &slot : slots_) {
            for (PositionState &state : slot.positions) {
                if (state.event == nullptr) continue;
                int rc = ops_.destroy(state.event);
                if (rc != 0) {
                    if (first_error == 0) first_error = rc;
                    continue;
                }
                // A destroyed event's successor would be a new one with its own value sequence,
                // so the attribution state goes with it.
                state = PositionState{};
            }
        }
        return first_error;
    }

    /**
     * Keep every event for the process's remaining life, because a stream that recorded one has
     * not been proven retired.
     *
     * The alternative is destroying an event a surviving stream may still name, which is the one
     * thing this class exists to avoid. Nothing here touches the device, so it is safe on the
     * teardown path that reaches it; the retention is the cost of that stream's own failed
     * destroy, and the caller reports it.
     */
    void retain() {
        std::lock_guard<std::mutex> lock(mutex_);
        retained_ = true;
    }

    /** Whether the events are being kept because a recording stream survived. */
    bool retained() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return retained_;
    }

    /** Forget every event after a device reset, without invoking destroy. */
    void abandon() {
        std::lock_guard<std::mutex> lock(mutex_);
        for (SlotState &slot : slots_) {
            for (PositionState &state : slot.positions) {
                state = PositionState{};
            }
        }
        retained_ = false;
    }

    /** How many events are currently owned. */
    size_t live_event_count() const {
        std::lock_guard<std::mutex> lock(mutex_);
        size_t live = 0;
        for (const SlotState &slot : slots_) {
            for (const PositionState &state : slot.positions) {
                if (state.event != nullptr) ++live;
            }
        }
        return live;
    }

private:
    struct PositionState {
        void *event{nullptr};
        uint64_t last_timestamp{0};
        bool pending{false};
        bool uncertain{false};
    };

    struct SlotState {
        std::array<PositionState, static_cast<size_t>(Position::kCount)> positions{};
    };

public:
    using Storage = std::vector<SlotState>;

    /** Build per-set marks for the grant, detached. May throw; mutates nothing. */
    static Storage build(size_t granted) { return Storage(granted); }

    /**
     * Whether the marks may be replaced at all.
     *
     * Refused while any set holds a recorded mark or a created event: a mark is
     * read back by the run that recorded it, through the set index it names, and
     * an event belongs to this table rather than to any one run.
     */
    bool grant_is_replaceable() const {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const SlotState &slot : slots_) {
            for (const PositionState &state : slot.positions) {
                if (state.event != nullptr || state.pending) return false;
            }
        }
        return true;
    }

    /** Adopt built marks. Never throws, so a multi-owner grant cannot half-apply. */
    void commit(Storage &&built) noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        slots_.swap(built);
    }

private:
    mutable std::mutex mutex_;
    // One per granted run-resource set: a run's marks live here for as long as
    // the run holds its set.
    std::vector<SlotState> slots_ = std::vector<SlotState>(kDefaultRunResourceSets);
    bool retained_{false};
    DeviceEventOps ops_;
};
