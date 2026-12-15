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
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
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
 * After production completion, retirement hands the execution's recording to a reader. The
 * reader holds its event bank across SDK calls while the other bank can record a successor.
 * When both banks are occupied, the new invocation's passive mark is unavailable.
 *
 * **Each slot has two event banks for the runner's life.** A queued record names its event and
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

    using Marks = std::array<Mark, static_cast<size_t>(Position::kCount)>;
    using Sink = std::function<void(const Marks &)>;
    using ThreadFactory = std::function<std::thread(std::function<void()>)>;

    class Recording {
    public:
        Recording() = default;
        Recording(const Recording &) = delete;
        Recording &operator=(const Recording &) = delete;
        Recording(Recording &&other) noexcept { *this = std::move(other); }
        Recording &operator=(Recording &&other) noexcept {
            if (this != &other) {
                bank = std::exchange(other.bank, std::nullopt);
                marks = std::exchange(other.marks, {});
            }
            return *this;
        }

    private:
        friend class RunBoundaryMarks;
        std::optional<size_t> bank;
        Marks marks{};
    };

    explicit RunBoundaryMarks(DeviceEventOps ops) :
        ops_(std::move(ops)) {}

    ~RunBoundaryMarks() { stop_reader(); }

    int record(Position position, uint32_t slot, Recording &recording, void *stream) {
        const size_t index = static_cast<size_t>(position);
        if (slot >= slots_.size() || index >= recording.marks.size()) return PTO_RUNTIME_ERR_INTERNAL;
        std::lock_guard<std::mutex> lock(mutex_);
        auto &banks = slots_[slot];
        Mark &mark = recording.marks[index];
        mark = {};
        if (!recording.bank) {
            const auto free = std::find_if(banks.begin(), banks.end(), [](const Bank &bank) {
                return bank.phase == Phase::Idle;
            });
            if (free == banks.end()) {
                mark.rc = PTO_RUNTIME_ERR_INVALID_STATE;
                return mark.rc;
            }
            recording.bank = static_cast<size_t>(free - banks.begin());
            free->phase = Phase::Recording;
        }
        auto &state = banks[*recording.bank].positions[index];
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

    /** Consume the completed invocation's recording before yielding its pipeline slot. */
    void collect(uint32_t slot, Recording &recording, int timeout_ms, Sink sink, ThreadFactory start = {}) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (slot >= slots_.size() || !recording.bank) {
            const Marks marks = std::exchange(recording.marks, {});
            lock.unlock();
            sink(marks);
            return;
        }
        auto &bank = slots_[slot][*std::exchange(recording.bank, std::nullopt)];
        bank.marks = std::exchange(recording.marks, {});
        bank.timeout_ms = timeout_ms;
        if (start) {
            if (!reader_.joinable()) {
                try {
                    reader_ = start([this] {
                        read_pending();
                    });
                } catch (...) {
                    for (auto &mark : bank.marks)
                        if (mark.rc == 0) mark.rc = PTO_RUNTIME_ERR_INTERNAL;
                    const Marks marks = bank.marks;
                    bank.phase = Phase::Idle;
                    lock.unlock();
                    sink(marks);
                    return;
                }
            }
            bank.sink = std::move(sink);
            bank.phase = Phase::Queued;
            ready_.notify_one();
            return;
        }
        bank.phase = Phase::Reading;
        lock.unlock();
        finish_read(bank, sink);
    }

    void stop_reader() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!reader_.joinable()) return;
            stopping_ = true;
            ready_.notify_one();
        }
        reader_.join();
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = false;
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
        if (reader_.joinable()) return PTO_RUNTIME_ERR_INVALID_STATE;
        for (auto &slot : slots_)
            for (Bank &bank : slot) {
                if (bank.phase == Phase::Queued || bank.phase == Phase::Reading) return PTO_RUNTIME_ERR_INVALID_STATE;
                for (PositionState &state : bank.positions) {
                    if (state.event == nullptr) continue;
                    int rc = ops_.destroy(state.event);
                    if (rc != 0) {
                        if (first_error == 0) first_error = rc;
                        continue;
                    }
                    state = {};
                }
                bank.phase = Phase::Idle;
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
        for (auto &slot : slots_)
            slot = {};
        retained_ = false;
    }

    /** How many events are currently owned. */
    size_t live_event_count() const {
        std::lock_guard<std::mutex> lock(mutex_);
        size_t live = 0;
        for (const auto &slot : slots_)
            for (const Bank &bank : slot)
                for (const PositionState &state : bank.positions)
                    if (state.event != nullptr) ++live;
        return live;
    }

private:
    struct PositionState {
        void *event{nullptr};
        uint64_t last_timestamp{0};
        bool pending{false};
        bool uncertain{false};
    };

    enum class Phase { Idle, Recording, Queued, Reading };

    struct Bank {
        std::array<PositionState, static_cast<size_t>(Position::kCount)> positions{};
        Marks marks{};
        Sink sink;
        int timeout_ms{0};
        Phase phase{Phase::Idle};
    };

    using SlotState = std::array<Bank, 2>;

    void read(PositionState &state, Mark &mark, int timeout_ms) {
        if (mark.rc != 0) return;
        if (state.uncertain || !state.pending || state.event == nullptr) {
            mark.rc = PTO_RUNTIME_ERR_INVALID_STATE;
            return;
        }
        uint64_t timestamp = 0;
        mark.rc = ops_.synchronize(state.event, timeout_ms);
        if (mark.rc == 0) mark.rc = ops_.read_timestamp(state.event, &timestamp);
        if (mark.rc == 0 && timestamp <= state.last_timestamp) mark.rc = PTO_RUNTIME_ERR_INVALID_STATE;
        if (mark.rc != 0) {
            state.uncertain = true;
            return;
        }
        state.pending = false;
        state.last_timestamp = timestamp;
        mark.timestamp = timestamp;
        mark.available = true;
    }

    Bank *next_pending() {
        for (auto &slot : slots_)
            for (Bank &bank : slot)
                if (bank.phase == Phase::Queued) return &bank;
        return nullptr;
    }

    void read_pending() {
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex_);
            ready_.wait(lock, [this] {
                return stopping_ || next_pending() != nullptr;
            });
            Bank *bank = next_pending();
            if (bank == nullptr) return;
            Sink sink = std::move(bank->sink);
            bank->phase = Phase::Reading;
            lock.unlock();
            finish_read(*bank, sink);
        }
    }

    void finish_read(Bank &bank, const Sink &sink) {
        for (size_t i = 0; i < bank.marks.size(); ++i) {
            try {
                read(bank.positions[i], bank.marks[i], bank.timeout_ms);
            } catch (...) {
                bank.positions[i].uncertain = true;
                bank.marks[i] = {};
            }
        }
        try {
            sink(bank.marks);
        } catch (...) {
            // Passive timestamp delivery has no bearing on the run's outcome.
        }
        std::lock_guard<std::mutex> lock(mutex_);
        bank.phase = Phase::Idle;
    }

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
        if (reader_.joinable()) return false;
        for (const auto &slot : slots_)
            for (const Bank &bank : slot) {
                if (bank.phase != Phase::Idle) return false;
                for (const PositionState &state : bank.positions)
                    if (state.event != nullptr || state.pending) return false;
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
    std::condition_variable ready_;
    std::thread reader_;
    bool stopping_{false};
};
