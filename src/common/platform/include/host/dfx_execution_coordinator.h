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
#include <chrono>
#include <condition_variable>
#include <functional>
#include <optional>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "host/dfx_execution_publish.h"
#include "host/dfx_execution_service.h"

namespace simpler::dfx {

// One endpoint per runner. Program consumes one END at its native fence.
// Kernel recordings retain only in-flight ENDs, independent of replay count.
class ExecutionCoordinator {
public:
    using Publisher = std::function<PublishResult(DfxExecutionFeature, const DfxExecutionEndRecord &)>;
    using Copy = std::function<int(void *, const void *, size_t)>;
    using ThreadFactory = std::function<std::thread(std::function<void()>)>;

    ~ExecutionCoordinator() { stop(); }

    bool start(void *device, Copy up, Copy down, const ThreadFactory &thread_factory) {
        const std::lock_guard<std::mutex> lifecycle(lifecycle_mu_);
        if (reader_.joinable()) return true;
        shared_ = {};
        reader_service_.reset_transport();
        previous_end_ = 0;
        if (device != nullptr && up(device, &shared_, sizeof(shared_)) != 0) return false;
        device_ = device != nullptr ? device : &shared_;
        up_ = std::move(up);
        down_ = std::move(down);
        const std::lock_guard<std::mutex> lock(mu_);
        stopping_ = false;
        error_ = nullptr;
        publication_error_ = nullptr;
        requested_ = observed_ = observed_tail_ = acknowledged_ = 0;
        reader_ = thread_factory([this] {
            read_loop();
        });
        running_ = reader_.joinable();
        return running_;
    }

    void *device_pointer() const { return device_; }

    uint64_t allocate_recording_key() { return reader_service_.allocate_recording_key(); }

    bool open(uint64_t key, uint32_t features) { return register_recording(key, features, {}); }

    bool open_live(uint64_t key, uint32_t features, Publisher publish) {
        if (!publish) return false;
        return register_recording(key, features, std::move(publish));
    }

    // The caller proved that this recording cannot have submitted any work.
    void cancel(uint64_t key) {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto found = recordings_.find(key);
        if (found != recordings_.end() && !found->second.pending) {
            recordings_.erase(found);
            ready_.notify_all();
        }
    }

    // A failed device fence may leave a late producer. Retain the routing
    // entry until shutdown so its END can still be acknowledged safely.
    void abandon(uint64_t key) {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto found = recordings_.find(key);
        if (found == recordings_.end()) return;
        found->second.discard = true;
    }

    // The caller holds the last-use fence. A failed wait keeps the registration
    // and all work in progress intact so that close can retry.
    bool seal(uint64_t key, int timeout_ms, std::vector<DfxExecutionEndRecord> &ends, bool *complete = nullptr) {
        return close(key, timeout_ms, &ends, complete);
    }

    bool seal_live(uint64_t key, int timeout_ms, bool &complete) { return close(key, timeout_ms, nullptr, &complete); }

    // Observe a snapshot of the shared queue without closing any registration.
    // A later replay cannot extend the wait for an already accepted batch.
    bool flush(int timeout_ms) {
        const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
        std::unique_lock<std::mutex> lock(mu_);
        if (!running_ || recordings_.empty()) return true;
        uint64_t through = 0;
        if (!drain_queue(lock, deadline, &through)) return false;
        return ready_.wait_until(lock, deadline, [&] {
            if (stopping_) return true;
            for (const auto &item : pending_)
                if (item.features && item.end.execution_sequence <= through) return false;
            return true;
        }) && !stopping_;
    }

    const char *error() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return error_ ? error_ : publication_error_;
    }

    void stop() {
        const std::lock_guard<std::mutex> lifecycle(lifecycle_mu_);
        {
            const std::lock_guard<std::mutex> lock(mu_);
            stopping_ = true;
            running_ = false;
            ready_.notify_all();
        }
        if (reader_.joinable()) reader_.join();
        for (auto &writer : writers_)
            if (writer.joinable()) writer.join();
    }

    void forget_transport() {
        stop();
        const std::lock_guard<std::mutex> lock(mu_);
        device_ = nullptr;
        up_ = {};
        down_ = {};
        recordings_.clear();
        for (auto &item : pending_)
            item.features = 0;
    }

private:
    using Clock = std::chrono::steady_clock;
    using Admission = ExecutionService::Admission;
    static constexpr auto kPollInterval = std::chrono::microseconds(200);
    static constexpr auto kReceiptTimeout = std::chrono::seconds(30);

    struct Recording {
        Recording(uint32_t mask, Publisher callback) :
            enabled(mask),
            publish(std::move(callback)) {}
        uint32_t enabled;
        Publisher publish;
        size_t pending{0};
        bool discard{false};
        std::vector<DfxExecutionEndRecord> ends;
    };

    // Each occupied slot pins its recording and its immutable END until the
    // last enabled feature returns a terminal result. Slow storage eventually
    // withholds GM credit without blocking the other feature readers.
    struct Pending {
        DfxExecutionEndRecord end{};
        uint32_t features{0};
    };

    bool register_recording(uint64_t key, uint32_t features, Publisher &&publish) {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!running_ || stopping_ || error_ || !ExecutionService::is_recording_key(key) || features == 0 ||
            (features & ~DFX_EXECUTION_FEATURE_MASK) != 0)
            return false;
        try {
            if (publish) {
                for (size_t i = 0; i < writers_.size(); ++i) {
                    const auto feature = static_cast<DfxExecutionFeature>(i);
                    if ((features & dfx_feature_bit(feature)) && !writers_[i].joinable())
                        writers_[i] = std::thread([this, feature] {
                            publish_loop(feature);
                        });
                }
            }
            if (!recordings_.try_emplace(key, features, std::move(publish)).second) return false;
        } catch (...) {
            return false;
        }
        ready_.notify_all();
        return true;
    }

    // Only the reader performs GM copies. A blocked copy must not hold up
    // callers past their deadline. Ask for a fresh tail after the caller's
    // fence, then wait only for ACKs up to that position.
    bool drain_queue(std::unique_lock<std::mutex> &lock, Clock::time_point deadline, uint64_t *through = nullptr) {
        const auto request = ++requested_;
        ready_.notify_all();
        if (!ready_.wait_until(lock, deadline, [&] {
                return stopping_ || error_ || observed_ >= request || recordings_.empty();
            }))
            return false;
        const auto tail = observed_tail_;
        if (through) *through = error_ ? UINT64_MAX : tail;
        return ready_.wait_until(lock, deadline, [&] {
            return stopping_ || error_ || acknowledged_ >= tail || recordings_.empty();
        }) && !stopping_;
    }

    bool close(uint64_t key, int timeout_ms, std::vector<DfxExecutionEndRecord> *ends, bool *complete) {
        const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
        std::unique_lock<std::mutex> lock(mu_);
        if (!drain_queue(lock, deadline)) return false;
        for (;;) {
            if (stopping_ || (error_ && !complete)) return false;
            const auto found = recordings_.find(key);
            if (found == recordings_.end() || found->second.discard ||
                static_cast<bool>(found->second.publish) != (ends == nullptr))
                return false;
            if (!found->second.pending) {
                if (complete) *complete = error_ == nullptr;
                if (ends) *ends = std::move(found->second.ends);
                recordings_.erase(found);
                ready_.notify_all();
                return true;
            }
            if (Clock::now() >= deadline) return false;
            ready_.wait_until(lock, deadline);
        }
    }

    Admission accept(const DfxExecutionEndRecord &end) {
        const std::lock_guard<std::mutex> lock(mu_);
        if (error_ || stopping_) return Admission::Invalid;
        const auto found = recordings_.find(end.recording_key);
        if (found == recordings_.end() || end.enabled_features != found->second.enabled) return Admission::Invalid;
        auto &owner = found->second;
        if (owner.discard) return Admission::Accepted;
        if (!owner.publish) {
            if (!owner.ends.empty()) return Admission::Invalid;
            try {
                owner.ends.push_back(end);
            } catch (...) {
                return Admission::Invalid;
            }
            return Admission::Accepted;
        }
        for (auto &item : pending_) {
            if (item.features) continue;
            item.end = end;
            item.features = end.enabled_features;
            ++owner.pending;
            ready_.notify_all();
            return Admission::Accepted;
        }
        return Admission::Busy;
    }

    // A single copy of an END is pinned until every enabled feature finishes.
    // Each feature advances independently in device order. Collector I/O
    // takes neither the control-ring lock nor the registration lock.
    Pending *next_pending(uint32_t bit) {
        Pending *first = nullptr;
        for (auto &item : pending_) {
            if ((item.features & bit) && (!first || item.end.execution_sequence < first->end.execution_sequence))
                first = &item;
        }
        return first;
    }

    void publish_loop(DfxExecutionFeature feature) {
        const uint32_t bit = dfx_feature_bit(feature);
        std::unique_lock<std::mutex> lock(mu_);
        while (!stopping_) {
            auto *item = next_pending(bit);
            if (!item) {
                ready_.wait(lock);
                continue;
            }
            // Map references survive rehash. The pending count prevents
            // unregister while the callback performs I/O outside mu_.
            auto &owner = recordings_.at(item->end.recording_key);
            const auto deadline = Clock::now() + kReceiptTimeout;
            PublishResult result = PublishResult::Pending;
            while (!stopping_ && result == PublishResult::Pending) {
                lock.unlock();
                try {
                    result = owner.publish(feature, item->end);
                } catch (...) {
                    result = PublishResult::Failed;
                }
                lock.lock();
                if (result == PublishResult::Pending) {
                    if (Clock::now() >= deadline) break;
                    ready_.wait_for(lock, kPollInterval, [this] {
                        return stopping_;
                    });
                }
            }
            if (stopping_) break;
            // A missing handoff breaks the transport contract. Stop admitting
            // new ENDs so unmatched payloads cannot accumulate indefinitely.
            // A file error is local to one publication and returns credit.
            if (result == PublishResult::Pending && !error_) error_ = "DFX timed out waiting for execution buffers";
            if (result == PublishResult::Failed && !publication_error_)
                publication_error_ = "DFX execution publication failed";
            item->features &= ~bit;
            if (!item->features) --owner.pending;
            ready_.notify_all();
        }
    }

    const char *poll(std::optional<uint64_t> &tail) {
        const auto device_field = [this](const volatile void *field) {
            const auto offset = static_cast<const volatile char *>(field) - reinterpret_cast<const char *>(&shared_);
            return static_cast<char *>(device_) + offset;
        };
        return reader_service_.drain(
            shared_,
            [this, &device_field](volatile void *field, size_t bytes) {
                return down_ ? down_(const_cast<void *>(field), device_field(field), bytes) : 0;
            },
            [this, &device_field](volatile void *field, size_t bytes) {
                return up_ ? up_(device_field(field), const_cast<const void *>(field), bytes) : 0;
            },
            [this](DfxExecutionEndRecord end) {
                // Annotate only the Host copy, in device order, before independent
                // writers can reorder exports. A busy retry retains the same boundary.
                if (end.enabled_features & dfx_feature_bit(DfxExecutionFeature::ChipSwimlane))
                    dfx_feature_end(end, DfxExecutionFeature::ChipSwimlane).resource = previous_end_;
                const auto result = accept(end);
                if (result == Admission::Accepted) previous_end_ = end.end_cycle;
                return result;
            },
            tail
        );
    }

    void read_loop() {
        std::unique_lock<std::mutex> lock(mu_);
        while (!stopping_) {
            if (recordings_.empty() || error_ != nullptr) {
                ready_.wait(lock, [this] {
                    return stopping_ || (!recordings_.empty() && error_ == nullptr);
                });
                continue;
            }
            const uint64_t request = requested_;
            std::optional<uint64_t> tail;
            lock.unlock();
            const char *failure = poll(tail);
            lock.lock();
            if (failure && !error_) error_ = failure;
            const bool snapshot = tail && request != observed_;
            if (snapshot) {
                observed_ = request;
                observed_tail_ = *tail;
            }
            if (snapshot || failure || acknowledged_ != reader_service_.acknowledged()) {
                acknowledged_ = reader_service_.acknowledged();
                ready_.notify_all();
            }
            if (request == requested_) ready_.wait_for(lock, kPollInterval);
        }
    }

    DfxExecutionEndQueue shared_{};
    void *device_{nullptr};
    Copy up_;
    Copy down_;
    ExecutionService reader_service_;
    uint64_t previous_end_{0};
    std::mutex lifecycle_mu_;
    mutable std::mutex mu_;
    std::condition_variable ready_;
    std::thread reader_;
    uint64_t requested_{0};
    uint64_t observed_{0};
    uint64_t observed_tail_{0};
    uint64_t acknowledged_{0};
    std::unordered_map<uint64_t, Recording> recordings_;
    std::array<Pending, DFX_EXECUTION_END_CAPACITY> pending_{};
    std::array<std::thread, DFX_EXECUTION_FEATURE_COUNT> writers_{};
    const char *publication_error_{nullptr};
    const char *error_{nullptr};
    bool stopping_{false};
    bool running_{false};
};

}  // namespace simpler::dfx
