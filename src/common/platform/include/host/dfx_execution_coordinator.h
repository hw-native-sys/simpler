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

#include <condition_variable>
#include <functional>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "host/dfx_execution_service.h"

namespace simpler::dfx {

// One endpoint per runner. The ledger owns copied ENDs before acknowledging GM;
// feature reads and publication are independent of transport backpressure.
class ExecutionCoordinator {
public:
    using Copy = std::function<int(void *, const void *, size_t)>;
    using ThreadFactory = std::function<std::thread(std::function<void()>)>;

    ~ExecutionCoordinator() { stop(); }

    bool start(void *device, Copy up, Copy down, const ThreadFactory &thread_factory) {
        const std::lock_guard<std::mutex> lifecycle(lifecycle_mu_);
        if (reader_.joinable()) return true;
        shared_ = {};
        reader_service_.reset_transport();
        if (device != nullptr && up(device, &shared_, sizeof(shared_)) != 0) return false;
        device_ = device != nullptr ? device : &shared_;
        up_ = std::move(up);
        down_ = std::move(down);
        const std::lock_guard<std::mutex> lock(mu_);
        stopping_ = false;
        error_ = nullptr;
        reader_ = thread_factory([this] {
            read_loop();
        });
        running_ = reader_.joinable();
        return running_;
    }

    void *device_pointer() const { return device_; }

    uint64_t allocate_recording_key() { return reader_service_.allocate_recording_key(); }

    bool open(uint64_t key, uint32_t features) {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!running_ || stopping_ || error_ != nullptr || !ExecutionService::is_recording_key(key) || features == 0 ||
            (features & ~DFX_EXECUTION_FEATURE_MASK) != 0)
            return false;
        if (!recordings_.try_emplace(key, features).second) return false;
        ready_.notify_all();
        return true;
    }

    // The caller proved that this recording cannot have submitted any work.
    void cancel(uint64_t key) {
        const std::lock_guard<std::mutex> lock(mu_);
        erase(key);
    }

    // A failed device fence may leave a late producer. Retain the routing
    // entry until shutdown so its END can still be acknowledged safely.
    void abandon(uint64_t key) {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto found = recordings_.find(key);
        if (found == recordings_.end()) return;
        receipts_ -= found->second.ends.size();
        found->second.ends.clear();
        found->second.discard = true;
    }

    // Call after the recording's last-use fence, which excludes future ENDs
    // for this key. A snapshot of the queue can include other recordings.
    // With `complete`, also return the trusted prefix after a permanent
    // transport error. A temporary read failure still retains ownership for retry.
    bool seal(uint64_t key, int timeout_ms, std::vector<DfxExecutionEndRecord> &ends, bool *complete = nullptr) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        do {
            const bool drained = poll();
            std::unique_lock<std::mutex> lock(mu_);
            if (stopping_ || (error_ != nullptr && complete == nullptr)) return false;
            const auto found = recordings_.find(key);
            if (found == recordings_.end() || found->second.discard) return false;
            if (drained || error_ != nullptr) {
                if (complete != nullptr) *complete = error_ == nullptr;
                receipts_ -= found->second.ends.size();
                ends = std::move(found->second.ends);
                recordings_.erase(found);
                return true;
            }
            ready_.wait_for(lock, std::chrono::microseconds(200));
        } while (std::chrono::steady_clock::now() < deadline);
        return false;
    }

    const char *error() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return error_;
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
    }

    void forget_transport() {
        stop();
        const std::lock_guard<std::mutex> lock(mu_);
        device_ = nullptr;
        up_ = {};
        down_ = {};
        recordings_.clear();
        receipts_ = 0;
    }

private:
    struct Recording {
        explicit Recording(uint32_t enabled) :
            enabled(enabled) {}
        uint32_t enabled;
        bool discard{false};
        std::vector<DfxExecutionEndRecord> ends;
    };

    // Keep the ledger bounded independently of the feature payload budgets.
    static constexpr size_t kMaxReceipts = (64 * 1024 * 1024) / sizeof(DfxExecutionEndRecord);

    void erase(uint64_t key) {
        const auto found = recordings_.find(key);
        if (found == recordings_.end()) return;
        receipts_ -= found->second.ends.size();
        recordings_.erase(found);
    }

    bool accept(const DfxExecutionEndRecord &end) {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto found = recordings_.find(end.recording_key);
        if (found == recordings_.end() || end.enabled_features != found->second.enabled) return false;
        if (found->second.discard) return true;
        if (receipts_ == kMaxReceipts) return false;
        try {
            found->second.ends.push_back(end);
        } catch (...) {
            return false;
        }
        ++receipts_;
        return true;
    }

    bool poll() {
        bool drained = false;
        bool progressed = false;
        const auto device_field = [this](const volatile void *field) {
            const auto offset = static_cast<const volatile char *>(field) - reinterpret_cast<const char *>(&shared_);
            return static_cast<char *>(device_) + offset;
        };
        const char *failure = reader_service_.drain(
            shared_,
            [this, &device_field](volatile void *field, size_t bytes) {
                return down_ ? down_(const_cast<void *>(field), device_field(field), bytes) : 0;
            },
            [this, &device_field](volatile void *field, size_t bytes) {
                return up_ ? up_(device_field(field), const_cast<const void *>(field), bytes) : 0;
            },
            [this](const DfxExecutionEndRecord &end) {
                return accept(end);
            },
            &progressed, &drained
        );
        if (progressed || failure != nullptr) {
            const std::lock_guard<std::mutex> lock(mu_);
            if (failure != nullptr && error_ == nullptr) error_ = failure;
            ready_.notify_all();
        }
        return drained;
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
            lock.unlock();
            (void)poll();
            lock.lock();
            ready_.wait_for(lock, std::chrono::microseconds(200));
        }
    }

    DfxExecutionEndQueue shared_{};
    void *device_{nullptr};
    Copy up_;
    Copy down_;
    ExecutionService reader_service_;
    std::mutex lifecycle_mu_;
    mutable std::mutex mu_;
    std::condition_variable ready_;
    std::thread reader_;
    std::unordered_map<uint64_t, Recording> recordings_;
    size_t receipts_{0};
    const char *error_{nullptr};
    bool stopping_{false};
    bool running_{false};
};

}  // namespace simpler::dfx
