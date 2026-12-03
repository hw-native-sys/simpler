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
#include <chrono>
#include <condition_variable>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

#include "host/device_fault_monitor.h"
#include "native_run_execution.h"

// One observer for the Program's owned stream pair. Entries are pinned only
// while the observer uses their device backing. The lane can retire a run
// without waiting unless that pin is held, and ordinary polling never waits
// for the observer's device operations.
class CalendarFaultRecovery {
    using Clock = std::chrono::steady_clock;

public:
    struct Run {
        NativeRunIdentity identity;
        void *aicore_stream;
        DeviceTaskFaultWatch notice;
    };
    enum class Outcome { Retry, Retired, Aborted };
    using Recover = std::function<Outcome(const Run &, int)>;
    using Now = std::function<Clock::time_point()>;

    explicit CalendarFaultRecovery(Now now = Clock::now) :
        now_(std::move(now)) {}

    ~CalendarFaultRecovery() { stop(); }

    void arm(Run run, DeviceFaultMonitor &monitor, Recover recover) {
        std::lock_guard<std::mutex> lock(mu_);
        const auto epoch = run.identity.run_epoch;
        entries_.emplace(epoch, Entry{std::move(run)});
        try {
            if (!worker_.joinable()) {
                worker_ = std::thread([this, &monitor, recover = std::move(recover)] {
                    service(monitor, recover);
                });
            }
        } catch (...) {
            entries_.erase(epoch);
            throw;
        }
        changed_.notify_all();
    }

    bool retire(uint64_t epoch, bool blocking) {
        std::unique_lock<std::mutex> lock(mu_);
        const auto it = entries_.find(epoch);
        if (it == entries_.end()) return true;
        const auto available = [&] {
            return !it->second.in_flight;
        };
        if (blocking) changed_.wait(lock, available);
        if (!available()) return false;
        entries_.erase(epoch);
        return true;
    }

    bool pending(uint64_t epoch, bool sdk_error = false) {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = entries_.find(epoch);
        if (it == entries_.end() || it->second.settled) return false;
        auto &entry = it->second;
        if (sdk_error && !entry.deadline()) {
            // An SDK observer can see the exception before the callback.
            entry.notice_until = now_() + kNoticeWait;
            changed_.notify_all();
        }
        return entry.deadline().has_value();
    }

    void wait(uint64_t epoch) {
        std::unique_lock<std::mutex> lock(mu_);
        changed_.wait(lock, [&] {
            const auto it = entries_.find(epoch);
            return it == entries_.end() || it->second.settled;
        });
    }

    // An explicit stream observer covers the whole pair. Give any affected
    // successor time to handle its own exception before the observer falls
    // back to a device-wide drain. The observer keeps the stream's SDK rc.
    void wait_after_stream_error(bool aicpu_exception) {
        std::unique_lock<std::mutex> lock(mu_);
        if (aicpu_exception) {
            const auto deadline = now_() + kNoticeWait;
            for (auto &[epoch, entry] : entries_) {
                (void)epoch;
                if (!entry.deadline() && !entry.settled) entry.notice_until = deadline;
            }
            changed_.notify_all();
        }
        changed_.wait(lock, [&] {
            return std::none_of(entries_.begin(), entries_.end(), [](const auto &item) {
                const auto &entry = item.second;
                return entry.deadline().has_value() && !entry.settled;
            });
        });
    }

    // Shutdown precedes monitor release, event destruction, and device reset.
    void stop() {
        if (!worker_.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(mu_);
            stopping_ = true;
            changed_.notify_all();
        }
        worker_.join();
        std::lock_guard<std::mutex> lock(mu_);
        entries_.clear();
        stopping_ = aborted_ = false;
        changed_.notify_all();
    }

private:
    static constexpr auto kPoll = std::chrono::milliseconds(2);
    static constexpr auto kNoticeWait = std::chrono::milliseconds(250);
    static constexpr auto kReadbackRetry = std::chrono::milliseconds(250);

    struct Entry {
        Run run;
        std::optional<Clock::time_point> notice_until{};
        std::optional<Clock::time_point> readback_until{};
        bool in_flight{false};
        bool settled{false};

        const std::optional<Clock::time_point> &deadline() const {
            return readback_until ? readback_until : notice_until;
        }
    };

    void service(DeviceFaultMonitor &monitor, const Recover &recover) {
        std::unique_lock<std::mutex> lock(mu_);
        auto ready = [&] {
            return stopping_ || std::any_of(entries_.begin(), entries_.end(), [](const auto &entry) {
                       return !entry.second.settled;
                   });
        };
        while (true) {
            changed_.wait(lock, ready);
            if (stopping_) return;
            for (auto &[epoch, entry] : entries_) {
                (void)epoch;
                if (entry.settled) continue;
                const int failure = entry.run.notice.poll(monitor);
                const auto now = now_();
                if (failure != 0 && !entry.readback_until) {
                    // A readable match gets a fresh budget even if the observer
                    // resumed after the notification wait expired.
                    entry.notice_until.reset();
                    entry.readback_until = now + kReadbackRetry;
                }
                const auto &deadline = entry.deadline();
                if (aborted_ || (deadline && now >= *deadline)) {
                    entry.settled = true;
                    changed_.notify_all();
                    continue;
                }
                if (failure == 0) continue;
                entry.in_flight = true;
                lock.unlock();
                const Outcome outcome = recover(entry.run, failure);
                lock.lock();
                // The current entry cannot be erased during recover(). Other
                // entries may be inserted or removed while the lock is dropped.
                entry.in_flight = false;
                entry.settled = outcome != Outcome::Retry;
                aborted_ = outcome == Outcome::Aborted;
                changed_.notify_all();
                if (stopping_) return;
            }
            if (ready()) changed_.wait_for(lock, kPoll);
        }
    }

    const Now now_;
    std::mutex mu_;
    std::condition_variable changed_;
    std::map<uint64_t, Entry> entries_;
    bool stopping_{false};
    bool aborted_{false};
    std::thread worker_;
};
