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
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

#include "host/device_fault_monitor.h"
#include "native_run_execution.h"

struct OnboardRunResult;

// The execution and recovery worker share the watch until the last readback
// releases its device backing. The recovery mutex protects all mutable state.
class CalendarFaultWatch {
public:
    struct Run {
        NativeRunIdentity identity;
        void *aicpu_stream;
        void *aicore_stream;
        DeviceTaskFaultWatch notice;
        std::shared_ptr<OnboardRunResult> run_result{};
    };

    explicit CalendarFaultWatch(Run run_in) :
        run(std::move(run_in)) {}
    CalendarFaultWatch(const CalendarFaultWatch &) = delete;
    CalendarFaultWatch &operator=(const CalendarFaultWatch &) = delete;

private:
    friend class CalendarFaultRecovery;
    using Clock = std::chrono::steady_clock;

    Run run;
    std::optional<Clock::time_point> notice_until;
    std::optional<Clock::time_point> readback_until;
    bool in_flight{false};
    bool settled{false};

    const std::optional<Clock::time_point> &deadline() const { return readback_until ? readback_until : notice_until; }
};

// One observer for the Program's owned stream pairs. Only a matching readback
// pins the execution's device backing. Ordinary polling never waits for it.
class CalendarFaultRecovery {
    using Clock = std::chrono::steady_clock;

public:
    using Run = CalendarFaultWatch::Run;
    using Watch = std::shared_ptr<CalendarFaultWatch>;
    enum class Outcome { Retry, Retired, Aborted };
    using Recover = std::function<Outcome(const Run &, int)>;
    using Now = std::function<Clock::time_point()>;

    explicit CalendarFaultRecovery(Now now = Clock::now) :
        now_(std::move(now)) {}

    ~CalendarFaultRecovery() { stop(); }

    [[nodiscard]] Watch arm(Run run, DeviceFaultMonitor &monitor, Recover recover) {
        auto watch = std::make_shared<CalendarFaultWatch>(std::move(run));
        std::lock_guard<std::mutex> lock(mu_);
        if (stopping_) return {};
        watches_.push_back(watch);
        try {
            if (!worker_.joinable()) {
                worker_ = std::thread([this, &monitor, recover = std::move(recover)] {
                    service(monitor, recover);
                });
            }
        } catch (...) {
            watches_.pop_back();
            throw;
        }
        changed_.notify_all();
        return watch;
    }

    bool retire(Watch watch, bool blocking) {
        if (!watch) return true;
        std::unique_lock<std::mutex> lock(mu_);
        if (blocking)
            changed_.wait(lock, [&] {
                return !watch->in_flight;
            });
        if (watch->in_flight) return false;
        watch->settled = true;
        watches_.remove(watch);
        changed_.notify_all();
        return true;
    }

    bool pending(const Watch &watch, bool sdk_error = false) {
        if (!watch) return false;
        std::lock_guard<std::mutex> lock(mu_);
        if (watch->settled) return false;
        if (sdk_error && !watch->deadline()) {
            // An SDK observer can see the exception before the callback.
            watch->notice_until = now_() + kNoticeWait;
            changed_.notify_all();
        }
        return watch->deadline().has_value();
    }

    void wait(Watch watch) {
        if (!watch) return;
        std::unique_lock<std::mutex> lock(mu_);
        changed_.wait(lock, [&] {
            return watch->settled;
        });
    }

    // SDK observation covers all live watches on the observed pair, even
    // across slot reuse. Other pairs keep their independent notice budgets.
    void wait_after_stream_error(void *aicpu_stream, void *aicore_stream, bool aicpu_exception) {
        std::unique_lock<std::mutex> lock(mu_);
        const auto affected = [&](const Watch &watch) {
            return !watch->settled && watch->run.aicpu_stream == aicpu_stream &&
                   watch->run.aicore_stream == aicore_stream;
        };
        if (aicpu_exception) {
            const auto deadline = now_() + kNoticeWait;
            for (const auto &watch : watches_) {
                if (affected(watch) && !watch->deadline()) watch->notice_until = deadline;
            }
            changed_.notify_all();
        }
        changed_.wait(lock, [&] {
            return std::none_of(watches_.begin(), watches_.end(), [&](const Watch &watch) {
                return affected(watch) && watch->deadline().has_value();
            });
        });
    }

    // Shutdown precedes monitor release, event destruction, and device reset.
    void stop() {
        std::unique_lock<std::mutex> lock(mu_);
        if (stopping_) {
            changed_.wait(lock, [&] {
                return !stopping_;
            });
            return;
        }
        if (!worker_.joinable()) return;
        stopping_ = true;
        changed_.notify_all();
        lock.unlock();
        worker_.join();
        lock.lock();
        for (const auto &watch : watches_)
            watch->settled = true;
        watches_.clear();
        stopping_ = aborted_ = false;
        changed_.notify_all();
    }

private:
    static constexpr auto kPoll = std::chrono::milliseconds(2);
    static constexpr auto kNoticeWait = std::chrono::milliseconds(250);
    static constexpr auto kReadbackRetry = std::chrono::milliseconds(250);

    void service(DeviceFaultMonitor &monitor, const Recover &recover) {
        std::unique_lock<std::mutex> lock(mu_);
        auto ready = [&] {
            return stopping_ || std::any_of(watches_.begin(), watches_.end(), [](const Watch &watch) {
                       return !watch->settled;
                   });
        };
        while (true) {
            changed_.wait(lock, ready);
            if (stopping_) return;
            for (const auto &watch : watches_) {
                auto &entry = *watch;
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
    // Appending or retiring another watch preserves the worker's current
    // iterator. The in-flight pin prevents removal of that watch itself.
    std::list<Watch> watches_;
    bool stopping_{false};
    bool aborted_{false};
    std::thread worker_;
};
