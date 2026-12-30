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
#include "common/hardware_spec.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace wse {
// A key names one destination Core counter for the lifetime of a Device Run.
class NotificationState {
public:
    // Called before launch. The graph owns IDs [0, reserved) in this same Core bank.
    void configure_core(uint32_t core, uint32_t capacity, uint32_t reserved) {
        if (core >= MAX_CORE_COUNT || capacity > MAX_NOTIFY_COUNTERS_PER_CORE || reserved > capacity)
            throw std::out_of_range("invalid WSE SA Core counter capacity");
        // Most Runs use the hardware maximum and have no graph counters on this Core.
        if (!reserved && capacity == MAX_NOTIFY_COUNTERS_PER_CORE && !cores_.count(core)) return;
        auto &home = cores_[core];
        if (!home.arrivals.empty()) throw std::logic_error("WSE SA Core is already in use");
        home.first = reserved;
        home.capacity = capacity;
    }

    void init(uint32_t core, uintptr_t address, uint32_t initial = 0) {
        if (core >= MAX_CORE_COUNT) throw std::out_of_range("invalid WSE SA Core");
        if (address < 4096 || address % 8) throw std::invalid_argument("invalid WSE SA counter address");
        std::lock_guard lock(mutex_);
        if (auto it = bindings_.find(address); it != bindings_.end()) {
            require_local(core, it->second);
            for (const auto &entry : events_)
                if (entry.second.address == address) throw std::logic_error("WSE SA counter still has subscribers");
            auto &value = cores_.at(core).value(it->second.id);
            if (value.pending) throw std::logic_error("WSE SA counter still has pending DMA");
            value.bytes = initial;
            return;
        }
        auto &home = cores_[core];
        const auto id = home.first + static_cast<uint32_t>(home.arrivals.size());
        if (id >= home.capacity) throw std::length_error("WSE SA counter IDs exhausted");
        home.arrivals.push_back({initial, 0});
        bindings_.emplace(address, WseCounterRef{core, id});
    }

    void publish(uintptr_t address, uint32_t bytes) {
        // Unlock after the increment releases prior synchronous TSTOREs to every successful wait.
        std::lock_guard lock(mutex_);
        const auto ref = counter(address);
        auto &home = cores_.at(ref.core);
        auto &value = home.value(ref.id);
        value.check(bytes);
        value.bytes += bytes;
        home.changed.notify_all();
    }

    void subscribe(uint64_t owner, uint32_t core, uintptr_t address, uint32_t expected, uint32_t event) {
        const auto slot = key(core, event);
        std::lock_guard lock(mutex_);
        require_local(core, counter(address));
        for (auto it = events_.lower_bound({core, 0}); it != events_.end() && it->first.first == core; ++it)
            if (it->second.address == address) throw std::logic_error("WSE Core already subscribed to this SA counter");
        if (!events_.emplace(slot, Subscription{owner, address, expected}).second)
            throw std::logic_error("WSE SA event is occupied");
        if (events_.size() == 1) has_events_.store(true, std::memory_order_release);
    }

    void wait(uint64_t owner, uint32_t core, uint32_t event, std::chrono::milliseconds timeout) {
        const auto slot = key(core, event);
        std::unique_lock lock(mutex_);
        auto it = events_.find(slot);
        if (it == events_.end() || it->second.owner != owner || it->second.waiting)
            throw std::logic_error("WSE SA event has no available subscription");
        auto &sub = it->second;
        sub.waiting = true;
        const auto ref = counter(sub.address);
        auto &home = cores_.at(ref.core);
        // Other keys may grow this Core's vector while the mutex is released. The ID stays stable.
        if (!home.changed.wait_for(lock, timeout, [&] {
                return aborted_ || home.value(ref.id).bytes >= sub.target;
            }))
            throw std::runtime_error("WSE SA wait timed out");
        if (aborted_) throw std::runtime_error("WSE SA wait cancelled");
        events_.erase(it);
        if (events_.empty()) has_events_.store(false, std::memory_order_release);
    }

    bool has_pending_events(uint64_t owner, uint32_t core) const {
        // Every compute Task retires through here, including Runs that never use SA.
        if (!has_events_.load(std::memory_order_acquire)) return false;
        std::lock_guard lock(mutex_);
        for (auto it = events_.lower_bound({core, 0}); it != events_.end() && it->first.first == core; ++it)
            if (it->second.owner == owner) return true;
        return false;
    }

    void abort() {
        std::lock_guard lock(mutex_);
        aborted_ = true;
        for (auto &[_, home] : cores_)
            home.changed.notify_all();
    }

private:
    friend class DmaEngine;

    // Reserve only after every fallible DMA submission check. A store cannot
    // consume the remaining range of a DMA in flight or reset its counter.
    void reserve_dma(uint32_t destination, uintptr_t address, uint32_t bytes) {
        std::lock_guard lock(mutex_);
        const auto ref = counter(address);
        require_local(destination, ref);
        auto &value = cores_.at(destination).value(ref.id);
        value.check(bytes);
        value.pending += bytes;
    }

    void arrive_dma(uintptr_t address, uint32_t bytes) {
        std::lock_guard lock(mutex_);
        const auto ref = counter(address);
        auto &home = cores_.at(ref.core);
        auto &value = home.value(ref.id);
        value.pending -= bytes;
        value.bytes += bytes;
        home.changed.notify_all();
    }

    using EventKey = std::pair<uint32_t, uint32_t>;  // Physical Core and local event.
    struct Subscription {
        uint64_t owner;
        uintptr_t address;
        uint32_t target;
        bool waiting = false;
    };
    struct Counter {
        uint32_t bytes, pending;
        void check(uint32_t increment) const {
            if (increment > UINT32_MAX - bytes - pending) throw std::overflow_error("WSE SA arrival count overflow");
        }
    };
    struct CoreCounters {
        std::condition_variable changed;
        uint32_t first = 0, capacity = MAX_NOTIFY_COUNTERS_PER_CORE;
        std::vector<Counter> arrivals;
        Counter &value(uint32_t id) { return arrivals[id - first]; }
    };

    static void require_local(uint32_t core, WseCounterRef ref) {
        if (ref.core != core) throw std::logic_error("WSE SA requires a counter on the calling Core");
    }

    static EventKey key(uint32_t core, uint32_t event) {
        if (event >= 7) throw std::out_of_range("WSE SA event must be in [0, 6]");
        return {core, event};
    }

    WseCounterRef counter(uintptr_t address) const {
        auto it = bindings_.find(address);
        if (it == bindings_.end()) throw std::logic_error("WSE SA counter is not initialized");
        return it->second;
    }

    mutable std::mutex mutex_;
    std::map<uintptr_t, WseCounterRef> bindings_;
    std::map<uint32_t, CoreCounters> cores_;
    std::map<EventKey, Subscription> events_;
    std::atomic<bool> has_events_{false};
    bool aborted_ = false;
};
}  // namespace wse
