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

#include <chrono>
#include <future>

#include "host/core_swimlane_retained_runs.h"

class CoreSwimlaneReaderTestPeer {
    using State = CoreSwimlaneCollector::DrainState;

    static bool wait_for_state(CoreSwimlaneCollector &collector, State state) {
        std::unique_lock<std::mutex> lock(collector.drain_mutex_);
        return collector.drain_changed_.wait_for(lock, std::chrono::seconds(5), [&] {
            return collector.drain_state_.load() == state;
        });
    }

public:
    // The reader is idle while the fixture supplies the staging stream.
    static auto &staging_file(CoreSwimlaneCollector &collector) { return collector.live_.at(0).file; }

    // Hold the reader in a timed wait long enough to distinguish a pause
    // notification from a normal poll timeout. Announce entry under the lock.
    static bool wait_for_pause(CoreSwimlaneRetainedRuns &owner, size_t index, std::promise<void> &waiting) {
        auto &reader = *owner.slots_[index].collector;
        std::unique_lock<std::mutex> lock(reader.drain_mutex_);
        waiting.set_value();
        while (reader.drain_state_.load() == State::Active) {
            if (reader.drain_changed_.wait_for(lock, std::chrono::seconds(5)) == std::cv_status::timeout) return false;
        }
        return reader.drain_state_.load() == State::Pausing;
    }

    // Slots stay allocated through fault stop, until the test confirms reset.
    static bool readers_idle(CoreSwimlaneRetainedRuns &owner) {
        for (auto &slot : owner.slots_) {
            if (slot.collector && !wait_for_state(*slot.collector, State::Idle)) return false;
        }
        return true;
    }

    static bool stopping_reader(CoreSwimlaneRetainedRuns &owner) {
        return wait_for_state(*owner.slots_.front().collector, State::Stopping);
    }

    static bool stopping_writer(CoreSwimlaneRetainedRuns &owner) {
        std::unique_lock<std::mutex> lock(owner.mutex_);
        return owner.changed_.wait_for(lock, std::chrono::seconds(5), [&] {
            return owner.stopping_;
        });
    }
};
