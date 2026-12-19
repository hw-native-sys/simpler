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

#include "host/l0_retained_runs.h"

class L0ReaderTestPeer {
    using State = L0CaptureCollector::DrainState;

    static bool wait_for_state(L0CaptureCollector &collector, State state) {
        std::unique_lock<std::mutex> lock(collector.drain_mutex_);
        return collector.drain_changed_.wait_for(lock, std::chrono::seconds(5), [&] {
            return collector.drain_state_.load() == state;
        });
    }

public:
    // The reader is idle while the fixture supplies the staging stream.
    static auto &staging_file(L0CaptureCollector &collector) { return collector.live_.at(0).file; }

    // Slots stay allocated through fault stop, until the test confirms reset.
    static bool readers_idle(L0RetainedRuns &owner) {
        for (auto &slot : owner.slots_) {
            if (slot.collector && !wait_for_state(*slot.collector, State::Idle)) return false;
        }
        return true;
    }

    static bool stopping_reader(L0RetainedRuns &owner) {
        return wait_for_state(*owner.slots_.front().collector, State::Stopping);
    }

    static bool stopping_writer(L0RetainedRuns &owner) {
        std::unique_lock<std::mutex> lock(owner.mutex_);
        return owner.changed_.wait_for(lock, std::chrono::seconds(5), [&] {
            return owner.stopping_;
        });
    }
};
