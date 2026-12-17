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

#include <atomic>
#include <cstdint>

struct ChipTaskSlotState;

// The later event observes the earlier RMW and notifies the successor owner.
// Resource qualification belongs to that S thread, never to the publisher.
class GraphPrestageHandoff {
public:
    enum class Registration { Rejected, Waiting, FrontierSeen };

    ChipTaskSlotState *publish_frontier() {
        const uint8_t previous = events_.fetch_or(FRONTIER, std::memory_order_acq_rel);
        return (previous & REGISTERED) != 0 ? successor_.load(std::memory_order_acquire) : nullptr;
    }

    Registration register_successor(ChipTaskSlotState *successor) {
        if (successor == nullptr) return Registration::Rejected;
        ChipTaskSlotState *expected = nullptr;
        if (!successor_.compare_exchange_strong(expected, successor, std::memory_order_acq_rel))
            return Registration::Rejected;
        const uint8_t previous = events_.fetch_or(REGISTERED, std::memory_order_acq_rel);
        return (previous & FRONTIER) != 0 ? Registration::FrontierSeen : Registration::Waiting;
    }

private:
    static constexpr uint8_t FRONTIER = 1;
    static constexpr uint8_t REGISTERED = 2;
    std::atomic<ChipTaskSlotState *> successor_{nullptr};
    std::atomic<uint8_t> events_{0};
};
