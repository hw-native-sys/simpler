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

#include "common/lane_mask.h"

// One writer per scheduler. Peers may skip a PENDING pass based on this
// sample, but never use it to claim cores or decide a timeout. The bits
// publish no other data, so a stale relaxed load is sufficient.
class alignas(64) IdleCoreHint {
public:
    template <typename Tracker>
    void publish(const Tracker &tracker) {
        const auto idle = [&](ResourceShape shape) {
            return tracker.get_idle_core_offset_states(shape).has_value() ? bit(shape) : 0U;
        };
        const uint32_t next = idle(ResourceShape::AIC) | idle(ResourceShape::AIV) | idle(ResourceShape::MIX);
        if (mask_.load(std::memory_order_relaxed) != next) {
            mask_.store(next, std::memory_order_relaxed);
        }
    }

    bool has_idle(ResourceShape shape) const { return (mask_.load(std::memory_order_relaxed) & bit(shape)) != 0; }

    void clear() { mask_.store(0, std::memory_order_relaxed); }

private:
    static constexpr uint32_t bit(ResourceShape shape) { return 1U << static_cast<uint32_t>(shape); }

    std::atomic<uint32_t> mask_{0};
};
