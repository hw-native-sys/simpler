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
        uint32_t next = 0;
        const bool has_aic = tracker.get_idle_core_offset_states(ResourceShape::AIC).has_value();
        const bool has_aiv = tracker.get_idle_core_offset_states(ResourceShape::AIV).has_value();
        if (has_aic) next |= bit(ResourceShape::AIC);
        if (has_aiv) next |= bit(ResourceShape::AIV);
        if (has_aic && has_aiv && tracker.get_idle_core_offset_states(ResourceShape::MIX).has_value()) {
            next |= bit(ResourceShape::MIX);
        }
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
