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
#include <stdexcept>
#include "launch.h"

namespace wse {
// WSEsim backs just the issued IDs with consecutive words at the end of
// each run-local Core pool. The Host graph carries logical IDs only.
class SimCounterBindings {
public:
    static constexpr uint64_t bytes(uint32_t count) { return uint64_t{count} * sizeof(uint32_t); }

    SimCounterBindings(const WsePoolPlan *pools, uint64_t count, uint32_t cores) {
        if (cores > MAX_CORE_COUNT || count > cores) throw std::invalid_argument("invalid WSE counter pool count");
        for (uint64_t i = 0; i < count; ++i) {
            const auto &p = pools[i];
            if (p.core >= cores || pools_[p.core] || p.counter_capacity > MAX_NOTIFY_COUNTERS_PER_CORE ||
                p.counter_count > p.counter_capacity || bytes(p.counter_count) > p.bytes || !p.base ||
                p.bytes > UINT64_MAX - p.base || (p.base + p.bytes) % alignof(uint32_t))
                throw std::invalid_argument("invalid WSE Core counter pool");
            pools_[p.core] = &p;
        }
    }

    uint64_t address(WseCounterRef counter) const {
        const auto *pool = counter.core < pools_.size() ? pools_[counter.core] : nullptr;
        if (!pool || counter.id >= pool->counter_count) throw std::invalid_argument("unbound WSE Core counter ID");
        return pool->base + pool->bytes - bytes(pool->counter_count - counter.id);
    }

    WseCommPlan bind(WseCommPlan plan) const {
        if (plan.transfer.notify_address)
            throw std::invalid_argument("WSE graph contains a physical notification address");
        if (plan.kind == WseCommKind::WRITE_WITH_NOTIFY) plan.transfer.notify_address = address(plan.counter());
        else if (plan.counter_id != UINT32_MAX) throw std::invalid_argument("local WSE transfer has a counter ID");
        return plan;
    }

private:
    std::array<const WsePoolPlan *, MAX_CORE_COUNT> pools_{};
};
}  // namespace wse
