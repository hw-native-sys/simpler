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
#include <cstddef>
#include <memory>
#include <vector>

#include "calendar_plan.h"
#include "calendar_phases.h"
#include "calendar_template.h"

namespace simpler::percounter {

// One pool for controlled Calendar payloads across all callables in a worker.
// A detached callback or a bind pinned across eviction keeps its charge.
struct CalendarBudget {
    static constexpr size_t HOST_LIMIT = 256u << 20;
    explicit CalendarBudget(size_t bytes = HOST_LIMIT) :
        limit(bytes) {}

    const size_t limit;
    std::atomic<size_t> used{0};
    std::atomic<size_t> peak{0};

    static std::shared_ptr<CalendarBudget> worker() {
        static const auto pool = std::make_shared<CalendarBudget>();
        return pool;
    }
    struct Charge {
        std::shared_ptr<CalendarBudget> pool;
        size_t bytes{0};
        ~Charge() {
            if (bytes) pool->used.fetch_sub(bytes, std::memory_order_relaxed);
        }
    };
    using Lease = std::shared_ptr<Charge>;

    static Lease acquire(const std::shared_ptr<CalendarBudget> &pool, size_t bytes) {
        auto used = pool->used.load(std::memory_order_relaxed);
        auto lease = std::make_shared<Charge>();
        do {
            if (bytes > pool->limit - used) return {};
        } while (!pool->used.compare_exchange_weak(used, used + bytes, std::memory_order_relaxed));
        lease->pool = pool;
        lease->bytes = bytes;
        auto peak = pool->peak.load(std::memory_order_relaxed);
        while (peak < used + bytes &&
               !pool->peak.compare_exchange_weak(peak, used + bytes, std::memory_order_relaxed)) {}
        return lease;
    }

    template <class T>
    static std::shared_ptr<const T> pin(std::shared_ptr<const T> object, Lease lease) {
        using Owner = std::pair<Lease, std::shared_ptr<const T>>;
        auto owner = std::make_shared<Owner>(std::move(lease), std::move(object));
        return std::shared_ptr<const T>(owner, owner->second.get());
    }
};

namespace calendar_memory {
template <class T>
inline size_t storage(const std::vector<T> &v) {
    return v.capacity() * sizeof(T);
}

inline size_t storage(const std::vector<bool> &v) { return (v.capacity() + 7) / 8; }

inline size_t nested(const std::vector<std::vector<int32_t>> &v) {
    size_t bytes = storage(v);
    for (const auto &row : v)
        bytes += storage(row);
    return bytes;
}

inline size_t storage(const range_calendar_detail::CalendarWaitPlan &w) {
    return nested(w.task_fanins) + storage(w.row_waits) + storage(w.summarized_fanins) + storage(w.row_assignments) +
           storage(w.row_input_owners) + storage(w.fused_fanin_credits);
}

inline size_t storage(const range_calendar_detail::RangeCalendarTemplate &t) {
    return storage(t.indexes) + storage(t.rows) + storage(t.joins) + storage(t.binding_indexes) +
           storage(t.plain_workers) + storage(t.polls_task_fanins) + storage(t.completion_observers) +
           storage(t.exit_barriers) + storage(t.partial) + storage(t.collect_mask) + storage(t.barrier_predecessors) +
           storage(t.handoffs) + storage(t.entry_kinds) + storage(t.barrier_schedule) + nested(t.barrier_inputs) +
           storage(t.aligned_entry) + storage(t.barrier_waits);
}

inline size_t storage(const CalendarPlan &p) {
    size_t bytes = sizeof(p) + storage(p.indices) + storage(p.rows) + storage(p.joins) +
                   storage(p.logical_row_by_packed) + storage(p.waits) + p.batches.retained_bytes();
    if (p.prepared) bytes += sizeof(*p.prepared) + storage(p.prepared->layout) + storage(p.prepared->prefix);
    return bytes;
}

inline size_t storage(const CalendarPhase &p) {
    size_t bytes = storage(p.task_ids) + storage(p.tasks) + nested(p.fanins) + storage(p.contract.resources) +
                   storage(p.contract.communication);
    for (const auto &r : p.contract.resources)
        bytes += storage(r.predecessors);
    for (const auto &c : p.contract.communication)
        bytes += storage(c.ports);
    return bytes;
}
}  // namespace calendar_memory
}  // namespace simpler::percounter
