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
#include <memory>
#include <vector>

#include "assert_compat.h"
#include "calendar_image.h"
#include "calendar_plan.h"
#include "calendar_template.h"

namespace simpler::percounter {

// Counters cover the objects and allocated vector payloads of retained plans
// and samples. Allocator headers, scratch space and the upload arena are separate.
struct CalendarStorage {
    std::atomic<size_t> encoded{};
    std::atomic<size_t> training{};
    std::atomic<size_t> live{};
    std::atomic<size_t> peak{};
};

class CalendarAllocation {
public:
    CalendarAllocation() = default;
    CalendarAllocation(const CalendarAllocation &) = delete;
    CalendarAllocation &operator=(const CalendarAllocation &) = delete;

    void track(const std::shared_ptr<CalendarStorage> &storage, size_t bytes, bool training = false) {
        if (!storage) return;
        storage_ = storage;
        bytes_ = bytes;
        category_ = training ? &storage_->training : &storage_->encoded;
        category_->fetch_add(bytes, std::memory_order_relaxed);
        const auto total = storage_->live.fetch_add(bytes, std::memory_order_relaxed) + bytes;
        auto peak = storage_->peak.load(std::memory_order_relaxed);
        while (total > peak && !storage_->peak.compare_exchange_weak(peak, total, std::memory_order_relaxed)) {}
    }

    // Moving an existing allocation between categories does not change live or peak.
    void take_from(CalendarAllocation &source, size_t bytes) {
        if (!bytes) return;
        always_assert(storage_ && storage_ == source.storage_ && source.bytes_ >= bytes);
        source.bytes_ -= bytes;
        bytes_ += bytes;
        source.category_->fetch_sub(bytes, std::memory_order_relaxed);
        category_->fetch_add(bytes, std::memory_order_relaxed);
    }

    ~CalendarAllocation() {
        if (!storage_) return;
        category_->fetch_sub(bytes_, std::memory_order_relaxed);
        storage_->live.fetch_sub(bytes_, std::memory_order_relaxed);
    }

private:
    std::shared_ptr<CalendarStorage> storage_;
    std::atomic<size_t> *category_{};
    size_t bytes_{};
};

template <class T>
size_t calendar_storage_bytes(const std::vector<T> &values) {
    return values.capacity() * sizeof(T);
}

inline size_t calendar_storage_bytes(const std::vector<bool> &values) { return (values.capacity() + 7) / 8; }

template <class T>
size_t calendar_storage_bytes(const std::vector<std::vector<T>> &values) {
    size_t bytes = values.capacity() * sizeof(std::vector<T>);
    for (const auto &entry : values)
        bytes += calendar_storage_bytes(entry);
    return bytes;
}

template <class... T>
size_t calendar_arrays(const T &...values) {
    return (calendar_storage_bytes(values) + ...);
}

inline size_t calendar_storage_bytes(const simpler::hbg::CalendarContract &contract) {
    size_t bytes = calendar_storage_bytes(contract.resources);
    for (const auto &row : contract.resources)
        bytes += calendar_storage_bytes(row.predecessors);
    return bytes;
}

inline size_t calendar_storage_bytes(const CalendarSource &source) {
    size_t fixed = 0;
    if (source.ordinary) {
        const auto &b = source.ordinary->bindings;
        fixed = sizeof(*source.ordinary) + calendar_arrays(
                                               source.ordinary->auxiliary, source.ordinary->uses,
                                               source.ordinary->positions, source.ordinary->lanes,
                                               source.ordinary->boundaries, source.ordinary->order,
                                               source.ordinary->span_by_rank, b.waits, b.dispatches, b.extras,
                                               b.fused_fanins, b.barrier_only_completion, b.completion.tasks
                                           );
    }
    return fixed + calendar_arrays(
                       source.rows, source.row_tasks, source.lanes, source.lane_flags, source.tasks, source.waits,
                       source.fusions, source.graph_tasks, source.graph_waits, source.exits, source.chains,
                       source.members, source.barriers, source.links.steps, source.links.tips
                   );
}

inline size_t calendar_storage_bytes(const range_calendar_detail::CalendarWaitPlan &plan) {
    return calendar_arrays(
        plan.task_fanins, plan.row_waits, plan.summarized_fanins, plan.row_assignments, plan.row_input_owners,
        plan.fused_fanin_credits
    );
}

inline size_t calendar_storage_bytes(const CalendarPlan &plan) {
    size_t bytes = sizeof(plan) + calendar_arrays(plan.indices, plan.rows, plan.joins, plan.logical_row_by_packed) +
                   calendar_storage_bytes(plan.waits) + plan.batches.retained_bytes();
    if (!plan.prepared) return bytes;
    const auto &layout = plan.prepared->layout;
    return bytes + sizeof(*plan.prepared) + calendar_storage_bytes(layout.barrier_waits) +
           calendar_arrays(
               plan.prepared->prefix, layout.indexes, layout.rows, layout.joins, layout.binding_indexes,
               layout.plain_workers, layout.shared_urma_rows, layout.polls_task_fanins, layout.completion_observers,
               layout.exit_barriers, layout.partial, layout.collect_mask, layout.barrier_predecessors, layout.handoffs,
               layout.entry_kinds, layout.barrier_schedule, layout.barrier_inputs, layout.aligned_entry
           );
}

}  // namespace simpler::percounter
