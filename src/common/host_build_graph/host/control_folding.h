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
#include <cstddef>
#include <cstdint>
#include <deque>
#include <utility>
#include <vector>

// Rows contain validated topological task IDs. Active control rows have no
// side effects and can be folded into a single live consumer. Folding a
// terminal control leaves its remaining live predecessors to reach completion.
template <typename TaskRef>
inline std::vector<int64_t> scheduler_fold_control_fanin(
    std::vector<std::vector<TaskRef>> &fanin, std::vector<bool> active, const std::vector<bool> &controls,
    size_t max_fanin
) {
    const size_t count = fanin.size();
    std::vector<uint8_t> queued(count, 0);
    std::deque<uint32_t> pending;
    for (size_t ref = 0; ref < count; ++ref) {
        if (!active[ref] || !controls[ref]) continue;
        queued[ref] = 1;
        pending.push_back(static_cast<uint32_t>(ref));
    }
    if (pending.empty()) return {};

    // Only control tasks ever enter `pending` and query their consumer list, so
    // tracking consumers exclusively for `controls[producer]` avoids building
    // per-edge trees over every compute task. Initial insertion visits `ref` in
    // strictly ascending order, so each consumer list starts sorted with O(1) append.
    std::vector<uint32_t> ctrl_slot(count, UINT32_MAX);
    uint32_t ctrl_count = 0;
    for (size_t ref = 0; ref < count; ++ref) {
        if (controls[ref]) ctrl_slot[ref] = ctrl_count++;
    }
    std::vector<std::vector<uint32_t>> consumers(ctrl_count);
    for (size_t ref = 0; ref < count; ++ref) {
        if (!active[ref] || fanin[ref].empty()) continue;
        const auto consumer_id = static_cast<uint32_t>(ref);
        for (const TaskRef producer : fanin[ref]) {
            const uint32_t cs = ctrl_slot[static_cast<size_t>(producer)];
            if (cs == UINT32_MAX) continue;
            auto &list = consumers[cs];
            if (list.empty() || list.back() != consumer_id) list.push_back(consumer_id);
        }
    }

    const auto erase_consumer = [&](TaskRef producer, uint32_t consumer_id) {
        const uint32_t cs = ctrl_slot[static_cast<size_t>(producer)];
        if (cs == UINT32_MAX) return;
        auto &list = consumers[cs];
        const auto it = std::lower_bound(list.begin(), list.end(), consumer_id);
        if (it != list.end() && *it == consumer_id) list.erase(it);
    };
    const auto insert_consumer = [&](TaskRef producer, uint32_t consumer_id) {
        const uint32_t cs = ctrl_slot[static_cast<size_t>(producer)];
        if (cs == UINT32_MAX) return;
        auto &list = consumers[cs];
        const auto it = std::lower_bound(list.begin(), list.end(), consumer_id);
        if (it == list.end() || *it != consumer_id) list.insert(it, consumer_id);
    };

    std::vector<int64_t> folded;
    const auto enqueue = [&](uint32_t ref) {
        if (active[ref] && controls[ref] && !queued[ref]) {
            queued[ref] = 1;
            pending.push_back(ref);
        }
    };
    while (!pending.empty()) {
        const uint32_t ref = pending.front();
        pending.pop_front();
        queued[ref] = 0;
        const uint32_t ref_cs = ctrl_slot[ref];
        if (!active[ref] || ref_cs == UINT32_MAX || consumers[ref_cs].size() > 1) continue;
        const uint32_t consumer = consumers[ref_cs].empty() ? UINT32_MAX : consumers[ref_cs].front();
        std::vector<TaskRef> merged;
        if (consumer != UINT32_MAX) {
            merged.reserve(fanin[consumer].size() + fanin[ref].size());
            for (const TaskRef producer : fanin[consumer])
                if (producer != static_cast<TaskRef>(ref)) merged.push_back(producer);
            merged.insert(merged.end(), fanin[ref].begin(), fanin[ref].end());
            std::sort(merged.begin(), merged.end());
            merged.erase(std::unique(merged.begin(), merged.end()), merged.end());
            if (merged.size() > max_fanin) continue;
        }
        std::vector<TaskRef> affected = fanin[ref];
        for (const TaskRef producer : fanin[ref])
            erase_consumer(producer, ref);
        if (consumer != UINT32_MAX) {
            affected.insert(affected.end(), fanin[consumer].begin(), fanin[consumer].end());
            for (const TaskRef producer : fanin[consumer])
                erase_consumer(producer, consumer);
            fanin[consumer] = std::move(merged);
            for (const TaskRef producer : fanin[consumer])
                insert_consumer(producer, consumer);
            enqueue(consumer);
        }
        active[ref] = false;
        fanin[ref].clear();
        folded.push_back(ref);
        for (const TaskRef producer : affected)
            enqueue(static_cast<uint32_t>(producer));
    }
    return folded;
}
