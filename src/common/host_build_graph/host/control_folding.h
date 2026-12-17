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

    // Track only control producers with O(1) deduped consumer count + consumer ID XOR.
    // A per-call epoch stamp deduplicates repeated edges in any fanin row so duplicate
    // edges never corrupt consumer_count or cancel out consumer_xor. When consumer_count
    // equals 1, consumer_xor holds that sole active consumer ID in O(1) time.
    std::vector<uint32_t> ctrl_slot(count, UINT32_MAX);
    uint32_t ctrl_count = 0;
    for (size_t ref = 0; ref < count; ++ref) {
        if (controls[ref]) ctrl_slot[ref] = ctrl_count++;
    }
    std::vector<uint32_t> consumer_count(ctrl_count, 0);
    std::vector<uint32_t> consumer_xor(ctrl_count, 0);
    std::vector<uint32_t> seen_mark(ctrl_count, 0);
    uint32_t mark_epoch = 0;

    const auto next_mark_epoch = [&]() -> uint32_t {
        if (++mark_epoch == 0) {
            std::fill(seen_mark.begin(), seen_mark.end(), 0U);
            mark_epoch = 1;
        }
        return mark_epoch;
    };
    const auto add_row_consumers = [&](uint32_t consumer_id, const std::vector<TaskRef> &row) {
        if (row.empty()) return;
        const uint32_t epoch = next_mark_epoch();
        for (const TaskRef producer : row) {
            const uint32_t cs = ctrl_slot[static_cast<size_t>(producer)];
            if (cs == UINT32_MAX || seen_mark[cs] == epoch) continue;
            seen_mark[cs] = epoch;
            ++consumer_count[cs];
            consumer_xor[cs] ^= consumer_id;
        }
    };
    const auto remove_row_consumers = [&](uint32_t consumer_id, const std::vector<TaskRef> &row) {
        if (row.empty()) return;
        const uint32_t epoch = next_mark_epoch();
        for (const TaskRef producer : row) {
            const uint32_t cs = ctrl_slot[static_cast<size_t>(producer)];
            if (cs == UINT32_MAX || seen_mark[cs] == epoch) continue;
            seen_mark[cs] = epoch;
            --consumer_count[cs];
            consumer_xor[cs] ^= consumer_id;
        }
    };

    for (size_t ref = 0; ref < count; ++ref) {
        if (!active[ref] || fanin[ref].empty()) continue;
        add_row_consumers(static_cast<uint32_t>(ref), fanin[ref]);
    }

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
        if (!active[ref] || ref_cs == UINT32_MAX || consumer_count[ref_cs] > 1) continue;
        const uint32_t consumer = consumer_count[ref_cs] == 0 ? UINT32_MAX : consumer_xor[ref_cs];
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
        remove_row_consumers(ref, fanin[ref]);
        if (consumer != UINT32_MAX) {
            affected.insert(affected.end(), fanin[consumer].begin(), fanin[consumer].end());
            remove_row_consumers(consumer, fanin[consumer]);
            fanin[consumer] = std::move(merged);
            add_row_consumers(consumer, fanin[consumer]);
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
