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
#include <cstdint>
#include <vector>
#include <numeric>
#include "calendar_plan.h"

namespace wse {
inline void retain_releases(std::vector<WseReleaseUse> &uses, const std::vector<uint8_t> &keep) {
    size_t count = 0;
    for (size_t i = 0; i < uses.size(); ++i)
        if (keep[i]) uses[count++] = uses[i];
    uses.resize(count);
}

// Each bit names the completion of a Task using an old allocation. Only
// original dependencies participate, so handoffs cannot justify each other.
inline void prune_releases(
    const std::vector<std::vector<int32_t>> &fanins, const std::vector<WseTensorNotify> &outputs,
    const std::vector<WseTensorWait> &waits, std::vector<WseReleaseUse> &uses
) {
    if (uses.empty() || std::none_of(fanins.begin(), fanins.end(), [](const auto &v) {
            return !v.empty();
        }))
        return;

    struct Facts {
        uint64_t self{}, common{}, finished{};
        std::vector<uint64_t> local;
        uint64_t before(uint32_t block) const { return common | (block < local.size() ? local[block] : 0); }
    };
    std::vector<Facts> tasks(fanins.size());
    std::vector<uint32_t> sources;
    for (const auto &use : uses)
        if (!use.wait) sources.push_back(use.task);
    std::sort(sources.begin(), sources.end());
    sources.erase(std::unique(sources.begin(), sources.end()), sources.end());
    std::vector<uint8_t> keep(uses.size());

    // Stream completion facts in batches without a quadratic ancestry table.
    for (size_t base = 0; base < sources.size(); base += 64) {
        auto input = waits.begin();
        size_t next = base;
        for (uint32_t t = 0; t < tasks.size(); ++t) {
            auto &task = tasks[t];
            task.self = 0;
            if (next < sources.size() && next < base + 64 && sources[next] == t)
                task.self = uint64_t{1} << (next++ - base);
            task.common = 0;
            task.local.clear();
            for (auto parent : fanins[t])
                task.common |= tasks[parent].finished;
            task.finished = task.self | task.common;
            // Ready proves the producing Block started. Only a completion
            // edge carries the producer itself and its siblings' facts.
            for (; input != waits.end() && input->consumer == t; ++input) {
                uint64_t prior = 0;
                for (uint32_t j = 0; j < input->count; ++j) {
                    const auto &writer = outputs[input->notify_index + j];
                    prior |= tasks[writer.producer].before(writer.block);
                }
                if (input->block == WseTensorWait::ALL_BLOCKS) task.common |= prior;
                else {
                    if (task.local.size() <= input->block) task.local.resize(input->block + 1);
                    task.local[input->block] |= prior;
                }
                task.finished |= prior;
            }
        }

        for (size_t i = 0; i < uses.size();) {
            const auto first = i;
            const auto storage = uses[i].storage_id;
            uint64_t members = 0, implied = 0, needed = 0;
            // A later contributor's retirement already covers its prerequisites.
            for (; i < uses.size() && uses[i].storage_id == storage && !uses[i].wait; ++i) {
                const auto &task = tasks[uses[i].task];
                members |= task.self;
                implied |= task.before(uses[i].block);
            }
            const auto end = i;
            for (; i < uses.size() && uses[i].storage_id == storage; ++i) {
                const auto missing = members & ~implied & ~tasks[uses[i].task].before(uses[i].block);
                if (missing) keep[i] = 1;
                needed |= missing;
            }
            // Writers share one word, so retain the union of their missing contributors.
            for (auto j = first; j < end; ++j)
                if (needed & tasks[uses[j].task].self) keep[j] = 1;
        }
    }
    retain_releases(uses, keep);
}

// The final calendar serializes rows on the same Core. A Ready edge
// carries that completed prefix across Cores, never the writer's own exit.
// Ignore the joins themselves. Ticks only give a traversal order.
inline void prune_chain_releases(
    const std::vector<CalendarTask> &tasks, const CoreCalendar &calendar, const std::vector<WseTensorNotify> &outputs,
    const std::vector<WseTensorWait> &waits, std::vector<WseReleaseUse> &uses
) {
    if (uses.empty()) return;
    const auto &rows = calendar.rows;
    std::vector<std::vector<uint32_t>> index(tasks.size());
    for (size_t t = 0; t < tasks.size(); ++t)
        index[t].resize(tasks[t].block_cores.size());
    std::vector<uint32_t> order(rows.size());
    std::iota(order.begin(), order.end(), 0u);
    for (auto r : order)
        index[rows[r].task][rows[r].block] = r;
    std::sort(order.begin(), order.end(), [&](auto a, auto b) {
        return rows[a].tick < rows[b].tick;
    });
    std::vector<uint8_t> keep(uses.size()), active(calendar.indices.size() - 1);
    auto core = [&](const auto &item) {
        return tasks[item.task].block_cores[item.block];
    };
    auto row = [&](const WseReleaseUse &item) {
        return index[item.task][item.block];
    };
    for (const auto &use : uses)
        if (!use.wait) active[core(use)] = 1;

    // One source Core at a time bounds workspace to linear in the calendar.
    // A managed push may outlive its row. It needs its own arrival proof.
    for (uint32_t src = 0; src < active.size(); ++src) {
        if (!active[src]) continue;
        // Each value is one past the last known retired row on src. Zero
        // means unknown. Only rows on src advance the value.
        std::vector<uint32_t> prefix(active.size()), before(rows.size());
        for (auto r : order) {
            const auto &item = rows[r];
            auto &chain = prefix[core(item)];
            before[r] = chain;
            WseTensorWait::for_row(waits.data(), waits.size(), item, [&](uint32_t id) {
                const auto &writer = outputs[id];
                before[r] = std::max(before[r], before[index[writer.producer][writer.block]]);
            });
            chain = core(item) == src ? r + 1 : before[r];
        }
        for (size_t i = 0; i < uses.size();) {
            const auto storage = uses[i].storage_id;
            uint32_t last = 0, implied = 0;
            size_t contributor = i;
            bool push = false;
            for (; i < uses.size() && uses[i].storage_id == storage && !uses[i].wait; ++i) {
                const auto &use = uses[i];
                const auto r = row(use);
                implied = std::max(implied, before[r]);
                if (core(use) != src) continue;
                if (tasks[use.task].async_push) {
                    keep[i] = 1;
                    push = true;
                } else if (r + 1 > last) {
                    last = r + 1;
                    contributor = i;
                }
            }
            for (; i < uses.size() && uses[i].storage_id == storage; ++i) {
                if (push) keep[i] = 1;
                if (last > implied && last > before[row(uses[i])]) keep[contributor] = keep[i] = 1;
            }
        }
    }
    retain_releases(uses, keep);
}
}  // namespace wse
