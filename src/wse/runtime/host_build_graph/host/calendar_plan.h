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
#include <map>
#include <queue>
#include <set>
#include <utility>
#include <vector>

#include "launch.h"

namespace wse {

struct CalendarTask {
    // Empty for Graph controls and inline-completed tasks.
    std::vector<uint32_t> block_cores;
    std::vector<uint32_t> waits;
    bool sync_start{false};
    WseKernelMode mode{WseKernelMode::MULTI_THREAD};
    bool uses_group{false};
    bool async_push{false};
};

// Each list contains the distinct local Tasks in one Group use, in submission order.
using CalendarGroupUses = std::vector<std::vector<uint32_t>>;

struct CoreCalendar {
    std::vector<uint32_t> indices;
    std::vector<CalendarRow> rows;
};

namespace calendar_detail {
struct ReadyBlock {
    uint32_t task, block, data_ready, priority;
};

struct LowerPriority {
    bool operator()(const ReadyBlock &a, const ReadyBlock &b) const {
        if (a.priority != b.priority) return a.priority < b.priority;
        if (a.task != b.task) return a.task > b.task;
        return a.block > b.block;
    }
};

struct LaterData {
    bool operator()(const ReadyBlock &a, const ReadyBlock &b) const {
        if (a.data_ready != b.data_ready) return a.data_ready > b.data_ready;
        return LowerPriority{}(a, b);
    }
};

struct ReadyQueue {
    std::priority_queue<ReadyBlock, std::vector<ReadyBlock>, LaterData> future;
    std::priority_queue<ReadyBlock, std::vector<ReadyBlock>, LowerPriority> available;

    const ReadyBlock *next(uint32_t free_at) {
        while (!future.empty() && future.top().data_ready <= free_at) {
            available.push(future.top());
            future.pop();
        }
        if (!available.empty()) return &available.top();
        return future.empty() ? nullptr : &future.top();
    }

    void pop() {
        if (available.empty()) future.pop();
        else available.pop();
    }
    bool empty() const { return future.empty() && available.empty(); }
};

struct CalendarCore {
    uint32_t free_at{0};
    ReadyQueue ordinary;
    std::vector<CalendarRow> rows;

    void append(uint32_t task, uint32_t block, uint32_t tick) {
        rows.push_back({task, block, tick});
        free_at = tick + 1;
    }
};

struct BlockState {
    std::vector<std::pair<uint32_t, uint32_t>> readers;
    uint32_t pending{0}, data_ready{0};
};

struct TaskState {
    std::vector<uint32_t> successors;
    std::vector<BlockState> bindings;  // Block-specific arrival and storage release edges.
    uint32_t pending_waits{0}, pending_blocks{0};
    bool admitted{false};  // Initial Block scan has consumed this Task from the ready queue.
    uint32_t data_ready{0}, finish{0}, priority{0};
};

// A member may publish data before its barrier. Never move a dependent
// writer (possibly through intermediate Tasks) ahead of that member.
inline bool reaches(const std::vector<TaskState> &states, uint32_t member, uint32_t producer) {
    std::vector<uint32_t> pending{member};
    std::set<uint32_t> seen;
    while (!pending.empty()) {
        const auto id = pending.back();
        pending.pop_back();
        if (id == producer) return true;
        // A barrier peer can have a higher Task ID than the successor it protects.
        if (!seen.insert(id).second) continue;
        const auto &state = states[id];
        pending.insert(pending.end(), state.successors.begin(), state.successors.end());
        for (const auto &block : state.bindings)
            for (const auto &reader : block.readers)
                pending.push_back(reader.first);
    }
    return false;
}

// Joins are appended after real Tasks and have no executable row. They
// carry a single outgoing Block list, just like a one-Block producer.
inline bool order_releases(
    const std::vector<CalendarTask> &tasks, const std::vector<WseReleaseUse> &releases, std::vector<TaskState> &states,
    std::vector<std::vector<uint32_t>> *group_sources
) {
    for (size_t i = 0; i < releases.size();) {
        if (states.size() >= UINT32_MAX) return false;
        const uint32_t join = states.size();
        auto &gate = states.emplace_back();
        gate.bindings.resize(1);
        if (group_sources) group_sources->emplace_back();
        const auto storage = releases[i].storage_id;
        uint32_t last = 0;
        bool waiting = false;
        for (; i < releases.size() && releases[i].storage_id == storage; ++i) {
            const auto &use = releases[i];
            if (use.wait > 1 || use.task >= tasks.size() || use.block >= states[use.task].pending_blocks) return false;
            auto &state = states[use.task];
            if (!use.wait) {
                if (waiting || gate.pending_waits == UINT32_MAX) return false;
                if (state.bindings.empty()) state.bindings.resize(state.pending_blocks);
                state.bindings[use.block].readers.emplace_back(join, 0);
                ++gate.pending_waits;
                last = std::max(last, use.task);
                if (group_sources && tasks[use.task].uses_group) group_sources->back().push_back(use.task);
                continue;
            }
            if (!gate.pending_waits || use.task <= last) return false;
            const bool same_task = waiting && releases[i - 1].task == use.task;
            waiting = true;
            if (tasks[use.task].sync_start || tasks[use.task].uses_group) {
                if (same_task) continue;
                if (state.pending_waits == UINT32_MAX) return false;
                gate.successors.push_back(use.task);
                ++state.pending_waits;
            } else {
                if (state.bindings.empty()) state.bindings.resize(state.pending_blocks);
                auto &pending = state.bindings[use.block].pending;
                if (pending == UINT32_MAX) return false;
                ++pending;
                gate.bindings[0].readers.emplace_back(use.task, use.block);
            }
        }
        if (!waiting) return false;
    }
    return true;
}

// Keep a barrier round between its prerequisites and completion successors.
// Only the calendar changes. Runtime predecessors still belong to each Task.
inline bool order_group_tasks(
    const std::vector<CalendarTask> &tasks, std::vector<TaskState> &states, const CalendarGroupUses &uses,
    const std::vector<std::vector<uint32_t>> &release_sources
) {
    std::map<uint32_t, std::vector<const CalendarGroupUses::value_type *>> memberships;
    for (const auto &use : uses)
        for (auto task : use) {
            if (task >= tasks.size()) return false;
            memberships[task].push_back(&use);
        }

    // A reader waiting for a member to finish must not occupy a Core needed by a peer.
    // Both completion waits and storage releases require retirement. A Tensor
    // arrival alone may precede the barrier.
    for (uint32_t reader = 0; reader < states.size(); ++reader) {
        const auto &waits = reader < tasks.size() ? tasks[reader].waits : release_sources[reader - tasks.size()];
        std::set<uint32_t> peers;
        for (auto producer : waits) {
            const auto groups = memberships.find(producer);
            if (groups == memberships.end()) continue;
            for (const auto *use : groups->second)
                peers.insert(use->begin(), use->end());
        }
        if (peers.empty()) continue;
        for (auto producer : waits)
            peers.erase(producer);
        for (auto peer : peers) {
            if (states[reader].pending_waits == UINT32_MAX) return false;
            states[peer].successors.push_back(reader);
            ++states[reader].pending_waits;
        }
    }

    // Order external prerequisites before members of the same round.
    for (uint32_t producer = 0; producer < states.size(); ++producer) {
        auto &successors = states[producer].successors;
        std::set<uint32_t> extra;
        for (auto reader : successors) {
            const auto groups = memberships.find(reader);
            if (groups == memberships.end()) continue;
            for (const auto *use : groups->second)
                if (!std::binary_search(use->begin(), use->end(), producer)) extra.insert(use->begin(), use->end());
        }
        if (extra.empty()) continue;
        for (auto reader : successors)
            extra.erase(reader);
        for (auto member : extra) {
            if (member >= states.size() || states[member].pending_waits == UINT32_MAX) return false;
            if (reaches(states, member, producer)) continue;
            successors.push_back(member);
            ++states[member].pending_waits;
        }
    }
    return true;
}
}  // namespace calendar_detail

// Select the earliest runnable Block across Core calendars, breaking ties by
// the longest remaining dependency path. One unit occupies its assigned Core
// for the entire Block. Completion dependencies still join every Block of a task.
inline bool build_core_calendar(
    const std::vector<CalendarTask> &tasks, uint32_t core_count, CoreCalendar &out,
    const std::vector<WseTensorNotify> &notifications = {}, const std::vector<WseTensorWait> &tensor_waits = {},
    const CalendarGroupUses &uses = {}, const std::vector<WseReleaseUse> &releases = {}
) {
    using namespace calendar_detail;
    if (!core_count || core_count > MAX_CORE_COUNT || tasks.size() > INT32_MAX) return false;
    std::vector<TaskState> states(tasks.size());
    std::vector<uint32_t> occupancy(core_count);
    uint32_t row_count = 0;
    for (uint32_t id = 0; id < tasks.size(); ++id) {
        const auto &task = tasks[id];
        if (task.block_cores.size() > UINT32_MAX - row_count || task.waits.size() > UINT32_MAX) return false;
        row_count += task.block_cores.size();
        auto &state = states[id];
        state.pending_waits = task.waits.size();
        state.pending_blocks = task.block_cores.size();
        if (task.sync_start && state.pending_blocks < 2) return false;
        for (uint32_t producer : task.waits) {
            if (producer >= id) return false;
            states[producer].successors.push_back(id);
        }
        // Blocks mapped to one Core serialize even if every input is available.
        for (uint32_t core : task.block_cores) {
            if (core >= core_count) return false;
            if (task.sync_start && occupancy[core]) return false;
            state.priority = std::max(state.priority, ++occupancy[core]);
        }
        for (uint32_t core : task.block_cores)
            occupancy[core] = 0;
    }
    // Queue the writer before any reader, including on a shared PE. An
    // arrival does not prove completion for Group or storage reuse.
    for (const auto &wait : tensor_waits) {
        if (!wait.within(notifications.size()) || wait.consumer >= states.size()) return false;
        for (uint32_t j = 0; j < wait.count; ++j) {
            const auto &writer = notifications[wait.notify_index + j];
            if (writer.producer >= wait.consumer || writer.block >= tasks[writer.producer].block_cores.size())
                return false;
            auto &source = states[writer.producer];
            auto &reader = states[wait.consumer];
            const bool shared = wait.block == WseTensorWait::ALL_BLOCKS;
            if (!shared && (wait.block >= reader.pending_blocks || tasks[wait.consumer].sync_start)) return false;
            // A Group member can hold its Core at a barrier, blocking a later writer needed by a peer.
            // Order the writers before the entire launch here. Runtime waits remain Block-specific.
            if (shared || tasks[wait.consumer].uses_group) {
                if (!reader.pending_blocks || reader.pending_waits == UINT32_MAX) return false;
                source.successors.push_back(wait.consumer);
                ++reader.pending_waits;
            } else {
                if (source.bindings.empty()) source.bindings.resize(source.pending_blocks);
                if (reader.bindings.empty()) reader.bindings.resize(reader.pending_blocks);
                auto &pending = reader.bindings[wait.block].pending;
                if (pending == UINT32_MAX) return false;
                ++pending;
                source.bindings[writer.block].readers.emplace_back(wait.consumer, wait.block);
            }
        }
    }
    for (size_t id = tasks.size(); id-- > 0;) {
        uint32_t tail = 0;
        for (uint32_t successor : states[id].successors)
            tail = std::max(tail, states[successor].priority);
        for (const auto &block : states[id].bindings)
            for (const auto &reader : block.readers)
                tail = std::max(tail, states[reader.first].priority);
        states[id].priority += tail;
    }

    // One rowless join per reused slot generation. Its inputs are retiring
    // Blocks and its outputs are the specific Blocks that can overwrite them.
    // The join exists only in the planner. Runtime counts each Block once.
    std::vector<std::vector<uint32_t>> release_sources;
    if (!order_releases(tasks, releases, states, uses.empty() ? nullptr : &release_sources)) return false;
    if (!uses.empty() && !order_group_tasks(tasks, states, uses, release_sources)) return false;

    std::vector<CalendarCore> cores(core_count);
    // Equal Core sets have the same resource availability, regardless of Block ID order.
    std::map<std::vector<uint32_t>, ReadyQueue> sync_queues;
    std::queue<uint32_t> ready;
    for (uint32_t id = 0; id < tasks.size(); ++id) {
        if (!states[id].pending_waits) ready.push(id);
    }
    auto release_successors = [&](uint32_t id) {
        for (uint32_t successor : states[id].successors) {
            auto &state = states[successor];
            state.data_ready = std::max(state.data_ready, states[id].finish);
            if (--state.pending_waits == 0) ready.push(successor);
        }
    };

    auto enqueue_block = [&](uint32_t id, uint32_t block) {
        const auto &state = states[id];
        uint32_t tick = state.data_ready;
        if (!state.bindings.empty()) {
            const auto &binding = state.bindings[block];
            if (binding.pending) return;
            tick = std::max(tick, binding.data_ready);
        }
        cores[tasks[id].block_cores[block]].ordinary.future.push({id, block, tick, state.priority});
    };

    auto release_readers = [&](const BlockState &source, uint32_t finish) {
        for (auto [reader, block] : source.readers) {
            auto &state = states[reader];
            if (reader >= tasks.size()) {
                state.data_ready = std::max(state.data_ready, finish);
                if (--state.pending_waits == 0) ready.push(reader);
            } else {
                auto &target = state.bindings[block];
                target.data_ready = std::max(target.data_ready, finish);
                // An earlier join in the same ready batch can release this
                // Block before its Task has performed the initial scan.
                if (--target.pending == 0 && state.admitted) enqueue_block(reader, block);
            }
        }
    };

    uint32_t scheduled = 0;
    while (!ready.empty() || scheduled < row_count) {
        while (!ready.empty()) {
            const uint32_t id = ready.front();
            ready.pop();
            auto &state = states[id];
            if (!state.pending_blocks) {
                state.finish = state.data_ready;
                if (id >= tasks.size()) release_readers(state.bindings.front(), state.finish);
                release_successors(id);
                continue;
            }
            state.admitted = true;
            const auto &placements = tasks[id].block_cores;
            if (tasks[id].sync_start) {
                auto core_set = placements;
                std::sort(core_set.begin(), core_set.end());
                sync_queues[std::move(core_set)].future.push({id, 0, state.data_ready, state.priority});
            } else {
                for (uint32_t block = 0; block < placements.size(); ++block)
                    enqueue_block(id, block);
            }
        }
        if (scheduled == row_count) break;
        ReadyQueue *selected = nullptr;
        ReadyBlock chosen{};
        uint32_t tick = UINT32_MAX;
        auto consider = [&](ReadyQueue &queue, uint32_t free_at) {
            const ReadyBlock *candidate = queue.next(free_at);
            if (!candidate) return false;
            const uint32_t start = std::max(free_at, candidate->data_ready);
            if (selected && (start > tick || (start == tick && !LowerPriority{}(chosen, *candidate)))) return false;
            selected = &queue;
            chosen = *candidate;
            tick = start;
            return true;
        };
        for (auto &core : cores)
            consider(core.ordinary, core.free_at);
        auto selected_sync = sync_queues.end();
        for (auto it = sync_queues.begin(); it != sync_queues.end(); ++it) {
            uint32_t free_at = 0;
            for (uint32_t core : it->first)
                free_at = std::max(free_at, cores[core].free_at);
            if (consider(it->second, free_at)) selected_sync = it;
        }
        if (!selected) return false;
        selected->pop();
        const auto &placements = tasks[chosen.task].block_cores;
        uint32_t placed = 1;
        if (selected_sync != sync_queues.end()) {
            // Commit all rows together so competing tasks have one order on their shared Cores.
            placed = placements.size();
            for (uint32_t block = 0; block < placed; ++block)
                cores[placements[block]].append(chosen.task, block, tick);
            if (selected->empty()) sync_queues.erase(selected_sync);
        } else {
            cores[placements[chosen.block]].append(chosen.task, chosen.block, tick);
        }
        auto &state = states[chosen.task];
        // Block retirement can advance Ready, Release and whole-Task dependents.
        if (!state.bindings.empty()) {
            for (uint32_t i = 0; i < placed; ++i)
                release_readers(state.bindings[chosen.block + i], tick + 1);
        }
        state.finish = std::max(state.finish, tick + 1);
        state.pending_blocks -= placed;
        if (!state.pending_blocks) release_successors(chosen.task);
        scheduled += placed;
    }

    CoreCalendar calendar;
    calendar.indices.reserve(core_count + 1);
    calendar.rows.reserve(row_count);
    for (const auto &core : cores) {
        calendar.indices.push_back(calendar.rows.size());
        calendar.rows.insert(calendar.rows.end(), core.rows.begin(), core.rows.end());
    }
    calendar.indices.push_back(row_count);
    out = std::move(calendar);
    return true;
}

// Checks Core row ownership, Block coverage, tick order, predecessor readiness,
// sync-start co-scheduling and the PE mapping required by each task mode.
inline bool validate_core_calendar(
    const CoreCalendar &cores, const std::vector<CalendarTask> &tasks,
    const std::vector<std::vector<WseBlockPlan>> &placements, uint32_t core_count
) {
    if (!core_count || core_count > MAX_CORE_COUNT || placements.size() != tasks.size() ||
        cores.indices.size() != static_cast<size_t>(core_count) + 1 || cores.indices.front() ||
        cores.indices.back() != cores.rows.size() || !std::is_sorted(cores.indices.begin(), cores.indices.end()))
        return false;
    std::vector<std::vector<uint8_t>> seen(tasks.size());
    std::vector<uint32_t> first_tick(tasks.size(), UINT32_MAX);
    std::vector<uint32_t> finish_tick(tasks.size(), 0);
    for (uint32_t core = 0; core < core_count; ++core) {
        const uint32_t begin = cores.indices[core], end = cores.indices[core + 1];
        if (begin > end || end > cores.rows.size()) return false;
        for (uint32_t index = begin; index < end; ++index) {
            const auto &row = cores.rows[index];
            if (row.task >= tasks.size()) return false;
            if (index > begin && row.tick <= cores.rows[index - 1].tick) return false;
            const auto &task = tasks[row.task];
            if (row.block >= task.block_cores.size() || row.block >= placements[row.task].size()) return false;
            const auto &block = placements[row.task][row.block];
            if (block.core_id != core || task.block_cores[row.block] != core) return false;
            if (!valid_kernel_mode(task.mode) || !valid_block_placement(block, task.mode)) return false;
            auto &blocks = seen[row.task];
            if (blocks.empty()) blocks.assign(task.block_cores.size(), 0);
            if (blocks[row.block]) return false;
            blocks[row.block] = 1;
            first_tick[row.task] = std::min(first_tick[row.task], row.tick);
            if (row.tick == UINT32_MAX) return false;
            finish_tick[row.task] = std::max(finish_tick[row.task], row.tick + 1);
        }
    }
    for (uint32_t id = 0; id < tasks.size(); ++id) {
        const auto &task = tasks[id];
        if (placements[id].size() != task.block_cores.size()) return false;
        uint32_t ready = 0;
        for (uint32_t producer : task.waits) {
            if (producer >= id) return false;
            ready = std::max(ready, finish_tick[producer]);
        }
        if (task.block_cores.empty()) {
            if (task.sync_start || task.mode != WseKernelMode::MULTI_THREAD) return false;
            // Rowless controls forward readiness without consuming a tick.
            finish_tick[id] = ready;
            continue;
        }
        if (seen[id].size() != task.block_cores.size()) return false;
        for (uint8_t flag : seen[id])
            if (!flag) return false;
        if (first_tick[id] < ready) return false;
        if (!task.sync_start) continue;
        if (task.mode != WseKernelMode::MULTI_THREAD || task.block_cores.size() < 2) return false;
        if (finish_tick[id] != first_tick[id] + 1) return false;
        auto cores_used = task.block_cores;
        std::sort(cores_used.begin(), cores_used.end());
        if (std::adjacent_find(cores_used.begin(), cores_used.end()) != cores_used.end()) return false;
    }
    return true;
}

}  // namespace wse
