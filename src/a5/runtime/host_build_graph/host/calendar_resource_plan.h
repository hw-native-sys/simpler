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
#include <utility>
#include <vector>

#include "region_plan.h"

namespace simpler::percounter {

// Cold proof uses phase-local task and logical block numbers from row.entry.
// All physical roles of a MIX block are committed in the same batch.
class CalendarPlacementBatches {
public:
    void prepare(size_t tasks) { tasks_.resize(tasks); }

    bool empty() const { return tasks_.empty(); }
    size_t retained_bytes() const { return tasks_.capacity() * sizeof(Task) + blocks_.capacity() * sizeof(uint32_t); }

    bool record(uint32_t id, uint32_t start, uint32_t width, uint32_t count) {
        if (tasks_.empty()) return true;
        if (id >= tasks_.size() || !width || width > count || start > count - width || sequence_ >= UINT32_MAX - 1)
            return false;
        auto &task = tasks_[id];
        if (!start) {
            if (task.count || count > UINT32_MAX - blocks_.size()) return false;
            task.count = count;
            if (width == count) {
                task.sequence = ++sequence_;
                return true;
            }
            task.offset = static_cast<uint32_t>(blocks_.size());
            blocks_.resize(blocks_.size() + count);
        }
        if (count != task.count || task.sequence || blocks_[task.offset + start]) return false;
        std::fill_n(blocks_.begin() + task.offset + start, width, ++sequence_);
        return true;
    }

    uint32_t whole_batch(uint32_t id, uint32_t count) const {
        if (id >= tasks_.size() || tasks_[id].count != count) return 0;
        return tasks_[id].sequence;
    }

    uint32_t get(uint32_t id, uint32_t block) const {
        if (id >= tasks_.size()) return 0;
        const auto &task = tasks_[id];
        if (block >= task.count) return 0;
        if (task.sequence != 0) return task.sequence;
        const size_t slot = static_cast<size_t>(task.offset) + block;
        return slot < blocks_.size() ? blocks_[slot] : 0;
    }

private:
    struct Task {
        uint32_t count{0};
        uint32_t sequence{0};
        uint32_t offset{UINT32_MAX};
    };
    uint32_t sequence_{0};
    std::vector<Task> tasks_;
    std::vector<uint32_t> blocks_;
};

struct CalendarResourceIndex {
    struct Demand {
        uint32_t mix{0};
        uint32_t cube{0};
        uint32_t vector{0};

        void include(const Demand &other) {
            mix = std::max(mix, other.mix);
            cube = std::max(cube, other.cube);
            vector = std::max(vector, other.vector);
        }
    };

    struct Node {
        std::vector<uint32_t> children;
        Demand own;
        Demand reserve;
        Demand need;
        uint32_t task{0};
    };
    // The index is borrowed only within one immutable phase's search.
    const TaskInput *tasks{nullptr};
    std::vector<uint32_t> slots;
    std::vector<Node> nodes;
    uint64_t edges{0};

    const Node *find(uint32_t id) const {
        return slots.empty() || slots[id] == UINT32_MAX ? nullptr : &nodes[slots[id]];
    }
};

// The submission contract requires earlier producers, so submission order
// is a common topological order for real and resource edges.
inline bool calendar_resource_index(const std::vector<TaskInput> &tasks, CalendarResourceIndex *out) {
    if (!out || tasks.size() > INT32_MAX) return false;
    CalendarResourceIndex index;
    // Only edge endpoints carry demands and candidate-local lane state.
    // Children keep task IDs so wakeups can enter the ordinary ready queue directly.
    const auto endpoint = [&](uint32_t id) {
        auto &slot = index.slots[id];
        if (slot != UINT32_MAX) return slot;
        slot = static_cast<uint32_t>(index.nodes.size());
        auto &node = index.nodes.emplace_back();
        node.task = id;
        const auto &task = tasks[id];
        const auto width = task.sync_start ? static_cast<uint32_t>(task.block_num) : 1U;
        if (task.is_mix) node.own.mix = width;
        else if (task.core_type_index == 0) node.own.cube = width;
        else node.own.vector = width;
        node.need = node.own;
        return slot;
    };
    for (uint32_t id = 0; id < tasks.size(); ++id) {
        const auto &task = tasks[id];
        if (!task.resource_count) continue;
        if (task.resource_count < 0 || static_cast<uint32_t>(task.resource_count) > id || !task.resource_ids ||
            task.inline_completed)
            return false;
        if (index.slots.empty()) {
            index.tasks = tasks.data();
            index.slots.assign(tasks.size(), UINT32_MAX);
        }
        const auto child = endpoint(id);
        for (int32_t e = 0; e < task.resource_count; ++e) {
            const auto parent = static_cast<uint32_t>(task.resource_ids[e]);
            if (parent >= id || tasks[parent].inline_completed) return false;
            const auto slot = endpoint(parent);
            auto &pred = index.nodes[slot];
            pred.children.push_back(id);
            index.nodes[child].reserve.include(pred.need);
            ++index.edges;
        }
        auto &node = index.nodes[child];
        node.need.include(node.reserve);
    }
    *out = std::move(index);
    return true;
}

namespace calendar_detail {

struct ResourceLanes {
    uint64_t cube{0};
    uint64_t v0{0};
    uint64_t v1{0};

    static ResourceLanes lanes(uint32_t cluster, uint32_t roles) {
        const auto bit = uint64_t{1} << cluster;
        return {roles & 1 ? bit : 0, roles & 2 ? bit : 0, roles & 4 ? bit : 0};
    }

    ResourceLanes combine(const ResourceLanes &other) const {
        return {cube | other.cube, v0 | other.v0, v1 | other.v1};
    }

    bool intersects(const ResourceLanes &other) const {
        return (cube & other.cube) || (v0 & other.v0) || (v1 & other.v1);
    }

    bool adds_to(const ResourceLanes &other) const {
        return (cube & ~other.cube) || (v0 & ~other.v0) || (v1 & ~other.v1);
    }

    bool leaves(uint32_t clusters, const CalendarResourceIndex::Demand &demand) const {
        return clusters - __builtin_popcountll(cube | v0 | v1) >= demand.mix &&
               clusters - __builtin_popcountll(cube) >= demand.cube &&
               2U * clusters - __builtin_popcountll(v0) - __builtin_popcountll(v1) >= demand.vector;
    }
};

// Candidate-local state. A row already appended to a lane is never
// released by a prediction about its finish time.
class ResourcePlacement {
    static_assert(PLATFORM_MAX_BLOCKDIM <= 64);

    struct State {
        ResourceLanes held;
        ResourceLanes forwarded;
        uint32_t unresolved{0};
        bool placed{false};
        bool deferred{false};
        bool visited{false};
    };

public:
    ResourcePlacement(
        const std::vector<TaskInput> &tasks, const CalendarResourceIndex &index, uint32_t clusters, uint32_t rows,
        uint64_t ordering_edges
    ) :
        tasks_(tasks),
        index_(index),
        clusters_(clusters),
        state_(index.nodes.size()) {
        // Charge probes, queue operations and direct-edge notifications.
        // Each role has at most PLATFORM_MAX_BLOCKDIM distinct held bits.
        budget_ = 16ULL * 3 * PLATFORM_MAX_BLOCKDIM * (tasks.size() + rows + ordering_edges + index.edges);
        for (size_t slot = 0; slot < state_.size(); ++slot)
            state_[slot].unresolved = tasks[index.nodes[slot].task].resource_count;
    }

    bool restricted(uint32_t id) const {
        const auto *node = index_.find(id);
        return node && (pending(id) || !node->children.empty());
    }

    bool pending(uint32_t id) const { return state(id).unresolved != 0; }

    bool exhausted() const { return budget_ == 0; }

    bool probe(uint32_t id, uint32_t cluster, uint32_t roles, ResourceLanes &batch) {
        if (!charge()) return false;
        // Reserve whole clusters for protected MIX even for two-role blocks.
        if (state(id).held.intersects(ResourceLanes::lanes(cluster, tasks_[id].is_mix ? 7U : roles))) return false;
        const auto next = batch.combine(ResourceLanes::lanes(cluster, roles));
        if (!propagate(id, next, false)) return false;
        batch = next;
        return true;
    }

    bool commit(uint32_t id, ResourceLanes batch) { return propagate(id, batch, true); }

    bool defer(uint32_t id) {
        if (!charge() || !state(id).unresolved) return false;
        state(id).deferred = true;
        return true;
    }

    // A partially placed predecessor may already have received held bits
    // from its successors. Wake a deferred child only after every protected
    // path through its parents has finished placement, including long chains.
    template <typename Wake>
    bool placed(uint32_t id, Wake wake) {
        const auto *endpoint = index_.find(id);
        if (!endpoint) return true;
        auto &node = state(id);
        node.placed = true;
        if (node.unresolved || endpoint->children.empty()) return true;
        work_.clear();
        work_.push_back(id);
        for (size_t i = 0; i < work_.size(); ++i) {
            for (auto child : index_.find(work_[i])->children) {
                if (!charge()) return false;
                auto &next = state(child);
                if (--next.unresolved) continue;
                if (next.placed) work_.push_back(child);
                else if (next.deferred) {
                    next.deferred = false;
                    wake(child);
                }
            }
        }
        return true;
    }

private:
    State &state(uint32_t id) { return state_[index_.slots[id]]; }
    const State &state(uint32_t id) const { return state_[index_.slots[id]]; }

    bool charge() {
        if (!budget_) return false;
        --budget_;
        return budget_ != 0;
    }

    // Traverse only new bits. A diamond reaches a vertex once per batch,
    // including through a parent already placed ahead of its own parents.
    bool propagate(uint32_t id, ResourceLanes batch, bool commit) {
        if (!state(id).unresolved || !batch.adds_to(state(id).forwarded)) return true;
        work_.clear();
        work_.push_back(id);
        bool valid = true;
        for (size_t i = 0; valid && i < work_.size(); ++i) {
            const auto current = work_[i];
            const auto &task = tasks_[current];
            auto &source = state(current);
            if (!source.unresolved || !batch.adds_to(source.forwarded)) continue;
            if (commit) source.forwarded = source.forwarded.combine(batch);
            for (int32_t e = 0; e < task.resource_count; ++e) {
                if (!charge()) {
                    valid = false;
                    break;
                }
                const auto parent = static_cast<uint32_t>(task.resource_ids[e]);
                if (parent >= current) {
                    valid = false;
                    break;
                }
                auto &pred = state(parent);
                if (pred.visited || (pred.placed && !pred.unresolved) || !batch.adds_to(pred.held)) continue;
                const auto combined = pred.held.combine(batch);
                const auto &node = *index_.find(parent);
                const auto &demand = pred.placed ? node.reserve : (pred.unresolved ? node.need : node.own);
                if (!combined.leaves(clusters_, demand)) {
                    valid = false;
                    break;
                }
                if (commit) pred.held = combined;
                pred.visited = true;
                work_.push_back(parent);
            }
        }
        for (auto task : work_)
            state(task).visited = false;
        return valid;
    }

    const std::vector<TaskInput> &tasks_;
    const CalendarResourceIndex &index_;
    uint32_t clusters_;
    uint64_t budget_{0};
    std::vector<State> state_;
    std::vector<uint32_t> work_;
};

}  // namespace calendar_detail
}  // namespace simpler::percounter
