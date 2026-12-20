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
#include <vector>

#include "calendar_phases.h"
#include "calendar_plan.h"

namespace simpler::percounter::test {

enum class CalendarGuardSource { TaskDone, RowDone };

// RowDone names the original role/block row, even after it moves to another worker.
struct CalendarCompletionGuard {
    uint32_t producer;
    uint32_t before_row;
    CalendarGuardSource source{CalendarGuardSource::TaskDone};
};

class CalendarCutGraph {
    struct Node {
        size_t first{SIZE_MAX};
        size_t pending{0};
    };
    struct Edge {
        size_t child;
        size_t next;
    };
    std::vector<Node> nodes_;
    std::vector<Edge> edges_;

public:
    CalendarCutGraph(size_t count, size_t expected_edges) :
        nodes_(count) {
        edges_.reserve(expected_edges);
    }

    void add(size_t parent, size_t child) {
        auto &node = nodes_[parent];
        edges_.push_back({child, node.first});
        node.first = edges_.size() - 1;
        ++nodes_[child].pending;
    }

    bool order_events(std::vector<size_t> &order) {
        order.reserve(nodes_.size());
        for (size_t i = 0; i < nodes_.size(); ++i)
            if (!nodes_[i].pending) order.push_back(i);
        for (size_t i = 0; i < order.size(); ++i) {
            const size_t begin = order.size();
            for (size_t e = nodes_[order[i]].first; e != SIZE_MAX; e = edges_[e].next) {
                const auto child = edges_[e].child;
                if (--nodes_[child].pending == 0) order.push_back(child);
            }
            // Only children released by the same parent compete for FIFO order.
            if (order.size() > begin + 1) std::sort(order.begin() + begin, order.end());
        }
        return order.size() == nodes_.size();
    }
};

// Checks lane order, declared fan-ins, local joins and cohort arrival together.
// A successful check still requires a proof for hardware handoffs, deferred
// completion, and any waits or placement restrictions inside the callable.
inline bool calendar_completion_guards_orderable(
    const CalendarPhase &phase, const CalendarPlan &plan, const std::vector<CalendarCompletionGuard> &guards
) {
    const size_t tasks = phase.tasks.size();
    if (phase.fanins.size() != tasks || plan.indices.size() < 2 || plan.indices.front() != 0 ||
        plan.indices.back() != plan.rows.size() || !std::is_sorted(plan.indices.begin(), plan.indices.end()))
        return false;

    // A lane first reaches its row, then waits for its partners, then completes.
    const size_t reached = plan.rows.size();
    const size_t joins = reached + plan.rows.size();
    const size_t inputs = joins + plan.joins.size();
    const size_t done = inputs + tasks;
    CalendarCutGraph graph(done + tasks, 5 * plan.rows.size() + guards.size());
    for (size_t task = 0; task < tasks; ++task) {
        for (const auto producer : phase.fanins[task]) {
            if (producer < 0 || static_cast<size_t>(producer) >= tasks) return false;
            graph.add(done + producer, inputs + task);
        }
        // An inline dependency can itself summarize earlier producers.
        graph.add(inputs + task, done + task);
    }
    for (size_t lane = 1; lane < plan.indices.size(); ++lane) {
        for (uint32_t row = plan.indices[lane - 1]; row < plan.indices[lane]; ++row) {
            const auto &entry = plan.rows[row];
            const auto task = percounter_order_task_id(entry.entry);
            if (task < 0 || static_cast<size_t>(task) >= tasks) return false;
            if (row != plan.indices[lane - 1]) graph.add(row - 1, reached + row);
            if (phase.tasks[task].sync_start) graph.add(reached + row, inputs + task);
            graph.add(inputs + task, row);
            if (entry.local_join == CALENDAR_NO_JOIN) {
                graph.add(reached + row, row);
            } else {
                if (entry.local_join >= plan.joins.size()) return false;
                const size_t join = joins + entry.local_join;
                graph.add(reached + row, join);
                graph.add(join, row);
            }
            graph.add(row, done + task);
        }
    }
    for (const auto &guard : guards) {
        if (guard.before_row >= plan.rows.size()) return false;
        if (guard.source == CalendarGuardSource::RowDone) {
            if (guard.producer >= plan.rows.size()) return false;
            graph.add(guard.producer, reached + guard.before_row);
        } else {
            if (guard.producer >= tasks) return false;
            graph.add(done + guard.producer, reached + guard.before_row);
        }
    }
    std::vector<size_t> order;
    return graph.order_events(order);
}

}  // namespace simpler::percounter::test
