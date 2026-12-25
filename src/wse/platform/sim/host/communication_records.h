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
#include "launch.h"
#include <algorithm>
#include <ostream>
#include <vector>

namespace wse {
// Built only for diagnostics after successful admission. Segment ids count remote
// DMA rows, while one receiver condition can also include local contributors.
struct CommunicationRecords {
    struct Delivery {
        const WseCommPlan *plan{};
        uint64_t bytes{};
        std::vector<uint32_t> blocks;
    };
    struct Move {
        const WseCommPlan *plan;
        uint32_t block, move;
    };
    struct Task {
        std::vector<Delivery> arrivals;
        std::vector<Move> segments;
    };
    std::vector<Task> tasks;

    explicit CommunicationRecords(const WseGraphDescriptor &d) :
        tasks(d.graph.task_count) {
        const auto *nodes = reinterpret_cast<const WseNodePlan *>(d.nodes_address);
        const auto *base = reinterpret_cast<const std::byte *>(&d);
        for (size_t id = 0; id < tasks.size(); ++id) {
            const auto &node = nodes[id];
            if (!node.comm_index) continue;
            auto &task = tasks[id];
            task.arrivals.resize(node.arrival_count);
            const auto *blocks = reinterpret_cast<const WseBlockPlan *>(base + node.block_plans_offset);
            uint32_t offset = 0;
            for (uint32_t b = 0; b < node.block_plan_count; ++b) {
                for (uint32_t m = 0; m < blocks[b].move_count; ++m) {
                    const auto &op = d.communication(node, offset++);
                    auto &arrival = task.arrivals[op.arrival];
                    if (!arrival.plan) arrival.plan = &op;
                    if (arrival.blocks.empty() || arrival.blocks.back() != b) arrival.blocks.push_back(b);
                    if (op.kind != WseCommKind::WRITE_WITH_NOTIFY) continue;
                    arrival.plan = &op;
                    arrival.bytes += op.transfer.rows * op.transfer.row_bytes;
                    task.segments.insert(task.segments.end(), op.transfer.rows, Move{&op, b, m});
                }
            }
        }
    }

    // Compact per-task index. Long resident graphs can audit every target
    // without loading the much larger calendar and raw event log into RAM.
    bool write_plan(std::ostream &out, const WseGraphDescriptor &d) const {
        const auto *base = reinterpret_cast<const std::byte *>(&d);
        const auto *nodes = reinterpret_cast<const WseNodePlan *>(d.nodes_address);
        const SchedulerGraphAccess graph(d.graph);
        for (size_t i = 0; i < tasks.size(); ++i) {
            const auto &node = nodes[i];
            const auto &task = tasks[i];
            int kernel = -1;
            if (node.entry) {
                SchedulerTaskShape shape{};
                if (scheduler_classify_task_shape(graph, i, &shape) != SchedulerGraphResult::OK) return false;
                for (int entry : shape.kernel_ids)
                    if (entry >= 0) kernel = entry;
            }
            const auto *blocks = reinterpret_cast<const WseBlockPlan *>(base + node.block_plans_offset);
            uint32_t moves = 0, remote = 0, aliases = 0, max_waits = 0;
            for (uint32_t b = 0; b < node.block_plan_count; ++b) {
                max_waits = std::max(max_waits, blocks[b].wait_ref_count);
                for (uint32_t m = 0; m < blocks[b].move_count; ++m) {
                    const auto &op = d.communication(node, moves++);
                    remote += op.kind == WseCommKind::WRITE_WITH_NOTIFY;
                    aliases += op.kind == WseCommKind::ALIAS;
                }
            }
            out << "{\"task\":" << i << ",\"kernel\":" << kernel << ",\"blocks\":" << node.block_plan_count
                << ",\"moves\":" << moves << ",\"remote\":" << remote << ",\"alias\":" << aliases
                << ",\"segments\":" << task.segments.size()
                << ",\"max_waits\":" << uint64_t(node.wait_count) + node.wait_ref_count + max_waits
                << ",\"arrivals\":[";
            for (uint32_t a = 0; a < task.arrivals.size(); ++a) {
                if (a) out << ',';
                write_wait(out, {uint32_t(i), a});
            }
            out << "]}\n";
        }
        return bool(out);
    }

    void event(std::ostream &out, const WseEvent &e) const {
        const auto &task = tasks.at(e.task);
        const bool arrived = e.kind == WseEventKind::COMM_ARRIVED;
        const auto *op = arrived ? task.arrivals.at(e.block).plan : task.segments.at(e.block).plan;
        out << ",\"transfer_id\":" << e.task << ",\"arrival\":" << op->arrival << ",\"generation\":" << op->generation
            << ",\"target\":" << op->target;
        if (arrived) out << ",\"bytes\":" << e.value;
        else {
            const auto &segment = task.segments[e.block];
            out << ",\"source_block\":" << segment.block << ",\"move\":" << segment.move << ",\"segment\":" << e.block
                << ",\"request_id\":" << e.value;
        }
    }

    void write_wait(std::ostream &out, WseWaitRef ref) const {
        const auto &delivery = tasks[ref.task].arrivals[ref.arrival];
        const auto &op = *delivery.plan;
        out << "{\"task\":" << ref.task << ",\"arrival\":" << ref.arrival << ",\"core\":" << op.dst_core
            << ",\"counter\":" << op.transfer.notify_address << ",\"target\":" << op.target
            << ",\"bytes\":" << delivery.bytes << ",\"generation\":" << op.generation << ",\"source_blocks\":[";
        for (size_t i = 0; i < delivery.blocks.size(); ++i)
            out << (i ? "," : "") << delivery.blocks[i];
        out << "]}";
    }
};
}  // namespace wse
