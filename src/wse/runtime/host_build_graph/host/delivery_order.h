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
#include <stdexcept>
#include <utility>
#include <vector>
#include "calendar_plan.h"
#include "submission.h"

namespace wse {
// A point is a Host-only ordering witness. Only Block points occupy calendar rows.
class DeliveryOrder {
    struct Task {
        uint32_t first, arrivals, done;
    };
    std::vector<Task> tasks_;
    std::vector<std::pair<uint32_t, uint32_t>> rows_;

    uint32_t add(uint32_t task, uint32_t block, CalendarTask item) {
        if (points.size() >= INT32_MAX) throw std::length_error("WSE delivery order capacity exceeded");
        auto &pred = item.waits;
        std::sort(pred.begin(), pred.end());
        pred.erase(std::unique(pred.begin(), pred.end()), pred.end());
        rows_.emplace_back(task, block);
        points.push_back(std::move(item));
        return points.size() - 1;
    }
    void append_waits(CalendarTask &item, const std::vector<WseWaitRef> &refs) const {
        for (auto ref : refs)
            item.waits.push_back(point(ref));
    }

public:
    std::vector<CalendarTask> points;

    uint32_t point(WseWaitRef w) const {
        const auto &t = tasks_.at(w.task);
        if (w.arrival == UINT32_MAX) return t.done;
        if (w.arrival >= t.done - t.arrivals) throw std::invalid_argument("unknown WSE arrival");
        return t.arrivals + w.arrival;
    }
    uint32_t done(uint32_t task) const { return tasks_.at(task).done; }
    uint32_t start(uint32_t task, uint32_t block) const {
        const auto &t = tasks_.at(task);
        return t.first == t.done ? t.done : t.first + block;
    }
    void append(CalendarTask item, const WseKernelLaunch *launch) {
        const uint32_t id = tasks_.size();
        for (auto &p : item.waits)
            p = done(p);
        if (launch) append_waits(item, launch->waits);
        if (!launch || !launch->collective) {
            auto end = add(id, 0, std::move(item));
            tasks_.push_back({end, end, end});
            return;
        }
        auto first = static_cast<uint32_t>(points.size());
        std::vector<CalendarTask> arrivals(launch->arrival_count);
        size_t move = 0;
        for (uint32_t b = 0; b < launch->blocks.size(); ++b) {
            const auto &block = launch->blocks[b];
            CalendarTask send;
            send.waits = item.waits;
            send.block_cores.push_back(block.plan.core_id);
            append_waits(send, block.waits);
            const auto row = add(id, b, std::move(send));
            for (uint32_t m = 0; m < block.plan.move_count; ++m) {
                auto &deps = arrivals.at(launch->moves.at(move++).arrival).waits;
                if (deps.empty() || deps.back() != row) deps.push_back(row);
            }
        }
        auto offset = static_cast<uint32_t>(points.size());
        CalendarTask join;
        for (auto &arrival : arrivals) {
            if (arrival.waits.empty()) throw std::invalid_argument("empty WSE arrival");
            join.waits.push_back(add(id, 0, std::move(arrival)));
        }
        const auto end = add(id, 0, std::move(join));
        tasks_.push_back({first, offset, end});
    }

    bool calendar(uint32_t cores, CoreCalendar &out) const {
        if (!build_core_calendar(points, cores, out)) return false;
        for (auto &row : out.rows) {
            const auto [task, first] = rows_.at(row.task);
            row.task = task;
            row.block += first;
        }
        return true;
    }

    // Trace only as far back as the requested proof, once for all contributing Blocks.
    bool precedes(uint32_t before, uint32_t after) {
        if (before >= after) return false;
        if (visited_.size() < points.size()) visited_.resize(points.size());
        if (++epoch_ == 0) {
            std::fill(visited_.begin(), visited_.end(), 0);
            ++epoch_;
        }
        pending_.assign(1, after);
        while (!pending_.empty()) {
            auto v = pending_.back();
            pending_.pop_back();
            for (auto p : points[v].waits) {
                if (p == before) return true;
                if (p > before && visited_[p] != epoch_) {
                    pending_.push_back(p);
                    visited_[p] = epoch_;
                }
            }
        }
        return false;
    }

private:
    std::vector<uint32_t> visited_, pending_;
    uint32_t epoch_{};
};
}  // namespace wse
