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

namespace simpler::percounter::range_calendar_detail {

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

}  // namespace simpler::percounter::range_calendar_detail
