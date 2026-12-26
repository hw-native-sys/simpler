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
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <queue>
#include <tuple>
#include <utility>
#include <vector>

#include "calendar_resource_plan.h"
#include "calendar_waits.h"
#include "region_plan.h"
#include "scheduler/calendar_wire.h"

namespace simpler::percounter {

namespace range_calendar_detail {
struct CalendarProtocol;
}

struct CalendarRowCost {
    uint64_t occupancy_cycles{1};
    uint64_t defer_tail_cycles{0};

    uint64_t output_latency() const { return occupancy_cycles + defer_tail_cycles; }
};

struct CalendarPlan {
    std::vector<uint32_t> indices;
    std::vector<CalendarRow> rows;
    std::vector<CalendarLocalJoin> joins;
    // Stable sample indices are grouped by task, block and logical role.
    std::vector<uint32_t> logical_row_by_packed;
    range_calendar_detail::CalendarWaitPlan waits;
    std::shared_ptr<const range_calendar_detail::CalendarProtocol> prepared;
    CalendarPlacementBatches batches;
};

inline CalendarBarrierKind calendar_barrier_kind(const TaskInput &task, uint32_t clusters) {
    if (!task.barrier_resources_available || task.has_predicate) return CalendarBarrierKind::None;
    if (task.is_mix)
        return task.active_mask == 7 && task.block_num == static_cast<int32_t>(clusters) ? CalendarBarrierKind::Mix :
                                                                                           CalendarBarrierKind::None;
    if (task.active_mask == 1 && task.block_num == static_cast<int32_t>(clusters)) return CalendarBarrierKind::Cube;
    if (task.active_mask == 2 && task.block_num == static_cast<int32_t>(2 * clusters))
        return CalendarBarrierKind::Vector;
    return CalendarBarrierKind::None;
}

namespace calendar_detail {

constexpr uint32_t lane_count = 3;
constexpr uint32_t mask_count = 1U << lane_count;
static_assert(lane_count == PLATFORM_CORES_PER_BLOCKDIM);

struct TaskShape {
    uint32_t first_row{0};
    uint32_t first_group{0};
    uint32_t role_count{0};
    uint32_t role_mask{0};
    uint32_t group_count{0};
    uint64_t longest_output_latency{0};
};

struct Shape {
    std::vector<TaskShape> tasks;
    bool has_resources{false};
    uint32_t row_count{0};
    uint32_t group_count{0};
};

inline bool describe(
    const std::vector<TaskInput> &tasks, uint32_t clusters, const std::vector<CalendarRowCost> &costs, Shape *shape
) {
    if (clusters == 0 || clusters > PLATFORM_MAX_BLOCKDIM || tasks.size() > INT32_MAX) return false;
    shape->tasks.resize(tasks.size());
    for (uint32_t id = 0; id < tasks.size(); ++id) {
        const auto &task = tasks[id];
        if (task.graph_invocation >= 0 || task.fanin_count < 0 || (task.fanin_count != 0 && task.fanin_ids == nullptr))
            return false;
        for (int32_t i = 0; i < task.fanin_count; ++i) {
            const int32_t dep = task.fanin_ids[i];
            if (dep < 0 || static_cast<uint32_t>(dep) >= id) return false;
        }
        if (task.resource_count < 0 || (task.resource_count && (!task.resource_ids || task.inline_completed)))
            return false;
        shape->has_resources |= task.resource_count != 0;
        auto &s = shape->tasks[id];
        s.first_row = shape->row_count;
        s.first_group = shape->group_count;
        if (task.inline_completed) continue;
        // Unfolded dependency-only nodes run the standard zero-kernel AIV completion path.
        if (task.active_mask == 0 && (task.block_num != 1 || task.sync_start)) return false;
        s.role_mask = task.active_mask == 0 ? 2U : task.active_mask;
        uint8_t core_type = 0;
        const auto placement = task_placement_from_active_mask(static_cast<uint8_t>(s.role_mask), &core_type);
        if (s.role_mask >= mask_count || placement == TaskPlacement::UNSUPPORTED ||
            task.is_mix != (placement == TaskPlacement::MIX) || (!task.is_mix && task.core_type_index != core_type) ||
            task.block_num <= 0 || static_cast<uint32_t>(task.block_num) > PERCOUNTER_ORDER_BLOCK_MASK ||
            task.subtask_count != __builtin_popcount(s.role_mask))
            return false;
        if (task.sync_start) {
            const uint32_t limit = placement == TaskPlacement::AIV ? 2U * clusters : clusters;
            if (task.block_num < 2 || static_cast<uint32_t>(task.block_num) > limit) return false;
        }
        s.role_count = static_cast<uint32_t>(task.subtask_count);
        s.group_count = task.sync_start ? 1 : static_cast<uint32_t>(task.block_num);
        const uint64_t added = static_cast<uint64_t>(task.block_num) * s.role_count;
        if (added > UINT32_MAX - shape->row_count) return false;
        shape->row_count += static_cast<uint32_t>(added);
        shape->group_count += s.group_count;
    }
    if (shape->row_count == 0) return false;
    if (costs.empty()) return true;
    if (costs.size() != shape->row_count) return false;

    // A completely serialized graph bounds both the resource paths and output paths.
    uint64_t sum = 0;
    for (size_t id = 0; id < tasks.size(); ++id) {
        auto &s = shape->tasks[id];
        if (s.role_count == 0) continue;
        const uint32_t count = static_cast<uint32_t>(tasks[id].block_num) * s.role_count;
        for (uint32_t row = s.first_row; row < s.first_row + count; ++row) {
            const auto &cost = costs[row];
            if (cost.occupancy_cycles == 0 || cost.defer_tail_cycles > UINT64_MAX - cost.occupancy_cycles) return false;
            const uint64_t latency = cost.output_latency();
            if (latency > UINT64_MAX - sum) return false;
            sum += latency;
            s.longest_output_latency = std::max(s.longest_output_latency, latency);
        }
    }
    return true;
}

inline uint32_t worker_index(uint32_t clusters, uint32_t cluster, uint32_t lane) {
    return lane == 0 ? cluster : clusters + 2U * cluster + lane - 1U;
}

inline uint32_t worker_lane(uint32_t clusters, uint32_t worker) {
    return worker < clusters ? 0 : 1U + (worker - clusters) % 2U;
}

inline uint32_t worker_cluster(uint32_t clusters, uint32_t worker) {
    return worker < clusters ? worker : (worker - clusters) / 2U;
}

inline uint32_t logical_row(const TaskShape &s, uint32_t block, uint32_t role) {
    const uint32_t preceding = s.role_mask & ((1U << role) - 1U);
    return s.first_row + block * s.role_count + static_cast<uint32_t>(__builtin_popcount(preceding));
}

inline CalendarRowCost row_cost(const std::vector<CalendarRowCost> &costs, uint32_t row) {
    return costs.empty() ? CalendarRowCost{} : costs[row];
}

struct Placement {
    uint32_t cluster;
    uint32_t mask;
    uint64_t free_at{0};
};

struct EarlierPlacement {
    bool operator()(const Placement &a, const Placement &b) const {
        if (a.free_at != b.free_at) return a.free_at < b.free_at;
        if (a.cluster != b.cluster) return a.cluster < b.cluster;
        return a.mask < b.mask;
    }
};

class PlacementChoices {
public:
    PlacementChoices(uint32_t clusters, const std::vector<uint64_t> &free_at) :
        clusters_(clusters),
        free_at_(free_at) {}

    auto begin(uint32_t mask) const { return ordered_[mask].begin(); }

    uint64_t ready_at(uint32_t mask, uint32_t width) {
        auto &choices = ordered_[mask];
        if (choices.empty()) {
            // Physical order is the tie order for equally available lanes.
            const bool vector = mask == 2 || mask == 4;
            choices.reserve(vector ? 2 * clusters_ : clusters_);
            for (uint32_t cluster = 0; cluster < clusters_; ++cluster) {
                if (vector) {
                    const auto v = worker_index(clusters_, cluster, 1);
                    choices.push_back({cluster, 2, free_at_[v]});
                    choices.push_back({cluster, 4, free_at_[v + 1]});
                } else {
                    choices.push_back({cluster, mask, availability(cluster, mask)});
                }
            }
            if (!std::is_sorted(choices.begin(), choices.end(), EarlierPlacement{}))
                std::sort(choices.begin(), choices.end(), EarlierPlacement{});
        }
        return choices[width - 1].free_at;
    }

    void update(uint32_t mask, uint32_t width, Placement first) {
        const uint32_t changed = width == 1 ? first.mask : lanes(mask);
        for (uint32_t other = 1; other < mask_count; ++other) {
            auto &choices = ordered_[other];
            if (choices.empty() || !(lanes(other) & changed)) continue;
            if (width > 1) {
                choices.clear();
                continue;
            }
            const auto advance = [&](auto it) {
                it->free_at = availability(it->cluster, it->mask);
                const auto pos = std::upper_bound(it + 1, choices.end(), *it, EarlierPlacement{});
                std::rotate(it, it + 1, pos);
            };
            // An unrestricted single block takes the first choice. A reservation
            // can skip that lane, and overlapping masks can affect both Vectors.
            if (other == mask && choices.front().cluster == first.cluster && choices.front().mask == first.mask) {
                advance(choices.begin());
                continue;
            }
            for (auto it = choices.end(); it != choices.begin();) {
                --it;
                if (it->cluster != first.cluster || !(it->mask & changed)) continue;
                advance(it);
                if (other != 2 && other != 4) break;
            }
        }
    }

private:
    static uint32_t lanes(uint32_t mask) {
        // Either standalone Vector role can occupy either Vector lane.
        return mask == 2 || mask == 4 ? 6 : mask;
    }

    uint64_t availability(uint32_t cluster, uint32_t mask) const {
        const auto v = worker_index(clusters_, cluster, 1);
        uint64_t ready = mask & 1U ? free_at_[cluster] : 0;
        if (mask & 2U) ready = std::max(ready, free_at_[v]);
        if (mask & 4U) ready = std::max(ready, free_at_[v + 1]);
        return ready;
    }

    uint32_t clusters_;
    const std::vector<uint64_t> &free_at_;
    std::array<std::vector<Placement>, mask_count> ordered_;
};

struct ReadyTask {
    uint32_t id;
    uint64_t data_ready;
    uint64_t priority;
};

struct LowerPriority {
    bool operator()(const ReadyTask &a, const ReadyTask &b) const {
        return a.priority != b.priority ? a.priority < b.priority : a.id > b.id;
    }
};

struct LaterData {
    bool operator()(const ReadyTask &a, const ReadyTask &b) const {
        return a.data_ready != b.data_ready ? a.data_ready > b.data_ready : LowerPriority{}(a, b);
    }
};

struct ReadyTasks {
    std::priority_queue<ReadyTask, std::vector<ReadyTask>, LaterData> future;
    std::priority_queue<ReadyTask, std::vector<ReadyTask>, LowerPriority> available;
};

struct PackedRow {
    CalendarRow row;
    uint32_t logical;
};

struct PlacementState {
    std::vector<std::vector<PackedRow>> workers;
    std::vector<uint64_t> free_at;
    std::vector<CalendarLocalJoin> joins;
};

inline uint64_t append_block(
    PlacementState *state, uint32_t clusters, const TaskInput &task, const TaskShape &shape, uint32_t id,
    uint32_t block, const Placement &placement, uint64_t start, const std::vector<CalendarRowCost> &costs
) {
    const uint64_t entry = percounter_order_entry(id, block, task.block_num);
    uint32_t join_index = CALENDAR_NO_JOIN;
    if (task.is_mix) {
        join_index = static_cast<uint32_t>(state->joins.size());
        auto &join = state->joins.emplace_back();
        join.leader_lane = static_cast<uint32_t>(__builtin_ctz(placement.mask));
    }
    // MIX roles follow physical lane order. A standalone Vector has one
    // logical row regardless of which physical lane runs it.
    uint32_t logical = shape.first_row + block * shape.role_count;
    uint64_t last = start;
    for (uint32_t lane = 0; lane < lane_count; ++lane) {
        if ((placement.mask & (1U << lane)) == 0) continue;
        const auto worker = worker_index(clusters, placement.cluster, lane);
        auto &rows = state->workers[worker];
        rows.push_back({{entry, join_index, 0}, logical});
        if (task.is_mix) state->joins[join_index].arrive[lane] = static_cast<uint32_t>(rows.size());
        const auto cost = row_cost(costs, logical++);
        state->free_at[worker] = start + cost.occupancy_cycles;
        last = std::max(last, start + cost.output_latency());
    }
    return last;
}

// Only used to break ties in unmeasured placement. Prefer branches
// that open another resource pool or feed a constrained next wave.
inline bool prefer_ready_branch(const TaskInput &producer, const TaskInput &sink, uint32_t clusters) {
    if (producer.sync_start || !producer.can_move_between_phases() || !sink.can_move_between_phases() ||
        producer.has_predicate || sink.has_predicate)
        return false;

    // Release independent Cube work while other Vectors are busy.
    if (calendar_barrier_kind(producer, clusters) == CalendarBarrierKind::Vector)
        return sink.active_mask == 1 && sink.fanin_count == 1 && !sink.sync_start;

    // A narrower Vector join cannot start until the wide Cube wave
    // has finished. Give the larger producer first choice of clusters.
    if (producer.active_mask == 1)
        return sink.active_mask == 2 && !sink.sync_start && sink.fanin_count > 1 && sink.block_num < producer.block_num;

    // Fill available clusters with a partial MIX before the full wave.
    return producer.active_mask == 7 && producer.barrier_resources_available &&
           producer.block_num < static_cast<int32_t>(clusters) &&
           calendar_barrier_kind(sink, clusters) == CalendarBarrierKind::Mix;
}

// When a small Vector branch and a larger Cube branch share their
// input and rejoin, the narrow Vector need not reserve the very first
// lanes ahead of the other Vector users of that input.
inline bool can_shift_vector_arm(const std::vector<TaskInput> &tasks, const TaskInput &arm, const TaskInput &join) {
    const auto ordinary = [](const TaskInput &t) {
        return !t.inline_completed && !t.sync_start && !t.has_predicate && t.can_move_between_phases();
    };
    if (arm.active_mask != 2 || arm.fanin_count != 1 || join.active_mask != 2 || join.fanin_count < 2 ||
        arm.block_num >= join.block_num || !ordinary(arm) || !ordinary(join))
        return false;
    for (int32_t i = 0; i < join.fanin_count; ++i) {
        const auto &peer = tasks[join.fanin_ids[i]];
        if (peer.active_mask == 1 && peer.fanin_count == 1 && peer.fanin_ids[0] == arm.fanin_ids[0] &&
            peer.block_num > arm.block_num && ordinary(peer))
            return true;
    }
    return false;
}

// A wide Vector and its narrow siblings can overflow one wave.
// If the siblings feed only later joins with the wide branch, place
// them alongside its next (smaller) wave instead. The nominal tick
// only chooses lanes. It adds neither a dependency nor a device wait.
inline void pack_vector_siblings(
    const std::vector<TaskInput> &tasks, const std::vector<std::vector<uint32_t>> &successors,
    const std::vector<uint32_t> &group, uint32_t capacity, std::vector<uint64_t> &slack
) {
    const auto vector_call = [&](uint32_t t) {
        const auto &v = tasks[t];
        return v.active_mask == 2 && !v.sync_start && !v.inline_completed && !v.has_predicate &&
               v.can_move_between_phases() && static_cast<uint32_t>(v.block_num) <= capacity;
    };
    const auto head = std::find_if(group.begin(), group.end(), [&](uint32_t t) {
        return vector_call(t) && static_cast<uint32_t>(tasks[t].block_num) > capacity / 2 && successors[t].size() > 1;
    });
    if (head == group.end()) return;
    const auto &next = successors[*head];
    uint64_t remaining = 0;
    for (auto t : next)
        if (vector_call(t) && tasks[t].fanin_count == 1) remaining += tasks[t].block_num;
    if (!remaining || remaining >= static_cast<uint32_t>(tasks[*head].block_num)) return;
    const auto dependent_tail = [&](uint32_t t) {
        if (!vector_call(t) || successors[t].size() != 1) return false;
        const auto &consumer = tasks[successors[t].front()];
        return consumer.can_move_between_phases() && !consumer.has_predicate &&
               std::find(consumer.fanin_ids, consumer.fanin_ids + consumer.fanin_count, static_cast<int32_t>(*head)) !=
                   consumer.fanin_ids + consumer.fanin_count;
    };
    uint64_t width = 0;
    std::vector<uint32_t> tails;
    for (auto t : group) {
        if (!dependent_tail(t)) continue;
        width += tasks[t].block_num;
        if (width + remaining > capacity) return;
        tails.push_back(t);
    }
    if (width + tasks[*head].block_num <= capacity) return;
    for (auto t : tails)
        slack[t] = 1;
}

// Two full Cube waves cannot run together. On an unmeasured calendar
// an independent Vector producer can otherwise send the later wave
// ahead of unrelated MIX work. Stage its input alongside the earlier
// Cube and leave its Vector consumers free to overlap the second one.
inline void pipeline_cube_waves(
    const std::vector<TaskInput> &tasks, uint32_t clusters, std::vector<std::vector<uint32_t>> &successors,
    std::vector<uint32_t> &prerequisites, std::vector<uint64_t> &priority
) {
    const auto movable = [](const TaskInput &task) {
        return !task.inline_completed && !task.sync_start && !task.has_predicate && task.can_move_between_phases();
    };
    int32_t previous = -1;
    uint32_t previous_width = 0;
    for (uint32_t id = 0; id < tasks.size(); ++id) {
        const auto &cube = tasks[id];
        if (calendar_barrier_kind(cube, clusters) != CalendarBarrierKind::Cube) continue;
        const int32_t anchor = previous;
        previous = -1;
        if (!movable(cube) || cube.fanin_count != 1 || successors[id].size() != 1) continue;
        const auto input = cube.fanin_ids[0];
        const auto &prep = tasks[input];
        const auto &reader = tasks[successors[id].front()];
        if (prep.active_mask != 2 || successors[input].size() != 1 || !movable(prep) || reader.active_mask != 2 ||
            reader.fanin_count != 1 || !movable(reader))
            continue;
        const uint32_t live = previous_width;
        previous = input;
        previous_width = reader.block_num;
        // Only order independent work forward. This is a placement
        // constraint, never an extra runtime dependency or a wait.
        if (anchor < 0 || anchor >= input ||
            (prep.fanin_count && std::any_of(
                                     prep.fanin_ids, prep.fanin_ids + prep.fanin_count,
                                     [anchor](int32_t p) {
                                         return p >= anchor;
                                     }
                                 )))
            continue;
        successors[anchor].push_back(input);
        ++prerequisites[input];

        // In a tie with a full Vector wave, run two consecutive small
        // readers while the earlier Cube output is still being consumed.
        const auto output = successors[id].front();
        if (successors[output].size() != 1) continue;
        const auto tail = successors[output].front();
        const auto &next = tasks[tail];
        if (next.active_mask == 2 && next.fanin_count == 1 && movable(next) &&
            live + static_cast<uint32_t>(std::max(reader.block_num, next.block_num)) <= 2 * clusters) {
            priority[output] = std::max<uint64_t>(priority[output], 1);
            priority[tail] = std::max<uint64_t>(priority[tail], 1);
        }
    }
}

// When two full Vector waves follow the same MIX, keep the one feeding
// a nearby MIX adjacent to it. A branch with multiple later users can
// use the Vector capacity beside the next fork of pure Cube work. This
// ordering affects placement only and leaves the data graph intact.
inline void schedule_vector_branches(
    const std::vector<TaskInput> &tasks, uint32_t clusters, std::vector<std::vector<uint32_t>> &successors,
    std::vector<uint32_t> &prerequisites, bool forward_only
) {
    const auto movable = [](const TaskInput &task) {
        return !task.inline_completed && !task.sync_start && !task.has_predicate && task.can_move_between_phases() &&
               task.barrier_resources_available;
    };
    const uint32_t limit = static_cast<uint32_t>(tasks.size());
    std::vector<uint32_t> fork_after(limit, limit);
    uint32_t fork = limit;
    for (uint32_t i = limit; i-- > 0;) {
        fork_after[i] = fork;
        const auto &source = tasks[i];
        if (!movable(source) || source.active_mask != 2 || source.block_num > static_cast<int32_t>(clusters) ||
            source.fanin_count != 1 || tasks[source.fanin_ids[0]].active_mask != 2)
            continue;
        uint32_t arms = 0;
        uint64_t width = 0;
        for (auto v : successors[i]) {
            const auto &child = tasks[v];
            if (!movable(child) || child.active_mask != 1 || child.fanin_count != 1) continue;
            ++arms;
            width += child.block_num;
        }
        if (arms >= 2 && width <= clusters) fork = i;
    }
    std::vector<uint32_t> first_mix(limit, limit);
    std::vector<bool> reserved(limit);
    for (uint32_t i = 0; i < limit; ++i) {
        const auto &v = tasks[i];
        if (!movable(v) || calendar_barrier_kind(v, clusters) != CalendarBarrierKind::Vector || successors[i].empty())
            continue;
        for (int32_t e = 0; e < v.fanin_count; ++e) {
            const int32_t p = v.fanin_ids[e];
            if (calendar_barrier_kind(tasks[p], clusters) != CalendarBarrierKind::Mix) continue;
            const auto first = successors[i].front();
            const auto active = first_mix[p];
            if (tasks[first].is_mix && first_mix[p] == limit) first_mix[p] = first;
            if (active == limit || active <= i || successors[i].size() < 2) continue;
            const auto slot = fork_after[active];
            // No user of this branch can reach the proposed fork. Use
            // each fork once and leave the original fan-in arrays intact.
            if (slot >= first || reserved[slot] || (forward_only && slot >= i)) continue;
            reserved[slot] = true;
            successors[slot].push_back(i);
            ++prerequisites[i];
            break;
        }
    }
}

// The tail of a Cube branch can run on an idle Vector in a
// partial MIX after its full-width predecessor. These
// ordering edges affect placement only. They never become data waits.
inline void place_vector_tails(
    const std::vector<TaskInput> &tasks, uint32_t clusters, std::vector<std::vector<uint32_t>> &successors,
    std::vector<uint32_t> &prerequisites, bool forward_only
) {
    struct Wave {
        uint32_t partial{0};
        uint32_t full{0};
        uint32_t free_vectors{0};
    };
    // A partial wave always has a predecessor. Index zero is unambiguous.
    std::vector<Wave> waves(tasks.size());
    const auto eligible = [](const TaskInput &t) {
        return !t.inline_completed && !t.sync_start && !t.has_predicate && t.can_move_between_phases() &&
               t.barrier_resources_available;
    };
    for (uint32_t t = 0; t < tasks.size(); ++t) {
        const auto &task = tasks[t];
        if (task.inline_completed) continue;
        uint32_t previous = 0;
        int32_t full = -1;
        for (int32_t i = 0; i < task.fanin_count; ++i) {
            const auto p = task.fanin_ids[i];
            previous = std::max(previous, waves[p].partial);
            // A competing full wave can consume the proposed free lanes.
            if (calendar_barrier_kind(tasks[p], clusters) != CalendarBarrierKind::None) full = std::max(full, p);
        }
        waves[t].partial = previous;
        if (full < 0 || !eligible(task) || !eligible(tasks[full]) || task.active_mask != 7 ||
            tasks[full].active_mask != 7 || task.block_num >= static_cast<int32_t>(clusters))
            continue;
        waves[t] = {
            t, static_cast<uint32_t>(full),
            PLATFORM_AIV_CORES_PER_BLOCKDIM * (clusters - static_cast<uint32_t>(task.block_num))
        };
    }
    for (uint32_t id = 0; id < tasks.size(); ++id) {
        const auto &tail = tasks[id];
        if (tail.active_mask != 2 || !eligible(tail) || successors[id].empty()) continue;
        const auto first_use = successors[id].front();
        const auto partial = waves[first_use].partial;
        if (partial >= first_use || waves[id].partial >= partial) continue;
        auto &wave = waves[partial];
        const auto width = static_cast<uint32_t>(tail.block_num);
        if (width > wave.free_vectors || (forward_only && wave.full >= id)) continue;
        bool cube = false;
        for (int32_t i = 0; i < tail.fanin_count; ++i) {
            const auto &input = tasks[tail.fanin_ids[i]];
            if (input.active_mask == 1 && eligible(input)) cube = true;
        }
        if (!cube) continue;
        // Real users are ordered by task ID. Each is strictly later than
        // the partial wave, so the tail cannot feed either MIX. Added
        // edges can only lead back to a later full wave.
        wave.free_vectors -= width;
        successors[wave.full].push_back(id);
        ++prerequisites[id];
    }
}

inline bool pack_rows(const PlacementState &state, uint32_t row_count, CalendarPlan &result) {
    if (uint64_t{row_count} * sizeof(CalendarExecutionRow) + state.joins.size() * sizeof(CalendarLocalJoin) >
        UINT32_MAX)
        return false;

    result.logical_row_by_packed.reserve(row_count);
    result.rows.reserve(row_count);
    result.indices.reserve(state.workers.size() + 1);
    for (const auto &lane : state.workers) {
        result.indices.push_back(static_cast<uint32_t>(result.rows.size()));
        for (const auto &row : lane) {
            result.rows.push_back(row.row);
            result.logical_row_by_packed.push_back(row.logical);
        }
    }
    if (result.rows.size() != row_count) return false;
    result.indices.push_back(row_count);
    result.joins = state.joins;
    return true;
}

inline bool
pack(const PlacementState &state, const std::vector<TaskInput> &tasks, uint32_t row_count, CalendarPlan *out) {
    CalendarPlan result;
    if (!pack_rows(state, row_count, result) ||
        !range_calendar_detail::plan_calendar_waits(
            tasks, result.rows, result.indices, result.joins.size(), result.waits
        ))
        return false;
    *out = std::move(result);
    return true;
}

inline bool valid_calendar_indices(const CalendarPlan &plan, uint32_t workers) {
    return plan.indices.size() == workers + 1 && !plan.rows.empty() && plan.indices.front() == 0 &&
           plan.indices.back() == plan.rows.size() && std::is_sorted(plan.indices.begin(), plan.indices.end());
}

inline bool validate_calendar_layout(
    const std::vector<TaskInput> &tasks, uint32_t cluster_count, const Shape &shape, const CalendarPlan &plan
) {
    const auto &indices = plan.indices;
    const auto &rows = plan.rows;
    const auto &joins = plan.joins;
    const uint32_t workers = cluster_count * lane_count;
    if (!valid_calendar_indices(plan, workers) || rows.size() != shape.row_count || joins.size() > rows.size() ||
        plan.logical_row_by_packed.size() != rows.size())
        return false;

    std::vector<bool> seen(shape.row_count, false);
    uint32_t joined_rows = 0;
    for (uint32_t worker = 0; worker < workers; ++worker) {
        const uint32_t lane = worker_lane(cluster_count, worker);
        const uint32_t cluster = worker_cluster(cluster_count, worker);
        for (uint32_t i = indices[worker]; i < indices[worker + 1]; ++i) {
            const auto &row = rows[i];
            const auto id = static_cast<uint32_t>(percounter_order_task_id(row.entry));
            const auto block = static_cast<uint32_t>(percounter_order_block_idx(row.entry));
            if (id >= tasks.size()) return false;
            const auto &task = tasks[id];
            const auto &s = shape.tasks[id];
            const uint32_t role = calendar_logical_role(s.role_mask, lane);
            if (task.inline_completed || block >= static_cast<uint32_t>(task.block_num) ||
                percounter_order_block_num(row.entry) != task.block_num || (s.role_mask & (1U << role)) == 0)
                return false;
            const uint32_t logical = logical_row(s, block, role);
            if (plan.logical_row_by_packed[i] != logical || seen[logical]) return false;
            seen[logical] = true;
            if (task.is_mix) {
                ++joined_rows;
                // Uniqueness guarantees one row per active role. The lowest
                // active lane checks every sibling's entry, join and ordinal.
                if (task.active_mask & ((1U << lane) - 1U)) continue;
                if (row.local_join >= joins.size()) return false;
                const auto &join = joins[row.local_join];
                if (join.arrive[lane] != i - indices[worker] + 1U || join.leader_lane >= lane_count ||
                    (task.active_mask & (1U << join.leader_lane)) == 0)
                    return false;
                for (uint32_t peer = 0; peer < lane_count; ++peer) {
                    const uint32_t ordinal = join.arrive[peer];
                    if ((ordinal != 0) != ((task.active_mask & (1U << peer)) != 0)) return false;
                    if (ordinal == 0 || peer == lane) continue;
                    const uint32_t sibling = worker_index(cluster_count, cluster, peer);
                    if (ordinal > indices[sibling + 1] - indices[sibling]) return false;
                    const auto &target = rows[indices[sibling] + ordinal - 1];
                    if (target.entry != row.entry || target.local_join != row.local_join) return false;
                }
            } else if (row.local_join != CALENDAR_NO_JOIN) {
                return false;
            }
        }
    }
    // The row count equals the logical domain size. Distinct in-range
    // logical indices therefore cover the entire domain.
    return joins.size() <= joined_rows;
}

}  // namespace calendar_detail

enum class CalendarBlockOrder { SUBMISSION, LONGEST_OUTPUT_FIRST };
enum class CalendarPriority { LONGEST_ROW, WORK_AND_WAIT };

inline bool calendar_start_cohort(const TaskInput &task) {
    return task.is_mix && task.sync_start && !task.inline_completed;
}

inline bool calendar_has_start_cohorts(const std::vector<TaskInput> &tasks) {
    return std::any_of(tasks.begin(), tasks.end(), calendar_start_cohort);
}

inline bool calendar_can_split_mix(const TaskInput &task, CalendarBarrierKind kind) {
    return kind == CalendarBarrierKind::Mix && task.block_num > 1 && !task.sync_start && !task.may_defer &&
           !task.inline_completed;
}

struct CalendarPlacementOptions {
    CalendarBlockOrder block_order{CalendarBlockOrder::SUBMISSION};
    uint64_t priority_window_cycles{0};
    CalendarPriority ranking{CalendarPriority::LONGEST_ROW};
    bool fill_wait_gaps{false};
    uint32_t independent_vector_batches{1};
    bool independent_mix_blocks{false};
    uint64_t side_branch_window{0};
    bool stable_mix_blocks{false};
    bool reserve_mix_cohort_start{false};
    bool record_batches{false};
    bool defer_row_assignments{false};
    // Lazily populated on the first resource-bearing candidate of an immutable phase.
    CalendarResourceIndex *resource_index{nullptr};
};

struct CalendarPriorityCosts {
    uint64_t row_cycles{0};
    uint64_t observation_cycles{0};
    uint64_t credit_cycles{0};
};

inline bool calendar_placement_costs(
    const std::vector<TaskInput> &tasks, uint32_t clusters, const std::vector<CalendarRowCost> &samples,
    const CalendarPriorityCosts &overhead, std::vector<CalendarRowCost> *result
) {
    calendar_detail::Shape shape;
    if (samples.empty() || !calendar_detail::describe(tasks, clusters, samples, &shape)) return false;
    *result = samples;
    for (uint32_t id = 0; id < tasks.size(); ++id) {
        const auto &task = tasks[id];
        const auto &s = shape.tasks[id];
        if (s.role_count == 0) continue;
        uint64_t fanins = 0;
        for (int32_t i = 0; i < task.fanin_count; ++i)
            fanins += !tasks[task.fanin_ids[i]].inline_completed;
        const bool summarizes =
            fanins >= 2 && !task.is_mix && !task.sync_start && task.block_num >= 2 &&
            fanins <= CALENDAR_FANIN_TASKS_PER_LANE * std::min(static_cast<uint32_t>(task.block_num), 2U * clusters);
        const uint64_t probes = summarizes ? (fanins + task.block_num - 1) / task.block_num : fanins;
        if (overhead.row_cycles > UINT64_MAX - overhead.observation_cycles ||
            (probes != 0 &&
             overhead.credit_cycles > (UINT64_MAX - overhead.row_cycles - overhead.observation_cycles) / probes))
            return false;
        // Use local row and observation work to build the order. The complete
        // wait plan is subsequently scored using the original kernel samples.
        const auto delay =
            overhead.row_cycles + (fanins == 0 ? 0 : overhead.observation_cycles) + probes * overhead.credit_cycles;
        const auto row_count = static_cast<uint32_t>(task.block_num) * s.role_count;
        for (uint32_t row = s.first_row; row < s.first_row + row_count; ++row) {
            auto &cost = (*result)[row];
            if (cost.occupancy_cycles > UINT64_MAX - delay) return false;
            cost.occupancy_cycles += delay;
        }
    }
    return true;
}

inline bool build_static_calendar(
    const std::vector<TaskInput> &tasks, uint32_t cluster_count, const std::vector<CalendarRowCost> &costs,
    CalendarPlan *out, const CalendarPlacementOptions &options = {}
) {
    CalendarPlanningObserver::record(&CalendarPlanningStats::search);
    using namespace calendar_detail;
    Shape shape;
    if (out == nullptr || !describe(tasks, cluster_count, costs, &shape)) return false;

    std::vector<std::vector<uint32_t>> successors(tasks.size());
    std::vector<uint32_t> prerequisites(tasks.size(), 0);
    size_t cube_rows = 0, join_count = 0;
    uint64_t ordering_edges = 0;
    std::vector<uint32_t> next_block(tasks.size(), 0);
    std::vector<uint64_t> priority(tasks.size(), 0);
    std::vector<uint64_t> data_ready(tasks.size(), 0), task_complete(tasks.size(), 0);
    for (uint32_t id = 0; id < tasks.size(); ++id) {
        const auto &task = tasks[id];
        if (task.inline_completed) continue;
        if (task.active_mask & 1U) cube_rows += task.block_num;
        if (task.is_mix) join_count += task.block_num;
        for (int32_t edge = 0; edge < task.fanin_count; ++edge) {
            const auto dep = static_cast<uint32_t>(task.fanin_ids[edge]);
            if (tasks[dep].inline_completed) continue;
            successors[dep].push_back(id);
            ++prerequisites[id];
        }
        ordering_edges += prerequisites[id];
    }
    // Use bottom-level ranks only with measured costs.
    if (!costs.empty()) {
        for (size_t id = tasks.size(); id-- > 0;) {
            for (uint32_t child : successors[id])
                priority[id] = std::max(priority[id], priority[child]);
            const auto &s = shape.tasks[id];
            uint64_t duration = s.longest_output_latency;
            if (options.ranking == CalendarPriority::WORK_AND_WAIT && s.role_count != 0) {
                const auto &task = tasks[id];
                const uint32_t capacity = (s.role_mask == 2U || s.role_mask == 4U) ? 2U * cluster_count : cluster_count;
                for (uint32_t role = 0; role < s.role_count; ++role) {
                    uint64_t work = 0;
                    for (uint32_t block = 0; block < static_cast<uint32_t>(task.block_num); ++block) {
                        const auto row = s.first_row + block * s.role_count + role;
                        work += costs[row].occupancy_cycles;
                    }
                    const auto minimum = work / capacity + (work % capacity != 0);
                    duration = std::max(duration, minimum);
                }
            }
            priority[id] += duration;
        }
    }

    std::vector<uint64_t> slack(tasks.size(), 0);
    if (options.side_branch_window != 0 && !costs.empty()) {
        // The dependency estimates and placement remain bounded even if each
        // task uses the full window. Placement can change without adding device waits.
        uint64_t serialized_cycles = 0;
        for (const auto &cost : costs)
            serialized_cycles += cost.output_latency();
        if (options.side_branch_window > (UINT64_MAX - serialized_cycles) / tasks.size()) return false;

        std::vector<uint64_t> finish(tasks.size(), 0);
        for (uint32_t id = 0; id < tasks.size(); ++id) {
            finish[id] += shape.tasks[id].longest_output_latency;
            for (const auto next : successors[id])
                finish[next] = std::max(finish[next], finish[id]);
        }
        for (uint32_t id = 0; id < tasks.size(); ++id) {
            if (successors[id].size() != 1 || tasks[id].has_predicate || tasks[id].may_defer) continue;
            const auto &child = tasks[successors[id].front()];
            uint64_t latest_input = finish[id];
            for (int32_t edge = 0; edge < child.fanin_count; ++edge)
                latest_input = std::max(latest_input, finish[child.fanin_ids[edge]]);
            const auto margin = latest_input - finish[id];
            // Keep the extra delay bounded and leave at least half of the estimated slack untouched.
            if (margin / 2 >= options.side_branch_window) slack[id] = options.side_branch_window;
        }
    }

    if (costs.empty()) {
        for (uint32_t id = 0; id < tasks.size(); ++id) {
            // Place a shared Vector input before competing full MIX
            // waves take every cluster. No dependency is added.
            if (successors[id].size() > 1 && tasks[id].active_mask == 2 && !tasks[id].sync_start &&
                tasks[id].can_move_between_phases() && !tasks[id].has_predicate &&
                std::all_of(successors[id].begin(), successors[id].end(), [&](uint32_t child) {
                    return tasks[child].can_move_between_phases() &&
                           calendar_barrier_kind(tasks[child], cluster_count) == CalendarBarrierKind::Mix;
                }))
                priority[id] = 1;
            if (successors[id].size() != 1) continue;
            const auto &sink = tasks[successors[id].front()];
            if (prefer_ready_branch(tasks[id], sink, cluster_count)) priority[id] = 1;
            // One nominal slot changes placement only. It adds no device wait.
            if (can_shift_vector_arm(tasks, tasks[id], sink)) slack[id] = 1;
        }
        // When a Vector feeds several MIX branches and a parallel
        // Cube wave that together fill the clusters, leave early Vector
        // positions for their readers. A side join with an earlier Cube
        // can instead overlap the next partial MIX.
        for (uint32_t parent = 0; parent < tasks.size(); ++parent) {
            if (tasks[parent].active_mask != 2 || tasks[parent].fanin_count != 1 ||
                !tasks[parent].can_move_between_phases())
                continue;
            uint64_t occupied = 0;
            uint32_t mixes = 0, cubes = 0;
            for (auto child : successors[parent]) {
                const auto &t = tasks[child];
                if (!(t.active_mask & 1U) || t.fanin_count != 1 || t.sync_start || !t.can_move_between_phases() ||
                    t.has_predicate)
                    continue;
                mixes += t.active_mask == 7;
                cubes += t.active_mask == 1;
                occupied += t.block_num;
            }
            if (mixes < 2 || !cubes || occupied != cluster_count) continue;
            for (auto child : successors[parent]) {
                const auto &tail = tasks[child];
                if (tail.active_mask != 2 || tail.block_num >= tasks[parent].block_num || tail.sync_start ||
                    !tail.can_move_between_phases() || tail.has_predicate)
                    continue;
                for (int32_t j = 0; j < tail.fanin_count; ++j) {
                    const auto &sibling = tasks[tail.fanin_ids[j]];
                    if (sibling.active_mask == 1 && sibling.fanin_count == 1 &&
                        sibling.fanin_ids[0] == tasks[parent].fanin_ids[0])
                        slack[child] = 1;
                }
            }
        }
        // A group of parallel Vector branches with narrow tails can fit
        // together. Keep a full wave together before inserting unrelated
        // work between these producers and their short consumers.
        for (const auto &group : successors) {
            if (group.size() < 2) continue;
            pack_vector_siblings(tasks, successors, group, PLATFORM_AIV_CORES_PER_BLOCKDIM * cluster_count, slack);
            // When sibling Cube waves fit together, give the first
            // available clusters to the one feeding a serial Vector
            // tail. The tail has no spare block to hide late starts.
            const auto cube_tail = [&](uint32_t t) {
                const auto &cube = tasks[t];
                if (cube.active_mask != 1 || cube.block_num < 2 || cube.sync_start || cube.has_predicate ||
                    cube.may_defer || cube.fanin_count != 1 || successors[t].size() != 1)
                    return 0;
                const auto &tail = tasks[successors[t].front()];
                if (tail.active_mask != 2 || tail.fanin_count != 1 || tail.sync_start || tail.has_predicate ||
                    tail.may_defer)
                    return 0;
                return tail.block_num;
            };
            uint64_t cubes = 0;
            bool parallel_tail = false;
            for (auto t : group) {
                const auto width = cube_tail(t);
                if (width > 0) cubes += tasks[t].block_num;
                if (width > 1) parallel_tail = true;
            }
            if (parallel_tail && cubes <= cluster_count) {
                for (auto t : group)
                    if (cube_tail(t) == 1) priority[t] = 1;
            }
            const auto shrink = [&](uint32_t t) {
                const auto &wide = tasks[t];
                if (wide.active_mask != 2 || wide.sync_start || wide.has_predicate || wide.may_defer ||
                    successors[t].size() != 1 || wide.block_num > static_cast<int32_t>(cluster_count))
                    return false;
                const auto &tail = tasks[successors[t].front()];
                return tail.active_mask == 2 && !tail.sync_start && !tail.has_predicate && !tail.may_defer &&
                       tail.block_num < wide.block_num;
            };
            uint64_t blocks = 0;
            for (auto t : group)
                if (shrink(t)) blocks += tasks[t].block_num;
            if (blocks < PLATFORM_AIV_CORES_PER_BLOCKDIM * cluster_count) continue;
            for (auto t : group) {
                if (!shrink(t)) continue;
                priority[t] = 2;
                auto &tail_priority = priority[successors[t].front()];
                if (!tail_priority) tail_priority = 1;
            }
        }
    }

    std::vector<std::vector<std::pair<uint64_t, uint32_t>>> block_order;
    if (!costs.empty() && options.block_order == CalendarBlockOrder::LONGEST_OUTPUT_FIRST) {
        block_order.resize(tasks.size());
        for (uint32_t id = 0; id < tasks.size(); ++id) {
            const auto &task = tasks[id];
            const auto &s = shape.tasks[id];
            if (task.inline_completed || task.sync_start || task.block_num < 2) continue;
            auto &blocks = block_order[id];
            blocks.reserve(static_cast<size_t>(task.block_num));
            for (uint32_t block = 0; block < static_cast<uint32_t>(task.block_num); ++block) {
                uint64_t latency = 0;
                for (uint32_t role = 0; role < s.role_count; ++role) {
                    const uint32_t row = s.first_row + block * s.role_count + role;
                    latency = std::max(latency, costs[row].output_latency());
                }
                blocks.emplace_back(latency, block);
            }
            std::sort(blocks.begin(), blocks.end(), [](const auto &a, const auto &b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
        }
    }

    if (costs.empty()) {
        schedule_vector_branches(tasks, cluster_count, successors, prerequisites, shape.has_resources);
        place_vector_tails(tasks, cluster_count, successors, prerequisites, shape.has_resources);
        pipeline_cube_waves(tasks, cluster_count, successors, prerequisites, priority);
    }

    CalendarPlacementBatches batches;
    if (costs.empty() && (shape.has_resources || options.record_batches)) batches.prepare(tasks.size());
    CalendarResourceIndex local_index;
    const CalendarResourceIndex *index = nullptr;
    std::optional<ResourcePlacement> resources;
    if (shape.has_resources) {
        auto *shared = options.resource_index ? options.resource_index : &local_index;
        if (!shared->tasks && !calendar_resource_index(tasks, shared)) return false;
        index = shared;
        if (index->tasks != tasks.data() || index->slots.size() != tasks.size()) return false;
        for (const auto &node : index->nodes)
            prerequisites[node.task] += tasks[node.task].resource_count;
        if (!costs.empty()) resources.emplace(tasks, *index, cluster_count, shape.row_count, ordering_edges);
    }

    // Tasks in each class have the same earliest available placement time.
    // Full-width synchronized MIX cohorts get their own class when reservation
    // is enabled so ordinary MIX waves in the same resource class cannot hide them.
    struct ReadyKey {
        uint32_t mask{0};
        uint32_t width{0};
        bool reserved_mix_cohort{false};

        bool operator<(const ReadyKey &other) const {
            return std::tie(mask, width, reserved_mix_cohort) <
                   std::tie(other.mask, other.width, other.reserved_mix_cohort);
        }
    };
    std::map<ReadyKey, ReadyTasks> ready;
    const auto add_ready = [&](uint32_t id) {
        const auto &task = tasks[id];
        const auto kind = calendar_barrier_kind(task, cluster_count);
        const auto blocks = static_cast<uint32_t>(task.block_num);
        // An unprofiled placement can keep a single wave on distinct lanes
        // without promising a synchronized start to the runtime.
        const auto capacity = !task.is_mix && task.core_type_index == 1 ? 2U * cluster_count : cluster_count;
        const bool one_wave = costs.empty() && !task.has_predicate && !task.may_defer && blocks <= capacity;
        uint32_t width = task.sync_start || one_wave || kind != CalendarBarrierKind::None ? blocks : 1U;
        // Width counts blocks. Each MIX block still occupies all its roles on one cluster.
        // The image builder derives whole-wave barriers from the resulting layout.
        if (options.independent_mix_blocks && !costs.empty() && calendar_can_split_mix(task, kind)) width = 1;
        if (options.independent_vector_batches > 1 && kind == CalendarBarrierKind::Vector && !task.sync_start &&
            !task.has_predicate && !task.may_defer && blocks % options.independent_vector_batches == 0) {
            width = blocks / options.independent_vector_batches;
        }
        width = std::min(width, blocks - next_block[id]);
        const uint32_t mask = shape.tasks[id].role_mask;
        const bool reserved_mix =
            options.reserve_mix_cohort_start && mask == 7U && width == cluster_count && calendar_start_cohort(task);
        const uint64_t ready_time = reserved_mix ? data_ready[id] : data_ready[id] + slack[id];
        ready[{mask, width, reserved_mix}].future.push({id, ready_time, priority[id]});
    };
    // Resource edges transmit readiness once in measured placement and
    // placement completion once in cold placement. Neither adds a data delay.
    std::vector<uint32_t> newly_ready;
    const auto activate = [&](uint32_t id) {
        add_ready(id);
        if (!resources) return;
        const auto *node = index->find(id);
        if (!node || node->children.empty()) return;
        newly_ready.clear();
        newly_ready.push_back(id);
        for (size_t i = 0; i < newly_ready.size(); ++i) {
            const auto parent = newly_ready[i];
            for (auto child : index->find(parent)->children) {
                data_ready[child] = std::max(data_ready[child], data_ready[parent]);
                if (--prerequisites[child] == 0) {
                    add_ready(child);
                    newly_ready.push_back(child);
                }
            }
        }
    };
    const auto release_successors = [&](uint32_t id) {
        for (uint32_t successor : successors[id]) {
            data_ready[successor] = std::max(data_ready[successor], task_complete[id]);
            if (--prerequisites[successor] == 0) activate(successor);
        }
        if (resources) return resources->placed(id, add_ready);
        if (const auto *node = index ? index->find(id) : nullptr) {
            for (auto child : node->children)
                if (--prerequisites[child] == 0) add_ready(child);
        }
        return true;
    };
    for (uint32_t id = 0; id < tasks.size(); ++id)
        if (!tasks[id].inline_completed && prerequisites[id] == 0 && !tasks[id].resource_count) activate(id);

    const auto worker_count = static_cast<size_t>(cluster_count) * lane_count;
    PlacementState state{std::vector<std::vector<PackedRow>>(worker_count), std::vector<uint64_t>(worker_count, 0), {}};
    state.joins.reserve(join_count);
    const size_t vector_count = worker_count - cluster_count;
    const size_t cube_share = (cube_rows + cluster_count - 1) / cluster_count;
    const size_t vector_share = (shape.row_count - cube_rows + vector_count - 1) / vector_count;
    for (size_t worker = 0; worker < worker_count; ++worker)
        state.workers[worker].reserve(worker < cluster_count ? cube_share : vector_share);
    PlacementChoices choices(cluster_count, state.free_at);
    struct GroupCandidate {
        decltype(ready)::iterator group;
        ReadyTask task;
        uint64_t earliest;
    };
    // With no duration samples, equally available Vectors may have
    // retired very different numbers of calls. Prefer the shorter
    // cluster history for tails of a wide MIX, keeping siblings together.
    std::vector<Placement> preferred;
    const auto prefer_shorter_clusters = [&](uint32_t id, uint32_t width) {
        const auto &task = tasks[id];
        if (!costs.empty() || task.active_mask != 2 || width <= 1 || width > cluster_count || task.sync_start ||
            task.has_predicate || task.may_defer)
            return false;
        uint32_t parents = 0;
        for (int32_t edge = 0; edge < task.fanin_count; ++edge) {
            const auto p = task.fanin_ids[edge];
            if (tasks[p].active_mask == 7 && task_complete[p] == data_ready[id] && tasks[p].block_num >= task.block_num)
                ++parents;
        }
        if (parents != 1) return false;

        // Preserve every earlier lane and only reorder the tie that
        // straddles the last selected position. Keep the original order
        // on equal loads, including the two Vectors within a cluster.
        const auto first = choices.begin(task.active_mask);
        const auto cutoff = choices.ready_at(task.active_mask, width);
        auto last = first;
        uint32_t earlier = 0;
        const auto count = PLATFORM_AIV_CORES_PER_BLOCKDIM * cluster_count;
        uint32_t available = 0;
        for (; available < count && last->free_at <= cutoff; ++available, ++last)
            earlier += last->free_at < cutoff;
        if (available == width) return false;
        preferred.assign(first, last);
        const auto load = [&](const Placement &p) {
            const auto v0 = worker_index(cluster_count, p.cluster, 1);
            const auto &lane = state.workers[v0 + (p.mask == 4)];
            if (lane.empty() || tasks[percounter_order_task_id(lane.back().row.entry)].active_mask != 7)
                return std::numeric_limits<size_t>::max();
            return state.workers[v0].size() + state.workers[v0 + 1].size();
        };
        std::stable_sort(preferred.begin() + earlier, preferred.end(), [&](const Placement &a, const Placement &b) {
            return load(a) < load(b);
        });
        return true;
    };

    const auto wave_occupancy = [&](uint32_t id, uint32_t width) {
        const auto &task_shape = shape.tasks[id];
        uint64_t occupancy = 0;
        for (uint32_t i = 0; i < width; ++i) {
            uint32_t block = next_block[id] + i;
            if (!block_order.empty() && !block_order[id].empty()) block = block_order[id][block].second;
            const auto first = task_shape.first_row + block * task_shape.role_count;
            for (uint32_t role = 0; role < task_shape.role_count; ++role)
                occupancy = std::max(occupancy, row_cost(costs, first + role).occupancy_cycles);
        }
        return occupancy;
    };
    std::vector<GroupCandidate> candidates;
    std::vector<Placement> filtered;
    while (!ready.empty()) {
        candidates.clear();
        uint64_t start = UINT64_MAX;
        auto picked = ready.end();
        ReadyTask selected{};
        for (auto group = ready.begin(); group != ready.end(); ++group) {
            const auto [mask, width, reserved_mix] = group->first;
            const uint64_t resource_ready = choices.ready_at(mask, width);
            auto &queue = group->second;
            // Lane availability only advances. A priority window can admit a
            // near-ready task while the dependency still limits its start.
            // Reserved synchronized MIX queues expose the earliest ready cohort
            // without letting a priority window promote a later-ready cohort.
            const uint64_t window = reserved_mix ? 0 : options.priority_window_cycles;
            const uint64_t ready_through = resource_ready + std::min(window, UINT64_MAX - resource_ready);
            while (!queue.future.empty() && queue.future.top().data_ready <= ready_through) {
                queue.available.push(queue.future.top());
                queue.future.pop();
            }
            const auto &candidate = queue.available.empty() ? queue.future.top() : queue.available.top();
            const uint64_t earliest = std::max(candidate.data_ready, resource_ready);
            candidates.push_back({group, candidate, earliest});
        }
        const GroupCandidate *reservation = nullptr;
        if (options.reserve_mix_cohort_start) {
            // A full synchronized MIX uses every lane. Determine the earliest
            // reserved start first, then allow only ready candidates whose
            // occupancy fits before that start to fill idle gaps.
            for (const auto &candidate : candidates) {
                if (!candidate.group->first.reserved_mix_cohort) continue;
                if (reservation == nullptr || candidate.earliest < reservation->earliest) reservation = &candidate;
            }
        }
        const auto fits_before_reservation = [&](const GroupCandidate &candidate) {
            if (reservation == nullptr) return true;
            if (candidate.group->first.reserved_mix_cohort) return false;
            return candidate.earliest < reservation->earliest &&
                   wave_occupancy(candidate.task.id, candidate.group->first.width) <=
                       reservation->earliest - candidate.earliest;
        };
        uint64_t earliest_eligible = UINT64_MAX;
        for (const auto &candidate : candidates) {
            if (fits_before_reservation(candidate)) earliest_eligible = std::min(earliest_eligible, candidate.earliest);
        }
        for (const auto &candidate : candidates) {
            if (!fits_before_reservation(candidate)) continue;
            if (candidate.earliest - earliest_eligible > options.priority_window_cycles) continue;
            if (picked == ready.end() || LowerPriority{}(selected, candidate.task)) {
                start = candidate.earliest;
                picked = candidate.group;
                selected = candidate.task;
            }
        }
        if (picked == ready.end() && reservation != nullptr) {
            start = reservation->earliest;
            picked = reservation->group;
            selected = reservation->task;
        }
        const uint32_t mask = picked->first.mask;
        const uint32_t requested = picked->first.width;
        auto width = requested;
        auto &queue = picked->second;
        const auto pop_selected = [&]() {
            if (queue.available.empty()) queue.future.pop();
            else queue.available.pop();
            if (queue.future.empty() && queue.available.empty()) ready.erase(picked);
        };
        const bool restricted = resources && resources->restricted(selected.id);
        ResourceLanes batch;
        if (restricted) {
            filtered.clear();
            const auto capacity = mask == 2U || mask == 4U ? 2U * cluster_count : cluster_count;
            auto choice = choices.begin(mask);
            for (uint32_t i = 0; i < capacity && filtered.size() < requested; ++i, ++choice) {
                if (choice->free_at > start && resources->pending(selected.id)) break;
                if (resources->probe(selected.id, choice->cluster, choice->mask, batch)) filtered.push_back(*choice);
                if (resources->exhausted()) return false;
            }
            width = static_cast<uint32_t>(filtered.size());
            if (!width || (width < requested && tasks[selected.id].sync_start)) {
                if (!resources->defer(selected.id)) return false;
                pop_selected();
                continue;
            }
            start = std::max(start, filtered.back().free_at);
        }
        const ReadyTask reserved = selected;
        const uint64_t reserved_start = start;
        bool backfilled = false;
        const uint64_t free_at = restricted ? filtered.back().free_at : choices.ready_at(mask, width);
        if (options.fill_wait_gaps && width == requested && start > free_at && !queue.available.empty()) {
            // Inspect a bounded number of the same placement class. They can
            // run before the selected task if all its lanes still meet the
            // original start time.
            std::array<ReadyTask, 4> deferred;
            size_t deferred_count = 0;
            while (deferred_count < deferred.size() && !queue.available.empty()) {
                const auto other = queue.available.top();
                queue.available.pop();
                const uint64_t other_start = std::max(free_at, other.data_ready);
                if (other.id != selected.id && other_start < start) {
                    if (wave_occupancy(other.id, width) <= start - other_start) {
                        // The two batches share exactly these lanes. If both
                        // have resource constraints, avoid a speculative pair.
                        if (resources && resources->restricted(other.id)) {
                            ResourceLanes earlier;
                            auto lane = choices.begin(mask);
                            bool safe = !restricted;
                            for (uint32_t i = 0; safe && i < width; ++i, ++lane)
                                safe = resources->probe(other.id, lane->cluster, lane->mask, earlier);
                            if (resources->exhausted()) return false;
                            if (!safe) {
                                deferred[deferred_count++] = other;
                                continue;
                            }
                            if (!resources->commit(other.id, earlier)) return false;
                        }
                        selected = other;
                        start = other_start;
                        backfilled = true;
                        break;
                    }
                }
                deferred[deferred_count++] = other;
            }
            for (size_t i = 0; i < deferred_count; ++i)
                queue.available.push(deferred[i]);
        }
        const auto place = [&](uint32_t id, uint64_t tick) {
            auto choice = choices.begin(mask);
            const bool reorder = !block_order.empty() && !block_order[id].empty();
            const auto &task = tasks[id];
            // A full MIX cohort owns one block per cluster. Charge the
            // logical block that will actually run when updating availability.
            const bool fixed = options.stable_mix_blocks && task.is_mix && task.sync_start && !task.has_predicate &&
                               !task.may_defer && task.active_mask == 7 &&
                               task.block_num == static_cast<int32_t>(cluster_count);
            const bool ranked = !restricted && !backfilled && prefer_shorter_clusters(id, width);
            for (uint32_t i = 0; i < width; ++i, ++choice) {
                const auto &placement = restricted ? filtered[i] : (ranked ? preferred[i] : *choice);
                const uint32_t index = next_block[id]++;
                const uint32_t block = fixed ? placement.cluster : (reorder ? block_order[id][index].second : index);
                const uint64_t complete =
                    append_block(&state, cluster_count, tasks[id], shape.tasks[id], id, block, placement, tick, costs);
                task_complete[id] = std::max(task_complete[id], complete);
            }
            return next_block[id] == static_cast<uint32_t>(tasks[id].block_num);
        };
        if (restricted && !resources->commit(reserved.id, batch)) return false;
        const auto record = [&](uint32_t id) {
            return batches.record(id, next_block[id], width, static_cast<uint32_t>(tasks[id].block_num));
        };
        if (!batches.empty() && (!record(selected.id) || (backfilled && !record(reserved.id)))) return false;
        const bool selected_done = place(selected.id, start);
        // Commit the reservation on the same placements before allowing a
        // different resource class to compete for any overlapping lane.
        const bool reserved_done = backfilled ? place(reserved.id, reserved_start) : selected_done;
        // A resource reservation can skip the earliest lane. Update the
        // physical lane that was actually used for a single-block batch.
        choices.update(mask, width, restricted ? filtered.front() : *choices.begin(mask));
        const bool resize =
            !reserved_done && (width != requested ||
                               static_cast<uint32_t>(tasks[reserved.id].block_num) - next_block[reserved.id] < width);
        if (reserved_done || resize) pop_selected();
        if (resize) add_ready(reserved.id);
        if (backfilled && !selected_done) add_ready(selected.id);
        if (backfilled && selected_done && !release_successors(selected.id)) return false;
        if (reserved_done && !release_successors(reserved.id)) return false;
    }

    // Only the default static outer seed goes straight into barrier planning. Placement
    // order already witnesses acyclicity: all producer blocks precede release_successors,
    // each lane is append-only and a synchronized wave uses distinct lanes in one place()
    // call. All roles of a MIX block share that placement. Repacked plans still need the
    // event sort, as does the final wait plan after barriers change the joins.
    if (options.defer_row_assignments && costs.empty() && !shape.has_resources && !options.fill_wait_gaps) {
        using namespace range_calendar_detail;
        CalendarPlan seed;
        if (!pack_rows(state, shape.row_count, seed)) return false;
        CalendarWaitEvents events(seed.rows, seed.joins.size(), tasks.size());
        if (!events.index_rows(tasks)) return false;
        if (events.supports_prefixes(worker_count) && !events.has_controls) {
            CalendarPlanningObserver::record(&CalendarPlanningStats::waits);
            std::vector<uint64_t> covered;
            if (!calendar_transitive_waits(tasks, covered)) return false;
            const CalendarWaitChains chains(tasks);
            const auto needs_done = [&](size_t task, size_t pred) {
                return calendar_needs_done(tasks, chains, covered, task, pred);
            };
            seed.waits.barrier_input_rows = seed.rows.size();
            seed.waits.task_fanins.resize(tasks.size());
            collect_calendar_fanins(tasks, events, true, needs_done, seed.waits);
        } else if (!plan_calendar_waits(tasks, seed.rows, seed.indices, seed.joins.size(), seed.waits)) {
            return false;
        }
        *out = std::move(seed);
    } else if (!pack(state, tasks, shape.row_count, out)) {
        return false;
    }
    out->batches = std::move(batches);
    return true;
}

struct CalendarReplay {
    uint64_t zero_cycles{0};
    uint64_t gap_cycles{0};
};

struct CalendarCohortWindow {
    uint64_t start{0};
    uint64_t ready_to_start{0};
    uint64_t completion{0};
};

struct CalendarCohortRejection {
    const char *reason;
    size_t task;
};

std::optional<CalendarReplay> evaluate_static_calendar(
    const std::vector<TaskInput> &tasks, uint32_t cluster_count, const CalendarPlan &plan,
    const std::vector<CalendarRowCost> &costs, uint64_t launch_gap_cycles = 0,
    std::vector<CalendarCohortWindow> *cohorts = nullptr
);

std::optional<CalendarCohortRejection> check_calendar_cohort_start(
    const std::vector<TaskInput> &tasks, const std::vector<CalendarCohortWindow> &seed,
    const std::vector<CalendarCohortWindow> &candidate
);

}  // namespace simpler::percounter
