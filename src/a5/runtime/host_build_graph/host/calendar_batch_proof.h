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
#include <cstdint>
#include <numeric>
#include <vector>

#include "calendar_image.h"
#include "calendar_plan.h"
#include "calendar_template.h"
#include "common/unified_log.h"

namespace simpler::percounter::range_calendar_detail {

// Batch numbers order committed rows, never device starts. Check each
// synchronization in the gap between the rows that actually encode it.
class CalendarBatchProof {
    struct Generation {
        uint32_t lower{0};
        uint32_t upper{UINT32_MAX};
        uint32_t first_relay{UINT32_MAX};
        uint32_t first_return{UINT32_MAX};
        uint32_t last_return{0};
        uint32_t return_mask{0};
        uint32_t collectors{0};
        uint32_t cube{UINT32_MAX};
        uint32_t participant{UINT32_MAX};
        uint32_t release{0};
        uint32_t complete{0};
    };

    struct Relay {
        uint32_t target;
        uint32_t sender;
        uint32_t slot;
        uint32_t batch;
        uint32_t cluster;
        bool collect;
    };

    struct RoundBounds {
        uint64_t publication{UINT64_MAX};
        uint64_t fused{UINT64_MAX};
        uint32_t wait{0};
    };

    const std::vector<TaskInput> &tasks_;
    const CalendarPlacementBatches &batches_;
    const RangeCalendarTemplate &layout_;
    const uint32_t clusters_;
    std::vector<Generation> generations_;
    std::vector<std::pair<uint32_t, uint32_t>> exits_;
    std::vector<std::array<uint32_t, 3>> slots_;
    std::vector<Relay> relays_;
    std::vector<uint32_t> finish_;
    std::vector<uint32_t> component_;

    static bool unproven(const char *reason, uint32_t id) {
        LOG_ERROR("A5 calendar cold proof UNPROVEN: %s, index=%u", reason, id);
        return false;
    }

    uint32_t task(uint32_t row) const { return percounter_order_task_id(layout_.rows[row].entry); }

    uint32_t position(uint32_t row) const {
        return batches_.get(task(row), percounter_order_block_idx(layout_.rows[row].entry));
    }

    // Only phases containing uncertain rows need connectivity. Separate
    // lanes without a common dependency or rendezvous stay independent.
    uint32_t root(uint32_t id) {
        while (id != component_[id]) {
            component_[id] = component_[component_[id]];
            id = component_[id];
        }
        return id;
    }

    void connect(uint32_t a, uint32_t b) {
        if (!component_.empty()) component_[root(a)] = root(b);
    }

    bool observe_partial(uint32_t worker, uint32_t row, uint32_t q, const std::array<uint32_t, 3> &slots) {
        slots_[row] = slots;
        const auto &part = layout_.partial[row];
        const bool cube = worker < clusters_;
        if (part.relay_token) {
            const uint32_t cluster = calendar_detail::worker_cluster(clusters_, worker);
            const auto sender = calendar_detail::worker_index(clusters_, cluster, cube ? 1U : 0U);
            const auto slot = part.relay_token >> CALENDAR_RELAY_SLOT_SHIFT;
            const auto ordinal = part.relay_token & ((1U << CALENDAR_RELAY_SLOT_SHIFT) - 1);
            const auto first = layout_.indexes[sender];
            if (slot > CALENDAR_RELAY_EXIT_SLOT || (!cube && slot != CALENDAR_RELAY_EXIT_SLOT) || ordinal == 0 ||
                ordinal > layout_.indexes[sender + 1] - first || part.relay_source < 0)
                return false;
            const auto from = first + ordinal - 1;
            const auto &source = layout_.partial[from];
            const int32_t keys[] = {source.prefix, source.entry, source.exit};
            if (keys[slot] != part.relay_source) return false;
            const bool collect = cube && !layout_.collect_mask.empty() && layout_.collect_mask[task(row)] != 0;
            relays_.push_back({row, from, slot, q, cluster, collect});
            connect(task(row), task(from));
        }
        if (part.collect_cube < 0) return true;
        const auto sender = static_cast<uint32_t>(part.collect_cube);
        if (cube || sender >= tasks_.size() || tasks_[sender].fanin_count != 1) return false;
        const auto source = tasks_[sender].fanin_ids[0];
        const auto generation = part.prefix == source ? slots[0] :
                                part.entry == source  ? slots[1] :
                                part.exit == source   ? slots[2] :
                                                        0;
        if (!generation || layout_.barrier_schedule[generation - 1] != CalendarBarrierKind::Vector) return false;
        auto &g = generations_[generation];
        if (g.cube != UINT32_MAX && g.cube != sender) return false;
        g.cube = sender;
        ++g.collectors;
        return true;
    }

    bool settle() {
        // Cube lanes are encoded before Vector lanes. Resolve forward and
        // backward relay references against the exact publisher and slot.
        for (const auto &relay : relays_) {
            const auto generation = slots_[relay.sender][relay.slot];
            const auto kind = relay.slot == CALENDAR_RELAY_EXIT_SLOT && relay.sender < layout_.indexes[clusters_] ?
                                  CalendarBarrierKind::Cube :
                                  CalendarBarrierKind::Vector;
            if (!generation || layout_.barrier_schedule[generation - 1] != kind)
                return unproven("unmatched relay", relay.target);
            auto &g = generations_[generation];
            g.first_relay = std::min(g.first_relay, relay.batch);
            if (!relay.collect) continue;
            if (relay.cluster >= 32 || g.cube != task(relay.target) || (g.return_mask & (1U << relay.cluster)))
                return unproven("collect sender", relay.target);
            g.return_mask |= 1U << relay.cluster;
            g.first_return = std::min(g.first_return, relay.batch);
            g.last_return = std::max(g.last_return, relay.batch);
        }
        uint32_t last_cube = 0, last_vector = 0;
        for (uint32_t id = 1; id < generations_.size(); ++id) {
            auto &g = generations_[id];
            const auto kind = layout_.barrier_schedule[id - 1];
            const bool cube = calendar_barrier_participant(kind, true);
            const bool vector = calendar_barrier_participant(kind, false);
            const auto release = std::max({g.lower, cube ? last_cube : 0U, vector ? last_vector : 0U});
            if (g.participant == UINT32_MAX || release >= g.first_relay || release >= g.first_return)
                return unproven("barrier relay", id);
            if (g.collectors &&
                (g.collectors != clusters_ * 2 || !g.return_mask || g.return_mask != layout_.collect_mask[g.cube]))
                return unproven("incomplete collect", id);
            // The original Vector release must reach the Cubes before
            // their returns can enable the second Vector rendezvous.
            g.release = release;
            g.complete = std::max(release, g.last_return);
            if (g.complete >= g.upper) return unproven("barrier crosses placement batch", id);
            if (cube) last_cube = g.complete;
            if (vector) last_vector = g.complete;
        }
        for (const auto &[task, generation] : exits_) {
            const auto &g = generations_[generation];
            // The Cube consumes the original Vector output at the first
            // release. Its return gates subsequent Vector work, never the
            // producer of that output or it would wait for itself.
            const bool producer = g.collectors && tasks_[g.cube].fanin_ids[0] == static_cast<int32_t>(task);
            finish_[task] = std::max(finish_[task], producer ? g.release : g.complete);
        }
        return true;
    }

    bool check_rounds() const {
        std::vector<RoundBounds> bounds;
        for (uint32_t id = 0; id < tasks_.size(); ++id) {
            const auto &input = tasks_[id];
            if (!input.port_count) continue;
            if (!input.ports || input.inline_completed || input.is_mix) return unproven("invalid ports", id);
            if (bounds.empty()) bounds.resize(batches_.count() + 1);
            for (uint32_t i = 0; i < input.port_count; ++i) {
                const auto &port = input.ports[i];
                const uint32_t count = input.block_num;
                if (!port.round || port.predecessor >= port.round || !port.block_count || port.first_block >= count ||
                    port.block_count > count - port.first_block)
                    return unproven("communication range", id);
                // Cold split tasks commit in logical block order.
                auto &batch = bounds[batches_.get(id, port.first_block)];
                if (port.role == CalendarPortRole::Receive) batch.wait = std::max(batch.wait, port.round);
                else if (port.role == CalendarPortRole::Publish) {
                    auto &publish = bounds[finish_[id]].publication;
                    publish = std::min<uint64_t>(publish, port.round);
                } else if (port.role == CalendarPortRole::FusedPublish && (count == 1 || input.sync_start)) {
                    batch.fused = std::min<uint64_t>(batch.fused, port.round);
                } else return unproven("publication has no independent entry", id);
            }
        }
        // Dual of a prefix max over rounds: a wait cannot precede any
        // publication from its own or a lower round. Sparse round IDs do
        // not require sorting or allocating up to the largest round.
        uint64_t later = UINT64_MAX;
        for (size_t i = bounds.size(); i-- > 0;) {
            const auto &batch = bounds[i];
            later = std::min(later, batch.publication);
            if (later <= batch.wait) return unproven("blocked publication at batch", i);
            later = std::min(later, batch.fused);
        }
        return true;
    }

public:
    CalendarBatchProof(const CalendarPhase &phase, const CalendarPlan &plan, const RangeCalendarTemplate &layout) :
        tasks_(phase.tasks),
        batches_(plan.batches),
        layout_(layout),
        clusters_(layout.worker_count / PLATFORM_CORES_PER_BLOCKDIM),
        generations_(layout.barrier_schedule.size() + 1),
        slots_(layout.partial.empty() ? 0 : layout.rows.size()),
        finish_(tasks_.size()) {
        if (std::any_of(tasks_.begin(), tasks_.end(), [](const auto &t) {
                return t.has_predicate || t.may_defer;
            })) {
            component_.resize(tasks_.size());
            std::iota(component_.begin(), component_.end(), 0);
        }
    }

    bool observe(uint32_t worker, uint32_t row, const std::array<uint32_t, 3> &slots) {
        const auto id = task(row);
        const auto q = position(row);
        const auto first = batches_.get(id, 0);
        const auto earlier = row > layout_.indexes[worker] ? position(row - 1) : 0U;
        const auto later = row + 1 < layout_.indexes[worker + 1] ? position(row + 1) : batches_.count() + 1;
        if (!first || q < first || q <= earlier || q >= later || (tasks_[id].sync_start && first != q))
            return unproven("lane or cohort order", row);
        if (earlier) connect(id, task(row - 1));
        finish_[id] = std::max(finish_[id], q);
        const auto &waits = layout_.barrier_waits;
        const auto owner = waits.row_input_owners[row];
        if (owner != CALENDAR_NO_INPUT_OWNER && position(owner) > q) return unproven("later input owner", row);
        // A summary helper is needed at the first block's entry. It may
        // execute its own kernel later, after doing the input observation.
        const auto entry_bound = waits.row_assignments[row].count ? first : q;
        if (earlier >= entry_bound) return unproven("later input helper", row);
        for (uint32_t slot = 0; slot < slots.size(); ++slot) {
            const auto generation = slots[slot];
            if (!generation) continue;
            auto &g = generations_[generation];
            if (g.participant == UINT32_MAX) g.participant = id;
            else connect(id, g.participant);
            const bool exit = slot == CALENDAR_RELAY_EXIT_SLOT;
            g.lower = std::max(g.lower, exit ? q : earlier);
            g.upper = std::min(g.upper, exit ? later : entry_bound);
            // A passive participant can carry a later producer's cut
            // after its own completion. That cut orders the next lane
            // row, but is not part of this task's logical completion.
            if (exit && (layout_.partial.empty() || layout_.partial[row].exit < 0 ||
                         layout_.partial[row].exit == static_cast<int32_t>(id)))
                exits_.emplace_back(id, generation);
        }
        if (!layout_.partial.empty() && !observe_partial(worker, row, q, slots)) return unproven("relay slot", row);
        return true;
    }

    bool finish() {
        if (!settle()) return false;
        std::vector<uint32_t> protected_until(component_.size());
        for (uint32_t id = 0; id < tasks_.size(); ++id) {
            const auto &input = tasks_[id];
            if (input.inline_completed) continue;
            const auto first = batches_.get(id, 0);
            const auto edge = [&](uint32_t parent) {
                if (parent >= id || finish_[parent] >= first) return false;
                connect(id, parent);
                return true;
            };
            for (int32_t e = 0; e < input.fanin_count; ++e)
                if (!edge(input.fanin_ids[e])) return unproven("data predecessor", id);
            for (int32_t e = 0; e < input.resource_count; ++e)
                if (!edge(input.resource_ids[e])) return unproven("resource predecessor", id);
        }
        if (!component_.empty()) {
            for (uint32_t id = 0; id < tasks_.size(); ++id) {
                const auto &input = tasks_[id];
                if (!input.port_count && !input.resource_count && !input.protects_resources) continue;
                auto &last = protected_until[root(id)];
                last = std::max(last, finish_[id]);
            }
            for (uint32_t id = 0; id < tasks_.size(); ++id) {
                const auto &input = tasks_[id];
                if (!input.inline_completed && (input.may_defer || input.has_predicate) &&
                    batches_.get(id, 0) <= protected_until[root(id)])
                    return unproven("predicate or defer in protected prefix", id);
            }
        }
        return check_rounds();
    }
};

}  // namespace simpler::percounter::range_calendar_detail
