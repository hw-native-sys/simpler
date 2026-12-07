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

#include "calendar_peer.h"

#include <algorithm>
#include <bitset>
#include <cstring>
#include <map>

#include "calendar_image.h"
#include "calendar_plan.h"
#include "calendar_template.h"

namespace simpler::percounter::range_calendar_detail {

namespace {

struct VectorMixHandoff {
    uint32_t consumer{UINT32_MAX};
    uint32_t last_worker{UINT32_MAX};
    uint32_t follower_count{0};
    bool narrow_source{false};
    uint32_t source_cluster{UINT32_MAX};
    std::bitset<PLATFORM_MAX_BLOCKDIM> remote_leaders;
};

void plan_spmd_notifications(
    const CalendarPhase &phase, const RangeCalendarTemplate &tmpl, const CalendarWaitPlan &waits,
    std::vector<CalendarPeerEndpoint> &endpoints, std::vector<PeerTask> &peers, bool enable_peer_hints,
    CalendarPeerPlan &result
) {
    // A wait must already carry a whole-task completion proof. Keep the original
    // counter and the MIX/sync_start rendezvous; only its polling mechanism changes.
    const size_t tasks = peers.size();
    const uint32_t workers = static_cast<uint32_t>(tmpl.indexes.size() - 1);
    constexpr int32_t paced_only = -2;
    const uint32_t clusters = workers / PLATFORM_CORES_PER_BLOCKDIM;
    std::vector<int32_t> producer_for(tasks, -1);
    std::vector<VectorMixHandoff> handoffs;
    bool has_narrow_handoff = false;
    const auto available = [&](size_t task) {
        const auto &shape = phase.tasks[task];
        return shape.active_mask != 0 && !shape.has_predicate && peers[task].input_count == 0 &&
               peers[task].sends.empty();
    };
    const auto waits_on_lane = [&](uint32_t index, uint32_t lane) {
        const uint32_t join = tmpl.rows[index].local_join;
        return waits.row_waits[index] && waits.row_input_owners[index] == CALENDAR_NO_INPUT_OWNER &&
               (join == CALENDAR_NO_JOIN || (tmpl.joins[join].leader_lane & CALENDAR_JOIN_LANE_MASK) == lane);
    };
    for (size_t task = 0; task < tasks; ++task) {
        const auto &inputs = waits.task_fanins[task];
        if (!available(task) || inputs.size() != 1 || phase.fanins[task].size() != 1 ||
            inputs[0] != phase.fanins[task][0] || waits.summarized_fanins[task])
            continue;
        const uint32_t source = inputs[0];
        if (!available(source) || (phase.tasks[source].active_mask & 6U) == 0) continue;
        const auto &from = phase.tasks[source];
        const auto &to = phase.tasks[task];
        if (from.block_num == 1 && from.subtask_count == 1 && to.block_num == 1 && to.subtask_count == 1) continue;
        producer_for[task] = source;
        if (enable_peer_hints && to.active_mask == 7U && static_cast<uint32_t>(to.block_num) == clusters) {
            const bool all_vectors = !from.is_mix && from.core_type_index == 1 &&
                                     static_cast<uint32_t>(from.block_num) == workers - clusters;
            const bool narrow_mix = from.is_mix && from.block_num == 1 &&
                                    (from.active_mask == 3U || from.active_mask == 5U) && clusters > 2;
            if (all_vectors || narrow_mix) {
                if (handoffs.empty()) handoffs.resize(tasks);
                handoffs[source].consumer = task;
                handoffs[source].narrow_source = narrow_mix;
                has_narrow_handoff |= narrow_mix;
            }
        }
    }
    if (!handoffs.empty()) {
        // A second direct consumer still needs the producer's broadcast.
        for (uint32_t task = 0; task < tasks; ++task) {
            for (int32_t source : phase.fanins[task]) {
                if (handoffs[source].consumer != task) handoffs[source].consumer = UINT32_MAX;
            }
        }
        // Count distinct vector workers whose next row is the corresponding MIX follower.
        for (uint32_t worker = clusters; worker < workers; ++worker) {
            const uint32_t end = tmpl.indexes[worker + 1];
            for (uint32_t i = tmpl.indexes[worker]; i < end; ++i) {
                auto &handoff = handoffs[percounter_order_task_id(tmpl.rows[i].entry)];
                if (handoff.consumer == UINT32_MAX || handoff.last_worker == worker) continue;
                handoff.last_worker = worker;
                if (handoff.narrow_source)
                    handoff.source_cluster = (worker - clusters) / (PLATFORM_CORES_PER_BLOCKDIM - 1);
                if (i + 1 == end) continue;
                const auto &next = tmpl.rows[i + 1];
                if (percounter_order_task_id(next.entry) == handoff.consumer && next.local_join != CALENDAR_NO_JOIN &&
                    (tmpl.joins[next.local_join].leader_lane & CALENDAR_JOIN_LANE_MASK) == 0)
                    ++handoff.follower_count;
            }
        }
        // Only redirect a complete remote fanout. Reserved point-to-point endpoints and
        // placements with repeated blocks remain on their existing protocol.
        for (uint32_t worker = 0; has_narrow_handoff && worker < clusters; ++worker) {
            if (endpoints[worker].input_count != 0) continue;
            const uint32_t first = tmpl.indexes[worker];
            for (uint32_t i = first; i < tmpl.indexes[worker + 1]; ++i) {
                const auto &original = tmpl.rows[i];
                const size_t consumer = percounter_order_task_id(original.entry);
                const int32_t source = producer_for[consumer];
                if (source < 0) continue;
                auto &handoff = handoffs[source];
                if (!handoff.narrow_source || handoff.consumer != consumer || original.local_join == CALENDAR_NO_JOIN ||
                    worker == handoff.source_cluster || !waits_on_lane(i, 0))
                    continue;
                handoff.remote_leaders.set(worker);
            }
        }
        for (const auto &handoff : handoffs) {
            if (handoff.consumer == UINT32_MAX) continue;
            if (handoff.narrow_source) {
                if (handoff.follower_count == 1 && handoff.remote_leaders.count() == clusters - 1) {
                    producer_for[handoff.consumer] = paced_only;
                }
            } else if (handoff.follower_count == workers - clusters) {
                producer_for[handoff.consumer] = paced_only;
            }
        }
    }

    uint64_t next_token = 1;
    std::vector<bool> selected(tasks);
    for (uint32_t worker = 0; worker < workers; ++worker) {
        // A worker reserved for a single row uses that row's assigned tokens.
        if (endpoints[worker].input_count != 0) continue;
        const auto lane = calendar_detail::worker_lane(clusters, worker);
        for (uint32_t i = tmpl.indexes[worker]; i < tmpl.indexes[worker + 1]; ++i) {
            const auto &row = tmpl.rows[i];
            const auto task = static_cast<size_t>(percounter_order_task_id(row.entry));
            const int32_t source = producer_for[task];
            if (source == -1 || !waits_on_lane(i, lane)) continue;
            if (!enable_peer_hints || source == paced_only) {
                result.row_flags.emplace_back(i, CALENDAR_EXEC_PACED_WAIT);
                continue;
            }
            auto &producer = peers[source];
            // Keep the whole-task send threshold when pruning a multicast to a single target.
            if (producer.first_spmd_receiver == UINT32_MAX) producer.first_spmd_receiver = worker;
            else if (producer.first_spmd_receiver != worker) producer.multiple_spmd_receivers = true;
            // An adjacent receiver observes whole-task completion directly.
            if (i > tmpl.indexes[worker] && percounter_order_task_id(tmpl.rows[i - 1].entry) == source) {
                result.row_flags.emplace_back(i, CALENDAR_EXEC_PACED_WAIT);
                continue;
            }
            if (producer.spmd_targets.empty()) {
                const uint64_t width = uint64_t{PLATFORM_CORES_PER_BLOCKDIM} * phase.tasks[source].block_num;
                if (next_token + width - 1 > UINT32_MAX) continue;
                producer.token_begin = static_cast<uint32_t>(next_token);
                next_token += width;
            }
            if (producer.spmd_targets.empty() || producer.spmd_targets.back() != worker)
                producer.spmd_targets.push_back(static_cast<uint32_t>(worker));
            endpoints[worker].input_count = CALENDAR_PEER_SPMD_ENDPOINT;
            ++result.spmd_wait_rows;
            if (!selected[task]) ++result.spmd_edges;
            selected[task] = true;
            result.row_flags.emplace_back(i, CALENDAR_EXEC_SPMD_WAIT);
        }
    }
}

}  // namespace

CalendarPeerPlan plan_peer_notifications(
    const CalendarPhase &phase, const RangeCalendarTemplate &tmpl, const CalendarWaitPlan &waits, bool enable_peer_hints
) {
    const size_t tasks = phase.tasks.size();
    const size_t workers = tmpl.indexes.size() - 1;
    std::vector<uint32_t> owner(tasks, UINT32_MAX), row(tasks);
    for (uint32_t worker = 0; worker < workers; ++worker) {
        for (uint32_t i = tmpl.indexes[worker]; i < tmpl.indexes[worker + 1]; ++i) {
            const auto id = static_cast<size_t>(percounter_order_task_id(tmpl.rows[i].entry));
            const auto &task = phase.tasks[id];
            if (task.is_mix || task.sync_start || task.has_predicate || task.block_num != 1 ||
                task.subtask_count != 1 || task.active_mask == 0)
                continue;
            owner[id] = worker;
            row[id] = i;
        }
    }
    CalendarPeerPlan result;
    std::vector<PeerTask> peers(tasks);
    std::vector<CalendarPeerEndpoint> endpoints(workers);
    for (uint32_t id = 0; id < tasks; ++id) {
        const uint32_t worker = owner[id];
        if (worker == UINT32_MAX || endpoints[worker].input_count != 0 || !waits.row_waits[row[id]]) continue;
        const auto &inputs = waits.task_fanins[id];
        if (inputs.empty() || inputs.size() > 2 || waits.summarized_fanins[id] ||
            waits.row_input_owners[row[id]] != CALENDAR_NO_INPUT_OWNER)
            continue;
        if (std::any_of(inputs.begin(), inputs.end(), [&](uint32_t producer) {
                return producer >= id || owner[producer] == UINT32_MAX || owner[producer] == worker;
            }))
            continue;
        const auto has_vector_sender = [&](uint32_t producer) {
            return (phase.tasks[producer].active_mask & 6U) != 0;
        };
        const bool has_sender = std::any_of(inputs.begin(), inputs.end(), has_vector_sender);
        if (!has_sender && inputs.size() != 1) continue;
        if (!has_sender || !enable_peer_hints) result.row_flags.emplace_back(row[id], CALENDAR_EXEC_PACED_WAIT);
        if (!has_sender) continue;
        peers[id].input_count = static_cast<uint16_t>(inputs.size());
        endpoints[worker].input_count = peers[id].input_count;
        if (enable_peer_hints) {
            if (inputs.size() == 2) ++result.double_waits;
            else ++result.single_waits;
        }
        for (uint32_t i = 0; i < inputs.size(); ++i)
            if (has_vector_sender(inputs[i])) peers[inputs[i]].sends.push_back({worker, i});
    }
    plan_spmd_notifications(phase, tmpl, waits, endpoints, peers, enable_peer_hints, result);
    if (!enable_peer_hints || (result.single_waits == 0 && result.double_waits == 0 && result.spmd_edges == 0))
        return result;

    const auto suppress_redundant_local_hint = [&](size_t task, size_t cluster, size_t next) {
        const auto &source = phase.tasks[task];
        const auto &targets = peers[task].spmd_targets;
        // Other clusters in the synchronized cohort still notify this CUBE.
        if (!source.is_mix || !source.sync_start || source.block_num <= 1 || targets.size() != 1 ||
            targets[0] != cluster)
            return false;
        const auto &row = tmpl.rows[next];
        if (row.local_join == CALENDAR_NO_JOIN ||
            (tmpl.joins[row.local_join].leader_lane & CALENDAR_JOIN_LANE_MASK) != 0)
            return false;
        const auto &dependencies = waits.task_fanins[percounter_order_task_id(row.entry)];
        return dependencies.size() == 1 && dependencies[0] == static_cast<int32_t>(task);
    };
    const size_t clusters = workers / PLATFORM_CORES_PER_BLOCKDIM;
    for (size_t worker = clusters; worker < workers; ++worker) {
        const size_t cluster = (worker - clusters) / (PLATFORM_CORES_PER_BLOCKDIM - 1);
        const size_t end = tmpl.indexes[worker + 1];
        for (size_t i = tmpl.indexes[worker]; i < end; ++i) {
            const auto task = percounter_order_task_id(tmpl.rows[i].entry);
            if (peers[task].spmd_targets.empty()) continue;
            uint16_t flags = CALENDAR_EXEC_SPMD_SEND;
            if (i + 1 < end && suppress_redundant_local_hint(task, cluster, i + 1))
                flags |= CALENDAR_EXEC_SPMD_DEFER_ONLY;
            result.row_flags.emplace_back(i, flags);
        }
    }
    std::map<std::vector<uint32_t>, uint32_t> fanouts;
    for (uint32_t id = 0; id < tasks; ++id) {
        auto &peer = peers[id];
        if (peer.input_count != 0 || !peer.sends.empty()) result.row_flags.emplace_back(row[id], CALENDAR_EXEC_PEER);
        else if (peer.spmd_targets.empty()) continue;
        if (peer.spmd_targets.size() > 1)
            peer.fanout_index = fanouts.try_emplace(peer.spmd_targets, fanouts.size()).first->second;
        result.tasks.emplace_back(id, std::move(peer));
    }
    result.fanout_count = static_cast<uint32_t>(fanouts.size());
    result.endpoints = std::move(endpoints);
    return result;
}

bool emit_peer_notifications(
    RangeCalendarImage &image, const RangeCalendarTemplate &tmpl, const CalendarPeerPlan &plan,
    std::vector<uint32_t> &fanout_offsets
) {
    for (const auto &[index, flags] : plan.row_flags) {
        const uint32_t offset = tmpl.rows_offset + index * sizeof(CalendarExecutionRow);
        auto row = image.load<CalendarExecutionRow>(offset);
        row.flags |= flags;
        image.store(offset, row);
    }
    if (plan.endpoints.empty()) return true;
    image.peer_endpoints_offset = image.append_table(plan.endpoints);
    if (image.peer_endpoints_offset == 0) return false;
    image.peer_single_waits = plan.single_waits;
    image.peer_double_waits = plan.double_waits;
    image.peer_spmd_edges = plan.spmd_edges;
    image.peer_spmd_wait_rows = plan.spmd_wait_rows;
    fanout_offsets.reserve(plan.fanout_count);
    // Indices are assigned in task order. Later senders of a group reuse its offset.
    for (const auto &task : plan.tasks) {
        const auto &peer = task.second;
        if (peer.fanout_index != fanout_offsets.size()) continue;
        const auto &workers = peer.spmd_targets;
        const size_t size = sizeof(CalendarPeerFanout) + workers.size() * CALENDAR_FANOUT_TARGET_BYTES;
        const auto offset = image.allocate<uint64_t>(size / sizeof(uint64_t));
        if (offset == 0) return false;
        image.store(offset, CalendarPeerFanout{image.peer_fanouts_offset, static_cast<uint16_t>(workers.size()), 0, 0});
        std::memcpy(
            image.bytes.data() + offset + size - workers.size() * sizeof(uint32_t), workers.data(),
            workers.size() * sizeof(uint32_t)
        );
        fanout_offsets.push_back(offset);
        image.peer_fanouts_offset = offset;
    }
    return true;
}

}  // namespace simpler::percounter::range_calendar_detail
