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

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bitset>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "host/calendar_cache.h"

namespace simpler::percounter {
namespace {

constexpr uint32_t ranks = 8;
constexpr uint32_t clusters = 32;
constexpr uint32_t tasks = 1159;
constexpr uint32_t rows = 37410;
constexpr uint32_t notifications = 646;
using range_calendar_detail::CalendarProtocol;

struct Exchange {
    enum class Kind { Mesh, Engram, Head };
    Kind kind;
    uint32_t publish;
    uint32_t wait;
    uint32_t base;
};

// Use the original capture's source task numbers. Allocation-only IDs do
// not appear in the schedule and cannot be used as phase-local indices.
struct Capture {
    CalendarPhase phase;
    std::vector<Exchange> exchanges;
    std::map<uint32_t, int32_t> local;

    void load(bool first, bool second, bool anchors) {
        const auto csv = std::filesystem::path(__FILE__).parent_path() /
                         "../../../../../st/a5/host_build_graph/ds4_1_lowlat_2card/schedule.csv";
        std::ifstream input(csv);
        ASSERT_TRUE(input) << csv;
        std::string line;
        ASSERT_TRUE(std::getline(input, line));
        uint32_t edges = 0, physical = 0, signals = 0, mesh40 = 0, mesh60 = 0;
        while (std::getline(input, line)) {
            std::istringstream record(line);
            std::array<std::string, 10> fields;
            for (auto &field : fields)
                ASSERT_TRUE(std::getline(record, field, ','));
            const uint32_t id = phase.tasks.size();
            const auto source = std::stoul(fields[0]);
            ASSERT_TRUE(local.emplace(source, id).second);
            phase.task_ids.push_back(source);
            auto &deps = phase.fanins.emplace_back();
            uint32_t parent = 0;
            while (record >> parent)
                deps.push_back(local.at(parent));
            edges += deps.size();
            auto &task = phase.tasks.emplace_back();
            task.core_type_index = fields[2] == "V";
            task.is_mix = fields[2] == "MIX";
            task.active_mask = task.is_mix ? 7U : (task.core_type_index ? 2U : 1U);
            task.subtask_count = task.is_mix ? 3 : 1;
            // Native bind enables barriers for every ordinary executable task.
            task.barrier_resources_available = true;
            const auto blocks = static_cast<uint32_t>(std::stoul(fields[3]));
            task.block_num = blocks;
            physical += blocks * task.subtask_count;
            const auto &name = fields[1];
            const bool mesh = name.find("mesh_reduce") == 0;
            task.sync_start = mesh || fields[4] == "1";
            if (mesh || name == "engram_publish" || name == "lm_head_publish") {
                const auto kind = mesh                     ? Exchange::Kind::Mesh :
                                  name == "engram_publish" ? Exchange::Kind::Engram :
                                                             Exchange::Kind::Head;
                exchanges.push_back({kind, id, id, signals});
                signals += kind == Exchange::Kind::Head ? 8 : 7;
                mesh40 += mesh && blocks == 40;
                mesh60 += mesh && blocks == 60;
            }
            if (name == "engram_allgather" || name == "lm_head_gather") exchanges.back().wait = id;
        }
        ASSERT_EQ(phase.tasks.size(), tasks);
        ASSERT_EQ(physical, rows);
        ASSERT_EQ(edges, 2233U);
        ASSERT_EQ(mesh40, 2U);
        ASSERT_EQ(mesh60, 86U);
        ASSERT_EQ(signals, notifications);
        ASSERT_EQ(exchanges.size(), 92U);
        calendar_phase_detail::bind_fanins(phase);
        if (first) phase.contract.resources.push_back({local.at(51), {local.at(44)}});
        if (second) phase.contract.resources.push_back({local.at(452), {local.at(445)}});
        ASSERT_TRUE(bind_calendar_contract(phase.tasks, phase.contract));
        // PyPTO anchors kernels containing a remote notify or wait. Fused Mesh
        // has both operations in the same launch, Engram and Head use two.
        if (anchors) {
            for (const auto &x : exchanges) {
                phase.tasks[x.publish].phase_anchor = true;
                phase.tasks[x.wait].phase_anchor = true;
            }
        }
        ASSERT_EQ(
            std::count_if(
                phase.tasks.begin(), phase.tasks.end(),
                [](const auto &task) {
                    return task.phase_anchor;
                }
            ),
            anchors ? 96 : 0
        );
    }

    void record_graph_phase() {
        HostGraphTemplate body;
        const auto resource_rows = phase.contract.resources.size();
        body.fanin_offsets.push_back(0);
        for (size_t i = 0; i < phase.tasks.size(); ++i) {
            const auto &input = phase.tasks[i];
            auto &task = body.tasks.emplace_back();
            task.active_mask = input.active_mask;
            task.block_num = input.block_num;
            task.subtask_total = input.block_num * input.subtask_count;
            task.sync_start = input.sync_start;
            task.phase_anchor = input.phase_anchor;
            const auto &deps = phase.fanins[i];
            body.fanin_indices.insert(body.fanin_indices.end(), deps.begin(), deps.end());
            body.fanin_offsets.push_back(body.fanin_indices.size());
        }
        body.contract = std::move(phase.contract);
        phase = CalendarPhase{};
        phase.invocation = 0;
        phase.phase_exit_sync = true;
        ASSERT_TRUE(calendar_phase_detail::populate_graph_phase(body, phase));
        ASSERT_EQ(phase.contract.resources.size(), resource_rows);
    }

    void check_waits(const CalendarPlan &plan) const {
        const auto &layout = plan.prepared->layout;
        for (auto gather : {51U, 452U}) {
            const auto id = local.at(gather);
            const auto &fanin = phase.fanins[id];
            EXPECT_EQ(fanin, (std::vector<int32_t>{local.at(gather - 2), local.at(gather - 1)}));
            const auto publish = local.at(gather - 1);
            EXPECT_EQ(plan.waits.task_fanins[id], std::vector<int32_t>{publish});
            const auto &wait = layout.barrier_waits.task_fanins[id];
            if (wait.empty()) {
                ASSERT_LT(id, layout.barrier_inputs.size());
                const auto &inputs = layout.barrier_inputs[id];
                EXPECT_NE(std::find(inputs.begin(), inputs.end(), publish), inputs.end());
            } else {
                EXPECT_EQ(wait, std::vector<int32_t>{publish});
            }
        }
    }
};

using Signals = std::bitset<notifications>;
struct Replay {
    std::array<Signals, notifications> needs;
};

// This offline reference has no resource, round-order or scoring edges.
// Follow lane events to find which local incoming signals precede each
// outgoing notification, then connect the explicit peer slots separately.
struct LocalEvents {
    struct Node {
        Signals required;
        uint32_t pending{0};
        std::vector<uint32_t> next;
    };
    std::vector<Node> nodes;
    uint32_t add() {
        nodes.emplace_back();
        return nodes.size() - 1;
    }
    void precedes(uint32_t from, uint32_t to) {
        nodes[from].next.push_back(to);
        ++nodes[to].pending;
    }
    bool propagate() {
        std::vector<uint32_t> work;
        for (uint32_t id = 0; id < nodes.size(); ++id)
            if (nodes[id].pending == 0) work.push_back(id);
        for (size_t i = 0; i < work.size(); ++i) {
            auto &node = nodes[work[i]];
            for (auto next : node.next) {
                auto &child = nodes[next];
                child.required |= node.required;
                if (--child.pending == 0) work.push_back(next);
            }
        }
        return work.size() == nodes.size();
    }
};

uint32_t excluding(uint32_t rank, uint32_t peer) { return peer - (peer > rank); }

void trace(const Capture &capture, const CalendarProtocol &table, uint32_t rank, Replay &result) {
    const auto &layout = table.layout;
    const auto &waits = layout.barrier_waits;
    const auto &schedule = layout.barrier_schedule;
    LocalEvents graph;
    graph.nodes.reserve(5 * rows);
    const auto events = [&](uint32_t count) {
        const auto first = static_cast<uint32_t>(graph.nodes.size());
        graph.nodes.resize(first + count);
        return first;
    };
    const auto arrival = events(rows), entry = events(rows), returned = events(rows);
    const auto cohort = events(tasks), done = events(tasks), input = events(tasks);
    const auto join = events(layout.joins.size());
    const auto signal = events(schedule.size()), release = events(schedule.size());
    for (uint32_t g = 0; g < schedule.size(); ++g)
        graph.precedes(signal + g, release + g);
    for (uint32_t id = 0; id < tasks; ++id)
        for (auto pred : capture.phase.fanins[id])
            graph.precedes(done + pred, input + id);
    std::vector<std::array<uint32_t, 3>> source(rows);
    std::array<const Exchange *, tasks> transfers{};
    for (const auto &x : capture.exchanges)
        transfers[x.publish] = transfers[x.wait] = &x;
    std::array<uint32_t, notifications> publish{};
    for (uint32_t worker = 0; worker < layout.worker_count; ++worker) {
        const bool cube = worker < clusters;
        const auto start = layout.indexes[worker];
        auto last = graph.add();
        uint32_t cursor = 0;
        for (auto i = start; i < layout.indexes[worker + 1]; ++i) {
            const auto &packed = layout.rows[i];
            const auto encoded = table.row(i);
            const auto id = static_cast<uint32_t>(percounter_order_task_id(packed.entry));
            const auto block = static_cast<uint32_t>(percounter_order_block_idx(packed.entry));
            const auto &task = capture.phase.tasks[id];
            const auto barrier = [&](uint32_t slot) {
                while (cursor < schedule.size() && !calendar_barrier_participant(schedule[cursor], cube))
                    ++cursor;
                ASSERT_LT(cursor, schedule.size());
                graph.precedes(last, signal + cursor);
                source[i][slot] = signal + cursor;
                last = release + cursor;
                if (!cube && schedule[cursor] == CalendarBarrierKind::Vector && !layout.partial.empty() &&
                    layout.partial[i].collect_cube >= 0)
                    graph.precedes(done + layout.partial[i].collect_cube, last);
                ++cursor;
            };
            if ((encoded.dispatch_and_barriers & CALENDAR_MIX_PREFIX) &&
                (encoded.flags & CALENDAR_EXEC_BARRIER_RECEIVE))
                barrier(0);
            if (encoded.flags & CALENDAR_EXEC_BARRIER_RECEIVE) barrier(1);
            graph.precedes(last, arrival + i);
            graph.precedes(arrival + i, entry + i);
            graph.precedes(input + id, entry + i);
            if (packed.local_join != CALENDAR_NO_JOIN) {
                const auto leader = layout.joins[packed.local_join].leader_lane;
                const auto lane = cube ? 0U : 1U + (worker - clusters) % 2;
                if (!(leader & CALENDAR_JOIN_RELEASE_ONLY) || (leader & CALENDAR_JOIN_LANE_MASK) == lane)
                    graph.precedes(arrival + i, join + packed.local_join);
                graph.precedes(join + packed.local_join, entry + i);
            }
            const auto owner = waits.row_input_owners[i];
            // A follower with an explicit counter fallback can observe its
            // input directly. A compact release requires the owner's arrival.
            if (owner != CALENDAR_NO_INPUT_OWNER && owner != i && !(encoded.flags & CALENDAR_EXEC_INPUT_FOLLOWER))
                graph.precedes(arrival + owner, entry + i);
            if (waits.row_assignments[i].count && (waits.fused_fanin_credits.empty() || !waits.fused_fanin_credits[id]))
                graph.precedes(arrival + i, input + id);
            if (task.sync_start) graph.precedes(entry + i, cohort + id);
            graph.precedes(task.sync_start ? cohort + id : entry + i, returned + i);
            graph.precedes(returned + i, done + id);
            if (const auto *x = transfers[id]) {
                const auto count = x->kind == Exchange::Kind::Head ? 8U : 7U;
                if (id == x->publish && block < count)
                    publish[x->base + block] = x->kind == Exchange::Kind::Mesh ? entry + i : returned + i;
                if (id == x->wait) {
                    auto &needed = graph.nodes[returned + i].required;
                    if (x->kind == Exchange::Kind::Engram) {
                        if (block != rank) needed.set(x->base + excluding(rank, block));
                    } else {
                        for (uint32_t slot = 0; slot < count; ++slot)
                            needed.set(x->base + slot);
                    }
                }
            }
            last = returned + i;
            if (encoded.flags & CALENDAR_EXEC_COMPLETION_BARRIER) barrier(2);
        }
    }
    if (!layout.partial.empty()) {
        for (uint32_t w = 0; w < layout.worker_count; ++w) {
            const auto sender = w < clusters ? clusters + 2 * w : (w - clusters) / 2;
            for (uint32_t i = layout.indexes[w]; i < layout.indexes[w + 1]; ++i) {
                if (!layout.partial[i].relay_token) continue;
                const auto token = table.row(i).mix_delta & ~CALENDAR_ROW_ACTIONS;
                const auto slot = token >> CALENDAR_RELAY_SLOT_SHIFT;
                const auto index = token & ((1U << CALENDAR_RELAY_SLOT_SHIFT) - 1);
                ASSERT_LT(slot, 3U);
                ASSERT_GT(index, 0U);
                ASSERT_LE(index, layout.indexes[sender + 1] - layout.indexes[sender]);
                const auto src = source[layout.indexes[sender] + index - 1][slot];
                ASSERT_NE(src, 0U);
                graph.precedes(src, entry + i);
            }
        }
    }
    ASSERT_TRUE(graph.propagate());
    for (uint32_t i = 0; i < notifications; ++i) {
        ASSERT_NE(publish[i], 0U);
        result.needs[i] = graph.nodes[publish[i]].required;
    }
}

// Signal slots are keyed by exchange and sender at the receiver. Mesh
// and Engram omit self, while the head retains every local contribution.
bool completes(const Capture &capture, const std::array<const Replay *, ranks> &members) {
    std::array<Signals, ranks> arrived{};
    size_t progress = 0;
    for (;;) {
        const auto before = progress;
        for (const auto &x : capture.exchanges) {
            for (uint32_t sender = 0; sender < ranks; ++sender) {
                for (uint32_t receiver = 0; receiver < ranks; ++receiver) {
                    const bool all = x.kind == Exchange::Kind::Head;
                    if (!all && sender == receiver) continue;
                    const auto slot = x.base + (all ? sender : excluding(receiver, sender));
                    if (arrived[receiver].test(slot)) continue;
                    const auto block = x.base + (all ? receiver : excluding(sender, receiver));
                    if ((members[sender]->needs[block] & ~arrived[sender]).any()) continue;
                    arrived[receiver].set(slot);
                    ++progress;
                }
            }
        }
        if (progress == before) return progress == ranks * notifications;
    }
}

// The two Gather inputs remain data-dependent on their own Publish. The
// separate resource constraints only limit placements of the physical rows.
void replay_choices(bool first, bool second, bool anchors = false, bool graph = false) {
    Capture capture;
    ASSERT_NO_FATAL_FAILURE(capture.load(first, second, anchors));
    if (graph) {
        ASSERT_NO_FATAL_FAILURE(capture.record_graph_phase());
    }
    const auto gather = static_cast<uint32_t>(capture.local.at(51));
    const auto &phase = capture.phase;
    auto baseline = std::make_shared<CalendarPlan>();
    ASSERT_TRUE(build_static_calendar(
        phase.tasks, clusters, {}, baseline.get(), {.stable_mix_blocks = true, .record_batches = true}
    ));
    ASSERT_EQ(baseline->rows.size(), rows);
    auto prepared = std::make_shared<CalendarProtocol>();
    ASSERT_TRUE(prepare_calendar_protocol(phase, *baseline, clusters, *prepared));
    baseline->prepared = prepared;
    capture.check_waits(*baseline);

    std::vector<Replay> cold(ranks), trained(ranks);
    std::set<uint64_t> layouts;
    for (uint32_t rank = 0; rank < ranks; ++rank) {
        SCOPED_TRACE(rank);
        ASSERT_NO_FATAL_FAILURE(trace(capture, *prepared, rank, cold[rank]));
        // Timings follow physical row order. Costs use the logical row index.
        // Rank 2 has a 100 us outlier in the first Engram Gather.
        std::vector<CalendarRowCost> costs(rows);
        std::vector<CalendarTiming> records(rows);
        bool injected = false;
        for (uint32_t i = 0; i < rows; ++i) {
            const auto entry = baseline->rows[i].entry;
            const auto task = percounter_order_task_id(entry);
            const auto block = percounter_order_block_idx(entry);
            const auto batch = baseline->batches.get(task, block);
            ASSERT_GT(batch, 0U);
            const auto logical = baseline->logical_row_by_packed[i];
            uint64_t cycles = 1000 + ((logical * 17 + rank * 23) % 211) * 37;
            if (rank == 2 && task == gather && block == 3) {
                cycles = PLATFORM_PROF_SYS_CNT_FREQ / 10000;
                injected = true;
            }
            costs[logical].occupancy_cycles = cycles;
            records[i].start = uint64_t{10000} * batch;
            records[i].end = records[i].start + cycles;
        }
        ASSERT_EQ(injected, rank == 2);
        PhaseOptimizationResult result;
        ASSERT_TRUE(optimize_sampled_phase(
            phase, clusters, baseline, costs, {records.data(), records.size()}, calendar_plan_id(*baseline),
            std::chrono::steady_clock::now(), &result
        ));
        ASSERT_TRUE(result.selected && result.selected->prepared);
        layouts.insert(calendar_plan_id(*result.selected));
        capture.check_waits(*result.selected);
        ASSERT_NO_FATAL_FAILURE(trace(capture, *result.selected->prepared, rank, trained[rank]));
    }

    // A rank may keep its original layout after local training. The masks
    // enumerate independent selections, including identical layouts.
    constexpr uint32_t combinations = 1U << ranks;
    uint32_t completed = 0;
    for (uint32_t mask = 0; mask < combinations; ++mask) {
        std::array<const Replay *, ranks> members{};
        for (uint32_t rank = 0; rank < ranks; ++rank)
            members[rank] = (mask & (1U << rank)) ? &trained[rank] : &cold[rank];
        const bool delivered = completes(capture, members);
        if (mask == 0 || (first && second)) {
            ASSERT_TRUE(delivered) << "trained rank mask " << mask;
        }
        completed += delivered;
    }
    ::testing::Test::RecordProperty("completed", static_cast<int>(completed));
    ::testing::Test::RecordProperty("trained_layouts", static_cast<int>(layouts.size()));
    if (first && second) {
        EXPECT_GT(layouts.size(), 1U);
        EXPECT_EQ(completed, combinations);
    } else {
        EXPECT_LT(completed, combinations);
    }
}

TEST(CalendarTp8, APhaseBoundaryCanStrandAReplyNeededByThePreviousPhase) {
    // The wait for a reply inside A is invisible to the host scheduler.
    for (bool split : {false, true}) {
        LocalEvents events;
        const auto publish = events.add();
        const auto reply = events.add();
        const auto finish = events.add();
        events.precedes(publish, reply);
        events.precedes(reply, finish);
        if (split) {
            const auto sync_all = events.add();
            events.precedes(finish, sync_all);
            events.precedes(sync_all, reply);
        }
        EXPECT_EQ(events.propagate(), !split);
    }
}

TEST(CalendarTp8, BothResourceEdgesAllowEveryColdAndTrainedCombination) {
    replay_choices(/*first=*/true, /*second=*/true);
}

TEST(CalendarTp8, ProductionSignalAnchorsAllowEveryColdAndTrainedCombination) {
    replay_choices(/*first=*/true, /*second=*/true, /*anchors=*/true);
}

TEST(CalendarTp8, GraphBodyProtectsMeshAcrossColdAndTrainedCombinations) {
    replay_choices(/*first=*/true, /*second=*/true, /*anchors=*/true, /*graph=*/true);
}

TEST(CalendarTp8, GraphBodyWithoutFirstResourceEdgeCanStallNotifications) {
    replay_choices(/*first=*/false, /*second=*/true, /*anchors=*/true, /*graph=*/true);
}

TEST(CalendarTp8, OmittingFirstResourceEdgeCanStallNotifications) { replay_choices(/*first=*/false, /*second=*/true); }

TEST(CalendarTp8, OmittingSecondResourceEdgeCanStallNotifications) { replay_choices(/*first=*/true, /*second=*/false); }

TEST(CalendarTp8, UnconstrainedRanksCanStallNotifications) { replay_choices(/*first=*/false, /*second=*/false); }

}  // namespace
}  // namespace simpler::percounter
