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

#include <array>
#include <bitset>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "hierarchical/calendar_group.h"
#include "host/calendar_group_plan.h"
#include "host/calendar_protocol_score.h"

namespace simpler::percounter {
namespace {

constexpr uint32_t ranks = 8;
constexpr uint32_t clusters = 32;
constexpr uint32_t tasks = 1159;
constexpr uint32_t rows = 37410;
constexpr uint32_t notifications = 646;
using range_calendar_detail::PreparedOrdinaryCalendar;

struct Exchange {
    enum Kind { Mesh, Engram, Head };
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

    void load(bool anchor, uint32_t rank = 0) {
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
                const auto kind = mesh ? Exchange::Mesh : name == "engram_publish" ? Exchange::Engram : Exchange::Head;
                exchanges.push_back({kind, id, id, signals});
                signals += kind == Exchange::Head ? 8 : 7;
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
        // Reconstruct the generated peer masks and block ranges. The CSV only records the local DAG.
        constexpr uint64_t members = (uint64_t{1} << ranks) - 1;
        std::vector<std::vector<CalendarPort>> ports(tasks);
        uint32_t round = 0;
        for (const auto &x : exchanges) {
            ++round;
            const bool all = x.kind == Exchange::Head;
            const uint32_t window = x.kind == Exchange::Mesh ? 1 : (all ? 3 : 2);
            const auto role = x.kind == Exchange::Mesh ? CalendarPortRole::FusedPublish : CalendarPortRole::Publish;
            for (uint32_t peer = 0; peer < ranks; ++peer) {
                if (!all && peer == rank) continue;
                const uint64_t mask = uint64_t{1} << peer;
                const auto block = peer - (!all && peer > rank);
                ports[x.publish].push_back({round, role, block, 1, 1, window, members, mask, round - 1});
                if (x.kind == Exchange::Engram)
                    ports[x.wait].push_back(
                        {round, CalendarPortRole::Receive, peer, 1, 1, window, members, mask, round - 1}
                    );
            }
            if (x.kind != Exchange::Engram) {
                const auto peers = all ? members : members ^ (uint64_t{1} << rank);
                const auto blocks = static_cast<uint32_t>(phase.tasks[x.wait].block_num);
                ports[x.wait].push_back(
                    {round, CalendarPortRole::Receive, 0, blocks, 1, window, members, peers, round - 1}
                );
            }
        }
        for (int32_t id = 0; id < static_cast<int32_t>(tasks); ++id) {
            if (ports[id].empty()) continue;
            phase.tasks[id].phase_anchor = anchor;
            phase.contract.communication.push_back({id, std::move(ports[id])});
        }
        for (auto gather : {51u, 452u})
            phase.contract.resources.push_back({local.at(gather), {local.at(gather - 7)}});
        ASSERT_TRUE(bind_calendar_contract(phase.tasks, phase.contract));
    }

    void check_waits(const PreparedOrdinaryCalendar &table) const {
        for (auto gather : {51U, 452U}) {
            const auto id = local.at(gather);
            const auto &fanin = phase.fanins[id];
            EXPECT_EQ(fanin, (std::vector<int32_t>{local.at(gather - 2), local.at(gather - 1)}));
            const auto &wait = table.layout.barrier_waits.task_fanins[id];
            EXPECT_EQ(std::find(wait.begin(), wait.end(), local.at(gather - 7)), wait.end());
        }
    }
};

TEST(CalendarTp8, AllRanksValidateTheCapturedRoundsBeforeReplay) {
    CalendarStoragePool pool;
    CalendarGroupSpec spec{1, {0, 1, 2, 3, 4, 5, 6, 7}, 3567, 1, {{1, 7, 1, 0, true, 1}}, true, 1};
    CalendarAttempt attempt(spec, pool);
    ASSERT_TRUE(attempt.reserve());
    std::array<Capture, ranks> captures;
    for (uint32_t rank = 0; rank < ranks; ++rank)
        ASSERT_NO_FATAL_FAILURE(captures[rank].load(true, rank));
    std::array<std::future<bool>, ranks> results;
    for (uint32_t rank = 0; rank < ranks; ++rank) {
        results[rank] = std::async(std::launch::async, [&, rank] {
            CalendarExchange channel(attempt.member(rank));
            CalendarPreparedPlan result{};
            const auto group = channel.descriptor(result);
            std::vector<CalendarPhase> phases;
            phases.push_back(std::move(captures[rank].phase));
            return calendar_group::validate_contract(group, group.samples, phases);
        });
    }
    for (uint32_t rank = 0; rank < ranks; ++rank)
        EXPECT_TRUE(results[rank].get()) << rank;
}

TEST(CalendarTp8, CaptureHasOnlyTwoUnorderedAdjacentExchanges) {
    Capture capture;
    ASSERT_NO_FATAL_FAILURE(capture.load(false));
    // Both engram_lookup waves have early dispatch disabled.
    for (auto source : {47u, 448u}) {
        const auto &lookup = capture.phase.tasks[capture.local.at(source)];
        EXPECT_EQ(calendar_barrier_kind(lookup, clusters), CalendarBarrierKind::Vector);
    }
    std::vector<std::bitset<tasks>> before(tasks);
    for (uint32_t i = 0; i < tasks; ++i) {
        for (auto parent : capture.phase.fanins[i]) {
            before[i] |= before[parent];
            before[i].set(parent);
        }
    }
    uint32_t unordered = 0, adjacent = 0;
    for (uint32_t i = 0; i < capture.exchanges.size(); ++i) {
        const auto task = capture.exchanges[i].wait;
        for (uint32_t j = 0; j < i; ++j) {
            const auto parent = capture.exchanges[j].wait;
            if (before[task].test(parent)) continue;
            ++unordered;
            if (j + 1 == i) {
                ++adjacent;
                ASSERT_EQ(capture.phase.tasks[task].resource_count, 1);
                EXPECT_EQ(*capture.phase.tasks[task].resource_ids, parent);
            }
        }
    }
    EXPECT_EQ(unordered, 29U);
    EXPECT_EQ(adjacent, 2U);
}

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

// A cube task feeds a single vector publisher. A full vector wave
// competes with it for one lane before a common MIX cohort. Use the very
// same input for the cold certificate, local search and measured lane move.
TEST(CalendarTp8, ReplayColdHotAndMeasuredLaneCandidatesOnBothPeers) {
    constexpr uint32_t width = 2;
    constexpr uint32_t publisher = 2, cohort = 3, receiver = 4;
    std::array<std::array<PreparedOrdinaryCalendar, 3>, 2> tables;
    const std::vector<std::vector<int32_t>> dependencies{{}, {}, {0}, {1, 2}, {3}};
    for (uint32_t rank = 0; rank < 2; ++rank) {
        CalendarPhase phase;
        phase.task_ids = {0, 1, 2, 3, 4};
        phase.tasks.resize(phase.task_ids.size());
        phase.fanins = dependencies;
        phase.tasks[0].active_mask = 1;
        phase.tasks[0].block_num = width;
        for (auto id : {1u, publisher, receiver}) {
            phase.tasks[id].active_mask = 2;
            phase.tasks[id].core_type_index = 1;
        }
        for (auto &task : phase.tasks)
            task.barrier_resources_available = true;
        phase.tasks[1].block_num = 2 * width;
        auto &mix = phase.tasks[cohort];
        mix.active_mask = 7;
        mix.is_mix = true;
        mix.block_num = width;
        mix.subtask_count = 3;
        mix.sync_start = true;
        calendar_phase_detail::bind_fanins(phase);
        const auto peer = rank ? 1U : 2U;
        phase.contract.communication = {
            {publisher, {{1, CalendarPortRole::Publish, 0, 1, 1, 1, 3, peer}}},
            {receiver, {{1, CalendarPortRole::Receive, 0, 1, 1, 1, 3, peer}}}
        };
        ASSERT_TRUE(bind_calendar_contract(phase.tasks, phase.contract));
        std::shared_ptr<const CalendarPlan> cold;
        ASSERT_TRUE(calendar_group::prepare_cold(phase, width, cold));
        ASSERT_TRUE(cold->prepared);
        tables[rank][0] = *cold->prepared;
        std::vector<CalendarRowCost> costs(cold->rows.size());
        std::vector<CalendarTiming> measured(cold->rows.size());
        for (uint32_t worker = 0; worker < 3 * width; ++worker) {
            const auto start = cold->indices[worker], end = cold->indices[worker + 1];
            const auto task = [&](uint32_t r) {
                return percounter_order_task_id(cold->rows[r].entry);
            };
            bool occupied = false;
            for (auto i = start; i < end; ++i)
                occupied |= task(i) == publisher;
            for (auto i = start; i < end; ++i) {
                const auto id = task(i);
                const uint64_t begin[] = {100, 100, 5100, 6100, 7100};
                const uint64_t duration = id == 1 ? (occupied ? 5000 : 500) : 1000;
                measured[i].start = begin[id];
                measured[i].end = begin[id] + duration;
                costs[cold->logical_row_by_packed[i]].occupancy_cycles = duration;
            }
        }
        CalendarSearch search{phase, width, cold, true};
        const auto hot = search.select(costs, {}, measured);
        ASSERT_TRUE(hot && hot->prepared);
        tables[rank][1] = *hot->prepared;
        SampledLaneRefinement lane;
        ASSERT_TRUE(
            refine_sampled_vector_lanes(phase, width, *cold, costs, *cold, measured, calendar_event_costs, lane)
        );
        ASSERT_EQ(lane.moved, 1U);
        ASSERT_NE(calendar_plan_id(*cold), calendar_plan_id(lane.plan));
        ASSERT_TRUE(prepare_ordinary_calendar(phase, lane.plan, width, tables[rank][2]));
    }
    // Independently model physical lane order, ordinary completions, MIX
    // arrivals and the two peer notifications. No proof or cost edges.
    for (const auto &left : tables[0])
        for (const auto &right : tables[1]) {
            LocalEvents events;
            std::array<uint32_t, 2> sends{}, receives{};
            for (uint32_t rank = 0; rank < 2; ++rank) {
                const auto &layout = (rank ? right : left).layout;
                std::array<uint32_t, 5> done{};
                for (auto &node : done)
                    node = events.add();
                const auto ready = events.add();
                for (uint32_t w = 0; w < layout.worker_count; ++w) {
                    auto previous = events.add();
                    for (auto i = layout.indexes[w]; i < layout.indexes[w + 1]; ++i) {
                        const auto id = percounter_order_task_id(layout.rows[i].entry);
                        const auto entry = id == cohort ? ready : events.add();
                        const auto retired = events.add();
                        events.precedes(previous, entry);
                        for (const auto pred : dependencies[id])
                            events.precedes(done[pred], entry);
                        events.precedes(entry, retired);
                        events.precedes(retired, done[id]);
                        previous = retired;
                    }
                }
                sends[rank] = done[publisher];
                receives[rank] = done[receiver];
            }
            events.precedes(sends[0], receives[1]);
            events.precedes(sends[1], receives[0]);
            EXPECT_TRUE(events.propagate());
        }
}

TEST(CalendarTp8, IndependentSendLanesBreakOppositeRankOrders) {
    for (bool independent : {false, true}) {
        LocalEvents graph;
        // Rank zero sends and waits on A before B. Rank one uses B first.
        const auto a0 = graph.add(), wait_a0 = graph.add(), b0 = graph.add(), wait_b0 = graph.add();
        const auto b1 = graph.add(), wait_b1 = graph.add(), a1 = graph.add(), wait_a1 = graph.add();
        for (auto send : {a0, a1}) {
            graph.precedes(send, wait_a0);
            graph.precedes(send, wait_a1);
        }
        for (auto send : {b0, b1}) {
            graph.precedes(send, wait_b0);
            graph.precedes(send, wait_b1);
        }
        if (!independent) {
            graph.precedes(wait_a0, b0);
            graph.precedes(wait_b1, a1);
        }
        EXPECT_EQ(graph.propagate(), independent);
    }
}

TEST(CalendarTp8, SameMeshWaitBlockCannotPrecedeTheSenderOnBothPeers) {
    for (bool independent : {false, true}) {
        LocalEvents graph;
        const auto send0 = graph.add(), send1 = graph.add();
        const auto wait0 = graph.add(), wait1 = graph.add();
        graph.precedes(send0, wait1);
        graph.precedes(send1, wait0);
        if (!independent) {
            // On both ranks Mesh b9 holds the only lane leading to b0.
            graph.precedes(wait0, send0);
            graph.precedes(wait1, send1);
        }
        EXPECT_EQ(graph.propagate(), independent);
    }
}

TEST(CalendarTp8, FixedGatherAndMeshLaneInversionCreatesACrossRankCycle) {
    Capture capture;
    ASSERT_NO_FATAL_FAILURE(capture.load(true));
    for (bool separate_publish : {false, true}) {
        LocalEvents graph;
        // Retain the observed rows even if future candidate rankings change.
        // Connect only this cycle's real predecessors and peer deliveries.
        const auto row = [&](uint32_t task, uint32_t block) {
            EXPECT_LT(block, capture.phase.tasks[capture.local.at(task)].block_num);
            return graph.add();
        };
        const auto gather = row(51, 3);
        auto previous = row(25, 31);
        graph.precedes(gather, previous);  // rank 2 AIV
        uint32_t producer = 25;
        for (auto task : {28U, 31U, 32U, 33U, 34U}) {
            const auto &fanin = capture.phase.fanins[capture.local.at(task)];
            ASSERT_NE(std::find(fanin.begin(), fanin.end(), capture.local.at(producer)), fanin.end());
            const auto next = row(task, task == 34 ? 2U : 0U);
            graph.precedes(previous, next);
            previous = next;
            producer = task;
        }
        const auto wait = row(34, 5), publish = row(50, 2);
        graph.precedes(previous, wait);                        // Mesh rank 2 sends to rank 3
        if (!separate_publish) graph.precedes(wait, publish);  // rank 3 AIV
        graph.precedes(publish, gather);                       // Engram rank 3 sends to rank 2
        EXPECT_EQ(graph.propagate(), separate_publish);
    }
}

uint32_t excluding(uint32_t rank, uint32_t peer) { return peer - (peer > rank); }

void trace(const Capture &capture, const PreparedOrdinaryCalendar &table, uint32_t rank, Replay &result) {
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
                const auto count = x->kind == Exchange::Head ? 8U : 7U;
                if (id == x->publish && block < count)
                    publish[x->base + block] = x->kind == Exchange::Mesh ? entry + i : returned + i;
                if (id == x->wait) {
                    auto &needed = graph.nodes[returned + i].required;
                    if (x->kind == Exchange::Engram) {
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
                    const bool all = x.kind == Exchange::Head;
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

TEST(CalendarTp8, SamePhysicalLayoutPreservesEveryDeviceByteWithoutResourceDeclarations) {
    Capture capture;
    ASSERT_NO_FATAL_FAILURE(capture.load(true));
    auto &phase = capture.phase;
    CalendarPlan plan;
    ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, &plan, {.stable_mix_blocks = true}));
    PreparedOrdinaryCalendar protected_table;
    ASSERT_TRUE(prepare_ordinary_calendar(phase, plan, clusters, protected_table));

    // Keep the exact physical lanes and batch boundaries, then independently
    // encode and replay the business DAG without either Host reservation.
    for (auto &task : phase.tasks) {
        task.protects_resources = false;
        task.resource_count = 0;
        task.resource_ids = nullptr;
    }
    PreparedOrdinaryCalendar reference;
    ASSERT_TRUE(prepare_ordinary_calendar(phase, plan, clusters, reference));
    ASSERT_EQ(reference.prefix, protected_table.prefix);
    EXPECT_EQ(reference.barrier_kinds_offset, protected_table.barrier_kinds_offset);
    EXPECT_EQ(reference.barrier_count, protected_table.barrier_count);
    EXPECT_EQ(reference.uses_cluster_input_share, protected_table.uses_cluster_input_share);
    capture.check_waits(reference);
    std::array<Replay, ranks> replay;
    std::array<const Replay *, ranks> members{};
    for (uint32_t r = 0; r < ranks; ++r) {
        ASSERT_NO_FATAL_FAILURE(trace(capture, reference, r, replay[r]));
        members[r] = &replay[r];
    }
    ASSERT_TRUE(completes(capture, members));
}

TEST(CalendarTp8, RejectsUnprotectedOrderAndReplaysExplicitCompletionEdges) {
    for (bool completion : {false, true}) {
        SCOPED_TRACE(completion);
        Capture capture;
        ASSERT_NO_FATAL_FAILURE(capture.load(true));
        auto &phase = capture.phase;
        for (auto source : {51u, 452u}) {
            const int32_t id = capture.local.at(source);
            const int32_t mesh = capture.local.at(source - 7);
            phase.tasks[id].resource_count = 0;
            phase.tasks[id].resource_ids = nullptr;
            phase.tasks[mesh].protects_resources = false;
            if (completion) phase.fanins[id].push_back(mesh);
        }
        calendar_phase_detail::bind_fanins(phase);
        CalendarPlan plan;
        ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, &plan, {.stable_mix_blocks = true}));
        PreparedOrdinaryCalendar cold;
        if (!completion) {
            // Reject the unprotected order before replay. Only the completion edges restore progress.
            EXPECT_FALSE(prepare_ordinary_calendar(phase, plan, clusters, cold));
            continue;
        }
        ASSERT_TRUE(prepare_ordinary_calendar(phase, plan, clusters, cold));
        std::array<Replay, ranks> replay;
        std::array<const Replay *, ranks> members{};
        for (uint32_t r = 0; r < ranks; ++r) {
            ASSERT_NO_FATAL_FAILURE(trace(capture, cold, r, replay[r]));
            members[r] = &replay[r];
        }
        ASSERT_TRUE(completes(capture, members));
    }
}

TEST(CalendarTp8, LocalWinnersAndColdPeersDeliverEveryContribution) {
    std::array<Capture, ranks> captures;
    std::vector<Replay> cold(ranks), trained(ranks);
    std::set<uint64_t> layouts;
    for (uint32_t rank = 0; rank < ranks; ++rank) {
        SCOPED_TRACE(rank);
        auto &capture = captures[rank];
        ASSERT_NO_FATAL_FAILURE(capture.load(true, rank));
        const auto &phase = capture.phase;
        std::shared_ptr<const CalendarPlan> baseline;
        ASSERT_TRUE(calendar_group::prepare_cold(phase, clusters, baseline));
        ASSERT_TRUE(baseline->prepared);
        // Synthesize a serialized timeline of cold batches. Feedback indexes timings by
        // physical row and costs by logical row, including during lane refinement.
        std::vector<CalendarRowCost> costs(rows);
        std::vector<CalendarTiming> records(rows);
        for (uint32_t i = 0; i < rows; ++i) {
            const auto entry = baseline->rows[i].entry;
            const auto batch =
                baseline->batches.get(percounter_order_task_id(entry), percounter_order_block_idx(entry));
            ASSERT_GT(batch, 0u);
            const auto logical = baseline->logical_row_by_packed[i];
            const auto cycles = 1000 + ((logical * 17 + rank * 23) % 211) * 37;
            costs[logical].occupancy_cycles = cycles;
            records[i].start = uint64_t{10000} * batch;
            records[i].end = records[i].start + cycles;
        }
        CalendarSearch search{phase, clusters, baseline, true};
        const auto chosen = search.select(costs, {}, records);
        ASSERT_TRUE(chosen && chosen->prepared);
        EXPECT_LE(search.selected_cycles, search.baseline_cycles);
        if (chosen != baseline) EXPECT_LT(search.selected_cycles, search.baseline_cycles);
        layouts.insert(calendar_plan_id(*chosen));
        capture.check_waits(*chosen->prepared);
        ASSERT_NO_FATAL_FAILURE(trace(capture, *baseline->prepared, rank, cold[rank]));
        ASSERT_NO_FATAL_FAILURE(trace(capture, *chosen->prepared, rank, trained[rank]));
    }
    EXPECT_GT(layouts.size(), 1U);
    for (uint32_t mask = 0; mask < (1U << ranks); ++mask) {
        std::array<const Replay *, ranks> members{};
        for (uint32_t rank = 0; rank < ranks; ++rank)
            members[rank] = (mask & (1U << rank)) ? &trained[rank] : &cold[rank];
        ASSERT_TRUE(completes(captures.front(), members)) << "trained rank mask " << mask;
    }
}

TEST(CalendarTp8, MixedColdAndMeasuredLayoutsDeliverEveryContribution) {
    for (bool anchor : {false, true}) {
        SCOPED_TRACE(anchor);
        Capture capture;
        ASSERT_NO_FATAL_FAILURE(capture.load(anchor));
        const auto &phase = capture.phase;
        CalendarResourceIndex index;
        ASSERT_TRUE(calendar_resource_index(phase.tasks, &index));
        ASSERT_EQ(index.edges, 2U);
        CalendarPlan plan;
        ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, &plan, {.stable_mix_blocks = true}));
        PreparedOrdinaryCalendar cold;
        ASSERT_TRUE(prepare_ordinary_calendar(phase, plan, clusters, cold));
        capture.check_waits(cold);
        std::vector<Replay> baseline(ranks), measured(ranks);
        for (uint32_t rank = 0; rank < ranks; ++rank)
            ASSERT_NO_FATAL_FAILURE(trace(capture, cold, rank, baseline[rank]));
        // Multiple variants can map to one rank. Retain the union of
        // prerequisite signals so a later trial cannot hide an earlier one.
        auto all = baseline;
        for (uint32_t i = 0; i < std::size(calendar_variants); ++i) {
            SCOPED_TRACE(i);
            const uint32_t rank = i % ranks;
            std::vector<CalendarRowCost> samples(rows);
            for (uint32_t row = 0; row < rows; ++row)
                samples[row].occupancy_cycles = 100 + (row * 17 + rank * 23) % 211;
            auto options = calendar_variants[i].placement;
            options.side_branch_window = PLATFORM_PROF_SYS_CNT_FREQ / 5000;
            options.stable_mix_blocks = true;
            options.resource_index = &index;
            std::vector<CalendarRowCost> weights;
            ASSERT_TRUE(calendar_placement_costs(phase.tasks, clusters, samples, calendar_priority_costs, &weights));
            const auto &cost = options.ranking == CalendarPriority::WORK_AND_WAIT ? weights : samples;
            CalendarPlan hot;
            ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, cost, &hot, options));
            PreparedOrdinaryCalendar prepared;
            ASSERT_TRUE(prepare_ordinary_calendar(phase, hot, clusters, prepared));
            capture.check_waits(prepared);
            uint64_t score = 0;
            ASSERT_TRUE(evaluate_calendar_protocol(phase, clusters, hot, samples, {}, &score, true, &prepared));
            ASSERT_NO_FATAL_FAILURE(trace(capture, prepared, rank, measured[rank]));
            for (uint32_t k = 0; k < notifications; ++k)
                all[rank].needs[k] |= measured[rank].needs[k];
        }
        // Delivering every notification with this stronger condition is
        // sufficient for any subset of the same incoming requirements.
        std::array<const Replay *, ranks> combined{};
        for (uint32_t r = 0; r < ranks; ++r)
            combined[r] = &all[r];
        ASSERT_TRUE(completes(capture, combined));
        for (uint32_t mask = 0; mask < (1U << ranks); ++mask) {
            std::array<const Replay *, ranks> members{};
            for (uint32_t rank = 0; rank < ranks; ++rank)
                members[rank] = (mask & (1U << rank)) ? &measured[rank] : &baseline[rank];
            ASSERT_TRUE(completes(capture, members)) << "hot rank mask " << mask;
        }
    }
}

}  // namespace
}  // namespace simpler::percounter
