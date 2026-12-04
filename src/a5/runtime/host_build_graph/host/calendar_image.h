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
#include <bitset>
#include <cstddef>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <type_traits>
#include <vector>

#include "calendar_completion.h"
#include "calendar_plan.h"

namespace simpler::percounter {

struct RangeCalendarInput {
    const CalendarPhase *phase;
    std::shared_ptr<const CalendarPlan> plan;
    bool sample;
};

struct RangeCalendarImage {
    enum class WaitKind { COMPLETION, BARRIER_DEFER, PHASE_END, MATERIALIZED, FANIN, FUSED_FANIN, FUSED_PRODUCER };

    struct WaitPatch {
        uint32_t offset;
        WaitKind kind;
        uint32_t index;
        uint32_t target;
    };

    struct DispatchPatch {
        uint32_t offset;
        uint32_t global_task;
        int32_t shell;
        uint32_t role;
    };

    struct ExtraPatch {
        uint32_t offset;
        uint32_t global_task;
        int32_t shell;
    };

    struct PhaseEnd {
        uint32_t task{UINT32_MAX};
        uint32_t slot{UINT32_MAX};
        uint32_t contributors{0};
    };

    struct RangeTail {
        uint32_t range;
        uint32_t phase;
    };

    struct FusedFanin {
        std::array<uint32_t, CALENDAR_FUSED_FANIN_MAX_PRODUCERS> producers;
        uint32_t producer_count;
        uint32_t slot;
        uint32_t credits;
        uint32_t defer_mask;
    };

    std::vector<std::byte> bytes;
    std::vector<WaitPatch> waits;
    std::vector<DispatchPatch> dispatches;
    std::vector<ExtraPatch> extras;
    std::vector<PhaseEnd> phase_ends;
    std::vector<RangeTail> tails;
    std::vector<uint32_t> sample_offsets;
    std::vector<uint32_t> graph_shells;
    std::vector<FusedFanin> fused_fanins;
    uint32_t peer_endpoints_offset{0};
    uint32_t peer_fanouts_offset{0};
    uint32_t peer_single_waits{0};
    uint32_t peer_double_waits{0};
    uint32_t peer_spmd_edges{0};
    uint32_t peer_spmd_wait_rows{0};
    std::vector<bool> barrier_only_completion;
    uint32_t barrier_kinds_offset{0};
    uint32_t barrier_count{0};
    CalendarCompletionPlan completion;
    std::array<uint64_t, 3> sync_widths{};
    uint32_t phase_slot_count{0};
    uint32_t fanin_slot_count{0};
    bool uses_cluster_input_share{false};
    bool has_task_timing{false};
    std::array<uint32_t, 2> range_worker_end{};

    template <class T>
    uint32_t allocate(size_t count) {
        if (count == 0) return 0;
        const uint64_t offset = (bytes.size() + alignof(T) - 1) & ~uint64_t{alignof(T) - 1};
        if (offset == 0 || offset > UINT32_MAX || count > (UINT32_MAX - offset) / sizeof(T)) return 0;
        bytes.resize(offset + count * sizeof(T));
        return static_cast<uint32_t>(offset);
    }

    template <class T>
    void store(uint32_t offset, const T &value) {
        std::memcpy(bytes.data() + offset, &value, sizeof(T));
    }

    template <class Table>
    uint32_t append_table(const Table &table) {
        using T = typename Table::value_type;
        static_assert(std::is_trivially_copyable_v<T> && std::is_standard_layout_v<T>);
        const uint32_t offset = allocate<T>(table.size());
        if (offset != 0) std::memcpy(bytes.data() + offset, table.data(), table.size() * sizeof(T));
        return offset;
    }

    template <class T>
    T load(uint32_t offset) const {
        T result;
        std::memcpy(&result, bytes.data() + offset, sizeof(T));
        return result;
    }
};

namespace range_calendar_detail {

inline FILE *open_calendar_audit() {
    const char *dir = std::getenv("EP2_HANDOFF_DIR");
    if (dir == nullptr) return nullptr;
    const auto path = std::string(dir) + "/calendar-audit-" + std::to_string(getpid()) + ".log";
    return std::fopen(path.c_str(), "a");
}

struct Template {
    uint32_t worker_count{0};
    std::vector<uint32_t> indexes;
    std::vector<CalendarRow> rows;
    std::vector<CalendarLocalJoin> joins;
    std::vector<std::array<uint32_t, 3>> binding_indexes;
    std::vector<bool> polls_task_fanins;
    std::vector<bool> barrier_tasks;
    std::vector<int32_t> barrier_predecessors;
    std::vector<CalendarBarrierKind> handoffs;
    std::vector<bool> entry_barriers;
    std::vector<CalendarBarrierKind> entry_kinds;
    std::vector<std::vector<int32_t>> barrier_inputs;
    std::vector<bool> aligned_entry;
    CalendarWaitPlan barrier_waits;
    std::vector<std::array<int32_t, 3>> audit_rejected;
    std::vector<uint32_t> audit_join_roles;
    uint32_t binding_count{0};
    uint32_t rows_offset{0};
};

inline bool calendar_handoff_receives(CalendarBarrierKind kind, uint32_t lane) {
    return (kind == CalendarBarrierKind::CubeToMix && lane != 0) ||
           (kind == CalendarBarrierKind::VectorToMix && lane == 0);
}

inline void
validate_calendar_wave_cuts(const Template &table, uint32_t clusters, std::vector<CalendarBarrierKind> &kinds) {
    constexpr uint32_t absent = UINT32_MAX;
    constexpr uint32_t repeated = UINT32_MAX - 1;
    const uint32_t workers = table.worker_count;
    std::vector<std::vector<uint32_t>> positions(kinds.size());
    for (size_t task = 0; task < kinds.size(); ++task)
        if (kinds[task] != CalendarBarrierKind::None) positions[task].assign(workers, absent);
    for (uint32_t worker = 0; worker < workers; ++worker)
        for (uint32_t i = table.indexes[worker]; i < table.indexes[worker + 1]; ++i) {
            auto &rows = positions[percounter_order_task_id(table.rows[i].entry)];
            if (!rows.empty()) rows[worker] = rows[worker] == absent ? i : repeated;
        }
    std::vector<uint8_t> sides(kinds.size());
    for (size_t task = 0; task < kinds.size(); ++task) {
        auto &kind = kinds[task];
        if (kind == CalendarBarrierKind::None) continue;
        const uint32_t begin = kind == CalendarBarrierKind::Vector ? clusters : 0;
        const uint32_t end = kind == CalendarBarrierKind::Cube ? clusters : workers;
        const auto &rows = positions[task];
        std::fill(sides.begin(), sides.end(), 0);
        for (uint32_t worker = begin; worker < end && kind != CalendarBarrierKind::None; ++worker) {
            const uint32_t cut = rows[worker];
            if (cut >= repeated) {
                kind = CalendarBarrierKind::None;
                break;
            }
            for (uint32_t i = table.indexes[worker]; i < table.indexes[worker + 1]; ++i) {
                if (i == cut) continue;
                auto &side = sides[percounter_order_task_id(table.rows[i].entry)];
                side |= i < cut ? 1 : 2;
                if (side == 3) {
                    kind = CalendarBarrierKind::None;
                    break;
                }
            }
        }
    }
}

// A cut is a shared event between rows. A row cannot start until the previous
// row on its lane, its local join, and all of its data producers can finish.
inline std::vector<size_t> order_calendar_cuts(
    const CalendarPhase &phase, const Template &table, uint32_t clusters, const std::vector<bool> &exits,
    const std::vector<size_t> &existing
) {
    const size_t inputs = table.rows.size() + table.joins.size();
    const size_t ends = inputs + phase.tasks.size();
    const size_t cuts = ends + phase.tasks.size();
    const size_t count = cuts + 2 * phase.tasks.size();
    std::vector<std::vector<size_t>> parents(count);
    for (size_t task = 0; task < phase.tasks.size(); ++task)
        for (int32_t pred : phase.fanins[task])
            if (!phase.tasks[pred].inline_completed) parents[inputs + task].push_back(ends + pred);
    if (!table.handoffs.empty()) {
        // Bounds on outstanding cross-group releases use the existing order.
        for (size_t i = 1; i < existing.size(); ++i)
            parents[cuts + existing[i]].push_back(cuts + existing[i - 1]);
    }
    for (uint32_t worker = 0; worker < table.worker_count; ++worker) {
        const uint32_t lane = worker < clusters ? 0U : 1U + (worker - clusters) % 2U;
        size_t previous = count;
        for (uint32_t i = table.indexes[worker]; i < table.indexes[worker + 1]; ++i) {
            const auto &row = table.rows[i];
            const size_t task = percounter_order_task_id(row.entry);
            const size_t entry = cuts + 2 * task;
            if (table.entry_barriers[task]) {
                if (previous != count) parents[entry].push_back(previous);
                previous = entry;
            }
            const size_t gate = row.local_join == CALENDAR_NO_JOIN ? i : table.rows.size() + row.local_join;
            if (previous != count) {
                parents[gate].push_back(previous);
                if (phase.tasks[task].sync_start) parents[inputs + task].push_back(previous);
            }
            if (!table.handoffs.empty() && calendar_handoff_receives(table.handoffs[task], lane))
                parents[gate].push_back(cuts + 2 * table.barrier_predecessors[task] + 1);
            parents[gate].push_back(inputs + task);
            if (gate != i) parents[i].push_back(gate);
            parents[ends + task].push_back(i);
            previous = i;
            if (exits[task]) {
                parents[entry + 1].push_back(i);
                previous = entry + 1;
            }
        }
    }
    std::vector<size_t> order, ranks, result;
    if (!calendar_event_order(parents, order, ranks)) return result;
    for (size_t event : order) {
        if (event < cuts) continue;
        const size_t cut = event - cuts;
        if (cut % 2 == 0 ? table.entry_barriers[cut / 2] : exits[cut / 2]) result.push_back(cut);
    }
    return result;
}

inline std::vector<size_t> add_calendar_cuts(
    const CalendarPhase &phase, Template &table, uint32_t clusters, const std::vector<CalendarBarrierKind> &kinds,
    const std::vector<std::vector<int32_t>> &ordinary_fanins, bool allow_entries, std::vector<bool> &exits
) {
    const size_t task_count = phase.tasks.size();
    table.entry_barriers.resize(task_count);
    table.entry_kinds.resize(task_count, CalendarBarrierKind::None);
    std::vector<bool> replaced(task_count);
    std::vector<size_t> existing;
    for (size_t task = 0; task < task_count; ++task) {
        if (table.entry_barriers[task]) {
            existing.push_back(2 * task);
            table.entry_kinds[task] = CalendarBarrierKind::Mix;
            if (table.barrier_predecessors[task] >= 0) replaced[table.barrier_predecessors[task]] = true;
        }
        if (exits[task]) existing.push_back(2 * task + 1);
    }
    const auto none = static_cast<uint32_t>(table.rows.size());
    std::vector<std::vector<uint32_t>> task_rows(task_count);
    std::vector<uint32_t> row_workers(none);
    for (uint32_t worker = 0; worker < table.worker_count; ++worker)
        for (uint32_t row = table.indexes[worker]; row < table.indexes[worker + 1]; ++row) {
            task_rows[percounter_order_task_id(table.rows[row].entry)].push_back(row);
            row_workers[row] = worker;
        }

    std::vector<bool> has_local_consumer(task_count);
    for (size_t task = 0; task < task_count; ++task)
        for (int32_t input : ordinary_fanins[task]) {
            const auto kind = kinds[input];
            const bool local = kind == CalendarBarrierKind::Mix ||
                               std::all_of(task_rows[task].begin(), task_rows[task].end(), [&](uint32_t row) {
                                   return kind == CalendarBarrierKind::Cube ?
                                              row_workers[row] < clusters :
                                              kind == CalendarBarrierKind::Vector && row_workers[row] >= clusters;
                               });
            has_local_consumer[input] = has_local_consumer[input] || local;
        }

    std::vector<uint32_t> arrival(table.worker_count);
    std::vector<size_t> candidates;
    const auto has_scope = [](CalendarBarrierKind kind) {
        return kind == CalendarBarrierKind::Mix || kind == CalendarBarrierKind::Cube ||
               kind == CalendarBarrierKind::Vector;
    };
    const auto place_arrivals = [&](size_t task) {
        std::fill(arrival.begin(), arrival.end(), none);
        for (uint32_t row : task_rows[task])
            arrival[row_workers[row]] = row;
    };
    const auto before = [&](int32_t producer, bool before_previous) {
        return !task_rows[producer].empty() &&
               std::all_of(task_rows[producer].begin(), task_rows[producer].end(), [&](uint32_t row) {
                   const uint32_t at = arrival[row_workers[row]];
                   return at != none && row < at && (!before_previous || row + 1 < at);
               });
    };
    for (size_t task = 0; task < task_count; ++task) {
        if (!has_scope(kinds[task])) continue;
        place_arrivals(task);
        if (!exits[task] && !replaced[task] && has_local_consumer[task]) candidates.push_back(2 * task + 1);
        if (!allow_entries || table.entry_barriers[task] || ordinary_fanins[task].empty() ||
            (!table.handoffs.empty() && table.handoffs[task] != CalendarBarrierKind::None))
            continue;
        if (!std::all_of(ordinary_fanins[task].begin(), ordinary_fanins[task].end(), [&](int32_t producer) {
                return before(producer, false);
            }))
            continue;
        candidates.push_back(2 * task);
    }
    const auto set = [&](size_t candidate, bool value) {
        (candidate % 2 == 0 ? table.entry_barriers : exits)[candidate / 2] = value;
    };
    for (size_t event : candidates)
        set(event, true);
    auto order = candidates.empty() ? existing : order_calendar_cuts(phase, table, clusters, exits, existing);
    if (!candidates.empty() && order.empty()) {
        // A cycle can involve multiple candidates. Keep each cut that still
        // leaves a topological order along with the admitted cuts.
        for (size_t event : candidates)
            set(event, false);
        order = existing;
        for (size_t event : candidates) {
            set(event, true);
            auto attempt = order_calendar_cuts(phase, table, clusters, exits, existing);
            if (attempt.empty()) set(event, false);
            else order = std::move(attempt);
        }
    }
    for (size_t event : candidates) {
        const size_t task = event / 2;
        if (event % 2 != 0 || !table.entry_barriers[task]) continue;
        table.entry_kinds[task] = kinds[task];
        const uint32_t first = task_rows[task].front();
        if (first == table.indexes[row_workers[first]]) continue;
        const auto producer = percounter_order_task_id(table.rows[first - 1].entry);
        if (!exits[producer] || !has_scope(kinds[producer])) continue;
        if (!std::all_of(task_rows[task].begin(), task_rows[task].end(), [&](uint32_t row) {
                return row != table.indexes[row_workers[row]] &&
                       percounter_order_task_id(table.rows[row - 1].entry) == producer;
            }))
            continue;
        place_arrivals(task);
        if (std::all_of(ordinary_fanins[task].begin(), ordinary_fanins[task].end(), [&](int32_t input) {
                return input == producer || before(input, true);
            })) {
            table.entry_barriers[task] = false;
            table.entry_kinds[task] = CalendarBarrierKind::None;
        }
    }

    // A full MIX entry can also receive every lane of a pure producer.
    // When those lanes reach it immediately, the narrower exit orders no
    // intervening row. Keep exits with other observers or an explicit relay.
    std::vector<uint32_t> observers(task_count);
    for (int32_t producer : table.barrier_predecessors)
        if (producer >= 0) ++observers[producer];
    for (size_t producer = 0; producer < task_count; ++producer) {
        const auto kind = kinds[producer];
        if (!exits[producer] || (kind != CalendarBarrierKind::Cube && kind != CalendarBarrierKind::Vector)) continue;
        const uint32_t first = task_rows[producer].front();
        if (first + 1 == table.indexes[row_workers[first] + 1]) continue;
        const auto consumer = percounter_order_task_id(table.rows[first + 1].entry);
        const bool observes_exit = table.barrier_predecessors[consumer] == static_cast<int32_t>(producer);
        if (!table.entry_barriers[consumer] || table.entry_kinds[consumer] != CalendarBarrierKind::Mix ||
            observers[producer] > static_cast<uint32_t>(observes_exit))
            continue;
        if (std::all_of(task_rows[producer].begin(), task_rows[producer].end(), [&](uint32_t row) {
                return row + 1 < table.indexes[row_workers[row] + 1] &&
                       percounter_order_task_id(table.rows[row + 1].entry) == consumer;
            }))
            exits[producer] = false;
    }
    order.erase(
        std::remove_if(
            order.begin(), order.end(),
            [&](size_t event) {
                return event % 2 == 0 ? !table.entry_barriers[event / 2] : !exits[event / 2];
            }
        ),
        order.end()
    );
    return order;
}

inline void prove_calendar_cut_waits(
    const Template &table, const std::vector<size_t> &order, const std::vector<CalendarBarrierKind> &kinds,
    const std::vector<std::vector<int32_t>> &ordinary_fanins, std::vector<std::vector<int32_t>> &covered,
    std::vector<bool> &aligned_entry
) {
    const size_t task_count = ordinary_fanins.size();
    const auto no_cut = static_cast<int32_t>(order.size());
    struct Boundary {
        int32_t index{-1};
        uint32_t domain{0};
    };
    std::vector<std::array<Boundary, 2>> cuts(task_count);
    for (int32_t i = 0; i < no_cut; ++i) {
        const size_t task = order[i] / 2, side = order[i] % 2;
        auto kind = side == 0 ? table.entry_kinds[task] : kinds[task];
        if (kind == CalendarBarrierKind::CubeToMix) kind = CalendarBarrierKind::Cube;
        if (kind == CalendarBarrierKind::VectorToMix) kind = CalendarBarrierKind::Vector;
        cuts[task][side] = {i, static_cast<uint32_t>(kind) - 1};
    }
    using Domains = std::array<int32_t, 3>;
    std::vector<Domains> after(task_count, {-1, -1, -1}), before(task_count, {no_cut, no_cut, no_cut});
    std::vector<int32_t> immediate(task_count, no_cut);
    for (uint32_t worker = 0; worker < table.worker_count; ++worker) {
        const uint32_t begin = table.indexes[worker], end = table.indexes[worker + 1];
        Domains last{-1, -1, -1};
        int32_t prior_exit = -1;
        for (uint32_t i = begin; i < end; ++i) {
            const auto task = percounter_order_task_id(table.rows[i].entry);
            const auto [entry, exit] = cuts[task];
            if (entry.index >= 0) last[entry.domain] = entry.index;
            for (size_t group = 0; group < last.size(); ++group)
                before[task][group] = std::min(before[task][group], last[group]);
            auto &aligned = immediate[task];
            if (aligned == no_cut) aligned = prior_exit;
            else if (aligned != prior_exit) aligned = -1;
            if (exit.index >= 0) last[exit.domain] = exit.index;
            prior_exit = exit.index;
        }
        Domains next{no_cut, no_cut, no_cut};
        for (uint32_t i = end; i-- > begin;) {
            const auto task = percounter_order_task_id(table.rows[i].entry);
            const auto [entry, exit] = cuts[task];
            if (exit.index >= 0) next[exit.domain] = exit.index;
            for (size_t group = 0; group < next.size(); ++group)
                after[task][group] = std::max(after[task][group], next[group]);
            if (entry.index >= 0) next[entry.domain] = entry.index;
        }
    }
    covered.resize(task_count);
    aligned_entry.resize(task_count);
    for (size_t task = 0; task < task_count; ++task) {
        for (int32_t producer : ordinary_fanins[task]) {
            for (size_t group = 0; group < before[task].size(); ++group) {
                const int32_t first = after[producer][group], last = before[task][group];
                if (first >= 0 && last < no_cut && first <= last) {
                    covered[task].push_back(producer);
                    break;
                }
            }
        }
        if (immediate[task] < 0 || immediate[task] == no_cut) continue;
        const auto event = order[immediate[task]];
        const uint32_t domain = cuts[event / 2][1].domain;
        aligned_entry[task] =
            std::all_of(ordinary_fanins[task].begin(), ordinary_fanins[task].end(), [&](int32_t producer) {
                return after[producer][domain] <= immediate[task];
            });
    }
}

template <typename Ordered>
inline void plan_calendar_entry_barriers(
    const CalendarPhase &phase, Template &table, uint32_t clusters, const std::vector<uint32_t> &join_roles,
    const std::vector<CalendarBarrierKind> &kinds, std::vector<bool> &completion_barriers, const Ordered &ordered
) {
    const size_t task_count = phase.tasks.size();
    auto &covered = table.barrier_predecessors;
    auto &entries = table.entry_barriers;
    std::vector<uint32_t> source_consumers(task_count);
    for (int32_t source : covered) {
        if (source >= 0) ++source_consumers[source];
    }
    for (size_t task = 0; task < task_count; ++task) {
        const auto &input = phase.tasks[task];
        const auto &inputs = phase.fanins[task];
        if (kinds[task] != CalendarBarrierKind::Mix || input.has_predicate || !input.is_mix || input.active_mask != 7 ||
            input.block_num != static_cast<int32_t>(clusters) || join_roles[task] != 7 || inputs.size() != 1)
            continue;
        const int32_t producer = inputs.front();
        if (producer < 0 || static_cast<size_t>(producer) >= task ||
            (kinds[producer] != CalendarBarrierKind::Cube && kinds[producer] != CalendarBarrierKind::Vector) ||
            (covered[task] >= 0 && covered[task] != producer) ||
            source_consumers[producer] != static_cast<uint32_t>(covered[task] == producer))
            continue;
        if (entries.empty()) entries.resize(task_count);
        entries[task] = true;
    }
    if (entries.empty()) return;

    const auto exit_order = [](int32_t task) {
        return int64_t{2} * task + 1;
    };
    const auto receives = [&](int32_t task, uint32_t lane) {
        return !table.handoffs.empty() && calendar_handoff_receives(table.handoffs[task], lane);
    };
    std::vector<uint32_t> last_rows(task_count);
    std::vector<uint32_t> arrivals(task_count);
    for (uint32_t worker = 0; worker < table.worker_count; ++worker) {
        const uint32_t lane = worker < clusters ? 0U : 1U + (worker - clusters) % 2U;
        const uint32_t begin = table.indexes[worker];
        const uint32_t end = table.indexes[worker + 1];
        int64_t next = exit_order(static_cast<int32_t>(task_count));
        // Find the next existing event and the final row for each task on this lane.
        for (uint32_t i = end; i > begin; --i) {
            const int32_t task = percounter_order_task_id(table.rows[i - 1].entry);
            if (last_rows[task] == 0) last_rows[task] = i;
            if (completion_barriers[task]) next = exit_order(task);
            if (receives(task, lane)) next = exit_order(covered[task]);
            if (entries[task] && int64_t{2} * task >= next) entries[task] = false;
        }
        int64_t last = -1;
        int32_t prior = -1;
        for (uint32_t i = begin; i < end; ++i) {
            const int32_t task = percounter_order_task_id(table.rows[i].entry);
            if (receives(task, lane)) last = exit_order(covered[task]);
            if (entries[task]) {
                const int32_t producer = phase.fanins[task].front();
                const int64_t order = int64_t{2} * task;
                const bool ordered_prior = prior < 0 || prior == producer || ordered(producer, prior);
                if (order <= last || last_rows[task] != i + 1 || last_rows[producer] > i || !ordered_prior) {
                    entries[task] = false;
                } else {
                    last = order;
                    ++arrivals[task];
                }
            }
            if (completion_barriers[task]) last = exit_order(task);
            prior = task;
        }
        for (uint32_t i = begin; i < end; ++i)
            last_rows[percounter_order_task_id(table.rows[i].entry)] = 0;
    }
    for (size_t task = 0; task < task_count; ++task) {
        if (!entries[task]) continue;
        if (arrivals[task] != table.worker_count) {
            entries[task] = false;
            continue;
        }
        const int32_t producer = phase.fanins[task].front();
        covered[task] = producer;
        completion_barriers[producer] = false;
    }
}

inline bool plan_calendar_barriers(
    RangeCalendarImage &image, const CalendarPhase &phase, const std::vector<std::vector<int32_t>> &ordinary_fanins,
    Template &table
) {
    const size_t task_count = phase.tasks.size();
    const uint32_t clusters = table.worker_count / PLATFORM_CORES_PER_BLOCKDIM;
    const auto barrier_candidate = [&](const TaskInput &task) {
        return calendar_barrier_kind(task, clusters) != CalendarBarrierKind::None;
    };
    const bool has_candidate = std::any_of(phase.tasks.begin(), phase.tasks.end(), barrier_candidate);
    const bool has_root_mix = std::any_of(phase.tasks.begin(), phase.tasks.end(), [](const TaskInput &task) {
        return task.is_mix && task.fanin_count == 0 && !task.has_predicate;
    });
    if (!has_candidate && !has_root_mix) return true;

    constexpr int32_t first = -1;
    constexpr int32_t different = -2;
    constexpr int32_t unplaced = -3;
    constexpr uint32_t any_role = 7;
    std::vector<int32_t> previous(task_count, unplaced);
    std::vector<std::array<int32_t, 3>> previous_by_role;
    std::vector<uint32_t> join_roles;
    std::vector<CalendarBarrierKind> kinds;
    std::vector<bool> boundary_valid;
    std::vector<uint64_t> via;
    std::optional<CalendarWaitChains> chains;
    if (has_candidate) {
        previous_by_role.resize(task_count, {unplaced, unplaced, unplaced});
        join_roles.assign(task_count, any_role);
        kinds.reserve(task_count);
        for (const auto &task : phase.tasks)
            kinds.push_back(calendar_barrier_kind(task, clusters));
        validate_calendar_wave_cuts(table, clusters, kinds);
        boundary_valid.assign(task_count, true);
        table.audit_rejected.resize(task_count, {-1, -1, -1});
        if (!calendar_transitive_waits(phase.tasks, via)) return false;
        chains.emplace(phase.tasks);
    }

    const auto is_input = [&](size_t task, int32_t producer) {
        const auto &inputs = phase.fanins[task];
        return std::find(inputs.begin(), inputs.end(), producer) != inputs.end();
    };
    const auto ordered = [&](int32_t task, int32_t producer) {
        if (producer >= task) return false;
        const auto distance = static_cast<size_t>(task - producer);
        return is_input(task, producer) ||
               (distance <= calendar_wait_reach_width && (via[task] & (uint64_t{1} << (distance - 1))) != 0) ||
               chains->orders(task, producer);
    };
    const auto record_previous = [&](int32_t &record, int32_t prior) {
        if (record == unplaced) record = prior;
        else if (record != prior) record = different;
    };
    for (uint32_t worker = 0; worker < table.worker_count; ++worker) {
        const uint32_t role = worker < clusters ? 0U : 1U + (worker - clusters) % 2U;
        int32_t prior = first;
        for (uint32_t row = table.indexes[worker]; row < table.indexes[worker + 1]; ++row) {
            const auto task = percounter_order_task_id(table.rows[row].entry);
            if (static_cast<size_t>(task) >= task_count) return false;
            record_previous(previous[task], prior);
            if (has_candidate) {
                if (prior != first) {
                    if (kinds[prior] != CalendarBarrierKind::None && !ordered(task, prior)) {
                        boundary_valid[prior] = false;
                        table.audit_rejected[prior][1] = task;
                    }
                    if (kinds[task] != CalendarBarrierKind::None && !ordered(task, prior)) {
                        boundary_valid[task] = false;
                        table.audit_rejected[task][0] = prior;
                    }
                }
                record_previous(previous_by_role[task][role], prior);
                const auto join = table.rows[row].local_join;
                if (join == CALENDAR_NO_JOIN) join_roles[task] = 0;
                else {
                    if (join >= table.joins.size()) return false;
                    const auto &arrivals = table.joins[join].arrive;
                    for (uint32_t lane = 0; lane < 3; ++lane)
                        if (arrivals[lane] == 0) join_roles[task] &= ~(1U << lane);
                }
            }
            prior = task;
        }
    }

    table.audit_join_roles = join_roles;
    auto &covered = table.barrier_predecessors;
    std::vector<int32_t> bridge_role(task_count, first);
    if (has_candidate) {
        covered.assign(task_count, first);
        table.barrier_tasks.resize(task_count);
        for (size_t task = 0; task < task_count; ++task) {
            if (phase.tasks[task].has_predicate) continue;
            const auto covers = [&](int32_t producer) {
                return producer >= 0 && kinds[producer] != CalendarBarrierKind::None && boundary_valid[producer] &&
                       is_input(task, producer);
            };
            if (covers(previous[task])) covered[task] = previous[task];
            else if (phase.tasks[task].is_mix) {
                for (uint32_t role = 0; role < 3; ++role) {
                    if ((join_roles[task] & (1U << role)) == 0) continue;
                    const int32_t producer = previous_by_role[task][role];
                    if (!covers(producer)) continue;
                    covered[task] = producer;
                    bridge_role[task] = static_cast<int32_t>(role);
                    break;
                }
            }
            if (covered[task] >= 0) table.barrier_tasks[covered[task]] = true;
        }
        // All participants encounter the completion barriers in task order.
        for (uint32_t worker = 0; worker < table.worker_count; ++worker) {
            int32_t last = first;
            for (uint32_t row = table.indexes[worker]; row < table.indexes[worker + 1]; ++row) {
                const auto task = percounter_order_task_id(table.rows[row].entry);
                if (!table.barrier_tasks[task]) continue;
                if (task <= last) {
                    table.barrier_tasks[task] = false;
                    table.audit_rejected[task][2] = last;
                } else last = task;
            }
        }
        std::fill(boundary_valid.begin(), boundary_valid.end(), false);
        for (auto &producer : covered) {
            if (producer < 0) continue;
            if (table.barrier_tasks[producer]) boundary_valid[producer] = true;
            else producer = first;
        }

        auto &handoffs = table.handoffs;
        const bool row_has_timing = std::any_of(phase.tasks.begin(), phase.tasks.end(), [](const TaskInput &task) {
            return task.timing_slot >= 0 && task.timing_slot < NUM_TASK_TIMING_SLOTS;
        });
        if (!row_has_timing)
            plan_calendar_entry_barriers(phase, table, clusters, join_roles, kinds, boundary_valid, ordered);
        for (size_t task = 0; !row_has_timing && task < task_count; ++task) {
            if (!table.entry_barriers.empty() && table.entry_barriers[task]) continue;
            const auto producer = covered[task];
            const auto &input = phase.tasks[task];
            if (producer < 0 || kinds[task] != CalendarBarrierKind::Mix || bridge_role[task] < 0 ||
                join_roles[task] != any_role || input.block_num != static_cast<int32_t>(clusters) ||
                input.active_mask != any_role)
                continue;
            const auto kind = kinds[producer];
            if (kind != CalendarBarrierKind::Cube && kind != CalendarBarrierKind::Vector) continue;
            const auto &inputs = phase.fanins[task];
            if (!std::all_of(inputs.begin(), inputs.end(), [&](int32_t pred) {
                    return pred == producer || ordered(producer, pred);
                }))
                continue;
            const auto &priors = previous_by_role[task];
            if (!std::all_of(priors.begin(), priors.end(), [&](int32_t prior) {
                    return prior == first || prior == producer || (prior >= 0 && ordered(producer, prior));
                }))
                continue;
            if (kind == CalendarBarrierKind::Vector && (priors[1] != producer || priors[2] != producer)) continue;
            if (handoffs.empty()) handoffs.resize(task_count, CalendarBarrierKind::None);
            handoffs[task] =
                kind == CalendarBarrierKind::Cube ? CalendarBarrierKind::CubeToMix : CalendarBarrierKind::VectorToMix;
        }
        if (!handoffs.empty()) {
            // A bridge occupies the producer's ordinal on every lane. Its
            // receiving row must encounter that ordinal before later barriers.
            const auto has_boundary = [&](int32_t task) {
                return boundary_valid[task] || (!table.entry_barriers.empty() && table.entry_barriers[task]);
            };
            std::vector<uint32_t> receiver_counts(task_count);
            for (uint32_t worker = 0; worker < table.worker_count; ++worker) {
                const uint32_t lane = worker < clusters ? 0U : 1U + (worker - clusters) % 2U;
                const uint32_t begin = table.indexes[worker];
                const uint32_t end = table.indexes[worker + 1];
                int32_t next = static_cast<int32_t>(task_count);
                for (uint32_t i = end; i > begin; --i) {
                    const auto task = percounter_order_task_id(table.rows[i - 1].entry);
                    if (has_boundary(task)) next = task;
                    if (calendar_handoff_receives(handoffs[task], lane) && covered[task] >= next)
                        handoffs[task] = CalendarBarrierKind::None;
                }
                int32_t last = first;
                for (uint32_t i = begin; i < end; ++i) {
                    const auto task = percounter_order_task_id(table.rows[i].entry);
                    if (calendar_handoff_receives(handoffs[task], lane)) {
                        if (covered[task] <= last) handoffs[task] = CalendarBarrierKind::None;
                        else {
                            last = covered[task];
                            ++receiver_counts[task];
                        }
                    }
                    if (has_boundary(task)) last = task;
                }
            }
            std::vector<int32_t> consumers(task_count, first);
            for (size_t task = 0; task < task_count; ++task) {
                const auto kind = handoffs[task];
                if (kind == CalendarBarrierKind::None) continue;
                const uint32_t expected = kind == CalendarBarrierKind::CubeToMix ? 2 * clusters : clusters;
                auto &consumer = consumers[covered[task]];
                if (receiver_counts[task] != expected || consumer != first) {
                    handoffs[task] = CalendarBarrierKind::None;
                    continue;
                }
                consumer = static_cast<int32_t>(task);
            }
            // An all-role rendezvous drains earlier handoffs. Bound the
            // number of notifications that can be outstanding between them.
            constexpr uint32_t flag_capacity = 15;
            uint32_t pending_to_cube = 0;
            uint32_t pending_to_vector = 0;
            for (size_t task = 0; task < task_count; ++task) {
                if (boundary_valid[task] && kinds[task] == CalendarBarrierKind::Mix) {
                    pending_to_cube = 0;
                    pending_to_vector = 0;
                }
                const int32_t consumer = consumers[task];
                if (consumer == first) continue;
                const auto kind = handoffs[consumer];
                const bool to_cube = kind == CalendarBarrierKind::VectorToMix;
                auto &pending = to_cube ? pending_to_cube : pending_to_vector;
                const uint32_t notifications = to_cube ? 2U : 1U;
                if (pending + notifications > flag_capacity) {
                    handoffs[consumer] = CalendarBarrierKind::None;
                    continue;
                }
                pending += notifications;
                kinds[task] = kind;
            }
        }

        // Every lane of a completion group crosses its barriers in task order.
        // A consumer may reuse an earlier barrier even when other rows intervene.
        const auto completion_group = [](CalendarBarrierKind kind) {
            if (kind == CalendarBarrierKind::CubeToMix) kind = CalendarBarrierKind::Cube;
            if (kind == CalendarBarrierKind::VectorToMix) kind = CalendarBarrierKind::Vector;
            return static_cast<size_t>(kind) - 1;
        };
        const auto unvisited = static_cast<int32_t>(task_count);
        std::vector<std::array<int32_t, 3>> completed_before(task_count, {unvisited, unvisited, unvisited});
        for (uint32_t worker = 0; worker < table.worker_count; ++worker) {
            std::array<int32_t, 3> last{first, first, first};
            for (uint32_t i = table.indexes[worker]; i < table.indexes[worker + 1]; ++i) {
                const auto task = percounter_order_task_id(table.rows[i].entry);
                auto &before = completed_before[task];
                for (size_t group = 0; group < last.size(); ++group)
                    before[group] = std::min(before[group], last[group]);
                if (boundary_valid[task]) last[completion_group(kinds[task])] = task;
            }
        }
        // An ordinary fan-in may reuse a preceding row's poll. The hardware
        // proof remains valid when that preceding poll is removed.
        for (size_t task = 0; task < task_count; ++task) {
            if (covered[task] >= 0 || phase.tasks[task].has_predicate || completed_before[task][0] == unvisited)
                continue;
            for (const auto producer : ordinary_fanins[task]) {
                if (producer > covered[task] && boundary_valid[producer] &&
                    producer <= completed_before[task][completion_group(kinds[producer])])
                    covered[task] = producer;
            }
        }

        const auto order =
            add_calendar_cuts(phase, table, clusters, kinds, ordinary_fanins, !row_has_timing, boundary_valid);
        prove_calendar_cut_waits(table, order, kinds, ordinary_fanins, table.barrier_inputs, table.aligned_entry);
        std::vector<CalendarBarrierKind> schedule;
        for (size_t event : order)
            schedule.push_back(event % 2 == 0 ? table.entry_kinds[event / 2] : kinds[event / 2]);
        for (size_t task = 0; task < task_count; ++task) {
            table.barrier_tasks[task] = boundary_valid[task];
            auto &inputs = table.barrier_inputs[task];
            const int32_t predecessor = covered[task];
            if (predecessor >= 0 && std::find(inputs.begin(), inputs.end(), predecessor) == inputs.end())
                inputs.push_back(predecessor);
        }
        if (!schedule.empty()) {
            image.barrier_count = static_cast<uint32_t>(schedule.size());
            image.barrier_kinds_offset = image.allocate<CalendarBarrierKind>(schedule.size());
            if (image.barrier_kinds_offset == 0) return false;
            std::memcpy(
                image.bytes.data() + image.barrier_kinds_offset, schedule.data(),
                schedule.size() * sizeof(CalendarBarrierKind)
            );
        }
    }

    bool removed_join = false;
    for (uint32_t worker = 0; worker < table.worker_count; ++worker) {
        const uint32_t role = worker < clusters ? 0U : 1U + (worker - clusters) % 2U;
        for (uint32_t i = table.indexes[worker]; i < table.indexes[worker + 1]; ++i) {
            auto &row = table.rows[i];
            if (row.local_join == CALENDAR_NO_JOIN) continue;
            const auto task = percounter_order_task_id(row.entry);
            const auto &inputs = phase.fanins[task];
            const bool root = previous[task] == first && inputs.empty() && !phase.tasks[task].has_predicate;
            const bool after_barrier = !covered.empty() && covered[task] >= 0;
            const bool hardware_handoff =
                (!table.handoffs.empty() && table.handoffs[task] != CalendarBarrierKind::None) ||
                (!table.entry_barriers.empty() && table.entry_barriers[task]) ||
                (!table.aligned_entry.empty() && table.aligned_entry[task]);
            if (after_barrier && bridge_role[task] >= 0 && !hardware_handoff) {
                const auto lead = static_cast<uint32_t>(bridge_role[task]);
                const int32_t producer = covered[task];
                const auto &priors = previous_by_role[task];
                const bool release_only = std::all_of(priors.begin(), priors.end(), [&](int32_t prior) {
                    return prior == unplaced || prior == first || prior == producer ||
                           (prior >= 0 && ordered(producer, prior));
                });
                table.joins[row.local_join].leader_lane = lead | (release_only ? CALENDAR_JOIN_RELEASE_ONLY : 0);
                if (!release_only || inputs.size() != 1 || role == lead || priors[role] != producer) continue;
            } else if (!root && !hardware_handoff && !(after_barrier && inputs.size() == 1)) {
                continue;
            }
            row.local_join = CALENDAR_NO_JOIN;
            removed_join = true;
        }
    }
    return (!removed_join && image.barrier_count == 0) ||
           plan_calendar_waits(
               phase.tasks, table.rows, table.indexes, table.joins.size(), table.barrier_waits, table.barrier_inputs
           );
}

inline bool emit_template(
    RangeCalendarImage &image, const CalendarPhase &phase, const CalendarPlan &plan, const HostGraphTemplate *graph,
    uint32_t clusters, bool allow_barriers, Template &result
) {
    const uint32_t workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    if (!calendar_detail::valid_calendar_indices(plan, workers)) return false;
    if (allow_barriers) {
        result.worker_count = workers;
        result.indexes = plan.indices;
        result.rows = plan.rows;
        result.joins = plan.joins;
        if (plan.waits.task_fanins.size() != phase.tasks.size() ||
            !plan_calendar_barriers(image, phase, plan.waits.task_fanins, result))
            return false;
    }
    const auto &rows = allow_barriers ? result.rows : plan.rows;
    const auto &joins = allow_barriers ? result.joins : plan.joins;
    const auto &indices = plan.indices;
    result.rows_offset = image.allocate<CalendarExecutionRow>(rows.size());
    const uint32_t joins_offset = image.append_table(joins);
    if (result.rows_offset == 0 || (!joins.empty() && joins_offset == 0)) return false;

    const auto &waits = result.barrier_waits.row_waits.empty() ? plan.waits : result.barrier_waits;
    if (waits.row_waits.size() != rows.size() || waits.row_input_owners.size() != rows.size() ||
        waits.row_assignments.size() != rows.size() || waits.task_fanins.size() != phase.tasks.size() ||
        waits.summarized_fanins.size() != phase.tasks.size())
        return false;
    result.binding_indexes.resize(phase.tasks.size());
    result.polls_task_fanins.resize(phase.tasks.size());
    for (size_t task = 0; task < phase.tasks.size(); ++task) {
        // A core may cache the last dispatch in a published slice while
        // AICPU is still preparing the next one. Keep slices off the
        // same cache line so observing a newer watermark suffices.
        if (graph != nullptr && task % PERCOUNTER_GRAPH_SLICE_TASKS == 0)
            result.binding_count += result.binding_count % 2;
        result.binding_indexes[task].fill(UINT32_MAX);
        const auto mask = phase.tasks[task].active_mask;
        for (uint32_t role = 0; role < 3; ++role) {
            if ((mask & (1U << role)) || (mask == 0 && role == 1))
                result.binding_indexes[task][role] = result.binding_count++;
        }
    }
    for (uint32_t worker = 0; worker < workers; ++worker) {
        const uint32_t begin = indices[worker];
        const uint32_t end = indices[worker + 1];
        const uint32_t lane = calendar_detail::worker_lane(clusters, worker);
        for (uint32_t i = begin; i < end; ++i) {
            const auto &row = rows[i];
            const uint32_t task = static_cast<uint32_t>(percounter_order_task_id(row.entry));
            if (task >= phase.tasks.size()) return false;
            const auto &input = phase.tasks[task];
            const uint32_t role = calendar_logical_role(input.active_mask, lane);
            const uint32_t binding = result.binding_indexes[task][role];
            if (binding == UINT32_MAX || waits.task_fanins[task].size() > UINT16_MAX) return false;
            const uint32_t offset = result.rows_offset + i * sizeof(CalendarExecutionRow);
            uint32_t mix_delta = 0;
            uint16_t wait_count = waits.row_waits[i] ? static_cast<uint16_t>(waits.task_fanins[task].size()) : 0;
            if (row.local_join != CALENDAR_NO_JOIN) {
                if (row.local_join >= joins.size()) return false;
                mix_delta = joins_offset + row.local_join * sizeof(CalendarLocalJoin) - offset;
                if ((joins[row.local_join].leader_lane & CALENDAR_JOIN_LANE_MASK) != lane) wait_count = 0;
            }
            uint16_t flags = static_cast<uint16_t>(role);
            if (input.sync_start) flags |= CALENDAR_EXEC_SYNC_START;
            if (!result.barrier_tasks.empty() && result.barrier_tasks[task]) flags |= CALENDAR_EXEC_COMPLETION_BARRIER;
            if ((!result.handoffs.empty() && calendar_handoff_receives(result.handoffs[task], lane)) ||
                (!result.entry_barriers.empty() && result.entry_barriers[task]))
                flags |= CALENDAR_EXEC_BARRIER_RECEIVE;
            if (input.has_predicate) flags |= CALENDAR_EXEC_PREDICATE;
            if (input.active_mask == 0) flags |= CALENDAR_EXEC_CONTROL;
            if (wait_count != 0 && waits.summarized_fanins[task]) {
                flags |= CALENDAR_EXEC_FANIN;
                const auto &assignment = waits.row_assignments[i];
                mix_delta = assignment.begin;
                wait_count = assignment.count;
            }
            const uint32_t owner = waits.row_input_owners[i];
            if (owner != CALENDAR_NO_INPUT_OWNER) {
                const bool summary = (flags & CALENDAR_EXEC_FANIN) != 0;
                if (lane == 0 || input.is_mix || input.sync_start || input.has_predicate || input.active_mask == 0 ||
                    row.local_join != CALENDAR_NO_JOIN || (!summary && wait_count != 1) ||
                    (summary && owner != i && wait_count != 0) || owner >= rows.size() ||
                    waits.row_input_owners[owner] != owner || percounter_order_task_id(rows[owner].entry) != task)
                    return false;
                const uint32_t owner_worker = owner == i ? worker : (lane == 1 ? worker + 1 : worker - 1);
                const uint32_t owner_begin = indices[owner_worker];
                if (owner < owner_begin || owner >= indices[owner_worker + 1]) return false;
                if (owner == i) {
                    // A summary helper keeps its assignment's begin in mix_delta.
                    flags |= CALENDAR_EXEC_INPUT_OWNER;
                } else {
                    flags |= CALENDAR_EXEC_INPUT_FOLLOWER;
                    mix_delta = owner - owner_begin + 1;
                    wait_count = 0;
                }
                image.uses_cluster_input_share = true;
            }
            // A cluster follower can fall back to its producer's original DONE wait.
            result.polls_task_fanins[task] =
                result.polls_task_fanins[task] || wait_count != 0 || (flags & CALENDAR_EXEC_INPUT_FOLLOWER) != 0;
            if (graph != nullptr && graph->tasks[task].sink) flags |= CALENDAR_EXEC_SINK;
            image.store(
                offset, CalendarExecutionRow{
                            static_cast<uint32_t>(binding * sizeof(CalendarDispatch)), mix_delta,
                            static_cast<uint16_t>(percounter_order_block_idx(row.entry)),
                            static_cast<uint16_t>(percounter_order_block_num(row.entry)), wait_count, flags
                        }
            );
        }
    }
    return true;
}

struct RangeRecord {
    CalendarRange range;
    uint32_t timing;
    int32_t end_phase{-1};
};

inline uint32_t physical_task(uint32_t local, const CalendarPhase &phase, const std::vector<uint32_t> &body_base) {
    return phase.invocation < 0 ? phase.task_ids[local] : body_base[phase.invocation] + phase.task_ids[local];
}

inline uint32_t sole_sink(const CalendarPhase &phase) {
    std::vector<bool> consumed(phase.tasks.size(), false);
    for (const auto &row : phase.fanins)
        for (const int32_t input : row)
            consumed[input] = true;
    uint32_t result = UINT32_MAX;
    for (uint32_t i = 0; i < consumed.size(); ++i) {
        if (consumed[i]) continue;
        if (result != UINT32_MAX) return UINT32_MAX;
        result = i;
    }
    return result;
}

inline void materialize_fused_fanins(
    const CalendarPhase &phase, const CalendarWaitPlan &waits, RangeCalendarImage &image,
    std::vector<uint32_t> &fused_consumers, std::vector<bool> &fused_producers
) {
    if (waits.fused_fanin_credits.empty()) return;
    fused_consumers.assign(phase.tasks.size(), UINT32_MAX);
    fused_producers.resize(phase.tasks.size());
    for (size_t consumer = 0; consumer < phase.tasks.size(); ++consumer) {
        const uint32_t credits = waits.fused_fanin_credits[consumer];
        if (credits == 0) continue;
        const auto &inputs = waits.task_fanins[consumer];
        RangeCalendarImage::FusedFanin group{};
        group.producer_count = static_cast<uint32_t>(inputs.size());
        group.credits = credits;
        group.slot = image.fanin_slot_count++;
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto producer = inputs[i];
            group.producers[i] = phase.task_ids[producer];
            group.defer_mask |= uint32_t{phase.tasks[producer].may_defer} << i;
            fused_producers[producer] = true;
        }
        fused_consumers[consumer] = static_cast<uint32_t>(image.fused_fanins.size());
        image.fused_fanins.push_back(group);
    }
}

// One wait per physical worker per launch. The send list can contain several workers
// (fan-out); the ordinal identifies a source within its destination's wait.
struct PeerTask {
    std::vector<CalendarPeerSend> sends;
    uint16_t input_count{0};
    std::vector<uint32_t> spmd_targets;
    uint32_t first_spmd_receiver{UINT32_MAX};
    bool multiple_spmd_receivers{false};
    uint32_t token_begin{0};
    uint32_t fanout_index{UINT32_MAX};
};

struct CalendarPeerPlan {
    std::vector<std::pair<uint32_t, uint16_t>> row_flags;
    std::vector<std::pair<uint32_t, PeerTask>> tasks;
    std::vector<CalendarPeerEndpoint> endpoints;
    uint32_t fanout_count{0};
    uint32_t single_waits{0};
    uint32_t double_waits{0};
    uint32_t spmd_edges{0};
    uint32_t spmd_wait_rows{0};
};

inline bool emit_peer_notifications(
    RangeCalendarImage &image, const Template &tmpl, const CalendarPeerPlan &plan, std::vector<uint32_t> &fanout_offsets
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

struct VectorMixHandoff {
    uint32_t consumer{UINT32_MAX};
    uint32_t last_worker{UINT32_MAX};
    uint32_t follower_count{0};
    bool narrow_source{false};
    uint32_t source_cluster{UINT32_MAX};
    std::bitset<PLATFORM_MAX_BLOCKDIM> remote_leaders;
};

inline void plan_spmd_notifications(
    const CalendarPhase &phase, const Template &tmpl, const CalendarWaitPlan &waits,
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

inline CalendarPeerPlan plan_peer_notifications(
    const CalendarPhase &phase, const Template &tmpl, const CalendarWaitPlan &waits, bool enable_peer_hints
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

inline uint32_t emit_execution_extra(
    RangeCalendarImage &image, const CalendarExecutionExtra &execution, const PeerTask *peer,
    const std::vector<uint32_t> &fanout_offsets
) {
    if (peer == nullptr) return image.append_table(std::array{execution});
    if (!peer->spmd_targets.empty()) {
        const auto offset = image.allocate<CalendarSpmdPeerExtra>(1);
        const uint32_t count = static_cast<uint32_t>(peer->spmd_targets.size());
        if (offset == 0) return 0;
        const uint32_t fanout_offset = count == 1 ? 0 : fanout_offsets[peer->fanout_index];
        image.store(
            offset,
            CalendarSpmdPeerExtra{execution, {}, peer->spmd_targets.front(), count, peer->token_begin, fanout_offset}
        );
        if (peer->multiple_spmd_receivers) {
            image.waits.push_back(
                {static_cast<uint32_t>(offset + offsetof(CalendarSpmdPeerExtra, completion)),
                 RangeCalendarImage::WaitKind::COMPLETION, execution.task_id, 0}
            );
        }
        return offset;
    }
    if (peer->sends.size() > UINT16_MAX) return 0;
    const uint32_t offset = image.allocate<CalendarPeerExtra>(1);
    const uint32_t sends = image.append_table(peer->sends);
    if (offset == 0 || (!peer->sends.empty() && sends == 0)) return 0;
    image.store(
        offset, CalendarPeerExtra{execution, sends, static_cast<uint16_t>(peer->sends.size()), peer->input_count}
    );
    return offset;
}

}  // namespace range_calendar_detail

inline bool build_range_calendar(
    const std::vector<RangeCalendarInput> &inputs, const GraphPlanInput &graphs, uint32_t outer_count,
    uint32_t clusters, RangeCalendarImage *out, const SchedulerTaskMetadata *pmu_outer_tasks = nullptr,
    bool enable_peer_hints = true
) {
    using namespace range_calendar_detail;
    if (clusters == 0 || clusters > PLATFORM_MAX_BLOCKDIM || out == nullptr) return false;
    RangeCalendarImage image;
    image.bytes.resize(sizeof(CalendarRangeHeader));
    std::vector<uint32_t> body_base;
    uint32_t total_tasks = outer_count;
    for (size_t i = 0; i < graphs.invocation_count; ++i) {
        const auto &graph = graphs.invocations[i];
        const size_t tasks = graphs.templates[graph.template_index].tasks.size();
        if (tasks > UINT32_MAX - total_tasks) return false;
        body_base.push_back(total_tasks);
        total_tasks += static_cast<uint32_t>(tasks);
    }
    image.completion.tasks.resize(total_tasks);
    CompletionChains chains(image.completion);
    const uint32_t patch_offset = graphs.invocation_count == 0 ? 0 : image.allocate<CalendarDispatchPatch>(total_tasks);
    if (graphs.invocation_count != 0 && patch_offset == 0) return false;

    const uint32_t workers = clusters * 3;
    std::vector<std::vector<RangeRecord>> ranges(workers);
    std::map<const CalendarPlan *, Template> templates;
    uint32_t sequence_base = 0;
    bool has_deferred_tasks = false;
    for (uint32_t p = 0; p < inputs.size(); ++p) {
        const auto &input = inputs[p];
        if (input.phase == nullptr || input.plan == nullptr) return false;
        const auto &phase = *input.phase;
        const auto &plan = *input.plan;
        const auto *invocation = phase.invocation < 0 ? nullptr : &graphs.invocations[phase.invocation];
        const auto *graph = invocation == nullptr ? nullptr : &graphs.templates[invocation->template_index];
        const int32_t shell = invocation == nullptr ? -1 : static_cast<int32_t>(invocation->shell_task_id);
        if (shell >= 0) image.graph_shells.push_back(static_cast<uint32_t>(shell));
        const uint32_t base = graph == nullptr ? 0 : body_base[phase.invocation];
        auto [entry, inserted] = templates.try_emplace(input.plan.get());
        auto &tmpl = entry->second;
        const bool ordinary = inputs.size() == 1 && graphs.invocation_count == 0;
        if (inserted && !emit_template(image, phase, plan, graph, clusters, ordinary, tmpl)) return false;
        const bool changed_waits = !tmpl.barrier_waits.row_waits.empty();
        const auto &waits = changed_waits ? tmpl.barrier_waits : plan.waits;

        std::vector<uint32_t> fused_consumers;
        std::vector<bool> fused_producers;
        std::shared_ptr<const CalendarPeerPlan> peers;
        std::vector<uint32_t> peer_fanout_offsets;
        if (ordinary) {
            materialize_fused_fanins(phase, waits, image, fused_consumers, fused_producers);
            // A cached peer plan describes the original placement and waits.
            // After a cut changes the waits, plan notifications from the emitted rows.
            if (changed_waits) {
                peers = std::make_shared<const CalendarPeerPlan>(
                    plan_peer_notifications(phase, tmpl, waits, enable_peer_hints)
                );
            } else {
                auto &cached_peers = plan.peer_plans[enable_peer_hints];
                peers = std::atomic_load(&cached_peers);
                if (peers == nullptr) {
                    auto built = std::make_shared<const CalendarPeerPlan>(
                        plan_peer_notifications(phase, tmpl, waits, enable_peer_hints)
                    );
                    if (std::atomic_compare_exchange_strong(&cached_peers, &peers, built)) peers = std::move(built);
                }
            }
            if (!emit_peer_notifications(image, tmpl, *peers, peer_fanout_offsets)) return false;
        }
        std::vector<bool> polled(phase.tasks.size(), false);
        for (size_t task = 0; task < phase.tasks.size(); ++task) {
            if (!tmpl.polls_task_fanins[task]) continue;
            for (int32_t predecessor : waits.task_fanins[task]) {
                if (predecessor < 0 || static_cast<size_t>(predecessor) >= polled.size()) return false;
                polled[predecessor] = true;
            }
        }
        auto no_counter = fused_producers;
        if (image.barrier_count != 0) {
            image.barrier_only_completion.resize(total_tasks);
            no_counter.resize(phase.tasks.size());
            for (const auto &producers : tmpl.barrier_inputs) {
                for (int32_t predecessor : producers) {
                    if (polled[predecessor]) continue;
                    const uint32_t global = physical_task(predecessor, phase, body_base);
                    no_counter[predecessor] = true;
                    image.barrier_only_completion[global] = true;
                    polled[predecessor] = true;
                }
            }
        }
        if (FILE *audit = open_calendar_audit(); audit != nullptr) {
            std::fprintf(audit, "PHASE %u %u %d %zu\n", p, clusters, ordinary, phase.tasks.size());
            for (uint32_t t = 0; t < phase.tasks.size(); ++t) {
                const auto &task = phase.tasks[t];
                const auto rejected =
                    tmpl.audit_rejected.empty() ? std::array<int32_t, 3>{-1, -1, -1} : tmpl.audit_rejected[t];
                std::fprintf(
                    audit, "TASK %u %u %u %u %d %d %d %u %d %d %d %d %d %d %d %u %d\n", t,
                    physical_task(t, phase, body_base), static_cast<unsigned>(task.active_mask),
                    static_cast<unsigned>(calendar_barrier_kind(task, clusters)), task.block_num, task.has_predicate,
                    task.barrier_resources_available, tmpl.audit_join_roles.empty() ? 0U : tmpl.audit_join_roles[t],
                    !tmpl.barrier_tasks.empty() && tmpl.barrier_tasks[t],
                    !tmpl.entry_barriers.empty() && tmpl.entry_barriers[t],
                    tmpl.barrier_predecessors.empty() ? -1 : tmpl.barrier_predecessors[t], rejected[0], rejected[1],
                    rejected[2], static_cast<int>(tmpl.polls_task_fanins[t]),
                    tmpl.handoffs.empty() ? 0U : static_cast<unsigned>(tmpl.handoffs[t]),
                    !no_counter.empty() && no_counter[t]
                );
                const auto print_fanin = [&](const char *label, const auto &values) {
                    if (values.empty()) return;
                    std::fprintf(audit, "%s %u", label, t);
                    for (int32_t predecessor : values)
                        std::fprintf(audit, " %d", predecessor);
                    std::fprintf(audit, "\n");
                };
                print_fanin("INPUT", phase.fanins[t]);
                print_fanin("WAIT", waits.task_fanins[t]);
            }
            for (uint32_t worker = 0; worker < workers; ++worker) {
                std::fprintf(audit, "LANE %u", worker);
                for (uint32_t i = plan.indices[worker]; i < plan.indices[worker + 1]; ++i)
                    std::fprintf(audit, " %d", percounter_order_task_id(plan.rows[i].entry));
                std::fprintf(audit, "\n");
            }
            std::fclose(audit);
        }
        if (!chains.append_phase(
                phase, base, static_cast<uint32_t>(shell), graph == nullptr ? 0 : graph->sink_subtask_total, no_counter
            ))
            return false;

        std::vector<uint32_t> exit_tasks;
        for (uint32_t task = 0; task < phase.tasks.size(); ++task)
            if (!polled[task] && phase.tasks[task].active_mask != 0)
                exit_tasks.push_back(physical_task(task, phase, body_base));
        const uint32_t exit_offset = image.allocate<CalendarWait>(exit_tasks.size());
        if (!exit_tasks.empty() && exit_offset == 0) return false;
        for (size_t i = 0; i < exit_tasks.size(); ++i)
            image.waits.push_back(
                {static_cast<uint32_t>(exit_offset + i * sizeof(CalendarWait)),
                 RangeCalendarImage::WaitKind::COMPLETION, exit_tasks[i], 0}
            );

        // Each Graph's patch writes own cache lines. Immutable range/wait
        // records may be read by other cores while it is being materialized.
        if (graph != nullptr) image.bytes.resize((image.bytes.size() + 63U) & ~size_t{63U});
        const uint32_t bindings = image.allocate<CalendarDispatch>(tmpl.binding_count);
        if (bindings == 0) return false;
        if (graph != nullptr) image.bytes.resize((image.bytes.size() + 63U) & ~size_t{63U});

        size_t next_peer = 0;
        for (uint32_t task = 0; task < phase.tasks.size(); ++task) {
            const uint32_t global = physical_task(task, phase, body_base);
            const auto &task_input = phase.tasks[task];
            if (task_input.sync_start) {
                const uint32_t domain = task_input.is_mix ? 2 : task_input.core_type_index;
                image.sync_widths[domain] =
                    std::max(image.sync_widths[domain], static_cast<uint64_t>(task_input.block_num));
            }
            uint32_t wait_offset = 0;
            if (tmpl.polls_task_fanins[task]) {
                const auto &producers = waits.task_fanins[task];
                const bool fanin = waits.summarized_fanins[task];
                const uint32_t group = fused_consumers.empty() ? UINT32_MAX : fused_consumers[task];
                wait_offset = image.allocate<CalendarWait>(producers.size() + fanin);
                if (wait_offset == 0) return false;
                if (group != UINT32_MAX) {
                    image.waits.push_back({wait_offset, RangeCalendarImage::WaitKind::FUSED_FANIN, group, 0});
                } else if (fanin) {
                    image.waits.push_back(
                        {wait_offset, RangeCalendarImage::WaitKind::FANIN, image.fanin_slot_count++,
                         static_cast<uint32_t>(producers.size())}
                    );
                }
                const auto kind = group != UINT32_MAX ? RangeCalendarImage::WaitKind::FUSED_PRODUCER :
                                                        RangeCalendarImage::WaitKind::COMPLETION;
                for (size_t i = 0; i < producers.size(); ++i) {
                    const int32_t producer = producers[i];
                    if (producer < 0 || static_cast<uint32_t>(producer) >= task) return false;
                    image.waits.push_back(
                        {static_cast<uint32_t>(wait_offset + (i + fanin) * sizeof(CalendarWait)), kind,
                         physical_task(producer, phase, body_base), 0}
                    );
                }
            }
            const int32_t slot = task_input.timing_slot;
            const bool timed = !task_input.inline_completed && slot >= 0 && slot < NUM_TASK_TIMING_SLOTS;
            image.has_task_timing |= timed;
            const auto prefetch =
                graph == nullptr ? CalendarArgumentPrefetch{} : graph->tasks[phase.task_ids[task]].prefetch;
            has_deferred_tasks |= task_input.active_mask != 0 && task_input.may_defer;
            uint32_t barrier_wait = 0;
            uint32_t barrier_count = 0;
            if (!tmpl.barrier_inputs.empty()) {
                const auto &barrier_producers = tmpl.barrier_inputs[task];
                const auto may_defer = [&](int32_t producer) {
                    return phase.tasks[producer].may_defer;
                };
                barrier_count =
                    static_cast<uint32_t>(std::count_if(barrier_producers.begin(), barrier_producers.end(), may_defer));
                if (barrier_count != 0) {
                    barrier_wait = image.allocate<CalendarWait>(barrier_count);
                    if (barrier_wait == 0) return false;
                }
                uint32_t i = 0;
                for (int32_t producer : barrier_producers) {
                    if (!may_defer(producer)) continue;
                    const uint32_t physical = physical_task(producer, phase, body_base);
                    const auto &shape = phase.tasks[producer];
                    const auto credits = static_cast<uint32_t>(shape.block_num) * shape.subtask_count;
                    const auto kind = image.barrier_only_completion[physical] ?
                                          RangeCalendarImage::WaitKind::BARRIER_DEFER :
                                          RangeCalendarImage::WaitKind::COMPLETION;
                    image.waits.push_back(
                        {static_cast<uint32_t>(barrier_wait + i * sizeof(CalendarWait)), kind, physical, credits}
                    );
                    ++i;
                }
            }
            const CalendarExecutionExtra extra{
                global,
                phase.task_ids[task],
                shell,
                timed ? slot : TASK_TIMING_SLOT_NONE,
                0,
                0,
                prefetch,
                barrier_wait,
                barrier_count,
                task_input.may_defer,
                task_input.observe_cache
            };
            const PeerTask *peer = nullptr;
            if (peers != nullptr && next_peer < peers->tasks.size() && peers->tasks[next_peer].first == task)
                peer = &peers->tasks[next_peer++].second;
            const uint32_t extra_offset = emit_execution_extra(image, extra, peer, peer_fanout_offsets);
            if (extra_offset == 0) return false;
            image.extras.push_back({extra_offset, global, shell});
            CalendarDispatchPatch patch{};
            if (task_input.has_predicate) patch.predicate_extra_offset = extra_offset;
            for (uint32_t role = 0; role < 3; ++role) {
                const uint32_t index = tmpl.binding_indexes[task][role];
                if (index == UINT32_MAX) continue;
                const auto offset = static_cast<uint32_t>(bindings + index * sizeof(CalendarDispatch));
                image.store(
                    offset,
                    CalendarDispatch{0, 0, 0, wait_offset == 0 ? 0 : wait_offset - bindings, extra_offset - bindings}
                );
                image.dispatches.push_back({offset, global, shell, role});
                if (graph != nullptr && task_input.active_mask != 0) patch.dispatch_offsets[role] = offset;
            }
            if (graph != nullptr) image.store(patch_offset + global * sizeof(CalendarDispatchPatch), patch);
        }

        const uint32_t samples = input.sample ? image.allocate<CalendarTiming>(plan.rows.size()) : 0;
        if (input.sample && samples == 0) return false;
        image.sample_offsets.push_back(samples);

        const uint32_t pmu = pmu_outer_tasks == nullptr ? 0 : image.allocate<CalendarPmuCell>(plan.rows.size());
        if (pmu_outer_tasks != nullptr) {
            if (pmu == 0) return false;
            for (uint32_t i = 0; i < plan.rows.size(); ++i) {
                const auto row = image.load<CalendarExecutionRow>(tmpl.rows_offset + i * sizeof(CalendarExecutionRow));
                if ((row.flags & CALENDAR_EXEC_CONTROL) != 0) continue;
                const auto task = static_cast<uint32_t>(percounter_order_task_id(plan.rows[i].entry));
                const uint32_t role = row.flags & CALENDAR_EXEC_ROLE_MASK;
                const auto kernel_id = graph == nullptr ? pmu_outer_tasks[phase.task_ids[task]].kernel_ids[role] :
                                                          graph->tasks[phase.task_ids[task]].kernel_ids[role];
                if (kernel_id == UINT16_MAX) return false;
                CalendarPmuCell cell{};
                cell.kernel_id = kernel_id;
                image.store(pmu + i * sizeof(CalendarPmuCell), cell);
            }
        }

        RangeCalendarImage::PhaseEnd end{};
        if (shell >= 0) {
            end.task = static_cast<uint32_t>(shell);
        } else if (const uint32_t sink = sole_sink(phase); sink != UINT32_MAX) {
            end.task = physical_task(sink, phase, body_base);
        }
        if (p + 1 < inputs.size() && end.task == UINT32_MAX) end.slot = image.phase_slot_count++;

        // Poll otherwise unobserved defer records after this worker's final row.
        // Other workers can finish their ranges while this one settles the records.
        uint32_t exit_worker = 0;
        if (!exit_tasks.empty()) {
            while (exit_worker < workers && plan.indices[exit_worker] == plan.indices[exit_worker + 1])
                ++exit_worker;
            if (exit_worker == workers) return false;
        }

        uint32_t longest = 0;
        for (uint32_t worker = 0; worker < workers; ++worker) {
            const uint32_t first = plan.indices[worker];
            const uint32_t last = plan.indices[worker + 1];
            longest = std::max(longest, last - first);
            uint32_t need = 0;
            const auto required = [&](uint32_t row) {
                const uint32_t task = static_cast<uint32_t>(percounter_order_task_id(plan.rows[row].entry));
                return std::min(
                    static_cast<uint32_t>(phase.tasks.size()),
                    (task / PERCOUNTER_GRAPH_SLICE_TASKS + 1) * PERCOUNTER_GRAPH_SLICE_TASKS
                );
            };
            for (uint32_t begin = first; begin < last;) {
                need = invocation == nullptr ? 0 : std::max(need, required(begin));
                uint32_t limit = begin + 1;
                while (limit < last && (invocation == nullptr || required(limit) <= need))
                    ++limit;
                const bool previous_phase = begin == first && p != 0;
                const uint32_t num_waits = previous_phase + (invocation != nullptr);
                const uint32_t wait_offset = image.allocate<CalendarWait>(num_waits);
                if (num_waits != 0 && wait_offset == 0) return false;
                if (previous_phase)
                    image.waits.push_back({wait_offset, RangeCalendarImage::WaitKind::PHASE_END, p - 1, 0});
                if (invocation != nullptr)
                    image.waits.push_back(
                        {static_cast<uint32_t>(wait_offset + previous_phase * sizeof(CalendarWait)),
                         RangeCalendarImage::WaitKind::MATERIALIZED, static_cast<uint32_t>(shell), need}
                    );
                const bool tail = limit == last && end.slot != UINT32_MAX;
                const bool settle = limit == last && worker == exit_worker && !exit_tasks.empty();
                if (tail) ++end.contributors;
                ranges[worker].push_back(
                    {{static_cast<uint32_t>(tmpl.rows_offset + begin * sizeof(CalendarExecutionRow)), limit - begin,
                      bindings, wait_offset, num_waits, sequence_base, 0, settle ? exit_offset : 0,
                      settle ? static_cast<uint32_t>(exit_tasks.size()) : 0,
                      shell < 0 ? UINT32_MAX : static_cast<uint32_t>(shell), begin - first,
                      pmu == 0 ? 0 : static_cast<uint32_t>(pmu + begin * sizeof(CalendarPmuCell))},
                     samples == 0 ? 0 : static_cast<uint32_t>(samples + begin * sizeof(CalendarTiming)),
                     tail ? static_cast<int32_t>(p) : -1}
                );
                begin = limit;
            }
        }
        image.phase_ends.push_back(end);
        if (longest == 0 || longest > UINT32_MAX - sequence_base) return false;
        sequence_base += longest;
    }

    uint32_t total_ranges = 0;
    bool sampled = false;
    for (const auto &worker : ranges) {
        if (worker.size() > UINT32_MAX - total_ranges) return false;
        total_ranges += static_cast<uint32_t>(worker.size());
        sampled |= std::any_of(worker.begin(), worker.end(), [](const auto &range) {
            return range.timing != 0;
        });
    }
    const uint32_t worker_offset = image.allocate<uint32_t>(workers + 1);
    const uint32_t ranges_offset = image.allocate<CalendarRange>(std::max(1U, total_ranges));
    const uint32_t sample_indexes = image.allocate<uint32_t>(sampled ? total_ranges : 0);
    const uint64_t slots = uint64_t{image.completion.slot_count} + image.phase_slot_count + image.fanin_slot_count;
    if (slots > UINT32_MAX) return false;
    const uint32_t notify_slots = image.allocate<uint64_t>(slots);
    if (worker_offset == 0 || ranges_offset == 0 || (sampled && sample_indexes == 0) ||
        (slots != 0 && notify_slots == 0))
        return false;
    uint32_t index = 0;
    for (uint32_t worker = 0; worker < workers; ++worker) {
        image.store(worker_offset + worker * sizeof(uint32_t), index);
        if (!ranges[worker].empty()) image.range_worker_end[worker < clusters ? 0 : 1] = worker + 1;
        for (const auto &record : ranges[worker]) {
            const auto offset = static_cast<uint32_t>(ranges_offset + index * sizeof(CalendarRange));
            image.store(offset, record.range);
            if (sampled) image.store(sample_indexes + index * sizeof(uint32_t), record.timing);
            if (record.end_phase >= 0) image.tails.push_back({offset, static_cast<uint32_t>(record.end_phase)});
            ++index;
        }
    }
    image.store(worker_offset + workers * sizeof(uint32_t), index);
    image.store(
        0, CalendarRangeHeader{
               workers, worker_offset, ranges_offset, total_ranges, patch_offset, sample_indexes, notify_slots,
               static_cast<uint32_t>(slots), image.peer_endpoints_offset, image.peer_fanouts_offset,
               image.barrier_kinds_offset, image.barrier_count, has_deferred_tasks
           }
    );
    *out = std::move(image);
    return true;
}

inline uint64_t range_add_command(const PercounterCounter &counter) {
    return a5_soc_sram_add_address(counter.completion_notify_address);
}

inline CalendarWait range_completion_wait(const PercounterCounter &counter, uint32_t task) {
    if (counter.calendar_defer_bit == 0)
        return {counter.completion_notify_address | CALENDAR_WAIT_NOTIFY, counter.completion_notify_target};
    const auto bit = static_cast<uint32_t>(__builtin_ctz(counter.calendar_defer_bit));
    return {
        counter.completion_notify_address | CALENDAR_WAIT_DEFER,
        (uint64_t{task} << 32) | (uint64_t{bit} << 24) | counter.completion_notify_target
    };
}

inline bool bind_range_calendar(
    RangeCalendarImage &image, uint64_t base, const PercounterLayout &layout, void *host,
    const std::vector<uint64_t> &notifications
) {
    const auto header = image.load<CalendarRangeHeader>(0);
    if (image.completion.tasks.size() != layout.task_count || notifications.size() != header.notify_slots_count)
        return false;
    for (size_t i = 0; i < notifications.size(); ++i) {
        if (a5_soc_sram_add_address(notifications[i]) == 0) return false;
        image.store(header.notify_slots_offset + static_cast<uint32_t>(i * sizeof(uint64_t)), notifications[i]);
    }
    auto *counters = region_at<PercounterCounter>(host, layout.counters_offset);
    for (size_t task_id = 0; task_id < image.completion.tasks.size(); ++task_id) {
        const auto &mapped = image.completion.tasks[task_id];
        if (mapped.slot == UINT32_MAX) continue;
        if (mapped.slot >= image.completion.slot_count) return false;
        auto &counter = counters[task_id];
        counter.completion_notify_address = notifications[mapped.slot];
        counter.completion_notify_target = mapped.target;
        counter.calendar_defer_bit = mapped.defer_bit;
    }
    auto *control = region_at<PercounterControl>(host, layout.control_offset);
    std::copy(image.sync_widths.begin(), image.sync_widths.end(), control->max_sync_blocks);
    std::map<uint32_t, uint64_t> ready_address;
    if (layout.graph_invocation_count != 0) {
        auto *records = region_at<PercounterGraphInvocation>(host, layout.graph_invocations_offset);
        std::map<uint32_t, PercounterGraphInvocation> by_shell;
        for (uint32_t i = 0; i < layout.graph_invocation_count; ++i)
            by_shell.emplace(static_cast<uint32_t>(records[i].shell_task_id), records[i]);
        if (by_shell.size() != image.graph_shells.size()) return false;
        for (size_t i = 0; i < image.graph_shells.size(); ++i) {
            const uint32_t shell = image.graph_shells[i];
            const auto record = by_shell.find(shell);
            if (record == by_shell.end()) return false;
            records[i] = record->second;
            ready_address.emplace(
                shell, base + layout.graph_invocations_offset + i * sizeof(PercounterGraphInvocation) +
                           offsetof(PercounterGraphInvocation, calendar_ready)
            );
        }
    }
    const size_t first_phase_slot = image.completion.slot_count;
    const size_t first_fanin_slot = first_phase_slot + image.phase_slot_count;
    for (const auto &group : image.fused_fanins) {
        const size_t slot = first_fanin_slot + group.slot;
        if (slot >= notifications.size()) return false;
        for (uint32_t member = 0; member < group.producer_count; ++member) {
            const uint32_t producer = group.producers[member];
            if (producer >= layout.task_count || counters[producer].completion_notify_address != 0) return false;
            auto &counter = counters[producer];
            counter.completion_notify_address = notifications[slot];
            counter.completion_notify_target = group.credits;
            if ((group.defer_mask & (uint32_t{1} << member)) != 0)
                counter.calendar_defer_bit = uint32_t{1} << (24 + member);
        }
    }
    std::vector<CalendarWait> phase_waits(image.phase_ends.size());
    std::vector<uint64_t> phase_add(image.phase_ends.size(), 0);
    for (size_t phase = 0; phase < image.phase_ends.size(); ++phase) {
        const auto &end = image.phase_ends[phase];
        if (end.task != UINT32_MAX) {
            const auto &counter = counters[end.task];
            if (counter.completion_notify_address == 0 || image.completion.tasks[end.task].slot == UINT32_MAX)
                return false;
            phase_waits[phase] = range_completion_wait(counter, end.task);
        } else if (end.slot != UINT32_MAX) {
            const uint64_t set = notifications[first_phase_slot + end.slot];
            phase_waits[phase] = {set | CALENDAR_WAIT_NOTIFY, end.contributors};
            phase_add[phase] = a5_soc_sram_add_address(set);
        }
    }
    for (const auto &patch : image.waits) {
        switch (patch.kind) {
        case RangeCalendarImage::WaitKind::COMPLETION:
        case RangeCalendarImage::WaitKind::FUSED_PRODUCER: {
            if (patch.index >= layout.task_count || counters[patch.index].completion_notify_address == 0) return false;
            const bool fused = image.completion.tasks[patch.index].slot == UINT32_MAX;
            if (fused != (patch.kind == RangeCalendarImage::WaitKind::FUSED_PRODUCER)) return false;
            image.store(patch.offset, range_completion_wait(counters[patch.index], patch.index));
            break;
        }
        case RangeCalendarImage::WaitKind::BARRIER_DEFER:
            if (patch.index >= layout.task_count || patch.target == 0 || patch.target > CALENDAR_COUNT_MASK)
                return false;
            image.store(
                patch.offset, CalendarWait{CALENDAR_WAIT_GM_TARGET, (uint64_t{patch.index} << 32) | patch.target}
            );
            break;
        case RangeCalendarImage::WaitKind::PHASE_END:
            if (patch.index >= phase_waits.size() || phase_waits[patch.index].read_cmd == 0) return false;
            image.store(patch.offset, phase_waits[patch.index]);
            break;
        case RangeCalendarImage::WaitKind::FANIN: {
            const size_t slot = first_fanin_slot + patch.index;
            if (slot >= notifications.size()) return false;
            image.store(patch.offset, CalendarWait{notifications[slot] | CALENDAR_WAIT_NOTIFY, patch.target});
            break;
        }
        case RangeCalendarImage::WaitKind::FUSED_FANIN: {
            if (patch.index >= image.fused_fanins.size()) return false;
            const auto &group = image.fused_fanins[patch.index];
            const size_t slot = first_fanin_slot + group.slot;
            if (slot >= notifications.size()) return false;
            const uint64_t target = (uint64_t{group.producer_count} << 32) | group.credits;
            image.store(patch.offset, CalendarWait{notifications[slot] | CALENDAR_WAIT_FUSED_FANIN, target});
            break;
        }
        case RangeCalendarImage::WaitKind::MATERIALIZED:
            if (const auto ready = ready_address.find(patch.index); ready != ready_address.end())
                image.store(patch.offset, CalendarWait{ready->second | CALENDAR_WAIT_GM_TARGET, patch.target});
            else return false;
            break;
        }
    }
    for (const auto &patch : image.dispatches) {
        auto record = image.load<CalendarDispatch>(patch.offset);
        const auto &counter = counters[patch.global_task];
        const bool barrier_only =
            !image.barrier_only_completion.empty() && image.barrier_only_completion[patch.global_task];
        if (counter.completion_notify_address == 0 && !barrier_only) return false;
        record.done_add_cmd = barrier_only ? 0 : range_add_command(counter);
        if (patch.shell < 0) {
            record.kernel_entry = counter.function_addresses[patch.role];
            record.args_address = counter.arguments_address;
        }
        image.store(patch.offset, record);
    }
    for (const auto &patch : image.extras) {
        auto extra = image.load<CalendarExecutionExtra>(patch.offset);
        if (patch.shell >= 0) extra.shell_add_cmd = range_add_command(counters[patch.shell]);
        else {
            extra.predicate_address = counters[patch.global_task].predicate_address;
            extra.prefetch = counters[patch.global_task].prefetch;
        }
        image.store(patch.offset, extra);
    }
    for (const auto &tail : image.tails) {
        if (tail.phase >= phase_add.size()) return false;
        auto range = image.load<CalendarRange>(tail.range);
        range.tail_add_cmd = phase_add[tail.phase];
        image.store(tail.range, range);
    }
    return true;
}

}  // namespace simpler::percounter
