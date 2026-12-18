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

#include "calendar_template.h"

#include <algorithm>
#include <limits>
#include <optional>

#include "calendar_plan.h"
#include "calendar_phases.h"

namespace simpler::percounter::range_calendar_detail {

namespace {

CalendarBarrierKind source_barrier_kind(CalendarBarrierKind kind) {
    if (kind == CalendarBarrierKind::CubeToMix) return CalendarBarrierKind::Cube;
    if (kind == CalendarBarrierKind::VectorToMix) return CalendarBarrierKind::Vector;
    return kind;
}

uint32_t calendar_barrier_domain(CalendarBarrierKind kind) {
    return static_cast<uint32_t>(source_barrier_kind(kind)) - 1;
}

void validate_calendar_wave_domain(
    const RangeCalendarTemplate &table, uint32_t begin, uint32_t end, CalendarBarrierKind kind,
    std::vector<CalendarBarrierKind> &kinds
) {
    if (std::find(kinds.begin(), kinds.end(), kind) == kinds.end()) return;
    constexpr uint32_t absent = UINT32_MAX;
    const auto task_at = [&](uint32_t row) {
        return static_cast<uint32_t>(percounter_order_task_id(table.rows[row].entry));
    };
    // Every candidate has exactly one row on each lane in its domain.
    std::vector<uint32_t> next_worker(kinds.size(), begin);
    for (uint32_t worker = begin; worker < end; ++worker) {
        for (uint32_t row = table.indexes[worker]; row < table.indexes[worker + 1]; ++row) {
            const auto task = task_at(row);
            if (kinds[task] != kind) continue;
            if (next_worker[task] == worker) ++next_worker[task];
            else kinds[task] = CalendarBarrierKind::None;
        }
    }
    for (size_t task = 0; task < kinds.size(); ++task) {
        if (kinds[task] == kind && next_worker[task] != end) kinds[task] = CalendarBarrierKind::None;
    }

    std::vector<uint32_t> cuts;
    std::vector<uint32_t> ranks(kinds.size(), absent);
    for (uint32_t row = table.indexes[begin]; row < table.indexes[begin + 1]; ++row) {
        const auto task = task_at(row);
        if (kinds[task] != kind) continue;
        ranks[task] = static_cast<uint32_t>(cuts.size());
        cuts.push_back(task);
    }
    if (cuts.empty()) return;

    // Relative order must agree with the first lane. Prefix maxima and suffix
    // minima identify both ends of every inversion in that order.
    for (uint32_t worker = begin + 1; worker < end; ++worker) {
        uint32_t highest = 0;
        uint32_t lowest = absent;
        for (uint32_t row = table.indexes[worker]; row < table.indexes[worker + 1]; ++row) {
            const auto task = task_at(row);
            const auto rank = ranks[task];
            if (rank == absent) continue;
            if (rank < highest) kinds[task] = CalendarBarrierKind::None;
            highest = std::max(highest, rank);
        }
        for (uint32_t row = table.indexes[worker + 1]; row > table.indexes[worker]; --row) {
            const auto task = task_at(row - 1);
            const auto rank = ranks[task];
            if (rank == absent) continue;
            if (rank > lowest) kinds[task] = CalendarBarrierKind::None;
            lowest = std::min(lowest, rank);
        }
    }
    cuts.erase(
        std::remove_if(
            cuts.begin(), cuts.end(),
            [&](uint32_t task) {
                return kinds[task] != kind;
            }
        ),
        cuts.end()
    );
    if (cuts.empty()) return;

    // The remaining cuts have the same order on every lane. Each task spans
    // the cuts between its earliest and latest gaps in that common order.
    std::vector<uint32_t> earliest(kinds.size(), absent), latest(kinds.size());
    for (uint32_t worker = begin; worker < end; ++worker) {
        uint32_t gap = 0;
        for (uint32_t row = table.indexes[worker]; row < table.indexes[worker + 1]; ++row) {
            const auto task = task_at(row);
            if (kinds[task] == kind) {
                ++gap;
                continue;
            }
            earliest[task] = std::min(earliest[task], gap);
            latest[task] = std::max(latest[task], gap);
        }
    }
    std::vector<int64_t> crossings(cuts.size() + 1);
    for (size_t task = 0; task < kinds.size(); ++task) {
        if (earliest[task] >= latest[task]) continue;
        ++crossings[earliest[task]];
        --crossings[latest[task]];
    }
    int64_t split_tasks = 0;
    for (size_t i = 0; i < cuts.size(); ++i) {
        split_tasks += crossings[i];
        if (split_tasks != 0) kinds[cuts[i]] = CalendarBarrierKind::None;
    }
}

void validate_calendar_wave_cuts(
    const RangeCalendarTemplate &table, uint32_t clusters, std::vector<CalendarBarrierKind> &kinds
) {
    validate_calendar_wave_domain(table, 0, clusters, CalendarBarrierKind::Cube, kinds);
    validate_calendar_wave_domain(table, clusters, table.worker_count, CalendarBarrierKind::Vector, kinds);
    validate_calendar_wave_domain(table, 0, table.worker_count, CalendarBarrierKind::Mix, kinds);
}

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

// A cut is a shared event between rows. A row cannot start until the previous
// row on its lane, its local join, and all of its data producers can finish.
std::optional<std::vector<size_t>> order_calendar_cuts(
    const CalendarPhase &phase, const RangeCalendarTemplate &table, uint32_t clusters,
    const std::vector<size_t> &existing
) {
    const size_t inputs = table.rows.size() + table.joins.size();
    const size_t ends = inputs + phase.tasks.size();
    const size_t cuts = ends + phase.tasks.size();
    const size_t count = cuts + 2 * phase.tasks.size();
    CalendarCutGraph graph(count, table.rows.size() * 5);
    for (size_t task = 0; task < phase.tasks.size(); ++task)
        for (int32_t pred : phase.fanins[task])
            if (!phase.tasks[pred].inline_completed) graph.add(ends + pred, inputs + task);
    if (!table.handoffs.empty()) {
        // Bounds on outstanding cross-group releases use the existing order.
        for (size_t i = 1; i < existing.size(); ++i)
            graph.add(cuts + existing[i - 1], cuts + existing[i]);
    }
    for (uint32_t worker = 0; worker < table.worker_count; ++worker) {
        const uint32_t lane = worker < clusters ? 0U : 1U + (worker - clusters) % 2U;
        size_t previous = count;
        for (uint32_t i = table.indexes[worker]; i < table.indexes[worker + 1]; ++i) {
            const auto &row = table.rows[i];
            const size_t task = percounter_order_task_id(row.entry);
            const size_t entry = cuts + 2 * task;
            if (table.has_entry(task)) {
                if (previous != count) graph.add(previous, entry);
                previous = entry;
            }
            const size_t gate = row.local_join == CALENDAR_NO_JOIN ? i : table.rows.size() + row.local_join;
            if (previous != count) {
                graph.add(previous, gate);
                if (phase.tasks[task].sync_start) graph.add(previous, inputs + task);
            }
            if (!table.handoffs.empty() && calendar_handoff_receives(table.handoffs[task], lane))
                graph.add(cuts + 2 * table.barrier_predecessors[task] + 1, gate);
            graph.add(inputs + task, gate);
            if (gate != i) graph.add(gate, i);
            graph.add(i, ends + task);
            previous = i;
            if (table.exit_barriers[task]) {
                graph.add(i, entry + 1);
                previous = entry + 1;
            }
        }
    }
    std::vector<size_t> order, result;
    if (!graph.order_events(order)) return std::nullopt;
    for (size_t event : order) {
        if (event < cuts) continue;
        const size_t cut = event - cuts;
        if (cut % 2 == 0 ? table.has_entry(cut / 2) : table.exit_barriers[cut / 2]) result.push_back(cut);
    }
    return result;
}

using WorkerRows = std::vector<std::vector<std::pair<uint32_t, uint32_t>>>;

template <typename Ordered>
std::optional<std::vector<size_t>> add_calendar_cuts(
    const CalendarPhase &phase, RangeCalendarTemplate &table, uint32_t clusters,
    const std::vector<CalendarBarrierKind> &kinds, const std::vector<std::vector<int32_t>> &ordinary_fanins,
    const WorkerRows &task_rows, bool allow_entries, const Ordered &ordered, size_t *cut_order_checks
) {
    const size_t task_count = phase.tasks.size();
    table.entry_kinds.resize(task_count, CalendarBarrierKind::None);
    auto &exits = table.exit_barriers;
    std::vector<bool> replaced(task_count);
    std::vector<size_t> existing;
    for (size_t task = 0; task < task_count; ++task) {
        if (table.has_entry(task)) {
            existing.push_back(2 * task);
            if (table.barrier_predecessors[task] >= 0) replaced[table.barrier_predecessors[task]] = true;
        }
        if (exits[task]) existing.push_back(2 * task + 1);
    }
    const auto none = static_cast<uint32_t>(table.rows.size());
    std::vector<bool> has_local_consumer(task_count);
    for (size_t task = 0; task < task_count; ++task) {
        // Rows are grouped by worker, with every Cube before every Vector.
        const auto &rows = task_rows[task];
        for (int32_t input : ordinary_fanins[task]) {
            const auto kind = kinds[input];
            if (rows.empty() || kind == CalendarBarrierKind::Mix ||
                (kind == CalendarBarrierKind::Cube && rows.back().first < clusters) ||
                (kind == CalendarBarrierKind::Vector && rows.front().first >= clusters))
                has_local_consumer[input] = true;
        }
    }

    std::vector<uint32_t> arrival(table.worker_count);
    std::vector<size_t> candidates;
    const auto has_scope = [](CalendarBarrierKind kind) {
        return kind == CalendarBarrierKind::Mix || kind == CalendarBarrierKind::Cube ||
               kind == CalendarBarrierKind::Vector;
    };
    const auto place_arrivals = [&](size_t task) {
        std::fill(arrival.begin(), arrival.end(), none);
        for (const auto &[worker, row] : task_rows[task])
            arrival[worker] = row;
    };
    const auto before = [&](int32_t producer) {
        return !task_rows[producer].empty() &&
               std::all_of(task_rows[producer].begin(), task_rows[producer].end(), [&](const auto &position) {
                   const auto [worker, row] = position;
                   const uint32_t at = arrival[worker];
                   return at != none && row < at;
               });
    };
    for (size_t task = 0; task < task_count; ++task) {
        if (!has_scope(kinds[task])) continue;
        // An optional exit must leave independent rows available on early workers.
        if (!exits[task] && !replaced[task] && has_local_consumer[task] &&
            std::none_of(task_rows[task].begin(), task_rows[task].end(), [&](const auto &position) {
                const auto [worker, row] = position;
                return row + 1 < table.indexes[worker + 1] &&
                       !ordered(percounter_order_task_id(table.rows[row + 1].entry), static_cast<int32_t>(task));
            }))
            candidates.push_back(2 * task + 1);
        if (!allow_entries || table.has_entry(task) || ordinary_fanins[task].empty() ||
            (!table.handoffs.empty() && table.handoffs[task] != CalendarBarrierKind::None))
            continue;
        place_arrivals(task);
        if (!std::all_of(ordinary_fanins[task].begin(), ordinary_fanins[task].end(), before)) continue;
        candidates.push_back(2 * task);
    }
    if (candidates.empty() && existing.empty()) return std::vector<size_t>{};
    const auto check_order = [&]() {
        if (cut_order_checks != nullptr) ++*cut_order_checks;
        return order_calendar_cuts(phase, table, clusters, existing);
    };
    const auto set_cuts = [&](size_t begin, size_t end, bool enabled) {
        for (size_t i = begin; i < end; ++i) {
            const size_t cut = candidates[i];
            const size_t task = cut / 2;
            if (cut % 2 == 0) table.entry_kinds[task] = enabled ? kinds[task] : CalendarBarrierKind::None;
            else exits[task] = enabled;
        }
    };
    // A cut only adds ordering constraints, so an acyclic batch proves every
    // prefix safe. Retry a shorter prefix after a cycle. Only reject a single
    // cut once all earlier candidates have been decided.
    std::optional<std::vector<size_t>> order;
    if (candidates.empty()) order = check_order();
    size_t accepted_run = 0;
    size_t single_window = 1;
    for (size_t first = 0, width = candidates.size(); first < candidates.size();) {
        const size_t count = std::min(width, candidates.size() - first);
        const size_t end = first + count;
        set_cuts(first, end, true);
        auto attempt = check_order();
        if (!attempt) {
            set_cuts(first, end, false);
            // An existing cycle survives every optional-cut rollback. With no existing
            // cuts, a successful first singleton also proves the underlying layout.
            if (!order && (!existing.empty() || count == 1)) {
                order = check_order();
                if (!order) return std::nullopt;
            }
            if (count == 1) {
                ++first;
                // Stay in singleton mode across a recurring gap between rejections. Limit
                // growth after an isolated conflict at the end of a long accepted run.
                single_window = std::min(2 * single_window, accepted_run + 1);
                accepted_run = 0;
            }
            width = std::max<size_t>(1, std::min(count / 2, accepted_run));
        } else {
            order = std::move(attempt);
            first = end;
            accepted_run += count;
            if (count > 1) single_window = 1;
            width = accepted_run > single_window ? std::min(2 * count, accepted_run) : 1;
        }
    }
    if (!order) return std::nullopt;
    for (size_t event : candidates) {
        const size_t task = event / 2;
        if (event % 2 != 0 || !table.has_entry(task)) continue;
        const auto [first_worker, first] = task_rows[task].front();
        if (first == table.indexes[first_worker]) continue;
        const auto producer = percounter_order_task_id(table.rows[first - 1].entry);
        if (!exits[producer] || !has_scope(kinds[producer])) continue;
        if (!std::all_of(task_rows[task].begin(), task_rows[task].end(), [&](const auto &position) {
                const auto [worker, row] = position;
                return row != table.indexes[worker] && percounter_order_task_id(table.rows[row - 1].entry) == producer;
            }))
            continue;
        place_arrivals(task);
        if (std::all_of(ordinary_fanins[task].begin(), ordinary_fanins[task].end(), [&](int32_t input) {
                return input == producer || before(input);
            }))
            table.entry_kinds[task] = CalendarBarrierKind::None;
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
        const auto [first_worker, first] = task_rows[producer].front();
        if (first + 1 == table.indexes[first_worker + 1]) continue;
        const auto consumer = percounter_order_task_id(table.rows[first + 1].entry);
        const bool observes_exit = table.barrier_predecessors[consumer] == static_cast<int32_t>(producer);
        if (table.entry_kinds[consumer] != CalendarBarrierKind::Mix ||
            observers[producer] > static_cast<uint32_t>(observes_exit))
            continue;
        if (std::all_of(task_rows[producer].begin(), task_rows[producer].end(), [&](const auto &position) {
                const auto [worker, row] = position;
                return row + 1 < table.indexes[worker + 1] &&
                       percounter_order_task_id(table.rows[row + 1].entry) == consumer;
            }))
            exits[producer] = false;
    }
    order->erase(
        std::remove_if(
            order->begin(), order->end(),
            [&](size_t event) {
                return event % 2 == 0 ? !table.has_entry(event / 2) : !exits[event / 2];
            }
        ),
        order->end()
    );
    return order;
}

void prove_calendar_cut_waits(
    const RangeCalendarTemplate &table, const std::vector<size_t> &order, const std::vector<CalendarBarrierKind> &kinds,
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
        const auto kind = side == 0 ? table.entry_kinds[task] : kinds[task];
        cuts[task][side] = {i, calendar_barrier_domain(kind)};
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

void extend_same_lane_input_proofs(
    const CalendarPhase &phase, const RangeCalendarTemplate &table,
    const std::vector<std::vector<int32_t>> &ordinary_fanins, const std::vector<bool> &local_lease_only,
    std::vector<std::vector<int32_t>> &covered
) {
    const size_t task_count = phase.tasks.size();
    constexpr uint32_t absent = UINT32_MAX;
    constexpr uint32_t word_bits = 64;
    constexpr size_t max_proof_words = (8 * 1024 * 1024) / sizeof(uint64_t);
    constexpr size_t max_word_operations = 16 * max_proof_words;
    auto candidates = ordinary_fanins;
    std::vector<uint32_t> bits(task_count, absent);
    uint32_t bit_count = 0;
    size_t proof_steps = task_count + table.rows.size();
    for (size_t task = 0; task < task_count; ++task) {
        proof_steps += phase.fanins[task].size();
        auto &inputs = candidates[task];
        inputs.erase(
            std::remove_if(
                inputs.begin(), inputs.end(),
                [&](int32_t producer) {
                    const auto &source = phase.tasks[producer];
                    return source.may_defer || source.has_predicate || source.active_mask == 0 ||
                           std::find(covered[task].begin(), covered[task].end(), producer) != covered[task].end();
                }
            ),
            inputs.end()
        );
        for (int32_t producer : inputs)
            if (bits[producer] == absent) bits[producer] = bit_count++;
    }
    if (bit_count == 0) return;
    const size_t words = (size_t{bit_count} + word_bits - 1) / word_bits;
    // A missing lane-local proof leaves the original DONE wait in place.
    if (task_count > max_proof_words / words || proof_steps > max_word_operations / words) return;

    std::vector<uint64_t> inputs(task_count * words, 0);
    for (size_t task = 0; task < task_count; ++task) {
        auto *proof = inputs.data() + task * words;
        const bool has_local_lease = task < local_lease_only.size() && local_lease_only[task];
        for (int32_t producer : phase.fanins[task]) {
            if (has_local_lease && producer == phase.tasks[task].lease_producer) continue;
            const auto &source = phase.tasks[producer];
            if (!source.has_predicate && source.active_mask != 0) {
                const auto *earlier = inputs.data() + size_t{static_cast<uint32_t>(producer)} * words;
                for (size_t word = 0; word < words; ++word)
                    proof[word] |= earlier[word];
            }
            const uint32_t bit = bits[producer];
            if (bit != absent) proof[bit / word_bits] |= uint64_t{1} << (bit % word_bits);
        }
    }

    // A row that has run on this lane already observed its inputs. Reuse that
    // observation only when each row of the consumer reaches an earlier proof.
    std::vector<uint64_t> known(words, 0);
    std::vector<bool> placed(task_count);
    for (uint32_t worker = 0; worker < table.worker_count; ++worker) {
        std::fill(known.begin(), known.end(), 0);
        for (uint32_t row = table.indexes[worker]; row < table.indexes[worker + 1]; ++row) {
            const auto task = static_cast<uint32_t>(percounter_order_task_id(table.rows[row].entry));
            placed[task] = true;
            auto &eligible = candidates[task];
            eligible.erase(
                std::remove_if(
                    eligible.begin(), eligible.end(),
                    [&](int32_t producer) {
                        const uint32_t bit = bits[producer];
                        return (known[bit / word_bits] & (uint64_t{1} << (bit % word_bits))) == 0;
                    }
                ),
                eligible.end()
            );
            const auto &shape = phase.tasks[task];
            if (shape.has_predicate || shape.active_mask == 0) continue;
            const auto *proof = inputs.data() + size_t{task} * words;
            for (size_t word = 0; word < words; ++word)
                known[word] |= proof[word];
        }
    }
    for (size_t task = 0; task < task_count; ++task)
        if (placed[task]) covered[task].insert(covered[task].end(), candidates[task].begin(), candidates[task].end());
}

template <typename Ordered>
void plan_calendar_entry_barriers(
    const CalendarPhase &phase, RangeCalendarTemplate &table, const std::vector<uint32_t> &join_roles,
    const std::vector<CalendarBarrierKind> &kinds, const std::vector<std::vector<int32_t>> &ordinary_fanins,
    const Ordered &ordered
) {
    const size_t task_count = phase.tasks.size();
    auto &covered = table.barrier_predecessors;
    auto &exits = table.exit_barriers;
    std::vector<uint32_t> source_consumers(task_count);
    std::vector<int32_t> entry_producers;
    for (int32_t source : covered) {
        if (source >= 0) ++source_consumers[source];
    }
    for (size_t task = 0; task < task_count; ++task) {
        const auto &inputs = phase.fanins[task];
        if (kinds[task] != CalendarBarrierKind::Mix || join_roles[task] != 7 || inputs.empty() ||
            ordinary_fanins[task].empty())
            continue;
        const int32_t producer = inputs.size() == 1 ? inputs.front() : covered[task];
        if (producer < 0 || static_cast<size_t>(producer) >= task ||
            (kinds[producer] != CalendarBarrierKind::Cube && kinds[producer] != CalendarBarrierKind::Vector) ||
            (covered[task] >= 0 && covered[task] != producer) ||
            source_consumers[producer] != static_cast<uint32_t>(covered[task] == producer))
            continue;
        // Fuse several inputs only when the producer already orders each one
        // and none of them requires an asynchronous completion wait.
        if (inputs.size() != 1 && !std::all_of(inputs.begin(), inputs.end(), [&](int32_t pred) {
                return !phase.tasks[pred].may_defer && (pred == producer || ordered(producer, pred));
            }))
            continue;
        if (entry_producers.empty()) entry_producers.resize(task_count, -1);
        entry_producers[task] = producer;
    }
    if (entry_producers.empty()) return;

    const auto exit_order = [](int32_t task) {
        return int64_t{2} * task + 1;
    };
    std::vector<uint32_t> last_rows(task_count);
    std::vector<uint32_t> arrivals(task_count);
    for (uint32_t worker = 0; worker < table.worker_count; ++worker) {
        const uint32_t begin = table.indexes[worker];
        const uint32_t end = table.indexes[worker + 1];
        int64_t next = exit_order(static_cast<int32_t>(task_count));
        // Find the next existing event and the final row for each task on this lane.
        for (uint32_t i = end; i > begin; --i) {
            const int32_t task = percounter_order_task_id(table.rows[i - 1].entry);
            if (last_rows[task] == 0) last_rows[task] = i;
            if (exits[task]) next = exit_order(task);
            if (int64_t{2} * task >= next) entry_producers[task] = -1;
        }
        int64_t last = -1;
        int32_t prior = -1;
        for (uint32_t i = begin; i < end; ++i) {
            const int32_t task = percounter_order_task_id(table.rows[i].entry);
            const int32_t producer = entry_producers[task];
            if (producer >= 0) {
                const int64_t order = int64_t{2} * task;
                const bool ordered_prior = prior < 0 || prior == producer || ordered(producer, prior);
                if (order <= last || last_rows[task] != i + 1 || last_rows[producer] > i || !ordered_prior) {
                    entry_producers[task] = -1;
                } else {
                    last = order;
                    ++arrivals[task];
                }
            }
            if (exits[task]) last = exit_order(task);
            prior = task;
        }
        for (uint32_t i = begin; i < end; ++i)
            last_rows[percounter_order_task_id(table.rows[i].entry)] = 0;
    }
    for (size_t task = 0; task < task_count; ++task) {
        const int32_t producer = entry_producers[task];
        if (producer < 0 || arrivals[task] != table.worker_count) continue;
        if (table.entry_kinds.empty()) table.entry_kinds.resize(task_count, CalendarBarrierKind::None);
        table.entry_kinds[task] = CalendarBarrierKind::Mix;
        covered[task] = producer;
        exits[producer] = false;
    }
}

// A partial wave uses the existing physical barrier. A lane with no producer
// block can participate only between an ancestor and a descendant of the
// producer. It therefore never waits for a task it was free to run ahead of.
struct LaneBoundary {
    uint32_t after{0};   // First slot after both existing events on this row.
    uint32_t before{0};  // Last slot before the next existing event at or after this row.
    bool entry{false};
    bool can_append{false};
    bool can_prepend{false};
    bool exit{false};
};

std::vector<LaneBoundary> index_calendar_boundaries(
    const RangeCalendarTemplate &table, const std::vector<CalendarBarrierKind> &schedule, uint32_t clusters
) {
    std::vector<LaneBoundary> bounds(table.rows.size());
    for (uint32_t worker = 0; worker < table.worker_count; ++worker) {
        const auto lane = calendar_detail::worker_lane(clusters, worker);
        const uint32_t begin = table.indexes[worker];
        const uint32_t end = table.indexes[worker + 1];
        uint32_t cursor = 0;
        for (uint32_t i = begin; i < end; ++i) {
            const auto id = percounter_order_task_id(table.rows[i].entry);
            auto &row = bounds[i];
            row.entry =
                table.has_entry(id) || (!table.handoffs.empty() && calendar_handoff_receives(table.handoffs[id], lane));
            row.can_prepend = table.has_entry(id);
            row.exit = !table.exit_barriers.empty() && table.exit_barriers[id];
            row.before = static_cast<uint32_t>(schedule.size());
            for (bool present : {row.entry, row.exit}) {
                if (!present) continue;
                while (cursor < schedule.size() && !calendar_barrier_participant(schedule[cursor], worker < clusters))
                    ++cursor;
                if (cursor == schedule.size()) return {};
                row.before = std::min(row.before, cursor++);
            }
            row.after = cursor;
        }
        for (uint32_t i = end; i > begin + 1; --i)
            bounds[i - 2].before = std::min(bounds[i - 2].before, bounds[i - 1].before);
    }
    return bounds;
}

// A partial Cube cohort may have an exclusive Vector consumer between
// two full MIX cuts. If all Cube inputs arrive from the same Vector
// cut, its otherwise idle members can collect local Cube returns.
void plan_vector_collect(
    const CalendarPhase &phase, RangeCalendarTemplate &table, const WorkerRows &blocks,
    const std::vector<std::vector<uint32_t>> &sinks, const std::vector<CalendarBarrierKind> &schedule, uint32_t clusters
) {
    if (clusters > 32 || phase.invocation >= 0 || table.partial.empty() || table.entry_kinds.empty()) return;
    const auto &tasks = phase.tasks;
    const auto id = [&](uint32_t i) {
        return static_cast<uint32_t>(percounter_order_task_id(table.rows[i].entry));
    };
    // A dispatch is shared by all blocks of a role. Verify that every
    // Vector cut using the same dispatch comes from this one generation.
    std::vector<int32_t> source(tasks.size(), -1);
    WorkerRows recipients(tasks.size());
    for (uint32_t w = clusters; w < table.worker_count; ++w) {
        const auto lane = calendar_detail::worker_lane(clusters, w);
        size_t cursor = 0;
        for (uint32_t i = table.indexes[w]; i < table.indexes[w + 1]; ++i) {
            const uint32_t t = id(i);
            const auto &r = table.partial[i];
            const bool enter =
                table.has_entry(t) || (!table.handoffs.empty() && calendar_handoff_receives(table.handoffs[t], lane));
            const bool leave = !table.exit_barriers.empty() && table.exit_barriers[t];
            const auto observe = [&](int32_t src) {
                while (cursor < schedule.size() && !calendar_barrier_participant(schedule[cursor], false))
                    ++cursor;
                if (cursor == schedule.size()) return false;
                if (schedule[cursor++] != CalendarBarrierKind::Vector) return true;
                if (src < 0 || (source[t] != -1 && source[t] != src)) source[t] = -2;
                else source[t] = src;
                if (src >= 0) recipients[src].emplace_back(w, i);
                return true;
            };
            if (r.prefix >= 0 && !observe(r.prefix)) return;
            if ((r.entry >= 0 || enter) && !observe(r.entry)) return;
            if ((r.exit >= 0 || leave) && !observe(r.exit)) return;
        }
    }
    // A Cube can only return to a Vector cut it has already observed.
    // No member may have to execute a later kernel to complete that cut.
    std::vector<uint32_t> masks(tasks.size());
    for (uint32_t c = 0; c < tasks.size(); ++c) {
        const auto &cube = tasks[c];
        if (cube.active_mask != 1 || cube.sync_start || cube.fanin_count != 1 || sinks[c].size() != 1 ||
            cube.block_num < 2 || !cube.barrier_resources_available ||
            blocks[c].size() != static_cast<size_t>(cube.block_num))
            continue;
        const auto sink = sinks[c].front();
        const auto src = cube.fanin_ids[0];
        if (tasks[src].active_mask != 2 || tasks[src].fanin_count != 1 || tasks[sink].active_mask != 2 ||
            tasks[sink].sync_start || blocks[sink].size() != 1 || tasks[sink].fanin_count != 1 ||
            tasks[sink].fanin_ids[0] != static_cast<int32_t>(c) || !tasks[sink].barrier_resources_available ||
            table.partial[blocks[sink][0].second].entry != src || source[sink] != src ||
            recipients[src].size() != table.worker_count - clusters)
            continue;
        const int32_t prior = tasks[src].fanin_ids[0];
        if (tasks[prior].active_mask != 2 || !tasks[prior].barrier_resources_available ||
            !tasks[src].barrier_resources_available || table.has_entry(c) ||
            (!table.exit_barriers.empty() && table.exit_barriers[c]))
            continue;
        // Each sending Cube waits for this very cut. It has no other
        // outstanding dependency and must next rejoin the same full MIX.
        uint32_t following = UINT32_MAX, mask = 0;
        bool valid = true;
        for (auto [w, i] : blocks[c]) {
            const auto &r = table.partial[i];
            if (w >= clusters || (mask & (1u << w)) || r.entry != prior || r.relay_source != src || !r.relay_token ||
                table.rows[i].local_join != CALENDAR_NO_JOIN || r.exit >= 0 || i + 1 == table.indexes[w + 1] ||
                table.partial[i + 1].prefix >= 0) {
                valid = false;
                break;
            }
            const auto next = id(i + 1);
            if (following == UINT32_MAX) following = next;
            if (following != next || table.entry_kinds[next] != CalendarBarrierKind::Mix ||
                calendar_barrier_kind(tasks[next], clusters) != CalendarBarrierKind::Mix) {
                valid = false;
                break;
            }
            mask |= 1u << w;
        }
        if (!valid || !mask) continue;
        uint32_t next_worker = clusters;
        for (auto [w, i] : recipients[src]) {
            const auto t = id(i);
            if (w != next_worker++ || source[t] != src || masks[t] || !tasks[t].barrier_resources_available ||
                table.rows[i].local_join != CALENDAR_NO_JOIN) {
                valid = false;
                break;
            }
        }
        if (!valid) continue;
        masks[c] = mask;
        for (const auto &receiver : recipients[src]) {
            const auto i = receiver.second;
            masks[id(i)] = mask;
            table.partial[i].collect_cube = static_cast<int32_t>(c);
        }
        table.barrier_inputs[sink].push_back(c);
    }
    table.collect_mask = std::move(masks);
}

// A partial MIX and a later full MIX can follow a common Vector
// producer. The first cut releases independent readers of the Cube and
// MIX branches. The second cut only needs Vectors. Each partial MIX
// Cube takes that release from AIV0 in its own cluster.
template <typename Ordered, typename Eligible>
void try_join_vector_fork(
    uint32_t full, const CalendarPhase &phase, RangeCalendarTemplate &table, const WorkerRows &blocks,
    const std::vector<std::vector<uint32_t>> &sinks, const std::vector<CalendarBarrierKind> &schedule,
    std::vector<LaneBoundary> &bounds, std::vector<std::vector<CalendarBarrierKind>> &insertions,
    const Ordered &ordered, const Eligible &can_pair
) {
    const auto workers = table.worker_count;
    const auto clusters = workers / PLATFORM_CORES_PER_BLOCKDIM;
    const auto task_at = [&](uint32_t i) {
        return static_cast<uint32_t>(percounter_order_task_id(table.rows[i].entry));
    };
    if (!can_pair(full) || phase.tasks[full].active_mask != 7 || blocks[full].size() != workers ||
        table.entry_kinds[full] != CalendarBarrierKind::Mix)
        return;
    auto &part = table.partial;
    const auto pos = bounds[blocks[full].front().second].before;
    if (pos >= schedule.size() || schedule[pos] != CalendarBarrierKind::Mix) return;
    std::vector<uint32_t> full_row(workers, UINT32_MAX), reader_row(workers), producers;
    for (auto [w, i] : blocks[full]) {
        if (full_row[w] != UINT32_MAX || i <= table.indexes[w] || bounds[i].before != pos || part[i].prefix >= 0)
            return;
        full_row[w] = i;
    }
    // Each Cube runs either one producer or a producer and one
    // further call. All start after the same MIX and Vector releases.
    int32_t fork_source = -1, vector_parent = -1;
    uint32_t narrow_mix = UINT32_MAX, exit_key = UINT32_MAX;
    for (uint32_t c = 0; c < clusters; ++c) {
        auto i = full_row[c] - 1;
        if (part[i].entry < 0 && i > table.indexes[c]) --i;
        const auto t = task_at(i);
        const auto &task = phase.tasks[t];
        if (!can_pair(t) || task.fanin_count != 1 || bounds[i].exit || table.rows[i].local_join != CALENDAR_NO_JOIN ||
            part[i].entry < 0 || (fork_source >= 0 && part[i].entry != fork_source))
            return;
        fork_source = part[i].entry;
        reader_row[c] = i + 1;
        if (std::find(producers.begin(), producers.end(), t) == producers.end()) producers.push_back(t);
        if (task.active_mask == 7) {
            if (exit_key == UINT32_MAX) exit_key = t;
            if (task.fanin_ids[0] != part[i].relay_source) return;
            if (reader_row[c] < full_row[c]) {
                const auto next = task_at(reader_row[c]);
                if (narrow_mix != UINT32_MAX && narrow_mix != next) return;
                narrow_mix = next;
            }
        } else if (task.active_mask != 1 || task.fanin_ids[0] != fork_source || reader_row[c] == full_row[c]) return;
        const auto src = part[task.active_mask == 7 ? i : i + 1].relay_source;
        if (src < 0 || (vector_parent >= 0 && vector_parent != src)) return;
        vector_parent = src;
    }
    if (narrow_mix == UINT32_MAX || exit_key == UINT32_MAX || producers.size() < 3 || !can_pair(narrow_mix) ||
        !can_pair(vector_parent) || phase.tasks[fork_source].active_mask != 2 ||
        phase.tasks[narrow_mix].block_num >= static_cast<int32_t>(clusters) ||
        phase.tasks[narrow_mix].active_mask != 7 || phase.tasks[vector_parent].active_mask != 2 ||
        phase.tasks[vector_parent].fanin_count != 1 || phase.tasks[vector_parent].fanin_ids[0] != fork_source)
        return;

    // Assign every participant to a producer exit or a passive
    // arrival. No join or already published ordinal may be moved.
    std::vector<bool> passive(workers), before_release(workers);
    for (auto t : producers) {
        for (auto [w, i] : blocks[t]) {
            if (i >= full_row[w] || reader_row[w] != (w < clusters ? i + 1 : 0U) || bounds[i].exit ||
                table.rows[i].local_join != CALENDAR_NO_JOIN)
                return;
            if (w >= clusters && part[i].entry != vector_parent &&
                (i == table.indexes[w] || part[i - 1].exit != vector_parent))
                return;
            reader_row[w] = i + 1;
        }
    }
    const auto from_wave = [&](int32_t t) {
        return t == vector_parent || ordered(vector_parent, t) ||
               std::find(producers.begin(), producers.end(), t) != producers.end();
    };
    const auto all_inputs = [&](uint32_t t, const auto &covered_input) {
        const auto &in = phase.fanins[t];
        return std::all_of(in.begin(), in.end(), covered_input);
    };
    for (uint32_t w = 0; w < workers; ++w) {
        auto &i = reader_row[w];
        if (i == 0) {
            // Reuse the row's prefix only if this cluster's sole
            // old observer is now covered by the first cut.
            if (w < clusters) return;
            const auto c = calendar_detail::worker_cluster(clusters, w);
            i = full_row[w] - 1;
            if (part[i].entry != vector_parent || part[i].prefix >= 0 || part[i].relay_token ||
                reader_row[c] == full_row[c] || part[reader_row[c]].relay_source != vector_parent)
                return;
            if (calendar_detail::worker_lane(clusters, w) == 1) {
                for (auto j = table.indexes[c]; j < table.indexes[c + 1]; ++j)
                    if (j != reader_row[c] && part[j].relay_source == vector_parent) return;
            }
            passive[w] = true;
        }
        if (i == full_row[w]) continue;
        if (i + 1 != full_row[w] || bounds[i].exit || (!passive[w] && bounds[i].entry)) return;
        const auto t = task_at(i);
        if (!can_pair(t)) return;
        if (t == narrow_mix) {
            if (passive[w] || table.rows[i].local_join == CALENDAR_NO_JOIN || part[i].relay_token) return;
            const auto c = calendar_detail::worker_cluster(clusters, w);
            if (reader_row[c] == full_row[c] || table.rows[reader_row[c]].local_join != table.rows[i].local_join)
                return;
        } else if (w < clusters) {
            if (phase.tasks[t].active_mask != 1 || phase.tasks[t].fanin_count != 1 ||
                phase.tasks[t].fanin_ids[0] != vector_parent)
                return;
        } else {
            if (phase.tasks[t].active_mask != 2 || table.rows[i].local_join != CALENDAR_NO_JOIN) return;
            // A Vector that only consumes the independent Cube can
            // follow the Vector cut without delaying the narrow MIX.
            const auto &inputs = phase.fanins[t];
            before_release[w] =
                all_inputs(t, from_wave) && (passive[w] || std::any_of(inputs.begin(), inputs.end(), [&](int32_t p) {
                                                 return phase.tasks[p].is_mix;
                                             }));
            if (passive[w] && !before_release[w]) return;
        }
    }
    // The upstream release proves the preceding MIX blocks have
    // finished. All blocks of the shared input must precede the
    // second exit, and every narrow member must acquire it.
    uint32_t vector_input = UINT32_MAX;
    for (int32_t p : phase.fanins[narrow_mix]) {
        if (phase.tasks[p].active_mask != 2 || blocks[p].empty() || !all_inputs(narrow_mix, [&](int32_t u) {
                return u == p || ordered(p, u);
            }))
            continue;
        if (std::all_of(blocks[p].begin(), blocks[p].end(), [&](auto b) {
                return before_release[b.first] && reader_row[b.first] == b.second;
            }))
            vector_input = p;
    }
    if (vector_input == UINT32_MAX || table.exit_barriers[vector_input] ||
        !std::all_of(blocks[narrow_mix].begin(), blocks[narrow_mix].end(), [&](auto b) {
            return reader_row[b.first] == b.second;
        }))
        return;
    // All rows, dependencies and available encoding slots have been
    // checked. Until here a rejected fork leaves the calendar intact.
    for (uint32_t w = 0; w < workers; ++w) {
        const auto i = reader_row[w];
        if (passive[w]) {
            part[i].prefix = part[i].entry;
            part[i].entry = exit_key;
        } else {
            part[i - 1].exit = exit_key;
            bounds[i - 1].exit = true;
        }
        if (w >= clusters) {
            if (i == full_row[w]) part[i].prefix = vector_input;
            else if (before_release[w]) {
                part[i].exit = vector_input;
                bounds[i].exit = true;
            } else part[i].entry = vector_input;
        }
        if (i == full_row[w]) continue;
        if (task_at(i) == narrow_mix) {
            table.rows[i].local_join = CALENDAR_NO_JOIN;
            if (w < clusters) {
                const auto owner = calendar_detail::worker_index(clusters, w, 1);
                part[i].relay_source = vector_input;
                part[i].relay_token = (CALENDAR_RELAY_ENTRY_SLOT << CALENDAR_RELAY_SLOT_SHIFT) |
                                      (reader_row[owner] - table.indexes[owner] + 1);
            }
        } else if (w < clusters) {
            part[i].relay_source = -1;
            part[i].relay_token = 0;
        }
    }
    for (auto p : producers)
        for (auto child : sinks[p])
            if (!blocks[child].empty() && std::all_of(blocks[child].begin(), blocks[child].end(), [&](auto b) {
                    return b.second >= reader_row[b.first];
                }))
                table.barrier_inputs[child].push_back(p);
    for (auto p : phase.fanins[narrow_mix])
        table.barrier_inputs[narrow_mix].push_back(p);
    insertions[pos].push_back(CalendarBarrierKind::Mix);
    insertions[pos].push_back(CalendarBarrierKind::Vector);
}

template <typename Ordered>
void add_partial_barriers(
    const CalendarPhase &phase, RangeCalendarTemplate &table, const std::vector<std::vector<int32_t>> &ordinary,
    const WorkerRows &blocks, std::vector<CalendarBarrierKind> &schedule, const Ordered &ordered
) {
    // An anchor can sit several calls beyond the proposed cut on a lane.
    // Without remote edges we can prove DAG-ordered waits, but cannot add
    // a rendezvous between independent branches anywhere in this phase.
    bool allow_independent_waits = true;
    for (const auto &task : phase.tasks) {
        if (task.may_defer || task.has_predicate || (task.timing_slot >= 0 && task.timing_slot < NUM_TASK_TIMING_SLOTS))
            return;
        if (task.phase_anchor) allow_independent_waits = false;
    }
    const size_t tasks = phase.tasks.size();
    const uint32_t workers = table.worker_count;
    const uint32_t clusters = workers / PLATFORM_CORES_PER_BLOCKDIM;
    auto bounds = index_calendar_boundaries(table, schedule, clusters);
    if (bounds.empty()) return;

    std::vector<std::vector<uint32_t>> sinks(tasks);
    for (uint32_t t = 0; t < tasks; ++t) {
        for (int32_t producer : ordinary[t]) {
            if (!table.barrier_inputs.empty()) {
                const auto &proofs = table.barrier_inputs[t];
                if (std::find(proofs.begin(), proofs.end(), producer) != proofs.end()) continue;
            }
            sinks[producer].push_back(t);
        }
    }
    // Keep only a bounded history of ancestor positions. Missing an old
    // ancestor can reject a boundary but cannot place a producer after it:
    // all of the producer's own blocks are added unconditionally.
    constexpr size_t history = calendar_wait_reach_width + 1;
    std::vector<uint32_t> positions(std::min(history, tasks) * workers);

    // A Vector release can replace a MIX join or admit a synchronized
    // Cube cohort only when every participating lane has retired its
    // previous call by this producer's completion.
    const auto covers_local_work = [&](uint32_t producer, uint32_t sink) {
        const auto &task = phase.tasks[sink];
        if ((task.active_mask & 1U) == 0) return false;
        if (!task.is_mix && !task.sync_start) return true;
        for (const auto &[w, i] : blocks[sink]) {
            if (task.is_mix) {
                const auto group = table.rows[i].local_join;
                if (group == CALENDAR_NO_JOIN || group >= table.joins.size()) return false;
                const auto &join = table.joins[group];
                if (!join.arrive[0] || (!join.arrive[1] && !join.arrive[2]) ||
                    (join.leader_lane & CALENDAR_JOIN_RELEASE_ONLY))
                    return false;
            }
            if (i == table.indexes[w]) continue;
            const auto prior = percounter_order_task_id(table.rows[i - 1].entry);
            if (prior != producer && !ordered(producer, prior)) return false;
        }
        return true;
    };

    // A full wave followed immediately by a partial wave can hide
    // an independent Vector task on the unused clusters. All its inputs
    // must be ready by full-wave entry. The previous full wave and the
    // next users delimit the only positions at which it can participate.
    std::vector<uint32_t> passive(tasks, UINT32_MAX), companion(tasks, UINT32_MAX), full_end(workers);
    const auto task_at = [&](size_t i) {
        return static_cast<uint32_t>(percounter_order_task_id(table.rows[i].entry));
    };
    const auto can_pair = [&](uint32_t t) {
        const auto &v = phase.tasks[t];
        return allow_independent_waits && !v.inline_completed && !v.sync_start && v.barrier_resources_available;
    };
    const auto find_companion = [&](uint32_t f, uint32_t g) {
        uint32_t tail = UINT32_MAX;
        for (const auto &[w, i] : blocks[f]) {
            full_end[w] = i;
            if (i + 1 >= table.indexes[w + 1]) return;
            const auto n = task_at(i + 1);
            if (n == g || ordered(n, g)) continue;
            if (w < clusters || !can_pair(n) || phase.tasks[n].active_mask != 2 || i + 2 >= table.indexes[w + 1] ||
                !ordered(task_at(i + 2), g) || (tail != UINT32_MAX && tail != n))
                return;
            tail = n;
        }
        if (tail == UINT32_MAX || blocks[tail].empty()) return;
        for (const auto id : {tail, g}) {
            for (const auto &[w, i] : blocks[id])
                if (i != full_end[w] + 1) return;
            for (int32_t p : phase.fanins[id]) {
                if (id == g && static_cast<uint32_t>(p) == f) continue;
                if (phase.tasks[p].may_defer) return;
                for (const auto &[w, i] : blocks[p])
                    if (i >= full_end[w]) return;
            }
        }
        passive[f] = tail;
    };
    for (uint32_t f = 0; f < tasks; ++f) {
        if (sinks[f].size() != 1 || phase.tasks[f].active_mask != 7 || blocks[f].size() != workers ||
            !table.has_entry(f) || table.entry_kinds[f] != CalendarBarrierKind::Mix || !can_pair(f))
            continue;
        const uint32_t g = sinks[f].front();
        if (phase.tasks[g].active_mask == 7 && !blocks[g].empty() && blocks[g].size() < workers && can_pair(g))
            find_companion(f, g);
    }

    std::vector<std::vector<CalendarBarrierKind>> insertions(schedule.size() + 1);
    std::vector<uint32_t> last_row(workers), last_slot(workers);
    // A terminal Vector input can follow a Cube cut directly before
    // the next full MIX entry. The other Cubes must already be past
    // the same preceding MIX and require only the Vector generation
    // that this consumer crosses before waiting on its Cube.
    std::vector<uint32_t> before_mix(workers), terminal;
    const auto align_cube_exits = [&](uint32_t t) {
        if (!allow_independent_waits || sinks[t].size() != 1 || table.partial.empty() || blocks[t].empty())
            return false;
        const auto id = [&](uint32_t i) {
            return percounter_order_task_id(table.rows[i].entry);
        };
        const auto [worker, start] = blocks[t].front();
        if (start + 1 == table.indexes[worker + 1] || table.partial[start].entry < 0) return false;
        const auto group = id(start + 1);
        if (!table.has_entry(group) || table.entry_kinds[group] != CalendarBarrierKind::Mix ||
            phase.tasks[group].active_mask != 7 || blocks[group].size() != workers)
            return false;
        std::fill(before_mix.begin(), before_mix.end(), 0U);
        for (const auto &[w, i] : blocks[group]) {
            if (i == table.indexes[w] || before_mix[w] || table.partial[i].prefix >= 0) return false;
            before_mix[w] = i;
        }
        for (const auto &[w, i] : blocks[t])
            if (before_mix[w] != i + 1) return false;

        const uint32_t sink = sinks[t].front();
        const auto ready = table.partial[blocks[sink].front().second].entry;
        if (ready < 0 || phase.tasks[ready].active_mask != 2) return false;
        for (const auto &[w, i] : blocks[sink]) {
            const auto owner = (w - clusters) / PLATFORM_AIV_CORES_PER_BLOCKDIM;
            if (before_mix[w] != i + 1 || id(before_mix[owner] - 1) != t || table.partial[i].entry != ready ||
                table.partial[i].relay_token || bounds[i].exit)
                return false;
        }
        for (uint32_t w = 0; w < clusters; ++w) {
            const auto i = before_mix[w] - 1;
            const auto &row = table.partial[i];
            if (row.entry != table.partial[start].entry || bounds[i].exit) return false;
            if (id(i) == t) continue;
            // No peer arrivals, unrelated input waits or later releases.
            if (table.rows[i].local_join != CALENDAR_NO_JOIN || row.relay_source != ready ||
                phase.tasks[id(i)].active_mask != 7 || phase.tasks[id(i)].sync_start)
                return false;
        }
        return true;
    };
    for (uint32_t t = 0; t < tasks; ++t) {
        auto *next = positions.data() + (t % history) * workers;
        std::fill_n(next, workers, 0U);
        for (const auto input : phase.fanins[t]) {
            if (t - input >= history || phase.tasks[input].inline_completed) continue;
            const auto *prior = positions.data() + (input % history) * workers;
            for (uint32_t w = 0; w < workers; ++w)
                next[w] = std::max(next[w], prior[w]);
        }
        for (const auto &[worker, row] : blocks[t])
            next[worker] = std::max(next[worker], row + 1);
        if (companion[t] != UINT32_MAX)
            for (const auto &[worker, row] : blocks[companion[t]])
                next[worker] = std::max(next[worker], row + 1);

        const auto &source = phase.tasks[t];
        if (sinks[t].empty() || !source.barrier_resources_available || source.active_mask == 0 ||
            source.inline_completed || table.exit_barriers[t] || source.block_num <= 1)
            continue;
        // A Vector generation also works with only Cube consumers if
        // a local relay carries the complete input proof to the Cube.
        // Once a side branch moves, all remaining readers may be MIX.
        // AIV0 can still relay its Vector generation to the local Cube
        // when it proves all prior work for the whole group.
        // A Cube or non-sync MIX consumer can take a Vector barrier relay
        // whenever `t` is its only remaining unproven fanin (all other fanins
        // were already eliminated via inline completion, local cluster lease,
        // wait chains, transitive coverage, or an earlier hardware barrier).
        const auto only_unproven_fanin_for_vector_relay = [&](uint32_t id) -> bool {
            const auto &reader = phase.tasks[id];
            // A relay token occupies the wait/join encoding slot, so any remaining
            // active control fanin (excluded from `ordinary`) would leave a wait behind.
            for (int32_t prior : phase.fanins[id]) {
                const auto &src = phase.tasks[static_cast<size_t>(prior)];
                if (src.active_mask == 0 && !src.inline_completed) return false;
            }
            // Preserve local_join when a MIX consumer relies on AIC-leader join
            // for a non-MIX local cluster lease edge.
            if (reader.is_mix && reader.has_cluster_lease() &&
                (reader.lease_space_mask & SIMPLER_CLUSTER_LEASE_LOCAL_DEP) != 0) {
                if (reader.lease_producer < 0 || static_cast<size_t>(reader.lease_producer) >= tasks) return false;
                const auto &lp = phase.tasks[static_cast<size_t>(reader.lease_producer)];
                if ((lp.active_mask & reader.active_mask) != reader.active_mask) return false;
            }
            bool sees_source = false;
            for (int32_t prior : ordinary[id]) {
                if (prior == static_cast<int32_t>(t)) {
                    sees_source = true;
                    continue;
                }
                if (table.barrier_inputs.empty()) return false;
                const auto &known = table.barrier_inputs[id];
                if (std::find(known.begin(), known.end(), prior) == known.end()) return false;
                // Preserve local_join if a MIX consumer only proved `prior` through a
                // non-MIX bridged barrier predecessor rather than an all-role cut.
                if (reader.is_mix && !table.barrier_predecessors.empty() && table.barrier_predecessors[id] == prior &&
                    calendar_barrier_kind(phase.tasks[static_cast<size_t>(prior)], clusters) !=
                        CalendarBarrierKind::Mix &&
                    !table.has_entry(id) && (table.handoffs.empty() || table.handoffs[id] == CalendarBarrierKind::None))
                    return false;
            }
            return sees_source;
        };
        const bool vector =
            source.active_mask == 2 && std::any_of(sinks[t].begin(), sinks[t].end(), [&](auto id) {
                const auto &reader = phase.tasks[id];
                return reader.active_mask == 2 ||
                       ((reader.active_mask == 1 || (reader.active_mask == 7 && !reader.sync_start)) &&
                        only_unproven_fanin_for_vector_relay(id) && !blocks[id].empty() && covers_local_work(t, id));
            });
        // Every Vector can arrive at the end of a full single wave,
        // including Vectors with an independent next call. They must
        // have launched directly after the same hardware cut.
        bool fixed_vector_exit = false;
        const auto adjacent_vector_wave = [&]() {
            // A common entry cannot order a remote wait before an independent
            // publisher. Keep those lanes free until the DAG requires a join.
            if (!vector || !can_pair(t) || blocks[t].size() != workers - clusters) return false;
            for (const auto &[w, i] : blocks[t]) {
                if (w < clusters || next[w] != i + 1 || bounds[i].exit ||
                    (!table.partial.empty() && table.partial[i].relay_token))
                    return false;
            }
            if (table.has_entry(t) && table.entry_kinds[t] == CalendarBarrierKind::Vector &&
                std::all_of(sinks[t].begin(), sinks[t].end(), [&](uint32_t id) {
                    return phase.tasks[id].active_mask == 2 && !phase.tasks[id].sync_start;
                }))
                return true;
            if (sinks[t].size() != 1 || ordinary[t].size() != 1) return false;
            const auto reader = sinks[t].front();
            const auto &target = phase.tasks[reader];
            // A second full Vector wave following a common Vector exit
            // can also rendezvous at its own exit. Its Cube users can
            // consume that generation locally while Vectors move on.
            if (target.active_mask == 1 && can_pair(t) && can_pair(reader) && phase.fanins[t].size() == 1 &&
                only_unproven_fanin_for_vector_relay(reader)) {
                const auto prior = ordinary[t].front();
                if (phase.tasks[prior].active_mask != 2 || !table.exit_barriers[prior]) return false;
                for (const auto &[w, i] : blocks[t]) {
                    if (i == table.indexes[w] || task_at(i - 1) != static_cast<uint32_t>(prior) ||
                        !bounds[i - 1].exit || bounds[i].entry)
                        return false;
                }
                fixed_vector_exit = true;
                return true;
            }
            if (table.partial.empty()) return false;
            if (!target.is_mix || target.active_mask != 7 || target.sync_start ||
                target.block_num >= static_cast<int32_t>(clusters))
                return false;
            const auto parent = ordinary[t].front();
            if (phase.tasks[parent].active_mask != 7 ||
                std::any_of(phase.fanins[t].begin(), phase.fanins[t].end(), [&](int32_t id) {
                    return !phase.tasks[id].active_mask && !phase.tasks[id].inline_completed;
                }))
                return false;
            for (const auto &[w, i] : blocks[t]) {
                if (table.partial[i].entry == parent) continue;
                if (i == table.indexes[w] || table.partial[i - 1].exit != parent) return false;
            }
            return true;
        }();
        const auto can_use_cube_exit = [&](uint32_t id) {
            const auto &reader = phase.tasks[id];
            if (reader.active_mask != 2 || reader.sync_start || reader.is_mix || blocks[id].empty()) return false;
            // A row can carry one local proof. Preserve every independent
            // input unless it already has a separate hardware boundary.
            for (auto prior : ordinary[id]) {
                if (prior == static_cast<int32_t>(t)) continue;
                if (table.barrier_inputs.empty()) return false;
                const auto &known = table.barrier_inputs[id];
                if (std::find(known.begin(), known.end(), prior) == known.end()) return false;
            }
            return true;
        };
        const bool cube = source.active_mask == 1 && std::all_of(sinks[t].begin(), sinks[t].end(), [&](auto id) {
                              return phase.tasks[id].active_mask == 1;
                          });
        uint32_t first = 0;
        uint32_t end = cube ? clusters : workers;
        bool relay_cube_exit = false;
        // An independent Vector wave may occupy passive lanes only
        // after an existing generation has released every producer lane.
        // Its inputs must have been ready before that common release.
        const auto preceding_cut = [&]() -> int32_t {
            if (source.active_mask != 2 || source.sync_start || blocks[t].empty() || table.partial.empty()) return -1;
            int32_t common = -1;
            for (const auto &[w, i] : blocks[t]) {
                int32_t prior = table.partial[i].entry;
                if (prior < 0 && i > table.indexes[w]) prior = table.partial[i - 1].exit;
                if (prior < 0 || (common >= 0 && common != prior)) return -1;
                common = prior;
            }
            return common;
        }();
        // A full Vector wave or an independent wide sibling can
        // follow the cut if all inputs are ordered before it, and every
        // block is on a distinct lane on the far side of the cut.
        const auto idle_wave = [&](uint32_t child) {
            if (source.active_mask != 2 || !can_pair(t) || !can_pair(child) || phase.tasks[child].active_mask != 2)
                return false;
            const bool sibling = child > t && blocks[child].size() > clusters && preceding_cut >= 0 &&
                                 !phase.fanins[child].empty() &&
                                 std::all_of(phase.fanins[child].begin(), phase.fanins[child].end(), [&](int32_t p) {
                                     return ordered(preceding_cut, p);
                                 });
            if (!sibling && (child >= t || blocks[child].size() != workers - clusters)) return false;
            for (auto input : phase.fanins[child])
                if (!ordered(t, input)) return false;
            uint32_t previous = clusters - 1;
            for (const auto &[worker, row] : blocks[child]) {
                if (worker <= previous || row < next[worker]) return false;
                previous = worker;
            }
            return true;
        };
        const auto fits_domain = [&](CalendarBarrierKind kind) {
            const uint32_t begin = kind == CalendarBarrierKind::Vector ? clusters : 0;
            if (fixed_vector_exit) {
                // Placement can move the wave before cuts already seen
                // in task order. Only insert in a vacant slot fixed on
                // both sides by the original schedule on every lane.
                if (kind != CalendarBarrierKind::Vector) return false;
                first = bounds[blocks[t].front().second].after;
                if (!insertions[first].empty()) return false;
                for (const auto &[w, i] : blocks[t]) {
                    if (i + 1 >= table.indexes[w + 1] || bounds[i].after != first || bounds[i + 1].before != first)
                        return false;
                }
                return true;
            }

            // All participants must see the same generation between the
            // same existing cuts. Prefer an exit so the next binding overlaps it.
            first = 0;
            uint32_t last = static_cast<uint32_t>(schedule.size());
            for (uint32_t w = begin; w < end; ++w) {
                const uint32_t i = next[w];
                if (i <= table.indexes[w] || i >= table.indexes[w + 1] || i < last_row[w] ||
                    (relay_cube_exit && bounds[i - 1].exit) ||
                    (!adjacent_vector_wave && task_at(i) != passive[t] && !ordered(task_at(i), t) &&
                     !idle_wave(task_at(i))) ||
                    (bounds[i - 1].exit && bounds[i].entry && !bounds[i].can_append &&
                     !((kind == CalendarBarrierKind::Mix || kind == CalendarBarrierKind::Vector) &&
                       bounds[i].can_prepend))) {
                    return false;
                }
                first = std::max({first, bounds[i - 1].after, last_slot[w]});
                last = std::min(last, bounds[i].before);
            }
            return first <= last;
        };
        // Prefer a shared hardware generation when Cube workers can
        // participate without delaying an independent call.
        const bool cross = vector && std::any_of(sinks[t].begin(), sinks[t].end(), [&](auto id) {
                               return phase.tasks[id].active_mask == 1;
                           });
        const bool common_cut = cross && fits_domain(CalendarBarrierKind::Mix);
        auto kind = vector && !common_cut ? CalendarBarrierKind::Vector :
                    cube                  ? CalendarBarrierKind::Cube :
                                            CalendarBarrierKind::Mix;
        if (!common_cut && !fits_domain(kind)) {
            // Keep a shared cut whenever possible. Otherwise only Cube
            // workers rendezvous, after their final required output. The
            // same ordering checks still apply on every participating lane.
            if (source.active_mask != 1 || source.is_mix ||
                !std::all_of(sinks[t].begin(), sinks[t].end(), can_use_cube_exit))
                continue;
            end = clusters;
            kind = CalendarBarrierKind::Cube;
            relay_cube_exit = true;
            if (!fits_domain(kind)) {
                terminal.push_back(t);
                continue;
            }
        }
        const uint32_t begin = kind == CalendarBarrierKind::Vector ? clusters : 0;
        if (table.partial.empty()) table.partial.resize(table.rows.size());
        for (uint32_t w = begin; w < end; ++w) {
            const uint32_t i = next[w];
            if (!bounds[i - 1].exit) {
                bounds[i - 1].exit = true;
                table.partial[i - 1].exit = t;
            } else if (bounds[i].can_prepend) {
                // The original entry stays last. No subsequent cut can
                // take either of these two positions.
                table.partial[i].prefix = t;
                bounds[i].can_prepend = false;
            } else {
                // A passive worker can cross two consecutive generations
                // before its next call. Only an inserted MIX can be first,
                // so an existing entry or relay is never displaced.
                auto &wave = table.partial[i];
                if (bounds[i].entry) wave.prefix = wave.entry;
                bounds[i].can_append = !bounds[i].entry && kind == CalendarBarrierKind::Mix;
                bounds[i].entry = true;
                wave.entry = t;
            }
            last_row[w] = std::max(last_row[w], i);
            last_slot[w] = std::max(last_slot[w], first);
        }
        // All Vector workers acquire the same hardware cut. A Cube
        // consumer can take this proof from AIV0 in its own cluster. The
        // sender must publish before it starts the following call.
        const auto follow_vector = [&](uint32_t sink) {
            const auto &task = phase.tasks[sink];
            if (kind != CalendarBarrierKind::Vector || !only_unproven_fanin_for_vector_relay(sink) ||
                blocks[sink].empty() || !covers_local_work(t, sink))
                return false;
            for (const auto &[worker, row] : blocks[sink]) {
                if (task.is_mix) table.rows[row].local_join = CALENDAR_NO_JOIN;
                if (worker >= clusters) continue;
                const auto owner = clusters + PLATFORM_AIV_CORES_PER_BLOCKDIM * worker;
                const auto cut = next[owner];
                const auto &entry = table.partial[cut];
                const bool at_exit = table.partial[cut - 1].exit == static_cast<int32_t>(t);
                const auto slot = at_exit                                 ? CALENDAR_RELAY_EXIT_SLOT :
                                  entry.prefix == static_cast<int32_t>(t) ? CALENDAR_RELAY_PREFIX_SLOT :
                                                                            CALENDAR_RELAY_ENTRY_SLOT;
                const auto position = cut - table.indexes[owner] + (at_exit ? 0U : 1U);
                auto &consumer = table.partial[row];
                consumer.relay_source = static_cast<int32_t>(t);
                consumer.relay_token = (slot << CALENDAR_RELAY_SLOT_SHIFT) | position;
            }
            return true;
        };
        if (relay_cube_exit) {
            for (auto sink : sinks[t]) {
                for (const auto &[worker, row] : blocks[sink]) {
                    const auto owner = (worker - clusters) / PLATFORM_AIV_CORES_PER_BLOCKDIM;
                    auto &consumer = table.partial[row];
                    consumer.relay_source = static_cast<int32_t>(t);
                    consumer.relay_token = CALENDAR_CUBE_EXIT_TOKEN | (next[owner] - table.indexes[owner]);
                }
            }
        }
        if (table.barrier_inputs.empty()) table.barrier_inputs.resize(tasks);
        for (auto sink : sinks[t])
            if (kind != CalendarBarrierKind::Vector || phase.tasks[sink].active_mask == 2 || follow_vector(sink))
                table.barrier_inputs[sink].push_back(t);
        if (passive[t] != UINT32_MAX && kind == CalendarBarrierKind::Mix) {
            // Every member crosses the common cut immediately after
            // the full wave. All other inputs preceded that wave.
            const auto narrow = sinks[t].front();
            const auto direct = [&](const auto &e) {
                return next[e.first] == e.second;
            };
            if (std::all_of(blocks[narrow].begin(), blocks[narrow].end(), direct)) {
                companion[narrow] = passive[t];
                for (const auto &block : blocks[narrow])
                    table.rows[block.second].local_join = CALENDAR_NO_JOIN;
            }
        }
        if (companion[t] != UINT32_MAX && kind == CalendarBarrierKind::Mix) {
            const auto side = companion[t];
            // This generation also covers the independent side wave.
            // Require every real consumer to be beyond it on its own lane.
            for (auto sink : sinks[side]) {
                const auto &receivers = blocks[sink];
                if (!receivers.empty() && std::all_of(receivers.begin(), receivers.end(), [&](auto at) {
                        return at.second >= next[at.first];
                    }))
                    table.barrier_inputs[sink].push_back(side);
            }
        }
        insertions[first].push_back(kind);
    }
    if (table.partial.empty()) return;
    // Try these only after all ordinary cuts have fixed their positions.
    // Each added generation is the last Cube event before an existing
    // shared MIX, irrespective of task numbering on the other branches.
    for (const auto t : terminal) {
        if (!align_cube_exits(t)) continue;
        const auto pos = bounds[before_mix.front()].before;
        if (pos >= schedule.size() || schedule[pos] != CalendarBarrierKind::Mix ||
            !std::all_of(before_mix.begin(), before_mix.end(), [&](auto i) {
                return bounds[i].before == pos;
            }))
            continue;
        for (uint32_t w = 0; w < clusters; ++w) {
            const auto i = before_mix[w] - 1;
            table.partial[i].exit = t;
            bounds[i].exit = true;
        }
        const auto sink = sinks[t].front();
        for (const auto &[w, i] : blocks[sink]) {
            const auto owner = (w - clusters) / PLATFORM_AIV_CORES_PER_BLOCKDIM;
            auto &row = table.partial[i];
            row.relay_source = static_cast<int32_t>(t);
            row.relay_token = CALENDAR_CUBE_EXIT_TOKEN | (before_mix[owner] - table.indexes[owner]);
        }
        table.barrier_inputs[sink].push_back(t);
        insertions[pos].push_back(CalendarBarrierKind::Cube);
    }
    if (phase.invocation < 0 && !table.entry_kinds.empty()) {
        for (uint32_t full = 0; full < tasks; ++full)
            try_join_vector_fork(full, phase, table, blocks, sinks, schedule, bounds, insertions, ordered, can_pair);
    }
    std::vector<CalendarBarrierKind> merged;
    for (size_t i = 0; i <= schedule.size(); ++i) {
        merged.insert(merged.end(), insertions[i].begin(), insertions[i].end());
        if (i < schedule.size()) merged.push_back(schedule[i]);
    }
    schedule.swap(merged);
    if (allow_independent_waits) plan_vector_collect(phase, table, blocks, sinks, schedule, clusters);
}

}  // namespace

bool plan_calendar_barriers(
    const CalendarPhase &phase, const std::vector<std::vector<int32_t>> &ordinary_fanins, RangeCalendarTemplate &table,
    std::vector<CalendarBarrierKind> &schedule, size_t *cut_order_checks
) {
    barrier_planning_call_counter().fetch_add(1, std::memory_order_relaxed);
    if (cut_order_checks != nullptr) *cut_order_checks = 0;
    const size_t task_count = phase.tasks.size();
    const uint32_t clusters = table.worker_count / PLATFORM_CORES_PER_BLOCKDIM;
    const auto barrier_candidate = [&](const TaskInput &task) {
        return calendar_barrier_kind(task, clusters) != CalendarBarrierKind::None ||
               (phase.allow_cross_group_handoffs && task.barrier_resources_available && task.block_num > 1 &&
                !task.inline_completed && !task.has_predicate && !task.may_defer);
    };
    const bool has_candidate = std::any_of(phase.tasks.begin(), phase.tasks.end(), barrier_candidate);

    constexpr int32_t first = -1;
    constexpr int32_t different = -2;
    constexpr int32_t unplaced = -3;
    constexpr uint32_t any_role = 7;
    std::vector<int32_t> previous(task_count, unplaced);
    std::vector<std::array<int32_t, 3>> previous_by_role;
    std::vector<uint32_t> join_roles;
    std::vector<CalendarBarrierKind> kinds;
    std::vector<bool> eligible;
    std::vector<uint64_t> via;
    std::optional<CalendarWaitChains> chains;
    WorkerRows blocks;
    const auto local_lease_only = compute_local_lease_only(phase.tasks, table.rows, table.indexes, &table.joins);
    const auto is_local_lease_edge = [&](size_t task, int32_t producer) {
        return task < local_lease_only.size() && local_lease_only[task] && phase.tasks[task].lease_producer == producer;
    };
    if (has_candidate) {
        previous_by_role.resize(task_count, {unplaced, unplaced, unplaced});
        join_roles.assign(task_count, any_role);
        kinds.reserve(task_count);
        blocks.resize(task_count);
        for (size_t id = 0; id < task_count; ++id) {
            const auto &task = phase.tasks[id];
            kinds.push_back(calendar_barrier_kind(task, clusters));
            if (!task.inline_completed) blocks[id].reserve(static_cast<size_t>(task.block_num) * task.subtask_count);
        }
        validate_calendar_wave_cuts(table, clusters, kinds);
        eligible.assign(task_count, true);
        if (!calendar_transitive_waits(phase.tasks, via, &local_lease_only)) return false;
        chains.emplace(phase.tasks, &local_lease_only);
    }

    const auto is_input = [&](size_t task, int32_t producer) {
        const auto &inputs = phase.fanins[task];
        return std::find(inputs.begin(), inputs.end(), producer) != inputs.end();
    };
    const auto ordered = [&](int32_t task, int32_t producer) {
        if (producer >= task) return false;
        const auto distance = static_cast<size_t>(task - producer);
        return (is_input(task, producer) && !is_local_lease_edge(static_cast<size_t>(task), producer)) ||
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
                blocks[task].emplace_back(worker, row);
                if (prior != first &&
                    (kinds[prior] != CalendarBarrierKind::None || kinds[task] != CalendarBarrierKind::None) &&
                    !ordered(task, prior) && !is_local_lease_edge(static_cast<size_t>(task), prior)) {
                    if (kinds[prior] != CalendarBarrierKind::None) eligible[prior] = false;
                    if (kinds[task] != CalendarBarrierKind::None) eligible[task] = false;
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

    auto &covered = table.barrier_predecessors;
    std::vector<int32_t> bridge_role(task_count, first);
    if (has_candidate) {
        covered.assign(task_count, first);
        auto &exits = table.exit_barriers;
        exits.resize(task_count);
        const auto is_proven_local_lease_edge = [&](size_t task, int32_t producer) {
            if (!is_local_lease_edge(task, producer)) return false;
            const auto &ord = ordinary_fanins[task];
            return std::find(ord.begin(), ord.end(), producer) == ord.end();
        };
        for (size_t task = 0; task < task_count; ++task) {
            if (phase.tasks[task].has_predicate) continue;
            const auto covers = [&](int32_t producer) {
                return producer >= 0 && kinds[producer] != CalendarBarrierKind::None && eligible[producer] &&
                       is_input(task, producer) && !is_proven_local_lease_edge(task, producer);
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
            if (covered[task] >= 0) exits[covered[task]] = true;
        }
        // All participants encounter the completion barriers in task order.
        for (uint32_t worker = 0; worker < table.worker_count; ++worker) {
            int32_t last = first;
            for (uint32_t row = table.indexes[worker]; row < table.indexes[worker + 1]; ++row) {
                const auto task = percounter_order_task_id(table.rows[row].entry);
                if (!exits[task]) continue;
                if (task <= last) exits[task] = false;
                else last = task;
            }
        }
        for (auto &producer : covered)
            if (producer >= 0 && !exits[producer]) producer = first;

        auto &handoffs = table.handoffs;
        const bool row_has_timing = std::any_of(phase.tasks.begin(), phase.tasks.end(), [](const TaskInput &task) {
            return task.timing_slot >= 0 && task.timing_slot < NUM_TASK_TIMING_SLOTS;
        });
        if (!row_has_timing) plan_calendar_entry_barriers(phase, table, join_roles, kinds, ordinary_fanins, ordered);
        for (size_t task = 0; phase.allow_cross_group_handoffs && !row_has_timing && task < task_count; ++task) {
            if (table.has_entry(task)) continue;
            const auto producer = covered[task];
            if (producer < 0 || kinds[task] != CalendarBarrierKind::Mix || bridge_role[task] < 0 ||
                join_roles[task] != any_role)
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
                return exits[task] || table.has_entry(task);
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
            bool retained_handoff = false;
            uint32_t pending_to_cube = 0;
            uint32_t pending_to_vector = 0;
            for (size_t task = 0; task < task_count; ++task) {
                if (exits[task] && kinds[task] == CalendarBarrierKind::Mix) {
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
                retained_handoff = true;
            }
            // Only retained handoffs require the common task-ID order between existing cuts.
            if (!retained_handoff) handoffs.clear();
        }

        // Every lane of a completion group crosses its barriers in task order.
        // A consumer may reuse an earlier barrier even when other rows intervene.
        const auto unvisited = static_cast<int32_t>(task_count);
        std::vector<std::array<int32_t, 3>> completed_before(task_count, {unvisited, unvisited, unvisited});
        for (uint32_t worker = 0; worker < table.worker_count; ++worker) {
            std::array<int32_t, 3> last{first, first, first};
            for (uint32_t i = table.indexes[worker]; i < table.indexes[worker + 1]; ++i) {
                const auto task = percounter_order_task_id(table.rows[i].entry);
                auto &before = completed_before[task];
                for (size_t group = 0; group < last.size(); ++group)
                    before[group] = std::min(before[group], last[group]);
                if (exits[task]) last[calendar_barrier_domain(kinds[task])] = task;
            }
        }
        // An ordinary fan-in may reuse a preceding row's poll. The hardware
        // proof remains valid when that preceding poll is removed.
        for (size_t task = 0; task < task_count; ++task) {
            if (covered[task] >= 0 || phase.tasks[task].has_predicate || completed_before[task][0] == unvisited)
                continue;
            for (const auto producer : ordinary_fanins[task]) {
                if (producer > covered[task] && exits[producer] &&
                    producer <= completed_before[task][calendar_barrier_domain(kinds[producer])])
                    covered[task] = producer;
            }
        }

        const auto admit_cuts = [&]() {
            return add_calendar_cuts(
                phase, table, clusters, kinds, ordinary_fanins, blocks, !row_has_timing, ordered, cut_order_checks
            );
        };
        auto order = admit_cuts();
        if (!order && !table.handoffs.empty()) {
            // The handoff ordinal chain conflicts with the lane/fanin order. Restore
            // ordinary sender barriers and reconsider receiver entries before proving waits.
            table.handoffs.clear();
            std::transform(kinds.begin(), kinds.end(), kinds.begin(), source_barrier_kind);
            order = admit_cuts();
        }
        if (!order) return false;
        prove_calendar_cut_waits(table, *order, kinds, ordinary_fanins, table.barrier_inputs, table.aligned_entry);
        schedule.reserve(order->size());
        for (size_t event : *order)
            schedule.push_back(event % 2 == 0 ? table.entry_kinds[event / 2] : kinds[event / 2]);
        for (size_t task = 0; task < task_count; ++task) {
            auto &inputs = table.barrier_inputs[task];
            const int32_t predecessor = covered[task];
            if (predecessor >= 0 && std::find(inputs.begin(), inputs.end(), predecessor) == inputs.end())
                inputs.push_back(predecessor);
        }
    }

    std::vector<bool> entry_synced(task_count, false);
    for (size_t t = 0; t < task_count; ++t) {
        entry_synced[t] = table.has_entry(t) || (!table.aligned_entry.empty() && table.aligned_entry[t]);
    }
    const auto needs_aic_local_join = [&](size_t t) -> bool {
        if (t >= local_lease_only.size() || !local_lease_only[t] || entry_synced[t]) return false;
        const auto &cons = phase.tasks[t];
        if (!cons.is_mix || (cons.active_mask & 1U) == 0 || (cons.active_mask & 6U) == 0) return false;
        const auto &prod = phase.tasks[static_cast<size_t>(cons.lease_producer)];
        return !prod.is_mix && (prod.active_mask & 1U) != 0;
    };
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
                table.has_entry(task) || (!table.aligned_entry.empty() && table.aligned_entry[task]);
            if (needs_aic_local_join(static_cast<size_t>(task))) continue;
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
        }
    }
    // The simulator counts arrivals by task. Only HWTS can match a
    // generation across participants belonging to different tasks.
    if (has_candidate && phase.allow_cross_group_handoffs)
        add_partial_barriers(phase, table, ordinary_fanins, blocks, schedule, ordered);
    auto wait_proofs = table.barrier_inputs;
    wait_proofs.resize(task_count);
    extend_same_lane_input_proofs(phase, table, ordinary_fanins, local_lease_only, wait_proofs);
    return plan_calendar_waits(
        phase.tasks, table.rows, table.indexes, table.joins.size(), table.barrier_waits, wait_proofs, &table.joins,
        &entry_synced
    );
}

}  // namespace simpler::percounter::range_calendar_detail
