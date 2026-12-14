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

#include "calendar_image.h"

#include <algorithm>
#include <charconv>
#include <set>
#include <string>
#include <istream>
#include <map>
#include <utility>

#include "calendar_plan.h"
#include "calendar_template.h"

namespace simpler::percounter {

uint64_t CalendarClaimSignature::finish(const std::vector<std::vector<int32_t>> &fanins) {
    // The heap planner may reuse storage between DAG-ordered calls. Only
    // unordered overlaps can change the offline admission decision. Include
    // read/read overlaps too: the packed payload no longer carries access tags.
    std::vector<size_t> visited(fanins.size(), SIZE_MAX);
    std::vector<int32_t> pending;
    for (size_t t = 0; t < fanins.size(); ++t) {
        pending = fanins[t];
        while (!pending.empty()) {
            const auto p = pending.back();
            pending.pop_back();
            if (visited[p] == t) continue;
            visited[p] = t;
            pending.insert(pending.end(), fanins[p].begin(), fanins[p].end());
        }
        for (size_t u = 0; u < t; ++u) {
            if (visited[u] == t) continue;
            for (size_t i = view_starts[t]; i < view_starts[t + 1]; ++i) {
                for (size_t j = view_starts[u]; j < view_starts[u + 1]; ++j) {
                    if (std::max(views[i][0], views[j][0]) < std::min(views[i][1], views[j][1])) {
                        word(i);
                        word(j);
                    }
                }
            }
        }
    }
    return hash;
}

bool read_calendar_claim_contract(
    std::istream &input, uint64_t content_hash, uint64_t graph_hash, size_t calls, std::vector<bool> &movable
) {
    const auto parse_hash = [](const std::string &token, uint64_t &out) {
        const char *end = token.data() + token.size();
        const auto result = std::from_chars(token.data(), end, out, 16);
        return token.size() == 16 && result.ec == std::errc{} && result.ptr == end;
    };
    std::string format, token, bits;
    uint64_t declared = 0;
    if (!(input >> format >> token) || format != "per-call-v1" || !parse_hash(token, declared) || !declared ||
        declared != content_hash)
        return false;
    std::set<uint64_t> seen;
    std::vector<bool> selected;
    while (input >> token) {
        uint64_t key = 0;
        if (!parse_hash(token, key) || !seen.insert(key).second || !(input >> bits)) return false;
        if (bits == "-") bits.clear();
        if (bits.find_first_not_of("01") != std::string::npos) return false;
        if (key != graph_hash) continue;
        if (bits.size() != calls) return false;
        for (char bit : bits)
            selected.push_back(bit == '1');
    }
    if (input.bad() || !input.eof() || !seen.count(graph_hash)) return false;
    movable = std::move(selected);
    return true;
}

namespace {

using namespace range_calendar_detail;

struct RangeRecord {
    CalendarRange range;
    uint32_t timing;
};

bool claimable_shape(const TaskInput &shape, uint32_t clusters) {
    if (shape.has_predicate || shape.may_defer) return false;
    if (shape.sync_start && (shape.block_num <= 1 || uint32_t(shape.block_num) >=
                                                         clusters * (shape.is_mix || shape.active_mask == 1 ? 1U : 2U)))
        return false;
    if (shape.is_mix)
        return shape.active_mask == 3 || shape.active_mask == 5 || shape.active_mask == 6 || shape.active_mask == 7;
    return shape.active_mask == 1 || shape.active_mask == 2;
}

// Ancestors of direct inputs need no separate test at the dynamic consumer.
std::vector<bool> indirect_claim_inputs(const CalendarPhase &phase, const std::vector<int32_t> &inputs) {
    std::vector<bool> indirect(phase.tasks.size());
    std::vector<int32_t> pending;
    for (int32_t p : inputs)
        pending.insert(pending.end(), phase.fanins[p].begin(), phase.fanins[p].end());
    while (!pending.empty()) {
        const int32_t ancestor = pending.back();
        pending.pop_back();
        if (indirect[ancestor]) continue;
        indirect[ancestor] = true;
        const auto &parents = phase.fanins[ancestor];
        pending.insert(pending.end(), parents.begin(), parents.end());
    }
    return indirect;
}

// Ordinary input counters must remain valid independently of the worker that reads them.
bool add_claim_tables(
    const CalendarPhase &phase, const CalendarPlan &plan, const std::vector<bool> &certified, uint32_t rows_offset,
    uint32_t bindings, uint32_t replica_stride, RangeCalendarImage &image, uint32_t &home_offsets,
    std::array<uint32_t, 2> &pools, uint32_t clusters, uint32_t &mix_pool, std::array<uint32_t, 2> &cohort_pools,
    bool &has_mix_cohort
) {
    if (certified.size() != phase.tasks.size()) return false;
    std::vector<uint32_t> task_waits(phase.tasks.size());
    std::vector<bool> admitted(phase.tasks.size());
    std::vector<uint32_t> proof_count(phase.tasks.size());
    for (size_t t = 0; t < phase.tasks.size(); ++t) {
        const auto &shape = phase.tasks[t];
        if (!certified[t] || !claimable_shape(shape, clusters)) continue;
        const auto &inputs = phase.fanins[t];
        const auto indirect = indirect_claim_inputs(phase, inputs);
        std::vector<bool> required(image.completion.tasks.size());
        for (size_t j = 0; j < indirect.size(); ++j)
            if (indirect[j]) required[phase.task_ids[j]] = true;
        for (int32_t p : inputs)
            required[phase.task_ids[p]] = true;
        std::vector<RangeCalendarImage::WaitPatch> proof;
        bool complete = true;
        for (int32_t p : inputs) {
            if (indirect[p]) continue;
            const uint32_t id = phase.task_ids[p];
            if (image.completion.tasks[id].slot != UINT32_MAX) {
                proof.push_back({0, RangeCalendarImage::WaitKind::COMPLETION, id, 0});
                continue;
            }
            // A shared threshold certifies each member only after the full group has contributed.
            const auto group = std::find_if(image.fused_fanins.begin(), image.fused_fanins.end(), [&](const auto &g) {
                const auto end = g.producers.begin() + g.producer_count;
                return !g.defer_mask && std::find(g.producers.begin(), end, id) != end &&
                       std::all_of(g.producers.begin(), end, [&](uint32_t producer) {
                           return required[producer];
                       });
            });
            if (group == image.fused_fanins.end()) {
                complete = false;
                break;
            }
            if (std::none_of(proof.begin(), proof.end(), [&](const auto &w) {
                    return w.kind == RangeCalendarImage::WaitKind::FANIN && w.index == group->slot;
                }))
                proof.push_back({0, RangeCalendarImage::WaitKind::FANIN, group->slot, group->credits});
        }
        if (!complete) continue;
        const uint32_t offset = image.allocate<CalendarWait>(proof.size());
        if (!proof.empty() && !offset) return false;
        for (size_t i = 0; i < proof.size(); ++i) {
            proof[i].offset = offset + i * sizeof(CalendarWait);
            image.waits.push_back(proof[i]);
        }
        admitted[t] = true;
        task_waits[t] = offset;
        proof_count[t] = static_cast<uint32_t>(proof.size());
    }
    std::vector<uint32_t> homes(plan.rows.size());
    std::array<std::vector<uint32_t>, 2> cells;
    std::array<std::vector<CalendarExecutionRow>, 2> rows;
    std::vector<CalendarMixTicket> mixed;
    std::vector<uint32_t> mix_base(phase.tasks.size());
    for (size_t t = 0; t < admitted.size(); ++t) {
        if (!admitted[t] || !phase.tasks[t].is_mix) continue;
        mix_base[t] = static_cast<uint32_t>(mixed.size());
        mixed.resize(mixed.size() + phase.tasks[t].block_num);
    }
    const uint32_t mix_offset = image.allocate<CalendarMixTicket>(mixed.size());
    if (!mixed.empty() && !mix_offset) return false;
    std::array<std::vector<uint32_t>, 2> groups;
    std::vector<uint32_t> cohort(phase.tasks.size());
    for (size_t t = 0; t < admitted.size(); ++t) {
        const auto &shape = phase.tasks[t];
        if (!admitted[t] || !shape.sync_start) continue;
        const uint32_t width = shape.block_num;
        const uint32_t blocks = shape.is_mix ? mix_offset + mix_base[t] * sizeof(CalendarMixTicket) :
                                               image.allocate<CalendarCohortBlock>(width);
        cohort[t] = image.allocate<CalendarCohort>(1);
        if (!blocks || !cohort[t]) return false;
        image.store(cohort[t], CalendarCohort{0, width, blocks, task_waits[t], proof_count[t]});
        if (shape.is_mix) has_mix_cohort = true;
        else groups[shape.core_type_index].push_back(cohort[t]);
    }
    for (size_t role = 0; role < groups.size(); ++role) {
        if (groups[role].empty()) continue;
        const auto list = image.append_table(groups[role]);
        cohort_pools[role] = image.allocate<CalendarCohortPool>(1);
        if (!list || !cohort_pools[role]) return false;
        image.store(cohort_pools[role], CalendarCohortPool{list, static_cast<uint32_t>(groups[role].size())});
    }
    uint32_t worker = 0;
    for (size_t i = 0; i < plan.rows.size(); ++i) {
        while (i >= plan.indices[worker + 1])
            ++worker;
        const auto t = percounter_order_task_id(plan.rows[i].entry);
        if (!admitted[t]) continue;
        const uint32_t role = phase.tasks[t].core_type_index;
        auto row = image.load<CalendarExecutionRow>(rows_offset + i * sizeof(CalendarExecutionRow));
        if (cohort[t] && !phase.tasks[t].is_mix) {
            const auto group = image.load<CalendarCohort>(cohort[t]);
            if (row.block_count != group.width || row.block_index >= group.width) return false;
            const uint32_t block = group.blocks_offset + row.block_index * sizeof(CalendarCohortBlock);
            if (image.load<CalendarCohortBlock>(block).group) return false;
            image.store(
                block, CalendarCohortBlock{
                           0, cohort[t], bindings + calendar_dispatch_offset(row.dispatch_and_barriers),
                           !(row.flags & CALENDAR_EXEC_BARRIER_ONLY_COMPLETION)
                       }
            );
            homes[i] = block | CALENDAR_COHORT_CLAIM;
            image.claims.push_back({block, phase.task_ids[t], worker, false, cohort[t]});
            continue;
        }
        if (phase.tasks[t].is_mix) {
            const auto lane = calendar_detail::worker_lane(clusters, worker);
            const auto cluster = calendar_detail::worker_cluster(clusters, worker);
            if (row.block_count != phase.tasks[t].block_num || row.block_index >= row.block_count) return false;
            const auto index = mix_base[t] + row.block_index;
            auto &ticket = mixed[index];
            if ((ticket.mask && ticket.home != cluster) || (ticket.mask & (1U << lane))) return false;
            ticket.mask |= 1U << lane;
            ticket.home = cluster;
            ticket.block = row.block_index;
            ticket.blocks = row.block_count;
            ticket.dispatch[lane] = bindings + calendar_dispatch_offset(row.dispatch_and_barriers);
            if (!(row.flags & CALENDAR_EXEC_BARRIER_ONLY_COMPLETION)) ticket.credit_mask |= 1U << lane;
            ticket.cohort = cohort[t];
            ticket.waits_offset = task_waits[t];
            ticket.wait_count = proof_count[t];
            const uint32_t offset = mix_offset + index * sizeof(ticket);
            homes[i] = offset | CALENDAR_MIX_CLAIM | (cohort[t] ? CALENDAR_COHORT_CLAIM : 0);
            if (lane == ((phase.tasks[t].active_mask & 1U) ? 0U : 1U))
                image.claims.push_back({offset, phase.task_ids[t], cluster, true, cohort[t]});
            continue;
        }
        // Leave an independent ordinary first block at home as a fallback after the initial pool probe.
        constexpr uint16_t input_protocol = CALENDAR_EXEC_BARRIER_RECEIVE | CALENDAR_EXEC_FANIN |
                                            CALENDAR_EXEC_INPUT_OWNER | CALENDAR_EXEC_INPUT_FOLLOWER;
        if (i == plan.indices[worker] && phase.fanins[t].empty() && row.wait_count == 0 &&
            plan.rows[i].local_join == CALENDAR_NO_JOIN && !(row.flags & input_protocol))
            continue;
        row.flags = static_cast<uint16_t>(role);
        row.dispatch_and_barriers = bindings + calendar_dispatch_offset(row.dispatch_and_barriers);
        row.mix_delta = row.wait_count = 0;
        const uint32_t cell = image.allocate<CalendarBlockClaim>(1);
        if (!cell) return false;
        image.store(cell, CalendarBlockClaim{0, task_waits[t], proof_count[t]});
        cells[role].push_back(cell);
        rows[role].push_back(row);
        homes[i] = cell;
        image.claims.push_back({cell, phase.task_ids[t], worker});
    }
    if (!mixed.empty()) {
        for (size_t t = 0; t < admitted.size(); ++t) {
            if (!admitted[t] || !phase.tasks[t].is_mix) continue;
            for (int b = 0; b < phase.tasks[t].block_num; ++b) {
                const auto index = mix_base[t] + b;
                if (mixed[index].mask != phase.tasks[t].active_mask) return false;
                image.store(mix_offset + index * sizeof(CalendarMixTicket), mixed[index]);
            }
        }
        const uint32_t initialized = image.allocate<uint64_t>(3 * clusters);
        mix_pool = image.allocate<CalendarMixPool>(1);
        if (!initialized || !mix_pool) return false;
        image.store(mix_pool, CalendarMixPool{mix_offset, static_cast<uint32_t>(mixed.size()), initialized});
    }
    if (rows[0].empty() && rows[1].empty() && mixed.empty() && groups[0].empty() && groups[1].empty()) return true;
    home_offsets = image.append_table(homes);
    if (!home_offsets) return false;
    for (size_t role = 0; role < pools.size(); ++role) {
        if (rows[role].empty()) continue;
        CalendarLane pool{};
        pool.rows_offset = image.append_table(rows[role]);
        pool.claim_offsets_offset = image.append_table(cells[role]);
        pool.dispatch_replica_stride = replica_stride;
        pool.row_count = static_cast<uint32_t>(rows[role].size());
        pools[role] = image.allocate<CalendarLane>(1);
        if (!pool.rows_offset || !pool.claim_offsets_offset || !pools[role]) return false;
        image.store(pools[role], pool);
    }
    return true;
}

uint32_t physical_task(uint32_t local, const CalendarPhase &phase, const std::vector<uint32_t> &body_base) {
    return phase.invocation < 0 ? phase.task_ids[local] : body_base[phase.invocation] + phase.task_ids[local];
}

void materialize_fused_fanins(
    const CalendarPhase &phase, const CalendarWaitPlan &waits, const std::vector<uint32_t> &body_base,
    RangeCalendarImage &image, std::vector<uint32_t> &fused_consumers, std::vector<bool> &fused_producers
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
            group.producers[i] = physical_task(producer, phase, body_base);
            group.defer_mask |= uint32_t{phase.tasks[producer].may_defer} << i;
            fused_producers[producer] = true;
        }
        fused_consumers[consumer] = static_cast<uint32_t>(image.fused_fanins.size());
        image.fused_fanins.push_back(group);
    }
}

uint32_t emit_execution_extra(RangeCalendarImage &image, const CalendarExecutionExtra &execution, bool align_plain) {
    if (!align_plain) return image.append_table(std::array{execution});
    struct alignas(CALENDAR_PREFETCH_LINE_BYTES) AlignedExtra {
        CalendarExecutionExtra value;
    };
    static_assert(sizeof(AlignedExtra) == CALENDAR_PREFETCH_LINE_BYTES);
    return image.append_table(std::array{AlignedExtra{execution}});
}

}  // namespace

bool calendar_completion_guards_orderable(
    const CalendarPhase &phase, const CalendarPlan &plan, const std::vector<CalendarCompletionGuard> &guards
) {
    const size_t tasks = phase.tasks.size();
    if (phase.fanins.size() != tasks || plan.indices.size() < 2 || plan.indices.front() != 0 ||
        plan.indices.back() != plan.rows.size() || !std::is_sorted(plan.indices.begin(), plan.indices.end()))
        return false;

    // A lane first reaches its row, then waits for its partners, then completes.
    const size_t reached = plan.rows.size();
    const size_t joins = reached + plan.rows.size();
    const size_t inputs = joins + plan.joins.size();
    const size_t done = inputs + tasks;
    std::vector<std::vector<size_t>> parents(done + tasks);
    for (size_t task = 0; task < tasks; ++task) {
        for (const auto producer : phase.fanins[task]) {
            if (producer < 0 || static_cast<size_t>(producer) >= tasks) return false;
            parents[inputs + task].push_back(done + producer);
        }
        // An inline dependency can itself summarize earlier producers.
        parents[done + task].push_back(inputs + task);
    }
    for (size_t lane = 1; lane < plan.indices.size(); ++lane) {
        for (uint32_t row = plan.indices[lane - 1]; row < plan.indices[lane]; ++row) {
            const auto &entry = plan.rows[row];
            const auto task = percounter_order_task_id(entry.entry);
            if (task < 0 || static_cast<size_t>(task) >= tasks) return false;
            if (row != plan.indices[lane - 1]) parents[reached + row].push_back(row - 1);
            if (phase.tasks[task].sync_start) parents[inputs + task].push_back(reached + row);
            parents[row].push_back(inputs + task);
            if (entry.local_join == CALENDAR_NO_JOIN) {
                parents[row].push_back(reached + row);
            } else {
                if (entry.local_join >= plan.joins.size()) return false;
                const size_t join = joins + entry.local_join;
                parents[join].push_back(reached + row);
                parents[row].push_back(join);
            }
            parents[done + task].push_back(row);
        }
    }
    for (const auto &guard : guards) {
        if (guard.before_row >= plan.rows.size()) return false;
        if (guard.source == CalendarGuardSource::RowDone) {
            if (guard.producer >= plan.rows.size()) return false;
            parents[reached + guard.before_row].push_back(guard.producer);
        } else {
            if (guard.producer >= tasks) return false;
            parents[reached + guard.before_row].push_back(done + guard.producer);
        }
    }
    std::vector<size_t> order;
    return range_calendar_detail::calendar_event_order(parents, order);
}

bool build_range_calendar(
    const std::vector<RangeCalendarInput> &inputs, const GraphPlanInput &graphs, uint32_t outer_count,
    uint32_t clusters, RangeCalendarImage *out, const SchedulerTaskMetadata *pmu_outer_tasks
) {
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

    const uint32_t workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    const bool has_graph = graphs.invocation_count != 0;
    if (inputs.size() > CALENDAR_COUNT_MASK - workers || (!has_graph && inputs.size() > 1)) return false;
    if (has_graph && (inputs.empty() || inputs.front().phase == nullptr || inputs.back().phase == nullptr))
        return false;
    const uint32_t boundary_base = has_graph && inputs.front().phase->invocation >= 0;
    const uint32_t boundary_count =
        has_graph ? boundary_base + static_cast<uint32_t>(inputs.size() - 1) + (inputs.back().phase->invocation >= 0) :
                    0;
    if (boundary_count > CALENDAR_COUNT_MASK - workers) return false;
    uint32_t mix_pool = 0;
    bool has_mix_cohort = false;
    std::array<uint32_t, 2> cohort_pools{};
    std::vector<uint32_t> helper_pools(workers), claim_offsets(workers);
    std::vector<bool> plain_lanes(workers, true);
    std::vector<std::vector<RangeRecord>> ranges(workers);
    std::map<const CalendarPlan *, RangeCalendarTemplate> templates;
    std::vector<CalendarBarrierKind> barrier_schedule;
    uint32_t sequence_base = 0;
    bool has_deferred_tasks = false;
    for (uint32_t p = 0; p < inputs.size(); ++p) {
        const auto &input = inputs[p];
        if (input.phase == nullptr || input.plan == nullptr) return false;
        const auto &phase = *input.phase;
        const auto &plan = *input.plan;
        const auto *invocation = phase.invocation < 0 ? nullptr : &graphs.invocations[phase.invocation];
        const auto *graph = invocation == nullptr ? nullptr : &graphs.templates[invocation->template_index];
        const uint32_t base = graph == nullptr ? 0 : body_base[phase.invocation];
        const auto *prepared = !has_graph ? plan.prepared.get() : nullptr;
        const RangeCalendarTemplate *layout;
        if (prepared != nullptr) {
            image.bytes = prepared->prefix;
            image.barrier_kinds_offset = prepared->barrier_kinds_offset;
            image.barrier_count = prepared->barrier_count;
            image.uses_cluster_input_share = prepared->uses_cluster_input_share;
            layout = &prepared->layout;
        } else {
            auto [entry, inserted] = templates.try_emplace(input.plan.get());
            layout = &entry->second;
            if (inserted && !emit_template(image, phase, plan, clusters, entry->second, has_graph)) return false;
            const auto &schedule = layout->barrier_schedule;
            if (schedule.size() > UINT32_MAX - barrier_schedule.size()) return false;
            barrier_schedule.insert(barrier_schedule.end(), schedule.begin(), schedule.end());
        }
        const auto &tmpl = *layout;
        const auto &waits = tmpl.barrier_waits;

        std::vector<uint32_t> fused_consumers;
        std::vector<bool> fused_producers;
        materialize_fused_fanins(phase, waits, body_base, image, fused_consumers, fused_producers);
        const bool dynamic = input.movable_tasks && !has_graph && inputs.size() == 1 && !input.sample &&
                             pmu_outer_tasks == nullptr &&
                             std::all_of(phase.tasks.begin(), phase.tasks.end(), [](const TaskInput &task) {
                                 return task.active_mask != 0 && !task.has_predicate && !task.may_defer;
                             });
        std::vector<bool> polled;
        if (dynamic) {
            if (input.movable_tasks->size() != phase.tasks.size()) return false;
            polled.resize(phase.tasks.size());
            // Preserve each physical barrier. A dynamic consumer additionally needs a
            // completion threshold it can read from any worker in its role pool.
            for (size_t t = 0; t < phase.tasks.size(); ++t) {
                if (!(*input.movable_tasks)[t] || !claimable_shape(phase.tasks[t], clusters)) continue;
                const auto &parents = phase.fanins[t];
                const auto indirect = indirect_claim_inputs(phase, parents);
                for (int32_t p : parents)
                    if (!indirect[p]) polled[p] = true;
            }
        }
        auto no_counter = fused_producers;
        if (!tmpl.barrier_schedule.empty() || has_graph) {
            image.barrier_only_completion.resize(total_tasks);
            no_counter.resize(phase.tasks.size());
            for (uint32_t task = 0; task < phase.tasks.size(); ++task) {
                if (tmpl.completion_observers[task] != CompletionObserver::BarrierOnly || (dynamic && polled[task]))
                    continue;
                image.barrier_only_completion[physical_task(task, phase, body_base)] = true;
                no_counter[task] = true;
            }
        }
        if (dynamic) {
            // The template also cached the barrier-only shortcut in the physical producer rows.
            for (size_t i = 0; i < plan.rows.size(); ++i) {
                if (!polled[percounter_order_task_id(plan.rows[i].entry)]) continue;
                const auto offset = static_cast<uint32_t>(tmpl.rows_offset + i * sizeof(CalendarExecutionRow));
                auto row = image.load<CalendarExecutionRow>(offset);
                row.flags &= ~CALENDAR_EXEC_BARRIER_ONLY_COMPLETION;
                image.store(offset, row);
            }
        }
        if (!chains.append_phase(phase, base, no_counter)) return false;

        std::vector<uint32_t> exit_tasks;
        for (uint32_t task = 0; task < phase.tasks.size(); ++task)
            if (tmpl.completion_observers[task] == CompletionObserver::PhaseExit && phase.tasks[task].active_mask != 0)
                exit_tasks.push_back(physical_task(task, phase, body_base));
        if (has_graph && exit_tasks.size() > UINT16_MAX) return false;
        const uint32_t exit_offset = image.allocate<CalendarWait>(exit_tasks.size());
        if (!exit_tasks.empty() && exit_offset == 0) return false;
        for (size_t i = 0; i < exit_tasks.size(); ++i)
            image.waits.push_back(
                {static_cast<uint32_t>(exit_offset + i * sizeof(CalendarWait)),
                 RangeCalendarImage::WaitKind::COMPLETION, exit_tasks[i], 0}
            );

        // A Graph materialization patch owns the entire cache line of each dispatch.
        const size_t lines = (size_t{tmpl.binding_count} + 1) / 2;
        const uint32_t bindings = image.allocate<CalendarDispatchLine>(lines * CALENDAR_DISPATCH_REPLICAS);
        if (bindings == 0) return false;
        const auto replica_stride = static_cast<uint32_t>(lines * sizeof(CalendarDispatchLine));

        for (uint32_t task = 0; task < phase.tasks.size(); ++task) {
            const uint32_t global = physical_task(task, phase, body_base);
            const auto &task_input = phase.tasks[task];
            if (task_input.sync_start) {
                const uint32_t domain = task_input.is_mix ? 2 : task_input.core_type_index;
                image.sync_widths[domain] =
                    std::max(image.sync_widths[domain], static_cast<uint64_t>(task_input.block_num));
            }
            const auto &producers = waits.task_fanins[task];
            const bool fanin = waits.summarized_fanins[task];
            const uint32_t group = fused_consumers.empty() ? UINT32_MAX : fused_consumers[task];
            const auto emit_waits = [&](uint32_t wait_offset) {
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
                return true;
            };
            const auto &role_bindings = tmpl.binding_indexes[task];
            const bool inline_wait = waits.has_inline_wait(task);
            uint32_t wait_offset = 0;
            if (tmpl.polls_task_fanins[task] && !inline_wait) {
                wait_offset = image.allocate<CalendarWait>(producers.size() + fanin);
                if (wait_offset == 0 || !emit_waits(wait_offset)) return false;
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
                global, timed ? slot : TASK_TIMING_SLOT_NONE, 0, barrier_wait, barrier_count, task_input.may_defer
            };
            const uint32_t extra_offset =
                emit_execution_extra(image, extra, graph == nullptr || task_input.has_predicate);
            if (extra_offset == 0) return false;
            image.extras.push_back({extra_offset, global, graph != nullptr});
            CalendarDispatchPatch patch{};
            patch.replica_tensor_count = prefetch.tensor_bytes / sizeof(simpler::hbg::Tensor);
            patch.dispatch_replica_stride = replica_stride;
            if (task_input.has_predicate) patch.predicate_extra_offset = extra_offset;
            for (uint32_t role = 0; role < 3; ++role) {
                const uint32_t index = role_bindings[role];
                if (index == UINT32_MAX) continue;
                const auto offset = static_cast<uint32_t>(bindings + index * sizeof(CalendarDispatch));
                uint32_t role_wait_offset = wait_offset;
                if (tmpl.polls_task_fanins[task] && inline_wait) {
                    role_wait_offset = offset + offsetof(CalendarDispatch, inline_wait);
                    if (!emit_waits(role_wait_offset)) return false;
                }
                image.store(
                    offset,
                    CalendarDispatch{
                        0, 0, 0, role_wait_offset, extra_offset, calendar_argument_prefetch_word(prefetch), global
                    }
                );
                image.dispatches.push_back({offset, global, graph != nullptr, role, replica_stride});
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

        // Poll otherwise unobserved defer records after this worker's final row.
        // Other workers can finish their ranges while this one settles the records.
        uint32_t exit_worker = 0;
        if (!exit_tasks.empty()) {
            while (exit_worker < workers && plan.indices[exit_worker] == plan.indices[exit_worker + 1])
                ++exit_worker;
            if (exit_worker == workers) return false;
        }

        uint32_t home_offsets = 0;
        std::array<uint32_t, 2> pools{};
        if (dynamic && !add_claim_tables(
                           phase, plan, *input.movable_tasks, tmpl.rows_offset, bindings, replica_stride, image,
                           home_offsets, pools, clusters, mix_pool, cohort_pools, has_mix_cohort
                       ))
            return false;
        uint32_t longest = 0;
        for (uint32_t worker = 0; worker < workers; ++worker) {
            const uint32_t first = plan.indices[worker];
            const uint32_t last = plan.indices[worker + 1];
            const auto pool = pools[worker < clusters ? 0 : 1];
            if (pool || mix_pool || cohort_pools[worker < clusters ? 0 : 1]) {
                helper_pools[worker] = pool;
                if (first != last) claim_offsets[worker] = home_offsets + first * sizeof(uint32_t);
            }
            longest = std::max(longest, last - first);
            if (first == last) continue;
            plain_lanes[worker] = plain_lanes[worker] && tmpl.plain_workers[worker];
            const bool settles = worker == exit_worker && !exit_tasks.empty();
            const uint32_t begin = tmpl.rows_offset + first * sizeof(CalendarExecutionRow);
            ranges[worker].push_back(
                {{begin, last - first, bindings, sequence_base, settles ? exit_offset : 0,
                  settles ? static_cast<uint32_t>(exit_tasks.size()) : 0, has_graph ? boundary_base + p : 0,
                  pmu == 0 ? 0 : static_cast<uint32_t>(pmu + first * sizeof(CalendarPmuCell)), replica_stride},
                 samples == 0 ? 0 : static_cast<uint32_t>(samples + first * sizeof(CalendarTiming))}
            );
        }
        if (longest == 0 || longest > UINT32_MAX - sequence_base) return false;
        sequence_base += longest;
    }

    if (!barrier_schedule.empty()) {
        image.barrier_kinds_offset = image.append_table(barrier_schedule);
        if (image.barrier_kinds_offset == 0) return false;
        image.barrier_count = static_cast<uint32_t>(barrier_schedule.size());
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
    const uint32_t sample_indexes = image.allocate<uint32_t>(sampled ? total_ranges : 0);
    const uint32_t lane_table = image.allocate<CalendarLane>(workers);
    const uint32_t ranges_offset = image.allocate<CalendarRange>(std::max(1U, total_ranges));
    const uint32_t worker_offset = image.allocate<uint32_t>(workers + 1);
    const uint64_t slots = uint64_t{image.completion.slot_count} + image.fanin_slot_count + has_graph;
    if (slots > UINT32_MAX) return false;
    const uint32_t notify_slots = image.allocate<uint64_t>(slots);
    const uint32_t arrivals = image.allocate<uint64_t>(boundary_count);
    if (worker_offset == 0 || ranges_offset == 0 || lane_table == 0 || (sampled && sample_indexes == 0) ||
        (slots != 0 && notify_slots == 0) || (boundary_count != 0 && arrivals == 0))
        return false;
    CalendarRangeHeader header{
        workers,
        worker_offset,
        ranges_offset,
        total_ranges,
        patch_offset,
        sample_indexes,
        notify_slots,
        static_cast<uint32_t>(slots),
        image.barrier_kinds_offset,
        image.barrier_count,
        has_deferred_tasks
    };
    header.lanes_offset = lane_table;
    header.boundary_count = boundary_count;
    header.boundary_arrivals_offset = arrivals;
    header.source_bytes = static_cast<uint32_t>(image.bytes.size());
    uint64_t execution_end = header.source_bytes;
    const auto reserve_output = [&](uint64_t count, uint64_t element_size, uint32_t &destination) {
        uint64_t offset = 0;
        if (!scheduler_layout_reserve(&execution_end, count * element_size, 128, &offset) || execution_end > UINT32_MAX)
            return false;
        destination = static_cast<uint32_t>(offset);
        return true;
    };
    uint32_t index = 0;
    for (uint32_t worker = 0; worker < workers; ++worker) {
        image.store(worker_offset + worker * sizeof(uint32_t), index);
        CalendarLane lane{};
        lane.helper_range_offset = helper_pools[worker];
        lane.mix_pool_offset = mix_pool;
        lane.cohort_pool_offset = cohort_pools[worker < clusters ? 0 : 1];
        lane.claim_offsets_offset = claim_offsets[worker];
        lane.flags = plain_lanes[worker] ? CALENDAR_LANE_PLAIN_CALLS : 0;
        if (has_mix_cohort) lane.flags |= CALENDAR_LANE_MIX_COHORT;
        uint64_t rows = boundary_count;
        bool diagnostics = false;
        for (const auto &record : ranges[worker]) {
            rows += record.range.row_count;
            diagnostics |= record.timing != 0 || record.range.pmu_offset != 0;
        }
        if (rows > UINT32_MAX) return false;
        lane.row_count = static_cast<uint32_t>(rows);
        if (!ranges[worker].empty()) {
            const auto &last = ranges[worker].back().range;
            lane.business_end = lane.row_count - (boundary_count - last.boundary_before);
            if (last.boundary_before == boundary_count) {
                lane.exit_wait_offset = last.exit_wait_offset;
                lane.exit_wait_count = last.exit_wait_count;
            }
        }
        if (has_graph) {
            if (!reserve_output(rows, sizeof(CalendarExecutionRow), lane.rows_offset) ||
                (diagnostics && !reserve_output(rows, sizeof(CalendarRowDiagnostics), lane.diagnostics_offset)))
                return false;
        } else if (!ranges[worker].empty()) {
            const auto &record = ranges[worker].front();
            lane.rows_offset = record.range.rows_offset;
            lane.dispatch_replica_stride = record.range.dispatch_replica_stride;
            if (diagnostics) {
                lane.diagnostics_offset = image.allocate<CalendarRowDiagnostics>(rows);
                if (lane.diagnostics_offset == 0) return false;
            }
            for (uint32_t i = 0; i < rows; ++i) {
                const auto offset = static_cast<uint32_t>(lane.rows_offset + i * sizeof(CalendarExecutionRow));
                image.store(
                    offset,
                    calendar_resolve_row(image.load<CalendarExecutionRow>(offset), offset, record.range.binding_offset)
                );
                if (diagnostics)
                    image.store(
                        lane.diagnostics_offset + i * sizeof(CalendarRowDiagnostics),
                        calendar_row_diagnostics(record.timing, record.range.pmu_offset, i)
                    );
            }
        }
        if (rows != 0) image.range_worker_end[worker < clusters ? 0 : 1] = worker + 1;
        image.store(lane_table + worker * sizeof(CalendarLane), lane);
        for (const auto &record : ranges[worker]) {
            auto range = record.range;
            if (!has_graph) range.binding_offset = 0;  // Ordinary rows have been resolved in place.
            image.store(ranges_offset + index * sizeof(CalendarRange), range);
            if (sampled) image.store(sample_indexes + index * sizeof(uint32_t), record.timing);
            ++index;
        }
    }
    image.store(worker_offset + workers * sizeof(uint32_t), index);
    if (!has_graph) header.source_bytes = static_cast<uint32_t>(image.bytes.size());
    header.execution_bytes = has_graph ? static_cast<uint32_t>(execution_end) : header.source_bytes;
    image.store(0, header);
    *out = std::move(image);
    return true;
}

}  // namespace simpler::percounter
