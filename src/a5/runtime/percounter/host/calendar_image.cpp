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
#include <unordered_set>
#include <utility>

#include "calendar_cache.h"
#include "calendar_plan.h"
#include "calendar_template.h"
#include "scheduler/calendar_lane_assembly.h"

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
    // A prebound window issues all its calls without revisiting their home
    // tickets. Stop before a movable row, and at a newly required DONE write.
    for (size_t w = 0; w + 1 < plan.indices.size(); ++w) {
        uint32_t following = 0;
        for (size_t end = plan.indices[w + 1]; end > plan.indices[w];) {
            const auto i = --end;
            const uint32_t offset = rows_offset + i * sizeof(CalendarExecutionRow);
            auto row = image.load<CalendarExecutionRow>(offset);
            if (!percounter_window_row(row)) {
                following = 0;
                continue;
            }
            const auto original = calendar_window_length(row);
            row.mix_delta &= ~(CALENDAR_WINDOW_MASK << CALENDAR_WINDOW_SHIFT);
            if (homes[i]) {
                row.flags &= ~CALENDAR_EXEC_WINDOW;
                following = 0;
            } else {
                if (!(row.flags & (CALENDAR_EXEC_COMPLETION_BARRIER | CALENDAR_EXEC_BARRIER_ONLY_COMPLETION)))
                    following = 0;
                following = std::min(original, following + 1);
                row.mix_delta |= (following - 1) << CALENDAR_WINDOW_SHIFT;
            }
            image.store(offset, row);
        }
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
    RangeCalendarImage &image, std::vector<uint32_t> &fused_consumers, std::vector<bool> &no_counter
) {
    if (waits.fused_fanin_credits.empty()) return;
    fused_consumers.assign(phase.tasks.size(), UINT32_MAX);
    no_counter.resize(phase.tasks.size());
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
            no_counter[producer] = true;
        }
        fused_consumers[consumer] = static_cast<uint32_t>(image.fused_fanins.size());
        image.fused_fanins.push_back(group);
    }
}

uint32_t emit_execution_extra(RangeCalendarImage &image, const CalendarExecutionExtra &execution, bool align_plain) {
    struct alignas(CALENDAR_PREFETCH_LINE_BYTES) AlignedExtra {
        CalendarExecutionExtra value;
    };
    static_assert(sizeof(AlignedExtra) == CALENDAR_PREFETCH_LINE_BYTES);
    const uint32_t offset = align_plain ? image.allocate<AlignedExtra>(1) : image.allocate<CalendarExecutionExtra>(1);
    if (offset == 0) return 0;
    // The allocated wire record and any trailing cache-line padding start at zero.
    image.store(offset + offsetof(CalendarExecutionExtra, task_id), execution.task_id);
    image.store(offset + offsetof(CalendarExecutionExtra, timing_slot), execution.timing_slot);
    image.store(offset + offsetof(CalendarExecutionExtra, predicate_address), execution.predicate_address);
    image.store(
        offset + offsetof(CalendarExecutionExtra, barrier_defer_wait_offset), execution.barrier_defer_wait_offset
    );
    image.store(
        offset + offsetof(CalendarExecutionExtra, barrier_defer_wait_count), execution.barrier_defer_wait_count
    );
    image.store(offset + offsetof(CalendarExecutionExtra, may_defer), execution.may_defer);
    return offset;
}

// All variable-length sequences in the key are length-prefixed. TaskInput fanins
// feed the wait planner and the phase-owned fanins feed the barrier and completion planners.
template <class T>
void append_sequence(CalendarKey &key, const std::vector<T> &values) {
    key.push_back(values.size());
    key.insert(key.end(), values.begin(), values.end());
}

bool append_phase_shape(CalendarKey &key, const CalendarPhase &phase) {
    if (phase.fanins.size() != phase.tasks.size() || phase.task_ids.size() != phase.tasks.size()) return false;
    key.insert(
        key.end(), {phase.invocation >= 0, phase.allow_cross_group_handoffs, phase.phase_exit_sync, phase.tasks.size()}
    );
    for (size_t i = 0; i < phase.tasks.size(); ++i) {
        const auto &task = phase.tasks[i];
        if (task.fanin_count < 0 || (task.fanin_count != 0 && !task.fanin_ids)) return false;
        key.insert(
            key.end(), {task.core_type_index, task.is_mix, task.inline_completed, static_cast<uint32_t>(task.block_num),
                        static_cast<uint32_t>(task.subtask_count), task.sync_start, task.has_predicate,
                        static_cast<uint32_t>(task.graph_invocation), task.active_mask,
                        static_cast<uint32_t>(task.timing_slot), task.barrier_resources_available, task.may_defer,
                        task.phase_anchor, static_cast<uint32_t>(task.fanin_count)}
        );
        if (task.fanin_count != 0) key.insert(key.end(), task.fanin_ids, task.fanin_ids + task.fanin_count);
        append_sequence(key, phase.fanins[i]);
    }
    return true;
}

bool range_calendar_key(
    CalendarKey &key, const std::vector<RangeCalendarInput> &inputs, const GraphPlanInput &graphs, uint32_t outer_count,
    uint32_t clusters, const SchedulerTaskMetadata *pmu_outer_tasks
) {
    if (!graphs.templates || !graphs.invocations) return false;
    key = {outer_count,  clusters, pmu_outer_tasks != nullptr, graphs.template_count, graphs.invocation_count,
           inputs.size()};
    for (size_t i = 0; i < graphs.template_count; ++i) {
        const auto &body = graphs.templates[i];
        key.push_back(body.tasks.size());
        for (const auto &task : body.tasks) {
            key.insert(
                key.end(), {task.subtask_total, task.active_mask, task.block_num, task.sync_start, task.sink,
                            task.has_predicate, task.may_defer, task.phase_anchor,
                            static_cast<uint32_t>(task.timing_slot), calendar_argument_prefetch_word(task.prefetch)}
            );
            key.insert(key.end(), task.kernel_ids.begin(), task.kernel_ids.end());
        }
        append_sequence(key, body.fanin_offsets);
        append_sequence(key, body.fanin_indices);
    }
    for (size_t i = 0; i < graphs.invocation_count; ++i) {
        const auto &invocation = graphs.invocations[i];
        if (invocation.template_index >= graphs.template_count) return false;
        key.insert(key.end(), {static_cast<uint64_t>(invocation.shell_task_id), invocation.template_index});
    }
    for (const auto &input : inputs) {
        if (!input.phase || !input.plan) return false;
        const auto &phase = *input.phase;
        key.insert(
            key.end(),
            {reinterpret_cast<uintptr_t>(input.plan.get()), input.sample, static_cast<uint32_t>(phase.invocation)}
        );
        if (!append_phase_shape(key, phase)) return false;
        append_sequence(key, phase.task_ids);
        const bool body = phase.invocation >= 0;
        if (body && static_cast<size_t>(phase.invocation) >= graphs.invocation_count) return false;
        const size_t task_limit =
            body ? graphs.templates[graphs.invocations[phase.invocation].template_index].tasks.size() : outer_count;
        for (uint32_t id : phase.task_ids) {
            if (id >= task_limit) return false;
            if (!body && pmu_outer_tasks) {
                const auto &metadata = pmu_outer_tasks[id];
                key.push_back(metadata.active_mask.raw());
                for (auto kernel : metadata.kernel_ids)
                    key.push_back(kernel);
            }
        }
    }
    return true;
}

using RangeImages = std::vector<std::shared_ptr<const CachedRangeCalendar>>;
using PhaseTemplatesByInput = std::vector<const CachedRangeCalendar::PhaseTemplate *>;

// Called under the callable cache mutex. The caller owns the result while cloning or binding.
std::shared_ptr<const CachedRangeCalendar> find_range_image(RangeImages &images, const CalendarKey &key) {
    const auto found = std::find_if(images.begin(), images.end(), [&](const auto &entry) {
        return entry->key == key;
    });
    if (found == images.end()) return nullptr;
    std::rotate(images.begin(), found, std::next(found));
    return images.front();
}

void retain_phase_templates(
    CalendarCache::PhaseTemplatePool &pool, const std::vector<std::shared_ptr<const CachedPhaseTemplate>> &candidates
) {
    pool.erase(
        std::remove_if(
            pool.begin(), pool.end(),
            [](const std::shared_ptr<const CachedPhaseTemplate> &entry) {
                return entry == nullptr || entry->owner_plan.expired();
            }
        ),
        pool.end()
    );
    for (const auto &tmpl : candidates) {
        if (tmpl == nullptr || tmpl->owner_plan.expired()) continue;
        const auto found =
            std::find_if(pool.begin(), pool.end(), [&](const std::shared_ptr<const CachedPhaseTemplate> &item) {
                return item == tmpl || (!item->owner_plan.owner_before(tmpl->owner_plan) &&
                                        !tmpl->owner_plan.owner_before(item->owner_plan) && item->key == tmpl->key);
            });
        if (found != pool.end()) {
            std::rotate(pool.begin(), found, std::next(found));
            continue;
        }
        if (pool.size() == CalendarCache::max_phase_templates) pool.pop_back();
        pool.insert(pool.begin(), tmpl);
    }
}

bool prepare_range_templates(
    const std::vector<RangeCalendarInput> &inputs, uint32_t clusters, const RangeImages &previous_images,
    const CalendarCache::PhaseTemplatePool &previous_templates, CachedRangeCalendar::Templates &templates,
    PhaseTemplatesByInput &by_input,
    std::vector<std::shared_ptr<const CachedPhaseTemplate>> *reusable_templates = nullptr
) {
    by_input.clear();
    by_input.reserve(inputs.size());
    std::unordered_set<const CachedPhaseTemplate *> recorded_reusable;
    if (reusable_templates != nullptr) {
        reusable_templates->reserve(inputs.size());
        recorded_reusable.reserve(inputs.size());
    }
    const auto record_reusable = [&](const std::shared_ptr<const CachedPhaseTemplate> &tmpl) {
        if (reusable_templates == nullptr || tmpl == nullptr) return;
        if (recorded_reusable.insert(tmpl.get()).second) reusable_templates->push_back(tmpl);
    };
    for (const auto &input : inputs) {
        if (!input.phase || !input.plan) return false;
        CachedRangeCalendar::PhaseTemplateKey key{input.plan.get(), {clusters}};
        if (!append_phase_shape(key.shape, *input.phase)) return false;
        auto [entry, first] = templates.try_emplace(std::move(key));
        if (!first) {
            if (input.cacheable) record_reusable(entry->second);
            by_input.push_back(entry->second.get());
            continue;
        }
        // Allow borrowed in-flight REUSE plans (input.cacheable == false) to
        // read already-cached live templates for this bind without admitting
        // them back into phase_templates or range_images.
        for (const auto &image : previous_images) {
            const auto found = image->templates.find(entry->first);
            if (found != image->templates.end()) {
                const auto owner = found->second->owner_plan.lock();
                if (owner && owner.get() == input.plan.get()) {
                    entry->second = found->second;
                    break;
                }
            }
        }
        if (!entry->second) {
            const auto found = std::find_if(
                previous_templates.begin(), previous_templates.end(),
                [&](const std::shared_ptr<const CachedPhaseTemplate> &item) {
                    if (item == nullptr || item->key.plan != input.plan.get()) return false;
                    const auto owner = item->owner_plan.lock();
                    return owner && owner.get() == input.plan.get() && item->key == entry->first;
                }
            );
            if (found != previous_templates.end()) entry->second = *found;
        }
        if (!entry->second) {
            auto candidate = std::make_shared<CachedPhaseTemplate>();
            candidate->key = entry->first;
            candidate->owner_plan = input.plan;
            if (!prepare_range_template(*input.phase, *input.plan, clusters, candidate->prepared)) return false;
            entry->second = std::move(candidate);
        }
        if (input.cacheable) record_reusable(entry->second);
        by_input.push_back(entry->second.get());
    }
    return true;
}

bool assemble_range_calendar(
    const std::vector<RangeCalendarInput> &inputs, const GraphPlanInput &graphs, uint32_t outer_count,
    uint32_t clusters, RangeCalendarImage *out, const SchedulerTaskMetadata *pmu_outer_tasks,
    const PhaseTemplatesByInput *prepared_templates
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
    const uint32_t boundary_count = has_graph ? static_cast<uint32_t>(inputs.size() - 1) : 0;
    if (boundary_count > CALENDAR_COUNT_MASK - workers) return false;
    uint32_t initial_graph_invocation = 0;
    std::vector<uint32_t> boundary_graphs(boundary_count, 0);
    std::vector<uint32_t> graph_order;
    std::vector<bool> graph_seen(graphs.invocation_count, false);
    graph_order.reserve(graphs.invocation_count);
    uint32_t mix_pool = 0;
    bool has_mix_cohort = false;
    std::array<uint32_t, 2> cohort_pools{};
    std::vector<uint32_t> helper_pools(workers), claim_offsets(workers);
    std::vector<bool> plain_lanes(workers, true);
    std::vector<std::vector<RangeRecord>> ranges(workers);
    std::map<CachedRangeCalendar::PhaseTemplateKey, RangeCalendarTemplate> templates;
    std::map<const CachedRangeCalendar::PhaseTemplate *, uint32_t> prepared_offsets;
    std::vector<const RangeCalendarTemplate *> phase_templates(inputs.size(), nullptr);
    std::vector<uint32_t> phase_rows_offsets(inputs.size(), 0);
    uint64_t total_binding_lines = 0;
    uint32_t shared_bindings = 0;
    uint32_t shared_replica_stride = 0;
    if (has_graph) {
        for (uint32_t p = 0; p < inputs.size(); ++p) {
            const auto &input = inputs[p];
            if (input.phase == nullptr || input.plan == nullptr) return false;
            const RangeCalendarTemplate *layout = nullptr;
            uint32_t rows_offset = 0;
            if (prepared_templates != nullptr) {
                const auto *phase_template = (*prepared_templates)[p];
                const auto &source = phase_template->prepared;
                auto [entry, inserted] = prepared_offsets.try_emplace(phase_template);
                if (inserted) entry->second = append_range_template(image, source);
                rows_offset = entry->second;
                if (rows_offset == 0) return false;
                layout = &source.layout;
            } else {
                CachedRangeCalendar::PhaseTemplateKey key{input.plan.get(), {clusters}};
                if (!append_phase_shape(key.shape, *input.phase)) return false;
                auto [entry, inserted] = templates.try_emplace(std::move(key));
                if (inserted && !emit_template(image, *input.phase, *input.plan, clusters, entry->second)) return false;
                layout = &entry->second;
                rows_offset = layout->rows_offset;
            }
            phase_templates[p] = layout;
            phase_rows_offsets[p] = rows_offset;
            const size_t lines = (size_t{layout->binding_count} + 1) / 2;
            const size_t guard_lines = (p > 0 && input.phase->invocation >= 0) ? 1 : 0;
            const size_t reserved_lines = lines + guard_lines;
            if (lines == 0 || reserved_lines > UINT32_MAX / sizeof(CalendarDispatchLine) ||
                total_binding_lines >
                    UINT32_MAX / sizeof(CalendarDispatchLine) / CALENDAR_DISPATCH_REPLICAS - reserved_lines)
                return false;
            total_binding_lines += reserved_lines;
        }
        shared_bindings =
            image.allocate<CalendarDispatchLine>(static_cast<size_t>(total_binding_lines) * CALENDAR_DISPATCH_REPLICAS);
        if (shared_bindings == 0) return false;
        shared_replica_stride = static_cast<uint32_t>(total_binding_lines * sizeof(CalendarDispatchLine));
    }
    uint64_t shared_line_cursor = 0;
    std::vector<CalendarBarrierKind> barrier_schedule;
    uint32_t sequence_base = 0;
    bool has_deferred_tasks = false;
    for (uint32_t p = 0; p < inputs.size(); ++p) {
        const auto &input = inputs[p];
        if (input.phase == nullptr || input.plan == nullptr) return false;
        const auto &phase = *input.phase;
        const auto &plan = *input.plan;
        if (phase.invocation >= 0) {
            const auto inv = static_cast<size_t>(phase.invocation);
            if (inv >= graphs.invocation_count || graph_seen[inv]) return false;
            graph_seen[inv] = true;
            if (p == 0) {
                initial_graph_invocation = static_cast<uint32_t>(inv) + 1;
            } else {
                if (p > boundary_count) return false;
                boundary_graphs[p - 1] = static_cast<uint32_t>(inv) + 1;
            }
            graph_order.push_back(static_cast<uint32_t>(inv));
        }
        const auto *invocation = phase.invocation < 0 ? nullptr : &graphs.invocations[phase.invocation];
        const auto *graph = invocation == nullptr ? nullptr : &graphs.templates[invocation->template_index];
        const uint32_t base = graph == nullptr ? 0 : body_base[phase.invocation];
        const auto *prepared = !has_graph ? plan.prepared.get() : nullptr;
        RangeCalendarTemplate ordinary_template;
        const RangeCalendarTemplate *layout;
        uint32_t rows_offset;
        if (prepared != nullptr) {
            image.bytes = prepared->prefix;
            image.barrier_kinds_offset = prepared->barrier_kinds_offset;
            image.barrier_count = prepared->barrier_count;
            image.uses_cluster_input_share = prepared->uses_cluster_input_share;
            layout = &prepared->layout;
            rows_offset = layout->rows_offset;
        } else {
            if (has_graph) {
                layout = phase_templates[p];
                rows_offset = phase_rows_offsets[p];
            } else {
                // Non-Graph runs have at most one phase, so skip composite shape
                // key construction and emit directly into the stack-local template.
                if (!emit_template(image, phase, plan, clusters, ordinary_template)) return false;
                layout = &ordinary_template;
                rows_offset = layout->rows_offset;
            }
            const auto &schedule = layout->barrier_schedule;
            if (schedule.size() > UINT32_MAX - barrier_schedule.size()) return false;
            barrier_schedule.insert(barrier_schedule.end(), schedule.begin(), schedule.end());
        }
        const auto &tmpl = *layout;
        const auto &waits = tmpl.barrier_waits;

        std::vector<uint32_t> fused_consumers;
        std::vector<bool> no_counter;
        materialize_fused_fanins(phase, waits, body_base, image, fused_consumers, no_counter);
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
        uint32_t bindings = 0;
        uint32_t replica_stride = 0;
        if (has_graph) {
            if (p > 0 && phase.invocation >= 0) ++shared_line_cursor;
            bindings = shared_bindings + static_cast<uint32_t>(shared_line_cursor * sizeof(CalendarDispatchLine));
            shared_line_cursor += lines;
            replica_stride = shared_replica_stride;
        } else {
            bindings = image.allocate<CalendarDispatchLine>(lines * CALENDAR_DISPATCH_REPLICAS);
            if (bindings == 0) return false;
            replica_stride = static_cast<uint32_t>(lines * sizeof(CalendarDispatchLine));
        }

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
                image.store(offset + offsetof(CalendarDispatch, waits_offset), role_wait_offset);
                image.store(offset + offsetof(CalendarDispatch, extra_offset), extra_offset);
                image.store(
                    offset + offsetof(CalendarDispatch, prefetch_word), calendar_argument_prefetch_word(prefetch)
                );
                image.store(offset + offsetof(CalendarDispatch, profile_task_id), global);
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
                const auto row = image.load<CalendarExecutionRow>(rows_offset + i * sizeof(CalendarExecutionRow));
                if ((row.flags & CALENDAR_EXEC_CONTROL) != 0) continue;
                const auto task = static_cast<uint32_t>(percounter_order_task_id(plan.rows[i].entry));
                const uint32_t role = row.flags & CALENDAR_EXEC_ROLE_MASK;
                const auto kernel_id = graph == nullptr ? pmu_outer_tasks[phase.task_ids[task]].kernel_ids[role] :
                                                          graph->tasks[phase.task_ids[task]].kernel_ids[role];
                if (kernel_id == UINT16_MAX) return false;
                image.store(
                    pmu + i * sizeof(CalendarPmuCell) + offsetof(CalendarPmuCell, kernel_id),
                    static_cast<uint16_t>(kernel_id)
                );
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
            const uint32_t begin = rows_offset + first * sizeof(CalendarExecutionRow);
            ranges[worker].push_back(
                {{begin, last - first, bindings, sequence_base, settles ? exit_offset : 0,
                  settles ? static_cast<uint32_t>(exit_tasks.size()) : 0, has_graph ? p : 0,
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
    if (has_graph) {
        for (size_t inv = 0; inv < graphs.invocation_count; ++inv) {
            if (!graph_seen[inv]) graph_order.push_back(static_cast<uint32_t>(inv));
        }
    }
    uint32_t boot_boundary = 0;
    bool boot_finish = false;
    if (has_graph && boundary_count != 0) {
        for (uint32_t b = 0; b < boundary_count; ++b) {
            if (boundary_graphs[b] != 0) {
                boot_boundary = b + 1;
                break;
            }
        }
        if (boot_boundary == 0) {
            boot_boundary = boundary_count;
            boot_finish = true;
        }
    }
    struct WorkerLaneMeta {
        uint32_t row_count{0};
        uint32_t boot_row_count{0};
        uint32_t boot_range_advance{0};
        bool diagnostics{false};
    };
    std::vector<WorkerLaneMeta> lane_meta(workers);
    uint64_t total_boot_rows = 0;
    uint64_t total_boot_diag_rows = 0;
    for (uint32_t worker = 0; worker < workers; ++worker) {
        uint64_t rows = boundary_count;
        bool diagnostics = false;
        uint32_t boot_ranges = 0;
        uint64_t boot_business_rows = 0;
        for (const auto &record : ranges[worker]) {
            rows += record.range.row_count;
            diagnostics |= record.timing != 0 || record.range.pmu_offset != 0;
            if (boot_boundary != 0 && (boot_finish || record.range.boundary_before < boot_boundary)) {
                ++boot_ranges;
                boot_business_rows += record.range.row_count;
            }
        }
        const uint64_t boot_rows = boot_boundary == 0 ? 0 : boot_business_rows + boot_boundary;
        if (rows > UINT32_MAX || boot_rows > UINT32_MAX) return false;
        lane_meta[worker] = {static_cast<uint32_t>(rows), static_cast<uint32_t>(boot_rows), boot_ranges, diagnostics};
        total_boot_rows += boot_rows;
        if (diagnostics) total_boot_diag_rows += boot_rows;
    }

    constexpr uint64_t MAX_HOST_BOOTSTRAP_ROWS = 4096;
    const bool embed_bootstrap = has_graph && boot_boundary != 0 && total_boot_rows <= MAX_HOST_BOOTSTRAP_ROWS;
    static_assert(sizeof(CalendarLane) % sizeof(CalendarLaneBootstrap) == 0);
    static_assert(alignof(CalendarLane) == alignof(CalendarLaneBootstrap));
    const size_t lane_table_units =
        size_t{workers} * (sizeof(CalendarLane) / sizeof(CalendarLaneBootstrap) + size_t{embed_bootstrap});
    const uint32_t sample_indexes = image.allocate<uint32_t>(sampled ? total_ranges : 0);
    const uint32_t lane_table = image.allocate<CalendarLaneBootstrap>(lane_table_units);
    const uint32_t boot_lane_table =
        embed_bootstrap ? lane_table + static_cast<uint32_t>(workers * sizeof(CalendarLane)) : 0;
    const uint32_t ranges_offset = image.allocate<CalendarRange>(std::max(1U, total_ranges));
    const uint32_t worker_offset = image.allocate<uint32_t>(workers + 1);
    const uint64_t slots = uint64_t{image.completion.slot_count} + image.fanin_slot_count + has_graph;
    if (slots > UINT32_MAX) return false;
    const uint32_t notify_slots = image.allocate<uint64_t>(slots);
    const uint32_t arrivals = image.allocate<uint64_t>(boundary_count);
    const uint32_t boundary_graphs_offset = boundary_count != 0 ? image.append_table(boundary_graphs) : 0;
    const uint32_t graph_order_offset = has_graph ? image.append_table(graph_order) : 0;
    if (worker_offset == 0 || ranges_offset == 0 || lane_table == 0 || (sampled && sample_indexes == 0) ||
        (slots != 0 && notify_slots == 0) || (boundary_count != 0 && (arrivals == 0 || boundary_graphs_offset == 0)) ||
        (has_graph && graph_order_offset == 0))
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
    header.boundary_graphs_offset = boundary_graphs_offset;
    header.graph_order_offset = graph_order_offset;
    header.initial_graph_invocation = initial_graph_invocation;

    uint32_t index = 0;
    for (uint32_t worker = 0; worker < workers; ++worker) {
        image.store(worker_offset + worker * sizeof(uint32_t), index);
        for (const auto &record : ranges[worker]) {
            auto range = record.range;
            if (!has_graph) range.binding_offset = 0;  // Ordinary rows are resolved in place below.
            image.store(ranges_offset + index * sizeof(CalendarRange), range);
            if (sampled) image.store(sample_indexes + index * sizeof(uint32_t), record.timing);
            ++index;
        }
    }
    image.store(worker_offset + workers * sizeof(uint32_t), index);

    uint32_t boot_rows_cursor = 0;
    uint32_t boot_diags_cursor = 0;
    if (embed_bootstrap) {
        boot_rows_cursor = image.allocate<CalendarExecutionRow>(static_cast<size_t>(total_boot_rows));
        if (boot_rows_cursor == 0) return false;
        if (total_boot_diag_rows != 0) {
            boot_diags_cursor = image.allocate<CalendarRowDiagnostics>(static_cast<size_t>(total_boot_diag_rows));
            if (boot_diags_cursor == 0) return false;
        }
        header.bootstrap_lane_cut = (boot_boundary << 1U) | uint32_t{boot_finish};
    }
    if (image.bytes.size() > UINT32_MAX) return false;
    header.source_bytes = static_cast<uint32_t>(image.bytes.size());
    uint64_t execution_end = header.source_bytes;
    const auto reserve_output = [&](uint64_t count, uint64_t element_size, uint32_t &destination) {
        uint64_t offset = 0;
        if (!scheduler_layout_reserve(&execution_end, count * element_size, 128, &offset) || execution_end > UINT32_MAX)
            return false;
        destination = static_cast<uint32_t>(offset);
        return true;
    };
    for (uint32_t worker = 0; worker < workers; ++worker) {
        const auto &meta = lane_meta[worker];
        CalendarLane lane{};
        lane.helper_range_offset = helper_pools[worker];
        lane.mix_pool_offset = mix_pool;
        lane.cohort_pool_offset = cohort_pools[worker < clusters ? 0 : 1];
        lane.claim_offsets_offset = claim_offsets[worker];
        lane.flags = plain_lanes[worker] ? CALENDAR_LANE_PLAIN_CALLS : 0;
        if (has_mix_cohort) lane.flags |= CALENDAR_LANE_MIX_COHORT;
        lane.row_count = meta.row_count;
        if (!ranges[worker].empty()) {
            const auto &last = ranges[worker].back().range;
            lane.business_end = lane.row_count - (boundary_count - last.boundary_before);
            if (last.boundary_before == boundary_count) {
                lane.exit_wait_offset = last.exit_wait_offset;
                lane.exit_wait_count = last.exit_wait_count;
            }
        }
        if (has_graph) {
            lane.dispatch_replica_stride = shared_replica_stride;
            if (!reserve_output(meta.row_count, sizeof(CalendarExecutionRow), lane.rows_offset) ||
                (meta.diagnostics &&
                 !reserve_output(meta.row_count, sizeof(CalendarRowDiagnostics), lane.diagnostics_offset)))
                return false;
            if (embed_bootstrap) {
                CalendarLaneBootstrap boot{};
                boot.rows_offset = boot_rows_cursor;
                boot.row_count = meta.boot_row_count;
                boot.range_advance = meta.boot_range_advance;
                boot_rows_cursor += static_cast<uint32_t>(meta.boot_row_count * sizeof(CalendarExecutionRow));
                if (meta.diagnostics) {
                    boot.diagnostics_offset = boot_diags_cursor;
                    boot_diags_cursor += static_cast<uint32_t>(meta.boot_row_count * sizeof(CalendarRowDiagnostics));
                }
                const uint32_t start_idx = image.load<uint32_t>(worker_offset + worker * sizeof(uint32_t));
                const uint32_t end_idx = image.load<uint32_t>(worker_offset + (worker + 1) * sizeof(uint32_t));
                auto *raw_image = reinterpret_cast<uint8_t *>(image.bytes.data());
                auto *dst_rows = reinterpret_cast<CalendarExecutionRow *>(raw_image + boot.rows_offset);
                auto *dst_diags = boot.diagnostics_offset == 0 ?
                                      nullptr :
                                      reinterpret_cast<CalendarRowDiagnostics *>(raw_image + boot.diagnostics_offset);
                PercounterLaneAssemblyCursor cursor{start_idx, 0, 0, 0, 0};
                uint32_t emitted = 0;
                const bool boot_assembled = assemble_calendar_lane_rows(
                    raw_image, header, header.source_bytes, start_idx, end_idx, lane.row_count,
                    lane.dispatch_replica_stride, dst_diags != nullptr, boot_boundary, boot_finish, cursor,
                    [&](const CalendarExecutionRow &row, const CalendarRowDiagnostics &diag) {
                        dst_rows[emitted] = row;
                        if (dst_diags != nullptr) dst_diags[emitted] = diag;
                        ++emitted;
                    }
                );
                if (!boot_assembled || emitted != meta.boot_row_count ||
                    cursor.range_index != start_idx + meta.boot_range_advance ||
                    cursor.row_cursor != meta.boot_row_count || cursor.boundary != boot_boundary ||
                    (!boot_finish && (cursor.waits != 0U || cursor.wait_count != 0U)))
                    return false;
                image.store(boot_lane_table + worker * sizeof(CalendarLaneBootstrap), boot);
            }
        } else if (!ranges[worker].empty()) {
            const auto &record = ranges[worker].front();
            lane.rows_offset = record.range.rows_offset;
            lane.dispatch_replica_stride = record.range.dispatch_replica_stride;
            if (meta.diagnostics) {
                lane.diagnostics_offset = image.allocate<CalendarRowDiagnostics>(meta.row_count);
                if (lane.diagnostics_offset == 0) return false;
            }
            for (uint32_t i = 0; i < meta.row_count; ++i) {
                const auto offset = static_cast<uint32_t>(lane.rows_offset + i * sizeof(CalendarExecutionRow));
                image.store(
                    offset,
                    calendar_resolve_row(image.load<CalendarExecutionRow>(offset), offset, record.range.binding_offset)
                );
                if (meta.diagnostics)
                    image.store(
                        lane.diagnostics_offset + i * sizeof(CalendarRowDiagnostics),
                        calendar_row_diagnostics(record.timing, record.range.pmu_offset, i)
                    );
            }
        }
        if (meta.row_count != 0) image.range_worker_end[worker < clusters ? 0 : 1] = worker + 1;
        image.store(lane_table + worker * sizeof(CalendarLane), lane);
    }
    if (!has_graph) {
        if (image.bytes.size() > UINT32_MAX) return false;
        header.source_bytes = static_cast<uint32_t>(image.bytes.size());
    }
    header.execution_bytes = has_graph ? static_cast<uint32_t>(execution_end) : header.source_bytes;
    image.store(0, header);
    *out = std::move(image);
    return true;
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
    return assemble_range_calendar(inputs, graphs, outer_count, clusters, out, pmu_outer_tasks, nullptr);
}

bool build_cached_range_calendar(
    const std::vector<RangeCalendarInput> &inputs, const GraphPlanInput &graphs, uint32_t outer_count,
    uint32_t clusters, RangeCalendarImage *out, const SchedulerTaskMetadata *pmu_outer_tasks, CalendarCache *cache
) {
    if (cache == nullptr || graphs.invocation_count == 0) {
        return build_range_calendar(inputs, graphs, outer_count, clusters, out, pmu_outer_tasks);
    }
    if (!out || clusters == 0 || clusters > PLATFORM_MAX_BLOCKDIM) return false;
    // A sampled phase carries one-shot training ownership (plan P1, sample=true),
    // and non-cacheable phases (ephemeral or borrowed in-flight REUSE plans)
    // must not populate range_images; skip full-image admission while still
    // retaining cacheable phase templates in the separate bounded template pool.
    const bool cache_full_image = std::all_of(inputs.begin(), inputs.end(), [](const RangeCalendarInput &input) {
        return input.cacheable && !input.sample;
    });
    if (!cache_full_image) {
        RangeImages previous_images;
        CalendarCache::PhaseTemplatePool previous_templates;
        {
            const std::scoped_lock lock(cache->mutex);
            previous_images = cache->range_images;
            previous_templates = cache->phase_templates;
        }
        CachedRangeCalendar::Templates local_templates;
        std::vector<std::shared_ptr<const CachedPhaseTemplate>> reusable_templates;
        PhaseTemplatesByInput phase_templates;
        if (!prepare_range_templates(
                inputs, clusters, previous_images, previous_templates, local_templates, phase_templates,
                &reusable_templates
            ) ||
            !assemble_range_calendar(inputs, graphs, outer_count, clusters, out, pmu_outer_tasks, &phase_templates))
            return false;
        if (!reusable_templates.empty()) {
            const std::scoped_lock lock(cache->mutex);
            retain_phase_templates(cache->phase_templates, reusable_templates);
        }
        return true;
    }
    std::shared_ptr<const CachedRangeCalendar> recent;
    {
        const std::scoped_lock lock(cache->mutex);
        if (!cache->range_images.empty()) recent = cache->range_images.front();
    }
    CalendarKey key;
    if (recent) key.reserve(recent->key.size());
    if (!range_calendar_key(key, inputs, graphs, outer_count, clusters, pmu_outer_tasks)) return false;
    if (recent && recent->key == key) {
        *out = *recent->image;
        return true;
    }
    std::shared_ptr<const CachedRangeCalendar> hit;
    RangeImages previous_images;
    CalendarCache::PhaseTemplatePool previous_templates;
    {
        const std::scoped_lock lock(cache->mutex);
        hit = find_range_image(cache->range_images, key);
        if (!hit) {
            previous_images = cache->range_images;
            previous_templates = cache->phase_templates;
        }
    }
    if (hit) {
        *out = *hit->image;
        return true;
    }
    auto entry = std::make_shared<CachedRangeCalendar>();
    entry->key = std::move(key);
    entry->plans.reserve(inputs.size());
    std::unordered_set<const CalendarPlan *> seen_plans;
    seen_plans.reserve(inputs.size());
    for (const auto &input : inputs) {
        if (seen_plans.insert(input.plan.get()).second) entry->plans.push_back(input.plan);
    }
    std::vector<std::shared_ptr<const CachedPhaseTemplate>> reusable_templates;
    PhaseTemplatesByInput phase_templates;
    if (!prepare_range_templates(
            inputs, clusters, previous_images, previous_templates, entry->templates, phase_templates,
            &reusable_templates
        ) ||
        !assemble_range_calendar(inputs, graphs, outer_count, clusters, out, pmu_outer_tasks, &phase_templates))
        return false;
    entry->image = std::make_shared<const RangeCalendarImage>(*out);
    {
        const std::scoped_lock lock(cache->mutex);
        retain_phase_templates(cache->phase_templates, reusable_templates);
        auto &images = cache->range_images;
        if (!find_range_image(images, entry->key)) {
            if (images.size() == CalendarCache::max_range_images) {
                hit = std::move(images.back());
                images.pop_back();
            }
            images.insert(images.begin(), std::move(entry));
        }
    }
    return true;
}

}  // namespace simpler::percounter
