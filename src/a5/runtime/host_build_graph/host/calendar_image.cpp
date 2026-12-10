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
#include <cstring>
#include <map>
#include <utility>

#include "calendar_plan.h"
#include "calendar_template.h"

namespace simpler::percounter {

namespace {

using namespace range_calendar_detail;

struct RangeRecord {
    CalendarRange range;
    uint32_t timing;
    int32_t end_phase{-1};
};

uint32_t physical_task(uint32_t local, const CalendarPhase &phase, const std::vector<uint32_t> &body_base) {
    return phase.invocation < 0 ? phase.task_ids[local] : body_base[phase.invocation] + phase.task_ids[local];
}

// A Vector lane's first MIX block waits for its Cube leader's release.
bool first_mix_row_waits_for_cube(
    const CalendarPhase &phase, const RangeCalendarTemplate &tmpl, uint32_t clusters, uint32_t worker, uint32_t first
) {
    if (worker < clusters) return false;
    const auto &follower = tmpl.rows[first];
    const auto join = follower.local_join;
    if (join == CALENDAR_NO_JOIN || join >= tmpl.joins.size() || tmpl.joins[join].leader_lane != 0) return false;
    const auto cube = (worker - clusters) / 2;
    if (tmpl.indexes[cube] == tmpl.indexes[cube + 1]) return false;
    const auto &leader = tmpl.rows[tmpl.indexes[cube]];
    const auto &task = phase.tasks[percounter_order_task_id(follower.entry)];
    return leader.local_join == join && leader.entry == follower.entry && task.is_mix && !task.has_predicate;
}

uint32_t sole_sink(const CalendarPhase &phase) {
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

void materialize_fused_fanins(
    const CalendarPhase &phase, const std::vector<uint32_t> &body_base, const CalendarWaitPlan &waits,
    const std::vector<bool> &externally_observed, RangeCalendarImage &image, std::vector<uint32_t> &fused_consumers,
    std::vector<bool> &fused_producers
) {
    if (waits.fused_fanin_credits.empty()) return;
    fused_consumers.assign(phase.tasks.size(), UINT32_MAX);
    fused_producers.resize(phase.tasks.size());
    for (size_t consumer = 0; consumer < phase.tasks.size(); ++consumer) {
        const uint32_t credits = waits.fused_fanin_credits[consumer];
        if (credits == 0) continue;
        const auto &inputs = waits.task_fanins[consumer];
        bool blocked = false;
        for (int32_t producer : inputs) {
            if (producer < 0 || static_cast<size_t>(producer) >= externally_observed.size() ||
                externally_observed[producer] || fused_producers[producer]) {
                blocked = true;
                break;
            }
        }
        if (blocked) continue;
        RangeCalendarImage::FusedFanin group{};
        group.producer_count = static_cast<uint32_t>(inputs.size());
        group.credits = credits;
        group.slot = image.fanin_slot_count++;
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto producer = inputs[i];
            group.producers[i] = physical_task(static_cast<uint32_t>(producer), phase, body_base);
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

bool build_range_calendar(
    const std::vector<RangeCalendarInput> &inputs, const GraphPlanInput &graphs, uint32_t outer_count,
    uint32_t clusters, RangeCalendarImage *out, const SchedulerTaskMetadata *pmu_outer_tasks,
    const std::vector<bool> *outer_sinks, const std::vector<TaskInput> *outer_tasks,
    const std::vector<std::pair<uint64_t, uint64_t>> *graph_packed_ranges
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

    const uint32_t workers = clusters * 3;
    std::vector<std::vector<RangeRecord>> ranges(workers);
    std::map<std::pair<const CalendarPlan *, bool>, RangeCalendarTemplate> templates;
    // Precompute per-phase deferral, inter-phase Mix barriers (eliding barriers
    // between outer-DAG-independent phases), and 2-phase-ahead Graph MATERIALIZED
    // lookahead so Graph phases can also be marked CALENDAR_RANGE_HOST_IMMUTABLE.
    std::vector<bool> phase_deferred(inputs.size(), false);
    std::vector<uint32_t> outer_phase(outer_count, UINT32_MAX);
    for (uint32_t p = 0; p < inputs.size(); ++p) {
        if (inputs[p].phase == nullptr || inputs[p].plan == nullptr) return false;
        const auto &ph = *inputs[p].phase;
        phase_deferred[p] = std::any_of(ph.tasks.begin(), ph.tasks.end(), [](const TaskInput &t) {
            return t.active_mask != 0 && t.may_defer;
        });
        if (ph.invocation >= 0) {
            const uint32_t sh = static_cast<uint32_t>(graphs.invocations[ph.invocation].shell_task_id);
            if (sh < outer_count) outer_phase[sh] = p;
        } else {
            for (uint32_t tid : ph.task_ids) {
                if (tid < outer_count) outer_phase[tid] = p;
            }
        }
    }

    std::vector<bool> phase_exit_mix_barrier(inputs.size(), false);
    std::vector<bool> phase_elided_barrier(inputs.size(), false);
    {
        uint32_t last_barrier_phase = 0;
        const auto has_dep_since = [&](uint32_t p, uint32_t since) -> bool {
            if (outer_tasks == nullptr || outer_tasks->size() != outer_count) return true;
            const auto &ph = *inputs[p].phase;
            const auto check_outer_id = [&](uint32_t oid) -> bool {
                if (oid >= outer_count) return true;
                const auto &ot = (*outer_tasks)[oid];
                for (int32_t e = 0; e < ot.fanin_count; ++e) {
                    const int32_t dep = ot.fanin_ids[e];
                    if (dep < 0 || static_cast<uint32_t>(dep) >= outer_count) return true;
                    if ((*outer_tasks)[dep].inline_completed) continue;
                    const uint32_t dp = outer_phase[dep];
                    if (dp != UINT32_MAX && dp >= since) return true;
                }
                return false;
            };
            if (ph.invocation >= 0) {
                return check_outer_id(static_cast<uint32_t>(graphs.invocations[ph.invocation].shell_task_id));
            }
            for (uint32_t tid : ph.task_ids) {
                if (check_outer_id(tid)) return true;
            }
            return false;
        };
        for (uint32_t p = 0; p + 1 < inputs.size(); ++p) {
            const auto &ph = *inputs[p].phase;
            if (!ph.allow_cross_group_handoffs || phase_deferred[p]) {
                last_barrier_phase = p + 1;
                continue;
            }
            const int32_t next_inv = inputs[p + 1].phase->invocation;
            const bool next_is_graph = next_inv >= 0;
            bool packed_overlap = false;
            if (next_is_graph) {
                if (graph_packed_ranges == nullptr || static_cast<size_t>(next_inv) >= graph_packed_ranges->size()) {
                    for (uint32_t q = last_barrier_phase; q <= p; ++q) {
                        if (inputs[q].phase->invocation >= 0) {
                            packed_overlap = true;
                            break;
                        }
                    }
                } else {
                    const auto [b1, e1] = (*graph_packed_ranges)[static_cast<size_t>(next_inv)];
                    if (e1 > b1) {
                        for (uint32_t q = last_barrier_phase; q <= p; ++q) {
                            const int32_t prev_inv = inputs[q].phase->invocation;
                            if (prev_inv < 0) continue;
                            const auto [b0, e0] = (*graph_packed_ranges)[static_cast<size_t>(prev_inv)];
                            if (e0 > b0 && b0 < e1 && b1 < e0) {
                                packed_overlap = true;
                                break;
                            }
                        }
                    }
                }
            }
            const bool can_elide = outer_tasks != nullptr && !phase_deferred[p + 1] && !packed_overlap &&
                                   (!next_is_graph || last_barrier_phase > 0) &&
                                   !has_dep_since(p + 1, last_barrier_phase);
            if (can_elide) {
                phase_elided_barrier[p] = true;
            } else {
                phase_exit_mix_barrier[p] = true;
                last_barrier_phase = p + 1;
            }
        }
    }

    // Fold Graph MATERIALIZED checks into worker 0's exit_wait of an earlier Mix barrier.
    // Prefer 2 barriers ahead (prev_bar2) so that before the immediate predecessor phase
    // even starts, this Graph's CalendarDispatch table is already flushed and visible to
    // all cores, unlocking CALENDAR_RANGE_HOST_IMMUTABLE + cross-range prefetch!
    std::vector<std::vector<uint32_t>> lookahead_mat_phases(inputs.size());
    std::vector<bool> phase_folded_materialized(inputs.size(), false);
    std::vector<bool> phase_host_immutable(inputs.size(), false);
    {
        int32_t prev_bar1 = -1;
        int32_t prev_bar2 = -1;
        for (uint32_t p = 0; p < inputs.size(); ++p) {
            if (inputs[p].phase->invocation < 0) {
                phase_host_immutable[p] = true;
            } else if (prev_bar2 >= 0) {
                lookahead_mat_phases[prev_bar2].push_back(p);
                phase_folded_materialized[p] = true;
                phase_host_immutable[p] = true;
            } else if (prev_bar1 >= 0) {
                // Only one full-core Mix barrier precedes p (intervening phases had elided
                // barriers, so idle workers may not have observed prev_bar1 before entering p).
                // Keep phase_host_immutable[p] false until an intervening full-core Mix barrier
                // (prev_bar2) guarantees every worker has already waited on materialization.
                lookahead_mat_phases[prev_bar1].push_back(p);
                phase_folded_materialized[p] = true;
            }
            if (phase_exit_mix_barrier[p]) {
                prev_bar2 = prev_bar1;
                prev_bar1 = static_cast<int32_t>(p);
            }
        }
    }

    std::vector<CalendarBarrierKind> all_barriers;
    bool used_prepared_ordinary = false;
    uint32_t sequence_base = 0;
    bool has_deferred_tasks = false;
    for (uint32_t p = 0; p < inputs.size(); ++p) {
        const auto &input = inputs[p];
        const auto &phase = *input.phase;
        const auto &plan = *input.plan;
        const auto *invocation = phase.invocation < 0 ? nullptr : &graphs.invocations[phase.invocation];
        const auto *graph = invocation == nullptr ? nullptr : &graphs.templates[invocation->template_index];
        const bool phase_has_deferred = phase_deferred[p];
        const bool use_exit_mix_barrier = phase_exit_mix_barrier[p];
        const bool elided_exit_barrier = phase_elided_barrier[p];
        const bool hw_synchronized_exit = use_exit_mix_barrier || elided_exit_barrier;
        const int32_t shell_id = invocation == nullptr ? -1 : static_cast<int32_t>(invocation->shell_task_id);
        const auto is_outer_sink = [&](uint32_t global_id) {
            if (outer_sinks == nullptr) return true;
            return global_id < outer_sinks->size() && (*outer_sinks)[global_id];
        };
        const bool shell_is_outer_sink = shell_id >= 0 && is_outer_sink(static_cast<uint32_t>(shell_id));
        const bool need_shell_counter =
            graph != nullptr && (shell_is_outer_sink || (p + 1 < inputs.size() && !hw_synchronized_exit));
        const bool ordinary = inputs.size() == 1 && graphs.invocation_count == 0;
        const bool phase_counters_unobserved = !ordinary && outer_sinks != nullptr &&
                                               phase.allow_cross_group_handoffs && !phase_has_deferred &&
                                               (hw_synchronized_exit || p + 1 == inputs.size());
        // A sole exit issues its completion credit only on return or deferred settlement.
        uint32_t single_sink = UINT32_MAX;
        if (graph != nullptr && need_shell_counter) {
            const auto sink = sole_sink(phase);
            if (sink != UINT32_MAX && graph->tasks[phase.task_ids[sink]].sink) {
                const auto &task = phase.tasks[sink];
                if (task.block_num > 0 && task.subtask_count > 0 &&
                    uint64_t{static_cast<uint32_t>(task.block_num)} * task.subtask_count == graph->sink_subtask_total)
                    single_sink = sink;
            }
        }
        const bool plain_calls = (graph == nullptr || single_sink != UINT32_MAX || !need_shell_counter) &&
                                 std::all_of(phase.tasks.begin(), phase.tasks.end(), [](const TaskInput &task) {
                                     return task.active_mask != 0 && !task.has_predicate && !task.may_defer;
                                 });
        const uint32_t range_flags = (plain_calls ? CALENDAR_RANGE_PLAIN_CALLS : 0U) |
                                     (phase_host_immutable[p] ? CALENDAR_RANGE_HOST_IMMUTABLE : 0U);
        const int32_t shell = invocation == nullptr ? -1 : static_cast<int32_t>(invocation->shell_task_id);
        if (shell >= 0) image.graph_shells.push_back(static_cast<uint32_t>(shell));
        const uint32_t base = graph == nullptr ? 0 : body_base[phase.invocation];
        const auto *prepared = ordinary ? plan.prepared.get() : nullptr;
        const RangeCalendarTemplate *layout;
        if (prepared != nullptr) {
            image.bytes = prepared->prefix;
            image.barrier_kinds_offset = prepared->barrier_kinds_offset;
            image.barrier_count = prepared->barrier_count;
            image.uses_cluster_input_share = prepared->uses_cluster_input_share;
            used_prepared_ordinary = true;
            layout = &prepared->layout;
        } else {
            const bool template_needs_sinks = graph != nullptr && need_shell_counter;
            auto [entry, inserted] = templates.try_emplace({input.plan.get(), template_needs_sinks});
            layout = &entry->second;
            if (inserted) {
                if (!template_needs_sinks && plan.prepared != nullptr &&
                    plan.prepared->layout.worker_count == workers &&
                    plan.prepared->layout.rows.size() == plan.rows.size()) {
                    entry->second = plan.prepared->layout;
                    const size_t rows_bytes = entry->second.rows.size() * sizeof(CalendarExecutionRow);
                    const size_t joins_bytes = entry->second.joins.size() * sizeof(CalendarLocalJoin);
                    const uint32_t new_rows_offset = image.allocate<CalendarExecutionRow>(entry->second.rows.size());
                    const uint32_t new_joins_offset = image.allocate<CalendarLocalJoin>(entry->second.joins.size());
                    if (new_rows_offset == 0 || (joins_bytes != 0 && new_joins_offset != new_rows_offset + rows_bytes))
                        return false;
                    std::memcpy(
                        image.bytes.data() + new_rows_offset,
                        plan.prepared->prefix.data() + plan.prepared->layout.rows_offset, rows_bytes + joins_bytes
                    );
                    entry->second.rows_offset = new_rows_offset;
                    image.uses_cluster_input_share |= plan.prepared->uses_cluster_input_share;
                } else if (!emit_template(image, phase, plan, graph, clusters, true, entry->second)) {
                    return false;
                }
            }
            if (!entry->second.barrier_schedule.empty()) {
                all_barriers.insert(
                    all_barriers.end(), entry->second.barrier_schedule.begin(), entry->second.barrier_schedule.end()
                );
            }
        }
        const auto &tmpl = *layout;
        const auto &waits = tmpl.barrier_waits;

        std::vector<bool> externally_observed(phase.tasks.size(), false);
        if (graph != nullptr) {
            if (!phase_counters_unobserved || need_shell_counter) {
                for (size_t task = 0; task < phase.tasks.size(); ++task) {
                    if (graph->tasks[phase.task_ids[task]].sink) externally_observed[task] = true;
                }
                if (single_sink != UINT32_MAX) externally_observed[single_sink] = true;
            }
        } else if (!ordinary) {
            if (!phase_counters_unobserved) {
                std::vector<bool> consumed_in_phase(phase.tasks.size(), false);
                for (const auto &row : phase.fanins) {
                    for (int32_t pred : row)
                        consumed_in_phase[pred] = true;
                }
                for (size_t task = 0; task < phase.tasks.size(); ++task) {
                    if (!consumed_in_phase[task]) externally_observed[task] = true;
                }
                if (const uint32_t sink = sole_sink(phase); sink != UINT32_MAX) externally_observed[sink] = true;
            } else {
                for (size_t task = 0; task < phase.tasks.size(); ++task) {
                    if (is_outer_sink(physical_task(task, phase, body_base))) externally_observed[task] = true;
                }
            }
        }

        std::vector<uint32_t> fused_consumers;
        std::vector<bool> fused_producers;
        materialize_fused_fanins(phase, body_base, waits, externally_observed, image, fused_consumers, fused_producers);

        std::vector<bool> polled(phase.tasks.size(), false);
        for (size_t task = 0; task < phase.tasks.size(); ++task) {
            if (!tmpl.polls_task_fanins[task]) continue;
            for (int32_t predecessor : waits.task_fanins[task]) {
                if (predecessor < 0 || static_cast<size_t>(predecessor) >= polled.size()) return false;
                polled[predecessor] = true;
            }
        }
        auto no_counter = fused_producers;
        if (!tmpl.barrier_schedule.empty()) {
            image.barrier_only_completion.resize(total_tasks);
            no_counter.resize(phase.tasks.size());
            for (const auto &producers : tmpl.barrier_inputs) {
                for (int32_t predecessor : producers) {
                    if (polled[predecessor] || externally_observed[predecessor]) continue;
                    const uint32_t global = physical_task(predecessor, phase, body_base);
                    no_counter[predecessor] = true;
                    image.barrier_only_completion[global] = true;
                    polled[predecessor] = true;
                }
            }
        }
        if (phase_counters_unobserved) {
            image.barrier_only_completion.resize(total_tasks);
            no_counter.resize(phase.tasks.size());
            for (uint32_t task = 0; task < phase.tasks.size(); ++task) {
                if (polled[task] || no_counter[task] || externally_observed[task]) continue;
                const uint32_t global = physical_task(task, phase, body_base);
                no_counter[task] = true;
                image.barrier_only_completion[global] = true;
            }
        }
        const bool synced_from_prev = (p == 0) || !phase_elided_barrier[p - 1];
        if (!chains.append_phase(
                phase, base, need_shell_counter ? static_cast<uint32_t>(shell) : UINT32_MAX,
                need_shell_counter ? graph->sink_subtask_total : 0, no_counter, single_sink, synced_from_prev
            ))
            return false;

        std::vector<uint32_t> exit_tasks;
        uint32_t exit_offset = 0;
        if (phase_has_deferred) {
            for (uint32_t task = 0; task < phase.tasks.size(); ++task)
                if (!polled[task] && phase.tasks[task].active_mask != 0)
                    exit_tasks.push_back(physical_task(task, phase, body_base));
            exit_offset = image.allocate<CalendarWait>(exit_tasks.size());
            if (!exit_tasks.empty() && exit_offset == 0) return false;
            for (size_t i = 0; i < exit_tasks.size(); ++i)
                image.waits.push_back(
                    {static_cast<uint32_t>(exit_offset + i * sizeof(CalendarWait)),
                     RangeCalendarImage::WaitKind::COMPLETION, exit_tasks[i], 0}
                );
        }

        // A Graph materialization patch owns the entire cache line of each dispatch.
        const uint32_t bindings = image.allocate<CalendarDispatch>(tmpl.binding_count);
        if (bindings == 0) return false;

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
            const bool inline_wait = producers.size() == 1 && !fanin && group == UINT32_MAX;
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
                global,        phase.task_ids[task], shell, timed ? slot : TASK_TIMING_SLOT_NONE, 0, 0, barrier_wait,
                barrier_count, task_input.may_defer
            };
            const uint32_t extra_offset = emit_execution_extra(image, extra, ordinary);
            if (extra_offset == 0) return false;
            image.extras.push_back({extra_offset, global, shell});
            CalendarDispatchPatch patch{};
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
                    offset, CalendarDispatch{
                                0, 0, 0, role_wait_offset == 0 ? 0 : role_wait_offset - bindings,
                                extra_offset - bindings, calendar_argument_prefetch_word(prefetch), global
                            }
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

        if (use_exit_mix_barrier) all_barriers.push_back(CalendarBarrierKind::Mix);

        RangeCalendarImage::PhaseEnd end{};
        if (!hw_synchronized_exit) {
            if (shell >= 0) {
                end.task = static_cast<uint32_t>(shell);
            } else if (const uint32_t sink = sole_sink(phase); sink != UINT32_MAX) {
                end.task = physical_task(sink, phase, body_base);
            }
            if (p + 1 < inputs.size() && end.task == UINT32_MAX) end.slot = image.phase_slot_count++;
        }

        // Poll otherwise unobserved defer records after this worker's final row.
        // Only needed when the phase actually has deferred tasks (otherwise all
        // rows complete synchronously before exit / hardware barrier).
        const bool need_exit_settle = phase_has_deferred && !exit_tasks.empty();
        uint32_t exit_worker = 0;
        if (need_exit_settle) {
            while (exit_worker < workers && plan.indices[exit_worker] == plan.indices[exit_worker + 1])
                ++exit_worker;
            if (exit_worker == workers) return false;
        }

        // Let worker 0 alone check any folded lookahead Graph MATERIALIZED watermarks
        // before signaling this phase's exit Mix barrier.
        const auto &mat_list = lookahead_mat_phases[p];
        uint32_t next_mat_wait_offset = 0;
        const uint32_t next_mat_wait_count = static_cast<uint32_t>(mat_list.size());
        if (next_mat_wait_count != 0) {
            next_mat_wait_offset = image.allocate<CalendarWait>(next_mat_wait_count);
            if (next_mat_wait_offset == 0) return false;
            for (uint32_t m = 0; m < next_mat_wait_count; ++m) {
                const auto &target_inv = graphs.invocations[inputs[mat_list[m]].phase->invocation];
                const auto &target_graph = graphs.templates[target_inv.template_index];
                image.waits.push_back(
                    {static_cast<uint32_t>(next_mat_wait_offset + m * sizeof(CalendarWait)),
                     RangeCalendarImage::WaitKind::MATERIALIZED, static_cast<uint32_t>(target_inv.shell_task_id),
                     static_cast<uint32_t>(target_graph.tasks.size())}
                );
            }
        }

        const bool prev_hw_synced = p != 0 && (phase_exit_mix_barrier[p - 1] || phase_elided_barrier[p - 1]);
        const bool need_entry_materialized = invocation != nullptr && !phase_folded_materialized[p];
        uint32_t longest = 0;
        for (uint32_t worker = 0; worker < workers; ++worker) {
            const uint32_t first = plan.indices[worker];
            const uint32_t last = plan.indices[worker + 1];
            longest = std::max(longest, last - first);
            const bool worker_checks_next_mat = next_mat_wait_count != 0 && worker == 0;
            if (first == last) {
                if (use_exit_mix_barrier) {
                    ranges[worker].push_back(
                        {{0, 0, 0, 0, 0, sequence_base, 0, worker_checks_next_mat ? next_mat_wait_offset : 0,
                          worker_checks_next_mat ? next_mat_wait_count : 0U,
                          shell < 0 ? UINT32_MAX : static_cast<uint32_t>(shell), 0, 0,
                          CALENDAR_RANGE_EXIT_MIX_BARRIER | CALENDAR_RANGE_PLAIN_CALLS},
                         0,
                         -1}
                    );
                }
                continue;
            }
            uint32_t need = 0;
            for (uint32_t begin = first; begin < last;) {
                need = invocation == nullptr ? 0 : static_cast<uint32_t>(graph->tasks.size());
                uint32_t limit = last;
                const bool phase_start = begin == first && p != 0;
                const bool graph_boundary =
                    phase_start && (invocation != nullptr || inputs[p - 1].phase->invocation >= 0);
                const bool previous_phase =
                    phase_start && !prev_hw_synced &&
                    !(graph_boundary && first_mix_row_waits_for_cube(phase, tmpl, clusters, worker, first));
                const uint32_t num_waits = previous_phase + need_entry_materialized;
                const uint32_t wait_offset = image.allocate<CalendarWait>(num_waits);
                if (num_waits != 0 && wait_offset == 0) return false;
                if (previous_phase)
                    image.waits.push_back({wait_offset, RangeCalendarImage::WaitKind::PHASE_END, p - 1, 0});
                if (need_entry_materialized)
                    image.waits.push_back(
                        {static_cast<uint32_t>(wait_offset + previous_phase * sizeof(CalendarWait)),
                         RangeCalendarImage::WaitKind::MATERIALIZED, static_cast<uint32_t>(shell), need}
                    );
                const bool tail = limit == last && end.slot != UINT32_MAX;
                const bool settle = limit == last && worker == exit_worker && need_exit_settle;
                if (tail) ++end.contributors;
                const uint32_t range_exit_offset =
                    settle ? exit_offset : (limit == last && worker_checks_next_mat ? next_mat_wait_offset : 0);
                const uint32_t range_exit_count =
                    settle ? static_cast<uint32_t>(exit_tasks.size()) :
                             (limit == last && worker_checks_next_mat ? next_mat_wait_count : 0U);
                const uint32_t flags =
                    range_flags | (use_exit_mix_barrier && limit == last ? CALENDAR_RANGE_EXIT_MIX_BARRIER : 0U);
                ranges[worker].push_back(
                    {{static_cast<uint32_t>(tmpl.rows_offset + begin * sizeof(CalendarExecutionRow)), limit - begin,
                      bindings, wait_offset, num_waits, sequence_base, 0, range_exit_offset, range_exit_count,
                      shell < 0 ? UINT32_MAX : static_cast<uint32_t>(shell), begin - first,
                      pmu == 0 ? 0 : static_cast<uint32_t>(pmu + begin * sizeof(CalendarPmuCell)), flags},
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
    if (!used_prepared_ordinary && !all_barriers.empty()) {
        image.barrier_count = static_cast<uint32_t>(all_barriers.size());
        image.barrier_kinds_offset = image.append_table(all_barriers);
        if (image.barrier_kinds_offset == 0) return false;
    }
    const uint32_t sample_indexes = image.allocate<uint32_t>(sampled ? total_ranges : 0);
    const uint64_t slots = uint64_t{image.completion.slot_count} + image.phase_slot_count + image.fanin_slot_count;
    if (slots > UINT32_MAX) return false;
    const uint32_t notify_slots = image.allocate<uint64_t>(slots);
    // Keep the two immutable lookup tables together at the end of the bound image.
    const uint32_t ranges_offset = image.allocate<CalendarRange>(std::max(1U, total_ranges));
    const uint32_t worker_offset = image.allocate<uint32_t>(workers + 1);
    if (worker_offset == 0 || ranges_offset == 0 || (sampled && sample_indexes == 0) ||
        (slots != 0 && notify_slots == 0))
        return false;
    image.lookup_table_bytes = image.bytes.size() - ranges_offset;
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
               static_cast<uint32_t>(slots), image.barrier_kinds_offset, image.barrier_count, has_deferred_tasks
           }
    );
    *out = std::move(image);
    return true;
}

}  // namespace simpler::percounter
