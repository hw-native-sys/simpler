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
#include <map>
#include <utility>

#include "calendar_peer.h"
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

inline const HostGraphTemplate *task_graph(int32_t invocation, const GraphPlanInput &graphs) {
    return invocation < 0 ? nullptr : &graphs.templates[graphs.invocations[invocation].template_index];
}

inline bool first_mix_row_waits_for_cube(
    const CalendarPhase &phase, const CalendarPlan &plan, uint32_t clusters, uint32_t worker, uint32_t first
) {
    if (worker < clusters) return false;
    const auto &follower = plan.rows[first];
    const auto join = follower.local_join;
    if (join == CALENDAR_NO_JOIN || join >= plan.joins.size() || plan.joins[join].leader_lane != 0) return false;
    const auto cube = (worker - clusters) / 2;
    if (plan.indices[cube] == plan.indices[cube + 1]) return false;
    const auto &leader = plan.rows[plan.indices[cube]];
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

bool materialize_fused_fanins(
    const CalendarPhase &phase, const CalendarWaitPlan &waits, const std::vector<uint32_t> &body_base,
    RangeCalendarImage &image, std::vector<uint32_t> &fused_consumers, std::vector<bool> &fused_producers
) {
    if (waits.fused_fanin_credits.empty()) return true;
    fused_consumers.assign(phase.tasks.size(), UINT32_MAX);
    fused_producers.resize(phase.tasks.size());
    for (size_t consumer = 0; consumer < phase.tasks.size(); ++consumer) {
        const uint32_t credits = waits.fused_fanin_credits[consumer];
        if (credits == 0) continue;
        const auto &inputs = waits.task_fanins[consumer];
        if (inputs.size() > CALENDAR_FUSED_FANIN_MAX_PRODUCERS ||
            std::any_of(inputs.begin(), inputs.end(), [&](int32_t producer) {
                return producer < 0 || static_cast<size_t>(producer) >= consumer;
            }))
            return false;
        if (phase.unified_graph && std::any_of(inputs.begin(), inputs.end(), [&](int32_t producer) {
                return phase.task_is_sink[producer] != 0;
            }))
            continue;
        RangeCalendarImage::FusedFanin group{};
        group.producer_count = static_cast<uint32_t>(inputs.size());
        group.credits = credits;
        group.slot = image.fanin_slot_count++;
        for (size_t i = 0; i < inputs.size(); ++i) {
            group.producers[i] = physical_task(inputs[i], phase, body_base);
            group.defer_mask |= uint32_t{phase.tasks[inputs[i]].may_defer} << i;
            fused_producers[inputs[i]] = true;
        }
        fused_consumers[consumer] = static_cast<uint32_t>(image.fused_fanins.size());
        image.fused_fanins.push_back(group);
    }
    return true;
}

uint32_t emit_execution_extra(
    RangeCalendarImage &image, const CalendarExecutionExtra &execution, const PeerTask *peer,
    const std::vector<uint32_t> &fanout_offsets, bool align_plain
) {
    if (peer == nullptr) {
        if (!align_plain) return image.append_table(std::array{execution});
        struct alignas(CALENDAR_PREFETCH_LINE_BYTES) AlignedExtra {
            CalendarExecutionExtra value;
        };
        static_assert(sizeof(AlignedExtra) == CALENDAR_PREFETCH_LINE_BYTES);
        return image.append_table(std::array{AlignedExtra{execution}});
    }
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

}  // namespace

bool build_range_calendar(
    const std::vector<RangeCalendarInput> &inputs, const GraphPlanInput &graphs, uint32_t outer_count,
    uint32_t clusters, RangeCalendarImage *out, const SchedulerTaskMetadata *pmu_outer_tasks, bool enable_peer_hints
) {
    if (clusters == 0 || clusters > PLATFORM_MAX_BLOCKDIM || out == nullptr ||
        (graphs.invocation_count != 0 && (graphs.invocations == nullptr || graphs.templates == nullptr)))
        return false;
    RangeCalendarImage image;
    image.bytes.resize(sizeof(CalendarRangeHeader));
    std::vector<uint32_t> body_base;
    uint32_t total_tasks = outer_count;
    for (size_t i = 0; i < graphs.invocation_count; ++i) {
        const auto &graph = graphs.invocations[i];
        if (graph.template_index >= graphs.template_count || graph.shell_task_id < 0 ||
            static_cast<uint64_t>(graph.shell_task_id) >= outer_count)
            return false;
        const size_t tasks = graphs.templates[graph.template_index].tasks.size();
        if (tasks > UINT32_MAX - total_tasks) return false;
        body_base.push_back(total_tasks);
        total_tasks += static_cast<uint32_t>(tasks);
    }
    image.completion.tasks.resize(total_tasks);
    CompletionChains chains(image.completion);
    uint32_t patch_offset = 0;
    uint32_t graph_row_gates_offset = 0;
    uint32_t graph_row_gates_count = 0;

    const uint32_t workers = clusters * 3;
    std::vector<std::vector<RangeRecord>> ranges(workers);
    std::map<const CalendarPlan *, RangeCalendarTemplate> templates;
    uint32_t sequence_base = 0;
    bool has_deferred_tasks = false;
    for (uint32_t p = 0; p < inputs.size(); ++p) {
        const auto &input = inputs[p];
        if (input.phase == nullptr || input.plan == nullptr) return false;
        const auto &phase = *input.phase;
        const auto &plan = *input.plan;
        const size_t task_count = phase.tasks.size();
        if (phase.task_ids.size() != task_count || phase.invocation < -1 ||
            (phase.invocation >= 0 && static_cast<size_t>(phase.invocation) >= graphs.invocation_count))
            return false;
        if (phase.unified_graph) {
            if (inputs.size() != 1 || phase.invocation != -1 || phase.task_invocations.size() != task_count ||
                phase.task_shells.size() != task_count || phase.task_is_sink.size() != task_count ||
                phase.graph_sole_sinks.size() != graphs.invocation_count)
                return false;
            for (size_t k = 0; k < graphs.invocation_count; ++k) {
                const uint32_t sole_sink = phase.graph_sole_sinks[k];
                if (sole_sink != UINT32_MAX &&
                    (sole_sink >= task_count || phase.task_invocations[sole_sink] != static_cast<int32_t>(k) ||
                     !phase.task_is_sink[sole_sink]))
                    return false;
                image.graph_shells.push_back(static_cast<uint32_t>(graphs.invocations[k].shell_task_id));
            }
        }
        for (uint32_t task = 0; task < task_count; ++task) {
            const int32_t rank = task_invocation(task, phase);
            if (rank < -1 || (rank >= 0 && static_cast<size_t>(rank) >= graphs.invocation_count)) return false;
            const auto *body = task_graph(rank, graphs);
            if (phase.task_ids[task] >= (body == nullptr ? outer_count : body->tasks.size())) return false;
            if (phase.unified_graph &&
                phase.task_shells[task] != (rank < 0 ? -1 : graphs.invocations[rank].shell_task_id))
                return false;
        }
        const auto *invocation = phase.invocation < 0 ? nullptr : &graphs.invocations[phase.invocation];
        const auto *graph = invocation == nullptr ? nullptr : &graphs.templates[invocation->template_index];
        const bool plain_calls = !phase.unified_graph && graph == nullptr &&
                                 std::all_of(phase.tasks.begin(), phase.tasks.end(), [](const TaskInput &task) {
                                     return task.active_mask != 0 && !task.has_predicate && !task.may_defer;
                                 });
        const uint32_t range_flags = plain_calls ? CALENDAR_RANGE_PLAIN_CALLS : 0;
        const int32_t shell = invocation == nullptr ? -1 : static_cast<int32_t>(invocation->shell_task_id);
        if (shell >= 0) image.graph_shells.push_back(static_cast<uint32_t>(shell));
        const bool single_phase = inputs.size() == 1 && phase.invocation < 0;
        const auto *prepared = single_phase ? plan.prepared.get() : nullptr;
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
            if (inserted && !emit_template(image, phase, plan, graph, clusters, single_phase, entry->second))
                return false;
        }
        if (p == 0 && graphs.invocation_count != 0) {
            patch_offset = image.allocate<CalendarDispatchPatch>(total_tasks);
            if (patch_offset == 0) return false;
        }
        const auto &tmpl = *layout;
        if (phase.unified_graph) {
            graph_row_gates_offset = tmpl.graph_row_gates_offset;
            graph_row_gates_count = static_cast<uint32_t>(plan.rows.size());
        }
        const auto &waits = single_phase ? tmpl.barrier_waits : plan.waits;

        std::vector<uint32_t> fused_consumers;
        std::vector<bool> fused_producers;
        CalendarPeerPlan bind_peers;
        const auto &peers = prepared == nullptr ? bind_peers : prepared->peers;
        std::vector<uint32_t> peer_fanout_offsets;
        if (single_phase) {
            if (!materialize_fused_fanins(phase, waits, body_base, image, fused_consumers, fused_producers))
                return false;
            if (prepared == nullptr) bind_peers = plan_peer_notifications(phase, tmpl, waits, enable_peer_hints);
            if (!emit_peer_notifications(image, tmpl, peers, peer_fanout_offsets)) return false;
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
                    if (polled[predecessor] || phase.tasks[predecessor].graph_sink) continue;
                    const uint32_t global = physical_task(predecessor, phase, body_base);
                    no_counter[predecessor] = true;
                    image.barrier_only_completion[global] = true;
                    polled[predecessor] = true;
                }
            }
        }
        // A sole exit issues its completion credit only on return or deferred settlement.
        uint32_t single_sink = UINT32_MAX;
        if (graph != nullptr) {
            const auto sink = sole_sink(phase);
            if (sink != UINT32_MAX && graph->tasks[phase.task_ids[sink]].sink) {
                const auto &task = phase.tasks[sink];
                if (task.block_num > 0 && task.subtask_count > 0 &&
                    uint64_t{static_cast<uint32_t>(task.block_num)} * task.subtask_count == graph->sink_subtask_total)
                    single_sink = sink;
            }
        }
        if (!chains.append_phase(
                phase, body_base, static_cast<uint32_t>(shell), graph == nullptr ? 0 : graph->sink_subtask_total,
                no_counter, single_sink, graphs
            ))
            return false;

        std::vector<uint32_t> exit_tasks;
        for (uint32_t task = 0; task < phase.tasks.size(); ++task)
            if (!polled[task] && phase.tasks[task].active_mask != 0 && phase.tasks[task].may_defer &&
                (fused_producers.empty() || !fused_producers[task]))
                exit_tasks.push_back(physical_task(task, phase, body_base));

        // A Graph materialization patch owns the entire cache line of each dispatch.
        const uint32_t bindings = image.allocate<CalendarDispatch>(tmpl.binding_count);
        if (bindings == 0) return false;

        size_t next_peer = 0;
        for (uint32_t task = 0; task < phase.tasks.size(); ++task) {
            const uint32_t global = physical_task(task, phase, body_base);
            const auto *body = task_graph(task_invocation(task, phase), graphs);
            const int32_t task_shell = phase.unified_graph ? phase.task_shells[task] : shell;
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
            const bool inline_wait = single_phase && producers.size() == 1 && !fanin && group == UINT32_MAX;
            uint32_t wait_offset = 0;
            if (tmpl.polls_task_fanins[task] && !inline_wait) {
                wait_offset = image.allocate<CalendarWait>(producers.size() + fanin);
                if (wait_offset == 0 || !emit_waits(wait_offset)) return false;
            }
            const int32_t slot = task_input.timing_slot;
            const bool timed = !task_input.inline_completed && slot >= 0 && slot < NUM_TASK_TIMING_SLOTS;
            image.has_task_timing |= timed;
            const auto prefetch =
                body == nullptr ? CalendarArgumentPrefetch{} : body->tasks[phase.task_ids[task]].prefetch;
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
                global,       phase.task_ids[task], task_shell,          timed ? slot : TASK_TIMING_SLOT_NONE, 0, 0,
                barrier_wait, barrier_count,        task_input.may_defer
            };
            const PeerTask *peer = nullptr;
            if (next_peer < peers.tasks.size() && peers.tasks[next_peer].first == task)
                peer = &peers.tasks[next_peer++].second;
            const uint32_t extra_offset = emit_execution_extra(
                image, extra, peer, peer_fanout_offsets, single_phase || (body != nullptr && task_input.has_predicate)
            );
            if (extra_offset == 0) return false;
            const bool shell_completion =
                !phase.unified_graph ||
                (task_input.graph_sink && phase.graph_sole_sinks[task_invocation(task, phase)] == UINT32_MAX);
            image.extras.push_back({extra_offset, global, task_shell, shell_completion});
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
                                extra_offset - bindings, calendar_argument_prefetch_word(prefetch)
                            }
                );
                image.dispatches.push_back({offset, global, task_shell, role});
                if (body != nullptr && task_input.active_mask != 0) patch.dispatch_offsets[role] = offset;
            }
            if (body != nullptr) image.store(patch_offset + global * sizeof(CalendarDispatchPatch), patch);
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
                const auto *body = task_graph(task_invocation(task, phase), graphs);
                const auto kernel_id = body == nullptr ? pmu_outer_tasks[phase.task_ids[task]].kernel_ids[role] :
                                                         body->tasks[phase.task_ids[task]].kernel_ids[role];
                if (kernel_id == UINT16_MAX) return false;
                CalendarPmuCell cell{};
                cell.kernel_id = kernel_id;
                image.store(pmu + i * sizeof(CalendarPmuCell), cell);
            }
        }

        RangeCalendarImage::PhaseEnd end{};
        if (shell >= 0) {
            end.task = static_cast<uint32_t>(shell);
        } else if (const uint32_t sink = phase.unified_graph ? UINT32_MAX : sole_sink(phase); sink != UINT32_MAX) {
            end.task = physical_task(sink, phase, body_base);
        }
        if (p + 1 < inputs.size() && end.task == UINT32_MAX) end.slot = image.phase_slot_count++;

        uint32_t active_workers = 0;
        for (uint32_t worker = 0; worker < workers; ++worker)
            active_workers += plan.indices[worker] < plan.indices[worker + 1];
        if (active_workers == 0) return false;

        size_t active_index = 0;
        uint32_t longest = 0;
        for (uint32_t worker = 0; worker < workers; ++worker) {
            const uint32_t first = plan.indices[worker];
            const uint32_t last = plan.indices[worker + 1];
            if (first == last) continue;
            longest = std::max(longest, last - first);
            // Each worker settles its share of unobserved records at its phase tail.
            const size_t exit_count =
                exit_tasks.size() / active_workers + (active_index < exit_tasks.size() % active_workers);
            const uint32_t exit_offset = image.allocate<CalendarWait>(exit_count);
            if (exit_count != 0 && exit_offset == 0) return false;
            for (size_t i = 0; i < exit_count; ++i)
                image.waits.push_back(
                    {static_cast<uint32_t>(exit_offset + i * sizeof(CalendarWait)),
                     RangeCalendarImage::WaitKind::COMPLETION, exit_tasks[active_index + i * active_workers], 0}
                );
            ++active_index;
            uint32_t need = 0;
            const auto required = [&](uint32_t row) {
                const uint32_t task = static_cast<uint32_t>(percounter_order_task_id(plan.rows[row].entry));
                return materialized_task_count(phase.task_ids[task], static_cast<uint32_t>(phase.tasks.size()));
            };
            for (uint32_t begin = first; begin < last;) {
                need = invocation == nullptr ? 0 : std::max(need, required(begin));
                uint32_t limit = begin + 1;
                while (limit < last && (invocation == nullptr || required(limit) <= need))
                    ++limit;
                const bool phase_start = begin == first && p != 0;
                const bool graph_boundary =
                    phase_start && (invocation != nullptr || inputs[p - 1].phase->invocation >= 0);
                const bool previous_phase =
                    phase_start &&
                    !(graph_boundary && first_mix_row_waits_for_cube(phase, plan, clusters, worker, first));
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
                const bool settle = limit == last;
                if (tail) ++end.contributors;
                ranges[worker].push_back(
                    {{static_cast<uint32_t>(tmpl.rows_offset + begin * sizeof(CalendarExecutionRow)), limit - begin,
                      bindings, wait_offset, num_waits, sequence_base, 0, settle ? exit_offset : 0,
                      settle ? static_cast<uint32_t>(exit_count) : 0,
                      shell < 0 ? UINT32_MAX : static_cast<uint32_t>(shell), begin - first,
                      pmu == 0 ? 0 : static_cast<uint32_t>(pmu + begin * sizeof(CalendarPmuCell)), range_flags,
                      phase.unified_graph ? begin : 0},
                     samples == 0 ? 0 : static_cast<uint32_t>(samples + begin * sizeof(CalendarTiming)),
                     tail ? static_cast<int32_t>(p) : -1}
                );
                begin = limit;
            }
        }
        if (!phase.unified_graph) image.phase_ends.push_back(end);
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
               image.barrier_kinds_offset, image.barrier_count, has_deferred_tasks, graph_row_gates_offset,
               graph_row_gates_count
           }
    );
    *out = std::move(image);
    return true;
}

}  // namespace simpler::percounter
