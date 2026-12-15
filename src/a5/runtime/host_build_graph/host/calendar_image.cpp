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

#include "calendar_plan.h"
#include "calendar_template.h"
#include "scheduler/calendar_lane_assembly.h"

namespace simpler::percounter {

namespace {

using namespace range_calendar_detail;

struct RangeRecord {
    CalendarRange range;
    uint32_t timing;
};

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
    uint32_t clusters, RangeCalendarImage *out, const SchedulerTaskMetadata *pmu_outer_tasks, uint32_t replay_steps
) {
    if (clusters == 0 || clusters > PLATFORM_MAX_BLOCKDIM || out == nullptr || replay_steps == 0) return false;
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
    const bool replay = replay_steps > 1;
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
    std::vector<bool> plain_lanes(workers, true);
    std::vector<std::vector<RangeRecord>> ranges(workers);
    std::map<const CalendarPlan *, RangeCalendarTemplate> templates;
    std::vector<const RangeCalendarTemplate *> phase_templates(inputs.size(), nullptr);
    uint64_t total_binding_lines = 0;
    uint32_t shared_bindings = 0;
    uint32_t shared_replica_stride = 0;
    if (has_graph) {
        for (uint32_t p = 0; p < inputs.size(); ++p) {
            const auto &input = inputs[p];
            if (input.phase == nullptr || input.plan == nullptr) return false;
            auto [entry, inserted] = templates.try_emplace(input.plan.get());
            if (inserted && !emit_template(image, *input.phase, *input.plan, clusters, entry->second)) return false;
            phase_templates[p] = &entry->second;
            const size_t lines = (size_t{entry->second.binding_count} + 1) / 2;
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
        const RangeCalendarTemplate *layout;
        if (prepared != nullptr) {
            image.bytes = prepared->prefix;
            image.barrier_kinds_offset = prepared->barrier_kinds_offset;
            image.barrier_count = prepared->barrier_count;
            image.uses_cluster_input_share = prepared->uses_cluster_input_share;
            layout = &prepared->layout;
        } else {
            if (has_graph) {
                layout = phase_templates[p];
            } else {
                auto [entry, inserted] = templates.try_emplace(input.plan.get());
                layout = &entry->second;
                if (inserted && !emit_template(image, phase, plan, clusters, entry->second)) return false;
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
        if (!tmpl.barrier_schedule.empty() || has_graph) {
            image.barrier_only_completion.resize(total_tasks);
            no_counter.resize(phase.tasks.size());
            for (uint32_t task = 0; task < phase.tasks.size(); ++task) {
                if (tmpl.completion_observers[task] != CompletionObserver::BarrierOnly) continue;
                image.barrier_only_completion[physical_task(task, phase, body_base)] = true;
                no_counter[task] = true;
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

        uint32_t longest = 0;
        for (uint32_t worker = 0; worker < workers; ++worker) {
            const uint32_t first = plan.indices[worker];
            const uint32_t last = plan.indices[worker + 1];
            longest = std::max(longest, last - first);
            if (first == last) continue;
            plain_lanes[worker] = plain_lanes[worker] && tmpl.plain_workers[worker];
            const bool settles = worker == exit_worker && !exit_tasks.empty();
            const uint32_t begin = tmpl.rows_offset + first * sizeof(CalendarExecutionRow);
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

    if (replay && (sequence_base == 0 || uint64_t{sequence_base} * replay_steps > UINT32_MAX || has_deferred_tasks ||
                   image.has_task_timing || pmu_outer_tasks != nullptr ||
                   std::any_of(inputs.begin(), inputs.end(), [](const auto &input) {
                       return input.sample;
                   })))
        return false;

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
    const uint64_t slots = uint64_t{image.completion.slot_count} + image.fanin_slot_count + (has_graph || replay);
    if (slots > UINT32_MAX) return false;
    const uint32_t notify_slots = image.allocate<uint64_t>(slots);
    const uint32_t arrival_count = boundary_count + replay;
    const uint32_t arrivals = image.allocate<uint64_t>(arrival_count);
    const uint32_t boundary_graphs_offset = boundary_count != 0 ? image.append_table(boundary_graphs) : 0;
    const uint32_t graph_order_offset = has_graph ? image.append_table(graph_order) : 0;
    if (worker_offset == 0 || ranges_offset == 0 || lane_table == 0 || (sampled && sample_indexes == 0) ||
        (slots != 0 && notify_slots == 0) || (arrival_count != 0 && arrivals == 0) ||
        (boundary_count != 0 && boundary_graphs_offset == 0) || (has_graph && graph_order_offset == 0))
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
    header.replay_steps = replay_steps;
    header.replay_sequence_stride = sequence_base;
    if (calendar_progress_target(header) > CALENDAR_COUNT_MASK) return false;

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
        lane.flags = plain_lanes[worker] ? CALENDAR_LANE_PLAIN_CALLS : 0;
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
        const bool cube = worker < clusters;
        if (meta.row_count != 0 || replay) image.range_worker_end[cube ? 0 : 1] = worker + 1;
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

}  // namespace simpler::percounter
